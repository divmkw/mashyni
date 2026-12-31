#include "meshyni/rt_scene.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace meshyni::rt {
namespace {
// Keep the CPU packer and subsequent device transfer practical on a 6 GiB
// target. Expanded counts are checked before reserving scene buffers.
constexpr std::size_t max_triangles=1'000'000;
constexpr std::size_t max_nodes=250'000;
constexpr std::size_t max_materials=65'536;
constexpr std::size_t max_vertices=2'000'000;
constexpr std::size_t max_source_indices=6'000'000;
constexpr std::size_t leaf_capacity=4;
constexpr unsigned max_depth=63;
constexpr double coordinate_limit=1e8;
constexpr double uv_limit=1e6;
[[noreturn]] void fail(const char* message) {
    throw std::runtime_error(std::string("rt pack: ")+message);
}
void include(F3& lo,F3& hi,F3 p) {
    lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
    hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
}
constexpr float inf=std::numeric_limits<float>::infinity();
constexpr F3 high{inf,inf,inf}, low{-inf,-inf,-inf};
float lower(float x) {
    return std::nextafter(x-std::max(1e-6f,std::abs(x)*4e-7f),-inf);
}
float upper(float x) {
    return std::nextafter(x+std::max(1e-6f,std::abs(x)*4e-7f),inf);
}
F3 packed(Vec3 p) {
    return {static_cast<float>(p.x),static_cast<float>(p.y),static_cast<float>(p.z)};
}
Vec3 unpacked(F3 p) { return {p.x,p.y,p.z}; }
F3 position(const Mat4& world,Vec3 p) {
    const Vec3 q=transform_point(world,p);
    // Catch overflow and rebase excessively large survey/astronomical worlds.
    if (!(std::abs(q.x)<=coordinate_limit && std::abs(q.y)<=coordinate_limit
       && std::abs(q.z)<=coordinate_limit)) fail("world position outside +/-1e8 metre range");
    return packed(q);
}
F2 uv(Vec2 p) {
    if (!(std::abs(p.x)<=uv_limit && std::abs(p.y)<=uv_limit))
        fail("UV outside +/-1e6 supported range");
    return {static_cast<float>(p.x),static_cast<float>(p.y)};
}
struct Wide {
    long double x,y,z;
    Wide operator+(Wide b) const {return {x+b.x,y+b.y,z+b.z};}
    Wide operator*(long double k) const {return {x*k,y*k,z*k};}
    Wide operator/(long double k) const {return {x/k,y/k,z/k};}
};
long double magnitude(Wide a) { return std::max({std::abs(a.x),std::abs(a.y),std::abs(a.z)}); }
Wide cross_w(Wide a,Wide b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
long double dot_w(Wide a,Wide b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
F3 unit(Wide a,F3 fallback={0,0,0}) {
    const long double scale=magnitude(a);
    if (!(scale>0 && std::isfinite(scale))) return fallback;
    a=a/scale;
    a=a/std::sqrt(dot_w(a,a));
    if (!(std::isfinite(a.x)&&std::isfinite(a.y)&&std::isfinite(a.z))) return fallback;
    return {static_cast<float>(a.x),static_cast<float>(a.y),static_cast<float>(a.z)};
}
struct NormalTransform {
    Wide x{},y{},z{};
    long double sign{};
    explicit NormalTransform(const Mat4& world) {
        Wide a{world.m[0],world.m[1],world.m[2]};
        Wide b{world.m[4],world.m[5],world.m[6]};
        Wide c{world.m[8],world.m[9],world.m[10]};
        auto scale=std::max({magnitude(a),magnitude(b),magnitude(c)});
        if (scale==0) return;
        a=a/scale; b=b/scale; c=c/scale;
        x=cross_w(b,c); y=cross_w(c,a); z=cross_w(a,b);
        const auto det=dot_w(a,x);
        sign=(det>0)-(det<0);
    }
    F3 apply(Vec3 normal,F3 face) const {
        Wide n{normal.x,normal.y,normal.z};
        const auto scale=magnitude(n);
        if (sign==0 || scale==0) return face;
        n=n/scale;
        // Cofactor columns = det(A)*inverse_transpose(A); sign restores
        // the correct outward normal for mirrored transforms.
        return unit((x*n.x+y*n.y+z*n.z)*sign,face);
    }
};
struct OrderEntry { F3 centroid; std::size_t index; };

class Builder {
    PackedScene& out;
    std::vector<OrderEntry> order;
    static float axis(F3 p,int a) {return a==0?p.x:a==1?p.y:p.z;}
    const BvhBuildMode mode;
    struct Box { F3 lo=high, hi=low; };
    struct Bucket { Box box{}; std::size_t count{}; };
    // Indexed by original triangle index. The median builder never allocates this.
    std::vector<Box> bounds;
    static constexpr int num_bins=12;
    static constexpr std::size_t min_sah_count=32;
    static constexpr unsigned max_sah_depth=40;
    static_assert(max_triangles<=1'000'000 && leaf_capacity>=4 && max_sah_depth+18<=max_depth);
    static double area(const Box& b) {
        const double x=double(b.hi.x)-b.lo.x, y=double(b.hi.y)-b.lo.y, z=double(b.hi.z)-b.lo.z;
        return 2.0*(x*y+x*z+y*z);
    }
    static int bin(float center,float origin,float span) {
        // span is positive/finite by construction. Work in double for tiny axes.
        return std::clamp(static_cast<int>((double(center)-origin)*num_bins/double(span)),0,num_bins-1);
    }
    static void merge(Bucket& dst,const Box& src,std::size_t count) {
        if (!count) return; // never merge an empty (+inf,-inf) box
        if (!dst.count) dst.box=src;
        else { include(dst.box.lo,dst.box.hi,src.lo); include(dst.box.lo,dst.box.hi,src.hi); }
        dst.count+=count;
    }
    bool sah_split(std::size_t first,std::size_t end,F3 lo,F3 extent,std::size_t& mid) {
        double best=std::numeric_limits<double>::infinity();
        int best_axis=-1, best_bin=-1;
        for (int a=0;a<3;++a) {
            const float span=axis(extent,a), start=axis(lo,a);
            if (!(span>0)) continue;
            Bucket bins[num_bins]{};
            for (auto i=first;i<end;++i) {
                const auto& entry=order[i];
                merge(bins[bin(axis(entry.centroid,a),start,span)],bounds[entry.index],1);
            }
            Bucket right[num_bins]{};
            for (int k=num_bins-1;k>=0;--k) {
                if (k+1<num_bins) right[k]=right[k+1];
                merge(right[k],bins[k].box,bins[k].count);
            }
            Bucket left{};
            for (int k=0;k<num_bins-1;++k) {
                merge(left,bins[k].box,bins[k].count);
                const Bucket& r=right[k+1];
                if (!left.count || !r.count) continue;
                const double cost=area(left.box)*double(left.count)+area(r.box)*double(r.count);
                // Equal costs retain first axis (X,Y,Z) then lowest boundary.
                if (cost<best) { best=cost; best_axis=a; best_bin=k; }
            }
        }
        if (best_axis<0) return false;
        const float start=axis(lo,best_axis), span=axis(extent,best_axis);
        const auto it=std::stable_partition(order.begin()+static_cast<std::ptrdiff_t>(first),
            order.begin()+static_cast<std::ptrdiff_t>(end),[&](const OrderEntry& e) {
                return bin(axis(e.centroid,best_axis),start,span)<=best_bin;
            });
        mid=static_cast<std::size_t>(it-order.begin());
        return first<mid && mid<end;
    }
    int build(std::size_t first,std::size_t end,unsigned depth) {
        if (depth>max_depth || first>=end) fail("BVH depth/range overflow");
        const int id=static_cast<int>(out.nodes.size());
        F3 lo=high,hi=low,clo=high,chi=low;
        for (std::size_t i=first;i<end;++i) {
            const auto& r=order[i];
            for (auto p:out.triangles[r.index].p) include(lo,hi,p);
            include(clo,chi,r.centroid);
        }
        const auto count=end-first;
        out.nodes.push_back({
            {lower(lo.x),lower(lo.y),lower(lo.z)},
            {upper(hi.x),upper(hi.y),upper(hi.z)},
            -1,-1,static_cast<int>(first),static_cast<int>(count)
        });
        if (count<=leaf_capacity) return id;

        const F3 extent{chi.x-clo.x,chi.y-clo.y,chi.z-clo.z};
        std::size_t mid=0;
        // Beyond level 40, halving <=1M items down to leaf capacity four
        // needs at most another 18 levels. Fits the host/device 64-slot stack.
        if (!(sah_build(mode) && count>=min_sah_count && depth<max_sah_depth &&
              sah_split(first,end,clo,extent,mid))) {
            // Stable longest-centroid-axis median, ties choose X then Y then Z;
            // equal centroids retain their current input order.
            int a=0;
            if (extent.y>axis(extent,a)) a=1;
            if (extent.z>axis(extent,a)) a=2;
            std::stable_sort(order.begin()+static_cast<std::ptrdiff_t>(first),
                             order.begin()+static_cast<std::ptrdiff_t>(end),
                             [a](const OrderEntry& u,const OrderEntry& v) {
                                 return axis(u.centroid,a)<axis(v.centroid,a);
                             });
            mid=first+count/2;
        }
        const int left=build(first,mid,depth+1);
        const int right=build(mid,end,depth+1);
        auto& node=out.nodes[static_cast<std::size_t>(id)];
        node.left=left; node.right=right; node.first=0; node.count=0;
        return id;
    }
public:
    Builder(PackedScene& target,BvhBuildMode selected):out(target),mode(selected) {}
    void run() {
        if (out.triangles.empty()) return;
        const auto count=out.triangles.size();
        order.reserve(count);
        // Reservation is a hint: asymmetric SAH splits may have singleton leaves.
        if (sah_build(mode)) bounds.reserve(count);
        out.nodes.reserve(count);
        for (std::size_t i=0;i<count;++i) {
            const auto& t=out.triangles[i];
            if (sah_build(mode)) {
                Box box;
                for (const auto p:t.p) include(box.lo,box.hi,p);
                bounds.push_back(box);
            }
            const Vec3 sum=unpacked(t.p[0])+unpacked(t.p[1])+unpacked(t.p[2]);
            order.push_back({packed(sum*(1./3.)),i});
        }
        (void)build(0,count,1);
        // In-place permutation using source indices; no duplicate triangle
        // array. Each index is written exactly once; scratch is a single triangle.
        for (std::size_t i=0;i<count;++i) {
            if (order[i].index==i) continue;
            Triangle saved=out.triangles[i];
            const bool ids=!out.source_ids.empty();
            const unsigned saved_id=ids?out.source_ids[i]:0u;
            auto j=i;
            while (true) {
                const auto source=order[j].index;
                order[j].index=j;
                if (source==i) {out.triangles[j]=saved; if(ids) out.source_ids[j]=saved_id; break;}
                out.triangles[j]=out.triangles[source];
                if(ids) out.source_ids[j]=out.source_ids[source];
                j=source;
            }
        }
    }
};
} // namespace

void validate_source_ids(const PackedScene& scene) {
    if(scene.source_ids.empty()) return;
    if(scene.source_ids.size()!=scene.triangles.size() || scene.source_ids.size()>max_triangles)
        fail("invalid canonical triangle ID count");
    const auto largest=*std::max_element(scene.source_ids.begin(),scene.source_ids.end());
    if(largest>=max_triangles) fail("invalid canonical triangle ID");
    std::vector<bool> used(static_cast<std::size_t>(largest)+1);
    for(const unsigned id:scene.source_ids) {
        if(used[id]) fail("duplicate canonical triangle ID");
        used[id]=true;
    }
}
PackedScene pack_scene(const Scene& scene,BvhBuildMode mode) {
    if (!valid_build_mode(mode)) fail("unknown BVH build mode");
    if (scene.nodes.size()>max_nodes || scene.meshes.size()>max_nodes
        || scene.materials.size()>max_materials)
        fail("source node/mesh/material count limit");
    // Native callers are not necessarily subject to the file loaders' limits.
    std::size_t vertices=0,indices=0;
    for (const auto& mesh:scene.meshes) {
        if (mesh.vertices.size()>max_vertices-vertices) fail("source vertex count limit");
        if (mesh.indices.size()>max_source_indices-indices) fail("source index count limit");
        vertices+=mesh.vertices.size(); indices+=mesh.indices.size();
    }
    validate_scene(scene);
    const auto world=world_transforms(scene);
    std::size_t count=0;
    for (const auto& node:scene.nodes) for (const auto m:node.meshes) {
        const auto n=scene.meshes[m].indices.size()/3;
        if (n>max_triangles-count) fail("expanded triangle budget exceeds 1000000");
        count+=n;
    }
    PackedScene out;
    out.materials.reserve(scene.materials.size());
    for (const auto& m:scene.materials)
        out.materials.push_back({packed(m.base_color),static_cast<float>(m.metallic),
                                 static_cast<float>(m.roughness),-1,-1,static_cast<float>(m.anisotropy),
                                 m.optical_model,static_cast<float>(m.ior),static_cast<float>(m.tissue_thickness_mm),
                                 static_cast<float>(m.tissue_transmission),static_cast<float>(m.melanin),
                                 static_cast<float>(m.hemoglobin)});
    out.triangles.reserve(count);
    const bool canonical=canonical_hits(mode);
    if(canonical) out.source_ids.reserve(count);
    unsigned source_ordinal=0;
    for (std::size_t i=0;i<scene.nodes.size();++i) {
        if (scene.nodes[i].meshes.empty()) continue;
        NormalTransform transform(world[i]);
        const int corner[3]{0,transform.sign<0?2:1,transform.sign<0?1:2};
        for (const auto m:scene.nodes[i].meshes) {
            const auto& mesh=scene.meshes[m];
            for (std::size_t j=0;j<mesh.indices.size();j+=3,++source_ordinal) {
                Triangle t{};
                t.material=static_cast<int>(mesh.material);
                for (int k=0;k<3;++k) {
                    const auto& v=mesh.vertices[mesh.indices[j+corner[k]]];
                    t.p[k]=position(world[i],v.position);
                    t.uv[k]=uv(v.uv);
                }
                // Derive face geometry from exactly the coordinates passed to
                // host/device tracing. Zero-area triangles (including collapse
                // from transforms/float rounding) are omitted intentionally.
                const Vec3 u=unpacked(t.p[1])-unpacked(t.p[0]);
                const Vec3 v=unpacked(t.p[2])-unpacked(t.p[0]);
                const Vec3 c=cross(u,v);
                const auto face=unit({c.x,c.y,c.z});
                if (face.x==0 && face.y==0 && face.z==0) continue;
                for (int k=0;k<3;++k)
                    t.n[k]=transform.apply(mesh.vertices[mesh.indices[j+corner[k]]].normal,face);
                out.triangles.push_back(t);
                if(canonical) out.source_ids.push_back(source_ordinal);
            }
        }
    }
    // Empty/all-degenerate scenes deliberately contain no root; the tracer
    // evaluates the environment only. No sentinel fake triangle is inserted.
    // Free potentially large excess capacity if most of the source collapsed.
    if (out.triangles.size()<out.triangles.capacity()/2)
        out.triangles.shrink_to_fit();
    if (out.source_ids.size()<out.source_ids.capacity()/2) out.source_ids.shrink_to_fit();
    Builder(out,mode).run();
    return out;
}
} // namespace meshyni::rt
