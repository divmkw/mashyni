#include "meshyni/rig.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace meshyni {
namespace {
[[noreturn]] void fail(const char* message) { throw std::runtime_error(message); }
constexpr std::size_t vertex_limit=1'000'000, index_limit=4'000'000;
void spend(std::size_t n, std::size_t& left) {
    if(n>left) fail("skinning: work or storage limit exceeded");
    left-=n;
}
bool finite3(Vec3 p) { return std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z); }
double len(Vec3 x) { return std::hypot(x.x,x.y,x.z); }
Vec3 unit(Vec3 x) {
    if(!finite3(x)) fail("skinning: nonfinite vector");
    const double s=std::max({std::abs(x.x),std::abs(x.y),std::abs(x.z)});
    if(!s) return {};
    x={x.x/s,x.y/s,x.z/s};
    return x*(1.0/std::sqrt(dot(x,x)));
}
void tangent_frame(Vertex& v) {
    if(!v.tangent) return;
    auto& t=*v.tangent;
    auto dir=unit({t.x,t.y,t.z});
    dir=dir-v.normal*dot(v.normal,dir);
    if(len(dir)<1e-10){
        // No usable tangent survived the transform; construct a finite local frame.
        const Vec3 axis=std::abs(v.normal.x)<0.8 ? Vec3{1,0,0}:Vec3{0,1,0};
        dir=cross(axis,v.normal);
    }
    dir=unit(dir); t.x=dir.x;t.y=dir.y;t.z=dir.z;
}
struct LinearColumns { Vec3 a,b,c; double scale; };
LinearColumns scaled_columns(const Mat4& m) {
    double s=0;
    for(unsigned col=0;col<3;++col) for(unsigned row=0;row<3;++row)
        s=std::max(s,std::abs(m.m[4*col+row]));
    if(!s) return {};
    auto column=[&](unsigned i) { return Vec3{m.m[i]/s,m.m[i+1]/s,m.m[i+2]/s}; };
    return {column(0),column(4),column(8),s};
}
void transform_vertex(Vertex& v,const Mat4& m) {
    v.position=transform_point(m,v.position);
    const auto col=scaled_columns(m);
    const Vec3 co0=cross(col.b,col.c),co1=cross(col.c,col.a),co2=cross(col.a,col.b);
    const double det=dot(col.a,co0);
    if (col.scale && std::abs(det)>1e-13) {
        // For normalized output only the sign of the determinant is needed.
        // These are the columns of det(A)*transpose(inverse(A)).
        const auto n=unit(v.normal);
        v.normal=unit((co0*n.x+co1*n.y+co2*n.z)*(det<0?-1.:1.));
    } else {
        // A legal blend of opposing rotations may collapse an axis. Rebuild from
        // deformed geometry below, rather than invert a singular blended matrix.
        v.normal={};
    }
    if(v.tangent){
        auto& t=*v.tangent;
        const Vec3 d=unit({t.x,t.y,t.z});
        const auto dir=col.a*d.x+col.b*d.y+col.c*d.z;
        t={dir.x,dir.y,dir.z,det<0?-t.w:t.w};
    }
}
void finish_normals(Mesh& m) {
    bool missing=false;
    for(auto& v:m.vertices){
        if(!finite3(v.position)) fail("skinning: nonfinite baked position");
        v.normal=unit(v.normal);
        if(!dot(v.normal,v.normal)) missing=true;
    }
    std::vector<Vec3> sum(missing ? m.vertices.size():0);
    if(missing){
        for(std::size_t k=0;k<m.indices.size();k+=3){
            auto i=m.indices[k],j=m.indices[k+1],l=m.indices[k+2];
            const Vec3 a=m.vertices[i].position;
            const Vec3 cn=cross(unit(m.vertices[j].position-a),unit(m.vertices[l].position-a));
            if(len(cn)<=1e-12) continue;
            const Vec3 n=unit(cn);
            for(auto id:{i,j,l}) if(!dot(m.vertices[id].normal,m.vertices[id].normal))
                sum[id]=sum[id]+n;
        }
    }
    for(std::size_t i=0;i<m.vertices.size();++i){
        auto& v=m.vertices[i];
        if(!dot(v.normal,v.normal)) {
            v.normal=unit(sum[i]);
            if(!dot(v.normal,v.normal)) v.normal={0,1,0}; // No unique face normal.
        }
        tangent_frame(v);
    }
}
void deform(Mesh& m,const MeshMorph* morph,const std::vector<double>& weights,
            const SkinBinding* binding,const std::vector<Mat4>& palette){
    for(std::size_t i=0;i<m.vertices.size();++i){
        auto& v=m.vertices[i];
        if(morph) for(std::size_t j=0;j<morph->targets.size();++j){
            const double w=weights.at(j);
            if(w==0) continue;
            const auto& tgt=morph->targets[j];
            if(!tgt.positions.empty()) v.position=v.position+tgt.positions[i]*w;
            if(!tgt.normals.empty()) v.normal=v.normal+tgt.normals[i]*w;
        }
        if(binding){
            Mat4 blended; blended.m.fill(0);
            const auto& influence=binding->vertices[i];
            double sum=0;
            for(unsigned j=0;j<4;++j){
                const double w=influence.weights[j];
                if(!w) continue;
                const auto& mat=palette.at(influence.joints[j]); sum+=w;
                for(unsigned k=0;k<16;++k) blended.m[k]+=w*mat.m[k];
            }
            if(!(sum>0)) fail("skinning: vertex has no joint weights");
            for(auto& x:blended.m) { x/=sum; if(!std::isfinite(x)) fail("skinning: palette blend overflow"); }
            transform_vertex(v,blended);
        }
    }
    finish_normals(m);
}
bool degenerate(Vec3 a,Vec3 b,Vec3 c) {
    const auto e1=b-a,e2=c-a,e3=c-b;
    const double longest=std::max({len(e1),len(e2),len(e3)});
    if(!std::isfinite(longest)) fail("deformation report: triangle length overflow");
    if(!longest) return true;
    auto scale=[&](Vec3 x){return Vec3{x.x/longest,x.y/longest,x.z/longest};};
    return len(cross(scale(e1),scale(e2)))<=1e-12;
}
} // namespace

Scene bake_pose(const AnimatedAsset& a,const Pose& p){
    validate_asset(a); validate_pose(a,p);
    const auto world=pose_world(a,p);
    const auto& src=a.scene;
    using Key=std::pair<std::size_t,std::size_t>;
    std::map<Key,const SkinBinding*> binding;
    for(const auto& b:a.bindings) binding.emplace(Key{b.node,b.mesh},&b);
    std::vector<const MeshMorph*> morph(src.meshes.size(),nullptr);
    for(const auto& m:a.morphs) morph[m.mesh]=&m;
    std::vector<bool> occupied(src.meshes.size(),false);
    std::size_t vertices_left=vertex_limit,indices_left=index_limit,ops_left=32'000'000;
    for(const auto& m:src.meshes) {spend(m.vertices.size(),vertices_left);spend(m.indices.size(),indices_left);}
    for(std::size_t n=0;n<src.nodes.size();++n) for(auto id:src.nodes[n].meshes){
        if(!morph[id] && !binding.contains({n,id})) occupied[id]=true;
    }
    // Preserve input mesh indices whenever possible, and avoid keeping a full
    // unused original for a single skinned instance. Never mutate src.
    Scene out=src;
    for(std::size_t n=0;n<src.nodes.size();++n){
        out.nodes[n].local=trs_matrix(p.local[n]);
        for(std::size_t slot=0;slot<src.nodes[n].meshes.size();++slot){
            auto id=src.nodes[n].meshes[slot];
            const auto it=binding.find({n,id});
            const auto* b=it==binding.end()?nullptr:it->second;
            if(!morph[id] && !b) continue;
            auto dest=id;
            if(occupied[id]){
                spend(src.meshes[id].vertices.size(),vertices_left);
                spend(src.meshes[id].indices.size(),indices_left);
                dest=out.meshes.size();out.meshes.push_back(src.meshes[id]);
            }
            occupied[id]=true;
            if(morph[id]){
                const auto count=morph[id]->targets.size(), vcount=src.meshes[id].vertices.size();
                if(count && vcount>ops_left/count) fail("skinning: morph evaluation budget exceeded");
                spend(vcount*count,ops_left);
            }
            std::vector<Mat4> palette;
            if(b){
                const auto& s=a.skins[b->skin];
                spend(s.joints.size(),ops_left);
                const auto inverse_mesh=inverse_affine(world[n]);
                palette.reserve(s.joints.size());
                for(std::size_t j=0;j<s.joints.size();++j)
                    palette.push_back(multiply(inverse_mesh,multiply(world[s.joints[j]],s.inverse_bind[j])));
            }
            deform(out.meshes[dest],morph[id],p.morph_weights[n],b,palette);
            out.nodes[n].meshes[slot]=dest;
        }
    }
    validate_scene(out);
    return out;
}

DeformationReport deformation_report(const AnimatedAsset& a,const Scene& baked,double limit){
    if(!std::isfinite(limit)||limit<1) fail("deformation report: stretch limit must be finite and >= 1");
    validate_scene(baked);
    std::optional<Scene> evaluated_rest;
    if(a.morphs.empty() && a.bindings.empty()) validate_asset(a);
    else {
        // glTF default weights need not be zero. Bind space and the scene's
        // default joint pose need not coincide either: measure against what
        // the character actually looks like in the authored rest pose.
        evaluated_rest=bake_pose(a,Pose{a.rest_trs,a.node_morph_weights});
    }
    const Scene& rest=evaluated_rest?*evaluated_rest:a.scene;
    if(rest.nodes.size()!=baked.nodes.size()) fail("deformation report: node count mismatch");
    auto w0=world_transforms(rest),w1=world_transforms(baked);
    DeformationReport report{};
    std::size_t vertex_budget=vertex_limit,index_budget=index_limit;
    for(std::size_t n=0;n<rest.nodes.size();++n){
        const auto& rn=rest.nodes[n]; const auto& bn=baked.nodes[n];
        if(rn.parent!=bn.parent || rn.meshes.size()!=bn.meshes.size()) fail("deformation report: node layout mismatch");
        for(std::size_t k=0;k<rn.meshes.size();++k){
            const auto& rm=rest.meshes[rn.meshes[k]]; const auto& bm=baked.meshes[bn.meshes[k]];
            if(rm.vertices.size()!=bm.vertices.size()||rm.indices!=bm.indices) fail("deformation report: primitive topology mismatch");
            spend(rm.vertices.size(),vertex_budget);spend(rm.indices.size(),index_budget);
            std::vector<Vec3> r(rm.vertices.size()),p(r.size());
            report.vertices+=r.size(); report.triangles+=rm.indices.size()/3;
            for(std::size_t i=0;i<r.size();++i){
                r[i]=transform_point(w0[n],rm.vertices[i].position);
                p[i]=transform_point(w1[n],bm.vertices[i].position);
                const auto d=len(p[i]-r[i]);
                if(!std::isfinite(d)) fail("deformation report: displacement overflow");
                report.max_displacement=std::max(report.max_displacement,d);
            }
            // Undirected topology edges: two incident triangles share one reading.
            std::vector<std::uint64_t> edges;edges.reserve(rm.indices.size());
            for(std::size_t i=0;i<rm.indices.size();i+=3){
                auto u=rm.indices[i],v=rm.indices[i+1],w=rm.indices[i+2];
                if(degenerate(p[u],p[v],p[w])) ++report.degenerate_triangles;
                for(auto [x,y]:{std::pair{u,v},std::pair{v,w},std::pair{w,u}})
                    edges.push_back((std::uint64_t{std::min(x,y)}<<32)|std::max(x,y));
            }
            std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
            for(auto key:edges){
                const auto x=static_cast<std::uint32_t>(key>>32), y=static_cast<std::uint32_t>(key);
                const double l0=len(r[x]-r[y]),l1=len(p[x]-p[y]);
                if(!std::isfinite(l0)||!std::isfinite(l1)) fail("deformation report: edge length overflow");
                if(!l0) continue; // No defined stretch ratio for zero rest length.
                const double ratio=l1/l0;
                if(!std::isfinite(ratio)) fail("deformation report: edge ratio overflow");
                report.max_edge_stretch=std::max(report.max_edge_stretch,ratio);
                report.flagged_edges+=ratio>limit;
            }
        }
    }
    return report;
}
} // namespace meshyni
