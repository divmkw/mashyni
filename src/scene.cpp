#include "meshyni/scene.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace meshyni {
namespace {
bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
bool unit_interval(double v) { return v >= 0 && v <= 1; }
bool valid_matrix(const Mat4& t) {
    return std::all_of(t.m.begin(), t.m.end(), [](double x) { return std::isfinite(x); })
        && t.m[3]==0 && t.m[7]==0 && t.m[11]==0 && t.m[15]==1;
}
[[noreturn]] void bad(const std::string& field) {
    throw std::runtime_error("invalid scene: " + field);
}
Vec3 unit(Vec3 v, const char* field) {
    if (!finite(v)) bad(field);
    const double scale = std::max({std::abs(v.x),std::abs(v.y),std::abs(v.z)});
    if (scale == 0) bad(field);
    v = {v.x/scale, v.y/scale, v.z/scale};
    return v * (1/std::sqrt(dot(v,v)));
}
void validate_contents(const Scene& s) {
    for (std::size_t i=0; i<s.materials.size(); ++i) {
        const auto& m=s.materials[i];
        if (!unit_interval(m.base_color.x) || !unit_interval(m.base_color.y)
            || !unit_interval(m.base_color.z) || !unit_interval(m.roughness)
            || !unit_interval(m.metallic) || !unit_interval(m.anisotropy)) bad("material["+std::to_string(i)+"] color or factor");
        if(m.optical_model<0 || m.optical_model>2 || !(m.ior>=1.0 && m.ior<=3.0)
            || !(m.tissue_thickness_mm>=0 && m.tissue_thickness_mm<=100)
            || !unit_interval(m.tissue_transmission) || !unit_interval(m.melanin) || !unit_interval(m.hemoglobin))
            bad("material["+std::to_string(i)+"] optical parameters");
    }
    for (std::size_t i=0; i<s.meshes.size(); ++i) {
        const auto& m=s.meshes[i];
        const auto field="mesh["+std::to_string(i)+"] ";
        if (m.material>=s.materials.size()) bad(field+"material index");
        if (m.indices.empty() || m.indices.size()%3!=0) bad(field+"triangle index count");
        for (const auto& v:m.vertices) {
            if (!finite(v.position) || !finite(v.normal)
                || !std::isfinite(v.uv.x) || !std::isfinite(v.uv.y)) bad(field+"vertex attributes");
            if (v.tangent) {
                const auto t=*v.tangent;
                if (!finite({t.x,t.y,t.z}) || (t.w!=1 && t.w!=-1)) bad(field+"tangent");
            }
        }
        for (const auto index:m.indices) if (index>=m.vertices.size()) bad(field+"vertex index");
    }
    // A tiny scene can instance the same mesh millions of times. Bound expanded
    // work before any consumer walks triangles; avoid count overflow by subtracting.
    std::size_t remaining=24'000'000; // 8 million instanced triangles, not bytes
    for (std::size_t i=0; i<s.nodes.size(); ++i) {
        for (auto mesh:s.nodes[i].meshes) {
            if (mesh>=s.meshes.size()) bad("node["+std::to_string(i)+"] mesh index");
            const auto count=s.meshes[mesh].indices.size();
            if (count>remaining) bad("expanded triangle budget exceeds 8000000");
            remaining-=count;
        }
    }
    auto forward=unit(s.camera.target-s.camera.position,"camera position/target");
    auto up=unit(s.camera.up,"camera up");
    const auto right=cross(forward,up);
    if (dot(right,right)<=1e-24) bad("camera up parallel to view");
    if (!(s.camera.fov_y_degrees>0 && s.camera.fov_y_degrees<180)) bad("camera vertical FOV");
    const auto validate_light=[](const Light& l) {
        (void)unit(l.direction,"light direction");
        const auto c=l.color;
        if (!finite(c) || c.x<0 || c.y<0 || c.z<0) bad("light color");
        if (!std::isfinite(l.intensity) || l.intensity<0) bad("light intensity");
        if (!std::isfinite(l.angular_radius_degrees) || l.angular_radius_degrees<0 || l.angular_radius_degrees>90.) bad("light angular radius (degrees, 0..90)");
    };
    validate_light(s.light);
    if(s.additional_lights.size()>max_additional_lights) bad("too many additional lights (max 2)");
    for(std::size_t i=0;i<s.additional_lights.size();++i) {
        const auto& e=s.additional_lights[i];
        const auto valid_char=[](char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-';};
        if(e.id.empty()||e.id.size()>64||e.id=="key"||!std::all_of(e.id.begin(),e.id.end(),valid_char))
            bad("invalid or reserved additional light ID");
        for(std::size_t j=0;j<i;++j) if(e.id==s.additional_lights[j].id) bad("duplicate additional light ID");
        validate_light(e.light);
    }
}
} // namespace

Mat4 multiply(const Mat4& lhs,const Mat4& rhs) {
    Mat4 result;
    for (std::size_t col=0;col<4;++col) {
        for (std::size_t row=0;row<4;++row) {
            double x=0;
            for (std::size_t k=0;k<4;++k) x+=lhs.m[4*k+row]*rhs.m[4*col+k];
            result.m[4*col+row]=x;
        }
    }
    return result;
}
Mat4 translation(Vec3 delta) {
    Mat4 result;
    result.m[12]=delta.x; result.m[13]=delta.y; result.m[14]=delta.z;
    return result;
}
Vec3 transform_vector(const Mat4& t,Vec3 v) {
    return {t.m[0]*v.x+t.m[4]*v.y+t.m[8]*v.z,
            t.m[1]*v.x+t.m[5]*v.y+t.m[9]*v.z,
            t.m[2]*v.x+t.m[6]*v.y+t.m[10]*v.z};
}
Vec3 transform_point(const Mat4& t,Vec3 v) {
    return transform_vector(t,v)+Vec3{t.m[12],t.m[13],t.m[14]};
}

std::vector<Mat4> world_transforms(const Scene& s) {
    // Iterative parent walk: O(node count), bounded stack, works with forward references.
    const auto n=s.nodes.size();
    std::vector<Mat4> world(n);
    std::vector<unsigned char> state(n,0); // unseen / visiting / resolved
    std::vector<std::size_t> chain;
    for (std::size_t i=0;i<n;++i) {
        if (state[i]==2) continue;
        std::size_t j=i;
        while (true) {
            if (state[j]==2) break;
            if (state[j]==1) bad("parent cycle at node["+std::to_string(j)+"]");
            const auto& node=s.nodes[j];
            if (!valid_matrix(node.local)) bad("node["+std::to_string(j)+"] local transform");
            state[j]=1;
            chain.push_back(j);
            if (node.parent==-1) break;
            if (node.parent<0 || static_cast<std::size_t>(node.parent)>=n)
                bad("node["+std::to_string(j)+"] parent index");
            j=static_cast<std::size_t>(node.parent);
        }
        while (!chain.empty()) {
            const auto id=chain.back();
            chain.pop_back();
            const auto& node=s.nodes[id];
            world[id]=node.parent==-1 ? node.local : multiply(world[static_cast<std::size_t>(node.parent)],node.local);
            if (!valid_matrix(world[id])) bad("node["+std::to_string(id)+"] world transform overflow");
            state[id]=2;
        }
    }
    return world;
}

void validate_scene(const Scene& s) {
    validate_contents(s);
    (void)world_transforms(s);
}
Bounds scene_bounds(const Scene& s) {
    validate_contents(s);
    const auto world=world_transforms(s);
    const auto inf=std::numeric_limits<double>::infinity();
    Bounds b{{inf,inf,inf},{-inf,-inf,-inf}};
    bool any=false;
    for (std::size_t n=0;n<s.nodes.size();++n) {
        for (auto mid:s.nodes[n].meshes) {
            const auto& mesh=s.meshes[mid];
            for (auto idx:mesh.indices) {
                const auto p=transform_point(world[n],mesh.vertices[idx].position);
                if (!finite(p)) bad("world-space vertex overflow");
                b.min={std::min(b.min.x,p.x),std::min(b.min.y,p.y),std::min(b.min.z,p.z)};
                b.max={std::max(b.max.x,p.x),std::max(b.max.y,p.y),std::max(b.max.z,p.z)};
                any=true;
            }
        }
    }
    if (!any) bad("no instantiated triangles for bounds");
    return b;
}
} // namespace meshyni
