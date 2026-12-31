#include "meshyni/scene.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

using namespace meshyni;
namespace {
unsigned checks=0;
void check(bool ok,const char* name) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("FAIL: ")+name);
}
bool near(Vec3 a,Vec3 b) {
    return std::abs(a.x-b.x)<1e-10 && std::abs(a.y-b.y)<1e-10 && std::abs(a.z-b.z)<1e-10;
}
template<class Fn> void rejects(Fn&& f,const char* name) {
    try { f(); } catch (const std::runtime_error&) { check(true,name); return; }
    check(false,name);
}
Scene fixture() {
    Scene s;
    s.materials.push_back({});
    Mesh mesh{"tri",{{{0,0,0}},{ {1,0,0} },{ {0,1,0} },{ {100,100,100} }},{0,1,2},0};
    mesh.vertices[1].tangent=Vec4{1,0,0,-1};
    s.meshes.push_back(mesh);
    Mat4 rot; // Rotate +90 degrees around +Z.
    rot.m[0]=0; rot.m[1]=1; rot.m[4]=-1; rot.m[5]=0;
    s.nodes={{"child",2,translation({2,0,0}),{0}},
             {"other",-1,translation({1,-3,-2}),{0}},
             {"parent",-1,multiply(translation({4,2,3}),rot),{}}};
    return s;
}
template<class Fn> void invalid(Fn&& update,const char* name) {
    auto s=fixture(); update(s); rejects([&]{validate_scene(s);},name);
}
} // namespace

int main() {
    try {
        const auto s=fixture(); validate_scene(s);
        const auto world=world_transforms(s);
        check(world.size()==3,"node count");
        check(near(transform_point(world[0],{0,0,0}),{4,4,3}),"parent composition order");
        check(near(transform_vector(world[0],{1,0,0}),{0,1,0}),"vectors ignore translation");
        const auto bounds=scene_bounds(s);
        check(near(bounds.min,{1,-3,-2}),"instanced lower bound");
        check(near(bounds.max,{4,5,3}),"instanced upper bound ignores unused vertices");

        validate_scene(Scene{});
        rejects([]{(void)scene_bounds(Scene{});},"empty scene has no drawable bounds");
        auto detached=s; for (auto& n:detached.nodes) n.meshes.clear();
        rejects([&]{(void)scene_bounds(detached);},"detached meshes are not in world bounds");
        invalid([](Scene& q){q.nodes[2].parent=0;},"cycle");
        invalid([](Scene& q){q.nodes[1].parent=1;},"self parent");
        invalid([](Scene& q){q.nodes[0].parent=7;},"past-end parent index");
        invalid([](Scene& q){q.nodes[0].parent=-2;},"negative parent other than root");
        invalid([](Scene& q){q.nodes[0].local.m[3]=0.5;},"non-affine matrix");
        invalid([](Scene& q){q.nodes[0].local.m[4]=NAN;},"nonfinite matrix");
        invalid([](Scene& q){q.nodes[0].local.m[0]=1e308;q.nodes[2].local.m[1]=1e308;},"world matrix overflow");
        invalid([](Scene& q){q.nodes[0].meshes.push_back(999);},"invalid mesh reference");
        invalid([](Scene& q){q.meshes[0].indices={0,1};},"incomplete triangle");
        invalid([](Scene& q){q.meshes[0].indices[1]=4;},"past-end vertex index");
        invalid([](Scene& q){q.meshes[0].vertices[1].normal.x=NAN;},"nonfinite normal");
        invalid([](Scene& q){q.meshes[0].vertices[1].uv.y=INFINITY;},"nonfinite UV");
        invalid([](Scene& q){q.meshes[0].vertices[1].tangent->w=0;},"tangent handedness");
        invalid([](Scene& q){q.meshes[0].vertices[1].tangent->z=NAN;},"nonfinite tangent");
        invalid([](Scene& q){q.meshes[0].material=1;},"past-end material index");
        invalid([](Scene& q){q.materials[0].roughness=-1;},"roughness range");
        invalid([](Scene& q){q.materials[0].base_color.x=NAN;},"nonfinite color");
        invalid([](Scene& q){q.camera.target=q.camera.position;},"zero view vector");
        invalid([](Scene& q){q.camera.up=q.camera.target-q.camera.position;},"collinear camera up");
        invalid([](Scene& q){q.camera.fov_y_degrees=180;},"invalid vertical FOV");
        invalid([](Scene& q){q.light.direction={};},"zero light direction");
        invalid([](Scene& q){q.light.intensity=INFINITY;},"nonfinite intensity");
        invalid([](Scene& q){q.light.color.z=-1;},"negative light color");
        invalid([](Scene& q){
            q.meshes[0].indices.assign(30000,0);
            q.nodes[1].meshes.assign(801,0);
        },"expanded instance budget checked before geometry walk");
        auto wide=s; wide.meshes[0].vertices[0].position.x=1e308; wide.nodes[1].local.m[0]=1e308;
        rejects([&]{(void)scene_bounds(wide);},"coordinate overflow");
        Scene deep; deep.nodes.resize(10000);
        for (int i=0;i<9999;++i) { deep.nodes[i].parent=i+1; deep.nodes[i].local=translation({1,0,0}); }
        check(near(transform_point(world_transforms(deep).front(),{}),{9999,0,0}),"deep forward hierarchy");
        std::cout << "scene: " << checks << " checks passed\n";
    } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
