#include "meshyni/rig.hpp"
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
using namespace meshyni;
namespace {
unsigned checks=0;
void expect(bool yes,const char* what){if(!yes) throw std::runtime_error(what); ++checks;}
void eq(Vec3 x,Vec3 y,const char* what){expect(std::hypot(x.x-y.x,x.y-y.y,x.z-y.z)<1e-9,what);}
template<class T> void rejects(T f,const char* what){
    try{f();}catch(const std::exception&){++checks;return;}throw std::runtime_error(what);
}
Influence blend(unsigned j0,double w0,unsigned j1,double w1){return {{j0,j1,0,0},{w0,w1,0,0}};}
AnimatedAsset fixture(){
    AnimatedAsset a;
    a.scene.materials.emplace_back();a.scene.materials.back().name="clay";
    Mesh m{"panel",{},{0,1,2},0};
    for(auto p:{Vec3{},Vec3{1,0,0},Vec3{0,1,0}})
        m.vertices.push_back({p,{0,0,1},{.25,.5},Vec4{1,0,0,1}});
    a.scene.meshes={m};
    a.scene.nodes={{"skin",-1,translation({3,0,0}),{0}},
                   {"root joint",-1,translation({3,0,0}),{}},
                   {"tip",1,translation({.5,0,0}),{}},
                   {"static",-1,translation({0,3,0}),{0}}};
    for(const auto& n:a.scene.nodes) a.rest_trs.push_back(decompose_trs(n.local));
    a.node_morph_weights.resize(4);
    a.skins.push_back({"s",{1,2},{Mat4{},translation({-.5,0,0})}});
    a.bindings.push_back({0,0,0,{blend(0,1,0,0),blend(1,1,0,0),blend(0,.5,1,.5)}});
    return a;
}
const Mesh& primitive(const Scene& s,std::size_t node){return s.meshes.at(s.nodes.at(node).meshes.at(0));}
void run(){
    auto a=fixture();
    auto p=rest_pose(a);auto baked=bake_pose(a,p); auto r=deformation_report(a,baked);
    expect(r.vertices==6 && r.triangles==2 && !r.flagged_edges && !r.degenerate_triangles,"bind counts");
    expect(r.max_displacement<1e-9 && std::abs(r.max_edge_stretch-1)<1e-9,"bind identity after node transforms and inverse bind");
    expect(baked.meshes.size()==2 && baked.nodes[0].meshes!=baked.nodes[3].meshes,"isolated skinned primitive, shared static original");
    p.local[2].rotation=quat_axis_angle({0,0,1},std::numbers::pi/2);
    baked=bake_pose(a,p);
    eq(primitive(baked,0).vertices[1].position,{.5,.5,0},"joint rotates about its bind pivot");
    eq(primitive(baked,0).vertices[2].position,{-.25,.25,0},"two-joint blend");
    eq(primitive(baked,3).vertices[1].position,{1,0,0},"static instance preserved");
    eq(a.scene.meshes[0].vertices[1].position,{1,0,0},"source not mutated");
    expect(primitive(baked,0).indices==a.scene.meshes[0].indices && primitive(baked,0).vertices[0].uv.x==.25,"topology and UV preserved");
    p.local[0].translation={9,0,0}; baked=bake_pose(a,p);
    eq(transform_point(world_transforms(baked)[0],primitive(baked,0).vertices[1].position),{3.5,.5,0},"inverse mesh current world compensates mesh node move");

    auto m=fixture(); m.morphs={{0,{{{{0,0,0},{1,0,0},{0,0,0}}, {}}},{0}}};
    m.node_morph_weights[0]={0};m.node_morph_weights[3]={0};
    auto mp=rest_pose(m);mp.morph_weights[0]={1};mp.morph_weights[3]={.25};
    mp.local[2].rotation=quat_axis_angle({0,0,1},std::numbers::pi/2);
    auto mixed=bake_pose(m,mp);
    eq(primitive(mixed,0).vertices[1].position,{.5,1.5,0},"morph first then joint");
    eq(primitive(mixed,3).vertices[1].position,{1.25,0,0},"independent per-instance morph weight");

    m.node_morph_weights[0]={.3};m.node_morph_weights[3]={.4};
    const auto resting_morph=bake_pose(m,rest_pose(m));
    const auto mr=deformation_report(m,resting_morph);
    expect(mr.max_displacement<1e-10 && std::abs(mr.max_edge_stretch-1)<1e-9,
           "reference uses authored nonzero default morph weights");

    auto n=fixture(); const double q=std::sqrt(.5);
    for(auto& v:n.scene.meshes[0].vertices){v.normal={q,q,0};v.tangent=Vec4{q,-q,0,1};}
    for(auto& w:n.bindings[0].vertices) w=blend(0,1,0,0);
    auto np=rest_pose(n);np.local[1].scale={-2,1,1};
    auto shaded=bake_pose(n,np);const auto& vn=primitive(shaded,0).vertices[1];
    eq(vn.normal,{-1/std::sqrt(5.),2/std::sqrt(5.),0},"reflected nonuniform inverse-transpose normal");
    expect(vn.tangent && vn.tangent->w==-1,"reflection flips tangent handedness");
    eq({vn.tangent->x,vn.tangent->y,vn.tangent->z},{-2/std::sqrt(5.),-1/std::sqrt(5.),0},"tangent follows forward map");
    auto sr=deformation_report(n,shaded,1.7);
    expect(std::abs(sr.max_edge_stretch-2)<1e-9 && sr.flagged_edges==1 && sr.degenerate_triangles==0,"edge stretch in world space");
    auto invalid=shaded;std::swap(invalid.meshes[0].indices[0],invalid.meshes[0].indices[1]);
    rejects([&]{(void)deformation_report(n,invalid);},"topology mismatch must fail");
    rejects([&]{(void)deformation_report(n,shaded,.5);},"invalid threshold must fail");

    auto d=fixture();for(auto& w:d.bindings[0].vertices) w=blend(0,.5,1,.5);
    for(auto& v:d.scene.meshes[0].vertices) v.normal={};
    auto dp=rest_pose(d);dp.local[2].rotation=quat_axis_angle({0,0,1},std::numbers::pi);
    auto flat=bake_pose(d,dp);const auto dr=deformation_report(d,flat);
    expect(dr.degenerate_triangles==1,"collapsed triangle flagged");
    for(const auto& v:primitive(flat,0).vertices) expect(std::abs(dot(v.normal,v.normal)-1)<1e-8,"degenerate normal finite and normalized");
    dp.local[0].scale={0,1,1};
    rejects([&]{(void)bake_pose(d,dp);},"singular mesh node must fail");

    // Shared diagonal appears in both triangles, but must not double-count.
    AnimatedAsset e; e.scene.materials.emplace_back();e.scene.materials.back().name="clay";auto em=a.scene.meshes[0];
    em.vertices.push_back({{1,1,0},{0,0,1},{},{}});em.indices={0,1,2,1,3,2};
    e.scene.meshes={em};e.scene.nodes={{"quad",-1,Mat4{},{0}}};e.rest_trs.resize(1);e.node_morph_weights.resize(1);
    auto ep=rest_pose(e);ep.local[0].scale={3,3,3};
    auto sc=bake_pose(e,ep);auto er=deformation_report(e,sc,2);
    expect(er.flagged_edges==5 && er.vertices==4 && er.triangles==2 && std::abs(er.max_displacement-std::sqrt(8.))<1e-9,"unique edges and world-space displacement");
}
}
int main(){try{run();std::cout<<"Skinning/deformation: "<<checks<<" checks passed\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
