#include "meshyni/rt_scene.hpp"
#include "meshyni/rt_trace_shared.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace meshyni;
using namespace meshyni::rt;
namespace {
void check(bool b,const char* why) { if(!b) throw std::runtime_error(why); }
template<class F> void rejects(F f) {
    try { f(); } catch(const std::runtime_error&) { return; }
    throw std::runtime_error("accepted malformed identity array");
}
Triangle plane(float z,int material) {
    Triangle t{};
    t.p[0]={-1,-1,z}; t.p[1]={1,-1,z}; t.p[2]={0,1,z}; t.material=material;
    for(auto& n:t.n)n={0,0,1};
    return t;
}
const Ray ray{{0,0,0},{0,0,1}};
BvhNode leaf(int first,float z=1) {return {{-1,-1,z},{1,1,z},-1,-1,first,1};}
PackedScene mixed() {
    PackedScene s;
    s.materials.resize(2); s.materials[0].optical_model=2; s.materials[0].ior=1.5f;
    s.triangles={plane(1,1),plane(1,0)};
    // IDs intentionally oppose first/packed order; normals and UVs distinguish owners.
    s.triangles[1].uv[0]={.3f,.4f};
    std::swap(s.triangles[1].p[0],s.triangles[1].p[1]);
    s.nodes={{{-1,-1,1},{1,1,1},1,2,0,0},leaf(0),leaf(1)};
    s.source_ids={7,3}; return s;
}
void edges_and_bounds() {
    auto s=mixed();validate_source_ids(s);
    const float near=std::nextafter(1.f,0.f);
    const float far=std::nextafter(1.f,2.f);
    for(int traversal:{0,1}) {
        auto v=s.view();RayHit h{};
        // Opposite winding, exact same hit t, both leaf boxes have near==t.
        for(F3 origin:{F3{0,0,0},F3{0,-1,0},F3{-1,-1,0}}) {
            check(trace_intersect(v,{origin,ray.direction},far,h,false,traversal) &&
                  h.triangle==1 && h.t==1,"exact tie failed on interior/edge/vertex");
        }
        check(trace_intersect(v,ray,far,h,true,traversal) && h.triangle==0,"binary any-hit identity changed");
        check(!trace_intersect(v,ray,1,h,false,traversal) &&
              !trace_intersect(v,ray,near,h,true,traversal),"inclusive ray endpoint");
        check(!trace_intersect(v,ray,std::numeric_limits<float>::quiet_NaN(),h,false,traversal),
              "NaN tmax accepted");
        // A canonical clear surface first by source ID must not be rejected
        // by a traversal-first opaque hit at the exact same boundary.
        const float trans=trace_light_visibility(v,ray.origin,ray.direction,traversal);
        check(trans>.9f && trans<1.f,"unordered opaque shadow masked canonical glass owner");
        std::swap(s.source_ids[0],s.source_ids[1]);
        check(trace_light_visibility(s.view(),ray.origin,ray.direction,traversal)==0.f,
              "canonical opaque owner was transparent");
        std::swap(s.source_ids[0],s.source_ids[1]);
        // Nearest distance wins even if only one ULP nearer than a lower-ID surface.
        s.triangles[0]=plane(near,1);s.nodes[1]=leaf(0,near);s.nodes[0].lo.z=near;
        check(trace_intersect(s.view(),ray,far,h,false,traversal)&&h.triangle==0&&h.t==near,"grouped near-but-not-equal t");
        s.triangles[0]=plane(1,1);s.nodes[1]=leaf(0);s.nodes[0].lo.z=1;
        auto old=s;old.source_ids.clear();
        check(trace_intersect(old.view(),ray,far,h,false,traversal)&&h.triangle==0,"legacy unexpectedly canonical");
        check(trace_light_visibility(old.view(),ray.origin,ray.direction,traversal)==0.f,"legacy shadow changed");
        std::swap(s.nodes[0].left,s.nodes[0].right);
        check(trace_intersect(s.view(),ray,far,h,false,traversal)&&h.triangle==1,"tree order changed canonical ownership");
        std::swap(s.nodes[0].left,s.nodes[0].right);
    }
    s.source_ids.pop_back();rejects([&]{(void)s.view();});rejects([&]{validate_source_ids(s);});
    s.source_ids={7,7};rejects([&]{validate_source_ids(s);});
    s.source_ids={0,1'000'000};rejects([&]{validate_source_ids(s);});
}
void expanded_order_and_repack() {
    Scene scene;scene.materials.emplace_back();scene.meshes.emplace_back();auto& mesh=scene.meshes[0];
    for(unsigned i=0;i<64;++i) {
        const unsigned base=unsigned(mesh.vertices.size());double x=i==63?128:double(i%9);
        const auto o=Vec3{x,double(i/9),0};
        for(const Vec3 d:std::array<Vec3,3>{{{0,0,0},{.75,0,0},{0,.75,0}}})
            mesh.vertices.push_back({i==1||i==33?o:o+d,{0,0,1},{double(i),0}});
        mesh.indices.insert(mesh.indices.end(),{base,base+1,base+2});
    }
    scene.nodes.push_back({"first",-1,Mat4{}, {0}});
    Mat4 mirrored{};mirrored.m[0]=-1;mirrored.m[12]=300;
    scene.nodes.push_back({"mirrored instance",-1,mirrored, {0}});
    const auto m=pack_scene(scene,BvhBuildMode::canonical_median),s=pack_scene(scene,BvhBuildMode::canonical_sah12);
    check(pack_scene(scene,BvhBuildMode::sah12).source_ids.empty(),"allocated sidecar for legacy mode");
    check(m.source_ids.size()==124&&s.source_ids.size()==124&&m.source_ids!=s.source_ids,"fixture must reorder trees differently");
    auto sorted=m.source_ids, expected=s.source_ids;
    std::sort(sorted.begin(),sorted.end());std::sort(expected.begin(),expected.end());check(sorted==expected,"builder lost an identity");
    for(const auto* p:{&m,&s}) {
        validate_source_ids(*p);auto view=p->view();
        for(unsigned i=0;i<p->triangles.size();++i) {
            const auto& tr=p->triangles[i];const unsigned tag=unsigned(tr.uv[0].x);
            const bool second=tr.p[0].x>150;
            check(tag!=1 && tag!=33 && p->source_ids[i]==tag+(second?64:0),"incorrect pre-degenerate flattened source identity");
            const F3 point=(tr.p[0]+tr.p[1]+tr.p[2])*(1.f/3.f);RayHit h{};
            for(int trav:{0,1})check(trace_intersect(view,{{point.x,point.y,1},{0,0,-1}},2,h,false,trav) &&
                view.source_ids[h.triangle]==p->source_ids[i],"permutation misaligned source and geometry");
        }
    }
}
}
int main(){try{edges_and_bounds();expanded_order_and_repack();
    std::cout<<"canonical exact ties, exclusive limits, mixed visibility, mirrored instances and ID validation: PASS\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
