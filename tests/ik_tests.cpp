#include "meshyni/rig.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace meshyni;
namespace {
unsigned checks=0;
void check(bool ok,const char* why) {
    ++checks; if(!ok) throw std::runtime_error(why);
}
bool near(double a,double b,double eps=1e-7) {return std::abs(a-b)<=eps;}
double dist(Vec3 a,Vec3 b) {return std::hypot(a.x-b.x,a.y-b.y,a.z-b.z);}
double rot_angle(Vec4 a,Vec4 b) {
    a=quat_normalized(a);b=quat_normalized(b);
    return 2*std::acos(std::clamp(std::abs(a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w),0.,1.))
            *180/std::numbers::pi_v<double>;
}
bool equal(Vec4 a,Vec4 b){return a.x==b.x && a.y==b.y && a.z==b.z && a.w==b.w;}
std::size_t add(AnimatedAsset& a,const char* name,int parent,Transform t={}) {
    std::size_t id=a.rest_trs.size();
    a.scene.nodes.push_back({name,parent,trs_matrix(t),{}});
    a.rest_trs.push_back(t);a.node_morph_weights.emplace_back();
    return id;
}
AnimatedAsset fixture(bool transformed=false) {
    AnimatedAsset a;
    Transform t=transformed ? Transform{{3,-5,2},quat_axis_angle({1,2,-1},.72),{1.3,1.3,1.3}} : Transform{};
    add(a,"body",-1,t);
    add(a,"upper",0,{{0,0,0},transformed ? quat_axis_angle({0,0,1},.28) : Vec4{}, {1,1,1}});
    add(a,"lower",1,{{1,0,0},{0,0,0,1},{1,1,1}});
    add(a,"end",2,{{1,0,0},quat_axis_angle({1,0,0},.35),{1,1,1}});
    add(a,"sibling",0,{{-2,.3,.5},quat_axis_angle({0,1,0},-.1),{1,1,1}});
    return a;
}
Vec3 at(const std::vector<Mat4>& worlds,std::size_t n){return transform_point(worlds.at(n),{});}
template<class F> void rejects(F f,const char* msg) {
    try{f();}catch(const std::exception&){check(true,msg);return;}check(false,msg);
}
void check_solution(const AnimatedAsset& a,const Pose& p,const Pose& initial,
                    const std::vector<std::size_t>& chain,Vec3 target,const IKResult& r) {
    const auto before=pose_world(a,initial), after=pose_world(a,p);
    check(std::isfinite(r.error) && near(r.error,dist(at(after,chain.back()),target)), "residual agrees with independent matrix FK");
    for(std::size_t i=1;i<chain.size();++i){
        auto v=chain[i],u=chain[i-1];
        check(near(dist(at(after,v),at(after,u)),dist(at(before,v),at(before,u))),"world-space lengths preserved");
    }
    check(equal(initial.local[chain.back()].rotation,p.local[chain.back()].rotation), "tip rotation unchanged");
    for(std::size_t i=0;i<p.local.size();++i){
        check(dist(p.local[i].translation,initial.local[i].translation)==0 && dist(p.local[i].scale,initial.local[i].scale)==0,"local nonrotation channels unchanged");
    }
    check(initial.morph_weights==p.morph_weights,"morph channels unchanged");
}
} // namespace

int main() {
    try {
        const std::vector<std::size_t> chain{1,2,3};
        const IKSettings free{32,1e-7,180};
        auto a=fixture(true);auto initial=rest_pose(a);
        Vec3 t=transform_point(pose_world(a,initial)[0],{.55,.85,-.65});
        auto p=initial;auto r=solve_ik(a,p,chain,t,free);
        check(r.reached && r.iterations>=1 && r.iterations<=free.iterations,"reachable transformed-parent target");
        check_solution(a,p,initial,chain,t,r);
        check(equal(p.local[0].rotation,initial.local[0].rotation) && equal(p.local[4].rotation,initial.local[4].rotation),"root ancestor and sibling unchanged");
        check(near(dist(at(pose_world(a,p),4),at(pose_world(a,initial),4)),0),"sibling world unchanged");
        check(solve_ik(a,p,chain,t,free).iterations==0,"already at target consumes no sweeps");
        a=fixture();initial=rest_pose(a);
        for (Vec3 target : {Vec3{.6,0,0},Vec3{0,0,0},Vec3{-2,0,0},Vec3{.45,-.5,1.2}}){
            p=initial;r=solve_ik(a,p,chain,target,free);
            check(r.reached,"singular, antiparallel or out-of-plane target");
            check_solution(a,p,initial,chain,target,r);
        }
        p=initial;r=solve_ik(a,p,chain,{0,5,0},free);
        check(!r.reached && near(r.error,3),"unreachable target stops at chain length");
        check_solution(a,p,initial,chain,{0,5,0},r);
        // Validate constraints relative to a nonidentity rest rotation, not world-space identity.
        a=fixture(true);initial=rest_pose(a);p=initial;
        p.local[1].rotation=quat_mul(initial.local[1].rotation,quat_axis_angle({1,0,0},1.2));
        const auto before=p;t={-5,4,1};
        r=solve_ik(a,p,chain,t,{12,1e-7,22.5});
        check(r.iterations<=12 && !r.reached && rot_angle(a.rest_trs[1].rotation,p.local[1].rotation)<=22.500001 &&
              rot_angle(a.rest_trs[2].rotation,p.local[2].rotation)<=22.500001, "cone constraint bounded about local rest");
        check_solution(a,p,before,chain,t,r);
        p=before;r=solve_ik(a,p,chain,t,{12,1e-7,0});
        check(near(rot_angle(p.local[1].rotation,initial.local[1].rotation),0) &&
              near(rot_angle(p.local[2].rotation,initial.local[2].rotation),0),"zero-angle lock");
        // Exactly coincident joints: no division by zero and remaining useful joints can solve.
        a=fixture();a.rest_trs[2].translation={};a.scene.nodes[2].local=trs_matrix(a.rest_trs[2]);
        initial=rest_pose(a);p=initial;r=solve_ik(a,p,chain,{0,-1,0},free);
        check(r.reached,"zero-length link handled");
        check_solution(a,p,initial,chain,{0,-1,0},r);
        a.rest_trs[3].translation={};a.scene.nodes[3].local=trs_matrix(a.rest_trs[3]);
        p=rest_pose(a);r=solve_ik(a,p,chain,{0,1,0},free);
        check(!r.reached && near(r.error,1),"fully degenerate chain returns finite residual");
        // More than two links, random deterministic radii/directions; no joint stretch.
        a=fixture();add(a,"long tip",3,{{1,0,0},{0,0,0,1},{1,1,1}});
        initial=rest_pose(a);const std::vector<std::size_t> longer{1,2,3,5};
        for(int i=1;i<=28;++i) {
            double d=2.96*i/28,phi=1.12*i,z=std::sin(.37*i)*.9;
            Vec3 target{d*std::sqrt(1-z*z)*std::cos(phi),d*z,d*std::sqrt(1-z*z)*std::sin(phi)};
            p=initial;r=solve_ik(a,p,longer,target,free);
            check(r.reached,"three-link sweep reachable");
            check_solution(a,p,initial,longer,target,r);
        }
        a=fixture();initial=rest_pose(a);p=initial;
        rejects([&]{solve_ik(a,p,{1,3},{},free);},"noncontiguous chain rejected");
        rejects([&]{solve_ik(a,p,{1,2,999},{},free);},"bad index rejected");
        rejects([&]{solve_ik(a,p,{2},{},free);},"too-short chain rejected");
        rejects([&]{solve_ik(a,p,chain,{NAN,0,0},free);},"nonfinite target rejected");
        rejects([&]{solve_ik(a,p,chain,{},{1000000,1e-6,180});},"iteration budget enforced");
        p.local[0].scale={1,2,1};
        rejects([&]{solve_ik(a,p,chain,{},free);},"nonuniform ancestor scale rejected");
        p.local[0].scale={-1,-1,-1};
        rejects([&]{solve_ik(a,p,chain,{},free);},"reflected scale explicitly rejected");
        p=initial;a.scene.nodes[1].local.m[4]=.2;
        rejects([&]{solve_ik(a,p,chain,{},free);},"sheared scene rest rejected");
        check(equal(p.local[1].rotation,initial.local[1].rotation),"error leaves pose unchanged");
        std::cout<<"ik: "<<checks<<" checks passed\n";
        return 0;
    } catch(const std::exception& e){ std::cerr<<e.what()<<'\n';return 1; }
}
