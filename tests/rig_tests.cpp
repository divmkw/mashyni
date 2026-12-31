#include "meshyni/rig.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace meshyni;
namespace {
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
bool eq(double a,double b,double eps=1e-10){return std::abs(a-b)<=eps*std::max({1.,std::abs(a),std::abs(b)});}
void near(Vec3 a,Vec3 b){check(eq(a.x,b.x)&&eq(a.y,b.y)&&eq(a.z,b.z),"vector mismatch");}
void near(const Mat4& a,const Mat4& b){for(std::size_t i=0;i<16;++i) check(eq(a.m[i],b.m[i]),"matrix mismatch");}
template<class F> void rejects(F f){
    bool rejected=false;try{f();}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"expected rejection");
}
AnimatedAsset fixture(){
    AnimatedAsset a; a.scene.materials.emplace_back();
    Mesh mesh;mesh.vertices.resize(3);mesh.vertices[1].position={1,0,0};mesh.vertices[2].position={0,1,0};
    mesh.indices={0,1,2};a.scene.meshes.push_back(mesh);
    a.scene.nodes.resize(3);a.scene.nodes[0].parent=2;a.scene.nodes[0].local=translation({2,0,0});a.scene.nodes[0].meshes={0};
    a.scene.nodes[1].parent=0;a.scene.nodes[1].local=translation({0,3,0});
    a.scene.nodes[2].local=translation({0,0,5});
    for(const auto& n:a.scene.nodes)a.rest_trs.push_back(decompose_trs(n.local));
    a.skins.push_back({"test",{2,1},{Mat4{},translation({-2,-3,0})}});
    Influence v{{1,0,0,0},{.75,.25,0,0}};
    a.bindings.push_back({0,0,0,{v,v,v}});
    MorphTarget target;target.positions.resize(3);target.positions[1]={.2,0,0};
    a.morphs.push_back({0,{target},{.2}});a.node_morph_weights={{.4},{},{}};
    AnimChannel q; q.node=2;q.path=ChannelPath::Rotation;q.components=4;q.times={.2,.7};
    q.values={0,0,0,1, 0,1,0,0};
    AnimChannel w; w.path=ChannelPath::Weights;w.components=1;w.times={0.,1.};w.values={-.4,1.4};
    a.clips.push_back({"anim",1.,{q,w}});
    return a;
}
void math(){
    constexpr auto pi=std::numbers::pi;
    auto q=quat_axis_angle({0,0,2},pi/2);
    near(quat_rotate(q,{1,0,0}),{0,1,0});
    auto neg=Vec4{-q.x,-q.y,-q.z,-q.w};
    near(quat_rotate(quat_slerp(q,neg,.5),{1,0,0}),{0,1,0});
    near(quat_rotate(quat_slerp(Vec4{},quat_axis_angle({0,1,0},-3*pi/2),.5),{1,0,0}),
        {std::sqrt(.5),0,-std::sqrt(.5)});
    auto rx=quat_axis_angle({1,0,0},pi/2);
    near(quat_rotate(quat_mul(rx,q),{1,0,0}),{0,0,1});
    near(quat_rotate(quat_conjugate(q),{0,1,0}),{1,0,0});
    for(auto a:{Vec3{1,0,0},Vec3{0,1,0},Vec3{0,0,1},Vec3{1,2,-3}}){
        for(auto angle:{0.,pi/2,pi-.00000001,pi,pi+.00000001}){
            for(auto scale:{Vec3{2,3,4},Vec3{2,-3,4},Vec3{-2,3,-4},Vec3{-.01,-10,-23}}){
                auto m=trs_matrix({{3,-2,8},quat_axis_angle(a,angle),scale});
                near(trs_matrix(decompose_trs(m)),m);
                near(multiply(inverse_affine(m),m),Mat4{});near(multiply(m,inverse_affine(m)),Mat4{});
            }
        }
    }
    Mat4 shear;shear.m[4]=.3;shear.m[8]=.4;shear.m[12]=10;shear.m[13]=2;
    rejects([&]{(void)decompose_trs(shear);});near(multiply(inverse_affine(shear),shear),Mat4{});
    Mat4 singular;singular.m[0]=0;rejects([&]{(void)inverse_affine(singular);});rejects([&]{(void)decompose_trs(singular);});
    Mat4 proj;proj.m[3]=.01;rejects([&]{(void)inverse_affine(proj);});
    rejects([]{(void)quat_normalized({0,0,0,0});});rejects([]{(void)quat_axis_angle({},1);});
    auto huge=quat_normalized({1e300,0,1e300,0});check(eq(huge.x,std::sqrt(.5)),"unstable quaternion normalization");
}
void asset(){
    auto a=fixture();auto p=rest_pose(a);check(p.morph_weights[0][0]==.4,"node override lost");validate_pose(a,p);
    auto w=pose_world(a,p);near(transform_point(w[1],{}),{2,3,5});
    p.local[2].rotation=quat_axis_angle({0,0,1},std::numbers::pi/2);
    w=pose_world(a,p);near(transform_point(w[1],{}),{-3,2,5});
    auto test=[&](auto mutate){auto b=a;mutate(b);rejects([&]{validate_asset(b);});};
    test([](auto& b){b.rest_trs.pop_back();});test([](auto& b){b.scene.nodes[2].parent=1;});
    test([](auto& b){b.scene.nodes[2].parent=15;});test([](auto& b){b.rest_trs[0].translation.x+=.1;});
    test([](auto& b){b.skins[0].joints[1]=2;});test([](auto& b){b.skins[0].inverse_bind.pop_back();});
    test([](auto& b){b.skins[0].inverse_bind[0].m[5]=0.;});test([](auto& b){b.bindings.push_back(b.bindings.front());});
    test([](auto& b){b.bindings[0].node=1;});test([](auto& b){b.bindings[0].vertices.pop_back();});
    test([](auto& b){b.bindings[0].vertices[0].weights[1]=-.1;});
    test([](auto& b){b.bindings[0].vertices[0].weights[1]=.24;});
    test([](auto& b){b.bindings[0].vertices[0].joints[3]=2;});
    test([](auto& b){b.morphs[0].targets[0].positions.pop_back();});
    test([](auto& b){b.node_morph_weights[0].clear();});test([](auto& b){b.node_morph_weights[1]={0};});
    test([](auto& b){b.clips[0].channels[0].times[1]=.2;});test([](auto& b){b.clips[0].duration=.5;});
    test([](auto& b){b.clips[0].channels[0].values[3]=1.1;});
    test([](auto& b){b.clips[0].channels[1].values[1]=std::numeric_limits<double>::infinity();});
    test([](auto& b){b.clips[0].channels[1].components=8;});
    test([](auto& b){b.clips[0].channels.push_back(b.clips[0].channels.back());});
    auto cubic=a;auto& ch=cubic.clips[0].channels[0];ch.interpolation=Interpolation::CubicSpline;
    ch.times={0};ch.values={1,2,3,4, 0,0,0,1, -1,6,4,0};
    validate_asset(cubic);ch.values[3]=std::numeric_limits<double>::quiet_NaN();rejects([&]{validate_asset(cubic);});
    auto bad_pose=p;bad_pose.local.pop_back();rejects([&]{validate_pose(a,bad_pose);});
    bad_pose=p;bad_pose.local[1].rotation={1,1,1,1};rejects([&]{validate_pose(a,bad_pose);});
    bad_pose=p;bad_pose.morph_weights[0]={};rejects([&]{(void)pose_world(a,bad_pose);});
    AnimatedAsset empty;check(rest_pose(empty).local.empty(),"empty rig");
}
}
int main(){try{math();asset();std::cout<<"P3 rig math/affine/asset/pose checks passed\n";return 0;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
