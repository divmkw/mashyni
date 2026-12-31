#include "meshyni/rig.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

using namespace meshyni;
namespace {
int checks = 0;
void near(double x, double y, const char* message) {
    ++checks;
    if (!std::isfinite(x) || std::abs(x-y) > 1e-9)
        throw std::runtime_error(std::string(message) + ": got " + std::to_string(x) + ", wanted " + std::to_string(y));
}
template<class F> void rejects(F f, const char* message) {
    ++checks;
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error(std::string("unexpected acceptance: ") + message);
}
AnimatedAsset fixture() {
    AnimatedAsset a;
    a.scene.materials.emplace_back();
    Mesh mesh;
    mesh.name = "triangle";
    mesh.vertices.resize(3);
    mesh.vertices[1].position = {1,0,0};
    mesh.vertices[2].position = {0,1,0};
    for (auto& v:mesh.vertices) v.normal = {0,0,1};
    mesh.indices = {0,1,2};
    a.scene.meshes.push_back(mesh);
    a.scene.nodes = {{"face",-1,{}, {0}}, {"untouched-child",0,{}, {}}};
    a.rest_trs.resize(2);
    a.rest_trs[1].translation = {9,8,7};
    a.scene.nodes[1].local = trs_matrix(a.rest_trs[1]);
    MorphTarget nose,cheek;
    nose.positions = {{0,0,1},{0,0,0},{0,0,0}};
    cheek.positions = {{0,0,0},{0,0,1},{0,0,0}};
    a.morphs.push_back({0,{nose,cheek},{0.1,0.2}});
    a.node_morph_weights = {{0.4,0.5},{}};
    return a;
}
AnimChannel track(ChannelPath p, Interpolation i, std::size_t n, std::vector<double> t, std::vector<double> v) {
    return {0,p,i,n,std::move(t),std::move(v)};
}
void tracks_and_time() {
    auto a = fixture();
    const double s = std::sqrt(3.0)/2;
    a.clips.push_back({"different key times",4,{
        track(ChannelPath::Translation,Interpolation::Linear,3,{0,1,4},{0,0,0, 6,3,2, 12,6,8}),
        track(ChannelPath::Scale,Interpolation::Step,3,{1,2,3},{1,2,3, 3,4,5, 6,7,8}),
        track(ChannelPath::Rotation,Interpolation::Linear,4,{0,4},{0,0,0,1, 0,0,-s,-0.5}),
        track(ChannelPath::Weights,Interpolation::Linear,2,{1,3},{0.2,0.5, 1.0,-0.5})}});
    const auto at = [&](double t,bool loop=false){return sample_clip(a,0,t,loop);};
    auto p = at(1.0);
    near(p.local[0].translation.x,6,"exact interior translation");
    near(p.local[0].rotation.z,std::sin(std::numbers::pi/12),"shortest path slerp at quarter, z");
    near(p.local[0].rotation.w,std::cos(std::numbers::pi/12),"shortest path slerp at quarter, w");
    near(p.local[1].translation.x,9,"untargeted rest translation");
    near(p.local[1].scale.z,1,"untargeted rest scale");
    near(at(1.999).local[0].scale.x,1,"STEP left held");
    near(at(2).local[0].scale.x,3,"STEP exact boundary");
    near(at(-3).local[0].scale.z,3,"clamp before channel starts");
    near(at(20).local[0].scale.z,8,"clamp after channel ends");
    near(at(2.5).local[0].translation.z,5,"nonuniform linear key duration");
    near(at(2).morph_weights[0][0],0.6,"linear morph 0");
    near(at(2).morph_weights[0][1],0,"linear morph 1");
    near(at(-10).morph_weights[0][0],0.2,"first weight held before channel starts");
    near(at(999).morph_weights[0][1],-0.5,"negative morph kept after end");
    near(at(4,false).local[0].translation.x,12,"closed clamp endpoint");
    near(at(4,true).local[0].translation.x,0,"half-open loop endpoint");
    near(at(-8,true).local[0].translation.x,0,"exact negative loop endpoint");
    near(at(9,true).local[0].translation.x,6,"positive multi-loop offset");
    near(at(-1,true).local[0].translation.x,10,"negative loop offset");
    near(a.rest_trs[0].translation.x,0,"source asset unchanged");
    near(a.node_morph_weights[0][0],0.4,"source weights unchanged");
}
void cubic_tracks() {
    auto a = fixture();
    a.clips.push_back({"Hermite",4,{
        track(ChannelPath::Translation,Interpolation::CubicSpline,3,{1,4},{
            0,0,0, 0,0,0, 2,0,0,    0,0,0, 0,3,0, 0,0,0}),
        track(ChannelPath::Weights,Interpolation::CubicSpline,2,{0,4},{
            0,0, 0,0, 0,2,    1,0, 1,0, 0,0}),
        track(ChannelPath::Rotation,Interpolation::CubicSpline,4,{0,4},{
            0,0,0,0, 0,0,0,1, 0.5,0,0,0,    0,0,0,0, 0,0,1,0, 0,0,0,0})}});
    auto f = [&](double t){return sample_clip(a,0,t);};
    near(f(-5).local[0].translation.x,0,"cubic first value is not incoming tangent");
    near(f(2.5).local[0].translation.x,0.75,"outgoing tangent scaled by segment duration of three");
    near(f(2.5).local[0].translation.y,1.5,"cubic y value");
    near(f(2).morph_weights[0][0],0,"incoming tangent sign and duration");
    near(f(2).morph_weights[0][1],1,"outgoing morph tangent");
    const auto q=f(2).local[0].rotation;
    near(q.x,1.0/3,"normalized cubic quaternion tangent");
    near(q.z,2.0/3,"normalized cubic quaternion key");
    near(q.w,2.0/3,"normalized cubic quaternion key w");
    near(f(4).local[0].translation.y,3,"cubic last value not outgoing tangent");

    // glTF cubic must NOT flip the sign of the last key; verify a signed
    // interpolation which takes the authored long arc rather than shortest arc.
    auto& rot = a.clips[0].channels.back();
    rot.values = {0,0,0,0, 0,0,0,1, 0,0,0,0,
                  0,0,0,0, 0,0,-std::sqrt(0.75),-0.5, 0,0,0,0};
    near(f(2).local[0].rotation.z,-std::sqrt(0.75),"cubic quaternion sign preserved");
}
void one_key_and_validation() {
    auto a=fixture();
    a.clips.push_back({"still",0,{track(ChannelPath::Translation,Interpolation::Linear,3,{0},{1,2,3})}});
    auto p=sample_clip(a,0,123456,true);
    near(p.local[0].translation.z,3,"static zero-duration loop");
    near(p.morph_weights[0][1],0.5,"unkeyed node weights preserved");
    rejects([&]{(void)sample_clip(a,4,0);},"clip index");
    for (double t:{std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()})
        rejects([&]{(void)sample_clip(a,0,t);},"nonfinite sample");
    auto bad = a;
    bad.clips[0].duration = -1;
    rejects([&]{(void)sample_clip(bad,0,0);},"negative duration");
    bad=a;
    auto& c=bad.clips[0].channels[0];
    c.times={0,0}; c.values={0,0,1,1,0,0};
    rejects([&]{(void)sample_clip(bad,0,0);},"duplicate sample time");
    bad=a;
    bad.clips[0].channels[0].values.pop_back();
    rejects([&]{(void)sample_clip(bad,0,0);},"truncated values");
    bad=a;
    bad.clips[0].channels[0].values[0]=std::numeric_limits<double>::quiet_NaN();
    rejects([&]{(void)sample_clip(bad,0,0);},"nonfinite values");
    bad=a; bad.clips[0].channels[0].node=200;
    rejects([&]{(void)sample_clip(bad,0,0);},"bad track node");
}
} // namespace
int main() {
    try { tracks_and_time(); cubic_tracks(); one_key_and_validation(); }
    catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    std::cout << "animation: " << checks << " timestamp, interpolation, rest-pose and error checks passed\n";
}
