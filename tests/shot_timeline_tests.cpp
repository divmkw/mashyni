#include "meshyni/shot_timeline.hpp"
#include "meshyni/character_rig.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/capabilities.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <string>
#include <functional>

namespace {
using namespace meshyni;
using namespace meshyni::shot_timeline;
using J=nlohmann::json;
namespace fs=std::filesystem;
void require(bool condition,const char* m){if(!condition)throw std::runtime_error(m);}
bool near(double a,double b,double eps=1e-9){return std::abs(a-b)<=eps;}
template<class F>void rejects(F f,const char* desc){
    bool yes=false;try{f();}catch(const std::exception&){yes=true;}require(yes,desc);
}
struct Scratch{
    fs::path path;
    Scratch(){auto s=(fs::temp_directory_path()/"meshyni-timeline-XXXXXX").string();
        auto dir=::mkdtemp(s.data());require(dir!=nullptr,"scratch create failed");path=dir;}
    ~Scratch(){std::error_code ec;fs::remove_all(path,ec);}
};
void write(const fs::path& path,const J& j){std::ofstream out(path);out<<j.dump();require(bool(out),"write test frame manifest");}
Scene fixture(){
    Scene s;
    Material m;m.name="paper";m.base_color={.5,.6,.7};s.materials={m};
    s.meshes.push_back({"tri",{{{0,0,0},{0,0,1},{0,0}},{{1,0,0},{0,0,1},{1,0}},{{0,1,0},{0,0,1},{0,1}}},{0,1,2},0});
    Node n;n.name="prop";n.meshes={0};s.nodes={n};s.camera.position={0,1,4};s.camera.target={0,1,0};
    return s;
}
AnimatedAsset rig(){
    AnimatedAsset a;a.scene=fixture();Node joint;joint.name="joint";a.scene.nodes.push_back(joint);
    a.rest_trs.resize(2);
    a.node_morph_weights={{0},{}};
    a.skins.push_back({"skin",{1},{Mat4{}}});
    Influence w;w.joints={0,0,0,0};w.weights={1,0,0,0};a.bindings.push_back({0,0,0,{w,w,w}});
    MorphTarget shape;shape.positions={{0,0,0},{1,0,0},{0,0,0}};
    a.morphs.push_back({0,{shape},{0}});
    Clip c;c.name="Walk";c.duration=2;AnimChannel ch;ch.node=1;ch.path=ChannelPath::Translation;ch.times={0,2};ch.values={0,0,0,0,2,0};c.channels={ch};
    a.clips={c};validate_asset(a);return a;
}
J key(std::uint32_t f,J v){return {{"frame",f},{"value",std::move(v)}};}
J handles(std::uint32_t f,J v,J in,J out){return {{"frame",f},{"value",v},{"in",in},{"out",out}};}
J track(std::string target,J id,const char* type,J keys){
    J j={{"target",target},{"interpolation",type},{"keys",keys}};
    if(!id.is_null())j["node"]=id;
    return j;
}
J timeline(J tracks){return {{"schema",schema},{"fps",4},{"frames",9},{"tracks",tracks}};}
void static_contract(){
    J tracks=J::array({
        track("node.translation","prop","linear",J::array({key(0,{0,0,0}),key(8,{2,0,0})})),
        track("node.rotation",0,"linear",J::array({key(0,{0,0,0,1}),key(8,{0,0,1,0})})),
        track("node.scale",0,"step",J::array({key(0,{1,1,1}),key(6,{2,2,2})})),
        track("camera.target",nullptr,"cubic",J::array({handles(0,{0,1,0},{0,0,0},{0,0,0}),handles(8,{4,1,0},{0,0,0},{0,0,0})})),
        track("camera.position",nullptr,"bezier",J::array({handles(0,{0,1,4},{0,1,4},{0,5,4}),handles(8,{4,1,4},{4,5,4},{4,1,4})})),
        track("camera.fov_y_degrees",nullptr,"linear",J::array({key(2,40),key(6,60)}))
    });
    auto t=timeline(tracks);auto p=make_project(fixture(),parse_timeline(t));
    auto s=evaluate_frame(p,4);require(near(frame_seconds(p.timeline,4),1),"frame seconds");
    auto tr=decompose_trs(s.nodes[0].local);
    require(near(tr.translation.x,1)&&near(tr.scale.x,1),"linear translation and held scale");
    auto axis=transform_vector(s.nodes[0].local,{1,0,0});
    require(near(axis.x,0)&&near(axis.y,1),"short arc 90deg quaternion");
    require(near(s.camera.position.y,4)&&near(s.camera.position.x,2),"Bezier curved camera path");
    require(near(s.camera.fov_y_degrees,50),"linear camera fov");
    require(near(evaluate_frame(p,2).camera.target.x,.625),"cubic Hermite interpolation");
    require(near(evaluate_frame(p,0).camera.fov_y_degrees,40)&&near(evaluate_frame(p,8).camera.fov_y_degrees,60),"endpoint holds");
    require(near(decompose_trs(evaluate_frame(p,6).nodes[0].local).scale.x,2),"step exact key");
    require(near(evaluate_frame(p,4).camera.position.y,4)&&near(base_scene(p).camera.position.y,1),"backward seek / immutable source");
    require(!evaluate_pose(p,0),"static project incorrectly returned rig");
    rejects([&]{evaluate_frame(p,9);},"out-of-bounds frame accepted");
    // Quaternion Bezier controls must be actual rotations; antipodal equivalent
    // keys must not collapse or manufacture a spin.
    auto q=timeline(J::array({track("node.rotation",0,"bezier",J::array({
        handles(0,{0,0,0,1},{0,0,0,1},{0,0,0,-1}),
        handles(8,{0,0,0,-1},{0,0,0,1},{0,0,0,-1})}))}));
    require(near(transform_vector(evaluate_frame(make_project(fixture(),parse_timeline(q)),4).nodes[0].local,{1,0,0}).x,1),"spherical Bezier antipodal equivalence");
}
void continuity_contract(){
    // Authored equal nonzero slopes on both sides of the middle key. This
    // sample walks every frame and gives a one-sided discrete derivative check.
    auto t=timeline(J::array({
        track("node.translation",0,"cubic",J::array({
            handles(0,{0,0,0},{.05,0,0},{.05,0,0}),
            handles(60,{3,0,0},{.05,0,0},{.05,0,0}),
            handles(120,{6,0,0},{.05,0,0},{.05,0,0})})),
        track("node.rotation",0,"linear",J::array({
            key(0,{0,0,0,1}),key(60,{0,0,0,-1}),key(120,{0,0,0,1})}))
    }));
    t["fps"]=60;t["frames"]=121;
    auto p=make_project(fixture(),parse_timeline(t));
    double last=0;for(std::uint32_t i=0;i<121;++i){
        const auto x=evaluate_frame(p,i).nodes[0].local;
        require(near(x.m[12],.05*i,1e-9)&&near(x.m[0],1)&&near(x.m[5],1),"continuity curve sample");
        if(i)require(near(x.m[12]-last,.05,1e-9),"step discontinuity in continuous curve");
        last=x.m[12];
    }
    // A camera-only timeline must leave a valid, deliberately non-TRS
    // sheared static node untouched rather than decompose/reconstruct it.
    auto static_scene=fixture();static_scene.nodes[0].local.m[4]=.12;
    auto camera=timeline(J::array({track("camera.target",nullptr,"linear",J::array({key(0,{0,1,0}),key(8,{1,1,0})}))}));
    auto untouched=evaluate_frame(make_project(static_scene,parse_timeline(camera)),4);
    require(untouched.nodes[0].local.m==static_scene.nodes[0].local.m,"untargeted matrix changed");
    rejects([&]{make_project(static_scene,parse_timeline(t));},"targeted non-TRS matrix accepted");

    auto clip=timeline(J::array());
    clip["fps"]=4;clip["frames"]=13;clip["clip"]={{"id",0},{"loop",true}};
    auto loop=make_project(rig(),parse_timeline(clip));
    require(near(evaluate_pose(loop,12)->local[1].translation.y,1),"loop sample not wrapped");
    clip["clip"]["loop"]=false;
    auto clamp=make_project(rig(),parse_timeline(clip));
    require(near(evaluate_pose(clamp,12)->local[1].translation.y,2),"non-loop sample not clamped");
}
void animated_contract(const fs::path& dir){
    auto t=timeline(J::array({
        track("node.weights","prop","linear",J::array({key(0,0),key(8,1)})),
        track("node.rotation","joint","cubic",J::array({key(0,{0,0,0,1}),key(8,{0,0,0,1})})),
        track("camera.position",nullptr,"linear",J::array({key(0,{0,1,4}),key(8,{0,3,4})}))
    }));
    t["clip"]={{"id","Walk"},{"time",{{"keys",J::array({key(0,0),key(8,1)})}}}};
    auto p=make_project(rig(),parse_timeline(t));
    auto pose=evaluate_pose(p,4);
    require(pose&&near(pose->local[1].translation.y,.5)&&near(pose->morph_weights[0][0],.5),"real clip and morph time");
    auto s=evaluate_frame(p,4);
    require(near(s.meshes[0].vertices[1].position.x,1.5)&&near(s.meshes[0].vertices[1].position.y,.5),"native morph then LBS result");
    require(s.materials[0].name=="paper"&&near(s.meshes[0].vertices[1].uv.x,1),"material and UV preserved");
    auto file=dir/"rig.glb";character_rig::write_glb(rig(),file);
    auto mf=dir/"timeline.json";write(mf,t);
    auto reloaded=load_project(file,mf);auto sr=evaluate_frame(reloaded,4);
    require(near(sr.meshes[0].vertices[1].position.x,1.5,1e-6)&&near(sr.meshes[0].vertices[1].position.y,.5,1e-6),"native GLB reopen timeline result");
    require(near(evaluate_frame(reloaded,8).meshes[0].vertices[1].position.x,2),"actual final weight");
    // Explicit animated translation overrides clip channel, then restarts
    // from original clip on each frame without cumulative transform.
    t["tracks"].push_back(track("node.translation","joint","linear",J::array({key(0,{0,2,0}),key(8,{0,2,0})})));
    auto over=make_project(rig(),parse_timeline(t));
    require(near(evaluate_frame(over,4).meshes[0].vertices[1].position.y,2),"explicit skeletal track overrides clip");
    require(near(evaluate_frame(over,0).meshes[0].vertices[1].position.x,1),"immutable rest on backward seek");
}
void invalid_contract(const fs::path& dir){
    auto valid=timeline(J::array({track("node.translation","prop","linear",J::array({key(0,{0,0,0}),key(8,{2,0,0})}))}));
    auto mutate=[&](auto f){auto j=valid;f(j);return j;};
    rejects([&]{parse_timeline(mutate([](J&j){j["frames"]=3601;}));},"too many frames");
    rejects([&]{parse_timeline(mutate([](J&j){j["fps"]=4.5;}));},"nonintegral FPS");
    rejects([&]{parse_timeline(mutate([](J&j){j["source"]="../secret";}));},"embedded asset path allowed");
    rejects([&]{parse_timeline(mutate([](J&j){j["tracks"][0]["keys"][1]["frame"]=0;}));},"duplicate key");
    rejects([&]{parse_timeline(mutate([](J&j){j["tracks"][0]["keys"][1]["value"]={1,2};}));},"wrong width");
    rejects([&]{parse_timeline(mutate([](J&j){j["tracks"][0]["interpolation"]="spline";}));},"unknown interpolation");
    rejects([&]{parse_timeline(mutate([](J&j){j["tracks"][0]["keys"][1]["value"][0]=1e99;}));},"unbounded component");
    rejects([&]{parse_timeline(mutate([](J&j){j["tracks"][0]["interpolation"]="bezier";}));},"missing controls");
    rejects([&]{make_project(fixture(),parse_timeline(mutate([](J&j){j["tracks"][0]["node"]="not a node";})));},"missing node");
    rejects([&]{auto s=fixture();s.nodes.push_back(s.nodes[0]);make_project(s,parse_timeline(valid));},"ambiguous node");
    rejects([&]{make_project(fixture(),parse_timeline(mutate([](J&j){auto copy=j["tracks"][0];copy["node"]=0;j["tracks"].push_back(copy);})));},"duplicate name/index track");
    rejects([&]{parse_timeline(timeline(J::array({track("node.rotation",0,"linear",J::array({key(0,{0,0,0,0})}))})));},"zero rotation accepted");
    rejects([&]{parse_timeline(timeline(J::array({track("node.scale",0,"linear",J::array({key(0,{1,1,1}),key(8,{-1,1,1})}))})));},"continuous scale collapse");
    rejects([&]{make_project(fixture(),parse_timeline(timeline(J::array({track("node.weights",0,"linear",J::array({key(0,1)}))}))));},"morph static accepted");
    rejects([&]{make_project(rig(),parse_timeline(timeline(J::array({track("node.weights",0,"linear",J::array({key(0,{1,1})}))}))));},"wrong morph count accepted");
    // Native recipe mode is explicit; arbitrary direct skeletal overrides
    // cannot bypass F2's authored semantic controls. Map links require the
    // native recipe mode and strict dependency path syntax.
    rejects([&]{parse_timeline(mutate([](J&j){j["source_kind"]="native_character";}));},"native character direct node override accepted");
    rejects([&]{parse_timeline(mutate([](J&j){j["native_normal_map"]="normal.ppm";}));},"native map accepted without native recipe");
    auto native_only=timeline(J::array({track("camera.target",nullptr,"linear",J::array({key(0,{0,1,0})}))}));
    native_only["source_kind"]="native_character";
    rejects([&]{make_project(fixture(),parse_timeline(native_only));},"native recipe mode accepted static source");
    auto invalid_map=native_only;invalid_map["native_normal_map"]="../normal.ppm";
    rejects([&]{parse_timeline(invalid_map);},"native normal path escape accepted");
    invalid_map["native_normal_map"]="https://outside.example/normal.ppm";
    rejects([&]{parse_timeline(invalid_map);},"native normal remote URI accepted");
    write(dir/"native-mode.json",native_only);save_scene(fixture(),dir/"not-recipe.json");
    rejects([&]{load_project(dir/"not-recipe.json",dir/"native-mode.json");},"native character loader accepted wrong recipe schema");
    auto camera=timeline(J::array({track("camera.position",nullptr,"linear",J::array({key(0,{0,1,4}),key(8,{0,1,-4})}))}));
    auto cp=make_project(fixture(),parse_timeline(camera));
    rejects([&]{evaluate_frame(cp,4);},"interior camera coincidence not rejected");
    auto dup=dir/"duplicate.json";std::ofstream(dup)<<"{\"schema\":\"meshyni.shot_timeline.v1\",\"fps\":4,\"fps\":5,\"frames\":9,\"tracks\":[]}";
    rejects([&]{read_timeline(dup);},"duplicate JSON key accepted");
    // Unknown animation import features must never cause hidden external buffer reads.
    J g={{"asset",{{"version","2.0"}}},{"buffers",J::array({{{"byteLength",12},{"uri","hidden.bin"}}})}};
    auto str=g.dump();while(str.size()%4)str.push_back(' ');
    std::ofstream glb(dir/"external.glb",std::ios::binary);
    for(std::uint32_t x:{0x46546c67u,2u,static_cast<std::uint32_t>(20+str.size()),static_cast<std::uint32_t>(str.size()),0x4e4f534au}){
        for(int i=0;i<4;++i)glb.put(static_cast<char>((x>>(i*8))&255));
    }
    glb<<str;glb.close();write(dir/"static-timeline.json",valid);
    rejects([&]{load_project(dir/"external.glb",dir/"static-timeline.json");},"external geometry GLB accepted");
}
void texture_contract(const fs::path& dir){
    auto s=fixture();s.materials[0].base_color_texture="pixel.ppm";
    save_scene(s,dir/"textured.json");
    auto valid=timeline(J::array({track("node.translation",0,"linear",J::array({key(0,{0,0,0}),key(8,{2,0,0})}))}));
    write(dir/"texture-shot.json",valid);
    unsigned calls=0;
    auto p=load_project(dir/"textured.json",dir/"texture-shot.json",[&](const std::string& name){
        require(name=="pixel.ppm","unexpected dependency");++calls;
        // The scheduler callback can materialize an approved copy before check.
        auto f=dir/name;std::ofstream(f,std::ios::binary)<<"P6\n1 1\n255\nabc";return f;
    });
    require(calls==1&&p.texture_dependencies==std::vector<std::string>{"pixel.ppm"},"texture dependency callback");
    require(evaluate_frame(p,8).materials[0].base_color_texture=="pixel.ppm","texture reference lost");
    auto unsafe=s;unsafe.materials[0].base_color_texture="../unsafe.ppm";save_scene(unsafe,dir/"unsafe.json");
    rejects([&]{load_project(dir/"unsafe.json",dir/"texture-shot.json",[&](auto){++calls;return dir/"pixel.ppm";});},"unsafe path accepted");
    require(calls==1,"unsafe dependency invoked callback");
    using namespace meshyni::workflow;
    CapabilityRegistry r;register_timeline_operations(r);
    auto* op=r.find("shot.animate");require(op&&op->executor,"native hook missing");
    StageContext ctx;ctx.project_root=dir;
    ctx.resolve_input=[&](const std::string& v){return dir/v;};
    ctx.register_output_file=[&](const std::string& v){return dir/v;};
    J params={{"source","textured.json"},{"timeline","texture-shot.json"},{"frame",4},{"output_scene","evaluated.json"}};
    rejects([&]{op->executor(params,ctx);},"undeclared texture accepted");
    params["textures"]={"pixel.ppm"};auto result=op->executor(params,ctx);
    require(result.published_outputs==std::vector<std::string>{"evaluated.json"},"operation output");
    auto reopened=load_scene(dir/"evaluated.json");
    require(near(decompose_trs(reopened.nodes[0].local).translation.x,1)&&reopened.materials[0].base_color_texture=="pixel.ppm","operation serialized scene and retained texture");
    params["output_scene"]="nested/bad.json";
    rejects([&]{op->executor(params,ctx);},"output with wrong texture root accepted");
    require(!fs::exists(dir/"nested/bad.json"),"invalid output published");
}
}
int main(){
    try{Scratch dir;static_contract();continuity_contract();animated_contract(dir.path);invalid_contract(dir.path);texture_contract(dir.path);
        std::cout<<"native timelines: static TRS/camera curves, true morph+LBS+GLB reopening, bounded/secure dependencies and negative cases pass\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
