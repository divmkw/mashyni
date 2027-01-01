#include "meshyni/scene_primitives.hpp"
#include "meshyni/agent_scene.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/surface_detail.hpp"
#include "meshyni/scene_io.hpp"
#include <nlohmann/json.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#ifdef __linux__
#include <unistd.h>
#endif
#include <stdexcept>
#include <cmath>
#include <array>
using namespace meshyni;
using namespace meshyni::authoring;
using J=nlohmann::json;
namespace {
unsigned checks{};
void ck(bool yes,const std::string& m){if(!yes)throw std::runtime_error(m);++checks;}
template<class F>void rejects(F f,const char* m){try{f();}catch(const std::exception&){++checks;return;}throw std::runtime_error(m);}
double len(Vec3 v){return std::hypot(v.x,v.y,v.z);}
Vec3 unit(Vec3 v){return v*(1/len(v));}
void verify(Mesh m,bool closed,std::size_t components,const std::string& label) {
    for(auto& v:m.vertices){ck(std::abs(len(v.normal)-1)<1e-8,label+" unit normal");ck(v.uv.x>=0&&v.uv.x<=1&&v.uv.y>=0&&v.uv.y<=1,label+" UV range");}
    for(size_t i=0;i<m.indices.size();i+=3){auto a=m.vertices[m.indices[i]],b=m.vertices[m.indices[i+1]],c=m.vertices[m.indices[i+2]];
        ck(dot(cross(b.position-a.position,c.position-a.position),a.normal+b.normal+c.normal)>0,label+" geometric/shading winding");
    }
    auto uv=surface::inspect_uv(m,1024);ck(uv.valid(),label+" flipped/overlap/degenerate UV");
    auto w=geometry::weld(m,1e-9,true);auto r=geometry::analyze(w,1e-9);
    ck(r.components==components,label+" component count");
    ck(r.nonmanifold_edges==0&&r.nonmanifold_vertices==0&&r.winding_conflicts==0&&r.degenerate_faces==0&&r.duplicate_faces==0,label+" topology");
    if(closed)ck(r.closed_oriented(),label+" expected closed manifold");
    else ck(r.boundary_edges==4,label+" expected open plane");
    std::cout<<label<<" faces="<<m.indices.size()/3<<" vertices="<<m.vertices.size()<<" welded="<<w.vertices.size()<<" uv_valid="<<uv.valid()<<" closed="<<r.closed_oriented()<<std::endl;
}
J batch(J ops){return J{{"version",1},{"ops",std::move(ops)}};}
}
int main(){try{
    verify(sphere(1,32,16),true,1,"sphere");
    verify(sphere(.22,3,4),true,1,"sphere-low");
    verify(cylinder(.5,1,32),true,1,"cylinder");
    verify(capsule(.25,1.6,32,8),true,1,"capsule");
    verify(capsule(.5,1.,32,8),true,1,"capsule-spherical");
    verify(torus(.65,.20,48,16),true,1,"torus");
    verify(authoring::floor(2.8,3.1),false,1,"floor");
    std::array<Vec3,4> path={Vec3{0,0,0},Vec3{0,1,0},Vec3{.6,1.8,0},Vec3{1.5,2.3,.1}};
    auto bent=tube(path,.08,16);verify(bent,true,1,"bent tube");
    ck(geometry::check_intersections(geometry::weld(bent,1e-9,true),1e-9,1000000).intersections==0,"bent tube self intersection");
    verify(extruded_text("MESHYNI 38",.7,.12),true,9,"text");
    for(char ch:std::string("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))verify(extruded_text(std::string(1,ch),.7,.1),true,1,std::string("glyph-")+ch);
    rejects([]{sphere(-1);},"negative radius accepted");rejects([]{sphere(1,999);},"huge segments accepted");
    rejects([]{capsule(1,1);},"collapsed capsule accepted");rejects([]{torus(.5,.5);},"spindle torus accepted");
    rejects([&]{tube(path,.4);},"short tube accepted");
    std::array<Vec3,3> bend={Vec3{0,0,0},Vec3{0,1,0},Vec3{1,1,0}};
    rejects([&]{tube(bend,.1);},"sharp tube bend accepted");
    rejects([]{extruded_text("A!?",.4,.1);},"unsupported glyph accepted");
    auto s=apply_agent_edits({},batch(J::array({
      {{"op","material"},{"name","copper"},{"base_color",{.60,.31,.12}},{"metallic",.8},{"roughness",.3},{"base_color_texture","maps/albedo.ppm"},{"normal_texture","maps/normal.ppm"}},
      {{"op","sphere"},{"name","ball"},{"radius",.3},{"material","copper"},{"translation",{.1,2.,.2}}},
      {{"op","cylinder"},{"name","pedestal"},{"radius",.2},{"height",.8},{"translation",{.1,1.,.2}},{"parent","ball"},{"material","copper"}},
      {{"op","ground"},{"node","ball"},{"floor_y",.15}},
      {{"op","frame_camera"},{"node","ball"},{"aspect",.5625},{"padding",1.2}},
      {{"op","light_preset"},{"preset","three_point"}}
    })));
    auto b=subtree_bounds(s,0);ck(std::abs(b.min.y-.15)<1e-10,"subtree grounding");
    auto c=s.camera;auto f=unit(c.target-c.position),r=unit(cross(f,c.up)),u=cross(r,f);
    double vy=std::tan(c.fov_y_degrees*std::acos(-1.)/360),vx=vy*.5625;
    for(int i=0;i<8;++i){Vec3 p{(i&1)?b.max.x:b.min.x,(i&2)?b.max.y:b.min.y,(i&4)?b.max.z:b.min.z};p=p-c.position;double z=dot(p,f);ck(z>.001&&std::abs(dot(p,r))*1.2<=z*vx+1e-7&&std::abs(dot(p,u))*1.2<=z*vy+1e-7,"portrait padded framing");}
    ck(s.additional_lights.size()==2,"three-point must have three actual emitters");
    ck(s.meshes[0].material==s.meshes[1].material&&s.materials[0].normal_texture=="maps/normal.ppm","texture material pin preserved");
    // Round trip includes actual three independent directional lights.
    auto result=inspect_agent_scene(s);ck(result.at("additional_lights").size()==2,"extra-light inspection");
    rejects([&]{apply_agent_edits(s,batch(J::array({{{"op","sphere"},{"name","reject"},{"radius",1.},{"segments",40.5}}})));},"fractional subdivision accepted");
    rejects([&]{apply_agent_edits(s,batch(J::array({{{"op","edit_material"},{"material","copper"},{"normal_texture","../private"}}})));},"path traversal accepted");
    ck(s.materials[0].normal_texture=="maps/normal.ppm","failed batch mutated source");
    s=apply_agent_edits(s,batch(J::array({{{"op","transform"},{"node","ball"},{"matrix",{1.,.2,0.,0., .1,1.4,.2,0., 0.,.1,.8,0., .2,2.,.2,1.}}},
      {{"op","ground"},{"node","pedestal"},{"floor_y",-.05}},{{"op","fix_warning"},{"code","possible_crop"},{"node","pedestal"},{"aspect",4./3.}},{{"op","light_preset"},{"preset","overcast"}}})));
    ck(std::abs(subtree_bounds(s,1).min.y+.05)<1e-9,"ground transformed parent");
    ck(s.additional_lights.empty()&&s.light.angular_radius_degrees==50,"overcast light must clear previous preset and use cone");
    auto target=subtree_bounds(s,1);
    s=apply_agent_edits(s,batch(J::array({{{"op","floor"},{"name","auto_floor"},{"around_node","pedestal"},{"margin_m",.26}}})));
    auto fb=subtree_bounds(s,2);
    ck(std::abs(fb.min.y-target.min.y)<1e-9&&std::abs(fb.max.y-target.min.y)<1e-9&&
       std::abs(fb.min.x-target.min.x+.26)<1e-9&&std::abs(fb.max.z-target.max.z-.26)<1e-9,
       "auto floor placement did not match exact transformed bounds");
    rejects([&]{apply_agent_edits(s,batch(J::array({{{"op","floor"},{"name","bad_floor"},{"around_node","pedestal"},{"translation",{0,0,0}}}})));},"conflicting auto-floor fields accepted");
    rejects([&]{apply_agent_edits(s,batch(J::array({{{"op","fix_warning"},{"code","topology_defect"}}})));},"unsafe topology autocorrection accepted");
#ifdef __linux__
    namespace fs=std::filesystem;
    std::string temp=(fs::temp_directory_path()/"meshyni-f3-regression-XXXXXX").string();
    ck(::mkdtemp(temp.data())!=nullptr,"create private fixture tempdir");
    struct Cleanup {fs::path p;~Cleanup(){std::error_code ec;fs::remove_all(p,ec);}} cleanup{temp};
    auto put=[&](std::string file,std::string data){std::ofstream f(fs::path(temp)/file);f<<data;ck(bool(f),"write test fixture");};
    auto call=[&](std::string input,std::string b,std::string output){
      std::ostringstream o;auto* old=std::cout.rdbuf(o.rdbuf());
      int rc=agent_scene_cli({"edit",temp,input,b,output});std::cout.rdbuf(old);
      return std::pair{rc,J::parse(o.str())};};
    put("tex.ppm","P3\n1 1\n255\n255 160 80\n");
    const auto pin=batch(J::array({{{"op","material"},{"name","coat"},{"base_color_texture","tex.ppm"}},
        {{"op","sphere"},{"name","globe"},{"radius",.25},{"material","coat"}},{{"op","frame_camera"}},
        {{"op","light_preset"},{"preset","three_point"}}}));put("pin.json",pin.dump());
    auto [rc,rep]=call("@new","pin.json","studio.json");
    ck(rc==0&&rep.at("ok")==true,"native file-backed studio edit failed");
    auto output=fs::path(temp)/"studio.json";auto before=fs::file_size(output);
    auto reload=load_scene(output);
    ck(reload.additional_lights.size()==2&&reload.materials[0].base_color_texture=="tex.ppm","persisted texture and lights");
    auto [retry,unused]=call("@new","pin.json","studio.json");
    ck(retry!=0&&fs::file_size(output)==before,"file edit clobbered existing output");
    fs::create_symlink("tex.ppm",fs::path(temp)/"symlink.ppm");
    auto badpin=pin;badpin["ops"][0]["base_color_texture"]="symlink.ppm";put("badpin.json",badpin.dump());
    ck(call("@new","badpin.json","rejected.json").first!=0&&!fs::exists(fs::path(temp)/"rejected.json"),"texture symlink accepted");
    badpin["ops"][0]["base_color_texture"]="absent.ppm";put("badpin.json",badpin.dump());
    ck(call("@new","badpin.json","missing.json").first!=0&&!fs::exists(fs::path(temp)/"missing.json"),"missing texture accepted");
#endif
    std::cout<<"scene_primitives_tests PASS "<<checks<<" checks\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
