// Data-only, bounded authoring and diagnostic smoke/regression fixture. No GPU or source-asset writes.
#include "meshyni/agent_scene.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/render.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#ifdef __linux__
#include <unistd.h>
#endif
namespace fs=std::filesystem;
using namespace meshyni;using J=nlohmann::json;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
struct Reply{int status;J json;};
Reply call(std::vector<std::string> args){
    std::ostringstream out;auto orig=std::cout.rdbuf(out.rdbuf());auto rc=agent_scene_cli(args);std::cout.rdbuf(orig);
    return {rc,J::parse(out.str())};
}
bool warned(const J& rpt,const char* code){for(auto& w:rpt.at("warnings"))if(w.at("code")==code)return true;return false;}
std::string bytes(const fs::path& path){std::ifstream file(path,std::ios::binary);return {std::istreambuf_iterator<char>(file),{}};}
int main(){
    try{
#ifdef __linux__
        std::string temp=(fs::temp_directory_path()/"p5-agent-scene-XXXXXX").string();
        if(!::mkdtemp(temp.data()))throw std::runtime_error("mkdtemp failed");
        fs::path dir(temp);struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove_all(p,ec);}} guard{dir};
        auto put=[&](const std::string& file,const std::string& contents){std::ofstream f(dir/file);f<<contents;};
        auto edit=[&](std::string in,std::string batch,std::string out){return call({"edit",temp,in,batch,out});};
        auto inspect=[&](std::string in){return call({"inspect",temp,in});};
        const auto fixture=R"({"version":1,"ops":[{"op":"material","name":"amber","base_color":[0.9,0.45,0.1],"metallic":0.1},{"op":"box","name":"beacon","size":[1,2,1],"material":"amber","translation":[0,1,0]},{"op":"plane","name":"floor","size":[5,5]},{"op":"camera","position":[4,3,5],"target":[0,1,0],"fov_y_degrees":45},{"op":"light","direction":[-1,-2,-1],"intensity":2}]})";
        put("batch.json",fixture);auto first=edit("@new","batch.json","a.json");check(first.status==0,"first edit");
        auto rpt=first.json.at("report");
        check(rpt.at("valid")==true&&rpt.at("counts").at("triangles_unique")==14,"real geometry");
        check(rpt.at("nodes")[0].at("id")==0&&rpt.at("nodes")[0].at("name")=="beacon","stable node index");
        check(rpt.at("world_bounds").at("min")==J::array({-2.5,0.0,-2.5})&&rpt.at("world_bounds").at("max")==J::array({2.5,2.0,2.5}),"bounds");
        check(rpt.at("meshes")[1].at("topology").at("boundary_edges")==4&&!warned(rpt,"topology_defect"),"legal open plane");
        check(inspect("a.json").json.at("report")==rpt,"reload report");
        check(edit("@new","batch.json","b.json").status==0&&bytes(dir/"a.json")==bytes(dir/"b.json"),"deterministic native replay");
        auto save=bytes(dir/"a.json");
        check(edit("@new","batch.json","a.json").json.at("error").at("code")=="already_exists"&&save==bytes(dir/"a.json"),"no overwrite");
        put("edits.json",R"({"version":1,"ops":[{"op":"edit_material","material":0,"roughness":0.3},{"op":"transform","node":"beacon","translation":[1200,0,0]},{"op":"assign_material","mesh":1,"material":"amber"}]})");
        auto moved=edit("a.json","edits.json","c.json");
        check(moved.status==0&&warned(moved.json.at("report"),"outside_frustum")&&moved.json.at("report").at("materials")[0].at("roughness")==0.3,"transform/material/framing");
        check(bytes(dir/"a.json")==save,"source unchanged");
        put("bad.json",R"({"version":1,"ops":[{"op":"material","name":"spare"},{"op":"transform","node":13,"translation":[1,2,3]}]})");
        auto bad=edit("a.json","bad.json","bad-output.json");
        check(bad.status!=0&&bad.json.at("error").at("op_index")==1&&!fs::exists(dir/"bad-output.json"),"atomic rollback");
        put("dup.json",R"({"version":1,"version":1,"ops":[]})");check(edit("@new","dup.json","x.json").status!=0,"duplicate fields");
        put("bad-camera.json",R"({"version":1,"ops":[{"op":"camera","position":[0,0,0],"target":[0,0,0]}]})");
        check(edit("@new","bad-camera.json","x.json").json.at("error").at("code")=="invalid_scene","invalid camera");
        check(edit("@new","batch.json","../x.json").status!=0&&inspect((dir/"a.json").string()).status!=0,"scope");
        fs::create_directory_symlink(dir,dir/"linked");check(edit("@new","batch.json","linked/x.json").status!=0,"directory link");
        fs::create_symlink(dir/"a.json",dir/"link.json");check(inspect("link.json").status!=0,"file link");
        put("large.json",std::string(65537,' '));check(edit("@new","large.json","x.json").json.at("error").at("code")=="limit_exceeded","input cap");
        auto s=load_scene(dir/"a.json");s.meshes[0].indices.insert(s.meshes[0].indices.end(),{0,0,0});
        auto diag=inspect_agent_scene(s);check(warned(diag,"topology_defect")&&diag.at("meshes")[0].at("topology").at("degenerate_faces")>=1,"degenerate face diagnostic");
        auto s2=load_scene(dir/"a.json");
        render_ppm(s2,dir/"preview.ppm",{64,48});
        std::ifstream ppm(dir/"preview.ppm",std::ios::binary);std::string magic;int w,h,max;ppm>>magic>>w>>h>>max;ppm.get();
        std::string p{std::istreambuf_iterator<char>(ppm),{}};std::set<std::string> colors;
        for(size_t i=0;i+2<p.size();i+=3)colors.insert(p.substr(i,3));
        check(magic=="P6"&&w==64&&h==48&&max==255&&p.size()==64*48*3&&colors.size()>3,"real 64x48 CPU preview");
        std::cout<<"PASS: deterministic scene replay/preview, indexing, diagnostics, rollback, IO/path and size bounds\n";
#else
        std::cout<<"SKIP: Linux-scoped filesystem fixture\n";
#endif
    }catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
    return 0;
}
