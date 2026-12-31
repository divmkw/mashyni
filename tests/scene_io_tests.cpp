#include "meshyni/scene_io.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace fs=std::filesystem;
using namespace meshyni;
using J=nlohmann::json;
namespace {
void expect(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
std::string read(const fs::path& p) {
    std::ifstream f(p,std::ios::binary); expect(bool(f),"test read failed"); return {std::istreambuf_iterator<char>(f),{}};
}
void write(const fs::path& p,const std::string& bytes) {
    std::ofstream out(p,std::ios::binary|std::ios::trunc); out<<bytes; out.close(); expect(bool(out),"test write failed");
}
template<class F>
void rejected(F run,const char* reason) {
    try { run(); } catch (const std::exception&) {return;}
    throw std::runtime_error(std::string("unexpected acceptance: ")+reason);
}
struct Scratch {
    fs::path path=fs::temp_directory_path()/("meshyni-io-test-"+std::to_string(std::random_device{}()));
    Scratch() { if (!fs::create_directory(path)) throw std::runtime_error("could not create unique test directory"); }
    ~Scratch() { std::error_code ignored; fs::remove_all(path,ignored); }
};
bool same(Vec3 a,Vec3 b) { return a.x==b.x&&a.y==b.y&&a.z==b.z; }
Scene fixture() {
    Scene s;
    s.materials.push_back({"blue \"metal\"", {0.1, 0.35, 0.9}, 0.75, 0.23456789012345678, "textures/blue stripe.png"});
    s.materials.push_back({"plain",{1,0.5,0},0,1,""});
    Mesh m;
    m.name="roof"; m.material=1; m.indices={2,1,0};
    m.vertices={{{0,0,0},{0,0,1},{0.12,-0.65},Vec4{1,0,0,-1}},
                {{1,0,0},{0,0,1},{0.9,0.1},Vec4{-1,0,0,1}},
                {{0,1,0},{0,0,1},{0.2,0.8},{}}};
    s.meshes.push_back(m); m.name="base"; m.material=0; s.meshes.push_back(m);
    Node a; a.name="child"; a.parent=1; a.local=translation({1,-2,4}); a.meshes={0,1}; s.nodes.push_back(a);
    a.name="parent"; a.parent=-1; a.local.m={0,1,0,0, -1,0,0,0, 0,0,1,0, 2,3,1,1}; a.meshes={1}; s.nodes.push_back(a);
    s.camera={{4,3,2},{1,0,0},{0,1,0},55}; s.light={{-3,-2,-1},{0.2,0.6,1},4.2};
    return s;
}
void check_values(const Scene& a,const Scene& b) {
    expect(a.materials.size()==b.materials.size()&&a.meshes.size()==b.meshes.size()&&a.nodes.size()==b.nodes.size(),"scene array size changed");
    for (std::size_t i=0;i<a.materials.size();++i) {
        const auto& x=a.materials[i]; const auto& y=b.materials[i];
        expect(x.name==y.name&&same(x.base_color,y.base_color)&&x.metallic==y.metallic&&x.roughness==y.roughness&&x.base_color_texture==y.base_color_texture,"material mismatch");
    }
    for (std::size_t i=0;i<a.meshes.size();++i) {
        const auto& x=a.meshes[i]; const auto& y=b.meshes[i];
        expect(x.name==y.name&&x.material==y.material&&x.indices==y.indices&&x.vertices.size()==y.vertices.size(),"mesh mismatch");
        for (std::size_t k=0;k<x.vertices.size();++k) {
            const auto& v=x.vertices[k]; const auto& w=y.vertices[k];
            expect(same(v.position,w.position)&&same(v.normal,w.normal)&&v.uv.x==w.uv.x&&v.uv.y==w.uv.y,"vertex mismatch");
            expect(bool(v.tangent)==bool(w.tangent),"tangent presence lost");
            if (v.tangent) expect(v.tangent->x==w.tangent->x&&v.tangent->y==w.tangent->y&&v.tangent->z==w.tangent->z&&v.tangent->w==w.tangent->w,"tangent changed");
        }
    }
    for (std::size_t i=0;i<a.nodes.size();++i) {
        const auto& x=a.nodes[i]; const auto& y=b.nodes[i];
        expect(x.name==y.name&&x.local.m==y.local.m&&x.parent==y.parent&&x.meshes==y.meshes,"node mismatch");
    }
    expect(same(a.camera.position,b.camera.position)&&same(a.camera.target,b.camera.target)&&same(a.camera.up,b.camera.up)&&a.camera.fov_y_degrees==b.camera.fov_y_degrees,"camera mismatch");
    expect(same(a.light.direction,b.light.direction)&&same(a.light.color,b.light.color)&&a.light.intensity==b.light.intensity,"light mismatch");
}
}
int main() {
    try {
        Scratch tmp;
        auto p=tmp.path/"scene.json"; auto q=tmp.path/"second.json";
        Scene a=fixture(); save_scene(a,p); auto b=load_scene(p); check_values(a,b);
        auto ab=scene_bounds(a); auto bb=scene_bounds(b); expect(same(ab.min,bb.min)&&same(ab.max,bb.max),"world geometry changed");
        save_scene(b,q); auto data=read(p); expect(read(q)==data,"reload/save changed bytes");
        save_scene(a,p); expect(read(p)==data,"repeated save changed bytes");
        auto invalid=a; invalid.meshes[0].vertices[0].normal.x=std::numeric_limits<double>::quiet_NaN();
        rejected([&]{save_scene(invalid,p);},"non-finite"); expect(read(p)==data,"invalid save clobbered prior output");
        invalid=a; invalid.nodes[0].name=std::string(8193,'x');
        rejected([&]{save_scene(invalid,p);},"overlong string"); expect(read(p)==data,"oversize save clobbered prior output");
        rejected([&]{save_scene(a,tmp.path);},"writing directory");
        rejected([&]{save_scene(a,tmp.path/"absent_directory"/"scene.json");},"writing missing parent");
        auto base=J::parse(data);
        auto malformed=[&](auto mutate,const char* name) {auto j=base; mutate(j); write(q,j.dump()); rejected([&]{load_scene(q);},name);};
        malformed([](J&j){j["version"]=2;},"unknown version");
        malformed([](J&j){j["version"]=1.0;},"non-integer version");
        malformed([](J&j){j["up_axis"]="+Z";},"coordinate convention");
        malformed([](J&j){j["materials"][0]["roughness"]=nullptr;},"null scalar");
        malformed([](J&j){j["nodes"][0]["parent"]=0;},"cycle");
        malformed([](J&j){j["nodes"][0]["parent"]=-2;},"bad negative parent");
        malformed([](J&j){j["nodes"][0]["parent"]=4294967296ULL;},"parent integer narrowing");
        malformed([](J&j){j["nodes"][0]["local"].erase(0);},"matrix width");
        malformed([](J&j){j["meshes"][0]["indices"][0]=4294967296ULL;},"unsigned narrowing");
        malformed([](J&j){j["meshes"][0]["indices"][0]=-1;},"negative index");
        malformed([](J&j){j["meshes"][0]["indices"][0]=0.3;},"fractional index");
        malformed([](J&j){j["meshes"][0]["indices"][0]=4;},"index outside vertices");
        malformed([](J&j){j["meshes"][0]["vertices"][0]["tangent"][3]=0;},"invalid tangent");
        malformed([](J&j){j["meshes"][0]["vertices"][0]["uv"].push_back(1);},"UV width");
        malformed([](J&j){j["camera"].erase("position");},"missing camera position");
        malformed([](J&j){j["camera"]["typo"]=3;},"unknown field");
        malformed([](J&j){j["light"]["intensity"]=-1;},"invalid light");
        write(q,data.substr(0,8)); rejected([&]{load_scene(q);},"truncated JSON");
        write(q,"{\"format\":42,"+data.substr(1)); rejected([&]{load_scene(q);},"duplicate root field");
        auto nested=data; auto k=nested.find("\"roughness\":"); expect(k!=std::string::npos,"fixture missing roughness");
        nested.insert(k,"\"roughness\":0.1,"); write(q,nested); rejected([&]{load_scene(q);},"duplicate nested field");
        write(q,std::string(40,'[')+"0"+std::string(40,']')); rejected([&]{load_scene(q);},"excessive nesting");
        write(q,data+std::string(1,'\0')+"extra"); rejected([&]{load_scene(q);},"raw NUL masquerading as end of input");
        write(q,data+" {}"); rejected([&]{load_scene(q);},"trailing document");
        {std::ofstream large(q,std::ios::binary|std::ios::trunc); large.seekp(32u<<20); large.put('0');}
        rejected([&]{load_scene(q);},"file exceeds byte limit");
        save_scene(Scene{},q); check_values(Scene{},load_scene(q));
        std::cout<<"PASS native v1 round-trip, deterministic save, bounded input, atomic preservation, invalid data rejection\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
