#include "meshyni/render.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>
using namespace meshyni;
namespace fs=std::filesystem;
namespace {
using RGB=std::array<unsigned char,3>;
constexpr RGB bg{20,26,36};
void want(bool v,const char* why) { if(!v) throw std::runtime_error(why); }
template<class F> void rejects(F fn,const char* why) {
    try {fn();} catch(const std::exception&) {return;}
    throw std::runtime_error(why);
}
struct Scratch {
    fs::path dir;
    Scratch() {
        auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
        for(int i=0;i<32;++i) {
            dir=fs::temp_directory_path()/("meshyni-render-tests-"+std::to_string(stamp)+"-"+std::to_string(i));
            if(fs::create_directory(dir)) return;
        }
        throw std::runtime_error("could not create private scratch directory");
    }
    ~Scratch() {std::error_code e;fs::remove_all(dir,e);}
};
std::vector<unsigned char> rgb(const fs::path& path,unsigned width,unsigned height) {
    std::ifstream in(path,std::ios::binary);
    std::string head,line,limit;
    std::getline(in,head); std::getline(in,line); std::getline(in,limit);
    want(head=="P6" && line==std::to_string(width)+" "+std::to_string(height) && limit=="255","bad PPM header");
    std::vector<unsigned char> data{std::istreambuf_iterator<char>(in),{}};
    want(data.size()==std::size_t(width)*height*3,"incorrect raster size");
    return data;
}
RGB pixel(const std::vector<unsigned char>& b,unsigned width,unsigned x,unsigned y) {
    auto i=std::size_t(3)*(width*y+x); return {b[i],b[i+1],b[i+2]};
}
Scene fixture() {
    Scene s;
    s.camera={{0,0,0},{0,0,-1},{0,1,0},90};
    s.light={{0,0,-1},{1,1,1},1};
    auto add=[&](Vec3 color,double z) {
        Material m; m.name="paint";m.base_color=color;
        s.materials.push_back(m);
        Mesh t; t.name="triangle"; t.material=s.materials.size()-1;
        t.vertices={{{-1,-1,0},{0,0,1},{}},{{1,-1,0},{0,0,1},{}},{{0,1,0},{0,0,1},{}}};
        t.indices={0,1,2}; s.meshes.push_back(t);
        s.nodes.push_back({"instance",-1,translation({0,0,z}),{s.meshes.size()-1}});
    };
    add({1,0,0},-2.);add({0,1,0},-4.);
    return s;
}
} // namespace
int main() {
    try {
        Scratch t; auto file=t.dir/"preview.ppm"; const RenderSettings r{64,64};
        auto draw=[&](const Scene& s) {render_ppm(s,file,r);return rgb(file,r.width,r.height);};
        auto a=fixture(); auto first=draw(a);
        want(pixel(first,64,32,32)==RGB{255,0,0},"far triangle occluded nearer red triangle");
        want(pixel(first,64,0,0)==bg,"background corner changed");
        want(first==draw(a),"repeat render differed");
        std::reverse(a.nodes.begin(),a.nodes.end());
        want(first==draw(a),"depth depends on draw order");
        a.nodes.pop_back(); auto far=draw(a);
        want(pixel(far,64,32,32)==RGB{0,255,0},"far triangle isn't green when exposed");
        want(pixel(first,64,32,20)!=bg && pixel(far,64,32,20)==bg,"distance did not shrink projected silhouette");

        auto clip_scene=fixture();clip_scene.nodes.resize(1);clip_scene.nodes[0].local=Mat4{};
        auto& v=clip_scene.meshes[0].vertices;
        v[0].position={-.5,-.5,-1};v[1].position={.5,-.5,-1};v[2].position={0,.5,.2};
        auto clipped=draw(clip_scene);
        want(pixel(clipped,64,32,32)!=bg,"near-plane crossing triangle disappeared");
        for(auto& vert:v) vert.position.z=.5;
        auto behind=draw(clip_scene);
        for(unsigned y=0;y<64;++y) for(unsigned x=0;x<64;++x)
            want(pixel(behind,64,x,y)==bg,"behind-eye geometry projected");

        auto lit=fixture();lit.nodes.resize(1);lit.nodes[0].local.m[0]=4.;
        for(auto& vert:lit.meshes[0].vertices) vert.normal={1,0,1};
        lit.light.direction={0,0,-1};lit.light.intensity=.8;
        auto normal_image=draw(lit);
        auto red=pixel(normal_image,64,32,32)[0];
        // N' = (0.25,0,1) normalized. Forward normal transform would yield red ~152.
        want(red>=240 && red<=245,"nonuniform scale did not use inverse-transpose normals");
        lit.light.direction={0,0,1};auto dark=draw(lit);
        want(pixel(dark,64,32,32)[0]<110,"light direction ignored");
        auto invalid=fixture();invalid.meshes[0].indices[0]=99;
        rejects([&]{draw(invalid);},"invalid index accepted");
        rejects([&]{render_ppm(a,file,{0,1});},"zero resolution accepted");
        rejects([&]{render_ppm(a,file,{4096,4096});},"excessive raster allocation accepted");
        rejects([&]{render_ppm(a,t.dir/"missing"/"bad.ppm",r);},"bad output accepted");
        rejects([&]{render_ppm(a,t.dir/"source.obj",r);},"non-PPM output accepted");
        std::cout<<"CPU renderer: all checks passed\n"; return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
