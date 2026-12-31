#include "meshyni/raster.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
using namespace meshyni;using namespace meshyni::rt;
namespace fs=std::filesystem;
namespace {
void check(bool ok,std::string_view why){if(!ok)throw std::runtime_error(std::string(why));}
template<typename F> bool throws_like(F&& f,std::string_view needle){
    try{f();}catch(const std::exception& e){return std::string_view(e.what()).find(needle)!=std::string_view::npos;}return false;
}
struct Temp{fs::path path;Temp(){for(int i=0;i<8;++i){path=fs::temp_directory_path()/("meshyni_pinned_"+std::to_string(std::random_device{}()));if(fs::create_directory(path))return;}throw std::runtime_error("temp create failed");}~Temp(){std::error_code ec;fs::remove_all(path,ec);}};
void ppm(const fs::path& p,bool blue){std::ofstream out(p,std::ios::binary);out<<"P6\n1 1\n255\n";const unsigned char b[3]={static_cast<unsigned char>(blue?0:255),0,static_cast<unsigned char>(blue?255:0)};out.write(reinterpret_cast<const char*>(b),3);check(bool(out),"texture write");}
Scene scene(){Scene s;s.camera.position={0,0,0};s.camera.target={0,0,-1};s.materials={{"red",{1,1,1}}};s.materials[0].base_color_texture="map.ppm";
Mesh m;m.name="m";m.vertices={{{-1,-1,-2},{0,0,1},{0,0}},{{1,-1,-2},{0,0,1},{1,0}},{{0,1,-2},{0,0,1},{.5,1}}};m.indices={0,1,2};s.meshes.push_back(m);
Node n;n.name="n";n.meshes={0};s.nodes.push_back(n);return s;}
bool same(const TraceResult& a,const TraceResult& b){return a.linear_rgb.size()==b.linear_rgb.size()&&!a.linear_rgb.empty()&&std::memcmp(a.linear_rgb.data(),b.linear_rgb.data(),a.linear_rgb.size()*sizeof(F3))==0;}
}
int main(int argc,char** argv){try{
    const bool host_only=argc==2&&std::string_view(argv[1])=="--host-only";
    const bool require_gpu=argc==2&&std::string_view(argv[1])=="--require-cuda";
    Temp tmp;auto s=scene();const auto file=tmp.path/"map.ppm";ppm(file,false);
    RasterCudaSession session;RasterSettings cfg{32,32,1,false,RasterMode::BaseColor};
    check(throws_like([&]{session.render_pinned(s,cfg);},"no pinned texture snapshot"),"empty snapshot");
    session.pin_textures(s,tmp.path);
    auto bad=s;bad.materials[0].normal_texture="map.ppm";
    check(throws_like([&]{session.render_pinned(bad,cfg);},"bindings changed"),"reject data/color rebinding");
    check(throws_like([&]{session.render_pinned(s,cfg);},"no pinned texture snapshot"),"failed render released snapshot");
    session.pin_textures(s,tmp.path);
    bad.materials[0].base_color_texture="../outside.ppm";
    check(throws_like([&]{session.pin_textures(bad,tmp.path);},"parent path"),"capture escaped root");
    check(throws_like([&]{session.render_pinned(s,cfg);},"no pinned texture snapshot"),"failed capture retained old snapshot");
    session.pin_textures(s,tmp.path);RasterCudaSession moved=std::move(session);
    check(throws_like([&]{session.render_pinned(s,cfg);},"no pinned texture snapshot"),"move invalidation");
    if(host_only){std::cout<<"PASS host capture, rebind, path escape, failure and lifetime\n";return 0;}
    TraceResult original;
    try{original=render_raster_cuda(s,tmp.path,cfg);}catch(const std::exception& e){
        const std::string err=e.what();if(!require_gpu && (err.find("no native raster PTX/driver")!=err.npos||err.find("driver library libcuda.so.1 unavailable")!=err.npos||err.find("no CUDA devices accessible")!=err.npos||err.find("CUDA_ERROR_NO_DEVICE")!=err.npos)){std::cout<<"SKIP GPU unavailable; host guards passed: "<<err<<"\n";return 77;}throw;
    }
    RasterCacheStats st;auto first=moved.render_pinned(s,cfg,&st);
    check(same(first,original)&&st.pinned_texture_snapshot&&st.texture_atlas_reused&&st.device_allocations>0,"first pinned bytes/upload");
    auto posed=s;posed.nodes[0].local=translation({.2,0,0});posed.materials[0].base_color={.7,.4,.2};
    auto posed_original=render_raster_cuda(posed,tmp.path,cfg);
    auto stamp=fs::last_write_time(file);ppm(file,true);fs::last_write_time(file,stamp);
    auto pinned=moved.render_pinned(posed,cfg,&st);check(same(pinned,posed_original)&&!same(first,pinned),"pinned material and pose behavior");
    auto current=render_raster_cuda(posed,tmp.path,cfg);check(!same(current,pinned),"same-size/mtime mutation visible in fresh render");
    fs::rename(file,tmp.path/"hidden");check(same(moved.render_pinned(posed,cfg),pinned),"pinned render reopened source");
    fs::rename(tmp.path/"hidden",file);moved.pin_textures(posed,tmp.path);
    check(same(moved.render_pinned(posed,cfg),current),"recapture failed to observe new bytes");
    check(same(moved.render(posed,tmp.path,cfg,&st),current)&&!st.pinned_texture_snapshot,"mutable transition");
    check(throws_like([&]{moved.render_pinned(posed,cfg);},"no pinned texture snapshot"),"mutable invalidation");
    std::cout<<"PASS pinned-vs-fresh raw float equality; changing pose/constant parameters, source deletion/mutation, recapture, mutable transition\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
