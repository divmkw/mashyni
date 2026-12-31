#include "meshyni/raster.hpp"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
using namespace meshyni;using namespace meshyni::rt;
namespace {
using Clock=std::chrono::steady_clock;
void check(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
struct Fixture {
    fs::path root;
    Fixture(){
        for(int i=0;i<8;++i){root=fs::temp_directory_path()/("meshyni_p5_raster_"+std::to_string(std::random_device{}()));
            if(fs::create_directory(root))return;}
        throw std::runtime_error("could not create test fixture");
    }
    ~Fixture(){std::error_code ec;fs::remove_all(root,ec);}
};
void image(const fs::path& path,bool green){
    // Exact size across both colors; 512-square CPU color conversion is measurable.
    std::ofstream f(path,std::ios::binary);f<<"P6\n512 512\n255\n";
    std::vector<char> row(512*3,0);
    for(int x=0;x<512;++x){row[3*x+int(green)]=char(180+(x%75));row[3*x+2]=char(x%13);}
    for(int y=0;y<512;++y)f.write(row.data(),row.size());check(bool(f),"failed to create P6 fixture");
}
Scene scene(){
    Scene s;s.camera.position={0,0,1};s.camera.target={0,0,-1};s.camera.fov_y_degrees=60;
    s.materials.push_back({"paint",{1,1,1}});s.materials[0].base_color_texture="map.ppm";
    Mesh m;m.name="plane";m.vertices={{{-.7,-.6,-1},{0,0,1},{0,0}},{{.7,-.6,-1},{0,0,1},{1,0}},
                                     {{.7,.6,-1},{0,0,1},{1,1}},{{-.7,.6,-1},{0,0,1},{0,1}}};
    m.indices={0,1,2,0,2,3};s.meshes.push_back(m);Node n;n.name="moving";n.meshes={0};s.nodes.push_back(n);return s;
}
bool same(const TraceResult& a,const TraceResult& b){
    return a.linear_rgb.size()==b.linear_rgb.size() && !std::memcmp(a.linear_rgb.data(),b.linear_rgb.data(),sizeof(F3)*a.linear_rgb.size());
}
}
int main(){try{
    Fixture f;auto s=scene();image(f.root/"map.ppm",false);RasterSettings settings{128,96,1,false,RasterMode::BaseColor};
    RasterCudaSession session;RasterCacheStats stats{};TraceResult old,got;double cold_total=0,warm_total=0;int comparisons=0;
    auto pair=[&](const char* label,bool count){
        auto t=Clock::now();auto cold=render_raster_cuda(s,f.root,settings);
        const auto cold_s=std::chrono::duration<double>(Clock::now()-t).count();t=Clock::now();
        got=session.render(s,f.root,settings,&stats);const auto wall=std::chrono::duration<double>(Clock::now()-t).count();
        check(same(cold,got),"one-shot/retained pixel mismatch");++comparisons;
        if(count){cold_total+=cold_s;warm_total+=wall;}
        std::cout<<label<<" one_shot_s="<<cold_s<<" retained_s="<<wall<<" init_s="<<stats.init_seconds<<" validate_s="<<stats.validation_seconds
                 <<" pack_s="<<stats.packing_seconds<<" texture_s="<<stats.texture_seconds<<" project_s="<<stats.projection_seconds<<" upload_s="<<stats.upload_seconds
                 <<" kernel_s="<<stats.kernel_seconds<<" readback_s="<<stats.readback_seconds<<" upload_bytes="<<stats.uploaded_scene_bytes
                 <<" allocations="<<stats.device_allocations<<" resident_bytes="<<stats.resident_device_bytes<<" atlas_hit="<<stats.texture_atlas_reused<<"\n";
    };
    try{pair("first",false);}catch(const std::exception& e){
        std::string err=e.what();for(auto text:{"no native raster PTX/driver","driver library libcuda.so.1 unavailable","no CUDA devices accessible","CUDA_ERROR_NO_DEVICE"})
            if(err.find(text)!=err.npos){std::cout<<"SKIP unavailable: "<<err<<"\n";return 77;}throw;
    }
    check(!stats.texture_atlas_reused&&stats.device_allocations>0,"cold session not initialized");old=got;
    pair("repeat",true);check(stats.texture_atlas_reused&&!stats.device_allocations&&!stats.uploaded_scene_bytes&&same(old,got),"unchanged frame not reused");
    for(int i=0;i<3;++i){
        s.nodes[0].local=translation({.07*(i+1),.012*i,0});pair("animation",true);
        check(stats.texture_atlas_reused&&!same(old,got)&&stats.uploaded_scene_bytes<100000,"pose did not invalidate instance geometry");old=got;
    }
    s.camera.target.x+=.29;pair("camera",false);check(stats.texture_atlas_reused&&!same(old,got),"camera stale");old=got;
    s.materials[0].base_color={.25,.7,.3};pair("material",false);check(stats.texture_atlas_reused&&!same(old,got),"material stale");old=got;
    s.meshes[0].vertices[0].position.x+=.19;pair("vertex",false);check(stats.texture_atlas_reused&&!same(old,got),"vertex stale");old=got;
    auto mtime=fs::last_write_time(f.root/"map.ppm");image(f.root/"map.ppm",true);fs::last_write_time(f.root/"map.ppm",mtime);
    pair("same-size-mtime texture replacement",false);check(!stats.texture_atlas_reused&&!same(old,got),"stale texture after same-mtime replacement");
    auto old_center=old.linear_rgb[48*128+64],new_center=got.linear_rgb[48*128+64];
    check(old_center.x>old_center.y&&new_center.y>new_center.x,"color replacement not visible");
    old=got;s.materials[0].base_color_texture="";pair("texture removed",false);check(!stats.texture_atlas_reused&&!same(old,got),"removed texture stale");
    s.materials[0].base_color_texture="../map.ppm";bool rejected=false;
    try{session.render(s,f.root,settings);}catch(const std::exception& e){rejected=std::string(e.what()).find("parent path")!=std::string::npos;}
    check(rejected,"retained texture loader accepted traversal");
    s.materials[0].base_color_texture="map.ppm";pair("recovered",false);check(!stats.texture_atlas_reused,"failed frame not invalidated");
    session.reset();pair("reset",false);check(!stats.texture_atlas_reused&&stats.device_allocations>0,"reset did not release");
    std::cout<<"PASS "<<comparisons<<" bit-exact GPU comparisons; repeated+3 translated frames: one_shot_s="<<cold_total
             <<" retained_s="<<warm_total<<" wall_speedup="<<cold_total/warm_total<<" ; synthetic only; excludes disk output\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
