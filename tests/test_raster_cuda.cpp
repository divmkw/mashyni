#include "meshyni/raster.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace meshyni; using namespace meshyni::rt;
namespace fs=std::filesystem;
namespace {
void check(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
struct Temp {
    fs::path root;
    Temp(){for(int i=0;i<8;i++){root=fs::temp_directory_path()/("meshyni_raster_test_"+std::to_string(std::random_device{}()));
        if(fs::create_directory(root))return;} throw std::runtime_error("cannot allocate fixture folder");}
    ~Temp(){std::error_code ec;fs::remove_all(root,ec);}
};
void quad(Scene& s,double x,double z,double r,int mat){
    Mesh m;m.material=mat;m.name="quad"+std::to_string(s.meshes.size());
    m.vertices={{{x-r,-r,z},{0,0,1},{0,0}},{{x+r,-r,z},{0,0,1},{1,0}},
                {{x+r,r,z},{0,0,1},{1,1}},{{x-r,r,z},{0,0,1},{0,1}}};
    m.indices={0,1,2,0,2,3};Node n;n.name=m.name;n.meshes={s.meshes.size()};s.meshes.push_back(m);s.nodes.push_back(n);
}
Scene setup(){
    Scene s;s.camera.position={0,0,0};s.camera.target={0,0,-1};s.camera.fov_y_degrees=90;
    s.light.direction={-.8,0,-1};s.light.intensity=2;
    s.materials={{"blue",{0,0,1}},{"red",{1,0,0}},{"tex",{1,1,1}}};
    return s;
}
F3 at(const TraceResult& r,int w,int x,int y){return r.linear_rgb.at(y*w+x);}
}
int main(){try{
    Temp t;const auto a=setup(); auto reject=[&](RasterSettings rs){try{(void)render_raster_cuda(a,t.root,rs);}catch(const std::exception& e){
            return std::string(e.what()).find("raster expects")!=std::string::npos;}return false;};
    check(reject({0,32,1})&&reject({3000,32,1})&&reject({2048,2048,4})&&reject({24,32,2}),"invalid budgets not rejected");
    auto s=setup();quad(s,0,-4,3.2,0);quad(s,0,-2,.46,1);RasterSettings options{48,48,1,true};
    TraceResult r;
    try{r=render_raster_cuda(s,t.root,options);}catch(const std::exception& e){
        std::string err=e.what();if(err.find("no native raster PTX/driver")!=err.npos||err.find("driver library libcuda.so.1 unavailable")!=err.npos||
           err.find("no CUDA devices accessible")!=err.npos||err.find("CUDA_ERROR_NO_DEVICE")!=err.npos){std::cout<<"SKIP unavailable: "<<err<<"\n";return 77;}throw;
    }
    check(r.backend=="cuda-raster" && r.linear_rgb.size()==2304,"wrong renderer or dimensions");
    auto red=at(r,48,24,24),blue=at(r,48,10,24);
    check(red.x>5*red.z&&blue.z>5*blue.x,"near/far depth or lighting wrong");
    auto rr=render_raster_cuda(s,t.root,options);
    check(std::memcmp(r.linear_rgb.data(),rr.linear_rgb.data(),r.linear_rgb.size()*sizeof(F3))==0,"nondeterministic");
    options.shadows=false;auto no=render_raster_cuda(s,t.root,options);int shadow_pixels=0;
    for(size_t i=0;i<no.linear_rgb.size();i++)shadow_pixels+=no.linear_rgb[i].z>r.linear_rgb[i].z+.04f;
    check(shadow_pixels>2,"occluder did not cast a shadow");
    options.samples=4;auto aa=render_raster_cuda(s,t.root,options);int edge_pixels=0;
    for(size_t i=0;i<aa.linear_rgb.size();i++)edge_pixels+=std::abs(aa.linear_rgb[i].z-no.linear_rgb[i].z)>.04;
    check(edge_pixels>2,"multisampling did not resolve edges");
    auto textured=setup();textured.materials[2].base_color_texture="split.ppm";
    std::ofstream(t.root/"split.ppm")<<"P3\n2 1\n255\n255 0 0  0 255 0\n";quad(textured,0,-2,1.8,2);
    auto tx=render_raster_cuda(textured,t.root,{48,48,1,false});auto l=at(tx,48,13,24),g=at(tx,48,34,24);
    check(l.x>1.5*l.y && g.y>1.5*g.x,"UV colour sampling wrong");
    auto pass=render_raster_cuda(s,t.root,{32,32,1,false,RasterMode::BaseColor});auto raw=at(pass,32,16,16);
    check(raw.x==1&&raw.y==0&&raw.z==0,"unlit base colour pass wrong");
    pass=render_raster_cuda(s,t.root,{32,32,1,false,RasterMode::WorldNormal});raw=at(pass,32,16,16);
    check(raw.x==.5f&&raw.y==.5f&&raw.z==1.f,"world normal display wrong");
    auto glass=setup();glass.materials[2].optical_model=2;glass.materials[2].ior=1.5;
    quad(glass,0,-4,2,0);quad(glass,0,-2,.5,2);
    const auto transparent=at(render_raster_cuda(glass,t.root,{32,32,1,false}),32,16,16);
    glass.materials[2].optical_model=0;
    const auto opaque=at(render_raster_cuda(glass,t.root,{32,32,1,false}),32,16,16);
    check(transparent.z>transparent.x*3&&opaque.x>transparent.x*2,"dielectric failed to reveal object behind");
    // A triangle with two vertices before the near plane, clipped on multiple sides.
    Scene clip=setup();quad(clip,0,-1,.7,1);auto& m=clip.meshes[0];m.indices={0,1,2};
    m.vertices[0].position={-1,-1,.2};m.vertices[1].position={1,-1,.2};m.vertices[2].position={0,.5,-1.};
    auto clipped=render_raster_cuda(clip,t.root,{48,48,1,false});int visible=0;
    for(auto c:clipped.linear_rgb)visible+=c.x>5*c.z;
    check(visible>20&&visible<2304,"near/sides clip lost triangle or filled the frame");
    auto start=std::chrono::steady_clock::now();auto h=render_raster_cuda(s,t.root,{1080,1920,1,true});
    auto sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    auto center=at(h,1080,540,960);
    check(h.linear_rgb.size()==2073600 && center.x>5*center.z,"native 1080x1920 coverage/depth failed");
    std::cout<<"PASS: native GPU raster, bounds, depth, determinism, texture, clip, glass, base-colour+normal passes, shadows="<<shadow_pixels
             <<" AA edge pixels="<<edge_pixels<<" native=1080x1920 GPU+sync_s="<<h.render_seconds<<" wall_s="<<sec<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
