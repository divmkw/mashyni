#include "meshyni/prepared_trace.hpp"
#include "meshyni/progressive.hpp"
#include "meshyni/raster.hpp"
#include "meshyni/render.hpp"
#include "meshyni/rt_brdf.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/trace_cache.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

using namespace meshyni;
using namespace meshyni::rt;
namespace fs=std::filesystem;
namespace {
using J=nlohmann::json;
void ck(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
template<class Fn> void rejects(Fn f,const char* why){try{f();}catch(const std::exception&){return;}throw std::runtime_error(why);}
struct Temp{
    fs::path dir;
    Temp(){for(int i=0;i<8;++i){dir=fs::temp_directory_path()/("meshyni_p38f_lights_"+std::to_string(std::random_device{}()));
        if(fs::create_directory(dir))return;}throw std::runtime_error("could not create temporary fixture directory");}
    ~Temp(){std::error_code ec;fs::remove_all(dir,ec);}
};
Scene fixture(){
    Scene s;s.camera={{0,0,3},{0,0,0},{0,1,0},40};
    s.light={{0,0,-1},{1,0,0},.6,0};
    s.additional_lights={{"fill",{{-.6,0,-1},{0,1,0},.8,0}},{"rim",{{.9,-.5,-1},{0,0,1},.95,0}}};
    s.materials.push_back({"gray",{.5,.5,.5},0,.65});
    Mesh m;m.name="plane";
    for(auto p:{Vec3{-4,-4,0},Vec3{4,-4,0},Vec3{4,4,0},Vec3{-4,4,0}})m.vertices.push_back({p,{0,0,1}});
    m.indices={0,1,2,0,2,3};s.meshes.push_back(m);s.nodes.push_back({"plane",-1,{}, {0}});
    return s;
}
TraceSettings settings(){return {16,16,1,1,111,1};}
F3 center(const TraceResult& r){return r.linear_rgb.at(8*16+8);}
bool near(F3 a,F3 b,float eps=1.e-5f){return max_component(abs_components(a-b))<eps;}
void same(const TraceResult& a,const TraceResult& b,const char* msg){
    ck(a.linear_rgb.size()==b.linear_rgb.size()&&std::memcmp(a.linear_rgb.data(),b.linear_rgb.data(),a.linear_rgb.size()*sizeof(F3))==0,msg);
}
std::string bytes(fs::path p){std::ifstream in(p,std::ios::binary);return {std::istreambuf_iterator<char>(in),{}};}
void io(const fs::path& dir){
    auto s=fixture();auto p=dir/"scene.json";save_scene(s,p);auto j=J::parse(bytes(p));
    ck(j.at("additional_lights").size()==2,"rig not saved");auto re=load_scene(p);
    ck(re.additional_lights.at(0).id=="fill"&&re.additional_lights.at(1).id=="rim","ID/order lost");
    same(render_pathtrace(s,dir,settings(),"cpu"),render_pathtrace(re,dir,settings(),"cpu"),"rig round trip changed pixels");
    re.additional_lights.clear();save_scene(re,p);ck(!J::parse(bytes(p)).contains("additional_lights"),"legacy serialization gained new field");
    auto legacy=load_scene(p);
    same(render_pathtrace(legacy,dir,settings(),"cpu"),render_pathtrace(re,dir,settings(),"cpu"),"legacy round trip");
    // Explicit inactive lights must not perturb jitter, direct light, or bounce RNG even at soft angular radii.
    auto off=legacy;off.additional_lights=s.additional_lights;
    for(auto& e:off.additional_lights){e.light.intensity=0;e.light.angular_radius_degrees=10;}
    auto ts=settings();ts.samples=4;ts.max_bounces=3;
    same(render_pathtrace(legacy,dir,ts,"cpu"),render_pathtrace(off,dir,ts,"cpu"),"legacy pixel or RNG drift");
    auto must_reject=[&](J m){std::ofstream(p)<<m;rejects([&]{load_scene(p);},"invalid extra lights accepted");};
    auto m=j;m["additional_lights"][1]["id"]="fill";must_reject(m);
    m=j;m["additional_lights"][0]["id"]="key";must_reject(m);
    m=j;m["additional_lights"][1]["direction"]={0,0,0};must_reject(m);
    m=j;m["additional_lights"][1]["unused"]=1;must_reject(m);
    m=j;m["additional_lights"].push_back(j["additional_lights"][0]);must_reject(m);
    m=j;m["additional_lights"]=J::object();must_reject(m);
    s=fixture();s.additional_lights[1].light.angular_radius_degrees=3;
    ck(center(render_pathtrace(s,dir,ts,"cpu")).z>.01f,"CPU cone light absent");
    rejects([&]{render_ppm(s,dir/"unsupported.ppm",{16,16});},"CPU preview silently ignored emitter radius");
    auto key=fixture();key.additional_lights.clear();auto all=fixture();
    render_ppm(key,dir/"key.ppm",{16,16});render_ppm(all,dir/"all.ppm",{16,16});
    auto a=bytes(dir/"key.ppm"),b=bytes(dir/"all.ppm");
    ck(a.size()==b.size()&&a.size()>16*16*3,"unexpected PPM");
    const std::size_t idx=a.size()-16*16*3+(8*16+8)*3;
    ck(a[idx]==b[idx]&&uint8_t(b[idx+1])>uint8_t(a[idx+1])+10&&uint8_t(b[idx+2])>uint8_t(a[idx+2])+10,"CPU preview ignored fill/rim");
}
template<class Render> void three(const Scene& full,Render render){
    auto black=full;black.light.intensity=0;black.additional_lights.clear();
    const auto ambient=center(render(black));auto sum=ambient;
    for(int i=0;i<3;++i) {
        auto isolated=black;isolated.light=i==0?full.light:full.additional_lights[i-1].light;
        const auto c=center(render(isolated))-ambient;
        ck((i==0?c.x:i==1?c.y:c.z)>.04f,"isolated emitter lacks power");
        sum=sum+c;
    }
    ck(near(center(render(full)),sum),"key/fill/rim did not add independently");
    auto away=full;away.additional_lights[0].light.direction={0,0,1};
    const auto dark=center(render(away));ck(dark.y<ambient.y+1.e-5f&&dark.x>ambient.x+.04f&&dark.z>ambient.z+.04f,"per-light direction ignored");
}
void cpu(const fs::path& dir){
    io(dir);auto s=fixture();three(s,[&](const Scene& sc){return render_pathtrace(sc,dir,settings(),"cpu");});
    auto prepared=PreparedTraceScene(s,dir);auto ref=render_prepared(prepared,settings(),"cpu");
    s.additional_lights.clear();same(ref,render_prepared(prepared,settings(),"cpu"),"prepared rig not immutable");
    auto p=ProgressivePlan{};p.width=16;p.height=16;p.total_spp=1;p.pass_spp=1;p.bounces=1;p.seed=111;p.backend="cpu";p.scene_revision="test-rig-v1";
    ProgressiveImage acc(p);render_progressive_batch(acc,prepared,nullptr,1);same(ref,acc.raw(),"progressive lost the rig");
    auto key_only=s;key_only.light.intensity=0;auto key_off=render_prepared(prepared,s.camera,key_only.light,settings(),"cpu");
    const auto c=center(key_off);ck(c.x==0&&c.y>.04&&c.z>.04,"key override dropped retained fill/rim");
}
void gpu(const fs::path& dir){
    auto f=fixture();auto ts=settings();ts.specialize_opaque=true;
    CudaTraceSession session;RasterCudaSession raster;
    auto cached=[&](const Scene& s){return render_pathtrace_cached(session,s,dir,ts,nullptr);};
    three(f,cached);
    auto reference=render_pathtrace(f,dir,ts,"cpu");auto accelerated=cached(f);
    ck(accelerated.backend=="cuda"&&accelerated.render_seconds>0,"not actual CUDA path tracing");
    for(std::size_t i=0;i<reference.linear_rgb.size();++i)ck(near(reference.linear_rgb[i],accelerated.linear_rgb[i],.001f),"opaque CUDA/CPU mismatch");
    ts.specialize_opaque=false;three(f,cached);
    three(f,[&](const Scene& s){return raster.render(s,dir,{16,16,1,true});});
    f.additional_lights[1].light.angular_radius_degrees=2.;auto cone=cached(f);
    ck(center(cone).z>.04f&&near(center(cone),center(render_pathtrace(f,dir,ts,"cpu")),.002f),"CUDA cone emitter parity");
    rejects([&]{raster.render(f,dir,{16,16,1,true});},"CUDA raster silently ignored soft emitter");
}
}
int main(int argc,char** argv){try{
    Temp t;if(argc==1)cpu(t.dir);else if(argc==2&&std::string_view(argv[1])=="--cuda"){
        if(cuda_diagnostic().find("embedded path-trace kernel")==std::string::npos){std::cout<<"SKIP native CUDA device/embedded PTX unavailable\n";return 77;}
        gpu(t.dir);
    }else throw std::runtime_error("expected no option or --cuda");
    std::cout<<"3.8F independent native light rig: PASS\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
