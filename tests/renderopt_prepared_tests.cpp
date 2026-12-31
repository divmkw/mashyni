#include "meshyni/prepared_trace.hpp"
#include "meshyni/progressive.hpp"
#include "meshyni/trace_cache.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>

using namespace meshyni;
using namespace meshyni::rt;
namespace fs = std::filesystem;
namespace {
void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
template<class F> void reject(F f,const char* msg) {
    try { f(); } catch(const std::exception&) { return; } throw std::runtime_error(msg);
}
bool equal(const TraceResult& a,const TraceResult& b) {
    return a.backend==b.backend && a.linear_rgb.size()==b.linear_rgb.size() &&
           linear_error(a.linear_rgb,b.linear_rgb).max_absolute==0.;
}
struct Temp {
    fs::path dir;
    Temp() {
        auto t=std::chrono::steady_clock::now().time_since_epoch().count();
        for(int i=0;i<100;i++) {
            auto p=fs::temp_directory_path()/("meshyni_prepared_"+std::to_string(t)+"_"+std::to_string(i));
            if(fs::create_directory(p)) { dir=std::move(p);return; }
        }
        throw std::runtime_error("fixture creation failed");
    }
    ~Temp() { std::error_code ec;fs::remove(dir/"tile.ppm",ec);fs::remove(dir,ec); }
    void texture(const char* rgb) {
        std::ofstream out(dir/"tile.ppm",std::ios::binary);out<<"P3\n1 1\n255\n"<<rgb<<'\n';out.close();
        require(bool(out),"fixture texture write failed");
    }
};
Scene scene() {
    Scene s;
    Material mat;mat.base_color={1,1,1};mat.base_color_texture="tile.ppm";
    s.materials.push_back(mat);
    Mesh m;m.name="triangle";
    m.vertices={ {{-1,-1,0},{0,0,1},{0,0}}, {{1,-1,0},{0,0,1},{1,0}}, {{0,1,0},{0,0,1},{0,1}} };
    m.indices={0,1,2};s.meshes.push_back(m);
    Node n;n.meshes={0};s.nodes.push_back(n);
    s.camera.position={0,0,3};s.camera.target={0,0,0};
    s.light.direction={-.2,-.3,-1};
    return s;
}
void run(const std::string& backend) {
    Temp t;t.texture("255 000 000");auto s=scene();const auto source=s;
    TraceSettings cfg;cfg.width=20;cfg.height=16;cfg.threads=1;cfg.samples=4;cfg.max_bounces=2;
    PreparedTraceScene snap(s,t.dir);
    CudaTraceSession session;
    auto* gpu=backend=="cuda"?&session:nullptr;
    TraceCacheStats stats{};
    auto old=render_prepared(snap,cfg,backend,gpu,gpu?&stats:nullptr);
    require(equal(old,render_pathtrace(s,t.dir,cfg,backend)),"fresh vs prepared mismatch");
    if(gpu) {
        auto ref=render_prepared(snap,cfg,"cpu");
        require(linear_error(old.linear_rgb,ref.linear_rgb).rmse<0.01,"CPU/CUDA divergence");
        require(stats.device_allocations>0,"cold session did not allocate");
    }
    auto moved=s.camera;moved.position.x=.8;
    auto light=s.light;light.intensity=.4;
    auto dynamic=render_prepared(snap,moved,light,cfg,backend,gpu,gpu?&stats:nullptr);
    require(!equal(old,dynamic),"changed camera/light had no effect");
    if(gpu) require(stats.device_allocations==0 && stats.uploaded_scene_bytes==0,"camera/light changed static uploads");
    auto dynamic_ref=s;dynamic_ref.camera=moved;dynamic_ref.light=light;
    require(equal(dynamic,render_pathtrace(dynamic_ref,t.dir,cfg,backend)),"view update vs fresh mismatch");
    auto bad_cam=moved;bad_cam.fov_y_degrees=180;
    reject([&]{render_prepared(snap,bad_cam,light,cfg,backend,gpu);},"invalid view accepted");
    auto bad_light=light;bad_light.intensity=-1;
    reject([&]{render_prepared(snap,moved,bad_light,cfg,backend,gpu);},"invalid light accepted");
    auto invalid=cfg;invalid.width=2049;
    reject([&]{render_prepared(snap,invalid,backend,gpu);},"invalid dimensions accepted");
    auto edited=[&](const Scene& e,const char* why){
        auto fresh=render_pathtrace(e,t.dir,cfg,backend);
        require(!equal(old,fresh),why);
        require(equal(old,render_prepared(snap,cfg,backend,gpu)),"snapshot aliased source mutation");
    };
    s.meshes[0].vertices[0].position.x=0;edited(s,"geometry reprepare unchanged");
    s=source;s.nodes[0].local=translation({.6,0,0});edited(s,"transform reprepare unchanged");
    s=source;s.materials[0].base_color={.2,1,1};edited(s,"material reprepare unchanged");
    s=source;s.camera=moved;s.light=light;edited(s,"default camera/light alias");
    s=source;
    const auto file=t.dir/"tile.ppm";const auto old_time=fs::last_write_time(file);
    t.texture("000 000 255");fs::last_write_time(file,old_time);
    edited(s,"same size/mtime replacement reused stale texture");
    fs::remove(file);
    reject([&]{PreparedTraceScene missing(s,t.dir);},"missing dependency accepted");
    require(equal(old,render_prepared(snap,cfg,backend,gpu)),"stored decoded texture not retained after deletion");
    t.texture("255 000 000");

    auto alt=cfg;alt.bvh_mode=BvhBuildMode::sah12;alt.cuda_batch=CudaBatchMode::offline;
    alt.cached_traversal=true;alt.stratified_sampling=true;
    PreparedTraceScene sah(s,t.dir,alt.bvh_mode);
    reject([&]{render_prepared(snap,alt,backend,gpu);},"wrong BVH snapshot accepted");
    require(equal(render_prepared(sah,alt,backend,gpu),render_pathtrace(s,t.dir,alt,backend)),"opt-in dispatch parity");

    auto sequence=[&](ProgressivePlan p, const PreparedTraceScene& prepared,bool alternate) {
        ProgressiveImage expected(p),im(p);
        while(!expected.finished())render_progressive_batch(expected,s,t.dir,1);
        render_progressive_batch(im,prepared,gpu,1);
        PreparedTraceScene other(s,t.dir,p.bvh_mode);
        reject([&]{render_progressive_batch(im,other,gpu,1);},"changed snapshot in accumulated image");
        require(im.samples()==p.pass_spp,"rejected batch advanced accumulator");
        std::stringstream bytes;im.save(bytes);const auto raw=bytes.str();
        require(raw.substr(0,8)==(alternate?"P37ACC02":"P36ACC01"),"unexpected checkpoint format");
        auto wrong=p;wrong.stratified_sampling=!wrong.stratified_sampling;
        reject([&]{std::istringstream bad(raw);ProgressiveImage::resume(bad,wrong);},"checkpoint sampling mismatch accepted");
        auto resumed=ProgressiveImage::resume(bytes,p);
        PreparedTraceScene same_owner=prepared;
        while(!im.finished())render_progressive_batch(im,same_owner,gpu,1);
        while(!resumed.finished())render_progressive_batch(resumed,other,gpu,1);
        require(equal(expected.raw(),im.raw()) && equal(expected.raw(),resumed.raw()),"progressive pass/seed/resume mismatch");
    };
    ProgressivePlan p{20,16,5,2,2,42,"prepared-fixture-v1",backend,10000};
    sequence(p,snap,false);
    p.bvh_mode=alt.bvh_mode;p.cuda_batch=alt.cuda_batch;p.cached_traversal=true;p.stratified_sampling=true;
    sequence(p,sah,true);
}
}
int main(int argc,char** argv) {
    try {
        const bool cuda=argc==2 && std::string_view(argv[1])=="--cuda";
        require(argc==1 || cuda,"usage: renderopt_prepared_tests [--cuda]");
        if(cuda && cuda_diagnostic().find("embedded path-trace kernel")==std::string::npos) return 77;
        run(cuda?"cuda":"cpu");
        std::cout<<"Prepared snapshot, camera/light update, texture and progressive parity tests passed\n";return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
