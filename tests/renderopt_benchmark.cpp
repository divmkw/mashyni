// Manual serial CUDA benchmark. No CTest GPU reservation and no overwrites.
#include "meshyni/prepared_trace.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/trace_cache.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace meshyni;
using namespace meshyni::rt;
using Clock = std::chrono::steady_clock;

static void check(bool condition,const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}
static double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
static unsigned bounded(const char* token,unsigned high) {
    std::string_view text(token);
    unsigned result{};
    auto [end,err]=std::from_chars(text.data(),text.data()+text.size(),result);
    check(err==std::errc{} && end==text.data()+text.size() && result && result<=high,
          "explicit numerical setting out of bounds");
    return result;
}
struct Metrics {std::uint64_t changed{};double relative{},peak{};};
static Metrics compare(const TraceResult& a,const TraceResult& b) {
    check(!a.linear_rgb.empty() && a.linear_rgb.size()==b.linear_rgb.size(),"linear image size mismatch");
    long double energy=0,error=0; Metrics m;
    for(std::size_t i=0;i<a.linear_rgb.size();i++) {
        auto x=a.linear_rgb[i],y=b.linear_rgb[i];
        const std::array<float,3> u{x.x,x.y,x.z},v{y.x,y.y,y.z};
        for(unsigned j=0;j<3;j++) {
            check(std::isfinite(u[j])&&std::isfinite(v[j])&&u[j]>=0&&v[j]>=0,"nonfinite/negative radiance");
            double d=static_cast<double>(u[j])-v[j];
            m.changed+=std::bit_cast<std::uint32_t>(u[j])!=std::bit_cast<std::uint32_t>(v[j]);
            energy+=static_cast<double>(u[j])*u[j]; error+=d*d;
            m.peak=std::max(m.peak,std::abs(d));
        }
    }
    check(energy>0,"zero-energy frame");
    m.relative=std::sqrt(static_cast<double>(error/energy));
    return m;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end()); auto n=v.size();
    return n%2?v[n/2]:(v[n/2-1]+v[n/2])*.5;
}
struct Sample { TraceResult image; double total{}; };
int main(int argc,char** argv) try {
    if(argc!=3 && (argc<8 || argc>11)) {
        std::cerr<<"usage: renderopt_benchmark native.scene.json NEW_OUT [width height spp bounces pairs [legacy|cached [median|sah12 [interactive|offline]]]]\n";
        return 2;
    }
    fs::path file=fs::absolute(argv[1]),out=fs::absolute(argv[2]);
    TraceSettings a;
    a.width=640;a.height=640;a.samples=32;a.max_bounces=4;a.seed=42;
    unsigned pairs=3;
    if(argc>=8) {a.width=bounded(argv[3],2048);a.height=bounded(argv[4],2048);
        a.samples=bounded(argv[5],128);a.max_bounces=bounded(argv[6],12);pairs=bounded(argv[7],10);}
    check(std::uint64_t(a.width)*a.height<=2097152 &&
          std::uint64_t(a.width)*a.height*a.samples*a.max_bounces<=128000000,"trace exceeds bounded work budget");
    std::string traversal=argc>=9?argv[8]:"cached", bvh=argc>=10?argv[9]:"sah12", batch=argc>=11?argv[10]:"offline";
    check(traversal=="legacy"||traversal=="cached","invalid traversal");
    check(bvh=="sah12"||bvh=="median","invalid builder");
    check(batch=="offline"||batch=="interactive","invalid scheduler");
    check(fs::is_regular_file(file),"missing scene");
    check(fs::create_directory(out),"output directory must be new");
    TraceSettings b=a;
    b.bvh_mode=bvh=="sah12"?BvhBuildMode::sah12:BvhBuildMode::median;
    b.cuda_batch=batch=="offline"?CudaBatchMode::offline:CudaBatchMode::interactive;
    b.cached_traversal=traversal=="cached";
    // Both arms read the same prebuilt input once; no generator, no golden-image outsourcing.
    auto t=Clock::now(); auto scene=load_scene(file);
    double load=seconds(t);
    t=Clock::now(); PreparedTraceScene snapA(scene,file.parent_path(),a.bvh_mode); double prepA=seconds(t);
    t=Clock::now(); PreparedTraceScene snapB(scene,file.parent_path(),b.bvh_mode); double prepB=seconds(t);
    std::cout<<std::fixed<<std::setprecision(9)<<"CONFIG width="<<a.width<<" height="<<a.height
             <<" spp="<<a.samples<<" bounces="<<a.max_bounces<<" seed="<<a.seed
             <<" pairs_per_series="<<pairs<<" backend=cuda sampler=random A=median/interactive/legacy B="
             <<bvh<<"/"<<batch<<"/"<<traversal<<" shared_scene_load_s="<<load
             <<" prepared_A_s="<<prepA<<" prepared_B_s="<<prepB<<std::endl;
    std::array<CudaTraceSession,2> sessions;
    check(cuda_diagnostic().find("embedded path-trace kernel")!=std::string::npos,"required CUDA kernel unavailable");
    auto take=[&](unsigned arm, const Camera& cam,const std::string& id,bool warm) {
        char label=arm?'B':'A';std::string name=id+"_"+label+".png";
        TraceCacheStats m; auto begin=Clock::now();
        auto image=render_prepared(arm?snapB:snapA,cam,scene.light,arm?b:a,"cuda",&sessions[arm],&m);
        auto render=seconds(begin); check(image.backend=="cuda","unexpected backend");
        if(warm)check(m.uploaded_scene_bytes==0 && m.device_allocations==0,"unexpected warm geometry upload/allocation");
        auto write=Clock::now();write_trace_image(out/name,image,a.width,a.height,a.exposure);
        auto written=seconds(write), total=seconds(begin);
        std::cout<<"FRAME id="<<id<<" arm="<<label<<" render_s="<<render<<" png_s="<<written
                 <<" frame_with_png_s="<<total<<" init_s="<<m.init_seconds<<" upload_s="<<m.upload_seconds
                 <<" dispatch_sync_s="<<m.kernel_seconds<<" readback_s="<<m.readback_seconds
                 <<" scene_upload_B="<<m.uploaded_scene_bytes<<" bytes_explicit="<<m.resident_device_bytes
                 <<" batch_pixels="<<m.batch_pixels<<" launches="<<m.kernel_launches
                 <<" max_launch_wall_s="<<m.max_launch_wall_seconds<<std::endl;
        return Sample{std::move(image),total};
    };
    bool parity=true;
    auto quality=[&](const std::string& id,const TraceResult& x,const TraceResult& y) {
        auto m=compare(x,y);
        bool ok=m.relative<=1e-5;
        if(bvh=="median" && traversal=="legacy")ok=ok && m.changed==0;
        parity=parity && ok;
        std::cout<<"QUALITY id="<<id<<" raw_rel_l2="<<m.relative<<" max_delta="<<m.peak
                 <<" changed_channels="<<m.changed<<" acceptance="<<(ok?"pass":"fail")<<std::endl;
    };
    auto coldA=take(0,scene.camera,"first",false);
    auto coldB=take(1,scene.camera,"first",false);
    quality("first",coldA.image,coldB.image);
    for(unsigned series=0;series<2;series++) {
        std::array<std::vector<double>,2> times;std::vector<double> ratios;
        for(unsigned i=0;i<pairs;i++){
            auto cam=scene.camera;std::string kind=series?"camera":"static",id=kind+std::to_string(i);
            if(series){double distance=std::hypot(cam.position.x-cam.target.x,cam.position.z-cam.target.z);
                cam.position.x+=std::max(.1,distance)*(.045+.009*i)*(i%2?-1.:1.);}
            // Alternate A/B then B/A (invert ordering for moving-camera series).
            unsigned first=(i+series)%2;std::array<Sample,2> p;
            p[first]=take(first,cam,id,true);p[1-first]=take(1-first,cam,id,true);
            for(unsigned k=0;k<2;k++){
                auto diff=compare(k?coldB.image:coldA.image,p[k].image);
                check(series ? diff.changed>0 : diff.changed==0, "camera not moving or static repeat not bit-exact");
                times[k].push_back(p[k].total);
            }
            ratios.push_back(p[0].total/p[1].total);
            quality(id,p[0].image,p[1].image);
        }
        std::cout<<"SUMMARY scope="<<(series?"camera":"static")<<" pairs="<<pairs
                 <<" A_median_frame_with_png_s="<<median(times[0])<<" B_median_frame_with_png_s="<<median(times[1])
                 <<" paired_speedup_median="<<median(ratios)<<" paired_speedup_range="
                 <<*std::min_element(ratios.begin(),ratios.end())<<":"<<*std::max_element(ratios.begin(),ratios.end())<<std::endl;
    }
    std::cout<<"RESULT same_native_linear_integrator="<<(parity?"pass":"FAIL")<<" blender_comparison=not_measured\n";
    return parity?0:1;
} catch(const std::exception& e) {std::cerr<<"renderopt_benchmark: "<<e.what()<<'\n';return 1;}
