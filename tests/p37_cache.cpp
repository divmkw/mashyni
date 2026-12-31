#include "meshyni/trace_cache.hpp"
#include <cmath>
#include <chrono>
#include <iomanip>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
using namespace meshyni::rt;
namespace {
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
bool same(const TraceResult& a,const TraceResult& b){return a.linear_rgb.size()==b.linear_rgb.size()&&
    std::memcmp(a.linear_rgb.data(),b.linear_rgb.data(),a.linear_rgb.size()*sizeof(F3))==0;}
PackedScene fixture(){
    PackedScene s;
    s.materials.push_back({{.8f,.6f,.4f},0,.5f,0});
    s.triangles.push_back({{{-1,-1,0},{1,-1,0},{0,1,0}},{{0,0,1},{0,0,1},{0,0,1}},{{0,0},{1,0},{0,1}},0});
    s.nodes.push_back({{-1,-1,-.01f},{1,1,.01f},-1,-1,0,1});
    s.textures.push_back({1,1,0});
    s.pixels.resize(16384,{.6f,.7f,.8f});s.pixels[1]={1,0,0};
    return s;
}
Params params(){return {{0,0,3},{0,0,-1},{1,0,0},{0,1,0},.7f,1.f,{0,0,1},{1,1,1},2.f,40,40,2,2,123};}
}
int main(){
    try{
        auto s=fixture();auto p=params();
        CudaTraceSession session;TraceCacheStats stats;
        auto invalid=p;invalid.width=2049;bool rejected=false;
        try{session.trace(s,invalid,&stats);}catch(const std::runtime_error&){rejected=true;}
        check(rejected,"invalid settings not rejected");check(stats.device_allocations==0,"allocated before validation");
        PackedScene broken=s;broken.nodes.clear();rejected=false;
        try{session.trace(broken,p);}catch(const std::runtime_error&){rejected=true;}
        check(rejected,"mismatched geometry/BVH accepted");
        const auto diag=cuda_diagnostic();std::cout<<diag<<"\n";
        if(diag.find("embedded path-trace kernel")==std::string::npos)return 77;
        auto cold=session.trace(s,p,&stats);
        check(stats.device_allocations==8&&stats.init_seconds>0,"cold allocations");
        const auto resident=stats.resident_device_bytes;
        std::cout<<"cold seconds="<<stats.total_seconds<<" init="<<stats.init_seconds<<" upload_B="<<stats.uploaded_scene_bytes<<" resident_B="<<resident<<'\n';
        auto reference=[&](const TraceResult& frame){
            check(same(frame,trace_cuda(s,p)),"cached output differs from fresh one-shot");
        };
        reference(cold);
        auto cpu=trace_cpu(s,p,1);double num=0,den=0;
        for(std::size_t i=0;i<cpu.linear_rgb.size();++i){
            auto c=cpu.linear_rgb[i],g=cold.linear_rgb[i];
            for(auto e:{c.x-g.x,c.y-g.y,c.z-g.z})num+=double(e)*e;
            den+=double(c.x)*c.x+double(c.y)*c.y+double(c.z)*c.z;
        }
        std::cout<<"CPU/GPU NRMSE="<<std::sqrt(num/den)<<'\n';
        check(den>0&&std::sqrt(num/den)<.02,"CPU/GPU parity");
        auto duplicate=s; // different host addresses must not force an upload
        auto warm=session.trace(duplicate,p,&stats);
        check(same(cold,warm)&&stats.device_allocations==0&&stats.uploaded_scene_bytes==0&&stats.unchanged_scene_arrays==5&&stats.init_seconds==0,"unchanged scene");
        std::cout<<"warm seconds="<<stats.total_seconds<<" prepare="<<stats.upload_seconds<<" kernel="<<stats.kernel_seconds<<" readback="<<stats.readback_seconds<<" scene upload_B="<<stats.uploaded_scene_bytes<<'\n';
        auto changed=[&](const TraceResult& before,std::size_t bytes){
            auto now=session.trace(s,p,&stats);
            check(stats.uploaded_scene_bytes==bytes&&stats.unchanged_scene_arrays==4&&stats.device_allocations==0,"dirty accounting");
            check(!same(before,now),"fixture mutation did not affect image");reference(now);return now;
        };
        s.triangles[0].p[2].x=.7f;auto geom=changed(warm,sizeof(Triangle));
        s.materials[0].base_color={.1f,1,.1f};auto mat=changed(geom,sizeof(Surface));
        s.pixels[0]={.2f,.3f,.9f};auto pix=changed(mat,64u<<10);
        s.textures[0].offset=1;auto desc=changed(pix,sizeof(Texture));
        s.nodes[0].lo={12,12,12};s.nodes[0].hi={13,13,13};auto bounds=changed(desc,sizeof(BvhNode));(void)bounds;
        s.nodes[0].lo={-1,-1,-.01f};s.nodes[0].hi={1,1,.01f};
        // Shrinking the retained buffer must leave no old texel addresses in View.
        s.pixels.resize(2);auto small=session.trace(s,p,&stats);reference(small);
        check(stats.device_allocations==1&&stats.resident_device_bytes<resident,"shrunk texture buffer or counters");
        ++p.seed;p.width=48;auto resized=session.trace(s,p,&stats);reference(resized);
        check(stats.device_allocations==1&&stats.uploaded_scene_bytes==0,"new dimensions should resize only output");
        p.origin.x+=.19f;auto camera=session.trace(s,p,&stats);reference(camera);
        check(!same(resized,camera)&&stats.device_allocations==0&&stats.uploaded_scene_bytes==0,"camera-only change stale or re-uploaded scene");
        session.reset();auto restarted=session.trace(s,p,&stats);check(stats.device_allocations==8&&same(camera,restarted),"reset/reinit");
        // Matched fixture and per-frame bitwise comparisons. This tiny fixture
        // isolates driver/transfer overhead; it does not predict final render FPS.
        session.reset();s=fixture();p=params();p.width=96;p.height=64;p.aspect=1.5f;p.samples=4;p.max_bounces=3;
        using Clock=std::chrono::steady_clock;
        std::cout<<std::setprecision(9)<<"frame,legacy_wall_s,cache_wall_s,init_s,prepare_s,kernel_s,dtoh_s,scene_upload_B,allocs,resident_B,bit_exact\n";
        double plain=0,persist=0;
        std::array<TraceResult,5> baseline;
        std::array<double,5> before{};
        for(int i=0;i<5;++i){
            p.origin.x=.04f*i;
            auto start=Clock::now();baseline[i]=trace_cuda(s,p);
            before[i]=std::chrono::duration<double>(Clock::now()-start).count();plain+=before[i];
        }
        for(int i=0;i<5;++i){
            p.origin.x=.04f*i;
            auto start=Clock::now();auto frame=session.trace(s,p,&stats);
            auto now=std::chrono::duration<double>(Clock::now()-start).count();persist+=now;
            check(same(frame,baseline[i]),"camera sequence: fresh and retained image mismatch");
            std::cout<<i<<','<<before[i]<<','<<now<<','<<stats.init_seconds<<','<<stats.upload_seconds<<','<<stats.kernel_seconds<<','<<stats.readback_seconds<<','<<stats.uploaded_scene_bytes<<','<<stats.device_allocations<<','<<stats.resident_device_bytes<<",1\n";
        }
        // Charge retained context destruction once (each one-shot already included it).
        const auto t=Clock::now();session.reset();persist+=std::chrono::duration<double>(Clock::now()-t).count();
        std::cout<<"matched totals including teardown: legacy_s="<<plain<<" cache_s="<<persist<<" ratio="<<plain/persist<<'\n';
        std::cout<<"PASS: geometry, BVH, material, texture descriptor, partial texels, params, resized buffers, release/reinit.\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
