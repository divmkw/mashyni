#include "meshyni/trace_cache.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace meshyni::rt;
namespace {
void check(bool ok, const char* why) { if(!ok) throw std::runtime_error(why); }
bool equal(const TraceResult& a,const TraceResult& b) {
    return a.linear_rgb.size()==b.linear_rgb.size() &&
           !std::memcmp(a.linear_rgb.data(),b.linear_rgb.data(),a.linear_rgb.size()*sizeof(F3));
}
template<class Fn> void rejects(Fn f,const char* expected) {
    try { f(); } catch(const std::runtime_error& e) {
        if(std::string(e.what()).find(expected)!=std::string::npos)return;
        throw;
    }
    throw std::runtime_error("expected failure before device access");
}
void check_dispatch(const TraceCacheStats& s,std::size_t pixels,std::size_t capacity) {
    check(s.batch_pixels==capacity,"unexpected batch capacity");
    check(s.kernel_launches==(pixels+capacity-1)/capacity,"missing or extra CUDA launches");
    check(s.max_launch_wall_seconds>=0 && s.max_launch_wall_seconds<=s.kernel_seconds,"invalid host timing");
}
}
int main() {
    try {
        PackedScene scene;
        scene.materials.push_back({{.8f,.3f,.2f},0,.55f,-1});
        scene.triangles.push_back({{{-1,-1,0},{1,-1,0},{0,1,0}},{{0,0,1},{0,0,1},{0,0,1}},{{0,0},{1,0},{0,1}},0});
        scene.nodes.push_back({{-1,-1,-.01f},{1,1,.01f},-1,-1,0,1});
        Params p{{0,0,3},{0,0,-1},{1,0,0},{0,1,0},.7f,1.f,{0,0,1},{1,1,1},2.f,129,257,32,4,321};
        p.aspect=float(p.width)/float(p.height);
        constexpr auto invalid=static_cast<CudaBatchMode>(17);
        CudaTraceSession session;
        TraceCacheStats stats;
        stats.batch_pixels=42;
        rejects([&]{session.trace(scene,p,&stats,invalid);},"invalid CUDA batch mode");
        rejects([&]{trace_cuda(scene,p,invalid);},"invalid CUDA batch mode");
        auto bad=p;bad.traversal_mode=3;
        rejects([&]{session.trace(scene,bad,&stats);},"invalid sampling or traversal mode");
        bad=p;bad.sampling_mode=-1;
        rejects([&]{session.trace(scene,bad,&stats);},"invalid sampling or traversal mode");
        check(!stats.batch_pixels && !stats.kernel_launches && !stats.device_allocations,"failed call exposed stale stats");

        if(cuda_diagnostic().find("embedded path-trace kernel")==std::string::npos) {
            std::cout<<"Passed invalid-policy tests; CUDA parity unavailable\n";return 77;
        }
        const auto n=std::size_t(p.width)*p.height;
        auto legacy=session.trace(scene,p,&stats);check_dispatch(stats,n,8192);
        auto interactive=session.trace(scene,p,&stats,CudaBatchMode::interactive);
        check(equal(legacy,interactive),"explicit interactive changed default output");
        // Prime the device with a deliberately different image before testing a partial final offline tile;
        // a stale last row must not pass merely because the two modes share output storage.
        auto shifted=p;shifted.up={0,-1,0};shifted.right={-1,0,0};shifted.seed=987;
        auto other=session.trace(scene,shifted,&stats);
        check(std::memcmp(&legacy.linear_rgb.back(),&other.linear_rgb.back(),sizeof(F3))!=0,"tail fixture not discriminating");
        auto offline=session.trace(scene,p,&stats,CudaBatchMode::offline);check_dispatch(stats,n,32768);
        check(stats.device_allocations==0 && stats.uploaded_scene_bytes==0,"policy switch re-uploaded static scene");
        check(equal(legacy,offline),"partial offline tile or linear radiance mismatched");
        check(equal(legacy,trace_cuda(scene,p,CudaBatchMode::offline)),"one-shot offline differs");

        // High work per pixel: 4x 682, not always 32768, and a new odd tail.
        p.samples=128;p.max_bounces=12;p.width=29;p.height=101;p.aspect=29.f/101;
        const auto n2=std::size_t(p.width)*p.height;
        offline=session.trace(scene,p,&stats,CudaBatchMode::offline);check_dispatch(stats,n2,2728);
        check(equal(offline,session.trace(scene,p,&stats)),"resized frame lost parity");check_dispatch(stats,n2,682);
        // At low work the legacy path already reaches the hard pixel ceiling.
        p.width=p.height=p.samples=p.max_bounces=1;p.aspect=1.f;
        offline=session.trace(scene,p,&stats,CudaBatchMode::offline);check_dispatch(stats,1,32768);
        check(equal(offline,session.trace(scene,p,&stats)),"single-pixel mismatch");check_dispatch(stats,1,32768);
        std::cout<<"PASS: interactive/offline linear RGB bit-identical, partial tails, capacity, cache reuse, one-shot, resize\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
