#include "meshyni/rt_trace_shared.hpp"
#include "meshyni/prepared_trace.hpp"
#include "meshyni/trace_cache.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace meshyni;
using namespace meshyni::rt;

static void ck(bool v,const char* msg) {
    if(!v) throw std::runtime_error(msg);
}
static bool exact(F3 x,F3 y) {
    return std::memcmp(&x,&y,sizeof(F3))==0;
}
static void shared_kernel_oracle() {
    // One textured, normal-mapped opaque triangle. Ray origins cross its edge;
    // test both miss/termination and actual reflected bounce RNG consumption.
    Triangle tri{};
    tri.p[0]={-1,-1,0};tri.p[1]={1,-1,0};tri.p[2]={0,1,0};
    tri.uv[0]={0,0};tri.uv[1]={1,0};tri.uv[2]={.5f,1};
    for(auto& n:tri.n)n={0,0,1};
    BvhNode leaf{{-1,-1,-1e-6f},{1,1,1e-6f},-1,-1,0,1};
    Surface mat{};mat.base_color={.7f,.4f,.2f};mat.roughness=.39f;mat.metallic=.31f;
    mat.texture=0;mat.normal_texture=1;
    Texture tex[2]={{2,2,0},{1,1,4}};F3 pixels[5]={{1,.1f,.1f},{.3f,1,.2f},{.2f,.2f,1},{.7f,.9f,1},{.58f,.49f,.94f}};
    View view{&tri,&leaf,&mat,tex,pixels,1,1,1,2,5};
    Params p{};p.width=25;p.height=21;p.samples=7;p.max_bounces=5;p.seed=17;
    p.origin={0,0,2};p.forward={0,0,-1};p.right={1,0,0};p.up={0,1,0};
    p.tan_half_y=.66f;p.aspect=1.2f;p.toward_light=normalize({.2f,.3f,1});p.light_color={.95f,.91f,.72f};
    for(int trav:{0,1}) for(int sample:{0,1}) for(float intensity:{0.f,1.7f}) for(float cone:{0.f,.04f}) {
        p.traversal_mode=trav;p.sampling_mode=sample;p.light_intensity=intensity;p.light_cone_one_minus_cos=cone;
        for(int y=0;y<p.height;++y) for(int x=0;x<p.width;++x)
            ck(exact(trace_pixel(view,p,x,y),trace_pixel<true>(view,p,x,y)),"raw RGB bit mismatch on specialized host mirror");
        for(int i=0;i<97;++i){
            unsigned a=seed_rng(593u+i),b=a;
            Ray ray{{-.9f+.021f*i,.04f,1.f},{0,0,-1}};
            const auto full=trace_sample(view,p,ray,a);
            const auto fast=trace_sample<true>(view,p,ray,b);
            ck(exact(full,fast)&&a==b,"sample RNG/state or value differs");
        }
        for(F3 direction:{F3{0,0,-1},F3{0,1,0}}) {
            const F3 start{0,0,1};
            const auto a=trace_light_visibility(view,start,direction,trav);
            const auto b=trace_light_visibility<true>(view,start,direction,trav);
            ck(a==b,"visibility differs");
        }
    }
}

#ifndef MESHYNI_OPAQUE_HOST_ORACLE_ONLY
static Scene fixture() {
    Scene s;s.materials.push_back({"ordinary",{.7,.3,.2},.25,.4});
    Mesh t;t.name="triangle";
    t.vertices={{{-1,-1,0},{0,0,1},{0,0}},{{1,-1,0},{0,0,1},{1,0}},{{0,1,0},{0,0,1},{.5,1}}};
    t.indices={0,1,2};s.meshes.push_back(t);s.nodes.push_back({"object",-1,{}, {0}});
    s.camera.position={0,0,2};s.camera.target={0,0,0};s.light.direction={-.2,-.3,-1};
    return s;
}

static void snapshot_certificates(bool require_cuda) {
    Scene s=fixture();PreparedTraceScene plain(s,".");
    ck(plain.opaque_isotropic_eligible(),"ordinary scene should be eligible");
    s.materials.front().anisotropy=.3;PreparedTraceScene aniso(s,".");
    s.materials.front().anisotropy=0;s.materials.front().optical_model=1;PreparedTraceScene tissue(s,".");
    s.materials.front().optical_model=2;PreparedTraceScene glass(s,".");
    s.materials.front().optical_model=0;
    s.materials.push_back(s.materials.front());s.materials.back().optical_model=2;PreparedTraceScene mixed(s,".");
    ck(!aniso.opaque_isotropic_eligible()&&!tissue.opaque_isotropic_eligible()&&
       !glass.opaque_isotropic_eligible()&&!mixed.opaque_isotropic_eligible(),
       "uncertified material, including unused, must select general");
    ck(plain.opaque_isotropic_eligible(),"editing source mutated immutable certificate");
    if(!require_cuda) return;
    CudaTraceSession session;TraceSettings s0;s0.width=45;s0.height=33;s0.samples=5;s0.max_bounces=4;
    s0.cuda_batch=CudaBatchMode::offline;s0.cached_traversal=true;
    for(auto* snap:{&plain,&aniso,&tissue,&glass,&mixed,&plain}){
        TraceCacheStats general{},selected{};s0.specialize_opaque=false;
        auto a=render_prepared(*snap,s0,"cuda",&session,&general);s0.specialize_opaque=true;
        auto b=render_prepared(*snap,s0,"cuda",&session,&selected);
        ck(a.backend=="cuda"&&b.backend=="cuda","explicit CUDA required");
        ck(a.linear_rgb.size()==b.linear_rgb.size()&&
           std::memcmp(a.linear_rgb.data(),b.linear_rgb.data(),a.linear_rgb.size()*sizeof(F3))==0,
           "specialized/fallback render must match general raw RGB bits");
        ck(!general.used_opaque_kernel&&selected.used_opaque_kernel==snap->opaque_isotropic_eligible(),"dispatch certificate mismatch");
        ck(general.kernel_registers_per_thread>0&&selected.kernel_registers_per_thread>0,"expected JIT attributes");
        std::cout<<"selected="<<(selected.used_opaque_kernel?"opaque":"general")<<" regs/thread="<<selected.kernel_registers_per_thread
                 <<" local_B/thread="<<selected.kernel_local_bytes_per_thread<<" reference_regs="<<general.kernel_registers_per_thread
                 <<" reference_local_B="<<general.kernel_local_bytes_per_thread<<" dispatch_sync_s="<<selected.kernel_seconds<<"\n";
    }
}
#endif
int main(int argc,char** argv) try {
    const bool gpu=argc==2&&std::string_view(argv[1])=="--require-cuda";ck(argc==1||gpu,"use --require-cuda or no arguments");
    shared_kernel_oracle();
#ifndef MESHYNI_OPAQUE_HOST_ORACLE_ONLY
    snapshot_certificates(gpu);
#else
    ck(!gpu,"standalone host test cannot run GPU entry");
#endif
    std::cout<<"opaque specialization tests passed (CUDA "<<(gpu?"required":"not run")<<")\n";return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
