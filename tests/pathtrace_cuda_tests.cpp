#include "meshyni/pathtrace.hpp"
#include "meshyni/rt_brdf.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace meshyni::rt;
namespace {
void check(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
PackedScene example() {
    PackedScene s;
    s.materials={{{.8f,.7f,.3f},.25f,.4f,0},{{.2f,.55f,.8f},.8f,.22f,-1}};
    s.textures={{2,2,0}};s.pixels={{1,.1f,.1f},{.1f,1,.2f},{.2f,.3f,1},{.9f,.9f,.9f}};
    auto tri=[](F3 a,F3 b,F3 c,int m) {
        const F3 n=normalize(cross(b-a,c-a));
        return Triangle{{a,b,c},{n,n,n},{{0,0},{1,0},{0,1}},m};
    };
    s.triangles={tri({-2,-2,0},{2,-2,0},{0,2,0},0),tri({.4f,-.8f,.9f},{1.6f,-.8f,.9f},{1.6f,.8f,.9f},1)};
    s.nodes={{{-2.001f,-2.001f,-.001f},{2.001f,2.001f,.901f},1,2,0,0},
             {{-2.001f,-2.001f,-.001f},{2.001f,2.001f,.001f},-1,-1,0,1},
             {{.399f,-.801f,.899f},{1.601f,.801f,.901f},-1,-1,1,1}};
    return s;
}
Params params(){return {{0,0,3},{0,0,-1},{1,0,0},{0,1,0},.7f,1.f,normalize({1,0,1}),{1,1,1},3.f,64,64,8,4,314159u};}
}
int main() {
    try {
        auto s=example();auto p=params();
        auto rejected=[&](const Params& bad){try{trace_cuda(s,bad);}catch(const std::runtime_error&){return true;}return false;};
        auto bad=p;bad.width=0;check(rejected(bad),"invalid GPU dimensions accepted");
        bad=p;bad.toward_light={0,0,0};check(rejected(bad),"invalid GPU light accepted");
        const auto diagnostic=cuda_diagnostic();std::cout<<diagnostic<<'\n';
        if(diagnostic.find("embedded path-trace kernel")==std::string::npos) {
            check(rejected(p),"unavailable CUDA backend pretended success");
            std::cout<<"SKIP physical CUDA execution (driver or PTX unavailable)\n";return 77;
        }
        auto cpu=trace_cpu(s,p,2);
        auto gpu=trace_cuda(s,p);
        check(gpu.backend=="cuda"&&gpu.render_seconds>0,"GPU launch metadata invalid");
        check(gpu.linear_rgb.size()==cpu.linear_rgb.size(),"GPU size differs");
        double squared=0,reference=0,maxerror=0;
        for(std::size_t i=0;i<cpu.linear_rgb.size();++i){
            const auto a=cpu.linear_rgb[i],b=gpu.linear_rgb[i];
            check(finite_vector(b)&&b.x>=0&&b.y>=0&&b.z>=0,"invalid device radiance");
            for(auto d:{a.x-b.x,a.y-b.y,a.z-b.z}){squared+=double(d)*d;maxerror=std::max(maxerror,double(std::abs(d)));}
            reference+=double(a.x)*a.x+double(a.y)*a.y+double(a.z)*a.z;
        }
        const auto nrmse=std::sqrt(squared/std::max(1e-20,reference));
        std::cout<<"physical CUDA CPU/GPU NRMSE="<<nrmse<<", max abs="<<maxerror
                 <<", CPU seconds="<<cpu.render_seconds<<", GPU synchronized seconds="<<gpu.render_seconds<<'\n';
        check(nrmse<=.02,"CPU/GPU radiance parity outside 2% NRMSE");
        const auto repeated=trace_cuda(s,p);
        for(std::size_t i=0;i<gpu.linear_rgb.size();++i) {
            auto a=gpu.linear_rgb[i],b=repeated.linear_rgb[i];check(a.x==b.x&&a.y==b.y&&a.z==b.z,"GPU seeded repeat differs");
        }
        std::cout<<"GPU execution, shared tracer parity, repeatability and guards passed\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
