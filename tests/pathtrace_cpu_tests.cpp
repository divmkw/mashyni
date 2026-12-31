#include "meshyni/pathtrace.hpp"
#include "meshyni/rt_trace_shared.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace meshyni::rt;
namespace {
void want(bool x,const char* message) { if(!x) throw std::runtime_error(message); }
bool eq(F3 a,F3 b) {return a.x==b.x && a.y==b.y && a.z==b.z;}
Triangle tri(F3 a,F3 b,F3 c,int material=0) {
    const F3 n=normalize(cross(b-a,c-a));
    return {{a,b,c},{n,n,n},{{0,0},{1,0},{0,1}},material};
}
PackedScene fixture(bool blocker) {
    PackedScene s;
    s.materials={{{.75f,.32f,.1f},0.f,.7f,-1},{{.1f,.1f,.1f},0.f,.7f,-1}};
    s.triangles.push_back(tri({-2,-2,0},{2,-2,0},{0,2,0}));
    if(blocker) {
        s.triangles.push_back(tri({.4f,-.8f,1},{1.6f,-.8f,1},{1.6f,.8f,1},1));
        s.triangles.push_back(tri({.4f,-.8f,1},{1.6f,.8f,1},{.4f,.8f,1},1));
        s.nodes={{{-2.001f,-2.001f,-.001f},{2.001f,2.001f,1.001f},1,2,0,0},
                 {{-2.001f,-2.001f,-.001f},{2.001f,2.001f,.001f},-1,-1,0,1},
                 {{.399f,-.801f,.999f},{1.601f,.801f,1.001f},-1,-1,1,2}};
    } else s.nodes={{{-2.001f,-2.001f,-.001f},{2.001f,2.001f,.001f},-1,-1,0,1}};
    return s;
}
Params params() {
    return {{0,0,3},{0,0,-1},{1,0,0},{0,1,0},.002f,1.f,
        normalize({1,0,1}),{1,1,1},3.f,16,16,8,1,314159u};
}
}
int main() {
    try {
        auto s=fixture(true); RayHit h;
        want(trace_intersect(s.view(),{{0,0,3},{0,0,-1}},100.f,h),"known ray did not hit");
        want(h.triangle==0&&std::abs(h.t-3.f)<1e-6f,"wrong first hit/depth");
        want(std::abs(h.u-.25f)<1e-6f && std::abs(h.v-.5f)<1e-6f,"incorrect barycentrics");
        want(!trace_intersect(s.view(),{{3,0,3},{0,0,-1}},100.f,h),"expected miss");
        want(!trace_intersect(s.view(),{{0,0,3},{0,0,-1}},2.9f,h),"maximum ray extent ignored");
        want(trace_intersect(s.view(),{{0,0,.00001f},normalize({1,0,1})},100.f,h,true),"shadow any-hit traversal missed");
        auto p=params();
        auto lit=trace_cpu(fixture(false),p,1),dark=trace_cpu(s,p,2);
        want(lit.backend=="cpu"&&lit.render_seconds>0.0&&lit.linear_rgb.size()==256,"invalid result metadata");
        for(std::size_t i=0;i<lit.linear_rgb.size();++i) {
            want(luminance(lit.linear_rgb[i])>.1f,"direct lighting too low");
            want(luminance(dark.linear_rgb[i])<1e-7f,"occluded receiver still lit");
        }
        p.max_bounces=4;p.tan_half_y=.7f;
        auto indirect=trace_cpu(s,p,1),parallel=trace_cpu(s,p,4);
        bool positive=false, variation=false;
        for(std::size_t i=0;i<indirect.linear_rgb.size();++i) {
            F3 c=indirect.linear_rgb[i];
            want(finite_vector(c)&&c.x>=0&&c.y>=0&&c.z>=0,"nonfinite/negative radiance");
            want(eq(c,parallel.linear_rgb[i]),"per-pixel deterministic thread parity failed");
            positive|=luminance(c)>.01f; variation|=!eq(c,indirect.linear_rgb[0]);
        }
        want(positive&&variation,"indirect rendered image blank or uniform");
        p.seed+=1;
        auto new_seed=trace_cpu(s,p,2);bool changed=false;
        for(std::size_t i=0;i<new_seed.linear_rgb.size();++i)changed|=!eq(new_seed.linear_rgb[i],indirect.linear_rgb[i]);
        want(changed,"sampling seed ignored");
        PackedScene empty;
        auto environment=trace_cpu(empty,p,1);
        want(luminance(environment.linear_rgb[0])>.02f,"miss environmental lighting absent");
        auto fails=[&](Params q,unsigned threads){try {trace_cpu(s,q,threads);}catch(const std::runtime_error&){return true;}return false;};
        p.samples=0;want(fails(p,1),"zero samples accepted");
        p=params();p.max_bounces=0;want(fails(p,1),"zero bounces accepted");
        p=params();want(fails(p,0)&&fails(p,5),"invalid thread count accepted");
        p.width=4096;p.height=4096;want(fails(p,1),"unbounded output accepted");
        std::cout<<"CPU path tracing: hit/depth, shadow, finite indirect, seeded thread parity, environment and limits passed\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
