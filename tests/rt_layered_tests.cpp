#include "meshyni/rt_trace_shared.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace meshyni::rt;
namespace {
void ck(bool v,const char* t){if(!v)throw std::runtime_error(t);}
bool near(float a,float b,float tol=1e-5f){return std::fabs(a-b)<tol;}
void test(){
    Surface s{}; ck(s.optical_model==0 && sizeof(Surface)==56,"legacy/ABI defaults");
    const F3 n{0,0,1}, white{1,1,1};
    float ct; ck(near(dielectric_fresnel(1,1,1.5,ct),.04f)&&near(ct,1),"normal Fresnel");
    ck(dielectric_fresnel(.01f,1,1.5f,ct)>.94f,"grazing Fresnel");
    ck(dielectric_fresnel(.5f,1.5f,1,ct)==1 && ct==0,"total internal reflection");
    ck(dielectric_fresnel(0,1,1,ct)==0,"equal IOR grazing limit");
    s.optical_model=2;s.ior=1.5f;unsigned r=32;
    F3 wo{.6f,0,.8f}; BrdfSample t;
    do{t=sample_dielectric(s,n,wo,true,r);}while(t.wi.z>=0);
    ck(near(t.wi.x,-.4f)&&near(length(t.wi),1),"Snell entry");
    BrdfSample out;
    // Parallel exit: incoming ray points toward -Z; outward normal on exit
    // is -Z; the normal facing the previous point is +Z.
    do{out=sample_dielectric(s,n,-t.wi,false,r);}while(out.wi.z>=0);
    ck(near(out.wi.x,-.6f)&&near(out.wi.z,-.8f)&&near(t.weight.x*out.weight.x,1),"closed parallel-slab transport");
    const auto tir=sample_dielectric(s,n,{.866025404f,0,.5f},false,r);
    ck(tir.pdf==1 && tir.wi.z>0 && tir.weight.x==1,"TIR sample");
    s.optical_model=1;s.roughness=.17f; s.tissue_transmission=.65f;s.tissue_thickness_mm=.7f;
    s.melanin=.4f;s.hemoglobin=.55f;
    const F3 tr=tissue_eval(s,white,n,n,-n);
    s.tissue_thickness_mm*=2;const auto thick=tissue_eval(s,white,n,n,-n);
    ck(tr.x>tr.y && tr.x>tr.z && thick.x<tr.x && thick.y<tr.y,"warm spectrum and real path thickness");
    const auto a=tissue_survival(s,.9f),b=tissue_survival(s,1.8f);
    ck(near(a.x*a.x,b.x)&&near(a.y*a.y,b.y)&&near(a.z*a.z,b.z),"Beer Lambert composition");
    wo=normalize({.2f,.4f,.3f});const F3 wi=normalize({-.5f,.1f,.8f});
    const auto p=tissue_eval(s,white,n,wo,wi),q=tissue_eval(s,white,n,wi,wo);
    ck(length(p-q)<1e-6f,"reciprocal reflection");
    ck(length(tissue_eval(s,white,n,wo,-wi)-tissue_eval(s,white,-n,-wi,wo))<1e-6f,"reciprocal transmission");
    for(float g:{1.f,.32f,.015f}){
        wo={sqrtf(1-g*g),0,g};
        float c; const float f=tissue_film(s,g,c);
        F3 E{f,f,f};float pdf=f;
        // Independent two-hemisphere solid-angle quadrature. Azimuthal
        // invariance permits 1 phi bin for this fixture.
        constexpr int bins=2000;
        for(int i=0;i<bins;i++){const float z=(i+.5f)/bins;
          for(float direction:{1.f,-1.f}){
            const F3 u{sqrtf(1-z*z),0,direction*z};
            E=E+tissue_eval(s,white,n,wo,u)*(z*(2*pi/bins));
            pdf+=tissue_pdf(s,n,wo,u)*(2*pi/bins);
          }}
        ck(near(pdf,1,1e-4f)&&max_component(E)<=1.0001f,"hemispherical PDF and energy budget");
        F3 est{};unsigned state=seed_rng(398);
        constexpr int N=65536;
        for(int i=0;i<N;i++){const auto k=sample_tissue(s,white,n,wo,state);
            ck(k.pdf>0&&finite_vector(k.weight)&&finite_vector(k.wi),"finite sampler");
            est=est+k.weight*(1.f/N);}
        ck(length(est-E)<.016f,"sampled vs quadrature");
        std::cout<<"cos="<<g<<" energy_R="<<E.x<<" sample_R="<<est.x<<" pdf="<<pdf<<"\n";
    }
    // Shared tracer backlighting is nonzero only for transmitting tissue.
    Triangle face{};face.p[0]={-1,-1,0};face.p[1]={1,-1,0};face.p[2]={0,1,0};
    for(auto& v:face.n)v=n;
    BvhNode node{{-1,-1,-1e-7f},{1,1,1e-7f},-1,-1,0,1};
    s.base_color=white;s.texture=-1;
    const View view{&face,&node,&s,nullptr,nullptr,1,1,1,0,0};
    Params params{};params.max_bounces=1;params.light_color=white;params.light_intensity=2;params.toward_light=-n;
    Ray ray{n,-n}; r=seed_rng(12);
    const auto back=trace_sample(view,params,ray,r);
    ck(back.x>back.y && back.x>.1f,"shared renderer: backlight");
    s.optical_model=0;ck(max_component(trace_sample(view,params,ray,r))==0,"legacy surface remains opaque");
    // Uniform angular disk: ideal reflection contributes F*I/Omega for
    // the exact reflected ray; no cosine or stochastic lobe factor twice.
    s.optical_model=2;s.ior=1.5f;params.toward_light=n;
    params.light_cone_one_minus_cos=.02f;F3 mirror;
    const float expected=.04f*2.f/(2.f*pi*.02f);
    ck(near(trace_delta_sun_weight(s,params,n,n,n,true,mirror),expected),"finite emitter exact reflection");
    ck(near(trace_sample(view,params,ray,r).x,expected),"native trace finite emitter reflection");
    params.toward_light=normalize({.6f,0,.8f});
    ck(trace_delta_sun_weight(s,params,n,n,n,true,mirror)==0,"outside cone");
    ck(trace_delta_sun_weight(s,params,n,-n,n,true,mirror)==0,"reflection below geometry");
    params.toward_light=n;params.light_cone_one_minus_cos=0;
    ck(trace_delta_sun_weight(s,params,n,n,n,true,mirror)==0 && max_component(trace_sample(view,params,ray,r))==0,"zero-radius legacy behavior");
    params.light_cone_one_minus_cos=1e-14f;
    ck(finite_float(trace_delta_sun_weight(s,params,n,n,n,true,mirror)),"finite sub-resolution cone");
    params.light_cone_one_minus_cos=.02f;
    const F3 inside_wo{.866025404f,0,.5f};
    params.toward_light=reflect(-inside_wo,n);
    ck(near(trace_delta_sun_weight(s,params,n,n,inside_wo,false,mirror),2/(2*pi*.02f),2e-5f),"internal reflection TIR");
    s.optical_model=1;s.roughness=.75f;s.base_color={0,0,0};
    params.toward_light=n;
    ck(near(trace_delta_sun_weight(s,params,n,n,n,true,mirror),expected*.25f),"coating coverage");
    // Block the reflected ray, not the primary. The exact connection
    // needs independent shadow visibility.
    s.optical_model=2;Triangle pair[2]={face,face};BvhNode leaf{{-1,-1,-1e-7f},{2,1,1.001f},-1,-1,0,2};
    pair[1].p[0]={-.50f,-.25f,1};pair[1].p[1]={-.1f,-.25f,1};pair[1].p[2]={-.30f,.25f,1};
    Surface surfaces[2]={s,Surface{}};pair[1].material=1;
    const F3 oblique=normalize({.30f,0,1.f});params.toward_light=reflect(-oblique,n);
    Ray from_oblique{F3{.30f,0,1.f},-oblique};
    const View blocked{pair,&leaf,surfaces,nullptr,nullptr,2,1,2,0,0};
    ck(max_component(trace_sample(blocked,params,from_oblique,r))==0,"occluding reflector light visibility");

    std::cout<<"tissue backlight="<<back.x<<","<<back.y<<","<<back.z<<"\n";
}
}
int main(){try{test();}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
