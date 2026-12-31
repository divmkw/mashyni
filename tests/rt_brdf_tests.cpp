#include "meshyni/rt_brdf.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace meshyni::rt;
namespace {
void check(bool condition,const std::string& context) {
    if(!condition) throw std::runtime_error(context);
}
void near(float a,float b,float eps,const std::string& context) {
    check(std::abs(a-b)<=eps,context+": "+std::to_string(a)+" != "+std::to_string(b));
}
void near(F3 a,F3 b,float eps,const std::string& context) {
    near(a.x,b.x,eps,context+" x");
    near(a.y,b.y,eps,context+" y");
    near(a.z,b.z,eps,context+" z");
}
void valid(F3 f,const std::string& context) {
    check(finite_vector(f)&&f.x>=0.0f&&f.y>=0.0f&&f.z>=0.0f,context);
}
void test_math_rng() {
    near(normalize(F3{3,0,4}),{.6f,0,.8f},1e-6f,"normalize");
    near(normalize(F3{3e30f,0,4e30f}),{.6f,0,.8f},1e-6f,"overflow resistant normalize");
    near(normalize(F3{0,0,0}),{0,0,0},0,"zero vector");
    const F3 n=normalize(F3{1,2,3});
    F3 t,b;make_basis(n,t,b);
    near(dot(t,n),0,1e-6f,"basis tangent");near(dot(b,n),0,1e-6f,"basis bitangent");
    near(cross(t,b),n,1e-6f,"basis winding");
    near(reflect(F3{1,-1,0},{0,1,0}),{1,1,0},0,"reflection");
    unsigned a=seed_rng(42),bseed=seed_rng(42),other=seed_rng(43),zero=0;
    check(a!=0&&other!=a,"seed separation");
    check(rng(zero)>=0&&zero!=0,"zero lockup protection");
    double mean=0,squares=0;bool distinct=false;
    for(int i=0;i<100000;++i) {
        const float x=rng(a),y=rng(bseed),z=rng(other);
        check(x>=0&&x<1&&x==y&&a==bseed,"rng range/determinism");
        distinct|=x!=z;mean+=x;squares+=x*x;
    }
    check(distinct,"seed separation over sequence");
    near(float(mean/100000),0.5f,.005f,"rng mean");
    near(float(squares/100000),1.0f/3,.005f,"rng raw second moment");
}
void test_texture() {
    const F3 pixels[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1},{.25f,.5f,.75f}};
    const Texture textures[]={{2,2,0},{1,1,4},{2,2,2},{-1,2,0},{16777217,1,0}};
    View v{};v.textures=textures;v.pixels=pixels;v.texture_count=5;v.pixel_count=5;
    near(sample_texture(v,0,{.25f,.25f}),pixels[0],1e-6f,"top left");
    near(sample_texture(v,0,{.75f,.25f}),pixels[1],1e-6f,"top right");
    near(sample_texture(v,0,{.25f,.75f}),pixels[2],1e-6f,"bottom left");
    near(sample_texture(v,0,{.75f,.75f}),pixels[3],1e-6f,"bottom right");
    near(sample_texture(v,0,{.5f,.5f}),{.25f,.25f,.25f},1e-6f,"average");
    near(sample_texture(v,0,{0,0}),{.25f,.25f,.25f},1e-6f,"wrapping seam");
    near(sample_texture(v,0,{-.25f,4.25f}),pixels[1],1e-6f,"negative repeat");
    near(sample_texture(v,1,{-.12f,3.54f}),pixels[4],1e-6f,"dimension one and offset");
    for(int i:{-1,2,3,4,5})
        near(sample_texture(v,i,{0,0}),{1,1,1},0,"invalid texture guard");
    near(sample_texture(v,0,{NAN,0}),{1,1,1},0,"invalid UV guard");
    const Surface material{{.5f,.5f,.5f},0,.5f,1};
    near(surface_color(v,material,{0,0}),{.125f,.25f,.375f},1e-6f,"base tint multiplied in linear space");
}
void test_brdf() {
    const F3 n{0,0,1},white{1,1,1},color{.8f,.2f,.1f};
    const Surface die{color,0,.5f,-1},metal{color,1,.5f,-1};
    near(fresnel_f0(die,color),{.04f,.04f,.04f},1e-7f,"dielectric F0");
    near(fresnel_f0(metal,color),color,1e-7f,"metal F0");
    near(fresnel_schlick(color,0),white,1e-7f,"grazing Fresnel");
    const auto f0=brdf_eval(die,color,n,n,n),f1=brdf_eval(metal,color,n,n,n);
    // At normal incidence, D=1/(pi*a²), Smith G=1, specular = D*F0/4.
    const float spec=ggx_ndf(1.0f,ggx_alpha(die))/4.0f;
    near(f0,color*(.96f*inv_pi)+F3{spec*.04f,spec*.04f,spec*.04f},1e-6f,"dielectric normal formula");
    near(f1,color*spec,1e-6f,"metal eliminates diffuse");
    const Surface rough{color,1,.9f,-1},smooth{color,1,.08f,-1};
    check(brdf_eval(smooth,color,n,n,n).x>brdf_eval(rough,color,n,n,n).x,"roughness reduces peak intensity");
    near(brdf_eval(die,color,n,n,-n),{0,0,0},0,"below-surface eval");
    near(brdf_pdf(die,color,n,n,-n),0,0,"below-surface pdf");
    for(float r:{0.0f,.05f,.2f,.5f,1.0f})for(float m:{0.0f,.5f,1.0f}) {
        Surface s{white,m,r,-1};const auto wo=normalize(F3{1,0,.01f}),wi=normalize(F3{-.5f,.2f,.01f});
        const auto f=brdf_eval(s,color,n,wo,wi);valid(f,"grazing finite BRDF");
        near(f,brdf_eval(s,color,n,wi,wo),3e-6f,"reciprocal BRDF");
        const auto p=brdf_pdf(s,color,n,wo,wi);check(finite_float(p)&&p>=0,"grazing finite PDF");
    }
}
// Independent hemispherical midpoint quadrature in equal-area z/azimuth
// bins. Compare integral of f*cos to direct Monte Carlo sample weights;
// also compare acceptance frequency to integral of the unconditional
// direction PDF, whose hemisphere integral may be < 1 for GGX NDF sampling.
void test_sampling() {
    const F3 n{0,0,1}; unsigned run=0;
    for(float roughness:{.35f,.6f,1.0f})
    for(float metallic:{0.0f,.6f,1.0f})
    for(float nv:{1.0f,.35f}) {
        const F3 color{.9f,.65f,.25f};
        Surface s{color,metallic,roughness,-1};
        const F3 wo{sqrtf(1-nv*nv),0,nv};
        F3 integral{};double pdfIntegral=0;constexpr int zsteps=200,psteps=240;
        for(int iz=0;iz<zsteps;++iz) {
            const float z=(float(iz)+.5f)/zsteps,r=sqrtf(1-z*z);
            for(int ip=0;ip<psteps;++ip) {
                const float a=2*pi*(float(ip)+.5f)/psteps;
                const F3 wi{r*cosf(a),r*sinf(a),z};
                integral=integral+brdf_eval(s,color,n,wo,wi)*z;
                pdfIntegral+=brdf_pdf(s,color,n,wo,wi);
            }
        }
        const float binArea=2*pi/(zsteps*psteps);
        integral=integral*binArea;pdfIntegral*=binArea;
        // No common parameters may generate negative or grossly
        // non-conservative reflectance. Schlick/Smith single scattering is not
        // an exact multiple-scattering energy compensation scheme.
        valid(integral,"hemispherical reflectance");
        check(max_component(integral)<1.02f,"excessive integrated energy");
        check(pdfIntegral>0&&pdfIntegral<1.03,"PDF integral bound");
        F3 sum{};int accepted=0;unsigned seed=seed_rng(++run);
        constexpr int sampleCount=100000;
        for(int k=0;k<sampleCount;++k) {
            auto b=sample_brdf(s,color,n,wo,seed);
            if(b.pdf==0){near(b.weight,{0,0,0},0,"invalid sample zero weight");continue;}
            ++accepted;check(dot(n,b.wi)>0,"valid sample hemisphere");near(length(b.wi),1,2e-6f,"valid sample unit");
            near(b.pdf,brdf_pdf(s,color,n,wo,b.wi),1e-6f,"matching PDF");valid(b.weight,"finite throughput");
            near(b.weight,brdf_eval(s,color,n,wo,b.wi)*(dot(n,b.wi)/b.pdf),2e-6f,"weight=f*cos/pdf");
            sum=sum+b.weight;
        }
        const F3 estimate=sum*(1.0f/sampleCount);
        near(estimate,integral,.025f,"Monte Carlo weight vs hemisphere integral");
        near(float(accepted)/sampleCount,float(pdfIntegral),.025f,"NDF acceptance vs PDF integral");
    }
    // Nearly mirror roughness can yield narrow, high BRDF values, so verify
    // finite nonnegative stochastic throughput without coarse quadrature.
    const Surface s{{1,1,1},1,0,-1};unsigned a=seed_rng(9);
    for(int i=0;i<10000;++i) {
        auto b=sample_brdf(s,s.base_color,n,n,a);
        valid(b.weight,"minimum roughness throughput finite");
        check(max_component(b.weight)<=1.01f,"near mirror sample throughput bound");
    }
}
}
int main() {
    try {
        test_math_rng();test_texture();test_brdf();test_sampling();
        std::cout<<"Portable math, RNG, bilinear texture, GGX BRDF/PDF and sampling-energy checks passed\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n";return 1; }
}
