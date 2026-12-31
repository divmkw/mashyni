#pragma once

#include "meshyni/rt_types.hpp"
#ifndef MESHYNI_FREESTANDING_CUDA
#include <math.h> // global single-precision functions are available in host/device code
#endif // freestanding CUDA caller supplies equivalent math functions
#include <float.h>

#ifndef MESHYNI_HD
# if defined(__CUDACC__)
#   define MESHYNI_HD __host__ __device__ inline
# else
#   define MESHYNI_HD inline
# endif
#endif

namespace meshyni::rt {

constexpr float pi = 3.14159265358979323846f;
constexpr float inv_pi = 0.31830988618379067154f;
constexpr float min_roughness = 0.05f;

MESHYNI_HD F3 operator+(F3 a,F3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
MESHYNI_HD F3 operator-(F3 a,F3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
MESHYNI_HD F3 operator-(F3 v) { return {-v.x,-v.y,-v.z}; }
MESHYNI_HD F3 operator*(F3 a,F3 b) { return {a.x*b.x,a.y*b.y,a.z*b.z}; }
MESHYNI_HD F3 operator*(F3 v,float s) { return {v.x*s,v.y*s,v.z*s}; }
MESHYNI_HD F3 operator*(float s,F3 v) { return v*s; }
MESHYNI_HD F3 operator/(F3 v,float s) { return {v.x/s,v.y/s,v.z/s}; }
MESHYNI_HD float dot(F3 a,F3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
MESHYNI_HD F3 cross(F3 a,F3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
MESHYNI_HD float max_component(F3 v) { return fmaxf(v.x,fmaxf(v.y,v.z)); }
MESHYNI_HD F3 abs_components(F3 v) { return {fabsf(v.x),fabsf(v.y),fabsf(v.z)}; }
MESHYNI_HD bool finite_float(float x) { return x<=FLT_MAX && x>=-FLT_MAX; }
MESHYNI_HD bool finite_vector(F3 v) { return finite_float(v.x)&&finite_float(v.y)&&finite_float(v.z); }
// Scale before dot products to avoid overflow/underflow when normalizing.
MESHYNI_HD float length(F3 v) {
    const float scale=max_component(abs_components(v));
    if (!(scale>0.0f)) return 0.0f;
    const auto u=v/scale;
    return scale*sqrtf(dot(u,u));
}
MESHYNI_HD F3 normalize(F3 v) {
    const float scale=max_component(abs_components(v));
    if (!(scale>0.0f) || !finite_vector(v)) return {0,0,0};
    const auto u=v/scale;
    return u/sqrtf(dot(u,u));
}
MESHYNI_HD float clamp01(float x) { return fminf(1.0f,fmaxf(x,0.0f)); }
MESHYNI_HD F3 clamp01(F3 v) { return {clamp01(v.x),clamp01(v.y),clamp01(v.z)}; }
MESHYNI_HD F3 lerp(F3 a,F3 b,float t) { return a*(1.0f-t)+b*t; }
MESHYNI_HD F3 reflect(F3 incident,F3 n) { return incident-n*(2.0f*dot(incident,n)); }
MESHYNI_HD float luminance(F3 c) { return dot(c,{0.2126f,0.7152f,0.0722f}); }
MESHYNI_HD void make_basis(F3 n,F3& t,F3& b) {
    const F3 axis=fabsf(n.z)<0.999f?F3{0,0,1}:F3{0,1,0};
    t=normalize(cross(axis,n));
    b=cross(n,t);
}

// 32-bit integer-only deterministic PRNG. The state must be private to each
// pixel/path. A zero state is rescued to prevent xorshift lockup.
MESHYNI_HD unsigned seed_rng(unsigned x) {
    unsigned y=x+0x9e3779b9u;
    y=(y^(y>>16))*0x85ebca6bu;
    y=(y^(y>>13))*0xc2b2ae35u;
    y=y^(y>>16);
    return y?y:0x6d2b79f5u;
}
MESHYNI_HD float rng(unsigned& state) {
    if(!state) state=0x6d2b79f5u;
    state ^= state<<13;
    state ^= state>>17;
    state ^= state<<5;
    // Upper 24 bits fit exactly in float. 1 is never returned.
    return float(state>>8)*(1.0f/16777216.0f);
}

// Packed texture pixels are linear RGB, row zero at v=0, x=0 at u=0.
// Repeat on both axes, bilinear texel-center interpolation. Texture -1 or
// missing/invalid texture data is neutral white; host packer validates assets.
// A dimension/product sanity guard prevents out-of-bounds access even when
// called independently; dimensions and pixel offsets are signed 32-bit.
MESHYNI_HD F3 sample_texture(const View& v,int tex,F2 uv) {
    const F3 white{1,1,1};
    if(tex<0||tex>=v.texture_count||!v.textures||!v.pixels||
        !finite_float(uv.x)||!finite_float(uv.y)) return white;
    const Texture t=v.textures[tex];
    // A practical dimension bound also avoids undefined float->int conversion.
    if(t.width<=0||t.height<=0||t.width>16777216||t.height>16777216||
        t.offset<0||t.offset>=v.pixel_count||t.width>(v.pixel_count-t.offset)/t.height)
        return white;
    const float x=(uv.x-floorf(uv.x))*float(t.width)-0.5f;
    const float y=(uv.y-floorf(uv.y))*float(t.height)-0.5f;
    const float fx=floorf(x),fy=floorf(y);
    const int ix=int(fx),iy=int(fy);
    // fx/fy may be -1 at the repeated edge; positive upper texel wraps too.
    const int x0=(ix%t.width+t.width)%t.width,x1=(x0+1)%t.width;
    const int y0=(iy%t.height+t.height)%t.height,y1=(y0+1)%t.height;
    const auto a=lerp(v.pixels[t.offset+y0*t.width+x0],v.pixels[t.offset+y0*t.width+x1],x-fx);
    const auto b=lerp(v.pixels[t.offset+y1*t.width+x0],v.pixels[t.offset+y1*t.width+x1],x-fx);
    return lerp(a,b,y-fy);
}
MESHYNI_HD F3 surface_color(const View& v,const Surface& s,F2 uv) {
    return clamp01(s.base_color*sample_texture(v,s.texture,uv));
}

MESHYNI_HD F3 fresnel_f0(const Surface& s,F3 color) {
    return lerp(F3{0.04f,0.04f,0.04f},clamp01(color),clamp01(s.metallic));
}
MESHYNI_HD F3 fresnel_schlick(F3 f0,float cos_angle) {
    const float m=1.0f-clamp01(cos_angle);
    const float m2=m*m,m5=m2*m2*m;
    return f0+(F3{1,1,1}-f0)*m5;
}
// Perceptual roughness squared gives the Trowbridge-Reitz slope alpha.
// Clamp away from singular perfect mirrors (not implemented in P2).
MESHYNI_HD float ggx_alpha(const Surface& s) {
    const float r=fmaxf(min_roughness,clamp01(s.roughness));
    return r*r;
}
MESHYNI_HD float ggx_ndf(float no_h,float alpha) {
    if(!(no_h>0.0f)) return 0.0f;
    const float c=clamp01(no_h),c2=c*c,a2=alpha*alpha;
    const float d=(1.0f-c2)+c2*a2;
    return (a2*inv_pi)/(d*d);
}
// Separable Smith masking/shadowing in the numerically stable G1/NoV form.
MESHYNI_HD float smith_g1_over_cos(float no_v,float alpha) {
    if(!(no_v>0.0f)) return 0.0f;
    const float c=clamp01(no_v),a2=alpha*alpha;
    return 2.0f/(c+sqrtf(a2+(1.0f-a2)*c*c));
}
// wo, wi and n are unit outward vectors; both directions are away from the
// surface. BRDF in inverse steradians, excludes projected cosine.
MESHYNI_HD F3 brdf_eval(const Surface& s,F3 color,F3 n,F3 wo,F3 wi) {
    const float nv=clamp01(dot(n,wo)),nl=clamp01(dot(n,wi));
    if(!(nv>0.0f&&nl>0.0f)) return {0,0,0};
    const F3 h=normalize(wo+wi);
    const float nh=clamp01(dot(n,h)),vh=clamp01(dot(wo,h));
    if(!(nh>0.0f&&vh>0.0f)) return {0,0,0};
    const float alpha=ggx_alpha(s);
    const F3 tint=clamp01(color);
    const F3 f=fresnel_schlick(fresnel_f0(s,tint),vh);
    const float vis=0.25f*smith_g1_over_cos(nv,alpha)*smith_g1_over_cos(nl,alpha);
    const F3 specular=f*(ggx_ndf(nh,alpha)*vis);
    const F3 diffuse=(F3{1,1,1}-f)*tint*((1.0f-clamp01(s.metallic))*inv_pi);
    return diffuse+specular;
}
// Energy-informed mixture selection; probabilities are clamped independently
// of the BRDF to keep both lobes sampled. Full metallic uses GGX only.
MESHYNI_HD float specular_probability(const Surface& s,F3 color,F3 n,F3 wo) {
    const float m=clamp01(s.metallic);
    if(m>=1.0f) return 1.0f;
    const F3 f=fresnel_schlick(fresnel_f0(s,color),clamp01(dot(n,wo)));
    const float spec=luminance(f);
    const float diff=(1.0f-m)*luminance(clamp01(color)*(F3{1,1,1}-f));
    if(!(diff>0.0f))return 1.0f;
    return fminf(0.95f,fmaxf(0.05f,spec/(spec+diff)));
}
MESHYNI_HD float brdf_pdf(const Surface& s,F3 color,F3 n,F3 wo,F3 wi) {
    const float nv=clamp01(dot(n,wo)),nl=clamp01(dot(n,wi));
    if(!(nv>0.0f&&nl>0.0f))return 0.0f;
    const F3 h=normalize(wo+wi);
    const float nh=clamp01(dot(n,h)),vh=clamp01(dot(wo,h));
    if(!(nh>0.0f&&vh>0.0f)) return 0.0f;
    const float p=specular_probability(s,color,n,wo);
    // NDF-generated half-vector to reflected-light solid angle Jacobian.
    const float pdfs=ggx_ndf(nh,ggx_alpha(s))*nh/(4.0f*vh);
    return p*pdfs+(1.0f-p)*nl*inv_pi;
}

struct BrdfSample { F3 wi,weight; float pdf; };
MESHYNI_HD BrdfSample sample_brdf(const Surface& s,F3 color,F3 n,F3 wo,unsigned& state) {
    if(!(dot(n,wo)>0.0f))return {{0,0,0},{0,0,0},0.0f};
    const float lobe=rng(state),u=rng(state),phi=2.0f*pi*rng(state);
    F3 t,b;make_basis(n,t,b);
    F3 wi;
    if(lobe<specular_probability(s,color,n,wo)) {
        // GGX NDF importance sampling. Below-horizon reflections have zero
        // contribution, not a resampled direction that would bias the PDF.
        const float alpha=ggx_alpha(s),a2=alpha*alpha;
        const float a=1.0f-u,den=a+a2*u;
        const float c=sqrtf(a/den),sn=sqrtf(a2*u/den);
        const auto h=normalize(n*c+t*(sn*cosf(phi))+b*(sn*sinf(phi)));
        if(!(dot(h,wo)>0.0f))return {{0,0,0},{0,0,0},0.0f};
        wi=normalize(reflect(-wo,h));
    } else {
        const float r=sqrtf(u);
        wi=normalize(n*sqrtf(1.0f-u)+t*(r*cosf(phi))+b*(r*sinf(phi)));
    }
    const float nl=clamp01(dot(n,wi));
    const float pdf=brdf_pdf(s,color,n,wo,wi);
    if(!(nl>0.0f&&pdf>0.0f&&finite_float(pdf)))return {{0,0,0},{0,0,0},0.0f};
    const auto weight=brdf_eval(s,color,n,wo,wi)*(nl/pdf);
    if(!finite_vector(weight)) return {{0,0,0},{0,0,0},0.0f};
    return {wi,weight,pdf};
}

// Elliptical Trowbridge-Reitz slope distribution, separable Smith masking.
// This is opaque microfacet reflection, not multi-path scattering inside hair.
struct AnisoFrame { F3 t,b; float ax,ay; };
MESHYNI_HD AnisoFrame aniso_frame(const Surface& s,F3 n,F3 t) {
    const float alpha=ggx_alpha(s), aspect=sqrtf(1.f-.9f*clamp01(s.anisotropy));
    t=normalize(t-n*dot(t,n));
    return {t,cross(n,t),alpha/aspect,alpha*aspect};
}
MESHYNI_HD float aniso_d(const AnisoFrame& f,F3 h,F3 n) {
    const float z=dot(n,h);if(!(z>0.f))return 0.f;
    const float x=dot(h,f.t)/f.ax,y=dot(h,f.b)/f.ay,d=x*x+y*y+z*z;
    return inv_pi/(f.ax*f.ay*d*d);
}
MESHYNI_HD float aniso_smith_over_cos(const AnisoFrame& f,F3 v,F3 n) {
    const float z=dot(n,v);if(!(z>0.f))return 0.f;
    const float x=dot(v,f.t)*f.ax,y=dot(v,f.b)*f.ay;
    return 2.f/(z+sqrtf(z*z+x*x+y*y));
}
MESHYNI_HD F3 aniso_eval(const Surface& s,F3 color,F3 n,F3 wo,F3 wi,const AnisoFrame& f) {
    if(!(dot(n,wo)>0.f && dot(n,wi)>0.f))return {0,0,0};
    const F3 h=normalize(wi+wo);const float vh=clamp01(dot(wo,h));
    if(!(vh>0.f))return {0,0,0};
    const F3 tint=clamp01(color),fr=fresnel_schlick(fresnel_f0(s,tint),vh);
    const float spec=aniso_d(f,h,n)*(.25f*aniso_smith_over_cos(f,wi,n)*aniso_smith_over_cos(f,wo,n));
    return fr*spec+(F3{1,1,1}-fr)*tint*((1.f-clamp01(s.metallic))*inv_pi);
}
MESHYNI_HD float aniso_pdf(const Surface& s,F3 color,F3 n,F3 wo,F3 wi,const AnisoFrame& f) {
    const float nv=dot(n,wo),nl=dot(n,wi);
    if(!(nv>0.f && nl>0.f))return 0.f;
    const F3 h=normalize(wi+wo);const float vh=dot(wo,h);
    if(!(vh>0.f))return 0.f;
    const float p=specular_probability(s,color,n,wo);
    return p*aniso_d(f,h,n)*clamp01(dot(n,h))/(4.f*vh)+(1.f-p)*nl*inv_pi;
}
MESHYNI_HD BrdfSample sample_aniso(const Surface& s,F3 color,F3 n,F3 wo,unsigned& state,const AnisoFrame& f) {
    if(!(dot(n,wo)>0.f))return {{0,0,0},{0,0,0},0.f};
    const float lobe=rng(state),u=rng(state),phi=2.f*pi*rng(state);
    const float z=sqrtf(1.f-u),r=sqrtf(u),x=r*cosf(phi),y=r*sinf(phi);
    F3 wi;
    if(lobe<specular_probability(s,color,n,wo)) {
        const F3 h=normalize(n*z+f.t*(x*f.ax)+f.b*(y*f.ay));
        if(!(dot(wo,h)>0.f))return {{0,0,0},{0,0,0},0.f};
        wi=normalize(reflect(-wo,h));
    }else wi=normalize(n*z+f.t*x+f.b*y);
    const float pdf=aniso_pdf(s,color,n,wo,wi,f);
    if(!(pdf>0.f&&finite_float(pdf)))return {{0,0,0},{0,0,0},0.f};
    const F3 weight=aniso_eval(s,color,n,wo,wi,f)*(clamp01(dot(n,wi))/pdf);
    return finite_vector(weight)?BrdfSample{wi,weight,pdf}:BrdfSample{{0,0,0},{0,0,0},0.f};
}
} // namespace meshyni::rt
