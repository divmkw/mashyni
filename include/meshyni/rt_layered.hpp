#pragma once
#include "meshyni/rt_brdf.hpp"
namespace meshyni::rt {
// CPU and PTX use the same optical equations. Directions point away from
// the surface. Intensity Fresnel for unpolarized light, n oriented toward wo.
MESHYNI_HD float dielectric_fresnel(float cos_i,float eta_i,float eta_t,float& cos_t) {
    const float ci=clamp01(cos_i), eta=eta_i/eta_t;
    if(eta_i==eta_t){cos_t=ci;return 0.f;}
    const float sin2=eta*eta*fmaxf(0.f,(1.f-ci)*(1.f+ci));
    if(sin2>=1.f){cos_t=0.f;return 1.f;}
    cos_t=sqrtf(fmaxf(0.f,1.f-sin2));
    const float rs=(eta_i*ci-eta_t*cos_t)/(eta_i*ci+eta_t*cos_t);
    const float rp=(eta_t*ci-eta_i*cos_t)/(eta_t*ci+eta_i*cos_t);
    return clamp01(.5f*(rs*rs+rp*rp));
}
MESHYNI_HD float optical_decay(float tau) {
    // Natural exponential, not an sRGB transform. Avoid hardware subnormals.
    const float t=fminf(80.f,fmaxf(0.f,tau));
#ifdef MESHYNI_FREESTANDING_CUDA
    float x=-1.442695040889f*t,r; asm("ex2.approx.ftz.f32 %0,%1;":"=f"(r):"f"(x));return r;
#else
    return expf(-t);
#endif
}
MESHYNI_HD F3 tissue_survival(const Surface& s,float travel_mm) {
    // Effective RGB absorption in mm^-1. Controls are art-directed pigment
    // densities, not clinical concentrations or spectral tissue measurements.
    const F3 sigma=F3{.035f,.08f,.11f}+F3{.55f,1.20f,2.10f}*s.melanin
                    +F3{.15f,1.45f,.85f}*s.hemoglobin;
    return {optical_decay(sigma.x*travel_mm),optical_decay(sigma.y*travel_mm),optical_decay(sigma.z*travel_mm)};
}
MESHYNI_HD float tissue_film(const Surface& s,float out_cos,float& in_cos) {
    // An areal blend of ideal smooth dielectric film and uncoated matte
    // tissue: roughness controls film coverage, not a rough-interface NDF.
    return (1.f-s.roughness)*dielectric_fresnel(out_cos,1.f,s.ior,in_cos);
}
MESHYNI_HD F3 tissue_eval(const Surface& s,F3 color,F3 n,F3 wo,F3 wi) {
    const float cv=dot(n,wo),cl=dot(n,wi);
    if(!(cv>0.f)||cl==0.f)return {0,0,0};
    float v,l;
    const float fv=tissue_film(s,cv,v), fl=tissue_film(s,fabsf(cl),l);
    const bool through=cl<0.f;
    // Reciprocal approximation: average optical path of entry and exit.
    // Reflected diffuse light explores a bounded superficial layer (round trip).
    const float thickness=through?s.tissue_thickness_mm:fminf(.8f,s.tissue_thickness_mm)*2.f;
    const float path=.5f*thickness*(1.f/fmaxf(.02f,v)+1.f/fmaxf(.02f,l));
    const float side=through?s.tissue_transmission:1.f-s.tissue_transmission;
    return clamp01(color)*tissue_survival(s,path)*(inv_pi*side*(1.f-fv)*(1.f-fl));
}
MESHYNI_HD float tissue_pdf(const Surface& s,F3 n,F3 wo,F3 wi) {
    if(!(dot(n,wo)>0.f))return 0.f;
    float v;const float f=tissue_film(s,dot(n,wo),v),c=dot(n,wi);
    return (1.f-f)*(c<0.f?s.tissue_transmission:1.f-s.tissue_transmission)*fabsf(c)*inv_pi;
}
// Sample weights include f*|cos|/PDF. For a delta event pdf carries discrete
// probability mass, not density; this tracer does not use MIS on delta events.
MESHYNI_HD BrdfSample sample_tissue(const Surface& s,F3 color,F3 n,F3 wo,unsigned& state) {
    if(!(dot(n,wo)>0.f))return {{},{},0.f};
    float v;const float f=tissue_film(s,dot(n,wo),v);
    if(rng(state)<f)return {reflect(-wo,n),{1,1,1},f};
    const float sgn=rng(state)<s.tissue_transmission?-1.f:1.f;
    const float u=rng(state),phi=2.f*pi*rng(state);
    F3 t,b;make_basis(n,t,b);
    const F3 wi=normalize(n*(sgn*sqrtf(1.f-u))+t*(sqrtf(u)*cosf(phi))+b*(sqrtf(u)*sinf(phi)));
    const float p=tissue_pdf(s,n,wo,wi);
    if(!(p>0.f))return {{},{},0.f};
    return {wi,tissue_eval(s,color,n,wo,wi)*(fabsf(dot(wi,n))/p),p};
}
MESHYNI_HD BrdfSample sample_dielectric(const Surface& s,F3 n,F3 wo,bool entering,unsigned& state) {
    const float ci=dot(n,wo);
    if(!(ci>0.f))return {{},{},0.f};
    const float ei=entering?1.f:s.ior,et=entering?s.ior:1.f,eta=ei/et;
    float ct;const float f=dielectric_fresnel(ci,ei,et,ct);
    if(rng(state)<f)return {reflect(-wo,n),{1,1,1},f}; // includes total internal reflection
    // Radiance transport: eta^2 cancels on exiting a parallel closed slab.
    const float w=eta*eta;
    return {normalize((-wo)*eta+n*(eta*ci-ct)),{w,w,w},1.f-f};
}
} // namespace meshyni::rt
