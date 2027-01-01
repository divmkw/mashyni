// Freestanding CUDA translation unit; only the kernel and portable math.
#define MESHYNI_FREESTANDING_CUDA 1
#define MESHYNI_HD __attribute__((device)) inline
// PTX elementary math: sqrt is correctly rounded; the sine and cosine
// approximations accept [0, 2pi] from the shared BRDF sampler. No libdevice.
static MESHYNI_HD float sqrtf(float x) {
    float r; asm("sqrt.rn.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float fabsf(float x) {
    float r; asm("abs.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float fminf(float a,float b) {
    float r; asm("min.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b)); return r;
}
static MESHYNI_HD float fmaxf(float a,float b) {
    float r; asm("max.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b)); return r;
}
static MESHYNI_HD float floorf(float x) {
    float r; asm("cvt.rmi.f32.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float sinf(float x) {
    float r; asm("sin.approx.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float cosf(float x) {
    float r; asm("cos.approx.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
#include "meshyni/rt_trace_shared.hpp"

#include "meshyni/raster.hpp"
using namespace meshyni::rt;
using namespace meshyni::rt::raster_detail;
namespace {
MESHYNI_HD long long edge(Vertex a,Vertex b,int x,int y){
    return (long long)(b.x-a.x)*(y-a.y)-(long long)(b.y-a.y)*(x-a.x);
}
MESHYNI_HD bool covers(long long e,Vertex a,Vertex b){
    return e>0 || (e==0 && (b.y<a.y || (b.y==a.y && b.x>a.x)));
}
MESHYNI_HD F3 shade(View v,const Params& p,int id,float u,float b,F3 dir,int shadows,int mode){
    if(id<0)return trace_environment(dir);
    const Triangle& t=v.triangles[id]; const Surface& m=v.materials[t.material];
    const float a=1-u-b; const F3 wo=-dir;
    F3 geom=normalize(cross(t.p[1]-t.p[0],t.p[2]-t.p[0]));
    if(dot(geom,wo)<0)geom=-geom;
    F3 n=normalize(t.n[0]*a+t.n[1]*u+t.n[2]*b); if(dot(n,geom)<0)n=-n;
    if(dot(n,wo)<=1e-6f)n=geom;
    const F2 uv={t.uv[0].x*a+t.uv[1].x*u+t.uv[2].x*b,t.uv[0].y*a+t.uv[1].y*u+t.uv[2].y*b};
    const F3 mapped=trace_mapped_normal(v,m,t,uv,n);
    if(dot(mapped,geom)>1e-6f&&dot(mapped,wo)>1e-6f)n=mapped;
    const F3 c=surface_color(v,m,uv);
    if(mode==1)return c;
    if(mode==2)return n*.5f+F3{.5f,.5f,.5f};
    // Single ambient sky approximation (no GI, reflection rays, refraction or AO).
    F3 radiance=c*trace_environment(n)*.42f;
    for(int i=-1;i<p.extra_count;++i) {
        const Emitter light=i<0?Emitter{p.toward_light,p.light_color,p.light_intensity,0.f}:p.extras[i];
        const F3 l=light.toward_light;
        const float nl=dot(n,l);
        if(light.light_intensity>0&&nl>0&&dot(geom,l)>0){
            const F3 pos=t.p[0]*a+t.p[1]*u+t.p[2]*b;
            const float vis=shadows?trace_light_visibility(v,trace_offset(pos,geom),l):1.f;
            AnisoFrame frame{};
            F3 f=m.optical_model==1?tissue_eval(m,c,n,wo,l):(trace_aniso_frame(t,m,n,frame)?aniso_eval(m,c,n,wo,l,frame):brdf_eval(m,c,n,wo,l));
            radiance=radiance+f*light.light_color*(nl*vis*light.light_intensity);
        }
    }
    return radiance;
}
}
extern "C" __attribute__((global))
void meshyni_raster_kernel(const View* scene,const Params* camera,const Tri* tris,const int* offsets,
                           const int* ids,F3* out,int shadows,int mode,int start,int count){
    unsigned t,b,s; asm("mov.u32 %0, %%tid.x;":"=r"(t)); asm("mov.u32 %0, %%ctaid.x;":"=r"(b));
    asm("mov.u32 %0, %%ntid.x;":"=r"(s)); const int i=int(t+s*b); if(i>=count)return;
    const Params p=*camera;const int ix=i+start,x=ix%p.width,y=ix/p.width;
    const int bin=(y/tile)*((p.width+tile-1)/tile)+x/tile;
    F3 color{}; for(int n=0;n<p.samples;n++){
        const int sx=x*16+(p.samples==1?8:4+8*(n&1)),sy=y*16+(p.samples==1?8:4+8*(n>>1));
        struct Hit {float iz,u,v;int id;}; Hit hits[2]={{0,0,0,-1},{0,0,0,-1}};

        for(int k=offsets[bin];k<offsets[bin+1];k++){
            const Tri& tri=tris[ids[k]];const Vertex a=tri.v[0],b=tri.v[1],c=tri.v[2];
            const auto e0=edge(b,c,sx,sy),e1=edge(c,a,sx,sy),e2=edge(a,b,sx,sy);
            if(!covers(e0,b,c)||!covers(e1,c,a)||!covers(e2,a,b))continue;
            const float w0=float(e0),w1=float(e1),w2=float(e2),den=w0*a.iz+w1*b.iz+w2*c.iz;
            const float iz=den/(w0+w1+w2);
            int glass=tri.source<0,source=glass?~tri.source:tri.source;Hit& hit=hits[glass];
            if(iz>hit.iz||(iz==hit.iz&&(hit.id<0||source<hit.id))){
                hit={iz,(w0*a.uoz+w1*b.uoz+w2*c.uoz)/den,(w0*a.voz+w1*b.voz+w2*c.voz)/den,source};
            }
        }
        F3 dir=normalize(p.forward+p.right*((sx/(8.f*p.width)-1.f)*p.tan_half_y*p.aspect)+
                             p.up*((1.f-sy/(8.f*p.height))*p.tan_half_y));
        const Hit solid=hits[0],glass=hits[1];
        F3 c=shade(*scene,p,solid.id,solid.u,solid.v,dir,shadows,mode);
        if(glass.id>=0&&(glass.iz>solid.iz||(glass.iz==solid.iz&&glass.id<solid.id))){
            if(mode)c=shade(*scene,p,glass.id,glass.u,glass.v,dir,shadows,mode);
            else {
                // Bounded one-layer, straight-through transmission of the nearest closed
                // dielectric. No bent rays, multiple nested media, or alpha-sorted layers.
                const auto& tr=scene->triangles[glass.id];const auto& m=scene->materials[tr.material];
                const float u=glass.u,v=glass.v,a=1-u-v;
                F3 normal=normalize(tr.n[0]*a+tr.n[1]*u+tr.n[2]*v);
                if(dot(normal,normal)<.8f)normal=normalize(cross(tr.p[1]-tr.p[0],tr.p[2]-tr.p[0]));
                const float cos_theta=clamp01(fabsf(dot(normal,dir)));
                const float r=(m.ior-1.f)/(m.ior+1.f),t=1.f-cos_theta;
                const float f=r*r+(1.f-r*r)*t*t*t*t*t;
                const F2 uv={tr.uv[0].x*a+tr.uv[1].x*u+tr.uv[2].x*v,tr.uv[0].y*a+tr.uv[1].y*u+tr.uv[2].y*v};
                const F3 tint=surface_color(*scene,m,uv);
                c=c*tint*(1.f-f)+trace_environment(reflect(dir,normal))*f;
            }
        }
        color=color+c;
    }
    out[ix]=color*(1.f/p.samples);
}
