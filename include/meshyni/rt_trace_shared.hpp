#pragma once
#include "meshyni/rt_types.hpp"
#include "meshyni/rt_brdf.hpp"
#include "meshyni/rt_layered.hpp"
#include "meshyni/rt_softlight.hpp"
#include "meshyni/rt_sampling.hpp"

namespace meshyni::rt {

// Shared CPU / CUDA implementation. No host-library facilities are used here.
// The scene packer emits conservative AABBs and a balanced tree of <=64 levels.
struct Ray { F3 origin, direction; };
struct RayHit { float t,u,v; int triangle; };
constexpr float ray_min_t = 1e-7f;
constexpr float ray_max_t = 1e12f;

MESHYNI_HD float trace_abs(float x) { return x < 0.f ? -x : x; }
MESHYNI_HD float trace_min(float a,float b) { return a < b ? a : b; }
MESHYNI_HD float trace_max(float a,float b) { return a > b ? a : b; }
MESHYNI_HD float trace_absmax(F3 p) { return trace_max(trace_abs(p.x),trace_max(trace_abs(p.y),trace_abs(p.z))); }
MESHYNI_HD bool trace_finite(F3 p) {
    return trace_abs(p.x)<=1e30f && trace_abs(p.y)<=1e30f && trace_abs(p.z)<=1e30f;
}
MESHYNI_HD bool trace_slab(float lo,float hi,float ro,float rd,float& near_t,float& far_t) {
    if(trace_abs(rd)<1e-20f) return ro>=lo && ro<=hi;
    float a=(lo-ro)/rd,b=(hi-ro)/rd;
    if(a>b) {float tmp=a;a=b;b=tmp;}
    near_t=trace_max(near_t,a); far_t=trace_min(far_t,b);
    return near_t<=far_t;
}
MESHYNI_HD bool intersect_box(const BvhNode& n,Ray ray,float tmax,float& near_t) {
    near_t=ray_min_t;
    return trace_slab(n.lo.x,n.hi.x,ray.origin.x,ray.direction.x,near_t,tmax)
        && trace_slab(n.lo.y,n.hi.y,ray.origin.y,ray.direction.y,near_t,tmax)
        && trace_slab(n.lo.z,n.hi.z,ray.origin.z,ray.direction.z,near_t,tmax);
}
MESHYNI_HD bool intersect_triangle(const Triangle& tr,Ray ray,float tmax,RayHit& h,bool include_best=false) {
    const F3 a=tr.p[1]-tr.p[0],b=tr.p[2]-tr.p[0];
    const F3 p=cross(ray.direction,b);
    const float det=dot(a,p);
    if(!(trace_abs(det)>trace_max(1e-30f,1e-7f*trace_absmax(a)*trace_absmax(b)))) return false;
    const F3 s=ray.origin-tr.p[0],q=cross(s,a);
    const float inv_det=1.f/det;
    float u=dot(s,p)*inv_det, v=dot(ray.direction,q)*inv_det;
    if(!(u>=0.f && v>=0.f && u+v<=1.f)) return false;
    float t=dot(b,q)*inv_det;
    if(!(t>=ray_min_t && (t<tmax || (include_best && t==tmax)))) return false;
    h.t=t; h.u=u; h.v=v;
    return true;
}
// A candidate can equal the sliding bound only after there is a real prior
// hit; equality at the original caller end point never enters the interval.
// Resolve only exact floating-point ties, not near-equal distances. Preserve
// original packed index and barycentric coordinates for shading.
MESHYNI_HD bool consider_primitive(View view,Ray ray,int i,RayHit& hit,bool any_hit) {
    const bool allow_equal=!any_hit && view.source_ids && hit.triangle>=0;
    RayHit c;
    if(!intersect_triangle(view.triangles[i],ray,hit.t,c,allow_equal)) return false;
    if(allow_equal && c.t==hit.t && view.source_ids[i]>=view.source_ids[hit.triangle]) return false;
    c.triangle=i; hit=c; return true;
}
// For an occlusion query the closest distance is not needed. Return on the
// first triangle hit. For a primary/bounce ray visit near children first.
MESHYNI_HD bool trace_intersect(View view,Ray ray,float tmax,RayHit& hit,bool any_hit=false) {
    hit={tmax,0.f,0.f,-1};
    if(view.node_count<=0 || view.triangle_count<=0 || !view.nodes || !view.triangles) return false;
    int stack[64]; int used=0,visits=0;
    stack[used++]=0;
    while(used) {
        if(++visits>view.node_count) return false; // malformed/cyclic input
        const int id=stack[--used]; float dist;
        if(id<0 || id>=view.node_count || !intersect_box(view.nodes[id],ray,hit.t,dist)) continue;
        const BvhNode& node=view.nodes[id];
        if(node.count>0) {
            if(node.first<0 || node.count>view.triangle_count || node.first>view.triangle_count-node.count) return false;
            for(int i=node.first;i<node.first+node.count;++i) {
                if(consider_primitive(view,ray,i,hit,any_hit) && any_hit) return true;
            }
        } else {
            float ld=0,rd=0;
            bool l=node.left>=0 && node.left<view.node_count && intersect_box(view.nodes[node.left],ray,hit.t,ld);
            bool r=node.right>=0 && node.right<view.node_count && intersect_box(view.nodes[node.right],ray,hit.t,rd);
            if(l && r) {
                if(used>62) return false;
                if(ld<=rd) {stack[used++]=node.right;stack[used++]=node.left;}
                else {stack[used++]=node.left;stack[used++]=node.right;}
            } else if(l || r) {
                if(used>=64) return false;
                stack[used++]=l?node.left:node.right;
            }
        }
    }
    return hit.triangle>=0;
}

// Descend immediately into the nearer accepted child. Only the deferred sibling
// needs stack storage; its lower bound is valid until the closest t decreases.
// The logical stack includes the immediate child, so keep the legacy 64-entry
// capacity even though that child is in registers. Arithmetic/order are unchanged.
MESHYNI_HD bool trace_intersect_cached(View view,Ray ray,float tmax,RayHit& hit,bool any_hit) {
    hit={tmax,0.f,0.f,-1};
    if(view.node_count<=0 || view.triangle_count<=0 || !view.nodes || !view.triangles) return false;
    float root_near;
    if(!intersect_box(view.nodes[0],ray,tmax,root_near)) return false;
    struct Deferred {int id; float near_t;};
    Deferred stack[64];
    int used=0,id=0,visits=0;
    for(;;) {
        // Strict pre-increment equivalent without overflow at INT_MAX.
        if(visits>=view.node_count) return false;
        ++visits;
        const BvhNode& node=view.nodes[id];
        if(node.count>0) {
            if(node.first<0 || node.count>view.triangle_count || node.first>view.triangle_count-node.count) return false;
            for(int i=node.first;i<node.first+node.count;++i) {
                if(consider_primitive(view,ray,i,hit,any_hit) && any_hit) return true;
            }
        } else {
            float ld=0.f,rd=0.f;
            const bool l=node.left>=0 && node.left<view.node_count && intersect_box(view.nodes[node.left],ray,hit.t,ld);
            const bool r=node.right>=0 && node.right<view.node_count && intersect_box(view.nodes[node.right],ray,hit.t,rd);
            if(l && r) {
                if(used>62) return false;
                if(ld<=rd) {stack[used++]={node.right,rd};id=node.left;}
                else {stack[used++]={node.left,ld};id=node.right;}
                continue;
            }
            if(l || r) {
                if(used>=64) return false;
                id=l?node.left:node.right;
                continue;
            }
        }
        // Count pruned deferred nodes as visits too, just as legacy pop+retest
        // did; otherwise malformed shared/cyclic subtrees may evade its guard.
        for(;;) {
            if(!used) return hit.triangle>=0;
            const Deferred next=stack[--used];
            if(!(next.near_t>hit.t)) {id=next.id;break;}
            if(visits>=view.node_count) return false;
            ++visits;
        }
    }
}
MESHYNI_HD bool trace_intersect(View view,Ray ray,float tmax,RayHit& hit,bool any_hit,int traversal_mode) {
    if(traversal_mode==1) return trace_intersect_cached(view,ray,tmax,hit,any_hit);
    return trace_intersect(view,ray,tmax,hit,any_hit);
}

// Simple low-frequency sky/ground environment with two large studio lobes.
// No environment importance sampler yet; indirect transport samples via BSDF.
MESHYNI_HD F3 trace_environment(F3 d) {
    const float h=clamp01(d.y);
    F3 c=lerp(F3{.49f,.53f,.59f},F3{.25f,.40f,.68f},h);
    c=lerp(c,F3{.095f,.082f,.072f},clamp01(-d.y*2.f));
    const float a=trace_max(0.f,dot(d,F3{-.5144958f,.6859944f,.5144958f}));
    const float b=trace_max(0.f,dot(d,F3{.7071068f,.7071068f,0.f}));
    const float a2=a*a, b2=b*b, a4=a2*a2, b4=b2*b2;
    return c+F3{1.f,.84f,.65f}*(a4*a4*1.6f)+F3{.55f,.75f,1.f}*(b4*b4*.6f);
}
MESHYNI_HD F3 trace_offset(F3 pos,F3 geom) {
    float eps=trace_max(1e-6f,trace_absmax(pos)*4e-7f);
    return pos+geom*eps;
}
// Normal maps use raw RGB tangent-space values (+Y along increasing native V).
// The same UV derivatives/frame convention is used by the high-to-low baker.
// Projection onto smooth normals keeps bent surfaces and mirrored UVs coherent.
MESHYNI_HD F3 trace_mapped_normal(View view,const Surface& m,const Triangle& tr,F2 uv,F3 n) {
    if(m.normal_texture<0 || m.normal_texture>=view.texture_count) return n;
    const F3 a=tr.p[1]-tr.p[0],b=tr.p[2]-tr.p[0];
    const float x1=tr.uv[1].x-tr.uv[0].x,y1=tr.uv[1].y-tr.uv[0].y;
    const float x2=tr.uv[2].x-tr.uv[0].x,y2=tr.uv[2].y-tr.uv[0].y;
    const float det=x1*y2-x2*y1;
    if(!(trace_abs(det)>1e-16f)) return n;
    const float sign=det<0.f?-1.f:1.f;
    F3 t=(a*y2-b*y1)*sign,dv=(b*x1-a*x2)*sign;
    t=t-n*dot(n,t);
    if(!(dot(t,t)>1e-24f)) return n;
    t=normalize(t);
    F3 bt=cross(n,t); if(dot(bt,dv)<0.f) bt=-bt;
    const F3 rgb=sample_texture(view,m.normal_texture,uv);
    const F3 perturbed=t*(2.f*rgb.x-1.f)+bt*(2.f*rgb.y-1.f)+n*(2.f*rgb.z-1.f);
    return dot(perturbed,perturbed)>1e-10f ? normalize(perturbed) : n;
}
MESHYNI_HD bool trace_aniso_frame(const Triangle& tr,const Surface& m,F3 n,AnisoFrame& frame) {
    if(!(m.anisotropy>0.f))return false;
    const float dx1=tr.uv[1].x-tr.uv[0].x,dy1=tr.uv[1].y-tr.uv[0].y;
    const float dx2=tr.uv[2].x-tr.uv[0].x,dy2=tr.uv[2].y-tr.uv[0].y;
    const float det=dx1*dy2-dx2*dy1;
    if(!(trace_abs(det)>1e-16f))return false;
    F3 t=(tr.p[1]-tr.p[0])*dy2-(tr.p[2]-tr.p[0])*dy1;
    t=t-n*dot(n,t);if(!(dot(t,t)>1e-24f))return false;
    // Sign of tangent does not affect an elliptical axial distribution.
    frame=aniso_frame(m,n,t);return true;
}
// Directional-light visibility through closed clear boundaries. This is a
// bounded straight-shadow approximation, not a focused/curved caustic solve.
template<bool OpaqueIsotropic = false>
MESHYNI_HD float trace_light_visibility(View view,F3 start,F3 light,int traversal_mode=0) {
    RayHit h;
    // Only the immutable all-opaque certificate permits this binary shadow query.
    if constexpr (OpaqueIsotropic)
        return trace_intersect(view,{start,light},ray_max_t,h,true,traversal_mode) ? 0.f : 1.f;
    // Legacy keeps its original any-hit preflight. A canonical all-opaque
    // scene can do the same, but mixed clear/opaque scenes must not decide
    // visibility from the material of an arbitrary traversal-first surface.
    if(!view.ordered_clear_shadows) {
        if(!trace_intersect(view,{start,light},ray_max_t,h,true,traversal_mode))return 1.f;
        const int first=view.triangles[h.triangle].material;
        if(first<0 || first>=view.material_count || view.materials[first].optical_model!=2)return 0.f;
    }
    float trans=1.f;
    for(int j=0;j<12;++j) {
        if(!trace_intersect(view,{start,light},ray_max_t,h,false,traversal_mode))return trans;
        const auto& t=view.triangles[h.triangle];
        if(t.material<0 || t.material>=view.material_count)return 0.f;
        const auto& s=view.materials[t.material]; if(s.optical_model!=2)return 0.f;
        const auto ng=normalize(cross(t.p[1]-t.p[0],t.p[2]-t.p[0]));
        const float d=dot(ng,light);float ct;
        trans*=1.f-dielectric_fresnel(fabsf(d),d<0.f?1.f:s.ior,d<0.f?s.ior:1.f,ct);
        if(trans<1e-5f)return 0.f;
        const auto p=t.p[0]*(1.f-h.u-h.v)+t.p[1]*h.u+t.p[2]*h.v;
        start=trace_offset(p,d>=0.f?ng:-ng);
    }
    return 0.f; // cannot establish visibility within work bound
}
// Exact connection from ideal film/mirror to a finite angular emitter.
// The environment excludes this explicit light, so the ordinary sampled
// reflection lobe cannot count it twice. Delta-sun radius zero is unmodified.
// Integrated incident intensity I becomes radiance I/Omega for a uniform
// solid-angle cone. Sub-resolution cones (Omega<1e-8 sr) are regularized
// to keep their radiance bounded in the float renderer.
template<class LightParams>
MESHYNI_HD float trace_delta_sun_weight(const Surface& m,const LightParams& p,F3 n,F3 geom,F3 wo,bool entering,F3& wi) {
    wi=normalize(reflect(-wo,n));
    if(!(m.optical_model==1||m.optical_model==2) || !(p.light_cone_one_minus_cos>0.f)
       || !(p.light_intensity>0.f) || !(dot(n,wo)>0.f) || !(dot(geom,wi)>0.f))return 0.f;
    const F3 delta=wi-p.toward_light;
    // Chord comparison remains useful for tiny cones, where dot(wi,axis)
    // and 1-one_minus_cos can both round to 1.
    if(dot(delta,delta)>2.f*p.light_cone_one_minus_cos)return 0.f;
    float ct;
    const float f=m.optical_model==1 ? tissue_film(m,dot(n,wo),ct):
        dielectric_fresnel(dot(n,wo),entering?1.f:m.ior,entering?m.ior:1.f,ct);
    const float weight=(p.light_intensity/fmaxf(1e-8f,directional_cone_solid_angle(p.light_cone_one_minus_cos)))*f;
    return finite_float(weight)?weight:0.f;
}
// Evaluate one independently visible directional emitter; the key uses the
// legacy arithmetic/RNG path and the two optional entries are additive.
template<bool OpaqueIsotropic, class LightParams>
MESHYNI_HD void trace_direct(View view,const Surface& m,const LightParams& light,
    F3 n,F3 geom,F3 wo,F3 pos,F3 start,F3 color,int optical,bool entering,bool directional,
    const AnisoFrame& frame,F3 throughput,int traversal_mode,unsigned& state,F3& radiance) {
    if(optical!=0 && light.light_cone_one_minus_cos>0.f) {
        F3 mirror;
        const float delta_weight=trace_delta_sun_weight(m,light,n,geom,wo,entering,mirror);
        if(delta_weight>0.f) {
            const float visible=trace_light_visibility<OpaqueIsotropic>(view,start,mirror,traversal_mode);
            const F3 contribution=throughput*light.light_color*(delta_weight*visible);
            if(trace_finite(contribution))radiance=radiance+contribution;
        }
    }
    const F3 sun_direction=(light.light_intensity>0.f&&optical!=2) ? sample_directional_cone(light.toward_light,light.light_cone_one_minus_cos,state):light.toward_light;
    const float cosine=dot(n,sun_direction);
    const float gc=dot(geom,sun_direction);
    const bool front=cosine>0.f && gc>0.f;
    const bool rear=optical==1 && m.tissue_transmission>0.f && cosine<0.f && gc<0.f;
    if(light.light_intensity>0.f && optical!=2 && (front||rear)) {
        const float vis=trace_light_visibility<OpaqueIsotropic>(view,front?start:trace_offset(pos,-geom),sun_direction,traversal_mode);
        if(vis>0.f) {
            F3 f=optical==1?tissue_eval(m,color,n,wo,sun_direction):
                (directional?aniso_eval(m,color,n,wo,sun_direction,frame):brdf_eval(m,color,n,wo,sun_direction));
            F3 contribution=throughput*f*light.light_color*(fabsf(cosine)*light.light_intensity*vis);
            if(trace_finite(contribution)) radiance=radiance+contribution;
        }
    }
}
template<bool OpaqueIsotropic = false>
MESHYNI_HD F3 trace_sample(View view,Params params,Ray ray,unsigned& state) {
    F3 radiance{0.f,0.f,0.f},throughput{1.f,1.f,1.f};
    for(int bounce=0;bounce<params.max_bounces;++bounce) {
        RayHit hit;
        if(!trace_intersect(view,ray,ray_max_t,hit,false,params.traversal_mode)) {
            radiance=radiance+throughput*trace_environment(ray.direction); break;
        }
        const Triangle& tr=view.triangles[hit.triangle];
        if(tr.material<0 || tr.material>=view.material_count || !view.materials) break;
        const Surface& m=view.materials[tr.material];
        const int optical=OpaqueIsotropic ? 0 : m.optical_model;
        const F3 wo=-ray.direction;
        F3 geom=normalize(cross(tr.p[1]-tr.p[0],tr.p[2]-tr.p[0]));
        const bool entering=dot(geom,wo)>=0.f;
        if(!entering) geom=-geom;
        const float w=1.f-hit.u-hit.v;
        F3 n=normalize(tr.n[0]*w+tr.n[1]*hit.u+tr.n[2]*hit.v);
        if(dot(n,geom)<0.f) n=-n;
        if(!(dot(n,wo)>1e-6f)) n=geom;
        const F2 uv={tr.uv[0].x*w+tr.uv[1].x*hit.u+tr.uv[2].x*hit.v,
                     tr.uv[0].y*w+tr.uv[1].y*hit.u+tr.uv[2].y*hit.v};
        if(m.normal_texture>=0) {
            const F3 mapped=trace_mapped_normal(view,m,tr,uv,n);
            if(dot(mapped,geom)>1e-6f && dot(mapped,wo)>1e-6f) n=mapped;
        }
        AnisoFrame frame{}; const bool directional=!OpaqueIsotropic && trace_aniso_frame(tr,m,n,frame);
        const F3 color=surface_color(view,m,uv);
        // Reconstruct the intersection from barycentrics (less error than
        // ray_origin + t*direction for distant cameras).
        const F3 pos=tr.p[0]*w+tr.p[1]*hit.u+tr.p[2]*hit.v;
        const F3 start=trace_offset(pos,geom);
        trace_direct<OpaqueIsotropic>(view,m,params,n,geom,wo,pos,start,color,optical,entering,directional,frame,throughput,params.traversal_mode,state,radiance);
        for(int i=0;i<params.extra_count;++i)
            trace_direct<OpaqueIsotropic>(view,m,params.extras[i],n,geom,wo,pos,start,color,optical,entering,directional,frame,throughput,params.traversal_mode,state,radiance);
        if(bounce+1>=params.max_bounces) break;
        const BrdfSample sampled=optical==1?sample_tissue(m,color,n,wo,state):
            (optical==2?sample_dielectric(m,n,wo,entering,state):
            (directional?sample_aniso(m,color,n,wo,state,frame):sample_brdf(m,color,n,wo,state)));
        const bool crosses=dot(sampled.wi,geom)<0.f;
        if(!(sampled.pdf>0.f) || (!optical&&crosses) ||
           (crosses!=(dot(sampled.wi,n)<0.f)) || dot(sampled.wi,geom)==0.f || !trace_finite(sampled.weight)) break;
        throughput=throughput*sampled.weight;
        if(!trace_finite(throughput) || !(max_component(throughput)>0.f)) break;
        if(bounce>=3) {
            float keep=trace_max(.05f,trace_min(.95f,max_component(throughput)));
            if(rng(state)>=keep) break;
            throughput=throughput/keep;
        }
        ray={crosses?trace_offset(pos,-geom):start,normalize(sampled.wi)};
    }
    return trace_finite(radiance)?radiance:F3{0.f,0.f,0.f};
}

template<bool OpaqueIsotropic = false>
MESHYNI_HD F3 trace_pixel(View view,Params p,int x,int y) {
    // Per-pixel state is independent of thread scheduling (both backends).
    const unsigned idx=static_cast<unsigned>(y)*static_cast<unsigned>(p.width)+static_cast<unsigned>(x);
    unsigned state=seed_rng(p.seed ^ (idx*0x9e3779b9u));
    F3 sum{0.f,0.f,0.f};
    for(int s=0;s<p.samples;++s) {
        const F2 jitter=camera_jitter(static_cast<unsigned>(s),static_cast<unsigned>(p.samples),state,p.sampling_mode);
        const float sx=(2.f*(static_cast<float>(x)+jitter.x)/static_cast<float>(p.width)-1.f)*p.tan_half_y*p.aspect;
        const float sy=(1.f-2.f*(static_cast<float>(y)+jitter.y)/static_cast<float>(p.height))*p.tan_half_y;
        Ray ray{p.origin,normalize(p.forward+p.right*sx+p.up*sy)};
        sum=sum+trace_sample<OpaqueIsotropic>(view,p,ray,state);
    }
    return sum/static_cast<float>(p.samples);
}

} // namespace meshyni::rt
