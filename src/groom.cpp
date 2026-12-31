#include "meshyni/groom.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace meshyni::groom {
namespace {
[[noreturn]] void bad(const char* x){ throw std::invalid_argument(std::string("groom: ")+x); }
bool range(double x,double a,double b){ return x>=a&&x<=b; } // NaN is outside.
bool ok(Vec3 a){ return range(a.x,-1e6,1e6)&&range(a.y,-1e6,1e6)&&range(a.z,-1e6,1e6); }
double len(Vec3 v){ return std::sqrt(dot(v,v)); }
Vec3 unit(Vec3 v){ double l=len(v); if(!(l>1e-15&&std::isfinite(l))) bad("singular strand frame"); return v*(1./l); }
Vec3 perpendicular(Vec3 n){
    const Vec3 axis=std::abs(n.x)<.72 ? Vec3{1,0,0}: Vec3{0,0,1};
    return unit(axis - n*dot(n,axis));
}
Vec3 flatten(Vec3 d,Vec3 n){return d-n*dot(d,n);}
Vec3 direction(Vec3 d,Vec3 n){d=flatten(d,n);return len(d)>1e-10?unit(d):Vec3{};}
struct RNG{
    std::uint64_t s;
    double draw(){
        auto z=(s+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;z^=z>>31;
        return static_cast<double>(z>>11)*0x1p-53;
    }
};
std::array<const Vertex*,3> verts(const Mesh& m,std::size_t t){
    if(m.indices.size()%3 || t>=m.indices.size()/3)bad("anchor triangle out of range");
    std::array<const Vertex*,3> v{};
    for(unsigned j=0;j<3;++j){
        auto i=m.indices[3*t+j]; if(i>=m.vertices.size())bad("bad source index");
        v[j]=&m.vertices[i]; if(!ok(v[j]->position)||!ok(v[j]->normal))bad("invalid source attributes");
    } return v;
}
Vec3 bary(const std::array<const Vertex*,3>& v,Vec3 w){
    if(!range(w.x,0,1)||!range(w.y,0,1)||!range(w.z,0,1)||std::abs(w.x+w.y+w.z-1)>1e-12)
        bad("invalid barycentric anchor");
    return v[0]->position*w.x+v[1]->position*w.y+v[2]->position*w.z;
}
Vec3 norm(const std::array<const Vertex*,3>& v,Vec3 w){
    const auto face=unit(cross(v[1]->position-v[0]->position,v[2]->position-v[0]->position));
    auto n=v[0]->normal*w.x+v[1]->normal*w.y+v[2]->normal*w.z;
    if(len(n)<1e-12) return face;
    n=unit(n);return dot(n,face)>.08?n:face; // guard inverted/pathological imported normals
}
void grow(Bounds& b,Vec3 p){
    b.min={std::min(b.min.x,p.x),std::min(b.min.y,p.y),std::min(b.min.z,p.z)};
    b.max={std::max(b.max.x,p.x),std::max(b.max.y,p.y),std::max(b.max.z,p.z)};
}
struct G {Vec3 p,dir;double scale;};
}
Vec3 root_position(const Mesh& m,const Anchor& a){return bary(verts(m,a.triangle),a.barycentric);}
Result generate(const Mesh& m,const Settings& s,const std::vector<Guide>& guides){
    if(!range(s.density_per_m2,0,1e11)||!range(s.length_m,1e-5,5)||!range(s.root_radius_m,1e-7,s.length_m*.2)
       ||!range(s.tip_radius_ratio,.01,1)||!range(s.comb_strength,0,1)||!range(s.clumping,0,1)
       ||!range(s.length_jitter,0,.85)||!ok(s.comb)||len(s.comb)<1e-12||s.segments<2||s.segments>32
       ||s.sides<3||s.sides>12||guides.size()>256)bad("settings out of range");
    if(s.clumping>0&&guides.empty())bad("clumping requires at least one guide");
    if(m.indices.empty()||m.indices.size()%3||m.indices.size()>600000||m.vertices.size()>250000)bad("invalid or oversized source");
    std::vector<double> cdf;cdf.reserve(m.indices.size()/3);
    double area=0;
    for(std::size_t t=0;t<m.indices.size()/3;++t){
        auto v=verts(m,t);auto n=cross(v[1]->position-v[0]->position,v[2]->position-v[0]->position);
        const double a=len(n)*.5;
        if(!(a>1e-14&&area+a>area))bad("degenerate or unresolvable source face");
        area+=a;cdf.push_back(area);
    }
    std::vector<G> gs;gs.reserve(guides.size());
    for(auto& g:guides){
        if(!ok(g.direction)||len(g.direction)<1e-12||!range(g.length_scale,.1,4))bad("invalid guide");
        gs.push_back({root_position(m,g.root),g.direction,g.length_scale});
    }
    Result out;out.mesh.name="groom_tapered_strands";out.mesh.material=m.material;out.stats.surface_area_m2=area;
    double estimate=std::floor(area*s.density_per_m2+.5);
    if(!range(estimate,0,50000))bad("root budget exceeded");
    const auto count=static_cast<std::size_t>(estimate);
    const auto rings=s.segments+1, K=s.sides;
    const std::size_t nv=count*rings*K, ni=count*s.segments*K*6;
    if(nv>250000||ni>1500000||count*gs.size()>3000000)bad("tessellation/guide budget exceeded");
    if(!count)return out;
    out.roots.reserve(count); out.points.reserve(count*rings);
    auto& mesh=out.mesh; mesh.vertices.reserve(nv);mesh.indices.reserve(ni);
    const double inf=std::numeric_limits<double>::infinity();
    Bounds bounds{{inf,inf,inf},{-inf,-inf,-inf}}; RNG rng{s.seed};
    std::array<double,12> sn{},cs{};
    for(unsigned side=0;side<K;++side){double a=2*std::numbers::pi*side/K;cs[side]=std::cos(a);sn[side]=std::sin(a);}
    for(std::size_t i=0;i<count;++i){
        const double a=rng.draw()*area;
        const auto t=std::min(std::size_t(std::upper_bound(cdf.begin(),cdf.end(),a)-cdf.begin()),cdf.size()-1);
        const double r=std::sqrt(rng.draw()),v1=r*rng.draw(); Anchor root{t,{1-r,v1,r-v1}};
        auto v=verts(m,t); auto p=bary(v,root.barycentric);auto n=norm(v,root.barycentric);
        out.roots.push_back(root);
        const G* g=nullptr;double nearest=inf;
        for(auto& e:gs){const Vec3 d=p-e.p;double d2=dot(d,d);if(d2<nearest){nearest=d2;g=&e;}}
        const double L=s.length_m*(g?g->scale:1)*(1+s.length_jitter*(2*rng.draw()-1));
        Vec3 comb=direction(g?g->dir:s.comb,n);
        Vec3 toward=g ? flatten(g->p-p,n):Vec3{};
        if(len(toward)>1e-14)toward=toward*(std::min(1.,L/len(toward))/L);
        const Vec3 drift=comb*(2.8*s.comb_strength)+toward*(2.5*s.clumping);
        const double phase=rng.draw()*2*std::numbers::pi;
        const Vec3 x=perpendicular(n),y=cross(n,x), scatter=x*std::cos(phase)+y*std::sin(phase);
        const Vec3 sway=scatter*(.15*s.length_jitter);
        std::array<Vec3,33> pts{};pts[0]=p;
        // Constant arc-length segments; comb/clump turn progressively, not a translated root.
        for(unsigned k=1;k<=s.segments;++k){
            double u=(static_cast<double>(k)-.5)/s.segments;
            pts[k]=pts[k-1]+unit(n+drift*(.45+u)+sway*(.5+u))*(L/s.segments);
        }
        const auto base=static_cast<std::uint32_t>(mesh.vertices.size());
        Vec3 across{};Vec3 centroid{};
        for(unsigned k=0;k<rings;++k){
            const double u=double(k)/s.segments;
            Vec3 tangent=unit(pts[std::min(k+1,s.segments)]-pts[k==0?0:k-1]);
            across=k==0?perpendicular(tangent):unit(flatten(across,tangent));
            Vec3 b=cross(tangent,across); out.points.push_back(pts[k]);
            const double radius=s.root_radius_m*(1+(s.tip_radius_ratio-1)*u);
            for(unsigned j=0;j<K;++j){
                Vec3 radial=across*cs[j]+b*sn[j];
                Vertex vx;vx.position=pts[k]+radial*radius;vx.normal=radial;
                if(!ok(vx.position))bad("strand point outside supported bounds");
                vx.uv={u,1.-double(j)/K};vx.tangent=Vec4{tangent.x,tangent.y,tangent.z,1};
                mesh.vertices.push_back(vx); grow(bounds,vx.position);
                if(k==0)centroid=centroid+vx.position*(1./K);
            }
            if(k==s.segments)continue;
            for(unsigned j=0;j<K;++j){
                const auto lo=base+k*K+j, next=base+k*K+(j+1)%K;
                mesh.indices.insert(mesh.indices.end(),{lo,next,lo+K,next,next+K,lo+K});
            }
        }
        out.stats.max_root_residual_m=std::max(out.stats.max_root_residual_m,len(centroid-p));
    }
    out.stats.bounds=bounds;out.stats.strands=count;out.stats.vertices=nv;out.stats.triangles=ni/3;
    out.stats.mesh_bytes=nv*sizeof(Vertex)+ni*sizeof(std::uint32_t);
    out.stats.curve_bytes=out.roots.size()*sizeof(Anchor)+out.points.size()*sizeof(Vec3);
    return out;
}
Scene demo_scene(unsigned sides){
    Scene sc;sc.materials={{"deep_indigo_backing",{.023,.037,.067},0,.7,""},
        {"pearl_white_fiber",{.88,.87,.84},0,.43,""},{"slate_studio",{.025,.044,.067},0,.76,""}};
    sc.materials[1].anisotropy=.55; // longitudinal opaque microfacet reflection, not fiber transmission
    Mesh src;src.name="woven_sample_cap";
    constexpr unsigned cols=18,rows=12;
    for(unsigned j=0;j<=rows;++j)for(unsigned i=0;i<=cols;++i){
        double x=double(i)/cols*2-1,z=double(j)/rows*2-1;
        // Curved asymmetric swatch; no third-party mesh or hair assets.
        double h=.042-.016*x*x-.012*z*z+.003*x*z;
        auto n=unit(Vec3{(.032*x-.003*z)/.14,1,(.024*z-.003*x)/.075});
        src.vertices.push_back({{x*.14,h,z*.075},n,{(x+1)*.5,(z+1)*.5},{}});
    }
    for(unsigned j=0;j<rows;++j)for(unsigned i=0;i<cols;++i){
        unsigned a=j*(cols+1)+i,b=a+1,c=a+cols+1,d=c+1;
        src.indices.insert(src.indices.end(),{a,c,b,b,c,d});
    }
    std::vector<Guide> guides;
    for(unsigned j=1;j<rows;j+=3)for(unsigned i=1;i<cols;i+=3){
        double x=double(i)/cols,z=double(j)/rows;
        guides.push_back({{2*(j*cols+i),{.36,.31,.33}},{.75,0,.65*std::sin(5*x+2*z)},.93+.25*std::sin(3*z+2*x)});
    }
    Settings cfg;cfg.sides=sides;cfg.segments=5;cfg.seed=117;cfg.density_per_m2=35000;
    cfg.root_radius_m=.00065;cfg.tip_radius_ratio=.12;cfg.length_m=.044;
    cfg.comb_strength=.89;cfg.clumping=.58;cfg.length_jitter=.26;
    auto fur=generate(src,cfg,guides);fur.mesh.material=1;
    Mesh floor;floor.name="receiver";floor.material=2;
    for(auto p:std::array<Vec3,4>{Vec3{-.8,-.009,-.8},{.8,-.009,-.8},{-.8,-.009,.8},{.8,-.009,.8}})
        floor.vertices.push_back({p,{0,1,0},{},{}});
    floor.indices={0,2,1,1,2,3};
    sc.meshes.push_back(std::move(src));sc.meshes.push_back(std::move(fur.mesh));sc.meshes.push_back(std::move(floor));
    sc.nodes.push_back({"white_fiber_study",-1,{}, {0,1,2}});
    sc.camera={{.14,.175,.27},{.009,.035,.003},{0,1,0},39};sc.light={{.55,-.75,-.42},{1,.94,.86},4.0};return sc;
}
}
