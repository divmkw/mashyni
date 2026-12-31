#include "meshyni/face_groom.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace meshyni;
namespace fg=meshyni::face_groom;
static void check(bool b,const char* s){if(!b)throw std::runtime_error(s);}
template<class F>static void rejects(F f){try{f();}catch(const std::invalid_argument&){return;}throw std::runtime_error("expected input rejection");}
static double norm(Vec3 v){return std::sqrt(dot(v,v));}
static Vec3 unit(Vec3 v){return v*(1/norm(v));}
static double point_segment(Vec3 p,Vec3 a,Vec3 b){auto d=b-a;return norm(p-(a+d*std::clamp(dot(d,p-a)/dot(d,d),0.,1.)));}
static Vec3 pos(const Mesh& m,std::size_t i){return m.vertices.at(m.indices.at(i)).position;}
static bool ray(Vec3 o,Vec3 d,Vec3 a,Vec3 b,Vec3 c,double& t){
    auto ab=b-a,ac=c-a,p=cross(d,ac);double det=dot(ab,p);if(std::abs(det)<1e-15)return false;
    auto v=o-a;double u=dot(v,p)/det;if(u<0||u>1)return false;
    auto q=cross(v,ab);double w=dot(d,q)/det;if(w<0||u+w>1)return false;
    t=dot(ac,q)/det;return t>1e-7;
}
static void check_ray(const Mesh& hairs,const Mesh& pad){
    // Prove a non-root shader-visible point receives and blocks a slanted light ray:
    // trace from actual support toward the chosen groom triangle, not just an AABB.
    const Vec3 to_light=unit({.19,.17,1});bool witness=false;
    for(std::size_t i=hairs.indices.size()/12/3*3;i<hairs.indices.size() && !witness;i+=3*37){
        auto a=pos(hairs,i),b=pos(hairs,i+1),c=pos(hairs,i+2),mid=(a+b+c)*(1./3);
        for(std::size_t j=0;j<pad.indices.size();j+=3){
            double t=0;if(!ray(mid,to_light*(-1),pos(pad,j),pos(pad,j+1),pos(pad,j+2),t)||t<.00012)continue;
            auto o=mid-to_light*(t-1e-7);double k=0;
            if(ray(o,to_light,a,b,c,k)&&std::abs(k-(t-1e-7))<1e-9){witness=true;break;}
        }
    }
    check(witness,"missing true fiber shadow occluder over support");
}
// Independent support XY lookup: find the containing projected triangle, then
// intersect the vertical ray. Does not use the generator's barycentric anchor.
struct PatchProbe{
    const Mesh& m;std::array<std::vector<std::size_t>,80*80> bins;
    int ix(double x)const{return std::clamp(int((x+.09)/.18*80),0,79);}
    int iy(double y)const{return std::clamp(int((y+.04)/.16*80),0,79);}
    explicit PatchProbe(const Mesh& pad):m(pad){
        for(size_t j=0;j<m.indices.size();j+=3){
            auto a=pos(m,j),b=pos(m,j+1),c=pos(m,j+2);
            for(auto y=iy(std::min({a.y,b.y,c.y}));y<=iy(std::max({a.y,b.y,c.y}));++y)
            for(auto x=ix(std::min({a.x,b.x,c.x}));x<=ix(std::max({a.x,b.x,c.x}));++x)bins[y*80+x].push_back(j);
        }
    }
    bool gap(Vec3 c,double& ret) const{
        for(auto j:bins[iy(c.y)*80+ix(c.x)]){
            double t{};
            if(ray({c.x,c.y,1},{0,0,-1},pos(m,j),pos(m,j+1),pos(m,j+2),t)){
                ret=c.z-(1-t);return true;
            }
        }
        return false;
    }
};
void contact_audit(const Mesh& hairs,const PatchProbe& skin,std::size_t nstrands){
    constexpr unsigned sides=4;std::size_t roots=0,root_misses=0,buried=0,covered=0;double max_root=0,min_gap=1;bool root=true;
    for(std::size_t i=0;i<hairs.vertices.size();){
        auto tip=!hairs.vertices[i].tangent.has_value();
        Vec3 center=tip?hairs.vertices[i].position:(hairs.vertices[i].position+hairs.vertices[i+sides/2].position)*.5;
        double gap=0;auto on=skin.gap(center,gap);
        if(root){++roots;if(!on)++root_misses;else max_root=std::max(max_root,std::abs(gap));}
        if(!root&&on){++covered;min_gap=std::min(min_gap,gap);if(gap<-.00008)++buried;}
        root=tip;i+=tip?1:sides+1;
    }
    std::cout<<" independent_root_projection "<<max_root<<" missing_roots "<<root_misses<<" supported_nonroot_knots "<<covered<<" min_z_gap "<<min_gap<<" buried_beyond_80um "<<buried<<"\n";
    check(buried==0,"sampled centerline tunnels below support");
    check(roots==nstrands && root_misses==0 && max_root<1e-9,"independent patch root contact");
}

int main(){
try{
    Mesh m;m.vertices={{{0,0,0},{0,0,1}},{{.2,0,0},{0,0,1}},{{0,.2,0},{0,0,1}}};m.indices={0,1,2};
    groom::Anchor a{0,{.4,.3,.3}};fg::Span span{{0,.001,.010},{.007,.026,.009},{.024,.026,.002}};
    fg::Guide g{a,{span},.0002};fg::Settings cfg;cfg.tolerance_m=.00004;
    auto r=fg::tessellate(m,{g},cfg);check(r.strands.size()==1&&r.knots.size()>4,"curve subdivision");
    auto root=groom::root_position(m,a);check(norm(r.knots.front()-root)<1e-12,"anchor");
    // Test entire cubic against tessellated centerline, irrespective of segmentation.
    for(unsigned i=0;i<=1000;++i){
        double t=i*.001,s=1-t;Vec3 p=root+span.c1*(3*s*s*t)+span.c2*(3*s*t*t)+span.end*(t*t*t);
        double nearest=1;for(std::size_t j=1;j<r.knots.size();++j)nearest=std::min(nearest,point_segment(p,r.knots[j-1],r.knots[j]));
        check(nearest<=cfg.tolerance_m*(1+1e-9),"centerline exceeds distance tolerance");
    }
    for(std::size_t i=0;i+1<r.knots.size();++i){
        auto vi=i*(cfg.sides+1);auto radius=norm(r.mesh.vertices[vi].position-r.knots[i]);check(radius>0 && radius<=g.radius_m*1.000001,"taper");
        if(i)check(radius<norm(r.mesh.vertices[vi-(cfg.sides+1)].position-r.knots[i-1]),"monotone taper");
    }
    for(std::size_t i=0;i<r.mesh.indices.size();i+=3){
        auto n=cross(pos(r.mesh,i+1)-pos(r.mesh,i),pos(r.mesh,i+2)-pos(r.mesh,i));
        check(norm(n)>1e-16 && dot(n,r.mesh.vertices[r.mesh.indices[i]].normal)>0,"winding");
    }
    for(const auto& v:r.mesh.vertices)if(v.tangent){Vec3 tangent{v.tangent->x,v.tangent->y,v.tangent->z};check(std::abs(dot(v.normal,tangent))<1e-9,"frame");}
    auto simple=g;simple.spans={{{0,.002,0},{0,.008,0},{0,.01,0}}};check(fg::tessellate(m,{simple},cfg).knots.size()==2,"straight LOD");
    auto multi=g;multi.spans.push_back({{.028,.026,.001},{.033,.023,.002},{.034,.021,.005}});
    check(norm(fg::tessellate(m,{multi},cfg).knots.back()-(root+multi.spans.back().end))<1e-13,"multi-span endpoint");
    auto shifted=m;for(auto& v:shifted.vertices)v.position.z+=.004;
    check(std::abs(fg::tessellate(shifted,{g},cfg).knots.front().z-.004)<1e-12,"deformed support anchoring");
    auto invalid=g;invalid.root.barycentric={1.5,-.5,0};rejects([&]{fg::tessellate(m,{invalid},cfg);});
    invalid=g;invalid.spans[0].c1.x=std::nan("");rejects([&]{fg::tessellate(m,{invalid},cfg);});
    invalid=g;invalid.spans[0]={};rejects([&]{fg::tessellate(m,{invalid},cfg);});
    auto small=cfg;small.max_triangles=cfg.sides;rejects([&]{fg::tessellate(m,{g},small);});
    auto depth=cfg;depth.max_depth=1;rejects([&]{fg::tessellate(m,{g},depth);});
    std::array<fg::Stats,3> hi{},lo{};auto high=fg::demo_scene(true,&hi),low=fg::demo_scene(false,&lo);
    validate_scene(high);validate_scene(low);
    PatchProbe support(high.meshes[0]);
    for(int i=0;i<3;++i){
        auto& h=hi[i];auto& l=lo[i];auto& hairs=high.meshes[7+i];
        check(h.guides==l.guides && h.guides>40 && h.max_root_gap_m==0 && h.triangles>2*l.triangles && h.knots>l.knots,"LOD or roots");
        check(h.curve_payload_bytes==l.curve_payload_bytes && h.geometry_bytes>h.curve_payload_bytes,"payload");
        check_ray(hairs,high.meshes[0]);contact_audit(hairs,support,h.guides);
        std::cout<<hairs.name<<" guides "<<h.guides<<" spans "<<h.spans<<" curve_payload_B "<<h.curve_payload_bytes
            <<" high_knots "<<h.knots<<" low_knots "<<l.knots<<" high_tris "<<h.triangles<<" low_tris "<<l.triangles
            <<" high_mesh_B "<<h.geometry_bytes<<" low_mesh_B "<<l.geometry_bytes<<" root_gap "<<h.max_root_gap_m
            <<" max_bound_m "<<h.max_leaf_bound_m<<" ray_occluder yes\n";
    }
    auto again=fg::demo_scene(false);const auto& aa=again.meshes.back();const auto& bb=low.meshes.back();
    check(aa.indices==bb.indices && aa.vertices.size()==bb.vertices.size(),"repeat size");
    for(size_t i=0;i<aa.vertices.size();++i)check(norm(aa.vertices[i].position-bb.vertices[i].position)==0,"repeat geometry");
    std::cout<<"adaptive rooted facial groom PASS\n";return 0;
} catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
