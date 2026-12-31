#include "meshyni/groom.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace meshyni;
using namespace meshyni::groom;
namespace {
void chk(bool b,const char* s){if(!b)throw std::runtime_error(s);}
double d(Vec3 a,Vec3 b){return std::sqrt(dot(a-b,a-b));}
bool near(double a,double b,double e=1e-11){return std::abs(a-b)<e;}
template<class F> void fails(F f){try{f();}catch(const std::invalid_argument&){return;}throw std::runtime_error("missing validation");}
Mesh plane(){
    Mesh m;m.name="unit_plane";
    for(Vec3 p:std::vector<Vec3>{{0,0,0},{0,0,1},{1,0,0},{1,0,1}})m.vertices.push_back({p,{0,1,0},{},{}});
    m.indices={0,1,2,2,1,3};return m;
}
}
int main()try{
    auto m=plane();Settings s;s.density_per_m2=257;s.seed=42;s.length_jitter=0;
    s.length_m=.037;s.root_radius_m=.0008;
    auto r=generate(m,s);auto same=generate(m,s);
    chk(near(r.stats.surface_area_m2,1)&&r.roots.size()==257,"area/density");
    const auto K=s.sides,R=s.segments+1;chk(r.mesh.indices.size()==257*6*s.segments*K,"indices");
    chk(r.stats.vertices==r.mesh.vertices.size()&&r.stats.triangles==r.mesh.indices.size()/3,"stats");
    chk(r.stats.mesh_bytes==r.stats.vertices*sizeof(Vertex)+r.mesh.indices.size()*sizeof(std::uint32_t),"byte report");
    chk(r.stats.max_root_residual_m<1e-13,"residual");
    unsigned second=0;
    for(std::size_t i=0;i<r.roots.size();++i){
        auto root=root_position(m,r.roots[i]);chk(d(root,r.points[i*R])<1e-14&&near(root.y,0),"root plane");
        chk(near(r.roots[i].barycentric.x+r.roots[i].barycentric.y+r.roots[i].barycentric.z,1),"barycentric");
        second+=r.roots[i].triangle==1;
        double L=0;
        for(unsigned k=0;k<R;++k){
            auto p=r.points[i*R+k];Vec3 center{};double radius=s.root_radius_m*(1+(s.tip_radius_ratio-1)*double(k)/s.segments);
            if(k) L+=d(p,r.points[i*R+k-1]);
            for(unsigned j=0;j<K;++j){
                auto& a=r.mesh.vertices[(i*R+k)*K+j];
                chk(a.position.x>=r.stats.bounds.min.x&&a.position.x<=r.stats.bounds.max.x,"old bounds");
                chk(near(d(a.position,p),radius)&&near(dot(a.normal,a.normal),1),"ring/taper");
                chk(bool(a.tangent)&&near(a.normal.x*a.tangent->x+a.normal.y*a.tangent->y+a.normal.z*a.tangent->z,0),"tangent frame");
                chk(near(a.uv.x,double(k)/s.segments),"strand U");
                chk(d(a.position,same.mesh.vertices[(i*R+k)*K+j].position)==0,"nondeterministic");
                center=center+a.position*(1./K);
            }
            chk(d(center,p)<1e-13,"ring origin");
        }chk(near(L,s.length_m),"length control");
    }
    chk(second>92&&second<165,"triangle sample distribution");
    for(std::size_t k=0;k<r.mesh.indices.size();k+=3){
        const auto &a=r.mesh.vertices.at(r.mesh.indices[k]),&b=r.mesh.vertices.at(r.mesh.indices[k+1]),&c=r.mesh.vertices.at(r.mesh.indices[k+2]);
        chk(dot(cross(b.position-a.position,c.position-a.position),a.normal+b.normal+c.normal)>0,"winding or degeneracy");
    }
    auto s2=s;s2.sides=6;auto fuller=generate(m,s2);chk(r.stats.triangles*2==fuller.stats.triangles,"lod");
    for(std::size_t i=0;i<r.points.size();++i)chk(d(r.points[i],fuller.points[i])==0,"lod changes guide");
    s2=s;s2.seed++;chk(d(generate(m,s2).points.front(),r.points.front())>.001,"seed unused");
    s2=s;s2.comb={-1,0,0};auto rev=generate(m,s2);chk(rev.points[R-1].x<rev.points[0].x&&r.points[R-1].x>r.points[0].x,"comb reversal");
    Guide g{{0,{.4,.3,.3}},{0,0,1},1.5};auto guided=generate(m,s,{g});
    chk(guided.points[R-1].z>guided.points[0].z,"guide orientation");
    double route=0;for(unsigned k=1;k<R;k++)route+=d(guided.points[k],guided.points[k-1]);
    chk(near(route,1.5*s.length_m),"guide length");
    s2=s;s2.clumping=1;auto cl=generate(m,s2,{g});
    // Clumping bends each fiber toward the guide root without changing arc length or root.
    Vec3 gp=root_position(m,g.root);double before=0,after=0;
    for(std::size_t i=0;i<r.roots.size();++i){auto u=guided.points[i*R+R-1],v=cl.points[i*R+R-1];u.y=v.y=0;before+=d(u,gp);after+=d(v,gp);}
    chk(after<before-1,"clumping ineffective");
    fails([&]{generate(m,s2);});s2=s;s2.segments=1;fails([&]{generate(m,s2);});
    s2=s;s2.density_per_m2=100000;fails([&]{generate(m,s2);});s2=s;s2.density_per_m2=21000;fails([&]{generate(m,s2);});
    s2=s;s2.length_m=std::numeric_limits<double>::quiet_NaN();fails([&]{generate(m,s2);});
    fails([&]{root_position(m,{0,{-1,1,1}});});fails([&]{root_position(m,{4,{1,0,0}});});
    auto bad=m;bad.indices[3]=77;fails([&]{generate(bad,s);});bad=m;bad.vertices[1].position=bad.vertices[0].position;fails([&]{generate(bad,s);});
    s2=s;s2.density_per_m2=0;chk(generate(m,s2).mesh.indices.empty(),"zero density");
    std::cout<<"PASS groom: 257 anchored strands / winding / deterministic roots and radial LOD / clump / measured arc lengths / budgets / malformed data\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
