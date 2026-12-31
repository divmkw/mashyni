#include "meshyni/rt_scene.hpp"
#include "meshyni/rt_trace_shared.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace meshyni;
using namespace meshyni::rt;
namespace {
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
template<class F> void rejects(F f) {
    try { f(); } catch(const std::runtime_error&) {return;}
    throw std::runtime_error("invalid scene/mode accepted");
}
Scene empty_mesh() {
    Scene s;
    for(int i=0;i<2;++i) {
        s.materials.push_back({});
        s.meshes.push_back({}); s.meshes.back().material=static_cast<unsigned>(i);
    }
    s.nodes.push_back({"instance",-1,Mat4{},{0,1}});
    return s;
}
void add(Scene& s,unsigned tag,Vec3 a,Vec3 b,Vec3 c) {
    Mesh& m=s.meshes[tag%2];
    const auto base=static_cast<std::uint32_t>(m.vertices.size());
    for(Vec3 p:{a,b,c}) m.vertices.push_back({p,{0,.3,1},{double(tag),.25}});
    m.indices.insert(m.indices.end(),{base,base+1,base+2});
}
Scene clustered(unsigned n,bool coincident=false) {
    Scene s=empty_mesh();
    for(unsigned i=0;i<n;++i) {
        const double x=coincident?0:(i==n-1?200:double(i%10));
        const double y=coincident?0:double(i/10);
        const double z=coincident?0:double(i%7)*.25;
        add(s,i,{x,y,z},{x+.75,y,z},{x,y+.75,z});
    }
    // Drop an all-zero-area primitive. Its UV tag must not enter either tree.
    add(s,n,{0,0,0},{0,0,0},{0,0,0});
    return s;
}
auto xyz(F3 v){ return std::array<float,3>{v.x,v.y,v.z}; }
bool eq(const Triangle& a,const Triangle& b) {
    if(a.material!=b.material) return false;
    for(int i=0;i<3;++i)
        if(xyz(a.p[i])!=xyz(b.p[i])||xyz(a.n[i])!=xyz(b.n[i])||
           a.uv[i].x!=b.uv[i].x||a.uv[i].y!=b.uv[i].y) return false;
    return true;
}
bool eq(const BvhNode& a,const BvhNode& b) {
    return xyz(a.lo)==xyz(b.lo) && xyz(a.hi)==xyz(b.hi) && a.left==b.left &&
           a.right==b.right && a.first==b.first && a.count==b.count;
}
bool same(const PackedScene& a,const PackedScene& b) {
    return a.triangles.size()==b.triangles.size() && a.nodes.size()==b.nodes.size() &&
        std::equal(a.triangles.begin(),a.triangles.end(),b.triangles.begin(),
                   [](const Triangle& t,const Triangle& u){return eq(t,u);}) &&
        std::equal(a.nodes.begin(),a.nodes.end(),b.nodes.begin(),
                   [](const BvhNode& t,const BvhNode& u){return eq(t,u);});
}
bool contains(const BvhNode& n,F3 p) {
    return p.x>=n.lo.x && p.x<=n.hi.x && p.y>=n.lo.y && p.y<=n.hi.y && p.z>=n.lo.z && p.z<=n.hi.z;
}
void inspect(const PackedScene& p) {
    if(p.triangles.empty()){check(p.nodes.empty(),"empty tree has nodes");return;}
    struct Visit {int node,depth;};
    std::vector<Visit> todo{{0,1}};
    std::vector<int> nodes(p.nodes.size()),triangles(p.triangles.size());
    while(!todo.empty()) {
        auto [id,depth]=todo.back(); todo.pop_back();
        check(id>=0 && static_cast<size_t>(id)<nodes.size() && ++nodes[id]==1,"revisited/invalid node");
        check(depth<=58,"bounded SAH+median depth");
        const auto& n=p.nodes[id];
        for(float val:xyz(n.lo)) check(std::isfinite(val),"invalid lower bound");
        for(float val:xyz(n.hi)) check(std::isfinite(val),"invalid upper bound");
        if(n.count==0){
            for(auto child:{n.left,n.right}){
                check(child>id && static_cast<size_t>(child)<nodes.size(),"invalid child");
                check(contains(n,p.nodes[child].lo)&&contains(n,p.nodes[child].hi),"child outside parent");
                todo.push_back({child,depth+1});
            }
        } else {
            check(n.count>=1 && n.count<=4 && n.first>=0 && n.left==-1 && n.right==-1 &&
                  static_cast<size_t>(n.first+n.count)<=triangles.size(),"invalid leaf");
            for(int i=n.first;i<n.first+n.count;++i){
                check(++triangles[i]==1,"overlapping leaves");
                for(auto v:p.triangles[i].p) check(contains(n,v),"triangle outside leaf");
            }
        }
    }
    check(std::all_of(nodes.begin(),nodes.end(),[](int i){return i==1;})&&
          std::all_of(triangles.begin(),triangles.end(),[](int i){return i==1;}),"orphan nodes/triangles");
}
void oracle(const PackedScene& reference,const PackedScene& candidate,Ray ray,float limit) {
    RayHit want{limit,0,0,-1},hit{},shadow{};
    for(size_t i=0;i<reference.triangles.size();++i) {
        RayHit trial{};
        if(intersect_triangle(reference.triangles[i],ray,want.t,trial)) {
            want=trial; want.triangle=static_cast<int>(i);
        }
    }
    const bool near=trace_intersect(candidate.view(),ray,limit,hit);
    const bool any=trace_intersect(candidate.view(),ray,limit,shadow,true);
    check(near==(want.triangle>=0) && near==any,"oracle hit/miss mismatch");
    if(near) check(want.t==hit.t && want.u==hit.u && want.v==hit.v &&
         eq(reference.triangles[want.triangle],candidate.triangles[hit.triangle]),"oracle selected wrong primitive or barycentric");
}
}
int main() {
    try {
        constexpr auto M=BvhBuildMode::median, S=BvhBuildMode::sah12;
        auto f=clustered(96);
        const auto baseline=pack_scene(f),m=pack_scene(f,M),s=pack_scene(f,S);
        inspect(m); inspect(s);
        check(s.triangles.size()==96 && m.triangles.size()==96,"degenerate removal");
        check(same(baseline,m),"median default mismatch");
        check(same(s,pack_scene(f,S)),"non-deterministic SAH");
        check(!same(m,s),"SAH fixture failed to select a different topology");
        check(s.nodes[s.nodes.front().right].count==1,"distant outlier was not isolated");
        auto orig=m.triangles, sorted=s.triangles;
        auto tag=[](const Triangle& a,const Triangle& b){return a.uv[0].x<b.uv[0].x;};
        std::sort(orig.begin(),orig.end(),tag); std::sort(sorted.begin(),sorted.end(),tag);
        for(unsigned i=0;i<orig.size();++i) check(orig[i].uv[0].x==float(i) && eq(orig[i],sorted[i]),"attributes/tag lost");
        for(int y=-2;y<22;++y) for(int x=-2;x<24;++x) {
            Ray ray{{.5f*x+.17f,.5f*y+.1f,4},{0,0,-1}};
            for(float limit:{2.75f,9.f}) { oracle(m,s,ray,limit); oracle(m,m,ray,limit); }
        }
        oracle(m,s,{{200.1f,9.1f,0},{0,0,1}},4.f);
        oracle(m,s,{{0,0,0},{1,0,0}},4.f);
        const auto small=clustered(31);
        check(same(pack_scene(small,S),pack_scene(small,M)),"small subtree must use exact median");
        const auto tied=clustered(96,true);
        const auto t=pack_scene(tied,S);
        check(same(t,pack_scene(tied,M)),"equal-centroid fallback did not preserve order");
        // Stable pack order is scene node, then mesh, then source indices.
        for(unsigned i=0;i<96;++i) check(t.triangles[i].uv[0].x==float((i%48)*2+i/48),"coincident tie order changed");
        Scene long_tail=empty_mesh();
        for(int i=0;i<128;++i) {
            double x=std::ldexp(1.0,i-103);
            for(int j=0;j<3;++j) add(long_tail,static_cast<unsigned>(i*3+j),{x,0,0},{x,1,0},{x,0,1});
        }
        inspect(pack_scene(long_tail,S));
        Scene zero, degenerate=empty_mesh();
        for(unsigned i=0;i<2;++i) add(degenerate,i,{0,0,0},{0,0,0},{0,0,0});
        for(const auto mode:{M,S}) {
            inspect(pack_scene(zero,mode)); inspect(pack_scene(degenerate,mode));
            auto bad=f; bad.meshes[0].indices[0]=std::numeric_limits<std::uint32_t>::max();
            rejects([&]{(void)pack_scene(bad,mode);});
            bad=f; bad.meshes[0].vertices[0].position.x=std::numeric_limits<double>::quiet_NaN();
            rejects([&]{(void)pack_scene(bad,mode);});
            bad=f; bad.nodes[0].local.m[12]=2e8; rejects([&]{(void)pack_scene(bad,mode);});
        }
        rejects([&]{(void)pack_scene(f,static_cast<BvhBuildMode>(999));});
        std::cout<<"SAH12 BVH invariants, repeatability, fallback, oracle and invalid-input checks passed\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
