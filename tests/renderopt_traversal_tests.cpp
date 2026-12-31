#include "meshyni/rt_trace_shared.hpp"
#include <bit>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace meshyni::rt;

namespace {
struct Fixture {
    std::vector<Triangle> triangles;
    std::vector<BvhNode> nodes;
    std::vector<Surface> materials;
    View view() const {
        return {triangles.data(),nodes.data(),materials.data(),nullptr,nullptr,
                int(triangles.size()),int(nodes.size()),int(materials.size()),0,0};
    }
};
int comparisons=0;
void check(bool ok,const char* m) {if(!ok) throw std::runtime_error(m);}
bool exact(float a,float b) {
    return std::bit_cast<std::uint32_t>(a)==std::bit_cast<std::uint32_t>(b);
}
bool same(const RayHit& a,const RayHit& b) {
    return a.triangle==b.triangle && exact(a.t,b.t) && exact(a.u,b.u) && exact(a.v,b.v);
}
Triangle tri(float z,float x=0,float y=0) {
    Triangle t{};t.p[0]={x-1,y-1,z};t.p[1]={x+1,y-1,z};t.p[2]={x,y+1,z};
    return t;
}
BvhNode box(float lo,float hi,int left,int right,int first=0,int count=0) {
    return {{-4,-4,lo},{4,4,hi},left,right,first,count};
}
const Ray forward{{0,0,0},{0,0,1}};
// Deliberately exercise both the original API and the routed 0/1 switches.
// Compare the entire output, including partially selected hits on guard failure.
int compare(View v,Ray r,float far,bool any) {
    RayHit h0,h1,h2;
    bool base=trace_intersect(v,r,far,h0,any);
    bool old=trace_intersect(v,r,far,h1,any,0);
    bool cached=trace_intersect(v,r,far,h2,any,1);
    check(base==old && base==cached && same(h0,h1) && same(h0,h2),"fixed-tree traversal mismatch");
    ++comparisons;
    return base?h0.triangle:-1;
}
void both(View v,Ray r,float hi,int nearest,int any) {
    check(compare(v,r,hi,false)==nearest,"unexpected nearest result");
    check(compare(v,r,hi,true)==any,"unexpected any-hit result");
}
void edge_cases() {
    Fixture f{{tri(3),tri(1)}, {box(-1,4,1,2),box(.25f,3,-1,-1,0,1),box(1,1,-1,-1,1,1)},{}};
    both(f.view(),forward,10,1,0); // first box starts earlier, triangle is farther
    both(f.view(),forward,3,1,1);  // strict upper bound; exact far-triangle excluded
    both(f.view(),forward,1,-1,-1);
    both(f.view(),forward,std::nextafter(1.f,2.f),1,1);
    both(f.view(),{{0,0,4},{-0.f,0,-1}},10,0,0);
    both(f.view(),{{4,4,0},{1e-24f,-0.f,1}},10,-1,-1); // on slab, outside triangles
    both(f.view(),{{5,0,0},{0,0,1}},10,-1,-1);
    both(f.view(),{{0,0,1},{1,0,0}},10,-1,-1); // coplanar, parallel to both triangles
    both(f.view(),{{0,0,0},{0,0,0}},10,-1,-1);
    // Equal box nears and coincident primitives, left points to the HIGHER packed index.
    f.triangles[0]=tri(1); f.nodes[1]=box(1,1,-1,-1,1,1); f.nodes[2]=box(1,1,-1,-1,0,1);
    both(f.view(),forward,10,1,1);
    both(f.view(),{{-1,-1,0},{0,0,1}},10,1,1); // common vertex
    both(f.view(),{{0,-1,0},{0,-0.f,1}},10,1,1); // common edge
    f.triangles[1].p[0]=f.triangles[1].p[1]; // degenerate first triangle
    both(f.view(),forward,10,0,0);
    // Within-leaf ties are in packed order; no minimum-ID postprocessing required.
    f.triangles[1]=f.triangles[0]; f.nodes={box(1,1,-1,-1,0,2)};
    both(f.view(),forward,10,0,0);
}
Fixture deep_tree(int depth) {
    Fixture f{{tri(1)},{},{}};
    f.nodes.resize(2*depth+1,box(1,1,-1,-1,0,1));
    for(int i=0;i<depth;++i) f.nodes[i]=box(1,1,i+1,depth+1+i);
    return f;
}
void guards() {
    both(View{},forward,10,-1,-1);
    Fixture f{{tri(1)},{box(0,2,-1,-1,0,1)},{}};
    View missing=f.view();missing.nodes=nullptr;both(missing,forward,10,-1,-1);
    missing=f.view();missing.triangles=nullptr;both(missing,forward,10,-1,-1);
    f.nodes={box(0,2,99,1),box(1,1,-1,-1,0,1)};both(f.view(),forward,10,0,0);
    f.nodes[0]=box(0,2,-12,999);both(f.view(),forward,10,-1,-1);
    f.nodes={box(0,2,0,-1)};both(f.view(),forward,10,-1,-1); // cycle
    f.nodes={box(0,2,-1,-1,-1,1)};both(f.view(),forward,10,-1,-1);
    f.nodes={box(0,2,-1,-1,1,1)};both(f.view(),forward,10,-1,-1);
    f.nodes={box(0,2,-1,-1,0,std::numeric_limits<int>::max())};both(f.view(),forward,10,-1,-1);
    // Malformed DAG visits a duplicated child, and the last deferred box is pruned.
    // It MUST still count against the visit guard; any-hit legitimately exits first.
    f.nodes={box(0,4,1,2),box(.5f,1,3,3),box(3,4,-1,-1,0,1),box(1,1,-1,-1,0,1)};
    both(f.view(),forward,10,-1,0);
    auto valid=deep_tree(63);both(valid.view(),forward,10,0,0);
    auto invalid=deep_tree(64);both(invalid.view(),forward,10,-1,-1);
}
Fixture layered() {
    Fixture f; constexpr int n=8;
    f.nodes.resize(2*n-1);
    for(int i=0;i<n;++i) {
        float z=1.f+i, x=float((3*i)%5-2)*.5f, y=float((7*i)%5-2)*.5f;
        f.triangles.push_back(tri(z,x,y));
        f.nodes[n-1+i]={{x-1,y-1,z},{x+1,y+1,z},-1,-1,i,1};
    }
    for(int i=n-2;i>=0;--i) {
        const auto& a=f.nodes[2*i+1];const auto& b=f.nodes[2*i+2];
        f.nodes[i]={{trace_min(a.lo.x,b.lo.x),trace_min(a.lo.y,b.lo.y),trace_min(a.lo.z,b.lo.z)},
                    {trace_max(a.hi.x,b.hi.x),trace_max(a.hi.y,b.hi.y),trace_max(a.hi.z,b.hi.z)},
                    2*i+1,2*i+2,0,0};
    }
    return f;
}
void corpus() {
    auto f=layered();const auto v=f.view();std::uint32_t state=1234567;
    auto random=[&](){state=1664525u*state+1013904223u;return float(state>>8)*(1.f/16777216.f);};
    int hits=0,misses=0;
    for(int i=0;i<3072;++i) {
        Ray r{{4*random()-2,4*random()-2,10*random()-1},
              {.2f*random()-.1f,.2f*random()-.1f,(i%2==0?1.f:-1.f)}};
        if(i%7==0)r.direction.x=(i%14==0?-0.f:1e-22f);
        float tmax=(i%3==0?10.f:6.f*random()); RayHit oracle{tmax,0,0,-1};
        for(int j=0;j<v.triangle_count;++j) {
            RayHit h;
            if(intersect_triangle(v.triangles[j],r,oracle.t,h)) {h.triangle=j;oracle=h;}
        }
        check(compare(v,r,tmax,false)==oracle.triangle,"ray corpus nearest differs from brute force");
        check((compare(v,r,tmax,true)>=0)==(oracle.triangle>=0),"corpus any-hit differs from brute force");
        RayHit actual;trace_intersect(v,r,tmax,actual,false,1);
        check(same(oracle,actual),"nearest barycentrics/depth differ from brute force");
        if(oracle.triangle>=0)++hits;else ++misses;
    }
    check(hits>100&&misses>100,"insufficient mixed population in deterministic corpus");
}
void visibility() {
    Fixture f{{tri(1),tri(2),tri(3),tri(4)},{box(1,4,-1,-1,0,4)},{}};
    Surface glass{};glass.optical_model=2;glass.ior=1.4f;
    f.materials={glass,Surface{}};
    for(int i:{0,2}) {const F3 a=f.triangles[i].p[1];f.triangles[i].p[1]=f.triangles[i].p[2];f.triangles[i].p[2]=a;}
    auto test=[&](F3 start,float lower,float upper) {
        const float a=trace_light_visibility(f.view(),start,{0,0,1});
        const float b=trace_light_visibility(f.view(),start,{0,0,1},1);
        check(exact(a,b) && b>=lower && b<=upper,"transparent/opaque shadow visibility mismatch");
    };
    test({0,0,0},.01f,.999f);test({8,0,0},1.f,1.f);
    f.triangles[2].material=1;test({0,0,0},0.f,0.f);
    f.triangles[0].material=1;test({0,0,0},0.f,0.f);
}
}
int main() {
    try {
        edge_cases();guards();corpus();visibility();
        std::cout<<"cached traversal: "<<comparisons<<" fixed-tree ray comparisons plus shadow checks passed\n";
    } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
    return 0;
}
