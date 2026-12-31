#include "meshyni/rt_sampling.hpp"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using meshyni::rt::camera_jitter;
using meshyni::rt::rng;
using meshyni::rt::seed_rng;

static void check(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr,"camera sampling: %s\n",msg); std::exit(1); }
}
static bool same(float a,float b) { return std::bit_cast<unsigned>(a)==std::bit_cast<unsigned>(b); }

int main() {
    unsigned changed_seed=0;
    for(unsigned n=1;n<=128;++n) {
        // Independent row-wise construction used to verify every expected cell.
        unsigned nr=1;
        if(std::has_single_bit(n)) while(4*nr*nr<=n) nr*=2;
        else while((nr+1)*(nr+1)<=n) ++nr;
        unsigned first=0;
        for(unsigned row=0;row<nr;++row) {
            const unsigned c=n/nr+(row<n%nr);
            for(unsigned col=0;col<c;++col) {
                unsigned i=first+col;
                for(unsigned seed=0;seed<19;++seed) {
                    unsigned s=seed==0 ? 0 : seed_rng(seed*0x9e3779b9u+i);
                    unsigned legacy=s, strat=s, original=s, repeat=s;
                    float u=rng(original), v=rng(original);
                    auto a=camera_jitter(i,n,legacy,0);
                    auto b=camera_jitter(i,n,strat,1);
                    auto d=camera_jitter(i,n,repeat,1);
                    check(same(a.x,u)&&same(a.y,v)&&legacy==original,"legacy bits / draw order");
                    check(strat==original&&repeat==strat&&same(b.x,d.x)&&same(b.y,d.y),"state or repeatability");
                    check(b.x>=0 && b.x<1 && b.y>=0 && b.y<1,"pixel bound");
                    check(n!=1 || (same(b.x,a.x)&&same(b.y,a.y)),"1-spp compatibility");
                    constexpr double tolerance=1.2e-7; // float rounding on shared cell boundaries
                    check(b.x>=double(col)/c-tolerance && b.x<=double(col+1)/c+tolerance &&
                          b.y>=double(first)/n-tolerance && b.y<=double(first+c)/n+tolerance,"cell coverage");
                    unsigned other=seed_rng(s^0xd1b54a35u);
                    auto z=camera_jitter(i,n,other,1);
                    if(!same(z.x,b.x)||!same(z.y,b.y)) ++changed_seed;
                }
            }
            first+=c;
        }
        check(first==n,"strata incomplete");
    }
    check(changed_seed>150000,"seeds have no effect");
    for(unsigned n : {0u,2u,129u}) {
        unsigned a=99,b=99;
        auto p=camera_jitter(n,n,a,1), q=camera_jitter(n,n,b,0);
        check(same(p.x,q.x)&&same(p.y,q.y)&&a==b,"invalid sample fallback");
    }
    // Independent CPU-only diagonal edge coverage, not a path-tracing benchmark.
    // y < x crosses the pixel such that its true coverage is exactly one half.
    constexpr unsigned trials=8192;
    for(unsigned n : {13u,31u,32u,127u}) {
        double means[2]={}, rmse[2]={};
        for(unsigned t=0;t<trials;++t) for(int mode=0;mode<2;++mode) {
            unsigned state=seed_rng(t+321u), hits=0;
            for(unsigned i=0;i<n;++i) {
                auto p=camera_jitter(i,n,state,mode);
                hits+=p.y<p.x;
            }
            double e=double(hits)/n-.5;
            means[mode]+=e; rmse[mode]+=e*e;
        }
        for(int m=0;m<2;++m) { means[m]=.5+means[m]/trials; rmse[m]=std::sqrt(rmse[m]/trials); }
        check(std::abs(means[1]-.5)<.005,"biased diagonal coverage");
        check(rmse[1]<.8*rmse[0],"no diagonal coverage variance gain");
        std::printf("spp=%u trials=%u legacy(mean %.6f, RMSE %.6f) stratified(mean %.6f, RMSE %.6f)\n",
                    n,trials,means[0],rmse[0],means[1],rmse[1]);
    }
    std::puts("PASS: camera jitter parity, state, determinism, strata, bounds, analytic edge.");
}
