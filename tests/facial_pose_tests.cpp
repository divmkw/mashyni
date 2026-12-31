#include "meshyni/facial_pose.hpp"
#include "meshyni/face_anatomy.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace meshyni; using namespace facial;
namespace {
int n=0;
void check(bool ok,const char*msg) {++n;if(!ok) throw std::runtime_error(msg);}
bool near(double a,double b,double tol=1e-9){return std::abs(a-b)<tol;}
template<typename F> void reject(F f,const char*msg){try{f();}catch(const std::invalid_argument&){check(true,msg);return;}check(false,msg);}
struct Fixture {Mesh skin;std::array<Mesh,2> eyes;Rig rig;};
Fixture build(){
  Fixture f;
  auto strip=[&](double x,double y,double z,double margin,double border) {
    unsigned j=f.skin.vertices.size();
    for(auto yy:{margin,border}) for(auto dx:{-.004,0.,.004})f.skin.vertices.push_back({{x+dx,y+yy,z},{0,0,1},{},{}});
    for(unsigned i=0;i<2;++i) {unsigned a=j+i,b=a+1,c=a+3,d=b+3;
      if(border>margin)f.skin.indices.insert(f.skin.indices.end(),{a,b,c,b,d,c});
      else f.skin.indices.insert(f.skin.indices.end(),{a,c,b,b,c,d});
    }return j;
  };
  for(unsigned s=0;s<2;++s){
    auto& eye=f.rig.eyes[s];eye.center={s?-.03:.03,.03,0};eye.radius=.01;
    unsigned u=strip(eye.center.x,.03,.012,.002,.017),d=strip(eye.center.x,.03,.012,-.002,-.017);
    for(unsigned i=0;i<3;++i)eye.lids.push_back({u+i,d+i});
    for(unsigned j=8*s;j<8*s+8;++j)eye.skin_triangles.push_back(j);
    auto& m=f.eyes[s];for(auto v:{Vec3{0,0,1},Vec3{-1,0,0},Vec3{0,1,0},Vec3{1,0,0},Vec3{0,-1,0},Vec3{0,0,-1}})m.vertices.push_back({eye.center+v*.01,v,{},{}});
    m.indices={0,2,1,0,3,2,0,4,3,0,1,4,5,1,2,5,2,3,5,3,4,5,4,1};
  }
  auto u=strip(0,-.02,.012,.001,.012),d=strip(0,-.02,.012,-.001,-.012);
  f.rig.jaw_weights.assign(f.skin.vertices.size(),0);f.rig.smile_deltas.resize(f.skin.vertices.size());
  for(unsigned i=d;i<d+6;++i)f.rig.jaw_weights[i]=1;
  for(unsigned i=0;i<3;++i)f.rig.lips.push_back({u+i,d+i});
  for(unsigned i=u;i<d+6;++i)if(i%3!=1)f.rig.smile_deltas[i]={i%3==0?-.0004:.0004,.0005,0};
  f.rig.jaw_pivot={0,-.01,-.01};return f;
}
}
int main(){try {
  auto f=build();auto pose=[&](Controls c){return evaluate(f.skin,f.eyes,f.rig,c);};
  auto neutral=pose({});check(neutral.diagnostics.passed,"neutral fixture");
  const auto p=f.rig.eyes[0].lids[1];
  const auto lip=f.rig.lips[1];const auto ln=f.skin.vertices[lip.lower].position;
  check(near(neutral.diagnostics.min_globe_clearance[0],std::hypot(.002,.012)-.01),"true sampled-triangle distance");
  auto mid=pose({.5,0,0,0,0});check(mid.diagnostics.passed,"unilateral midblink");
  check(near(mid.diagnostics.max_lid_gap[0],.0021)&&near(mid.diagnostics.max_lid_gap[1],.004),"analytic held-out half closure");
  auto blink=pose({1,1,0,0,0});check(blink.diagnostics.passed&&near(blink.diagnostics.max_lid_gap[0],.0002),"iris-safe closure");
  auto target=export_morph(f.skin,blink.skin);check(near(target.positions[p.upper].y,-.0038*Limits{}.upper_travel_share)&&target.normals.size()==f.skin.vertices.size(),"P3 morph target delta");
  check(near(f.skin.vertices[p.upper].position.y,.032),"rest not mutated");
  auto jaw=pose({0,0,1,0,0});check(jaw.diagnostics.passed,"open jaw");
  double expected=f.rig.jaw_pivot.y+std::cos(.30)*(ln.y-f.rig.jaw_pivot.y)-std::sin(.30)*(ln.z-f.rig.jaw_pivot.z);
  check(near(jaw.skin.vertices[lip.lower].position.y,expected)&&jaw.diagnostics.min_lip_gap>.006,"known hinged jaw");
  auto smile=pose({0,0,0,.5,0});check(smile.diagnostics.passed&&near(smile.skin.vertices[lip.upper-1].position.y-f.skin.vertices[lip.upper-1].position.y,.00025),"held-out half smile");
  for(double k:{-1.,.35,1.}){auto g=pose({0,0,0,0,k});auto a=g.eye_meshes[0].vertices[0].position-f.rig.eyes[0].center;
    check(g.diagnostics.passed&&near(a.y,.01*std::sin(.30*k))&&near(a.z,.01*std::cos(.30*k)),"rigid eyeball gaze");}
  auto altered=neutral.skin;altered.vertices[lip.lower].position.y+=.008;
  check(!assess(f.skin,altered,f.rig).passed&&assess(f.skin,altered,f.rig).min_lip_gap<0,"lip crossover caught");
  altered=neutral.skin;for(size_t i=0;i<12;++i)altered.vertices[i].position.z=.003;
  check(assess(f.skin,altered,f.rig).min_globe_clearance[0]<-.003&&!assess(f.skin,altered,f.rig).passed,"eye collision caught");
  altered=neutral.skin;auto a=altered.indices[0],b=altered.indices[1];altered.vertices[a]=altered.vertices[b];check(assess(f.skin,altered,f.rig).degenerate_triangles>0,"zero area caught");
  altered=neutral.skin;altered.vertices[a].position=altered.vertices[b].position*2.-altered.vertices[a].position;check(assess(f.skin,altered,f.rig).flipped_triangles>0,"orientation reversal caught");
  altered=neutral.skin;altered.vertices[a].normal={};check(assess(f.skin,altered,f.rig).bad_normals==1,"bad normal caught");
  altered=neutral.skin;altered.vertices[a].position.x=NAN;check(!assess(f.skin,altered,f.rig).finite,"nonfinite pose caught");
  altered=neutral.skin;std::swap(altered.indices[0],altered.indices[1]);check(!assess(f.skin,altered,f.rig).topology_preserved,"index order changed");reject([&]{export_morph(f.skin,altered);},"invalid morph rejected");
  reject([&]{pose({0,0,0,0,1.01});},"out-of-range control");reject([&]{pose({NAN,0,0,0,0});},"nan control");
  auto rig=f.rig;rig.lips[0].upper=rig.lips[0].lower;reject([&]{assess(f.skin,neutral.skin,rig);},"duplicate margin");
  rig=f.rig;rig.eyes[0].skin_triangles={99999};reject([&]{assess(f.skin,neutral.skin,rig);},"bad skin triangle");
  rig=f.rig;rig.jaw_weights[0]=-1;reject([&]{assess(f.skin,neutral.skin,rig);},"bad jaw weight");
  // True interior-only collision: all triangle vertices and all edges miss a sphere, but its face does not.
  auto m=f.skin;auto big=static_cast<unsigned>(m.vertices.size());
  for(Vec3 v:{Vec3{-.08,-.04,.006},Vec3{.08,-.04,.006},Vec3{0,.08,.006}})m.vertices.push_back({v+f.rig.eyes[0].center,{0,0,1},{},{}});
  m.indices.insert(m.indices.end(),{big,big+1,big+2});rig=f.rig;rig.jaw_weights.resize(m.vertices.size());rig.smile_deltas.resize(m.vertices.size());rig.eyes[0].skin_triangles.push_back(static_cast<unsigned>(m.indices.size()/3-1));
  check(near(assess(m,m,rig).min_globe_clearance[0],-.004)&&!assess(m,m,rig).passed,"interior-only intrusion caught");
  // A previously failing independent higher-resolution template. Ten triangles
  // near the inner/outer canthi reversed direction before area correction.
  // Regenerate from source, then inspect final geometry, not a saved report.
  for(unsigned resolution:{1u,2u}){
    face_anatomy::Parameters param;param.resolution=resolution;
    if(resolution==2){param.head_width=1.06;param.nose_projection=.91;param.neck_width=.92;}
    auto head=face_anatomy::build(param);auto bind=make_template_rig(head);
    auto closed=evaluate(head.skin,head.eyes,bind,{1,1,0,0,0});
    auto audit=assess(head.skin,closed.skin,bind);
    check(bind.eyes[0].anterior_rings.size()==16*resolution+1&&bind.eyes[0].posterior_rings.size()==32*resolution+2,"full authored ring contract consumed");
    auto bad=bind;bad.eyes[0].anterior_rings[1].pop_back();
    reject([&]{assess(head.skin,closed.skin,bad);},"incomplete margin support ring rejected");
    check(audit.passed&&audit.flipped_triangles==0&&audit.degenerate_triangles==0&&audit.extreme_edges==0,"canonical/held-out blink surface validity");
    check(audit.min_globe_clearance[0]>0&&audit.min_globe_clearance[1]>0&&audit.max_lid_gap[0]<.000201&&audit.max_lid_gap[1]<.000201,"canonical/held-out closed lids and true whole-skin globe clearance");
  }
  std::cout<<"facial_pose: "<<n<<" analytical and negative checks passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
