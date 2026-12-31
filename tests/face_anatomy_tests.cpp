#include "meshyni/face_anatomy.hpp"
#include "meshyni/geometry.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
namespace {
using namespace meshyni;using namespace meshyni::face_anatomy;
void check(bool x,const char*s){if(!x)throw std::runtime_error(s);}
double length(Vec3 a){return std::sqrt(dot(a,a));}
Vec3 average(const Head&h,const std::string&name){
 Vec3 r{};const auto& a=h.loops.at(name);for(auto i:a)r=r+h.skin.vertices.at(i).position;return r*(1./a.size());}
// Closest point on triangle includes edges/face (not just vertex clearance).
double triangle_distance(Vec3 p,Vec3 a,Vec3 b,Vec3 c){
 auto edge=[](Vec3 v,Vec3 w,Vec3 q){auto s=w-v;return length(q-(v+s*std::clamp(dot(q-v,s)/dot(s,s),0.,1.)));};
 auto ab=b-a,ac=c-a,n=cross(ab,ac);double nn=dot(n,n);auto v=(p-a)-n*(dot(p-a,n)/nn);
 if(dot(cross(ab,v),n)>=0&&dot(cross(v,ac),n)>=0&&dot(cross(c-b,v-ab),n)>=0)return std::abs(dot(p-a,n))/std::sqrt(nn);
 return std::min({edge(a,b,p),edge(b,c,p),edge(c,a,p)});
}
double clearance(const Mesh&m,Vec3 center,double radius){
 double v=std::numeric_limits<double>::infinity();
 for(size_t k=0;k<m.indices.size();k+=3){auto p=[&](size_t i){return m.vertices[m.indices[k+i]].position;};v=std::min(v,triangle_distance(center,p(0),p(1),p(2))-radius);}return v;
}
void topo(const Mesh&m){
 auto t=geometry::analyze(m);std::cout<<m.name<<": v="<<m.vertices.size()<<" f="<<m.indices.size()/3<<" boundaries="<<t.boundary_edges
 <<" degenerate="<<t.degenerate_faces<<" winding="<<t.winding_conflicts<<" components="<<t.components<<" signed_volume="<<t.signed_volume<<"\n";
 check(t.closed_oriented()&&t.components==1&&t.signed_volume>0,"not one outward closed manifold");
 for(auto&v:m.vertices)check(std::abs(length(v.normal)-1)<1e-6,"bad normal");
}
// Measure actual angle between incident triangles across the original patch
// ownership boundary, rather than comparing vertex normals (which are averaged).
void support_smoothness(const Head&h){
 auto&m=h.skin;auto topology=geometry::analyze(m);
 std::map<std::pair<uint32_t,uint32_t>,double> angle;
 auto n=[&](size_t j){j-=j%3;auto a=m.vertices[m.indices[j]].position,b=m.vertices[m.indices[j+1]].position,c=m.vertices[m.indices[j+2]].position;auto v=cross(b-a,c-a);return v*(1./length(v));};
 for(size_t k=0;k<m.indices.size();++k){
   auto twin=topology.twins[k];if(twin==geometry::no_halfedge)continue;
   auto next=k%3==2?k-2:k+1;
   angle[{m.indices[k],m.indices[next]}]=std::acos(std::clamp(dot(n(k),n(twin)),-1.,1.))*180/std::numbers::pi;
 }
 for(auto tag:{"eye.left","eye.right","ear.left","ear.right"}){
  std::string t=tag;auto& ids=h.loops.at(t+".support");std::vector<double> vals;
  for(size_t k=0;k<ids.size();++k)vals.push_back(angle.at({ids[k],ids[(k+1)%ids.size()]}));
  std::sort(vals.begin(),vals.end());
  auto p95=vals[vals.size()*95/100];
  std::cout<<t<<" support p95 dihedral degrees: "<<p95<<" max: "<<vals.back()<<"\n";
  check(p95<(t.rfind("eye",0)==0?13.:5.),"excessive sharp support boundary");
 }
 for(std::string t:{"eye.left","eye.right"}){
   auto&ids=h.loops.at(t+".margin");Vec3 l{1,0,0},r{-1,0,0};double lo=1,hi=-1;
   for(auto id:ids){auto p=m.vertices.at(id).position;if(p.x<l.x)l=p;if(p.x>r.x)r=p;lo=std::min(lo,p.y);hi=std::max(hi,p.y);}
   std::cout<<t<<" aperture width mm: "<<1000*(r.x-l.x)<<" height mm: "<<1000*(hi-lo)<<" canthal rise mm: "<<1000*std::abs(r.y-l.y)<<"\n";
   check(r.x-l.x>.024&&r.x-l.x<.026&&hi-lo>.008&&hi-lo<.011,"unreasonable almond aperture");
   check(std::abs(r.y-l.y)>.0018&&std::abs(r.y-l.y)<.0028,"incorrect canthal tilt");
   check(h.loops.at(t+".anterior.0")==h.loops.at(t+".support")&&h.loops.at(t+".anterior.16")==ids
      &&h.loops.at(t+".posterior.0")==ids&&h.loops.at(t+".posterior.1")==h.loops.at(t+".waterline"),"orbital correspondence alias mismatch");
   for(auto phase:{"anterior","posterior"}){auto stop=std::string(phase)=="anterior"?16:33;
     for(int k=0;k<=stop;++k)check(h.loops.at(t+"."+phase+"."+std::to_string(k)).size()==ids.size(),"orbital ring bijection missing");}
 }
}
void check_bridge(){
 using Ring=std::vector<std::uint32_t>;Mesh mesh;auto point=[&](Vec3 p){mesh.vertices.push_back({p,{},{},{}});return std::uint32_t(mesh.vertices.size()-1);};
 auto ring=[&](size_t n,double r,double y){Ring a;for(size_t i=0;i<n;++i){double t=2*std::acos(-1.)*i/n;a.push_back(point({r*std::sin(t),y,r*std::cos(t)}));}return a;};
 auto tri=[&](uint32_t a,uint32_t b,uint32_t c){mesh.indices.insert(mesh.indices.end(),{a,b,c});};
 auto tube=[&](const Ring&a,const Ring&b){for(size_t i=0;i<a.size();++i){size_t j=(i+1)%a.size();tri(a[i],a[j],b[j]);tri(a[i],b[j],b[i]);}};
 auto cap=[&](Ring a,double y,bool flip){auto c=point({0,y,0});if(flip)std::reverse(a.begin(),a.end());for(size_t i=0;i<a.size();++i)tri(a[i],a[(i+1)%a.size()],c);};
 auto bottom=ring(12,.040,-.030),lower=ring(12,.040,-.012),upper=ring(19,.047,.012),top=ring(19,.047,.029);
 tube(bottom,lower);tube(upper,top);cap(bottom,-.030,true);cap(top,.029,false);auto oldv=mesh.vertices.size();
 check(geometry::analyze(mesh).boundary_edges==31,"wrong fixture precondition");
 auto b=bridge_boundary_loops(mesh,lower,upper,6);
 check(mesh.vertices.size()==oldv&&b.mesh.vertices.size()==oldv+6*19&&b.interior_loops.size()==6,"bridge mutated source or wrong vertex budget");
 for(size_t i=0;i<oldv;++i)check(length(mesh.vertices[i].position-b.mesh.vertices[i].position)==0,"old point moved");
 auto t=geometry::analyze(b.mesh);check(t.closed_oriented()&&t.components==1&&t.signed_volume>0,"bridge did not close 12 to 19");
 check(geometry::check_intersections(b.mesh,1e-9,1000000).intersections==0,"bridge self-intersection");
 auto q=b.mesh.vertices[b.interior_loops.front().front()].position,base=mesh.vertices[lower.front()].position;
 double slope=(q.z-base.z)/(q.y-base.y);std::cout<<"12-to-19 bridge: 31 boundaries to "<<t.boundary_edges<<", seam radial slope="<<slope<<" (linear "<<(.007/.024)<<")\n";
 check(std::abs(slope)<.17,"bridge failed to preserve cylindrical tangent at a seam");
 auto rev=upper;std::reverse(rev.begin()+1,rev.end());
 for(auto bad:{rev,lower,top}){bool rejected=false;try{(void)bridge_boundary_loops(mesh,lower,bad,3);}catch(const std::invalid_argument&){rejected=true;}check(rejected,"invalid bridge boundary accepted");}
 auto both=lower;std::reverse(both.begin()+1,both.end());auto reversed=bridge_boundary_loops(mesh,both,rev,2);
 check(geometry::analyze(reversed.mesh).closed_oriented(),"consistent reverse traversal rejected");
}
void obj(const Head&h,const std::string&filename){
 std::ofstream out(filename);check(bool(out),"could not open OBJ");out<<std::setprecision(10);size_t off=1;
 for(auto*m:{&h.skin,&h.eyes[0],&h.eyes[1]}){out<<"o "<<m->name<<"\n";for(auto&v:m->vertices)out<<"v "<<v.position.x<<" "<<v.position.y<<" "<<v.position.z<<"\n";
 for(auto&v:m->vertices)out<<"vn "<<v.normal.x<<" "<<v.normal.y<<" "<<v.normal.z<<"\n";
 for(size_t k=0;k<m->indices.size();k+=3){out<<"f";for(int i=0;i<3;++i){auto ix=off+m->indices[k+i];out<<" "<<ix<<"//"<<ix;}out<<"\n";}off+=m->vertices.size();}check(bool(out),"OBJ write failed");
}
}
int main(int argc,char**argv){try{
 using namespace meshyni;using namespace meshyni::face_anatomy;std::cout<<std::unitbuf;
 check_bridge(); auto h=build();topo(h.skin);support_smoothness(h);topo(h.eyes[0]);topo(h.eyes[1]);
 for(std::size_t i=0;i<2;++i){double d=clearance(h.skin,h.eye_centers[i],h.eye_radius);std::cout<<"min triangle to analytic globe clearance mm: "<<1000*d<<"\n";check(d>.00010,"eyeball penetrates skin/eyelid");}
 for(auto tag:{"eye.left","eye.right","mouth"}){auto &u=h.loops.at(std::string(tag)+".upper"),&l=h.loops.at(std::string(tag)+".lower");
 check(u.size()==l.size()&&!u.empty(),"arc cardinalities");for(size_t i=0;i<u.size();++i){auto a=h.skin.vertices[u[i]].position,b=h.skin.vertices[l[i]].position;
 check(a.y>b.y,"paired open margin order");check(std::abs(a.x-b.x)<.0005,"mismatched horizontal sampling");}}
 for(auto side:{"left","right"}){std::string nost=std::string("nose.")+side;double depth=average(h,nost+".rim").z-average(h,nost+".floor").z;
 auto ear=std::string("ear.")+side;double relief=std::abs(average(h,ear+".helix").x)-std::abs(average(h,ear+".concha").x);
 std::cout<<side<<" mean nostril recess mm: "<<1000*depth<<" ear helix minus concha mm: "<<1000*relief<<"\n";check(depth>.0035,"nostril insufficiently recessed");check(relief>.003,"ear relief missing");}
 check(average(h,"mouth.margin").z-average(h,"mouth.floor").z>.007,"mouth has no cavity");
 auto ix=geometry::check_intersections(h.skin,1.e-9,90000000);std::cout<<"skin pair comparisons="<<ix.comparisons<<", self-intersections="<<ix.intersections<<"\n";check(ix.intersections==0,"skin self-intersection");
 for(auto &e:h.eyes)check(geometry::check_intersections(e,1.e-9,6000000).intersections==0,"eyeball self-intersection");
 Parameters narrow;narrow.head_width=.90;narrow.ear_relief=.7;narrow.neck_width=1.15;narrow.nose_projection=.8;auto k=build(narrow);check(k.skin.indices==h.skin.indices&&k.loops==h.loops,"unstable semantic indexing");
 check(std::abs(average(k,"nose.left.rim").z-average(h,"nose.left.rim").z)>.002,"nose edit ineffective");topo(k.skin);
 for(auto&c:k.eye_centers)check(clearance(k.skin,c,k.eye_radius)>.00010,"edited globe intersects");
 Parameters hi;hi.resolution=2;auto refined=build(hi);topo(refined.skin);check(refined.skin.indices.size()>3*h.skin.indices.size(),"resolution refinement");
 for(double bad:{std::numeric_limits<double>::quiet_NaN(),.2,1.5}){bool reject=false;try{Parameters p;p.ear_relief=bad;(void)build(p);}catch(const std::invalid_argument&){reject=true;}check(reject,"invalid parameter accepted");}
 if(argc==3&&std::string(argv[1])=="--obj")obj(h,argv[2]);else check(argc==1,"usage: [--obj path]");
 std::cout<<"face anatomy PASS\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
