#include "meshyni/face_anatomy.hpp"
#include "meshyni/geometry.hpp"
#include <algorithm>
#include <set>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace meshyni::face_anatomy {
namespace {
using Id=std::uint32_t;
using Ring=std::vector<Id>;
using std::sin; using std::cos;
constexpr double pi=std::numbers::pi, eyeR=.013, orbitR=.01435;
double sq(double x){return x*x;}
double len(Vec3 p){return std::sqrt(dot(p,p));}
Vec3 unit(Vec3 p){double l=len(p); return l>1e-16?p*(1/l):Vec3{};}
double smooth(double a,double b,double x){x=std::clamp((x-a)/(b-a),0.,1.);return x*x*(3-2*x);}
double gauss(double x,double y,double xs,double ys){return std::exp(-sq(x/xs)-sq(y/ys));}
Vec3 lerp(Vec3 a,Vec3 b,double t){return a*(1-t)+b*t;}
Id vertex(Mesh&m,Vec3 p){m.vertices.push_back({p,{},{},{}});return Id(m.vertices.size()-1);}
void tri(Mesh&m,Id a,Id b,Id c){m.indices.insert(m.indices.end(),{a,b,c});}
void join(Mesh&m,const Ring&a,const Ring&b){
    for(std::size_t i=0;i<a.size();++i){auto j=(i+1)%a.size();tri(m,a[i],a[j],b[j]);tri(m,a[i],b[j],b[i]);}
}
void close(Mesh&m,const Ring&a,Vec3 center){Id c=vertex(m,center);for(std::size_t i=0;i<a.size();++i)tri(m,a[i],a[(i+1)%a.size()],c);}
void normals(Mesh&m){for(std::size_t k=0;k<m.indices.size();k+=3){
    auto &a=m.vertices[m.indices[k]],&b=m.vertices[m.indices[k+1]],&c=m.vertices[m.indices[k+2]];
    Vec3 n=cross(b.position-a.position,c.position-a.position);a.normal=a.normal+n;b.normal=b.normal+n;c.normal=c.normal+n;
}for(auto&v:m.vertices)v.normal=unit(v.normal);}
// Cross-sections (y, horizontal radius, posterior extent, anterior extent);
// monotone cubic slope in physical coordinates avoids the jaw/neck derivative seam.
constexpr double sections[][4]={
 {-.160,.058,.067,.038},{-.130,.053,.062,.036},{-.100,.049,.057,.037},{-.083,.047,.058,.044},
 {-.073,.048,.059,.056},{-.065,.052,.060,.069},{-.055,.058,.062,.075},{-.042,.065,.065,.077},
 {-.015,.072,.076,.076},{.012,.076,.086,.076},{.039,.077,.091,.079},{.064,.076,.089,.078},
 {.084,.069,.082,.071},{.100,.056,.066,.058},{.111,.041,.049,.043},{.118,.022,.026,.023},{.120,.012,.015,.013}};
double profile(double y,int a) {
 constexpr int n=sizeof(sections)/sizeof(sections[0]);int i=0;while(i+2<n&&sections[i+1][0]<y)++i;
 auto slope=[&](int j){return (sections[j+1][a]-sections[j][a])/(sections[j+1][0]-sections[j][0]);};
 auto tangent=[&](int j){if(!j)return slope(0);if(j==n-1)return slope(n-2);double l=slope(j-1),r=slope(j);return l*r<=0?0.:2*l*r/(l+r);};
 double h=sections[i+1][0]-sections[i][0],t=std::clamp((y-sections[i][0])/h,0.,1.);
 return (1+2*t)*sq(1-t)*sections[i][a]+t*sq(1-t)*h*tangent(i)+sq(t)*(3-2*t)*sections[i+1][a]+sq(t)*(t-1)*h*tangent(i+1);
}
enum Feature { Eye, Nose, Mouth, Ear };
struct Patch{Feature f;int ic,jc,hi,hj,side;};
struct Builder {
 Parameters p; Head h;int n,m,rr;std::vector<Id> grid;std::vector<Patch> patches;
 explicit Builder(Parameters pp):p(pp),n(96*int(p.resolution)),m(112*int(p.resolution)),rr(int(p.resolution)),grid(std::size_t(n)*(m+1),~Id{}){
 for(int side:{1,-1}){
    patches.push_back({Eye,48+side*7,71,5,7,side}); // center y=.0175
    patches.push_back({Nose,48+side*2,57,1,2,side}); // center y=-.0175
    patches.push_back({Ear,48+side*24,65,7,15,side});
 }
 patches.push_back({Mouth,48,47,6,4,0});
 for(auto &x:patches){x.ic*=rr;x.jc*=rr;x.hi*=rr;x.hj*=rr;}
 }
 Vec3 surface(double theta,double y) const{
    double neck=(1-smooth(-.100,-.060,y));double rx=profile(y,1)*p.head_width*(1+(p.neck_width-1)*neck);
    double ct=cos(theta),x=rx*sin(theta),ax=std::abs(x);double front=profile(y,3),back=profile(y,2);
    double z=(front-back)/2+(front+back)/2*ct;
    // Midline/chin and lateral neck soften differently, not a rotationally symmetric head.
    double side=sq(sin(theta));z-=.010*side*gauss(y+.061,0,.020,1);
    double a=std::max(0.,ct);if(a>0){
      double cheeks=.008*gauss(ax-.047,y+.004,.019,.016);
      double brows=.0045*gauss(ax-.032,y-.037,.024,.010);
      double eye=-.005*gauss(ax-.034,y-.018,.021,.010);
      double nose=.014*gauss(x,y-.008,.010,.032)+.026*gauss(x,y+.010,.013,.012)
        +.011*gauss(ax-.011,y+.014,.006,.008);
      double lips=.0055*gauss(x,y+.039,.024,.010)+.0023*gauss(ax-.0045,y+.031,.0026,.008)
        -.0019*gauss(x,y+.031,.0025,.006);
      double chin=.005*gauss(x,y+.060,.025,.010);
      z+=a*a*(cheeks+brows+eye+p.nose_projection*nose+lips+chin);
    }
    return{x,y,z};
 }
 double theta(double i)const{return (i/n-.5)*2*pi;}
 double height(double j)const{return -.16+.28*j/m;}
 Id id(int i,int j){i=(i+n)%n;auto &a=grid[std::size_t(j)*n+i];if(a==~Id{})a=vertex(h.skin,surface(theta(i),height(j)));return a;}
 std::vector<std::pair<int,int>> rect(Patch q)const{
    int l=q.ic-q.hi,r=q.ic+q.hi,b=q.jc-q.hj,t=q.jc+q.hj;
    std::vector<std::pair<int,int>> a;
    for(int i=l;i<r;++i)a.emplace_back(i,b);
    for(int j=b;j<t;++j)a.emplace_back(r,j);
    for(int i=r;i>l;--i)a.emplace_back(i,t);
    for(int j=t;j>b;--j)a.emplace_back(l,j);
    return a;
 }
 // Paired arcs share x-coordinates but exclude the two shared corner points.
 void split(const std::string&tag,const Ring&r,const std::vector<double>&ang){
    std::vector<std::pair<double,Id>> u,l;
    for(std::size_t k=0;k<r.size();++k){double sy=sin(ang[k]);if(std::abs(sy)<1e-8)continue;
      (sy>0?u:l).emplace_back(cos(ang[k]),r[k]);}
    std::sort(u.begin(),u.end());std::sort(l.begin(),l.end());
    for(auto [x,i]:u)h.loops[tag+".upper"].push_back(i);
    for(auto [x,i]:l)h.loops[tag+".lower"].push_back(i);
 }
 void patch(Patch q){
    std::string side=q.side==1?"left":"right";
    std::string tag=q.f==Eye?"eye."+side:q.f==Ear?"ear."+side:q.f==Nose?"nose."+side:"mouth";
    Ring outer;std::vector<double> ang;std::vector<Vec3> bound;
    for(auto [i,j]:rect(q)){Id a=id(i,j);outer.push_back(a);bound.push_back(h.skin.vertices[a].position);
      ang.push_back(std::atan2(double(j-q.jc)/q.hj,double(i-q.ic)/q.hi));}
    h.loops[tag+".support"]=outer;
    auto ring=[&](auto fn,const std::string&name){Ring b;for(std::size_t k=0;k<outer.size();++k)b.push_back(vertex(h.skin,fn(k,cos(ang[k]),sin(ang[k]))));
      join(h.skin,outer,b);outer=b;if(!name.empty())h.loops[tag+"."+name]=b;};
    const auto center=surface(theta(q.ic),height(q.jc));
    if(q.f==Eye){
      // A tilted almond, with fuller superior lid and slightly flattened lower
      // lid. Angular correspondence is shared by both halves for paired morphs.
      Vec3 c{center.x,center.y,center.z-.007};h.eye_centers[q.side>0?0:1]=c;
      constexpr double marginR=.01495;
      auto dir=[&](double x,double y){
        double dx=.0125*x;
        double tilt=q.side*.00115*x;
        double dy=(y>0?.0053:.0040)*y*(1-.28*x*x)*(1-.12*q.side*x)+tilt;
        return unit({dx,dy,std::sqrt(sq(marginR)-dx*dx-dy*dy)});
      };
      auto surface_at=[&](double x,double y){
        double rx=profile(y,1)*p.head_width;
        return surface(std::asin(std::clamp(x/rx,-.999,.999)),y);
      };
      // Outer ring equals untouched parametric skin. Interpolating in the
      // tangent-chart (not chord Z) prevents a rectangular bevel on the face.
      // The curved orbital shelf and thin tarsal crease are faded before the
      // outer rectangular ownership boundary. Final vertices land directly on
      // the spherical lid; the rear socket continues at its own inner radius.
      h.loops[tag+".anterior.0"]=outer;
      for(int step=1;step<=16*rr;++step){double t=double(step)/(16*rr);
        ring([&](std::size_t k,double x,double y){
          auto rim=c+dir(x,y)*marginR;
          auto a=lerp(bound[k],rim,t);
          double native_z=surface_at(a.x,a.y).z;
          double radial2=sq(a.x-c.x)+sq(a.y-c.y);
          double rim_z=rim.z;
          double d=std::hypot(a.x-rim.x,a.y-rim.y);
          double fade=smooth(0.,.20,t);
          // Physical distance from the margin, independent of the rectangular
          // sampling domain. Compact, smooth relief at the upper lid fold.
          double rim_delta=rim_z-surface_at(rim.x,rim.y).z;
          double upper=smooth(.12,.75,y),lower=smooth(.12,.75,-y);
          double z=native_z+fade*(rim_delta*std::exp(-sq(d/.0045))
            +.00075*std::exp(-sq((d-.0010)/.0008))*smooth(0.,.001,d)
            -.0010*upper*std::exp(-sq((d-.0034)/.0010))
            +.0010*upper*std::exp(-sq((d-.0072)/.0022))
            +.0012*lower*std::exp(-sq((d-.0058)/.0024)));
          // The *complete* front shell remains outside the rear socket radius;
          // clearance is not merely a vertex-to-globe check.
          if(radial2<sq(marginR)){
            double min_z=c.z+std::sqrt(sq(marginR)-radial2);
            double g=min_z-z, softness=.00035*sin(pi*t);
            z+=.5*(g+std::sqrt(sq(g)+sq(softness)));
          }
          a.z=t==1?rim_z:z;return a;
        },step==11*rr?"crease":step==16*rr?"margin":step==6*rr?"orbital":"");
        h.loops[tag+".anterior."+std::to_string(step)]=outer;
      }
      split(tag,outer,ang);
      h.loops[tag+".posterior.0"]=outer;
      ring([&](std::size_t,double x,double y){return c+dir(x,y)*orbitR;},"waterline");
      h.loops[tag+".posterior.1"]=outer;
      for(int step=1;step<=32*rr;++step){double t=double(step)/(32*rr+1);
        ring([&](std::size_t,double x,double y){auto d=dir(x,y);double a=std::acos(d.z),b=a+(pi-a)*t;
          double a2=std::atan2(d.y,d.x);return c+Vec3{sin(b)*cos(a2),sin(b)*sin(a2),cos(b)}*orbitR;},
          step==6*rr?"socket":step==16*rr?"equator":"");
        h.loops[tag+".posterior."+std::to_string(step+1)]=outer;
      }
      close(h.skin,outer,c+Vec3{0,0,-orbitR});return;
    }
    if(q.f==Nose||q.f==Mouth){
      bool lip=q.f==Mouth;double tw=(lip?4.8:.82)*rr*(2*pi/n),yh=lip?.0024:.0025;
      auto shape=[&](double x,double y,double scale){double xx=theta(q.ic)+tw*x*scale;
        double yy=height(q.jc)+yh*y*scale+(lip?(.0010*x*x+.0007*sin(x*pi)*sin(x*pi)):(q.side*.0007*x));
        return surface(xx,yy);};
      for(int step=1;step<=6;++step){double t=step/6.;
        ring([&](std::size_t k,double x,double y){Vec3 a=lerp(bound[k],shape(x,y,1.),t);
          a.z+=(lip?.0027*(.60+.40*std::abs(y)):.0011)*sin(t*pi);return a;},
          step==4?(lip?"vermilion":"ala"):step==6?(lip?"margin":"rim"):"");
      }
      if(lip)split(tag,outer,ang);
      Vec3 recess=lip?Vec3{0,.0006,-.012}:Vec3{0,.0028,-.006};
      for(int step=1;step<=5;++step){double t=step/5.;
        ring([&](std::size_t,double x,double y){return shape(x,y,1-.75*t)+recess*t;},step==5?"floor":"");
      }
      close(h.skin,outer,shape(0,0,0)+recess*1.05);return;
    }
    // Pinna patch uses the sagittal Y-Z chart rather than radially inflating
    // its rectangular grid ownership boundary. All relief vanishes at that
    // boundary. Unequal superior and inferior widths form a curved, tapered
    // ear with an upright upper helix and hanging rounded lobule.
    auto ear_surface=[&](double y,double z){
      // Invert the actual host surface chart (including cheek/jaw relief).
      // Matching its sagittal coordinate eliminates the former square seam.
      double lo=0,hi=pi;
      for(int i=0;i<40;++i){double m=(lo+hi)/2;if(surface(q.side*m,y).z>z)lo=m;else hi=m;}
      return surface(q.side*(lo+hi)/2,y);
    };
    auto pinna_width=[](double v){return .022*(.85+.15*smooth(-.68,.42,v)-.30*(1-smooth(-.95,-.32,v)));};
    auto pinna_center=[](double v){return -.0048-.0048*v+.0075*(1-smooth(-.95,-.35,v));};
    auto pinna=[&](double yy,double zz){
      auto a=ear_surface(yy,zz);
      // The displacement is a compact physical-coordinate field, independent of
      // ring index or rectangular patch boundary. The support dies off before
      // reaching that boundary and therefore does not produce a square root.
      double v=(yy-height(q.jc))/.034;
      double u=(pinna_center(v)-zz)/pinna_width(v);
      double rho=std::hypot(u,v);
      double attach=1-smooth(.80,1.03,rho);
      double foundation=.0105*(.96-.28*sq(std::clamp(v,-1.,1.)))*
        (.74+.26*smooth(-.48,.45,u));
      double outer_helix=.0097*std::exp(-sq((rho-.77)/.135))*
        (.68+.32*smooth(-.54,.20,u+.35*v))*(1-.22*smooth(.52,.83,std::abs(v)));
      double anti_u=.17+.17*sin((v+.17)*2.5);
      double antihelix=.0080*gauss(u-anti_u,0.,.115,1.)*
        smooth(-.50,-.23,v)*(1-smooth(.47,.64,v));
      double crus=.0053*gauss(v-.33-.48*u,0.,.085,1.)*
        smooth(-.31,-.18,u)*(1-smooth(.12,.32,u));
      double tragus=.0063*gauss(u+.44,v+.07,.135,.16);
      double antitragus=.0051*gauss(u+.065,v+.37,.16,.12);
      double lobule=.0080*gauss(u+.03,v+.62,.265,.20);
      double bowl=-.0063*gauss(u+.14,v+.10,.24,.27);
      a.x+=q.side*p.ear_relief*attach*(foundation+outer_helix+antihelix+crus+tragus+antitragus+lobule+bowl);
      return a;
    };
    for(int step=1;step<=28*rr;++step){
      double t=double(step)/(28*rr+1),rad=1-t;
      ring([&](std::size_t k,double x,double y){
        double u=rad*x*q.side,v=rad*y;
        double cy=height(q.jc)+.034*v;
        double cz=pinna_center(v)-pinna_width(v)*u;
        double shape_blend=smooth(0.,.21,t);
        double yy=bound[k].y*(1-shape_blend)+cy*shape_blend;
        double zz=bound[k].z*(1-shape_blend)+cz*shape_blend;
        yy-=t*(bound[k].y-height(q.jc))*(1-shape_blend);
        zz-=t*(bound[k].z-center.z)*(1-shape_blend);
        return pinna(yy,zz);
      },step==7*rr?"helix":step==15*rr?"antihelix":step==22*rr?"concha":"");
    }
    close(h.skin,outer,pinna(height(q.jc),pinna_center(0.)));

 }
 void globe(int ix){
   Mesh &e=h.eyes[ix];e.name=ix==0?"Left eyeball":"Right eyeball";e.material=1;
   auto c=h.eye_centers[ix];Ring a;int steps=20*rr,N=36*rr;
   Id lo=vertex(e,c+Vec3{0,-eyeR,0});
   for(int j=1;j<steps;++j){double y=-pi/2+pi*j/steps;Ring b;
     for(int i=0;i<N;++i){double t=2*pi*i/N;b.push_back(vertex(e,c+Vec3{sin(t)*cos(y),sin(y),cos(t)*cos(y)}*eyeR));}
     if(j==1)for(int i=0;i<N;++i)tri(e,lo,b[(i+1)%N],b[i]);else join(e,a,b);a=b;
   }close(e,a,c+Vec3{0,eyeR,0});normals(e);
 }
 Head run(){
   h.eye_radius=eyeR;h.skin.name="Continuous original head, jaw, neck and ears";
   for(int j=0;j<m;++j)for(int i=0;i<n;++i){
     bool inside=false;for(auto q:patches)if(i>=q.ic-q.hi&&i<q.ic+q.hi&&j>=q.jc-q.hj&&j<q.jc+q.hj)inside=true;
     if(inside)continue;
     Id a=id(i,j),b=id(i+1,j),c=id(i+1,j+1),d=id(i,j+1);
     tri(h.skin,a,b,c);tri(h.skin,a,c,d);
   }
   Ring bottom,top;for(int i=0;i<n;++i){bottom.push_back(id(i,0));top.push_back(id(i,m));h.loops["neck.junction"].push_back(id(i,35*rr));h.loops["neck.low"].push_back(id(i,20*rr));}
   std::reverse(bottom.begin(),bottom.end());close(h.skin,bottom,{0,-.1601,-.015});close(h.skin,top,{0,.121,0});
   for(auto q:patches)patch(q);
   normals(h.skin);globe(0);globe(1);return std::move(h);
 }
};
} // namespace
Bridge bridge_boundary_loops(const Mesh&source,const std::vector<Id>&first,const std::vector<Id>&second,unsigned rows){
 if(first.size()<3||second.size()<3||first.size()>8192||second.size()>8192||rows<1||rows>64)
   throw std::invalid_argument("invalid bridge cycles or row budget");
 const auto n=std::max(first.size(),second.size());
 if(rows*n>180000||source.vertices.size()+rows*n>1000000||source.indices.size()+6*(n*(rows+1)+first.size()+second.size())>3000000)
   throw std::invalid_argument("bridge exceeds native mesh budget");
 const auto topo=geometry::analyze(source);
 if(topo.nonmanifold_edges||topo.nonmanifold_vertices||topo.degenerate_faces||topo.duplicate_faces||topo.winding_conflicts||topo.unused_vertices)
   throw std::invalid_argument("repair pre-existing topology before bridging");
 std::set<std::pair<Id,Id>> existing;std::vector<Vec3> normals0(source.vertices.size());
 for(size_t k=0;k<source.indices.size();k+=3){
    auto a=source.indices[k],b=source.indices[k+1],c=source.indices[k+2];
    Vec3 nn=cross(source.vertices[b].position-source.vertices[a].position,source.vertices[c].position-source.vertices[a].position);
    for(int j=0;j<3;++j){auto x=source.indices[k+j],y=source.indices[k+(j+1)%3];normals0[x]=normals0[x]+nn;
      if(topo.twins[k+j]==geometry::no_halfedge)existing.emplace(x,y);}
 }
 std::set<Id> seen;Ring a=first,b=second;
 auto winding=[&](const Ring&r){
    int sign=0;for(size_t i=0;i<r.size();++i){Id x=r[i],y=r[(i+1)%r.size()];
      if(x>=source.vertices.size()||!seen.insert(x).second)throw std::invalid_argument("missing, overlapping or repeated bridge vertex");
      int orient=existing.count({x,y})?1:existing.count({y,x})?-1:0;
      if(!orient||(sign&&sign!=orient))throw std::invalid_argument("not a consistent edge boundary");
      sign=orient;
    }return sign;};
 int as=winding(a),bs=winding(b);if(as==bs)throw std::invalid_argument("bridge cycles must have opposite incoming boundary orientations");
 if(as>0){std::reverse(a.begin()+1,a.end());std::reverse(b.begin()+1,b.end());}
 auto arc=[&](const Ring&r){std::vector<double> t{0};for(size_t i=0;i<r.size();++i){
   double l=len(source.vertices[r[i]].position-source.vertices[r[(i+1)%r.size()]].position);
   if(l<=1e-9)throw std::invalid_argument("collapsed bridge edges");
   t.push_back(t.back()+l);}
   double span=t.back();for(auto&v:t)v/=span;return t;};
 const auto at=arc(a),bt=arc(b);
 struct Sample{Vec3 p,n;Vec2 uv;};
 auto sample=[&](const Ring&r,const std::vector<double>&arc0,double u){size_t i=size_t(std::upper_bound(arc0.begin(),arc0.end(),u)-arc0.begin()-1);
   const auto x=r[i],y=r[(i+1)%r.size()];const double t=(u-arc0[i])/(arc0[i+1]-arc0[i]);
   auto&l=source.vertices[x];auto&v=source.vertices[y];return Sample{lerp(l.position,v.position,t),
     unit(lerp(unit(normals0[x]),unit(normals0[y]),t)),{l.uv.x*(1-t)+v.uv.x*t,l.uv.y*(1-t)+v.uv.y*t}};};
 Bridge out;out.mesh=source;auto& mesh=out.mesh;
 auto zip=[&](const Ring&l,const std::vector<double>&lt,const Ring&r,const std::vector<double>&rt){
    size_t i=0,j=0;while(i<l.size()||j<r.size()){double x=i<l.size()?lt[i+1]:2.,y=j<r.size()?rt[j+1]:2.;
      if(i<l.size()&&j<r.size()&&std::abs(x-y)<=1e-12){tri(mesh,l[i],l[(i+1)%l.size()],r[(j+1)%r.size()]);tri(mesh,l[i],r[(j+1)%r.size()],r[j]);++i;++j;}
      else if(x<y){tri(mesh,l[i],l[(i+1)%l.size()],r[j%r.size()]);++i;}
      else {tri(mesh,l[i%l.size()],r[(j+1)%r.size()],r[j]);++j;}
    }};
 std::vector<double> un(n+1);for(size_t i=0;i<=n;++i)un[i]=double(i)/n;
 for(unsigned j=1;j<=rows;++j){double t=double(j)/(rows+1);Ring ids;ids.reserve(n);
    for(size_t i=0;i<n;++i){auto s0=sample(a,at,un[i]),s1=sample(b,bt,un[i]);Vec3 d=s1.p-s0.p;
       if(len(d)<=1e-8)throw std::invalid_argument("bridge cycles touch at a sampled location");
       Vec3 u=d-s0.n*dot(d,s0.n),v=d-s1.n*dot(d,s1.n);
       Vec3 q=s0.p*((1+2*t)*sq(1-t))+u*(t*sq(1-t))+s1.p*(sq(t)*(3-2*t))+v*(sq(t)*(t-1));
       auto id0=vertex(mesh,q);mesh.vertices[id0].uv={s0.uv.x*(1-t)+s1.uv.x*t,s0.uv.y*(1-t)+s1.uv.y*t};ids.push_back(id0);
    }
    if(j==1)zip(a,at,ids,un);else zip(out.interior_loops.back(),un,ids,un);out.interior_loops.push_back(std::move(ids));
 }zip(out.interior_loops.back(),un,b,bt);
 for(auto&v:mesh.vertices){v.normal={};v.tangent.reset();}normals(mesh);
 auto result=geometry::analyze(mesh);
 if(result.nonmanifold_edges||result.nonmanifold_vertices||result.degenerate_faces||result.duplicate_faces||result.winding_conflicts||
    result.boundary_edges+a.size()+b.size()!=topo.boundary_edges)throw std::invalid_argument("invalid bridged topology");
 return out;
}
Head build(const Parameters&p){
 if((p.resolution!=1&&p.resolution!=2)||!(p.head_width>=.88&&p.head_width<=1.12)||!(p.nose_projection>=.75&&p.nose_projection<=1.25)
 ||!(p.ear_relief>=.7&&p.ear_relief<=1.3)||!(p.neck_width>=.8&&p.neck_width<=1.2))
   throw std::invalid_argument("facial geometry parameter out of range");
 return Builder(p).run();
}
Scene demo_scene(const Parameters&p){
 auto h=build(p);Scene s;Material skin;skin.name="untextured matte clay";skin.base_color={.56,.34,.26};skin.roughness=.68;
 Material eye;eye.name="unpainted ocular fixture";eye.base_color={.76,.77,.73};eye.roughness=.45;s.materials={skin,eye};
 s.meshes={std::move(h.skin),std::move(h.eyes[0]),std::move(h.eyes[1])};Node node;node.name="P36 synthetic head";node.meshes={0,1,2};
 s.nodes.push_back(std::move(node));s.camera={{.16,.033,.53},{0,-.014,0},{0,1,0},35};s.light={{.42,-.28,-.86},{1,.96,.9},1.45};return s;
}
} // namespace meshyni::face_anatomy
