#include "meshyni/scene_primitives.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>
#include <array>
namespace meshyni::authoring {
namespace {
constexpr double pi=std::numbers::pi;
void need(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
double norm(Vec3 v){return std::hypot(v.x,v.y,v.z);}
Vec3 unit(Vec3 v){const auto n=norm(v);need(std::isfinite(n)&&n>1e-14,"zero/nonfinite direction");return v*(1./n);}
void dim(double v){need(std::isfinite(v)&&v>=.0001&&v<=10000,"dimension outside [0.0001,10000] metres");}
void count(unsigned n,unsigned low,unsigned high){need(n>=low&&n<=high,"subdivision count outside supported bound");}
using Id=std::uint32_t;
Id vert(Mesh& m,Vec3 pos,Vec3 normal,Vec2 uv){m.vertices.push_back({pos,normal,uv,{}});return Id(m.vertices.size()-1);}
void tri(Mesh& m,Id a,Id b,Id c){m.indices.insert(m.indices.end(),{a,b,c});}
void quad(Mesh& m,Id a,Id b,Id c,Id d){tri(m,a,b,c);tri(m,a,c,d);}
Vec2 trig(unsigned k,unsigned n){double a=(k==n?0.:2*pi*k/n);return {std::cos(a),std::sin(a)};}
struct Ring { double radius,y,nr,ny; };
Mesh lathe(std::span<const Ring> rings,unsigned s){
 Mesh m;std::vector<std::vector<Id>> ids(rings.size());
 double height=0;std::vector<double> arc(rings.size());
 for(size_t j=1;j<rings.size();++j){height+=std::hypot(rings[j].radius-rings[j-1].radius,rings[j].y-rings[j-1].y);arc[j]=height;}
 for(size_t j=0;j<rings.size();++j){auto q=rings[j];if(q.radius==0)continue;
  for(unsigned k=0;k<=s;++k){auto c=trig(k,s);ids[j].push_back(vert(m,{q.radius*c.x,q.y,-q.radius*c.y},{q.nr*c.x,q.ny,-q.nr*c.y},{double(k)/s,arc[j]/height}));}
 }
 for(size_t j=0;j+1<rings.size();++j)for(unsigned k=0;k<s;++k){
  if(ids[j].empty()){auto q=rings[j];auto p=vert(m,{0,q.y,0},{0,q.ny,0},{(k+.5)/s,arc[j]/height});tri(m,p,ids[j+1][k+1],ids[j+1][k]);}
  else if(ids[j+1].empty()){auto q=rings[j+1];auto p=vert(m,{0,q.y,0},{0,q.ny,0},{(k+.5)/s,arc[j+1]/height});tri(m,ids[j][k],ids[j][k+1],p);}
  else quad(m,ids[j][k],ids[j][k+1],ids[j+1][k+1],ids[j+1][k]);
 }
 return m;
}
// Tube/cylinder side chart occupies lower half; disk caps in disjoint squares.
void cap(Mesh& m,std::span<const Vec3> loop,Vec3 center,Vec3 normal,Vec3 u,Vec3 v,double radius,Vec2 uvcenter,bool reverse){
 auto c=vert(m,center,normal,uvcenter); std::vector<Id> r;
 for(auto p:loop){auto d=p-center;r.push_back(vert(m,p,normal,{uvcenter.x+.20*dot(d,u)/radius,uvcenter.y+.20*dot(d,v)/radius}));}
 for(size_t i=0;i<r.size();++i){auto j=(i+1)%r.size();if(reverse)tri(m,c,r[j],r[i]);else tri(m,c,r[i],r[j]);}
}
double segment_distance(Vec3 a,Vec3 b,Vec3 c,Vec3 d){
 // Bounded closest points on two nondegenerate segments, including parallel/boundary cases.
 Vec3 u=b-a,v=d-c,w=a-c; double uu=dot(u,u),vv=dot(v,v),uv=dot(u,v),uw=dot(u,w),vw=dot(v,w);
 double den=uu*vv-uv*uv;double s=den>uu*vv*1e-12?std::clamp((uv*vw-vv*uw)/den,0.,1.):0.;
 double t=(uv*s+vw)/vv;
 if(t<0){t=0;s=std::clamp(-uw/uu,0.,1.);}
 else if(t>1){t=1;s=std::clamp((uv-uw)/uu,0.,1.);}
 return norm(w+u*s-v*t);
}
void include(Bounds& b,Vec3 p){need(std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z),"nonfinite bounds");
 b.min={std::min(b.min.x,p.x),std::min(b.min.y,p.y),std::min(b.min.z,p.z)};
 b.max={std::max(b.max.x,p.x),std::max(b.max.y,p.y),std::max(b.max.z,p.z)};}
}
Mesh sphere(double radius,unsigned segments,unsigned rings){dim(radius);count(segments,3,128);count(rings,4,64);
 std::vector<Ring> a;for(unsigned j=0;j<=rings;++j){double t=-pi/2+pi*j/rings; a.push_back({(j==0||j==rings)?0.:radius*std::cos(t),radius*std::sin(t),std::cos(t),std::sin(t)});}return lathe(a,segments);
}
Mesh cylinder(double r,double h,unsigned s){dim(r);dim(h);count(s,3,128);
 std::array<Ring,2> a{{{r,-h/2,1,0},{r,h/2,1,0}}};auto m=lathe(a,s);
 for(auto& v:m.vertices){v.uv.x=.01+.98*v.uv.x;v.uv.y=.01+.47*v.uv.y;}
 std::vector<Vec3> low,high;for(unsigned i=0;i<s;++i){auto t=trig(i,s);low.push_back({r*t.x,-h/2,-r*t.y});high.push_back({r*t.x,h/2,-r*t.y});}
 cap(m,low,{0,-h/2,0},{0,-1,0},{1,0,0},{0,0,1},r,{.25,.75},true);
 cap(m,high,{0,h/2,0},{0,1,0},{1,0,0},{0,0,-1},r,{.75,.75},false);
 return m;
}
Mesh capsule(double r,double height,unsigned s,unsigned n){
 dim(r);dim(height);need(height>=2*r,"capsule total height must be at least diameter");count(s,3,128);count(n,2,32);
 double hh=height/2-r;need(hh==0.||hh>=1e-8,"capsule straight section is below geometric tolerance");std::vector<Ring> a;
 for(unsigned i=0;i<=n;++i){double t=-pi/2+pi/2*i/n;a.push_back({i? r*std::cos(t):0.,-hh+r*std::sin(t),std::cos(t),std::sin(t)});}
 for(unsigned i=hh==0?1:0;i<=n;++i){double t=pi/2*i/n;a.push_back({i==n?0.:r*std::cos(t),hh+r*std::sin(t),std::cos(t),std::sin(t)});}
 return lathe(a,s);
}
Mesh torus(double r,double t,unsigned s,unsigned n){
 dim(r);dim(t);need(r>t*1.001,"major radius must exceed minor radius");count(s,3,128);count(n,6,64);
 Mesh m;for(unsigned j=0;j<=n;++j)for(unsigned i=0;i<=s;++i){auto a=trig(i,s),b=trig(j,n);
  vert(m,{(r+t*b.x)*a.x,t*b.y,-(r+t*b.x)*a.y},{b.x*a.x,b.y,-b.x*a.y},{double(i)/s,double(j)/n});}
 for(unsigned j=0;j<n;++j)for(unsigned i=0;i<s;++i){Id x=j*(s+1)+i;quad(m,x,x+1,x+s+2,x+s+1);}return m;
}
Mesh floor(double w,double d){dim(w);dim(d);Mesh m;
 m.vertices={{{-w/2,0,-d/2},{0,1,0},{0,1}},{{-w/2,0,d/2},{0,1,0},{0,0}},{{w/2,0,d/2},{0,1,0},{1,0}},{{w/2,0,-d/2},{0,1,0},{1,1}}};m.indices={0,1,2,0,2,3};return m;
}
Mesh tube(std::span<const Vec3> p,double r,unsigned s){
 dim(r);count(s,6,64);need(p.size()>=2&&p.size()<=64,"tube needs 2..64 control points");
 std::vector<Vec3> tangent; std::vector<double> dist(p.size());std::vector<Vec3> normals;
 for(auto v:p)need(std::max({std::abs(v.x),std::abs(v.y),std::abs(v.z)})<=1e4&&std::isfinite(v.x)&&std::isfinite(v.y)&&std::isfinite(v.z),"invalid tube point");
 for(size_t i=1;i<p.size();++i){double d=norm(p[i]-p[i-1]);need(d>=4*r,"tube segments must be at least four radii");tangent.push_back(unit(p[i]-p[i-1]));dist[i]=dist[i-1]+d;}
 for(size_t i=1;i<tangent.size();++i)need(dot(tangent[i-1],tangent[i])>=.5,"tube bend exceeds 60 degrees; refine control path");
 for(size_t i=0;i<tangent.size();++i)for(size_t j=i+2;j<tangent.size();++j)need(segment_distance(p[i],p[i+1],p[j],p[j+1])>2.5*r,"tube path self-clearance below 2.5 radii");
 normals.push_back(tangent.front());for(size_t i=1;i+1<p.size();++i)normals.push_back(unit(tangent[i-1]+tangent[i]));normals.push_back(tangent.back());
 Vec3 u=unit(cross(std::abs(normals[0].y)<.9?Vec3{0,1,0}:Vec3{0,0,1},normals[0])),v{};
 Mesh m;std::vector<Vec3> first,last;Vec3 first_u{},first_v{},last_u{},last_v{};
 for(size_t j=0;j<p.size();++j){
  // Parallel transport between adjacent cross sections using minimum rotation.
  if(j){auto prev=normals[j-1],now=normals[j],a=cross(prev,now);u=u+cross(a,u)+cross(a,cross(a,u))*(1./(1.+dot(prev,now)));u=unit(u-now*dot(u,now));}
  v=unit(cross(normals[j],u));
  if(j==0){first_u=u;first_v=v;}if(j+1==p.size()){last_u=u;last_v=v;}
  for(unsigned k=0;k<=s;++k){auto t=trig(k,s);auto rn=u*t.x+v*t.y;auto pos=p[j]+rn*r;
   vert(m,pos,rn,{.01+.98*k/s,.01+.47*dist[j]/dist.back()});
   if(k<s&&j==0)first.push_back(pos);if(k<s&&j+1==p.size())last.push_back(pos);
  }
 }
 for(size_t j=0;j+1<p.size();++j)for(unsigned i=0;i<s;++i){Id a=Id(j*(s+1)+i);quad(m,a,a+1,a+s+2,a+s+1);}
 cap(m,first,p.front(),tangent.front()*(-1),first_u,first_v*(-1),r,{.25,.75},true);
 cap(m,last,p.back(),tangent.back(),last_u,last_v,r,{.75,.75},false);
 return m;
}
namespace {
// Original 5x7 uppercase block alphabet and numerals. Each glyph is extruded
// from its cell union; face charts are planar, exposed edges have separate UVs.
constexpr std::array<std::string_view,36> alphabet={
"01110/11011/11011/11111/11011/11011/11011", // A
"11110/11011/11011/11110/11011/11011/11110",
"01111/11000/11000/11000/11000/11000/01111",
"11110/11011/11011/11011/11011/11011/11110",
"11111/11000/11000/11110/11000/11000/11111",
"11111/11000/11000/11110/11000/11000/11000",
"01111/11000/11000/11011/11011/11011/01111",
"11011/11011/11011/11111/11011/11011/11011",
"11111/00100/00100/00100/00100/00100/11111",
"00111/00011/00011/00011/11011/11011/01110",
"11011/11011/11110/11100/11110/11011/11011",
"11000/11000/11000/11000/11000/11000/11111",
"10001/11011/11111/10101/10001/10001/10001",
"10001/11001/11001/10101/10011/10011/10001",
"01110/11011/11011/11011/11011/11011/01110",
"11110/11011/11011/11110/11000/11000/11000",
"01110/11011/11011/11011/11011/11111/01111",
"11110/11011/11011/11110/11100/11010/11011",
"01111/11000/11000/01110/00011/00011/11110",
"11111/00100/00100/00100/00100/00100/00100",
"11011/11011/11011/11011/11011/11011/01110",
"11011/11011/11011/11011/11011/01110/00100",
"11011/11011/11011/11011/11111/11111/01010",
"11011/11011/01110/00100/01110/11011/11011",
"11011/11011/01110/00100/00100/00100/00100",
"11111/00011/00110/00100/01100/11000/11111",
"01110/11011/11011/11011/11011/11011/01110", // 0
"01100/11100/01100/01100/01100/01100/11110",
"11110/00011/00011/01110/11000/11000/11111",
"11110/00011/00011/01110/00011/00011/11110",
"11011/11011/11011/11111/00011/00011/00011",
"11111/11000/11000/11110/00011/00011/11110",
"01111/11000/11000/11110/11011/11011/01110",
"11111/00011/00011/00110/00110/01100/01100",
"01110/11011/11011/01110/11011/11011/01110",
"01110/11011/11011/01111/00011/00011/11110"};
using Grid=std::array<std::array<bool,5>,7>;
Grid glyph(char c){
 Grid g{};if(c==' ')return g;
 need((c>='A'&&c<='Z')||(c>='0'&&c<='9'),"text supports only uppercase ASCII A-Z, 0-9 and spaces");
 auto s=alphabet[size_t(c<='9'?26+c-'0':c-'A')];
 for(int y=0;y<7;++y)for(int x=0;x<5;++x)g[y][x]=s[size_t((6-y)*6+x)]=='1';
 // Eliminate checkerboard pinches (two pixels touching solely at one corner).
 // Bridging one neighboring cell yields a deterministic manifold stencil.
 bool again=true;while(again){again=false;for(int y=0;y<6;++y)for(int x=0;x<4;++x){
  bool a=g[y][x],b=g[y][x+1],c=g[y+1][x],d=g[y+1][x+1];
  if(a&&d&&!b&&!c){g[y][x+1]=true;again=true;}
  else if(b&&c&&!a&&!d){g[y][x]=true;again=true;}
 }}
 return g;
}
bool pixel(const Grid& g,int x,int y){return x>=0&&x<5&&y>=0&&y<7&&g[y][x];}
}
Mesh extruded_text(std::string_view text,double height,double depth,double spacing){
 dim(height);dim(depth);need(text.size()>=1&&text.size()<=32,"text length outside 1..32 ASCII characters");
 need(std::isfinite(spacing)&&spacing>=.05&&spacing<=2,"glyph spacing must be [0.05,2] times height");
 std::vector<Grid> grids;size_t edges=0;
 for(char c:text){grids.push_back(glyph(c));const auto& g=grids.back();
  for(int y=0;y<7;++y)for(int x=0;x<5;++x)if(g[y][x])edges+=!pixel(g,x+1,y)+!pixel(g,x-1,y)+!pixel(g,x,y+1)+!pixel(g,x,y-1);}
 need(edges>0,"text must include at least one visible glyph");
 double q=height/7.,step=5*q+spacing*height,width=5*q+(text.size()-1)*step;size_t side=0;
 Mesh m;
 auto face=[&](std::array<Vec3,4> p,Vec3 n,std::array<Vec2,4> uv){std::array<Id,4> v;for(int i=0;i<4;++i)v[i]=vert(m,p[i],n,uv[i]);quad(m,v[0],v[1],v[2],v[3]);};
 // Two disjoint glyph-face charts (left and right); side edges packed in upper 50%.
 auto cap_uv=[&](Vec3 p,bool back){return Vec2{back?.51+.48*(.5-p.x/width):.01+.48*(.5+p.x/width),.01+.47*p.y/height};};
 auto side_face=[&](Vec3 a,Vec3 b,Vec3 n){
  unsigned columns=unsigned(std::ceil(std::sqrt(double(edges)*2))),rows=unsigned((edges+columns-1)/columns);
  auto k=side++;double u0=(double(k%columns)+.06)/columns,u1=(double(k%columns)+.94)/columns;
  double v0=.51+.48*(double(k/columns)+.06)/rows,v1=.51+.48*(double(k/columns)+.94)/rows;
  face({Vec3{a.x,a.y,depth/2},Vec3{a.x,a.y,-depth/2},Vec3{b.x,b.y,-depth/2},Vec3{b.x,b.y,depth/2}},n,{{{u0,v0},{u1,v0},{u1,v1},{u0,v1}}});
 };
 for(size_t k=0;k<grids.size();++k){const auto& g=grids[k];double origin=-width/2+k*step;
  for(int y=0;y<7;++y)for(int x=0;x<5;++x)if(g[y][x]){
   double l=origin+x*q,r=origin+(x+1)*q,b=y*q,t=(y+1)*q;
   for(bool back:{false,true}){double z=(back?-1:1)*depth/2;std::array<Vec3,4> p={Vec3{l,b,z},Vec3{r,b,z},Vec3{r,t,z},Vec3{l,t,z}};
    if(back)std::reverse(p.begin(),p.end());std::array<Vec2,4> uv;for(int i=0;i<4;++i)uv[i]=cap_uv(p[i],back);
    face(p,{0,0,back?-1.:1.},uv);}
   // Edge traversed clockwise as viewed from +Z: outward normal on its left.
   if(!pixel(g,x-1,y))side_face({l,t,0},{l,b,0},{-1,0,0});
   if(!pixel(g,x+1,y))side_face({r,b,0},{r,t,0},{1,0,0});
   if(!pixel(g,x,y-1))side_face({l,b,0},{r,b,0},{0,-1,0});
   if(!pixel(g,x,y+1))side_face({r,t,0},{l,t,0},{0,1,0});
  }
 }
 return m;
}
Bounds subtree_bounds(const Scene& s,std::optional<std::size_t> root){
 if(root)need(*root<s.nodes.size(),"node outside scene");validate_scene(s);
 auto w=world_transforms(s);bool any=false;const double inf=std::numeric_limits<double>::infinity();
 Bounds b{{inf,inf,inf},{-inf,-inf,-inf}};
 std::vector<bool> selected(s.nodes.size(),!root);
 if(root)for(size_t i=0;i<s.nodes.size();++i){int a=int(i);while(a>=0){if(size_t(a)==*root){selected[i]=true;break;}a=s.nodes[size_t(a)].parent;}}
 for(size_t i=0;i<s.nodes.size();++i)if(selected[i])for(size_t m:s.nodes[i].meshes){const auto& mesh=s.meshes[m];for(auto idx:mesh.indices){include(b,transform_point(w[i],mesh.vertices[idx].position));any=true;}}
 need(any,"no instantiated indexed geometry in selected subtree");return b;
}
void ground(Scene& s,size_t node,double y){
 need(std::isfinite(y)&&std::abs(y)<=1e6,"floor height outside supported range");
 const auto b=subtree_bounds(s,node);Vec3 d{0,y-b.min.y,0};
 if(s.nodes[node].parent>=0){
  auto w=world_transforms(s);const auto& p=w[size_t(s.nodes[node].parent)];
  const Vec3 a{p.m[0],p.m[1],p.m[2]},b{p.m[4],p.m[5],p.m[6]},c{p.m[8],p.m[9],p.m[10]};
  const double det=dot(a,cross(b,c)),scale=norm(a)*norm(b)*norm(c);
  need(std::isfinite(det)&&std::isfinite(scale)&&std::abs(det)>scale*1e-12,"grounding requires an invertible parent transform");
  d={dot(d,cross(b,c))/det,dot(d,cross(c,a))/det,dot(d,cross(a,b))/det};
 }
 auto& m=s.nodes[node].local.m; m[12]+=d.x;m[13]+=d.y;m[14]+=d.z;
 validate_scene(s);
}
Camera camera_frame(Bounds b,double az,double el,double aspect,double pad,double fov){
 need(std::isfinite(az)&&std::abs(az)<=360&&std::isfinite(el)&&std::abs(el)<=89.5,"orbit angles outside supported range");
 need(std::isfinite(aspect)&&aspect>=.1&&aspect<=10&&std::isfinite(pad)&&pad>=1.01&&pad<=3,"camera aspect/padding outside supported range");
 need(std::isfinite(fov)&&fov>=10&&fov<=120,"auto-framing vertical FOV outside [10,120] degrees");
 Vec3 span=b.max-b.min;need(span.x>=0&&span.y>=0&&span.z>=0&&norm(span)>1e-9&&std::isfinite(norm(span)),"invalid or point-like framing bounds");
 Vec3 center=b.min+span*.5;az*=pi/180;el*=pi/180;
 Vec3 out{std::sin(az)*std::cos(el),std::sin(el),std::cos(az)*std::cos(el)};
 Vec3 right=unit(cross(Vec3{0,1,0},out)),up=cross(out,right);
 double sy=std::tan(fov*pi/360),sx=sy*aspect,d=0;
 for(unsigned i=0;i<8;++i){Vec3 p{(i&1?1:-1)*span.x*.5,(i&2?1:-1)*span.y*.5,(i&4?1:-1)*span.z*.5};
  d=std::max(d,dot(p,out)+std::max({pad*std::abs(dot(p,right))/sx,pad*std::abs(dot(p,up))/sy,.002}));}
 return {center+out*(d*1.000001),center,up,fov};
}
Light directional_preset(std::string_view preset,const Camera& camera){
 auto front=unit(camera.position-camera.target),right=unit(cross(camera.up,front)),up=cross(front,right);
 if(preset=="rim")return {unit(front+up*(-.65)+right*.35),{.92,.96,1},3.,6.};
 if(preset=="hard_key")return {unit(front*(-1)+up*(-.85)+right*.55),{1,.94,.83},3.,0.};
 if(preset=="overcast")return {unit(front*(-.25)+up*(-1)),{.9,.95,1},1.4,50.};
 throw std::invalid_argument("unsupported directional light preset; use rim, hard_key, or overcast");
}
}
