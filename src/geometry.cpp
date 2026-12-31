#include "meshyni/geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace meshyni::geometry {
namespace {
using Id=std::uint32_t;
using Key=std::pair<Id,Id>;
constexpr size_t max_indices=3000000,max_vertices=1000000;
[[noreturn]] void fail(const char* s){throw std::invalid_argument(s);}
void check_tol(double t){if(!std::isfinite(t)||t<=0)fail("geometry: tolerance must be finite and positive");}
double at(Vec3 v,unsigned a){return a==0?v.x:a==1?v.y:v.z;}
double& ref(Vec3& v,unsigned a){if(a==0)return v.x;if(a==1)return v.y;return v.z;}
double len(Vec3 v){return std::hypot(v.x,v.y,v.z);}
Vec3 unit(Vec3 v){double n=len(v);return n>0?Vec3{v.x/n,v.y/n,v.z/n}:Vec3{};}
void check_mesh(const Mesh& m){
 if(m.indices.size()%3||m.indices.size()>max_indices||m.vertices.size()>max_vertices)fail("geometry: invalid or oversized mesh");
 for(auto& v:m.vertices)for(unsigned a=0;a<3;a++)
  if(!(std::abs(at(v.position,a))<=1e60))fail("geometry: invalid coordinate or magnitude beyond numeric support");
 for(auto i:m.indices)if(i>=m.vertices.size())fail("geometry: invalid vertex index");
}
Id next(Id h){return h%3==2?h-2:h+1;}
struct Dsu{
 std::vector<Id> p;std::vector<char> rank;
 explicit Dsu(size_t n):p(n),rank(n,0){std::iota(p.begin(),p.end(),Id(0));}
 Id find(Id i){while(i!=p[i]){p[i]=p[p[i]];i=p[i];}return i;}
 void join(Id a,Id b){a=find(a);b=find(b);if(a==b)return;if(rank[a]<rank[b])std::swap(a,b);p[b]=a;if(rank[a]==rank[b])rank[a]++;}
};
Key edge(Id a,Id b){return {std::min(a,b),std::max(a,b)};}
void tri(Mesh& m,Id a,Id b,Id c){m.indices.insert(m.indices.end(),{a,b,c});}
void quad(Mesh& m,Id a,Id b,Id c,Id d){tri(m,a,b,c);tri(m,a,c,d);}
void normals(Mesh& m){
 for(auto& v:m.vertices){v.normal={};v.tangent.reset();}
 for(size_t h=0;h<m.indices.size();h+=3){auto &a=m.vertices[m.indices[h]],&b=m.vertices[m.indices[h+1]],&c=m.vertices[m.indices[h+2]];auto n=cross(b.position-a.position,c.position-a.position);
 a.normal=a.normal+n;b.normal=b.normal+n;c.normal=c.normal+n;}
 for(auto& v:m.vertices)v.normal=unit(v.normal);
}
bool eq(Vec3 a,Vec3 b){return a.x==b.x&&a.y==b.y&&a.z==b.z;}
bool attrs(const Vertex&a,const Vertex&b){
 if(!eq(a.normal,b.normal)||a.uv.x!=b.uv.x||a.uv.y!=b.uv.y||bool(a.tangent)!=bool(b.tangent))return false;
 return !a.tangent||(a.tangent->x==b.tangent->x&&a.tangent->y==b.tangent->y&&a.tangent->z==b.tangent->z&&a.tangent->w==b.tangent->w);
}
void edit_valid(const Topology& t){if(t.nonmanifold_edges||t.winding_conflicts||t.duplicate_faces||t.degenerate_faces||t.nonmanifold_vertices)fail("geometry: edit would use or create defective topology");}
void face_ok(const Mesh& m,size_t f,double tol){edit_valid(analyze(m,tol));if(f>=m.indices.size()/3)fail("geometry: face out of range");}
Vertex lerp(const Vertex&a,const Vertex&b,double t){return {a.position+(b.position-a.position)*t,{}, {a.uv.x+(b.uv.x-a.uv.x)*t,a.uv.y+(b.uv.y-a.uv.y)*t},std::nullopt};}
}
bool Topology::closed_oriented() const noexcept{
 return !twins.empty()&&!boundary_edges&&!nonmanifold_edges&&!winding_conflicts&&!duplicate_faces&&!degenerate_faces&&!nonmanifold_vertices&&!unused_vertices;
}
Topology analyze(const Mesh& m,double tolerance){
 check_tol(tolerance);check_mesh(m);Topology r;const auto& ix=m.indices;
 r.twins.assign(ix.size(),no_halfedge);r.face_component.resize(ix.size()/3);
 if(!m.vertices.empty()){r.bounds={m.vertices[0].position,m.vertices[0].position};for(auto& v:m.vertices)for(unsigned a=0;a<3;a++){double d=at(v.position,a);ref(r.bounds.min,a)=std::min(at(r.bounds.min,a),d);ref(r.bounds.max,a)=std::max(at(r.bounds.max,a),d);}}
 struct Incident{Id first{},second{},count{};};
 std::map<Key,Incident> edges;std::set<std::array<Id,3>> seen;
 Dsu faces(ix.size()/3),fans(ix.size());long double volume=0;
 for(Id h=0;h<ix.size();h+=3){
  std::array<Id,3> key{ix[h],ix[h+1],ix[h+2]};std::sort(key.begin(),key.end());if(!seen.insert(key).second)r.duplicate_faces++;
  auto a=m.vertices[ix[h]].position,b=m.vertices[ix[h+1]].position,c=m.vertices[ix[h+2]].position;
  auto n=cross(b-a,c-a);if(len(n)<=tolerance*std::max({len(b-a),len(c-b),len(a-c)}))r.degenerate_faces++;
  // A translated origin avoids cancellation for small features far from 0.
  auto origin=m.vertices[ix[0]].position;volume+=static_cast<long double>(dot(a-origin,n))/6;
  for(Id j=h;j<h+3;j++){auto &en=edges[edge(ix[j],ix[next(j)])];if(!en.count)en.first=j;else {faces.join(en.first/3,j/3);if(en.count==1)en.second=j;}en.count++;}
 }
 r.edges=edges.size();r.signed_volume=static_cast<double>(volume);
 for(auto const& [k,e]:edges){
  if(e.count==1){++r.boundary_edges;continue;}if(e.count>2){++r.nonmanifold_edges;continue;}
  Id a=e.first,b=e.second;if(ix[a]==ix[b]){++r.winding_conflicts;fans.join(a,b);fans.join(next(a),next(b));}
  else{r.twins[a]=b;r.twins[b]=a;fans.join(a,next(b));fans.join(next(a),b);}
 }
 std::vector<Id> firstfan(m.vertices.size(),no_halfedge);std::vector<bool> split(m.vertices.size(),false);
 for(Id h=0;h<ix.size();++h){auto id=ix[h],root=fans.find(h);if(firstfan[id]==no_halfedge)firstfan[id]=root;else if(firstfan[id]!=root)split[id]=true;}
 for(size_t i=0;i<m.vertices.size();i++){r.unused_vertices+=firstfan[i]==no_halfedge;r.nonmanifold_vertices+=split[i];}
 std::map<Id,Id> labels;for(Id f=0;f<r.face_component.size();f++){auto [it,ok]=labels.emplace(faces.find(f),static_cast<Id>(labels.size()));(void)ok;r.face_component[f]=it->second;}r.components=labels.size();
 return r;
}
Mesh weld(const Mesh& in,double t,bool position_only){
 check_mesh(in);check_tol(t);Mesh out;out.name=in.name;out.material=in.material;
 using Cell=std::array<std::int64_t,3>;std::map<Cell,std::vector<Id>> grid;std::vector<Id> remap;std::size_t comparisons=0;
 for(auto& v:in.vertices){Cell cell{};for(unsigned a=0;a<3;a++){double q=std::floor(at(v.position,a)/t);if(std::abs(q)>4e18)fail("geometry: weld precision/grid range exceeded");cell[a]=static_cast<std::int64_t>(q);}
  Id hit=no_halfedge;
  for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
   auto it=grid.find({cell[0]+x,cell[1]+y,cell[2]+z});if(it==grid.end())continue;
   for(Id id:it->second){if(++comparisons>20000000)fail("geometry: weld comparison budget exceeded");if(len(v.position-out.vertices[id].position)<=t&&(position_only||attrs(v,out.vertices[id])))hit=std::min(hit,id);}
  }
  if(hit==no_halfedge){hit=static_cast<Id>(out.vertices.size());grid[cell].push_back(hit);out.vertices.push_back(v);}remap.push_back(hit);
 }
 for(Id i:in.indices)out.indices.push_back(remap[i]);
 edit_valid(analyze(out,t));return out;
}
Mesh mirror(const Mesh& in,unsigned axis,double plane){
 check_mesh(in);if(axis>2||!std::isfinite(plane))fail("geometry: invalid mirror plane");auto out=in;
 for(auto&v:out.vertices){ref(v.position,axis)=2*plane-at(v.position,axis);ref(v.normal,axis)*=-1;if(v.tangent){auto&t=*v.tangent;if(axis==0)t.x=-t.x;if(axis==1)t.y=-t.y;if(axis==2)t.z=-t.z;t.w=-t.w;}}
 for(size_t h=0;h<out.indices.size();h+=3)std::swap(out.indices[h+1],out.indices[h+2]);
 check_mesh(out);return out;
}
namespace {
Mesh ring_edit(const Mesh&in,size_t f,double value,bool inset,double tol){
 face_ok(in,f,tol);if(!std::isfinite(value)||(inset?(value<=0||value>=1):value<=tol))fail("geometry: invalid edit magnitude");
 Mesh m=in;std::array<Id,3> old{},cap{};for(int i=0;i<3;i++)old[i]=in.indices[3*f+i];
 auto a=in.vertices[old[0]].position,b=in.vertices[old[1]].position,c=in.vertices[old[2]].position;
 auto n=unit(cross(b-a,c-a));auto center=(a+b+c)*(1./3.);Vec2 uv{};for(auto id:old){uv.x+=in.vertices[id].uv.x/3;uv.y+=in.vertices[id].uv.y/3;}
 for(int i=0;i<3;i++){auto v=in.vertices[old[i]];if(inset){v.position=v.position+(center-v.position)*value;v.uv={v.uv.x+(uv.x-v.uv.x)*value,v.uv.y+(uv.y-v.uv.y)*value};}else v.position=v.position+n*value;
  cap[i]=static_cast<Id>(m.vertices.size());m.vertices.push_back(v);m.indices[3*f+i]=cap[i];}
 for(int i=0;i<3;i++){int j=(i+1)%3;quad(m,old[i],old[j],cap[j],cap[i]);}edit_valid(analyze(m,tol));normals(m);return m;
}
}
Mesh extrude_face(const Mesh&m,size_t f,double d,double t){return ring_edit(m,f,d,false,t);}
Mesh inset_face(const Mesh&m,size_t f,double s,double t){return ring_edit(m,f,s,true,t);}
Mesh cut_plane(const Mesh& in,Vec3 n,double offset,double t){
 edit_valid(analyze(in,t));double magnitude=len(n);
 if(!std::isfinite(magnitude)||magnitude==0||!std::isfinite(offset))fail("geometry: invalid cutting plane");
 n={n.x/magnitude,n.y/magnitude,n.z/magnitude};std::vector<double> d;d.reserve(in.vertices.size());for(auto&v:in.vertices)d.push_back(dot(v.position,n)-offset);
 Mesh out;out.name=in.name;out.material=in.material;out.vertices=in.vertices;std::map<Key,Id> crossings;bool changed=false;
 auto sign=[&](Id k){return d[k]>t?1:d[k]<-t?-1:0;};
 auto cross_id=[&](Id i,Id j){Key e=edge(i,j);auto it=crossings.find(e);if(it!=crossings.end())return it->second;
   Id lo=e.first,hi=e.second;double frac=d[lo]/(d[lo]-d[hi]);if(!(frac>0&&frac<1))fail("geometry: ill-conditioned plane crossing");
   if(out.vertices.size()>=max_vertices)fail("geometry: cut vertex budget exceeded");
   auto id=static_cast<Id>(out.vertices.size());out.vertices.push_back(lerp(in.vertices[lo],in.vertices[hi],frac));crossings.emplace(e,id);return id;};
 for(size_t h=0;h<in.indices.size();h+=3){std::array<Id,3> a{in.indices[h],in.indices[h+1],in.indices[h+2]};
  bool pos=false,neg=false;for(Id i:a){pos|=sign(i)>0;neg|=sign(i)<0;}
  if(out.indices.size()+9>max_indices)fail("geometry: cut index budget exceeded");
  if(!(pos&&neg)){tri(out,a[0],a[1],a[2]);continue;}changed=true;
  for(int side:{1,-1}){std::array<Id,4> poly{};size_t count=0;
   for(int k=0;k<3;k++){auto i=a[k],j=a[(k+1)%3];if(sign(i)*side>=0)poly[count++]=i;
    if(sign(i)*sign(j)==-1)poly[count++]=cross_id(i,j);}
   if(count<3||count>4)fail("geometry: invalid clipped polygon");
   for(size_t k=1;k+1<count;k++)tri(out,poly[0],poly[k],poly[k+1]);
  }
 }
 if(!changed)return in;
 edit_valid(analyze(out,t));normals(out);return out;
}
Mesh split_edge(const Mesh&in,Id a,Id b,double frac,double tol){
 edit_valid(analyze(in,tol));if(a==b||a>=in.vertices.size()||b>=in.vertices.size()||!(frac>0&&frac<1))fail("geometry: invalid split");
 Mesh m=in;Id mid=static_cast<Id>(m.vertices.size());m.vertices.push_back(lerp(in.vertices[a],in.vertices[b],frac));bool hit=false;
 for(Id h=0;h<in.indices.size();h++){Id i=in.indices[h],j=in.indices[next(h)],k=in.indices[next(next(h))];if(edge(i,j)!=edge(a,b))continue;
  hit=true;size_t f=h/3;m.indices[3*f]=i;m.indices[3*f+1]=mid;m.indices[3*f+2]=k;tri(m,mid,j,k);}
 if(!hit)fail("geometry: edge not found");
 edit_valid(analyze(m,tol));normals(m);return m;
}
namespace {
using Grid=std::array<std::vector<double>,3>;
using GridPos=std::array<int,3>;
Bounds box_input(const Mesh&m,double t){
 if(m.vertices.size()!=8||m.indices.size()!=36)fail("geometry: CSG only supports indexed eight-corner axis-aligned box operands");
 auto top=analyze(m,t);if(!top.closed_oriented()||top.signed_volume<=0)fail("geometry: CSG requires outward-wound closed boxes");
 auto b=top.bounds;std::set<unsigned> mask;std::array<Id,6> plane_counts{};
 for(auto&v:m.vertices){unsigned k=0;for(unsigned a=0;a<3;a++){
  if(at(b.max,a)-at(b.min,a)<=t)fail("geometry: box dimension below tolerance");
  double q=at(v.position,a);if(q==at(b.max,a))k|=(1u<<a);else if(q!=at(b.min,a))fail("geometry: non-axis-aligned box vertex");}mask.insert(k);}
 if(mask.size()!=8)fail("geometry: incomplete box corners");
 for(size_t h=0;h<m.indices.size();h+=3){auto p=m.vertices[m.indices[h]].position,q=m.vertices[m.indices[h+1]].position,r=m.vertices[m.indices[h+2]].position;bool seen=false;
  for(unsigned a=0;a<3;a++)if(at(p,a)==at(q,a)&&at(q,a)==at(r,a)){
   unsigned sign=at(p,a)==at(b.max,a);double n=at(cross(q-p,r-p),a);if((sign&&n<=0)||(!sign&&n>=0))fail("geometry: inverted box triangle");
   ++plane_counts[2*a+sign];seen=true;}
  if(!seen)fail("geometry: triangle crosses box interior");
 }
 for(auto c:plane_counts)if(c!=2)fail("geometry: unsupported box tessellation");
 return b;
}
Mesh grid_boundary(const Grid& g,const std::set<GridPos>& fill,std::size_t mat){
 Mesh m;m.name="precision-box-csg";m.material=mat;std::map<GridPos,Id> ids;
 auto vertex=[&](GridPos k){auto [it,add]=ids.emplace(k,static_cast<Id>(m.vertices.size()));if(add){Vertex v;v.position={g[0][k[0]],g[1][k[1]],g[2][k[2]]};m.vertices.push_back(v);}return it->second;};
 for(auto cell:fill)for(int a=0;a<3;a++)for(int side:{-1,1}){
  auto other=cell;other[a]+=side;if(fill.contains(other))continue;
  int u=(a+1)%3,v=(a+2)%3;auto k=cell;if(side==1)++k[a];
  auto k1=k,k2=k,k3=k;++k1[u];++k2[u];++k2[v];++k3[v];
  Id p0=vertex(k),p1=vertex(k1),p2=vertex(k2),p3=vertex(k3);
  if(side==1)quad(m,p0,p1,p2,p3);else quad(m,p0,p3,p2,p1);
 }normals(m);return m;
}
}
Mesh make_box(Vec3 lo,Vec3 hi){
 Grid g;for(unsigned a=0;a<3;a++){double p=at(lo,a),q=at(hi,a);if(!(std::abs(p)<=1e60&&std::abs(q)<=1e60&&q>p))fail("geometry: invalid box bounds");g[a]={p,q};}
 Mesh m=grid_boundary(g,{{0,0,0}},0);m.name="precision-box";return m;
}
Mesh box_boolean(const Mesh& a,const Mesh& b,SolidOp op,double t){
 check_tol(t);auto p=box_input(a,t),q=box_input(b,t);Grid g;
 if(op!=SolidOp::Union&&op!=SolidOp::Intersection&&op!=SolidOp::Difference)fail("geometry: unknown boolean operation");
 for(unsigned ax=0;ax<3;ax++){auto& s=g[ax];s={at(p.min,ax),at(p.max,ax),at(q.min,ax),at(q.max,ax)};std::sort(s.begin(),s.end());s.erase(std::unique(s.begin(),s.end()),s.end());
  for(size_t i=1;i<s.size();i++)if(s[i]-s[i-1]<=t)fail("geometry: unresolved sub-tolerance CSG slabs");
 }
 std::set<GridPos> occupied;
 for(int x=0;x+1<static_cast<int>(g[0].size());x++)for(int y=0;y+1<static_cast<int>(g[1].size());y++)for(int z=0;z+1<static_cast<int>(g[2].size());z++){
  // Classify complete coordinate slabs rather than numerical midpoints. In
  // particular this remains well-defined for adjacent representable doubles.
  auto slab_inside=[&](Bounds r){for(unsigned k=0;k<3;k++){int j=GridPos{x,y,z}[k];if(g[k][j]<at(r.min,k)||g[k][j+1]>at(r.max,k))return false;}return true;};
  bool i=slab_inside(p),j=slab_inside(q);
  if(op==SolidOp::Union?(i||j):op==SolidOp::Intersection?(i&&j):(i&&!j))occupied.insert({x,y,z});
 }
 auto out=grid_boundary(g,occupied,a.material);if(!out.indices.empty()&&!analyze(out,t).closed_oriented())fail("geometry: boolean yields nonmanifold or tolerance-degenerate surface");return out;
}
Mesh bevel_box(const Mesh& in,double d,double t){
 auto bounds=box_input(in,t);if(!std::isfinite(d)||d<=t)fail("geometry: invalid chamfer offset");
 auto hi=bounds.max,lo=bounds.min;auto center=(lo+hi)*.5;
 for(unsigned a=0;a<3;a++)if(at(hi-lo,a)-2*d<=t)fail("geometry: chamfers overlap or collapse an edge");
 Mesh out;out.material=in.material;out.name=in.name+"-chamfer";
 auto id=[](unsigned corner,unsigned face){return Id(3*corner+face);};
 for(unsigned c=0;c<8;c++)for(unsigned f=0;f<3;f++){
  Vertex v;for(unsigned a=0;a<3;a++){bool high=(c>>a)&1u;ref(v.position,a)=(high?at(hi,a):at(lo,a))+(a==f?0:(high?-d:d));}out.vertices.push_back(v);
 }
 auto face=[&](std::vector<Id> ids){auto point=[&](Id i){return out.vertices[i].position;};
  auto a=point(ids[0]),b=point(ids[1]),c=point(ids[2]);if(dot(cross(b-a,c-a),a-center)<0)std::reverse(ids.begin(),ids.end());
  for(size_t j=1;j+1<ids.size();j++)tri(out,ids[0],ids[j],ids[j+1]);};
 for(unsigned a=0;a<3;a++){unsigned u=1u<<((a+1)%3),v=1u<<((a+2)%3);
  for(unsigned s=0;s<2;s++){unsigned c=s<<a;face({id(c,a),id(c|u,a),id(c|u|v,a),id(c|v,a)});}
  for(unsigned c=0;c<8;c++){if(c&(1u<<a))continue;auto e=c|(1u<<a),b=(a+1)%3,k=(a+2)%3;face({id(c,b),id(e,b),id(e,k),id(c,k)});}
 }
 for(unsigned c=0;c<8;c++)face({id(c,0),id(c,1),id(c,2)});
 normals(out);if(!analyze(out,t).closed_oriented())fail("geometry: invalid bevel output");return out;
}
namespace {
struct TestTri{std::array<Id,3> ids{};std::array<Vec3,3> p{};Vec3 n{},lo{},hi{};};
bool near_segment(Vec3 p,Vec3 a,Vec3 b,double t){auto v=b-a;double u=std::clamp(dot(p-a,v)/dot(v,v),0.,1.);return len((p-a)-v*u)<=t;}
bool in_tri(Vec3 p,const TestTri& a,double tol){for(Id i=0;i<3;i++){auto edge=a.p[(i+1)%3]-a.p[i];if(dot(cross(edge,p-a.p[i]),a.n)<-tol*len(edge))return false;}return true;}
bool collides(const TestTri&a,const TestTri&b,double t){
 std::vector<Vec3> shared;for(unsigned i=0;i<3;i++)for(unsigned j=0;j<3;j++)if(a.ids[i]==b.ids[j])shared.push_back(a.p[i]);
 if(shared.size()==3)return true; // duplicate triangle interiors coincide
 auto beyond=[&](Vec3 p){return shared.empty()||(shared.size()==1?len(p-shared[0])>t:!near_segment(p,shared[0],shared[1],t));};
 auto dist=[](Vec3 p,const TestTri&q){return dot(p-q.p[0],q.n);};
 auto one_side=[&](const TestTri&p,const TestTri&q){double lo=dist(p.p[0],q),hi=lo;for(int j=1;j<3;j++){auto d=dist(p.p[j],q);lo=std::min(lo,d);hi=std::max(hi,d);}return lo>t||hi<-t;};
 if(one_side(a,b)||one_side(b,a))return false;
 auto endpoints=[&](const TestTri&p,const TestTri&q){
  for(int i=0;i<3;i++){auto v=p.p[i],w=p.p[(i+1)%3];double da=dist(v,q),db=dist(w,q);
   if(std::abs(da)<=t&&in_tri(v,q,t)&&beyond(v))return true;
   if((da<0&&db>0)||(da>0&&db<0)){Vec3 hit=v+(w-v)*(da/(da-db));if(in_tri(hit,q,t)&&beyond(hit))return true;}
  }return false;};
 if(endpoints(a,b)||endpoints(b,a))return true;
 // For coplanar (or locally near-coplanar) edge pairs both endpoints can
 // be outside the other triangle. Project onto the pair's best 2D axes
 // and verify 3D separation, avoiding false hits on skew edges.
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){
  auto p=a.p[i],q=b.p[j],u=a.p[(i+1)%3]-p,v=b.p[(j+1)%3]-q,w=q-p;
  auto axis=cross(u,v);unsigned k=0;for(unsigned c=1;c<3;c++)if(std::abs(at(axis,c))>std::abs(at(axis,k)))k=c;
  double den=at(axis,k);if(den==0)continue; // collinear overlaps handled by endpoint tests
  double s=at(cross(w,v),k)/den,r=at(cross(w,u),k)/den;
  if(s<0||s>1||r<0||r>1)continue;
  Vec3 pa=p+u*s,pb=q+v*r;if(len(pa-pb)<=t&&beyond(pa))return true;
 }
 return false;
}
}
IntersectionReport check_intersections(const Mesh&m,double t,std::size_t budget){
 check_tol(t);check_mesh(m);std::vector<TestTri> tris;tris.reserve(m.indices.size()/3);
 for(size_t h=0;h<m.indices.size();h+=3){TestTri a;for(int i=0;i<3;i++){a.ids[i]=m.indices[h+i];a.p[i]=m.vertices[a.ids[i]].position;}
  auto u=a.p[1]-a.p[0],v=a.p[2]-a.p[0],n=cross(u,v);if(len(n)<=t*std::max({len(u),len(v),len(v-u)}))fail("geometry: cannot certify intersections for degenerate triangles");
  a.n=unit(n);a.lo=a.hi=a.p[0];for(int i:{1,2})for(unsigned c=0;c<3;c++){ref(a.lo,c)=std::min(at(a.p[i],c),at(a.lo,c));ref(a.hi,c)=std::max(at(a.p[i],c),at(a.hi,c));}tris.push_back(a);
 }
 std::stable_sort(tris.begin(),tris.end(),[](auto&a,auto&b){return a.lo.x<b.lo.x;});IntersectionReport out;
 for(size_t i=0;i<tris.size();i++){auto&a=tris[i];for(size_t j=i+1;j<tris.size();j++){auto&b=tris[j];if(b.lo.x>a.hi.x+t)break;
  if(out.comparisons>=budget)fail("geometry: intersection pair budget exhausted");
  ++out.comparisons;
  if(b.lo.y>a.hi.y+t||b.hi.y<a.lo.y-t||b.lo.z>a.hi.z+t||b.hi.z<a.lo.z-t)continue;
  if(collides(a,b,t))out.intersections++;
 }}return out;
}
}
