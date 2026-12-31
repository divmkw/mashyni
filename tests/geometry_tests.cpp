#include "meshyni/geometry.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <limits>
using namespace meshyni;using namespace meshyni::geometry;
namespace {
void require(bool v,const char*s){if(!v)throw std::runtime_error(s);}
template<class F> void reject(F f,const char*s){try{f();}catch(std::invalid_argument const&){return;}throw std::runtime_error(s);}
void volume(const Mesh&m,double v){auto t=analyze(m);require(t.closed_oriented(),"not closed");require(std::abs(t.signed_volume-v)<1e-9,"volume");}
}
int main(){try{
 auto a=make_box({0,0,0},{2,2,2});a.material=7;auto b=make_box({1,1,1},{3,3,3});auto top=analyze(a);
 volume(a,8);require(top.edges==18&&top.components==1&&top.boundary_edges==0,"cube topology");
 for(size_t h=0;h<top.twins.size();h++){require(top.twins[h]!=no_halfedge&&top.twins.at(top.twins[h])==h,"halfedge twin");}
 auto u=box_boolean(a,b,SolidOp::Union),i=box_boolean(a,b,SolidOp::Intersection),d=box_boolean(a,b,SolidOp::Difference);
 volume(u,15);volume(i,1);volume(d,7);require(u.material==7,"material");require(u.indices==box_boolean(a,b,SolidOp::Union).indices,"replay");
 require(analyze(u).bounds.max.z==3&&analyze(i).bounds.min.x==1,"bounds");
 auto cavity=box_boolean(a,make_box({.5,.5,.5},{1.5,1.5,1.5}),SolidOp::Difference);volume(cavity,7);require(analyze(cavity).components==2,"cavity");
 auto hollow=box_boolean(a,make_box({.5,-1,.5},{1.5,3,1.5}),SolidOp::Difference);volume(hollow,6);require(analyze(hollow).components==1,"through hole");
 auto apart=make_box({5,0,0},{6,1,1});volume(box_boolean(a,apart,SolidOp::Union),9);require(box_boolean(a,apart,SolidOp::Intersection).indices.empty(),"empty");require(box_boolean(a,a,SolidOp::Difference).indices.empty(),"empty difference");
 auto adj=make_box({2,0,0},{3,2,2});volume(box_boolean(a,adj,SolidOp::Union),12);require(box_boolean(a,adj,SolidOp::Intersection).indices.empty(),"face touch");
 reject([&]{box_boolean(a,make_box({2,2,0},{3,3,2}),SolidOp::Union);},"edge-contact union");
 reject([&]{box_boolean(a,make_box({2,2,2},{3,3,3}),SolidOp::Union);},"point-contact union");
 reject([&]{box_boolean(a,make_box({2+1e-11,0,0},{3,2,2}),SolidOp::Union);},"sliver tolerance");
 auto broken=a;broken.vertices[0].position.x+=.125;reject([&]{box_boolean(a,broken,SolidOp::Union);},"unsupported mesh");
 auto far=make_box({1e8,1e8,1e8},{1e8+2,1e8+2,1e8+2});volume(far,8);
 auto hole=a;hole.indices.resize(33);require(analyze(hole).boundary_edges==3&&!analyze(hole).closed_oriented(),"boundary");auto bad=a;std::swap(bad.indices[0],bad.indices[1]);require(analyze(bad).winding_conflicts==3,"winding");
 auto dup=a;dup.indices.insert(dup.indices.end(),a.indices.begin(),a.indices.begin()+3);auto dt=analyze(dup);require(dt.duplicate_faces==1&&dt.nonmanifold_edges==3,"nonmanifold");
 auto ill=a;ill.indices[0]=ill.indices[1];require(analyze(ill).degenerate_faces>=1,"degenerate");
 auto inv=a;inv.indices[0]=999999;reject([&]{analyze(inv);},"invalid index");
 auto nan=a;nan.vertices[0].position.y=std::numeric_limits<double>::quiet_NaN();reject([&]{analyze(nan);},"nan index");
 auto f=extrude_face(a,0,.125);volume(f,8.25);require(a.vertices.size()==8&&f.vertices.size()==11,"non-destructive extrusion");
 auto ins=inset_face(a,0,.25);volume(ins,8);auto sp=split_edge(a,a.indices[0],a.indices[1],.25);volume(sp,8);require(sp.vertices.size()==9&&sp.indices.size()==42,"edge split");
 reject([&]{inset_face(a,0,1);},"zero inset cap");reject([&]{extrude_face(a,100,.1);},"face handle");
 a.vertices[0].tangent=Vec4{1,0,0,1};auto mir=mirror(a,0,2);volume(mir,8);require(analyze(mir).bounds.min.x==2&&analyze(mir).bounds.max.x==4&&mir.vertices[0].tangent->w==-1,"mirror handedness");
 auto seam=a;seam.vertices.push_back(a.vertices[seam.indices[0]]);seam.vertices.back().uv.x+=.5;
 for(auto& id:seam.indices)if(id==a.indices[0]){id=8;break;}
 // With split UVs, a vertex island can be an intentional geometry seam. A
 // preserving weld must either reject an invalid disconnected fan or keep it;
 // position-only weld explicitly stitches while preserving the source.
 auto stitched=weld(seam,1e-6,true);volume(stitched,8);require(stitched.vertices.size()==8&&seam.vertices.size()==9,"weld");
 auto separate=a;separate.vertices.push_back(a.vertices[0]);separate.vertices.back().uv.x+=.5;require(weld(separate,1e-6).vertices.size()==9,"seam preservation");require(weld(separate,1e-6,true).vertices.size()==8,"position only");
 auto g=a;g.vertices[0].position=g.vertices[1].position;reject([&]{weld(g,1e-6,true);},"collapse must fail");
 auto chamfer=bevel_box(a,.25);volume(chamfer,8-2*.25*.25*6+16./3*.25*.25*.25);require(chamfer.indices.size()==132,"chamfer face count");
 require(check_intersections(chamfer).intersections==0&&check_intersections(u).intersections==0&&check_intersections(hollow).intersections==0,"solid triangle overlaps");
 reject([&]{check_intersections(a,1e-9,1);},"intersection work cap");reject([&]{bevel_box(a,1);},"excess bevel");
 auto test_pair=[](Vec3 a1,Vec3 a2,Vec3 a3,Vec3 b1,Vec3 b2,Vec3 b3){Mesh m;for(auto p:{a1,a2,a3,b1,b2,b3}){Vertex v;v.position=p;m.vertices.push_back(v);}m.indices={0,1,2,3,4,5};return m;};
 auto cross3=test_pair({0,0,0},{2,0,0},{0,2,0},{.5,.5,-1},{.5,.5,1},{1,.5,1});
 auto cross2=test_pair({-2,-1,0},{2,-1,0},{0,2,0},{-2,1,0},{2,1,0},{0,-2,0});
 require(check_intersections(cross3).intersections==1&&check_intersections(cross2).intersections==1,"crossing triangles");
 auto fold=test_pair({0,0,0},{2,0,0},{0,2,0},{0,0,0},{2,0,0},{1,1,0});fold.indices={0,1,2,1,0,5};
 require(check_intersections(fold).intersections==1,"shared edge interior overlap");
 auto skew=test_pair({0,0,0},{2,0,0},{0,2,0},{0,0,1},{2,0,1},{0,2,1});require(check_intersections(skew).intersections==0,"separated faces");
 auto sliced=cut_plane(a,{1,0,0},1);volume(sliced,8);require(sliced.vertices.size()>a.vertices.size()&&check_intersections(sliced).intersections==0,"planar cut");
 auto oblique=cut_plane(a,{1,1,0},std::sqrt(2.0));volume(oblique,8);require(check_intersections(oblique).intersections==0,"plane through original vertices");
 require(cut_plane(a,{0,1,0},3).indices==a.indices,"non-intersecting plane");
 for(size_t h=0;h<sliced.indices.size();h+=3){bool pos=false,neg=false;for(size_t k=0;k<3;k++){auto x=sliced.vertices[sliced.indices[h+k]].position.x;pos|=x>1+1e-9;neg|=x<1-1e-9;}require(!(pos&&neg),"unresolved plane cut");}
 volume(cut_plane(a,{std::numeric_limits<double>::denorm_min(),0,0},1),8);
 reject([&]{cut_plane(a,{0,0,0},0);},"zero plane normal");
 for(int j=1;j<=12;j++){double v=j/16.;auto other=make_box({v,v/2,v/4},{2+v,2+v/2,2+v/4});double vi=(2-v)*(2-v/2)*(2-v/4);volume(box_boolean(a,other,SolidOp::Intersection),vi);volume(box_boolean(a,other,SolidOp::Union),16-vi);volume(box_boolean(a,other,SolidOp::Difference),8-vi);}
 std::cout<<"geometry PASS: topology / copies / analytic box CSG volumes (15,1,7), cavity, through hole, degeneracies and edits\n";
 }catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 1;}return 0;}
