#include "meshyni/face_groom.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace meshyni::face_groom {
namespace {
[[noreturn]] void bad(const char* m){throw std::invalid_argument(std::string("face groom: ")+m);}
bool valid(Vec3 v){return std::abs(v.x)<=1e4 && std::abs(v.y)<=1e4 && std::abs(v.z)<=1e4;}
double length(Vec3 v){return std::sqrt(dot(v,v));}
Vec3 unit(Vec3 v){auto d=length(v);if(!(d>1e-13))bad("zero tangent/cusp");return v*(1/d);}
Vec3 mid(Vec3 a,Vec3 b){return (a+b)*.5;}
double dist_segment(Vec3 p,Vec3 a,Vec3 b){
    auto d=b-a; double dd=dot(d,d);
    return length(p-(a+d*(dd>1e-24?std::clamp(dot(p-a,d)/dd,0.,1.):0.)));
}
struct Curve {Vec3 a,b,c,d;};
void split(const Curve& q,unsigned depth,const Settings& s, Result& r,std::size_t knot_cap) {
    // Convex hull: if both control points are inside the tolerance capsule then
    // the entire cubic is inside it. Length excess additionally catches folds.
    double err=std::max(dist_segment(q.b,q.a,q.d),dist_segment(q.c,q.a,q.d));
    auto chord=length(q.d-q.a), chain=length(q.b-q.a)+length(q.c-q.b)+length(q.d-q.c);
    if(chord>1e-12 && err<=s.tolerance_m && chain-chord<=2*s.tolerance_m){
        if(r.knots.size()>=knot_cap)bad("triangle budget exceeded during subdivision");
        r.knots.push_back(q.d);r.stats.max_leaf_bound_m=std::max(r.stats.max_leaf_bound_m,err);return;
    }
    if(depth>=s.max_depth || chain<=1e-12) bad("degenerate cubic or required precision exceeds max_depth");
    auto ab=mid(q.a,q.b),bc=mid(q.b,q.c),cd=mid(q.c,q.d),m1=mid(ab,bc),m2=mid(bc,cd),m=mid(m1,m2);
    split({q.a,ab,m1,m},depth+1,s,r,knot_cap);split({m,m2,cd,q.d},depth+1,s,r,knot_cap);
}
Vec3 perp(Vec3 t){
    auto v=std::abs(t.x)<.7?Vec3{1,0,0}:Vec3{0,1,0};return unit(v-t*dot(v,t));
}
Vec3 transport(Vec3 n,Vec3 a,Vec3 b){
    auto v=cross(a,b);double d=std::clamp(dot(a,b),-1.,1.);
    if(d<-.999999)bad("curve reverses; add smooth guide span");
    auto m=n+cross(v,n)+cross(v,cross(v,n))*(1/(1+d));
    return unit(m-b*dot(m,b));
}
}
Result tessellate(const Mesh& surface,const std::vector<Guide>& guides,const Settings& s){
    if(!(s.tolerance_m>=1e-8 && s.tolerance_m<=.05) || s.sides<3 || s.sides>16 || s.max_depth<1 || s.max_depth>20 ||
       !s.max_triangles || s.max_triangles>2000000 || guides.size()>20000)bad("invalid settings");
    Result r;r.mesh.name="adaptive rooted fiber geometry";
    for(const auto& g:guides) {
        if(g.spans.empty()||g.spans.size()>32||!(g.radius_m>=1e-7&&g.radius_m<=.01))bad("invalid guide");
        Vec3 root=groom::root_position(surface,g.root);
        // Degenerate source faces have no physical contact area.
        auto j=g.root.triangle*3;
        auto p0=surface.vertices.at(surface.indices.at(j)).position, p1=surface.vertices.at(surface.indices.at(j+1)).position,
             p2=surface.vertices.at(surface.indices.at(j+2)).position;
        if(length(cross(p1-p0,p2-p0))<1e-16)bad("degenerate root support");
        std::size_t fk=r.knots.size(),fv=r.mesh.vertices.size(),fi=r.mesh.indices.size();
        auto remaining=s.max_triangles-r.stats.triangles;
        if(remaining<s.sides)bad("triangle budget exceeded");
        auto max_segments=(remaining/s.sides+1)/2;
        Vec3 start=root;r.knots.push_back(root);
        for(const auto& span:g.spans){
            if(!valid(span.c1)||!valid(span.c2)||!valid(span.end))bad("nonfinite/oversized control");
            Curve q{start,root+span.c1,root+span.c2,root+span.end};
            split(q,0,s,r,fk+max_segments+1);start=q.d;
        }
        const auto nk=r.knots.size()-fk; auto pt=[&](std::size_t i){return r.knots[fk+i];};
        std::vector<double> arc(nk,0.);
        for(std::size_t i=1;i<nk;++i)arc[i]=arc[i-1]+length(pt(i)-pt(i-1));
        if(arc.back()<=g.radius_m)bad("guide shorter than root radius");
        Vec3 tangent=unit(pt(1)-pt(0)),axis=perp(tangent);
        unsigned stride=s.sides+1; // seam duplicate; t is UV-U, azimuth is UV-V.
        for(std::size_t i=0;i+1<nk;++i){
            Vec3 next=unit(pt(i+1)-pt(i));
            if(i)next=unit(next+unit(pt(i)-pt(i-1)));
            axis=transport(axis,tangent,next);tangent=next;
            auto ortho=cross(tangent,axis);
            double u=arc[i]/arc.back(),radius=g.radius_m*std::pow(1-u,.72);
            for(unsigned k=0;k<=s.sides;++k){
                double a=2*std::numbers::pi*(k%s.sides)/s.sides;
                auto n=axis*std::cos(a)+ortho*std::sin(a);
                r.mesh.vertices.push_back({pt(i)+n*radius,n,{u,double(k)/s.sides},Vec4{tangent.x,tangent.y,tangent.z,-1}});
            }
        }
        auto tip=static_cast<std::uint32_t>(r.mesh.vertices.size()); auto last=unit(pt(nk-1)-pt(nk-2));
        r.mesh.vertices.push_back({pt(nk-1),last,{1,.5},{}});
        for(std::size_t i=0;i+1<nk;++i)for(unsigned k=0;k<s.sides;++k){
            auto a=static_cast<std::uint32_t>(fv+i*stride+k);
            if(i+2==nk)r.mesh.indices.insert(r.mesh.indices.end(),{a,a+1,tip});
            else r.mesh.indices.insert(r.mesh.indices.end(),{a,a+1,a+stride,a+1,a+stride+1,a+stride});
        }
        r.strands.push_back({fv,fk,nk,fi,r.mesh.indices.size()-fi});
        r.stats.spans+=g.spans.size();r.stats.triangles=r.mesh.indices.size()/3;
        r.stats.max_root_gap_m=std::max(r.stats.max_root_gap_m,length(pt(0)-root));
    }
    r.stats.guides=guides.size();r.stats.knots=r.knots.size();
    r.stats.geometry_bytes=r.mesh.vertices.size()*sizeof(Vertex)+r.mesh.indices.size()*sizeof(std::uint32_t);
    r.stats.curve_payload_bytes=guides.size()*(sizeof(groom::Anchor)+sizeof(double))+r.stats.spans*sizeof(Span);
    return r;
}
namespace {
constexpr double pi=std::numbers::pi,ymin=-.033,ymax=.113;
constexpr unsigned nx=64,ny=56;
double width(double y){return .078*std::sqrt(1-std::pow((y-.014)/.116,2));}
double brow_y(double u){return .029+.007*std::sin(pi*u)-.003*u;}
double lid_y(double u){return .007+.002*u+.006*std::sin(pi*u);}
double skin(double x,double y){
    double root=std::sqrt(std::max(.035,1-std::pow(x/(1.06*width(y)),2)));
    double z=.043*root*std::sqrt(std::max(.16,1-std::pow((y-.012)/.125,2)));
    auto gauss=[](double u){return std::exp(-u*u);};
    z+=.012*gauss(x/.010)*gauss((y+.008)/.030);
    double u=std::clamp((std::abs(x)-.011)/.045,0.,1.);
    return z+.0025*gauss((std::abs(x)-.033)/.023)*gauss((y-brow_y(u))/.008);
}
Mesh mask(){
    Mesh m;m.name="original_sculpted_forehead_lid_and_brow_support";
    for(unsigned j=0;j<=ny;++j)for(unsigned i=0;i<=nx;++i){
        auto y=ymin+(ymax-ymin)*j/ny,x=width(y)*(2.*i/nx-1);
        auto dx=(skin(x+1e-6,y)-skin(x-1e-6,y))/2e-6,dy=(skin(x,y+1e-6)-skin(x,y-1e-6))/2e-6;
        m.vertices.push_back({{x,y,skin(x,y)},unit({-dx,-dy,1}),{double(i)/nx,double(j)/ny},{}});
    }
    for(unsigned j=0;j<ny;++j)for(unsigned i=0;i<nx;++i){
        auto a=j*(nx+1)+i;m.indices.insert(m.indices.end(),{a,a+1,a+nx+1,a+1,a+nx+2,a+nx+1});
    }
    return m;
}
groom::Anchor anchor_xy(double x,double y){
    auto v=(y-ymin)/(ymax-ymin)*ny;auto j=static_cast<unsigned>(std::floor(v));
    if(j>=ny)bad("fixture root outside y range");
    auto fy=v-j;
    double w0=width(ymin+(ymax-ymin)*j/ny),w1=width(ymin+(ymax-ymin)*(j+1)/ny);
    auto u=(x/((1-fy)*w0+fy*w1)+1)*nx*.5;
    if(!(u>=0 && u<nx))bad("fixture root outside x range");
    auto i=static_cast<unsigned>(u);auto tri=2*(j*nx+i);
    // Sloping rings make each face a trapezoid; solve x at this y on each triangle.
    auto left=(2.*i/nx-1)*((1-fy)*w0+fy*w1);
    double xb=(x-left)*nx/2;
    if(xb <= (1-fy)*w0)return {tri,{std::max(0.,1-fy-xb/w0),std::max(0.,xb/w0),fy}};
    double p=std::clamp((xb-(1-fy)*w0)/w1,0.,fy);
    return {tri+1,{1-fy,p,fy-p}};
}
Vec3 on(const Mesh& m,double x,double y){return groom::root_position(m,anchor_xy(x,y));}
struct Rand {
    std::uint32_t n{69438};
    double sample(){n=n*1664525u+1013904223u;return double(n>>8)/16777216.;}
};
void add(Scene& s,Mesh m,std::size_t mat){
    m.material=mat;auto i=s.meshes.size();
    s.nodes.push_back({m.name,-1,{}, {i}});s.meshes.push_back(std::move(m));
}
void recalc(Mesh& m){
    for(auto& v:m.vertices)v.normal={};
    for(std::size_t j=0;j<m.indices.size();j+=3){
        auto a=m.indices[j],b=m.indices[j+1],c=m.indices[j+2];
        auto n=cross(m.vertices[b].position-m.vertices[a].position,m.vertices[c].position-m.vertices[a].position);
        m.vertices[a].normal=m.vertices[a].normal+n;m.vertices[b].normal=m.vertices[b].normal+n;m.vertices[c].normal=m.vertices[c].normal+n;
    }
    for(auto& v:m.vertices)v.normal=unit(v.normal);
}
Vec3 eye_point(const Mesh& m,int sign,double u,double v){
    // u is from nasal to temporal canthus, v is -1 lower to +1 upper.
    auto x=sign*(.011+.045*u),s=std::sin(pi*u),y=.007+.002*u+(v>=0?.006:.0045)*s*v;
    auto p=on(m,x,y);p.z+=.00012+.003*s*(1-v*v);return p;
}
Mesh eye(const Mesh& m,int sign){
    Mesh e;e.name=sign>0?"right_eye_surface":"left_eye_surface";
    // Single tip at each canthus; no coincident zero-area grid rows.
    constexpr unsigned n=26,k=8;e.vertices.push_back({eye_point(m,sign,0,0)});
    for(unsigned i=1;i<n;++i)for(unsigned a=0;a<=k;++a)
        e.vertices.push_back({eye_point(m,sign,double(i)/n,2.*a/k-1)});
    auto id=[](unsigned i,unsigned a){return 1+(i-1)*(k+1)+a;};
    auto end=static_cast<unsigned>(e.vertices.size());e.vertices.push_back({eye_point(m,sign,1,0)});
    auto tri=[&](unsigned a,unsigned b,unsigned c){if(sign<0)std::swap(b,c);e.indices.insert(e.indices.end(),{a,b,c});};
    for(unsigned a=0;a<k;++a){
        tri(0,id(1,a),id(1,a+1));
        for(unsigned i=1;i+1<n;++i){tri(id(i,a),id(i+1,a),id(i,a+1));tri(id(i,a+1),id(i+1,a),id(i+1,a+1));}
        tri(id(n-1,a),end,id(n-1,a+1));
    }
    recalc(e);return e;
}
Mesh iris(const Mesh& m,int sign,double scale,double offset){
    Mesh e;e.name=scale>.5?"iris":"pupil";
    auto point=[&](double dx,double dy){
        auto u=.49+dx*scale*.084;auto v=dy*scale*.82;
        auto p=eye_point(m,sign,u,v);p.z+=offset;return p;
    };
    // Follow the curvature of the underlying eye on concentric rings instead
    // of a single coarse fan that could dip below the sclera between samples.
    e.vertices.push_back({point(0,0)});constexpr unsigned n=32,rings=6;
    auto id=[](unsigned r,unsigned i){return 1+(r-1)*n+i%n;};
    auto tri=[&](unsigned a,unsigned b,unsigned c){if(sign<0)std::swap(b,c);e.indices.insert(e.indices.end(),{a,b,c});};
    for(unsigned r=1;r<=rings;++r){
        for(unsigned i=0;i<n;++i){double a=2*pi*i/n,k=double(r)/rings;
            e.vertices.push_back({point(k*std::cos(a),k*std::sin(a))});}
        for(unsigned i=0;i<n;++i){
            if(r==1)tri(0,id(r,i),id(r,i+1));
            else{tri(id(r-1,i),id(r,i),id(r,i+1));tri(id(r-1,i),id(r,i+1),id(r-1,i+1));}
        }
    }
    recalc(e);return e;
}
std::array<std::vector<Guide>,3> make_guides(const Mesh& m){
    std::array<std::vector<Guide>,3> g;Rand random;
    for(int sign:{-1,1}){
        // Radial part, distinct part-width and clustered temple locks. Within
        // each family, tips gravitate toward a common swept trajectory.
        for(unsigned row=0;row<14;++row)for(unsigned lane=0;lane<20;++lane)for(unsigned child=0;child<3;++child){
            double u=(lane+(child+.1+.8*random.sample())/3)/20.;
            double v=(row+random.sample())/14.;
            double y=.064+.034*v+.009*std::sin(pi*u)-.027*u*u, x=sign*(.00065+u*.90*width(y));
            auto a=anchor_xy(x,y);bool fly=(row*20*3+lane*3+child)%51==4;
            auto root=groom::root_position(m,a);
            // Continue over the original curved surface, lifting off near the silhouette.
            double lx=sign*(.022+.015*(1-u)+.012*v),ly=(.018+.008*v)*(1-u)-(.022+.010*v)*u;
            double lock=(double(lane)+.5)/20.-u;
            auto sample=[&](double t,double h){
                double X=x+lx*t+sign*.036*lock*t,Y=y+ly*t-.013*u*t*t;
                double Z=skin(std::clamp(X,-width(Y)*.995,width(Y)*.995),Y)+h;
                return Vec3{X-root.x,Y-root.y,Z-root.z};
            };
            // cubic controls follow the skin; lift prevents strands tunnelling through convex scalp.
            double k=fly?2.8:1.;g[0].push_back({a,{{sample(.28,.0052*k),sample(.76,.0065*k),sample(1,.0026*k)}},
                                           (.000125+.00006*random.sample())*(fly?.8:1.)});
        }
        for(unsigned i=0;i<95;++i){
            double u=(i+random.sample()*.65)/95.,h=random.sample()-.5;
            double x=sign*(.011+.045*u),y=brow_y(u)+h*(.0047-.002*u);
            auto a=anchor_xy(x,y);
            auto root=groom::root_position(m,a);double d=.0032+.0043*random.sample(),rise=.004*(1-u)-.001*u;
            auto off=[&](double t,double lift){auto p=on(m,x+sign*d*t,y+rise*t);p.z+=lift;return p-root;};
            g[1].push_back({a,{{off(.19,.0012),off(.68,.0017),off(1,.00045)}},.00013+.00009*random.sample()});
        }
        for(unsigned i=0;i<44;++i){
            double u=.023+.95*(i+.55*random.sample())/44.;
            double x=sign*(.011+.045*u), y=lid_y(u);
            double len=.004+.0054*std::sin(pi*u*.86), sweep=sign*(.0006+.0035*u);
            g[2].push_back({anchor_xy(x,y),{{{sweep*.08,.0003,len*.45},{sweep*.5,len*.42,len*.88},{sweep,len*.86,len*.80}}},
                                    .00010+.000045*random.sample()});
        }
    }
    return g;
}
}
Scene demo_scene(bool fine,std::array<Stats,3>* stats){
    Scene s;
    auto mat=[&](const char* name,Vec3 color,double roughness){
        Material m;m.name=name;m.base_color=color;m.roughness=roughness;s.materials.push_back(m);
    };
    mat("skin_support",{.52,.31,.235},.62);mat("scalp_fibers",{.054,.024,.014},.42);
    mat("brows",{.078,.033,.018},.56);mat("lashes",{.018,.012,.009},.48);
    mat("sclera",{.72,.65,.56},.32);mat("hazel_iris",{.10,.067,.036},.38);mat("pupil",{.007,.005,.004},.25);
    for(auto i:{1u,2u,3u})s.materials[i].anisotropy=.6;
    auto support=mask();auto gs=make_guides(support);
    add(s,support,0);
    for(auto sign:{-1,1}){add(s,eye(support,sign),4);add(s,iris(support,sign,1,.00026),5);add(s,iris(support,sign,.44,.00043),6);}
    const char* names[]={"parted_scalp_clumps_and_flyaways","combed_brow_fibers","curled_upper_lashes"};
    for(unsigned i=0;i<3;++i){Settings cfg;cfg.sides=fine?4:3;
        cfg.tolerance_m=(i==0?.00022:.000032)*(fine?1.:5.);
        auto r=tessellate(support,gs[i],cfg);
        if(stats)(*stats)[i]=r.stats;
        r.mesh.name=names[i];add(s,std::move(r.mesh),i+1);
    }
    s.camera={{.0,.041,.287},{0,.038,.01},{0,1,0},38};
    s.light={{.50,-.65,-.68},{1,.91,.81},3};
    return s;
}
}
