#include "meshyni/reference_fit.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace meshyni::ref {
namespace {
using V4=std::array<double,4>;
using M4=std::array<V4,4>;
void need(bool b,const char* message){ if(!b)throw std::invalid_argument(message); }
bool bounded(double x, double limit=1e9){ return std::isfinite(x)&&std::abs(x)<=limit; }
bool valid(Vec3 v){return bounded(v.x)&&bounded(v.y)&&bounded(v.z);}
Vec3 unit(Vec3 p){double l=std::sqrt(dot(p,p)); need(l>1e-12,"undefined reference camera axis"); return p*(1/l);}
void check(const Similarity& s){need(bounded(s.scale,1e6)&&s.scale>0&&valid(s.translation),"invalid reference similarity");}
Vec3 applied(const Similarity& s, Vec3 p){return p*s.scale+s.translation;}
struct Frame { CalibratedCamera cam; Vec3 right,up,forward; };
std::size_t pixels(int w,int h){
    need(w>0&&h>0&&w<=8192&&h<=8192&&std::size_t(w)*h<=16777216,"invalid/reference image exceeds 16 MP");
    return std::size_t(w)*h;
}
Frame frame(const CalibratedCamera& c){
    pixels(c.width,c.height);
    need(valid(c.pose.position)&&valid(c.pose.target)&&valid(c.pose.up)&&bounded(c.fx)&&bounded(c.fy)&&
         c.fx>0&&c.fy>0&&bounded(c.cx)&&bounded(c.cy)&&bounded(c.near_m)&&bounded(c.far_m)&&c.near_m>=1e-9&&
         c.far_m>c.near_m,"invalid calibrated camera");
    need(c.projection==Projection::perspective||c.projection==Projection::orthographic,"unsupported projection");
    auto z=unit(c.pose.target-c.pose.position), x=unit(cross(z,unit(c.pose.up)));
    return {c,x,unit(cross(x,z)),z};
}
Vec3 eye(const Frame& f,Vec3 w){auto d=w-f.cam.pose.position;return {dot(d,f.right),dot(d,f.up),dot(d,f.forward)};}
Vec2 project_eye(const Frame& f,Vec3 p){
    auto& c=f.cam; double k=c.projection==Projection::perspective?1.0/p.z:1.0;
    return {c.cx+c.fx*p.x*k,c.cy-c.fy*p.y*k};
}
bool slab(const Frame& f,Vec3 p){return p.z>=f.cam.near_m&&p.z<=f.cam.far_m;}
std::vector<Frame> inputs(const std::vector<Vec3>& pts,const std::vector<CalibratedCamera>& cams,const std::vector<Observation>& obs){
    need(!cams.empty()&&cams.size()<=64&&pts.size()<=100000&&obs.size()<=100000,"reference input budget exceeded or missing cameras");
    for(auto p:pts)need(valid(p),"invalid reference point");
    std::vector<Frame> fs; for(const auto& c:cams) fs.push_back(frame(c));
    std::vector<int> role(cams.size(),0);
    for(const auto& o:obs){
        need(o.point<pts.size()&&o.camera<cams.size()&&bounded(o.weight,1e6)&&o.weight>=0,"invalid reference observation");
        if(o.weight==0)continue;
        need(bounded(o.pixel.x)&&bounded(o.pixel.y),"invalid observed pixel");
        auto r=o.held_out?2:1;
        need(!role[o.camera]||role[o.camera]==r,"a held-out camera cannot also contribute training observations");
        role[o.camera]=r;
    }
    return fs;
}
using Points=std::vector<Vec3>; using Frames=std::vector<Frame>; using Obs=std::vector<Observation>;
Measurement measure(const Points& pts,const Frames& fs,const Obs& obs,const Similarity& s){
    Measurement e;
    for(const auto& o:obs){
        Residual r{o.point,o.camera,o.held_out,{},{}};
        auto& m=o.held_out?e.held_out:e.training;
        const auto& f=fs[o.camera]; auto p=eye(f,applied(s,pts[o.point]));
        if(o.weight>0&&slab(f,p)){
            auto q=project_eye(f,p); double dx=q.x-o.pixel.x,dy=q.y-o.pixel.y;
            double k=f.cam.projection==Projection::perspective?p.z:1;
            r.pixels=std::hypot(dx,dy); r.plane_mm=1000*k*std::hypot(dx/f.cam.fx,dy/f.cam.fy);
            m.weight_sum+=o.weight;m.rms_px+=o.weight*(*r.pixels)*(*r.pixels);++m.used;
        }else ++m.excluded;
        e.per_observation.push_back(r);
    }
    for(auto m:{&e.training,&e.held_out})m->rms_px=m->used?std::sqrt(m->rms_px/m->weight_sum):std::numeric_limits<double>::quiet_NaN();
    return e;
}
V4 to4(const Similarity& s){return {s.scale,s.translation.x,s.translation.y,s.translation.z};}
Similarity from4(const V4& v){return {v[0],{v[1],v[2],v[3]}};}
double normal(const Points& pts,const Frames& fs,const Obs& obs,const V4& v,M4* h,V4* g){
    double sum=0; auto s=from4(v);
    for(const auto& o:obs){
        if(!o.weight||o.held_out)continue;
        Vec3 p=pts[o.point]; const auto& f=fs[o.camera]; Vec3 q=eye(f,applied(s,p));
        if(!slab(f,q))return std::numeric_limits<double>::infinity();
        auto uv=project_eye(f,q); double ex=uv.x-o.pixel.x,ey=uv.y-o.pixel.y;
        sum+=o.weight*(ex*ex+ey*ey);
        if(!h)continue;
        Vec3 du=f.right*f.cam.fx,dv=f.up*(-f.cam.fy);
        if(f.cam.projection==Projection::perspective){
            du=(f.right-f.forward*(q.x/q.z))*(f.cam.fx/q.z);
            dv=(f.up-f.forward*(q.y/q.z))*(-f.cam.fy/q.z);
        }
        V4 a{dot(du,p),du.x,du.y,du.z},b{dot(dv,p),dv.x,dv.y,dv.z};
        for(int i=0;i<4;++i){
            (*g)[i]+=o.weight*(a[i]*ex+b[i]*ey);
            for(int j=0;j<4;++j)(*h)[i][j]+=o.weight*(a[i]*a[j]+b[i]*b[j]);
        }
    }
    return sum;
}
// Column scaling followed by pivoting exposes unobservable parameter combinations irrespective of physical units.
V4 solve(M4 h,V4 g){
    V4 d{},y{},v{};
    for(int i=0;i<4;++i){need(h[i][i]>0,"unobservable fit parameter");d[i]=std::sqrt(h[i][i]);}
    for(int i=0;i<4;++i){g[i]/=d[i];for(int j=0;j<4;++j)h[i][j]/=d[i]*d[j];}
    for(int k=0;k<4;++k){
        int pivot=k;for(int i=k+1;i<4;++i)if(std::abs(h[i][k])>std::abs(h[pivot][k]))pivot=i;
        need(std::abs(h[pivot][k])>1e-11,"degenerate reference fit; use distinct non-collinear landmarks and another calibrated view");
        std::swap(h[k],h[pivot]);std::swap(g[k],g[pivot]);
        for(int i=k+1;i<4;++i){
            double t=h[i][k]/h[k][k];
            for(int j=k;j<4;++j)h[i][j]-=t*h[k][j];
            g[i]-=t*g[k];
        }
    }
    for(int i=3;i>=0;--i){y[i]=g[i];for(int j=i+1;j<4;++j)y[i]-=h[i][j]*y[j];y[i]/=h[i][i];v[i]=y[i]/d[i];}
    return v;
}
void checkmesh(const Mesh& m){
    need(m.indices.size()%3==0&&m.indices.size()/3<=250000&&m.vertices.size()<=1000000,"invalid triangle mesh or reference budget exceeded");
    for(const auto& v:m.vertices)need(valid(v.position),"invalid mesh vertex");
    for(auto i:m.indices)need(i<m.vertices.size(),"invalid reference mesh index");
}
std::vector<Vec3> clip_z(const std::vector<Vec3>& poly,double z,bool greater){
    std::vector<Vec3> out;if(poly.empty())return out;
    Vec3 a=poly.back();bool ai=greater?a.z>=z:a.z<=z;
    for(Vec3 b:poly){bool bi=greater?b.z>=z:b.z<=z;
        if(ai!=bi){double t=(z-a.z)/(b.z-a.z);auto v=a+(b-a)*t;v.z=z;out.push_back(v);}
        if(bi)out.push_back(b);
        a=b;ai=bi;
    }
    return out;
}
double edge(Vec2 a,Vec2 b,Vec2 p){return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);}
void raster(Mask& m,Vec2 a,Vec2 b,Vec2 c,std::uint64_t& budget){
    double area=edge(a,b,c);if(std::abs(area)<1e-14)return;
    if(area<0)std::swap(b,c);
    int x0=int(std::clamp(std::ceil(std::min({a.x,b.x,c.x})-.5),0.,double(m.width))),
        y0=int(std::clamp(std::ceil(std::min({a.y,b.y,c.y})-.5),0.,double(m.height))),
        x1=int(std::clamp(std::floor(std::max({a.x,b.x,c.x})-.5),-1.,double(m.width-1))),
        y1=int(std::clamp(std::floor(std::max({a.y,b.y,c.y})-.5),-1.,double(m.height-1)));
    if(x1<x0||y1<y0)return;
    budget+=std::uint64_t(x1-x0+1)*(y1-y0+1);need(budget<=100000000,"silhouette raster exceeds 100M pixel tests");
    for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
        Vec2 p{x+.5,y+.5};if(edge(a,b,p)>=0&&edge(b,c,p)>=0&&edge(c,a,p)>=0)m.pixels[std::size_t(y)*m.width+x]=1;
    }
}
double seg2(Vec3 p,Vec3 a,Vec3 b){Vec3 e=b-a;double n=dot(e,e),t=n>0?std::clamp(dot(p-a,e)/n,0.,1.):0;Vec3 q=p-(a+e*t);return dot(q,q);}
double tri2(Vec3 p,Vec3 a,Vec3 b,Vec3 c){
    Vec3 ab=b-a,ac=c-a,n=cross(ab,ac);double n2=dot(n,n);
    if(n2>0){
        auto d=p-a;double u=dot(cross(d,ac),n)/n2,v=dot(cross(ab,d),n)/n2;
        if(u>=0&&v>=0&&u+v<=1){double h=dot(d,n);return h*h/n2;}
    }
    return std::min({seg2(p,a,b),seg2(p,b,c),seg2(p,c,a)});
}
}
Vec3 apply(const Similarity& s,Vec3 p){check(s);need(valid(p),"invalid point");return applied(s,p);}
std::optional<Projected> project(const CalibratedCamera& c,Vec3 w){
    auto f=frame(c);need(valid(w),"invalid projection point");auto p=eye(f,w);if(!slab(f,p))return {};return Projected{project_eye(f,p),p.z};
}
Measurement measure_landmarks(const Points& p,const std::vector<CalibratedCamera>& c,const Obs& o,const Similarity& s){
    check(s);return measure(p,inputs(p,c,o),o,s);
}
FitResult fit_similarity(const Points& pts,const std::vector<CalibratedCamera>& cams,const Obs& obs,const FitOptions& o){
    auto fs=inputs(pts,cams,obs); check(o.initial);check({o.min_scale,o.min_translation});check({o.max_scale,o.max_translation});
    need(o.max_iterations>0&&o.max_iterations<=100,"reference iteration budget 1..100");
    V4 v=to4(o.initial),lo=to4({o.min_scale,o.min_translation}),hi=to4({o.max_scale,o.max_translation});
    for(int i=0;i<4;++i)need(lo[i]<hi[i]&&lo[i]<=v[i]&&v[i]<=hi[i],"invalid fit bounds or initial transform");
    unsigned it=0;bool done=false;
    for(;it<o.max_iterations&&!done;++it){
        M4 h{};V4 g{};double sse=normal(pts,fs,obs,v,&h,&g);
        need(std::isfinite(sse),"training point clipped or non-finite; provide a visible initial transform");
        // Require the unregularized design to be observable even if the user supplies an exact initial guess.
        auto dir=solve(h,g);bool active=false;
        for(int i=0;i<4;++i)if((v[i]<=lo[i]&&g[i]>0)||(v[i]>=hi[i]&&g[i]<0)){
            for(int j=0;j<4;++j)h[i][j]=h[j][i]=0;
            h[i][i]=1;g[i]=0;active=true;
        }
        if(active)dir=solve(h,g);
        auto try_step=[&](const V4& d){
            for(double a=1.;a>=1./65536;a*=.5){
                V4 n{};double step=0;
                for(int i=0;i<4;++i){n[i]=std::clamp(v[i]-a*d[i],lo[i],hi[i]);step=std::max(step,std::abs(n[i]-v[i])/(1+std::abs(v[i])));}
                if(step<1e-13){if(a==1)done=true;return false;}
                if(normal(pts,fs,obs,n,nullptr,nullptr)<sse){v=n;return true;}
            }return false;
        };
        if(!try_step(dir)&&!done){V4 gradient{};for(int i=0;i<4;++i)gradient[i]=g[i]/h[i][i];
            if(!try_step(gradient))break;
        }
    }
    return {from4(v),measure(pts,fs,obs,from4(v)),it,done};
}
ShapeFit fit_shape(const Points& base,const Points& delta,const std::vector<CalibratedCamera>& cams,
                   const Obs& obs,const ShapeOptions& o){
    const auto fs=inputs(base,cams,obs);
    need(base.size()==delta.size()&&bounded(o.minimum,1e6)&&bounded(o.maximum,1e6)&&
         o.minimum<o.maximum&&o.initial>=o.minimum&&o.initial<=o.maximum&&
         o.max_iterations>0&&o.max_iterations<=100,"invalid shape basis/bounds/iteration budget");
    for(std::size_t i=0;i<base.size();++i)need(valid(delta[i])&&valid(base[i]+delta[i]*o.minimum)&&
         valid(base[i]+delta[i]*o.maximum),"displacement range exceeds coordinate bounds");
    auto objective=[&](double t,double* h,double* g){
        double sum=0;
        for(const auto& x:obs){
            if(x.held_out||x.weight==0)continue;
            const auto& f=fs[x.camera];auto d=delta[x.point],q=eye(f,base[x.point]+d*t);
            if(!slab(f,q))return std::numeric_limits<double>::infinity();
            auto uv=project_eye(f,q);double ex=uv.x-x.pixel.x,ey=uv.y-x.pixel.y;
            sum+=x.weight*(ex*ex+ey*ey);
            if(h){
                double dx=dot(d,f.right),dy=dot(d,f.up);
                if(f.cam.projection==Projection::perspective){
                    double dz=dot(d,f.forward);
                    dx=(dx-(q.x/q.z)*dz)/q.z;dy=(dy-(q.y/q.z)*dz)/q.z;
                }
                dx*=f.cam.fx;dy*=-f.cam.fy;
                *h+=x.weight*(dx*dx+dy*dy);*g+=x.weight*(dx*ex+dy*ey);
            }
        }
        return sum;
    };
    double t=o.initial;unsigned it=0;bool done=false;
    for(;it<o.max_iterations&&!done;++it){
        double h=0,g=0,sse=objective(t,&h,&g);
        need(std::isfinite(sse),"clipped training landmark in shape fit");
        need(h>1e-18&&std::isfinite(h)&&std::isfinite(g),"shape basis has no measurable motion in training data");
        double step=std::clamp(t-g/h,o.minimum,o.maximum)-t;
        if(std::abs(step)<=1e-13*(1+std::abs(t))){done=true;continue;}
        bool advanced=false;
        for(double a=1;a>=1./65536;a*=.5){
            const double n=t+a*step;
            if(objective(n,nullptr,nullptr)<sse){t=n;advanced=true;break;}
        }
        if(!advanced)break;
    }
    ShapeFit r{};r.coefficient=t;r.iterations=it;r.converged=done;r.positions.reserve(base.size());
    for(std::size_t i=0;i<base.size();++i)r.positions.push_back(base[i]+delta[i]*t);
    r.errors=measure(r.positions,fs,obs,{});return r;
}
Mask rasterize_silhouette(const Mesh& m,const CalibratedCamera& c,const Similarity& s){
    check(s);checkmesh(m);auto f=frame(c);Mask out{c.width,c.height,std::vector<std::uint8_t>(pixels(c.width,c.height))};
    std::vector<Vec3> v; v.reserve(m.vertices.size());for(const auto& a:m.vertices)v.push_back(eye(f,applied(s,a.position)));
    std::uint64_t budget=0;
    for(std::size_t i=0;i<m.indices.size();i+=3){
        auto a=v[m.indices[i]],b=v[m.indices[i+1]],d=v[m.indices[i+2]];
        if(slab(f,a)&&slab(f,b)&&slab(f,d)){
            raster(out,project_eye(f,a),project_eye(f,b),project_eye(f,d),budget);continue;
        }
        auto p=clip_z(clip_z({a,b,d},c.near_m,true),c.far_m,false);
        for(std::size_t j=1;j+1<p.size();++j)raster(out,project_eye(f,p[0]),project_eye(f,p[j]),project_eye(f,p[j+1]),budget);
    }
    return out;
}
std::optional<double> silhouette_iou(const Mask& a,const Mask& b){
    auto n=pixels(a.width,a.height);
    need(a.width==b.width&&a.height==b.height&&a.pixels.size()==n&&b.pixels.size()==n,"reference mask shapes differ");
    std::size_t both=0,either=0;for(std::size_t i=0;i<n;++i){bool x=a.pixels[i]!=0,y=b.pixels[i]!=0;both+=x&&y;either+=x||y;}
    if(!either)return {};
    return double(both)/either;
}
std::vector<double> point_surface_mm(const Points& q,const Mesh& m,const Similarity& s){
    check(s);checkmesh(m);auto t=m.indices.size()/3;
    need(t>0&&q.size()<=100000&&q.size()<=2000000/t,"missing reference geometry or oracle exceeds 2M point-triangle pairs");
    std::vector<Vec3> v;for(const auto& a:m.vertices)v.push_back(applied(s,a.position));
    std::vector<double> out;out.reserve(q.size());for(auto p:q){
        need(valid(p),"invalid oracle query");double best=std::numeric_limits<double>::infinity();
        for(std::size_t i=0;i<m.indices.size();i+=3)best=std::min(best,tri2(p,v[m.indices[i]],v[m.indices[i+1]],v[m.indices[i+2]]));
        out.push_back(1000*std::sqrt(best));
    }return out;
}
}
