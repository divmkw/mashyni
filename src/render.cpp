#include "meshyni/render.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace meshyni {
namespace {
constexpr double near_z = 0.001;
using Pixel = std::array<unsigned char,3>;
constexpr Pixel background{20,26,36};
constexpr std::size_t max_pixels = 4u*1024u*1024u;
constexpr std::uint64_t max_candidates = 350'000'000;
[[noreturn]] void fail(const char* s) { throw std::runtime_error(s); }
double magnitude(Vec3 a) {return std::max({std::abs(a.x),std::abs(a.y),std::abs(a.z)});}
Vec3 unit(Vec3 a) {
    const double s=magnitude(a);
    if(!std::isfinite(s)) fail("render: invalid vector");
    if(s==0) return {};
    a={a.x/s,a.y/s,a.z/s};
    return a*(1/std::sqrt(dot(a,a)));
}
void checked(Vec3 a) {
    // Survey/astronomical scenes must rebase for this metre-space preview.
    if(!(std::abs(a.x)<=1e50 && std::abs(a.y)<=1e50 && std::abs(a.z)<=1e50))
        fail("render: geometry outside reference numeric range");
}
// Cofactor columns, scaled by sign(det), give the inverse transpose up to a
// positive common factor. Singular transforms use a geometric face normal.
struct Normals {
    Vec3 x,y,z; double sign{};
    explicit Normals(const Mat4& m) {
        Vec3 a=transform_vector(m,{1,0,0}), b=transform_vector(m,{0,1,0}), c=transform_vector(m,{0,0,1});
        checked(a); checked(b); checked(c);
        x=cross(b,c); y=cross(c,a); z=cross(a,b);
        const double det=dot(a,x);
        sign=(det>0)-(det<0);
    }
    Vec3 apply(Vec3 n, Vec3 fallback) const {
        n=unit(n);
        if(sign==0 || magnitude(n)==0) return fallback;
        auto out=unit((x*n.x+y*n.y+z*n.z)*sign);
        return magnitude(out)==0 ? fallback : out;
    }
};
struct EyeVertex {Vec3 p, n;};
using Polygon=std::array<EyeVertex,12>; // triangle clipped by five halfplanes has at most 8 corners
int clip(Polygon& poly,int size,Vec3 plane,double offset=0) {
    if(!size) return 0;
    Polygon next{}; int count=0;
    EyeVertex a=poly[size-1]; double da=dot(a.p,plane)+offset;
    for(int i=0;i<size;++i) {
        auto b=poly[i]; double db=dot(b.p,plane)+offset;
        if((da<0 && db>0)||(da>0 && db<0)) {
            double t=da/(da-db);
            EyeVertex hit{a.p*(1-t)+b.p*t,a.n*(1-t)+b.n*t};
            if(offset!=0) hit.p.z=near_z; // do not lose the 1 mm plane to cancellation
            next[count++]=hit;
        }
        if(db>=0) next[count++]=b;
        a=b; da=db;
    }
    poly=next;
    return count;
}
struct Projected {double x,y,iz; Vec3 normal_z;};
double edge(const Projected& a,const Projected& b,double x,double y) {
    return (b.x-a.x)*(y-a.y)-(b.y-a.y)*(x-a.x);
}
unsigned char srgb(double linear) {
    linear=std::clamp(linear,0.,1.);
    double value=linear<=0.0031308?12.92*linear:1.055*std::pow(linear,1./2.4)-0.055;
    return static_cast<unsigned char>(std::lround(std::clamp(value,0.,1.)*255));
}
struct Frame {
    int width,height; double tan_x,tan_y;
    Vec3 toward_light; const Light& light;
    const std::vector<NamedLight>& extras; std::array<Vec3,max_additional_lights> extra_directions{};
    std::vector<Pixel> rgb;
    std::vector<double> inverse_depth;
    std::uint64_t candidates{};
    Projected project(const EyeVertex& v) const {
        double iz=1/v.p.z;
        return {std::clamp(.5+.5*(v.p.x*iz/tan_x),0.,1.)*width,
                std::clamp(.5-.5*(v.p.y*iz/tan_y),0.,1.)*height,iz,v.n*iz};
    }
    void raster(Projected a,Projected b,Projected c,Vec3 base) {
        double area=edge(a,b,c.x,c.y);
        if(std::abs(area)<1e-13) return;
        if(area<0) {std::swap(b,c); area=-area;}
        int x0=std::max(0,int(std::ceil(std::min({a.x,b.x,c.x})-.5)));
        int y0=std::max(0,int(std::ceil(std::min({a.y,b.y,c.y})-.5)));
        int x1=std::min(width-1,int(std::floor(std::max({a.x,b.x,c.x})-.5)));
        int y1=std::min(height-1,int(std::floor(std::max({a.y,b.y,c.y})-.5)));
        if(x1<x0 || y1<y0) return;
        candidates+=static_cast<std::uint64_t>(x1-x0+1)*(y1-y0+1);
        if(candidates>max_candidates) fail("render: CPU preview work budget exceeded");
        for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
            double w0=edge(b,c,x+.5,y+.5),w1=edge(c,a,x+.5,y+.5),w2=edge(a,b,x+.5,y+.5);
            if(w0<0 || w1<0 || w2<0) continue;
            w0/=area; w1/=area; w2/=area;
            double iz=w0*a.iz+w1*b.iz+w2*c.iz;
            std::size_t idx=static_cast<std::size_t>(y)*width+x;
            if(iz<=inverse_depth[idx]) continue;
            inverse_depth[idx]=iz;
            auto n=unit(a.normal_z*w0+b.normal_z*w1+c.normal_z*w2);
            double lambert=std::max(0.,dot(n,toward_light));
            if(!extras.empty()) {
                Vec3 incident{.12,.12,.12};
                auto add=[&](const Light& l,double cosine) {
                    // Avoid 0 * inf in extreme but valid legacy preview HDR scenes.
                    if(cosine<=0 || l.intensity==0) return;
                    incident=incident+l.color*(cosine*l.intensity);
                };
                add(light,lambert);
                for(std::size_t j=0;j<extras.size();++j) add(extras[j].light,std::max(0.,dot(n,extra_directions[j])));
                auto ch=[](double v,double i){return srgb(v==0 ? 0.:v*i);};
                rgb[idx]={ch(base.x,incident.x),ch(base.y,incident.y),ch(base.z,incident.z)};
                continue;
            }
            auto channel=[&](double albedo,double light_color) {
                if(albedo==0 || light_color==0 || lambert==0) return srgb(albedo*.12);
                return srgb(albedo*(.12+lambert*light.intensity*light_color));
            };
            rgb[idx]={channel(base.x,light.color.x),channel(base.y,light.color.y),channel(base.z,light.color.z)};
        }
    }
};
} // namespace

void render_ppm(const Scene& scene,const std::filesystem::path& path,const RenderSettings& settings) {
    if(!settings.width || !settings.height || settings.width>4096 || settings.height>4096 ||
       static_cast<std::uint64_t>(settings.width)*settings.height>max_pixels) fail("render: invalid dimensions");
    if(path.extension()!=".ppm") fail("render: output needs a .ppm extension");
    auto type=std::filesystem::symlink_status(path).type();
    if(type!=std::filesystem::file_type::not_found && type!=std::filesystem::file_type::regular)
        fail("render: output must be a regular file");
    validate_scene(scene);
    auto worlds=world_transforms(scene);
    const auto& camera=scene.camera;
    Vec3 forward=unit(camera.target-camera.position), right=unit(cross(forward,unit(camera.up))), up=cross(right,forward);
    double ty=std::tan(camera.fov_y_degrees*(std::numbers::pi/360.)),tx=ty*settings.width/settings.height;
    if(!(ty>=1e-12 && tx>=1e-12 && ty<=1e18 && tx<=1e18)) fail("render: unsupported field of view");
    std::size_t pixels=std::size_t(settings.width)*settings.height;
    Frame f{int(settings.width),int(settings.height),tx,ty,unit(scene.light.direction)*-1,scene.light,scene.additional_lights,{},
            std::vector<Pixel>(pixels,background),std::vector<double>(pixels,0)};
    if(!scene.additional_lights.empty()&&scene.light.angular_radius_degrees!=0.)
        fail("multi-light preview supports hard directional emitters only; use path tracing for angular lights");
    for(std::size_t j=0;j<scene.additional_lights.size();++j) {
        const auto& e=scene.additional_lights[j].light;
        if(e.angular_radius_degrees!=0.)fail("multi-light preview supports hard directional emitters only; use path tracing for angular lights");
        f.extra_directions[j]=unit(e.direction)*-1;
    }
    std::size_t triangles=0;
    for(std::size_t ni=0;ni<scene.nodes.size();++ni) {
        const auto& world=worlds[ni]; Normals normals(world);
        for(auto mesh_id:scene.nodes[ni].meshes) {
            const auto& mesh=scene.meshes[mesh_id]; auto base=scene.materials[mesh.material].base_color;
            auto ntri=mesh.indices.size()/3;
            if(ntri>3'000'000-triangles) fail("render: triangle instance budget exceeded");
            triangles+=ntri;
            for(std::size_t i=0;i<mesh.indices.size();i+=3) {
                Polygon poly{}; Vec3 pos[3],ns[3];
                for(int j=0;j<3;++j) {
                    const auto& v=mesh.vertices[mesh.indices[i+j]];
                    pos[j]=transform_point(world,v.position); checked(pos[j]); ns[j]=v.normal;
                }
                auto face=unit(cross(pos[1]-pos[0],pos[2]-pos[0]));
                if(magnitude(face)==0) continue;
                for(int j=0;j<3;++j) {
                    auto delta=pos[j]-camera.position; checked(delta);
                    poly[j]={{dot(delta,right),dot(delta,up),dot(delta,forward)},normals.apply(ns[j],face)};
                }
                int n=clip(poly,3,{0,0,1},-near_z);
                n=clip(poly,n,{1,0,tx}); n=clip(poly,n,{-1,0,tx});
                n=clip(poly,n,{0,1,ty}); n=clip(poly,n,{0,-1,ty});
                for(int j=1;j+1<n;++j) f.raster(f.project(poly[0]),f.project(poly[j]),f.project(poly[j+1]),base);
            }
        }
    }
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    if(!out) fail("render: could not open PPM output");
    out<<"P6\n"<<settings.width<<" "<<settings.height<<"\n255\n";
    static_assert(sizeof(Pixel)==3);
    out.write(reinterpret_cast<const char*>(f.rgb.data()),static_cast<std::streamsize>(pixels*3));
    out.close(); if(!out) fail("render: PPM write failed");
}
} // namespace meshyni
