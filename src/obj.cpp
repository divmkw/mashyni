#include "meshyni/obj.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace meshyni {
namespace {
namespace fs = std::filesystem;
using Words = std::vector<std::string>;
using Index = std::size_t;
constexpr Index max_bytes = 32 * 1024 * 1024, max_vertices = 500000,
                max_indices = 1500000, max_objects = 8192, max_materials = 4096;
constexpr Index max_face = 128, none = std::numeric_limits<Index>::max();
[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }
void need(bool test, const std::string& msg) { if (!test) fail(msg); }

template<class F> void read_lines(const fs::path& path, Index& budget, F process) {
    std::error_code ec;
    need(fs::is_regular_file(path,ec) && !ec, "not a regular file: " + path.string());
    auto n=fs::file_size(path,ec);
    need(!ec && n<=budget,"asset exceeds combined 32 MiB budget: " + path.string());
    std::ifstream f(path,std::ios::binary);
    need(f.is_open(),"cannot open: " + path.string());
    // Constrain allocation even if the file grows during the read.
    std::string text(static_cast<Index>(n),'\0');
    if(n) f.read(text.data(),static_cast<std::streamsize>(n));
    need(static_cast<Index>(f.gcount())==n && f.peek()==std::char_traits<char>::eof(),
         "file changed or read failed: " + path.string());
    budget-=static_cast<Index>(n);
    std::istringstream lines(std::move(text)); std::string line; Index number=0;
    while(std::getline(lines,line)) {
        ++number;
        try {
            need(line.size()<=16384 && line.find('\0')==line.npos, "invalid or overlong line");
            if(auto i=line.find('#'); i!=line.npos) line.resize(i);
            std::istringstream fields(line); Words w;
            for(std::string t; fields>>t;) { need(w.size()<=max_face+1,"too many fields"); w.push_back(std::move(t)); }
            if(!w.empty()) process(w);
        } catch(const std::exception& e) { fail(path.string()+":"+std::to_string(number)+": "+e.what()); }
    }
}
double num(const std::string& s) {
    double d{}; const char* first=s.data()+(s.starts_with('+')?1:0);
    need(first != s.data()+s.size() && (*first!='-' || first==s.data()), "invalid number: "+s);
    auto [end,err]=std::from_chars(first,s.data()+s.size(),d);
    need(err==std::errc{} && end==s.data()+s.size() && std::isfinite(d), "invalid number: "+s);
    return d;
}
void count(const Words& w,Index lo,Index hi) { need(w.size()>=lo && w.size()<=hi, "wrong number of fields for "+w[0]); }
double unit(const std::string& s) { double v=num(s); need(v>=0&&v<=1,"expected value in [0,1]"); return v; }
Vec3 norm(Vec3 v) { auto l=std::hypot(v.x,v.y,v.z); need(l>0 && std::isfinite(l),"zero or unrepresentable normal"); return {v.x/l,v.y/l,v.z/l}; }
std::string joined(const Words& w) {
    need(w.size()>=2,"missing name"); std::string s=w[1];
    for(Index i=2;i<w.size();++i) s+=" "+w[i];
    need(s.size()<=512,"name too long"); return s;
}
fs::path local_asset(const fs::path& root,const fs::path& base,const std::string& name) {
    fs::path p(name);
    need(!name.empty() && !p.is_absolute() && !p.has_root_name() &&
         name.find(':')==name.npos && name.find('\\')==name.npos && name[0]!='-',
         "expected plain relative resource path");
    // Also disallow traversal components in paths that would resolve inside.
    for(const auto& part:p) need(part!="..","parent traversal in resource path");
    auto abs=fs::weakly_canonical(base/p);
    auto rel=abs.lexically_relative(root);
    need(!rel.empty() && rel!="." && !rel.is_absolute() && *rel.begin()!="..","resource escapes OBJ directory");
    return abs;
}
struct Corner { Index p,t,n; };
Index index_of(std::string_view s, Index size) {
    long long i{}; need(!s.empty(), "empty index");
    const char* first=s.data()+(s.starts_with('+')?1:0);
    need(first!=s.data()+s.size() && (*first!='-'||first==s.data()),"invalid index");
    auto [end,ec]=std::from_chars(first,s.data()+s.size(),i);
    need(ec==std::errc{} && end==s.data()+s.size() && i!=0,"invalid OBJ index");
    need(i>=-static_cast<long long>(size) && i<=static_cast<long long>(size),"index out of bounds");
    return static_cast<Index>(i<0?static_cast<long long>(size)+i:i-1);
}
Corner corner(std::string_view s,Index np,Index nt,Index nn) {
    auto a=s.find('/'),b=(a==s.npos?s.npos:s.find('/',a+1));
    Corner c{index_of(s.substr(0,a),np),none,none}; if(a==s.npos)return c;
    if(b==s.npos){ c.t=index_of(s.substr(a+1),nt);return c;}
    if(b>a+1)c.t=index_of(s.substr(a+1,b-a-1),nt);
    c.n=index_of(s.substr(b+1),nn); return c;
}
double orient(Vec2 a,Vec2 b,Vec2 c) {return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);}
struct Polygon { Vec3 area; std::vector<std::array<Index,3>> triangles; };
Polygon triangulate(const std::vector<Corner>& f,const std::vector<Vec3>& positions) {
    auto origin=positions[f[0].p]; std::vector<Vec3> v; double scale=0;
    for(auto& c:f){auto x=positions[c.p]-origin; scale=std::max(scale,std::hypot(x.x,x.y,x.z));v.push_back(x);}
    need(scale>0 && std::isfinite(scale),"degenerate face");
    for(auto& x:v)x={x.x/scale,x.y/scale,x.z/scale};
    Vec3 area{}; for(Index i=1;i+1<v.size();++i)area=area+cross(v[i],v[i+1]);
    auto n=norm(area);
    std::vector<Vec2> p; for(auto x:v) {
        need(std::abs(dot(x,n))<=1e-6,"non-planar polygon");
        if(std::abs(n.x)>=std::abs(n.y) && std::abs(n.x)>=std::abs(n.z))p.push_back({x.y,x.z});
        else if(std::abs(n.y)>=std::abs(n.z))p.push_back({x.z,x.x});else p.push_back({x.x,x.y});
    }
    constexpr double eps=1e-12; Index k=p.size(); double signed_area=0;
    for(Index i=0;i<k;++i){
        for(Index j=i+1;j<k;++j)
            need(std::hypot(p[i].x-p[j].x,p[i].y-p[j].y)>eps,"duplicate polygon corner");
        auto b=p[(i+1)%k];signed_area+=p[i].x*b.y-p[i].y*b.x;
        need(std::abs(orient(p[(i+k-1)%k],p[i],b))>eps,"collinear polygon corners");
    }
    need(std::abs(signed_area)>eps,"degenerate polygon");
    auto on=[](Vec2 a,Vec2 b,Vec2 x){ return x.x>=std::min(a.x,b.x)-eps&&x.x<=std::max(a.x,b.x)+eps&&
                                           x.y>=std::min(a.y,b.y)-eps&&x.y<=std::max(a.y,b.y)+eps; };
    for(Index i=0;i<k;++i)for(Index j=i+1;j<k;++j){
        if((i+1)%k==j||(j+1)%k==i)continue;
        auto a=p[i],b=p[(i+1)%k],c=p[j],d=p[(j+1)%k];
        auto o=orient(a,b,c),q=orient(a,b,d),r=orient(c,d,a),s=orient(c,d,b);
        need(!( ((o>eps&&q< -eps)||(q>eps&&o< -eps)) && ((r>eps&&s< -eps)||(s>eps&&r< -eps))) &&
             !(std::abs(o)<=eps&&on(a,b,c)) && !(std::abs(q)<=eps&&on(a,b,d)) &&
             !(std::abs(r)<=eps&&on(c,d,a)) && !(std::abs(s)<=eps&&on(c,d,b)),"self-intersecting polygon");
    }
    const double sign=signed_area>0?1:-1; std::vector<Index> live(k);
    std::iota(live.begin(),live.end(),Index{0}); Polygon out{area*(scale*scale),{}};
    while(live.size()>3) {
        bool clipped=false; const auto m=live.size();
        for(Index i=0;i<m;++i) {
            Index a=live[(i+m-1)%m],b=live[i],c=live[(i+1)%m];
            if(sign*orient(p[a],p[b],p[c])<=eps)continue;
            bool clear=true;
            for(auto j:live) if(j!=a&&j!=b&&j!=c&&sign*orient(p[a],p[b],p[j])>=-eps &&
                sign*orient(p[b],p[c],p[j])>=-eps && sign*orient(p[c],p[a],p[j])>=-eps) {clear=false;break;}
            if(clear){out.triangles.push_back({a,b,c});live.erase(live.begin()+i);clipped=true;break;}
        }
        need(clipped,"cannot triangulate polygon");
    }
    need(sign*orient(p[live[0]],p[live[1]],p[live[2]])>eps,"degenerate last triangle");
    out.triangles.push_back({live[0],live[1],live[2]}); return out;
}
void load_mtl(Scene& scene,std::map<std::string,Index>& by_name,const fs::path& path,const fs::path& root,Index& budget) {
    Material* m=nullptr;
    read_lines(path,budget,[&](const Words& w) {
        const auto& k=w[0];
        if(k=="newmtl") {
            std::string name=joined(w);need(!by_name.contains(name),"duplicate material: "+name);
            need(scene.materials.size()<max_materials,"too many materials");
            by_name[name]=scene.materials.size();scene.materials.emplace_back();
            m=&scene.materials.back();m->name=name;return;
        }
        need(m!=nullptr,"property before newmtl");
        if(k=="Kd"){count(w,4,4);m->base_color={unit(w[1]),unit(w[2]),unit(w[3])};}
        else if(k=="Ns"){count(w,2,2);auto ns=num(w[1]);need(ns>=0 && ns<=1000,"Ns outside [0,1000]");m->roughness=std::sqrt(2/(ns+2));}
        else if(k=="Pr"||k=="Pm"){count(w,2,2);(k=="Pr"?m->roughness:m->metallic)=unit(w[1]);}
        else if(k=="map_Kd"){auto p=local_asset(root,path.parent_path(),joined(w));
            need(fs::is_regular_file(p),"missing base-color texture");m->base_color_texture=p.lexically_relative(root).generic_string();}
        else if(k=="Ka"||k=="Ks"){count(w,4,4);for(Index j=1;j<=3;++j)(void)unit(w[j]);} // validated legacy metadata
        else if(k=="Ni"){count(w,2,2);need(num(w[1])>0,"invalid optical density");}
        else if(k=="illum"){count(w,2,2);auto i=num(w[1]);need(i>=0&&i<=2&&i==std::floor(i),"unsupported illumination model");}
        else if(k=="d"||k=="Tr"){count(w,2,2);need(unit(w[1])==(k=="d"?1.:0.),"transparency unsupported");}
        else fail("unsupported MTL directive: "+k);
    });
}
} // namespace

Scene import_obj(const fs::path& input) {
    std::error_code ec;
    auto path=fs::canonical(input,ec);need(!ec,"cannot resolve OBJ: "+input.string());
    const auto root=path.parent_path(); Index budget=max_bytes;
    Scene s; s.materials.emplace_back();s.materials.back().name="default";
    std::vector<Vec3> pos,normals;std::vector<Vec2> tex;
    std::map<std::string,Index> materials,objects;
    std::map<std::pair<Index,std::string>,Index> groups;
    std::set<fs::path> libraries;
    std::map<std::pair<Index,std::string>,Index> meshes;
    using Signature=std::tuple<Index,Index,Index,Index,Index>;
    std::vector<std::map<Signature,std::uint32_t>> signatures;
    using SmoothingKey=std::pair<Index,Index>;
    std::map<SmoothingKey,Vec3> smooth_normals;
    std::vector<std::tuple<Index,Index,SmoothingKey>> smooth_targets;
    std::vector<std::string> material_of_mesh;
    std::string object="default",group,material; Index smoothing=0,nfaces=0,nvert=0,nindices=0;
    auto node=[&](std::string name,int parent){
        need(s.nodes.size()<max_objects,"too many nodes");Index i=s.nodes.size();s.nodes.emplace_back();
        s.nodes.back().name=std::move(name);s.nodes.back().parent=parent;return i;
    };
    read_lines(path,budget,[&](const Words& w){
        const auto& k=w[0];
        if(k=="v"||k=="vn") {
            count(w,4,k=="v"?5:4);
            Vec3 p{num(w[1]),num(w[2]),num(w[3])};
            if(k=="v"){
                if(w.size()==5){auto h=num(w[4]);need(h!=0,"zero homogeneous weight");p={p.x/h,p.y/h,p.z/h};}
                need(std::max({std::abs(p.x),std::abs(p.y),std::abs(p.z)})<=1e100,"coordinate too large");
                need(pos.size()<max_vertices,"too many positions");pos.push_back(p);
            } else {need(normals.size()<max_vertices,"too many normals");normals.push_back(norm(p));}
        } else if(k=="vt"){
            count(w,2,4); if(w.size()==4)need(num(w[3])==0,"3D texture coordinate unsupported");
            need(tex.size()<max_vertices,"too many UVs");tex.push_back({num(w[1]),w.size()>2?num(w[2]):0.});
        } else if(k=="o"){object=joined(w);group.clear();}
        else if(k=="g"){count(w,1,2);group=(w.size()==2?w[1]:"");need(group.size()<=512,"group name too long");}
        else if(k=="mtllib"){
            count(w,2,33);
            for(Index j=1;j<w.size();++j){
                auto p=local_asset(root,root,w[j]);
                if(libraries.insert(p).second){need(libraries.size()<=64,"too many material libraries");load_mtl(s,materials,p,root,budget);}
            }
        } else if(k=="usemtl"){material=joined(w);}
        else if(k=="s"){
            count(w,2,2);
            if(w[1]=="off"||w[1]=="0")smoothing=0;else if(w[1]=="on")smoothing=1;
            else {unsigned int v{};auto [last,e]=std::from_chars(w[1].data(),w[1].data()+w[1].size(),v);
                need(e==std::errc{} && last==w[1].data()+w[1].size() && v>0,"invalid smoothing group");smoothing=v;}
        } else if(k=="f"){
            count(w,4,max_face+1); ++nfaces;
            std::vector<Corner> face;for(Index j=1;j<w.size();++j)face.push_back(corner(w[j],pos.size(),tex.size(),normals.size()));
            // Face formats must be homogeneous (OBJ specification).
            for(auto c:face)need((c.t==none)==(face[0].t==none) && (c.n==none)==(face[0].n==none),"mixed face formats");
            auto poly=triangulate(face,pos);auto fn=norm(poly.area);
            if(!objects.contains(object)){auto i=node(object,-1);objects.emplace(object,i);}
            Index ni=objects.at(object);
            if(!group.empty()){
                auto key=std::make_pair(ni,group);
                if(!groups.contains(key)){auto i=node(group,static_cast<int>(ni));groups.emplace(key,i);}
                ni=groups.at(key);
            }
            auto key=std::make_pair(ni,material);
            if(!meshes.contains(key)){
                need(s.meshes.size()<max_objects,"too many meshes");
                auto i=s.meshes.size();meshes[key]=i;s.meshes.emplace_back();
                signatures.emplace_back();material_of_mesh.push_back(material);
                s.meshes.back().name=s.nodes[ni].name+(material.empty()?"":":"+material);s.nodes[ni].meshes.push_back(i);
            }
            Index mi=meshes.at(key);auto& m=s.meshes[mi];auto& sig=signatures[mi];std::vector<std::uint32_t> ids;
            for(auto c:face){
                if(smoothing){auto& sum=smooth_normals[{c.p,smoothing}];sum=sum+poly.area;}
                Signature t{c.p,c.t,c.n,c.n==none?smoothing:0,c.n==none&&!smoothing?nfaces:0};
                auto it=sig.find(t);
                if(it==sig.end()){
                    need(nvert<max_vertices,"expanded vertex budget exceeded");++nvert;
                    auto i=static_cast<std::uint32_t>(m.vertices.size());sig.emplace(t,i);ids.push_back(i);
                    m.vertices.push_back({pos[c.p],c.n==none?fn:normals[c.n],c.t==none?Vec2{}:tex[c.t]});
                    if(c.n==none && smoothing)smooth_targets.emplace_back(mi,i,SmoothingKey{c.p,smoothing});
                }else ids.push_back(it->second);
            }
            for(auto tri:poly.triangles){need(nindices<=max_indices-3,"triangle budget exceeded");
                for(auto j:tri) m.indices.push_back(ids[j]);
                nindices+=3;}
        } else fail("unsupported OBJ directive: "+k);
    });
    need(nfaces!=0,path.string()+": no polygon faces");
    for(auto [mi,vi,key]:smooth_targets)s.meshes[mi].vertices[vi].normal=norm(smooth_normals.at(key));
    for(Index mi=0;mi<s.meshes.size();++mi)if(auto& name=material_of_mesh[mi];!name.empty()){
        need(materials.contains(name),path.string()+": undefined material "+name);s.meshes[mi].material=materials.at(name);
    }
    validate_scene(s);return s;
}
} // namespace meshyni
