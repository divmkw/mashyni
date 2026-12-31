#include "meshyni/agent_scene.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/scene_io.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace meshyni {
namespace {
using J=nlohmann::json;
namespace fs=std::filesystem;
struct Issue : std::runtime_error {
    std::string code; int op_index=-1;
    Issue(std::string c,std::string m):std::runtime_error(std::move(m)),code(std::move(c)){}
};
[[noreturn]] void bad(std::string m){throw Issue("invalid_request",std::move(m));}
[[noreturn]] void limit(std::string m){throw Issue("limit_exceeded",std::move(m));}
void fields(const J& x,std::initializer_list<const char*> required,std::initializer_list<const char*> optional={}){
    if(!x.is_object())bad("expected an object");
    for(auto k:required)if(!x.contains(k))bad(std::string("missing field: ")+k);
    for(auto it=x.begin();it!=x.end();++it)
        if(std::find(required.begin(),required.end(),it.key())==required.end()&&
           std::find(optional.begin(),optional.end(),it.key())==optional.end())bad("unknown field: "+it.key().substr(0,80));
}
double num(const J& x,double lo,double hi){
    if(!x.is_number())bad("expected number");
    const double v=x.get<double>(); if(!std::isfinite(v)||v<lo||v>hi)bad("number outside supported range");
    return v;
}
Vec3 vec(const J& x,double lo=-1e6,double hi=1e6){
    if(!x.is_array()||x.size()!=3)bad("expected a vector of 3 finite numbers");
    return {num(x[0],lo,hi),num(x[1],lo,hi),num(x[2],lo,hi)};
}
std::string name(const J& x){
    if(!x.is_string())bad("expected an object name");
    auto& s=x.get_ref<const std::string&>();
    if(s.empty()||s.size()>128||std::any_of(s.begin(),s.end(),[](unsigned char c){return c<32||c==127;}))bad("name must contain 1 to 128 printable bytes");
    return s;
}
template<class T> int ref(const std::vector<T>& v,const J& id){
    if(id.is_number_integer()){
        double i=num(id,0,double(v.size())); if(i>=double(v.size()))bad("index out of range");
        return static_cast<int>(i);
    }
    const auto s=name(id);int found=-1;
    for(size_t i=0;i<v.size();++i)if(v[i].name==s){
        if(found>=0)bad("ambiguous name; use inspected numeric ID");
        found=static_cast<int>(i);
    }
    if(found<0)bad("unknown name: "+s);
    return found;
}
template<class T> void fresh(const std::vector<T>& v,const std::string& s){
    if(std::any_of(v.begin(),v.end(),[&](const auto& a){return a.name==s;}))bad("name already exists: "+s);
}
void caps(const Scene& s){
    if(std::max({s.nodes.size(),s.materials.size(),s.meshes.size()})>4096)limit("expected at most 4096 nodes, materials and meshes per collection");
}
Mesh plane(Vec3 size){
    Mesh m;auto x=size.x*0.5,z=size.z*0.5;
    m.vertices={{{-x,0,-z},{0,1,0},{0,0}},{{-x,0,z},{0,1,0},{0,1}},{{x,0,z},{0,1,0},{1,1}},{{x,0,-z},{0,1,0},{1,0}}};
    m.indices={0,1,2,0,2,3};return m;
}
void apply(Scene& s,const J& o){
    if(!o.is_object()||!o.contains("op"))bad("missing op");
    auto op=name(o.at("op"));
    if(op=="material"||op=="edit_material"){
        if(op=="material")fields(o,{"op","name"},{"base_color","metallic","roughness"});
        else fields(o,{"op","material"},{"base_color","metallic","roughness"});
        size_t idx;
        if(op=="material"){auto n=name(o.at("name"));fresh(s.materials,n);Material m;m.name=n;s.materials.push_back(m);idx=s.materials.size()-1;}
        else idx=ref(s.materials,o.at("material"));
        auto& m=s.materials[idx];
        if(o.contains("base_color"))m.base_color=vec(o.at("base_color"),0,1);
        if(o.contains("metallic"))m.metallic=num(o.at("metallic"),0,1);
        if(o.contains("roughness"))m.roughness=num(o.at("roughness"),0,1);
    }else if(op=="box"||op=="plane"){
        fields(o,{"op","name"},{"size","material","translation","parent"});
        const auto n=name(o.at("name"));fresh(s.nodes,n);fresh(s.meshes,n);
        Vec3 size{1,1,1};
        if(o.contains("size")){
            if(op=="box")size=vec(o.at("size"),1e-6,1e6);
            else {auto& a=o.at("size");if(!a.is_array()||a.size()!=2)bad("plane size is [width_x, depth_z]");size={num(a[0],1e-6,1e6),1,num(a[1],1e-6,1e6)};}
        }
        if(s.materials.empty()&&!o.contains("material")){Material m;m.name="default";s.materials.push_back(m);}
        Mesh m=op=="box"?geometry::make_box(size*(-0.5),size*0.5):plane(size);
        m.name=n;m.material=o.contains("material")?ref(s.materials,o.at("material")):0;
        Node node;node.name=n;node.meshes={s.meshes.size()};
        if(o.contains("translation"))node.local=translation(vec(o.at("translation")));
        if(o.contains("parent"))node.parent=ref(s.nodes,o.at("parent"));
        s.meshes.push_back(std::move(m));s.nodes.push_back(std::move(node));
    }else if(op=="transform"){
        fields(o,{"op","node"},{"translation","matrix"});
        if(o.contains("translation")==o.contains("matrix"))bad("transform needs either translation or matrix");
        auto& t=s.nodes[ref(s.nodes,o.at("node"))].local;
        if(o.contains("matrix")){
            auto& m=o.at("matrix");if(!m.is_array()||m.size()!=16)bad("matrix needs 16 column-major values");
            for(int i=0;i<16;++i)t.m[i]=num(m[i],-1e6,1e6);
            if(t.m[3]!=0||t.m[7]!=0||t.m[11]!=0||t.m[15]!=1)bad("matrix must be affine");
        }else{auto p=vec(o.at("translation"));t.m[12]=p.x;t.m[13]=p.y;t.m[14]=p.z;}
    }else if(op=="assign_material"){
        fields(o,{"op","mesh","material"});s.meshes[ref(s.meshes,o.at("mesh"))].material=ref(s.materials,o.at("material"));
    }else if(op=="camera"){
        fields(o,{"op"},{"position","target","up","fov_y_degrees"});auto& c=s.camera;
        if(o.contains("position"))c.position=vec(o.at("position"));
        if(o.contains("target"))c.target=vec(o.at("target"));
        if(o.contains("up"))c.up=vec(o.at("up"));
        if(o.contains("fov_y_degrees"))c.fov_y_degrees=num(o.at("fov_y_degrees"),1,175);
    }else if(op=="light"){
        fields(o,{"op"},{"direction","color","intensity","angular_radius_degrees"});auto& l=s.light;
        if(o.contains("direction"))l.direction=vec(o.at("direction"));
        if(o.contains("color"))l.color=vec(o.at("color"),0,1);
        if(o.contains("intensity"))l.intensity=num(o.at("intensity"),0,1e4);
        if(o.contains("angular_radius_degrees"))l.angular_radius_degrees=num(o.at("angular_radius_degrees"),0,90);
    }else bad("unknown operation: "+op);
    caps(s);
}
J xyz(Vec3 a){return {a.x,a.y,a.z};}
Vec3 unit(Vec3 a){return a*(1/std::hypot(a.x,a.y,a.z));}
void include(std::optional<Bounds>& b,Vec3 p){
    if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))bad("nonfinite world bounds");
    if(!b){b=Bounds{p,p};return;}
    auto& lo=b->min;auto& hi=b->max;
    lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
    hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
}
J bounds_json(const std::optional<Bounds>& b){if(!b)return nullptr;return {{"min",xyz(b->min)},{"max",xyz(b->max)}};}
template<class F> void corners(const Bounds& b,F f){for(int i=0;i<8;++i)f(Vec3{(i&1)?b.max.x:b.min.x,(i&2)?b.max.y:b.min.y,(i&4)?b.max.z:b.min.z});}
}

Scene apply_agent_edits(Scene s,const nlohmann::json& b){
    caps(s); fields(b,{"version","ops"});
    if(!b.at("version").is_number_integer()||b.at("version")!=1)bad("unsupported batch version; expected integer 1");
    auto& ops=b.at("ops");if(!ops.is_array())bad("ops must be an array");
    if(ops.empty()||ops.size()>128)limit("expected 1 through 128 operations");
    for(size_t i=0;i<ops.size();++i)try{apply(s,ops[i]);}catch(Issue& e){e.op_index=int(i);throw;}
    try{validate_scene(s);}catch(const std::exception& e){throw Issue("invalid_scene",e.what());}
    return s;
}

nlohmann::json inspect_agent_scene(const Scene& s){
    caps(s);try{validate_scene(s);}catch(const std::exception& e){throw Issue("invalid_scene",e.what());}
    const auto transforms=world_transforms(s);
    J report={{"version",1},{"valid",true},{"nodes",J::array()},{"meshes",J::array()},{"materials",J::array()},{"warnings",J::array()}};
    auto warn=[&](const char* code,const char* kind,int id){report["warnings"].push_back({{"code",code},{"kind",kind},{"id",id}});};
    std::vector<std::optional<Bounds>> local(s.meshes.size());size_t budget=65536;
    std::vector<bool> instanced(s.meshes.size());
    size_t triangles=0;
    for(size_t i=0;i<s.materials.size();++i){
        auto& m=s.materials[i];report["materials"].push_back({{"id",i},{"name",m.name},{"base_color",xyz(m.base_color)},{"metallic",m.metallic},{"roughness",m.roughness}});
    }
    for(size_t i=0;i<s.meshes.size();++i){
        auto& m=s.meshes[i];size_t n=m.indices.size()/3;triangles+=n;
        for(auto v:m.indices)include(local[i],m.vertices[v].position);
        J item={{"id",i},{"name",m.name},{"material",m.material},{"triangles",n},{"vertices",m.vertices.size()},{"local_bounds",bounds_json(local[i])}};
        if(n<=budget && n<=16384 && m.vertices.size()<=50000){
            budget-=n;
            try{
                const auto t=geometry::analyze(m);
                item["topology"]={{"checked",true},{"degenerate_faces",t.degenerate_faces},{"duplicate_faces",t.duplicate_faces},{"winding_conflicts",t.winding_conflicts},
                    {"nonmanifold_edges",t.nonmanifold_edges},{"nonmanifold_vertices",t.nonmanifold_vertices},{"boundary_edges",t.boundary_edges},{"unused_vertices",t.unused_vertices}};
                if(t.degenerate_faces||t.duplicate_faces||t.winding_conflicts||t.nonmanifold_edges||t.nonmanifold_vertices)warn("topology_defect","mesh",int(i));
            }catch(const std::exception& e){item["topology"]={{"checked",false},{"reason",e.what()}};warn("topology_unavailable","mesh",int(i));}
        }else{item["topology"]={{"checked",false},{"reason","inspection budget"}};warn("topology_budget","mesh",int(i));}
        report["meshes"].push_back(std::move(item));
    }
    auto& c=s.camera;auto forward=unit(c.target-c.position);auto right=unit(cross(forward,unit(c.up)));auto up=cross(right,forward);
    const double sy=std::tan(c.fov_y_degrees*std::acos(-1.)/360.0),sx=sy*4./3.;
    std::optional<Bounds> overall;bool some=false;
    for(size_t i=0;i<s.nodes.size();++i){
        auto& node=s.nodes[i];std::optional<Bounds> box;
        for(auto mi:node.meshes){instanced[mi]=true;if(local[mi])corners(*local[mi],[&](Vec3 p){include(box,transform_point(transforms[i],p));});}
        J item={{"id",i},{"name",node.name},{"parent",node.parent},{"meshes",node.meshes},{"world_bounds",bounds_json(box)}};
        if(box){
            include(overall,box->min);include(overall,box->max);unsigned common=31,any=0;
            corners(*box,[&](Vec3 p){auto d=p-c.position;double z=dot(d,forward),x=dot(d,right),y=dot(d,up);
                unsigned mask=(z<0.001?1:0)|(x< -z*sx?2:0)|(x>z*sx?4:0)|(y< -z*sy?8:0)|(y>z*sy?16:0);
                common&=mask;any|=mask;
            });
            item["framing"]=common?"outside":any?"intersects_or_spans":"in_frustum";
            if(common)warn("outside_frustum","node",int(i));else{some=true;if(any)warn("possible_crop","node",int(i));}
        }else item["framing"]="no_mesh";
        report["nodes"].push_back(std::move(item));
    }
    if(!some)warn(overall?"nothing_in_frustum":"empty_scene","scene",-1);
    for(size_t i=0;i<instanced.size();++i)if(!instanced[i])warn("uninstanced_mesh","mesh",int(i));
    report["counts"]={{"nodes",s.nodes.size()},{"meshes",s.meshes.size()},{"materials",s.materials.size()},{"triangles_unique",triangles}};
    report["world_bounds"]=bounds_json(overall);report["camera"]={{"position",xyz(c.position)},{"target",xyz(c.target)},{"up",xyz(c.up)},{"fov_y_degrees",c.fov_y_degrees}};
    report["light"]={{"direction",xyz(s.light.direction)},{"color",xyz(s.light.color)},{"intensity",s.light.intensity},{"angular_radius_degrees",s.light.angular_radius_degrees}};
    report["scope"]="Static native scene. Conservative transformed local AABBs at preview aspect 4:3 and near plane 0.001 m; not occlusion, contact, collision or animation validation. Topology is index-based; seam splits and open surfaces can be intentional.";
    return report;
}

namespace {
#ifdef __linux__
struct FD {
    int n=-1;explicit FD(int x=-1):n(x){} ~FD(){if(n>=0)::close(n);}
    FD(const FD&)=delete;FD& operator=(const FD&)=delete;
    FD(FD&& other)noexcept:n(std::exchange(other.n,-1)){}
    FD& operator=(FD&& other)noexcept{if(n>=0)::close(n);n=std::exchange(other.n,-1);return *this;}
};
[[noreturn]] void path_error(const char* s){throw Issue("path_error",s);}
struct Target{FD parent;std::string leaf;};
Target target(int root,const std::string& rel){
    fs::path p(rel);
    if(rel.empty()||rel.size()>1024||p.is_absolute()||p.has_root_name()||p.filename().empty()||std::any_of(rel.begin(),rel.end(),[](unsigned char c){return c<32||c==127||c==92;}))path_error("expected a project-relative file path");
    auto dir=FD(::fcntl(root,F_DUPFD_CLOEXEC,0));
    for(auto& seg:p){
        if(seg==".."||seg=="."||seg.empty()||seg.native().size()>255)path_error("path component is not permitted");
    }
    for(auto& seg:p.parent_path()){
        FD next(::openat(dir.n,seg.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC));
        if(next.n<0)path_error("parent must be an existing project directory without symlinks");
        dir=std::move(next);
    }
    return {std::move(dir),p.filename().native()};
}
FD file(int root,const std::string& rel,std::size_t max){
    auto t=target(root,rel);
    FD fd(::openat(t.parent.n,t.leaf.c_str(),O_RDONLY|O_NONBLOCK|O_NOFOLLOW|O_CLOEXEC));
    struct stat st{};
    if(fd.n<0||::fstat(fd.n,&st)!=0||!S_ISREG(st.st_mode))path_error("input must be a regular project file, not a link");
    if(st.st_size<0||static_cast<uint64_t>(st.st_size)>max)limit("input exceeds file size budget");
    return fd;
}
std::string fdpath(int fd){return "/proc/self/fd/"+std::to_string(fd);}
J batch(int root,const std::string& rel){
    auto fd=file(root,rel,65536);std::string b;std::array<char,4096> buf;
    for(;;){auto n=::read(fd.n,buf.data(),buf.size());
        if(n<0){if(errno==EINTR)continue;path_error("cannot read batch");}
        if(!n)break;
        if(size_t(n)>65536-b.size())limit("batch exceeds 65536 bytes");
        b.append(buf.data(),size_t(n));
    }
    if(b.find('\0')!=std::string::npos)bad("raw NUL in batch");
    std::array<std::unordered_set<std::string>,35> keys{};size_t events=0;
    auto guard=[&](int d,J::parse_event_t e,J& v){
        if(d<0||d>30||++events>16000)limit("batch JSON exceeds depth/token limit");
        if(e==J::parse_event_t::object_start)keys[size_t(d+1)].clear();
        if(e==J::parse_event_t::key){auto& k=v.get_ref<const std::string&>();if(k.size()>64||!keys[size_t(d)].insert(k).second)bad("overlong or duplicate field");}
        if(e==J::parse_event_t::value&&v.is_string()&&v.get_ref<const std::string&>().size()>128)bad("overlong string");
        return true;
    };
    try{return J::parse(b,guard);}catch(const J::exception&){bad("invalid batch JSON");}
}
void publish(int root,const std::string& out,const Scene& s){
    auto t=target(root,out);
    if(fs::path(out).extension()!=".json")path_error("output must use .json extension");
    struct stat st{};
    if(::fstatat(t.parent.n,t.leaf.c_str(),&st,AT_SYMLINK_NOFOLLOW)==0)throw Issue("already_exists","output already exists; choose a new filename");
    if(errno!=ENOENT)path_error("cannot inspect output path");
    // mkdtemp creates a private same-filesystem staging directory. Publish by linkat (never replace).
    std::string tmp=fdpath(t.parent.n)+"/.meshyni-agent-XXXXXX";
    if(!::mkdtemp(tmp.data()))path_error("cannot allocate private staging directory");
    std::string base=fs::path(tmp).filename().native();
    struct Stage{
        int parent;std::string base;FD fd;
        ~Stage(){if(fd.n>=0)::unlinkat(fd.n,"scene.json",0);::unlinkat(parent,base.c_str(),AT_REMOVEDIR);}
    } stage{t.parent.n,base,FD(::openat(t.parent.n,base.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC))};
    if(stage.fd.n<0)path_error("cannot open staging directory");
    save_scene(s,fs::path(fdpath(stage.fd.n))/"scene.json");
    if(::linkat(stage.fd.n,"scene.json",t.parent.n,t.leaf.c_str(),0)!=0){
        if(errno==EEXIST)throw Issue("already_exists","output already exists; choose a new filename");
        path_error("atomic no-clobber publication failed; filesystem must support local hard links");
    }
}
#endif
}

int agent_scene_cli(const std::vector<std::string>& a){
    try{
        bool edit=a.size()==5&&a[0]=="edit",inspect=a.size()==3&&a[0]=="inspect";
        if(!edit&&!inspect)bad("usage: agent-scene inspect ROOT INPUT | agent-scene edit ROOT INPUT|@new BATCH NEW_OUTPUT");
#ifdef __linux__
        FD root(::open(a[1].c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC));
        if(root.n<0)path_error("cannot open project root directory");
        Scene s;
        if(!(edit&&a[2]=="@new")){
            if(fs::path(a[2]).extension()!=".json")path_error("input scene must use .json extension");
            auto fd=file(root.n,a[2],32u<<20);
            try{s=load_scene(fdpath(fd.n));}catch(const std::exception& e){throw Issue("invalid_scene",e.what());}
        }
        if(edit){
            if(fs::path(a[3]).extension()!=".json")path_error("batch must use .json extension");
            if(a[2]!="@new"&&fs::path(a[2]).parent_path()!=fs::path(a[4]).parent_path()&&
                std::any_of(s.materials.begin(),s.materials.end(),[](const Material& m){return !m.base_color_texture.empty()||!m.normal_texture.empty();}))
                path_error("save textured scene beside input to preserve relative assets");
            s=apply_agent_edits(std::move(s),batch(root.n,a[3]));
        }
        J result={{"ok",true},{"version",1},{"report",inspect_agent_scene(s)}};
        if(edit){result["output"]=a[4];publish(root.n,a[4],s);}
        std::cout<<result.dump()<<'\n';return 0;
#else
        throw Issue("unsupported_platform","scoped file access requires Linux; the in-memory C++ APIs are portable");
#endif
    }catch(const Issue& e){
        J er={{"code",e.code},{"message",e.what()}};if(e.op_index>=0)er["op_index"]=e.op_index;
        std::cout<<J{{"ok",false},{"version",1},{"error",er}}.dump(-1,' ',false,J::error_handler_t::replace)<<'\n';return 2;
    }catch(const std::exception& e){
        std::cout<<J{{"ok",false},{"version",1},{"error",{{"code","scene_error"},{"message",e.what()}}}}.dump(-1,' ',false,J::error_handler_t::replace)<<'\n';return 2;
    }
}
}
