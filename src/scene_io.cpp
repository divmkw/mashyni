#include "meshyni/scene_io.hpp"
#include <nlohmann/json.hpp>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace meshyni {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr std::size_t byte_limit = 32u << 20, name_limit = 8192;
constexpr std::size_t object_limit = 50000, vertex_limit = 250000, index_limit = 1500000;
constexpr std::size_t depth_limit = 32, event_limit = 14000000;

[[noreturn]] void bad(const std::string& reason) {
    throw std::runtime_error("meshyni scene: " + reason);
}

void fields(const J& value, const char* where, std::initializer_list<const char*> required,
            std::initializer_list<const char*> optional = {}) {
    if (!value.is_object()) bad(std::string(where) + " must be an object");
    for (const char* r : required)
        if (!value.contains(r)) bad(std::string(where) + " missing field '" + r + "'");
    for (auto it = value.begin(); it != value.end(); ++it) {
        bool known = false;
        for (const char* key : required) if (it.key() == key) known = true;
        for (const char* key : optional) if (it.key() == key) known = true;
        if (!known) bad(std::string(where) + ": unsupported field '" + it.key() + "'");
    }
}
void limit(std::size_t n, std::size_t max, const char* ctx) {
    if (n > max) bad(std::string(ctx) + " exceeds format resource limit");
}
const J& array(const J& v, std::size_t nmax, const char* ctx) {
    if (!v.is_array()) bad(std::string(ctx) + " must be an array");
    limit(v.size(),nmax,ctx); return v;
}
void exact(const J& v, std::size_t n, const char* ctx) {
    if (!v.is_array() || v.size()!=n) bad(std::string(ctx)+" must have "+std::to_string(n)+" components");
}
std::string string(const J& j, const char* ctx) {
    if (!j.is_string()) bad(std::string(ctx)+" must be a string");
    const auto& s = j.get_ref<const std::string&>();
    limit(s.size(),name_limit,ctx);
    if (s.find('\0')!=std::string::npos) bad(std::string(ctx)+" contains a NUL byte");
    return s;
}
double finite(double x, const char* ctx) {
    if (!std::isfinite(x)) bad(std::string(ctx)+" must be finite");
    return x;
}
double number(const J& v, const char* ctx) {
    if (!v.is_number()) bad(std::string(ctx)+" must be a number");
    return finite(v.get<double>(),ctx);
}
template<class T>
T nonnegative(const J& j, const char* ctx) {
    if (!j.is_number_integer() || (!j.is_number_unsigned() && j.get<std::int64_t>()<0))
        bad(std::string(ctx)+" must be a nonnegative integer");
    const auto u=j.get<std::uint64_t>();
    if (u>static_cast<std::uint64_t>(std::numeric_limits<T>::max())) bad(std::string(ctx)+" out of range");
    return static_cast<T>(u);
}
int parent(const J& j) {
    if (j.is_number_integer() && !j.is_number_unsigned() && j.get<std::int64_t>()==-1) return -1;
    return nonnegative<int>(j,"node.parent");
}
Vec3 vec3(const J& v,const char* ctx) {
    exact(v,3,ctx); return {number(v[0],ctx),number(v[1],ctx),number(v[2],ctx)};
}
Vec2 vec2(const J& v,const char* ctx) {
    exact(v,2,ctx); return {number(v[0],ctx),number(v[1],ctx)};
}
Vec4 vec4(const J& v,const char* ctx) {
    exact(v,4,ctx); return {number(v[0],ctx),number(v[1],ctx),number(v[2],ctx),number(v[3],ctx)};
}
J out(Vec3 v) { return {finite(v.x,"vec3.x"),finite(v.y,"vec3.y"),finite(v.z,"vec3.z")}; }
J out(Vec2 v) { return {finite(v.x,"vec2.x"),finite(v.y,"vec2.y")}; }
J out(Vec4 v) { return {finite(v.x,"vec4.x"),finite(v.y,"vec4.y"),finite(v.z,"vec4.z"),finite(v.w,"vec4.w")}; }
const std::string& text(const std::string& v) {
    limit(v.size(),name_limit,"string");
    if (v.find('\0') != std::string::npos) bad("string contains a NUL byte");
    return v;
}

J encode(const Scene& s) {
    limit(s.meshes.size(),object_limit,"meshes"); limit(s.materials.size(),object_limit,"materials");
    limit(s.nodes.size(),object_limit,"nodes");
    std::size_t nv=0,ni=0,nm=0;
    for (const auto& m:s.meshes) {
        limit(m.vertices.size(),vertex_limit-nv,"vertex count"); nv+=m.vertices.size();
        limit(m.indices.size(),index_limit-ni,"index count"); ni+=m.indices.size();
    }
    for (const auto& n:s.nodes) {limit(n.meshes.size(),index_limit-nm,"mesh instances");nm+=n.meshes.size();}
    std::size_t strings=0;
    const auto budget_text=[&](const std::string& value) {
        text(value);
        limit(value.size(),byte_limit-strings,"total string bytes"); strings+=value.size();
    };
    for (const auto& m:s.materials) {budget_text(m.name);budget_text(m.base_color_texture);budget_text(m.normal_texture);}
    for (const auto& m:s.meshes) budget_text(m.name);
    for (const auto& n:s.nodes) budget_text(n.name);
    validate_scene(s);
    J mats=J::array(),meshes=J::array(),nodes=J::array();
    for (const auto& m:s.materials) {mats.push_back({
        {"name",text(m.name)},{"base_color",out(m.base_color)},{"metallic",finite(m.metallic,"metallic")},
        {"roughness",finite(m.roughness,"roughness")},{"base_color_texture",text(m.base_color_texture)}}); if (!m.normal_texture.empty()) mats.back()["normal_texture"]=text(m.normal_texture); if(m.anisotropy!=0.) mats.back()["anisotropy"]=finite(m.anisotropy,"anisotropy");
        if(m.optical_model!=0) {
            auto& o=mats.back()["optics"];
            o={{"model",m.optical_model==1?"tissue":"dielectric"},{"ior",finite(m.ior,"ior")}};
            if(m.optical_model==1) {
                o["thickness_mm"]=m.tissue_thickness_mm; o["transmission"]=m.tissue_transmission;
                o["melanin"]=m.melanin; o["hemoglobin"]=m.hemoglobin;
            }
        }
    }
    for (const auto& m:s.meshes) {
        J vertices=J::array();
        for (const auto& v:m.vertices) {
            J j={{"position",out(v.position)},{"normal",out(v.normal)},{"uv",out(v.uv)}};
            if (v.tangent) j["tangent"]=out(*v.tangent);
            vertices.push_back(std::move(j));
        }
        meshes.push_back({{"name",text(m.name)},{"material",m.material},{"vertices",std::move(vertices)},{"indices",m.indices}});
    }
    for (const auto& n:s.nodes) {
        for (double x:n.local.m) finite(x,"node.local");
        nodes.push_back({{"name",text(n.name)},{"parent",n.parent},{"local",n.local.m},{"meshes",n.meshes}});
    }
    const auto& c=s.camera;
    const auto encode_light=[](const Light& l) {
        J j={{"direction",out(l.direction)},{"color",out(l.color)},{"intensity",finite(l.intensity,"light.intensity")}};
        if(l.angular_radius_degrees!=0.) j["angular_radius_degrees"]=finite(l.angular_radius_degrees,"light.angular_radius_degrees");
        return j;
    };
    J result={{"format","meshyni.scene"},{"version",1},{"units","meters"},{"handedness","right"},{"up_axis","+Y"},
            {"matrix_layout","column-major"},{"materials",std::move(mats)},{"meshes",std::move(meshes)},{"nodes",std::move(nodes)},
            {"camera",{{"position",out(c.position)},{"target",out(c.target)},{"up",out(c.up)},{"fov_y_degrees",finite(c.fov_y_degrees,"fov_y_degrees")}}},
            {"light",encode_light(s.light)}};
    for(const auto& e:s.additional_lights) {
        auto j=encode_light(e.light);j["id"]=e.id;
        result["additional_lights"].push_back(std::move(j));
    }
    return result;
}

Scene decode(const J& r) {
    fields(r,"scene",{"format","version","units","handedness","up_axis","matrix_layout","materials","meshes","nodes","camera","light"},{"additional_lights"});
    if (r.at("format")!="meshyni.scene") bad("not a meshyni.scene file");
    if (nonnegative<std::uint32_t>(r.at("version"),"version")!=1) bad("unsupported schema version (expected 1)");
    if (r.at("units")!="meters" || r.at("handedness")!="right" || r.at("up_axis")!="+Y" || r.at("matrix_layout")!="column-major")
        bad("unsupported coordinate convention (expected meters, right-handed, +Y, column-major)");
    Scene s;
    for (const auto& m:array(r.at("materials"),object_limit,"materials")) {
        fields(m,"material",{"name","base_color","metallic","roughness","base_color_texture"},{"normal_texture","anisotropy","optics"});
        Material a; a.name=string(m.at("name"),"material.name"); a.base_color=vec3(m.at("base_color"),"base_color");
        a.metallic=number(m.at("metallic"),"metallic"); a.roughness=number(m.at("roughness"),"roughness");
        a.base_color_texture=string(m.at("base_color_texture"),"base_color_texture"); if(m.contains("normal_texture")) a.normal_texture=string(m.at("normal_texture"),"normal_texture"); if(m.contains("anisotropy")) a.anisotropy=number(m.at("anisotropy"),"anisotropy");
        if(m.contains("optics")) {
            const auto& o=m.at("optics");
            if(!o.is_object() || !o.contains("model")) bad("optics needs a model");
            const auto mode=string(o.at("model"),"optics.model");
            if(mode=="dielectric"){fields(o,"dielectric",{"model"},{"ior"}); a.optical_model=2;}
            else if(mode=="tissue"){
                fields(o,"tissue",{"model"},{"ior","thickness_mm","transmission","melanin","hemoglobin"}); a.optical_model=1;
                if(o.contains("thickness_mm"))a.tissue_thickness_mm=number(o.at("thickness_mm"),"thickness_mm");
                if(o.contains("transmission"))a.tissue_transmission=number(o.at("transmission"),"transmission");
                if(o.contains("melanin"))a.melanin=number(o.at("melanin"),"melanin");
                if(o.contains("hemoglobin"))a.hemoglobin=number(o.at("hemoglobin"),"hemoglobin");
            } else bad("unknown optics model: "+mode);
            if(o.contains("ior"))a.ior=number(o.at("ior"),"ior");
        }
        s.materials.push_back(std::move(a));
    }
    std::size_t nv=0,ni=0,nm=0;
    for (const auto& m:array(r.at("meshes"),object_limit,"meshes")) {
        fields(m,"mesh",{"name","vertices","indices","material"});
        Mesh a; a.name=string(m.at("name"),"mesh.name"); a.material=nonnegative<std::size_t>(m.at("material"),"mesh.material");
        const auto& vs=array(m.at("vertices"),vertex_limit-nv,"vertices"); nv+=vs.size(); a.vertices.reserve(vs.size());
        for (const auto& v:vs) {
            fields(v,"vertex",{"position","normal","uv"},{"tangent"});
            Vertex b; b.position=vec3(v.at("position"),"vertex.position"); b.normal=vec3(v.at("normal"),"vertex.normal");
            b.uv=vec2(v.at("uv"),"vertex.uv"); if (v.contains("tangent")) b.tangent=vec4(v.at("tangent"),"vertex.tangent");
            a.vertices.push_back(b);
        }
        const auto& ix=array(m.at("indices"),index_limit-ni,"indices"); ni+=ix.size(); a.indices.reserve(ix.size());
        for (const auto& i:ix) a.indices.push_back(nonnegative<std::uint32_t>(i,"vertex index"));
        s.meshes.push_back(std::move(a));
    }
    for (const auto& n:array(r.at("nodes"),object_limit,"nodes")) {
        fields(n,"node",{"name","parent","local","meshes"});
        Node a; a.name=string(n.at("name"),"node.name"); a.parent=parent(n.at("parent"));
        const auto& mat=n.at("local"); exact(mat,16,"node.local");
        for (std::size_t i=0;i<16;++i) a.local.m[i]=number(mat[i],"node.local");
        const auto& refs=array(n.at("meshes"),index_limit-nm,"node.meshes"); nm+=refs.size(); a.meshes.reserve(refs.size());
        for (const auto& i:refs) a.meshes.push_back(nonnegative<std::size_t>(i,"node mesh index"));
        s.nodes.push_back(std::move(a));
    }
    const auto& c=r.at("camera"); fields(c,"camera",{"position","target","up","fov_y_degrees"});
    s.camera.position=vec3(c.at("position"),"camera.position"); s.camera.target=vec3(c.at("target"),"camera.target");
    s.camera.up=vec3(c.at("up"),"camera.up"); s.camera.fov_y_degrees=number(c.at("fov_y_degrees"),"camera.fov_y_degrees");
    const auto read_light=[](const J& j) {
        Light l;
        l.direction=vec3(j.at("direction"),"light.direction");
        l.color=vec3(j.at("color"),"light.color");
        l.intensity=number(j.at("intensity"),"light.intensity");
        if(j.contains("angular_radius_degrees")) l.angular_radius_degrees=number(j.at("angular_radius_degrees"),"light.angular_radius_degrees");
        return l;
    };
    const auto& key=r.at("light");fields(key,"light",{"color","direction","intensity"},{"angular_radius_degrees"});
    s.light=read_light(key);
    if(r.contains("additional_lights")) for(const auto& j:array(r.at("additional_lights"),max_additional_lights,"additional_lights")) {
        fields(j,"additional light",{"id","color","direction","intensity"},{"angular_radius_degrees"});
        s.additional_lights.push_back({string(j.at("id"),"light.id"),read_light(j)});
    }
    validate_scene(s); return s;
}

void check_path(const fs::path& p) {
    if (p.empty() || !p.has_filename() || p.native().find(fs::path::value_type{}) != fs::path::string_type::npos)
        bad("invalid file path");
}
struct Temporary {
    fs::path path;
    std::FILE* stream = nullptr;
    bool owns = false;
    ~Temporary() {
        if (stream) std::fclose(stream);
        if (owns) { std::error_code ignore; fs::remove(path,ignore); }
    }
    void create(const fs::path& directory) {
        std::random_device rng;
        for (int i=0;i<16;++i) {
            path=directory/(".meshyni-"+std::to_string(rng())+"-"+std::to_string(rng())+".tmp");
#ifdef _WIN32
            stream=_wfopen(path.c_str(),L"wbx");
#else
            stream=std::fopen(path.c_str(),"wbx");
#endif
            if (stream) { owns=true; return; }
            if (errno!=EEXIST) bad("cannot create temporary output: "+std::string(std::strerror(errno)));
        }
        bad("could not allocate unique temporary output name");
    }
};

} // namespace

void save_scene(const Scene& scene,const fs::path& p) {
    check_path(p);
    std::error_code ec; const auto dst=fs::symlink_status(p,ec);
    if (ec && ec!=std::errc::no_such_file_or_directory) bad("cannot inspect output: "+ec.message());
    if (fs::exists(dst) && !fs::is_regular_file(dst)) bad("output must be a regular file, not a link or directory");
    std::string data;
    try { data=encode(scene).dump(); }
    catch (const J::exception& e) {bad(std::string("cannot encode JSON: ")+e.what());}
    limit(data.size(),byte_limit-1,"scene JSON bytes"); data.push_back('\n');
    Temporary tmp; tmp.create(p.parent_path());
    if (std::fwrite(data.data(),1,data.size(),tmp.stream)!=data.size()) bad("temporary output write failed");
    int rc=std::fclose(std::exchange(tmp.stream,nullptr)); if (rc!=0) bad("temporary output close failed");
    ec.clear(); fs::rename(tmp.path,p,ec);
    if (ec) bad("cannot atomically publish output: "+ec.message());
    tmp.owns=false;
}

Scene load_scene(const fs::path& p) {
    check_path(p);
    std::error_code ec;
    if (!fs::is_regular_file(p,ec) || ec) bad("input is not a readable regular file");
    auto bytes=fs::file_size(p,ec); if (ec || bytes>byte_limit) bad("cannot determine input size or file exceeds 32 MiB");
    std::ifstream in(p,std::ios::binary); if (!in) bad("cannot open input");
    std::string data(static_cast<std::size_t>(bytes),'\0');
    if (bytes) in.read(data.data(),static_cast<std::streamsize>(bytes));
    if (!in || in.peek()!=std::char_traits<char>::eof()) bad("input changed size or could not be read");
    // JSON strings may spell a NUL as an escape, never as a raw zero byte.
    // Reject it explicitly so a parser cannot mistake it for end of input.
    if (data.find('\0')!=std::string::npos) bad("raw NUL byte in input");
    std::array<std::unordered_set<std::string>,depth_limit+2> keys;
    std::size_t events=0;
    const auto guard=[&](int depth,J::parse_event_t e,J& value) {
        if (depth<0 || static_cast<std::size_t>(depth)>depth_limit || ++events>event_limit)
            bad("JSON exceeds depth or token limit");
        const auto d=static_cast<std::size_t>(depth);
        if (e==J::parse_event_t::object_start) keys[d+1].clear();
        if (e==J::parse_event_t::key) {
            const auto& k=value.get_ref<const std::string&>();
            limit(k.size(),128,"field name");
            if (!keys[d].insert(k).second) bad("duplicate JSON field '"+k+"'");
        }
        if (e==J::parse_event_t::value && value.is_string())
            limit(value.get_ref<const std::string&>().size(),name_limit,"string");
        return true;
    };
    try { return decode(J::parse(data,guard)); }
    catch (const J::exception& e) {bad(std::string("invalid JSON: ")+e.what());}
}
} // namespace meshyni
