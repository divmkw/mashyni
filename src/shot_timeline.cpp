#include "meshyni/shot_timeline.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/capabilities.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

namespace meshyni::shot_timeline {
namespace {
using J=nlohmann::json;
namespace fs=std::filesystem;
using V=std::vector<double>;
constexpr std::size_t manifest_limit=1u<<20, max_values=262144;
[[noreturn]] void bad(const std::string& s){throw std::runtime_error("shot timeline: "+s);}
void need(bool ok,const std::string& msg){if(!ok)bad(msg);}
void fields(const J& j,std::initializer_list<const char*> req,std::initializer_list<const char*> opt={}){
    need(j.is_object(),"expected object");
    for(auto* k:req)need(j.contains(k),std::string("missing ")+k);
    for(auto it=j.begin();it!=j.end();++it)
        need(std::find_if(req.begin(),req.end(),[&](auto* k){return it.key()==k;})!=req.end()||
             std::find_if(opt.begin(),opt.end(),[&](auto* k){return it.key()==k;})!=opt.end(),
             "unsupported field "+it.key());
}
std::size_t count(const J& j,std::size_t hi,const char* label){
    need(j.is_number_integer()&&(j.is_number_unsigned()||j.get<std::int64_t>()>=0),
         std::string(label)+" must be nonnegative integer");
    auto v=j.get<std::uint64_t>();need(v<=hi,std::string(label)+" out of range");return static_cast<std::size_t>(v);
}
std::string name(const J& j){
    need(j.is_string(),"expected string");auto s=j.get<std::string>();
    need(!s.empty()&&s.size()<=256,"empty/oversize name");
    for(unsigned char c:s)need(c>=32&&c!=127,"invalid name");
    return s;
}
Selector selector(const J& j){return j.is_string()?Selector{name(j)}:Selector{count(j,50000,"node/clip index")};}
double number(const J& j){need(j.is_number(),"key value must be numeric");auto d=j.get<double>();need(std::isfinite(d)&&std::abs(d)<=1e6,"nonfinite or unbounded key number");return d;}
V vec(const J& j){
    if(j.is_number())return {number(j)};
    need(j.is_array()&&!j.empty()&&j.size()<=256,"expected 1..256 numeric components");
    V v;for(auto& k:j)v.push_back(number(k));return v;
}
Vec3 xyz(const V& v){return {v.at(0),v.at(1),v.at(2)};}
Vec4 xyzw(const V& v){return {v.at(0),v.at(1),v.at(2),v.at(3)};}
V array(Vec4 q){return {q.x,q.y,q.z,q.w};}
bool rotation(Target t){return t==Target::NodeRotation;}
bool node_target(Target t){return t==Target::NodeTranslation||t==Target::NodeRotation||t==Target::NodeScale||t==Target::NodeWeights;}
std::size_t width(Target t){
    switch(t){
    case Target::CameraPosition: case Target::CameraTarget: case Target::CameraUp:
    case Target::NodeTranslation: case Target::NodeScale:return 3;
    case Target::NodeRotation:return 4;
    case Target::CameraFov: case Target::ClipTime:return 1;
    case Target::NodeWeights:return 0;
    }bad("unknown track target");
}
Target target(const std::string& s){
    static const std::map<std::string,Target> m{
        {"camera.position",Target::CameraPosition},{"camera.target",Target::CameraTarget},
        {"camera.up",Target::CameraUp},{"camera.fov_y_degrees",Target::CameraFov},
        {"node.translation",Target::NodeTranslation},{"node.rotation",Target::NodeRotation},
        {"node.scale",Target::NodeScale},{"node.weights",Target::NodeWeights}};
    auto it=m.find(s);need(it!=m.end(),"unsupported track target "+s);return it->second;
}
Curve curve(const std::string& s){
    if(s=="step")return Curve::Step;
    if(s=="linear")return Curve::Linear;
    if(s=="cubic")return Curve::Cubic;
    if(s=="bezier")return Curve::Bezier;
    bad("unsupported interpolation "+s);
}
bool controls(const Track& t){return t.curve==Curve::Bezier||(t.curve==Curve::Cubic&&!rotation(t.target));}
void check_value(Target t,const V& v,bool tangent=false){
    for(double d:v)need(std::isfinite(d)&&std::abs(d)<=1e6,"nonfinite or unbounded track component");
    if(tangent)return;
    if(rotation(t)){double l=0;for(double d:v)l+=d*d;need(std::abs(l-1)<=2e-5,"rotation key/control must be a unit XYZW quaternion");}
    if(t==Target::CameraFov)need(v[0]>0.01&&v[0]<179,"camera FOV must be in (0.01,179) degrees");
    if(t==Target::ClipTime)need(v[0]>=0&&v[0]<=3600,"clip time must be in [0,3600] seconds");
    if(t==Target::NodeScale)for(double d:v)need(std::abs(d)>=1e-6,"singular key/interpolated scale");
    if(t==Target::NodeWeights)for(double d:v)need(std::abs(d)<=8,"morph weight outside [-8,8]");
    if(t==Target::CameraUp)need(dot(xyz(v),xyz(v))>=1e-12,"zero camera up vector");
}
void validate_track(const Track& t,std::uint32_t frames,std::size_t& total){
    need(t.curve==Curve::Step||t.curve==Curve::Linear||t.curve==Curve::Cubic||t.curve==Curve::Bezier,"unknown curve mode");
    need(node_target(t.target)==bool(t.node),"node selector is required only for node tracks");
    need(!t.keys.empty()&&t.keys.size()<=frames,"track has invalid key count");
    auto w=width(t.target);if(!w)w=t.keys[0].value.size();
    need(w>0&&w<=256,"invalid weight width");
    std::uint32_t prev=0;bool first=true;
    for(auto& k:t.keys){
        need(k.frame<frames&&(first||k.frame>prev),"unordered, duplicate or out-of-range frame");
        first=false;prev=k.frame;
        need(k.value.size()==w,"wrong or inconsistent key width");
        need(controls(t)?(k.in.size()==w&&k.out.size()==w):(k.in.empty()&&k.out.empty()),"missing or inappropriate in/out controls");
        auto n=k.value.size()+k.in.size()+k.out.size();
        need(n<=max_values-total,"track value budget exceeded"); total+=n;
        check_value(t.target,k.value);
        if(controls(t)){check_value(t.target,k.in,t.curve==Curve::Cubic);check_value(t.target,k.out,t.curve==Curve::Cubic);}
    }
    // A continuous scale curve may never cross zero. Cubic Hermite is
    // converted to equivalent Bezier controls to bound each segment.
    if(t.target==Target::NodeScale&&t.curve!=Curve::Step)
        for(std::size_t i=1;i<t.keys.size();++i) for(std::size_t c=0;c<w;++c){
            auto& a=t.keys[i-1];auto& b=t.keys[i];
            const double x=a.value[c], y=b.value[c];const double sign=x>0?1:-1;
            need(sign*y>=1e-6,"continuous scale crosses zero");
            if(t.curve==Curve::Bezier)
                need(sign*a.out[c]>=1e-6&&sign*b.in[c]>=1e-6,"Bezier scale control crosses zero");
            // Hermite slopes are per frame, not per second. The same segment
            // duration used by sampling yields Bezier controls at one third.
            if(t.curve==Curve::Cubic){
                const double dt=double(b.frame-a.frame)/3;
                need(sign*(x+a.out[c]*dt)>=1e-6&&sign*(y-b.in[c]*dt)>=1e-6,"cubic scale may cross zero");
            }
        }
}
void validate(const Timeline& t){
    need(t.source_kind==SourceKind::Auto||t.source_kind==SourceKind::NativeCharacter,"unsupported source kind");
    need(!t.native_normal_map||t.source_kind==SourceKind::NativeCharacter,"native_normal_map requires native_character source kind");
    need(t.fps>=1&&t.fps<=120&&t.frames>=1&&t.frames<=max_frames,"fps/frames outside supported limits");
    need(t.tracks.size()<=1024,"track count exceeds 1024");
    need(!t.tracks.empty()||t.clip.has_value(),"timeline has neither tracks nor clip");
    std::size_t budget=0;
    for(auto& track:t.tracks){
        need(track.target!=Target::ClipTime,"clip time is only supported inside clip");
        if(t.source_kind==SourceKind::NativeCharacter)
            need(!node_target(track.target),"native_character accepts camera and authored clip/time tracks only; author local FK/morph keys with character.autorig");
        validate_track(track,t.frames,budget);
    }
    if(t.clip&&t.clip->time){need(t.clip->time->target==Target::ClipTime,"invalid clip time track");validate_track(*t.clip->time,t.frames,budget);}
}
Track parse_track(const J& j,bool clip_time){
    if(clip_time) fields(j,{"keys"},{"interpolation"});
    else fields(j,{"target","keys"},{"node","interpolation"});
    Track t;t.target=clip_time?Target::ClipTime:target(name(j.at("target")));
    if(j.contains("node"))t.node=selector(j.at("node"));
    if(j.contains("interpolation"))t.curve=curve(name(j.at("interpolation")));
    auto& keys=j.at("keys");need(keys.is_array()&&!keys.empty()&&keys.size()<=max_frames,"invalid key list");
    for(auto& k:keys){
        fields(k,{"frame","value"},{"in","out"});
        Key key;key.frame=static_cast<std::uint32_t>(count(k.at("frame"),max_frames-1,"keyframe"));
        key.value=vec(k.at("value"));
        if(k.contains("in"))key.in=vec(k.at("in"));
        if(k.contains("out"))key.out=vec(k.at("out"));
        t.keys.push_back(std::move(key));
    }
    return t;
}
// Reject duplicate JSON keys/deep input; file limits apply before allocation.
J parse_bytes(std::string_view data,std::size_t depth_limit){
    std::vector<std::set<std::string>> keys(depth_limit+2);
    return J::parse(data,[&](int depth,J::parse_event_t event,J& item){
        need(depth>=0&&static_cast<std::size_t>(depth)<=depth_limit,"JSON nesting too deep");
        if(event==J::parse_event_t::object_start)keys[depth+1].clear();
        if(event==J::parse_event_t::key)need(keys[depth].insert(item.get<std::string>()).second,"duplicate JSON key");
        return true;
    });
}
template<class T>
std::size_t resolve(const Selector& s,const T& table,const char* label){
    if(auto* p=std::get_if<std::size_t>(&s)){
        need(*p<table.size(),std::string(label)+" index out of bounds");return *p;
    }
    const auto& n=std::get<std::string>(s);std::optional<std::size_t> found;
    for(std::size_t i=0;i<table.size();++i)if(table[i].name==n){need(!found,std::string("ambiguous ")+label+" name "+n);found=i;}
    need(found.has_value(),std::string("missing ")+label+" name "+n);return *found;
}
const AnimatedAsset* animated_asset(const Project& p){
    if(auto* a=std::get_if<AnimatedAsset>(&p.source))return a;
    if(auto* n=std::get_if<character_workflow::NativeCharacter>(&p.source))return &n->animated_asset();
    return nullptr;
}
void bind(Project& p){
    validate(p.timeline);
    need((p.timeline.source_kind==SourceKind::NativeCharacter)==std::holds_alternative<character_workflow::NativeCharacter>(p.source),
         "native_character source kind does not match the loaded asset");
    const Scene& scene=base_scene(p);
    validate_scene(scene);
    auto* asset=animated_asset(p);
    if(asset)validate_asset(*asset);
    if(p.timeline.clip){
        need(asset,"clip requires animated GLB/asset");
        p.clip_index=resolve(p.timeline.clip->id,asset->clips,"clip");
    }
    std::set<std::pair<std::size_t,Target>> seen;
    for(auto& t:p.timeline.tracks){
        auto id=t.node?std::optional<std::size_t>{resolve(*t.node,scene.nodes,"node")}:std::nullopt;
        need(seen.emplace(id.value_or(scene.nodes.size()),t.target).second,"duplicate track after resolving target names");
        if(t.target==Target::NodeWeights){
            need(asset&&id&&asset->node_morph_weights[*id].size()==t.keys[0].value.size()&&!asset->node_morph_weights[*id].empty(),"morph track requires asset node with exact target count");
        } else if(id&&!asset) {
            // Leave untouched sheared scene nodes exactly as authored; only a
            // targeted static node must be decomposable to TRS.
            (void)decompose_trs(scene.nodes[*id].local);
        }
        p.nodes.push_back(id);
    }
}
V sample(const Track& t,std::uint32_t frame){
    auto hi=std::upper_bound(t.keys.begin(),t.keys.end(),frame,[](auto f,const Key& k){return f<k.frame;});
    if(hi==t.keys.begin())return hi->value;
    auto& a=*(hi-1);
    if(hi==t.keys.end()||frame==a.frame||t.curve==Curve::Step)return a.value;
    auto& b=*hi;
    const double dt=b.frame-a.frame,u=(frame-a.frame)/dt,w=1-u;
    V v(a.value.size());
    if(rotation(t.target)){
        auto qa=xyzw(a.value), qb=xyzw(b.value);
        if(t.curve==Curve::Bezier){
            // Spherical de Casteljau: short-arc slerps at every level, cubic
            // orientation controls supplied as complete unit quaternions.
            const auto p=quat_slerp(qa,xyzw(a.out),u),
                       q=quat_slerp(xyzw(a.out),xyzw(b.in),u),
                       r=quat_slerp(xyzw(b.in),qb,u);
            v=array(quat_slerp(quat_slerp(p,q,u),quat_slerp(q,r,u),u));
        }else v=array(quat_slerp(qa,qb,t.curve==Curve::Cubic?u*u*(3-2*u):u));
    }else for(std::size_t i=0;i<v.size();++i){
        if(t.curve==Curve::Linear)v[i]=std::lerp(a.value[i],b.value[i],u);
        else if(t.curve==Curve::Bezier)
            v[i]=w*w*w*a.value[i]+3*w*w*u*a.out[i]+3*w*u*u*b.in[i]+u*u*u*b.value[i];
        else v[i]=w*w*(1+2*u)*a.value[i]+w*w*u*dt*a.out[i]+u*u*(3-2*u)*b.value[i]-w*u*u*dt*b.in[i];
    }
    check_value(t.target,v);return v;
}
void apply_trs(Transform& t,Target path,const V& val){
    if(path==Target::NodeTranslation)t.translation=xyz(val);
    else if(path==Target::NodeRotation)t.rotation=quat_normalized(xyzw(val));
    else if(path==Target::NodeScale)t.scale=xyz(val);
    else bad("invalid local transform path");
}
void apply_camera(Camera& c,Target target,const V& val){
    switch(target){
    case Target::CameraPosition:c.position=xyz(val);break;
    case Target::CameraTarget:c.target=xyz(val);break;
    case Target::CameraUp:c.up=xyz(val);break;
    case Target::CameraFov:c.fov_y_degrees=val.at(0);break;
    default:bad("invalid camera target");
    }
}
void check_camera(const Camera& c){
    const auto d=c.target-c.position;
    double l=dot(d,d),u=dot(c.up,c.up),v=dot(cross(d,c.up),cross(d,c.up));
    need(std::isfinite(l)&&l>1e-12&&std::isfinite(u)&&u>1e-12&&std::isfinite(v)&&v>1e-12*l*u,
         "degenerate camera eye/target/up at evaluated frame");
}
// Native texture loader requires local relative PNG/PPM. Reject silent image
// loss, including embedded metadata-only refs, path escapes or symlinks.
fs::path relative_texture(const std::string& s){
    need(!s.empty()&&s.size()<=4096&&s.find_first_of(":\\%?#")==std::string::npos,"texture requires a literal local filename; extract embedded images first");
    for(unsigned char c:s)need(c>=32&&c!=127,"invalid texture filename");
    const fs::path rel(s);need(rel.is_relative()&&!rel.has_root_path(),"absolute texture unsupported");
    for(auto& part:rel)need(!part.empty()&&part!="."&&part!="..","invalid texture path component");
    auto ext=rel.extension();need(ext==".png"||ext==".ppm","supported external textures are PNG and PPM");
    need(rel.generic_string()==s,"noncanonical texture filename");
    return rel;
}
fs::path checked_texture(const fs::path& root,const std::string& s,const ResolveTexture& callback){
    const auto rel=relative_texture(s);
    // A snapshot caller may materialize a copy here. No file is read or
    // canonicalized prior to its explicit approval.
    const auto authorized=callback?std::optional<fs::path>{callback(s)}:std::nullopt;
    auto p=root;
    for(auto& part:rel){p/=part;need(!fs::is_symlink(p),"texture symlinks unsupported");}
    need(fs::is_regular_file(p)&&fs::file_size(p)>0&&fs::file_size(p)<=(64u<<20),"missing/oversize texture");
    auto actual=fs::canonical(p);
    if(authorized)need(fs::canonical(*authorized)==actual,"texture approval resolves a different file");
    return actual;
}
std::set<std::string> check_glb(const fs::path& file,const ResolveTexture& callback,const fs::path& root){
    // Read only JSON header/chunk, then run the existing native importer.
    // External buffer URI rejection happens before importer can read such files.
    std::ifstream in(file,std::ios::binary);std::array<unsigned char,20> h{};
    need(bool(in.read(reinterpret_cast<char*>(h.data()),h.size())),"truncated GLB header");
    auto u32=[&](std::size_t i){return std::uint32_t(h[i])|(std::uint32_t(h[i+1])<<8)|(std::uint32_t(h[i+2])<<16)|(std::uint32_t(h[i+3])<<24);};
    const auto n=u32(12);need(u32(0)==0x46546c67&&u32(4)==2&&u32(8)==fs::file_size(file)&&u32(16)==0x4e4f534a&&n>0&&n<=(16u<<20)&&n<=fs::file_size(file)-20,"invalid/oversize GLB JSON");
    std::string bytes(n,'\0');need(bool(in.read(bytes.data(),bytes.size())),"truncated GLB JSON");
    J j=parse_bytes(bytes,96);need(j.is_object(),"invalid GLB JSON");
    if(j.contains("buffers"))for(auto& b:j.at("buffers"))
        need(b.is_object()&&!b.contains("uri"),"GLB must embed geometry in native BIN chunk; external/data buffer URIs unsupported");
    std::set<std::string> dependencies;
    if(j.contains("images"))for(auto& im:j.at("images")){
        need(im.is_object()&&im.contains("uri")&&im.at("uri").is_string()&&!im.contains("bufferView"),
             "embedded glTF images unsupported; extract image channels to approved local PNG/PPM first");
        auto s=im.at("uri").get<std::string>();
        if(dependencies.insert(s).second){
            need(dependencies.size()<=256,"texture dependency count exceeds 256");
            (void)checked_texture(root,s,callback);
        }
    }
    return dependencies;
}
std::string read_exact(const fs::path& file,std::size_t limit){
    need(fs::is_regular_file(file)&&fs::file_size(file)>0&&fs::file_size(file)<=limit,"source/dependency exceeds its native input byte budget");
    std::ifstream in(file,std::ios::binary);
    std::string bytes(static_cast<std::size_t>(fs::file_size(file)), '\0');
    need(bool(in.read(bytes.data(),bytes.size()))&&in.peek()==std::char_traits<char>::eof(),"source/dependency changed or incomplete");
    return bytes;
}
std::string logical_child(const std::string& src,const std::string& child){
    bool run=src.starts_with("@run:");
    auto p=fs::path(run?src.substr(5):src).parent_path()/child;
    return (run?"@run:":"")+p.generic_string();
}
std::string logical_parent(const std::string& path){
    bool run=path.starts_with("@run:");
    return (run?"@run:":"")+fs::path(run?path.substr(5):path).parent_path().generic_string();
}
} // namespace

Timeline parse_timeline(const J& j){
    fields(j,{"schema","fps","frames","tracks"},{"clip","source_kind","native_normal_map"});
    need(j.at("schema")==schema,"unsupported timeline schema");
    Timeline t;t.fps=static_cast<std::uint32_t>(count(j.at("fps"),120,"fps"));
    t.frames=static_cast<std::uint32_t>(count(j.at("frames"),max_frames,"frames"));
    if(j.contains("source_kind")){
        auto k=name(j.at("source_kind"));
        if(k=="native_character")t.source_kind=SourceKind::NativeCharacter;
        else need(k=="auto","unsupported source kind "+k);
    }
    if(j.contains("native_normal_map")){
        t.native_normal_map=name(j.at("native_normal_map"));
        // Reject path traversal/absolute URI before seeking or invoking any
        // authorization/snapshot callback, even for an in-memory manifest.
        (void)relative_texture(*t.native_normal_map);
    }
    const auto& tracks=j.at("tracks");need(tracks.is_array()&&tracks.size()<=1024,"invalid track list");
    std::size_t total=0;
    for(auto& track:tracks){
        auto parsed=parse_track(track,false);
        validate_track(parsed,t.frames,total);
        t.tracks.push_back(std::move(parsed));
    }
    if(j.contains("clip")){
        const auto& c=j.at("clip");fields(c,{"id"},{"loop","time"});
        ClipTrack clip;clip.id=selector(c.at("id"));
        if(c.contains("loop")){need(c.at("loop").is_boolean(),"clip.loop must be boolean");clip.loop=c.at("loop").get<bool>();}
        if(c.contains("time"))clip.time=parse_track(c.at("time"),true);
        t.clip=std::move(clip);
    }
    validate(t);return t;
}
Timeline read_timeline(const fs::path& file){
    need(fs::is_regular_file(file)&&fs::file_size(file)>0&&fs::file_size(file)<=manifest_limit,"timeline must be a regular JSON file of at most 1 MiB");
    std::ifstream in(file,std::ios::binary);std::string data(static_cast<std::size_t>(fs::file_size(file)),'\0');
    need(bool(in.read(data.data(),data.size()))&&in.peek()==std::char_traits<char>::eof()&&data.find('\0')==std::string::npos,"invalid/truncated timeline");
    return parse_timeline(parse_bytes(data,24));
}
double frame_seconds(const Timeline& t,std::uint32_t frame){
    need(t.fps>=1&&t.fps<=120&&t.frames>=1&&t.frames<=max_frames&&frame<t.frames,"requested frame outside timeline");
    return static_cast<double>(frame)/t.fps;
}
const Scene& base_scene(const Project& p){
    if(auto* s=std::get_if<Scene>(&p.source))return *s;
    return animated_asset(p)->scene;
}
Project make_project(Scene s,Timeline t){
    Project p{std::move(t),std::move(s),{},{},{},std::nullopt};bind(p);return p;
}
Project make_project(AnimatedAsset s,Timeline t){
    Project p{std::move(t),std::move(s),{},{},{},std::nullopt};bind(p);return p;
}
Project load_project(const fs::path& source,const fs::path& timeline,const ResolveTexture& resolve_texture){
    auto t=read_timeline(timeline);
    need(fs::is_regular_file(source),"source must be regular file");
    auto root=fs::canonical(source).parent_path();
    Project p;
    std::set<std::string> deps;
    if(t.source_kind==SourceKind::NativeCharacter){
        need(source.extension()==".json","native_character source must be a native workflow recipe JSON");
        auto raw=read_exact(source,16u<<20);
        need(raw.find('\0')==std::string::npos,"invalid native character recipe");
        // Reject duplicate JSON members/deep malformed input. Native F2
        // parser independently validates asset identity and geometry recipe.
        (void)parse_bytes(raw,48);
        auto native=character_workflow::NativeCharacter::from_json_string(raw);
        if(t.native_normal_map){
            auto file=checked_texture(root,*t.native_normal_map,resolve_texture);
            auto bytes=read_exact(file,2u<<20);
            native=native.with_bake_normal_map(*t.native_normal_map,bytes);
            deps.insert(*t.native_normal_map);
        }
        p=Project{std::move(t),std::move(native),{},{},{},std::nullopt};
        bind(p);
    }else if(source.extension()==".glb"){
        deps=check_glb(source,resolve_texture,root);
        p=make_project(import_animated_gltf(source),std::move(t));
    }else if(source.extension()==".json")p=make_project(load_scene(source),std::move(t));
    else bad("supported source types: native scene JSON, animated GLB");
    p.asset_root=root;
    for(auto& mat:base_scene(p).materials)for(auto* s:{&mat.base_color_texture,&mat.normal_texture})
        if(!s->empty()&&deps.insert(*s).second){
            need(deps.size()<=256,"texture dependency count exceeds 256");
            (void)checked_texture(root,*s,resolve_texture);
        }
    p.texture_dependencies.assign(deps.begin(),deps.end());
    return p;
}
std::optional<Pose> evaluate_pose(const Project& p,std::uint32_t frame){
    const double seconds=frame_seconds(p.timeline,frame);
    auto* asset=animated_asset(p);
    if(!asset)return std::nullopt;
    Pose pose;
    if(p.clip_index&&p.timeline.clip){
        auto& clip=*p.timeline.clip;
        const auto time=clip.time?sample(*clip.time,frame).at(0):seconds;
        pose=sample_clip(*asset,*p.clip_index,time,clip.loop);
    }else pose=rest_pose(*asset);
    need(p.nodes.size()==p.timeline.tracks.size(),"invalid compiled track bindings");
    for(std::size_t i=0;i<p.timeline.tracks.size();++i){
        const auto& t=p.timeline.tracks[i];if(!p.nodes[i])continue;
        auto n=*p.nodes[i];auto val=sample(t,frame);
        if(t.target==Target::NodeWeights)pose.morph_weights.at(n)=std::move(val);
        else apply_trs(pose.local.at(n),t.target,val);
    }
    validate_pose(*asset,pose);return pose;
}
Scene evaluate_frame(const Project& p,std::uint32_t frame){
    (void)frame_seconds(p.timeline,frame);
    Scene s;
    if(auto* native=std::get_if<character_workflow::NativeCharacter>(&p.source)){
        s=native->evaluate(*evaluate_pose(p,frame));
    }else if(auto* a=std::get_if<AnimatedAsset>(&p.source)){
        s=bake_pose(*a,*evaluate_pose(p,frame));
    }else{
        s=base_scene(p);
        need(p.nodes.size()==p.timeline.tracks.size(),"invalid compiled bindings");
        std::map<std::size_t,Transform> changed;
        for(std::size_t i=0;i<p.timeline.tracks.size();++i){
            if(!p.nodes[i])continue;
            auto n=*p.nodes[i];const auto& t=p.timeline.tracks[i];
            auto it=changed.find(n);
            if(it==changed.end())it=changed.emplace(n,decompose_trs(s.nodes.at(n).local)).first;
            apply_trs(it->second,t.target,sample(t,frame));
        }
        for(auto& [n,x]:changed)s.nodes.at(n).local=trs_matrix(x);
    }
    for(auto& t:p.timeline.tracks)if(!node_target(t.target))apply_camera(s.camera,t.target,sample(t,frame));
    check_camera(s.camera);validate_scene(s);
    return s;
}
void register_timeline_operations(workflow::CapabilityRegistry& registry){
    using namespace workflow;
    OperationDescriptor d;
    d.id="shot.animate";d.track_phase="3.8F";
    d.summary="Evaluate one frame of a typed native timeline to an independent renderable scene.";
    d.permission=PermissionLevel::Write;d.backends={"cpu"};
    d.input_roles={"source","timeline","textures"};d.output_roles={"output_scene"};
    d.cli_equivalents={"workflow execute (shot.animate)"};
    d.sdk_equivalents={"workflow_execute"};d.mcp_equivalents={"workflow_execute"};
    d.limits={"1..3600 frames","1..120 fps","1024 tracks, 262144 total scalar values, 1 MiB timeline","native scene JSON, BIN-only animated GLB, or explicit self-contained native_character recipe","embedded cameras/textures and sparse glTF unsupported","native character supports authored clip/time and camera tracks; optional authenticated C normal map (2 MiB)","textured output must preserve source parent","outputs subject to native scene-v1 limits"};
    d.approximations={"TRS, morph-then-LBS and existing native clip sampling; no animation retargeting, physics, blending or automatic collision repair","cubic quaternion uses eased slerp; Bezier quaternion spherical de Casteljau","native character preserves authored D optical layers/groom/accessories and authenticated C normal; no animated albedo or cloth simulation"};
    d.params={{"source","path",true,"Native scene JSON, animated GLB, or native character workflow recipe JSON",{},{}},
              {"timeline","path",true,"Separate typed timeline JSON",{},{}},
              {"textures","array",false,"Exact declared local image file dependencies (project-relative or @run paths)",{},R"({"maxItems":256})"},
              {"frame","integer",false,"Zero-based frame","0",R"({"minimum":0,"maximum":3599})"},
              {"output_scene","path",true,"New native Scene JSON",{}, {}}};
    registry.register_operation({std::move(d),
        [](const J&,const fs::path&,const std::map<std::string,std::uint64_t>&){
            ResourceEstimate e;e.estimated_output_bytes_max=32u<<20;e.output_size_confidence="bounded_upper_estimate";
            e.estimated_ram_bytes=768u<<20;e.estimated_seconds_min=.01;e.estimated_seconds_max=60;e.time_basis="native_evaluation_budget_heuristic";
            e.notes={"No rendering. Asset import and pose bake cost depend on mesh size; manifest/source shape validated during execution."};return e;},
        [](const J& j,const StageContext& ctx){
            const auto source=j.at("source").get<std::string>(), path=j.at("timeline").get<std::string>(), out=j.at("output_scene").get<std::string>();
            std::set<std::string> listed,used;
            if(j.contains("textures")){
                need(j.at("textures").is_array()&&j.at("textures").size()<=256,"invalid texture dependency list");
                for(auto& x:j.at("textures"))need(x.is_string()&&listed.insert(x.get<std::string>()).second,"duplicate/invalid texture dependency");
            }
            if(ctx.should_cancel&&ctx.should_cancel())bad("cancelled before import");
            auto p=load_project(ctx.resolve_input(source),ctx.resolve_input(path),
                [&](const std::string& s){auto logical=logical_child(source,s);
                    need(listed.contains(logical),"undeclared texture dependency: "+logical);
                    used.insert(logical);return ctx.resolve_input(logical);});
            need(used==listed,"declared texture dependencies do not match source");
            need(p.texture_dependencies.empty()||logical_parent(source)==logical_parent(out),"texture-root mismatch; output_scene must be beside source");
            auto frame=static_cast<std::uint32_t>(count(j.value("frame",J(0)),max_frames-1,"frame"));
            if(ctx.should_cancel&&ctx.should_cancel())bad("cancelled before evaluation");
            auto s=evaluate_frame(p,frame);
            if(ctx.should_cancel&&ctx.should_cancel())bad("cancelled before publication");
            save_scene(s,ctx.register_output_file(out));
            ExtensionResult r;r.published_outputs={out};
            r.metrics_json=J{{"frame",frame},{"seconds",frame_seconds(p.timeline,frame)},{"fps",p.timeline.fps},{"frames",p.timeline.frames},
              {"nodes",s.nodes.size()},{"meshes",s.meshes.size()},{"textures",p.texture_dependencies.size()},{"animated_asset",animated_asset(p)!=nullptr},
              {"native_character",p.timeline.source_kind==SourceKind::NativeCharacter},
              {"native_normal_map",p.timeline.native_normal_map.has_value()}}.dump();
            return r;
        }});
}
} // namespace meshyni::shot_timeline
