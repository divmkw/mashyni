#include "meshyni/character_workflow.hpp"
#include "meshyni/character_fit.hpp"
#include "meshyni/character_topology.hpp"
#include "meshyni/character_bake.hpp"
#include "meshyni/character_material.hpp"
#include "meshyni/character_groom.hpp"
#include "meshyni/character_rig.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/workflow.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cerrno>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace meshyni::character_workflow {
namespace {
namespace fs=std::filesystem;
namespace ca=character_anatomy;
namespace cf=character_fit;
namespace ct=character_topology;
namespace cb=character_bake;
namespace cg=character_groom;
namespace cm=character_material;
namespace cr=character_rig;
namespace wf=workflow;
using J=nlohmann::json;
constexpr const char* asset_schema="meshyni.character_workflow_asset.v1";
constexpr std::size_t max_json=16u<<20;
void need(bool b,const std::string& m){if(!b)throw std::invalid_argument("character workflow: "+m);}
void cancel(const wf::StageContext& c){if(c.should_cancel&&c.should_cancel())throw wf::WorkflowIssue("cancelled","Character stage cancelled between native operations");}
void keys(const J& j,std::initializer_list<std::string_view> set){
    need(j.is_object(),"expected object");
    for(auto it=j.begin();it!=j.end();++it)
        need(std::find(set.begin(),set.end(),it.key())!=set.end(),"unsupported field: "+it.key());
}
unsigned uval(const J& j,const char* k,unsigned d,unsigned lo,unsigned hi){
    if(!j.contains(k))return d;
    const auto& x=j.at(k);need(x.is_number_integer()&&!x.is_boolean(),"expected integer "+std::string(k));
    auto n=x.get<double>();need(n>=lo&&n<=hi,"out of bounds "+std::string(k));
    return x.get<unsigned>();
}
double num(const J& j,const char* k,double d,double lo,double hi){
    if(!j.contains(k))return d;
    auto x=j.at(k).get<double>();need(std::isfinite(x)&&x>=lo&&x<=hi,"out of bounds "+std::string(k));return x;
}
bool flag(const J& j,const char* k,bool d=false){
    if(!j.contains(k))return d;
    need(j[k].is_boolean(),"expected boolean "+std::string(k));return j[k].get<bool>();
}
std::string str(const J& j,const char* k){
    auto x=j.at(k).get<std::string>();need(!x.empty()&&x.size()<=4096&&x.find('\0')==std::string::npos,"invalid string "+std::string(k));return x;
}
std::string read_text(const fs::path& p,std::size_t cap=max_json){
    std::ifstream f(p,std::ios::binary|std::ios::ate);
    need(bool(f)&&f.tellg()>=0&&std::uint64_t(f.tellg())<=cap,"input is not readable or exceeds size limit");
    auto n=std::size_t(f.tellg());std::string data(n,'\0');f.seekg(0);
    if(n)f.read(data.data(),std::streamsize(n));
    need(bool(f)&&f.peek()==std::char_traits<char>::eof(),"input changed during read");
    return data;
}
J parse(const std::string& raw){
    need(raw.size()<=max_json&&raw.find('\0')==std::string::npos,"invalid/big JSON");
    return J::parse(raw,[](int depth,J::parse_event_t,J&){need(depth<=48,"JSON nesting exceeds 48");return true;});
}
void write_json(const fs::path& p,const J& j){
    auto raw=j.dump();need(raw.size()<=max_json,"asset/report exceeds 16 MiB cap");
    need(!fs::exists(p)&&!fs::is_symlink(p),"output must be fresh");
    std::ofstream f(p,std::ios::binary);need(bool(f),"cannot write staged output");f<<raw<<"\n";f.close();need(bool(f),"output write failed");
}
void out_json(const wf::StageContext& c,const J& p,const J& j,const char* role="output"){
    write_json(c.register_output_file(str(p,role)),j);
}
// Stable deterministic identity for data/geometry recipes, not a security hash.
// Workflow kernel SHA-256 separately protects real file/checkpoint integrity.
struct Key {
    std::uint64_t h=14695981039346656037ULL;
    void byte(unsigned char b){h=(h^b)*1099511628211ULL;}
    void text(std::string_view s){for(unsigned char x:s)byte(x);}
    void integer(std::uint64_t n){for(int i=0;i<8;++i){byte(static_cast<unsigned char>(n&255));n>>=8;}}
    void real(double n){integer(std::bit_cast<std::uint64_t>(n==0?0.0:n));}
    std::string value()const{std::ostringstream s;s<<std::hex<<std::setw(16)<<std::setfill('0')<<h;return s.str();}
};
std::string digest(std::string_view s){Key k;k.text(s);return k.value();}
std::string mesh_id(const ca::CharacterMesh& m){
    Key h;h.integer(m.skin.vertices.size());h.integer(m.skin.indices.size());
    for(auto&i:m.skin.vertices){for(double x:{i.position.x,i.position.y,i.position.z,i.uv.x,i.uv.y})h.real(x);}
    for(auto i:m.skin.indices)h.integer(i);
    for(auto r:m.vertex_regions)h.integer(static_cast<unsigned>(r));
    for(auto r:m.triangle_regions)h.integer(static_cast<unsigned>(r));
    for(auto& [n,v]:m.loops){h.text(n);h.integer(v.size());for(auto i:v)h.integer(i);}
    return h.value();
}
std::string asset_id(J j){j.erase("asset_id");return digest(j.dump());}
struct Asset {
    J data;
    ca::CharacterDocument doc;
    std::uint64_t rev;
};
Asset parse_asset_raw(std::string raw){
    auto j=parse(raw);
    keys(j,{"schema","asset_id","character_document","revision_id","reference_alignment","reference_fingerprint","history","fit_report","topology","bake","groom","rig"});
    need(j.at("schema")==asset_schema,"wrong native character asset schema");
    need(j.at("asset_id")==asset_id(j),"asset identity mismatch; use an authored revision, not manually altered recipe");
    auto hist=j.at("history");need(hist.is_array()&&!hist.empty()&&hist.size()<=24,"invalid revision history");
    auto doc=ca::CharacterDocument::from_json_string(j.at("character_document").dump());
    auto r=j.at("revision_id").get<std::uint64_t>();
    need(r==doc.head_revision(),"asset revision must be the immutable document head");
    (void)doc.revision(r);
    return {std::move(j),std::move(doc),r};
}
Asset load_asset(const wf::StageContext& c,const J& p,const char* role="asset"){
    return parse_asset_raw(read_text(c.resolve_input(str(p,role))));
}
void update(Asset& a,const char* op){
    need(a.data["history"].size()<24,"asset workflow history limit (24) exceeded");
    a.data["history"].push_back({{"op",op},{"parent_asset_id",a.data.at("asset_id")}});
    a.data["asset_id"]=asset_id(a.data);
}
ca::CharacterMesh canonical_at(const Asset& a,unsigned res){
    if(a.doc.revision(a.rev).proportions.resolution==res)return a.doc.evaluate(a.rev);
    auto copy=a.doc;auto p=a.doc.revision(a.rev).proportions;p.resolution=res;
    return copy.evaluate(copy.add_proportions_revision(a.rev,p,"workflow_resolution_eval"));
}
unsigned base_resolution(const Asset& a){
    if(!a.data.contains("topology"))return a.doc.revision(a.rev).proportions.resolution;
    return a.data["topology"].at("tier")=="high"?2:1;
}
ca::CharacterMesh canonical(const Asset& a){return canonical_at(a,base_resolution(a));}
ct::CharacterTopologyAsset make_topology(const Asset& a,const J& recipe){
    const auto tier=str(recipe,"tier");need(tier=="high"||tier=="medium"||tier=="low"||tier=="preview","invalid LOD tier");
    ct::UvUnwrapOptions opts;opts.resolution=uval(recipe,"uv_resolution",512,256,1024);
    auto m=canonical_at(a,tier=="high"?2:1);
    auto t=ct::unwrap_character_uvs(m,opts);
    if(tier=="low"||tier=="preview"){
        ct::LodSpec s;
        s.tier=tier=="low"?ct::LodTier::Low:ct::LodTier::Preview;
        s.target_triangle_ratio=tier=="low"?.35:.16;s.min_triangles=tier=="low"?3000:1500;
        s.max_geometric_error_m=tier=="low"?.010:.025;
        s.protect_joint_loops=tier=="low";s.protect_region_boundaries=tier=="low";
        t=ct::decimate_character_lod(t,s);
    }
    need(t.topology_report.valid()&&t.skin_uv_report.valid(),"retopology/UV validation failed");
    if(recipe.contains("geometry_id"))need(recipe.at("geometry_id")==mesh_id(t.character),"regenerated topology is not the recorded asset");
    return t;
}
ct::CharacterTopologyAsset topology(const Asset& a){
    need(a.data.contains("topology"),"first run character.retopologize");
    return make_topology(a,a.data.at("topology"));
}
cm::Appearance appearance(const J& p){
    keys(p,{"skin_linear","iris_linear","melanin","hemoglobin","seed"});
    cm::Appearance a;
    auto vec=[&](const char* k,Vec3 def){if(!p.contains(k))return def;const auto& x=p[k];need(x.is_array()&&x.size()==3,"color must be RGB");Vec3 q{x[0].get<double>(),x[1].get<double>(),x[2].get<double>()};for(double v:{q.x,q.y,q.z})need(std::isfinite(v)&&v>=0&&v<=1,"invalid linear color");return q;};
    a.skin_linear=vec("skin_linear",a.skin_linear);a.iris_linear=vec("iris_linear",a.iris_linear);
    a.melanin=num(p,"melanin",a.melanin,0,1);a.hemoglobin=num(p,"hemoglobin",a.hemoglobin,0,1);
    a.seed=uval(p,"seed",a.seed,0,1000000);return a;
}
cg::GroomSettings groom_settings(const J& p){
    cg::GroomSettings g;g.scalp_strands=uval(p,"scalp_strands",300,1,900);
    g.seed=uval(p,"seed",37,0,1000000);return g;
}
J groom_report(const cg::Design& d,const cg::Evaluation& e){
    J fibers=J::array();
    for(std::size_t i=0;i<3;++i)fibers.push_back({{"anchors",d.fibers[i].size()},{"triangles",e.fibers[i].mesh.indices.size()/3},{"root_gap_m",e.fibers[i].stats.max_root_gap_m}});
    return {{"fibers",fibers},{"garment_triangles",e.garment.indices.size()/3},{"eyewear_triangles",e.eyewear.indices.size()/3},
        {"root_gap_m",e.max_root_gap_m},{"ear_contact_gap_m",e.max_ear_contact_distance_m},{"nasal_contact_gap_m",e.max_nasal_contact_distance_m},
        {"min_bound_garment_clearance_m",e.min_garment_signed_clearance_m},{"garment_vertices_below_support",e.garment_vertices_below_support},
        {"limitations",{"Synthetic bound groom, vest and open spectacles; no inferred hairstyle, cloth drape or collision repair.","Scalp strands capped at 900 in F workflow to bound scene JSON bytes."}}};
}
cr::Settings rig_settings(const J& p){
    cr::Settings s;s.facial_shapes=flag(p,"facial_shapes",true);return s;
}
Pose pose_controls(const cr::Rig& r,const J& p){
    keys(p,{"fk","shapes"});
    auto out=rest_pose(r.asset);
    if(p.contains("fk")){
        auto& fk=p["fk"];need(fk.is_object()&&fk.size()<=64,"invalid FK controls");
        for(auto it=fk.begin();it!=fk.end();++it)cr::set_fk(r,out,it.key(),it.value().get<double>());
    }
    if(p.contains("shapes")){
        auto& sh=p["shapes"];need(sh.is_object()&&sh.size()<=32,"invalid face shapes");
        for(auto it=sh.begin();it!=sh.end();++it)cr::set_shape(r,out,it.key(),it.value().get<double>());
    }
    return out;
}
cr::Rig make_rig(const ca::CharacterMesh& mesh,const J& recipe){
    auto r=cr::build(mesh,rig_settings(recipe));
    if(recipe.contains("motion")){
        auto& motion=recipe["motion"];keys(motion,{"name","frames"});
        auto name=str(motion,"name");need(name.size()<=80,"clip name exceeded 80 chars");
        auto& frames=motion.at("frames");need(frames.is_array()&&frames.size()>=2&&frames.size()<=96,"motion requires 2..96 frames");
        std::vector<cr::Frame> samples;
        double prev=-1;
        for(auto& f:frames){
            keys(f,{"seconds","fk","shapes"});
            double t=f.at("seconds").get<double>();need(std::isfinite(t)&&t>=0&&t<=120&&t>prev,"clip times must strictly increase in [0,120]s");
            auto controls=f;controls.erase("seconds");samples.push_back({t,pose_controls(r,controls)});prev=t;
        }
        need(samples[0].seconds==0,"clip first frame must start at 0 seconds");
        r.asset.clips.push_back(cr::record_clip(r,samples,name));
    }
    validate_asset(r.asset);return r;
}
J rig_report(const cr::Rig& r){
    double maxerr=0;
    for(auto& b:r.asset.bindings)for(auto& v:b.vertices){
        double total=0;for(double w:v.weights)total+=w;
        maxerr=std::max(maxerr,std::abs(total-1));
    }
    need(maxerr<=1e-5,"skin weight normalization gate failed");
    J joints=J::array(),shapes=J::array(),clips=J::array();
    for(auto& j:r.joints)joints.push_back({{"name",j.name},{"parent",j.parent},{"axis",{j.axis.x,j.axis.y,j.axis.z}},{"bind_m",{j.bind.x,j.bind.y,j.bind.z}},{"limits_rad",{j.min_rad,j.max_rad}}});
    for(auto& [n,i]:r.shapes)shapes.push_back({{"name",n},{"index",i}});
    for(auto& c:r.asset.clips)clips.push_back({{"name",c.name},{"duration",c.duration},{"channels",c.channels.size()}});
    return {{"joints",joints},{"shapes",shapes},{"clips",clips},{"binding_count",r.asset.bindings.size()},{"max_weight_sum_error",maxerr}};
}
cr::Rig rig(const Asset& a,const ca::CharacterMesh& m){
    need(a.data.contains("rig"),"first run character.autorig");
    return make_rig(m,a.data["rig"]);
}
// Transfer from the same canonical source to C seam-split and/or reduced LOD
// using the actual C canonical provenance; preserve the native named rig.
cr::Rig retarget_mesh(cr::Rig r,const ca::CharacterMesh& base,const ct::CharacterTopologyAsset& t){
    std::vector<std::uint32_t> map;
    map.reserve(t.split_to_canonical.size());
    for(auto id:t.split_to_canonical){
        need(id<t.source_canonical_map.size(),"invalid split/canonical provenance");
        auto src=t.source_canonical_map[id];need(src<base.skin.vertices.size(),"LOD source vertex out of range");
        map.push_back(src);
    }
    const auto body=r.asset.bindings.front().mesh;
    r.asset=cb::transfer_animated_asset(r.asset,body,t.character.skin,map,base.vertex_regions,t.character.vertex_regions);
    validate_asset(r.asset);return r;
}
wf::ExtensionResult result(const J& p,J metrics,std::vector<std::string> warnings={},std::vector<std::string> outputs={}){
    if(outputs.empty())outputs.push_back(str(p,"output"));
    return {std::move(outputs),metrics.dump(),std::move(warnings)};
}
wf::ExtensionResult fit_op(const J& p,const wf::StageContext& c){
    keys(p,{"reference_manifest","output"});cancel(c);
    auto raw=read_text(c.resolve_input(str(p,"reference_manifest")));auto spec=parse(raw);
    keys(spec,{"schema","initial_proportions","options","active_parameters","views","annotations","synthetic_ground_truth_proportions"});
    for(const auto& v:spec.at("views")){
        keys(v,{"name","width","height","held_out","auto_select_silhouette_support","silhouette_weight","calibration","appearance","weak_seed","pose_anchors","camera","silhouette_rows","silhouette_vertices"});
        if(v.contains("pose_anchors"))need(v.at("pose_anchors").is_array()&&v.at("pose_anchors").size()<=512,"F fit bounds pose anchors");
    }
    for(const auto& v:spec.at("annotations"))keys(v,{"view","landmark","vertex","visibility","pixel","normal","weight"});
    need(spec.at("views").is_array()&&spec.at("views").size()<=8,"F fit accepts at most 8 views");
    need(spec.at("annotations").is_array()&&spec.at("annotations").size()<=512,"F fit accepts at most 512 annotations");
    if(spec.contains("options")){
        auto& opts=spec["options"];(void)uval(opts,"outer_iterations",3,1,4);(void)uval(opts,"max_inner_iterations",48,1,64);
    }
    // JSON request contract has no arbitrary files or custom native shape channels.
    auto solved=cf::fit_character_from_json_string(raw);
    auto& f=solved.result;need(f.converged,"fit not converged; adjust calibrated correspondences or reduce parameter count");
    auto report=parse(cf::fit_result_to_json_string(f));
    auto doc=ca::CharacterDocument::create(solved.initial_proportions,"reference_initial");
    // Keep the editable mesh in its canonical metre/body frame and explicitly
    // retain the calibration-to-reference similarity. World fit offsets must
    // be rescaled before recording (never discard them as a report-only fit).
    need(std::isfinite(f.global_similarity.scale)&&f.global_similarity.scale>0,"invalid reference alignment");
    auto record=f;
    for(auto& d:record.local_fit_offsets_m)d=d*(1.0/f.global_similarity.scale);
    auto rev=cf::record_fit_revision(doc,doc.head_revision(),record,"calibrated_fit");
    auto final=doc.evaluate(rev);
    need(final.skin.indices==f.fitted_character.skin.indices&&final.vertex_regions==f.fitted_character.vertex_regions,"fit document topology differs from result");
    double err=0;for(std::size_t i=0;i<final.skin.vertices.size();++i){
        auto v=ref::apply(f.global_similarity,final.skin.vertices[i].position)-f.fitted_character.skin.vertices[i].position;
        err=std::max(err,std::hypot(v.x,v.y,v.z));
    }
    need(err<1e-7,"native fit cannot be fully represented in editable document");
    need(ca::validate_character(final,false).valid(),"fitted document invalid");
    J j={{"schema",asset_schema},{"character_document",parse(doc.to_json_string())},{"revision_id",rev},{"reference_alignment",report.at("global_similarity")},{"reference_fingerprint",digest(raw)},{"history",J::array({{{"op","character.fit"},{"parent_asset_id",nullptr}}})},{"fit_report",report}};
    j["asset_id"]=asset_id(j);cancel(c);out_json(c,p,j);
    return result(p,{{"asset_id",j["asset_id"]},{"document_revision",rev},{"document_reconstruction_max_m",err},{"fit",report}},
        {"Requires calibrated labeled landmarks/masks; not automated photo-to-human reconstruction. Reference-space similarity retained; exported character stays in canonical authoring metres."});
}
wf::ExtensionResult topo_op(const J& p,const wf::StageContext& c){
    keys(p,{"asset","output","tier","uv_resolution"});auto a=load_asset(c,p);cancel(c);
    J recipe={{"tier",p.value("tier",std::string("medium"))},{"uv_resolution",uval(p,"uv_resolution",512,256,1024)}};
    auto t=make_topology(a,recipe);recipe["geometry_id"]=mesh_id(t.character);
    recipe["report"]=parse(ct::topology_report_to_json_string(t));a.data["topology"]=recipe;
    // Old derived data is not valid on changed topology; refuse silent reuse.
    std::vector<std::string> invalidated;
    for(const char* k:{"bake","groom","rig"})if(a.data.erase(k))invalidated.emplace_back(k);
    update(a,"character.retopologize");cancel(c);out_json(c,p,a.data);
    return result(p,{{"asset_id",a.data["asset_id"]},{"topology",recipe},{"invalidated",invalidated}},
        {"Uses structured anatomical topology + semantic LOD, not arbitrary photo/soup quad retopology."});
}
wf::ExtensionResult bake_op(const J& p,const wf::StageContext& c){
    keys(p,{"low_asset","high_asset","output","bundle","bake_resolution"});auto a=load_asset(c,p,"low_asset");auto hi=load_asset(c,p,"high_asset");
    cancel(c);auto low=topology(a);auto high=canonical_at(hi,2);cb::HighSurfaceSource src;
    src.mesh=std::move(high.skin);src.vertex_regions=std::move(high.vertex_regions);src.triangle_regions=std::move(high.triangle_regions);
    // Explicit synthetic material source, no photographic/albedo inference.
    src.material_base_color={.56,.285,.194};src.material_roughness=.5;src.has_explicit_albedo_source=true;src.has_explicit_roughness_source=true;
    cb::CorrespondenceOptions co;co.max_distance_m=.05;
    auto corr=cb::build_correspondence(low.character.skin,src,low.character.vertex_regions,co);
    need(corr.unmatched_count==0&&corr.region_mismatch_count==0,"incompatible low/high surface correspondence; use same template and close fitted revisions");
    cb::BakeOptions opts;opts.resolution=uval(p,"bake_resolution",256,64,512);opts.max_allowed_miss_fraction=.02;opts.gutter_dilation_px=3;
    auto baked=cb::bake_character_maps(low,src,opts);cancel(c);
    need(baked.diagnostics.covered_texels>0&&baked.diagnostics.hit_rate>=.98,"detail bake coverage gate failed");
    auto dir=c.register_output_dir(str(p,"bundle"));
    // The native exporter requires a fresh directory. Create its private
    // scratch bundle, then copy the known regular files into the flat
    // StageContext-owned output directory (checkpoint inventory contract).
    auto scratch=c.stage_work_dir/"native_bake_maps";
    auto bundle=cb::export_bake_bundle(scratch,baked,opts.export_ppm_maxval);
    for(const auto& leaf:{bundle.normal_file,bundle.albedo_file,bundle.roughness_file,
                         bundle.displacement_json_file,bundle.displacement_pfm_file,
                         bundle.mask_file,bundle.manifest_file}){
        need(fs::path(leaf).filename()==leaf&&fs::is_regular_file(scratch/leaf)&&!fs::is_symlink(scratch/leaf),"unsafe native bake artifact");
        need(fs::copy_file(scratch/leaf,dir/leaf),"cannot stage native bake artifact");
    }
    J files=J::object();
    for(const auto& leaf:{bundle.normal_file,bundle.albedo_file,bundle.roughness_file,
                         bundle.displacement_json_file,bundle.displacement_pfm_file,
                         bundle.mask_file,bundle.manifest_file}){
        const auto bytes=read_text(dir/leaf);
        files[leaf]={{"bytes",bytes.size()},{"content_id",digest(bytes)}};
    }
    auto rep=parse(cb::bake_result_to_json_string(baked));
    J meta={{"schema","meshyni.character_workflow_bake.v1"},{"low_asset_id",a.data["asset_id"]},{"high_asset_id",hi.data["asset_id"]},{"high_resolution",2},{"low_geometry_id",mesh_id(low.character)},{"maps_relative","bake_manifest.json"},{"files",files},{"material_source","synthetic constant color/roughness"},{"bake",rep},{"correspondence",{{"matched",corr.matched_count},{"unmatched",corr.unmatched_count},{"p95_distance_m",corr.p95_distance_m},{"max_distance_m",corr.max_distance_m},{"deterministic_hash",corr.deterministic_hash}}}};
    write_json(dir/"manifest.json",meta);a.data["bake"]=meta;update(a,"character.surface_bake");
    cancel(c);out_json(c,p,a.data);
    return result(p,{{"asset_id",a.data["asset_id"]},{"bake",meta}},
        {"Maps are a durable separate bundle; no automatic material projection from photos. Displacement/roughness maps retained but unsupported as native scene v1 textures."},{str(p,"output"),str(p,"bundle")});
}
wf::ExtensionResult groom_op(const J& p,const wf::StageContext& c){
    keys(p,{"asset","output","scalp_strands","seed","appearance"});auto a=load_asset(c,p);cancel(c);
    auto m=canonical(a);J recipe={{"scalp_strands",uval(p,"scalp_strands",300,1,900)},{"seed",uval(p,"seed",37,0,1000000)},{"appearance",p.value("appearance",J::object())}};
    (void)appearance(recipe["appearance"]);auto design=cg::bind(m,groom_settings(recipe));auto g=cg::evaluate(design,m.skin);
    recipe["canonical_geometry_id"]=mesh_id(m);recipe["report"]=groom_report(design,g);
    a.data["groom"]=recipe;update(a,"character.groom");cancel(c);out_json(c,p,a.data);
    return result(p,{{"asset_id",a.data["asset_id"]},{"groom",recipe}},
        {"Bound procedural strands, synthetic vest and spectacles; not reference hairstyle reconstruction or cloth simulation."});
}
wf::ExtensionResult autorig_op(const J& p,const wf::StageContext& c){
    keys(p,{"asset","output","facial_shapes","motion"});auto a=load_asset(c,p);cancel(c);auto base=canonical(a);
    J recipe={{"facial_shapes",flag(p,"facial_shapes",true)}};
    if(p.contains("motion"))recipe["motion"]=p["motion"];
    auto r=make_rig(base,recipe);
    recipe["canonical_geometry_id"]=mesh_id(base);recipe["report"]=rig_report(r);
    if(a.data.contains("topology")){
        auto t=topology(a);auto target=retarget_mesh(r,base,t);
        recipe["lod_binding_report"]=rig_report(target);
    }
    a.data["rig"]=recipe;update(a,"character.autorig");cancel(c);out_json(c,p,a.data);
    return result(p,{{"asset_id",a.data["asset_id"]},{"rig",recipe}},
        {"Native semantic hinge rig and recorded FK/morph keys; arbitrary imported skeleton retarget and animated cloth are not automatic."});
}
J anatomy_report(const ca::CharacterValidation& v){
    return {{"valid",v.valid()},{"closed",v.closed_oriented},{"finite",v.finite},{"components",v.components},{"boundary_edges",v.boundary_edges},{"nonmanifold_edges",v.nonmanifold_edges},{"nonmanifold_vertices",v.nonmanifold_vertices},{"degenerate_faces",v.degenerate_faces},{"winding_conflicts",v.winding_conflicts},{"bad_normals",v.bad_normals},{"self_intersections",v.self_intersections?J(*v.self_intersections):J(nullptr)},{"eyeball_clearance_m",v.min_globe_clearance_m},{"min_foot_y_m",v.min_foot_y_m}};
}
wf::ExtensionResult validate_op(const J& p,const wf::StageContext& c){
    keys(p,{"asset","output","deep","pose"});auto a=load_asset(c,p);cancel(c);auto base=canonical(a);
    bool deep=flag(p,"deep");
    auto av=ca::validate_character(base,deep,150000000);bool valid=av.valid();
    J rep={{"schema","meshyni.character_workflow_validation.v1"},{"asset_id",a.data["asset_id"]},{"anatomy",anatomy_report(av)},{"deep",deep},{"pose_tested",p.contains("pose")?"specified pose":"neutral/rest"},{"limitations",{"Reports tested asset and pose only; no guarantee for every motion, real-photo likeness, or solid-inside checks."}}};
    if(a.data.contains("topology")){
      auto t=topology(a);rep["topology"]=parse(ct::topology_report_to_json_string(t));
    }
    Mesh posed=base.skin;auto pose_cfg=p.value("pose",J::object());
    if(a.data.contains("rig")){
        auto r=rig(a,base);rep["rig"]=rig_report(r);
        auto pose=pose_controls(r,pose_cfg);auto scene=bake_pose(r.asset,pose);posed=scene.meshes.at(0);
        auto d=cr::inspect_deformation(base.skin,posed);valid=valid&&!d.degenerate&&!d.different_orientation;
        rep["deformation"]={{"triangles",d.triangles},{"degenerate",d.degenerate},{"different_orientation",d.different_orientation},{"p95_stretch",d.p95_stretch},{"max_stretch",d.max_stretch},{"min_area_ratio",d.min_area_ratio}};
        if(deep){
            auto pos=base;pos.skin=posed;auto world=pose_world(r.asset,pose);
            for(std::size_t e=0;e<2;++e){
                pos.eyes[e]=scene.meshes.at(e+1);
                const auto it=std::find_if(r.asset.bindings.begin(),r.asset.bindings.end(),[&](auto& b){return b.mesh==e+1;});
                need(it!=r.asset.bindings.end(),"eye rigid binding missing");
                const auto& influence=it->vertices.at(0);auto k=influence.joints[0];
                const auto& skin=r.asset.skins.at(it->skin);
                auto xf=multiply(inverse_affine(world.at(it->node)),multiply(world.at(skin.joints.at(k)),skin.inverse_bind.at(k)));
                pos.eye_centers[e]=transform_point(xf,base.eye_centers[e]);
            }
            auto q=ca::validate_character(pos,true,150000000);rep["posed_anatomy"]=anatomy_report(q);valid=valid&&q.valid();
        }
    }else need(pose_cfg.empty(),"pose requires character.autorig");
    if(a.data.contains("groom")){
        auto d=cg::bind(base,groom_settings(a.data["groom"]));auto g=cg::evaluate(d,posed);
        rep["groom"]=groom_report(d,g);valid=valid&&g.garment_vertices_below_support==0&&g.max_root_gap_m<=.005&&g.max_ear_contact_distance_m<=.005&&g.max_nasal_contact_distance_m<=.005;
        if(deep){
            auto gq=cg::inspect_crossings(posed,g.garment);auto eq=cg::inspect_crossings(posed,g.eyewear);
            rep["crossings"]={{"body_garment_pairs",gq.touching_or_crossing_pairs},{"body_eyewear_pairs",eq.touching_or_crossing_pairs}};
            valid=valid&&!gq.touching_or_crossing_pairs&&!eq.touching_or_crossing_pairs;
        }
    }
    rep["valid"]=valid;cancel(c);out_json(c,p,rep);
    std::vector<std::string> warnings={"Report validates one tested pose only. Deep=false omits intersection search; no likeness test."};
    if(!valid)warnings.push_back("CHARACTER VALIDATION FAILED; inspect reported metrics before export/production.");
    return result(p,rep,warnings);
}
// Verify the current recipe identity and actual bytes, not an untrusted
// external bundle filename. The workflow's directory receipt additionally
// verifies its SHA-256 snapshot; content_id here is deterministic FNV identity.
const J& checked_bake_file(const Asset& a,const ct::CharacterTopologyAsset& t,const char* leaf){
    need(a.data.contains("bake"),"asset has no recorded C bake");
    const auto& b=a.data.at("bake");
    need(b.at("schema")=="meshyni.character_workflow_bake.v1"&&
         b.at("low_geometry_id")==mesh_id(t.character),"bake does not match current topology");
    return b.at("files").at(leaf);
}
void verify_contents(const J& entry,std::string_view bytes){
    need(entry.at("bytes").get<std::size_t>()==bytes.size()&&
         entry.at("content_id")==digest(bytes),"C texture bytes differ from recorded bake");
}
std::string local_texture_name(const J& p,const char* role){
    auto map=fs::path(str(p,role)),scene=fs::path(str(p,"output"));
    need(map.parent_path()==scene.parent_path()&&map.filename()!=scene.filename()&&map.extension()==".ppm","texture output must be a fresh .ppm sibling of scene output");
    auto name=map.filename().string();
    if(name.starts_with("@run:"))name=name.substr(5);
    need(!name.empty()&&name.find_first_of(":\\%?#")==std::string::npos,"invalid texture output basename");
    return name;
}
std::string read_flat_no_follow(const fs::path& dir,const char* leaf,std::size_t cap){
    struct Fd{int n{-1};~Fd(){if(n>=0)::close(n);}};
    need(fs::path(leaf).filename()==leaf,"invalid flat member name");
    Fd d{::open(dir.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW)};
    need(d.n>=0,"cannot pin approved flat C bundle");
    Fd f{::openat(d.n,leaf,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK)};
    struct stat st{};
    need(f.n>=0&&::fstat(f.n,&st)==0&&S_ISREG(st.st_mode)&&st.st_size>=0&&std::uint64_t(st.st_size)<=cap,"unsafe or oversized C bundle member");
    std::string bytes(std::size_t(st.st_size),char(0));std::size_t used=0;
    while(used<bytes.size()){
        auto got=::read(f.n,bytes.data()+used,bytes.size()-used);
        if(got<0&&errno==EINTR)continue;
        need(got>0,"C bundle member changed during read");used+=std::size_t(got);
    }
    char extra{};ssize_t got;
    do{got=::read(f.n,&extra,1);}while(got<0&&errno==EINTR);
    need(got==0,"C bundle member changed size");return bytes;
}
void stage_verified_map(const wf::StageContext& c,const J& p,const Asset& a,const ct::CharacterTopologyAsset& t,const fs::path& bundle,const char* original,const char* role){
    auto bytes=read_flat_no_follow(bundle,original,2u<<20);verify_contents(checked_bake_file(a,t,original),bytes);
    auto out=c.register_output_file(str(p,role));need(!fs::exists(out)&&!fs::is_symlink(out),"map output exists");
    std::ofstream f(out,std::ios::binary);f.write(bytes.data(),std::streamsize(bytes.size()));f.close();need(bool(f),"cannot stage C map");
}
void attach_skin_maps(Scene& s,bool detailed,const std::string& normal,const std::string& albedo={}){
    // Native D material builder emits six authored skin-region materials first;
    // ca::to_scene emits skin in slot 0. No changes to eye/accessory materials.
    const std::size_t n=detailed?6:1;
    need(s.materials.size()>=n,"unexpected material schema");
    for(std::size_t i=0;i<n;++i){
        if(!normal.empty())s.materials[i].normal_texture=normal;
        if(!albedo.empty())s.materials[i].base_color_texture=albedo;
    }
}
wf::ExtensionResult export_op(const J& p,const wf::StageContext& c){
    keys(p,{"asset","output","format","pose","allow_geometry_only","normal_map","bake_bundle","albedo_map"});
    auto a=load_asset(c,p);auto format=p.value("format",std::string("glb"));need(format=="glb"||format=="scene","unsupported export format");cancel(c);
    auto base=canonical(a);std::vector<std::string> warnings;J metrics={{"asset_id",a.data["asset_id"]},{"format",format}};
    auto out=c.register_output_file(str(p,"output"));
    if(format=="glb"){
        need(!p.contains("pose")&&!p.contains("normal_map")&&!p.contains("bake_bundle")&&!p.contains("albedo_map"),"GLB preserves editable rig, not a static pose or separate normal texture");
        if(a.data.contains("groom")||a.data.contains("bake"))
            need(flag(p,"allow_geometry_only"),"GLB does not serialize native optical layers, attached D groom/vest/glasses or bake textures; set allow_geometry_only=true to explicitly export rig geometry only");
        auto r=rig(a,base);
        if(a.data.contains("topology"))r=retarget_mesh(std::move(r),base,topology(a));
        cr::write_glb(r,out);cancel(c);
        auto reopened=import_animated_gltf(out);
        validate_asset(reopened);need(reopened.bindings.size()==r.asset.bindings.size()&&reopened.clips.size()==r.asset.clips.size()&&reopened.morphs.size()==r.asset.morphs.size(),"GLB round-trip count mismatch");
        for(std::size_t i=0;i<reopened.morphs.size();++i)need(reopened.morphs[i].targets.size()==r.asset.morphs[i].targets.size(),"GLB lost morph targets");
        metrics["rig"]=rig_report(r);metrics["reopened_meshes"]=reopened.scene.meshes.size();metrics["reopened_clips"]=reopened.clips.size();
        metrics["losses"]={"Native optical/groom attachments and bake maps are not included in GLB; editable native asset and bundle are unchanged.","Authoring constraint metadata is retained in Meshyni recipe only."};
        warnings={"GLB is the supported native rig/constant-PBR subset, not a groom/optics transfer."};
        return result(p,metrics,warnings);
    }
    auto m=base;std::optional<ct::CharacterTopologyAsset> t;
    if(a.data.contains("topology")){t=topology(a);m=t->character;}
    if(p.contains("pose")){
        need(!p.contains("normal_map")&&!p.contains("bake_bundle")&&!p.contains("albedo_map"),"author explicit map outputs in rest space before posed scene export");
        auto r=rig(a,base);auto po=pose_controls(r,p["pose"]);
        auto native=NativeCharacter::from_json_string(a.data.dump());
        auto s=native.evaluate(po);validate_scene(s);cancel(c);save_scene(s,out);
        auto reopened=load_scene(out);need(reopened.meshes.size()==s.meshes.size(),"posed native scene reopen mismatch");
        metrics["meshes"]=s.meshes.size();metrics["pose"]=p["pose"];
        metrics["losses"]={"Static scene does not serialize the editable rig; native asset retains it.","Baked normal/albedo maps require separately declared rest-map outputs."};
        return result(p,metrics,{"Native D skin, optics and groom are evaluated in the specified pose; no all-frames collision claim."});
    }
    Mesh groom_support=base.skin;
    std::string map_name,albedo_name;std::vector<std::string> outputs{str(p,"output")};cm::Appearance app;
    if(a.data.contains("groom"))app=appearance(a.data["groom"].at("appearance"));
    if(p.contains("bake_bundle")){
        need(t.has_value()&&p.contains("normal_map"),"explicit C bake bundle requires topology and fresh normal_map output");
        need(!p.contains("pose"),"explicit baked texture export currently authored in rest space");
        need(bool(c.resolve_input_dir),"bundle resolver required");
        auto bundle=c.resolve_input_dir(str(p,"bake_bundle"));
        need(parse(read_flat_no_follow(bundle,"manifest.json",max_json))==a.data.at("bake"),"C bake bundle manifest differs from native asset provenance");
        map_name=local_texture_name(p,"normal_map");stage_verified_map(c,p,a,*t,bundle,"normal.ppm","normal_map");
        outputs.push_back(str(p,"normal_map"));metrics["normal_source"]="verified C bake";
        if(p.contains("albedo_map")){
            albedo_name=local_texture_name(p,"albedo_map");need(albedo_name!=map_name,"normal/albedo outputs collide");
            stage_verified_map(c,p,a,*t,bundle,"albedo.ppm","albedo_map");
            outputs.push_back(str(p,"albedo_map"));metrics["albedo_source"]="verified synthetic constant C bake";
        }
    } else {
        need(!p.contains("albedo_map"),"albedo_map requires explicit C bake bundle");
        if(p.contains("normal_map")){
            need(t.has_value()&&a.data.contains("groom"),"normal atlas requires retopologized groom/material asset");
            need(!p.contains("pose"),"normal atlas must be authored in rest space");
            map_name=local_texture_name(p,"normal_map");
            auto atlas=cm::bake_skin_microdetails(m,t->skin_uv_report.resolution,app);
            auto staged=c.register_output_file(str(p,"normal_map"));cm::write_microdetails(atlas,staged);
            metrics["normal_atlas"]={{"resolution",atlas.resolution},{"covered",atlas.covered},{"overlapping",atlas.overlapping},{"filtered",atlas.filtered}};
            metrics["normal_source"]="procedural D microdetail";
            outputs.push_back(str(p,"normal_map"));
        }
    }
    Scene s=a.data.contains("groom")?cm::surface_scene(m,app,map_name):ca::to_scene(m);
    attach_skin_maps(s,a.data.contains("groom"),map_name,albedo_name);
    if(a.data.contains("groom")){
        auto d=cg::bind(base,groom_settings(a.data["groom"]));auto g=cg::evaluate(d,groom_support);
        cg::append_scene(s,g);metrics["groom"]=groom_report(d,g);cm::set_diagnostic_view(s,m,0,true);
    }
    validate_scene(s);cancel(c);save_scene(s,out);auto reopened=load_scene(out);
    need(reopened.meshes.size()==s.meshes.size(),"native scene round-trip count mismatch");
    metrics["meshes"]=s.meshes.size();
    metrics["losses"]={"Static scene does not serialize animation/rig controls; native asset retains them.","Unsupported C roughness/displacement texture channels retained separately; selected C normal/albedo or D normal atlas applied only via explicit roles."};
    warnings={"Native static scene; only explicitly authorized normal/albedo texture outputs are linked. C per-texel roughness/displacement remain unsupported."};
    return result(p,metrics,warnings,outputs);
}
wf::ParamFieldSpec field(const char* n,const char* type,bool req,const char* desc,const char* d="",const char* limits=""){
    return {n,type,req,desc,d,limits};
}
using Fn=wf::ExecuteFn;
void add(wf::CapabilityRegistry& r,const char* id,const char* summary,std::vector<std::string> in,std::vector<std::string> out,std::vector<wf::ParamFieldSpec> p,Fn fn,std::uint64_t size_mib,double seconds){
    wf::OperationDescriptor d;d.id=id;d.track_phase="3.8F2";d.summary=summary;
    d.permission=wf::PermissionLevel::Write;d.backends={"cpu"};d.input_roles=std::move(in);d.output_roles=std::move(out);d.params=std::move(p);
    d.cli_equivalents={"workflow execute"};d.sdk_equivalents={"workflow.execute"};d.mcp_equivalents={"workflow_execute"};
    d.limits={"16 MiB asset/report JSON; 24 revision stages; bounded native CPU; all outputs declared, no-clobber."};
    d.approximations={"Synthetic parametric character template with calibrated annotation inputs; not arbitrary mesh reconstruction or automatic real-photo likeness."};
    auto estimator=[size_mib,seconds](const J&,const fs::path&,const std::map<std::string,std::uint64_t>&){wf::ResourceEstimate e;e.estimated_output_bytes_max=size_mib<<20;e.output_size_confidence="bounded_upper_estimate";e.estimated_seconds_min=.05;e.estimated_seconds_max=seconds;e.time_basis="conservative_phase38f_cpu_heuristic_not_benchmark";e.estimated_ram_bytes=1024ULL<<20;e.notes={"No GPU, native authored template only; solver work limits enforced independently."};return e;};
    r.register_operation({std::move(d),std::move(estimator),std::move(fn)});
}

// Transform the posed skin to a common world frame. Native animation may
// leave each skinned mesh in its node-local coordinate system.
double len3(Vec3 v){return std::hypot(v.x,v.y,v.z);}
Vec3 normalized(Vec3 v){double n=len3(v);need(std::isfinite(n)&&n>1e-14,"invalid posed direction");return v*(1.0/n);}
Mesh world_mesh(const Scene& s,std::size_t mesh){
    auto world=world_transforms(s);
    std::optional<std::size_t> node;
    for(std::size_t i=0;i<s.nodes.size();++i)for(auto id:s.nodes[i].meshes)if(id==mesh){
        need(!node,"unexpected instanced native character mesh");node=i;
    }
    need(node.has_value(),"native mesh has no instance");
    auto out=s.meshes.at(mesh);const auto xf=world[*node];const auto inv=inverse_affine(xf);
    const double det=dot(cross(transform_vector(xf,{1,0,0}),transform_vector(xf,{0,1,0})),transform_vector(xf,{0,0,1}));
    need(std::isfinite(det)&&det>1e-12,"mirrored/singular native pose transform");
    for(auto& v:out.vertices){
        v.position=transform_point(xf,v.position);
        const auto n=v.normal;
        v.normal=normalized({inv.m[0]*n.x+inv.m[1]*n.y+inv.m[2]*n.z,inv.m[4]*n.x+inv.m[5]*n.y+inv.m[6]*n.z,inv.m[8]*n.x+inv.m[9]*n.y+inv.m[10]*n.z});
        if(v.tangent){
            auto t=transform_vector(xf,{v.tangent->x,v.tangent->y,v.tangent->z});
            t=normalized(t-v.normal*dot(t,v.normal));v.tangent=Vec4{t.x,t.y,t.z,v.tangent->w};
        }
    }
    return out;
}
std::array<Mat4,2> eye_palettes(const cr::Rig& rig,const Pose& pose){
    auto world=pose_world(rig.asset,pose);std::array<Mat4,2> out;
    for(std::size_t e=0;e<2;++e){
        auto it=std::find_if(rig.asset.bindings.begin(),rig.asset.bindings.end(),[&](const auto& b){return b.mesh==e+1;});
        need(it!=rig.asset.bindings.end()&&!it->vertices.empty(),"native eye binding absent");
        auto& a=it->vertices.front();need(std::abs(a.weights[0]-1.0)<1e-8,"nonrigid eye skin unsupported");
        auto& skin=rig.asset.skins.at(it->skin);auto slot=a.joints[0];
        out[e]=multiply(world.at(skin.joints.at(slot)),skin.inverse_bind.at(slot));
    }
    return out;
}
void move_eye_optics(Scene& s,const ca::CharacterMesh& rest,const std::array<Mat4,2>& palette){
    std::array<std::size_t,2> counts{0,0};
    for(auto& n:s.nodes)for(std::size_t e=0;e<2;++e){
        const std::string prefix=e?"right ":"left ";
        if(n.name==rest.eyes[e].name||n.name.starts_with(prefix)){
            n.local=multiply(palette[e],n.local);++counts[e];
        }
    }
    need(counts[0]>1&&counts[1]>1,"D eye optical nodes not found");
}
} // namespace

struct NativeCharacter::Impl {
    ca::CharacterMesh canonical_mesh;
    ca::CharacterMesh render_mesh;
    cr::Rig canonical_rig;
    std::optional<cr::Rig> render_rig;
    std::optional<cg::Design> groom;
    cm::Appearance app;
    std::optional<J> expected_normal;
    explicit Impl(Asset a):canonical_mesh(canonical(a)),render_mesh(canonical_mesh),canonical_rig(rig(a,canonical_mesh)){
        need(a.data.at("rig").at("canonical_geometry_id")==mesh_id(canonical_mesh),"rig canonical identity differs from recipe");
        if(a.data.contains("topology")){
            auto t=topology(a);
            if(a.data.contains("bake"))expected_normal=checked_bake_file(a,t,"normal.ppm");
            render_rig=retarget_mesh(canonical_rig,canonical_mesh,t);
            render_mesh=std::move(t.character);
        }
        if(a.data.contains("groom")){
            need(a.data.at("groom").at("canonical_geometry_id")==mesh_id(canonical_mesh),"groom canonical identity differs from recipe");
            groom=cg::bind(canonical_mesh,groom_settings(a.data["groom"]));
            app=appearance(a.data["groom"].at("appearance"));
        }
    }
};
NativeCharacter::NativeCharacter(std::shared_ptr<const Impl> p,std::string map):impl_(std::move(p)),normal_map_(std::move(map)){}
NativeCharacter NativeCharacter::from_json_string(std::string_view raw){
    need(raw.size()<=max_json,"native character asset exceeds size budget");
    return NativeCharacter(std::make_shared<const Impl>(parse_asset_raw(std::string(raw))));
}
const AnimatedAsset& NativeCharacter::animated_asset() const noexcept{
    return impl_->render_rig?impl_->render_rig->asset:impl_->canonical_rig.asset;
}
NativeCharacter NativeCharacter::with_bake_normal_map(std::string relative_name,std::string_view exact_bytes) const{
    need(impl_->expected_normal.has_value()&&exact_bytes.size()<=2u<<20,"native normal map requires matching C bake");
    need(!relative_name.empty()&&relative_name.size()<=4096&&relative_name.find_first_of(":\\%?#")==std::string::npos,"invalid local normal filename");
    for(unsigned char ch:relative_name)need(ch>=32&&ch!=127,"invalid filename character");
    fs::path path(relative_name);need(path.is_relative()&&path.extension()==".ppm"&&path.generic_string()==relative_name,"native authored normal requires local PPM filename");
    for(auto& part:path)need(part!=".."&&part!="."&&!part.empty(),"unsafe normal path");
    verify_contents(*impl_->expected_normal,exact_bytes);
    return NativeCharacter(impl_,std::move(relative_name));
}
Scene NativeCharacter::evaluate(const Pose& pose) const{
    const auto& a=*impl_;validate_pose(a.canonical_rig.asset,pose);
    auto canon=bake_pose(a.canonical_rig.asset,pose);
    auto support=world_mesh(canon,0);
    auto m=a.render_mesh;
    if(a.render_rig)m.skin=world_mesh(bake_pose(a.render_rig->asset,pose),0);
    else m.skin=support;
    auto palette=eye_palettes(a.canonical_rig,pose);
    Scene s;
    if(a.groom){
        // D optical geometry generated in rest eye frames. Move complete
        // sclera/iris/cornea nodes with the exact E rigid skin palettes.
        s=cm::surface_scene(m,a.app);
        move_eye_optics(s,a.canonical_mesh,palette);
        auto g=cg::evaluate(*a.groom,support);cg::append_scene(s,g);
        for(std::size_t e=0;e<2;++e)m.eye_centers[e]=transform_point(palette[e],a.canonical_mesh.eye_centers[e]);
        cm::set_diagnostic_view(s,m,0,true);
    }else{
        for(std::size_t e=0;e<2;++e){
            m.eyes[e]=world_mesh(canon,e+1);
            m.eye_centers[e]=transform_point(palette[e],a.canonical_mesh.eye_centers[e]);
        }
        s=ca::to_scene(m);
    }
    attach_skin_maps(s,a.groom.has_value(),normal_map_);
    validate_scene(s);return s;
}
void register_operations(wf::CapabilityRegistry& r){
    const auto asset=field("asset","path",true,"Editable native character workflow asset JSON.");
    const auto output=field("output","path",true,"Fresh declared output file.");
    add(r,"character.fit","Fit calibrated multiview references to an editable character document, retaining native residual and observability reports.",{"reference_manifest"},{"output"},{field("reference_manifest","path",true,"Bounded character_fit.v1 calibrated manifest JSON."),output},fit_op,16,180);
    add(r,"character.retopologize","Build anatomical quad-dominant topology and semantic UV/LOD recipe; validate native seam-aware topology.",{"asset"},{"output"},{asset,output,field("tier","enum",false,"Requested authored LOD.","\"medium\"",R"({"enum":["high","medium","low","preview"]})"),field("uv_resolution","integer",false,"Atlas resolution.", "512",R"({"minimum":256,"maximum":1024})")},topo_op,16,180);
    add(r,"character.surface_bake","Project high-resolution authored geometry onto low UV topology and export independently diagnosed native texture bundle.",{"low_asset","high_asset"},{"output","bundle"},{field("low_asset","path",true,"Workflow asset with retopology recipe."),field("high_asset","path",true,"High source workflow document (same source permitted, evaluated at res2)."),output,field("bundle","directory",true,"Fresh flat output directory with maps and manifest.json."),field("bake_resolution","integer",false,"Map resolution.","256",R"({"minimum":64,"maximum":512})")},bake_op,64,180);
    add(r,"character.groom","Bind rooted procedural hair, brows, lashes, garment and accessories with editable material recipe and attachment diagnostics.",{"asset"},{"output"},{asset,output,field("scalp_strands","integer",false,"Bounded scalp strand count.","300",R"({"minimum":1,"maximum":900})"),field("seed","integer",false,"Deterministic groom seed.","37",R"({"minimum":0,"maximum":1000000})"),field("appearance","object",false,"Linear skin/iris RGB and pigment/seed settings.","{}")},groom_op,16,90);
    add(r,"character.autorig","Author native semantic joints, normalized weights, facial shapes and optional named FK/morph clip; validate C topology transfer.",{"asset"},{"output"},{asset,output,field("facial_shapes","boolean",false,"Enable facial shapes.","true"),field("motion","object",false,"Named clip: frames with seconds, fk map and shapes map (2..96).")},autorig_op,16,150);
    add(r,"character.validate","Evaluate actual neutral/selected pose topology, weights, deformation and groom attachment QA; optional bounded crossing search.",{"asset"},{"output"},{asset,output,field("deep","boolean",false,"Enable intersection audit.","false"),field("pose","object",false,"Named fk (radians) and shapes (weights) maps.")},validate_op,16,150);
    add(r,"asset.export","Export supported native rig GLB or static groomed native scene with explicit material limitations; reopen exported asset.",{"asset","bake_bundle"},{"output","normal_map","albedo_map"},{asset,output,field("format","enum",false,"Export representation.","\"glb\"",R"({"enum":["glb","scene"]})"),field("pose","object",false,"Static scene FK/shapes through cached native character evaluator."),field("allow_geometry_only","boolean",false,"Explicitly permit GLB omission of unsupported D/bake elements.","false"),field("bake_bundle","directory",false,"Explicit recorded C bake bundle directory."),field("normal_map","path",false,"Optional verified C normal or procedural D atlas .ppm sibling (rest-state native scene)."),field("albedo_map","path",false,"Optional C albedo .ppm sibling (requires explicit bake_bundle).")},export_op,64,150);
}
} // namespace meshyni::character_workflow
