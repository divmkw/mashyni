#include "meshyni/character_workflow.hpp"
#include "meshyni/character_anatomy.hpp"
#include "meshyni/character_fit.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/shot_timeline.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <random>
#include <set>
using namespace meshyni;
namespace fs=std::filesystem;
namespace ca=character_anatomy;
namespace wf=workflow;
using J=nlohmann::json;
namespace {
void ck(bool b,const std::string& m){if(!b)throw std::runtime_error(m);}
template<class F> void reject(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}ck(caught,"expected rejection");}
struct Tmp{
  fs::path root;
  Tmp(){root=fs::temp_directory_path()/("meshyni-f2-test-"+std::to_string(std::random_device{}()));ck(fs::create_directory(root),"new temp dir");}
  ~Tmp(){std::error_code ec;fs::remove_all(root,ec);}
};
J read(const fs::path& p){std::ifstream f(p);return J::parse(f);}
std::string raw(const fs::path& p){std::ifstream f(p,std::ios::binary);return {(std::istreambuf_iterator<char>(f)),{}};}
void write(const fs::path& p,const J& j){std::ofstream f(p);f<<j.dump();ck(bool(f),"fixture write");}
J fixture(){
    ca::Proportions target;target.stature_m=1.745;target.shoulder_width=1.025;
    auto shape=ca::build_character(target);
    // Independent orthographic projection of a new synthetic phenotype.
    // No real reference, no use of the fitter's projection functions.
    J views=J::array(),annotations=J::array();
    const std::array<double,3> yaw{0.0,.84,-.59};
    for(std::size_t i=0;i<yaw.size();++i){
        auto sy=std::sin(yaw[i]),cy=std::cos(yaw[i]);
        views.push_back({{"name","fixture_"+std::to_string(i)},{"width",512},{"height",640},{"held_out",i==2},
          {"calibration",{{"kind","metric_calibrated"}}},{"camera",{{"projection","orthographic"},{"position",{3.2*sy,.92,3.2*cy}},{"target",{0,.92,0}},{"up",{0,1,0}},{"fx",260},{"fy",260},{"cx",256},{"cy",320}}}});
        for(const char* name:{"head.crown","face.nose_tip","face.chin_menton","shoulder.left.acromion","shoulder.right.acromion","torso.sternum_mid","wrist.left.center","wrist.right.center","knee.left.patella","knee.right.patella"}){
            auto v=shape.skin.vertices[shape.landmarks.at(name).vertex_index].position;
            annotations.push_back({{"view",i},{"landmark",name},{"pixel",{256+260*(cy*v.x-sy*v.z),320-260*(v.y-.92)}}});
        }
    }
    return {{"schema","meshyni.character_fit.v1"},{"initial_proportions",{{"resolution",1},{"stature_m",1.72},{"shoulder_width",1.0}}},{"active_parameters",{"stature_m","shoulder_width"}},
        {"views",views},{"annotations",annotations},{"synthetic_ground_truth_proportions",J::parse(ca::proportions_to_json_string(target))},
        {"options",{{"outer_iterations",3},{"max_inner_iterations",48},{"huber_px",1.5}}}};
}
}
int main(){
 try{
    Tmp t;auto r=wf::CapabilityRegistry::builtin();character_workflow::register_operations(r);
    for(const char* n:{"character.fit","character.retopologize","character.surface_bake","character.groom","character.autorig","character.validate","asset.export"})
        ck(r.find(n)!=nullptr&&r.find(n)->descriptor.status==wf::SupportStatus::Supported&&bool(r.find(n)->executor),"native capability missing");
    auto path=[&](const std::string& n){fs::path p=n;ck(!p.is_absolute()&&p.has_filename(),"unsafe path in fixture");for(auto& x:p)ck(x!="..","fixture traversal");return t.root/p;};
    wf::StageContext c;c.project_root=t.root;c.run_dir=t.root;c.stage_work_dir=t.root;
    std::set<std::string> inputs,outputs;
    c.resolve_input=[&](const std::string& n){auto p=path(n);ck(fs::is_regular_file(p)&&!fs::is_symlink(p),"expected regular source");inputs.insert(n);return p;};
    c.resolve_input_dir=[&](const std::string& n){auto p=path(n);ck(fs::is_directory(p)&&!fs::is_symlink(p),"expected source directory");inputs.insert(n);return p;};
    c.register_output_file=[&](const std::string& n){auto p=path(n);ck(!fs::exists(p)&&!fs::is_symlink(p),"no clobber");outputs.insert(n);return p;};
    c.register_output_dir=[&](const std::string& n){auto p=path(n);ck(fs::create_directory(p),"no-clobber bundle");outputs.insert(n);return p;};
    c.should_cancel=[](){return false;};
    auto op=[&](const char* n,const J& p){
        auto* o=r.find(n);auto result=o->executor(p,c);
        auto m=J::parse(result.metrics_json);
        ck(m.is_object()&&!result.published_outputs.empty(),"output metrics missing");
        for(auto& name:result.published_outputs)ck(fs::exists(path(name)),"declared output missing");
        return m;
    };
    write(t.root/"reference.json",fixture());auto source=raw(t.root/"reference.json");
    auto fit=op("character.fit",{{"reference_manifest","reference.json"},{"output","fit.json"}});
    auto a=read(t.root/"fit.json");ck(a.at("schema")=="meshyni.character_workflow_asset.v1","asset schema");
    auto d=ca::CharacterDocument::from_json_string(a["character_document"].dump());auto p=d.revision(d.head_revision()).proportions;
    ck(std::abs(p.stature_m-1.745)<.002&&std::abs(p.shoulder_width-1.025)<.006,"reference fit failed");
    ck(fit["fit"]["converged"]==true&&fit["document_reconstruction_max_m"].get<double>()<1e-7,"editable fit reconstruction");
    ck(fit["fit"]["views"][2]["held_out"]==true&&fit["fit"]["views"][2]["median_px"].get<double>()<1,"held-out calibration");
    auto original=raw(t.root/"fit.json");
    auto topo=op("character.retopologize",{{"asset","fit.json"},{"output","topology.json"},{"tier","medium"},{"uv_resolution",512}});
    ck(read(t.root/"topology.json")["asset_id"]!=a["asset_id"],"topology did not create new revision");
    auto bake=op("character.surface_bake",{{"low_asset","topology.json"},{"high_asset","fit.json"},{"output","baked.json"},{"bundle","bake_bundle"},{"bake_resolution",128}});
    auto manifest=read(t.root/"bake_bundle/manifest.json");
    ck(manifest["schema"]=="meshyni.character_workflow_bake.v1"&&manifest["correspondence"]["unmatched"]==0,"bake correspondence");
    ck(fs::file_size(t.root/"bake_bundle/normal.ppm")>128*128&&fs::is_regular_file(t.root/"bake_bundle/bake_manifest.json"),"actual bake maps missing");
    auto groom=op("character.groom",{{"asset","baked.json"},{"output","groom.json"},{"scalp_strands",80},{"seed",37}});
    ck(groom["groom"]["report"]["fibers"][0]["anchors"].get<unsigned>()>30,"actual groom roots absent");
    J motion={{"name","IndependentBend"},{"frames",J::array({
       {{"seconds",0},{"fk",{{"elbow.left",0.0}}}},
       {{"seconds",.5},{"fk",{{"elbow.left",.25},{"shoulder.left",.12},{"head",.10},{"eye.left",.025},{"eye.right",.025}}}},
       {{"seconds",1},{"fk",{{"elbow.left",0.0}}}}})}};
    auto ri=op("character.autorig",{{"asset","groom.json"},{"output","rig.json"},{"facial_shapes",true},{"motion",motion}});
    ck(ri["rig"]["report"]["joints"].size()>=40&&ri["rig"]["report"]["shapes"].size()>=10&&ri["rig"]["report"]["clips"].size()==1,"native rig shapes/clip missing");
    auto val=op("character.validate",{{"asset","rig.json"},{"output","validation.json"},{"deep",false}});
    ck(val["anatomy"]["valid"]==true&&val["deformation"]["degenerate"]==0&&val["deformation"]["different_orientation"]==0,"rest validation failure");
    ck(val["groom"]["root_gap_m"].get<double>()<.005,"groom anchor error");
    auto s=op("asset.export",{{"asset","rig.json"},{"output","scene.json"},{"format","scene"},{"normal_map","normal.ppm"}});
    auto scene=load_scene(t.root/"scene.json");
    ck(scene.meshes.size()>6&&fs::file_size(t.root/"normal.ppm")>512u*512,"native groomed scene/atlas absent");
    bool normal=false;for(auto m:scene.materials)if(m.normal_texture=="normal.ppm")normal=true;
    ck(normal,"explicit normal map not attached");
    auto cscene=op("asset.export",{{"asset","rig.json"},{"output","c-baked.scene.json"},{"format","scene"},{"bake_bundle","bake_bundle"},{"normal_map","bake-normal.ppm"},{"albedo_map","bake-albedo.ppm"}});
    ck(raw(t.root/"bake-normal.ppm")==raw(t.root/"bake_bundle/normal.ppm")&&raw(t.root/"bake-albedo.ppm")==raw(t.root/"bake_bundle/albedo.ppm"),"C bake texture byte provenance lost");
    auto reopened_c=load_scene(t.root/"c-baked.scene.json");bool c_attached=false;
    for(auto& m:reopened_c.materials)if(m.normal_texture=="bake-normal.ppm"&&m.base_color_texture=="bake-albedo.ppm")c_attached=true;
    ck(c_attached&&cscene["normal_source"]=="verified C bake","verified C map was not linked");
    auto native=character_workflow::NativeCharacter::from_json_string(raw(t.root/"rig.json"));
    reject([&]{(void)native.with_bake_normal_map("bake-normal.ppm","invalid");});
    auto with_map=native.with_bake_normal_map("bake-normal.ppm",raw(t.root/"bake-normal.ppm"));
    auto old_recipe=raw(t.root/"rig.json");
    write(t.root/"timeline.json",{{"schema","meshyni.shot_timeline.v1"},{"source_kind","native_character"},{"native_normal_map","bake-normal.ppm"},{"fps",4},{"frames",5},
        {"clip",{{"id","IndependentBend"},{"loop",false}}},
        {"tracks",J::array({{{"target","camera.position"},{"interpolation","linear"},{"keys",J::array({{{"frame",0},{"value",{0,1.45,.85}}},{{"frame",4},{"value",{.5,1.45,.85}}}})}},
                               {{"target","camera.target"},{"keys",J::array({{{"frame",0},{"value",{0,1.45,0}}}})}}})}});
    auto project=shot_timeline::load_project(t.root/"rig.json",t.root/"timeline.json",[&](std::string const& name){
        ck(name=="bake-normal.ppm","unexpected texture dependency");return t.root/name;
    });
    auto f0=shot_timeline::evaluate_frame(project,0),f2=shot_timeline::evaluate_frame(project,2);
    ck(f0.meshes.size()==f2.meshes.size()&&f0.materials.size()==f2.materials.size()&&f2.meshes.size()>6,"animated native scene lost geometry/materials");
    auto find_mesh=[](const Scene& s,const std::string& name)->const Mesh&{for(auto& m:s.meshes)if(m.name==name)return m;throw std::runtime_error("missing "+name);};
    auto diff=[&](const std::string& n){
        auto& a=find_mesh(f0,n);auto& b=find_mesh(f2,n);ck(a.indices==b.indices&&a.vertices.size()==b.vertices.size(),"native attachment topology drift");double maximum=0;
        for(std::size_t i=0;i<a.vertices.size();++i){auto d=a.vertices[i].position-b.vertices[i].position;maximum=std::max(maximum,std::hypot(d.x,d.y,d.z));}return maximum;
    };
    double hair_delta=diff("scalp / tapered clumped strands");
    double garment_delta=diff("double-surface woven body vest");
    ck(hair_delta>1e-4&&garment_delta>1e-4,"native animated attachments did not follow pose");
    auto& anim=with_map.animated_asset();auto po=sample_clip(anim,0,.5);auto w=pose_world(anim,po);
    auto eye_binding=std::find_if(anim.bindings.begin(),anim.bindings.end(),[](auto& b){return b.mesh==1;});
    ck(eye_binding!=anim.bindings.end(),"left eye binding");
    const auto joint=eye_binding->vertices[0].joints[0];const auto& skin=anim.skins.at(eye_binding->skin);
    const auto expected=multiply(w[skin.joints[joint]],skin.inverse_bind[joint]);
    bool eye_ok=false,native_normal=false,optics=false;
    for(const auto& node:f2.nodes)if(node.name=="left cornea"){
        double err=0,move=0;for(std::size_t i=0;i<16;++i){err=std::max(err,std::abs(node.local.m[i]-expected.m[i]));move=std::max(move,std::abs(node.local.m[i]-Mat4{}.m[i]));}
        eye_ok=err<1e-8&&move>1e-4;
    }
    for(const auto& m:f2.materials){native_normal|=m.normal_texture=="bake-normal.ppm";optics|=m.optical_model!=0;}
    ck(eye_ok&&native_normal&&optics,"native animated ocular transform/optics/C map missing");
    ck(std::abs(f2.camera.position.x-.25)<1e-8&&raw(t.root/"rig.json")==old_recipe,"camera keyframe or source mutation");
    std::cout<<"native timeline hair delta "<<hair_delta<<" m, garment delta "<<garment_delta<<" m, moving optical eye and verified C map retained\n";
    reject([&]{op("asset.export",{{"asset","rig.json"},{"output","loss.glb"},{"format","glb"}});});
    ck(!fs::exists(t.root/"loss.glb"),"unsupported loss wrote partial output");
    auto exp=op("asset.export",{{"asset","rig.json"},{"output","rig.glb"},{"format","glb"},{"allow_geometry_only",true}});
    auto glb=import_animated_gltf(t.root/"rig.glb");validate_asset(glb);
    ck(glb.clips.size()==1&&glb.clips[0].name=="IndependentBend"&&glb.morphs[0].targets.size()>=10&&glb.bindings.size()==3,"GLB roundtrip");
    auto rest=bake_pose(glb,sample_clip(glb,0,0));auto moved=bake_pose(glb,sample_clip(glb,0,.5));double delta=0;
    for(std::size_t i=0;i<rest.meshes[0].vertices.size();++i){auto v=rest.meshes[0].vertices[i].position-moved.meshes[0].vertices[i].position;delta=std::max(delta,std::hypot(v.x,v.y,v.z));}
    ck(delta>.01,"motion exported only static rest");
    auto prior=read(t.root/"rig.json");ck(prior["history"].size()==5&&prior["revision_id"]==a["revision_id"],"workflow/character revision lineage");
    ck(raw(t.root/"reference.json")==source&&raw(t.root/"fit.json")==original,"source data changed");
    reject([&]{op("character.validate",{{"asset","rig.json"},{"output","validation.json"}});});
    auto tamper=prior;tamper["groom"]["seed"]=99;write(t.root/"bad.json",tamper);
    reject([&]{op("character.validate",{{"asset","bad.json"},{"output","bad-report.json"}});});
    c.should_cancel=[](){return true;};
    reject([&]{op("character.retopologize",{{"asset","fit.json"},{"output","cancelled.json"}});});
    ck(!fs::exists(t.root/"cancelled.json"),"cancelled stage created output");
    ck(inputs.contains("reference.json")&&inputs.contains("topology.json")&&outputs.contains("bake_bundle")&&outputs.contains("rig.glb"),"StageContext input/output routing");
    std::cout<<"character_workflow_tests PASS fit held-out median px "<<fit["fit"]["views"][2]["median_px"]<<" native scene meshes "<<scene.meshes.size()<<" rig clips "<<glb.clips.size()<<" animated displacement m "<<delta<<"\n";
    return 0;
 }catch(const std::exception& e){std::cerr<<"character_workflow_tests FAIL: "<<e.what()<<"\n";return 1;}
}
