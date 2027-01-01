#include "meshyni/core.hpp"
#include "meshyni/scene.hpp"
#include "meshyni/obj.hpp"
#include "meshyni/gltf.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/render.hpp"
#include "meshyni/pathtrace.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/sculpt.hpp"
#include "meshyni/reference_fit.hpp"
#include "meshyni/surface_detail.hpp"
#include "meshyni/groom.hpp"
#include "meshyni/face_fit.hpp"
#include "meshyni/face_anatomy.hpp"
#include "meshyni/face_groom.hpp"
#include "meshyni/progressive.hpp"
#include "meshyni/prepared_trace.hpp"
#include "meshyni/trace_cache.hpp"
#include "meshyni/facial_pose.hpp"
#include "meshyni/physics.hpp"
#include "meshyni/raster.hpp"
#include "meshyni/denoise_cuda.hpp"
#include "meshyni/sequence.hpp"
#include "meshyni/shot_sequence.hpp"
#include "meshyni/agent_scene.hpp"
#include "meshyni/capabilities.hpp"
#include "meshyni/workflow.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <vector>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <cctype>
#include <sstream>
#include <iomanip>
#include <fstream>
namespace fs = std::filesystem;
using namespace meshyni;

static std::string extension(fs::path const& path) {
    auto ext=path.extension().string();
    for(auto& c:ext) c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}
static void fit_camera(Scene& scene) {
    if(scene.nodes.empty() || scene.meshes.empty()) return;
    bool has=false;
    for(auto const& n:scene.nodes) if(!n.meshes.empty()) {has=true;break;}
    if(!has) return;
    Bounds bounds=scene_bounds(scene);
    Vec3 center=bounds.min*0.5+bounds.max*0.5;
    const auto half_extent=bounds.max*0.5-bounds.min*0.5;
    double radius=std::hypot(half_extent.x,half_extent.y,half_extent.z);
    if(!std::isfinite(radius)) throw std::runtime_error("Scene bounds too large for automatic camera");
    radius=std::max(radius,0.05);
    Vec3 direction{3,2,4};
    direction=direction*(1/std::sqrt(dot(direction,direction)));
    constexpr double pi=3.14159265358979323846;
    scene.camera.target=center;
    scene.camera.position=center+direction*(radius/std::tan(45*pi/360)*1.35+radius);
    scene.camera.fov_y_degrees=45;
}
static Scene load_input(const fs::path& path) {
    std::string ext=extension(path);
    Scene scene;
    if(ext==".obj"){scene=import_obj(path); for(auto& mesh:scene.meshes) for(auto& v:mesh.vertices) v.uv.y=1.0-v.uv.y; fit_camera(scene);}
    else if(ext==".gltf" || ext==".glb"){scene=import_gltf(path); fit_camera(scene);}
    else if(ext==".json") scene=load_scene(path);
    else throw std::runtime_error("Unsupported input extension (expected .obj, .gltf, .glb or Meshyni .json)");
    validate_scene(scene);
    return scene;
}
static void ensure_new_output(const fs::path& path,const fs::path& input,std::string_view ext) {
    if(extension(path)!=ext) throw std::runtime_error("Output extension must be "+std::string(ext));
    auto status=fs::symlink_status(path);
    if(fs::exists(status) || fs::is_symlink(status))
        throw std::runtime_error("Output already exists; choose a new filename (originals protected)");
    if(fs::weakly_canonical(path)==fs::weakly_canonical(input))
        throw std::runtime_error("Output cannot replace input");
}
static unsigned dimension(std::string_view text) {
    unsigned result{};
    auto [ptr,ec]=std::from_chars(text.data(),text.data()+text.size(),result);
    if(ec!=std::errc{} || ptr!=text.data()+text.size() || result<1 || result>2048)
        throw std::runtime_error("Width and height must be integers from 1 to 2048");
    return result;
}
static nlohmann::json xyz(Vec3 value) {return {value.x,value.y,value.z};}
static void inspect(Scene const& scene) {
    std::size_t vertices=0,triangles=0,instances=0;
    for(auto const& mesh:scene.meshes){vertices+=mesh.vertices.size();triangles+=mesh.indices.size()/3;}
    for(auto const& node:scene.nodes) instances+=node.meshes.size();
    nlohmann::json bounds=nullptr;
    if(instances) {auto b=scene_bounds(scene);bounds={{"min",xyz(b.min)},{"max",xyz(b.max)}};}
    nlohmann::json report{{"mesh_count",scene.meshes.size()},{"node_count",scene.nodes.size()},
        {"material_count",scene.materials.size()},{"vertex_count",vertices},{"triangle_count",triangles},
        {"mesh_instances",instances},{"bounds",bounds},{"units","meters"},{"axes","right-handed Y-up"}};
    std::cout<<report.dump(2)<<"\n";
}
static AnimatedAsset load_rig(const fs::path& input) {
    auto ext=extension(input);
    if(ext!=".gltf" && ext!=".glb") throw std::runtime_error("Rig input must be .glTF or .GLB");
    auto asset=import_animated_gltf(input);
    validate_asset(asset);
    fit_camera(asset.scene); // fit once at rest, maintain camera across animation frames
    return asset;
}
static double scalar(std::string_view str) {
    double val{};
    auto [end,err]=std::from_chars(str.data(),str.data()+str.size(),val);
    if(err!=std::errc{} || end!=str.data()+str.size() || !std::isfinite(val))throw std::runtime_error("Expected finite numeric argument");
    return val;
}
static std::size_t select_clip(const AnimatedAsset& a,std::string_view s) {
    for(std::size_t i=0;i<a.clips.size();++i)if(a.clips[i].name==s)return i;
    std::size_t i{};
    auto [end,err]=std::from_chars(s.data(),s.data()+s.size(),i);
    if(err==std::errc{} && end==s.data()+s.size() && i<a.clips.size())return i;
    throw std::runtime_error("Clip not found. Use rig-inspect to list names and indexes");
}
static Pose timed_pose(const AnimatedAsset& a,std::string_view clip,std::string_view sec) {
    double t=scalar(sec);
    if(t<0 || t>86400.)throw std::runtime_error("Pose time must be within 0–86400 seconds");
    if(clip=="@rest")return rest_pose(a);
    return sample_clip(a,select_clip(a,clip),t,false);
}
static nlohmann::json deformation_json(const AnimatedAsset& a,const Scene& posed) {
    auto d=deformation_report(a,posed);
    return {{"vertices",d.vertices},{"triangles",d.triangles},{"degenerate_triangles",d.degenerate_triangles},
            {"flagged_edges",d.flagged_edges},{"max_edge_stretch",d.max_edge_stretch},{"max_displacement",d.max_displacement}};
}
static void inspect_rig(const AnimatedAsset& a) {
    nlohmann::json clips=nlohmann::json::array(), nodes=nlohmann::json::array();
    std::size_t nj=0,nv=0,nm=0;
    for(auto const& s:a.skins)nj+=s.joints.size();
    for(auto const& b:a.bindings)nv+=b.vertices.size();
    for(auto const& m:a.morphs)nm+=m.targets.size();
    for(auto const& c:a.clips)clips.push_back({{"name",c.name},{"duration",c.duration},{"channel_count",c.channels.size()}});
    for(std::size_t i=0;i<a.scene.nodes.size();++i){auto const& n=a.scene.nodes[i];nodes.push_back({{"index",i},{"name",n.name},{"parent",n.parent}});}
    nlohmann::json result{{"node_count",a.scene.nodes.size()},{"mesh_count",a.scene.meshes.size()},
      {"skin_count",a.skins.size()},{"joint_count",nj},{"binding_count",a.bindings.size()},
      {"weighted_vertices",nv},{"morph_target_count",nm},{"clips",clips},{"nodes",nodes}};
    std::cout<<result.dump(2)<<"\n";
}
static std::vector<std::size_t> parse_chain(std::string_view chain) {
    std::vector<std::size_t> out;
    do {
        auto delim=chain.find(',');auto token=chain.substr(0,delim);std::size_t index{};
        auto[end,err]=std::from_chars(token.data(),token.data()+token.size(),index);
        if(err!=std::errc{}||end!=token.data()+token.size()||out.size()>=64)
            throw std::runtime_error("IK chain must be comma-separated node indexes (max 64)");
        out.push_back(index);
        if(delim==std::string_view::npos)break;
        chain.remove_prefix(delim+1);
    } while(true);
    if(out.size()<2)throw std::runtime_error("IK chain needs at least 2 hierarchy nodes");
    return out;
}

// P3.5 static modeling commands operate on mesh-local metres, not skin bindings.
// New files only; texture-bearing edits must retain their asset root.
static std::size_t model_index(std::string_view v) {
    std::size_t n{};const auto [p,e]=std::from_chars(v.data(),v.data()+v.size(),n);
    if(e!=std::errc{} || p!=v.data()+v.size()) throw std::runtime_error("Expected nonnegative integer index/count");
    return n;
}
static unsigned model_uint(std::string_view v,unsigned cap) {
    auto n=model_index(v); if(n>cap) throw std::runtime_error("Integer argument exceeds limit");
    return static_cast<unsigned>(n);
}
static void model_output(const fs::path& output) {
    if(extension(output)!=".json") throw std::runtime_error("Model output must be .json");
    auto st=fs::symlink_status(output);
    if(fs::exists(st)||fs::is_symlink(st)) throw std::runtime_error("Model output must be a fresh file");
}
static Mesh& model_mesh(Scene& s,std::size_t index) {
    if(index>=s.meshes.size()) throw std::runtime_error("Mesh index out of range");
    return s.meshes[index];
}
static void model_safe_root(const Scene& s,const fs::path& input,const fs::path& output) {
    for(const auto& m:s.materials) {
        if(!m.base_color_texture.empty() || !m.normal_texture.empty()) {
            if(fs::weakly_canonical(fs::absolute(input).parent_path())!=fs::weakly_canonical(fs::absolute(output).parent_path()))
                throw std::runtime_error("Textured scene edits must share input asset directory");
        }
    }
}
static Scene model_scene(Mesh mesh) {
    Scene s; s.materials.push_back({"Model material",{0.65,0.74,0.82},0.05,0.45});
    if(!mesh.indices.empty()){mesh.material=0;s.meshes.push_back(std::move(mesh));s.nodes.push_back({"Model",-1,{}, {0}});fit_camera(s);}
    return s;
}
static const Mesh& model_operand(const Scene& s) {
    if(s.meshes.size()!=1 || s.nodes.size()!=1 || s.nodes[0].parent!=-1 || s.nodes[0].meshes!=std::vector<std::size_t>{0}
       || s.nodes[0].local.m!=Mat4{}.m) throw std::runtime_error("Boolean requires one untransformed indexed box mesh per scene");
    return s.meshes[0];
}
static nlohmann::json topology_json(const geometry::Topology& t) {
    return {{"edges",t.edges},{"boundary_edges",t.boundary_edges},{"nonmanifold_edges",t.nonmanifold_edges},
        {"winding_conflicts",t.winding_conflicts},{"degenerate_faces",t.degenerate_faces},{"duplicate_faces",t.duplicate_faces},
        {"nonmanifold_vertices",t.nonmanifold_vertices},{"unused_vertices",t.unused_vertices},{"components",t.components},
        {"signed_volume",t.signed_volume},{"closed_oriented",t.closed_oriented()},
        {"bounds",{{"min",xyz(t.bounds.min)},{"max",xyz(t.bounds.max)}}}};
}
static Vec3 json_vec3(const nlohmann::json& j) {
    if(!j.is_array()||j.size()!=3)throw std::runtime_error("Expected xyz array");
    Vec3 p{j.at(0).get<double>(),j.at(1).get<double>(),j.at(2).get<double>()};
    if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))throw std::runtime_error("Non-finite xyz");
    return p;
}
static nlohmann::json fit_spec(const fs::path& path) {
    if(extension(path)!=".json"||!fs::is_regular_file(path)||fs::file_size(path)>2*1024*1024)throw std::runtime_error("Reference spec must be a <=2MiB JSON file");
    std::ifstream in(path);if(!in)throw std::runtime_error("Cannot open reference spec");
    auto j=nlohmann::json::parse(in,[](int depth,nlohmann::json::parse_event_t,nlohmann::json&){if(depth>24)throw std::runtime_error("Reference spec depth limit");return true;});
    const auto& ps=j.at("points");const auto& cs=j.at("cameras");const auto& os=j.at("observations");
    if(!ps.is_array()||ps.size()>10000||!cs.is_array()||cs.size()>64||!os.is_array()||os.size()>20000)
        throw std::runtime_error("Reference fit input budget exceeded");
    std::vector<Vec3> points; std::vector<ref::CalibratedCamera> cams;std::vector<ref::Observation> obs;
    for(const auto& p:ps)points.push_back(json_vec3(p));
    for(const auto& v:cs){
        ref::CalibratedCamera c;c.pose.position=json_vec3(v.at("position"));c.pose.target=json_vec3(v.at("target"));c.pose.up=json_vec3(v.at("up"));
        auto projection=v.at("projection").get<std::string>();
        if(projection=="perspective")c.projection=ref::Projection::perspective;
        else if(projection=="orthographic")c.projection=ref::Projection::orthographic;
        else throw std::runtime_error("Invalid projection");
        c.width=v.at("width").get<int>();c.height=v.at("height").get<int>();
        c.fx=v.at("fx").get<double>();c.fy=v.at("fy").get<double>();c.cx=v.at("cx").get<double>();c.cy=v.at("cy").get<double>();
        c.near_m=v.value("near_m",0.001);c.far_m=v.value("far_m",1000.);cams.push_back(c);
    }
    for(const auto& v:os){
        const auto& p=v.at("pixel");if(!p.is_array()||p.size()!=2)throw std::runtime_error("Expected pixel [x,y]");
        ref::Observation o;o.point=v.at("point").get<std::size_t>();o.camera=v.at("camera").get<std::size_t>();
        o.pixel={p.at(0).get<double>(),p.at(1).get<double>()};o.weight=v.value("weight",1.);o.held_out=v.value("held_out",false);obs.push_back(o);
    }
    auto errs=[](const ref::Errors& e){return nlohmann::json{{"used",e.used},{"excluded",e.excluded},{"rms_px",e.rms_px},{"weight_sum",e.weight_sum}};};
    auto report_measurement=[&](const ref::Measurement& e){
        nlohmann::json rows=nlohmann::json::array();
        for(const auto& x:e.per_observation)rows.push_back({{"point",x.point},{"camera",x.camera},{"held_out",x.held_out},{"pixels",x.pixels?nlohmann::json(*x.pixels):nlohmann::json(nullptr)},{"plane_mm",x.plane_mm?nlohmann::json(*x.plane_mm):nlohmann::json(nullptr)}});
        return nlohmann::json{{"training",errs(e.training)},{"held_out",errs(e.held_out)},{"residuals",std::move(rows)}};
    };
    if(j.contains("delta_m")){
        const auto& d=j.at("delta_m");if(!d.is_array()||d.size()!=points.size())throw std::runtime_error("One delta_m vector required per point");
        std::vector<Vec3> delta;for(const auto& v:d)delta.push_back(json_vec3(v));
        auto f=ref::fit_shape(points,delta,cams,obs);auto out=report_measurement(f.errors);
        nlohmann::json positions=nlohmann::json::array();for(auto v:f.positions)positions.push_back(xyz(v));
        out["coefficient"]=f.coefficient;out["positions"]=std::move(positions);out["iterations"]=f.iterations;
        out["converged"]=f.converged;out["scope"]="one authored displacement basis, fixed known world frame";return out;
    }
    auto f=ref::fit_similarity(points,cams,obs);auto out=report_measurement(f.errors);
    out["scale"]=f.transform.scale;out["translation"]=xyz(f.transform.translation);out["iterations"]=f.iterations;out["converged"]=f.converged;
    out["scope"]="uniform scale and translation, fixed orientation; transverse mm is not 3D distance";return out;
}
static bool model_command(std::string_view cmd,int argc,char** argv) {
    if(cmd=="model-box"&&argc==9) {
        model_output(argv[2]);auto s=model_scene(geometry::make_box({scalar(argv[3]),scalar(argv[4]),scalar(argv[5])},{scalar(argv[6]),scalar(argv[7]),scalar(argv[8])}));save_scene(s,argv[2]);return true;
    }
    if(cmd=="model-topology"&&argc==4) {
        auto s=load_input(argv[2]);std::cout<<topology_json(geometry::analyze(model_mesh(s,model_index(argv[3])))).dump(2)<<"\n";return true;
    }
    if(cmd=="model-boolean"&&argc==6) {
        model_output(argv[5]);auto a=load_input(argv[2]),b=load_input(argv[3]);
        geometry::SolidOp op;std::string_view mode=argv[4];
        if(mode=="union")op=geometry::SolidOp::Union;
        else if(mode=="intersection")op=geometry::SolidOp::Intersection;
        else if(mode=="difference")op=geometry::SolidOp::Difference;
        else throw std::runtime_error("Boolean operator must be union, intersection, or difference");
        const auto& am=model_operand(a);const auto& bm=model_operand(b);
        const auto& material=a.materials.at(am.material);const auto& rightmaterial=b.materials.at(bm.material);
        if(!material.base_color_texture.empty()||!material.normal_texture.empty()||!rightmaterial.base_color_texture.empty()||!rightmaterial.normal_texture.empty())
            throw std::runtime_error("Box Boolean does not transfer authored texture mapping");
        auto mesh=geometry::box_boolean(am,bm,op);
        auto result=model_scene(std::move(mesh));result.materials[0]=material;
        save_scene(result,argv[5]);return true;
    }
    if(cmd=="model-reference-fit"&&argc==3){std::cout<<fit_spec(argv[2]).dump(2)<<"\n";return true;}
    if((cmd=="model-refine"&&argc==6)||(cmd=="model-subdivide"&&argc==6)||(cmd=="model-brush"&&argc==10)||(cmd=="model-simplify"&&argc==6)||(cmd=="model-weld"&&argc==6)||(cmd=="model-mirror"&&argc==7)||(cmd=="model-extrude"&&argc==7)||(cmd=="model-inset"&&argc==7)||(cmd=="model-split-edge"&&argc==8)||(cmd=="model-cut-plane"&&argc==9)){
        const auto output=argv[argc-1];model_output(output);
        auto s=load_input(argv[2]);model_safe_root(s,argv[2],output);auto& m=model_mesh(s,model_index(argv[3]));
        if(cmd=="model-refine")m=sculpt::refine(m,scalar(argv[4]));
        else if(cmd=="model-subdivide")m=sculpt::triangulate(sculpt::subdivide(sculpt::pair_planar_quads(m),model_uint(argv[4],5)));
        else if(cmd=="model-brush"){sculpt::Brush b;b.center={scalar(argv[4]),scalar(argv[5]),scalar(argv[6])};b.radius=scalar(argv[7]);b.strength=scalar(argv[8]);m=sculpt::brush(m,b);}
        else if(cmd=="model-simplify")m=sculpt::simplify_planar(m,scalar(argv[4]));
        else if(cmd=="model-weld")m=geometry::weld(m,scalar(argv[4]));
        else if(cmd=="model-mirror")m=geometry::mirror(m,model_uint(argv[4],2),scalar(argv[5]));
        else if(cmd=="model-extrude")m=geometry::extrude_face(m,model_index(argv[4]),scalar(argv[5]));
        else if(cmd=="model-inset")m=geometry::inset_face(m,model_index(argv[4]),scalar(argv[5]));
        else if(cmd=="model-cut-plane")m=geometry::cut_plane(m,{scalar(argv[4]),scalar(argv[5]),scalar(argv[6])},scalar(argv[7]));
        else if(cmd=="model-split-edge")m=geometry::split_edge(m,model_uint(argv[4],249999),model_uint(argv[5],249999),scalar(argv[6]));
        validate_scene(s);save_scene(s,output);return true;
    }
    if(cmd=="model-intersections"&&argc==4) {
        auto s=load_input(argv[2]);auto r=geometry::check_intersections(model_mesh(s,model_index(argv[3])));
        std::cout<<nlohmann::json{{"comparisons",r.comparisons},{"intersections",r.intersections},{"scope","bounded triangle intersection test"}}.dump(2)<<"\n";return true;
    }
    if(cmd=="model-bevel-box"&&argc==6) {
        model_output(argv[5]);auto s=load_input(argv[2]);model_safe_root(s,argv[2],argv[5]);
        auto& m=model_mesh(s,model_index(argv[3]));if(!s.materials.at(m.material).base_color_texture.empty()||!s.materials.at(m.material).normal_texture.empty())throw std::runtime_error("Box bevel does not preserve authored texture mapping");
        m=geometry::bevel_box(m,scalar(argv[4]));validate_scene(s);save_scene(s,argv[5]);return true;
    }
    if(cmd=="model-apply-normal"&&argc==6){
        model_output(argv[5]);auto s=load_input(argv[2]);model_safe_root(s,argv[2],argv[5]);auto& m=model_mesh(s,model_index(argv[3]));
        fs::path inputRoot=fs::weakly_canonical(fs::absolute(argv[2]).parent_path());
        fs::path outputRoot=fs::weakly_canonical(fs::absolute(argv[5]).parent_path());
        if(inputRoot!=outputRoot)throw std::runtime_error("Normal-map edit requires the same scene asset directory");
        fs::path relative=argv[4];if(relative.empty()||relative.is_absolute()||extension(relative)!=".ppm")throw std::runtime_error("Expected project-relative raw linear PPM normal map");
        for(const auto& part:relative)if(part==".."||part==".")throw std::runtime_error("Invalid normal map path component");
        auto resolved=fs::weakly_canonical(inputRoot/relative);
        auto under=resolved.lexically_relative(inputRoot);
        if(under.empty()||under.is_absolute()||*under.begin()==".."||!fs::is_regular_file(resolved))throw std::runtime_error("Normal map must resolve inside scene asset directory");
        auto mat=s.materials.at(m.material);mat.name+=" (normal mapped)";mat.normal_texture=relative.generic_string();m.material=s.materials.size();s.materials.push_back(std::move(mat));
        // Decode via normal map packing to prove it is a supported valid file before saving.
        auto packed=rt::pack_scene(s);rt::populate_textures(packed,s,inputRoot);
        validate_scene(s);save_scene(s,argv[5]);return true;
    }
    if(cmd=="model-groom-demo"&&(argc==3||argc==4)){
        model_output(argv[2]);auto sides=argc==4?model_uint(argv[3],16):3;
        auto s=groom::demo_scene(sides);validate_scene(s);save_scene(s,argv[2]);return true;
    }
    if(cmd=="model-groom"&&argc==9){
        model_output(argv[8]);auto s=load_input(argv[2]);model_safe_root(s,argv[2],argv[8]);
        auto index=model_index(argv[3]);groom::Settings settings;
        settings.density_per_m2=scalar(argv[4]);settings.length_m=scalar(argv[5]);settings.root_radius_m=scalar(argv[6]);settings.seed=model_index(argv[7]);
        auto result=groom::generate(model_mesh(s,index),settings);
        if(!result.mesh.indices.empty()){
            result.mesh.material=s.materials.size();s.materials.push_back({"White fur",{0.87,0.85,0.81},0.,0.74});s.materials.back().anisotropy=.55;
            const auto id=s.meshes.size();s.meshes.push_back(std::move(result.mesh));
            bool attached=false;
            for(auto& node:s.nodes)if(std::find(node.meshes.begin(),node.meshes.end(),index)!=node.meshes.end()){node.meshes.push_back(id);attached=true;}
            if(!attached)throw std::runtime_error("Source mesh has no scene node");
        }
        validate_scene(s);save_scene(s,argv[8]);
        const auto& q=result.stats;
        std::cout<<nlohmann::json{{"strands",q.strands},{"vertices",q.vertices},{"triangles",q.triangles},{"mesh_bytes",q.mesh_bytes},{"curve_bytes",q.curve_bytes},{"surface_area_m2",q.surface_area_m2},{"max_root_residual_m",q.max_root_residual_m},{"method","geometric tubes, not fiber BSDF"}}.dump(2)<<"\n";return true;
    }
    if(cmd=="model-uv-inspect"&&argc==5){
        auto s=load_input(argv[2]);auto u=surface::inspect_uv(model_mesh(s,model_index(argv[3])),model_uint(argv[4],4096));
        std::cout<<nlohmann::json{{"triangles",u.triangles},{"flipped",u.flipped},{"degenerate",u.degenerate},{"outside",u.outside},{"overlapping_pairs",u.overlapping_pairs},{"summed_uv_area",u.summed_uv_area},{"min_texels_per_m",u.min_texels_per_m},{"max_texels_per_m",u.max_texels_per_m},{"valid",u.valid()}}.dump(2)<<"\n";return true;
    }
    if(cmd=="model-uv-pack"&&argc==7){
        model_output(argv[6]);auto s=load_input(argv[2]);model_safe_root(s,argv[2],argv[6]);
        auto& m=model_mesh(s,model_index(argv[3]));const auto& mat=s.materials.at(m.material);
        if(!mat.base_color_texture.empty()||!mat.normal_texture.empty())throw std::runtime_error("UV repacking textured mesh requires explicit rebake; existing texture mapping protected");
        m=surface::pack_charts(m,model_uint(argv[4],4096),model_uint(argv[5],256));validate_scene(s);save_scene(s,argv[6]);return true;
    }
    if(cmd=="model-bake-detail"&&argc==9){
        fs::path dir=argv[8];const auto st=fs::symlink_status(dir);if(fs::exists(st)||fs::is_symlink(st))throw std::runtime_error("Bake requires new output directory");
        auto lo=load_input(argv[2]),hi=load_input(argv[4]);
        auto r=surface::bake_detail(model_mesh(lo,model_index(argv[3])),model_mesh(hi,model_index(argv[5])),model_uint(argv[6],2048),scalar(argv[7]));
        if(!fs::create_directory(dir))throw std::runtime_error("Cannot create bake output directory");
        auto n=r.resolution;
        std::ofstream normal(dir/"normal.ppm",std::ios::binary);normal<<"P6\n"<<n<<" "<<n<<"\n255\n";
        for(const auto& col:r.normal_rgb){for(double v:{col.x,col.y,col.z})normal.put(static_cast<char>(std::lround(std::clamp(v,0.,1.)*255.)));}
        std::ofstream displacement(dir/"displacement_m.json");displacement<<nlohmann::json{{"resolution",n},{"units","meters"},{"orientation","top-left row order"},{"pixels",r.displacement_m}}.dump();
        std::ofstream mask(dir/"mask.pgm",std::ios::binary);mask<<"P5\n"<<n<<" "<<n<<"\n255\n";
        for(auto v:r.mask)mask.put(static_cast<char>(v==2?255:v==1?127:0));
        if(!normal||!displacement||!mask)throw std::runtime_error("Bake output write failed");
        normal.close();displacement.close();mask.close();
        auto report=nlohmann::json{{"resolution",n},{"covered",r.covered},{"hit",r.hit},{"missed",r.missed},{"normal_map","normal.ppm"},{"displacement_map","displacement_m.json"},{"mask","mask.pgm"}};
        std::ofstream info(dir/"report.json");if(!(info<<report.dump(2)))throw std::runtime_error("Bake report write failed");
        std::cout<<report.dump(2)<<"\n";return true;
    }
    return false;
}

static std::string read_face_document(const fs::path& input) {
    if(extension(input)!=".json" || !fs::is_regular_file(input)) throw std::runtime_error("Face fit input must be a JSON file");
    constexpr std::uintmax_t cap=16u*1024u*1024u;
    auto n=fs::file_size(input);
    if(n==0 || n>cap) throw std::runtime_error("Face fit JSON outside bounded size");
    std::ifstream f(input,std::ios::binary);
    std::string content(static_cast<std::size_t>(n),'\0');
    if(!f.read(content.data(),static_cast<std::streamsize>(n)) || f.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("Could not read exact bounded face fit document");
    return content;
}
static bool fidelity_command(std::string_view cmd,int argc,char**argv) {
    if(cmd=="face-fit" && argc==3){std::cout<<facefit::fit_document(read_face_document(argv[2]))<<"\n";return true;}
    if(cmd=="face-anatomy-demo" && argc==3){
        model_output(argv[2]);auto scene=face_anatomy::demo_scene();validate_scene(scene);save_scene(scene,argv[2]);return true;
    }
    if(cmd=="face-bridge-loops" && argc==7){
        model_output(argv[6]);auto scene=load_input(argv[2]);model_safe_root(scene,argv[2],argv[6]);
        const auto index=model_index(argv[3]);const auto spec=nlohmann::json::parse(read_face_document(argv[4]));
        if(!spec.is_object()||spec.size()!=2||!spec.contains("first")||!spec.contains("second"))throw std::runtime_error("Loop specification requires first and second integer arrays");
        auto loop=[](const nlohmann::json& a){
            if(!a.is_array()||a.size()<3||a.size()>4096)throw std::runtime_error("Invalid bounded loop size");
            std::vector<std::uint32_t> out;out.reserve(a.size());
            for(auto& v:a){if(!v.is_number_integer()||v.get<long long>()<0||v.get<unsigned long long>()>249999)throw std::runtime_error("Invalid mesh loop index");out.push_back(v.get<std::uint32_t>());}return out;};
        auto& mesh=model_mesh(scene,index);auto bridged=face_anatomy::bridge_boundary_loops(mesh,loop(spec.at("first")),loop(spec.at("second")),model_uint(argv[5],32));
        mesh=std::move(bridged.mesh);validate_scene(scene);save_scene(scene,argv[6]);
        std::cout<<nlohmann::json{{"interior_loops",bridged.interior_loops.size()},{"topology",topology_json(geometry::analyze(mesh))}}.dump(2)<<"\n";
        return true;
    }
    if(cmd=="face-expression-demo" && argc==4){
        model_output(argv[2]);std::string_view preset=argv[3];facial::Controls ctrl;
        if(preset=="blink"){ctrl.blink_left=1;ctrl.blink_right=1;}
        else if(preset=="smile")ctrl.smile=1;
        else if(preset=="jaw-open")ctrl.jaw_open=1;
        else if(preset=="look-up")ctrl.look=1;
        else if(preset=="look-down")ctrl.look=-1;
        else if(preset!="neutral")throw std::runtime_error("Unknown facial expression preset");
        auto head=face_anatomy::build();facial::Report q;
        auto scene=facial::demo_scene(head,ctrl,&q);validate_scene(scene);save_scene(scene,argv[2]);
        std::cout<<nlohmann::json{{"preset",preset},{"passed",q.passed},{"topology_preserved",q.topology_preserved},
          {"finite",q.finite},{"min_globe_clearance_m",q.min_globe_clearance},{"min_lid_gap_m",q.min_lid_gap},
          {"max_lid_gap_m",q.max_lid_gap},{"min_lip_gap_m",q.min_lip_gap},{"max_lip_gap_m",q.max_lip_gap},
          {"worst_edge_ratio",q.worst_edge_ratio},{"degenerate_triangles",q.degenerate_triangles},
          {"flipped_triangles",q.flipped_triangles},{"extreme_edges",q.extreme_edges},{"bad_normals",q.bad_normals}}.dump(2)<<"\n";
        return true;
    }
    if(cmd=="face-groom-demo" && (argc==3||argc==4)){
        model_output(argv[2]);bool fine=argc==3 || std::string_view(argv[3])=="fine";
        if(argc==4 && !fine && std::string_view(argv[3])!="coarse")throw std::runtime_error("Expected fine or coarse groom LOD");
        std::array<face_groom::Stats,3> stats{};auto scene=face_groom::demo_scene(fine,&stats);validate_scene(scene);save_scene(scene,argv[2]);
        nlohmann::json regions=nlohmann::json::array();const char* names[]={"scalp","brows","lashes"};
        for(std::size_t i=0;i<stats.size();++i){auto& t=stats[i];regions.push_back({{"region",names[i]},{"guides",t.guides},{"spans",t.spans},{"knots",t.knots},{"triangles",t.triangles},{"geometry_bytes",t.geometry_bytes},{"curve_payload_bytes",t.curve_payload_bytes},{"max_root_gap_m",t.max_root_gap_m},{"max_leaf_bound_m",t.max_leaf_bound_m}});}
        std::cout<<nlohmann::json{{"lod",fine?"fine":"coarse"},{"regions",regions},{"representation","adaptive tessellated anchored curves, no native curve ray primitive"}}.dump(2)<<"\n";return true;
    }
    return false;
}

static bool sim_command(std::string_view cmd,int argc,char** argv) {
    if(cmd=="sim-drop" && (argc==3 || argc==8)){
        model_output(argv[2]);
        physics::DropSpec spec;
        if(argc==8){
            spec.initial_y_m=scalar(argv[3]);
            spec.steps=model_uint(argv[4],1200);
            spec.dt_s=scalar(argv[5]);
            spec.substeps=model_uint(argv[6],64);
            spec.restitution=scalar(argv[7]);
        }
        auto res=physics::run_rigid_drop(spec);
        save_scene(res.scene,argv[2]);
        nlohmann::json traj=nlohmann::json::array();
        for(const auto& s:res.trajectory){
            traj.push_back({{"step",s.step},{"time_s",s.time_s},{"y",s.y_m},{"vy",s.vy_mps},
                {"max_penetration_m",s.max_penetration_m},{"kinetic_energy_j",s.kinetic_energy_j},
                {"potential_energy_j",s.potential_energy_j}});
        }
        nlohmann::json out{
            {"scenario","rigid_drop"},{"initial_y_m",res.spec.initial_y_m},
            {"body_radius_m",res.spec.radius_m},{"ground_y_m",0.0},
            {"gravity_y_mps2",res.spec.gravity.y},{"steps",res.spec.steps},
            {"dt_s",res.spec.dt_s},{"substeps",res.spec.substeps},
            {"restitution",res.spec.restitution},{"final_y_m",res.final_y_m},
            {"final_vy_mps",res.final_vy_mps},{"max_penetration_m",res.max_penetration_m},
            {"impact_step",res.impact_step?nlohmann::json(*res.impact_step):nlohmann::json(nullptr)},
            {"max_bounce_y_m",res.max_bounce_y_m},
            {"bounce_height_above_contact_m",res.bounce_height_above_contact_m},
            {"kinetic_energy_j",res.kinetic_energy_j},{"potential_energy_j",res.potential_energy_j},
            {"active_contacts",res.active_contacts},{"trajectory",std::move(traj)}
        };
        std::cout<<out.dump(2)<<"\n";return true;
    }
    if(cmd=="sim-collide" && (argc==3 || argc==8)){
        model_output(argv[2]);
        physics::CollideSpec spec;
        if(argc==8){
            spec.box_count=model_uint(argv[3],32);
            spec.steps=model_uint(argv[4],1200);
            spec.dt_s=scalar(argv[5]);
            spec.substeps=model_uint(argv[6],64);
            std::string_view m=argv[7];
            if(m=="stack")spec.mode=physics::CollideMode::Stack;
            else if(m=="impact")spec.mode=physics::CollideMode::Impact;
            else if(m=="ramp")spec.mode=physics::CollideMode::Ramp;
            else throw std::runtime_error("sim-collide mode must be stack, impact, or ramp");
        }
        auto res=physics::run_rigid_collide(spec);
        save_scene(res.scene,argv[2]);
        const char* mode_str=(res.spec.mode==physics::CollideMode::Stack)?"stack":
                             (res.spec.mode==physics::CollideMode::Impact)?"impact":"ramp";
        nlohmann::json bodies=nlohmann::json::array();
        for(const auto& b:res.bodies){
            bodies.push_back({{"id",b.id},{"name",b.name},{"position",xyz(b.position)},
                {"orientation",{b.orientation.x,b.orientation.y,b.orientation.z,b.orientation.w}},
                {"linear_velocity",xyz(b.linear_velocity)},{"angular_velocity",xyz(b.angular_velocity)}});
        }
        nlohmann::json out{
            {"scenario","rigid_collide"},{"mode",mode_str},{"box_count",res.spec.box_count},
            {"steps",res.spec.steps},{"dt_s",res.spec.dt_s},{"substeps",res.spec.substeps},
            {"max_penetration_m",res.max_penetration_m},{"final_penetration_m",res.final_penetration_m},
            {"active_contacts",res.active_contacts},{"broadphase_pairs",res.broadphase_pairs},
            {"kinetic_energy_j",res.kinetic_energy_j},{"potential_energy_j",res.potential_energy_j},
            {"max_linear_speed_mps",res.max_linear_speed_mps},{"max_lateral_drift_m",res.max_lateral_drift_m},
            {"bodies",std::move(bodies)}
        };
        std::cout<<out.dump(2)<<"\n";return true;
    }
    if(cmd=="sim-cloth" && (argc==3 || argc==4 || argc==7 || argc==10)){
        model_output(argv[2]);
        physics::ClothSimSpec spec;
        Scene posed_scene;
        std::string mode_name="sphere";
        if(argc>=4){
            std::string_view m=argv[3];
            if(m=="sphere"){
                if(argc!=4 && argc!=7)throw std::runtime_error("Usage: sim-cloth <new.json> sphere [steps dt substeps]");
                spec.mode=physics::ClothMode::SphereDrape;mode_name="sphere";
                if(argc==7){spec.steps=model_uint(argv[4],1200);spec.dt_s=scalar(argv[5]);spec.substeps=model_uint(argv[6],512);}
            } else if(m=="softbody"){
                if(argc!=4 && argc!=7)throw std::runtime_error("Usage: sim-cloth <new.json> softbody [steps dt substeps]");
                spec.mode=physics::ClothMode::SoftBodyDrop;mode_name="softbody";
                if(argc==7){spec.steps=model_uint(argv[4],1200);spec.dt_s=scalar(argv[5]);spec.substeps=model_uint(argv[6],512);}
            } else if(m=="rig"){
                if(argc!=7 && argc!=10)throw std::runtime_error("Usage: sim-cloth <new.json> rig <rig.glb> <clip> <seconds> [steps dt substeps]");
                spec.mode=physics::ClothMode::RigDrape;mode_name="rig";
                auto asset=load_rig(argv[4]);
                posed_scene=bake_pose(asset,timed_pose(asset,argv[5],argv[6]));
                spec.posed_scene=&posed_scene;
                if(argc==10){spec.steps=model_uint(argv[7],1200);spec.dt_s=scalar(argv[8]);spec.substeps=model_uint(argv[9],512);}
            } else {
                throw std::runtime_error("sim-cloth mode must be sphere, softbody, or rig");
            }
        }
        auto res=physics::run_cloth_sim(spec);
        save_scene(res.scene,argv[2]);
        const auto& d=res.diagnostics;
        nlohmann::json out{
            {"scenario","cloth"},{"mode",mode_name},{"cloth_mesh_index",0},
            {"steps",res.steps},{"dt_s",res.dt_s},{"substeps",res.substeps},
            {"particle_count",d.particle_count},{"triangle_count",d.triangle_count},
            {"min_clearance_m",d.min_clearance_m},{"max_penetration_m",d.max_penetration_m},
            {"max_edge_stretch",d.max_edge_stretch},{"min_edge_ratio",d.min_edge_ratio},
            {"rest_volume_m3",d.rest_volume_m3},{"current_volume_m3",d.current_volume_m3},
            {"volume_ratio",d.volume_ratio},{"active_contacts",d.active_contacts},
            {"edge_contacts",d.edge_contacts},{"kinetic_energy_j",d.kinetic_energy_j}
        };
        if(res.mode==physics::ClothMode::SphereDrape){
            out["collider_sphere"]={{"center",xyz(res.collider_sphere_center)},{"radius",res.collider_sphere_radius_m}};
        } else if(res.has_rig_bounds){
            out["rig_bounds"]={{"min",xyz(res.rig_bounds.min)},{"max",xyz(res.rig_bounds.max)}};
        }
        std::cout<<out.dump(2)<<"\n";return true;
    }
    if(cmd=="sim-particles" && (argc==3 || argc==8)){
        model_output(argv[2]);
        physics::ParticleSimSpec spec;
        std::string em_name="disk";
        if(argc==8){
            spec.steps=model_uint(argv[3],1200);
            spec.dt_s=scalar(argv[4]);
            spec.seed=model_index(argv[5]);
            spec.emit_count=model_uint(argv[6],20000);
            std::string_view et=argv[7];
            if(et=="point"){spec.emitter_type=physics::particles::EmitterType::Point;em_name="point";}
            else if(et=="disk"){spec.emitter_type=physics::particles::EmitterType::Disk;em_name="disk";}
            else if(et=="mesh"){spec.emitter_type=physics::particles::EmitterType::MeshSurface;em_name="mesh";}
            else throw std::runtime_error("sim-particles emitter_type must be point, disk, or mesh");
        }
        auto res=physics::run_particle_sim(spec);
        save_scene(res.scene,argv[2]);
        nlohmann::json pos_arr=nlohmann::json::array();
        for(const auto& p:res.active_particles)pos_arr.push_back(xyz(p.position));
        nlohmann::json bounds=res.has_bounds?nlohmann::json{{"min",xyz(res.bounds.min)},{"max",xyz(res.bounds.max)}}:nlohmann::json(nullptr);
        nlohmann::json out{
            {"scenario","particles"},{"emitter_type",em_name},{"seed",res.spec.seed},
            {"steps",res.spec.steps},{"dt_s",res.spec.dt_s},{"capacity",res.stats.capacity},
            {"total_emitted",res.stats.total_emitted},{"active_count",res.stats.active_count},
            {"total_culled",res.stats.total_culled},{"dropped_on_capacity",res.stats.dropped_on_capacity},
            {"collisions",res.stats.collisions},{"conserved",res.conserved},
            {"sim_time_s",res.stats.sim_time},{"bounds",std::move(bounds)},
            {"active_positions",std::move(pos_arr)}
        };
        std::cout<<out.dump(2)<<"\n";return true;
    }
    if(cmd=="sim-fluid" && (argc==3 || argc==4 || argc==7)){
        model_output(argv[2]);
        physics::FluidSimSpec spec;
        std::string mode_name="dambreak";
        if(argc>=4){
            std::string_view m=argv[3];
            if(m=="dambreak"){spec.mode=physics::FluidMode::DamBreak;mode_name="dambreak";}
            else if(m=="cloth-coupled"){spec.mode=physics::FluidMode::ClothCoupled;mode_name="cloth-coupled";}
            else throw std::runtime_error("sim-fluid mode must be dambreak or cloth-coupled");
        }
        if(argc==7){
            spec.steps=model_uint(argv[4],600);
            spec.dt_s=scalar(argv[5]);
            spec.substeps=model_uint(argv[6],16);
        }
        auto res=physics::run_fluid_sim(spec);
        save_scene(res.scene,argv[2]);
        const auto& m=res.metrics;
        nlohmann::json out{
            {"scenario","fluid"},{"mode",mode_name},{"steps",res.spec.steps},
            {"dt_s",res.spec.dt_s},{"substeps",res.spec.substeps},
            {"particle_count",m.particle_count},{"initial_particle_count",m.initial_particle_count},
            {"count_conserved",m.count_conserved},{"contained",res.contained},
            {"container_min",xyz(res.container_min)},{"container_max",xyz(res.container_max)},
            {"min_particle_pos",xyz(res.min_particle_pos)},{"max_particle_pos",xyz(res.max_particle_pos)},
            {"avg_density",m.avg_density},{"rest_density",1000.0},
            {"avg_density_error",m.avg_density_error},{"max_density_error",m.max_density_error},
            {"avg_raw_density_error",m.avg_raw_density_error},{"max_raw_density_error",m.max_raw_density_error},
            {"max_boundary_penetration_m",m.max_boundary_penetration},
            {"kinetic_energy_j",m.kinetic_energy}
        };
        if(res.spec.mode==physics::FluidMode::ClothCoupled){
            out["wetted_triangles"]=res.wetted_triangles;
            out["reflected_particles"]=res.reflected_particles;
            out["net_cloth_drag_impulse"]=xyz(res.net_cloth_drag_impulse);
            out["net_cloth_contact_impulse"]=xyz(res.net_cloth_contact_impulse);
        }
        std::cout<<out.dump(2)<<"\n";return true;
    }
    if(cmd=="sim-fracture" && (argc==3 || argc==8)){
        model_output(argv[2]);
        physics::FractureSimSpec spec;
        if(argc==8){
            spec.impulse=scalar(argv[3]);
            spec.max_fragments=model_uint(argv[4],64);
            spec.seed=model_index(argv[5]);
            spec.steps=model_uint(argv[6],600);
            spec.dt_s=scalar(argv[7]);
        }
        auto res=physics::run_fracture_sim(spec);
        save_scene(res.scene,argv[2]);
        nlohmann::json out{
            {"scenario","fracture"},{"impulse",res.spec.impulse},
            {"impulse_threshold",res.spec.impulse_threshold},{"fractured",res.fractured},
            {"fragment_count",res.fragment_count},{"all_watertight",res.all_watertight},
            {"initial_volume_m3",res.initial_volume_m3},{"total_shard_volume_m3",res.total_shard_volume_m3},
            {"volume_error_rel",res.volume_error_rel},{"initial_mass_kg",res.initial_mass_kg},
            {"total_shard_mass_kg",res.total_shard_mass_kg},{"mass_error_rel",res.mass_error_rel},
            {"dust_count",res.dust_count},{"seed",res.spec.seed},
            {"steps",res.spec.steps},{"dt_s",res.spec.dt_s},
            {"shard_mesh_indices",res.shard_mesh_indices}
        };
        std::cout<<out.dump(2)<<"\n";return true;
    }
    if(cmd=="sim-cuda-check" && (argc==2 || argc==3 || argc==6)){
        physics::CudaParitySpec spec;
        std::string mode_name="parity";
        if(argc>=3){
            std::string_view m=argv[2];
            if(m=="cpu"){spec.mode=physics::CudaBackendMode::Cpu;mode_name="cpu";}
            else if(m=="cuda"){spec.mode=physics::CudaBackendMode::Cuda;mode_name="cuda";}
            else if(m=="parity"){spec.mode=physics::CudaBackendMode::Parity;mode_name="parity";}
            else throw std::runtime_error("sim-cuda-check mode must be cpu, cuda, or parity");
        }
        if(argc==6){
            spec.particle_count=model_uint(argv[3],200000);
            spec.steps=static_cast<int>(model_uint(argv[4],600));
            spec.dt_s=static_cast<float>(scalar(argv[5]));
        }
        auto res=physics::run_cuda_parity(spec);
        nlohmann::json out{
            {"scenario","cuda_check"},{"mode",mode_name},{"diagnostic",res.diagnostic},
            {"particle_count",res.particle_count},{"constraint_count",res.constraint_count},
            {"steps",res.steps},{"dt_s",res.dt_s},{"substeps",res.substeps},
            {"solver_iterations",res.solver_iterations},
            {"cpu_ran",res.cpu_ran},{"cuda_ran",res.cuda_ran},
            {"backend_cpu",res.backend_cpu},{"backend_cuda",res.backend_cuda},
            {"cpu_compute_seconds",res.cpu_compute_seconds},{"cuda_compute_seconds",res.cuda_compute_seconds},
            {"pos_max_abs_error",res.pos_max_abs_error},{"pos_rel_l2",res.pos_rel_l2},
            {"vel_max_abs_error",res.vel_max_abs_error},{"vel_rel_l2",res.vel_rel_l2},
            {"gpu_alloc_bytes",res.gpu_alloc_bytes},
            {"vram_free_before_bytes",res.vram_free_before_bytes},
            {"vram_free_after_bytes",res.vram_free_after_bytes},
            {"vram_total_bytes",res.vram_total_bytes}
        };
        std::cout<<out.dump(2)<<"\n";return true;
    }
    return false;
}

static void help() {
    std::cout<<"Meshyni agent-first native 3D engine\n"
             <<"Usage:\n"
             <<"  meshyni --version | doctor | --help\n"
             <<"  meshyni inspect <asset.obj|asset.gltf|asset.glb|scene.json>\n"
             <<"  meshyni convert <asset-or-scene> <new-scene.json>\n"
             <<"  meshyni render <asset-or-scene> <new-preview.ppm> [width height]\n"
             <<"  meshyni gpu-doctor\n"
             <<"  meshyni trace <asset-or-scene> <new.ppm|new.png|new.pfm> [width height samples bounces cpu|cuda]\n"
             <<"  meshyni trace-opt <asset-or-scene> <new.png|ppm|pfm> <width> <height> <spp> <bounces> <cpu|cuda> <median|sah12|canonical-median|canonical-sah12> <interactive|offline> <legacy|cached> <random|stratified> [general|opaque-auto]\n"
             <<"  meshyni trace-progressive-opt <asset-or-scene> <new.png|ppm|pfm> <width> <height> <total-spp> <pass-spp> <bounces> <cpu|cuda> <median|sah12|canonical-median|canonical-sah12> <interactive|offline> <legacy|cached> <random|stratified> [new-filtered.png|ppm|pfm]\n"
             <<"  meshyni trace-progressive <asset-or-scene> <new.png|ppm|pfm> <width> <height> <total-spp> <pass-spp> <bounces> <cpu|cuda> [new-filtered.png|ppm|pfm]\n"
             <<"  meshyni raster <asset-or-scene> <new.png|ppm|pfm> <width> <height> <1|4> [shadows|no-shadows]\n"
             <<"  meshyni trace-quality <asset-or-scene> <new.png|ppm|pfm> <width> <height> <spp> <bounces> <cpu|cuda> <off|cpu-detail|cpu-balanced|cuda-detail|cuda-balanced>\n"
             <<"  meshyni agent-scene inspect <project-root> <relative.scene.json>\n"
             <<"  meshyni agent-scene edit <project-root> <relative.scene.json|@new> <relative-batch.json> <new-relative.scene.json>\n"
             <<"  meshyni capabilities [--op=<operation-id>] [--compact]\n"
             <<"  meshyni workflow capabilities|plan|execute|inspect ...\n"
             <<"  meshyni shot-sequence <asset-root> <output-dir> <manifest.shot.json> [--max-new=N]\n"
             <<"  meshyni sequence <asset-root> <output-dir> <width> <height> <fps> <backend> <spp> <denoiser> <scene.json> ...\n"
             <<"  meshyni rig-inspect <rigged.glb|gltf>\n"
             <<"  meshyni pose <rigged.glb> <clip-name-or-index|@rest> <seconds> <new-scene.json>\n"
             <<"  meshyni pose-render <rigged.glb> <clip> <seconds> <new.png|ppm|pfm> [width height samples bounces cpu|cuda]\n"
             <<"  meshyni pose-ik <rigged.glb> <clip> <seconds> <node-indices> <x> <y> <z> <new-scene.json>\n"
             <<"  meshyni pose-sequence <rigged.glb> <clip> <new-directory> [fps width height]\n"
             <<"  meshyni model-box <new.json> <loX> <loY> <loZ> <hiX> <hiY> <hiZ>\n"
             <<"  meshyni model-boolean <a.json> <b.json> <union|intersection|difference> <new.json>\n"
             <<"  meshyni model-topology <scene> <mesh-index>\n"
             <<"  meshyni model-refine|model-subdivide|model-simplify|model-weld <scene> <mesh-index> <value> <new.json>\n"
             <<"  meshyni model-brush <scene> <mesh-index> <cx> <cy> <cz> <radius> <strength> <new.json>\n"
             <<"  meshyni model-mirror <scene> <mesh-index> <axis 0|1|2> <plane> <new.json>\n"
             <<"  meshyni model-extrude|model-inset <scene> <mesh-index> <face-index> <value> <new.json>\n"
             <<"  meshyni model-split-edge <scene> <mesh-index> <from> <to> <fraction> <new.json>\n"
             <<"  meshyni model-cut-plane <scene> <mesh-index> <nx> <ny> <nz> <offset-m> <new.json>\n"
             <<"  meshyni model-reference-fit <spec.json> (optional delta_m authored shape)\n"
             <<"  meshyni face-fit <bounded-spec.json>\n"
             <<"  meshyni face-anatomy-demo <new-scene.json>\n"
             <<"  meshyni face-expression-demo <new-scene.json> <neutral|blink|smile|jaw-open|look-up|look-down>\n"
             <<"  meshyni face-bridge-loops <scene> <mesh-index> <loops.json> <interior-rows> <new.json>\n"
             <<"  meshyni face-groom-demo <new-scene.json> [fine|coarse]\n"
             <<"  meshyni model-intersections <scene> <mesh-index>\n"
             <<"  meshyni model-bevel-box <scene> <mesh-index> <setback-m> <new.json>\n"
             <<"  meshyni model-apply-normal <scene> <mesh-index> <relative-map.ppm> <new.json>\n"
             <<"  meshyni model-groom-demo <new.json> [tube-sides]\n"
             <<"  meshyni model-groom <scene> <mesh-index> <density/m2> <length-m> <root-radius-m> <seed> <new.json>\n"
             <<"  meshyni model-uv-inspect <scene> <mesh-index> <resolution>\n"
             <<"  meshyni model-uv-pack <scene> <mesh-index> <resolution> <padding-px> <new.json>\n"
             <<"  meshyni model-bake-detail <low> <low-index> <high> <high-index> <resolution> <max-distance-m> <new-directory>\n"
             <<"  meshyni sim-drop <new-scene.json> [y0 steps dt substeps restitution]\n"
             <<"  meshyni sim-collide <new-scene.json> [boxes steps dt substeps stack|impact|ramp]\n"
             <<"  meshyni sim-cloth <new-scene.json> [sphere|softbody [steps dt substeps]] | [rig <rig.glb> <clip> <sec> [steps dt substeps]]\n"
             <<"  meshyni sim-particles <new-scene.json> [steps dt seed emit-count point|disk|mesh]\n"
             <<"  meshyni sim-fluid <new-scene.json> [dambreak|cloth-coupled [steps dt substeps]]\n"
             <<"  meshyni sim-fracture <new-scene.json> [impulse fragments seed steps dt]\n"
             <<"  meshyni sim-cuda-check [cpu|cuda|parity [particle-count steps dt]]\n"
             ;
}
int main(int argc, char** argv) {
    try {
        if(argc==1){help();return 0;}
        std::string_view cmd=argv[1];
        if(argc==2 && cmd=="--version"){std::cout<<"Meshyni "<<version()<<"\n";return 0;}
        if(argc==2 && cmd=="--help"){help();return 0;}
        if(argc==2 && cmd=="doctor"){
            auto gpu=cuda_info();
            std::cout<<"Meshyni "<<version()<<"\nC++ core: ready\n"
                     <<"CUDA Toolkit runtime discovery (separate from driver PTX): "<<(gpu.compiled?"compiled":"not compiled")<<"\n"
                     <<"CUDA devices: "<<gpu.device_count<<"\n"<<gpu.detail<<"\n"
                     <<"P1: scene graph, OBJ and static glTF/GLB import, JSON persistence, CPU PPM previews.\n"
                     <<"P2: native BVH/PBR path tracer, textures and image export; GPU availability: see gpu-doctor.\n"
                     <<"P3: rigged GLB import, animation sampling, morph/skinning pose bake, constrained IK.\n"
                     <<"P3.5: native precision modeling baseline; supported operations in --help (not a complete DCC).\n"
                     <<"P3.6: calibrated head fit, semantic template, layered tissue/dielectric optics, anchored face groom, progressive render.\n"
                     <<"P4: rigid bodies, XPBD cloth/soft-body/garment collision, particles, PBF fluids, cloth-fluid coupling, Voronoi fracture, Clang driver PTX physics.\n"
                     <<"P5: structured native agent-scene edit/inspect; local Python SDK and stdio MCP (see python/README.md).\n"
                     <<"P3.8A: versioned capability registry and transactional workflow plan/execute/inspect contract.\n";
            return 0;
        }
        if(cmd.starts_with("model-") && model_command(cmd,argc,argv))return 0;
        if(cmd.starts_with("face-") && fidelity_command(cmd,argc,argv))return 0;
        if(cmd.starts_with("sim-") && sim_command(cmd,argc,argv))return 0;
        if(argc==2 && cmd=="gpu-doctor"){std::cout<<rt::cuda_diagnostic()<<"\n";return 0;}
        if(cmd=="agent-scene") {
            std::vector<std::string> args;for(int i=2;i<argc;++i) args.emplace_back(argv[i]);
            return meshyni::agent_scene_cli(args);
        }
        if(cmd=="capabilities") {
            std::vector<std::string> args;for(int i=2;i<argc;++i) args.emplace_back(argv[i]);
            return meshyni::workflow::capabilities_cli(args);
        }
        if(cmd=="workflow") {
            std::vector<std::string> args;for(int i=2;i<argc;++i) args.emplace_back(argv[i]);
            return meshyni::workflow::workflow_cli(args);
        }
        if(cmd=="shot-sequence") {
            std::vector<std::string> args;
            for(int i=2;i<argc;++i)args.emplace_back(argv[i]);
            return meshyni::shot_sequence::cli(args);
        }
        if(cmd=="sequence") {
            std::vector<std::string> args;
            for(int i=2;i<argc;++i)args.emplace_back(argv[i]);
            return meshyni::sequence::cli(args);
        }
        if(cmd=="raster"&&(argc==7||argc==8)){
            auto ext=extension(argv[3]);
            if(ext!=".png"&&ext!=".ppm"&&ext!=".pfm")throw std::runtime_error("raster output must be PNG, PPM or PFM");
            ensure_new_output(argv[3],argv[2],ext);
            rt::RasterSettings s;
            s.width=dimension(argv[4]);s.height=dimension(argv[5]);s.samples=dimension(argv[6]);
            if(argc==8){
                const std::string_view mode=argv[7];
                if(mode!="shadows"&&mode!="no-shadows")throw std::runtime_error("invalid raster shadow mode");
                s.shadows=mode=="shadows";
            }
            const auto start=std::chrono::steady_clock::now();
            auto result=rt::render_raster_cuda(load_input(argv[2]),fs::absolute(argv[2]).parent_path(),s);
            rt::write_trace_image(argv[3],result,s.width,s.height,0.0f);
            const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::cout<<nlohmann::json{{"backend",result.backend},{"width",s.width},{"height",s.height},{"coverage_samples",s.samples},{"compute_seconds",result.render_seconds},{"wall_seconds",wall},{"native_resolution",true}}.dump(2)<<"\n";
            return 0;
        }
        if(cmd=="trace-quality"&&argc==10){
            const auto ext=extension(argv[3]);if(ext!=".png"&&ext!=".ppm"&&ext!=".pfm")throw std::runtime_error("trace-quality output must be PNG, PPM or PFM");
            ensure_new_output(argv[3],argv[2],ext);
            rt::TraceSettings s;s.width=dimension(argv[4]);s.height=dimension(argv[5]);s.samples=dimension(argv[6]);s.max_bounces=dimension(argv[7]);
            const std::string backend=argv[8],filter=argv[9];
            if(filter!="off"&&filter!="cpu-detail"&&filter!="cpu-balanced"&&filter!="cuda-detail"&&filter!="cuda-balanced")throw std::runtime_error("invalid denoise preset");
            const auto start=std::chrono::steady_clock::now();
            auto result=rt::render_pathtrace(load_input(argv[2]),fs::absolute(argv[2]).parent_path(),s,backend);
            const auto denoise_start=std::chrono::steady_clock::now();
            bool gpu_filter=false;
            if(filter!="off"){
                auto preset=filter.ends_with("detail")?rt::DenoisePreset::detail:rt::DenoisePreset::balanced;
                if(filter.starts_with("cuda-")){
                    rt::CudaDenoiser session;auto frame=session.filter(result.linear_rgb,s.width,s.height,preset);
                    result.linear_rgb=std::move(frame.pixels);gpu_filter=frame.used_cuda;
                }else result.linear_rgb=rt::denoise_linear(result.linear_rgb,s.width,s.height,rt::denoise_preset_options(preset));
            }
            double denoise_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-denoise_start).count();
            rt::write_trace_image(argv[3],result,s.width,s.height,s.exposure);
            std::cout<<nlohmann::json{{"backend",result.backend},{"width",s.width},{"height",s.height},{"samples",s.samples},{"bounces",s.max_bounces},{"native_resolution",true},{"denoiser",filter},{"denoise_used_cuda",gpu_filter},{"denoise_seconds",denoise_seconds},{"compute_seconds",result.render_seconds},{"wall_seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}}.dump(2)<<"\n";
            return 0;
        }
        if((cmd=="trace-progressive" && (argc==10 || argc==11)) || (cmd=="trace-progressive-opt" && (argc==14 || argc==15))){
            const bool opt=(cmd=="trace-progressive-opt");
            const int filtered_arg=opt?14:10;
            const bool filtered=argc>filtered_arg;
            const auto input=fs::path(argv[2]),out=fs::path(argv[3]);
            auto validate_image_output=[&](const fs::path& path){
                auto ext=extension(path);
                if(ext!=".png" && ext!=".ppm" && ext!=".pfm")throw std::runtime_error("Progressive image output must be PNG, PPM or PFM");
                ensure_new_output(path,input,ext);
            };
            validate_image_output(out);
            if(filtered){validate_image_output(argv[filtered_arg]);if(fs::weakly_canonical(out)==fs::weakly_canonical(argv[filtered_arg]))throw std::runtime_error("Filtered output must be a different path");}
            rt::ProgressivePlan plan;
            plan.width=dimension(argv[4]);plan.height=dimension(argv[5]);plan.total_spp=model_uint(argv[6],4096);plan.pass_spp=model_uint(argv[7],128);
            plan.bounces=model_uint(argv[8],12);plan.backend=argv[9];plan.scene_revision=fs::weakly_canonical(input).string();
            if(opt){
                const std::string bvh=argv[10],batch=argv[11],trav=argv[12],sample=argv[13];
                if(bvh!="median" && bvh!="sah12" && bvh!="canonical-median" && bvh!="canonical-sah12")throw std::runtime_error("invalid BVH mode");
                if(batch!="interactive" && batch!="offline")throw std::runtime_error("invalid batch mode");
                if(trav!="legacy" && trav!="cached")throw std::runtime_error("invalid traversal mode");
                if(sample!="random" && sample!="stratified")throw std::runtime_error("invalid sampling mode");
                if(plan.backend=="cpu" && batch=="offline")throw std::runtime_error("offline CUDA batch mode requires cuda backend");
                plan.bvh_mode=bvh=="canonical-sah12"?rt::BvhBuildMode::canonical_sah12:bvh=="canonical-median"?rt::BvhBuildMode::canonical_median:bvh=="sah12"?rt::BvhBuildMode::sah12:rt::BvhBuildMode::median;
                plan.cuda_batch=batch=="offline"?rt::CudaBatchMode::offline:rt::CudaBatchMode::interactive;
                plan.cached_traversal=trav=="cached";plan.stratified_sampling=sample=="stratified";
            }
            const auto work=std::uint64_t(plan.width)*plan.height*plan.total_spp*plan.bounces;
            constexpr std::uint64_t work_cap=1'000'000'000ULL;
            if(work==0||work>work_cap)throw std::runtime_error("Progressive request exceeds CLI total work budget (1 billion sample-bounces)");
            plan.max_sample_bounces=work;
            auto scene=load_input(input);const auto root=fs::absolute(input).parent_path();
            rt::ProgressiveImage acc(plan);
            rt::PreparedTraceScene prepared(scene,root,plan.bvh_mode);
            rt::CudaTraceSession session;
            while(!acc.finished())rt::render_progressive_batch(acc,prepared,plan.backend=="cuda"?&session:nullptr,2);
            auto raw=acc.raw();rt::write_trace_image(out,raw,plan.width,plan.height,0.0f);
            if(filtered){raw.linear_rgb=rt::denoise_linear(raw.linear_rgb,plan.width,plan.height);rt::write_trace_image(argv[filtered_arg],raw,plan.width,plan.height,0.0f);}
            std::cout<<nlohmann::json{{"width",plan.width},{"height",plan.height},{"samples",acc.samples()},{"passes",acc.passes()},
              {"bounces",plan.bounces},{"backend",plan.backend},{"compute_seconds",acc.render_seconds()},{"separate_filtered_output",filtered}}.dump(2)<<"\n";return 0;
        }
        if(cmd=="trace-opt" && (argc==13 || argc==14)){
            const auto ext=extension(argv[3]);
            if(ext!=".ppm" && ext!=".png" && ext!=".pfm")throw std::runtime_error("Trace output must be .ppm, .png, or .pfm");
            ensure_new_output(argv[3],argv[2],ext);
            rt::TraceSettings settings;settings.width=dimension(argv[4]);settings.height=dimension(argv[5]);
            settings.samples=dimension(argv[6]);settings.max_bounces=dimension(argv[7]);
            const std::string backend=argv[8],bvh=argv[9],batch=argv[10],traversal=argv[11],samples=argv[12];
            if(bvh!="median" && bvh!="sah12" && bvh!="canonical-median" && bvh!="canonical-sah12")throw std::runtime_error("invalid BVH mode");
            if(batch!="interactive" && batch!="offline")throw std::runtime_error("invalid batch mode");
            if(traversal!="legacy" && traversal!="cached")throw std::runtime_error("invalid traversal mode");
            if(samples!="random" && samples!="stratified")throw std::runtime_error("invalid sampling mode");
            if(backend!="cpu" && backend!="cuda")throw std::runtime_error("invalid trace backend");
            if(backend=="cpu" && batch=="offline")throw std::runtime_error("offline CUDA batch mode requires cuda backend");
            settings.bvh_mode=bvh=="canonical-sah12"?rt::BvhBuildMode::canonical_sah12:bvh=="canonical-median"?rt::BvhBuildMode::canonical_median:bvh=="sah12"?rt::BvhBuildMode::sah12:rt::BvhBuildMode::median;
            settings.cuda_batch=batch=="offline"?rt::CudaBatchMode::offline:rt::CudaBatchMode::interactive;
            settings.cached_traversal=traversal=="cached";settings.stratified_sampling=samples=="stratified";
            const std::string kernel=argc==14?argv[13]:"general";
            if(kernel!="general" && kernel!="opaque-auto")throw std::runtime_error("invalid kernel mode");
            if(backend=="cpu" && kernel=="opaque-auto")throw std::runtime_error("opaque CUDA kernel requires cuda backend");
            settings.specialize_opaque=kernel=="opaque-auto";
            const auto start=std::chrono::steady_clock::now();
            const auto scene=load_input(argv[2]);
            rt::TraceCacheStats stats;
            rt::CudaTraceSession session;
            const auto result=backend=="cuda"?rt::render_pathtrace_cached(session,scene,fs::absolute(argv[2]).parent_path(),settings,&stats):
                rt::render_pathtrace(scene,fs::absolute(argv[2]).parent_path(),settings,backend);
            rt::write_trace_image(argv[3],result,settings.width,settings.height,settings.exposure);
            std::cout<<nlohmann::json{{"backend",result.backend},{"bvh",bvh},{"batch",batch},{"traversal",traversal},{"sampling",samples},{"cuda_kernel_requested",kernel},{"cuda_kernel_selected",backend=="cuda"?(stats.used_opaque_kernel?"opaque-isotropic":"general"):"not-applicable"},{"kernel_registers_per_thread",stats.kernel_registers_per_thread},{"kernel_local_bytes_per_thread",stats.kernel_local_bytes_per_thread},{"width",settings.width},{"height",settings.height},{"samples",settings.samples},{"bounces",settings.max_bounces},{"compute_seconds",result.render_seconds},{"wall_seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()},{"native_resolution",true}}.dump(2)<<"\n";
            return 0;
        }
        if(cmd=="trace" && (argc==4 || argc==9)){
            const auto ext=extension(argv[3]);
            if(ext!=".ppm" && ext!=".png" && ext!=".pfm") throw std::runtime_error("Trace output must be .ppm, .png, or .pfm");
            ensure_new_output(argv[3],argv[2],ext);
            rt::TraceSettings settings;
            std::string backend="cpu";
            if(argc==9){settings.width=dimension(argv[4]);settings.height=dimension(argv[5]);settings.samples=dimension(argv[6]);settings.max_bounces=dimension(argv[7]);backend=argv[8];}
            auto scene=load_input(argv[2]);
            auto root=fs::absolute(argv[2]).parent_path();
            auto result=rt::render_pathtrace(scene,root,settings,backend);
            rt::write_trace_image(argv[3],result,settings.width,settings.height,settings.exposure);
            std::cout<<"Path traced "<<argv[3]<<" using "<<result.backend<<" in "<<result.render_seconds<<" s (compute time); "<<settings.samples<<" spp, "<<settings.max_bounces<<" bounces\n";
            return 0;
        }
        if(cmd=="rig-inspect" && argc==3){inspect_rig(load_rig(argv[2]));return 0;}
        if(cmd=="pose" && argc==6) {
            ensure_new_output(argv[5],argv[2],".json");
            auto asset=load_rig(argv[2]);
            auto scene=bake_pose(asset,timed_pose(asset,argv[3],argv[4]));
            validate_scene(scene);auto report=deformation_json(asset,scene);
            save_scene(scene,argv[5]);std::cout<<report.dump(2)<< "\n";return 0;
        }
        if(cmd=="pose-ik" && argc==10) {
            ensure_new_output(argv[9],argv[2],".json");
            auto asset=load_rig(argv[2]);auto pose=timed_pose(asset,argv[3],argv[4]);
            auto result=solve_ik(asset,pose,parse_chain(argv[5]),{scalar(argv[6]),scalar(argv[7]),scalar(argv[8])});
            auto scene=bake_pose(asset,pose);validate_scene(scene);
            auto report=deformation_json(asset,scene);report["ik"]={{"reached",result.reached},{"iterations",result.iterations},{"error_m",result.error}};
            save_scene(scene,argv[9]);std::cout<<report.dump(2)<<"\n";return 0;
        }
        if(cmd=="pose-sequence" && (argc==5 || argc==8)) {
            fs::path dir=argv[4];
            auto state=fs::symlink_status(dir);
            if(fs::exists(state)||fs::is_symlink(state))throw std::runtime_error("Sequence requires a new output directory");
            unsigned fps=24,width=480,height=480;
            if(argc==8){fps=dimension(argv[5]);width=dimension(argv[6]);height=dimension(argv[7]);}
            if(fps>60 || width>1024 || height>1024)throw std::runtime_error("Sequence fps up to 60; dimensions up to 1024");
            auto asset=load_rig(argv[2]);auto clip=select_clip(asset,argv[3]);double duration=asset.clips[clip].duration;
            if(!std::isfinite(duration)||duration<0||duration>10)throw std::runtime_error("Sequence duration outside 0–10 second preview budget");
            const auto n=static_cast<unsigned>(std::ceil(duration*fps))+1;
            if(n>241 || static_cast<unsigned long long>(n)*width*height>70'000'000)
                throw std::runtime_error("Sequence preview exceeds frame or pixel budget");
            if(!fs::create_directory(dir))throw std::runtime_error("Cannot create fresh output directory");
            nlohmann::json manifest=nlohmann::json::array();
            for(unsigned i=0;i<n;++i){
                double t=std::min(duration,static_cast<double>(i)/fps);
                auto scene=bake_pose(asset,sample_clip(asset,clip,t,false));
                std::ostringstream name;name<<"frame_"<<std::setw(4)<<std::setfill('0')<<i<<".ppm";
                render_ppm(scene,dir/name.str(),{width,height});
                manifest.push_back({{"frame",i},{"time_seconds",t},{"filename",name.str()}});
            }
            nlohmann::json info={{"clip",asset.clips[clip].name},{"fps",fps},{"width",width},{"height",height},{"frames",manifest},{"backend","cpu raster preview"}};
            std::ofstream f(dir/"manifest.json");if(!f || !(f<<info.dump(2)))throw std::runtime_error("Cannot write sequence manifest");
            std::cout<<"Rendered "<<n<<" frames using CPU raster preview\n";return 0;
        }
        if(cmd=="pose-render" && (argc==6 || argc==11)) {
            auto ext=extension(argv[5]);if(ext!=".ppm"&&ext!=".png"&&ext!=".pfm")throw std::runtime_error("Pose render output must be .ppm, .png, or .pfm");
            ensure_new_output(argv[5],argv[2],ext);
            rt::TraceSettings settings;std::string backend="cpu";
            if(argc==11){settings.width=dimension(argv[6]);settings.height=dimension(argv[7]);settings.samples=dimension(argv[8]);settings.max_bounces=dimension(argv[9]);backend=argv[10];}
            auto asset=load_rig(argv[2]);auto scene=bake_pose(asset,timed_pose(asset,argv[3],argv[4]));
            auto result=rt::render_pathtrace(scene,fs::absolute(argv[2]).parent_path(),settings,backend);
            rt::write_trace_image(argv[5],result,settings.width,settings.height,settings.exposure);
            std::cout<<"Rendered pose using "<<result.backend<<" in "<<result.render_seconds<<" s\n";return 0;
        }
        if(cmd=="inspect" && argc==3){inspect(load_input(argv[2]));return 0;}
        if(cmd=="convert" && argc==4){
            ensure_new_output(argv[3],argv[2],".json");
            save_scene(load_input(argv[2]),argv[3]);
            std::cout<<"Saved "<<argv[3]<<"\n";return 0;
        }
        if(cmd=="render" && (argc==4 || argc==6)){
            ensure_new_output(argv[3],argv[2],".ppm");
            RenderSettings settings;
            if(argc==6){settings.width=dimension(argv[4]);settings.height=dimension(argv[5]);}
            render_ppm(load_input(argv[2]),argv[3],settings);
            std::cout<<"Rendered CPU preview "<<argv[3]<<"\n";return 0;
        }
        std::cerr<<"Unknown command or invalid arguments. Run meshyni --help.\n";return 2;
    } catch(std::exception const& e){
        std::cerr<<"Meshyni error: "<<e.what()<<"\n";return 1;
    }
}
