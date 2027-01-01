#include "meshyni/prepared_trace.hpp"
#include "meshyni/trace_cache.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace meshyni::rt {
namespace {
F3 convert(Vec3 v) {
    if(!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z) ||
       std::abs(v.x)>1e8 || std::abs(v.y)>1e8 || std::abs(v.z)>1e8)
        throw std::runtime_error("Path trace camera/light outside supported numeric range");
    return {static_cast<float>(v.x),static_cast<float>(v.y),static_cast<float>(v.z)};
}
Vec3 normalized(Vec3 v) {
    const auto len=std::hypot(v.x,v.y,v.z);
    if(!(len>0) || !std::isfinite(len)) throw std::runtime_error("Invalid camera/light basis");
    return v*(1./len);
}
void check_request(const TraceSettings& settings,const std::string& backend) {
    if(backend!="cpu" && backend!="cuda") throw std::runtime_error("Trace backend must be cpu or cuda");
    if(!settings.width||!settings.height||settings.width>2048||settings.height>2048 ||
       !settings.samples||settings.samples>128||!settings.max_bounces||settings.max_bounces>12 ||
       !settings.threads||settings.threads>4||!std::isfinite(settings.exposure) ||
       std::abs(settings.exposure)>10)
       throw std::runtime_error("Invalid trace dimensions, samples, bounces, threads or exposure");
    const auto pixels=static_cast<unsigned long long>(settings.width)*settings.height;
    if(pixels>2'097'152ULL || pixels*settings.samples*settings.max_bounces>128'000'000ULL)
       throw std::runtime_error("Trace request exceeds bounded work budget");
    if(!valid_build_mode(settings.bvh_mode))
        throw std::runtime_error("Unknown BVH build mode");
    if(settings.cuda_batch!=CudaBatchMode::interactive && settings.cuda_batch!=CudaBatchMode::offline)
        throw std::runtime_error("Unknown CUDA batch mode");
}
PackedScene prepare(const Scene& scene,const std::filesystem::path& root,BvhBuildMode mode) {
    if(!valid_build_mode(mode)) throw std::runtime_error("Unknown BVH build mode");
    // pack_scene validates all source counts, transforms and contents before packing.
    auto packed=pack_scene(scene,mode);
    populate_textures(packed,scene,root);
    return packed;
}
} // namespace
struct PreparedTraceScene::Data {
    PackedScene packed;
    Camera camera;
    Light light;
    std::vector<NamedLight> extras;
    BvhBuildMode bvh;
    bool opaque_isotropic;
    Data(const Scene& scene,const std::filesystem::path& root,BvhBuildMode mode)
        : packed(prepare(scene,root,mode)),camera(scene.camera),light(scene.light),extras(scene.additional_lights),bvh(mode),
          // All packed materials, including unused ones: conservative fallback.
          // Base/normal textures remain fully supported in the specialized integrator.
          opaque_isotropic(!packed.materials.empty() &&
              std::all_of(packed.materials.begin(),packed.materials.end(),[](const Surface& m) {
                  return m.optical_model==0 && m.anisotropy==0.f;
              })) {}
};
PreparedTraceScene::PreparedTraceScene(const Scene& scene,const std::filesystem::path& root,BvhBuildMode mode)
    : data_(std::make_shared<const Data>(scene,root,mode)) {}
const Camera& PreparedTraceScene::camera() const noexcept { return data_->camera; }
const Light& PreparedTraceScene::light() const noexcept { return data_->light; }
bool PreparedTraceScene::opaque_isotropic_eligible() const noexcept { return data_->opaque_isotropic; }
BvhBuildMode PreparedTraceScene::bvh_mode() const noexcept { return data_->bvh; }

TraceResult render_prepared(const PreparedTraceScene& snapshot,const Camera& camera,const Light& light,
                            const TraceSettings& settings,const std::string& backend,
                            CudaTraceSession* session,TraceCacheStats* stats) {
    check_request(settings,backend);
    if(snapshot.bvh_mode()!=settings.bvh_mode) throw std::runtime_error("Prepared scene BVH mode mismatch");
    if(session && backend!="cuda") throw std::runtime_error("CUDA session cannot render a CPU request");
    if(stats && !session) throw std::runtime_error("Cache stats require a CUDA session");
    Scene view; // Retain shared scene validation for overrides, without geometry work.
    view.camera=camera; view.light=light;
    validate_scene(view);
    const auto& packed=snapshot.data_->packed;
    const auto forward=normalized(camera.target-camera.position);
    const auto right=normalized(cross(forward,camera.up));
    const auto up=normalized(cross(right,forward));
    const auto sun=normalized(light.direction)*-1.;
    constexpr double pi=3.14159265358979323846;
    if(light.color.x>1e4 || light.color.y>1e4 || light.color.z>1e4) throw std::runtime_error("Light color outside HDR limit");
    const double energy=light.intensity;
    if(!std::isfinite(energy)||energy>10000)throw std::runtime_error("Light intensity outside renderer limit");
    Params p{convert(camera.position),convert(forward),convert(right),convert(up),
        static_cast<float>(std::tan(camera.fov_y_degrees*pi/360.)),
        static_cast<float>(settings.width)/settings.height,convert(sun),convert(light.color),
        static_cast<float>(energy),static_cast<int>(settings.width),static_cast<int>(settings.height),
        static_cast<int>(settings.samples),static_cast<int>(settings.max_bounces),settings.seed,
        static_cast<float>(2.*std::pow(std::sin(light.angular_radius_degrees*pi/360.),2)),
        int(settings.stratified_sampling),int(settings.cached_traversal)};
    static_assert(max_additional_lights==max_extra_emitters);
    for(const auto& named:snapshot.data_->extras) {
        const auto& e=named.light;
        if(e.intensity>1e4 || std::max({e.color.x,e.color.y,e.color.z})>1e4)
            throw std::runtime_error("Additional light outside renderer HDR limit");
        p.extras[p.extra_count++]={convert(normalized(e.direction)*-1.),convert(e.color),float(e.intensity),
            float(2.*std::pow(std::sin(e.angular_radius_degrees*pi/360.),2))};
    }
    TraceResult result;
    if(backend=="cuda") {
        // Only this friend can pass the snapshot certificate. Untrusted, mutable
        // PackedScene API calls always use the general kernel.
        const bool opaque=settings.specialize_opaque && snapshot.opaque_isotropic_eligible();
        if(session) result=session->run(packed,p,stats,true,settings.cuda_batch,opaque);
        else { CudaTraceSession single; result=single.run(packed,p,nullptr,false,settings.cuda_batch,opaque); }
    } else result=trace_cpu(packed,p,settings.threads);
    if(result.linear_rgb.size()!=std::size_t(settings.width)*settings.height || !std::isfinite(result.render_seconds) || result.render_seconds<0)
        throw std::runtime_error("Invalid trace backend result");
    return result;
}
TraceResult render_prepared(const PreparedTraceScene& scene,const TraceSettings& settings,const std::string& backend,
                            CudaTraceSession* session,TraceCacheStats* stats) {
    return render_prepared(scene,scene.camera(),scene.light(),settings,backend,session,stats);
}
TraceResult render_pathtrace(const Scene& scene,const std::filesystem::path& asset_root,
                             const TraceSettings& settings,const std::string& backend) {
    check_request(settings,backend); // Reject invalid input before expensive packing/texture IO.
    return render_prepared(PreparedTraceScene(scene,asset_root,settings.bvh_mode),settings,backend);
}
TraceResult render_pathtrace_cached(CudaTraceSession& session,const Scene& scene,
                                   const std::filesystem::path& asset_root,const TraceSettings& settings,
                                   TraceCacheStats* stats) {
    check_request(settings,"cuda");
    return render_prepared(PreparedTraceScene(scene,asset_root,settings.bvh_mode),settings,"cuda",&session,stats);
}
}
