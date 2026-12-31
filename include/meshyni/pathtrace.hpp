#pragma once
#include "meshyni/rt_scene.hpp"
#include <filesystem>
#include <string>
namespace meshyni::rt {
enum class CudaBatchMode { interactive, offline };
struct TraceSettings {
 unsigned width{480},height{480},samples{8},max_bounces{4},seed{42},threads{2};
 float exposure{0};
 BvhBuildMode bvh_mode{BvhBuildMode::median};
 CudaBatchMode cuda_batch{CudaBatchMode::interactive};
 bool stratified_sampling{false};
 bool cached_traversal{false};
 // Opt-in; mixed materials always use the general CUDA kernel. CPU unchanged.
 bool specialize_opaque{false};
};
struct TraceResult {
 std::vector<F3> linear_rgb;
 std::string backend;
 double render_seconds{};
};
TraceResult trace_cpu(const PackedScene&,const Params&,unsigned threads);
TraceResult trace_cuda(const PackedScene&,const Params&,CudaBatchMode mode=CudaBatchMode::interactive);
std::string cuda_diagnostic();
void write_trace_image(const std::filesystem::path&,const TraceResult&,unsigned width,unsigned height,float exposure);
TraceResult render_pathtrace(const Scene&,const std::filesystem::path& asset_root,const TraceSettings&,const std::string& backend);
}
