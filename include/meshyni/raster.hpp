#pragma once
#include "meshyni/rt_types.hpp"
namespace meshyni::rt::raster_detail {
// Screen coordinates: signed 28.4-style fixed point, y down. u,v are
// ORIGINAL triangle barycentric coordinates divided by camera-space depth.
struct Vertex { int x,y; float iz,uoz,voz; };
struct Tri { Vertex v[3]; int source; };
static_assert(sizeof(Vertex)==20 && sizeof(Tri)==64);
constexpr int tile=16;
}
#ifndef MESHYNI_FREESTANDING_CUDA
#include "meshyni/pathtrace.hpp"
#include <memory>
namespace meshyni::rt {
enum class RasterMode : unsigned { Shaded, BaseColor, WorldNormal };
struct RasterSettings {
    unsigned width{1920}, height{1080}, samples{1}; // supported sample counts: 1, 4 (2x2)
    bool shadows{true}; // directional hard shadows; no secondary illumination
    RasterMode mode{RasterMode::Shaded};
};
// Optional per-frame diagnostics. total_seconds excludes file output/encoding.
struct RasterCacheStats {
    std::size_t uploaded_scene_bytes{}, device_allocations{}, unchanged_scene_arrays{}, resident_device_bytes{};
    bool texture_atlas_reused{};
    bool pinned_texture_snapshot{}; // occupies prior padding; never inferred from paths/mtime
    double validation_seconds{}, packing_seconds{}, texture_seconds{}, projection_seconds{}, init_seconds{},
           upload_seconds{}, kernel_seconds{}, readback_seconds{}, total_seconds{};
};
// Retain one session across SERIAL frames. Scene/texture changes are detected by
// value, never by object address or mtime. Geometry/BVH and bins are rebuilt.
// reset()/destruction releases all caches. No shared global CUDA context.
class RasterCudaSession {
public:
    RasterCudaSession() noexcept;
    ~RasterCudaSession();
    RasterCudaSession(RasterCudaSession&&) noexcept;
    RasterCudaSession& operator=(RasterCudaSession&&) noexcept;
    RasterCudaSession(const RasterCudaSession&)=delete;
    RasterCudaSession& operator=(const RasterCudaSession&)=delete;
    TraceResult render(const Scene&,const std::filesystem::path& asset_root,const RasterSettings& = {},RasterCacheStats* = nullptr);
    // Capture the ordered base/normal map bindings and their decoded pixels once.
    // Safe for a single serial shot: later disk edits do NOT affect that shot.
    // Changing a binding requires an explicit repin; changing pose, camera,
    // light or non-texture material parameters does not. Any capture/render
    // failure, reset(), or use of mutable render() releases the pinned shot.
    // Capture includes file I/O/decoding and must be counted in cold benchmarks.
    void pin_textures(const Scene&,const std::filesystem::path& asset_root);
    TraceResult render_pinned(const Scene&,const RasterSettings& = {},RasterCacheStats* = nullptr);
    void reset() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    TraceResult run(const Scene&,const std::filesystem::path&,const RasterSettings&,RasterCacheStats*,bool retain,bool pinned=false);
    friend TraceResult render_raster_cuda(const Scene&,const std::filesystem::path&,const RasterSettings&,RasterCacheStats*);
};
// Native resolution; never silently falls back to CPU. render_seconds counts
// device execution/synchronization, excluding pipeline setup and transfer.
TraceResult render_raster_cuda(const Scene&,const std::filesystem::path& asset_root,const RasterSettings& = {});
TraceResult render_raster_cuda(const Scene&,const std::filesystem::path& asset_root,const RasterSettings&,RasterCacheStats*);
}
#endif
