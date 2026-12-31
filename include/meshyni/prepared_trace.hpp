#pragma once
#include "meshyni/pathtrace.hpp"
#include <memory>

namespace meshyni::rt {
class ProgressiveImage;
class CudaTraceSession;
struct TraceCacheStats;

// Owns a read-only snapshot of packed world geometry, materials, acceleration
// and decoded texture bytes. Does not retain pointers to the Scene or its files.
// Copying a handle shares the immutable snapshot; re-prepare explicitly after
// edits (including transforms/poses and files). There is no global host cache.
class PreparedTraceScene {
public:
    PreparedTraceScene(const Scene&, const std::filesystem::path& asset_root,
                       BvhBuildMode = BvhBuildMode::median);
    PreparedTraceScene(const PreparedTraceScene&) noexcept = default;
    PreparedTraceScene& operator=(const PreparedTraceScene&) noexcept = default;
    const Camera& camera() const noexcept;
    const Light& light() const noexcept;
    BvhBuildMode bvh_mode() const noexcept;
    // Conservative certificate from this immutable snapshot, not a caller hint.
    bool opaque_isotropic_eligible() const noexcept;
private:
    friend void render_progressive_batch(ProgressiveImage&, const PreparedTraceScene&, CudaTraceSession*, unsigned);
    struct Data;
    std::shared_ptr<const Data> data_;
    friend TraceResult render_prepared(const PreparedTraceScene&, const Camera&, const Light&,
                                       const TraceSettings&, const std::string&, CudaTraceSession*, TraceCacheStats*);
};

// Backend, work limits and camera/light are validated on every call. The
// optional sequential CUDA session owns device resources independently. If
// stats are requested a CUDA session must also be supplied. To use a different
// BVH build policy, construct a corresponding snapshot; a mismatch is an error.
// Changing any radiance-affecting parameter requires a fresh progressive image.
TraceResult render_prepared(const PreparedTraceScene&, const Camera&, const Light&, const TraceSettings&,
                            const std::string& backend, CudaTraceSession* = nullptr, TraceCacheStats* = nullptr);
TraceResult render_prepared(const PreparedTraceScene&, const TraceSettings&, const std::string& backend,
                            CudaTraceSession* = nullptr, TraceCacheStats* = nullptr);
} // namespace meshyni::rt
