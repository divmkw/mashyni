#pragma once
#include "meshyni/pathtrace.hpp"
#include <cstddef>
#include <memory>
namespace meshyni::rt {

class PreparedTraceScene;

// Per successful call. Scene counters exclude the small View/Params descriptors.
struct TraceCacheStats {
    std::size_t uploaded_scene_bytes{}, device_allocations{}, unchanged_scene_arrays{};
    std::size_t resident_device_bytes{}; // explicit buffers, excludes driver/context overhead
    double init_seconds{},upload_seconds{},kernel_seconds{},readback_seconds{},total_seconds{};
    // Selected capacity, not the size of a short final dispatch. Each launch is fenced.
    std::size_t batch_pixels{}, kernel_launches{};
    // Host wall time (launch plus synchronization), not a CUDA event or watchdog guarantee.
    double max_launch_wall_seconds{};
    bool used_opaque_kernel{};
    // CUDA JIT attributes, not observed spills, occupancy, or memory traffic.
    int kernel_registers_per_thread{}, kernel_local_bytes_per_thread{};
};

// Opt in by retaining one session across sequential frames. No pointer-identity
// contract: in-place changes and a completely different PackedScene are supported.
// Holds exact byte mirrors of five packed arrays (up to 512 MiB total). No globals.
// Only one thread may operate on the instance at a time. CUDA's prior current
// context is restored between calls. reset()/destruction releases all resources.
class CudaTraceSession {
public:
    CudaTraceSession() noexcept;
    ~CudaTraceSession();
    CudaTraceSession(CudaTraceSession&&) noexcept;
    CudaTraceSession& operator=(CudaTraceSession&&) noexcept;
    CudaTraceSession(const CudaTraceSession&)=delete;
    CudaTraceSession& operator=(const CudaTraceSession&)=delete;
    TraceResult trace(const PackedScene&,const Params&,TraceCacheStats* =nullptr,
                      CudaBatchMode = CudaBatchMode::interactive);
    void reset() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    TraceResult run(const PackedScene&,const Params&,TraceCacheStats*,bool retain,CudaBatchMode,bool certified_opaque=false);
    friend TraceResult render_prepared(const PreparedTraceScene&,const Camera&,const Light&,
                                       const TraceSettings&,const std::string&,CudaTraceSession*,TraceCacheStats*);
    friend TraceResult trace_cuda(const PackedScene&,const Params&,CudaBatchMode);
};
// Scene-level adapter retains device arrays and validates camera/settings exactly as one-shot tracing.
TraceResult render_pathtrace_cached(CudaTraceSession&, const Scene&, const std::filesystem::path& asset_root,
                                    const TraceSettings&, TraceCacheStats* = nullptr);
}
