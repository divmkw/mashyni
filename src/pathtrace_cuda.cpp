#include "meshyni/rt_light_validation.hpp"
#include "meshyni/trace_cache.hpp"
#include <array>
#include <cstring>
#include "meshyni/rt_brdf.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef MESHYNI_HAS_PTX
#define MESHYNI_HAS_PTX 0
#endif
#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace meshyni::rt {
namespace {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error("CUDA path tracer: "+s); }
#if defined(__linux__)
using Result=int;
using Device=int;
using Context=void*;
using Module=void*;
using Function=void*;
using DevicePtr=std::uint64_t;

// Stable CUDA Driver API ABI. No CUDA headers/toolkit needed.
struct Driver {
    void* handle;
    Result (*init)(unsigned);
    Result (*device_count)(int*);
    Result (*device_get)(Device*,int);
    Result (*device_name)(char*,int,Device);
    Result (*compute_capability)(int*,int*,Device);
    Result (*version)(int*);
    Result (*error_name)(Result,const char**);
    Result (*error_string)(Result,const char**);
    Result (*ctx_create)(Context*,unsigned,Device);
    Result (*ctx_destroy)(Context);
    Result (*ctx_push)(Context); Result (*ctx_pop)(Context*);
    Result (*ctx_synchronize)();
    Result (*mem_info)(std::size_t*,std::size_t*);
    Result (*mem_alloc)(DevicePtr*,std::size_t);
    Result (*mem_free)(DevicePtr);
    Result (*copy_htod)(DevicePtr,const void*,std::size_t);
    Result (*copy_dtoh)(void*,DevicePtr,std::size_t);
    Result (*module_load)(Module*,const void*);
    Result (*module_unload)(Module);
    Result (*module_get_function)(Function*,Module,const char*);
    Result (*function_attribute)(int*,int,Function);
    Result (*launch)(Function,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
    template<class F> F symbol(const char* name) {
        auto p=dlsym(handle,name);
        if(!p)fail(std::string("driver entry point missing: ")+name);
        return reinterpret_cast<F>(p);
    }
    Driver(): handle(dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL)) {
        if(!handle) fail("NVIDIA driver library libcuda.so.1 unavailable");
        try {
#define LOAD(member,name) member=symbol<decltype(member)>(name)
            LOAD(init,"cuInit");LOAD(device_count,"cuDeviceGetCount");LOAD(device_get,"cuDeviceGet");
            LOAD(device_name,"cuDeviceGetName");LOAD(compute_capability,"cuDeviceComputeCapability");
            LOAD(version,"cuDriverGetVersion");LOAD(error_name,"cuGetErrorName");LOAD(error_string,"cuGetErrorString");
            LOAD(ctx_create,"cuCtxCreate_v2");LOAD(ctx_destroy,"cuCtxDestroy_v2");LOAD(ctx_synchronize,"cuCtxSynchronize");
            LOAD(ctx_push,"cuCtxPushCurrent_v2");LOAD(ctx_pop,"cuCtxPopCurrent_v2");
            LOAD(mem_info,"cuMemGetInfo_v2");LOAD(mem_alloc,"cuMemAlloc_v2");LOAD(mem_free,"cuMemFree_v2");
            LOAD(copy_htod,"cuMemcpyHtoD_v2");LOAD(copy_dtoh,"cuMemcpyDtoH_v2");
            LOAD(module_load,"cuModuleLoadData");LOAD(module_unload,"cuModuleUnload");
            LOAD(module_get_function,"cuModuleGetFunction");LOAD(function_attribute,"cuFuncGetAttribute");LOAD(launch,"cuLaunchKernel");
#undef LOAD
        } catch(...) {dlclose(handle); throw;}
        // Don't unload the driver until all dependent RAII members are destroyed.
    }
    ~Driver(){dlclose(handle);}
    Driver(const Driver&)=delete; Driver& operator=(const Driver&)=delete;
    void verify(Result rc,const char* op) const {
        if(rc==0)return;
        const char* name=nullptr;const char* desc=nullptr;
        error_name(rc,&name);error_string(rc,&desc);
        fail(std::string(op)+" failed ("+(name?name:std::to_string(rc))+(desc?std::string(": ")+desc:"")+")");
    }
    Device first_device() const {
        verify(init(0),"cuInit");int count=0;verify(device_count(&count),"cuDeviceGetCount");
        if(count<=0)fail("no CUDA devices accessible");
        Device d{};verify(device_get(&d,0),"cuDeviceGet");return d;
    }
};
#if MESHYNI_HAS_PTX
constexpr char kernel_ptx[] =
#include "meshyni_cuda_ptx.inc"
;
constexpr char opaque_kernel_ptx[] =
#include "meshyni_cuda_opaque_ptx.inc"
;
struct Session {
    Driver& d; Context ctx{};
    Session(Driver& d_,Device dev):d(d_){
        d.verify(d.ctx_create(&ctx,0,dev),"cuCtxCreate");
        Context popped{};
        try {d.verify(d.ctx_pop(&popped),"cuCtxPopCurrent after create");}
        catch(...){d.ctx_destroy(ctx);throw;}
    }
    ~Session(){if(ctx)d.ctx_destroy(ctx);} // also releases this context's module and device buffers
    Session(const Session&)=delete;Session& operator=(const Session&)=delete;
};
struct Current {
    Driver& d;
    explicit Current(Session& s):d(s.d){d.verify(d.ctx_push(s.ctx),"cuCtxPushCurrent");}
    ~Current(){Context popped{};d.ctx_pop(&popped);}
    Current(const Current&)=delete;
};
constexpr std::size_t device_budget=512u<<20, desktop_headroom=512u<<20;
void check_headroom(Driver& d,std::size_t need) {
    std::size_t available{},total{};d.verify(d.mem_info(&available,&total),"cuMemGetInfo");
    if(available<desktop_headroom||need>available-desktop_headroom)
        fail("insufficient free VRAM with desktop headroom");
}
static_assert(sizeof(void*)==8 && sizeof(DevicePtr)==8 && sizeof(int)==4 && sizeof(float)==4);
static_assert(std::is_trivially_copyable_v<Triangle> && sizeof(Triangle)==100);
static_assert(std::is_trivially_copyable_v<BvhNode> && sizeof(BvhNode)==40);
static_assert(std::is_trivially_copyable_v<Surface> && sizeof(Surface)==56);
static_assert(std::is_trivially_copyable_v<Texture> && sizeof(Texture)==12);
static_assert(std::is_trivially_copyable_v<F3> && sizeof(F3)==12);
static_assert(std::is_trivially_copyable_v<View> && sizeof(View)==72);
static_assert(std::is_trivially_copyable_v<Params> && sizeof(Params)==184);
#endif
#endif
} // namespace

std::string cuda_diagnostic() {
#if defined(__linux__)
    try {
        Driver d;const auto dev=d.first_device();char name[256]{};int ma=0,mi=0,version=0;
        d.verify(d.device_name(name,sizeof(name),dev),"cuDeviceGetName");
        d.verify(d.compute_capability(&ma,&mi,dev),"cuDeviceComputeCapability");
        d.verify(d.version(&version),"cuDriverGetVersion");
        std::string result="CUDA device: "+std::string(name)+" (compute "+std::to_string(ma)+"."+std::to_string(mi)+", API "+std::to_string(version)+")";
#if MESHYNI_HAS_PTX
        result+="; embedded path-trace kernel "+std::string(MESHYNI_PTX_ARCH)+" available (driver JIT on render)";
#else
        result+="; no path-trace PTX compiled";
#endif
        return result;
    } catch(const std::exception& e) {return e.what();}
#else
    return "CUDA path tracer: this build requires a 64-bit Linux NVIDIA driver";
#endif
}

using Clock=std::chrono::steady_clock;
namespace { [[maybe_unused]] double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();} }

struct CudaTraceSession::Impl {
#if defined(__linux__) && MESHYNI_HAS_PTX
    Driver d;
    Session context{d,d.first_device()};
    struct Entry { Function fn{}; int regs{-1}, local_bytes{-1}; };
    std::array<Entry,2> entries{};
    struct Slot {DevicePtr ptr{}; std::size_t bytes{}; std::unique_ptr<std::byte[]> mirror;};
    std::array<Slot,9> slots{}; // tri, BVH, surface, texture, texels, optional IDs, View, Params, output
    explicit Impl(std::size_t bytes,bool opaque) {
        Current active(context);
        check_headroom(d,bytes);
        function(opaque);
    }
    Entry& function(bool opaque) {
        Entry& entry=entries[opaque?1:0];
        if(!entry.fn) {
            Module m{}; Function f{};
            d.verify(d.module_load(&m,opaque?opaque_kernel_ptx:kernel_ptx),"cuModuleLoadData (PTX JIT)");
            try {
                d.verify(d.module_get_function(&f,m,opaque?"meshyni_trace_opaque_isotropic_kernel":"meshyni_trace_kernel"),
                         "cuModuleGetFunction");
            } catch(...) { d.module_unload(m); throw; }
            entry.fn=f; // the owning CUDA context releases the loaded module
        }
        return entry;
    }
#endif
};
CudaTraceSession::CudaTraceSession() noexcept=default;
CudaTraceSession::~CudaTraceSession()=default;
CudaTraceSession::CudaTraceSession(CudaTraceSession&&) noexcept=default;
CudaTraceSession& CudaTraceSession::operator=(CudaTraceSession&&) noexcept=default;
void CudaTraceSession::reset() noexcept {impl_.reset();}
TraceResult CudaTraceSession::trace(const PackedScene& scene,const Params& p,TraceCacheStats* stats,CudaBatchMode mode){
    return run(scene,p,stats,true,mode);
}
TraceResult trace_cuda(const PackedScene& scene,const Params& p,CudaBatchMode mode){
    CudaTraceSession temporary;
    return temporary.run(scene,p,nullptr,false,mode); // keep legacy one-shot memory consumption
}

TraceResult CudaTraceSession::run(const PackedScene& scene,const Params& p,TraceCacheStats* metrics,bool retain,CudaBatchMode mode,bool certified_opaque) {
    TraceCacheStats stats{};const auto started=Clock::now();
    if(metrics)*metrics={};
    if(mode!=CudaBatchMode::interactive && mode!=CudaBatchMode::offline)
        fail("invalid CUDA batch mode");
    if(p.sampling_mode<0 || p.sampling_mode>1 || p.traversal_mode<0 || p.traversal_mode>1)
        fail("invalid sampling or traversal mode");
    // Bound the direct API too, not just the top-level render_pathtrace wrapper.
    if(p.width<=0||p.width>2048||p.height<=0||p.height>2048||
       p.samples<=0||p.samples>128||p.max_bounces<=0||p.max_bounces>12)
        fail("invalid trace dimensions, samples or bounce count");
    auto unit=[](F3 v){return finite_vector(v)&&std::abs(dot(v,v)-1.f)<.005f;};
    if(!valid_extra_emitters(p)||!finite_vector(p.origin)||max_component(abs_components(p.origin))>1e8f||
       !unit(p.forward)||!unit(p.right)||!unit(p.up)||!unit(p.toward_light)||
       std::abs(dot(p.forward,p.right))>.005f||std::abs(dot(p.forward,p.up))>.005f||
       std::abs(dot(p.right,p.up))>.005f || !(p.tan_half_y>=1e-8f&&p.tan_half_y<=1e8f)||
       !(p.aspect>0.f&&p.aspect<=4096.f)||!finite_vector(p.light_color)||
       p.light_color.x<0.f||p.light_color.y<0.f||p.light_color.z<0.f||
       max_component(p.light_color)>1e4f||!(p.light_intensity>=0.f&&p.light_intensity<=1e4f)||!(p.light_cone_one_minus_cos>=0.f&&p.light_cone_one_minus_cos<=1.f))
        fail("invalid camera or lighting");
    if(scene.triangles.size()>1'000'000u || scene.nodes.size()>2'000'000u ||
       scene.materials.size()>1'000'000u || scene.textures.size()>1'000'000u ||
       scene.pixels.size()>32u*1024u*1024u || scene.triangles.empty()!=scene.nodes.empty())
        fail("invalid packed scene size");
    validate_source_ids(scene);
    const auto n=std::size_t(p.width)*std::size_t(p.height);
    if(n>2097152ull || n*std::size_t(p.samples)*std::size_t(p.max_bounces)>128000000ull)
        fail("render exceeds work budget");
#if defined(__linux__) && MESHYNI_HAS_PTX
    constexpr auto budget=device_budget;
    std::size_t bytes=sizeof(View)+sizeof(Params)+n*sizeof(F3);
    auto capacity=[&](const auto& list) {
        const auto size=list.size();
        constexpr auto stride=sizeof(typename std::decay_t<decltype(list)>::value_type);
        if(size>static_cast<std::size_t>(std::numeric_limits<int>::max()) || size>(budget-bytes)/stride)
            fail("packed scene exceeds GPU memory or index budget");
        bytes+=size*stride;
    };
    capacity(scene.triangles);capacity(scene.nodes);capacity(scene.materials);
    capacity(scene.textures);capacity(scene.pixels);capacity(scene.source_ids);
    if(!impl_){auto t=Clock::now();impl_=std::make_unique<Impl>(bytes,certified_opaque);stats.init_seconds=elapsed(t);}
    auto& cache=*impl_;auto& d=cache.d;auto& slots=cache.slots;
    Current active(cache.context);
    const bool new_variant=!cache.entries[certified_opaque?1:0].fn;
    const auto init_variant=new_variant ? Clock::now() : Clock::time_point{};
    auto& entry=cache.function(certified_opaque);
    if(new_variant) stats.init_seconds+=elapsed(init_variant); // exactly zero on a warm hit
    stats.used_opaque_kernel=certified_opaque;
    if(metrics && entry.regs<0) {
        // CU_FUNC_ATTRIBUTE_NUM_REGS=4, LOCAL_SIZE_BYTES=3 (CUDA Driver ABI).
        int regs{},local{};
        d.verify(d.function_attribute(&regs,4,entry.fn),"cuFuncGetAttribute(NUM_REGS)");
        d.verify(d.function_attribute(&local,3,entry.fn),"cuFuncGetAttribute(LOCAL_SIZE_BYTES)");
        entry.regs=regs; entry.local_bytes=local;
    }
    if(metrics) { stats.kernel_registers_per_thread=entry.regs; stats.kernel_local_bytes_per_thread=entry.local_bytes; }
    const auto prepare=Clock::now();
    std::array<std::size_t,9> sizes{scene.triangles.size()*sizeof(Triangle),scene.nodes.size()*sizeof(BvhNode),
        scene.materials.size()*sizeof(Surface),scene.textures.size()*sizeof(Texture),scene.pixels.size()*sizeof(F3),
        scene.source_ids.size()*sizeof(unsigned),sizeof(View),sizeof(Params),n*sizeof(F3)};
    std::array<const void*,6> host{scene.triangles.data(),scene.nodes.data(),scene.materials.data(),scene.textures.data(),scene.pixels.data(),scene.source_ids.data()};
    std::size_t needed=0;
    // Exact-size buffers never retain a large stale allocation (including output).
    // Free all incompatible slots before allocating replacements to avoid double peaks.
    for(std::size_t i=0;i<sizes.size();++i)if(slots[i].bytes!=sizes[i]){
        if(slots[i].ptr)d.verify(d.mem_free(slots[i].ptr),"cuMemFree for resize");
        slots[i]={};needed+=sizes[i];
    }
    check_headroom(d,needed); // actual free memory after JIT and any frees
    for(std::size_t i=0;i<sizes.size();++i){
        auto& s=slots[i];const auto size=sizes[i];
        if(!size)continue;
        if(!s.ptr){DevicePtr allocated{};d.verify(d.mem_alloc(&allocated,size),"cuMemAlloc");s.ptr=allocated;s.bytes=size;++stats.device_allocations;}
        if(i>=host.size())continue;
        if(retain && s.mirror && !std::memcmp(s.mirror.get(),host[i],size)){
            ++stats.unchanged_scene_arrays;continue;
        }
        // Only publish a mirror once the upload succeeds. A failed call cannot
        // cause a later frame to accept a partially changed device array.
        auto mirror=std::move(s.mirror);
        const auto* src=static_cast<const std::byte*>(host[i]);
        if(!mirror){
            if(retain)mirror=std::make_unique_for_overwrite<std::byte[]>(size);
            d.verify(d.copy_htod(s.ptr,src,size),"cuMemcpyHtoD scene");
            if(retain)std::memcpy(mirror.get(),src,size);
            stats.uploaded_scene_bytes+=size;
        }else{
            // Exact byte comparisons (never a hash); merge adjacent changed 64 KiB
            // blocks so a local vertex/texel edit need not transfer the entire mesh.
            constexpr std::size_t block_bytes=64u<<10;
            auto changed=[&](std::size_t pos){return std::memcmp(mirror.get()+pos,src+pos,std::min(block_bytes,size-pos))!=0;};
            for(std::size_t pos=0;pos<size;){
                if(!changed(pos)){pos+=std::min(block_bytes,size-pos);continue;}
                auto begin=pos;
                do{pos+=std::min(block_bytes,size-pos);}while(pos<size&&changed(pos));
                d.verify(d.copy_htod(s.ptr+begin,src+begin,pos-begin),"cuMemcpyHtoD changed scene range");
                std::memcpy(mirror.get()+begin,src+begin,pos-begin);
                stats.uploaded_scene_bytes+=pos-begin;
            }
        }
        s.mirror=std::move(mirror);
    }
    const auto address=[&]<class T>(unsigned slot){return reinterpret_cast<const T*>(static_cast<std::uintptr_t>(slots[slot].ptr));};
    const View v{address.operator()<Triangle>(0),address.operator()<BvhNode>(1),address.operator()<Surface>(2),
        address.operator()<Texture>(3),address.operator()<F3>(4),static_cast<int>(scene.triangles.size()),static_cast<int>(scene.nodes.size()),
        static_cast<int>(scene.materials.size()),static_cast<int>(scene.textures.size()),static_cast<int>(scene.pixels.size()),
        scene.view().ordered_clear_shadows,address.operator()<unsigned>(5)};
    DevicePtr viewptr=slots[6].ptr,paramptr=slots[7].ptr,outptr=slots[8].ptr;
    d.verify(d.copy_htod(viewptr,&v,sizeof(v)),"cuMemcpyHtoD view");
    d.verify(d.copy_htod(paramptr,&p,sizeof(p)),"cuMemcpyHtoD params");
    stats.upload_seconds=elapsed(prepare);stats.resident_device_bytes=bytes;
    TraceResult result;result.backend="cuda";result.linear_rgb.resize(n);
    // Preserve the legacy interactive work budget; offline is explicitly opt-in,
    // trading longer unbroken kernels for better throughput. This changes only
    // intervals of global pixel IDs, never sample counts, seeds, or bounce limits.
    constexpr unsigned block=128;
    constexpr int max_pixels=32768;
    const int interactive=std::clamp(1048576/(p.samples*p.max_bounces),128,max_pixels);
    const int batch=mode==CudaBatchMode::offline ? std::min(max_pixels,4*interactive) : interactive;
    stats.batch_pixels=static_cast<std::size_t>(batch);
    auto begin=std::chrono::steady_clock::now();
    for(int start=0;start<static_cast<int>(n);start+=batch){
        int count=std::min(batch,static_cast<int>(n)-start);
        void* args[]={&viewptr,&paramptr,&outptr,&start,&count};
        const auto launch_begin=metrics ? Clock::now() : Clock::time_point{};
        d.verify(d.launch(entry.fn,(count+block-1)/block,1,1,block,1,1,0,nullptr,args,nullptr),"cuLaunchKernel");
        d.verify(d.ctx_synchronize(),"cuCtxSynchronize");
        ++stats.kernel_launches;
        if(metrics)stats.max_launch_wall_seconds=std::max(stats.max_launch_wall_seconds,elapsed(launch_begin));
    }
    const auto end=std::chrono::steady_clock::now();
    result.render_seconds=std::chrono::duration<double>(end-begin).count();
    stats.kernel_seconds=result.render_seconds;const auto readback=Clock::now();
    d.verify(d.copy_dtoh(result.linear_rgb.data(),outptr,n*sizeof(F3)),"cuMemcpyDtoH");
    stats.readback_seconds=elapsed(readback);
    // Never return NaN/Inf/negative radiance as successful output.
    for(const auto c:result.linear_rgb)if(!(std::isfinite(c.x)&&std::isfinite(c.y)&&std::isfinite(c.z)&&c.x>=0&&c.y>=0&&c.z>=0))
        fail("nonfinite or negative radiance from device");
    stats.total_seconds=elapsed(started);if(metrics)*metrics=stats;
    return result;
#else
    (void)certified_opaque;(void)scene;(void)retain;(void)started;(void)stats;
    fail(cuda_diagnostic()+"; no CUDA renderer execution attempted");
#endif
}
} // namespace meshyni::rt
