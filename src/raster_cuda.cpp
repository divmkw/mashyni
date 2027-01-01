#include "meshyni/raster.hpp"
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

#ifndef MESHYNI_HAS_RASTER_PTX
#define MESHYNI_HAS_RASTER_PTX 0
#endif
#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace meshyni::rt {
namespace {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error("CUDA rasterizer: "+s); }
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
    Result (*ctx_push)(Context);
    Result (*ctx_pop)(Context*);
    Result (*ctx_synchronize)();
    Result (*mem_info)(std::size_t*,std::size_t*);
    Result (*mem_alloc)(DevicePtr*,std::size_t);
    Result (*mem_free)(DevicePtr);
    Result (*copy_htod)(DevicePtr,const void*,std::size_t);
    Result (*copy_dtoh)(void*,DevicePtr,std::size_t);
    Result (*module_load)(Module*,const void*);
    Result (*module_unload)(Module);
    Result (*module_get_function)(Function*,Module,const char*);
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
            LOAD(ctx_create,"cuCtxCreate_v2");LOAD(ctx_destroy,"cuCtxDestroy_v2");LOAD(ctx_push,"cuCtxPushCurrent_v2");LOAD(ctx_pop,"cuCtxPopCurrent_v2");LOAD(ctx_synchronize,"cuCtxSynchronize");
            LOAD(mem_info,"cuMemGetInfo_v2");LOAD(mem_alloc,"cuMemAlloc_v2");LOAD(mem_free,"cuMemFree_v2");
            LOAD(copy_htod,"cuMemcpyHtoD_v2");LOAD(copy_dtoh,"cuMemcpyDtoH_v2");
            LOAD(module_load,"cuModuleLoadData");LOAD(module_unload,"cuModuleUnload");
            LOAD(module_get_function,"cuModuleGetFunction");LOAD(launch,"cuLaunchKernel");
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
#if MESHYNI_HAS_RASTER_PTX
constexpr char kernel_ptx[] =
#include "meshyni_raster_ptx.inc"
;
struct Session {
    Driver& d; Context ctx{};
    Session(Driver& driver,Device dev):d(driver){
        d.verify(d.ctx_create(&ctx,0,dev),"cuCtxCreate");
        Context popped{};
        try {d.verify(d.ctx_pop(&popped),"cuCtxPopCurrent after creation");}
        catch(...){d.ctx_destroy(ctx);throw;}
    }
    ~Session(){if(ctx)d.ctx_destroy(ctx);} // context owns the module and device allocations
    Session(const Session&)=delete;
};
struct Current {
    Driver& d;
    explicit Current(Session& s):d(s.d){d.verify(d.ctx_push(s.ctx),"cuCtxPushCurrent");}
    ~Current(){Context popped{};d.ctx_pop(&popped);}
    Current(const Current&)=delete;
};
struct GPU {
    Driver d; Session ctx{d,d.first_device()};Module module{};Function kernel{};
    struct Slot {DevicePtr ptr{};std::size_t bytes{};std::unique_ptr<std::byte[]> mirror;};
    std::array<Slot,11> slots{}; // 8 scene arrays + View, Params, output
    GPU(){Current active(ctx);d.verify(d.module_load(&module,kernel_ptx),"cuModuleLoadData");
          d.verify(d.module_get_function(&kernel,module,"meshyni_raster_kernel"),"cuModuleGetFunction");}
};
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
#if defined(__linux__) && MESHYNI_HAS_RASTER_PTX
namespace rd=raster_detail;
struct Clip {double x,y,z,u,v;};
struct Bounds2 {int l,r,t,b;};
struct Bins {std::vector<rd::Tri> tris;std::vector<int> offsets,ids;};
double distance(Clip a,int plane) {
    switch(plane){case 0:return a.z-.001;case 1:return a.z+a.x;case 2:return a.z-a.x;
                  case 3:return a.z+a.y;default:return a.z-a.y;}
}
Clip interp(Clip a,Clip b,double t){return {a.x+(b.x-a.x)*t,a.y+(b.y-a.y)*t,a.z+(b.z-a.z)*t,a.u+(b.u-a.u)*t,a.v+(b.v-a.v)*t};}
Bins project(const PackedScene& scene,const Params& p) {
    const int nx=(p.width+rd::tile-1)/rd::tile,ny=(p.height+rd::tile-1)/rd::tile;
    Bins out; out.offsets.assign(nx*ny+1,0);std::vector<Bounds2> boxes;
    std::size_t refs=0;
    auto project_v=[&](const Clip& q){
        auto sx=std::clamp((q.x/q.z+1.)*p.width*8.,0.,p.width*16.);
        auto sy=std::clamp((1.-q.y/q.z)*p.height*8.,0.,p.height*16.);
        return rd::Vertex{int(std::lround(sx)),int(std::lround(sy)),float(1./q.z),float(q.u/q.z),float(q.v/q.z)};
    };
    for(std::size_t j=0;j<scene.triangles.size();j++){
        const auto& tr=scene.triangles[j];Clip polygon[12]{},temp[12]{};int count=3;
        for(int i=0;i<3;i++){
            auto pos=tr.p[i];
            auto dir=[&](F3 basis){return (double(pos.x)-p.origin.x)*basis.x+
                (double(pos.y)-p.origin.y)*basis.y+(double(pos.z)-p.origin.z)*basis.z;};
            polygon[i]={dir(p.right)/(p.tan_half_y*p.aspect),dir(p.up)/p.tan_half_y,dir(p.forward),double(i==1),double(i==2)};
        }
        // Clip against near and each frustum side before perspective division.
        for(int plane=0;plane<5&&count>0;plane++){
            int used=0;Clip a=polygon[count-1];double da=distance(a,plane);
            for(int i=0;i<count;i++){Clip b=polygon[i];double db=distance(b,plane);
                if((da>=0)!=(db>=0)){temp[used++]=interp(a,b,da/(da-db));}
                if(db>=0)temp[used++]=b;
                a=b;da=db;
            }
            std::copy_n(temp,used,polygon);count=used;
        }
        for(int k=1;k+1<count;k++){
            rd::Tri t{{project_v(polygon[0]),project_v(polygon[k]),project_v(polygon[k+1])},int(j)};
            const auto &a=t.v[0],&b=t.v[1],&c=t.v[2];
            long long area=1LL*(b.x-a.x)*(c.y-a.y)-1LL*(b.y-a.y)*(c.x-a.x);if(!area)continue;
            // A negative packed source tags the nearest smooth dielectric (kept separate from opaque depth).
            if(scene.materials[tr.material].optical_model==2)t.source=~t.source;
            if(area<0)std::swap(t.v[1],t.v[2]);
            const int q=16*rd::tile;
            Bounds2 box{std::min({a.x,b.x,c.x})/q,std::min(nx-1,std::max({a.x,b.x,c.x})/q),
                        std::min({a.y,b.y,c.y})/q,std::min(ny-1,std::max({a.y,b.y,c.y})/q)};
            if(box.l>box.r||box.t>box.b)continue;
            refs+=std::size_t(box.r-box.l+1)*(box.b-box.t+1);
            if(out.tris.size()>=1000000 || refs>4000000u || refs*256ULL*p.samples>2000000000ULL)
                fail("triangle/tile coverage exceeds bounded raster work budget");
            boxes.push_back(box);out.tris.push_back(t);
            for(int y=box.t;y<=box.b;y++)for(int x=box.l;x<=box.r;x++)++out.offsets[1+y*nx+x];
        }
    }
    for(std::size_t i=1;i<out.offsets.size();i++)out.offsets[i]+=out.offsets[i-1];
    auto cursor=out.offsets;out.ids.resize(refs);
    for(std::size_t i=0;i<boxes.size();i++){auto b=boxes[i];for(int y=b.t;y<=b.b;y++)
        for(int x=b.l;x<=b.r;x++)out.ids[cursor[y*nx+x]++]=int(i);}
    return out;
}
#endif
} // namespace
struct RasterTextureSnapshot;
bool prepare_raster_atlas(PackedScene&,std::vector<Surface>&,const Scene&,const std::filesystem::path&,
                          std::shared_ptr<const RasterTextureSnapshot>&);
struct RasterCudaSession::Impl {
#if defined(__linux__) && MESHYNI_HAS_RASTER_PTX
    std::shared_ptr<const RasterTextureSnapshot> previous;
    std::unique_ptr<GPU> gpu;
#endif
    struct Binding { std::string color,normal; int color_slot{},normal_slot{}; };
    std::vector<Binding> bindings;
    PackedScene atlas;
    bool pinned{};
};
RasterCudaSession::RasterCudaSession() noexcept=default;
RasterCudaSession::~RasterCudaSession()=default;
RasterCudaSession::RasterCudaSession(RasterCudaSession&&) noexcept=default;
RasterCudaSession& RasterCudaSession::operator=(RasterCudaSession&&) noexcept=default;
void RasterCudaSession::reset() noexcept {impl_.reset();}
TraceResult RasterCudaSession::render(const Scene& scene,const std::filesystem::path& root,const RasterSettings& s,RasterCacheStats* metrics) {
    if(impl_ && impl_->pinned)reset(); // mutable renders may not inherit pinned content
    try {return run(scene,root,s,metrics,true);}
    catch(...){reset();throw;} // never accept a partial upload/atlas as the new baseline
}
void RasterCudaSession::pin_textures(const Scene& scene,const std::filesystem::path& root) {
    // Drop prior device allocations and atlas before allocating a replacement;
    // an unsuccessful capture cannot accidentally reuse stale source data.
    reset();
    constexpr std::size_t material_cap=65536, name_bytes_cap=16u<<20;
    if(scene.materials.size()>material_cap)fail("pinned material count exceeds limit");
    std::size_t remaining=name_bytes_cap;
    for(const auto& m:scene.materials)for(const auto* name:{&m.base_color_texture,&m.normal_texture}){
        if(name->size()>remaining)fail("pinned binding names exceed byte budget");
        remaining-=name->size();
    }
    auto captured=std::make_unique<Impl>();
    auto& atlas=captured->atlas;atlas.materials.resize(scene.materials.size());
    populate_textures(atlas,scene,root); // standard root containment, data/color rules and pixel cap
    captured->bindings.reserve(scene.materials.size());
    for(std::size_t i=0;i<scene.materials.size();++i){
        const auto& m=scene.materials[i];const auto& slots=atlas.materials[i];
        captured->bindings.push_back({m.base_color_texture,m.normal_texture,slots.texture,slots.normal_texture});
    }
    std::vector<Surface>().swap(atlas.materials); // only texture descriptors+pixels outlive capture
    captured->pinned=true;
    impl_=std::move(captured);
}
TraceResult RasterCudaSession::render_pinned(const Scene& scene,const RasterSettings& s,RasterCacheStats* metrics) {
    if(metrics)*metrics={};
    const auto checked_at=std::chrono::steady_clock::now();
    try {
        if(!impl_||!impl_->pinned)fail("no pinned texture snapshot; call pin_textures first");
        const auto& bindings=impl_->bindings;
        if(scene.materials.size()!=bindings.size())fail("pinned texture bindings changed; recapture the shot");
        for(std::size_t i=0;i<bindings.size();++i){
            const auto& m=scene.materials[i];const auto& b=bindings[i];
            if(m.base_color_texture!=b.color || m.normal_texture!=b.normal)
                fail("pinned texture bindings changed; recapture the shot");
        }
        const auto checked=std::chrono::duration<double>(std::chrono::steady_clock::now()-checked_at).count();
        auto frame=run(scene,{},s,metrics,true,true);
        if(metrics){metrics->validation_seconds+=checked;metrics->total_seconds+=checked;}
        return frame;
    }catch(...){reset();throw;}
}
TraceResult render_raster_cuda(const Scene& scene,const std::filesystem::path& root,const RasterSettings& s) {
    return render_raster_cuda(scene,root,s,nullptr);
}
TraceResult render_raster_cuda(const Scene& scene,const std::filesystem::path& root,const RasterSettings& s,RasterCacheStats* metrics) {
    RasterCudaSession session;return session.run(scene,root,s,metrics,false);
}
TraceResult RasterCudaSession::run(const Scene& scene,const std::filesystem::path& root,const RasterSettings& s,
                                   RasterCacheStats* metrics,bool retain,bool pinned) {
    if(metrics)*metrics={};
    if(unsigned(s.mode)>unsigned(RasterMode::WorldNormal))fail("unknown raster display mode");
    if(!s.width||!s.height||s.width>2048||s.height>2048||std::size_t(s.width)*s.height>2097152u||
       (s.samples!=1&&s.samples!=4))fail("raster expects 1 or 4 samples and up to 2,097,152 native pixels (max axis 2048)");
#if defined(__linux__) && MESHYNI_HAS_RASTER_PTX
    using Clock=std::chrono::steady_clock;
    auto elapsed=[](auto t){return std::chrono::duration<double>(Clock::now()-t).count();};
    const auto start_time=Clock::now();RasterCacheStats st{};
    validate_scene(scene);
    auto cv=[](Vec3 v){if(!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z)||
            std::max({std::abs(v.x),std::abs(v.y),std::abs(v.z)})>1e8)fail("invalid camera/light numeric range");
        return F3{float(v.x),float(v.y),float(v.z)};};
    auto unit=[](Vec3 v){auto d=std::hypot(v.x,v.y,v.z);if(!(d>0)||!std::isfinite(d))fail("invalid basis");return v*(1./d);};
    auto forward=unit(scene.camera.target-scene.camera.position),right=unit(cross(forward,scene.camera.up)),up=unit(cross(right,forward));
    const auto light=scene.light;
    if(light.intensity>1e4||std::max({light.color.x,light.color.y,light.color.z})>1e4)fail("light outside HDR limit");
    Params p{cv(scene.camera.position),cv(forward),cv(right),cv(up),float(std::tan(scene.camera.fov_y_degrees*3.141592653589793/360.)),
        float(s.width)/s.height,cv(unit(light.direction)*-1.),cv(light.color),float(light.intensity),int(s.width),int(s.height),int(s.samples),1,0};
    static_assert(max_additional_lights==max_extra_emitters);
    if(!scene.additional_lights.empty() && light.angular_radius_degrees!=0.)
        fail("multi-light raster supports hard directional emitters only; use path tracing for angular lights");
    for(const auto& named:scene.additional_lights) {
        const auto& e=named.light;
        if(e.angular_radius_degrees!=0.)fail("multi-light raster supports hard directional emitters only; use path tracing for angular lights");
        if(e.intensity>1e4||std::max({e.color.x,e.color.y,e.color.z})>1e4)fail("additional light outside HDR limit");
        p.extras[p.extra_count++]={cv(unit(e.direction)*-1.),cv(e.color),float(e.intensity),0.f};
    }
    st.validation_seconds=elapsed(start_time);auto tick=Clock::now();
    auto pack=pack_scene(scene);st.packing_seconds=elapsed(tick);
    if(!impl_)impl_=std::make_unique<Impl>();
    tick=Clock::now();
    auto& atlas=retain?impl_->atlas:pack;
    if(pinned){
        // Immutable lifetime; the very first render allocates fresh CUDA slots
        // regardless of this CPU-atlas hit. No decoded/encoded staging copy.
        st.pinned_texture_snapshot=true;st.texture_atlas_reused=true;
        for(std::size_t i=0;i<pack.materials.size();++i){
            pack.materials[i].texture=impl_->bindings[i].color_slot;
            pack.materials[i].normal_texture=impl_->bindings[i].normal_slot;
        }
    }else if(retain)st.texture_atlas_reused=prepare_raster_atlas(atlas,pack.materials,scene,root,impl_->previous);
    else populate_textures(pack,scene,root);
    st.texture_seconds=elapsed(tick);tick=Clock::now();
    auto bins=project(pack,p);st.projection_seconds=elapsed(tick);
    const int n=int(s.width*s.height);
    auto bytes=[](const auto& list){return list.size()*sizeof(typename std::decay_t<decltype(list)>::value_type);};
    std::array<std::size_t,11> sizes{bytes(pack.triangles),bytes(pack.nodes),bytes(pack.materials),bytes(atlas.textures),
        bytes(atlas.pixels),bytes(bins.tris),bytes(bins.offsets),bytes(bins.ids),sizeof(View),sizeof(Params),std::size_t(n)*sizeof(F3)};
    constexpr std::size_t budget=512ull<<20;
    for(auto size:sizes){if(size>budget-st.resident_device_bytes)fail("GPU allocation budget exceeded");st.resident_device_bytes+=size;}
    tick=Clock::now();
    if(!impl_->gpu){impl_->gpu=std::make_unique<GPU>();st.init_seconds=elapsed(tick);}
    auto& gpu=*impl_->gpu;Current active(gpu.ctx);auto& d=gpu.d;auto& slots=gpu.slots;
    std::array<const void*,8> inputs{pack.triangles.data(),pack.nodes.data(),pack.materials.data(),atlas.textures.data(),
        atlas.pixels.data(),bins.tris.data(),bins.offsets.data(),bins.ids.data()};
    tick=Clock::now();
    // Free incompatible buffers before replacing; explicit budget is total, not per array.
    std::size_t needed=0;
    for(std::size_t i=0;i<sizes.size();++i)if(slots[i].bytes!=sizes[i]){
        if(slots[i].ptr)d.verify(d.mem_free(slots[i].ptr),"cuMemFree (resize)");
        slots[i]={};needed+=sizes[i];
    }
    std::size_t available{},total{};d.verify(d.mem_info(&available,&total),"cuMemGetInfo");
    if(available<budget || needed>available-budget)fail("insufficient free VRAM with desktop headroom");
    for(std::size_t i=0;i<sizes.size();++i){
        auto& slot=slots[i];const auto size=sizes[i];if(!size)continue;
        const bool fresh=!slot.ptr;
        if(fresh){d.verify(d.mem_alloc(&slot.ptr,size),"cuMemAlloc");slot.bytes=size;++st.device_allocations;}
        if(i>=inputs.size())continue;
        const bool atlas_slot=(i==3||i==4);
        // The CPU decoder compares complete source bytes and data-vs-color interpretation;
        // that proves both descriptor and pixel identity without a second copy of the atlas.
        if(!fresh && ((atlas_slot && st.texture_atlas_reused) ||
            (slot.mirror && std::memcmp(slot.mirror.get(),inputs[i],size)==0))){
            ++st.unchanged_scene_arrays;continue;
        }
        d.verify(d.copy_htod(slot.ptr,inputs[i],size),"cuMemcpyHtoD scene");
        st.uploaded_scene_bytes+=size;
        if(retain&&!atlas_slot){
            if(!slot.mirror)slot.mirror=std::make_unique_for_overwrite<std::byte[]>(size);
            std::memcpy(slot.mirror.get(),inputs[i],size);
        }
    }
    auto view=pack.view();
    view.triangles=reinterpret_cast<const Triangle*>(slots[0].ptr);view.nodes=reinterpret_cast<const BvhNode*>(slots[1].ptr);
    view.materials=reinterpret_cast<const Surface*>(slots[2].ptr);view.textures=reinterpret_cast<const Texture*>(slots[3].ptr);
    view.pixels=reinterpret_cast<const F3*>(slots[4].ptr);view.texture_count=int(atlas.textures.size());view.pixel_count=int(atlas.pixels.size());
    d.verify(d.copy_htod(slots[8].ptr,&view,sizeof(view)),"cuMemcpyHtoD view");
    d.verify(d.copy_htod(slots[9].ptr,&p,sizeof(p)),"cuMemcpyHtoD camera/light");
    st.upload_seconds=elapsed(tick);auto begin=Clock::now();
    int shadows=s.shadows,mode=int(s.mode);constexpr int batch=32768,block=128;
    for(int start=0;start<n;start+=batch){
        int count=std::min(batch,n-start);
        void* args[]={&slots[8].ptr,&slots[9].ptr,&slots[5].ptr,&slots[6].ptr,&slots[7].ptr,&slots[10].ptr,&shadows,&mode,&start,&count};
        d.verify(d.launch(gpu.kernel,(count+block-1)/block,1,1,block,1,1,0,nullptr,args,nullptr),"cuLaunchKernel");
        d.verify(d.ctx_synchronize(),"cuCtxSynchronize");
    }
    TraceResult r;r.backend="cuda-raster";r.render_seconds=st.kernel_seconds=elapsed(begin);tick=Clock::now();
    r.linear_rgb.resize(n);d.verify(d.copy_dtoh(r.linear_rgb.data(),slots[10].ptr,sizes[10]),"cuMemcpyDtoH");
    for(auto c:r.linear_rgb)if(!finite_vector(c)||std::min({c.x,c.y,c.z})<0)fail("invalid raster radiance");
    st.readback_seconds=elapsed(tick);st.total_seconds=elapsed(start_time);if(metrics)*metrics=st;return r;
#else
    (void)scene;(void)root;(void)retain;(void)pinned;fail("no native raster PTX/driver support in this build; no CPU fallback");
#endif
}
} // namespace meshyni::rt
