#include "meshyni/physics_cuda.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef MESHYNI_HAS_PHYSICS_PTX
#define MESHYNI_HAS_PHYSICS_PTX 0
#endif
#ifndef MESHYNI_PTX_ARCH
#define MESHYNI_PTX_ARCH "sm_75"
#endif

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace meshyni::physics::cuda {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("CUDA physics: " + msg);
}

constexpr std::size_t kGpuAllocBudgetBytes = 512u << 20;
constexpr std::size_t kDesktopHeadroomBytes = 512u << 20;
constexpr std::size_t kMaxParticles = 4'000'000u;
constexpr std::size_t kMaxConstraints = 8'000'000u;
constexpr std::size_t kMaxPlanes = 1024u;
constexpr std::size_t kMaxSpheres = 4096u;
constexpr int kMaxSubsteps = 256;
constexpr int kMaxSolverIterations = 256;
constexpr int kMaxSteps = 10000;
constexpr std::int64_t kMaxTotalSubsteps = 16384;

void validate_inputs(const ParticleBatch& batch, const StepParams& params, int steps,
                     std::vector<PlaneCollider>& normalized_planes) {
    if (steps < 1 || steps > kMaxSteps) fail("invalid step count");
    if (!finite_f3(params.gravity) || f3_max_comp(f3_abs(params.gravity)) > 1e6f) {
        fail("invalid gravity vector");
    }
    if (!finite_f32(params.dt) || params.dt <= 0.0f || params.dt > 10.0f) {
        fail("invalid timestep dt");
    }
    if (!finite_f32(params.damping) || params.damping < 0.0f || params.damping > 1e4f) {
        fail("invalid damping");
    }
    if (params.substeps < 1 || params.substeps > kMaxSubsteps) {
        fail("invalid substeps");
    }
    if (static_cast<std::int64_t>(steps) * params.substeps > kMaxTotalSubsteps) {
        fail("step*substeps work budget exceeded");
    }
    if (params.dt / static_cast<float>(params.substeps) < 1e-6f) {
        fail("substep duration below 1e-6s numerical floor");
    }
    if (params.solver_iterations < 1 || params.solver_iterations > kMaxSolverIterations) {
        fail("invalid solver_iterations");
    }
    if (!finite_f32(params.constraint_relaxation) ||
        params.constraint_relaxation <= 0.0f ||
        params.constraint_relaxation > 1.0f) {
        fail("invalid constraint_relaxation");
    }

    if (batch.particles.size() > kMaxParticles ||
        batch.constraints.size() > kMaxConstraints ||
        batch.planes.size() > kMaxPlanes ||
        batch.spheres.size() > kMaxSpheres) {
        fail("buffer count exceeds safety limit");
    }
    if (batch.particles.empty() && !batch.constraints.empty()) {
        fail("constraints supplied with zero particles");
    }

    const int n = static_cast<int>(batch.particles.size());
    for (const Particle& p : batch.particles) {
        if (!finite_f3(p.position) || f3_max_comp(f3_abs(p.position)) > 1e6f ||
            !finite_f3(p.velocity) || f3_max_comp(f3_abs(p.velocity)) > 1e6f ||
            !finite_f32(p.inv_mass) || p.inv_mass < 0.0f || p.inv_mass > 1e6f ||
            !finite_f32(p.radius) || p.radius < 0.0f || p.radius > 1e4f) {
            fail("invalid particle attribute");
        }
    }
    for (const DistanceConstraint& c : batch.constraints) {
        if (c.a < 0 || c.a >= n || c.b < 0 || c.b >= n || c.a == c.b ||
            !finite_f32(c.rest_length) || c.rest_length < 0.0f || c.rest_length > 1e6f ||
            !finite_f32(c.compliance) || c.compliance < 0.0f || c.compliance > 1e6f) {
            fail("invalid distance constraint");
        }
    }

    normalized_planes.clear();
    normalized_planes.reserve(batch.planes.size());
    for (PlaneCollider pl : batch.planes) {
        if (!finite_f3(pl.normal)) fail("nonfinite plane normal");
        const float n2 = dot(pl.normal, pl.normal);
        if (!(n2 > 1e-8f) || std::fabs(n2 - 1.0f) > 0.02f) {
            fail("plane normal must be unit length");
        }
        pl.normal = normalize_f3(pl.normal);
        if (!finite_f32(pl.offset) || std::fabs(pl.offset) > 1e6f ||
            !finite_f32(pl.restitution) || pl.restitution < 0.0f || pl.restitution > 1.0f ||
            !finite_f32(pl.friction) || pl.friction < 0.0f || pl.friction > 10.0f) {
            fail("invalid plane collider");
        }
        normalized_planes.push_back(pl);
    }
    for (const SphereCollider& sp : batch.spheres) {
        if (!finite_f3(sp.center) || f3_max_comp(f3_abs(sp.center)) > 1e6f ||
            !finite_f32(sp.radius) || sp.radius <= 0.0f || sp.radius > 1e6f ||
            !finite_f32(sp.restitution) || sp.restitution < 0.0f || sp.restitution > 1.0f ||
            !finite_f32(sp.friction) || sp.friction < 0.0f || sp.friction > 10.0f) {
            fail("invalid sphere collider");
        }
    }
}

void build_constraint_adjacency(std::size_t particle_count,
                                const std::vector<DistanceConstraint>& constraints,
                                std::vector<int>& offsets,
                                std::vector<ConstraintRef>& adj) {
    offsets.clear();
    adj.clear();
    if (constraints.empty()) return;

    std::vector<int> counts(particle_count, 0);
    for (const DistanceConstraint& c : constraints) {
        ++counts[static_cast<std::size_t>(c.a)];
        ++counts[static_cast<std::size_t>(c.b)];
    }

    offsets.resize(particle_count + 1, 0);
    for (std::size_t i = 0; i < particle_count; ++i) {
        offsets[i + 1] = offsets[i] + counts[i];
    }

    std::vector<int> cursor = offsets;
    adj.resize(constraints.size() * 2u);
    for (std::size_t e = 0; e < constraints.size(); ++e) {
        const DistanceConstraint& c = constraints[e];
        const int idx = static_cast<int>(e);
        adj[static_cast<std::size_t>(cursor[static_cast<std::size_t>(c.a)]++)] = {idx, 1.0f};
        adj[static_cast<std::size_t>(cursor[static_cast<std::size_t>(c.b)]++)] = {idx, -1.0f};
    }
}

void verify_finite_particles(const std::vector<Particle>& particles) {
    for (const Particle& p : particles) {
        if (!finite_f3(p.position) || !finite_f3(p.velocity)) {
            fail("nonfinite particle state produced");
        }
    }
}

#if defined(__linux__)
using Result = int;
using Device = int;
using Context = void*;
using Module = void*;
using Function = void*;
using DevicePtr = std::uint64_t;

// Stable CUDA Driver API ABI. No CUDA headers/toolkit needed.
struct Driver {
    void* handle;
    Result (*init)(unsigned);
    Result (*device_count)(int*);
    Result (*device_get)(Device*, int);
    Result (*device_name)(char*, int, Device);
    Result (*compute_capability)(int*, int*, Device);
    Result (*version)(int*);
    Result (*error_name)(Result, const char**);
    Result (*error_string)(Result, const char**);
    Result (*ctx_create)(Context*, unsigned, Device);
    Result (*ctx_destroy)(Context);
    Result (*ctx_synchronize)();
    Result (*mem_info)(std::size_t*, std::size_t*);
    Result (*mem_alloc)(DevicePtr*, std::size_t);
    Result (*mem_free)(DevicePtr);
    Result (*copy_htod)(DevicePtr, const void*, std::size_t);
    Result (*copy_dtoh)(void*, DevicePtr, std::size_t);
    Result (*module_load)(Module*, const void*);
    Result (*module_unload)(Module);
    Result (*module_get_function)(Function*, Module, const char*);
    Result (*launch)(Function, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);

    template <class F>
    F symbol(const char* name) {
        auto p = dlsym(handle, name);
        if (!p) fail(std::string("driver entry point missing: ") + name);
        return reinterpret_cast<F>(p);
    }

    Driver() : handle(dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) fail("NVIDIA driver library libcuda.so.1 unavailable");
        try {
#define LOAD(member, name) member = symbol<decltype(member)>(name)
            LOAD(init, "cuInit");
            LOAD(device_count, "cuDeviceGetCount");
            LOAD(device_get, "cuDeviceGet");
            LOAD(device_name, "cuDeviceGetName");
            LOAD(compute_capability, "cuDeviceComputeCapability");
            LOAD(version, "cuDriverGetVersion");
            LOAD(error_name, "cuGetErrorName");
            LOAD(error_string, "cuGetErrorString");
            LOAD(ctx_create, "cuCtxCreate_v2");
            LOAD(ctx_destroy, "cuCtxDestroy_v2");
            LOAD(ctx_synchronize, "cuCtxSynchronize");
            LOAD(mem_info, "cuMemGetInfo_v2");
            LOAD(mem_alloc, "cuMemAlloc_v2");
            LOAD(mem_free, "cuMemFree_v2");
            LOAD(copy_htod, "cuMemcpyHtoD_v2");
            LOAD(copy_dtoh, "cuMemcpyDtoH_v2");
            LOAD(module_load, "cuModuleLoadData");
            LOAD(module_unload, "cuModuleUnload");
            LOAD(module_get_function, "cuModuleGetFunction");
            LOAD(launch, "cuLaunchKernel");
#undef LOAD
        } catch (...) {
            dlclose(handle);
            throw;
        }
    }

    ~Driver() { dlclose(handle); }
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    void verify(Result rc, const char* op) const {
        if (rc == 0) return;
        const char* name = nullptr;
        const char* desc = nullptr;
        error_name(rc, &name);
        error_string(rc, &desc);
        fail(std::string(op) + " failed (" + (name ? name : std::to_string(rc)) +
             (desc ? std::string(": ") + desc : "") + ")");
    }

    Device first_device() const {
        verify(init(0), "cuInit");
        int count = 0;
        verify(device_count(&count), "cuDeviceGetCount");
        if (count <= 0) fail("no CUDA devices accessible");
        Device d{};
        verify(device_get(&d, 0), "cuDeviceGet");
        return d;
    }
};

#if MESHYNI_HAS_PHYSICS_PTX
constexpr char physics_kernel_ptx[] =
#include "meshyni_physics_ptx.inc"
;

struct Session {
    Driver& d;
    Context ctx{};
    Session(Driver& d_, Device dev) : d(d_) { d.verify(d.ctx_create(&ctx, 0, dev), "cuCtxCreate"); }
    ~Session() {
        if (ctx) d.ctx_destroy(ctx);
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
};

struct Program {
    Driver& d;
    Module module{};
    Function fn_predict{};
    Function fn_clear_lambdas{};
    Function fn_solve_constraints{};
    Function fn_apply_constraints{};
    Function fn_collide_finalize{};

    explicit Program(Driver& d_) : d(d_) {
        d.verify(d.module_load(&module, physics_kernel_ptx), "cuModuleLoadData (PTX JIT)");
        try {
            d.verify(d.module_get_function(&fn_predict, module, "meshyni_physics_predict_kernel"),
                     "cuModuleGetFunction (predict)");
            d.verify(d.module_get_function(&fn_clear_lambdas, module, "meshyni_physics_clear_lambdas_kernel"),
                     "cuModuleGetFunction (clear_lambdas)");
            d.verify(d.module_get_function(&fn_solve_constraints, module, "meshyni_physics_solve_constraints_kernel"),
                     "cuModuleGetFunction (solve_constraints)");
            d.verify(d.module_get_function(&fn_apply_constraints, module, "meshyni_physics_apply_constraints_kernel"),
                     "cuModuleGetFunction (apply_constraints)");
            d.verify(d.module_get_function(&fn_collide_finalize, module, "meshyni_physics_collide_finalize_kernel"),
                     "cuModuleGetFunction (collide_finalize)");
        } catch (...) {
            d.module_unload(module);
            throw;
        }
    }

    ~Program() {
        if (module) d.module_unload(module);
    }
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
};

struct Buffer {
    Driver& d;
    DevicePtr ptr{};
    Buffer(Driver& d_, std::size_t n) : d(d_) {
        if (n) d.verify(d.mem_alloc(&ptr, n), "cuMemAlloc");
    }
    ~Buffer() {
        if (ptr) d.mem_free(ptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const void* p, std::size_t n) {
        if (n) d.verify(d.copy_htod(ptr, p, n), "cuMemcpyHtoD");
    }
    void download(void* p, std::size_t n) {
        if (n) d.verify(d.copy_dtoh(p, ptr, n), "cuMemcpyDtoH");
    }

    template <class T>
    T* mut_address() const {
        return reinterpret_cast<T*>(static_cast<std::uintptr_t>(ptr));
    }
    template <class T>
    const T* address() const {
        return reinterpret_cast<const T*>(static_cast<std::uintptr_t>(ptr));
    }
};

static_assert(sizeof(void*) == 8 && sizeof(DevicePtr) == 8 && sizeof(int) == 4 && sizeof(float) == 4);
static_assert(std::is_trivially_copyable_v<Float3> && sizeof(Float3) == 12);
static_assert(std::is_trivially_copyable_v<Particle> && sizeof(Particle) == 32);
static_assert(std::is_trivially_copyable_v<DistanceConstraint> && sizeof(DistanceConstraint) == 16);
static_assert(std::is_trivially_copyable_v<PlaneCollider> && sizeof(PlaneCollider) == 24);
static_assert(std::is_trivially_copyable_v<SphereCollider> && sizeof(SphereCollider) == 24);
static_assert(std::is_trivially_copyable_v<StepParams> && sizeof(StepParams) == 32);
static_assert(std::is_trivially_copyable_v<ConstraintRef> && sizeof(ConstraintRef) == 8);
static_assert(std::is_trivially_copyable_v<SimView> && sizeof(SimView) == 88);
#endif
#endif

} // namespace

std::string physics_cuda_diagnostic() {
#if defined(__linux__)
    try {
        Driver d;
        const auto dev = d.first_device();
        char name[256]{};
        int ma = 0, mi = 0, version = 0;
        d.verify(d.device_name(name, sizeof(name), dev), "cuDeviceGetName");
        d.verify(d.compute_capability(&ma, &mi, dev), "cuDeviceComputeCapability");
        d.verify(d.version(&version), "cuDriverGetVersion");
        std::string result = "CUDA physics device: " + std::string(name) +
                             " (compute " + std::to_string(ma) + "." + std::to_string(mi) +
                             ", API " + std::to_string(version) + ")";
#if MESHYNI_HAS_PHYSICS_PTX
        result += "; embedded physics kernel " + std::string(MESHYNI_PTX_ARCH) +
                  " available (driver JIT on step)";
#else
        result += "; no physics PTX compiled";
#endif
        return result;
    } catch (const std::exception& e) {
        return e.what();
    }
#else
    return "CUDA physics: this build requires a 64-bit Linux NVIDIA driver";
#endif
}

StepResult step_particles_cpu(const ParticleBatch& batch, const StepParams& params, int steps) {
    std::vector<PlaneCollider> normalized_planes;
    validate_inputs(batch, params, steps, normalized_planes);

    std::vector<Particle> particles = batch.particles;
    std::vector<Float3> prev_positions(particles.size());
    std::vector<Float3> constraint_deltas(batch.constraints.size());
    std::vector<float> lambdas(batch.constraints.size(), 0.0f);
    std::vector<int> adj_offsets;
    std::vector<ConstraintRef> adj;
    build_constraint_adjacency(particles.size(), batch.constraints, adj_offsets, adj);

    SimView view{
        particles.empty() ? nullptr : particles.data(),
        prev_positions.empty() ? nullptr : prev_positions.data(),
        constraint_deltas.empty() ? nullptr : constraint_deltas.data(),
        lambdas.empty() ? nullptr : lambdas.data(),
        batch.constraints.empty() ? nullptr : batch.constraints.data(),
        adj_offsets.empty() ? nullptr : adj_offsets.data(),
        adj.empty() ? nullptr : adj.data(),
        normalized_planes.empty() ? nullptr : normalized_planes.data(),
        batch.spheres.empty() ? nullptr : batch.spheres.data(),
        static_cast<int>(particles.size()),
        static_cast<int>(batch.constraints.size()),
        static_cast<int>(normalized_planes.size()),
        static_cast<int>(batch.spheres.size())
    };

    const float dt_sub = params.dt / static_cast<float>(params.substeps);
    const float inv_dt2 = 1.0f / (dt_sub * dt_sub);
    const int n = view.particle_count;
    const int m = view.constraint_count;

    const auto begin = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        for (int sub = 0; sub < params.substeps; ++sub) {
            for (int i = 0; i < n; ++i) {
                step_particle_predict(view, params, dt_sub, i);
            }
            if (m > 0) {
                for (int e = 0; e < m; ++e) {
                    step_clear_lambda(view, e);
                }
                for (int it = 0; it < params.solver_iterations; ++it) {
                    for (int e = 0; e < m; ++e) {
                        step_constraint_solve(view, inv_dt2, params.constraint_relaxation, e);
                    }
                    for (int i = 0; i < n; ++i) {
                        step_particle_apply_constraints(view, i);
                    }
                }
            }
            for (int i = 0; i < n; ++i) {
                step_particle_collide_finalize(view, params, dt_sub, i);
            }
        }
    }
    const auto end = std::chrono::steady_clock::now();

    verify_finite_particles(particles);
    StepResult result;
    result.particles = std::move(particles);
    result.backend = "cpu";
    result.compute_seconds = std::chrono::duration<double>(end - begin).count();
    return result;
}

StepResult step_particles_cuda(const ParticleBatch& batch, const StepParams& params, int steps) {
    std::vector<PlaneCollider> normalized_planes;
    validate_inputs(batch, params, steps, normalized_planes);

#if defined(__linux__) && MESHYNI_HAS_PHYSICS_PTX
    std::vector<int> adj_offsets;
    std::vector<ConstraintRef> adj;
    build_constraint_adjacency(batch.particles.size(), batch.constraints, adj_offsets, adj);

    std::size_t bytes = sizeof(SimView) + sizeof(StepParams);
    auto account = [&](std::size_t count, std::size_t stride) {
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            count > (kGpuAllocBudgetBytes - bytes) / stride) {
            fail("simulation buffers exceed 512 MiB GPU allocation cap");
        }
        bytes += count * stride;
    };

    const std::size_t n = batch.particles.size();
    const std::size_t m = batch.constraints.size();
    account(n, sizeof(Particle));
    account(n, sizeof(Float3));
    if (m > 0) {
        account(m, sizeof(Float3));
        account(m, sizeof(float));
        account(m, sizeof(DistanceConstraint));
        account(adj_offsets.size(), sizeof(int));
        account(adj.size(), sizeof(ConstraintRef));
    }
    account(normalized_planes.size(), sizeof(PlaneCollider));
    account(batch.spheres.size(), sizeof(SphereCollider));

    Driver d;
    Session context(d, d.first_device());
    std::size_t free_before = 0, total = 0;
    d.verify(d.mem_info(&free_before, &total), "cuMemGetInfo");
    if (free_before < kDesktopHeadroomBytes || bytes > free_before - kDesktopHeadroomBytes) {
        fail("insufficient free VRAM with 512 MiB desktop headroom");
    }

    Program kernel(d);
    std::size_t free_after_jit = 0;
    d.verify(d.mem_info(&free_after_jit, &total), "cuMemGetInfo after JIT");
    if (free_after_jit < kDesktopHeadroomBytes || bytes > free_after_jit - kDesktopHeadroomBytes) {
        fail("insufficient free VRAM after kernel JIT with 512 MiB desktop headroom");
    }

    Buffer dev_particles(d, n * sizeof(Particle));
    dev_particles.upload(batch.particles.data(), n * sizeof(Particle));
    Buffer dev_prev(d, n * sizeof(Float3));
    Buffer dev_deltas(d, m * sizeof(Float3));
    Buffer dev_lambdas(d, m * sizeof(float));
    Buffer dev_constraints(d, m * sizeof(DistanceConstraint));
    Buffer dev_adj_offsets(d, adj_offsets.size() * sizeof(int));
    Buffer dev_adj(d, adj.size() * sizeof(ConstraintRef));
    if (m > 0) {
        dev_constraints.upload(batch.constraints.data(), m * sizeof(DistanceConstraint));
        dev_adj_offsets.upload(adj_offsets.data(), adj_offsets.size() * sizeof(int));
        dev_adj.upload(adj.data(), adj.size() * sizeof(ConstraintRef));
    }
    Buffer dev_planes(d, normalized_planes.size() * sizeof(PlaneCollider));
    dev_planes.upload(normalized_planes.data(), normalized_planes.size() * sizeof(PlaneCollider));
    Buffer dev_spheres(d, batch.spheres.size() * sizeof(SphereCollider));
    dev_spheres.upload(batch.spheres.data(), batch.spheres.size() * sizeof(SphereCollider));

    const SimView host_view{
        dev_particles.mut_address<Particle>(),
        dev_prev.mut_address<Float3>(),
        dev_deltas.mut_address<Float3>(),
        dev_lambdas.mut_address<float>(),
        dev_constraints.address<DistanceConstraint>(),
        dev_adj_offsets.address<int>(),
        dev_adj.address<ConstraintRef>(),
        dev_planes.address<PlaneCollider>(),
        dev_spheres.address<SphereCollider>(),
        static_cast<int>(n),
        static_cast<int>(m),
        static_cast<int>(normalized_planes.size()),
        static_cast<int>(batch.spheres.size())
    };
    Buffer dev_view(d, sizeof(SimView));
    dev_view.upload(&host_view, sizeof(host_view));
    Buffer dev_params(d, sizeof(StepParams));
    dev_params.upload(&params, sizeof(params));

    std::size_t free_after_alloc = 0;
    d.verify(d.mem_info(&free_after_alloc, &total), "cuMemGetInfo after alloc");
    if (free_after_alloc < kDesktopHeadroomBytes) {
        fail("insufficient free VRAM after buffer allocation (<512 MiB headroom)");
    }

    DevicePtr view_ptr = dev_view.ptr;
    DevicePtr params_ptr = dev_params.ptr;
    constexpr unsigned kBlock = 256;
    constexpr int kChunk = 262144;

    auto launch_1d = [&](Function fn, int total_items, auto&& make_args, const char* op) {
        for (int start = 0; start < total_items; start += kChunk) {
            int count = (total_items - start < kChunk) ? (total_items - start) : kChunk;
            const unsigned grid = static_cast<unsigned>((count + static_cast<int>(kBlock) - 1) / static_cast<int>(kBlock));
            auto args = make_args(start, count);
            d.verify(d.launch(fn, grid, 1, 1, kBlock, 1, 1, 0, nullptr, args.data(), nullptr), op);
        }
    };

    float dt_sub = params.dt / static_cast<float>(params.substeps);
    float inv_dt2 = 1.0f / (dt_sub * dt_sub);
    float relaxation = params.constraint_relaxation;
    const int n_int = static_cast<int>(n);
    const int m_int = static_cast<int>(m);

    d.verify(d.ctx_synchronize(), "cuCtxSynchronize pre-step");
    const auto begin = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        for (int sub = 0; sub < params.substeps; ++sub) {
            if (n_int > 0) {
                launch_1d(
                    kernel.fn_predict,
                    n_int,
                    [&](int& start, int& count) {
                        return std::array<void*, 5>{&view_ptr, &params_ptr, &dt_sub, &start, &count};
                    },
                    "cuLaunchKernel (predict)");
            }
            if (m_int > 0) {
                launch_1d(
                    kernel.fn_clear_lambdas,
                    m_int,
                    [&](int& start, int& count) {
                        return std::array<void*, 3>{&view_ptr, &start, &count};
                    },
                    "cuLaunchKernel (clear_lambdas)");
                for (int it = 0; it < params.solver_iterations; ++it) {
                    launch_1d(
                        kernel.fn_solve_constraints,
                        m_int,
                        [&](int& start, int& count) {
                            return std::array<void*, 5>{&view_ptr, &inv_dt2, &relaxation, &start, &count};
                        },
                        "cuLaunchKernel (solve_constraints)");
                    launch_1d(
                        kernel.fn_apply_constraints,
                        n_int,
                        [&](int& start, int& count) {
                            return std::array<void*, 3>{&view_ptr, &start, &count};
                        },
                        "cuLaunchKernel (apply_constraints)");
                }
            }
            if (n_int > 0) {
                launch_1d(
                    kernel.fn_collide_finalize,
                    n_int,
                    [&](int& start, int& count) {
                        return std::array<void*, 5>{&view_ptr, &params_ptr, &dt_sub, &start, &count};
                    },
                    "cuLaunchKernel (collide_finalize)");
            }
        }
        d.verify(d.ctx_synchronize(), "cuCtxSynchronize step");
    }
    const auto end = std::chrono::steady_clock::now();

    StepResult result;
    result.particles.resize(n);
    dev_particles.download(result.particles.data(), n * sizeof(Particle));
    verify_finite_particles(result.particles);
    result.backend = "cuda";
    result.compute_seconds = std::chrono::duration<double>(end - begin).count();
    result.gpu_alloc_bytes = bytes;
    result.vram_free_before_bytes = free_before;
    result.vram_free_after_bytes = free_after_alloc;
    result.vram_total_bytes = total;
    return result;
#else
    (void)batch;
    (void)params;
    (void)steps;
    fail(physics_cuda_diagnostic() + "; no CUDA physics execution attempted");
#endif
}

} // namespace meshyni::physics::cuda
