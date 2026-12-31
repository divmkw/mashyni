#include "meshyni/denoise_cuda.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#ifndef MESHYNI_HAS_DENOISE_PTX
#define MESHYNI_HAS_DENOISE_PTX 0
#endif
#if defined(__linux__) && MESHYNI_HAS_DENOISE_PTX
#include <dlfcn.h>
#endif

namespace meshyni::rt {
namespace {
[[noreturn]] void fail(const std::string &s) {
  throw std::runtime_error("CUDA denoise: " + s);
}
void validate(std::span<const F3> src, unsigned w, unsigned h) {
  if (!w || !h || w > 2048 || h > 2048 || std::uint64_t(w) * h > 2'097'152 ||
      src.size() != std::size_t(w) * h)
    fail("invalid dimensions or input size");
  for (auto p : src)
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        p.x < 0 || p.y < 0 || p.z < 0)
      fail("input must be finite, nonnegative linear radiance");
}
} // namespace
DenoiseOptions denoise_preset_options(DenoisePreset p) {
  switch (p) {
  case DenoisePreset::off:
    return {0, 32, 1, 0.08f, 0};
  case DenoisePreset::detail:
    return {1, 32, 0.90f, 0.055f, 0.45f};
  case DenoisePreset::balanced:
    return {2, 32, 1.15f, 0.095f, 0.60f};
  }
  fail("unknown preset");
}
#if defined(__linux__) && MESHYNI_HAS_DENOISE_PTX
namespace {
constexpr char ptx[] =
#include "meshyni_denoise_ptx.inc"
    ;
static_assert(std::is_standard_layout_v<F3> &&
              std::is_trivially_copyable_v<F3> && sizeof(F3) == 12);
using DP = std::uint64_t;
using Ptr = void *;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
} // namespace
struct CudaDenoiser::State {
  Ptr handle{}, ctx{}, mod{}, fn{};
  DP src{}, dst{};
  std::size_t cap{};
  std::string device;
  int (*init)(unsigned){};
  int (*get)(int *, int){};
  int (*name)(char *, int, int){};
  int (*create)(Ptr *, unsigned, int){};
  int (*destroy)(Ptr){};
  int (*push)(Ptr){};
  int (*pop)(Ptr *){};
  int (*sync)(){};
  int (*load)(Ptr *, const void *){};
  int (*getfn)(Ptr *, Ptr, const char *){};
  int (*info)(std::size_t *, std::size_t *){};
  int (*alloc)(DP *, std::size_t){};
  int (*dealloc)(DP){};
  int (*htod)(DP, const void *, std::size_t){};
  int (*dtoh)(void *, DP, std::size_t){};
  int (*launch)(Ptr, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                unsigned, Ptr, void **, void **){};
  int (*errmsg)(int, const char **){};

  // Owned context destroys both allocations and module, even on partial
  // setup/failure.
  ~State() {
    if (ctx && destroy)
      destroy(ctx);
    if (handle)
      dlclose(handle);
  }
  void check(int rc, const char *op) const {
    if (rc) {
      const char *msg = nullptr;
      if (errmsg)
        errmsg(rc, &msg);
      fail(std::string(op) + ": " + (msg ? msg : std::to_string(rc)));
    }
  }
  template <class F> void bind(F &f, const char *n) {
    f = reinterpret_cast<F>(dlsym(handle, n));
    if (!f)
      fail(std::string("missing driver entry ") + n);
  }
  void open() {
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!handle)
      fail("libcuda.so.1 unavailable");
    bind(errmsg, "cuGetErrorString");
    bind(init, "cuInit");
    bind(get, "cuDeviceGet");
    bind(name, "cuDeviceGetName");
    bind(create, "cuCtxCreate_v2");
    bind(destroy, "cuCtxDestroy_v2");
    bind(push, "cuCtxPushCurrent_v2");
    bind(pop, "cuCtxPopCurrent_v2");
    bind(sync, "cuCtxSynchronize");
    bind(load, "cuModuleLoadData");
    bind(getfn, "cuModuleGetFunction");
    bind(info, "cuMemGetInfo_v2");
    bind(alloc, "cuMemAlloc_v2");
    bind(dealloc, "cuMemFree_v2");
    bind(htod, "cuMemcpyHtoD_v2");
    bind(dtoh, "cuMemcpyDtoH_v2");
    bind(launch, "cuLaunchKernel");
    check(init(0), "cuInit");
    int dev = 0;
    check(get(&dev, 0), "cuDeviceGet");
    char n[128]{};
    check(name(n, sizeof(n), dev), "cuDeviceGetName");
    device = n;
    check(create(&ctx, 0, dev), "cuCtxCreate");
    // cuCtxCreate pushes the new context. Pop before returning to preserve the
    // caller's stack.
    Ptr former{};
    check(pop(&former), "cuCtxPopCurrent");
    Active active(*this);
    check(load(&mod, ptx), "cuModuleLoadData");
    check(getfn(&fn, mod, "meshyni_denoise"), "cuModuleGetFunction");
  }
  struct Active {
    State &s;
    explicit Active(State &t) : s(t) {
      s.check(s.push(s.ctx), "cuCtxPushCurrent");
    }
    ~Active() {
      Ptr out{};
      s.pop(&out);
    }
    Active(const Active &) = delete;
  };
  void reserve(std::size_t bytes) {
    if (bytes <= cap)
      return;
    if (src) {
      check(dealloc(src), "cuMemFree(input)");
      src = 0;
    }
    if (dst) {
      check(dealloc(dst), "cuMemFree(output)");
      dst = 0;
    }
    cap = 0;
    std::size_t free = 0, total = 0;
    check(info(&free, &total), "cuMemGetInfo");
    constexpr std::size_t reserve_desktop = 512u << 20;
    if (free < reserve_desktop || bytes * 2 > free - reserve_desktop)
      fail("insufficient memory with 512 MiB desktop reserve");
    check(alloc(&src, bytes), "cuMemAlloc(input)");
    check(alloc(&dst, bytes), "cuMemAlloc(output)");
    cap = bytes;
  }
  DenoiseFrame run(std::span<const F3> in, unsigned w, unsigned h,
                   DenoiseOptions opt) {
    DenoiseFrame out;
    out.pixels.resize(in.size());
    out.used_cuda = true;
    out.device_name = device;
    const std::size_t bytes = in.size_bytes();
    Active active(*this);
    reserve(bytes);
    out.buffer_bytes = 2 * cap;
    int r = int(opt.radius);
    float sd = -0.5f / (opt.spatial_sigma * opt.spatial_sigma),
          cd = -1.f / (6.f * opt.color_sigma * opt.color_sigma);
    void *args[] = {&src, &dst, &w, &h, &r, &sd, &cd, &opt.strength};
    auto a = Clock::now();
    check(htod(src, in.data(), bytes), "cuMemcpyHtoD");
    check(sync(), "cuCtxSynchronize(upload)");
    auto b = Clock::now();
    check(launch(fn, unsigned((in.size() + 127) / 128), 1, 1, 128, 1, 1, 0,
                 nullptr, args, nullptr),
          "cuLaunchKernel");
    check(sync(), "cuCtxSynchronize(kernel)");
    auto c = Clock::now();
    check(dtoh(out.pixels.data(), dst, bytes), "cuMemcpyDtoH");
    auto d = Clock::now();
    out.transfer_in_ms = elapsed(a, b);
    out.kernel_ms = elapsed(b, c);
    out.transfer_out_ms = elapsed(c, d);
    return out;
  }
};
#else
struct CudaDenoiser::State {};
#endif
CudaDenoiser::CudaDenoiser() = default;
CudaDenoiser::~CudaDenoiser() = default;
DenoiseFrame CudaDenoiser::filter(std::span<const F3> src, unsigned w,
                                  unsigned h, DenoisePreset preset) {
  validate(src, w, h);
  const auto opt = denoise_preset_options(preset);
  if (preset == DenoisePreset::off) {
    DenoiseFrame out;
    out.pixels.assign(src.begin(), src.end());
#if defined(__linux__) && MESHYNI_HAS_DENOISE_PTX
    out.buffer_bytes = state_ ? 2 * state_->cap : 0;
#endif
    return out;
  }
#if defined(__linux__) && MESHYNI_HAS_DENOISE_PTX
  if (!state_) {
    auto state = std::make_unique<State>();
    state->open();
    state_ = std::move(state);
  }
  try {
    return state_->run(src, w, h, opt);
  } catch (...) {
    state_.reset();
    throw;
  }
#else
  (void)opt;
  fail("native PTX not built; use explicit CPU fallback");
#endif
}
} // namespace meshyni::rt
