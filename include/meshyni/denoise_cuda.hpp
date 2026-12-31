#pragma once
#include "meshyni/progressive.hpp"
#include <memory>
#include <string>

namespace meshyni::rt {
// Spatial only. Input/output are linear scene-referred radiance; no tonemap,
// upscaling, unsharp mask or cross-frame mixing. Off is bit-identical and never
// loads CUDA.
enum class DenoisePreset { off, detail, balanced };
DenoiseOptions denoise_preset_options(DenoisePreset);
struct DenoiseFrame {
  std::vector<F3> pixels;
  bool used_cuda{};
  double transfer_in_ms{}, kernel_ms{},
      transfer_out_ms{};      // synchronized host wall times; no setup
  std::size_t buffer_bytes{}; // retained input+output device allocations,
                              // excluding driver overhead
  std::string device_name;
};
// Reuse serially across frames to amortize driver/module setup and buffer
// allocation. A non-off preset fails explicitly if unavailable; caller may
// explicitly choose denoise_linear(src,w,h,denoise_preset_options(preset)) as
// CPU fallback.
class CudaDenoiser {
public:
  CudaDenoiser();
  ~CudaDenoiser();
  CudaDenoiser(const CudaDenoiser &) = delete;
  CudaDenoiser &operator=(const CudaDenoiser &) = delete;
  DenoiseFrame filter(std::span<const F3>, unsigned w, unsigned h,
                      DenoisePreset);

private:
  struct State;
  std::unique_ptr<State> state_;
};
} // namespace meshyni::rt
