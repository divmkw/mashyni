#include "meshyni/denoise_cuda.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

using namespace meshyni::rt;
namespace {
void need(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <class F> void invalid(F fn) {
  try {
    fn();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error("accepted malformed input");
}
bool identical(const auto &a, const auto &b) {
  return a.size() == b.size() &&
         !std::memcmp(a.data(), b.data(), a.size() * sizeof(F3));
}
} // namespace
int main(int argc, char **argv) try {
  // The opt-in GPU lane is strict; it never treats a kernel or driver error as
  // a skip.
  const bool require_gpu =
      argc == 2 && std::string_view(argv[1]) == "--require-cuda";
  const bool no_ptx =
      argc == 2 && std::string_view(argv[1]) == "--expect-no-ptx";
  const bool bench = argc == 2 && std::string_view(argv[1]) == "--bench-native";
  need(argc == 1 || require_gpu || no_ptx || bench,
       "usage: p37_denoise_tests "
       "[--require-cuda|--expect-no-ptx|--bench-native]");
  constexpr unsigned W = 193, H = 129;
  std::vector<F3> image(W * H);
  unsigned rng = 23;
  for (unsigned y = 0; y < H; ++y)
    for (unsigned x = 0; x < W; ++x) {
      rng = 1664525u * rng + 1013904223u;
      float noise = (float(rng >> 8) / 16777216.f - 0.5f) * 0.05f;
      float v = 0.34f + noise;
      // A single low-contrast hairline in the right half, against a different
      // background.
      if (x >= W / 2)
        v = 0.50f + noise;
      if (x == 144)
        v -= 0.085f;
      image[y * W + x] = {v, v * 0.93f, v * 0.84f};
    }
  auto rms = [](const auto &a) {
    double e = 0.;
    std::size_t n = 0;
    for (unsigned y = 4; y < H - 4; ++y)
      for (unsigned x = 4; x < 80; ++x) {
        auto d = double(a[y * W + x].x) - 0.34;
        e += d * d;
        ++n;
      }
    return std::sqrt(e / n);
  };
  auto contrast = [](const auto &a) {
    double s = 0.;
    for (unsigned y = 4; y < H - 4; ++y) {
      s += 0.5 * (a[y * W + 142].x + a[y * W + 146].x) - a[y * W + 144].x;
    }
    return s / (H - 8);
  };
  const auto detail = denoise_linear(
      image, W, H, denoise_preset_options(DenoisePreset::detail));
  const auto balanced = denoise_linear(
      image, W, H, denoise_preset_options(DenoisePreset::balanced));
  const auto strong = denoise_linear(image, W, H, {3, 32, 1.7f, 0.30f, 0.95f});
  std::cout << std::setprecision(8)
            << "flat RMSE raw/detail/balanced/aggressive = " << rms(image)
            << " " << rms(detail) << " " << rms(balanced) << " " << rms(strong)
            << "\nhairline contrast raw/detail/balanced/aggressive = "
            << contrast(image) << " " << contrast(detail) << " "
            << contrast(balanced) << " " << contrast(strong) << "\n";
  need(rms(detail) < 0.85 * rms(image) && rms(balanced) < rms(detail),
       "inadequate noise reduction");
  need(contrast(detail) > 0.74 * contrast(image) &&
           contrast(detail) > contrast(strong) * 1.7 &&
           contrast(balanced) > contrast(strong) * 1.45,
       "thin detail erased");
  CudaDenoiser session;
  const auto off = session.filter(image, W, H, DenoisePreset::off);
  need(!off.used_cuda && !off.buffer_bytes && identical(off.pixels, image),
       "off is not byte-identical or allocated CUDA");
  invalid([&] { session.filter(image, 0, H, DenoisePreset::off); });
  invalid([&] { session.filter(image, 4096, H, DenoisePreset::detail); });
  invalid([&] { session.filter(image, W, H, static_cast<DenoisePreset>(90)); });
  auto bad = image;
  bad[0].y = std::numeric_limits<float>::quiet_NaN();
  invalid([&] { session.filter(bad, W, H, DenoisePreset::balanced); });
  if (no_ptx) {
    bool explicit_reason = false;
    try {
      session.filter(image, W, H, DenoisePreset::detail);
    } catch (const std::runtime_error &e) {
      explicit_reason = std::string_view(e.what()).find(
                            "native PTX not built") != std::string_view::npos;
    }
    need(explicit_reason, "disabled driver path did not report unavailable");
    std::cout << "Disabled PTX: explicit error; CPU and raw remain usable.\n";
    return 0;
  }
  if (bench) {
    // Single static synthetic frame per resolution; no production render or
    // encode.
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    for (unsigned h : {1280u, 1920u}) {
      unsigned w = h * 9 / 16;
      std::vector<F3> frame(std::size_t(w) * h);
      for (std::size_t i = 0; i < frame.size(); ++i)
        frame[i] = image[i % image.size()];
      auto a = Clock::now();
      auto cpu = denoise_linear(frame, w, h,
                                denoise_preset_options(DenoisePreset::detail));
      auto b = Clock::now();
      auto first = session.filter(frame, w, h, DenoisePreset::detail);
      auto c = Clock::now();
      auto warm = session.filter(frame, w, h, DenoisePreset::detail);
      auto d = Clock::now();
      auto err = linear_error(cpu, warm.pixels);
      need(err.max_absolute < 2.e-6 && identical(first.pixels, warm.pixels),
           "native-size parity or determinism");
      std::cout << w << "x" << h << " detail CPU_ms=" << ms(a, b)
                << " first_GPU_ms=" << ms(b, c) << " warm_GPU_ms=" << ms(c, d)
                << " HtoD/kernel/DtoH_ms=" << warm.transfer_in_ms << "/"
                << warm.kernel_ms << "/" << warm.transfer_out_ms
                << " buffer_bytes=" << warm.buffer_bytes
                << " max_abs=" << err.max_absolute << "\n";
    }
    return 0;
  }
  if (!require_gpu) {
    std::cout
        << "CPU quality + raw/validation PASS; CUDA parity not requested.\n";
    return 0;
  }
  for (auto p : {DenoisePreset::detail, DenoisePreset::balanced}) {
    auto g = session.filter(image, W, H, p),
         repeat = session.filter(image, W, H, p);
    const auto err =
        linear_error(g.pixels, p == DenoisePreset::detail ? detail : balanced);
    need(g.used_cuda && identical(g.pixels, repeat.pixels),
         "GPU missing or nondeterministic");
    need(err.max_absolute < 2.e-6 &&
             g.buffer_bytes == image.size() * sizeof(F3) * 2,
         "GPU parity or budget failed");
    std::cout << "device=" << g.device_name << " preset="
              << (p == DenoisePreset::detail ? "detail" : "balanced")
              << " bytes=" << g.buffer_bytes << " max_abs=" << err.max_absolute
              << " rmse=" << err.rmse
              << " warm_ms[h2d,kernel,d2h]=" << repeat.transfer_in_ms << ","
              << repeat.kernel_ms << "," << repeat.transfer_out_ms << "\n";
  }
  const float hi = std::numeric_limits<float>::max();
  std::vector<F3> tiny{{hi, hi, 0}, {hi, 0, 0}, {0, 0, 0}};
  auto hdr = session.filter(tiny, 1, 3, DenoisePreset::balanced);
  need(identical(tiny, hdr.pixels), "HDR or border regression");
  std::reverse(image.begin(), image.end());
  auto reverse = session.filter(image, W, H, DenoisePreset::detail);
  auto reference = denoise_linear(
      image, W, H, denoise_preset_options(DenoisePreset::detail));
  need(linear_error(reverse.pixels, reference).max_absolute < 2.e-6,
       "contamination from prior frame");
  std::cout << "CUDA PASS.\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
