#include "meshyni/pathtrace.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(MESHYNI_HAS_PNG) && MESHYNI_HAS_PNG
#include <png.h>
#endif

namespace meshyni::rt {
namespace {
namespace fs = std::filesystem;
using U = std::size_t;
[[noreturn]] void fail(std::string reason) {
  throw std::runtime_error("image output: " + std::move(reason));
}
void need(bool ok, const std::string &reason) {
  if (!ok)
    fail(reason);
}
struct TempFile {
  fs::path dir, file;
  explicit TempFile(const fs::path &dest) {
    auto parent = dest.parent_path();
    if (parent.empty())
      parent = ".";
    need(fs::is_directory(parent), "destination directory does not exist");
    std::random_device rand;
    for (int i = 0; i < 12; ++i) {
      auto candidate = parent / (".meshyni-write-" + std::to_string(rand()));
      if (fs::create_directory(candidate)) {
        dir = std::move(candidate);
        file = dir / "output";
        return;
      }
    }
    fail("cannot reserve temporary output");
  }
  ~TempFile() {
    if (!dir.empty()) {
      std::error_code ec;
      fs::remove(file, ec);
      fs::remove(dir, ec);
    }
  }
};
std::uint8_t encoded(float value, double gain) {
  const double x = static_cast<double>(value) * gain;
  // Standard ACES-filmic fit (Narkowicz). Apply sRGB transfer after the curve.
  const double t =
      std::clamp((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0., 1.);
  const double c =
      t <= .0031308 ? 12.92 * t : 1.055 * std::pow(t, 1. / 2.4) - .055;
  return static_cast<std::uint8_t>(std::lround(std::clamp(c, 0., 1.) * 255.));
}
std::vector<std::uint8_t> rgb8(const TraceResult &result, double gain) {
  std::vector<std::uint8_t> rgb;
  rgb.reserve(result.linear_rgb.size() * 3);
  for (const auto &p : result.linear_rgb) {
    rgb.push_back(encoded(p.x, gain));
    rgb.push_back(encoded(p.y, gain));
    rgb.push_back(encoded(p.z, gain));
  }
  return rgb;
}
void finish(std::ofstream &f) {
  f.close();
  need(bool(f), "image write failed");
}
void ppm(const fs::path &path, const std::vector<std::uint8_t> &rgb, unsigned w,
         unsigned h) {
  std::ofstream f(path, std::ios::binary);
  need(bool(f), "cannot open output");
  f << "P6\n" << w << " " << h << "\n255\n";
  f.write(reinterpret_cast<const char *>(rgb.data()),
          static_cast<std::streamsize>(rgb.size()));
  finish(f);
}
void pfm(const fs::path &path, const TraceResult &result, unsigned w,
         unsigned h) {
  std::ofstream f(path, std::ios::binary);
  need(bool(f), "cannot open HDR output");
  // PFM uses rows bottom to top and negative scale for little-endian floats.
  // Preserve raw linear scene radiance, without exposure or tonemap.
  f << "PF\n" << w << " " << h << "\n-1.0\n";
  auto sample = [&](float v) {
    auto x = std::bit_cast<std::uint32_t>(v);
    for (int i = 0; i < 4; ++i)
      f.put(static_cast<char>((x >> (8 * i)) & 255));
  };
  for (U y = h; y-- > 0;)
    for (U x = 0; x < w; ++x) {
      const auto c = result.linear_rgb[y * w + x];
      sample(c.x);
      sample(c.y);
      sample(c.z);
    }
  finish(f);
}
#if defined(MESHYNI_HAS_PNG) && MESHYNI_HAS_PNG
void png_file(const fs::path &path, const std::vector<std::uint8_t> &rgb,
              unsigned w, unsigned h) {
  png_image im{};
  im.version = PNG_IMAGE_VERSION;
  im.width = w;
  im.height = h;
  im.format = PNG_FORMAT_RGB;
  const auto name = path.string();
  if (!png_image_write_to_file(&im, name.c_str(), 0, rgb.data(), 0, nullptr)) {
    const auto reason = std::string(im.message);
    png_image_free(&im);
    fail("PNG write: " + reason);
  }
  png_image_free(&im);
}
#endif
} // namespace
void write_trace_image(const fs::path &path, const TraceResult &result,
                       unsigned width, unsigned height, float exposure) {
  constexpr U limit = 16u * 1024 * 1024;
  need(width > 0 && height > 0 && width <= limit / height &&
           U(width) * height == result.linear_rgb.size(),
       "pixel dimensions mismatch or output budget exceeded");
  need(std::isfinite(exposure) && std::abs(exposure) <= 32,
       "exposure must be finite and in [-32,+32] stops");
  for (const auto &p : result.linear_rgb)
    need(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
             p.x >= 0 && p.y >= 0 && p.z >= 0,
         "nonfinite or negative radiance");
  need(!path.empty() && !path.filename().empty(), "missing output filename");
  const auto ext = path.extension().string();
  need(ext == ".ppm" || ext == ".pfm" || ext == ".png",
       "supported output suffixes are .ppm, .pfm and .png");
#if !defined(MESHYNI_HAS_PNG) || !MESHYNI_HAS_PNG
  need(ext != ".png", "PNG not enabled in this build; use .ppm or .pfm");
#endif
  // Stage in a private sibling directory, then rename atomically. No writes
  // to an existing destination on a conversion/encoder failure.
  TempFile temp(path);
  if (ext == ".pfm")
    pfm(temp.file, result, width, height);
  else {
    const auto rgb = rgb8(result, std::exp2(static_cast<double>(exposure)));
    if (ext == ".ppm")
      ppm(temp.file, rgb, width, height);
#if defined(MESHYNI_HAS_PNG) && MESHYNI_HAS_PNG
    else
      png_file(temp.file, rgb, width, height);
#endif
  }
  fs::rename(temp.file, path);
}
} // namespace meshyni::rt
