#include "meshyni/progressive.hpp"
#include "meshyni/prepared_trace.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace meshyni::rt {
namespace {
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
void need(bool yes, const char *why) {
  if (!yes)
    throw std::runtime_error(why);
}
std::size_t pixels(unsigned w, unsigned h) {
  need(w && h && w <= 2048 && h <= 2048 && std::uint64_t(w) * h <= 2'097'152,
       "Invalid progressive image dimensions");
  return std::size_t(w) * h;
}
bool valid(F3 p) {
  return std::isfinite(p.x) && p.x >= 0 && std::isfinite(p.y) && p.y >= 0 &&
         std::isfinite(p.z) && p.z >= 0;
}
std::uint64_t profile(const ProgressivePlan& p) {
  need(valid_build_mode(p.bvh_mode),
       "Invalid progressive BVH mode");
  need(p.cuda_batch == CudaBatchMode::interactive || p.cuda_batch == CudaBatchMode::offline,
       "Invalid progressive CUDA batch mode");
  return (std::uint64_t(canonical_hits(p.bvh_mode)) << 4) | std::uint64_t(sah_build(p.bvh_mode)) |
         (std::uint64_t(p.cuda_batch == CudaBatchMode::offline) << 1) |
         (std::uint64_t(p.stratified_sampling) << 2) | (std::uint64_t(p.cached_traversal) << 3);
}
void check_plan(const ProgressivePlan &p) {
  (void)profile(p);
  const auto n = pixels(p.width, p.height);
  need(!p.scene_revision.empty() && p.scene_revision.size() <= 256,
       "Missing or oversized scene revision");
  need(p.backend == "cpu" || p.backend == "cuda",
       "Invalid progressive backend");
  need(p.total_spp && p.total_spp <= 4096 && p.pass_spp && p.pass_spp <= 128 &&
           p.bounces && p.bounces <= 12,
       "Invalid progressive sample plan");
  need((p.total_spp + p.pass_spp - 1) / p.pass_spp <= 256,
       "Excessive progressive pass count");
  need(p.max_sample_bounces && p.max_sample_bounces <= 8'000'000'000ULL &&
           std::uint64_t(n) * p.total_spp * p.bounces <= p.max_sample_bounces,
       "Progressive total work budget exceeded");
  need(std::uint64_t(n) * std::min(p.total_spp, p.pass_spp) * p.bounces <=
           128'000'000ULL,
       "Native single-pass work budget exceeded");
}
void put64(std::ostream &s, std::uint64_t v) {
  char b[8];
  for (unsigned j = 0; j < 8; ++j)
    b[j] = static_cast<char>((v >> (8 * j)) & 255);
  s.write(b, 8);
}
std::uint64_t get64(std::istream &s) {
  unsigned char b[8]{};
  s.read(reinterpret_cast<char *>(b), 8);
  need(bool(s), "Truncated progressive checkpoint");
  std::uint64_t v = 0;
  for (unsigned j = 0; j < 8; ++j)
    v |= std::uint64_t(b[j]) << (8 * j);
  return v;
}
void putstr(std::ostream &s, const std::string &v) {
  put64(s, v.size());
  s.write(v.data(), static_cast<std::streamsize>(v.size()));
}
void matchstr(std::istream &s, const std::string &want) {
  need(get64(s) == want.size(), "Checkpoint string scope mismatch");
  std::string got(want.size(), ' ');
  s.read(got.data(), static_cast<std::streamsize>(got.size()));
  need(bool(s) && got == want, "Checkpoint revision or backend mismatch");
}
} // namespace
ProgressiveImage::ProgressiveImage(ProgressivePlan p) : plan_(std::move(p)) {
  check_plan(plan_);
  sums_.resize(std::size_t(plan_.width) * plan_.height);
}
ProgressiveBatch ProgressiveImage::next() const {
  need(!finished(), "No progressive batches remain");
  // Odd integer stride traverses every 32-bit seed before repeating.
  return {passes_, std::min(plan_.pass_spp, plan_.total_spp - spp_),
          static_cast<std::uint32_t>(plan_.seed +
                                     std::uint32_t(passes_) * 0x9e3779b9u)};
}
void ProgressiveImage::add(ProgressiveBatch b, const TraceResult &result) {
  const auto expected = next();
  need(b.index == expected.index && b.spp == expected.spp &&
           b.seed == expected.seed,
       "Wrong or duplicate progressive batch");
  need(result.backend == plan_.backend &&
           result.linear_rgb.size() == sums_.size(),
       "Progressive result backend/size mismatch");
  need(std::isfinite(result.render_seconds) && result.render_seconds >= 0 &&
           std::isfinite(seconds_ + result.render_seconds),
       "Invalid progressive timings");
  for (auto x : result.linear_rgb)
    need(valid(x), "Nonfinite or negative linear radiance in batch");
  for (std::size_t i = 0; i < sums_.size(); ++i) {
    const F3 x = result.linear_rgb[i];
    auto &v = sums_[i];
    v[0] += double(x.x) * b.spp;
    v[1] += double(x.y) * b.spp;
    v[2] += double(x.z) * b.spp;
  }
  spp_ += b.spp;
  ++passes_;
  seconds_ += result.render_seconds;
}
TraceResult ProgressiveImage::raw() const {
  need(spp_ != 0, "No accumulated samples");
  TraceResult out{{}, plan_.backend, seconds_};
  out.linear_rgb.reserve(sums_.size());
  for (auto &v : sums_)
    out.linear_rgb.push_back(
        {float(v[0] / spp_), float(v[1] / spp_), float(v[2] / spp_)});
  return out;
}
void ProgressiveImage::save(std::ostream &s) const {
  const auto opts = profile(plan_);
  s.write(opts ? "P37ACC02" : "P36ACC01", 8);
  if (opts) put64(s, opts);
  for (auto v : {plan_.width, plan_.height, plan_.total_spp, plan_.pass_spp,
                 plan_.bounces, plan_.seed})
    put64(s, v);
  put64(s, plan_.max_sample_bounces);
  putstr(s, plan_.scene_revision);
  putstr(s, plan_.backend);
  put64(s, spp_);
  put64(s, passes_);
  put64(s, std::bit_cast<std::uint64_t>(seconds_));
  for (auto &v : sums_)
    for (double d : v)
      put64(s, std::bit_cast<std::uint64_t>(d));
  need(bool(s), "Cannot write progressive checkpoint");
}
ProgressiveImage ProgressiveImage::resume(std::istream &s,
                                          const ProgressivePlan &p) {
  check_plan(p);
  char m[8]{};
  s.read(m, 8);
  const auto opts = profile(p);
  need(bool(s) && std::string_view(m, 8) == (opts ? "P37ACC02" : "P36ACC01"),
       "Unsupported checkpoint or progressive profile mismatch");
  if (opts) need(get64(s) == opts, "Checkpoint tracing profile mismatch");
  for (auto v : {p.width, p.height, p.total_spp, p.pass_spp, p.bounces, p.seed})
    need(get64(s) == v, "Checkpoint configuration mismatch");
  need(get64(s) == p.max_sample_bounces, "Checkpoint budget mismatch");
  matchstr(s, p.scene_revision);
  matchstr(s, p.backend);
  const auto samples = get64(s), passes = get64(s);
  auto seconds = std::bit_cast<double>(get64(s));
  need(samples <= p.total_spp &&
           passes <= (p.total_spp + p.pass_spp - 1) / p.pass_spp &&
           samples == std::min<std::uint64_t>(passes * p.pass_spp, p.total_spp),
       "Checkpoint progress inconsistent");
  need(std::isfinite(seconds) && seconds >= 0 && (passes || seconds == 0),
       "Invalid checkpoint time");
  ProgressiveImage out(p);
  out.spp_ = static_cast<unsigned>(samples);
  out.passes_ = static_cast<unsigned>(passes);
  out.seconds_ = seconds;
  const double max_sum = double(std::numeric_limits<float>::max()) * samples;
  for (auto &v : out.sums_)
    for (auto &x : v) {
      x = std::bit_cast<double>(get64(s));
      need(std::isfinite(x) && x >= 0 && x <= max_sum,
           "Invalid checkpoint radiance");
    }
  need(s.peek() == std::char_traits<char>::eof() && !s.bad(),
       "Trailing data in checkpoint");
  return out;
}
namespace {
TraceSettings batch_settings(const ProgressivePlan& p, ProgressiveBatch b, unsigned threads) {
  TraceSettings s;
  s.width = p.width;
  s.height = p.height;
  s.samples = b.spp;
  s.max_bounces = p.bounces;
  s.seed = b.seed;
  s.threads = threads;
  s.bvh_mode = p.bvh_mode;
  s.cuda_batch = p.cuda_batch;
  s.stratified_sampling = p.stratified_sampling;
  s.cached_traversal = p.cached_traversal;
  return s;
}
} // namespace
void render_progressive_batch(ProgressiveImage &image, const Scene &scene,
                              const std::filesystem::path &assets, unsigned threads) {
  const auto b = image.next();
  const auto& p = image.plan();
  image.add(b, render_pathtrace(scene, assets, batch_settings(p,b,threads), p.backend));
}
void render_progressive_batch(ProgressiveImage &image, const PreparedTraceScene &scene,
                              CudaTraceSession *session, unsigned threads) {
  const auto b = image.next();
  const auto& p = image.plan();
  // Weak ownership avoids pinning all geometry inside an accumulated image.
  // owner_before compares control blocks, so allocator address reuse is safe.
  if (image.bound_snapshot_)
    need(!image.snapshot_owner_.owner_before(scene.data_) && !scene.data_.owner_before(image.snapshot_owner_),
         "Different prepared snapshot in progressive sequence; start a new image");
  auto result = render_prepared(scene,batch_settings(p,b,threads),p.backend,session);
  image.add(b,result);
  image.snapshot_owner_ = scene.data_;
  image.bound_snapshot_ = true;
}
std::vector<F3> denoise_linear(std::span<const F3> src, unsigned w, unsigned h,
                               const DenoiseOptions &o) {
  need(src.size() == pixels(w, h), "Denoise dimensions do not match input");
  need(o.radius <= 3 && o.tile >= 1 && o.tile <= 256,
       "Invalid denoise tile/radius");
  need(std::isfinite(o.spatial_sigma) && o.spatial_sigma >= 0.001 &&
           o.spatial_sigma <= 32 && std::isfinite(o.color_sigma) &&
           o.color_sigma >= 0.00001 && o.color_sigma <= 1000 &&
           std::isfinite(o.strength) && o.strength >= 0 && o.strength <= 1,
       "Invalid denoise settings");
  for (auto x : src)
    need(valid(x), "Invalid denoise radiance");
  std::vector<F3> out(src.begin(), src.end());
  if (o.strength == 0 || o.radius == 0)
    return out;
  const double sd = -0.5 / (double(o.spatial_sigma) * o.spatial_sigma),
               cd = -1. / (6. * o.color_sigma * o.color_sigma);
  const int rad = int(o.radius);
  for (unsigned ty = 0; ty < h; ty += o.tile)
    for (unsigned tx = 0; tx < w; tx += o.tile)
      for (unsigned y = ty; y < std::min(h, ty + o.tile); ++y)
        for (unsigned x = tx; x < std::min(w, tx + o.tile); ++x) {
          auto p = src[std::size_t(y) * w + x];
          double sx = 0, sy = 0, sz = 0, n = 0;
          for (int j = std::max(-rad, -int(y));
               j <= std::min(rad, int(h - y) - 1); ++j)
            for (int i = std::max(-rad, -int(x));
                 i <= std::min(rad, int(w - x) - 1); ++i) {
              auto q =
                  src[std::size_t(int(y) + j) * w + std::size_t(int(x) + i)];
              double dx = double(p.x) - q.x, dy = double(p.y) - q.y,
                     dz = double(p.z) - q.z;
              double weight = std::exp(sd * (i * i + j * j) +
                                       cd * (dx * dx + dy * dy + dz * dz));
              sx += weight * q.x;
              sy += weight * q.y;
              sz += weight * q.z;
              n += weight;
            }
          const double k = o.strength;
          out[std::size_t(y) * w + x] = {float((1 - k) * p.x + k * (sx / n)),
                                         float((1 - k) * p.y + k * (sy / n)),
                                         float((1 - k) * p.z + k * (sz / n))};
        }
  return out;
}
LinearError linear_error(std::span<const F3> a, std::span<const F3> b) {
  need(a.size() == b.size() && !a.empty() && a.size() <= 2'097'152,
       "Invalid linear error buffers");
  double se = 0, ae = 0, m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    need(valid(a[i]) && valid(b[i]), "Invalid linear error pixels");
    for (double d : {double(a[i].x) - b[i].x, double(a[i].y) - b[i].y,
                     double(a[i].z) - b[i].z}) {
      se += d * d;
      ae += std::abs(d);
      m = std::max(m, std::abs(d));
    }
  }
  double n = double(a.size()) * 3;
  return {std::sqrt(se / n), ae / n, m};
}
} // namespace meshyni::rt
