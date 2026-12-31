#pragma once
#include "meshyni/pathtrace.hpp"
#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <span>
#include <vector>

namespace meshyni::rt {
class PreparedTraceScene;
class CudaTraceSession;
// scene_revision identifies geometry, materials, camera, lighting and
// referenced assets. The caller changes it whenever any of those change. This
// is not an asset hash.
struct ProgressivePlan {
  unsigned width{480}, height{480}, total_spp{32}, pass_spp{8}, bounces{4},
      seed{42};
  std::string scene_revision;
  std::string backend{"cpu"};
  std::uint64_t max_sample_bounces{
      128'000'000}; // width * height * total_spp * bounces
  BvhBuildMode bvh_mode{BvhBuildMode::median};
  CudaBatchMode cuda_batch{CudaBatchMode::interactive};
  bool stratified_sampling{false}, cached_traversal{false};
};
struct ProgressiveBatch {
  unsigned index{}, spp{}, seed{};
};
class ProgressiveImage {
public:
  explicit ProgressiveImage(ProgressivePlan);
  const ProgressivePlan &plan() const noexcept { return plan_; }
  bool finished() const noexcept { return spp_ == plan_.total_spp; }
  unsigned samples() const noexcept { return spp_; }
  unsigned passes() const noexcept { return passes_; }
  double render_seconds() const noexcept {
    return seconds_;
  } // backend-reported compute only
  ProgressiveBatch next() const;
  // Pass must contain linear, scene-referred batch means; no gamma, exposure or
  // tonemapping.
  void add(ProgressiveBatch, const TraceResult &);
  TraceResult raw() const;
  void
  save(std::ostream &) const; // default P36ACC01; opt-in modes P37ACC02; IEEE 754 LE
  static ProgressiveImage resume(std::istream &,
                                 const ProgressivePlan &expected);

private:
  friend void render_progressive_batch(ProgressiveImage&, const PreparedTraceScene&, CudaTraceSession*, unsigned);
  bool bound_snapshot_{false};
  std::weak_ptr<const void> snapshot_owner_;
  ProgressivePlan plan_;
  unsigned spp_{}, passes_{};
  double seconds_{};
  std::vector<std::array<double, 3>> sums_;
};
// One batch per call: caller can stop/checkpoint without initiating another
// render.
void render_progressive_batch(ProgressiveImage &, const Scene &,
                              const std::filesystem::path &asset_root,
                              unsigned threads = 2);

// Within a live sequence reuse the same snapshot (or a copy of that handle).
// On resume, scene_revision must identify the exact original scene/assets;
// process-local snapshot identity is neither persisted nor inferred from paths.
// For "cuda", retain a CudaTraceSession across calls to keep device arrays too.
void render_progressive_batch(ProgressiveImage&, const PreparedTraceScene&,
                              CudaTraceSession* session = nullptr, unsigned threads = 2);

// Out-of-place tiled joint RGB bilateral filter, scene-linear color units, no
// sharpening. Each tile reads the immutable source across tile boundaries (no
// seams). Not a guide/AOV denoiser.
struct DenoiseOptions {
  unsigned radius{2}, tile{32};
  float spatial_sigma{1.35f}, color_sigma{0.08f}, strength{0.7f};
};
std::vector<F3> denoise_linear(std::span<const F3>, unsigned width,
                               unsigned height,
                               const DenoiseOptions &options = {});
struct LinearError {
  double rmse{}, mean_absolute{}, max_absolute{};
};
LinearError linear_error(std::span<const F3> a, std::span<const F3> b);
} // namespace meshyni::rt
