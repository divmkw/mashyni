#pragma once
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace meshyni::sequence {
// One real Scene per timeline frame (a repeated image must be an explicit
// hold). The asset root resolves both scene paths and native scene texture
// references.
struct Frame {
  std::filesystem::path scene;
  bool intentional_hold{};
};
struct Plan {
  unsigned width{640}, height{360}, fps{24};
  std::string backend{"cpu-raster"}, denoiser{"none"};
  unsigned spp{1}, bounces{3}, seed{42}, threads{2};
  float exposure{};
  std::vector<Frame> frames;
};
struct Result {
  unsigned rendered{}, reused{};
  bool complete{};
};
// Serial on a single device. Pause at a frame boundary; restart with the
// identical plan. Never fills missing frames, scales output, silently switches
// backend, or starts an encoder.
Result run(const std::filesystem::path &asset_root,
           const std::filesystem::path &output, const Plan &,
           unsigned max_new_frames = std::numeric_limits<unsigned>::max(),
           const std::function<bool()> &stop = {});
// argv begins with ASSET_ROOT (do not include executable or command name);
// throws on error.
int cli(const std::vector<std::string> &argv);
} // namespace meshyni::sequence
