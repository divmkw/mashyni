#pragma once
#include "meshyni/capabilities.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>
namespace meshyni::shot_sequence {
struct Result {
  unsigned rendered{}, reused{}, total_frames{}, next_frame{};
  bool complete{};
};
// Native timeline-driven frames [start,end). Relative manifest/source/timeline
// paths remain inside asset_root; textures are relative to source's parent.
// Always retain exact source/timeline hashes and per-frame SHA256. At most
// 96 newly rendered frames per call (capped further by declared chunk_size and
// ray-work budget). Output P6 at native size, no ffmpeg/upscaling.
Result run(const std::filesystem::path &asset_root,
           const std::filesystem::path &manifest_relative,
           const std::filesystem::path &output_dir,
           unsigned max_new_frames = 96,
           const std::function<bool()> &stop = {});
int cli(const std::vector<std::string> &args);
void register_sequence_operations(workflow::CapabilityRegistry &);
} // namespace meshyni::shot_sequence
