#pragma once
#include "meshyni/scene.hpp"
namespace meshyni::surface {
struct UvReport {
  std::size_t triangles{}, flipped{}, degenerate{}, outside{},
      overlapping_pairs{};
  double summed_uv_area{}, min_texels_per_m{}, max_texels_per_m{};
  bool valid() const {
    return triangles && !flipped && !degenerate && !outside &&
           !overlapping_pairs;
  }
};
// Native positive UV winding, top-left texture origin. Shared boundary is not
// overlap.
UvReport inspect_uv(const Mesh &, unsigned resolution);
// Independent shape-preserving triangular islands in uniform cells, fixed
// global scale (constant density); duplicated static vertices. Not a rig/weight
// transfer.
Mesh pack_charts(const Mesh &, unsigned resolution, unsigned padding_px = 2);
struct Bake {
  unsigned resolution{};
  std::size_t covered{}, hit{}, missed{};
  std::vector<Vec3> normal_rgb; // linear data in [0,1]; untouched flat blue
  std::vector<float> displacement_m; // signed closest normal-line hit
  std::vector<unsigned char> mask;   // 0=outside, 1=miss, 2=hit
};
// Same coordinate space in metres, signed cage [-max_distance,+max_distance].
// No correspondence assumed; closest absolute offset, deterministic face tie.
// Throws on invalid low UV, ambiguous charts or work/memory limit.
Bake bake_detail(const Mesh &low, const Mesh &high, unsigned resolution,
                 double max_distance);
} // namespace meshyni::surface
