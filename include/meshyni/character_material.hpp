#pragma once
#include "meshyni/character_anatomy.hpp"
#include <filesystem>
namespace meshyni::character_material {
struct Appearance {
  Vec3 skin_linear{.56, .285, .194}, iris_linear{.095, .18, .113};
  double melanin{.12}, hemoglobin{.075};
  std::uint32_t seed{19};
};
struct Atlas {
  unsigned resolution{};
  std::size_t covered{}, overlapping{}, filtered{};
  std::vector<std::uint8_t>
      rgb_linear; // tangent-space normal, never color or displacement
};
// Input must be nonoverlapping UV skin, e.g.
// character_topology::unwrap_character_uvs(...).character.
Atlas bake_skin_microdetails(const character_anatomy::CharacterMesh &,
                             unsigned resolution, const Appearance & = {});
void write_microdetails(const Atlas &, const std::filesystem::path &fresh_ppm);
// Accepts B or UV split C CharacterMesh. Boundaries are material-only splits;
// positions, UV, tangent and normals copied.
Scene surface_scene(const character_anatomy::CharacterMesh &,
                    const Appearance & = {},
                    std::string relative_normal_map = {});
void set_diagnostic_view(Scene &, const character_anatomy::CharacterMesh &,
                         unsigned view, bool studio);
} // namespace meshyni::character_material
