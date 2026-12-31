#pragma once
#include "meshyni/scene.hpp"
#include "meshyni/rt_types.hpp"
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <filesystem>
namespace meshyni::rt {
struct PackedScene {
 std::vector<Triangle> triangles; std::vector<BvhNode> nodes; std::vector<Surface> materials;
 std::vector<Texture> textures; std::vector<F3> pixels;
 // Opt-in sidecar in physical BVH leaf order. Keys belong to expanded source
 // triangle occurrences, including gaps for rejected degenerates; never GPU addresses.
 std::vector<unsigned> source_ids;
 View view() const {
   if (!source_ids.empty() && source_ids.size()!=triangles.size())
     throw std::runtime_error("invalid canonical triangle ID sidecar length");
   const bool ordered=!source_ids.empty() && std::any_of(materials.begin(),materials.end(),
     [](const Surface& m){ return m.optical_model==2; });
   return {triangles.data(),nodes.data(),materials.data(),textures.data(),pixels.data(),
    static_cast<int>(triangles.size()),static_cast<int>(nodes.size()),static_cast<int>(materials.size()),
    static_cast<int>(textures.size()),static_cast<int>(pixels.size()),int(ordered),source_ids.empty()?nullptr:source_ids.data()};
 }
};
// Median retains the legacy topology; sah12 is an opt-in host-side build policy.
// Neither policy changes the CPU/CUDA node or triangle representation.
enum class BvhBuildMode { median, sah12, canonical_median, canonical_sah12 };
constexpr bool canonical_hits(BvhBuildMode m) noexcept {
 return m==BvhBuildMode::canonical_median || m==BvhBuildMode::canonical_sah12;
}
constexpr bool sah_build(BvhBuildMode m) noexcept {
 return m==BvhBuildMode::sah12 || m==BvhBuildMode::canonical_sah12;
}
constexpr bool valid_build_mode(BvhBuildMode m) noexcept {
 return m==BvhBuildMode::median || m==BvhBuildMode::sah12 || canonical_hits(m);
}
// For public PackedScene callers: the renderer never interprets source IDs as
// array indexes, but rejects malformed identity sets instead of ambiguous ties.
void validate_source_ids(const PackedScene&);
PackedScene pack_scene(const Scene&, BvhBuildMode mode = BvhBuildMode::median);
void populate_textures(PackedScene&,const Scene&,const std::filesystem::path& asset_root);
}
