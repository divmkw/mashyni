#pragma once
#include "meshyni/character_topology.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/surface_detail.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace meshyni::character_bake {

struct TextureImage {
  unsigned width{};
  unsigned height{};
  std::vector<Vec3> pixels_linear; // top-left row order, RGB in [0, 1]
};

// High-resolution surface source for correspondence and map baking.
// Reference-color hygiene mirrors 3.8B: treat_color_as_geometry must stay false.
struct HighSurfaceSource {
  Mesh mesh;
  std::vector<character_anatomy::SemanticRegion> vertex_regions;
  std::vector<character_anatomy::SemanticRegion> triangle_regions;
  std::vector<Vec3> vertex_albedo_linear;   // optional per-vertex linear RGB [0, 1]
  std::vector<double> vertex_roughness;     // optional per-vertex scalar [0, 1]
  Vec3 material_base_color{0.7, 0.7, 0.7};  // fallback scalar albedo [0, 1]
  double material_roughness{0.6};           // fallback scalar roughness [0, 1]
  std::optional<TextureImage> high_albedo_texture;
  std::optional<TextureImage> high_normal_texture;    // linear tangent-space [0, 1]
  std::optional<TextureImage> high_roughness_texture; // linear scalar in .x [0, 1]
  bool has_explicit_albedo_source{false};             // true when vertex/texture/material albedo authored
  bool has_explicit_roughness_source{false};
  bool has_baked_scene_lighting{false};
  bool treat_color_as_geometry{false}; // Must stay false; true throws std::invalid_argument.
};

struct CorrespondenceSample {
  std::uint32_t high_triangle{};
  std::array<double, 3> barycentric{1.0, 0.0, 0.0};
  double distance_m{};
  double signed_offset_m{};
  bool matched{false};
  bool used_closest_fallback{false};
  bool semantic_region_matched{true};
};

struct CorrespondenceOptions {
  double max_distance_m{0.05};
  double min_normal_dot{0.0};
  bool restrict_to_compatible_regions{true};
  bool allow_closest_point_fallback{true};
};

struct SurfaceCorrespondence {
  std::size_t low_vertex_count{};
  std::size_t high_vertex_count{};
  std::size_t high_triangle_count{};
  std::vector<CorrespondenceSample> per_vertex;
  std::size_t matched_count{};
  std::size_t unmatched_count{};
  std::size_t closest_fallback_count{};
  std::size_t region_mismatch_count{};
  double mean_distance_m{};
  double p95_distance_m{};
  double max_distance_m{};
  std::uint64_t deterministic_hash{};
};

struct BakeOptions {
  unsigned resolution{512}; // [32, 2048]
  double max_cage_distance_m{0.025};
  double min_normal_dot{0.05};
  bool restrict_to_compatible_regions{true};
  double thin_feature_cage_scale{0.25}; // scales cage on eyelids, lips, ears, fingers, toes
  bool allow_closest_point_fallback{true};
  unsigned gutter_dilation_px{4}; // [0, 32] bleeds hit border values into padding
  bool bake_normal{true};
  bool bake_displacement{true};
  bool bake_albedo{true};
  bool bake_roughness{true};
  double max_allowed_miss_fraction{0.05}; // rejects bake if missed/covered > limit
  unsigned export_ppm_maxval{255}; // normal error quantization must match export precision: 255 or 65535
};

struct BakeDiagnostics {
  unsigned resolution{};
  std::size_t covered_texels{};
  std::size_t hit_texels{};
  std::size_t ray_hit_texels{};
  std::size_t closest_fallback_texels{};
  std::size_t missed_texels{};
  double hit_rate{};
  double miss_fraction{};
  double rms_normal_angle_deg{};
  double p95_normal_angle_deg{};
  double max_normal_angle_deg{};
  double rms_displacement_m{};
  double p95_abs_displacement_m{};
  double max_abs_displacement_m{};
  double max_seam_normal_jump_deg{};
  double max_seam_albedo_jump{};
  std::size_t sampled_seam_pairs{}, unresolved_seam_pairs{};
  double max_seam_sample_radius_m{};
  // Same pair of physical samples, before and after tangent encoding. A small
  // residual does not prove correct high-to-low projection or screenshot parity.
  double p95_seam_normal_jump_deg{};
  double max_seam_source_normal_jump_deg{};
  double max_seam_jump_residual_deg{};
  bool albedo_has_baked_lighting_warning{false};
  std::vector<std::string> warnings;
  std::vector<std::string> limitations;
};

struct CharacterBakeResult {
  unsigned resolution{};
  std::vector<Vec3> normal_rgb;        // linear tangent-space RGB in [0, 1] (+Y along +V)
  std::vector<float> displacement_m;   // signed displacement in metres
  std::vector<Vec3> albedo_linear;     // linear albedo RGB in [0, 1]
  std::vector<float> roughness;        // linear scalar roughness in [0, 1]
  std::vector<unsigned char> mask;     // pre-dilation: 0=outside, 1=miss, 2=hit
  BakeDiagnostics diagnostics;
};

struct BakeExportReport {
  std::string directory;
  std::string normal_file;
  std::string displacement_json_file;
  std::string displacement_pfm_file;
  std::string albedo_file;
  std::string roughness_file;
  std::string mask_file;
  std::string manifest_file;
  std::vector<std::string> unsupported_scene_v1_channels;
};

struct SceneAttachmentReport {
  Scene scene;
  std::vector<std::string> attached_channels;
  std::vector<std::string> unsupported_scene_v1_channels;
};

struct WeightMorphTransferOptions {
  double max_correspondence_distance_m{0.025};
  double max_allowed_weight_truncation_loss{0.05};
  double weight_normalization_tolerance{1e-5};
  bool restrict_to_compatible_regions{true};
  bool allow_closest_point_fallback{true};
  bool reject_on_correspondence_miss{true};
};

struct WeightTransferReport {
  std::size_t source_vertices{};
  std::size_t target_vertices{};
  std::size_t exact_provenance_vertices{};
  std::size_t interpolated_vertices{};
  std::size_t failed_vertices{};
  std::size_t vertices_with_truncated_joints{};
  double max_dropped_weight_per_vertex{};
  double mean_dropped_weight{};
  double max_weight_sum_deviation{};
  double max_correspondence_distance_m{};

  bool valid() const noexcept;
};

struct MorphTargetLossSummary {
  std::size_t target_index{};
  bool has_positions{false};
  bool has_normals{false};
  double source_rms_pos_m{};
  double target_rms_pos_m{};
  double max_source_delta_m{};
  double max_target_delta_m{};
  double active_coverage_ratio{};
};

struct MorphTransferReport {
  std::size_t target_count{};
  std::size_t failed_vertices{};
  double max_correspondence_distance_m{};
  std::vector<MorphTargetLossSummary> per_target;

  bool valid() const noexcept;
};

struct TransferredRigData {
  SkinBinding skin_binding;
  MeshMorph mesh_morph;
  WeightTransferReport weight_report;
  MorphTransferReport morph_report;
  SurfaceCorrespondence correspondence;
};

// Build deterministic BVH-accelerated closest-surface correspondence from low
// vertices onto high surface triangles with optional semantic-region filtering.
SurfaceCorrespondence build_correspondence(
    const Mesh& low,
    const HighSurfaceSource& high,
    std::span<const character_anatomy::SemanticRegion> low_vertex_regions = {},
    const CorrespondenceOptions& = {});

// Bake normal, displacement, albedo, and roughness maps from high onto UV-mapped
// low mesh with explicit error diagnostics and UV seam gutter dilation.
CharacterBakeResult bake_character_maps(
    const Mesh& low,
    const HighSurfaceSource& high,
    std::span<const character_anatomy::SemanticRegion> low_vertex_regions = {},
    std::span<const character_anatomy::SemanticRegion> low_triangle_regions = {},
    std::span<const character_topology::ExplicitSeamEdge> explicit_seams = {},
    std::span<const std::uint32_t> split_to_canonical = {},
    const BakeOptions& = {});

CharacterBakeResult bake_character_maps(
    const character_topology::CharacterTopologyAsset& low_asset,
    const HighSurfaceSource& high,
    const BakeOptions& = {});

// Write linear normal.ppm, sRGB albedo.ppm, linear roughness.pgm,
// displacement_m.json, displacement.pfm, mask.pgm, and bake_manifest.json
// into a new directory (no-clobber). The manifest is written last; a write
// error can leave a partial folder without a manifest.
BakeExportReport export_bake_bundle(
    const std::filesystem::path& new_dir,
    const CharacterBakeResult&,
    unsigned ppm_maxval = 255);

// Attach supported v1 Material texture channels (base_color_texture,
// normal_texture) onto a Scene derived from low_asset and explicitly disclose
// unsupported v1 schema channels (per-texel roughness and displacement maps).
SceneAttachmentReport attach_baked_textures_to_scene(
    const character_topology::CharacterTopologyAsset& low_asset,
    const BakeExportReport& bundle,
    const CharacterBakeResult& bake,
    const std::string& texture_rel_prefix = {},
    std::size_t skin_material_index = 0);

// Transfer per-vertex skin weights (<=4 influences, normalized within tol)
// using exact provenance when available or BVH barycentric correspondence,
// measuring and rejecting excessive >4-joint truncation or distance loss.
SkinBinding transfer_skin_weights(
    const Mesh& source_mesh,
    const SkinBinding& source_binding,
    const Mesh& target_mesh,
    std::span<const std::uint32_t> target_to_source_canonical = {},
    std::span<const character_anatomy::SemanticRegion> source_vertex_regions = {},
    std::span<const character_anatomy::SemanticRegion> target_vertex_regions = {},
    const WeightMorphTransferOptions& = {},
    WeightTransferReport* report_out = nullptr);

// Transfer per-vertex morph position/normal deltas using exact provenance or
// BVH barycentric correspondence, measuring coverage and rejecting loss.
MeshMorph transfer_morph_targets(
    const Mesh& source_mesh,
    const MeshMorph& source_morph,
    const Mesh& target_mesh,
    std::span<const std::uint32_t> target_to_source_canonical = {},
    std::span<const character_anatomy::SemanticRegion> source_vertex_regions = {},
    std::span<const character_anatomy::SemanticRegion> target_vertex_regions = {},
    const WeightMorphTransferOptions& = {},
    MorphTransferReport* report_out = nullptr);

// Transfer mesh + SkinBinding + MeshMorph inside a P3 AnimatedAsset and validate
// the resulting asset via meshyni::validate_asset.
AnimatedAsset transfer_animated_asset(
    const AnimatedAsset& source_asset,
    std::size_t mesh_index,
    const Mesh& target_mesh,
    std::span<const std::uint32_t> target_to_source_canonical = {},
    std::span<const character_anatomy::SemanticRegion> source_vertex_regions = {},
    std::span<const character_anatomy::SemanticRegion> target_vertex_regions = {},
    const WeightMorphTransferOptions& = {},
    TransferredRigData* rig_data_out = nullptr);

std::string bake_result_to_json_string(const CharacterBakeResult&);

// Bounded JSON contract ("meshyni.character_bake.v1" -> "meshyni.character_bake.report.v1").
std::string bake_character_document(std::string_view json);

} // namespace meshyni::character_bake
