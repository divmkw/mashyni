#pragma once
#include "meshyni/character_anatomy.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/sculpt.hpp"
#include "meshyni/surface_detail.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace meshyni::character_topology {

// Explicit anatomical and topological UV seam categories.
// UV seams must remain explicit so mesh welding recovers a closed manifold.
enum class SeamKind : std::uint8_t {
  PosteriorMidline = 0,
  NeckCollar,
  TorsoLateral,
  ShoulderRing,
  HipRing,
  ArmMedial,
  LegMedial,
  WristRing,
  AnkleRing,
  HandPerimeter,
  FootPerimeter,
  EarBoundary,
  EyePosteriorMeridian,
  TopologicalCut
};

enum class LodTier : std::uint8_t { High = 0, Medium = 1, Low = 2, Preview = 3 };

std::string_view seam_kind_name(SeamKind) noexcept;
std::string_view lod_tier_name(LodTier) noexcept;

struct ExplicitSeamEdge {
  std::uint32_t canonical_v0{};
  std::uint32_t canonical_v1{};
  SeamKind kind{SeamKind::TopologicalCut};
};

struct UVChartInfo {
  std::string name;
  std::vector<character_anatomy::SemanticRegion> regions;
  std::uint32_t vertex_count{};
  std::uint32_t triangle_count{};
  double surface_area_m2{};
  double uv_area{};
  double density_weight{1.0};
  std::array<double, 4> uv_bounds{}; // {u_min, v_min, u_max, v_max} in [0, 1]
  double mean_conformal_ratio{1.0};
  double p95_stretch{1.0};
};

// Full structural, seam-awareness, zero-area, normal, globe-clearance, and
// optional BVH-accelerated self-intersection diagnostic report.
struct CharacterTopologyReport {
  bool finite{false};
  bool closed_oriented{false};
  bool welded_closed_oriented{false};
  std::size_t vertices{};
  std::size_t canonical_vertices{};
  std::size_t triangles{};
  std::size_t components{};
  std::size_t welded_components{};
  std::size_t boundary_edges{};
  std::size_t welded_boundary_edges{};
  std::size_t unintended_boundary_edges{};
  std::size_t seam_edge_count{};
  double seam_length_m{};
  std::size_t seam_position_mismatches{};
  std::size_t nonmanifold_edges{};
  std::size_t nonmanifold_vertices{};
  std::size_t degenerate_faces{};
  std::size_t duplicate_faces{};
  std::size_t winding_conflicts{};
  std::size_t unused_vertices{};
  std::size_t bad_normals{};
  std::size_t zero_area_faces{};
  double min_triangle_area_m2{};
  double max_aspect_ratio{};
  std::size_t outward_normal_conflicts{};
  double signed_volume_m3{};
  std::optional<std::size_t> self_intersections;
  std::size_t intersection_comparisons{};
  std::array<double, 2> min_globe_clearance_m{};
  double min_foot_y_m{};
  std::size_t split_margin_vertices{};
  bool supports_p36_facial_rig{false};

  bool valid() const noexcept;
};

struct QuadFace {
  std::array<std::uint32_t, 4> v{};
  character_anatomy::SemanticRegion region{character_anatomy::SemanticRegion::Cranium};
};

struct TriFace {
  std::array<std::uint32_t, 3> v{};
  character_anatomy::SemanticRegion region{character_anatomy::SemanticRegion::Cranium};
};

// Structured quad-dominant control topology recovered from regular character
// surface rings, keeping genuine pole and transition fans as explicit triangles.
// NOTE: This is NOT arbitrary unstructured polygon-soup quad retopology.
struct HybridControlMesh {
  std::string name;
  std::vector<Vertex> vertices;
  std::vector<character_anatomy::SemanticRegion> vertex_regions;
  std::vector<QuadFace> quads;
  std::vector<TriFace> triangles;
  std::vector<ExplicitSeamEdge> explicit_seams;
  std::size_t total_input_triangles{};
  std::size_t nonplanar_or_twisted_quads{};
  double quad_area_fraction{};
  std::string limitation_note;

  double quad_face_fraction() const noexcept;
};

struct DeformationZoneReport {
  std::string zone_name;
  std::string loop_name;
  std::size_t loop_vertex_count{};
  bool loop_closed{false};
  bool loop_unsplit{false};
  bool quad_ring_present{false};
  double min_edge_length_m{};
  double max_edge_length_m{};
};

struct DeformationTopologyReport {
  bool all_required_zones_ready{false};
  double quad_face_fraction{};
  std::vector<DeformationZoneReport> zones;
  std::vector<std::string> issues;
};

// Top-left UV origin convention matching Meshyni rt_texture and surface_detail.
struct CharacterUvReport {
  unsigned resolution{};
  std::size_t triangles{};
  std::size_t charts{};
  std::size_t flipped{};
  std::size_t degenerate{};
  std::size_t outside{};
  std::size_t overlapping_pairs{};
  double summed_uv_area{};
  double uv_coverage_fraction{};
  double min_texels_per_m{};
  double p50_texels_per_m{};
  double max_texels_per_m{};
  double mean_stretch{1.0};
  double p95_stretch{1.0};
  std::size_t seam_split_vertices{};
  std::size_t protected_margin_splits{};
  std::vector<UVChartInfo> per_chart;

  bool valid() const noexcept;
};

struct UvUnwrapOptions {
  unsigned resolution{1024}; // [64, 4096]
  unsigned padding_px{4};    // [1, 32]
  bool uniform_texel_density{false};
  double face_density_boost{1.45}; // [1.0, 3.0] when uniform_texel_density == false
  double hand_density_boost{1.20}; // [1.0, 2.5] when uniform_texel_density == false
  unsigned relax_iterations{16};   // [0, 64] flip-guarded area/conformal relaxation
  bool separate_ear_islands{false};
  bool unwrap_eyes{true};
};

// Complete UV-mapped, seam-tracked character asset ready for 3.8C bake, 3.8D
// materials/groom, and 3.8E rigging/expressions.
struct CharacterTopologyAsset {
  character_anatomy::CharacterMesh character;
  std::vector<std::uint32_t> split_to_canonical;
  std::vector<std::uint32_t> canonical_to_primary_split;
  std::vector<std::uint32_t> source_canonical_map;
  std::vector<ExplicitSeamEdge> explicit_seams;
  std::vector<std::uint32_t> triangle_chart_ids;
  CharacterUvReport skin_uv_report;
  std::array<CharacterUvReport, 2> eye_uv_reports{};
  CharacterTopologyReport topology_report;
  DeformationTopologyReport deformation_report;
  double max_decimation_error_m{0.0};
};

struct LodSpec {
  LodTier tier{LodTier::Medium};
  double target_triangle_ratio{1.0}; // (0.0, 1.0]
  std::size_t min_triangles{1500};
  bool protect_margins_and_landmarks{true};
  bool protect_region_boundaries{true};
  bool protect_joint_loops{true};
  bool protect_uv_seams{true};
  double max_geometric_error_m{0.015};
  double min_globe_clearance_m{0.0002};
};

struct CharacterLodLevel {
  LodTier tier{LodTier::Medium};
  CharacterTopologyAsset asset;
  double reduction_ratio{1.0};
  double max_qem_error_m{0.0};
  // Maps each canonical vertex in this LOD back to its surviving canonical
  // vertex in the source asset from which this LOD was derived.
  std::vector<std::uint32_t> lod_to_source_canonical;
  bool supports_p36_facial_rig{false};
};

struct CharacterLodSet {
  std::vector<CharacterLodLevel> levels;
  std::vector<std::string> warnings;
};

struct GenericUvResult {
  Mesh mesh;
  std::vector<std::uint32_t> split_to_canonical;
  std::vector<ExplicitSeamEdge> explicit_seams;
  std::vector<std::uint32_t> triangle_chart_ids;
  CharacterUvReport uv_report;
};

// Analyze a character mesh with optional UV-seam provenance and optional
// BVH-accelerated self-intersection scan.
CharacterTopologyReport analyze_character_topology(
    const character_anatomy::CharacterMesh&,
    std::span<const std::uint32_t> split_to_canonical = {},
    std::span<const ExplicitSeamEdge> explicit_seams = {},
    bool check_self_intersections = false,
    std::size_t intersection_budget = 60000000);

// Inspect UVs over [0, 1]^2 (supports meshes up to 500k triangles and
// resolutions [1, 4096]; rejects flips, degenerates, out-of-bounds, overlaps).
CharacterUvReport inspect_character_uvs(
    const Mesh&,
    unsigned resolution,
    std::span<const std::uint32_t> triangle_chart_ids = {},
    std::span<const std::uint32_t> split_to_canonical = {},
    std::span<const std::uint32_t> protected_margin_vertices = {});

// Recover curved deformation-aware quad-dominant loops from structured
// anatomical surface strips while keeping pole/zipper fans as explicit triangles.
HybridControlMesh extract_quad_dominant_topology(
    const character_anatomy::CharacterMesh&,
    std::span<const ExplicitSeamEdge> explicit_seams = {});

// Verify deformation loop closure, seam isolation, and quad presence across
// eyes, mouth, neck, shoulders, elbows, wrists, fingers, hips, knees, ankles.
DeformationTopologyReport assess_deformation_topology(
    const character_anatomy::CharacterMesh&,
    std::span<const std::uint32_t> split_to_canonical = {},
    std::span<const ExplicitSeamEdge> explicit_seams = {});

// Perform anatomical disk decomposition, hidden/posterior seam cutting,
// flip-free Tutte/Mean-Value UV unwrapping, skyline packing, and full audit.
CharacterTopologyAsset unwrap_character_uvs(
    const character_anatomy::CharacterMesh&,
    const UvUnwrapOptions& = {});

// Anatomy-guarded QEM edge-collapse decimation preserving manifoldness,
// outward winding, protected eyelid/lip margins, UV seams, and landmarks.
CharacterTopologyAsset decimate_character_lod(
    const CharacterTopologyAsset& source,
    const LodSpec& spec);

// Build High (res=2 when available), Medium (res=1), Low (~0.35x), Preview (~0.15x)
// LOD hierarchy from an immutable CharacterDocument revision without mutating it.
CharacterLodSet build_character_lod_hierarchy(
    const character_anatomy::CharacterDocument& doc,
    std::uint64_t revision_id,
    const UvUnwrapOptions& uv_opts = {},
    bool include_high_res2 = true);

// Build Medium/Low/Preview LOD hierarchy directly from an existing CharacterMesh.
CharacterLodSet build_character_lod_hierarchy(
    const character_anatomy::CharacterMesh& base_mesh,
    const UvUnwrapOptions& uv_opts = {});

// Unwrap any valid orientable manifold triangle mesh into flip-free,
// overlap-free disk charts using Tree-Cotree fallback seams + Floater MVC.
GenericUvResult unwrap_manifold_mesh_uvs(
    const Mesh&,
    const UvUnwrapOptions& = {});

// Decimate a valid manifold mesh preserving link-condition, winding, and UV seams.
Mesh decimate_manifold_mesh(
    const Mesh&,
    double target_triangle_ratio,
    bool protect_uv_seams = true,
    std::span<const std::uint32_t> protected_vertices = {});

std::string topology_report_to_json_string(const CharacterTopologyAsset&);
std::string lod_set_summary_to_json_string(const CharacterLodSet&);

// Bounded JSON contract ("meshyni.character_topology.v1" -> "meshyni.character_topology.report.v1").
// Pure native solver without arbitrary shell or network access.
std::string retopologize_character_document(std::string_view json);

} // namespace meshyni::character_topology
