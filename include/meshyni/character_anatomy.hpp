#pragma once
#include "meshyni/face_anatomy.hpp"
#include "meshyni/scene.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace meshyni::character_anatomy {

// Right-handed Y-up coordinates in metres, +Z anterior, +X anatomical left.
// Feet plantar surface rests at y = 0.0 in canonical neutral pose.
enum class NeutralPose : std::uint8_t { APose = 0, TPose = 1 };

enum class SemanticRegion : std::uint16_t {
  Cranium = 0,
  FaceFront,
  Forehead,
  BrowLeft,
  BrowRight,
  EyeSocketLeft,
  EyeSocketRight,
  EyelidUpperLeft,
  EyelidLowerLeft,
  EyelidUpperRight,
  EyelidLowerRight,
  Nose,
  NostrilLeft,
  NostrilRight,
  CheekLeft,
  CheekRight,
  LipUpper,
  LipLower,
  MouthCavity,
  JawChin,
  EarLeft,
  EarRight,
  Neck,
  NeckBridge,
  ShoulderLeft,
  ShoulderRight,
  TorsoUpper,
  TorsoMid,
  Pelvis,
  ArmUpperLeft,
  ArmUpperRight,
  ElbowLeft,
  ElbowRight,
  ForearmLeft,
  ForearmRight,
  WristLeft,
  WristRight,
  HandPalmLeft,
  HandPalmRight,
  FingersLeft,
  FingersRight,
  ThighLeft,
  ThighRight,
  KneeLeft,
  KneeRight,
  ShinLeft,
  ShinRight,
  AnkleLeft,
  AnkleRight,
  FootLeft,
  FootRight,
  ToesLeft,
  ToesRight,
  Count
};

inline constexpr std::size_t semantic_region_count =
    static_cast<std::size_t>(SemanticRegion::Count);

std::string_view region_name(SemanticRegion) noexcept;
std::optional<SemanticRegion> parse_region_name(std::string_view) noexcept;
bool is_head_region(SemanticRegion) noexcept;
std::optional<SemanticRegion> mirrored_region(SemanticRegion) noexcept;

struct AsymmetryParameters {
  double shoulder_tilt_m{0.0};  // [-0.015, 0.015] + raises left shoulder relative to right
  double nose_lateral_m{0.0};   // [-0.004, 0.004] + shifts nose bridge/tip toward +X
  double brow_asymmetry_m{0.0}; // [-0.004, 0.004] + raises left brow arch relative to right
  double cheek_asymmetry_m{0.0};// [-0.005, 0.005] + fuller left zygomatic cheek
  double hip_shift_m{0.0};      // [-0.012, 0.012] + shifts pelvis lateral balance toward +X
};

struct Proportions {
  unsigned resolution{1};                 // 1 or 2; topology is invariant per (resolution, pose)
  NeutralPose pose{NeutralPose::APose};
  double stature_m{1.72};                 // [1.30, 2.15]
  double head_to_body_ratio{1.0};         // [0.85, 1.20]
  double shoulder_width{1.0};             // [0.80, 1.25]
  double chest_depth{1.0};                // [0.80, 1.25]
  double waist_width{1.0};                // [0.75, 1.30]
  double hip_width{1.0};                  // [0.80, 1.25]
  double arm_length{1.0};                 // [0.85, 1.15]
  double arm_muscularity{1.0};            // [0.75, 1.35]
  double leg_length{1.0};                 // [0.85, 1.15]
  double leg_muscularity{1.0};            // [0.75, 1.35]
  double hand_scale{1.0};                 // [0.85, 1.15]
  double foot_scale{1.0};                 // [0.85, 1.15]
  double spine_lordosis{1.0};             // [0.70, 1.30]
  double head_width{1.0};                 // [0.88, 1.12]
  double nose_projection{1.0};            // [0.75, 1.25]
  double ear_relief{1.0};                 // [0.70, 1.30]
  double neck_width{1.0};                 // [0.80, 1.20]
  AsymmetryParameters asymmetry{};
};

struct AnatomicalLandmark {
  std::string name;
  std::uint32_t vertex_index{};
  SemanticRegion region{SemanticRegion::Cranium};
  bool paired{false};
  std::string mirror_name;
};

struct CharacterMesh {
  Mesh skin;
  std::array<Mesh, 2> eyes; // anatomical left (0), right (1)
  std::array<Vec3, 2> eye_centers{};
  double eye_radius{};
  Proportions proportions{};
  std::vector<SemanticRegion> vertex_regions;
  std::vector<SemanticRegion> triangle_regions;
  std::map<std::string, std::vector<std::uint32_t>> loops;
  std::map<std::string, AnatomicalLandmark> landmarks;
  std::vector<std::uint32_t> protected_margin_vertices;
};

struct CharacterValidation {
  bool closed_oriented{false};
  bool finite{false};
  std::size_t components{};
  std::size_t boundary_edges{};
  std::size_t nonmanifold_edges{};
  std::size_t nonmanifold_vertices{};
  std::size_t degenerate_faces{};
  std::size_t duplicate_faces{};
  std::size_t winding_conflicts{};
  std::size_t unused_vertices{};
  std::size_t bad_normals{};
  double signed_volume_m3{};
  std::array<double, 2> min_globe_clearance_m{};
  double min_foot_y_m{};
  std::optional<std::size_t> self_intersections;
  bool valid() const noexcept;
};

// Build a connected, closed, outward-oriented, self-intersection-free full
// anatomical humanoid character mesh over P3.6 face_anatomy + neck bridge.
CharacterMesh build_character(const Proportions& params = {});

// Compatibility adapter for P3.6 facial expression & 3.8E rig authoring.
face_anatomy::Head extract_head_view(const CharacterMesh&);

// Export a neutral untextured clay + globe scene for inspection or rendering.
Scene to_scene(const CharacterMesh&);

// Validate mesh topology, normals, ocular globe clearance, grounding and
// optional bounded triangle self-intersection scan.
CharacterValidation validate_character(
    const CharacterMesh&,
    bool check_self_intersections = false,
    std::size_t intersection_budget = 120000000);

enum class FalloffKind : std::uint8_t { Smooth = 0, Linear = 1, SharpRidge = 2 };

struct SculptBrushStroke {
  Vec3 center_m{};
  double radius_m{0.05};
  double strength_m{0.005};
  bool mirror_x{false};
  FalloffKind falloff{FalloffKind::Smooth};
  std::optional<SemanticRegion> region_lock;
  bool preserve_eyelid_and_lip_margins{true};
  bool protect_eye_clearance{true};
};

struct SparseDelta {
  std::uint32_t vertex{};
  Vec3 delta_m{};
};

struct SculptLayer {
  std::string id;
  std::string name;
  unsigned authored_resolution{1};
  double weight{1.0};
  bool enabled{true};
  std::vector<SparseDelta> deltas;
};

struct CharacterRevision {
  std::uint64_t revision_id{1};
  std::uint64_t parent_revision_id{0};
  std::string tag;
  Proportions proportions{};
  std::vector<SculptLayer> sculpt_layers;
  std::vector<SparseDelta> fit_offsets; // separate from user sculpt layers
  unsigned fit_offsets_resolution{}; // authored grid; 0 means no fit offsets
};

// Non-destructive revisioned character authoring history.
// Prior revisions and source parameters are strictly immutable.
class CharacterDocument {
public:
  static CharacterDocument create(const Proportions& params = {},
                                  std::string tag = "base");

  std::uint64_t head_revision() const noexcept;
  std::uint64_t revision_count() const noexcept;
  const CharacterRevision& revision(std::uint64_t revision_id) const;
  std::vector<std::uint64_t> revision_lineage(std::uint64_t revision_id) const;

  std::uint64_t add_proportions_revision(std::uint64_t parent_id,
                                         const Proportions& next,
                                         std::string tag);

  std::uint64_t apply_brush_stroke(std::uint64_t parent_id,
                                   std::string layer_id,
                                   std::string layer_name,
                                   const SculptBrushStroke& stroke,
                                   std::string tag = "sculpt_brush");

  std::uint64_t set_layer_state(std::uint64_t parent_id,
                                std::string_view layer_id,
                                double weight,
                                bool enabled,
                                std::string tag = "layer_state");

  // Store calibrated multiview fitting residual displacements without altering
  // existing sculpt layers or historical revisions.
  std::uint64_t apply_fit_offsets(std::uint64_t parent_id,
                                  const std::vector<Vec3>& dense_offsets_m,
                                  std::string tag = "calibrated_fit");

  // Evaluate any historical or current revision into a validated CharacterMesh.
  // Supports multiresolution transfer when sculpt/fit deltas were authored at
  // resolution 1 and evaluated at resolution 2 (or vice versa).
  CharacterMesh evaluate(std::uint64_t revision_id) const;

  std::string to_json_string() const;
  static CharacterDocument from_json_string(std::string_view json);

private:
  std::vector<CharacterRevision> revisions_;
};

std::string proportions_to_json_string(const Proportions&);
Proportions proportions_from_json_string(std::string_view json);

} // namespace meshyni::character_anatomy
