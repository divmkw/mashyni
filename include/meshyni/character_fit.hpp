#pragma once
#include "meshyni/character_anatomy.hpp"
#include "meshyni/face_fit.hpp"
#include "meshyni/reference_fit.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace meshyni::character_fit {

enum class CalibrationKind : std::uint8_t {
  MetricCalibrated = 0,
  WeakPerspective = 1,
  Uncalibrated = 2
};

enum class ConfidenceLevel : std::uint8_t {
  Unobserved = 0,
  Low = 1,
  Medium = 2,
  High = 3
};

std::string_view confidence_name(ConfidenceLevel) noexcept;
std::string_view calibration_name(CalibrationKind) noexcept;

// Reference appearance / color metadata kept strictly separate from geometry.
// Attempting to interpret reference image pixel color as geometric height or
// baked surface displacement is explicitly rejected.
struct ReferenceAppearanceMeta {
  bool has_reference_color{false};
  std::string image_label;
  bool de_lighted{false};
  bool has_baked_scene_lighting{false};
  std::string color_space{"sRGB"};
  bool treat_color_as_geometry{false}; // Must remain false; true throws std::invalid_argument.
};

struct CameraCalibrationMeta {
  CalibrationKind kind{CalibrationKind::MetricCalibrated};
  double scale_uncertainty_fraction{0.0}; // 0 when metric calibrated; >0 when weak/uncalibrated
  double normalization_px{0.0};           // Optional explicit IPD/stature scale in px; 0 = use bbox diagonal
};

struct FitView {
  std::string name;
  ref::CalibratedCamera camera{};
  bool held_out{false};
  CameraCalibrationMeta calibration{};
  std::optional<facefit::PoseSeed> weak_seed;
  std::vector<facefit::PoseAnchor> pose_anchors;
  std::optional<ref::Mask> silhouette;
  std::vector<std::size_t> silhouette_support_vertices; // Empty + auto_select_silhouette_support => grazing rim
  bool auto_select_silhouette_support{false};
  double silhouette_weight{1.0};
  ReferenceAppearanceMeta appearance{};
};

struct LandmarkAnnotation {
  std::string landmark_name; // Optional named landmark from CharacterMesh::landmarks
  std::size_t vertex_index{0};
  std::size_t view_index{0};
  Vec2 pixel{};
  double weight{1.0};
  facefit::Visibility visibility{facefit::Visibility::visible};
  Vec2 contour_normal{}; // Zero = 2D landmark, nonzero = signed tangent-line distance
};

struct ParameterSpec {
  std::string name; // Proportions field name (e.g. "shoulder_width", "head_width", "stature_m", ...)
  std::optional<double> minimum;
  std::optional<double> maximum;
  std::optional<double> prior;
  double prior_strength{0.01};
};

struct FitOptions {
  double huber_px{2.0};
  unsigned max_inner_iterations{48};
  unsigned outer_iterations{2};
  bool fit_global_similarity{false};
  bool allow_local_region_refinement{false};
  double local_region_prior_strength{0.25};
  double local_region_max_offset_m{0.025};
  bool bilateral_symmetry_prior{true};
};

struct FitRequest {
  character_anatomy::Proportions initial_proportions{};
  std::vector<ParameterSpec> active_parameters; // Empty => default core body+head set
  std::vector<facefit::Channel> custom_channels; // Optional additional authored basis channels
  std::vector<FitView> views;
  std::vector<LandmarkAnnotation> annotations;
  FitOptions options{};
};

struct RegionReport {
  character_anatomy::SemanticRegion region{character_anatomy::SemanticRegion::Cranium};
  std::string region_name;
  ConfidenceLevel confidence{ConfidenceLevel::Unobserved};
  bool unobserved_hidden_anatomy{true};
  bool inferred_from_prior_only{true};
  std::string observability_note;

  std::size_t training_visible_landmarks{};
  std::size_t training_uncertain_landmarks{};
  std::size_t training_occluded_landmarks{};
  std::size_t training_silhouette_support{};
  std::size_t distinct_training_views_covering{};
  double jacobian_sensitivity_norm{};

  std::size_t held_out_scored{};
  std::optional<double> held_out_median_px;
  std::optional<double> held_out_p95_px;
  std::optional<double> held_out_median_bbox_fraction;
  std::optional<double> held_out_p95_bbox_fraction;
  std::optional<double> held_out_median_mm; // Populated only when metric scale is known
  std::optional<double> held_out_p95_mm;    // Populated only when metric scale is known

  // Populated strictly by evaluate_synthetic_surface_residuals; always nullopt for real photos.
  std::optional<double> synthetic_surface_p50_mm;
  std::optional<double> synthetic_surface_p95_mm;
  std::optional<double> synthetic_surface_max_mm;
  std::optional<double> synthetic_surface_p95_bbox_fraction;
};

struct ViewResidualReport {
  std::string name;
  bool held_out{false};
  CalibrationKind calibration_kind{CalibrationKind::MetricCalibrated};
  bool metric_scale_known{true};
  double scale_uncertainty_fraction{0.0};
  std::string camera_method;
  double bbox_diagonal_m{};
  double bbox_diagonal_px{};

  std::size_t visible{};
  std::size_t uncertain{};
  std::size_t occluded{};
  std::size_t scored{};
  std::size_t excluded{};
  std::size_t clipped{};
  std::size_t outliers{};

  std::optional<double> median_px;
  std::optional<double> p90_px;
  std::optional<double> p95_px;
  std::optional<double> rms_px;
  std::optional<double> median_bbox_fraction;
  std::optional<double> p95_bbox_fraction;
  std::optional<double> median_mm; // Populated only when metric_scale_known == true
  std::optional<double> p95_mm;    // Populated only when metric_scale_known == true

  std::optional<double> silhouette_iou_before;
  std::optional<double> silhouette_iou_after;
  std::size_t mask_contour_scored{};
  std::size_t mask_contour_clipped{};
  std::optional<double> mask_contour_mean_px;
};

struct SyntheticSurfaceMetrics {
  double bbox_diagonal_m{};
  double p50_mm{};
  double p95_mm{};
  double max_mm{};
  double p95_bbox_fraction{};
  std::optional<double> observed_high_conf_p95_mm;
  std::optional<double> unobserved_p95_mm;
};

struct FitResult {
  character_anatomy::Proportions fitted_proportions{};
  ref::Similarity global_similarity{};
  character_anatomy::CharacterMesh fitted_character;
  std::vector<Vec3> local_fit_offsets_m; // Residual non-rigid offsets (excluding parametric shape)
  std::vector<double> custom_channel_coefficients;

  unsigned outer_iterations_run{};
  unsigned inner_iterations_last{};
  unsigned data_rank{};
  double data_pivot_ratio{};
  double objective{};
  bool converged{false};
  bool reference_color_isolated{true};

  std::vector<ViewResidualReport> per_view;
  std::vector<RegionReport> per_region; // Ordered by SemanticRegion enum (semantic_region_count entries)
  std::vector<std::optional<double>> annotation_errors_px;
  std::vector<std::string> hygiene_warnings;
  std::optional<SyntheticSurfaceMetrics> synthetic_surface;
};

// Default observable parameter groups for callers.
std::vector<ParameterSpec> default_body_parameters();
std::vector<ParameterSpec> default_head_parameters();
std::vector<ParameterSpec> default_full_parameters();

// Deterministically select grazing-silhouette candidate vertices for a calibrated view.
std::vector<std::size_t> suggest_silhouette_support_vertices(
    const character_anatomy::CharacterMesh&,
    const ref::CalibratedCamera&,
    double grazing_band_abs_dot = 0.24,
    std::size_t max_vertices = 320);

// Execute calibrated multiview character fitting over P3.5/P3.6 reference & facefit solvers.
// Enforces full rank before priors, held-out & occluded isolation, and color/geometry separation.
FitResult fit_character(const FitRequest&);

// Evaluate exact closest-surface 3D deviation in millimetres ONLY against an explicit
// original synthetic ground-truth mesh (updates FitResult::synthetic_surface and per_region).
void evaluate_synthetic_surface_residuals(
    FitResult&,
    const Mesh& synthetic_ground_truth_mesh);

// Store the fit result cleanly as a new non-destructive revision in CharacterDocument.
std::uint64_t record_fit_revision(
    character_anatomy::CharacterDocument&,
    std::uint64_t parent_revision_id,
    const FitResult&,
    std::string tag = "calibrated_fit");

std::string fit_result_to_json_string(const FitResult&);

// Bounded JSON request/response contract ("meshyni.character_fit.v1" -> "meshyni.character_fit.report.v1").
// Pure native solver with no filesystem, network, or shell side effects.
struct DocumentFitResult {
  character_anatomy::Proportions initial_proportions;
  FitResult result;
};
// Same bounded JSON parser and native solver as fit_character_document;
// returns geometry and private editable offsets as typed C++ data.
DocumentFitResult fit_character_from_json_string(std::string_view json);
std::string fit_character_document(std::string_view json);

} // namespace meshyni::character_fit
