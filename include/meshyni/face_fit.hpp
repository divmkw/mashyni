#pragma once
#include "meshyni/reference_fit.hpp"
#include <string>
#include <string_view>
#include <vector>

namespace meshyni::facefit {
// World metres; pixels top-left, second axis down. Shape channels may be
// unilateral. The caller defines correspondences; no face detection or scan
// data is inferred.
struct Channel {
  std::string name;
  std::vector<Vec3> delta_m;
  double initial{}, minimum{-1}, maximum{1}, prior{}, prior_strength{0.01};
};
struct View {
  std::string name;
  ref::CalibratedCamera camera;
  bool held_out{};
  double normalization_px{}; // positive IPD at this image scale; 0 = unknown
};
enum class Visibility { visible, uncertain, occluded };
struct Annotation {
  std::size_t vertex{}, view{};
  Vec2 pixel{};
  double weight{1};
  Visibility visibility{
      Visibility::visible}; // uncertain still requires explicit weight;
                            // occluded not measured
  Vec2 contour_normal{};    // zero = 2D landmark, otherwise signed distance to
                            // annotated tangent line
  std::string feature{};
};
// Optional native mask-fit term. Supply visible semantic contour support
// vertices for this view. The optimizer samples a signed image-space distance
// field; it does not assume a full-head mask matches a partial facial patch.
struct SilhouetteTerm {
  std::size_t view{};
  ref::Mask target;
  std::vector<std::size_t> contour_vertices;
  double weight{1};
};
struct Options {
  double huber_px{2};
  unsigned max_iterations{48};
};
struct ViewStats {
  std::size_t scored{}, clipped{}, excluded{}, outliers{}, visible{},
      uncertain{}, occluded{};
  std::optional<double> median_px, rms_px, p90_px, median_ipd_fraction,
      contour_mean_px;
  std::size_t mask_contour_scored{}, mask_contour_clipped{};
  std::optional<double> mask_contour_mean_px;
};
struct Fit {
  std::vector<double> coefficients;
  std::vector<Vec3> positions;
  std::vector<ViewStats> per_view;
  std::vector<std::optional<double>> absolute_errors_px;
  unsigned iterations{}, data_rank{};
  double data_pivot_ratio{}, objective{};
  bool converged{};
};
// At least two distinct labelled training views with sensitivity to all
// parameters; duplicate/linearly dependent mode columns fail independently of
// regularization.
Fit reconstruct(const std::vector<Vec3> &base_m, const std::vector<Channel> &,
                const std::vector<View> &, const std::vector<Annotation> &,
                const Options & = {},
                const std::vector<SilhouetteTerm> &masks = {});
struct PoseAnchor {
  Vec3 point_m;
  Vec2 pixel;
  double weight{1};
};
struct PoseSeed {
  double rot_x{}, rot_y{},
      rot_z{}; // radians, Rz*Ry*Rx object -> camera basis, depth outward
  double pixels_per_m{1000}, tx_px{}, ty_px{};
};
struct CameraEstimate {
  ref::CalibratedCamera camera;
  PoseSeed pose;
  unsigned iterations{}, rank{};
  bool converged{};
  double median_px{}, rms_px{}, objective{};
};
// Weak perspective: orientation, isotropic pixels/metre and crop translation
// only. Metric scale/depth and focal length are not independently identifiable.
// Depth anchor is conventional.
CameraEstimate estimate_weak_camera(int width, int height,
                                    const std::vector<PoseAnchor> &,
                                    const PoseSeed &, const Options & = {});
// Bounded local v1 JSON request/response, no external files opened. See
// examples/p36_reference/README.md.
std::string fit_document(std::string_view json);
} // namespace meshyni::facefit
