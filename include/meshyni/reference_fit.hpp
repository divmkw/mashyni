#pragma once
#include "meshyni/scene.hpp"
#include <optional>
#include <vector>

namespace meshyni::ref {
// Pixel origin: upper left, first sample centre (0.5,0.5). World units: metres.
// Calibrated intrinsics override Camera::fov_y_degrees. Distortion must be removed first.
enum class Projection { perspective, orthographic };
struct CalibratedCamera {
    Camera pose{};
    Projection projection{Projection::perspective};
    int width{640}, height{480};
    double fx{500}, fy{500}, cx{320}, cy{240}; // pixels (perspective), pixels/metre (ortho)
    double near_m{0.001}, far_m{1000};
};
struct Similarity { double scale{1}; Vec3 translation{}; };
Vec3 apply(const Similarity&, Vec3 point);
struct Projected { Vec2 pixel; double depth_m{}; };
std::optional<Projected> project(const CalibratedCamera&, Vec3 world); // null outside clipping slabs; not viewport-clipped.
struct Observation { std::size_t point{}, camera{}; Vec2 pixel{}; double weight{1}; bool held_out{}; };
struct Residual {
    std::size_t point{}, camera{}; bool held_out{};
    std::optional<double> pixels, plane_mm; // latter is transverse at predicted depth, NOT 3D error.
};
struct Errors { std::size_t used{}, excluded{}; double weight_sum{}, rms_px{}; }; // used==0: RMS is NaN
struct Measurement { std::vector<Residual> per_observation; Errors training, held_out; };
Measurement measure_landmarks(const std::vector<Vec3>&, const std::vector<CalibratedCamera>&,
                              const std::vector<Observation>&, const Similarity&);
struct FitOptions {
    Similarity initial{};
    double min_scale{0.1}, max_scale{10};
    Vec3 min_translation{-10,-10,-10}, max_translation{10,10,10};
    unsigned max_iterations{24};
};
struct FitResult { Similarity transform; Measurement errors; unsigned iterations{}; bool converged{}; };
// Fixed orientation. Uses training pixels only for its objective; a camera may not be both a train and a held-out camera.
// A zero weight marks an uncertain/occluded observation. Rank-deficient or initially clipped training data are rejected.
FitResult fit_similarity(const std::vector<Vec3>&, const std::vector<CalibratedCamera>&,
                         const std::vector<Observation>&, const FitOptions& options = {});
// A nondestructive, one-channel authored deformation: vertex[i] + coefficient * delta_m[i].
// Fixed known world frame. This is not free-form reconstruction, automatic correspondence, or rig transfer.
struct ShapeOptions { double initial{0}, minimum{-1}, maximum{1}; unsigned max_iterations{24}; };
struct ShapeFit { double coefficient{}; std::vector<Vec3> positions; Measurement errors; unsigned iterations{}; bool converged{}; };
ShapeFit fit_shape(const std::vector<Vec3>& base, const std::vector<Vec3>& delta_m,
                   const std::vector<CalibratedCamera>&, const std::vector<Observation>&,
                   const ShapeOptions& options = {});
struct Mask { int width{}, height{}; std::vector<std::uint8_t> pixels; }; // 0=background, nonzero=foreground
Mask rasterize_silhouette(const Mesh&, const CalibratedCamera&, const Similarity& = {});
std::optional<double> silhouette_iou(const Mask&, const Mask&); // no score when both silhouettes empty
// Exact unsigned closest-triangle distance per query point in mm; metric geometry / known rigid frame required.
// Not a bidirectional mesh metric. Slow reference oracle for small fixtures; input/work bounds enforced.
std::vector<double> point_surface_mm(const std::vector<Vec3>& queries_world_m, const Mesh&, const Similarity& = {});
} // namespace meshyni::ref
