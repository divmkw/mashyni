#pragma once
#include "meshyni/scene.hpp"
#include <filesystem>
#include <array>
#include <vector>
#include <string>
namespace meshyni {
// All skinning is evaluated in RH Y-up meters. Node indexes refer to rest Scene.
// Quaternions are xyzw. Static Scene/P1 serialization stays version 1 unchanged.
struct Transform {
  Vec3 translation{};
  Vec4 rotation{0,0,0,1};
  Vec3 scale{1,1,1};
};
struct Skin {
  std::string name;
  std::vector<std::size_t> joints;          // Scene node indices
  std::vector<Mat4> inverse_bind;           // same size and ordering as joints
};
struct Influence {
  std::array<std::uint32_t,4> joints{};     // skin-local joint slots
  std::array<double,4> weights{};           // nonnegative, sum to one
};
struct SkinBinding {
  std::size_t node{},mesh{},skin{};         // one binding for each skinned primitive instance
  std::vector<Influence> vertices;          // same count as source mesh vertices
};
struct MorphTarget {
  std::vector<Vec3> positions;             // per-vertex deltas (empty means zero)
  std::vector<Vec3> normals;
};
struct MeshMorph {
  std::size_t mesh{};
  std::vector<MorphTarget> targets;
  std::vector<double> default_weights;     // length targets.size()
};
enum class ChannelPath { Translation, Rotation, Scale, Weights };
enum class Interpolation { Step, Linear, CubicSpline };
struct AnimChannel {
  std::size_t node{};
  ChannelPath path{ChannelPath::Translation};
  Interpolation interpolation{Interpolation::Linear};
  std::size_t components{3};               // T/S=3,R=4, W=target count
  std::vector<double> times;                // strictly increasing, seconds
  std::vector<double> values;               // flat; CUBICSPLINE in/value/out triples per key
};
struct Clip {
  std::string name;
  double duration{};
  std::vector<AnimChannel> channels;
};
struct AnimatedAsset {
  Scene scene;
  std::vector<Transform> rest_trs;         // exactly one per node (TRS-decomposed affine)
  std::vector<Skin> skins;
  std::vector<SkinBinding> bindings;
  std::vector<MeshMorph> morphs;
  std::vector<std::vector<double>> node_morph_weights; // size nodes; empty if no morph
  std::vector<Clip> clips;
};
struct Pose {
  std::vector<Transform> local;
  std::vector<std::vector<double>> morph_weights;    // per node
};
struct IKSettings { unsigned iterations{24}; double tolerance{0.001}; double max_joint_angle_degrees{170}; };
struct IKResult { bool reached{}; unsigned iterations{}; double error{}; };
struct DeformationReport {
  std::size_t vertices{}, triangles{}, degenerate_triangles{}, flagged_edges{};
  double max_edge_stretch{}, max_displacement{};
};
Vec4 quat_normalized(Vec4);
Vec4 quat_mul(Vec4,Vec4);
Vec4 quat_conjugate(Vec4);
Vec4 quat_slerp(Vec4,Vec4,double);
Vec4 quat_axis_angle(Vec3,double radians);
Vec3 quat_rotate(Vec4,Vec3);
Mat4 trs_matrix(const Transform&);
Transform decompose_trs(const Mat4&);
Mat4 inverse_affine(const Mat4&);
void validate_asset(const AnimatedAsset&);
void validate_pose(const AnimatedAsset&,const Pose&);
Pose rest_pose(const AnimatedAsset&);
std::vector<Mat4> pose_world(const AnimatedAsset&,const Pose&);
Pose sample_clip(const AnimatedAsset&,std::size_t clip,double seconds,bool loop=false);
Scene bake_pose(const AnimatedAsset&,const Pose&);
DeformationReport deformation_report(const AnimatedAsset&,const Scene& baked,double stretch_limit=2.5);
IKResult solve_ik(const AnimatedAsset&,Pose&,const std::vector<std::size_t>& chain,Vec3 target,const IKSettings& = {});
AnimatedAsset import_animated_gltf(const std::filesystem::path&);
} // namespace meshyni
