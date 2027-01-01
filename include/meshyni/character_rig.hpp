#pragma once
#include "meshyni/character_anatomy.hpp"
#include "meshyni/facial_pose.hpp"
#include "meshyni/physics_cloth.hpp"
#include "meshyni/rig.hpp"
#include <filesystem>
#include <map>
#include <span>
namespace meshyni::character_rig {
// Named world-space landmark-derived controls (metres); rest rotation is
// identity. A named FK channel is a bounded hinge, not a general
// ball-and-socket joint.
struct Joint {
  std::string name;
  int parent{-1};
  std::size_t node{}, mirror{};
  Vec3 bind{}, axis{1, 0, 0};
  double min_rad{}, max_rad{};
};
struct Settings {
  std::map<std::string, Vec3> placement;
  std::map<std::string, std::array<double, 2>> limits_rad;
  bool facial_shapes{true};
};
struct Rig {
  AnimatedAsset asset;
  std::vector<Joint> joints;
  std::map<std::string, std::size_t> slots, shapes;
  double stature_m{};
  std::size_t body_node{};
  // Native endpoint solver diagnostics (including lid gaps and globe
  // clearance).
  std::map<std::string, facial::Report> face_reports;
};
Rig build(const character_anatomy::CharacterMesh &, const Settings & = {});
void set_fk(const Rig &, Pose &, const std::string &joint, double radians);
double get_fk(const Rig &, const Pose &, const std::string &joint);
void set_shape(const Rig &, Pose &, const std::string &, double weight);
// Constrained CCD using the actual semantic hinges, measured post-solve
// residual.
IKResult aim(const Rig &, Pose &, const std::vector<std::string> &chain,
             Vec3 target, unsigned iterations = 24, double tolerance_m = .001);
// Same-template semantic retarget only, Root translation scales by stature.
// Imported or differently-oriented skeletons must be explicitly mapped
// elsewhere.
Pose retarget(const Rig &source, const Pose &, const Rig &destination);
struct Frame {
  double seconds;
  Pose pose;
};
Clip record_clip(const Rig &, const std::vector<Frame> &, std::string name);
struct Probe {
  std::size_t triangles{}, degenerate{}, different_orientation{};
  double p95_stretch{1}, max_stretch{1}, min_area_ratio{1};
};
// Compare face geometric normals to transported vertex normals, not original
// world normals: a correctly rotated triangle is not an inversion.
Probe inspect_deformation(const Mesh &rest, const Mesh &posed);
// Pin selected cloth particles to posed surface points and simulate against the
// posed closed body. Inputs are world-space; original cloth or body is not
// edited.
struct Pin {
  std::size_t particle;
  std::uint32_t triangle;
  std::array<double, 3> bary;
  double offset_m{};
};
physics::cloth::ClothDiagnostics
step_garment(physics::cloth::ClothState &, const Mesh &posed_body,
             std::span<const Pin>, const physics::cloth::SolverConfig & = {});
// Supported subset: one primitive per uniquely instantiated mesh node; TRS,
// skin/joints/weights/inverse bind, morphs, animation and constant PBR. Reject
// unsupported textured/optical or differently instanced data rather than drop
// it. Never overwrite an existing file. Schema does not carry Meshyni authoring
// controls.
void write_glb(const AnimatedAsset &, const std::filesystem::path &);
// Adds editable ordered targetNames for the user-facing rig export.
void write_glb(const Rig &, const std::filesystem::path &);
} // namespace meshyni::character_rig
