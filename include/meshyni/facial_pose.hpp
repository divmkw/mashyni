#pragma once
#include "meshyni/rig.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace meshyni::face_anatomy { struct Head; }
namespace meshyni::facial {
// Object-local RH, metres, +Y up, anterior +Z. Left = subject's left (+X).
struct MarginPair { std::uint32_t upper, lower; };
struct Socket {
  Vec3 center{}; double radius{};
  // Both margins go from -X to +X; omit shared canthi. No duplicated indices.
  std::vector<MarginPair> lids;
  // Optional explicit skin triangle ordinals, NOT vertex indices. A globe
  // collision is tested over these triangles in addition to both margin polylines.
  std::vector<std::uint32_t> skin_triangles;
  // Optional full concentric patch correspondence, front support -> margin
  // and margin -> deep socket. Equal-size cyclic rings; last anterior ring
  // equals first posterior. Prefer this over a generic angular field when
  // supplied by procedural anatomy. Interior vertices may not be repeated.
  std::vector<std::vector<std::uint32_t>> anterior_rings,posterior_rings;
  bool angular_corrective{}; // tangent-space sweep for concentric anatomical socket layers
};
struct Rig {
  std::array<Socket,2> eyes; // anatomical left, right
  std::vector<MarginPair> lips; // follows same ordering
  Vec3 jaw_pivot{};
  std::vector<double> jaw_weights; // vertex count; [0,1]
  std::vector<Vec3> smile_deltas; // full-smile positional deltas in metres
};
struct Controls {
  double blink_left{}, blink_right{}, jaw_open{}, smile{}; // [0,1]
  double look{}; // [-1,1], positive = up; rotates both actual eye meshes about X
};
struct Limits {
  double jaw_angle_rad{0.30}, gaze_angle_rad{0.30}, lid_contact_gap{0.00020};
  double upper_travel_share{0.59}; // upper margin accounts for most blink travel
  double globe_skin_offset{0.00018}; // margins only, not thickness of real cornea
  double clearance_tolerance{0.00015}, max_edge_ratio{3.0};
  unsigned lid_diffusion_iterations{5}; // attenuated displacement to connected neighbours
};
struct Report {
  bool topology_preserved{}, finite{};
  std::size_t degenerate_triangles{}, flipped_triangles{}, extreme_edges{}, bad_normals{};
  std::array<double,2> min_globe_clearance{}, min_lid_gap{}, max_lid_gap{};
  double min_lip_gap{}, max_lip_gap{}, worst_edge_ratio{1};
  bool passed{};
};
struct Result { Mesh skin; std::array<Mesh,2> eye_meshes; Report diagnostics; };
// Invalid authoring or out-of-range controls throw std::invalid_argument. Valid
// inputs can still produce diagnostics.passed=false: never drop that result.
Result evaluate(const Mesh&,const std::array<Mesh,2>& eye_meshes,const Rig&,Controls,const Limits& = {});
Report assess(const Mesh& rest,const Mesh& posed,const Rig&,const Limits& = {});
// Adapter for the original P3.6B template with named upper/lower lids and lips.
Rig make_template_rig(const meshyni::face_anatomy::Head&);
Scene demo_scene(const meshyni::face_anatomy::Head&,Controls,Report* output=nullptr,const Limits& = {});
MorphTarget export_morph(const Mesh& rest,const Mesh& posed);
}
