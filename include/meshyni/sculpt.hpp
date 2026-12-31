#pragma once
#include "meshyni/rig.hpp"
#include <span>

namespace meshyni::sculpt {
// Static, indexed, consistently wound manifold surfaces only. Coordinates and
// brush strength in mesh-local metres. Calls produce new geometry, never mutate
// inputs. Tangent frames and external skin/morph bindings are not transferred:
// tangents are rejected here, and asset-level callers must explicitly guard any
// external bindings.
struct Brush {
  Vec3 center{};
  double radius{1}, strength{0.1};
  bool mirror_x{false};
  std::vector<double>
      mask; // per vertex: 0 editable, 1 protected; empty = all editable
};
Mesh brush(const Mesh &, const Brush &);

using Quad = std::array<std::uint32_t, 4>;
struct Crease {
  std::uint32_t a{}, b{};
  double weight{1};
}; // [0,1], persistent
struct QuadCage {
  std::string name;
  std::vector<Vertex> vertices;
  std::vector<Quad> faces;
  std::size_t material{};
  std::vector<Crease> creases;
};
// Recover planar convex quad pairs. UV over either diagonal must be equivalent,
// so this never silently changes a texture map. No global matching guarantee.
QuadCage pair_planar_quads(const Mesh &, double tolerance = 1e-8);
// Asset-level static entry point rejects live external bindings before a
// topology edit.
const Mesh &static_mesh(const AnimatedAsset &, std::size_t mesh_index);
// Restores quad loops without welding, introducing vertices, or switching a
// diagonal. Candidates must remain convex and coplanar (within pose_tolerance
// metres) in every supplied same-topology pose. Weight arrays, normal/position
// morphs, clips and other meshes are copied exactly. Not general-purpose
// edge-flow synthesis; failure if no complete pose-compatible pairing is found.
struct AnimatedQuadResult {
  QuadCage cage;
  AnimatedAsset asset;
};
AnimatedQuadResult
pair_for_animation(const AnimatedAsset &, std::size_t mesh_index,
                   std::span<const Mesh> representative_poses,
                   double rest_tolerance = 1e-8, double pose_tolerance = 1e-4);
// Catmull-Clark; boundary = cubic B-spline, crease weights are persistent.
// UVs: bilinear refinement, never relaxed across edges. Distinct source indices
// are not welded. Normals regenerated on subdivided surface.
QuadCage subdivide(const QuadCage &, unsigned levels = 1);
Mesh triangulate(const QuadCage &);
// Conforming longest-edge threshold refinement; original surface and
// linearly interpolated attributes are preserved. Throws if target not met.
Mesh refine(const Mesh &, double max_edge, unsigned max_rounds = 8);
// Exact planar simplification: dissolve independent interior degree-three fans
// whose attributes can be reconstructed by barycentric interpolation. Static
// only. No guarantee of a prescribed output polygon count.
Mesh simplify_planar(const Mesh &, double tolerance = 1e-8);
} // namespace meshyni::sculpt
