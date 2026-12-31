#pragma once
#include "meshyni/scene.hpp"
#include <cstdint>
#include <limits>
#include <vector>

namespace meshyni::geometry {
// Handles are stable in one immutable snapshot. Halfedge 3*f+i leaves corner i.
// Invalid index buffers and non-finite/out-of-range coordinates throw.
inline constexpr std::uint32_t no_halfedge=std::numeric_limits<std::uint32_t>::max();
struct Topology {
    std::size_t edges{}, boundary_edges{}, nonmanifold_edges{}, winding_conflicts{},
                degenerate_faces{}, duplicate_faces{}, nonmanifold_vertices{}, unused_vertices{},
                components{};
    std::vector<std::uint32_t> twins, face_component;
    Bounds bounds{};
    double signed_volume{}; // m^3, only geometrically meaningful on closed oriented solids
    bool closed_oriented() const noexcept;
};
Topology analyze(const Mesh&,double tolerance=1e-9);
// Bounded triangle overlap scan, including coplanar overlap. Contact confined
// to a shared indexed vertex/edge is not a collision. Geometrically near
// contacts within tolerance are conservatively treated as contacts. Degenerate
// triangles or a spent candidate budget throw; never return a partial clear.
struct IntersectionReport { std::size_t comparisons{}, intersections{}; };
IntersectionReport check_intersections(const Mesh&,double tolerance=1e-9,std::size_t pair_budget=1000000);
enum class SolidOp { Union, Intersection, Difference };
// CSG is for outward-wound indexed axis-aligned boxes (8 corners, 12 triangles).
// Empty intersections/differences yield an empty mesh, not an open sheet.
// Sub-tolerance gaps and nonmanifold edge/point-only unions throw.
// Output authored attributes are not transferred: result takes left material,
// positions are shared for topology; normals are smooth, UVs unset.
Mesh make_box(Vec3 lo,Vec3 hi);
// Constant edge set-back in metres; analytic planar chamfers on a box only.
Mesh bevel_box(const Mesh&,double setback,double tolerance=1e-9);
Mesh box_boolean(const Mesh&,const Mesh&,SolidOp,double tolerance=1e-9);
// Non-destructive, mesh-local edits. Weld defaults to preserving split attributes;
// explicit position_only chooses representative vertex attributes on collapse.
// Ambiguous transitive chains do not collapse: each point must fit its representative.
Mesh weld(const Mesh&,double tolerance,bool position_only=false);
// axis 0/1/2 = X/Y/Z; plane position in metres. Returns reflected copy, not union.
Mesh mirror(const Mesh&,unsigned axis,double plane=0.0);
// Edits below rebuild vertex normals and clear stale tangent data. No global
// collision guarantee for extrusion. Face IDs reference the input snapshot.
Mesh extrude_face(const Mesh&,std::size_t face,double distance,double tolerance=1e-9);
Mesh inset_face(const Mesh&,std::size_t face,double fraction,double tolerance=1e-9);
// Split every crossing triangle along dot(unit(normal),p) == offset_metres;
// keeps both sides connected, does not delete a side or cap a clipping volume.
Mesh cut_plane(const Mesh&,Vec3 normal,double offset_metres,double tolerance=1e-9);
Mesh split_edge(const Mesh&,std::uint32_t from,std::uint32_t to,double fraction=0.5,double tolerance=1e-9);
}
