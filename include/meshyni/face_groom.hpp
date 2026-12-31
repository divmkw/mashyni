#pragma once
#include "meshyni/groom.hpp"
#include <array>
namespace meshyni::face_groom {
// Each cubic's three controls are object-space offsets from its barycentric root.
// The first point of segment 0 is zero; other segments start at the last end.
struct Span {Vec3 c1,c2,end;};
struct Guide {groom::Anchor root; std::vector<Span> spans; double radius_m{.00012};};
struct Settings {
    double tolerance_m{.00012}; unsigned sides{6}, max_depth{14};
    std::size_t max_triangles{900000};
};
struct Strand {std::size_t first_vertex{},first_knot{},knot_count{},first_index{},index_count{};};
struct Stats {
    std::size_t guides{},spans{},knots{},triangles{},geometry_bytes{},curve_payload_bytes{};
    double max_root_gap_m{}, max_leaf_bound_m{};
};
struct Result {Mesh mesh; std::vector<Vec3> knots; std::vector<Strand> strands; Stats stats;};
Result tessellate(const Mesh& support,const std::vector<Guide>& guides,const Settings& settings={});
// Region order = parted scalp, brows, upper lashes. Geometry/materials are wholly
// original test assets. Out stats are per region; no color/texture photo projection.
Scene demo_scene(bool fine=true, std::array<Stats,3>* stats=nullptr);
}
