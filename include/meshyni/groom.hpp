#pragma once
#include "meshyni/scene.hpp"
#include <cstdint>
#include <vector>

namespace meshyni::groom {
// Triangle index is relative to surface.indices, not a vertex index.
// abc are weights of that triangle's three source vertices in stored order.
struct Anchor {
    std::size_t triangle{};
    Vec3 barycentric{1,0,0};
};
struct Guide {
    Anchor root;
    Vec3 direction{1,0,0}; // object-space comb direction; projected into local tangent plane
    double length_scale{1};
};
struct Settings {
    double density_per_m2{3000}, length_m{0.035}, root_radius_m{0.0007};
    double tip_radius_ratio{0.12}, comb_strength{0.65}, clumping{0}, length_jitter{0.15};
    Vec3 comb{1,0,0};
    std::uint32_t segments{5}, sides{3};
    std::uint64_t seed{19};
};
struct Stats {
    std::size_t strands{}, vertices{}, triangles{}, mesh_bytes{}, curve_bytes{};
    double surface_area_m2{}, max_root_residual_m{};
    Bounds bounds{}; // object-space tessellated bounds; zero for an empty result
};
struct Result {
    Mesh mesh;
    std::vector<Anchor> roots;
    // Consecutive segments+1 centerline knots per root. Model-space metres, root first.
    std::vector<Vec3> points;
    Stats stats;
};
// Invalid topology, settings, degenerates, ambiguous guide normals, or out-of-budget
// requests throw std::invalid_argument. density zero is an explicit empty groom.
// Identical arguments on a given build produce identical geometry.
Vec3 root_position(const Mesh&, const Anchor&);
Result generate(const Mesh&, const Settings&, const std::vector<Guide>& guides = {});
// Original curved white-fiber sample for repeatable radial-LOD comparisons.
// Mesh order: backing (0), groom (1), ground (2).
Scene demo_scene(unsigned sides=3);
}
