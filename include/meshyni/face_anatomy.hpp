#pragma once
#include "meshyni/scene.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace meshyni::face_anatomy {
// Original editable neutral template, Y-up, +Z anterior, metres. Anatomical left
// is +X. Resolution multiplier 1 or 2 refines the parametric support and loops;
// point correspondence is stable across parameter edits at the same resolution,
// but not across topology revisions.
struct Parameters {
    unsigned resolution{1};
    double head_width{1};       // horizontal proportion, 0.88..1.12
    double nose_projection{1};  // bridge/tip/ala projection, 0.75..1.25
    double ear_relief{1};       // auricular fold amplitude, 0.7..1.3
    double neck_width{1};       // neck radial proportion, 0.8..1.2
};
struct Head {
    Mesh skin;
    std::array<Mesh,2> eyes; // anatomical left then right
    // Cyclic skin indices, no duplicate endpoint, except named .upper/.lower
    // open arcs sorted by x. Each eye anterior.k (0..16*resolution from support
    // to margin) and posterior.k (0..32*resolution+1 from margin to inner
    // socket) shares ordered angular correspondence; the last posterior row
    // is capped by a single back pole. Those indexed loops are pose support.
    std::map<std::string,std::vector<std::uint32_t>> loops;
    std::array<Vec3,2> eye_centers{};
    double eye_radius{};
};
// Join two disjoint simple boundary cycles of an existing triangle mesh without
// re-indexing original vertices. Start each loop at corresponding semantic anchors;
// enumerate both in the same physical direction (the mesh's boundary windings must
// oppose). Unequal counts are bridged by arclength zipper triangulation. New rows
// use Hermite blending projected into local incident tangent planes. The caller
// must verify collision/UV/material continuity for its asset; normals are rebuilt.
struct Bridge {
    Mesh mesh;
    std::vector<std::vector<std::uint32_t>> interior_loops;
};
Bridge bridge_boundary_loops(const Mesh& source,
    const std::vector<std::uint32_t>& first,const std::vector<std::uint32_t>& second,
    unsigned interior_rows=4);
Head build(const Parameters& params={});
Scene demo_scene(const Parameters& params={});
} // namespace meshyni::face_anatomy
