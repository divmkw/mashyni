#include "meshyni/character_groom.hpp"
#include "meshyni/geometry.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace meshyni;
namespace cg = character_groom;
void check(bool b, const char *msg) {
  if (!b)
    throw std::runtime_error(msg);
}
double length3(Vec3 p) { return std::sqrt(dot(p, p)); }
Vec3 rigid(Vec3 p) { return {p.z + .12, p.y - .07, -p.x + .03}; }
int main() {
  try {
    auto c = character_anatomy::build_character();
    cg::GroomSettings cfg;
    cfg.scalp_strands = 72;
    cfg.brows_per_side = 18;
    cfg.lashes_per_side = 12;
    auto d = cg::bind(c, cfg);
    auto o = cg::evaluate(d, c.skin);
    check(o.fibers[0].stats.guides == 72 && o.fibers[1].stats.guides == 36 &&
              o.fibers[2].stats.guides == 24,
          "feature count");
    check(o.max_root_gap_m < 1e-10 && o.max_ear_contact_distance_m < .003,
          "floating roots or glasses");
    check(o.min_garment_signed_clearance_m > 0 &&
              o.garment_vertices_below_support == 0,
          "garment below local support");
    check(o.max_nasal_contact_distance_m < .0007, "floating nose pads");
    std::cout << "max nose-pad distance=" << o.max_nasal_contact_distance_m
              << " m\n";
    auto t = geometry::analyze(o.garment);
    check(t.closed_oriented() && t.signed_volume > 0,
          "garment shell open, inverted or nonmanifold");
    for (auto &g : o.fibers)
      for (auto &st : g.strands) {
        auto p0 = g.knots[st.first_knot];
        auto p1 = g.knots[st.first_knot + st.knot_count - 1];
        check(length3(p1 - p0) > 1e-3, "empty strand");
        check(length3(g.mesh.vertices[st.first_vertex + (st.knot_count - 1) * 5]
                          .position -
                      p1) < 1e-10,
              "strand lacks tapered tip");
      }
    auto gcheck = cg::inspect_crossings(c.skin, o.garment),
         echeck = cg::inspect_crossings(c.skin, o.eyewear);
    std::cout << "body/garment contacts " << gcheck.touching_or_crossing_pairs
              << " body/eyewear contacts " << echeck.touching_or_crossing_pairs
              << "\n";
    if (echeck.touching_or_crossing_pairs)
      for (auto k : echeck.right_face_samples) {
        for (const auto &[end, part] : d.eyewear_parts)
          if (k < end) {
            std::cerr << part << " face " << k << "\n";
            break;
          }
      }
    check(gcheck.touching_or_crossing_pairs == 0 &&
              echeck.touching_or_crossing_pairs == 0,
          "neutral garment or eyewear crosses skin");
    Mesh qa;
    qa.vertices = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}};
    qa.indices = {0, 1, 2};
    Mesh qb;
    qb.vertices = {{{.25, .25, -1}}, {{.25, .25, 1}}, {{.30, .25, 1}}};
    qb.indices = {0, 1, 2};
    check(cg::inspect_crossings(qa, qb).touching_or_crossing_pairs == 1,
          "missed intersecting surfaces");
    for (auto &v : qb.vertices)
      v.position.x += 2;
    check(cg::inspect_crossings(qa, qb).touching_or_crossing_pairs == 0,
          "false clipping positive");
    auto blink = c.skin;
    for (auto v : c.loops.at("eye.left.upper"))
      blink.vertices.at(v).position.y -= .002;
    auto during_blink = cg::evaluate(d, blink);
    for (std::size_t j = 0; j < o.eyewear.vertices.size(); ++j)
      check(length3(during_blink.eyewear.vertices[j].position -
                    o.eyewear.vertices[j].position) < 1e-10,
            "blink bent glasses");
    auto posed = c.skin;
    for (auto &v : posed.vertices) {
      v.position = rigid(v.position);
      v.normal = {v.normal.z, v.normal.y, -v.normal.x};
    }
    auto moved = cg::evaluate(d, posed);
    for (int j = 0; j < 3; ++j) {
      check(moved.fibers[j].knots.size() == o.fibers[j].knots.size(),
            "pose modified knot count");
      for (std::size_t k = 0; k < o.fibers[j].knots.size(); ++k)
        check(length3(moved.fibers[j].knots[k] - rigid(o.fibers[j].knots[k])) <
                  1e-8,
              "fiber failed rotated-pose transport");
    }
    for (std::size_t j = 0; j < o.eyewear.vertices.size(); ++j)
      check(length3(moved.eyewear.vertices[j].position -
                    rigid(o.eyewear.vertices[j].position)) < 1e-8,
            "glasses slipping");
    bool rejected = false;
    try {
      std::swap(posed.indices[0], posed.indices[1]);
      (void)cg::evaluate(d, posed);
    } catch (const std::exception &) {
      rejected = true;
    }
    check(rejected, "reordered topology incorrectly reused");
    auto bad = d;
    bad.garment.binding[0].local_m.z = -.02;
    check(cg::evaluate(bad, c.skin).garment_vertices_below_support > 0,
          "missed deliberately buried garment point");
    std::cout
        << "scalp/brows/lashes 72/36/24; min signed local garment clearance="
        << o.min_garment_signed_clearance_m
        << "; max ear seat distance=" << o.max_ear_contact_distance_m << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
