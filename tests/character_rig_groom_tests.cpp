#include "meshyni/character_groom.hpp"
#include "meshyni/character_rig.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace meshyni;
namespace cr = meshyni::character_rig;
namespace cg = meshyni::character_groom;
int main() {
  try {
    auto body = character_anatomy::build_character();
    auto rig = cr::build(body);
    auto neutral = rest_pose(rig.asset);
    cg::GroomSettings cfg;
    cfg.scalp_strands = 128;
    cfg.brows_per_side = 28;
    cfg.lashes_per_side = 15;
    auto design = cg::bind(body, cfg);
    auto rest = cg::evaluate(design, body.skin);
    auto blink = neutral;
    cr::set_shape(rig, blink, "blink.left", 1);
    auto bscene = bake_pose(rig.asset, blink);
    auto blink_groom = cg::evaluate(design, bscene.meshes[0]);
    double lens_slip = 0;
    for (std::size_t j = 0; j < rest.eyewear.vertices.size(); j++) {
      auto delta = blink_groom.eyewear.vertices.at(j).position -
                   rest.eyewear.vertices[j].position;
      lens_slip = std::max(lens_slip, std::hypot(delta.x, delta.y, delta.z));
    }
    double max_gap = 0, max_seat = 0, min_clear = 1, max_shift = 0;
    std::size_t cross = 0, glasses_cross = 0;
    for (unsigned i = 0; i <= 4; i++) {
      auto p = neutral;
      double t = i / 4.;
      cr::set_fk(rig, p, "head", .25 * t);
      cr::set_fk(rig, p, "chest", .10 * t);
      cr::set_fk(rig, p, "shoulder.left", .3 * t);
      cr::set_shape(rig, p, "blink.left", t);
      cr::set_shape(rig, p, "brow.right", .5 * t);
      auto scene = bake_pose(rig.asset, p);
      auto &skin = scene.meshes[0];
      auto d = cg::evaluate(design, skin);
      if (d.garment.indices != rest.garment.indices ||
          d.eyewear.indices != rest.eyewear.indices)
        throw std::runtime_error("attached mesh changed topology");
      for (std::size_t k = 0; k < 3; k++)
        if (d.fibers[k].mesh.indices != rest.fibers[k].mesh.indices)
          throw std::runtime_error("fiber topology changed");
      for (std::size_t j = 0; j < d.eyewear.vertices.size(); ++j) {
        auto delta =
            d.eyewear.vertices[j].position - rest.eyewear.vertices[j].position;
        max_shift = std::max(max_shift, std::hypot(delta.x, delta.y, delta.z));
      }
      max_gap = std::max(max_gap, d.max_root_gap_m);
      max_seat = std::max(max_seat, d.max_ear_contact_distance_m);
      min_clear = std::min(min_clear, d.min_garment_signed_clearance_m);
      cross +=
          cg::inspect_crossings(skin, d.garment).touching_or_crossing_pairs;
      glasses_cross +=
          cg::inspect_crossings(skin, d.eyewear).touching_or_crossing_pairs;
    }
    std::cout << "D/E attachment poses=5 root_gap_mm=" << max_gap * 1000
              << " ear_distance_mm=" << max_seat * 1000
              << " garment_min_mm=" << min_clear * 1000
              << " body_garment_crossing_pairs=" << cross
              << " eyewear_skin_crossing_pairs=" << glasses_cross
              << " blink_eyewear_slip_mm=" << lens_slip * 1000
              << " eyewear_pose_displacement_mm=" << max_shift * 1000 << "\n";
    if (lens_slip > .0001 || max_shift < .0005 || max_gap > .0005 ||
        max_seat > .005 || min_clear < -.00001 || cross || glasses_cross)
      throw std::runtime_error("pose attachment gate failed");
    return 0;
  } catch (std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
