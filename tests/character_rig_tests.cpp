#include "meshyni/character_rig.hpp"
#include "meshyni/character_topology.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <set>
#include <stdexcept>
using namespace meshyni;
namespace cr = meshyni::character_rig;
namespace ca = meshyni::character_anatomy;
namespace fs = std::filesystem;
namespace {
void ck(bool ok, const char *m) {
  if (!ok)
    throw std::runtime_error(m);
}
double norm(Vec3 v) { return std::hypot(v.x, v.y, v.z); }
template <class F> void reject(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  ck(bad, "expected rejection");
}
Pose walk(const cr::Rig &r, double phase) {
  auto p = rest_pose(r.asset);
  for (int side : {1, -1}) {
    std::string q = side == 1 ? ".left" : ".right";
    double a =
        2 * std::numbers::pi * phase + (side == 1 ? 0 : std::numbers::pi);
    double lift = std::max(0., std::sin(a));
    cr::set_fk(r, p, "hip" + q, -.40 * lift);
    cr::set_fk(r, p, "knee" + q, .67 * lift);
    cr::set_fk(r, p, "ankle" + q, -.27 * lift);
    cr::set_fk(r, p, "elbow" + q, .17 + .12 * std::cos(a));
    cr::set_fk(r, p, "shoulder" + q, .08 + .07 * std::cos(a));
  }
  return p;
}
Vec3 jp(const cr::Rig &r, const Pose &p, const std::string &name) {
  auto w = pose_world(r.asset, p);
  return transform_point(w[r.joints.at(r.slots.at(name)).node], {});
}
} // namespace
int main(int argc, char **argv) {
  try {
    auto c = ca::build_character();
    auto r = cr::build(c);
    auto n = r.asset.scene.meshes[0].vertices.size();
    ck(r.joints.size() >= 40 && r.asset.bindings.size() == 3 &&
           r.shapes.size() >= 10,
       "missing rig components");
    for (auto &j : r.joints)
      ck(r.joints.at(j.mirror).mirror == r.slots.at(j.name),
         "mirror involution");
    for (auto &b : r.asset.bindings)
      for (auto &v : b.vertices) {
        double sum = 0;
        for (int k = 0; k < 4; k++) {
          ck(v.joints[k] < r.joints.size() && v.weights[k] >= 0,
             "weight range");
          sum += v.weights[k];
        }
        ck(std::abs(sum - 1) < 1e-9, "weight sum");
      }
    auto p = rest_pose(r.asset);
    auto rest = bake_pose(r.asset, p).meshes[0];
    double neutral = 0;
    for (std::size_t i = 0; i < n; i++)
      neutral = std::max(neutral, norm(rest.vertices[i].position -
                                       c.skin.vertices[i].position));
    ck(neutral < 1e-8, "bind not identity");
    reject([&] { cr::set_fk(r, p, "knee.left", -1); });
    reject([&] { cr::set_shape(r, p, "smile", 1.1); });
    auto arm = p;
    cr::set_fk(r, arm, "shoulder.left", .43);
    cr::set_fk(r, arm, "elbow.left", .34);
    auto ik = p;
    auto wanted = jp(r, arm, "wrist.left");
    auto result = cr::aim(r, ik, {"shoulder.left", "elbow.left", "wrist.left"},
                          wanted, 96, .002);
    ck(result.reached && norm(jp(r, ik, "wrist.left") - wanted) < .002,
       "constrained hand contact exceeds 2mm");
    auto invalid = cr::aim(r, ik, {"shoulder.left", "elbow.left", "wrist.left"},
                           {20, 20, 20}, 3);
    ck(!invalid.reached && invalid.error > 1, "false positive IK");
    cr::Settings settings;
    settings.facial_shapes = false;
    auto knee = r.joints.at(r.slots.at("knee.left")).bind;
    settings.placement["knee.left"] = knee + Vec3{0, .002, 0};
    settings.limits_rad["knee.left"] = {0, 1.1};
    auto changed = cr::build(c, settings);
    ck(norm(changed.joints[changed.slots.at("knee.left")].bind - knee) > .0019,
       "edited placement ignored");
    auto smallp = c.proportions;
    smallp.stature_m = 1.51;
    cr::Settings lite;
    lite.facial_shapes = false;
    auto different = cr::build(ca::build_character(smallp), lite);
    auto motion = arm;
    auto rootnode = r.joints[r.slots.at("pelvis")].node;
    motion.local[rootnode].translation.z += .12;
    auto scaled = cr::retarget(r, motion, different);
    auto outnode = different.joints[different.slots.at("pelvis")].node;
    ck(std::abs(scaled.local[outnode].translation.z -
                different.asset.rest_trs[outnode].translation.z -
                .12 * 1.51 / 1.72) < 1e-8,
       "retarget root scale");
    ck(std::abs(cr::get_fk(different, scaled, "elbow.left") - .34) < 1e-7,
       "retarget local hinge semantics");
    cr::set_shape(r, motion, "smile", .2);
    reject([&] { (void)cr::retarget(r, motion, different); });
    auto ret = cr::retarget(r, arm, r);
    ck(norm(jp(r, ret, "wrist.left") - wanted) < 1e-9,
       "same-template retarget");
    std::vector<cr::Frame> samples;
    bool deep = argc == 2 && std::string(argv[1]) == "--audit";
    std::size_t intersections = 0, flipped = 0, degen = 0;
    double maxstretch = 0, p95 = 0, footdrift = 0;
    std::array<std::vector<unsigned>, 2> feet;
    for (unsigned i = 0; i < n; i++) {
      auto reg = c.vertex_regions[i];
      if (rest.vertices[i].position.y <= .010) {
        if (reg == ca::SemanticRegion::FootLeft ||
            reg == ca::SemanticRegion::ToesLeft)
          feet[0].push_back(i);
        if (reg == ca::SemanticRegion::FootRight ||
            reg == ca::SemanticRegion::ToesRight)
          feet[1].push_back(i);
      }
    }
    ck(!feet[0].empty() && !feet[1].empty(), "sole probes absent");
    auto inspect = [&](const Pose &pose, const char *tag, bool details) {
      auto sc = bake_pose(r.asset, pose);
      auto &m = sc.meshes[0];
      auto d = cr::inspect_deformation(rest, m);
      flipped += d.different_orientation;
      degen += d.degenerate;
      p95 = std::max(p95, d.p95_stretch);
      maxstretch = std::max(maxstretch, d.max_stretch);
      if (deep) {
        auto subject = c;
        subject.skin = m;
        auto topo = meshyni::character_topology::analyze_character_topology(
            subject, {}, {}, true);
        ck(topo.self_intersections.has_value(),
           "did not execute collision scan");
        intersections += *topo.self_intersections;
        if (details || *topo.self_intersections)
          std::cout << tag << " collision_pairs=" << *topo.self_intersections
                    << "\n";
      }
      if (details)
        std::cout << tag << " stretch_p95=" << d.p95_stretch
                  << " max=" << d.max_stretch
                  << " orientation_flags=" << d.different_orientation
                  << " degenerate=" << d.degenerate << "\n";
      return m;
    };
    for (unsigned i = 0; i <= 32; i++) {
      double phase = i / 32.;
      auto pose = walk(r, phase);
      auto mesh = inspect(pose, "walk", false);
      for (auto v : feet[i < 16 ? 1 : 0])
        footdrift = std::max(footdrift, norm(mesh.vertices[v].position -
                                             rest.vertices[v].position));
      samples.push_back({phase, pose});
    }
    ck(footdrift <= .005, "planted walk sole drift over 5mm");
    inspect(arm, "arm_raise", true);
    auto bend = p;
    cr::set_fk(r, bend, "spine", .33);
    cr::set_fk(r, bend, "chest", .15);
    inspect(bend, "bend", true);
    auto squat = p;
    for (auto q : {std::string(".left"), std::string(".right")}) {
      cr::set_fk(r, squat, "hip" + q, -.39);
      cr::set_fk(r, squat, "knee" + q, .74);
      cr::set_fk(r, squat, "ankle" + q, -.35);
    }
    squat.local[r.joints[r.slots.at("pelvis")].node].translation =
        squat.local[r.joints[r.slots.at("pelvis")].node].translation +
        (jp(r, p, "ankle.left") - jp(r, squat, "ankle.left"));
    auto squatted = inspect(squat, "squat", true);
    double squatfoot = 0;
    for (auto &f : feet)
      for (auto i : f)
        squatfoot = std::max(squatfoot, norm(squatted.vertices[i].position -
                                             rest.vertices[i].position));
    std::cout << "squat measured sole drift mm=" << squatfoot * 1000 << "\n";
    ck(squatfoot <= .005, "squat planted drift over 5mm");
    auto hand = p;
    for (auto f : {"thumb", "index", "middle", "ring", "pinky"}) {
      std::string s = std::string("finger.left.") + f;
      cr::set_fk(r, hand, s, .52);
      cr::set_fk(r, hand, s + ".mid", .45);
    }
    inspect(hand, "grasp", true);
    if (deep)
      for (double blend : {.25, .50, .75}) {
        auto mid = p;
        for (auto f : {"thumb", "index", "middle", "ring", "pinky"}) {
          std::string id = std::string("finger.left.") + f;
          cr::set_fk(r, mid, id, .52 * blend);
          cr::set_fk(r, mid, id + ".mid", .45 * blend);
        }
        inspect(mid, "grasp_mid", true);
      }
    auto express = p;
    cr::set_shape(r, express, "smile", .4);
    cr::set_shape(r, express, "blink.left", 1);
    cr::set_fk(r, express, "eye.right", .12);
    auto face = inspect(express, "face", true);
    double dmax = 0;
    for (std::size_t i = 0; i < n; i++)
      dmax = std::max(
          dmax, norm(face.vertices[i].position - rest.vertices[i].position));
    ck(dmax > .001, "expression never deformed face");
    auto wo = squat;
    cr::set_shape(r, wo, "corrective.knee.left", 0);
    cr::set_shape(r, wo, "corrective.knee.right", 0);
    auto ws = inspect(wo, "squat_without_corrective", true);
    double delta = 0;
    for (std::size_t i = 0; i < n; i++)
      delta = std::max(
          delta, norm(ws.vertices[i].position - squatted.vertices[i].position));
    ck(delta > .00002, "corrective ineffectual");
    r.asset.clips.push_back(
        cr::record_clip(r, samples, "studio.step_in_place"));
    r.asset.clips.push_back(cr::record_clip(r, {{0, p}, {.5, express}, {1, p}},
                                            "studio.expression"));
    struct Temp {
      fs::path path;
      ~Temp() {
        std::error_code ec;
        fs::remove_all(path, ec);
      }
    } temp{fs::temp_directory_path() /
           ("meshyni-rig-e-" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()))};
    ck(fs::create_directory(temp.path), "cannot create temp dir");
    fs::path dst = argc == 3 && std::string(argv[1]) == "--export"
                       ? argv[2]
                       : (temp.path / "rig.glb");
    cr::write_glb(r, dst);
    reject([&] { cr::write_glb(r, dst); });
    auto imported = import_animated_gltf(dst);
    ck(imported.skins.size() == 1 && imported.clips.size() == 2 &&
           imported.bindings.size() == 3 &&
           imported.morphs[0].targets.size() ==
               r.asset.morphs[0].targets.size(),
       "roundtrip metadata");
    double rt = 0;
    for (auto [clip, t] : std::array<std::pair<unsigned, double>, 3>{
             {{0, .213}, {0, .614}, {1, .48}}}) {
      auto ref = bake_pose(r.asset, sample_clip(r.asset, clip, t)),
           got = bake_pose(imported, sample_clip(imported, clip, t));
      for (std::size_t m = 0; m < 3; m++) {
        ck(ref.meshes[m].indices == got.meshes[m].indices,
           "roundtrip topology");
        for (std::size_t i = 0; i < ref.meshes[m].vertices.size(); i++)
          rt = std::max(rt, norm(ref.meshes[m].vertices[i].position -
                                 got.meshes[m].vertices[i].position));
      }
    }
    ck(rt < 1e-5, "roundtrip animated position exceeds 0.01mm");
    // Small real cloth patch pinned to a chosen single torso face, as a
    // deterministic integration smoke.
    unsigned tri = 0;
    for (; tri < c.triangle_regions.size(); tri++)
      if (c.triangle_regions[tri] == ca::SemanticRegion::TorsoUpper)
        break;
    ck(tri < c.triangle_regions.size(), "missing cloth attachment");
    auto &ix = rest.indices;
    auto &av = rest.vertices[ix[tri * 3]];
    auto cloth = physics::cloth::make_cloth_grid(
        2, 2, .02, .02, av.position + av.normal * .012);
    physics::cloth::SolverConfig cfg;
    cfg.substeps = 2;
    cfg.constraint_iterations = 1;
    auto copy = cloth;
    std::array<cr::Pin, 1> pins{{{0, tri, {1, 0, 0}, .012}}};
    auto diag = cr::step_garment(cloth, rest, pins, cfg);
    cr::step_garment(copy, rest, pins, cfg);
    ck(diag.pinned_count == 1 &&
           norm(cloth.positions[0] - (av.position + av.normal * .012)) < 1e-8 &&
           norm(copy.positions[2] - cloth.positions[2]) < 1e-10,
       "P4 cloth pin/determinism");
    std::cout << "vertices=" << n << " joints=" << r.joints.size()
              << " shapes=" << r.shapes.size()
              << " 33_frames walk_sole_mm=" << footdrift * 1000
              << " squat_sole_mm=" << squatfoot * 1000
              << " ik_mm=" << result.error * 1000 << " stretch_p95=" << p95
              << " max=" << maxstretch << " degenerate=" << degen
              << " orientation_flags=" << flipped
              << " corrective_mm=" << delta * 1000
              << " GLB_bytes=" << fs::file_size(dst)
              << " roundtrip_mm=" << rt * 1000
              << " cloth_penetration_mm=" << diag.max_penetration_m * 1000
              << "\n";
    if (deep) {
      std::cout << "holdout_self_crossing_pairs=" << intersections << "\n";
      ck(intersections == 0,
         "whole surface self-crossing detected in holdouts");
    }
    ck(!degen && !flipped, "degenerate or inverted posed triangles");
    return 0;
  } catch (std::exception &e) {
    std::cerr << "character_rig_contract: " << e.what() << "\n";
    return 1;
  }
}
