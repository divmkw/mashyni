#include "meshyni/character_topology.hpp"
#include "meshyni/facial_pose.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/surface_detail.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace meshyni;
using namespace meshyni::character_anatomy;
using namespace meshyni::character_topology;

namespace {
int checks = 0;

void check(bool ok, const char* msg) {
  ++checks;
  if (!ok)
    throw std::runtime_error(std::string("character_topology_tests FAIL: ") + msg);
}

template <class Fn> void rejects(Fn fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, msg);
}

Mesh make_octahedron_sphere(double radius, unsigned subdivisions) {
  // Build regular icosphere/octahedron-derived manifold closed sphere.
  Mesh m;
  m.name = "synthetic_sphere";
  m.vertices = {
      {{0, radius, 0}, {0, 1, 0}, {}, {}},
      {{radius, 0, 0}, {1, 0, 0}, {}, {}},
      {{0, 0, radius}, {0, 0, 1}, {}, {}},
      {{-radius, 0, 0}, {-1, 0, 0}, {}, {}},
      {{0, 0, -radius}, {0, 0, -1}, {}, {}},
      {{0, -radius, 0}, {0, -1, 0}, {}, {}},
  };
  m.indices = {
      0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4,
      5, 1, 2, 5, 2, 3, 5, 3, 4, 5, 4, 1,
  };
  for (unsigned s = 0; s < subdivisions; ++s) {
    Mesh next;
    next.name = m.name;
    next.vertices = m.vertices;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> mids;
    auto get_mid = [&](std::uint32_t a, std::uint32_t b) {
      auto key = std::minmax(a, b);
      auto [it, ins] = mids.emplace(key, static_cast<std::uint32_t>(next.vertices.size()));
      if (ins) {
        Vec3 p = (next.vertices[a].position + next.vertices[b].position) * 0.5;
        double l = std::hypot(p.x, p.y, p.z);
        Vec3 np = p * (radius / l);
        next.vertices.push_back({np, np * (1.0 / radius), {}, {}});
      }
      return it->second;
    };
    for (std::size_t f = 0; f < m.indices.size(); f += 3) {
      auto a = m.indices[f], b = m.indices[f + 1], c = m.indices[f + 2];
      auto ab = get_mid(a, b), bc = get_mid(b, c), ca = get_mid(c, a);
      next.indices.insert(next.indices.end(),
                          {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
    }
    m = std::move(next);
  }
  return m;
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--document") {
      std::ifstream f(argv[2], std::ios::binary);
      if (!f)
        throw std::runtime_error("cannot open topology document");
      std::ostringstream ss;
      ss << f.rdbuf();
      auto j = nlohmann::json::parse(ss.str());
      std::string payload = j.contains("topology_request")
                                ? j.at("topology_request").dump()
                                : ss.str();
      std::cout << retopologize_character_document(payload) << "\n";
      return 0;
    }

    // 1. Structural & BVH self-intersection diagnostics on A-pose and T-pose characters.
    const Proportions base_p{};
    const auto base = build_character(base_p);
    const auto topo_a = analyze_character_topology(base, {}, {}, true, 60000000);
    std::cout << "A-pose topology: verts=" << topo_a.vertices
              << " tris=" << topo_a.triangles
              << " vol=" << topo_a.signed_volume_m3
              << " min_area=" << topo_a.min_triangle_area_m2
              << " self_ix=" << *topo_a.self_intersections
              << " comparisons=" << topo_a.intersection_comparisons << "\n";
    check(topo_a.valid(), "A-pose topology failed validation");
    auto inward=base;
    for(auto& v:inward.skin.vertices)v.normal=v.normal*(-1.);
    const auto invalid_normals=analyze_character_topology(inward);
    check(!invalid_normals.valid() && invalid_normals.outward_normal_conflicts==inward.skin.indices.size()/3,
          "centroid normals opposing oriented faces must fail topology validity");
    check(topo_a.zero_area_faces == 0 && topo_a.outward_normal_conflicts == 0,
          "zero-area or outward normal conflict on A-pose");
    check(*topo_a.self_intersections == 0, "A-pose self-intersections nonzero");
    check(topo_a.supports_p36_facial_rig, "A-pose failed P3.6 facial rig check");

    Proportions tpose_p = base_p;
    tpose_p.pose = NeutralPose::TPose;
    const auto tpose = build_character(tpose_p);
    const auto topo_t = analyze_character_topology(tpose, {}, {}, true, 60000000);
    check(topo_t.valid() && *topo_t.self_intersections == 0,
          "T-pose topology or self-intersection failed");

    // 2. Semantic quad-dominant recovery & deformation zone assessment.
    const auto hybrid = extract_quad_dominant_topology(base);
    std::cout << "Hybrid control: quads=" << hybrid.quads.size()
              << " tris=" << hybrid.triangles.size()
              << " quad_face_frac=" << hybrid.quad_face_fraction()
              << " quad_area_frac=" << hybrid.quad_area_fraction << "\n";
    check(hybrid.quad_face_fraction() > 0.85,
          "expected >85% quad recovery on structured character mesh");
    check(hybrid.quads.size() * 2 + hybrid.triangles.size() == hybrid.total_input_triangles,
          "hybrid control triangle conservation violated");
    check(!hybrid.limitation_note.empty(), "missing explicit quad limitation note");

    const auto def_rep = assess_deformation_topology(base);
    check(def_rep.all_required_zones_ready && def_rep.issues.empty(),
          "not all required deformation zones ready on base character");

    // 3. Seam-aware UV unwrapping, packing, margin isolation, and P3.5 surface::inspect_uv parity.
    UvUnwrapOptions uv_opts;
    uv_opts.resolution = 1024;
    uv_opts.padding_px = 4;
    uv_opts.uniform_texel_density = false;
    uv_opts.face_density_boost = 1.5;
    uv_opts.hand_density_boost = 1.25;
    uv_opts.relax_iterations = 12;

    const auto unwrapped = unwrap_character_uvs(base, uv_opts);
    std::cout << "Unwrapped skin: split_verts=" << unwrapped.character.skin.vertices.size()
              << " can_verts=" << unwrapped.topology_report.canonical_vertices
              << " charts=" << unwrapped.skin_uv_report.charts
              << " seams=" << unwrapped.explicit_seams.size()
              << " seam_len_m=" << unwrapped.topology_report.seam_length_m
              << " uv_cov=" << unwrapped.skin_uv_report.uv_coverage_fraction
              << " texels/m=[" << unwrapped.skin_uv_report.min_texels_per_m << ", "
              << unwrapped.skin_uv_report.p50_texels_per_m << ", "
              << unwrapped.skin_uv_report.max_texels_per_m << "]\n";

    check(unwrapped.skin_uv_report.valid(), "unwrapped skin UV report invalid");
    check(unwrapped.skin_uv_report.flipped == 0 && unwrapped.skin_uv_report.degenerate == 0 &&
              unwrapped.skin_uv_report.outside == 0 &&
              unwrapped.skin_uv_report.overlapping_pairs == 0,
          "UV unwrap produced flips, degenerates, out-of-bounds, or overlaps");
    check(unwrapped.skin_uv_report.protected_margin_splits == 0,
          "UV seam split protected eyelid/lip margin vertices");
    check(unwrapped.skin_uv_report.charts >= 14, "expected anatomical multi-chart decomposition");
    check(unwrapped.eye_uv_reports[0].valid() && unwrapped.eye_uv_reports[1].valid(),
          "eye UV unwrap invalid");
    check(unwrapped.topology_report.valid(), "unwrapped welded topology invalid");
    check(unwrapped.topology_report.unintended_boundary_edges == 0 &&
              unwrapped.topology_report.seam_position_mismatches == 0 &&
              unwrapped.topology_report.welded_closed_oriented,
          "unintended open boundaries or seam position mismatches after UV split");
    check(unwrapped.deformation_report.all_required_zones_ready,
          "deformation zones degraded after UV unwrapping");

    for (std::size_t i=0;i<unwrapped.split_to_canonical.size();++i){
      const auto a=unwrapped.character.skin.vertices[i].normal;
      const auto b=base.skin.vertices[unwrapped.split_to_canonical[i]].normal;
      check(a.x==b.x && a.y==b.y && a.z==b.z,"UV seam changed authored normal");
    }

    // Cross-check directly with P3.5 surface::inspect_uv!
    const auto p35_uv = surface::inspect_uv(unwrapped.character.skin, uv_opts.resolution);
    check(p35_uv.valid() && p35_uv.flipped == 0 && p35_uv.overlapping_pairs == 0,
          "P3.5 surface::inspect_uv rejected 3.8C character UVs");

    // Verify P3.6 facial rig evaluation STILL succeeds on UV-mapped CharacterMesh!
    check(unwrapped.topology_report.supports_p36_facial_rig,
          "UV unwrapping broke P3.6 facial rig support");
    {
      auto hv = extract_head_view(unwrapped.character);
      auto frig = facial::make_template_rig(hv);
      auto expr = facial::evaluate(hv.skin, hv.eyes, frig, {1.0, 1.0, 0.35, 0.5, 0.4});
      check(expr.diagnostics.passed && expr.diagnostics.flipped_triangles == 0,
            "P3.6 full expression pose failed on UV-mapped character");
    }

    // Verify uniform texel density option & separate ear islands option.
    UvUnwrapOptions uni_opts = uv_opts;
    uni_opts.uniform_texel_density = true;
    uni_opts.separate_ear_islands = true;
    const auto uni_unwrapped = unwrap_character_uvs(base, uni_opts);
    check(uni_unwrapped.skin_uv_report.valid() && uni_unwrapped.topology_report.valid(),
          "uniform-density + separate-ear UV unwrap failed");
    check(uni_unwrapped.skin_uv_report.charts >= unwrapped.skin_uv_report.charts + 2,
          "separate_ear_islands did not create separate ear charts");

    // Deterministic repeatability: unwrap twice and assert bit-identical UVs.
    const auto unwrapped2 = unwrap_character_uvs(base, uv_opts);
    check(unwrapped2.character.skin.indices == unwrapped.character.skin.indices,
          "UV unwrap index order non-deterministic");
    for (std::size_t i = 0; i < unwrapped.character.skin.vertices.size(); ++i) {
      check(unwrapped2.character.skin.vertices[i].uv.x ==
                    unwrapped.character.skin.vertices[i].uv.x &&
                unwrapped2.character.skin.vertices[i].uv.y ==
                    unwrapped.character.skin.vertices[i].uv.y,
            "UV coordinates non-deterministic");
    }

    // 4. Immutable CharacterDocument + sculpt layer + full Multi-LOD Hierarchy (High/Medium/Low/Preview).
    auto doc = CharacterDocument::create(base_p, "base_character");
    const auto r1 = doc.head_revision();
    const Vec3 deltoid_pt =
        base.skin.vertices[base.landmarks.at("shoulder.left.acromion").vertex_index].position;
    SculptBrushStroke stroke;
    stroke.center_m = deltoid_pt;
    stroke.radius_m = 0.075;
    stroke.strength_m = 0.008;
    stroke.mirror_x = true;
    stroke.region_lock = SemanticRegion::ShoulderLeft;
    const auto r2 = doc.apply_brush_stroke(r1, "deltoid", "Deltoid Sculpt", stroke);

    const auto lods = build_character_lod_hierarchy(doc, r2, uv_opts, /*include_high_res2=*/true);
    for (const auto& w:lods.warnings)std::cerr << "LOD warning: " << w << "\n";
    check(lods.levels.size() == 4, "expected High, Medium, Low, Preview LOD tiers");
    std::cout << "LOD hierarchy built: ";
    for (const auto& lvl : lods.levels) {
      std::cout << lod_tier_name(lvl.tier) << "="
                << (lvl.asset.character.skin.indices.size() / 3) << "t ";
      check(lvl.asset.topology_report.outward_normal_conflicts==0,"shading normals point inward on reduced LOD");
      check(lvl.asset.topology_report.valid(), "LOD level failed topology validation");
      check(lvl.asset.skin_uv_report.valid(), "LOD level failed UV validation");
      check(lvl.asset.topology_report.min_globe_clearance_m[0] > 0.00015 &&
                lvl.asset.topology_report.min_globe_clearance_m[1] > 0.00015,
            "LOD collapsed eyeball clearance");
      check(!lvl.lod_to_source_canonical.empty(), "missing LOD canonical correspondence map");
    }
    std::cout << "\n";
    check(lods.levels[0].tier == LodTier::High && lods.levels[1].tier == LodTier::Medium &&
              lods.levels[2].tier == LodTier::Low && lods.levels[3].tier == LodTier::Preview,
          "unexpected LOD tier ordering");
    check(lods.levels[0].asset.character.skin.indices.size() >
              lods.levels[1].asset.character.skin.indices.size() &&
          lods.levels[1].asset.character.skin.indices.size() >
              lods.levels[2].asset.character.skin.indices.size() &&
          lods.levels[2].asset.character.skin.indices.size() >
              lods.levels[3].asset.character.skin.indices.size(),
          "LOD triangle counts did not strictly decrease");
    for(const auto& e:lods.levels[2].asset.deformation_report.issues)std::cerr<<"Low LOD: "<<e<<"\n";
    check(lods.levels[2].asset.deformation_report.all_required_zones_ready,
          "Low LOD failed deformation zone readiness");

    // Verify source CharacterDocument historical revision r1 stayed unmodified.
    const auto r1_eval = doc.evaluate(r1);
    check(r1_eval.skin.vertices.size() == base.skin.vertices.size(),
          "immutable CharacterDocument revision mutated");

    // 5. Generic manifold mesh UV unwrap & decimation.
    auto sphere = make_octahedron_sphere(0.25, 3);
    auto gen_uv = unwrap_manifold_mesh_uvs(sphere, uv_opts);
    check(gen_uv.uv_report.valid() && surface::inspect_uv(gen_uv.mesh, uv_opts.resolution).valid(),
          "generic sphere UV unwrap failed");
    auto dec_sphere = decimate_manifold_mesh(gen_uv.mesh, 0.4, true);
    check(dec_sphere.indices.size() < gen_uv.mesh.indices.size(),
          "generic decimation did not reduce triangles");
    check(inspect_character_uvs(dec_sphere, uv_opts.resolution, {}, {}, {}).valid(),
          "decimated generic sphere broke UVs");

    // 6. Negative & diagnostic failure detection checks.
    // 6a. Deleted triangle crack -> unintended_boundary_edges > 0, valid() == false.
    {
      auto cracked = unwrapped;
      cracked.character.skin.indices.resize(cracked.character.skin.indices.size() - 3);
      auto rep_crack = analyze_character_topology(
          cracked.character, cracked.split_to_canonical, cracked.explicit_seams, false);
      check(!rep_crack.valid() && rep_crack.unintended_boundary_edges > 0,
            "failed to detect cracked skin mesh");
    }
    // 6b. Inverted triangle winding -> valid() == false.
    {
      auto inv = base;
      for (std::size_t k = 0; k < inv.skin.indices.size(); k += 3)
        std::swap(inv.skin.indices[k + 1], inv.skin.indices[k + 2]);
      auto rep_inv = analyze_character_topology(inv, {}, {}, false);
      check(!rep_inv.valid() && rep_inv.signed_volume_m3 < 0.0,
            "failed to detect inverted winding");
    }
    // 6c. Injected self-intersection -> self_intersections > 0, valid() == false.
    {
      auto self_ix = base;
      const auto lv = self_ix.landmarks.at("hand.left.middle_tip").vertex_index;
      self_ix.skin.vertices[lv].position =
          self_ix.skin.vertices[self_ix.landmarks.at("torso.sternum_mid").vertex_index].position;
      auto rep_ix = analyze_character_topology(self_ix, {}, {}, true, 60000000);
      check(!rep_ix.valid() && rep_ix.self_intersections && *rep_ix.self_intersections > 0,
            "failed to detect injected self-intersection");
    }
    // 6d. Flipped / overlapping UV diagnostic detection.
    {
      auto bad_uv = unwrapped.character.skin;
      std::swap(bad_uv.vertices[bad_uv.indices[1]].uv, bad_uv.vertices[bad_uv.indices[2]].uv);
      auto rep_u = inspect_character_uvs(bad_uv, uv_opts.resolution);
      check(!rep_u.valid() && rep_u.flipped > 0, "failed to detect flipped UV triangle");
    }
    // 6e. Rejections on invalid inputs.
    rejects([&] {
      Mesh nm;
      nm.vertices = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}, {{1, 1, 0}}, {{0, 0, 1}}};
      nm.indices = {0, 1, 2, 1, 0, 3, 0, 1, 4}; // 3 faces sharing edge (0,1)
      (void)unwrap_manifold_mesh_uvs(nm);
    }, "nonmanifold edge mesh accepted");
    rejects([&] {
      Mesh zero;
      zero.vertices = {{{0, 0, 0}}, {{1, 0, 0}}, {{2, 0, 0}}};
      zero.indices = {0, 1, 2};
      (void)unwrap_manifold_mesh_uvs(zero);
    }, "zero-area triangle mesh accepted");
    rejects([&] {
      Mesh nan_m = sphere;
      nan_m.vertices[0].position.x = std::numeric_limits<double>::quiet_NaN();
      (void)unwrap_manifold_mesh_uvs(nan_m);
    }, "NaN coordinate mesh accepted");
    rejects([&] {
      UvUnwrapOptions bad_o = uv_opts;
      bad_o.resolution = 8192;
      (void)unwrap_character_uvs(base, bad_o);
    }, "oversized UV resolution accepted");
    rejects([&] {
      LodSpec bad_s;
      bad_s.target_triangle_ratio = 0.0;
      (void)decimate_character_lod(unwrapped, bad_s);
    }, "zero target_triangle_ratio accepted");

    // 7. JSON document round-trip test.
    {
      nlohmann::json req{
          {"schema", "meshyni.character_topology.v1"},
          {"uv_options", {{"resolution", 512}, {"padding_px", 2}}},
          {"build_lod_hierarchy", false},
          {"check_self_intersections", false}};
      auto rep_j = nlohmann::json::parse(retopologize_character_document(req.dump()));
      check(rep_j.at("schema") == "meshyni.character_topology.report.v1" &&
                rep_j.at("topology").at("valid") == true &&
                rep_j.at("skin_uv").at("valid") == true &&
                rep_j.at("deformation").at("all_required_zones_ready") == true,
            "retopologize_character_document JSON contract failed");
      rejects([&] {
        (void)retopologize_character_document(R"({"schema":"wrong.schema"})");
      }, "wrong topology JSON schema accepted");
    }

    std::cout << "character_topology_tests PASS (" << checks << " checks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
