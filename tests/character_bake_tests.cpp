#include "meshyni/character_bake.hpp"
#include "meshyni/character_topology.hpp"
#include "meshyni/rt_scene.hpp"
#include "meshyni/rt_trace_shared.hpp"
#include "meshyni/scene_io.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace meshyni;
using namespace meshyni::character_anatomy;
using namespace meshyni::character_topology;
using namespace meshyni::character_bake;
namespace fs = std::filesystem;

namespace {
int checks = 0;

void check(bool ok, const char* msg) {
  ++checks;
  if (!ok)
    throw std::runtime_error(std::string("character_bake_tests FAIL: ") + msg);
}

void near(double a, double b, double tol, const char* msg) {
  if (std::abs(a - b) > tol) {
    throw std::runtime_error(std::string("character_bake_tests NEAR FAIL (") + msg +
                             ": got " + std::to_string(a) + " vs " + std::to_string(b) + ")");
  }
  ++checks;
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

struct TempDir {
  fs::path path;
  TempDir() {
    for (int i = 0; i < 16; ++i) {
      auto p = fs::temp_directory_path() /
               ("meshyni_char_bake_" + std::to_string(std::random_device{}()));
      if (fs::create_directory(p)) {
        path = p;
        return;
      }
    }
    throw std::runtime_error("cannot create temp directory");
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

Mesh make_analytic_patch(double dz = 0.0, double slope = 0.0) {
  Mesh m;
  m.name = "analytic_patch";
  const Vec3 n{-slope / std::sqrt(1.0 + slope * slope), 0.0,
               1.0 / std::sqrt(1.0 + slope * slope)};
  for (Vec2 u : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}})
    m.vertices.push_back({{u.x, u.y, dz + slope * u.x}, n, u, {}});
  m.indices = {0, 1, 2, 0, 2, 3};
  return m;
}

Mesh make_cylindrical_limb_tube(double radius, double height, unsigned segs, unsigned rings) {
  Mesh m;
  m.name = "rig_limb";
  for (unsigned j = 0; j <= rings; ++j) {
    double y = height * double(j) / double(rings);
    for (unsigned i = 0; i < segs; ++i) {
      double th = 2.0 * std::numbers::pi * double(i) / double(segs);
      Vec3 n{std::cos(th), 0.0, std::sin(th)};
      m.vertices.push_back({{radius * n.x, y, radius * n.z}, n, {}, {}});
    }
  }
  auto vid = [&](unsigned j, unsigned i) {
    return static_cast<std::uint32_t>(j * segs + (i % segs));
  };
  for (unsigned j = 0; j < rings; ++j) {
    for (unsigned i = 0; i < segs; ++i) {
      auto a = vid(j, i), b = vid(j, i + 1), c = vid(j + 1, i + 1), d = vid(j + 1, i);
      m.indices.insert(m.indices.end(), {a, c, b, a, d, c});
    }
  }
  // Cap bottom and top to form closed manifold mesh.
  auto bot_c = static_cast<std::uint32_t>(m.vertices.size());
  m.vertices.push_back({{0, 0, 0}, {0, -1, 0}, {}, {}});
  auto top_c = static_cast<std::uint32_t>(m.vertices.size());
  m.vertices.push_back({{0, height, 0}, {0, 1, 0}, {}, {}});
  for (unsigned i = 0; i < segs; ++i) {
    m.indices.insert(m.indices.end(), {bot_c, vid(0, i), vid(0, i + 1)});
    m.indices.insert(m.indices.end(), {top_c, vid(rings, i + 1), vid(rings, i)});
  }
  return m;
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--document") {
      std::ifstream f(argv[2], std::ios::binary);
      if (!f)
        throw std::runtime_error("cannot open bake document");
      std::ostringstream ss;
      ss << f.rdbuf();
      auto j = nlohmann::json::parse(ss.str());
      std::string payload =
          j.contains("bake_request") ? j.at("bake_request").dump() : ss.str();
      std::cout << bake_character_document(payload) << "\n";
      return 0;
    }

    // 1. Analytic tangent-space normal, signed displacement, albedo, roughness & P2 shader load verification.
    {
      Mesh low = make_analytic_patch(0.0, 0.0);
      const double slope = 0.25;
      const double offset = 0.012;
      Mesh hi = make_analytic_patch(offset, slope);

      HighSurfaceSource hsrc;
      hsrc.mesh = hi;
      hsrc.has_explicit_albedo_source = true;
      hsrc.has_explicit_roughness_source = true;
      hsrc.vertex_albedo_linear = {{0.2, 0.3, 0.4}, {0.8, 0.3, 0.4}, {0.8, 0.7, 0.4}, {0.2, 0.7, 0.4}};
      hsrc.vertex_roughness = {0.2, 0.6, 0.8, 0.4};

      BakeOptions opts;
      opts.resolution = 64;
      opts.max_cage_distance_m = 0.5;
      opts.gutter_dilation_px = 0;
      opts.export_ppm_maxval = 65535;
      auto baked = bake_character_maps(low, hsrc, {}, {}, {}, {}, opts);
      check(baked.diagnostics.covered_texels == 64u * 64u &&
                baked.diagnostics.hit_texels == 64u * 64u &&
                baked.diagnostics.missed_texels == 0,
            "analytic bake coverage mismatch");

      for (unsigned y = 0; y < 64; ++y) {
        for (unsigned x = 0; x < 64; ++x) {
          std::size_t idx = std::size_t(y) * 64 + x;
          double u = (double(x) + 0.5) / 64.0;
          double v = (double(y) + 0.5) / 64.0;
          near(baked.displacement_m[idx], offset + slope * u, 1e-5, "analytic signed displacement");
          near(baked.normal_rgb[idx].x,
               0.5 - 0.5 * slope / std::sqrt(1.0 + slope * slope), 1e-6, "analytic tangent normal x");
          near(baked.normal_rgb[idx].y, 0.5, 1e-6, "analytic tangent normal y");
          near(baked.albedo_linear[idx].x, 0.2 + 0.6 * u, 1e-6, "analytic albedo x");
          near(baked.albedo_linear[idx].y, 0.3 + 0.4 * v, 1e-6, "analytic albedo y");
          near(baked.roughness[idx], 0.2 * (1 - u) * (1 - v) + 0.6 * u * (1 - v) +
                                         0.8 * u * v + 0.4 * (1 - u) * v,
               1e-4, "analytic roughness");
        }
      }

      // Export to disk and verify Meshyni P2 texture loader + trace_mapped_normal integration!
      TempDir tmp;
      auto bundle_dir = tmp.path / "analytic_bundle";
      auto exp = export_bake_bundle(bundle_dir, baked, 65535);
      check(exp.normal_file == "normal.ppm" && exp.albedo_file == "albedo.ppm",
            "analytic bake bundle filenames mismatch");
      Scene sc;
      Material mat;
      mat.name = "baked_patch";
      mat.base_color_texture = "analytic_bundle/albedo.ppm";
      mat.normal_texture = "analytic_bundle/normal.ppm";
      sc.materials = {mat};
      sc.meshes = {low};
      sc.nodes.push_back({"patch", -1, {}, {0}});
      sc.camera = {{0.5, 0.5, 2.0}, {0.5, 0.5, 0.0}, {0, 1, 0}, 45.0};
      save_scene(sc, tmp.path / "scene.json");

      auto loaded = load_scene(tmp.path / "scene.json");
      auto packed = rt::pack_scene(loaded);
      rt::populate_textures(packed, loaded, tmp.path);
      auto view = packed.view();
      auto mapped_n = rt::trace_mapped_normal(
          view, packed.materials[0], packed.triangles[0], {0.5f, 0.5f}, {0.0f, 0.0f, 1.0f});
      const float expected_nx = static_cast<float>(-slope / std::sqrt(1.0 + slope * slope));
      near(mapped_n.x, expected_nx, 1e-3, "P2 trace_mapped_normal parity on baked normal.ppm");

      // Split the diagonal into two disjoint charts; rotate the second tangent
      // axes by +90 degrees so merely comparing RGB values cannot pass.
      Mesh split=low;
      split.vertices.push_back(low.vertices[0]);split.vertices.push_back(low.vertices[2]);
      split.indices={0,1,2,4,5,3};
      for(auto i:{0,1,2}) { auto& uv=split.vertices[i].uv; uv={.03+.42*uv.x,.03+.42*uv.y}; }
      for(auto i:{4,5,3}) { auto& uv=split.vertices[i].uv; uv={.96-.42*uv.y,.53+.42*uv.x}; }
      const std::vector<std::uint32_t> ids={0,1,2,3,0,2};
      const std::vector<ExplicitSeamEdge> seam={{0,2,SeamKind::TopologicalCut}};
      auto rotated=bake_character_maps(split,hsrc,{},{},seam,ids,opts);
      check(rotated.diagnostics.sampled_seam_pairs==2 && rotated.diagnostics.unresolved_seam_pairs==0,
            "rotated analytic atlas did not sample both seam endpoints");
      check(rotated.diagnostics.max_seam_source_normal_jump_deg<1e-4 &&
            rotated.diagnostics.max_seam_normal_jump_deg<0.01 &&
            rotated.diagnostics.max_seam_jump_residual_deg<0.01,
            "rotated analytic chart introduced a world-space seam");
      (void)export_bake_bundle(tmp.path/"rotated",rotated,65535);
      sc.meshes[0]=split;sc.materials[0].normal_texture="rotated/normal.ppm";
      auto rotated_rt=rt::pack_scene(sc);rt::populate_textures(rotated_rt,sc,tmp.path);
      for(unsigned f=0;f<2;++f){
        Vec2 cu{};
        for(unsigned k=0;k<3;++k){auto uv=split.vertices[split.indices[3*f+k]].uv;cu.x+=uv.x/3;cu.y+=uv.y/3;}
        auto wn=rt::trace_mapped_normal(rotated_rt.view(),rotated_rt.materials[0],rotated_rt.triangles[f],
                                        {float(cu.x),float(cu.y)},{0.f,0.f,1.f});
        near(wn.x,expected_nx,1e-3,"rotated chart P2 world normal x");
        near(wn.y,0.,1e-3,"rotated chart P2 world normal y");
      }
      // Generated charts must be positive-winding; a real reflection cannot be
      // labeled acceptable because a tangent frame happens to be reconstructible.
      for(auto i:{4,5,3}) split.vertices[i].uv.x=1.5-split.vertices[i].uv.x;
      check(inspect_character_uvs(split,64).flipped==1,"did not detect mirrored chart");
      rejects([&]{(void)bake_character_maps(split,hsrc,{},{},seam,ids,opts);},
              "generated atlas accepted a mirrored island");
    }

    // 2. Full High-res (res=2 186k tris) -> Medium (res=1) & Low LOD multi-channel bake + correspondence.
    {
      Proportions p_high{};
      p_high.resolution = 2;
      const auto high_ch = build_character(p_high);
      HighSurfaceSource high_src;
      high_src.mesh = high_ch.skin;
      high_src.vertex_regions = high_ch.vertex_regions;
      high_src.triangle_regions = high_ch.triangle_regions;
      high_src.has_explicit_albedo_source = true;
      high_src.has_explicit_roughness_source = true;
      high_src.vertex_albedo_linear.resize(high_src.mesh.vertices.size());
      high_src.vertex_roughness.resize(high_src.mesh.vertices.size());

      // Sculpt smooth analytical torso/cheek relief (+3.5 mm) & synthetic vertex albedo/roughness.
      for (std::size_t i = 0; i < high_src.mesh.vertices.size(); ++i) {
        Vec3 pos = high_src.mesh.vertices[i].position;
        auto reg = high_src.vertex_regions[i];
        double bump =
            0.0035 * std::exp(-(pos.x * pos.x / 0.012 + (pos.y - 1.24) * (pos.y - 1.24) / 0.012));
        if (reg == SemanticRegion::TorsoUpper)
          high_src.mesh.vertices[i].position = pos + high_src.mesh.vertices[i].normal * bump;
        if (reg == SemanticRegion::LipUpper || reg == SemanticRegion::LipLower) {
          high_src.vertex_albedo_linear[i] = {0.42, 0.16, 0.15};
          high_src.vertex_roughness[i] = 0.32;
        } else if (is_head_region(reg)) {
          high_src.vertex_albedo_linear[i] = {0.58, 0.39, 0.31};
          high_src.vertex_roughness[i] = 0.46;
        } else {
          high_src.vertex_albedo_linear[i] = {0.53, 0.35, 0.28};
          high_src.vertex_roughness[i] = 0.57;
        }
      }
      // Recompute high normals after displacement.
      for (auto& v : high_src.mesh.vertices)
        v.normal = {};
      for (std::size_t f = 0; f < high_src.mesh.indices.size(); f += 3) {
        auto& a = high_src.mesh.vertices[high_src.mesh.indices[f]];
        auto& b = high_src.mesh.vertices[high_src.mesh.indices[f + 1]];
        auto& c = high_src.mesh.vertices[high_src.mesh.indices[f + 2]];
        Vec3 fn = cross(b.position - a.position, c.position - a.position);
        a.normal = a.normal + fn;
        b.normal = b.normal + fn;
        c.normal = c.normal + fn;
      }
      for (auto& v : high_src.mesh.vertices) {
        double l = std::hypot(v.normal.x, v.normal.y, v.normal.z);
        if (l > 1e-16)
          v.normal = v.normal * (1.0 / l);
      }

      Proportions p_med{};
      p_med.resolution = 1;
      const auto med_ch = build_character(p_med);
      UvUnwrapOptions uv_opts;
      uv_opts.resolution = 512;
      uv_opts.padding_px = 4;
      const auto med_asset = unwrap_character_uvs(med_ch, uv_opts);

      // Verify deterministic correspondence from Medium onto 186k-triangle res=2 High.
      CorrespondenceOptions copts;
      copts.max_distance_m = 0.03;
      const auto corr1 = build_correspondence(
          med_asset.character.skin, high_src, med_asset.character.vertex_regions, copts);
      const auto corr2 = build_correspondence(
          med_asset.character.skin, high_src, med_asset.character.vertex_regions, copts);
      check(corr1.matched_count == med_asset.character.skin.vertices.size(),
            "correspondence missed medium vertices");
      check(corr1.region_mismatch_count == 0, "region mismatch in semantic correspondence");
      check(corr1.deterministic_hash == corr2.deterministic_hash,
            "correspondence non-deterministic");

      // Bake multi-channel maps (normal, displacement, albedo, roughness) at 256x256 for fast unit test!
      BakeOptions bopts;
      bopts.resolution = 256;
      bopts.max_cage_distance_m = 0.025;
      bopts.gutter_dilation_px = 3;
      bopts.max_allowed_miss_fraction = 0.02;
      const auto char_bake = bake_character_maps(med_asset, high_src, bopts);
      std::cout << "Character res=2->res=1 bake: covered=" << char_bake.diagnostics.covered_texels
                << " hit_rate=" << char_bake.diagnostics.hit_rate
                << " rms_norm_deg=" << char_bake.diagnostics.rms_normal_angle_deg
                << " max_disp_mm=" << (1000.0 * char_bake.diagnostics.max_abs_displacement_m)
                << " seam_alb_jump=" << char_bake.diagnostics.max_seam_albedo_jump
                << " seam_norm_jump_deg=" << char_bake.diagnostics.max_seam_normal_jump_deg
                << "\n";

      check(char_bake.diagnostics.hit_rate >= 0.98, "character bake hit rate < 98%");
      check(char_bake.diagnostics.max_abs_displacement_m >= 0.0025 &&
                char_bake.diagnostics.max_abs_displacement_m <= 0.006,
            "character bake missed sculpted +3.5 mm torso relief");
      check(char_bake.diagnostics.rms_normal_angle_deg < 4.0,
            "character bake tangent normal error too high");

      // Export bundle + attach to Scene + verify v1 unsupported channel disclosure + load textures.
      TempDir tmp;
      auto bdir = tmp.path / "char_maps";
      auto exp = export_bake_bundle(bdir, char_bake, 255);
      auto attached = attach_baked_textures_to_scene(med_asset, exp, char_bake, "char_maps");
      check(attached.attached_channels.size() >= 2, "failed attaching albedo/normal channels");
      check(attached.unsupported_scene_v1_channels.size() == 2,
            "must disclose unsupported v1 roughness_texture & displacement_texture");

      save_scene(attached.scene, tmp.path / "character_textured.scene.json");
      auto loaded = load_scene(tmp.path / "character_textured.scene.json");
      auto packed = rt::pack_scene(loaded);
      rt::populate_textures(packed, loaded, tmp.path);
      check(packed.materials[0].texture >= 0 && packed.materials[0].normal_texture >= 0,
            "P2 rt::populate_textures failed loading character albedo/normal maps");
    }

    // 3. Rig weight & morph target transfer (exact provenance + cross-LOD decimated + truncation rejection).
    {
      Mesh limb = make_cylindrical_limb_tube(0.06, 0.80, 12, 8);
      AnimatedAsset src;
      src.scene.materials.push_back(Material{"skin", {0.6, 0.4, 0.35}, 0.0, 0.5, "", ""});
      src.scene.meshes.push_back(limb);
      // 3-node skeleton: root (0), mid_joint (1, y=0.4), tip_joint (2, y=0.8), mesh on node 0.
      src.scene.nodes = {
          {"root", -1, translation({0, 0, 0}), {0}},
          {"mid", 0, translation({0, 0.4, 0}), {}},
          {"tip", 1, translation({0, 0.4, 0}), {}},
      };
      src.rest_trs = {
          {{0, 0, 0}, {0, 0, 0, 1}, {1, 1, 1}},
          {{0, 0.4, 0}, {0, 0, 0, 1}, {1, 1, 1}},
          {{0, 0.4, 0}, {0, 0, 0, 1}, {1, 1, 1}},
      };
      Skin skin;
      skin.name = "limb_skin";
      skin.joints = {0, 1, 2};
      skin.inverse_bind = {translation({0, 0, 0}), translation({0, -0.4, 0}),
                           translation({0, -0.8, 0})};
      src.skins.push_back(skin);

      SkinBinding sb;
      sb.node = 0;
      sb.mesh = 0;
      sb.skin = 0;
      sb.vertices.resize(limb.vertices.size());
      MorphTarget bulge;
      bulge.positions.resize(limb.vertices.size());
      bulge.normals.resize(limb.vertices.size());
      for (std::size_t i = 0; i < limb.vertices.size(); ++i) {
        double y = limb.vertices[i].position.y / 0.80;
        double w0 = std::max(0.0, 1.0 - 2.0 * y);
        double w2 = std::max(0.0, 2.0 * y - 1.0);
        double w1 = 1.0 - w0 - w2;
        sb.vertices[i] = {{0, 1, 2, 0}, {w0, w1, w2, 0.0}};
        double radial = std::sin(std::numbers::pi * std::clamp(y, 0.0, 1.0));
        bulge.positions[i] = limb.vertices[i].normal * (0.015 * radial);
        bulge.normals[i] = {};
      }
      src.bindings.push_back(sb);
      src.morphs.push_back({0, {bulge}, {0.0}});
      src.node_morph_weights = {{0.0}, {}, {}};
      validate_asset(src);

      // 3a. Exact provenance transfer onto UV-split mesh.
      auto uv_limb = unwrap_manifold_mesh_uvs(limb);
      TransferredRigData exact_rig;
      WeightMorphTransferOptions wopts;
      auto split_asset = transfer_animated_asset(
          src, 0, uv_limb.mesh, uv_limb.split_to_canonical, {}, {}, wopts, &exact_rig);
      check(exact_rig.weight_report.valid() &&
                exact_rig.weight_report.exact_provenance_vertices == uv_limb.mesh.vertices.size() &&
                exact_rig.weight_report.max_weight_sum_deviation == 0.0,
            "exact UV-split weight transfer had unexpected loss");
      check(exact_rig.morph_report.valid() && exact_rig.morph_report.target_count == 1,
            "exact UV-split morph transfer failed");

      // Pose & deform check on transferred UV-split asset!
      Pose p = rest_pose(split_asset);
      p.local[1].rotation = quat_axis_angle({0, 0, 1}, 0.65);
      p.morph_weights[0][0] = 0.8;
      Scene baked_pose_sc = bake_pose(split_asset, p);
      auto def_rep = deformation_report(split_asset, baked_pose_sc, 3.0);
      check(def_rep.degenerate_triangles == 0 && def_rep.flagged_edges == 0,
            "posed UV-split transferred asset produced degenerate/overstretched edges");

      // 3b. Cross-LOD decimated weight + morph transfer via BVH correspondence.
      Mesh dec_limb = decimate_manifold_mesh(uv_limb.mesh, 0.45, true);
      check(dec_limb.indices.size() < uv_limb.mesh.indices.size(), "limb not decimated");
      TransferredRigData lod_rig;
      auto lod_asset = transfer_animated_asset(src, 0, dec_limb, {}, {}, {}, wopts, &lod_rig);
      check(lod_rig.weight_report.valid() &&
                lod_rig.weight_report.max_weight_sum_deviation <= 1e-5,
            "cross-LOD decimated skin weight normalization failed");
      check(lod_rig.morph_report.valid() &&
                lod_rig.morph_report.per_target[0].active_coverage_ratio > 0.6,
            "cross-LOD decimated morph coverage too low");
      Pose p_lod = rest_pose(lod_asset);
      p_lod.local[1].rotation = quat_axis_angle({0, 0, 1}, 0.65);
      p_lod.morph_weights[0][0] = 0.8;
      auto def_lod = deformation_report(lod_asset, bake_pose(lod_asset, p_lod), 3.0);
      check(def_lod.degenerate_triangles == 0, "decimated rigged mesh produced degenerate pose");

      // 3c. Reject excessive >4-joint weight truncation loss!
      Mesh single_tri;
      single_tri.vertices = {{{0, 0, 0}, {0, 0, 1}, {0, 0}, {}},
                             {{1, 0, 0}, {0, 0, 1}, {1, 0}, {}},
                             {{0, 1, 0}, {0, 0, 1}, {0, 1}, {}}};
      single_tri.indices = {0, 1, 2};
      SkinBinding six_joint_sb;
      six_joint_sb.vertices = {
          {{0, 1, 2, 3}, {0.35, 0.35, 0.15, 0.15}},
          {{2, 3, 4, 5}, {0.35, 0.35, 0.15, 0.15}},
          {{4, 5, 0, 1}, {0.35, 0.35, 0.15, 0.15}},
      };
      Mesh center_tri = single_tri;
      center_tri.vertices[0].position = {0.33, 0.33, 0.0};
      WeightMorphTransferOptions strict_trunc;
      strict_trunc.max_allowed_weight_truncation_loss = 0.02;
      rejects([&] {
        (void)transfer_skin_weights(single_tri, six_joint_sb, center_tri, {}, {}, {}, strict_trunc);
      }, "excessive >4-joint truncation loss was not rejected");

      WeightMorphTransferOptions permissive_trunc;
      permissive_trunc.max_allowed_weight_truncation_loss = 0.50;
      WeightTransferReport trunc_rep;
      auto transferred_trunc = transfer_skin_weights(
          single_tri, six_joint_sb, center_tri, {}, {}, {}, permissive_trunc, &trunc_rep);
      check(trunc_rep.vertices_with_truncated_joints > 0 &&
                trunc_rep.max_dropped_weight_per_vertex > 0.10,
            "truncation loss metrics not recorded accurately");
      std::vector<SemanticRegion> upper(3,SemanticRegion::LipUpper), lower(3,SemanticRegion::LipLower);
      rejects([&]{(void)transfer_skin_weights(single_tri,six_joint_sb,center_tri,{},upper,lower,permissive_trunc);},
              "fallback permitted transfer across protected lip slit");
      MeshMorph mm; MorphTarget mt; mt.positions.resize(3);mm.targets.push_back(mt);
      rejects([&]{(void)transfer_morph_targets(single_tri,mm,center_tri,{},upper,lower,permissive_trunc);},
              "fallback permitted morph transfer across protected lip slit");
      (void)transferred_trunc;
    }

    // 4. Hygiene & error rejections.
    {
      Mesh low = make_analytic_patch();
      HighSurfaceSource high;
      high.mesh = make_analytic_patch(0.01, 0.1);
      high.treat_color_as_geometry = true;
      rejects([&] { (void)bake_character_maps(low, high); },
              "treat_color_as_geometry=true must be rejected");

      high.treat_color_as_geometry = false;
      high.has_baked_scene_lighting = true;
      BakeOptions bo;
      bo.resolution = 32;
      // This case tests the baked-lighting warning, not cage rejection:
      // its plane intentionally ranges from 1 cm to 11 cm displacement.
      // z=0.01+0.10*u; with u=(column+0.5)/32, just five of
      // 32 columns lie inside the default 25 mm cage. The expected miss
      // fraction is therefore 27/32, far above the product's 2% limit.
      bo.max_cage_distance_m = 0.025;
      rejects([&] { (void)bake_character_maps(low,high,{},{},{},{},bo); },
              "25 mm cage must reject a sloped surface extending to 110 mm");
      bo.max_cage_distance_m = 0.12;
      auto warned = bake_character_maps(low, high, {}, {}, {}, {}, bo);
      check(warned.diagnostics.albedo_has_baked_lighting_warning &&
                !warned.diagnostics.warnings.empty(),
            "baked scene lighting warning not emitted");

      // Distant high mesh exceeding cage -> exceeds max_allowed_miss_fraction!
      high.mesh = make_analytic_patch(2.0, 0.0);
      bo.max_cage_distance_m = 0.05;
      bo.max_allowed_miss_fraction = 0.05;
      rejects([&] { (void)bake_character_maps(low, high, {}, {}, {}, {}, bo); },
              "excessive bake miss fraction must be rejected");

      // No-clobber export rejection.
      TempDir tmp;
      rejects([&] { (void)export_bake_bundle(tmp.path, warned); },
              "export_bake_bundle must not clobber existing directory");
      rejects([&] { (void)export_bake_bundle("../escape_dir", warned); },
              "export_bake_bundle must reject '..' traversal");
    }

    // 5. JSON document contract test.
    {
      nlohmann::json req{
          {"schema", "meshyni.character_bake.v1"},
          {"uv_resolution", 512},
          {"bake_resolution", 128},
          {"max_cage_distance_m", 0.025},
          {"sculpt_displacement_m", 0.003},
          {"synthetic_vertex_albedo", true}};
      auto rep = nlohmann::json::parse(bake_character_document(req.dump()));
      check(rep.at("schema") == "meshyni.character_bake.report.v1" &&
                rep.at("hit_rate").get<double>() >= 0.95 &&
                rep.at("max_abs_displacement_m").get<double>() >= 0.002,
            "bake_character_document JSON contract failed");
      rejects([&] {
        (void)bake_character_document(R"({"schema":"wrong.schema"})");
      }, "wrong bake JSON schema accepted");
    }

    std::cout << "character_bake_tests PASS (" << checks << " checks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
