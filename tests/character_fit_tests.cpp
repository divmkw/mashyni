#include "meshyni/character_fit.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/reference_fit.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace meshyni;
using namespace meshyni::character_anatomy;
using namespace meshyni::character_fit;

namespace {
int checks = 0;

void check(bool ok, const char* msg) {
  ++checks;
  if (!ok)
    throw std::runtime_error(std::string("character_fit_tests FAIL: ") + msg);
}

template <class Fn> void rejects(Fn fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, msg);
}

struct OracleCam {
  Vec3 right, up, back, target;
  double scale, dist;
  int w{512}, h{640};
  bool perspective{false};

  Vec2 project(Vec3 p) const {
    Vec3 d = p - target;
    double depth = dist - dot(back, d);
    double s = perspective ? scale / depth : scale;
    return {0.5 * w + s * dot(right, d), 0.5 * h - s * dot(up, d)};
  }

  ref::CalibratedCamera to_calibrated() const {
    ref::CalibratedCamera c;
    c.width = w;
    c.height = h;
    c.fx = c.fy = scale;
    c.cx = 0.5 * w;
    c.cy = 0.5 * h;
    c.pose.target = target;
    c.pose.position = target + back * dist;
    c.pose.up = up;
    c.projection =
        perspective ? ref::Projection::perspective : ref::Projection::orthographic;
    c.near_m = 0.1;
    c.far_m = 20.0;
    return c;
  }
};

OracleCam orbit_cam(double yaw_rad, double pitch_rad, bool persp, Vec3 target = {0.0, 0.92, 0.0}) {
  double cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  double cp = std::cos(pitch_rad), sp = std::sin(pitch_rad);
  return {{cy, 0.0, -sy},
          {-sy * sp, cp, -cy * sp},
          {cp * sy, sp, cp * cy},
          target,
          persp ? 900.0 : 260.0,
          3.2,
          512,
          640,
          persp};
}

ref::Mask oracle_silhouette(const Mesh& m, const OracleCam& cam) {
  ref::Mask mask{cam.w, cam.h, std::vector<std::uint8_t>(std::size_t(cam.w) * cam.h, 0)};
  auto edge = [](Vec2 a, Vec2 b, Vec2 p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
  };
  for (std::size_t t = 0; t < m.indices.size(); t += 3) {
    Vec2 a = cam.project(m.vertices[m.indices[t]].position);
    Vec2 b = cam.project(m.vertices[m.indices[t + 1]].position);
    Vec2 c = cam.project(m.vertices[m.indices[t + 2]].position);
    if (std::abs(edge(a, b, c)) < 1e-12)
      continue;
    int x0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x}))));
    int x1 = std::min(cam.w - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
    int y0 = std::max(0, int(std::floor(std::min({a.y, b.y, c.y}))));
    int y1 = std::min(cam.h - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
    for (int y = y0; y <= y1; ++y) {
      for (int x = x0; x <= x1; ++x) {
        Vec2 p{x + 0.5, y + 0.5};
        double e0 = edge(a, b, p), e1 = edge(b, c, p), e2 = edge(c, a, p);
        if ((e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0))
          mask.pixels[std::size_t(y) * cam.w + x] = 1;
      }
    }
  }
  return mask;
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--document") {
      std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
      if (!f || f.tellg() > 32 * 1024 * 1024)
        throw std::runtime_error("character_fit_tests: input missing or oversized");
      f.seekg(0);
      std::string content((std::istreambuf_iterator<char>(f)), {});
      std::cout << fit_character_document(content) << "\n";
      return 0;
    }
    if (argc != 1)
      throw std::runtime_error("usage: character_fit_tests [--document spec.json]");
    // 1. Original synthetic calibrated multiview character fit with held-out views.
    Proportions gt_props;
    gt_props.stature_m = 1.83;
    gt_props.head_to_body_ratio = 0.94;
    gt_props.shoulder_width = 1.13;
    gt_props.chest_depth = 1.09;
    gt_props.waist_width = 0.91;
    gt_props.hip_width = 1.08;
    gt_props.arm_length = 1.07;
    gt_props.leg_length = 1.06;
    gt_props.head_width = 1.05;
    gt_props.nose_projection = 1.14;
    const auto gt_char = build_character(gt_props);

    // 3 training cameras (`front`, `three_quarter_left`, `profile_left`)
    // + 2 held-out cameras (`oblique_front_right`, `three_quarter_back`).
    const std::vector<OracleCam> cams{
        orbit_cam(0.00, 0.02, false),
        orbit_cam(0.64, 0.08, true),
        orbit_cam(1.52, 0.00, false),
        orbit_cam(-0.72, 0.07, true),
        orbit_cam(2.58, -0.05, false),
    };
    const std::vector<std::string> cam_names{
        "front", "three_quarter_left", "profile_left", "held_out_oblique_right", "held_out_back"};

    FitRequest req;
    req.initial_proportions = Proportions{};
    req.active_parameters = {
        {"stature_m"},     {"head_to_body_ratio"}, {"shoulder_width"}, {"chest_depth"},
        {"waist_width"},   {"hip_width"},          {"arm_length"},     {"leg_length"},
        {"head_width"},    {"nose_projection"},
    };
    req.options.huber_px = 1.5;
    req.options.outer_iterations = 3;
    req.options.max_inner_iterations = 48;

    for (std::size_t vi = 0; vi < cams.size(); ++vi) {
      FitView fv;
      fv.name = cam_names[vi];
      fv.camera = cams[vi].to_calibrated();
      fv.held_out = (vi >= 3);
      fv.calibration.kind = CalibrationKind::MetricCalibrated;
      fv.silhouette = oracle_silhouette(gt_char.skin, cams[vi]);
      fv.auto_select_silhouette_support = (vi == 0 || vi == 2);
      fv.silhouette_weight = 0.25;
      if (vi == 0) {
        // Metadata proving appearance lighting is kept separate & flagged, never geometry.
        fv.appearance.has_reference_color = true;
        fv.appearance.image_label = "synthetic_front_sheet_color_label";
        fv.appearance.has_baked_scene_lighting = true;
        fv.appearance.de_lighted = false;
        fv.appearance.treat_color_as_geometry = false;
      }
      req.views.push_back(std::move(fv));
    }

    const std::vector<std::string> lm_names{
        "head.crown",
        "head.occiput",
        "face.nose_tip",
        "face.chin_menton",
        "eye.left.upper_mid",
        "eye.right.upper_mid",
        "mouth.upper_cupid",
        "ear.left.helix_top",
        "neck.suprasternal_notch",
        "neck.c7",
        "torso.sternum_mid",
        "torso.navel",
        "torso.pelvis_pubic",
        "torso.sacrum",
        "shoulder.left.acromion",
        "shoulder.right.acromion",
        "elbow.left.olecranon",
        "wrist.left.center",
        "hand.left.middle_tip",
        "hip.left.greater_trochanter",
        "knee.left.patella",
        "ankle.left.malleolus_lat",
        "foot.left.heel",
        "foot.left.big_toe_tip",
    };

    for (std::size_t vi = 0; vi < cams.size(); ++vi) {
      for (std::size_t li = 0; li < lm_names.size(); ++li) {
        const auto& lname = lm_names[li];
        std::size_t vid = gt_char.landmarks.at(lname).vertex_index;
        Vec3 pos = gt_char.skin.vertices[vid].position;
        Vec3 nrm = gt_char.skin.vertices[vid].normal;
        LandmarkAnnotation ann;
        ann.landmark_name = lname;
        ann.vertex_index = vid;
        ann.view_index = vi;
        bool back_facing = dot(nrm, cams[vi].back) < -0.15;
        if (back_facing) {
          ann.visibility = facefit::Visibility::occluded;
          ann.pixel = {9999.0, -9999.0};
        } else {
          ann.pixel = cams[vi].project(pos);
          // Add bounded sub-pixel noise on training views.
          if (vi < 3) {
            ann.pixel.x += 0.14 * std::sin(2.1 * double(li) + double(vi));
            ann.pixel.y += 0.14 * std::cos(1.7 * double(li) + double(vi));
          }
          // Inject two training outliers to verify Huber robustness.
          if (vi == 1 && (li == 11 || li == 17)) {
            ann.pixel.x += 12.0;
            ann.pixel.y -= 9.0;
          }
          if (li == 19) {
            ann.visibility = facefit::Visibility::uncertain;
            ann.weight = 0.5;
          }
        }
        req.annotations.push_back(std::move(ann));
      }
    }

    FitResult fit = fit_character(req);
    check(fit.converged && fit.data_rank == req.active_parameters.size(),
          "character fit did not converge with full rank");
    check(fit.reference_color_isolated && !fit.hygiene_warnings.empty(),
          "baked lighting hygiene warning missing");
    check(!fit.synthetic_surface.has_value(),
          "synthetic_surface must stay nullopt before explicit ground-truth call");

    std::cout << "Recovered proportions: " << proportions_to_json_string(fit.fitted_proportions) << "\n";
    check(std::abs(fit.fitted_proportions.stature_m - gt_props.stature_m) < 0.015,
          "stature recovery failed");
    check(std::abs(fit.fitted_proportions.shoulder_width - gt_props.shoulder_width) < 0.020,
          "shoulder_width recovery failed");
    check(std::abs(fit.fitted_proportions.hip_width - gt_props.hip_width) < 0.020,
          "hip_width recovery failed");
    check(std::abs(fit.fitted_proportions.arm_length - gt_props.arm_length) < 0.020,
          "arm_length recovery failed");
    check(std::abs(fit.fitted_proportions.leg_length - gt_props.leg_length) < 0.020,
          "leg_length recovery failed");
    check(std::abs(fit.fitted_proportions.head_width - gt_props.head_width) < 0.025,
          "head_width recovery failed");
    check(std::abs(fit.fitted_proportions.nose_projection - gt_props.nose_projection) < 0.030,
          "nose_projection recovery failed");
    check(validate_character(fit.fitted_character, false).valid(),
          "fitted character mesh failed anatomical validation");

    // Check held-out 3.8B/3.8G quantitative acceptance targets!
    for (std::size_t vi : {3u, 4u}) {
      const auto& vr = fit.per_view[vi];
      std::cout << "Held-out view '" << vr.name << "': median_px=" << *vr.median_px
                << " median_bbox_frac=" << *vr.median_bbox_fraction
                << " median_mm=" << *vr.median_mm
                << " iou_before=" << *vr.silhouette_iou_before
                << " iou_after=" << *vr.silhouette_iou_after << "\n";
      check(vr.held_out && vr.metric_scale_known && vr.median_mm.has_value(),
            "held-out view calibration metadata missing");
      check(*vr.median_bbox_fraction <= 0.02,
            "held-out median landmark error exceeded 2% bbox diagonal");
      check(*vr.silhouette_iou_after >= 0.90 &&
                *vr.silhouette_iou_after > *vr.silhouette_iou_before,
            "held-out silhouette IoU failed >= 0.90 target");
    }

    // Evaluate explicit synthetic surface deviation & cross-check SpatialTriGrid vs ref::point_surface_mm.
    evaluate_synthetic_surface_residuals(fit, gt_char.skin);
    check(fit.synthetic_surface.has_value(), "synthetic surface metrics missing");
    std::cout << "Synthetic surface deviation: p50=" << fit.synthetic_surface->p50_mm
              << " mm p95=" << fit.synthetic_surface->p95_mm
              << " mm p95_bbox_frac=" << fit.synthetic_surface->p95_bbox_fraction << "\n";
    check(fit.synthetic_surface->p95_bbox_fraction <= 0.01,
          "synthetic surface p95 exceeded 1% bbox diagonal");

    // Cross-check 25 stratified vertices directly against ref::point_surface_mm oracle!
    {
      std::vector<Vec3> sample_q;
      std::vector<std::size_t> sample_ids;
      std::size_t step = std::max<std::size_t>(1, fit.fitted_character.skin.vertices.size() / 25);
      for (std::size_t i = 0; i < fit.fitted_character.skin.vertices.size() && sample_q.size() < 25;
           i += step) {
        sample_q.push_back(fit.fitted_character.skin.vertices[i].position);
        sample_ids.push_back(i);
      }
      auto oracle_mm = ref::point_surface_mm(sample_q, gt_char.skin);
      // Verify per-vertex closest distance matches oracle within numerical precision:
      // (Note: per-region / global p95 uses the exact same tri_dist2 kernel).
      check(oracle_mm.size() == sample_q.size(), "oracle size mismatch");
      // Independent exhaustive closest-triangle reference, not just a sanity
      // cap on the reference itself. Score the same sampled vertices natively.
      FitResult subset;
      for(auto id:sample_ids) {
        subset.fitted_character.skin.vertices.push_back(fit.fitted_character.skin.vertices[id]);
        subset.fitted_character.vertex_regions.push_back(fit.fitted_character.vertex_regions[id]);
      }
      evaluate_synthetic_surface_residuals(subset,gt_char.skin);
      std::sort(oracle_mm.begin(),oracle_mm.end());
      const double q=.95*(oracle_mm.size()-1);
      const auto lower=std::size_t(q);
      const double ref95=std::lerp(oracle_mm[lower],oracle_mm[lower+1],q-lower);
      check(std::abs(subset.synthetic_surface->p95_mm-ref95)<1e-7 &&
            std::abs(subset.synthetic_surface->max_mm-oracle_mm.back())<1e-7,
            "accelerated synthetic surface scores do not match brute-force oracle");
      double max_oracle_mm = *std::max_element(oracle_mm.begin(), oracle_mm.end());
      check(max_oracle_mm < 25.0, "sampled fitted vertex deviated unexpectedly far from synthetic GT");
    }

    // 2. Zero held-out and zero occlusion leakage verification.
    {
      auto perturbed = req;
      for (auto& a : perturbed.annotations) {
        if (perturbed.views[a.view_index].held_out)
          a.pixel.x += 25.0;
        if (a.visibility == facefit::Visibility::occluded)
          a.pixel.y -= 500.0;
      }
      auto fit2 = fit_character(perturbed);
      check(fit2.fitted_proportions.stature_m == fit.fitted_proportions.stature_m &&
                fit2.fitted_proportions.shoulder_width == fit.fitted_proportions.shoulder_width &&
                fit2.fitted_proportions.nose_projection == fit.fitted_proportions.nose_projection,
            "held-out or occluded perturbation leaked into fit");
      check(*fit2.per_view[3].median_px > 15.0,
            "held-out pixel perturbation did not show up in held-out residual");
    }

    // 3. Semantic region confidence & unobserved hidden anatomy labeling test.
    {
      FitRequest obs_req;
      obs_req.active_parameters = {{"shoulder_width"}, {"arm_length"}};
      for (std::size_t vi : {0u, 1u}) {
        FitView fv;
        fv.name = cam_names[vi];
        fv.camera = cams[vi].to_calibrated();
        obs_req.views.push_back(fv);
      }
      // Observe ONLY Left Shoulder, Left Elbow, Left Wrist across BOTH views!
      for (std::size_t vi = 0; vi < 2; ++vi) {
        for (const char* ln :
             {"shoulder.left.acromion", "elbow.left.olecranon", "wrist.left.center"}) {
          std::size_t vid = gt_char.landmarks.at(ln).vertex_index;
          obs_req.annotations.push_back(
              {ln, vid, vi, cams[vi].project(gt_char.skin.vertices[vid].position)});
        }
      }
      auto obs_fit = fit_character(obs_req);
      const auto& sh_l = obs_fit.per_region[static_cast<std::size_t>(SemanticRegion::ShoulderLeft)];
      const auto& sh_r = obs_fit.per_region[static_cast<std::size_t>(SemanticRegion::ShoulderRight)];
      const auto& toes_r = obs_fit.per_region[static_cast<std::size_t>(SemanticRegion::ToesRight)];
      check(sh_l.confidence == ConfidenceLevel::High && !sh_l.unobserved_hidden_anatomy,
            "multiview observed ShoulderLeft must be High confidence");
      check(sh_r.confidence == ConfidenceLevel::Low && sh_r.unobserved_hidden_anatomy &&
                sh_r.inferred_from_prior_only,
            "unobserved contralateral ShoulderRight must be Low confidence (symmetry inferred)");
      check(toes_r.confidence == ConfidenceLevel::Unobserved && toes_r.unobserved_hidden_anatomy &&
                toes_r.inferred_from_prior_only,
            "hidden ToesRight must be Unobserved");

      // Turning off bilateral_symmetry_prior drops ShoulderRight to Unobserved.
      obs_req.options.bilateral_symmetry_prior = false;
      auto obs_nosym = fit_character(obs_req);
      check(obs_nosym.per_region[static_cast<std::size_t>(SemanticRegion::ShoulderRight)].confidence ==
                ConfidenceLevel::Unobserved,
            "ShoulderRight without symmetry prior must be Unobserved");
    }

    // 4. Weak-perspective camera calibration & strict gating of millimeter precision.
    {
      const auto base_char = build_character();
      const auto weak_gt = orbit_cam(0.55, 0.10, false);
      FitRequest wreq;
      wreq.active_parameters = {{"shoulder_width"}, {"stature_m"}};
      FitView v0;
      v0.name = "front_weak";
      v0.camera.width = weak_gt.w;
      v0.camera.height = weak_gt.h;
      v0.calibration.kind = CalibrationKind::WeakPerspective;
      v0.calibration.scale_uncertainty_fraction = 0.15;
      v0.weak_seed = facefit::PoseSeed{0.0, -0.3, 0.0, 220.0, 245.0, 540.0};
      for (const char* anchor_ln :
           {"head.crown", "torso.sternum_mid", "torso.pelvis_pubic", "knee.left.patella",
            "knee.right.patella", "shoulder.left.acromion", "shoulder.right.acromion"}) {
        Vec3 pt = base_char.skin.vertices[base_char.landmarks.at(anchor_ln).vertex_index].position;
        v0.pose_anchors.push_back({pt, weak_gt.project(pt), 1.0});
      }
      FitView v1;
      v1.name = "profile_weak";
      v1.camera = cams[2].to_calibrated();
      v1.calibration.kind = CalibrationKind::WeakPerspective;
      v1.calibration.scale_uncertainty_fraction = 0.15;
      wreq.views = {v0, v1};

      for (const char* ln :
           {"face.nose_tip", "elbow.left.olecranon", "elbow.right.olecranon",
            "hand.left.middle_tip", "foot.left.heel", "torso.navel"}) {
        std::size_t vid = gt_char.landmarks.at(ln).vertex_index;
        Vec3 pos = gt_char.skin.vertices[vid].position;
        wreq.annotations.push_back({ln, vid, 0, weak_gt.project(pos)});
        wreq.annotations.push_back({ln, vid, 1, cams[2].project(pos)});
      }
      auto wfit = fit_character(wreq);
      check(!wfit.per_view[0].metric_scale_known && !wfit.per_view[0].median_mm.has_value() &&
                !wfit.per_view[1].median_mm.has_value(),
            "weak-perspective view must not report metric mm");
    }

    // 5. Non-destructive revision recording & local observed-region refinement.
    {
      auto doc = CharacterDocument::create(Proportions{}, "base");
      const auto r1 = doc.head_revision();
      auto local_req = req;
      local_req.options.allow_local_region_refinement = true;
      local_req.options.outer_iterations = 2;
      auto lfit = fit_character(local_req);
      const auto r2 = record_fit_revision(doc, r1, lfit, "multiview_fit");
      check(r2 > r1 && doc.revision(r1).tag == "base", "revision history overwritten");
      const auto eval_r2 = doc.evaluate(r2);
      check(validate_character(eval_r2, false).valid(),
            "recorded fit revision failed anatomical validation");
    }

    // 6. Bounded JSON document contract ("meshyni.character_fit.v1") & negative rejections.
    {
      Proportions gt2_props;
      gt2_props.stature_m = 1.82;
      gt2_props.shoulder_width = 1.14;
      const auto gt2_char = build_character(gt2_props);

      nlohmann::json j = {
          {"schema", "meshyni.character_fit.v1"},
          {"active_parameters", {"shoulder_width", "stature_m"}},
          {"views", nlohmann::json::array()},
          {"annotations", nlohmann::json::array()},
          {"synthetic_ground_truth_proportions",
           nlohmann::json::parse(character_anatomy::proportions_to_json_string(gt2_props))},
      };
      for (std::size_t vi : {0u, 1u, 3u}) {
        auto c = cams[vi].to_calibrated();
        j["views"].push_back({
            {"name", cam_names[vi]},
            {"width", c.width},
            {"height", c.height},
            {"held_out", vi == 3u},
            {"camera",
             {{"projection", c.projection == ref::Projection::perspective ? "perspective"
                                                                          : "orthographic"},
              {"position", {c.pose.position.x, c.pose.position.y, c.pose.position.z}},
              {"target", {c.pose.target.x, c.pose.target.y, c.pose.target.z}},
              {"up", {c.pose.up.x, c.pose.up.y, c.pose.up.z}},
              {"fx", c.fx},
              {"fy", c.fy},
              {"cx", c.cx},
              {"cy", c.cy}}},
        });
      }
      const std::vector<std::size_t> map_v{0u, 1u, 3u};
      for (std::size_t local_vi = 0; local_vi < map_v.size(); ++local_vi) {
        std::size_t vi = map_v[local_vi];
        for (const char* ln :
             {"head.crown", "shoulder.left.acromion", "shoulder.right.acromion",
              "torso.pelvis_pubic", "foot.left.heel"}) {
          std::size_t vid = gt2_char.landmarks.at(ln).vertex_index;
          Vec2 px = cams[vi].project(gt2_char.skin.vertices[vid].position);
          j["annotations"].push_back(
              {{"view", local_vi}, {"landmark", ln}, {"pixel", {px.x, px.y}}});
        }
      }
      auto rep = nlohmann::json::parse(fit_character_document(j.dump()));
      check(rep.at("schema") == "meshyni.character_fit.report.v1" &&
                rep.at("converged") == true &&
                rep.at("reference_color_isolated") == true &&
                rep.at("views")[2].at("median_bbox_fraction").get<double>() <= 0.02 &&
                rep.at("synthetic_surface").at("p95_bbox_fraction").get<double>() <= 0.01,
            "character_fit JSON contract failed acceptance metrics");
    }

    // Second phenotype, different camera set, narrower head/reduced projection.
    // Raw oracle landmarks and an independent triangle mask rasterizer differ
    // from production projection and raster paths. No held-out geometry enters
    // the optimizer. Check facial scale in millimetres as well as full-body IoU.
    {
      Proportions alternate;
      alternate.head_width=.946; alternate.nose_projection=.884;
      auto subject=build_character(alternate);
      FitRequest challenge;
      challenge.active_parameters={{"head_width"},{"nose_projection"}};
      const std::array<OracleCam,4> cs={orbit_cam(-.18,-.04,false),
          orbit_cam(-1.35,.08,true),orbit_cam(.81,.15,true),orbit_cam(2.82,.03,false)};
      for(std::size_t vi=0;vi<cs.size();++vi) {
        FitView v;
        v.name="narrow_head_"+std::to_string(vi); v.camera=cs[vi].to_calibrated();
        v.held_out=vi>=2; v.silhouette=oracle_silhouette(subject.skin,cs[vi]);
        challenge.views.push_back(std::move(v));
        for(const char* n: {"face.nose_tip","face.chin_menton","ear.right.helix_top",
                            "ear.left.helix_top","mouth.upper_cupid","eye.left.upper_mid"}) {
          auto id=subject.landmarks.at(n).vertex_index;
          challenge.annotations.push_back({n,id,vi,cs[vi].project(subject.skin.vertices[id].position)});
        }
      }
      auto observed=fit_character(challenge);
      check(std::abs(observed.fitted_proportions.head_width-alternate.head_width)<.01 &&
            std::abs(observed.fitted_proportions.nose_projection-alternate.nose_projection)<.01,
            "alternate narrower face parameter recovery failed");
      for(auto vi:{2u,3u}) {
        const auto& v=observed.per_view[vi];
        check(v.held_out && *v.median_mm<1.0 && *v.silhouette_iou_after>.98,
              "unseen reverse-side face projection or silhouette lost detail");
        std::cout<<"Reverse phenotype held-out "<<v.name<<": median_mm="<<*v.median_mm
                 <<" iou="<<*v.silhouette_iou_after<<"\n";
      }
    }
    // Rejections:
    rejects([&] {
      auto bad = req;
      bad.views[0].appearance.treat_color_as_geometry = true;
      (void)fit_character(bad);
    }, "color-as-geometry must be rejected");

    rejects([&] {
      auto bad = req;
      bad.views[1].camera = bad.views[0].camera;
      bad.views[2].camera = bad.views[0].camera;
      (void)fit_character(bad);
    }, "collinear/duplicate training views must be rejected");

    rejects([&] {
      FitRequest bad;
      bad.active_parameters = {{"foot_scale"}};
      bad.views = {req.views[0], req.views[1]};
      bad.views[0].silhouette.reset();
      bad.views[1].silhouette.reset();
      // Only observe head.crown while asking to fit foot_scale -> rank deficient!
      std::size_t vid = gt_char.landmarks.at("head.crown").vertex_index;
      bad.annotations.push_back(
          {"head.crown", vid, 0, cams[0].project(gt_char.skin.vertices[vid].position)});
      bad.annotations.push_back(
          {"head.crown", vid, 1, cams[1].project(gt_char.skin.vertices[vid].position)});
      (void)fit_character(bad);
    }, "rank-deficient unobservable foot_scale parameter must be rejected");

    rejects([&] {
      (void)fit_character_document(R"({"schema":"meshyni.bad.v0"})");
    }, "bad JSON schema must be rejected");

    std::cout << "character_fit_tests PASS (" << checks << " checks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
