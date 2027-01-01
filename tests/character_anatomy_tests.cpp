#include "meshyni/character_anatomy.hpp"
#include "meshyni/facial_pose.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/scene.hpp"
#include "meshyni/reference_fit.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

using namespace meshyni;
using namespace meshyni::character_anatomy;

namespace {
int checks = 0;

void check(bool ok, const char* msg) {
  ++checks;
  if (!ok)
    throw std::runtime_error(std::string("character_anatomy_tests FAIL: ") + msg);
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

double length(Vec3 v) { return std::hypot(v.x, v.y, v.z); }
} // namespace

int main() {
  try {
    // 1. Default neutral A-pose full character: topology, watertightness, volume,
    //    eyeball clearance, grounding, and full 3D triangle self-intersection scan.
    const Proportions base_p{};
    const auto base = build_character(base_p);
    const auto val = validate_character(base, /*check_self_intersections=*/true, 150000000);
    std::cout << "A-pose character: v=" << base.skin.vertices.size()
              << " f=" << base.skin.indices.size() / 3
              << " components=" << val.components
              << " boundary=" << val.boundary_edges
              << " volume_m3=" << val.signed_volume_m3
              << " globe_clearance_mm=(" << 1000.0 * val.min_globe_clearance_m[0] << ", "
              << 1000.0 * val.min_globe_clearance_m[1] << ")"
              << " min_y_mm=" << 1000.0 * val.min_foot_y_m
              << " self_ix=" << *val.self_intersections << "\n";
    check(val.valid(), "default A-pose character failed validation or self-intersection check");
    check(val.signed_volume_m3 > 0.045 && val.signed_volume_m3 < 0.115,
          "unrealistic adult body volume");
    check(val.min_globe_clearance_m[0] > 0.0004 && val.min_globe_clearance_m[1] > 0.0004,
          "eyeball clearance too small");
    check(std::abs(val.min_foot_y_m) < 0.002, "feet not grounded near y=0");
    const auto bounds = geometry::analyze(base.skin).bounds;
    const double stature = bounds.max.y - bounds.min.y;
    check(stature > 1.66 && stature < 1.78, "default stature outside target range");

    // 2. Neutral T-pose build & self-intersection check.
    Proportions tpose_p = base_p;
    tpose_p.pose = NeutralPose::TPose;
    const auto tpose = build_character(tpose_p);
    const auto tval = validate_character(tpose, /*check_self_intersections=*/true, 150000000);
    check(tval.valid(), "T-pose character failed validation or self-intersection check");
    const Vec3 sh_l = tpose.skin.vertices[tpose.landmarks.at("shoulder.left.acromion").vertex_index].position;
    const Vec3 mid_l = tpose.skin.vertices[tpose.landmarks.at("hand.left.middle_tip").vertex_index].position;
    check(mid_l.x > sh_l.x + 0.55 && std::abs(mid_l.y - sh_l.y) < 0.16,
          "T-pose arm did not extend laterally");

    // 3. Semantic region coverage & name round-trip.
    std::array<std::size_t, semantic_region_count> reg_counts{};
    for (SemanticRegion r : base.vertex_regions) {
      auto idx = static_cast<std::size_t>(r);
      check(idx < semantic_region_count, "invalid vertex SemanticRegion");
      ++reg_counts[idx];
    }
    for (std::size_t i = 0; i < semantic_region_count; ++i) {
      auto r = static_cast<SemanticRegion>(i);
      check(reg_counts[i] > 0, "empty semantic region in full character mesh");
      auto parsed = parse_region_name(region_name(r));
      check(parsed && *parsed == r, "region_name / parse_region_name round-trip failed");
    }
    for (const char* req_loop : {"eye.left.margin", "eye.right.margin", "mouth.margin",
                                 "ear.left.helix", "ear.right.helix", "head.neck_seam",
                                 "neck.bridge.0", "torso.neck_collar", "torso.chest",
                                 "torso.waist", "torso.pelvis", "shoulder.left", "shoulder.right",
                                 "elbow.left", "elbow.right", "wrist.left", "wrist.right",
                                 "hand.left.knuckles", "hand.right.knuckles",
                                 "finger.left.thumb.tip", "finger.left.index.tip",
                                 "finger.right.middle.tip", "hip.left", "hip.right",
                                 "knee.left", "knee.right", "ankle.left", "ankle.right",
                                 "foot.left.arch", "foot.right.toe_base"}) {
      check(base.loops.contains(req_loop) && !base.loops.at(req_loop).empty(),
            "missing required semantic loop");
    }
    for (const char* req_lm : {"head.crown", "head.occiput", "face.nose_tip", "face.chin_menton",
                               "eye.left.upper_mid", "eye.right.upper_mid", "mouth.upper_cupid",
                               "ear.left.helix_top", "ear.right.helix_top",
                               "neck.suprasternal_notch", "neck.c7", "torso.sternum_mid",
                               "torso.navel", "shoulder.left.acromion", "shoulder.right.acromion",
                               "elbow.left.olecranon", "wrist.left.center",
                               "hand.left.thumb_tip", "hand.left.middle_tip",
                               "hand.right.pinky_tip", "hip.left.greater_trochanter",
                               "knee.left.patella", "ankle.left.malleolus_lat",
                               "foot.left.heel", "foot.left.big_toe_tip", "foot.right.small_toe_tip"}) {
      check(base.landmarks.contains(req_lm), "missing required anatomical landmark");
    }

    // 4. Parametric edits preserve exact topology & semantic IDs and produce realistic shape/asymmetry.
    Proportions varied = base_p;
    varied.stature_m = 1.88;
    varied.shoulder_width = 1.18;
    varied.chest_depth = 1.12;
    varied.waist_width = 0.88;
    varied.hip_width = 1.09;
    varied.arm_length = 1.08;
    varied.leg_length = 1.07;
    varied.hand_scale = 0.94;
    varied.foot_scale = 1.06;
    varied.head_width = 0.93;
    varied.nose_projection = 1.18;
    varied.asymmetry.shoulder_tilt_m = 0.011;
    varied.asymmetry.nose_lateral_m = 0.0028;
    varied.asymmetry.hip_shift_m = -0.008;
    const auto mod = build_character(varied);
    check(mod.skin.vertices.size() == base.skin.vertices.size(), "vertex count drifted on param edit");
    check(mod.skin.indices == base.skin.indices, "triangle index buffer drifted on param edit");
    check(mod.vertex_regions == base.vertex_regions, "vertex semantic IDs drifted");
    check(mod.triangle_regions == base.triangle_regions, "triangle semantic IDs drifted");
    check(mod.loops == base.loops, "semantic loops drifted");
    for(const auto& [key,lm] : base.landmarks)
      check(mod.landmarks.at(key).vertex_index==lm.vertex_index,"semantic landmark vertex drift");
    check(validate_character(mod, false).valid(), "varied character failed validation");

    const Vec3 sh_l_mod = mod.skin.vertices[mod.landmarks.at("shoulder.left.acromion").vertex_index].position;
    const Vec3 sh_r_mod = mod.skin.vertices[mod.landmarks.at("shoulder.right.acromion").vertex_index].position;
    check(sh_l_mod.y - sh_r_mod.y > 0.006, "controlled shoulder tilt asymmetry ineffective");
    const Vec3 nose_mod = mod.skin.vertices[mod.landmarks.at("face.nose_tip").vertex_index].position;
    check(nose_mod.x > 0.0015, "controlled nose lateral asymmetry ineffective");

    // 5. Resolution 2 mesh refinement & scene validation.
    Proportions res2_p = base_p;
    res2_p.resolution = 2;
    const auto res2 = build_character(res2_p);
    check(res2.skin.vertices.size() > 3 * base.skin.vertices.size(), "resolution 2 did not refine");
    check(res2.skin.vertices.size() <= 100000, "resolution 2 exceeded 100k vertex budget");
    check(validate_character(res2, false).valid(), "resolution 2 character invalid");

    for (const auto* c : {&base,&res2}) {
      std::size_t bad=0;
      for(std::size_t k=0;k<c->skin.indices.size();k+=3) {
        const auto& a=c->skin.vertices[c->skin.indices[k]];
        const auto& b=c->skin.vertices[c->skin.indices[k+1]];
        const auto& d=c->skin.vertices[c->skin.indices[k+2]];
        if(dot(cross(b.position-a.position,d.position-a.position),a.normal+b.normal+d.normal)<=0) ++bad;
      }
      std::cout<<"Shading normal conflicts (resolution "<<c->proportions.resolution<<"): "<<bad<<"\n";
      check(bad==0,"shading normals must agree with geometric triangle orientation");
    }
    // Same geometry, different tessellation: the former iteration-dependent
    // shoulder loft had centimeter-scale drift at both elbows/wrists and
    // attenuated the armpit differently at res=2. Check exact common authored
    // stations and independent exhaustive distances of triangle interiors.
    auto check_arm_resolution = [&](const CharacterMesh& lo, const CharacterMesh& hi) {
      for (const std::string side : {"left","right"}) {
        double max_station_m=0;
        for(const auto& name : {"shoulder."+side,"elbow."+side,"wrist."+side,
                               "hand."+side+".knuckles"}) {
          const auto& a=lo.loops.at(name);
          const auto& b=hi.loops.at(name);
          check(b.size()==2*a.size(),"arm/hand ring sampling count mismatch");
          for(std::size_t i=0;i<a.size();++i)
            max_station_m=std::max(max_station_m,length(lo.skin.vertices[a[i]].position-
                                                      hi.skin.vertices[b[2*i]].position));
        }
        check(max_station_m<1e-10,"shared arm/hand stations changed shape on resolution switch");
        const auto is_left=side=="left";
        const std::array regs{
          is_left?SemanticRegion::ShoulderLeft:SemanticRegion::ShoulderRight,
          is_left?SemanticRegion::ArmUpperLeft:SemanticRegion::ArmUpperRight,
          is_left?SemanticRegion::ElbowLeft:SemanticRegion::ElbowRight,
          is_left?SemanticRegion::ForearmLeft:SemanticRegion::ForearmRight,
          is_left?SemanticRegion::WristLeft:SemanticRegion::WristRight,
          is_left?SemanticRegion::HandPalmLeft:SemanticRegion::HandPalmRight,
        };
        Mesh hi_arm=hi.skin;
        hi_arm.indices.clear();
        for(std::size_t i=0;i<hi.triangle_regions.size();++i) {
          auto r=hi.triangle_regions[i];
          if(std::find(regs.begin(),regs.end(),r)!=regs.end())
            hi_arm.indices.insert(hi_arm.indices.end(),hi.skin.indices.begin()+3*i,
                                  hi.skin.indices.begin()+3*i+3);
        }
        std::vector<Vec3> queries;
        for(auto r:regs) {
          std::vector<std::size_t> faces;
          for(std::size_t i=0;i<lo.triangle_regions.size();++i)
            if(lo.triangle_regions[i]==r) faces.push_back(i);
          // Sample whole semantic segments, not just matching vertices: a
          // triangle-centroid test detects incompatible midspan curvature.
          std::size_t step=std::max<std::size_t>(1,faces.size()/48);
          for(std::size_t j=0;j<faces.size();j+=step) {
            auto k=faces[j]*3;
            const auto a=lo.skin.vertices[lo.skin.indices[k]].position;
            const auto b=lo.skin.vertices[lo.skin.indices[k+1]].position;
            const auto c=lo.skin.vertices[lo.skin.indices[k+2]].position;
            queries.push_back((a+b+c)*(1.0/3.0));
          }
        }
        double worst_mm=0.0;
        const std::size_t batch=2000000/(hi_arm.indices.size()/3);
        for(std::size_t i=0;i<queries.size();i+=batch) {
          const auto last=std::min(i+batch,queries.size());
          std::vector<Vec3> pts(queries.begin()+i,queries.begin()+last);
          for(double d:ref::point_surface_mm(pts,hi_arm))worst_mm=std::max(worst_mm,d);
        }
        std::cout<<"Arm resolution "<<side<<" common stations max mm="
                 <<max_station_m*1000<<" sampled centroid max mm="<<worst_mm
                 <<" ("<<queries.size()<<" samples)\n";
        check(worst_mm<6.0,"arm resolution switch deviated beyond 6mm surface cap");
      }
    };
    check_arm_resolution(base,res2);
    auto varied_high=varied;
    varied_high.resolution=2;
    check_arm_resolution(mod,build_character(varied_high));
    auto scene = to_scene(base);
    validate_scene(scene);

    // 6. Interop with P3.6 facial::make_template_rig and facial::evaluate.
    const auto head_view = extract_head_view(base);
    const auto trig = facial::make_template_rig(head_view);
    const auto expr = facial::evaluate(head_view.skin, head_view.eyes, trig,
                                       {1.0, 1.0, 0.25, 0.45, 0.4});
    check(expr.diagnostics.passed && expr.diagnostics.flipped_triangles == 0 &&
              expr.diagnostics.max_lid_gap[0] < 0.000201,
          "full character incompatible with P3.6 facial expression rig");

    // 7. Non-destructive CharacterDocument: revisions, mirrored region-locked sculpt,
    //    eyelid/lip feature preservation, layer weight modulation, multiresolution transfer,
    //    and JSON round-trip.
    auto doc = CharacterDocument::create(base_p, "initial");
    const auto r1 = doc.head_revision();

    Proportions p2 = base_p;
    p2.shoulder_width = 1.08;
    const auto r2 = doc.add_proportions_revision(r1, p2, "broaden_shoulders");

    const Vec3 left_sh_pt =
        doc.evaluate(r2).skin.vertices[base.landmarks.at("shoulder.left.acromion").vertex_index].position;
    SculptBrushStroke sh_stroke;
    sh_stroke.center_m = left_sh_pt;
    sh_stroke.radius_m = 0.075;
    sh_stroke.strength_m = 0.012;
    sh_stroke.mirror_x = true;
    sh_stroke.falloff = FalloffKind::Smooth;
    sh_stroke.region_lock = SemanticRegion::ShoulderLeft;
    sh_stroke.preserve_eyelid_and_lip_margins = true;
    const auto r3 = doc.apply_brush_stroke(r2, "deltoid_bulge", "Deltoid Sculpt", sh_stroke);

    const auto m3 = doc.evaluate(r3);
    check(validate_character(m3, false).valid(), "sculpted mesh failed validation");
    // Verify mirrored sculpt moved both ShoulderLeft and ShoulderRight, while leaving unrelated TorsoMid intact.
    std::size_t moved_sh_l = 0, moved_sh_r = 0, moved_torso_mid = 0;
    const auto m2 = doc.evaluate(r2);
    for (std::size_t i = 0; i < m3.skin.vertices.size(); ++i) {
      double d = length(m3.skin.vertices[i].position - m2.skin.vertices[i].position);
      if (d > 1e-6) {
        if (m3.vertex_regions[i] == SemanticRegion::ShoulderLeft)
          ++moved_sh_l;
        else if (m3.vertex_regions[i] == SemanticRegion::ShoulderRight)
          ++moved_sh_r;
        else if (m3.vertex_regions[i] == SemanticRegion::TorsoMid)
          ++moved_torso_mid;
      }
    }
    check(moved_sh_l > 0 && moved_sh_r > 0 && moved_torso_mid == 0,
          "mirrored region-locked brush violated region lock");

    // Brush centered directly on eye margin must NOT move protected eyelid/lip vertices!
    const Vec3 eye_pt = m3.skin.vertices[m3.landmarks.at("eye.left.upper_mid").vertex_index].position;
    SculptBrushStroke eye_stroke;
    eye_stroke.center_m = eye_pt;
    eye_stroke.radius_m = 0.04;
    eye_stroke.strength_m = 0.008;
    eye_stroke.falloff = FalloffKind::Linear;
    eye_stroke.preserve_eyelid_and_lip_margins = true;
    eye_stroke.protect_eye_clearance = true;
    const auto r4 = doc.apply_brush_stroke(r3, "cheek_touch", "Cheek Touch", eye_stroke);
    const auto m4 = doc.evaluate(r4);
    for (std::uint32_t pid : m4.protected_margin_vertices) {
      check(length(m4.skin.vertices[pid].position - m3.skin.vertices[pid].position) < 1e-12,
            "protected eyelid/lip margin vertex moved during sculpt");
    }

    // Non-destructive weight toggle & historical revision immutability.
    const auto r5 = doc.set_layer_state(r4, "deltoid_bulge", 0.0, false, "disable_deltoid");
    const auto m5 = doc.evaluate(r5);
    for (std::size_t i = 0; i < m5.skin.vertices.size(); ++i) {
      if (m5.vertex_regions[i] == SemanticRegion::ShoulderLeft) {
        check(length(m5.skin.vertices[i].position - m2.skin.vertices[i].position) < 1e-12,
              "disabling sculpt layer did not restore base shoulder");
      }
    }
    // Historical revision r1 untouched.
    const auto m1_re = doc.evaluate(r1);
    check(m1_re.skin.vertices.size() == base.skin.vertices.size(), "rev 1 changed");
    for (std::size_t i = 0; i < base.skin.vertices.size(); ++i) {
      check(length(m1_re.skin.vertices[i].position - base.skin.vertices[i].position) < 1e-14,
            "historical revision 1 mutated");
    }

    // Multiresolution layer transfer: evaluate r3 (res=1 sculpt) at resolution=2!
    Proportions p_res2 = p2;
    p_res2.resolution = 2;
    const auto r6 = doc.add_proportions_revision(r3, p_res2, "promote_res2");
    const auto m6 = doc.evaluate(r6);
    const auto m_res2_base = build_character(p_res2);
    std::size_t transferred_sh = 0;
    for (std::size_t i = 0; i < m6.skin.vertices.size(); ++i) {
      if (m6.vertex_regions[i] == SemanticRegion::ShoulderLeft &&
          length(m6.skin.vertices[i].position - m_res2_base.skin.vertices[i].position) > 1e-4) {
        ++transferred_sh;
      }
    }
    check(transferred_sh > 0 && validate_character(m6, false).valid(),
          "multiresolution sculpt transfer failed");

    // Fit offsets, like sculpt layers, must not become arbitrary numeric
    // vertex IDs on another tessellation. Check the actual affected region,
    // storage roundtrip and historical resolution, not only the vertex count.
    {
      auto fit_doc = CharacterDocument::create(base_p);
      const auto anchor=base.landmarks.at("shoulder.left.acromion").vertex_index;
      std::vector<Vec3> offsets(base.skin.vertices.size());
      offsets[anchor]={0.003,0,0};
      const auto fit_id=fit_doc.apply_fit_offsets(1,offsets);
      auto hi=base_p; hi.resolution=2;
      auto hi_id=fit_doc.add_proportions_revision(fit_id,hi,"grid_change");
      fit_doc=CharacterDocument::from_json_string(fit_doc.to_json_string());
      auto hi_fit=fit_doc.evaluate(hi_id);
      std::size_t affected=0;
      for(std::size_t i=0;i<hi_fit.skin.vertices.size();++i)
        if(length(hi_fit.skin.vertices[i].position-res2.skin.vertices[i].position)>1.e-5) {
          ++affected;
          check(hi_fit.vertex_regions[i]==base.vertex_regions[anchor],"cross-grid fit escaped region");
        }
      check(affected>0 && fit_doc.revision(hi_id).fit_offsets_resolution==1,
            "fit displacement lost after multiresolution transfer");
    }
    // JSON round-trip of CharacterDocument.
    const auto doc_json = doc.to_json_string();
    const auto doc2 = CharacterDocument::from_json_string(doc_json);
    check(doc2.revision_count() == doc.revision_count(), "document revision count mismatch");
    const auto m6_rt = doc2.evaluate(r6);
    for (std::size_t i = 0; i < m6.skin.vertices.size(); ++i) {
      check(length(m6_rt.skin.vertices[i].position - m6.skin.vertices[i].position) < 1e-12,
            "document JSON round-trip changed evaluated mesh");
    }

    // 8. Negative / rejection tests.
    rejects([&] {
      Proportions bad = base_p;
      bad.stature_m = 0.50;
      (void)build_character(bad);
    }, "invalid stature accepted");
    rejects([&] {
      Proportions bad = base_p;
      bad.resolution = 3;
      (void)build_character(bad);
    }, "invalid resolution accepted");
    rejects([&] {
      Proportions bad = base_p;
      bad.asymmetry.shoulder_tilt_m = 0.25;
      (void)build_character(bad);
    }, "excessive asymmetry accepted");
    rejects([&] {
      Proportions bad = base_p;
      bad.hip_width = std::numeric_limits<double>::quiet_NaN();
      (void)build_character(bad);
    }, "NaN proportion accepted");
    rejects([&] { (void)doc.evaluate(999); }, "missing revision accepted");
    rejects([&] {
      SculptBrushStroke bad;
      bad.radius_m = -0.1;
      (void)doc.apply_brush_stroke(r2, "bad", "Bad", bad);
    }, "negative brush radius accepted");
    rejects([&] {
      (void)CharacterDocument::from_json_string(R"({"schema":"wrong.schema"})");
    }, "wrong document schema accepted");

    std::cout << "character_anatomy_tests PASS (" << checks << " checks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
