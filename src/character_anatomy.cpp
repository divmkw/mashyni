#include "meshyni/character_anatomy.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/sculpt.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace meshyni::character_anatomy {
namespace {

using Id = std::uint32_t;
using Ring = std::vector<Id>;
using std::cos;
using std::sin;
constexpr double pi = std::numbers::pi;

[[noreturn]] void fail(const char* msg) { throw std::invalid_argument(msg); }
void need(bool ok, const char* msg) {
  if (!ok)
    fail(msg);
}

bool fin(double x) { return std::isfinite(x); }
bool fin(Vec3 v) { return fin(v.x) && fin(v.y) && fin(v.z); }
double len(Vec3 v) { return std::hypot(v.x, v.y, v.z); }
Vec3 unit(Vec3 v) {
  double l = len(v);
  return l > 1e-16 ? v * (1.0 / l) : Vec3{};
}
double sq(double x) { return x * x; }
double smooth01(double a, double b, double x) {
  double t = std::clamp((x - a) / (b - a), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}
Vec3 lerp(Vec3 a, Vec3 b, double t) { return a * (1.0 - t) + b * t; }

void in_range(double v, double lo, double hi, const char* name) {
  if (!fin(v) || v < lo || v > hi)
    throw std::invalid_argument(std::string("character_anatomy: parameter out of range: ") + name);
}

void validate_proportions(const Proportions& p) {
  need(p.resolution == 1 || p.resolution == 2, "character_anatomy: resolution must be 1 or 2");
  need(p.pose == NeutralPose::APose || p.pose == NeutralPose::TPose,
       "character_anatomy: invalid neutral pose");
  in_range(p.stature_m, 1.30, 2.15, "stature_m");
  in_range(p.head_to_body_ratio, 0.85, 1.20, "head_to_body_ratio");
  in_range(p.shoulder_width, 0.80, 1.25, "shoulder_width");
  in_range(p.chest_depth, 0.80, 1.25, "chest_depth");
  in_range(p.waist_width, 0.75, 1.30, "waist_width");
  in_range(p.hip_width, 0.80, 1.25, "hip_width");
  in_range(p.arm_length, 0.85, 1.15, "arm_length");
  in_range(p.arm_muscularity, 0.75, 1.35, "arm_muscularity");
  in_range(p.leg_length, 0.85, 1.15, "leg_length");
  in_range(p.leg_muscularity, 0.75, 1.35, "leg_muscularity");
  in_range(p.hand_scale, 0.85, 1.15, "hand_scale");
  in_range(p.foot_scale, 0.85, 1.15, "foot_scale");
  in_range(p.spine_lordosis, 0.70, 1.30, "spine_lordosis");
  in_range(p.head_width, 0.88, 1.12, "head_width");
  in_range(p.nose_projection, 0.75, 1.25, "nose_projection");
  in_range(p.ear_relief, 0.70, 1.30, "ear_relief");
  in_range(p.neck_width, 0.80, 1.20, "neck_width");
  in_range(p.asymmetry.shoulder_tilt_m, -0.015, 0.015, "asymmetry.shoulder_tilt_m");
  in_range(p.asymmetry.nose_lateral_m, -0.004, 0.004, "asymmetry.nose_lateral_m");
  in_range(p.asymmetry.brow_asymmetry_m, -0.004, 0.004, "asymmetry.brow_asymmetry_m");
  in_range(p.asymmetry.cheek_asymmetry_m, -0.005, 0.005, "asymmetry.cheek_asymmetry_m");
  in_range(p.asymmetry.hip_shift_m, -0.012, 0.012, "asymmetry.hip_shift_m");
}

void rebuild_normals(Mesh& m, const std::vector<SemanticRegion>* regions=nullptr) {
  for (auto& v : m.vertices) {
    v.normal = {};
    v.tangent.reset();
  }
  for (std::size_t k = 0; k < m.indices.size(); k += 3) {
    auto& a = m.vertices[m.indices[k]];
    auto& b = m.vertices[m.indices[k + 1]];
    auto& c = m.vertices[m.indices[k + 2]];
    Vec3 n = cross(b.position - a.position, c.position - a.position);
    // In finger webbing, thin transition triangles meet much larger palm
    // faces. Area-only averaging tips shading normals through those narrow
    // faces. Corner-angle weighting is stable under nonuniform tessellation.
    const Vec3 fn=unit(n);
    auto accumulate=[&](Id i, auto& v, Vec3 e, Vec3 f) {
      const auto r=regions ? (*regions)[i] : SemanticRegion::Count;
      if (r==SemanticRegion::FingersLeft || r==SemanticRegion::FingersRight ||
          r==SemanticRegion::HandPalmLeft || r==SemanticRegion::HandPalmRight) {
        v.normal=v.normal+fn*std::atan2(len(cross(e,f)),dot(e,f));
      } else v.normal=v.normal+n;
    };
    accumulate(m.indices[k],a,b.position-a.position,c.position-a.position);
    accumulate(m.indices[k+1],b,c.position-b.position,a.position-b.position);
    accumulate(m.indices[k+2],c,a.position-c.position,b.position-c.position);
  }
  for (auto& v : m.vertices)
    v.normal = unit(v.normal);
}

double seg_dist(Vec3 p, Vec3 a, Vec3 b) {
  Vec3 ab = b - a;
  double d2 = dot(ab, ab);
  double t = d2 > 0.0 ? std::clamp(dot(p - a, ab) / d2, 0.0, 1.0) : 0.0;
  return len(p - (a + ab * t));
}

double tri_dist(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  Vec3 ab = b - a, ac = c - a, n = cross(ab, ac);
  double nn = dot(n, n);
  if (nn > 1e-28) {
    Vec3 proj = p - n * (dot(p - a, n) / nn);
    if (dot(cross(ab, proj - a), n) >= 0.0 &&
        dot(cross(c - b, proj - b), n) >= 0.0 &&
        dot(cross(a - c, proj - c), n) >= 0.0) {
      return std::abs(dot(p - a, n)) / std::sqrt(nn);
    }
  }
  return std::min({seg_dist(p, a, b), seg_dist(p, b, c), seg_dist(p, c, a)});
}

double min_globe_clearance(const Mesh& skin, Vec3 center, double radius) {
  double best = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < skin.indices.size(); k += 3) {
    const Vec3 a = skin.vertices[skin.indices[k]].position;
    const Vec3 b = skin.vertices[skin.indices[k + 1]].position;
    const Vec3 c = skin.vertices[skin.indices[k + 2]].position;
    // Fast AABB lower bound before exact point-to-triangle check.
    double lo_x = std::min({a.x, b.x, c.x}), hi_x = std::max({a.x, b.x, c.x});
    double lo_y = std::min({a.y, b.y, c.y}), hi_y = std::max({a.y, b.y, c.y});
    double lo_z = std::min({a.z, b.z, c.z}), hi_z = std::max({a.z, b.z, c.z});
    double dx = center.x < lo_x ? lo_x - center.x : (center.x > hi_x ? center.x - hi_x : 0.0);
    double dy = center.y < lo_y ? lo_y - center.y : (center.y > hi_y ? center.y - hi_y : 0.0);
    double dz = center.z < lo_z ? lo_z - center.z : (center.z > hi_z ? center.z - hi_z : 0.0);
    if (std::hypot(dx, dy, dz) >= best)
      continue;
    best = std::min(best, tri_dist(center, a, b, c));
  }
  return best - radius;
}

struct RegionTableEntry {
  SemanticRegion region;
  std::string_view name;
  bool head;
  SemanticRegion mirror;
};

constexpr std::array<RegionTableEntry, semantic_region_count> kRegionTable{{
    {SemanticRegion::Cranium, "head.cranium", true, SemanticRegion::Cranium},
    {SemanticRegion::FaceFront, "head.face_front", true, SemanticRegion::FaceFront},
    {SemanticRegion::Forehead, "head.forehead", true, SemanticRegion::Forehead},
    {SemanticRegion::BrowLeft, "head.brow.left", true, SemanticRegion::BrowRight},
    {SemanticRegion::BrowRight, "head.brow.right", true, SemanticRegion::BrowLeft},
    {SemanticRegion::EyeSocketLeft, "eye.left.socket", true, SemanticRegion::EyeSocketRight},
    {SemanticRegion::EyeSocketRight, "eye.right.socket", true, SemanticRegion::EyeSocketLeft},
    {SemanticRegion::EyelidUpperLeft, "eye.left.upper_lid", true, SemanticRegion::EyelidUpperRight},
    {SemanticRegion::EyelidLowerLeft, "eye.left.lower_lid", true, SemanticRegion::EyelidLowerRight},
    {SemanticRegion::EyelidUpperRight, "eye.right.upper_lid", true, SemanticRegion::EyelidUpperLeft},
    {SemanticRegion::EyelidLowerRight, "eye.right.lower_lid", true, SemanticRegion::EyelidLowerLeft},
    {SemanticRegion::Nose, "nose", true, SemanticRegion::Nose},
    {SemanticRegion::NostrilLeft, "nose.left.nostril", true, SemanticRegion::NostrilRight},
    {SemanticRegion::NostrilRight, "nose.right.nostril", true, SemanticRegion::NostrilLeft},
    {SemanticRegion::CheekLeft, "head.cheek.left", true, SemanticRegion::CheekRight},
    {SemanticRegion::CheekRight, "head.cheek.right", true, SemanticRegion::CheekLeft},
    {SemanticRegion::LipUpper, "mouth.upper_lip", true, SemanticRegion::LipUpper},
    {SemanticRegion::LipLower, "mouth.lower_lip", true, SemanticRegion::LipLower},
    {SemanticRegion::MouthCavity, "mouth.cavity", true, SemanticRegion::MouthCavity},
    {SemanticRegion::JawChin, "head.jaw_chin", true, SemanticRegion::JawChin},
    {SemanticRegion::EarLeft, "ear.left", true, SemanticRegion::EarRight},
    {SemanticRegion::EarRight, "ear.right", true, SemanticRegion::EarLeft},
    {SemanticRegion::Neck, "neck", true, SemanticRegion::Neck},
    {SemanticRegion::NeckBridge, "neck.bridge", false, SemanticRegion::NeckBridge},
    {SemanticRegion::ShoulderLeft, "shoulder.left", false, SemanticRegion::ShoulderRight},
    {SemanticRegion::ShoulderRight, "shoulder.right", false, SemanticRegion::ShoulderLeft},
    {SemanticRegion::TorsoUpper, "torso.upper", false, SemanticRegion::TorsoUpper},
    {SemanticRegion::TorsoMid, "torso.mid", false, SemanticRegion::TorsoMid},
    {SemanticRegion::Pelvis, "pelvis", false, SemanticRegion::Pelvis},
    {SemanticRegion::ArmUpperLeft, "arm.left.upper", false, SemanticRegion::ArmUpperRight},
    {SemanticRegion::ArmUpperRight, "arm.right.upper", false, SemanticRegion::ArmUpperLeft},
    {SemanticRegion::ElbowLeft, "elbow.left", false, SemanticRegion::ElbowRight},
    {SemanticRegion::ElbowRight, "elbow.right", false, SemanticRegion::ElbowLeft},
    {SemanticRegion::ForearmLeft, "arm.left.forearm", false, SemanticRegion::ForearmRight},
    {SemanticRegion::ForearmRight, "arm.right.forearm", false, SemanticRegion::ForearmLeft},
    {SemanticRegion::WristLeft, "wrist.left", false, SemanticRegion::WristRight},
    {SemanticRegion::WristRight, "wrist.right", false, SemanticRegion::WristLeft},
    {SemanticRegion::HandPalmLeft, "hand.left.palm", false, SemanticRegion::HandPalmRight},
    {SemanticRegion::HandPalmRight, "hand.right.palm", false, SemanticRegion::HandPalmLeft},
    {SemanticRegion::FingersLeft, "hand.left.fingers", false, SemanticRegion::FingersRight},
    {SemanticRegion::FingersRight, "hand.right.fingers", false, SemanticRegion::FingersLeft},
    {SemanticRegion::ThighLeft, "leg.left.thigh", false, SemanticRegion::ThighRight},
    {SemanticRegion::ThighRight, "leg.right.thigh", false, SemanticRegion::ThighLeft},
    {SemanticRegion::KneeLeft, "knee.left", false, SemanticRegion::KneeRight},
    {SemanticRegion::KneeRight, "knee.right", false, SemanticRegion::KneeLeft},
    {SemanticRegion::ShinLeft, "leg.left.shin", false, SemanticRegion::ShinRight},
    {SemanticRegion::ShinRight, "leg.right.shin", false, SemanticRegion::ShinLeft},
    {SemanticRegion::AnkleLeft, "ankle.left", false, SemanticRegion::AnkleRight},
    {SemanticRegion::AnkleRight, "ankle.right", false, SemanticRegion::AnkleLeft},
    {SemanticRegion::FootLeft, "foot.left", false, SemanticRegion::FootRight},
    {SemanticRegion::FootRight, "foot.right", false, SemanticRegion::FootLeft},
    {SemanticRegion::ToesLeft, "foot.left.toes", false, SemanticRegion::ToesRight},
    {SemanticRegion::ToesRight, "foot.right.toes", false, SemanticRegion::ToesLeft},
}};

// The face patches use a fixed grid at each resolution. Assign all semantic
// labels and anchor indices in the rest grid, not by reclassifying a live edit.
template <unsigned R> const face_anatomy::Head& rest_head() {
  static const auto head = [] { face_anatomy::Parameters fp; fp.resolution = R;
                                return face_anatomy::build(fp); }();
  return head;
}

struct CharacterBuilder {
  Proportions p;
  int rr;
  double S;
  double head_scale;
  CharacterMesh out;

  explicit CharacterBuilder(const Proportions& pp)
      : p(pp),
        rr(static_cast<int>(pp.resolution)),
        S(pp.stature_m / 1.72),
        head_scale(S * pp.head_to_body_ratio) {
    out.proportions = pp;
  }

  Id add_v(Vec3 pos, SemanticRegion reg) {
    Id id = static_cast<Id>(out.skin.vertices.size());
    out.skin.vertices.push_back({pos, {}, {}, {}});
    out.vertex_regions.push_back(reg);
    return id;
  }

  void add_tri(Id a, Id b, Id c, SemanticRegion reg) {
    out.skin.indices.push_back(a);
    out.skin.indices.push_back(b);
    out.skin.indices.push_back(c);
    out.triangle_regions.push_back(reg);
  }

  void add_quad(Id a, Id b, Id c, Id d, SemanticRegion reg) {
    add_tri(a, b, c, reg);
    add_tri(a, c, d, reg);
  }

  void register_landmark(const std::string& name, Id v, bool paired = false,
                         const std::string& mirror_name = "") {
    out.landmarks[name] = AnatomicalLandmark{name, v, out.vertex_regions[v], paired, mirror_name};
  }

  // Loft a closed tube outward from `prev` (whose existing boundary half-edges
  // run prev[k] -> prev[(k+1)%K]) onto `next`.
  void loft_ring(const Ring& prev, const Ring& next, SemanticRegion reg) {
    const std::size_t n = prev.size();
    for (std::size_t k = 0; k < n; ++k) {
      std::size_t kn = (k + 1) % n;
      add_quad(prev[kn], prev[k], next[k], next[kn], reg);
    }
  }

  // Canonical hand (left, +X distal, +Y dorsal, +Z radial/thumb, -Z ulnar/pinky)
  // appended directly onto `wrist_ring` (`20*rr` vertices) and mirrored across X for right.
  void build_hand_and_fingers(const Ring& wrist_ring_in, Vec3 wrist_pos, Vec3 u_distal,
                              Vec3 v_dorsal, Vec3 w_anterior, int side) {
    // Note: in `wrist_ring_in`, Left Arm `k` runs:
    //   0..6*rr: palmar (-Z -> +Z)
    //   6*rr..10*rr: radial (+Z, bot -> top)
    //   10*rr..16*rr: dorsal (+Z -> -Z)
    //   16*rr..20*rr: ulnar (-Z, top -> bot)
    // For Right Arm (`side == -1`), `k` runs:
    //   0..6*rr: palmar (+Z -> -Z)
    //   6*rr..10*rr: ulnar (-Z, bot -> top)
    //   10*rr..16*rr: dorsal (-Z -> +Z)
    //   16*rr..20*rr: radial (+Z, top -> bot)
    // Reversing `wrist_ring_in` for Right Arm starting at `6*rr` puts Right Arm
    // into the exact mirrored correspondence!
    const int k20 = 20 * rr;
    Ring wrist(k20);
    if (side > 0) {
      wrist = wrist_ring_in;
    } else {
      for (int k = 0; k < k20; ++k) {
        int src = (6 * rr - k + k20) % k20;
        wrist[k] = wrist_ring_in[src];
      }
    }
    // Extract canonical palm corners from `wrist`:
    //   palmar_back_to_front: wrist[0 .. 6*rr]
    //   radial_bot_to_top:    wrist[6*rr .. 10*rr]
    //   dorsal_front_to_back: wrist[10*rr .. 16*rr]
    //   ulnar_top_to_bot:     wrist[16*rr .. 20*rr]
    // Note: In local canonical hand frame, let:
    //   px = distal length (0 at wrist, + along hand)
    //   py = dorsal (+) / palmar (-)
    //   pz = radial (+, thumb) / ulnar (-, pinky)
    // Notice for side == +1: world = wrist_pos + u_distal*px + v_dorsal*py + w_anterior*pz.
    // For side == -1: `u_distal` already points `-X` (left/right mirror across sagittal),
    // while `v_dorsal` is still +up and `w_anterior` is still +Z (thumb)!
    auto hand_pt = [&](double px, double py, double pz) {
      return wrist_pos + u_distal * (px * p.hand_scale * S) +
             v_dorsal * (py * p.hand_scale * S) +
             w_anterior * (pz * p.hand_scale * S);
    };

    const SemanticRegion palm_reg =
        side > 0 ? SemanticRegion::HandPalmLeft : SemanticRegion::HandPalmRight;
    const SemanticRegion finger_reg =
        side > 0 ? SemanticRegion::FingersLeft : SemanticRegion::FingersRight;
    const std::string side_tag = side > 0 ? "left" : "right";

    // Build canonical Left-handed topology in local mesh buffers first, then
    // flip triangle winding when `side < 0` (because mirroring u_distal flips parity).
    auto emit_quad_hand = [&](Id a, Id b, Id c, Id d, SemanticRegion reg) {
      if (side > 0)
        add_quad(a, b, c, d, reg);
      else
        add_quad(d, c, b, a, reg);
    };
    auto emit_tri_hand = [&](Id a, Id b, Id c, SemanticRegion reg) {
      if (side > 0)
        add_tri(a, b, c, reg);
      else
        add_tri(c, b, a, reg);
    };

    // Build palm cross-section helper at longitudinal coordinate `px` (`0..0.092` m),
    // half-width `hw`, dorsal height `hd`, palmar depth `hp`:
    auto make_38_ring_pts = [&](double px, double hw, double hd, double hp, double arch) {
      std::vector<Vec3> pts;
      pts.reserve(38 * rr);
      // Order matching `wrist`:
      //   0 .. 15*rr - 1: Palmar (ulnar -> radial, pz from -hw to +hw)
      //   15*rr .. 19*rr - 1: Radial side (+hw, py from -hp to +hd)
      //   19*rr .. 34*rr - 1: Dorsal (radial -> ulnar, pz from +hw to -hw)
      //   34*rr .. 38*rr - 1: Ulnar side (-hw, py from +hd to -hp)
      for (int i = 0; i < 15 * rr; ++i) {
        double u = double(i) / (15 * rr); // 0=ulnar, 1=radial
        double pz = (-1.0 + 2.0 * u) * hw;
        double arc = std::sin(pi * u);
        double py = -hp * (0.72 + 0.28 * arc) + arch * 0.3 * arc;
        pts.push_back(hand_pt(px, py, pz));
      }
      for (int i = 0; i < 4 * rr; ++i) {
        double t = double(i) / (4 * rr); // 0=palmar, 1=dorsal
        double py = -hp * 0.72 * (1.0 - t) + hd * 0.72 * t;
        double bulge = std::sin(pi * t);
        pts.push_back(hand_pt(px, py, hw * (1.0 + 0.08 * bulge)));
      }
      for (int i = 0; i < 15 * rr; ++i) {
        double u = double(i) / (15 * rr); // 0=radial, 1=ulnar
        double pz = (1.0 - 2.0 * u) * hw;
        double arc = std::sin(pi * u);
        double py = hd * (0.72 + 0.28 * arc) + arch * arc;
        pts.push_back(hand_pt(px, py, pz));
      }
      for (int i = 0; i < 4 * rr; ++i) {
        double t = double(i) / (4 * rr); // 0=dorsal, 1=palmar
        double py = hd * 0.72 * (1.0 - t) - hp * 0.72 * t;
        double bulge = std::sin(pi * t);
        pts.push_back(hand_pt(px, py, -hw * (1.0 + 0.08 * bulge)));
      }
      return pts;
    };

    // Ring 1 (`px = 0.018`, expanding `20*rr` -> `38*rr`):
    auto pts_r1 = make_38_ring_pts(0.018, 0.033, 0.014, 0.015, 0.002);
    Ring r1(38 * rr);
    for (int i = 0; i < 38 * rr; ++i)
      r1[i] = add_v(pts_r1[i], palm_reg);

    // Connect wrist (`20*rr`) to r1 (`38*rr`):
    // Side 0: Palmar (6*rr -> 15*rr): wrist[0..6*rr] -> r1[0..15*rr]
    {
      int s = 0, d = 0;
      for (int b = 0; b < rr; ++b) {
        for (int e = 0; e < 6; ++e) {
          Id A = wrist[s], B = wrist[s + 1];
          if (e % 2 == 0) {
            Id Ap = r1[d], M1 = r1[d + 1], M2 = r1[d + 2], Bp = r1[d + 3];
            emit_tri_hand(B, A, M1, palm_reg);
            emit_tri_hand(B, M1, M2, palm_reg);
            emit_tri_hand(B, M2, Bp, palm_reg);
            emit_tri_hand(A, Ap, M1, palm_reg);
            d += 3;
          } else {
            Id Ap = r1[d], M1 = r1[d + 1], Bp = r1[d + 2];
            emit_tri_hand(B, A, M1, palm_reg);
            emit_tri_hand(B, M1, Bp, palm_reg);
            emit_tri_hand(A, Ap, M1, palm_reg);
            d += 2;
          }
          ++s;
        }
      }
    }
    // Side 1: Radial (4*rr -> 4*rr): wrist[6*rr..10*rr] -> r1[15*rr..19*rr]
    for (int e = 0; e < 4 * rr; ++e) {
      emit_quad_hand(wrist[6 * rr + e + 1], wrist[6 * rr + e], r1[15 * rr + e],
                     r1[15 * rr + e + 1], palm_reg);
    }
    // Side 2: Dorsal (6*rr -> 15*rr): wrist[10*rr..16*rr] -> r1[19*rr..34*rr]
    {
      int s = 10 * rr, d = 19 * rr;
      for (int b = 0; b < rr; ++b) {
        for (int e = 0; e < 6; ++e) {
          Id A = wrist[s], B = wrist[s + 1];
          if (e % 2 == 0) {
            Id Ap = r1[d], M1 = r1[d + 1], M2 = r1[d + 2], Bp = r1[d + 3];
            emit_tri_hand(B, A, M1, palm_reg);
            emit_tri_hand(B, M1, M2, palm_reg);
            emit_tri_hand(B, M2, Bp, palm_reg);
            emit_tri_hand(A, Ap, M1, palm_reg);
            d += 3;
          } else {
            Id Ap = r1[d], M1 = r1[d + 1], Bp = r1[d + 2];
            emit_tri_hand(B, A, M1, palm_reg);
            emit_tri_hand(B, M1, Bp, palm_reg);
            emit_tri_hand(A, Ap, M1, palm_reg);
            d += 2;
          }
          ++s;
        }
      }
    }
    // Side 3: Ulnar (4*rr -> 4*rr): wrist[16*rr..20*rr] -> r1[34*rr..38*rr]
    for (int e = 0; e < 4 * rr; ++e) {
      int k0 = 16 * rr + e, k1 = (k0 + 1) % k20;
      int d0 = 34 * rr + e, d1 = (d0 + 1) % (38 * rr);
      emit_quad_hand(wrist[k1], wrist[k0], r1[d0], r1[d1], palm_reg);
    }

    // Palm rings r1 -> r2 -> r3 -> r4 -> r5 (knuckles at `px = 0.090`).
    // Omit a thumb port on Radial side between `r2` and `r4` (`j_rad in [1*rr .. 3*rr)`).
    struct PalmRingSpec {
      double px, hw, hd, hp, arch;
    };
    const std::array<PalmRingSpec, 4> palm_specs{{
        {0.036, 0.039, 0.015, 0.017, 0.003},
        {0.055, 0.043, 0.014, 0.016, 0.003},
        {0.074, 0.044, 0.013, 0.015, 0.002},
        {0.092, 0.043, 0.012, 0.013, 0.001},
    }};
    std::vector<Ring> palm_rings;
    palm_rings.push_back(r1);
    for (int step = 0; step < 4; ++step) {
      const auto& sp = palm_specs[step];
      auto pts = make_38_ring_pts(sp.px, sp.hw, sp.hd, sp.hp, sp.arch);
      Ring next(38 * rr, std::numeric_limits<Id>::max());
      for (int i = 0; i < 38 * rr; ++i) {
        // Avoid allocating unused vertices strictly inside the thumb port on `palm_rings[2]`.
        if (step == 1 && i > 16 * rr && i < 18 * rr)
          continue;
        next[i] = add_v(pts[i], palm_reg);
      }
      const Ring& prev = palm_rings.back();
      for (int k = 0; k < 38 * rr; ++k) {
        // Thumb window lives on steps 1 & 2 (`r2..r4`) on radial side `k in [16*rr .. 18*rr)`.
        bool in_thumb_port =
            (step == 1 || step == 2) && (k >= 15 * rr + rr && k < 15 * rr + 3 * rr);
        if (in_thumb_port)
          continue;
        int kn = (k + 1) % (38 * rr);
        emit_quad_hand(prev[kn], prev[k], next[k], next[kn], palm_reg);
      }
      palm_rings.push_back(next);
    }

    // Record knuckle loop & palm landmark:
    const Ring& knuck = palm_rings.back();
    out.loops["hand." + side_tag + ".knuckles"] = knuck;
    register_landmark("hand." + side_tag + ".palm_center", palm_rings[2][7 * rr], true,
                      "hand." + std::string(side > 0 ? "right" : "left") + ".palm_center");

    // Extract Thumb port boundary cycle around omitted `2*rr` vertical x `2` longitudinal window:
    // Window sits between `palm_rings[1]` (`r_lo`) and `palm_rings[3]` (`r_hi`),
    // radial indices `rad_lo = 16*rr` to `rad_hi = 18*rr` (`2*rr` vertical edges).
    // Walk existing boundary half-edges around the radial window:
    //   bottom (palm_rings[1], r_lo -> r_hi): 2*rr edges
    //   distal-side (r_hi, ring 1 -> 2 -> 3): 2 edges
    //   top (palm_rings[3], r_hi -> r_lo): 2*rr edges
    //   proximal-side (r_lo, ring 3 -> 2 -> 1): 2 edges
    {
      int r_lo = 16 * rr, r_hi = 18 * rr;
      Ring thumb_port;
      for (int c = r_lo; c < r_hi; ++c)
        thumb_port.push_back(palm_rings[1][c]);
      thumb_port.push_back(palm_rings[1][r_hi]);
      thumb_port.push_back(palm_rings[2][r_hi]);
      for (int c = r_hi; c > r_lo; --c)
        thumb_port.push_back(palm_rings[3][c]);
      thumb_port.push_back(palm_rings[3][r_lo]);
      thumb_port.push_back(palm_rings[2][r_lo]);

      // Compute centroid and local radial/distal/dorsal frame for the thumb:
      Vec3 tc{};
      for (Id id : thumb_port)
        tc = tc + out.skin.vertices[id].position;
      tc = tc * (1.0 / double(thumb_port.size()));
      Vec3 t_dir = unit(u_distal * 0.68 + w_anterior * 0.70 - v_dorsal * 0.22);
      Vec3 t_ortho1 = unit(v_dorsal - t_dir * dot(v_dorsal, t_dir));
      Vec3 t_ortho2 = unit(cross(t_dir, t_ortho1));
      std::vector<double> t_ang;
      t_ang.reserve(thumb_port.size());
      for (Id id : thumb_port) {
        Vec3 rel = out.skin.vertices[id].position - tc;
        t_ang.push_back(std::atan2(dot(rel, t_ortho2), dot(rel, t_ortho1)));
      }
      Ring prev = thumb_port;
      const std::array<double, 4> t_lens{0.014, 0.032, 0.050, 0.066};
      const std::array<double, 4> t_rads{0.0115, 0.0102, 0.0094, 0.0076};
      for (int s = 0; s < 4; ++s) {
        double L = t_lens[s] * p.hand_scale * S;
        double dL = (s == 0 ? t_lens[0] : (t_lens[s] - t_lens[s - 1])) * p.hand_scale * S;
        double R = t_rads[s] * p.hand_scale * S;
        double blend = smooth01(0.0, 0.5, double(s + 1) / 4.0);
        Vec3 center = tc + t_dir * L;
        Ring next;
        next.reserve(prev.size());
        for (std::size_t k = 0; k < prev.size(); ++k) {
          Vec3 base_p = out.skin.vertices[prev[k]].position + t_dir * dL;
          Vec3 oval_p = center + (t_ortho1 * cos(t_ang[k]) + t_ortho2 * sin(t_ang[k])) * R;
          next.push_back(add_v(lerp(base_p, oval_p, blend), finger_reg));
        }
        for (std::size_t k = 0; k < prev.size(); ++k) {
          std::size_t kn = (k + 1) % prev.size();
          emit_quad_hand(prev[kn], prev[k], next[k], next[kn], finger_reg);
        }
        if (s == 0)
          out.loops["finger." + side_tag + ".thumb.base"] = next;
        else if (s == 2)
          out.loops["finger." + side_tag + ".thumb.mid"] = next;
        prev = std::move(next);
      }
      out.loops["finger." + side_tag + ".thumb.tip"] = prev;
      Vec3 tip_pos = tc + t_dir * (0.074 * p.hand_scale * S);
      Id tip_id = add_v(tip_pos, finger_reg);
      for (std::size_t k = 0; k < prev.size(); ++k) {
        std::size_t kn = (k + 1) % prev.size();
        emit_tri_hand(prev[kn], prev[k], tip_id, finger_reg);
      }
      register_landmark("hand." + side_tag + ".thumb_tip", tip_id, true,
                        "hand." + std::string(side > 0 ? "right" : "left") + ".thumb_tip");
    }

    // Extract dorsal `d[0..15*rr]` (radial -> ulnar) and palmar `p_arr[0..15*rr]` (radial -> ulnar)
    // plus side columns:
    //   radial edge: knuck[15*rr .. 19*rr] (palmar -> dorsal, 4*rr edges)
    //   ulnar edge:  knuck[34*rr .. 38*rr] (dorsal -> palmar, 4*rr edges)
    std::vector<Id> d_row(15 * rr + 1), p_row(15 * rr + 1);
    for (int i = 0; i <= 15 * rr; ++i) {
      d_row[i] = knuck[19 * rr + i];
      p_row[i] = knuck[15 * rr - i];
    }

    // Build 3 web saddles at cols `3*rr`, `7*rr`, `11*rr` (each `rr` wide x `4*rr` tall).
    struct WebEdges {
      std::vector<Id> radial_d_to_p; // size 4*rr + 1
      std::vector<Id> ulnar_d_to_p;  // size 4*rr + 1
    };
    std::array<WebEdges, 3> webs;
    const std::array<int, 3> web_cols{3 * rr, 7 * rr, 11 * rr};
    for (int wi = 0; wi < 3; ++wi) {
      int c0 = web_cols[wi];
      int rows_v = 4 * rr;
      std::vector<std::vector<Id>> grid(rows_v + 1, std::vector<Id>(rr + 1));
      for (int u = 0; u <= rr; ++u) {
        grid[0][u] = d_row[c0 + u];
        grid[rows_v][u] = p_row[c0 + u];
        Vec3 top_p = out.skin.vertices[grid[0][u]].position;
        Vec3 bot_p = out.skin.vertices[grid[rows_v][u]].position;
        for (int v = 1; v < rows_v; ++v) {
          double t = double(v) / rows_v;
          double bulge = std::sin(pi * t);
          Vec3 pos = lerp(top_p, bot_p, t) + u_distal * (0.004 * bulge * p.hand_scale * S);
          grid[v][u] = add_v(pos, palm_reg);
        }
      }
      // Check saddle quad orientation:
      //   On dorsal top (`v=0`), palm's existing half-edge is `d_row[c0+u] -> d_row[c0+u+1]`.
      //   With `emit_quad_hand(grid[v][u], grid[v+1][u], grid[v+1][u+1], grid[v][u+1])`:
      //   At `v=0` top edge is `grid[0][u+1] -> grid[0][u]` (OPPOSITE to `d_row[c0+u] -> d_row[c0+u+1]`).
      //   At `v=rows_v-1` bottom edge is `grid[rows_v][u] -> grid[rows_v][u+1]` (OPPOSITE to palm's `p_row[u+1]->p_row[u]`).
      for (int v = 0; v < rows_v; ++v) {
        for (int u = 0; u < rr; ++u) {
          emit_quad_hand(grid[v][u], grid[v + 1][u], grid[v + 1][u + 1], grid[v][u + 1], palm_reg);
        }
      }
      webs[wi].radial_d_to_p.resize(rows_v + 1);
      webs[wi].ulnar_d_to_p.resize(rows_v + 1);
      for (int v = 0; v <= rows_v; ++v) {
        webs[wi].radial_d_to_p[v] = grid[v][0];
        webs[wi].ulnar_d_to_p[v] = grid[v][rr];
      }
    }

    // Build 4 fingers: Index, Middle, Ring, Pinky!
    struct FingerSpec {
      const char* name;
      int col_start;
      double length_m;
      double radius_m;
      double splay_rad;
    };
    const std::array<FingerSpec, 4> fingers{{
        {"index", 0, 0.074, 0.0086, 0.095},
        {"middle", 4 * rr, 0.083, 0.0090, 0.030},
        {"ring", 8 * rr, 0.077, 0.0084, -0.030},
        {"pinky", 12 * rr, 0.060, 0.0072, -0.105},
    }};
    for (int fi = 0; fi < 4; ++fi) {
      const auto& fs = fingers[fi];
      int c0 = fs.col_start;
      int c1 = c0 + 3 * rr;
      Ring base_loop;
      // Walk in exact existing boundary half-edge order:
      // 1) Dorsal c0 -> c1 (existing `d_row[c] -> d_row[c+1]`)
      for (int c = c0; c < c1; ++c)
        base_loop.push_back(d_row[c]);
      // 2) Ulnar side (`c1`, dorsal -> palmar):
      if (fi < 3) {
        // Web `fi` left wall `radial_d_to_p[0..4*rr]` has existing half-edges `v -> v+1`.
        for (int v = 0; v < 4 * rr; ++v)
          base_loop.push_back(webs[fi].radial_d_to_p[v]);
      } else {
        // Pinky ulnar palm wall `knuck[34*rr .. 38*rr]` has existing half-edges `k -> k+1`.
        for (int v = 0; v < 4 * rr; ++v)
          base_loop.push_back(knuck[34 * rr + v]);
      }
      // 3) Palmar c1 -> c0 (existing `p_row[c] -> p_row[c-1]`)
      for (int c = c1; c > c0; --c)
        base_loop.push_back(p_row[c]);
      // 4) Radial side (`c0`, palmar -> dorsal):
      if (fi == 0) {
        // Index radial palm wall `knuck[15*rr .. 19*rr]` has existing half-edges `k -> k+1`.
        for (int v = 0; v < 4 * rr; ++v)
          base_loop.push_back(knuck[15 * rr + v]);
      } else {
        // Web `fi - 1` right wall `ulnar_d_to_p[4*rr .. 0]` has existing half-edges `v -> v-1`.
        for (int v = 4 * rr; v > 0; --v)
          base_loop.push_back(webs[fi - 1].ulnar_d_to_p[v]);
      }

      // Compute finger base center & outward splayed direction:
      Vec3 fc{};
      for (Id id : base_loop)
        fc = fc + out.skin.vertices[id].position;
      fc = fc * (1.0 / double(base_loop.size()));
      Vec3 f_dir = unit(u_distal * cos(fs.splay_rad) + w_anterior * sin(fs.splay_rad) -
                        v_dorsal * 0.06);
      Vec3 f_up = unit(v_dorsal - f_dir * dot(v_dorsal, f_dir));
      Vec3 f_lat = unit(cross(f_dir, f_up));
      std::vector<double> f_ang;
      f_ang.reserve(base_loop.size());
      for (Id id : base_loop) {
        Vec3 rel = out.skin.vertices[id].position - fc;
        f_ang.push_back(std::atan2(dot(rel, f_lat), dot(rel, f_up)));
      }

      out.loops["finger." + side_tag + "." + fs.name + ".base"] = base_loop;
      Ring prev = base_loop;
      const int n_segs = 5 * rr;
      for (int s = 1; s <= n_segs; ++s) {
        double t = double(s) / double(n_segs);
        double L = fs.length_m * t * p.hand_scale * S;
        // Subtle joint swells at proximal/distal IP joints (t~0.42, t~0.74) & tip taper.
        double swell = 1.0 + 0.06 * std::exp(-sq((t - 0.42) / 0.08)) +
                       0.04 * std::exp(-sq((t - 0.74) / 0.08));
        double taper = 1.0 - 0.28 * smooth01(0.65, 1.0, t);
        double R = fs.radius_m * swell * taper * p.hand_scale * S;
        double droop = -0.004 * t * t * p.hand_scale * S;
        Vec3 center = fc + f_dir * L + v_dorsal * droop;
        double blend = smooth01(0.0, 0.35, t);
        Ring next;
        next.reserve(prev.size());
        for (std::size_t k = 0; k < prev.size(); ++k) {
          Vec3 base_p = out.skin.vertices[prev[k]].position +
                        f_dir * (fs.length_m / n_segs * p.hand_scale * S);
          Vec3 oval_p = center + (f_up * cos(f_ang[k]) * 0.90 + f_lat * sin(f_ang[k])) * R;
          next.push_back(add_v(lerp(base_p, oval_p, blend), finger_reg));
        }
        for (std::size_t k = 0; k < prev.size(); ++k) {
          std::size_t kn = (k + 1) % prev.size();
          emit_quad_hand(prev[kn], prev[k], next[k], next[kn], finger_reg);
        }
        if (s == (2 * n_segs) / 5)
          out.loops["finger." + side_tag + "." + fs.name + ".mid"] = next;
        prev = std::move(next);
      }
      out.loops["finger." + side_tag + "." + fs.name + ".tip"] = prev;
      Vec3 tip_pos = fc + f_dir * (fs.length_m * 1.08 * p.hand_scale * S) -
                     v_dorsal * (0.0045 * p.hand_scale * S);
      Id tip_id = add_v(tip_pos, finger_reg);
      for (std::size_t k = 0; k < prev.size(); ++k) {
        std::size_t kn = (k + 1) % prev.size();
        emit_tri_hand(prev[kn], prev[k], tip_id, finger_reg);
      }
      register_landmark("hand." + side_tag + "." + fs.name + "_tip", tip_id, true,
                        "hand." + std::string(side > 0 ? "right" : "left") + "." + fs.name +
                            "_tip");
    }
  }

  // Canonical foot (Left foot, then exact X-mirror + winding flip for Right foot),
  // stitched seamlessly to the `20*rr`-vertex ankle boundary ring.
  void build_foot_and_toes(const Ring& ankle_ring_in, Vec3 ankle_center, int side) {
    // `ankle_ring_in` (`20*rr` vertices, ordered along leg's existing bottom boundary half-edges):
    //   0 .. 8*rr - 1:   Anterior (`Medial -> Lateral`)
    //   8*rr .. 16*rr - 1: Posterior (`Lateral -> Medial`)
    //   16*rr .. 20*rr - 1: Medial (`Posterior -> Anterior`)
    // Note: on Left Leg (`side = +1`), Medial is inner (`x` near 0), Lateral is outer (`+X`).
    // On Right Leg (`side == -1`), `hip_right` has `8*rr` at Anterior-Medial, `0` at Lateral,
    // `12*rr` at Posterior-Medial, so reversing from `8*rr` aligns every corner with `foot_cw`!
    const int k20 = 20 * rr;
    Ring ankle(k20);
    if (side > 0) {
      ankle = ankle_ring_in;
    } else {
      for (int k = 0; k < k20; ++k) {
        int src = (8 * rr - k + k20) % k20;
        ankle[k] = ankle_ring_in[src];
      }
    }

    const SemanticRegion foot_reg =
        side > 0 ? SemanticRegion::FootLeft : SemanticRegion::FootRight;
    const SemanticRegion toe_reg =
        side > 0 ? SemanticRegion::ToesLeft : SemanticRegion::ToesRight;
    const std::string side_tag = side > 0 ? "left" : "right";
    const std::string opp_tag = side > 0 ? "right" : "left";

    auto emit_quad_foot = [&](Id a, Id b, Id c, Id d, SemanticRegion reg) {
      if (side > 0)
        add_quad(a, b, c, d, reg);
      else
        add_quad(d, c, b, a, reg);
    };
    auto emit_tri_foot = [&](Id a, Id b, Id c, SemanticRegion reg) {
      if (side > 0)
        add_tri(a, b, c, reg);
      else
        add_tri(c, b, a, reg);
    };

    const double fscale = p.foot_scale * S;
    // Foot local coords relative to ground under ankle center (`y = 0`):
    //   `u_lat`: 0 = medial border, + = lateral (`side` * +X)
    //   `z`: heel at `-0.068 * fscale`, ball at `+0.135 * fscale`, toes out to `+0.185 * fscale`.
    auto foot_pt = [&](double x_from_mid, double y_above_floor, double z_rel) {
      return Vec3{ankle_center.x + side * x_from_mid * fscale,
                  std::max(0.0, y_above_floor * fscale),
                  ankle_center.z + z_rel * fscale};
    };

    // Build longitudinal foot slices along `z` (`z_idx = 0 .. 8*rr`), circumference `38*rr`:
    //   0 .. 15*rr - 1:   Plantar sole (lateral -> medial)
    //   15*rr .. 19*rr - 1: Medial wall (sole -> dorsal)
    //   19*rr .. 34*rr - 1: Dorsal instep (medial -> lateral)
    //   34*rr .. 38*rr - 1: Lateral wall (dorsal -> sole)
    // Wait: check dorsal quad normal on Left foot (`side = +1`)!
    //   `dorsal` index `u` goes Medial (`-0.044`) -> Lateral (`+0.048`, i.e., `+X`).
    //   `z` slice `v` goes Heel (`-Z`) -> Ball (`+Z`).
    //   For `+Y` outward normal: `(dv = +Z) x (du = +X) = +Y`!
    //   So `emit_quad_foot(ring[v][k], ring[v+1][k], ring[v+1][k+1], ring[v][k+1])` gives:
    //   On Dorsal (`k` goes `+X`, `v` goes `+Z`): `(ring[v+1][k] - ring[v][k]) x (ring[v][k+1] - ring[v][k]) = (+Z) x (+X) = +Y`!
    //   On Plantar (`k` goes `-X`, `v` goes `+Z`): `(+Z) x (-X) = -Y` (DOWNWARD)!
    //   On Medial (`k` goes `+Y`, `v` goes `+Z`): `(+Z) x (+Y) = -X` (MEDIAL INWARD)!
    //   On Lateral (`k` goes `-Y`, `v` goes `+Z`): `(+Z) x (-Y) = +X` (LATERAL OUTWARD)!
    //   EVERY SINGLE SIDE OF THE FOOT SHELL HAS EXACT OUTWARD NORMAL!

    const int n_z = 8 * rr;
    // Socket window omitted on dorsal top: `u in [5*rr .. 11*rr)` (`6*rr` wide, `c_dorsal = 19*rr + u`),
    // `v in [1*rr .. 5*rr)` (`4*rr` deep). Total boundary edges = `2*(6*rr + 4*rr) = 20*rr`!
    const int u0 = 5 * rr, u1 = 11 * rr;
    const int v0 = 1 * rr, v1 = 5 * rr;

    std::vector<Ring> foot_rings(n_z + 1, Ring(38 * rr, std::numeric_limits<Id>::max()));
    auto inside_ankle_socket_v = [&](int v, int k) {
      return (v > v0 && v < v1) && (k > 19 * rr + u0 && k < 19 * rr + u1);
    };
    for (int v = 0; v <= n_z; ++v) {
      double t = double(v) / n_z; // 0 = heel back (-0.056), 1 = toe base (+0.132)
      double z = -0.056 + 0.188 * t;
      double hw = 0.032 + 0.015 * smooth01(0.25, 0.90, t);
      double cx = 0.004 * smooth01(0.2, 0.9, t); // slight medial-to-lateral shift
      double arch_lift = 0.014 * std::exp(-sq((t - 0.38) / 0.18));
      double instep_h = 0.072 * (1.0 - 0.42 * smooth01(0.15, 0.70, t)) -
                        0.022 * smooth01(0.65, 1.0, t);
      instep_h = std::max(0.024, instep_h);

      auto& ring = foot_rings[v];
      for (int i = 0; i < 15 * rr; ++i) { // Plantar: lateral (+hw) -> medial (-hw)
        double u = double(i) / (15 * rr);
        double x = cx + (1.0 - 2.0 * u) * hw;
        // Medial longitudinal arch lifts only the medial half (`u > 0.5`) smoothly.
        double med = smooth01(0.45, 0.95, u);
        double y = arch_lift * med;
        ring[i] = add_v(foot_pt(x, y, z), foot_reg);
      }
      for (int i = 0; i < 4 * rr; ++i) { // Medial wall: sole -> dorsal
        double s = double(i) / (4 * rr);
        double y0 = arch_lift;
        double y1 = instep_h * 0.74;
        double y = y0 * (1.0 - s) + y1 * s;
        double x = cx - hw * (1.0 + 0.06 * sin(pi * s));
        ring[15 * rr + i] = add_v(foot_pt(x, y, z), foot_reg);
      }
      for (int i = 0; i < 15 * rr; ++i) { // Dorsal: medial (-hw) -> lateral (+hw)
        int k_idx = 19 * rr + i;
        if (inside_ankle_socket_v(v, k_idx))
          continue;
        double u = double(i) / (15 * rr);
        double x = cx + (-1.0 + 2.0 * u) * hw;
        double dome = sin(pi * u);
        double y = instep_h * (0.74 + 0.26 * dome);
        ring[k_idx] = add_v(foot_pt(x, y, z), foot_reg);
      }
      for (int i = 0; i < 4 * rr; ++i) { // Lateral wall: dorsal -> sole
        double s = double(i) / (4 * rr);
        double y = instep_h * 0.74 * (1.0 - s);
        double x = cx + hw * (1.0 + 0.06 * sin(pi * s));
        ring[34 * rr + i] = add_v(foot_pt(x, y, z), foot_reg);
      }
    }

    for (int v = 0; v < n_z; ++v) {
      for (int k = 0; k < 38 * rr; ++k) {
        bool in_socket = (v >= v0 && v < v1) && (k >= 19 * rr + u0 && k < 19 * rr + u1);
        if (in_socket)
          continue;
        int kn = (k + 1) % (38 * rr);
        emit_quad_foot(foot_rings[v][k], foot_rings[v + 1][k], foot_rings[v + 1][kn],
                       foot_rings[v][kn], foot_reg);
      }
    }

    // Cap posterior heel (`v = 0`)!
    // Check existing boundary half-edges at `v = 0`:
    //   quad at `v=0` has back edge `foot_rings[0][kn] -> foot_rings[0][k]`.
    //   So `emit_tri_foot(foot_rings[0][k], foot_rings[0][kn], heel_tip)` is opposite and outward (`-Z`)!
    Vec3 heel_pos = foot_pt(0.0, 0.028, -0.068);
    Id heel_tip = add_v(heel_pos, foot_reg);
    for (int k = 0; k < 38 * rr; ++k) {
      int kn = (k + 1) % (38 * rr);
      emit_tri_foot(foot_rings[0][k], foot_rings[0][kn], heel_tip, foot_reg);
    }
    register_landmark("foot." + side_tag + ".heel", heel_tip, true, "foot." + opp_tag + ".heel");

    // Extract dorsal ankle socket cycle in CLOCKWISE order from `+Y` (matching `ankle`!):
    //   Anterior (`v = v1`): Medial (`u0`) -> Lateral (`u1`): `6*rr` edges
    //   Lateral  (`u = u1`): Anterior (`v1`) -> Posterior (`v0`): `4*rr` edges
    //   Posterior(`v = v0`): Lateral (`u1`) -> Medial (`u0`): `6*rr` edges
    //   Medial   (`u = u0`): Posterior (`v0`) -> Anterior (`v1`): `4*rr` edges
    Ring foot_cw;
    foot_cw.reserve(k20);
    for (int u = u0; u < u1; ++u)
      foot_cw.push_back(foot_rings[v1][19 * rr + u]);
    for (int v = v1; v > v0; --v)
      foot_cw.push_back(foot_rings[v][19 * rr + u1]);
    for (int u = u1; u > u0; --u)
      foot_cw.push_back(foot_rings[v0][19 * rr + u]);
    for (int v = v0; v < v1; ++v)
      foot_cw.push_back(foot_rings[v][19 * rr + u0]);

    // Align `ankle` (`0..8*rr` ant, `8*rr..16*rr` post, `16*rr..20*rr` med) with `foot_cw`
    // (`0..6*rr` ant, `6*rr..10*rr` lat, `10*rr..16*rr` post, `16*rr..20*rr` med):
    // Notice indices `0` (Anterior-Medial corner) AND `16*rr` (Posterior-Medial corner)
    // ALREADY align at the exact same anatomical corners (`Anterior-Medial` and `Posterior-Medial`)!!
    for (int k = 0; k < k20; ++k) {
      int kn = (k + 1) % k20;
      emit_quad_foot(ankle[kn], ankle[k], foot_cw[k], foot_cw[kn],
                     side > 0 ? SemanticRegion::AnkleLeft : SemanticRegion::AnkleRight);
    }
    out.loops["foot." + side_tag + ".arch"] = foot_rings[v1];
    out.loops["foot." + side_tag + ".toe_base"] = foot_rings.back();

    // Forefoot (`v = n_z`): branch `38*rr` ball ring into **5 distinct toes**!
    //   Cols `0 .. 3*rr`:   Hallux (Big Toe, medial `u0..3*rr`)
    //   Col  `3*rr .. 4*rr`: Web 1
    //   Cols `4*rr .. 6*rr`: Toe 2
    //   Col  `6*rr .. 7*rr`: Web 2
    //   Cols `7*rr .. 9*rr`: Toe 3
    //   Col  `9*rr .. 10*rr`: Web 3
    //   Cols `10*rr .. 12*rr`: Toe 4
    //   Col  `12*rr .. 13*rr`: Web 4
    //   Cols `13*rr .. 15*rr`: Toe 5 (Little Toe, lateral)
    const Ring& ball = foot_rings.back();
    std::vector<Id> d_row(15 * rr + 1), p_row(15 * rr + 1);
    for (int i = 0; i <= 15 * rr; ++i) {
      d_row[i] = ball[19 * rr + i]; // medial (0) -> lateral (15*rr)
      p_row[i] = ball[15 * rr - i]; // medial (0) -> lateral (15*rr)
    }

    struct ToeWeb {
      std::vector<Id> med_d_to_p, lat_d_to_p;
    };
    std::array<ToeWeb, 4> webs;
    const std::array<int, 4> web_cols{3 * rr, 6 * rr, 9 * rr, 12 * rr};
    for (int wi = 0; wi < 4; ++wi) {
      int c0 = web_cols[wi];
      int rows_v = 4 * rr;
      std::vector<std::vector<Id>> grid(rows_v + 1, std::vector<Id>(rr + 1));
      for (int u = 0; u <= rr; ++u) {
        grid[0][u] = d_row[c0 + u];
        grid[rows_v][u] = p_row[c0 + u];
        Vec3 top_p = out.skin.vertices[grid[0][u]].position;
        Vec3 bot_p = out.skin.vertices[grid[rows_v][u]].position;
        for (int v = 1; v < rows_v; ++v) {
          double t = double(v) / rows_v;
          double bulge = sin(pi * t);
          Vec3 pos = lerp(top_p, bot_p, t) + Vec3{0.0, 0.0, 0.003 * bulge * fscale};
          grid[v][u] = add_v(pos, foot_reg);
        }
      }
      // On dorsal top (`v=0`), `ball`'s existing half-edge is `d_row[c0+u] -> d_row[c0+u+1]`.
      // `emit_quad_foot(grid[v][u], grid[v+1][u], grid[v+1][u+1], grid[v][u+1])` matches!
      for (int v = 0; v < rows_v; ++v) {
        for (int u = 0; u < rr; ++u) {
          emit_quad_foot(grid[v][u], grid[v + 1][u], grid[v + 1][u + 1], grid[v][u + 1], foot_reg);
        }
      }
      webs[wi].med_d_to_p.resize(rows_v + 1);
      webs[wi].lat_d_to_p.resize(rows_v + 1);
      for (int v = 0; v <= rows_v; ++v) {
        webs[wi].med_d_to_p[v] = grid[v][0];
        webs[wi].lat_d_to_p[v] = grid[v][rr];
      }
    }

    struct ToeSpec {
      const char* name;
      int c0, width_cols;
      double len_m, rad_m, splay_x;
    };
    const std::array<ToeSpec, 5> toes{{
        {"toe1", 0, 3 * rr, 0.048, 0.0098, -0.02},
        {"toe2", 4 * rr, 2 * rr, 0.045, 0.0068, 0.00},
        {"toe3", 7 * rr, 2 * rr, 0.040, 0.0064, 0.02},
        {"toe4", 10 * rr, 2 * rr, 0.034, 0.0058, 0.04},
        {"toe5", 13 * rr, 2 * rr, 0.027, 0.0052, 0.06},
    }};
    for (int ti = 0; ti < 5; ++ti) {
      const auto& ts = toes[ti];
      int c0 = ts.c0, c1 = c0 + ts.width_cols;
      Ring base_loop;
      // 1) Dorsal c0 -> c1
      for (int c = c0; c < c1; ++c)
        base_loop.push_back(d_row[c]);
      // 2) Lateral side (`c1`, dorsal -> palmar)
      if (ti < 4) {
        for (int v = 0; v < 4 * rr; ++v)
          base_loop.push_back(webs[ti].med_d_to_p[v]);
      } else {
        for (int v = 0; v < 4 * rr; ++v)
          base_loop.push_back(ball[34 * rr + v]);
      }
      // 3) Palmar c1 -> c0
      for (int c = c1; c > c0; --c)
        base_loop.push_back(p_row[c]);
      // 4) Medial side (`c0`, palmar -> dorsal)
      if (ti == 0) {
        for (int v = 0; v < 4 * rr; ++v)
          base_loop.push_back(ball[15 * rr + v]);
      } else {
        for (int v = 4 * rr; v > 0; --v)
          base_loop.push_back(webs[ti - 1].lat_d_to_p[v]);
      }

      Vec3 tc{};
      for (Id id : base_loop)
        tc = tc + out.skin.vertices[id].position;
      tc = tc * (1.0 / double(base_loop.size()));
      Vec3 dir = unit(Vec3{side * ts.splay_x, 0.0, 1.0});
      std::vector<double> ang;
      ang.reserve(base_loop.size());
      for (Id id : base_loop) {
        Vec3 rel = out.skin.vertices[id].position - tc;
        ang.push_back(std::atan2(rel.y, side * rel.x));
      }

      Ring prev = base_loop;
      const int n_t = 3 * rr;
      for (int s = 1; s <= n_t; ++s) {
        double t = double(s) / double(n_t);
        double L = ts.len_m * t * fscale;
        double R = ts.rad_m * (1.0 - 0.25 * smooth01(0.6, 1.0, t)) * fscale;
        Vec3 center = tc + dir * L;
        center.y = std::max(R * 0.72, center.y * (1.0 - 0.3 * t) + R * 0.75 * (0.3 * t));
        double blend = smooth01(0.0, 0.4, t);
        Ring next;
        next.reserve(prev.size());
        for (std::size_t k = 0; k < prev.size(); ++k) {
          Vec3 base_p = out.skin.vertices[prev[k]].position + dir * (ts.len_m / n_t * fscale);
          Vec3 oval_p =
              center + Vec3{side * cos(ang[k]) * R, sin(ang[k]) * R * 0.72, 0.0};
          Vec3 q = lerp(base_p, oval_p, blend);
          q.y = std::max(ankle_center.y * 0.0, q.y);
          next.push_back(add_v(q, toe_reg));
        }
        for (std::size_t k = 0; k < prev.size(); ++k) {
          std::size_t kn = (k + 1) % prev.size();
          emit_quad_foot(prev[kn], prev[k], next[k], next[kn], toe_reg);
        }
        prev = std::move(next);
      }
      Vec3 tip_pos = tc + dir * (ts.len_m * 1.12 * fscale);
      tip_pos.y = std::max(0.005 * fscale, tip_pos.y * 0.65);
      Id tip_id = add_v(tip_pos, toe_reg);
      for (std::size_t k = 0; k < prev.size(); ++k) {
        std::size_t kn = (k + 1) % prev.size();
        emit_tri_foot(prev[kn], prev[k], tip_id, toe_reg);
      }
      if (ti == 0) {
        register_landmark("foot." + side_tag + ".big_toe_tip", tip_id, true,
                          "foot." + opp_tag + ".big_toe_tip");
      } else if (ti == 4) {
        register_landmark("foot." + side_tag + ".small_toe_tip", tip_id, true,
                          "foot." + opp_tag + ".small_toe_tip");
      }
    }
    register_landmark("foot." + side_tag + ".ball_medial",
                      foot_rings[n_z - 1][15 * rr], true,
                      "foot." + opp_tag + ".ball_medial");
    register_landmark("foot." + side_tag + ".ball_lateral",
                      foot_rings[n_z - 1][0], true,
                      "foot." + opp_tag + ".ball_lateral");
  }

  void run() {
    // 1. Build P3.6 head & extract open neck boundary loop cleanly.
    face_anatomy::Parameters fp;
    fp.resolution = p.resolution;
    fp.head_width = p.head_width;
    fp.nose_projection = p.nose_projection;
    fp.ear_relief = p.ear_relief;
    fp.neck_width = p.neck_width;
    face_anatomy::Head fh = face_anatomy::build(fp);

    // Apply subtle facial asymmetry in head-local space BEFORE mounting, keeping
    // orbital socket/margins and mouth margins strictly fixed for globe/lip safety.
    std::set<Id> eye_mouth_protected;
    for (const auto& [lname, lvec] : fh.loops) {
      if (lname.rfind("eye.", 0) == 0 || lname.rfind("mouth.", 0) == 0) {
        for (Id id : lvec)
          eye_mouth_protected.insert(id);
      }
    }
    if (p.asymmetry.nose_lateral_m != 0.0 || p.asymmetry.brow_asymmetry_m != 0.0 ||
        p.asymmetry.cheek_asymmetry_m != 0.0) {
      for (Id id = 0; id < fh.skin.vertices.size(); ++id) {
        if (eye_mouth_protected.contains(id))
          continue;
        Vec3& q = fh.skin.vertices[id].position;
        if (p.asymmetry.nose_lateral_m != 0.0 && q.z > 0.035) {
          double w = std::exp(-sq(q.x / 0.018) - sq((q.y + 0.004) / 0.024));
          q.x += p.asymmetry.nose_lateral_m * w;
        }
        if (p.asymmetry.brow_asymmetry_m != 0.0 && q.z > 0.030) {
          double wL = std::exp(-sq((q.x - 0.032) / 0.018) - sq((q.y - 0.038) / 0.010));
          double wR = std::exp(-sq((q.x + 0.032) / 0.018) - sq((q.y - 0.038) / 0.010));
          q.y += p.asymmetry.brow_asymmetry_m * (0.5 * wL - 0.5 * wR);
        }
        if (p.asymmetry.cheek_asymmetry_m != 0.0 && q.z > 0.020) {
          double wL = std::exp(-sq((q.x - 0.048) / 0.022) - sq((q.y + 0.006) / 0.020));
          double wR = std::exp(-sq((q.x + 0.048) / 0.022) - sq((q.y + 0.006) / 0.020));
          q.z += p.asymmetry.cheek_asymmetry_m * (0.5 * wL - 0.5 * wR);
        }
      }
    }

    // Remove the single bottom neck pole vertex & its `96*rr` cap triangles.
    Id bottom_pole = 0;
    double min_y = std::numeric_limits<double>::infinity();
    for (Id i = 0; i < fh.skin.vertices.size(); ++i) {
      if (fh.skin.vertices[i].position.y < min_y) {
        min_y = fh.skin.vertices[i].position.y;
        bottom_pole = i;
      }
    }
    need(min_y < -0.160 - 5e-5, "character_anatomy: unexpected head bottom cap pole");

    Mesh head_open;
    head_open.name = fh.skin.name;
    head_open.material = fh.skin.material;
    head_open.vertices.reserve(fh.skin.vertices.size() - 1);
    std::vector<Id> head_remap(fh.skin.vertices.size(), std::numeric_limits<Id>::max());
    for (Id i = 0; i < fh.skin.vertices.size(); ++i) {
      if (i == bottom_pole)
        continue;
      head_remap[i] = static_cast<Id>(head_open.vertices.size());
      head_open.vertices.push_back(fh.skin.vertices[i]);
    }
    for (std::size_t k = 0; k < fh.skin.indices.size(); k += 3) {
      Id a = fh.skin.indices[k], b = fh.skin.indices[k + 1], c = fh.skin.indices[k + 2];
      if (a == bottom_pole || b == bottom_pole || c == bottom_pole)
        continue;
      head_open.indices.push_back(head_remap[a]);
      head_open.indices.push_back(head_remap[b]);
      head_open.indices.push_back(head_remap[c]);
    }

    const auto& rest = rr == 1 ? rest_head<1>() : rest_head<2>();
    // Exactly one neck pole is removed in both poses. All other vertex ids
    // come from the same shape-independent grid and patch generators.
    auto rest_pos = [&](Id id) { return rest.skin.vertices[id + (id >= bottom_pole)].position; };
    // Classify head vertices semantically using head-local coordinates BEFORE moving head.
    std::vector<SemanticRegion> head_vreg(head_open.vertices.size(), SemanticRegion::Cranium);
    std::set<Id> head_protected;
    auto remap_loop = [&](const std::string& name, const Ring& src) {
      Ring dst;
      dst.reserve(src.size());
      for (Id i : src)
        dst.push_back(head_remap[i]);
      out.loops[name] = std::move(dst);
    };
    for (const auto& [lname, lvec] : fh.loops)
      remap_loop(lname, lvec);

    for (const auto& [lname, lvec] : out.loops) {
      if (lname.rfind("eye.", 0) == 0 &&
          (lname.find(".margin") != std::string::npos ||
           lname.find(".waterline") != std::string::npos ||
           lname.find(".upper") != std::string::npos ||
           lname.find(".lower") != std::string::npos ||
           lname.find(".anterior.") != std::string::npos)) {
        for (Id id : lvec)
          head_protected.insert(id);
      }
      if (lname.rfind("mouth.", 0) == 0 &&
          (lname.find(".margin") != std::string::npos ||
           lname.find(".upper") != std::string::npos ||
           lname.find(".lower") != std::string::npos ||
           lname.find(".vermilion") != std::string::npos)) {
        for (Id id : lvec)
          head_protected.insert(id);
      }
    }

    // Mark explicit face loop regions first, then spatial region assignment for remaining grid.
    auto mark_eye_rings = [&](const std::string& tag, bool left) {
      double eye_y = rest.eye_centers[left ? 0 : 1].y;
      for (int k = 1; k <= 16 * rr; ++k) {
        const auto& ring = out.loops.at(tag + ".anterior." + std::to_string(k));
        for (Id id : ring) {
          if (k >= 10 * rr) {
            head_vreg[id] =
                (rest_pos(id).y >= eye_y)
                    ? (left ? SemanticRegion::EyelidUpperLeft : SemanticRegion::EyelidUpperRight)
                    : (left ? SemanticRegion::EyelidLowerLeft : SemanticRegion::EyelidLowerRight);
          } else {
            head_vreg[id] =
                left ? SemanticRegion::EyeSocketLeft : SemanticRegion::EyeSocketRight;
          }
        }
      }
      for (int k = 1; k <= 1 + 32 * rr; ++k) {
        const auto& ring = out.loops.at(tag + ".posterior." + std::to_string(k));
        for (Id id : ring) {
          if (k <= 4 * rr) {
            head_vreg[id] =
                (rest_pos(id).y >= eye_y)
                    ? (left ? SemanticRegion::EyelidUpperLeft : SemanticRegion::EyelidUpperRight)
                    : (left ? SemanticRegion::EyelidLowerLeft : SemanticRegion::EyelidLowerRight);
          } else {
            head_vreg[id] =
                left ? SemanticRegion::EyeSocketLeft : SemanticRegion::EyeSocketRight;
          }
        }
      }
    };
    mark_eye_rings("eye.left", true);
    mark_eye_rings("eye.right", false);

    // Tag mouth/nose/ear loop rings & interior patches via BFS inside their `.support` rings.
    auto build_head_adj = [&]() {
      std::vector<std::vector<Id>> adj(head_open.vertices.size());
      for (std::size_t k = 0; k < head_open.indices.size(); k += 3) {
        Id a = head_open.indices[k], b = head_open.indices[k + 1], c = head_open.indices[k + 2];
        adj[a].push_back(b);
        adj[a].push_back(c);
        adj[b].push_back(a);
        adj[b].push_back(c);
        adj[c].push_back(a);
        adj[c].push_back(b);
      }
      return adj;
    };
    auto head_adj = build_head_adj();

    // Pre-mark remaining head grid spatially before patch floods overwrite inner patch regions.
    for (Id i = 0; i < head_open.vertices.size(); ++i) {
      if (head_vreg[i] != SemanticRegion::Cranium)
        continue;
      Vec3 q = rest_pos(i);
      if (q.y < -0.075)
        head_vreg[i] = SemanticRegion::Neck;
      else if (q.y < -0.038 && q.z > 0.002)
        head_vreg[i] = SemanticRegion::JawChin;
      else if (q.y >= 0.044 && q.z > 0.022)
        head_vreg[i] = SemanticRegion::Forehead;
      else if (q.y >= 0.028 && q.y < 0.044 && q.z > 0.035 && std::abs(q.x) > 0.012)
        head_vreg[i] = q.x > 0 ? SemanticRegion::BrowLeft : SemanticRegion::BrowRight;
      else if (q.y >= -0.038 && q.y < 0.028 && q.z > 0.020 && std::abs(q.x) > 0.023)
        head_vreg[i] = q.x > 0 ? SemanticRegion::CheekLeft : SemanticRegion::CheekRight;
      else if (q.z > 0.032 && std::abs(q.x) <= 0.023 && q.y >= -0.030 && q.y <= 0.025)
        head_vreg[i] = SemanticRegion::Nose;
      else if (q.z > 0.030)
        head_vreg[i] = SemanticRegion::FaceFront;
    }

    auto flood_patch = [&](const std::string& support_name, const std::string& seed_name,
                           SemanticRegion reg) {
      const auto& sup = out.loops.at(support_name);
      const auto& seed = out.loops.at(seed_name);
      std::set<Id> border(sup.begin(), sup.end());
      std::vector<Id> q;
      std::set<Id> vis;
      for (Id id : seed) {
        if (vis.insert(id).second)
          q.push_back(id);
      }
      for (std::size_t idx = 0; idx < q.size(); ++idx) {
        Id cur = q[idx];
        head_vreg[cur] = reg;
        for (Id nb : head_adj[cur]) {
          if (!border.contains(nb) && vis.insert(nb).second)
            q.push_back(nb);
        }
      }
    };
    flood_patch("ear.left.support", "ear.left.helix", SemanticRegion::EarLeft);
    flood_patch("ear.right.support", "ear.right.helix", SemanticRegion::EarRight);
    flood_patch("nose.left.support", "nose.left.ala", SemanticRegion::Nose);
    flood_patch("nose.right.support", "nose.right.ala", SemanticRegion::Nose);
    for (Id id : out.loops.at("nose.left.floor"))
      head_vreg[id] = SemanticRegion::NostrilLeft;
    for (Id id : out.loops.at("nose.right.floor"))
      head_vreg[id] = SemanticRegion::NostrilRight;
    flood_patch("mouth.support", "mouth.vermilion", SemanticRegion::LipUpper);
    for (Id id : out.loops.at("mouth.lower"))
      head_vreg[id] = SemanticRegion::LipLower;
    for (Id id : out.loops.at("mouth.floor"))
      head_vreg[id] = SemanticRegion::MouthCavity;
    // Refine lower lip vs upper lip inside mouth patch using margin mid-y:
    {
      double lip_mid_y = 0.0;
      const auto& u_lip = out.loops.at("mouth.upper");
      const auto& l_lip = out.loops.at("mouth.lower");
      for (std::size_t k = 0; k < u_lip.size(); ++k) {
        lip_mid_y += 0.5 * (rest_pos(u_lip[k]).y +
                            rest_pos(l_lip[k]).y);
      }
      lip_mid_y /= double(u_lip.size());
      for (Id i = 0; i < head_open.vertices.size(); ++i) {
        if (head_vreg[i] == SemanticRegion::LipUpper &&
            rest_pos(i).y < lip_mid_y) {
          head_vreg[i] = SemanticRegion::LipLower;
        }
      }
    }

    // Recover ordered open neck boundary loop from `head_open` (`96*rr` edges).
    auto head_topo = geometry::analyze(head_open);
    need(!head_topo.nonmanifold_edges && !head_topo.nonmanifold_vertices &&
             !head_topo.degenerate_faces && !head_topo.duplicate_faces &&
             !head_topo.winding_conflicts && !head_topo.unused_vertices &&
             head_topo.boundary_edges == static_cast<std::size_t>(96 * rr),
         "character_anatomy: unexpected open head boundary");
    std::map<Id, Id> boundary_next;
    for (std::size_t k = 0; k < head_open.indices.size(); ++k) {
      if (head_topo.twins[k] == geometry::no_halfedge) {
        Id u = head_open.indices[k];
        Id v = head_open.indices[k - (k % 3) + (k + 1) % 3];
        boundary_next[u] = v;
      }
    }
    Id start_v = boundary_next.begin()->first;
    double best_score = std::numeric_limits<double>::infinity();
    for (const auto& [u, v] : boundary_next) {
      (void)v;
      Vec3 qp = rest_pos(u);
      if (qp.z < 0.0) {
        double sc = std::abs(qp.x);
        if (sc < best_score) {
          best_score = sc;
          start_v = u;
        }
      }
    }
    Ring head_neck_loop;
    head_neck_loop.reserve(boundary_next.size());
    {
      Id cur = start_v;
      for (std::size_t step = 0; step < boundary_next.size(); ++step) {
        head_neck_loop.push_back(cur);
        cur = boundary_next.at(cur);
      }
      need(cur == start_v, "character_anatomy: head neck boundary did not close");
    }

    // 2. Compute standing skeleton & torso vertical dimensions (metres, Y-up, soles at y=0).
    const double y_crotch = 0.800 * S * p.leg_length;
    const double torso_h = 0.625 * S;
    const double y_neck_collar = y_crotch + torso_h;
    const Vec3 neck_anchor_local{0.0, -0.160, -0.0145};
    const double lordosis_neck_z = 0.008 * S * (p.spine_lordosis - 1.0);
    const Vec3 neck_mount_world{0.0, y_neck_collar + 0.022 * S,
                                -0.0145 * head_scale + lordosis_neck_z};

    // Transform open head + eyeballs into full-character world frame and copy into `out`.
    out.skin.name = "Meshyni 3.8B connected anatomical character";
    out.skin.material = 0;
    for (Id i = 0; i < head_open.vertices.size(); ++i) {
      Vec3 wp = neck_mount_world +
                (head_open.vertices[i].position - neck_anchor_local) * head_scale;
      add_v(wp, head_vreg[i]);
    }
    for (std::size_t k = 0; k < head_open.indices.size(); k += 3) {
      Id a = head_open.indices[k], b = head_open.indices[k + 1], c = head_open.indices[k + 2];
      // Assign triangle semantic region from primary vertex region.
      add_tri(a, b, c, head_vreg[a]);
    }
    for (Id id : head_protected)
      out.protected_margin_vertices.push_back(id);
    out.loops["head.neck_seam"] = head_neck_loop;

    for (int ei = 0; ei < 2; ++ei) {
      out.eyes[ei] = fh.eyes[ei];
      for (auto& v : out.eyes[ei].vertices) {
        v.position = neck_mount_world + (v.position - neck_anchor_local) * head_scale;
      }
      out.eye_centers[ei] =
          neck_mount_world + (fh.eye_centers[ei] - neck_anchor_local) * head_scale;
    }
    out.eye_radius = fh.eye_radius * head_scale;

    // 3. Build Torso (`N_torso = 36*rr` columns x `M_torso = 16*rr` rows) + Perineal Saddle.
    const int N_torso = 36 * rr;
    const int M_torso = 16 * rr;
    const int j_arm_lo = 9 * rr;
    const int j_arm_hi = 13 * rr;

    struct TorsoStation {
      double t, rx, rz_front, rz_back, zc;
    };
    const std::array<TorsoStation, 9> stations{{
        {0.00, 0.165 * p.hip_width, 0.105 * p.hip_width, 0.132 * p.hip_width, 0.000},
        {0.12, 0.175 * p.hip_width, 0.110 * p.hip_width, 0.140 * p.hip_width, -0.005},
        {0.26, 0.156 * (0.55 * p.hip_width + 0.45 * p.waist_width), 0.102, 0.112, 0.010},
        {0.42, 0.136 * p.waist_width, 0.092 * p.waist_width, 0.098, 0.014},
        {0.58, 0.156 * (0.5 * p.waist_width + 0.5 * p.shoulder_width),
         0.108 * p.chest_depth, 0.106, 0.004},
        {0.68, 0.172 * p.shoulder_width, 0.118 * p.chest_depth, 0.116, -0.004},
        {0.84, 0.188 * p.shoulder_width, 0.116 * p.chest_depth, 0.118, -0.012},
        {0.94, 0.112 * (0.5 + 0.5 * p.shoulder_width), 0.068, 0.084, -0.014},
        {1.00, 0.058 * (head_scale / S) * p.head_width * p.neck_width,
         0.038 * (head_scale / S), 0.067 * (head_scale / S), -0.0145},
    }};
    auto sample_torso = [&](double t) {
      std::size_t idx = 0;
      while (idx + 2 < stations.size() && stations[idx + 1].t < t)
        ++idx;
      const auto& a = stations[idx];
      const auto& b = stations[idx + 1];
      double u = smooth01(a.t, b.t, t);
      return TorsoStation{t,
                          a.rx * (1 - u) + b.rx * u,
                          a.rz_front * (1 - u) + b.rz_front * u,
                          a.rz_back * (1 - u) + b.rz_back * u,
                          a.zc * (1 - u) + b.zc * u};
    };

    std::vector<std::vector<Id>> torso_grid(
        M_torso + 1, std::vector<Id>(N_torso, std::numeric_limits<Id>::max()));
    auto torso_region_at = [&](int j) {
      if (j < 3 * rr)
        return SemanticRegion::Pelvis;
      if (j < 7 * rr)
        return SemanticRegion::TorsoMid;
      return SemanticRegion::TorsoUpper;
    };
    auto inside_shoulder_window_v = [&](int i, int j) {
      return (j > j_arm_lo && j < j_arm_hi) &&
             ((i > 15 * rr && i < 21 * rr) || (i > 33 * rr || i < 3 * rr));
    };

    // The torso uses 16 fixed authored longitudinal stations just like the
    // arm loft. Additional rows must sample that same profile rather than
    // re-evaluate a different curve approximation that overshoots the coarse
    // shoulder peak. Angular samples remain independently evaluated.
    auto torso_point_at = [&](int i, double t) {
      auto st = sample_torso(t);
      double y_base = y_crotch + torso_h * t;
      double lord_z = 0.010 * S * (p.spine_lordosis - 1.0) * sin(pi * t);
      if (t == 1.0)
        lord_z = lordosis_neck_z;
      double phi = -0.5 * pi + 2.0 * pi * double(i) / N_torso;
      double ct = cos(phi), sn = sin(phi);
      double x = st.rx * S * sn;
      // Subtle anatomical pectoral / abdominal / gluteal shaping:
      double z_front = st.rz_front * S;
      double z_back = st.rz_back * S;
      double z = (st.zc * S + lord_z) + (z_front - z_back) * 0.5 +
               (z_front + z_back) * 0.5 * ct;
      // Subtle sternal furrow & pectoral relief on upper chest (`t in 0.68..0.85`):
      if (ct > 0.2 && t > 0.62 && t < 0.88) {
        double chest_w = std::exp(-sq((t - 0.76) / 0.09));
        double pec = 0.008 * S * p.chest_depth *
                   std::exp(-sq((std::abs(sn) - 0.42) / 0.28)) * chest_w;
        double sternum = -0.004 * S * std::exp(-sq(sn / 0.14)) * chest_w;
        z += ct * (pec + sternum);
      }
      // Subtle lumbar spine furrow posteriorly (`ct < -0.2`):
      if (ct < -0.2 && t > 0.2 && t < 0.88) {
        double furrow = 0.007 * S * std::exp(-sq(sn / 0.15)) * sin(pi * t);
        z += (-ct) * furrow;
      }
      // Asymmetry: hip lateral shift lower torso, shoulder tilt upper lateral torso:
      double hip_w_asym = 1.0 - smooth01(0.0, 0.45, t);
      x += p.asymmetry.hip_shift_m * hip_w_asym;
      double sh_asym =
          smooth01(0.48, 0.72, t) * (1.0 - smooth01(0.88, 1.0, t)) * sn;
      double y = y_base + 0.5 * p.asymmetry.shoulder_tilt_m * sh_asym;

      return Vec3{x,y,z};
    };
    for (int j=0;j<=M_torso;++j) {
      const int lo=j/rr, hi=std::min(lo+1,16);
      const double u=double(j%rr)/rr;
      for (int i=0;i<N_torso;++i) {
        if(inside_shoulder_window_v(i,j)) continue;
        const auto lower=torso_point_at(i,double(lo)/16);
        const Vec3 pos=u==0.0?lower:lerp(lower,torso_point_at(i,double(hi)/16),u);
        SemanticRegion reg = torso_region_at(j);
        if (j >= j_arm_lo && j <= j_arm_hi) {
          int dist_l = std::abs(i - 18 * rr);
          int dist_r = std::min(i, N_torso - i);
          if (dist_l <= 3 * rr)
            reg = SemanticRegion::ShoulderLeft;
          else if (dist_r <= 3 * rr)
            reg = SemanticRegion::ShoulderRight;
        }
        torso_grid[j][i] = add_v(pos, reg);
      }
    }

    // Emit torso quads, omitting Left `[15*rr .. 21*rr)` and Right `[33*rr .. 3*rr)` shoulder windows!
    auto is_left_shoulder_quad = [&](int i, int j) {
      return j >= j_arm_lo && j < j_arm_hi && i >= 15 * rr && i < 21 * rr;
    };
    auto is_right_shoulder_quad = [&](int i, int j) {
      return j >= j_arm_lo && j < j_arm_hi && (i >= 33 * rr || i < 3 * rr);
    };

    for (int j = 0; j < M_torso; ++j) {
      for (int i = 0; i < N_torso; ++i) {
        if (is_left_shoulder_quad(i, j) || is_right_shoulder_quad(i, j))
          continue;
        int in = (i + 1) % N_torso;
        add_quad(torso_grid[j][i], torso_grid[j][in], torso_grid[j + 1][in],
                 torso_grid[j + 1][i], torso_region_at(j));
      }
    }

    // Record torso semantic loops:
    out.loops["torso.pelvis"] = torso_grid[2 * rr];
    out.loops["torso.waist"] = torso_grid[6 * rr];
    out.loops["torso.chest"] = torso_grid[8 * rr];
    out.loops["torso.clavicle"] = torso_grid[14 * rr];
    out.loops["torso.neck_collar"] = torso_grid[M_torso];

    // 4. Bridge Head Neck Seam (`head_neck_loop`) to Torso Neck Collar (`torso_grid[M_torso]`)
    //    using P3.6 `face_anatomy::bridge_boundary_loops`!
    //    Both cycles start at mid-posterior (`27*rr` on torso, `start_v` on head)
    //    and advance toward Right (`-X`) -> Anterior (`+Z`) -> Left (`+X`).
    {
      Ring torso_collar;
      torso_collar.reserve(N_torso);
      for (int k = 0; k < N_torso; ++k)
        torso_collar.push_back(torso_grid[M_torso][(27 * rr + k) % N_torso]);
      // These authored rings have a common angular parameter, unlike arbitrary
      // boundary loops. Zipping their *current* arclengths changes diagonals on
      // head-width edits. Use exact integer rest-grid ratios for all adjacency.
      Ring a=head_neck_loop, b=torso_collar;
      std::reverse(a.begin()+1,a.end());
      std::reverse(b.begin()+1,b.end());
      const std::size_t n=a.size();
      rebuild_normals(out.skin);
      struct Point {Vec3 pos,normal;};
      auto sample=[&](const Ring& loop,std::size_t k) {
        const auto at=k*loop.size(), i=at/n;
        const double u=double(at%n)/n;
        const auto& l=out.skin.vertices[loop[i]];
        const auto& r=out.skin.vertices[loop[(i+1)%loop.size()]];
        return Point{lerp(l.position,r.position,u),unit(lerp(l.normal,r.normal,u))};
      };
      constexpr auto reg=SemanticRegion::NeckBridge;
      auto connect=[&](const Ring& l,const Ring& r) {
        const auto m=l.size(), q=r.size();
        std::size_t i=0,j=0;
        while (i<m || j<q) {
          const auto next_l=(i+1)*q, next_r=(j+1)*m;
          if (next_l==next_r) {
            add_quad(l[i%m],l[(i+1)%m],r[(j+1)%q],r[j%q],reg); ++i; ++j;
          } else if(next_l<next_r) {
            add_tri(l[i%m],l[(i+1)%m],r[j%q],reg); ++i;
          } else {
            add_tri(l[i%m],r[(j+1)%q],r[j%q],reg); ++j;
          }
        }
      };
      Ring prev=a;
      for(unsigned row=1;row<=4;++row) {
        Ring next; next.reserve(n); double t=double(row)/5.0;
        for (std::size_t k=0;k<n;++k) {
          auto v=sample(a,k), w=sample(b,k); Vec3 d=w.pos-v.pos;
          Vec3 u0=d-v.normal*dot(d,v.normal), u1=d-w.normal*dot(d,w.normal);
          Vec3 pos=v.pos*((1+2*t)*sq(1-t))+u0*(t*sq(1-t))+
                   w.pos*(sq(t)*(3-2*t))+u1*(sq(t)*(t-1));
          next.push_back(add_v(pos,reg));
        }
        connect(prev,next);
        out.loops["neck.bridge."+std::to_string(row-1)] = next;
        prev=std::move(next);
      }
      connect(prev,b);
    }

    // 5. Build Perineal Saddle (`2*rr` wide x `4*rr` deep) at `j = 0`, opening Left & Right Hip ports (`20*rr` each)!
    //    Recall `f[k] = torso_grid[0][k]` for `k = 0 .. 18*rr` (`-X` -> `+Z` -> `+X`),
    //    `b[k] = torso_grid[0][(N_torso - k) % N_torso]` for `k = 0 .. 18*rr` (`-X` -> `-Z` -> `+X`).
    auto f_idx = [&](int k) { return torso_grid[0][k]; };
    auto b_idx = [&](int k) { return torso_grid[0][(N_torso - k) % N_torso]; };
    const int saddle_cols = 2 * rr;
    const int saddle_rows = 4 * rr;
    std::vector<std::vector<Id>> saddle(saddle_rows + 1, std::vector<Id>(saddle_cols + 1));
    for (int c = 0; c <= saddle_cols; ++c) {
      saddle[0][c] = f_idx(8 * rr + c);
      saddle[saddle_rows][c] = b_idx(8 * rr + c);
      Vec3 pf = out.skin.vertices[saddle[0][c]].position;
      Vec3 pb = out.skin.vertices[saddle[saddle_rows][c]].position;
      for (int r = 1; r < saddle_rows; ++r) {
        double t = double(r) / saddle_rows;
        Vec3 pos = lerp(pf, pb, t);
        pos.y -= 0.012 * S * sin(pi * t);
        saddle[r][c] = add_v(pos, SemanticRegion::Pelvis);
      }
    }
    for (int r = 0; r < saddle_rows; ++r) {
      for (int c = 0; c < saddle_cols; ++c) {
        add_quad(saddle[r][c], saddle[r + 1][c], saddle[r + 1][c + 1], saddle[r][c + 1],
                 SemanticRegion::Pelvis);
      }
    }

    // Extract Left and Right Hip loops (`20*rr` vertices each) along existing boundary half-edges:
    Ring hip_left, hip_right;
    hip_left.reserve(20 * rr);
    hip_right.reserve(20 * rr);
    for (int k = 10 * rr; k < 18 * rr; ++k)
      hip_left.push_back(f_idx(k));
    for (int k = 18 * rr; k > 10 * rr; --k)
      hip_left.push_back(b_idx(k));
    for (int r = saddle_rows; r > 0; --r)
      hip_left.push_back(saddle[r][saddle_cols]);

    for (int k = 0; k < 8 * rr; ++k)
      hip_right.push_back(f_idx(k));
    for (int r = 0; r < saddle_rows; ++r)
      hip_right.push_back(saddle[r][0]);
    for (int k = 8 * rr; k > 0; --k)
      hip_right.push_back(b_idx(k));

    out.loops["hip.left"] = hip_left;
    out.loops["hip.right"] = hip_right;

    // 6. Loft Left & Right Legs down to Ankle (`y_ankle = 0.084 * S`) + build Feet & Toes!
    auto build_leg_and_foot = [&](const Ring& hip_loop, int side) {
      const std::string side_tag = side > 0 ? "left" : "right";
      const std::string opp_tag = side > 0 ? "right" : "left";
      const SemanticRegion thigh_reg =
          side > 0 ? SemanticRegion::ThighLeft : SemanticRegion::ThighRight;
      const SemanticRegion knee_reg =
          side > 0 ? SemanticRegion::KneeLeft : SemanticRegion::KneeRight;
      const SemanticRegion shin_reg =
          side > 0 ? SemanticRegion::ShinLeft : SemanticRegion::ShinRight;
      const SemanticRegion ankle_reg =
          side > 0 ? SemanticRegion::AnkleLeft : SemanticRegion::AnkleRight;

      const int k20 = 20 * rr;
      const double y_ankle = 0.084 * p.foot_scale * S;
      const double y_hip = y_crotch - 0.01 * S;
      const double leg_span = y_hip - y_ankle;
      Vec3 hc{};
      for (Id id : hip_loop)
        hc = hc + out.skin.vertices[id].position;
      hc = hc * (1.0 / double(k20));

      // Compute angle around leg axis for each hip vertex (`0` = anterior `+Z`, `pi/2` = outer `side*X`):
      std::vector<double> leg_ang(k20);
      for (int k = 0; k < k20; ++k) {
        Vec3 rel = out.skin.vertices[hip_loop[k]].position - hc;
        leg_ang[k] = std::atan2(side * rel.x, rel.z);
      }

      const int n_leg_rings = 14 * rr;
      Ring prev = hip_loop;
      Vec3 last_center = hc;
      for (int s = 1; s <= n_leg_rings; ++s) {
        double t = double(s) / n_leg_rings;
        double y = y_hip - leg_span * t;
        // Medial-to-lateral centerline shifts smoothly outward from thigh root (`~0.088*S`)
        // to knee/ankle (`~0.098*S`) so legs never collide medially.
        double cx = side * (0.086 + 0.012 * smooth01(0.0, 0.5, t)) * p.hip_width * S +
                    p.asymmetry.hip_shift_m * (1.0 - smooth01(0.0, 0.35, t));
        double cz = 0.006 * sin(pi * t) * S - 0.010 * t * S;
        Vec3 center{cx, y, cz};
        last_center = center;

        // Radius profile: thigh -> knee -> calf -> ankle!
        double musc = p.leg_muscularity;
        double r_base =
            (0.082 * (1.0 - smooth01(0.0, 0.50, t)) + 0.050 * smooth01(0.0, 0.50, t)) *
                (0.86 + 0.14 * musc) * (1.0 - smooth01(0.45, 0.55, t)) +
            (0.050 + 0.008 * musc * std::exp(-sq((t - 0.68) / 0.10)) -
             0.024 * smooth01(0.75, 1.0, t)) *
                smooth01(0.45, 0.55, t);
        double blend = smooth01(0.0, 0.25, t);

        SemanticRegion reg = thigh_reg;
        if (t > 0.42 && t <= 0.54)
          reg = knee_reg;
        else if (t > 0.54 && t <= 0.90)
          reg = shin_reg;
        else if (t > 0.90)
          reg = ankle_reg;

        Ring next(k20);
        for (int k = 0; k < k20; ++k) {
          double a = leg_ang[k];
          double rx = r_base * (0.94 + 0.08 * musc * std::abs(sin(a))) * S;
          double rz = r_base * (1.02 + 0.08 * musc * std::max(0.0, -cos(a)) *
                                           std::exp(-sq((t - 0.68) / 0.12))) *
                      S;
          // At the final ankle ring (`s == n_leg_rings`), snap to exact clean oval
          // matching the foot ankle socket orientation!
          Vec3 oval_p = center + Vec3{side * sin(a) * rx, 0.0, cos(a) * rz};
          Vec3 hip_follow = out.skin.vertices[hip_loop[k]].position;
          hip_follow.y = y;
          next[k] = add_v(lerp(hip_follow, oval_p, blend), reg);
        }
        loft_ring(prev, next, reg);
        if (s == (7 * n_leg_rings) / 14) {
          out.loops["knee." + side_tag] = next;
          register_landmark("knee." + side_tag + ".patella",
                            next[4 * rr], true,
                            "knee." + opp_tag + ".patella");
        }
        prev = std::move(next);
      }
      out.loops["ankle." + side_tag] = prev;
      register_landmark("ankle." + side_tag + ".malleolus_lat",
                        prev[side > 0 ? 8 * rr : 0], true,
                        "ankle." + opp_tag + ".malleolus_lat");
      build_foot_and_toes(prev, last_center, side);
    };

    build_leg_and_foot(hip_left, +1);
    build_leg_and_foot(hip_right, -1);

    // 7. Extract Left & Right Shoulder Ports (`20*rr` vertices each) and loft Arms + Hands!
    Ring port_left, port_right;
    port_left.reserve(20 * rr);
    port_right.reserve(20 * rr);
    // Left Shoulder omitted window: `i in [15*rr .. 21*rr)`, `j in [j_arm_lo .. j_arm_hi)`.
    // Existing boundary half-edges walk clockwise around the hole:
    //   bottom (`j = j_arm_lo`): `i = 21*rr -> 15*rr`
    //   front  (`i = 15*rr`):    `j = j_arm_lo -> j_arm_hi`
    //   top    (`j = j_arm_hi`): `i = 15*rr -> 21*rr`
    //   back   (`i = 21*rr`):    `j = j_arm_hi -> j_arm_lo`
    for (int i = 21 * rr; i > 15 * rr; --i)
      port_left.push_back(torso_grid[j_arm_lo][i]);
    for (int j = j_arm_lo; j < j_arm_hi; ++j)
      port_left.push_back(torso_grid[j][15 * rr]);
    for (int i = 15 * rr; i < 21 * rr; ++i)
      port_left.push_back(torso_grid[j_arm_hi][i]);
    for (int j = j_arm_hi; j > j_arm_lo; --j)
      port_left.push_back(torso_grid[j][21 * rr]);

    // Right Shoulder omitted window: `i in [33*rr .. 3*rr)` mod `N_torso`, `j in [j_arm_lo .. j_arm_hi)`.
    for (int k = 0; k < 6 * rr; ++k)
      port_right.push_back(torso_grid[j_arm_lo][(3 * rr - k + N_torso) % N_torso]);
    for (int j = j_arm_lo; j < j_arm_hi; ++j)
      port_right.push_back(torso_grid[j][33 * rr]);
    for (int k = 0; k < 6 * rr; ++k)
      port_right.push_back(torso_grid[j_arm_hi][(33 * rr + k) % N_torso]);
    for (int j = j_arm_hi; j > j_arm_lo; --j)
      port_right.push_back(torso_grid[j][3 * rr]);

    out.loops["shoulder.left"] = port_left;
    out.loops["shoulder.right"] = port_right;

    auto build_arm_and_hand = [&](const Ring& port, int side) {
      const std::string side_tag = side > 0 ? "left" : "right";
      const std::string opp_tag = side > 0 ? "right" : "left";
      const SemanticRegion sh_reg =
          side > 0 ? SemanticRegion::ShoulderLeft : SemanticRegion::ShoulderRight;
      const SemanticRegion ua_reg =
          side > 0 ? SemanticRegion::ArmUpperLeft : SemanticRegion::ArmUpperRight;
      const SemanticRegion el_reg =
          side > 0 ? SemanticRegion::ElbowLeft : SemanticRegion::ElbowRight;
      const SemanticRegion fa_reg =
          side > 0 ? SemanticRegion::ForearmLeft : SemanticRegion::ForearmRight;
      const SemanticRegion wr_reg =
          side > 0 ? SemanticRegion::WristLeft : SemanticRegion::WristRight;

      const int k20 = 20 * rr;
      Vec3 sc{};
      // The shoulder port is a fixed authored rectangular perimeter. Its
      // 20 base stations define the frame, independently of tessellation.
      for (int k = 0; k < k20; k += rr)
        sc = sc + out.skin.vertices[port[k]].position;
      sc = sc * (1.0 / 20.0);

      const double target_drop_rad =
          (p.pose == NeutralPose::APose) ? (54.0 * pi / 180.0) : 0.0;
      const double arm_total = 0.565 * p.arm_length * S;

      // Local orientation at each shoulder port ring `k` relative to port plane:
      Vec3 u0{double(side), 0.0, 0.0};
      Vec3 v0{0.0, 1.0, 0.0};
      Vec3 w0{0.0, 0.0, 1.0};
      std::vector<double> port_ang(k20);
      for (int k = 0; k < k20; ++k) {
        Vec3 rel = out.skin.vertices[port[k]].position - sc;
        port_ang[k] = std::atan2(dot(rel, w0), dot(rel, v0));
      }

      // The nonlinear shoulder-to-wrist loft is authored at 14 fixed
      // longitudinal stations. Previously the integration and the recursive
      // blend were performed at n_arm=14*rr, changing the arm and hand shape
      // when sampling at a different tessellation density. Evaluate exactly
      // the same loft at both resolutions, preserving the authored base
      // shape and adding angular and intermediate longitudinal samples.
      constexpr int authored_arm = 14;
      const int n_arm = authored_arm * rr;
      std::array<std::vector<Vec3>,authored_arm+1> station;
      for (auto& row : station) row.resize(k20);
      for (int k=0;k<k20;++k)
        station[0][k]=out.skin.vertices[port[k]].position;
      Vec3 cur_center = sc;
      Vec3 last_u = u0, last_v = v0, last_w = w0;
      for (int s = 1; s <= authored_arm; ++s) {
        double t = double(s) / authored_arm;
        double ang = target_drop_rad * smooth01(0.0, 0.22, t);
        Vec3 u_dir = unit(Vec3{side * cos(ang), -sin(ang), 0.0});
        Vec3 v_up = unit(Vec3{side * sin(ang), cos(ang), 0.0});
        Vec3 w_ant = w0;

        double ds = arm_total / authored_arm;
        cur_center = cur_center + u_dir * ds;
        // Slight physiological elbow forward carry (`+Z`) distally:
        if (t > 0.45) {
          cur_center = cur_center + w_ant * (0.012 * S * smooth01(0.45, 1.0, t) / authored_arm);
        }

        double musc = p.arm_muscularity;
        double r_dorsal = 0.050 * (1.0 - smooth01(0.0, 0.25, t)) +
                          0.044 * musc * smooth01(0.0, 0.25, t);
        r_dorsal = r_dorsal * (1.0 - smooth01(0.48, 0.95, t)) +
                   (0.022 * musc * std::exp(-sq((t - 0.62) / 0.14)) +
                    0.017 * p.hand_scale) *
                       smooth01(0.48, 0.95, t);
        if (t > 0.90)
          r_dorsal = std::lerp(r_dorsal, 0.016 * p.hand_scale, smooth01(0.90, 1.0, t));
        double r_ap = r_dorsal * (1.0 + 0.35 * smooth01(0.70, 1.0, t));

        const double blend = smooth01(0.0, 0.25, t);
        for (int k = 0; k < k20; ++k) {
          double a = port_ang[k];
          Vec3 oval_p = cur_center + (v_up * cos(a) * r_dorsal + w_ant * sin(a) * r_ap) * S;
          Vec3 base_p = station[s-1][k] + u_dir * ds;
          station[s][k] = lerp(base_p, oval_p, blend);
        }
        last_u = u_dir;
        last_v = v_up;
        last_w = w_ant;
      }

      Ring prev = port;
      for (int s = 1; s <= n_arm; ++s) {
        double t = double(s) / n_arm;
        SemanticRegion reg = sh_reg;
        if (t > 0.18 && t <= 0.46)
          reg = ua_reg;
        else if (t > 0.46 && t <= 0.56)
          reg = el_reg;
        else if (t > 0.56 && t <= 0.92)
          reg = fa_reg;
        else if (t > 0.92)
          reg = wr_reg;
        const int lo=s/rr, hi=std::min(lo+1,authored_arm);
        const double u=double(s%rr)/rr;
        Ring next(k20);
        for (int k = 0; k < k20; ++k)
          next[k] = add_v(u==0.0?station[lo][k]:lerp(station[lo][k],station[hi][k],u),reg);
        loft_ring(prev, next, reg);
        if (s == (7 * n_arm) / 14) {
          out.loops["elbow." + side_tag] = next;
          register_landmark("elbow." + side_tag + ".olecranon",
                            next[side > 0 ? 18 * rr : 8 * rr], true,
                            "elbow." + opp_tag + ".olecranon");
        }
        prev = std::move(next);
      }
      out.loops["wrist." + side_tag] = prev;
      register_landmark("wrist." + side_tag + ".center", prev[13 * rr], true,
                        "wrist." + opp_tag + ".center");
      build_hand_and_fingers(prev, cur_center, last_u, last_v, last_w, side);
    };

    build_arm_and_hand(port_left, +1);
    build_arm_and_hand(port_right, -1);

    // 8. Rebuild smooth normals & populate key named anatomical landmarks!
    rebuild_normals(out.skin,&out.vertex_regions);

    auto rest_landmark=[&](Vec3 target, SemanticRegion region) {
      Id best=0; double score=std::numeric_limits<double>::infinity();
      for(Id v=0;v<head_vreg.size();++v) if(head_vreg[v]==region) {
        Vec3 d=rest_pos(v)-target; const double d2=dot(d,d);
        if(d2<score){ score=d2; best=v; }
      }
      need(std::isfinite(score),"character_anatomy: missing rest landmark region");
      return best;
    };
    register_landmark("head.crown", rest_landmark({0,.121,0},SemanticRegion::Cranium));
    register_landmark("head.occiput",rest_landmark({0,.020,-.100},SemanticRegion::Cranium));
    register_landmark("face.nose_tip",rest_landmark({0,-.005,.115},SemanticRegion::Nose));
    register_landmark("face.chin_menton",rest_landmark({0,-.065,.080},SemanticRegion::JawChin));
    register_landmark("eye.left.upper_mid", out.loops.at("eye.left.upper")[out.loops.at("eye.left.upper").size() / 2],
                      true, "eye.right.upper_mid");
    register_landmark("eye.right.upper_mid", out.loops.at("eye.right.upper")[out.loops.at("eye.right.upper").size() / 2],
                      true, "eye.left.upper_mid");
    register_landmark("eye.left.lower_mid", out.loops.at("eye.left.lower")[out.loops.at("eye.left.lower").size() / 2],
                      true, "eye.right.lower_mid");
    register_landmark("eye.right.lower_mid", out.loops.at("eye.right.lower")[out.loops.at("eye.right.lower").size() / 2],
                      true, "eye.left.lower_mid");
    register_landmark("mouth.upper_cupid", out.loops.at("mouth.upper")[out.loops.at("mouth.upper").size() / 2]);
    register_landmark("mouth.lower_mid", out.loops.at("mouth.lower")[out.loops.at("mouth.lower").size() / 2]);
    register_landmark("ear.left.helix_top",
                      rest_landmark({.090,.030,-.005},SemanticRegion::EarLeft),
                      true, "ear.right.helix_top");
    register_landmark("ear.right.helix_top",
                      rest_landmark({-.090,.030,-.005},SemanticRegion::EarRight),
                      true, "ear.left.helix_top");
    register_landmark("neck.suprasternal_notch", torso_grid[M_torso][9 * rr]);
    register_landmark("neck.c7", torso_grid[M_torso][27 * rr]);
    register_landmark("torso.sternum_mid", torso_grid[10 * rr][9 * rr]);
    register_landmark("torso.navel", torso_grid[6 * rr][9 * rr]);
    register_landmark("torso.pelvis_pubic", torso_grid[0][9 * rr]);
    register_landmark("torso.sacrum", torso_grid[1 * rr][27 * rr]);
    register_landmark("shoulder.left.acromion", torso_grid[j_arm_hi][18 * rr], true,
                      "shoulder.right.acromion");
    register_landmark("shoulder.right.acromion", torso_grid[j_arm_hi][0], true,
                      "shoulder.left.acromion");
    register_landmark("hip.left.greater_trochanter", torso_grid[2 * rr][18 * rr], true,
                      "hip.right.greater_trochanter");
    register_landmark("hip.right.greater_trochanter", torso_grid[2 * rr][0], true,
                      "hip.left.greater_trochanter");
  }
};

double falloff_weight(FalloffKind kind, double d, double r) {
  double t = 1.0 - d / r;
  if (t <= 0.0)
    return 0.0;
  switch (kind) {
  case FalloffKind::Smooth:
    return t * t * (3.0 - 2.0 * t);
  case FalloffKind::Linear:
    return t;
  case FalloffKind::SharpRidge:
    return t * t;
  }
  return t * t * (3.0 - 2.0 * t);
}

void apply_layer_deltas_same_res(CharacterMesh& mesh, const std::vector<SparseDelta>& deltas,
                                 double weight, std::vector<Vec3>& accum) {
  for (const auto& sd : deltas) {
    need(sd.vertex < accum.size(), "character_anatomy: sparse delta vertex out of range");
    need(fin(sd.delta_m), "character_anatomy: nonfinite sparse delta");
    accum[sd.vertex] = accum[sd.vertex] + sd.delta_m * weight;
  }
  (void)mesh;
}

void transfer_layer_cross_res(const CharacterMesh& src_base,
                              const std::vector<SparseDelta>& deltas,
                              double weight,
                              const CharacterMesh& dst_base,
                              std::vector<Vec3>& accum) {
  if (deltas.empty() || weight == 0.0)
    return;
  std::set<Id> prot(dst_base.protected_margin_vertices.begin(),
                    dst_base.protected_margin_vertices.end());
  // Group source deltas by semantic region for clean correspondence.
  struct SrcPt {
    Vec3 p;
    Vec3 d;
  };
  std::array<std::vector<SrcPt>, semantic_region_count> by_reg;
  for (const auto& sd : deltas) {
    need(sd.vertex < src_base.skin.vertices.size(), "cross-res source delta out of range");
    need(fin(sd.delta_m), "nonfinite cross-res delta");
    auto r = static_cast<std::size_t>(src_base.vertex_regions[sd.vertex]);
    by_reg[r].push_back({src_base.skin.vertices[sd.vertex].position, sd.delta_m * weight});
  }
  constexpr double sigma = 0.028;
  constexpr double inv2s2 = 1.0 / (2.0 * sigma * sigma);
  for (Id i = 0; i < dst_base.skin.vertices.size(); ++i) {
    if (prot.contains(i))
      continue;
    auto r = static_cast<std::size_t>(dst_base.vertex_regions[i]);
    const auto& pts = by_reg[r];
    if (pts.empty())
      continue;
    Vec3 q = dst_base.skin.vertices[i].position;
    Vec3 num{};
    double wsum = 0.0;
    for (const auto& sp : pts) {
      Vec3 diff = q - sp.p;
      double d2 = dot(diff, diff);
      if (d2 > 9.0 * sigma * sigma)
        continue;
      double w = std::exp(-d2 * inv2s2);
      num = num + sp.d * w;
      wsum += w;
    }
    if (wsum > 1e-12)
      accum[i] = accum[i] + num * (1.0 / wsum);
  }
}

} // namespace

std::string_view region_name(SemanticRegion r) noexcept {
  auto idx = static_cast<std::size_t>(r);
  if (idx < kRegionTable.size())
    return kRegionTable[idx].name;
  return "unknown";
}

std::optional<SemanticRegion> parse_region_name(std::string_view name) noexcept {
  for (const auto& e : kRegionTable) {
    if (e.name == name)
      return e.region;
  }
  return std::nullopt;
}

bool is_head_region(SemanticRegion r) noexcept {
  auto idx = static_cast<std::size_t>(r);
  return idx < kRegionTable.size() ? kRegionTable[idx].head : false;
}

std::optional<SemanticRegion> mirrored_region(SemanticRegion r) noexcept {
  auto idx = static_cast<std::size_t>(r);
  if (idx >= kRegionTable.size())
    return std::nullopt;
  return kRegionTable[idx].mirror;
}

bool CharacterValidation::valid() const noexcept {
  if (!closed_oriented || !finite || components != 1 || boundary_edges != 0 ||
      nonmanifold_edges != 0 || nonmanifold_vertices != 0 || degenerate_faces != 0 ||
      duplicate_faces != 0 || winding_conflicts != 0 || unused_vertices != 0 ||
      bad_normals != 0 || signed_volume_m3 <= 0.0) {
    return false;
  }
  if (min_globe_clearance_m[0] <= 0.0 || min_globe_clearance_m[1] <= 0.0)
    return false;
  if (self_intersections && *self_intersections > 0)
    return false;
  return true;
}

CharacterMesh build_character(const Proportions& params) {
  validate_proportions(params);
  CharacterBuilder b(params);
  b.run();
  return std::move(b.out);
}

face_anatomy::Head extract_head_view(const CharacterMesh& c) {
  face_anatomy::Head h;
  h.skin = c.skin;
  h.eyes = c.eyes;
  h.loops = c.loops;
  h.eye_centers = c.eye_centers;
  h.eye_radius = c.eye_radius;
  return h;
}

Scene to_scene(const CharacterMesh& c) {
  Scene s;
  Material skin;
  skin.name = "neutral_character_clay";
  skin.base_color = {0.58, 0.44, 0.36};
  skin.roughness = 0.64;
  Material eye;
  eye.name = "neutral_eyeballs";
  eye.base_color = {0.82, 0.83, 0.80};
  eye.roughness = 0.25;
  s.materials = {skin, eye};

  Mesh body = c.skin;
  body.material = 0;
  Mesh e0 = c.eyes[0];
  e0.material = 1;
  Mesh e1 = c.eyes[1];
  e1.material = 1;
  s.meshes = {std::move(body), std::move(e0), std::move(e1)};

  Node n;
  n.name = "Character38B";
  n.meshes = {0, 1, 2};
  s.nodes.push_back(std::move(n));

  double mid_y = 0.52 * c.proportions.stature_m;
  s.camera = {{0.45, mid_y + 0.12, 2.35}, {0.0, mid_y, 0.0}, {0.0, 1.0, 0.0}, 38.0};
  s.light = {{0.35, -0.45, -0.82}, {1.0, 0.97, 0.93}, 1.75, 1.5};
  return s;
}

CharacterValidation validate_character(const CharacterMesh& c,
                                       bool check_self_intersections,
                                       std::size_t intersection_budget) {
  CharacterValidation v{};
  v.finite = true;
  v.min_foot_y_m = std::numeric_limits<double>::infinity();
  for (const auto& vert : c.skin.vertices) {
    if (!fin(vert.position) || !fin(vert.normal))
      v.finite = false;
    double nl = len(vert.normal);
    if (!std::isfinite(nl) || std::abs(nl - 1.0) > 1e-4)
      ++v.bad_normals;
    v.min_foot_y_m = std::min(v.min_foot_y_m, vert.position.y);
  }
  if (!v.finite)
    return v;

  auto topo = geometry::analyze(c.skin);
  v.closed_oriented = topo.closed_oriented();
  v.components = topo.components;
  v.boundary_edges = topo.boundary_edges;
  v.nonmanifold_edges = topo.nonmanifold_edges;
  v.nonmanifold_vertices = topo.nonmanifold_vertices;
  v.degenerate_faces = topo.degenerate_faces;
  v.duplicate_faces = topo.duplicate_faces;
  v.winding_conflicts = topo.winding_conflicts;
  v.unused_vertices = topo.unused_vertices;
  v.signed_volume_m3 = topo.signed_volume;

  for (int i = 0; i < 2; ++i)
    v.min_globe_clearance_m[i] = min_globe_clearance(c.skin, c.eye_centers[i], c.eye_radius);

  if (check_self_intersections) {
    auto ix = geometry::check_intersections(c.skin, 1e-9, intersection_budget);
    v.self_intersections = ix.intersections;
  }
  return v;
}

CharacterDocument CharacterDocument::create(const Proportions& params, std::string tag) {
  validate_proportions(params);
  need(!tag.empty(), "character_anatomy: empty revision tag");
  CharacterDocument doc;
  doc.revisions_.push_back(CharacterRevision{1, 0, std::move(tag), params, {}, {}});
  return doc;
}

std::uint64_t CharacterDocument::head_revision() const noexcept {
  return revisions_.empty() ? 0 : revisions_.back().revision_id;
}

std::uint64_t CharacterDocument::revision_count() const noexcept {
  return revisions_.size();
}

const CharacterRevision& CharacterDocument::revision(std::uint64_t revision_id) const {
  need(revision_id >= 1 && revision_id <= revisions_.size(),
       "character_anatomy: revision ID not found");
  return revisions_[revision_id - 1];
}

std::vector<std::uint64_t> CharacterDocument::revision_lineage(std::uint64_t revision_id) const {
  std::vector<std::uint64_t> chain;
  std::uint64_t cur = revision_id;
  while (cur != 0) {
    const auto& r = revision(cur);
    chain.push_back(r.revision_id);
    cur = r.parent_revision_id;
  }
  std::reverse(chain.begin(), chain.end());
  return chain;
}

std::uint64_t CharacterDocument::add_proportions_revision(std::uint64_t parent_id,
                                                          const Proportions& next,
                                                          std::string tag) {
  const auto& parent = revision(parent_id);
  validate_proportions(next);
  need(!tag.empty(), "character_anatomy: empty revision tag");
  CharacterRevision r = parent;
  r.revision_id = revisions_.size() + 1;
  r.parent_revision_id = parent_id;
  r.tag = std::move(tag);
  r.proportions = next;
  revisions_.push_back(std::move(r));
  return revisions_.back().revision_id;
}

std::uint64_t CharacterDocument::apply_brush_stroke(std::uint64_t parent_id,
                                                      std::string layer_id,
                                                      std::string layer_name,
                                                      const SculptBrushStroke& stroke,
                                                      std::string tag) {
  need(!layer_id.empty() && !layer_name.empty() && !tag.empty(),
       "character_anatomy: empty sculpt layer metadata");
  need(fin(stroke.center_m) && fin(stroke.radius_m) && stroke.radius_m > 0.0 &&
           fin(stroke.strength_m),
       "character_anatomy: invalid sculpt brush stroke");
  const auto& parent = revision(parent_id);
  const CharacterMesh base = evaluate(parent_id);

  // Build protection mask [0=editable, 1=protected].
  std::vector<double> mask(base.skin.vertices.size(), 0.0);
  if (stroke.preserve_eyelid_and_lip_margins) {
    for (Id id : base.protected_margin_vertices)
      mask[id] = 1.0;
  }
  if (stroke.region_lock) {
    auto mirror_r = stroke.mirror_x ? mirrored_region(*stroke.region_lock) : std::nullopt;
    for (std::size_t i = 0; i < base.skin.vertices.size(); ++i) {
      SemanticRegion r = base.vertex_regions[i];
      if (r != *stroke.region_lock && (!mirror_r || r != *mirror_r))
        mask[i] = 1.0;
    }
  }

  // Hard region/margin boundaries can turn a wide stroke into a very
  // steep gradient on small adjacent triangles. Treat strength as the
  // requested maximum: shorten the displacement field only until orientation
  // and globe clearance are satisfied, rather than dropping the whole edit.
  Mesh sculpted=base.skin;
  std::vector<Vec3> delta(base.skin.vertices.size());
  for(std::size_t i=0;i<delta.size();++i) {
    if(mask[i]>=1.)continue;
    Vec3 q=base.skin.vertices[i].position;
    double d=len(q-stroke.center_m);
    if(stroke.mirror_x)d=std::min(d,len(q-Vec3{-stroke.center_m.x,stroke.center_m.y,stroke.center_m.z}));
    if(d<stroke.radius_m) delta[i]=base.skin.vertices[i].normal*
        (stroke.strength_m*falloff_weight(stroke.falloff,d,stroke.radius_m)*(1.-mask[i]));
  }
  bool accepted=false;
  for(unsigned attempt=0;attempt<16 && !accepted;++attempt) {
    double step=std::ldexp(1.,-int(attempt));
    for(std::size_t i=0;i<delta.size();++i)
      sculpted.vertices[i].position=base.skin.vertices[i].position+delta[i]*step;
    accepted=true;
    for(std::size_t k=0;k<base.skin.indices.size();k+=3) {
      auto a=base.skin.indices[k], b=base.skin.indices[k+1], c=base.skin.indices[k+2];
      auto fn=[&](const Mesh& m){return cross(m.vertices[b].position-m.vertices[a].position,
                                            m.vertices[c].position-m.vertices[a].position);};
      Vec3 n0=fn(base.skin);
      if(dot(n0,fn(sculpted))<=1e-4*dot(n0,n0)) {accepted=false;break;}
    }
    if(accepted && stroke.protect_eye_clearance)
      for(int e=0;e<2;++e)
        if(min_globe_clearance(sculpted,base.eye_centers[e],base.eye_radius)<=.00015) {accepted=false;break;}
  }
  need(accepted,"character_anatomy: requested stroke cannot preserve orientation and eye clearance");
  std::vector<SparseDelta> new_deltas;
  for (Id i = 0; i < base.skin.vertices.size(); ++i) {
    Vec3 d = sculpted.vertices[i].position - base.skin.vertices[i].position;
    if (dot(d, d) > 1e-24)
      new_deltas.push_back({i, d});
  }

  CharacterRevision rev = parent;
  rev.revision_id = revisions_.size() + 1;
  rev.parent_revision_id = parent_id;
  rev.tag = std::move(tag);

  auto it = std::find_if(rev.sculpt_layers.begin(), rev.sculpt_layers.end(),
                         [&](const SculptLayer& l) { return l.id == layer_id; });
  if (it != rev.sculpt_layers.end()) {
    need(it->authored_resolution == base.proportions.resolution,
         "character_anatomy: cannot append stroke to layer authored at a different resolution");
    std::map<Id, Vec3> merged;
    for (const auto& sd : it->deltas)
      merged[sd.vertex] = merged[sd.vertex] + sd.delta_m;
    for (const auto& sd : new_deltas)
      merged[sd.vertex] = merged[sd.vertex] + sd.delta_m;
    it->deltas.clear();
    for (const auto& [vid, dm] : merged)
      it->deltas.push_back({vid, dm});
    it->name = std::move(layer_name);
  } else {
    rev.sculpt_layers.push_back(SculptLayer{
        std::move(layer_id), std::move(layer_name), base.proportions.resolution, 1.0, true,
        std::move(new_deltas)});
  }
  revisions_.push_back(std::move(rev));
  return revisions_.back().revision_id;
}

std::uint64_t CharacterDocument::set_layer_state(std::uint64_t parent_id,
                                                 std::string_view layer_id,
                                                 double weight,
                                                 bool enabled,
                                                 std::string tag) {
  need(fin(weight) && weight >= 0.0 && weight <= 2.0 && !tag.empty(),
       "character_anatomy: invalid layer weight or tag");
  const auto& parent = revision(parent_id);
  CharacterRevision rev = parent;
  auto it = std::find_if(rev.sculpt_layers.begin(), rev.sculpt_layers.end(),
                         [&](const SculptLayer& l) { return l.id == layer_id; });
  need(it != rev.sculpt_layers.end(), "character_anatomy: sculpt layer ID not found");
  it->weight = weight;
  it->enabled = enabled;
  rev.revision_id = revisions_.size() + 1;
  rev.parent_revision_id = parent_id;
  rev.tag = std::move(tag);
  revisions_.push_back(std::move(rev));
  return revisions_.back().revision_id;
}

std::uint64_t CharacterDocument::apply_fit_offsets(std::uint64_t parent_id,
                                                   const std::vector<Vec3>& dense_offsets_m,
                                                   std::string tag) {
  need(!tag.empty(), "character_anatomy: empty fit revision tag");
  const auto& parent = revision(parent_id);
  CharacterMesh base = build_character(parent.proportions);
  need(dense_offsets_m.size() == base.skin.vertices.size(),
       "character_anatomy: fit offset count does not match mesh vertex count");
  std::vector<SparseDelta> sparse;
  for (Id i = 0; i < dense_offsets_m.size(); ++i) {
    need(fin(dense_offsets_m[i]), "character_anatomy: nonfinite fit offset");
    if (dot(dense_offsets_m[i], dense_offsets_m[i]) > 1e-24)
      sparse.push_back({i, dense_offsets_m[i]});
  }
  CharacterRevision rev = parent;
  rev.revision_id = revisions_.size() + 1;
  rev.parent_revision_id = parent_id;
  rev.tag = std::move(tag);
  rev.fit_offsets = std::move(sparse);
  rev.fit_offsets_resolution = rev.fit_offsets.empty() ? 0u : parent.proportions.resolution;
  revisions_.push_back(std::move(rev));
  return revisions_.back().revision_id;
}

CharacterMesh CharacterDocument::evaluate(std::uint64_t revision_id) const {
  const auto& rev = revision(revision_id);
  CharacterMesh mesh = build_character(rev.proportions);
  if (rev.sculpt_layers.empty() && rev.fit_offsets.empty())
    return mesh;

  std::vector<Vec3> accum(mesh.skin.vertices.size());
  std::optional<CharacterMesh> alt_res;
  auto get_alt = [&](unsigned res) -> const CharacterMesh& {
    if (!alt_res || alt_res->proportions.resolution != res) {
      Proportions p = rev.proportions;
      p.resolution = res;
      alt_res = build_character(p);
    }
    return *alt_res;
  };

  for (const auto& layer : rev.sculpt_layers) {
    if (!layer.enabled || layer.weight == 0.0 || layer.deltas.empty())
      continue;
    if (layer.authored_resolution == rev.proportions.resolution) {
      apply_layer_deltas_same_res(mesh, layer.deltas, layer.weight, accum);
    } else {
      transfer_layer_cross_res(get_alt(layer.authored_resolution), layer.deltas,
                               layer.weight, mesh, accum);
    }
  }
  if (!rev.fit_offsets.empty()) {
    if (rev.fit_offsets_resolution == rev.proportions.resolution)
      apply_layer_deltas_same_res(mesh, rev.fit_offsets, 1.0, accum);
    else
      transfer_layer_cross_res(get_alt(rev.fit_offsets_resolution),rev.fit_offsets,1.0,mesh,accum);
  }
  for (std::size_t i = 0; i < mesh.skin.vertices.size(); ++i)
    mesh.skin.vertices[i].position = mesh.skin.vertices[i].position + accum[i];
  rebuild_normals(mesh.skin,&mesh.vertex_regions);
  return mesh;
}

namespace {
nlohmann::json proportions_to_json_obj(const Proportions& p) {
  validate_proportions(p);
  return {
      {"resolution", p.resolution},
      {"pose", p.pose == NeutralPose::APose ? "a_pose" : "t_pose"},
      {"stature_m", p.stature_m},
      {"head_to_body_ratio", p.head_to_body_ratio},
      {"shoulder_width", p.shoulder_width},
      {"chest_depth", p.chest_depth},
      {"waist_width", p.waist_width},
      {"hip_width", p.hip_width},
      {"arm_length", p.arm_length},
      {"arm_muscularity", p.arm_muscularity},
      {"leg_length", p.leg_length},
      {"leg_muscularity", p.leg_muscularity},
      {"hand_scale", p.hand_scale},
      {"foot_scale", p.foot_scale},
      {"spine_lordosis", p.spine_lordosis},
      {"head_width", p.head_width},
      {"nose_projection", p.nose_projection},
      {"ear_relief", p.ear_relief},
      {"neck_width", p.neck_width},
      {"asymmetry",
       {{"shoulder_tilt_m", p.asymmetry.shoulder_tilt_m},
        {"nose_lateral_m", p.asymmetry.nose_lateral_m},
        {"brow_asymmetry_m", p.asymmetry.brow_asymmetry_m},
        {"cheek_asymmetry_m", p.asymmetry.cheek_asymmetry_m},
        {"hip_shift_m", p.asymmetry.hip_shift_m}}},
  };
}

Proportions proportions_from_json_obj(const nlohmann::json& j) {
  need(j.is_object(), "character_anatomy: expected proportions object");
  Proportions p;
  p.resolution = j.value("resolution", p.resolution);
  if (j.contains("pose")) {
    auto s = j.at("pose").get<std::string>();
    if (s == "a_pose")
      p.pose = NeutralPose::APose;
    else if (s == "t_pose")
      p.pose = NeutralPose::TPose;
    else
      fail("character_anatomy: invalid pose (expected a_pose or t_pose)");
  }
  p.stature_m = j.value("stature_m", p.stature_m);
  p.head_to_body_ratio = j.value("head_to_body_ratio", p.head_to_body_ratio);
  p.shoulder_width = j.value("shoulder_width", p.shoulder_width);
  p.chest_depth = j.value("chest_depth", p.chest_depth);
  p.waist_width = j.value("waist_width", p.waist_width);
  p.hip_width = j.value("hip_width", p.hip_width);
  p.arm_length = j.value("arm_length", p.arm_length);
  p.arm_muscularity = j.value("arm_muscularity", p.arm_muscularity);
  p.leg_length = j.value("leg_length", p.leg_length);
  p.leg_muscularity = j.value("leg_muscularity", p.leg_muscularity);
  p.hand_scale = j.value("hand_scale", p.hand_scale);
  p.foot_scale = j.value("foot_scale", p.foot_scale);
  p.spine_lordosis = j.value("spine_lordosis", p.spine_lordosis);
  p.head_width = j.value("head_width", p.head_width);
  p.nose_projection = j.value("nose_projection", p.nose_projection);
  p.ear_relief = j.value("ear_relief", p.ear_relief);
  p.neck_width = j.value("neck_width", p.neck_width);
  if (j.contains("asymmetry")) {
    const auto& a = j.at("asymmetry");
    need(a.is_object(), "character_anatomy: expected asymmetry object");
    p.asymmetry.shoulder_tilt_m = a.value("shoulder_tilt_m", p.asymmetry.shoulder_tilt_m);
    p.asymmetry.nose_lateral_m = a.value("nose_lateral_m", p.asymmetry.nose_lateral_m);
    p.asymmetry.brow_asymmetry_m = a.value("brow_asymmetry_m", p.asymmetry.brow_asymmetry_m);
    p.asymmetry.cheek_asymmetry_m = a.value("cheek_asymmetry_m", p.asymmetry.cheek_asymmetry_m);
    p.asymmetry.hip_shift_m = a.value("hip_shift_m", p.asymmetry.hip_shift_m);
  }
  validate_proportions(p);
  return p;
}
} // namespace

std::string proportions_to_json_string(const Proportions& p) {
  return proportions_to_json_obj(p).dump();
}

Proportions proportions_from_json_string(std::string_view input) {
  need(input.size() <= 1024u * 1024u, "character_anatomy: proportions JSON too large");
  auto j = nlohmann::json::parse(input.begin(), input.end(),
                                 [](int depth, nlohmann::json::parse_event_t, nlohmann::json&) {
                                   need(depth <= 16, "character_anatomy: JSON too deeply nested");
                                   return true;
                                 });
  return proportions_from_json_obj(j);
}

std::string CharacterDocument::to_json_string() const {
  auto encode_deltas = [](const std::vector<SparseDelta>& ds) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& d : ds)
      arr.push_back({{"vertex", d.vertex}, {"delta_m", {d.delta_m.x, d.delta_m.y, d.delta_m.z}}});
    return arr;
  };
  nlohmann::json revs = nlohmann::json::array();
  for (const auto& r : revisions_) {
    nlohmann::json layers = nlohmann::json::array();
    for (const auto& l : r.sculpt_layers) {
      layers.push_back({{"id", l.id},
                        {"name", l.name},
                        {"authored_resolution", l.authored_resolution},
                        {"weight", l.weight},
                        {"enabled", l.enabled},
                        {"deltas", encode_deltas(l.deltas)}});
    }
    revs.push_back({{"revision_id", r.revision_id},
                    {"parent_revision_id", r.parent_revision_id},
                    {"tag", r.tag},
                    {"proportions", proportions_to_json_obj(r.proportions)},
                    {"sculpt_layers", std::move(layers)},
                    {"fit_offsets_resolution",r.fit_offsets_resolution},
                    {"fit_offsets", encode_deltas(r.fit_offsets)}});
  }
  return nlohmann::json{{"schema", "meshyni.character_document.v1"}, {"revisions", std::move(revs)}}
      .dump();
}

CharacterDocument CharacterDocument::from_json_string(std::string_view input) {
  need(input.size() <= 32u * 1024u * 1024u, "character_anatomy: document exceeds 32 MiB");
  auto j = nlohmann::json::parse(input.begin(), input.end(),
                                 [](int depth, nlohmann::json::parse_event_t, nlohmann::json&) {
                                   need(depth <= 36, "character_anatomy: JSON too deeply nested");
                                   return true;
                                 });
  need(j.is_object() && j.at("schema") == "meshyni.character_document.v1",
       "character_anatomy: unsupported character document schema");
  const auto& revs = j.at("revisions");
  need(revs.is_array() && !revs.empty() && revs.size() <= 1024,
       "character_anatomy: invalid revisions array");
  auto decode_deltas = [](const nlohmann::json& arr) {
    need(arr.is_array() && arr.size() <= 250000, "character_anatomy: delta array too large");
    std::vector<SparseDelta> out;
    out.reserve(arr.size());
    for (const auto& item : arr) {
      SparseDelta sd;
      sd.vertex = item.at("vertex").get<Id>();
      const auto& v = item.at("delta_m");
      need(v.is_array() && v.size() == 3, "character_anatomy: invalid delta_m vector");
      sd.delta_m = {v.at(0).get<double>(), v.at(1).get<double>(), v.at(2).get<double>()};
      need(fin(sd.delta_m), "character_anatomy: nonfinite serialized delta");
      out.push_back(sd);
    }
    return out;
  };
  CharacterDocument doc;
  for (std::size_t idx = 0; idx < revs.size(); ++idx) {
    const auto& jr = revs[idx];
    CharacterRevision r;
    r.revision_id = jr.at("revision_id").get<std::uint64_t>();
    r.parent_revision_id = jr.at("parent_revision_id").get<std::uint64_t>();
    need(r.revision_id == idx + 1 && r.parent_revision_id < r.revision_id,
         "character_anatomy: non-sequential or cyclic revision ID");
    r.tag = jr.at("tag").get<std::string>();
    need(!r.tag.empty(), "character_anatomy: empty serialized tag");
    r.proportions = proportions_from_json_obj(jr.at("proportions"));
    for (const auto& jl : jr.at("sculpt_layers")) {
      SculptLayer l;
      l.id = jl.at("id").get<std::string>();
      l.name = jl.at("name").get<std::string>();
      l.authored_resolution = jl.at("authored_resolution").get<unsigned>();
      need(l.authored_resolution == 1 || l.authored_resolution == 2,
           "character_anatomy: invalid layer resolution");
      l.weight = jl.at("weight").get<double>();
      need(fin(l.weight) && l.weight >= 0.0 && l.weight <= 2.0,
           "character_anatomy: invalid layer weight");
      l.enabled = jl.at("enabled").get<bool>();
      l.deltas = decode_deltas(jl.at("deltas"));
      r.sculpt_layers.push_back(std::move(l));
    }
    r.fit_offsets = decode_deltas(jr.at("fit_offsets"));
    if (!r.fit_offsets.empty()) {
      // Legacy v1 revisions copied the offset vector to children but did not
      // annotate its source grid. Recover inherited identity from the parent.
      if(jr.contains("fit_offsets_resolution")) {
        r.fit_offsets_resolution = jr.at("fit_offsets_resolution").get<unsigned>();
      } else if(r.parent_revision_id && revs[r.parent_revision_id-1].at("fit_offsets")==jr.at("fit_offsets")) {
        r.fit_offsets_resolution=doc.revision(r.parent_revision_id).fit_offsets_resolution;
      } else {
        r.fit_offsets_resolution=r.proportions.resolution;
      }
      need(r.fit_offsets_resolution==1 || r.fit_offsets_resolution==2,
           "character_anatomy: invalid fit offset resolution");
    }
    doc.revisions_.push_back(std::move(r));
  }
  return doc;
}

} // namespace meshyni::character_anatomy
