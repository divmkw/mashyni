#include "meshyni/character_bake.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace meshyni::character_bake {
namespace {

using Id = std::uint32_t;
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr double kPi = std::numbers::pi;
constexpr double kUvEps = 1e-12;

[[noreturn]] void fail(const std::string& msg) {
  throw std::invalid_argument("character_bake: " + msg);
}
void need(bool ok, const char* msg) {
  if (!ok)
    fail(msg);
}
void need(bool ok, const std::string& msg) {
  if (!ok)
    fail(msg);
}

bool fin(double x) { return std::isfinite(x); }
bool fin(Vec2 v) { return fin(v.x) && fin(v.y); }
bool fin(Vec3 v) { return fin(v.x) && fin(v.y) && fin(v.z); }
double len(Vec3 v) { return std::hypot(v.x, v.y, v.z); }
Vec3 unit_safe(Vec3 v) {
  double l = len(v);
  return (fin(l) && l > 1e-16) ? v * (1.0 / l) : Vec3{};
}
Vec2 sub2(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
double det2(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
double at3(Vec3 v, unsigned ax) { return ax == 0 ? v.x : (ax == 1 ? v.y : v.z); }

double quantile(std::vector<double> xs, double q) {
  if (xs.empty())
    return 0.0;
  std::sort(xs.begin(), xs.end());
  double t = double(xs.size() - 1) * q;
  auto i = static_cast<std::size_t>(t);
  auto j = std::min(i + 1, xs.size() - 1);
  return xs[i] + (xs[j] - xs[i]) * (t - double(i));
}

// ============================================================================
// Semantic Region Compatibility & Thin-Feature Classification
// ============================================================================
int body_zone_group(character_anatomy::SemanticRegion r) {
  using SR = character_anatomy::SemanticRegion;
  switch (r) {
  case SR::Cranium:
  case SR::FaceFront:
  case SR::Forehead:
  case SR::BrowLeft:
  case SR::BrowRight:
  case SR::EyeSocketLeft:
  case SR::EyeSocketRight:
  case SR::EyelidUpperLeft:
  case SR::EyelidLowerLeft:
  case SR::EyelidUpperRight:
  case SR::EyelidLowerRight:
  case SR::Nose:
  case SR::NostrilLeft:
  case SR::NostrilRight:
  case SR::CheekLeft:
  case SR::CheekRight:
  case SR::LipUpper:
  case SR::LipLower:
  case SR::MouthCavity:
  case SR::JawChin:
  case SR::EarLeft:
  case SR::EarRight:
    return 1;
  case SR::Neck:
  case SR::NeckBridge:
    return 2;
  case SR::TorsoUpper:
  case SR::TorsoMid:
  case SR::Pelvis:
    return 3;
  case SR::ShoulderLeft:
  case SR::ArmUpperLeft:
  case SR::ElbowLeft:
  case SR::ForearmLeft:
  case SR::WristLeft:
  case SR::HandPalmLeft:
  case SR::FingersLeft:
    return 4;
  case SR::ShoulderRight:
  case SR::ArmUpperRight:
  case SR::ElbowRight:
  case SR::ForearmRight:
  case SR::WristRight:
  case SR::HandPalmRight:
  case SR::FingersRight:
    return 5;
  case SR::ThighLeft:
  case SR::KneeLeft:
  case SR::ShinLeft:
  case SR::AnkleLeft:
  case SR::FootLeft:
  case SR::ToesLeft:
    return 6;
  case SR::ThighRight:
  case SR::KneeRight:
  case SR::ShinRight:
  case SR::AnkleRight:
  case SR::FootRight:
  case SR::ToesRight:
    return 7;
  default:
    return 0;
  }
}

bool are_regions_compatible(character_anatomy::SemanticRegion a,
                            character_anatomy::SemanticRegion b) {
  using SR = character_anatomy::SemanticRegion;
  if (a == b)
    return true;
  // Forbid cross-slit eyelid or lip matches and left/right cross-matches.
  if ((a == SR::EyelidUpperLeft && b == SR::EyelidLowerLeft) ||
      (a == SR::EyelidLowerLeft && b == SR::EyelidUpperLeft) ||
      (a == SR::EyelidUpperRight && b == SR::EyelidLowerRight) ||
      (a == SR::EyelidLowerRight && b == SR::EyelidUpperRight) ||
      (a == SR::LipUpper && b == SR::LipLower) ||
      (a == SR::LipLower && b == SR::LipUpper)) {
    return false;
  }
  int ga = body_zone_group(a), gb = body_zone_group(b);
  if (ga == gb) {
    // Inside head, forbid left ear <-> right ear or left eye <-> right eye!
    auto mir_a = character_anatomy::mirrored_region(a);
    if (mir_a && *mir_a != a && *mir_a == b)
      return false;
    return true;
  }
  // Allow immediate anatomical boundary neighbors:
  if ((ga == 1 && gb == 2) || (ga == 2 && gb == 1))
    return true;
  if ((ga == 2 && gb == 3) || (ga == 3 && gb == 2))
    return true;
  if ((ga == 3 && (gb >= 4 && gb <= 7)) || (gb == 3 && (ga >= 4 && ga <= 7))) {
    // Only TorsoUpper<->Shoulder or Pelvis<->Thigh:
    if ((a == SR::TorsoUpper && (b == SR::ShoulderLeft || b == SR::ShoulderRight)) ||
        (b == SR::TorsoUpper && (a == SR::ShoulderLeft || a == SR::ShoulderRight)))
      return true;
    if ((a == SR::Pelvis && (b == SR::ThighLeft || b == SR::ThighRight)) ||
        (b == SR::Pelvis && (a == SR::ThighLeft || a == SR::ThighRight)))
      return true;
  }
  return false;
}

bool is_thin_feature_region(character_anatomy::SemanticRegion r) {
  using SR = character_anatomy::SemanticRegion;
  switch (r) {
  case SR::EyelidUpperLeft:
  case SR::EyelidLowerLeft:
  case SR::EyelidUpperRight:
  case SR::EyelidLowerRight:
  case SR::EyeSocketLeft:
  case SR::EyeSocketRight:
  case SR::LipUpper:
  case SR::LipLower:
  case SR::MouthCavity:
  case SR::NostrilLeft:
  case SR::NostrilRight:
  case SR::EarLeft:
  case SR::EarRight:
  case SR::FingersLeft:
  case SR::FingersRight:
  case SR::ToesLeft:
  case SR::ToesRight:
    return true;
  default:
    return false;
  }
}

// ============================================================================
// High-Surface Validation, Texture Sampling & BVH Acceleration
// ============================================================================
void validate_texture_image(const TextureImage& img, const char* label) {
  need(img.width >= 1 && img.width <= 4096 && img.height >= 1 && img.height <= 4096,
       std::string(label) + " dimensions outside [1, 4096]");
  need(img.pixels_linear.size() == std::size_t(img.width) * img.height,
       std::string(label) + " pixel buffer size mismatch");
  for (const auto& c : img.pixels_linear) {
    need(fin(c) && c.x >= 0.0 && c.x <= 1.0 && c.y >= 0.0 && c.y <= 1.0 &&
             c.z >= 0.0 && c.z <= 1.0,
         std::string(label) + " pixel outside [0, 1] or nonfinite");
  }
}

void validate_high_source(const HighSurfaceSource& high) {
  need(!high.treat_color_as_geometry,
       "reference color cannot be interpreted as geometric height/displacement");
  need(!high.mesh.vertices.empty() && !high.mesh.indices.empty() &&
           high.mesh.indices.size() % 3 == 0,
       "high mesh empty or non-triangular");
  need(high.mesh.vertices.size() <= 500000 && high.mesh.indices.size() / 3 <= 500000,
       "high mesh exceeds 500k triangle/vertex budget");
  for (const auto& v : high.mesh.vertices) {
    need(fin(v.position) && fin(v.normal) && fin(v.uv),
         "high mesh has nonfinite vertex attribute");
  }
  for (Id idx : high.mesh.indices)
    need(idx < high.mesh.vertices.size(), "high mesh index out of bounds");

  need(high.vertex_regions.empty() || high.vertex_regions.size() == high.mesh.vertices.size(),
       "high vertex_regions count mismatch");
  need(high.triangle_regions.empty() ||
           high.triangle_regions.size() == high.mesh.indices.size() / 3,
       "high triangle_regions count mismatch");

  if (!high.vertex_albedo_linear.empty()) {
    need(high.vertex_albedo_linear.size() == high.mesh.vertices.size(),
         "high vertex_albedo_linear count mismatch");
    for (const auto& c : high.vertex_albedo_linear) {
      need(fin(c) && c.x >= 0.0 && c.x <= 1.0 && c.y >= 0.0 && c.y <= 1.0 &&
               c.z >= 0.0 && c.z <= 1.0,
           "high vertex_albedo_linear outside [0, 1]");
    }
  }
  if (!high.vertex_roughness.empty()) {
    need(high.vertex_roughness.size() == high.mesh.vertices.size(),
         "high vertex_roughness count mismatch");
    for (double r : high.vertex_roughness)
      need(fin(r) && r >= 0.0 && r <= 1.0, "high vertex_roughness outside [0, 1]");
  }
  need(fin(high.material_base_color) && high.material_base_color.x >= 0.0 &&
           high.material_base_color.x <= 1.0 && high.material_base_color.y >= 0.0 &&
           high.material_base_color.y <= 1.0 && high.material_base_color.z >= 0.0 &&
           high.material_base_color.z <= 1.0,
       "material_base_color outside [0, 1]");
  need(fin(high.material_roughness) && high.material_roughness >= 0.0 &&
           high.material_roughness <= 1.0,
       "material_roughness outside [0, 1]");

  if (high.high_albedo_texture)
    validate_texture_image(*high.high_albedo_texture, "high_albedo_texture");
  if (high.high_normal_texture)
    validate_texture_image(*high.high_normal_texture, "high_normal_texture");
  if (high.high_roughness_texture)
    validate_texture_image(*high.high_roughness_texture, "high_roughness_texture");
}

Vec3 sample_bilinear_tex(const TextureImage& img, Vec2 uv) {
  // Match rt_trace_shared.hpp: top-left UV origin, clamp to [0, w-1] x [0, h-1].
  double u = std::clamp(uv.x, 0.0, 1.0) * double(img.width) - 0.5;
  double v = std::clamp(uv.y, 0.0, 1.0) * double(img.height) - 0.5;
  int x0 = std::clamp(static_cast<int>(std::floor(u)), 0, static_cast<int>(img.width) - 1);
  int y0 = std::clamp(static_cast<int>(std::floor(v)), 0, static_cast<int>(img.height) - 1);
  int x1 = std::min(x0 + 1, static_cast<int>(img.width) - 1);
  int y1 = std::min(y0 + 1, static_cast<int>(img.height) - 1);
  double fx = std::clamp(u - double(x0), 0.0, 1.0);
  double fy = std::clamp(v - double(y0), 0.0, 1.0);
  const auto& c00 = img.pixels_linear[std::size_t(y0) * img.width + x0];
  const auto& c10 = img.pixels_linear[std::size_t(y0) * img.width + x1];
  const auto& c01 = img.pixels_linear[std::size_t(y1) * img.width + x0];
  const auto& c11 = img.pixels_linear[std::size_t(y1) * img.width + x1];
  Vec3 top = c00 * (1.0 - fx) + c10 * fx;
  Vec3 bot = c01 * (1.0 - fx) + c11 * fx;
  return top * (1.0 - fy) + bot * fy;
}

// Exact Voronoi-region closest point on triangle (a, b, c) returning barycentrics (w0, w1, w2).
std::pair<Vec3, std::array<double, 3>> closest_point_on_triangle(
    Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  Vec3 ab = b - a, ac = c - a, ap = p - a;
  double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0)
    return {a, {1.0, 0.0, 0.0}};

  Vec3 bp = p - b;
  double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3)
    return {b, {0.0, 1.0, 0.0}};

  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    double v = d1 / std::max(1e-30, d1 - d3);
    return {a + ab * v, {1.0 - v, v, 0.0}};
  }

  Vec3 cp = p - c;
  double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6)
    return {c, {0.0, 0.0, 1.0}};

  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    double w = d2 / std::max(1e-30, d2 - d6);
    return {a + ac * w, {1.0 - w, 0.0, w}};
  }

  double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    double w = (d4 - d3) / std::max(1e-30, (d4 - d3) + (d5 - d6));
    return {b + (c - b) * w, {0.0, 1.0 - w, w}};
  }

  double denom = 1.0 / std::max(1e-30, va + vb + vc);
  double v = vb * denom;
  double w = vc * denom;
  double u = 1.0 - v - w;
  return {a + ab * v + ac * w, {u, v, w}};
}

struct HighBvh {
  struct TriData {
    Id tri_id{};
    std::array<Id, 3> vid{};
    Vec3 p[3]{};
    Vec3 n[3]{};
    Vec2 uv[3]{};
    Vec3 e1{}, e2{}, geom_n{}, lo{}, hi{}, centroid{};
    character_anatomy::SemanticRegion region{character_anatomy::SemanticRegion::Cranium};
    bool has_region{false};
  };
  struct Node {
    Vec3 lo{}, hi{};
    int left{-1}, right{-1};
    std::size_t first{}, count{};
  };

  std::vector<TriData> tris;
  std::vector<std::size_t> order;
  std::vector<Node> nodes;

  explicit HighBvh(const HighSurfaceSource& high) {
    const std::size_t nf = high.mesh.indices.size() / 3;
    tris.reserve(nf);
    const bool has_tri_reg = (high.triangle_regions.size() == nf);
    const bool has_vert_reg = (high.vertex_regions.size() == high.mesh.vertices.size());

    for (std::size_t f = 0; f < nf; ++f) {
      TriData td;
      td.tri_id = static_cast<Id>(f);
      for (int k = 0; k < 3; ++k) {
        Id id = high.mesh.indices[3 * f + k];
        td.vid[k] = id;
        td.p[k] = high.mesh.vertices[id].position;
        Vec3 vn = high.mesh.vertices[id].normal;
        td.n[k] = vn;
        td.uv[k] = high.mesh.vertices[id].uv;
      }
      td.e1 = td.p[1] - td.p[0];
      td.e2 = td.p[2] - td.p[0];
      Vec3 g = cross(td.e1, td.e2);
      need(len(g) > 1e-20, "high mesh contains zero-area triangle");
      td.geom_n = unit_safe(g);
      for (int k = 0; k < 3; ++k) {
        if (len(td.n[k]) < 1e-12)
          td.n[k] = td.geom_n;
        else
          td.n[k] = unit_safe(dot(td.n[k], td.geom_n) < 0.0 ? td.n[k] * (-1.0) : td.n[k]);
      }
      td.lo = {std::min({td.p[0].x, td.p[1].x, td.p[2].x}),
               std::min({td.p[0].y, td.p[1].y, td.p[2].y}),
               std::min({td.p[0].z, td.p[1].z, td.p[2].z})};
      td.hi = {std::max({td.p[0].x, td.p[1].x, td.p[2].x}),
               std::max({td.p[0].y, td.p[1].y, td.p[2].y}),
               std::max({td.p[0].z, td.p[1].z, td.p[2].z})};
      td.centroid = (td.p[0] + td.p[1] + td.p[2]) * (1.0 / 3.0);
      if (has_tri_reg) {
        td.region = high.triangle_regions[f];
        td.has_region = true;
      } else if (has_vert_reg) {
        td.region = high.vertex_regions[td.vid[0]];
        td.has_region = true;
      }
      tris.push_back(td);
    }

    order.resize(nf);
    std::iota(order.begin(), order.end(), std::size_t(0));
    nodes.reserve(nf * 2);

    auto build = [&](auto& self, std::size_t begin, std::size_t end, int depth) -> int {
      int id = static_cast<int>(nodes.size());
      nodes.push_back({});
      Vec3 lo = tris[order[begin]].lo;
      Vec3 hi = tris[order[begin]].hi;
      Vec3 clo = tris[order[begin]].centroid;
      Vec3 chi = clo;
      for (std::size_t i = begin + 1; i < end; ++i) {
        const auto& t = tris[order[i]];
        lo = {std::min(lo.x, t.lo.x), std::min(lo.y, t.lo.y), std::min(lo.z, t.lo.z)};
        hi = {std::max(hi.x, t.hi.x), std::max(hi.y, t.hi.y), std::max(hi.z, t.hi.z)};
        clo = {std::min(clo.x, t.centroid.x), std::min(clo.y, t.centroid.y),
               std::min(clo.z, t.centroid.z)};
        chi = {std::max(chi.x, t.centroid.x), std::max(chi.y, t.centroid.y),
               std::max(chi.z, t.centroid.z)};
      }
      nodes[id].lo = lo;
      nodes[id].hi = hi;
      std::size_t n = end - begin;
      if (n <= 4 || depth >= 56) {
        nodes[id].first = begin;
        nodes[id].count = n;
        return id;
      }
      Vec3 ext = chi - clo;
      unsigned axis = 0;
      if (ext.y > ext.x && ext.y >= ext.z)
        axis = 1;
      else if (ext.z > ext.x && ext.z >= ext.y)
        axis = 2;
      std::size_t mid = begin + n / 2;
      std::nth_element(order.begin() + static_cast<std::ptrdiff_t>(begin),
                       order.begin() + static_cast<std::ptrdiff_t>(mid),
                       order.begin() + static_cast<std::ptrdiff_t>(end),
                       [&](std::size_t a, std::size_t b) {
                         return at3(tris[a].centroid, axis) < at3(tris[b].centroid, axis);
                       });
      int l = self(self, begin, mid, depth + 1);
      int r = self(self, mid, end, depth + 1);
      nodes[id].left = l;
      nodes[id].right = r;
      return id;
    };
    build(build, 0, nf, 0);
  }

  static double box_dist_sq(Vec3 p, Vec3 lo, Vec3 hi) {
    double dx = p.x < lo.x ? lo.x - p.x : (p.x > hi.x ? p.x - hi.x : 0.0);
    double dy = p.y < lo.y ? lo.y - p.y : (p.y > hi.y ? p.y - hi.y : 0.0);
    double dz = p.z < lo.z ? lo.z - p.z : (p.z > hi.z ? p.z - hi.z : 0.0);
    return dx * dx + dy * dy + dz * dz;
  }

  // Bidirectional normal-ray intersection against BVH over t in [-max_dist, +max_dist].
  static bool ray_box_signed(Vec3 lo, Vec3 hi, Vec3 ro, Vec3 rd, double max_t) {
    double tmin = -max_t, tmax = max_t;
    for (unsigned a = 0; a < 3; ++a) {
      double d = at3(rd, a);
      double o = at3(ro, a);
      double bmin = at3(lo, a), bmax = at3(hi, a);
      if (std::abs(d) < 1e-18) {
        if (o < bmin - 1e-12 || o > bmax + 1e-12)
          return false;
      } else {
        double t0 = (bmin - o) / d;
        double t1 = (bmax - o) / d;
        if (t0 > t1)
          std::swap(t0, t1);
        tmin = std::max(tmin, t0);
        tmax = std::min(tmax, t1);
        if (tmin > tmax)
          return false;
      }
    }
    return true;
  }

  struct HitResult {
    bool found{false};
    Id tri_id{};
    std::array<double, 3> bary{};
    double signed_dist{};
    double abs_dist{};
    Vec3 normal{};
    bool region_matched{true};
  };

  Vec3 eval_tri_normal(const TriData& t, double w0, double w1, double w2,
                       const HighSurfaceSource& high) const {
    Vec3 n = unit_safe(t.n[0] * w0 + t.n[1] * w1 + t.n[2] * w2);
    if (dot(n, t.geom_n) < 0.0)
      n = n * (-1.0);
    if (!high.high_normal_texture)
      return n;
    Vec2 uv{t.uv[0].x * w0 + t.uv[1].x * w1 + t.uv[2].x * w2,
            t.uv[0].y * w0 + t.uv[1].y * w1 + t.uv[2].y * w2};
    Vec2 d1 = sub2(t.uv[1], t.uv[0]), d2 = sub2(t.uv[2], t.uv[0]);
    double det = det2(d1, d2);
    if (std::abs(det) <= 1e-16)
      return n;
    double sign = det < 0.0 ? -1.0 : 1.0;
    Vec3 dpdu = (t.e1 * d2.y - t.e2 * d1.y) * sign;
    Vec3 dpdv = (t.e2 * d1.x - t.e1 * d2.x) * sign;
    Vec3 tan = dpdu - n * dot(n, dpdu);
    if (len(tan) <= 1e-12)
      return n;
    tan = unit_safe(tan);
    Vec3 bit = cross(n, tan);
    if (dot(bit, dpdv) < 0.0)
      bit = bit * (-1.0);
    Vec3 rgb = sample_bilinear_tex(*high.high_normal_texture, uv);
    Vec3 pert = tan * (2.0 * rgb.x - 1.0) + bit * (2.0 * rgb.y - 1.0) + n * (2.0 * rgb.z - 1.0);
    return len(pert) > 1e-8 ? unit_safe(pert) : n;
  }

  HitResult cast_cage_ray(
      Vec3 origin, Vec3 dir, double max_dist, double min_normal_dot,
      std::optional<character_anatomy::SemanticRegion> low_region,
      bool restrict_region,
      const HighSurfaceSource& high) const {
    HitResult best;
    best.abs_dist = max_dist;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
      int nid = stack[--sp];
      const Node& nd = nodes[nid];
      if (!ray_box_signed(nd.lo, nd.hi, origin, dir, best.abs_dist))
        continue;
      if (nd.count > 0) {
        for (std::size_t i = nd.first; i < nd.first + nd.count; ++i) {
          const TriData& h = tris[order[i]];
          bool reg_ok = true;
          if (low_region && h.has_region) {
            reg_ok = are_regions_compatible(*low_region, h.region);
            if (restrict_region && !reg_ok)
              continue;
          }
          Vec3 pv = cross(dir, h.e2);
          double det = dot(h.e1, pv);
          if (std::abs(det) <= 1e-12 * len(h.e1) * len(h.e2))
            continue;
          Vec3 off = origin - h.p[0];
          Vec3 q = cross(off, h.e1);
          double u = dot(off, pv) / det;
          double v = dot(dir, q) / det;
          double delta = dot(h.e2, q) / det;
          if (u < -kUvEps || v < -kUvEps || u + v > 1.0 + kUvEps)
            continue;
          double ad = std::abs(delta);
          if (ad > best.abs_dist)
            continue;
          if (best.found && ad == best.abs_dist && h.tri_id >= best.tri_id)
            continue;
          double w0 = std::clamp(1.0 - u - v, 0.0, 1.0);
          double w1 = std::clamp(u, 0.0, 1.0);
          double w2 = std::clamp(v, 0.0, 1.0);
          double sum_w = w0 + w1 + w2;
          if (sum_w > 0.0) {
            w0 /= sum_w;
            w1 /= sum_w;
            w2 /= sum_w;
          }
          Vec3 hn = eval_tri_normal(h, w0, w1, w2, high);
          if (dot(hn, dir) <= min_normal_dot)
            continue;
          best.found = true;
          best.tri_id = h.tri_id;
          best.bary = {w0, w1, w2};
          best.signed_dist = delta;
          best.abs_dist = ad;
          best.normal = hn;
          best.region_matched = reg_ok;
        }
      } else {
        if (nd.left >= 0)
          stack[sp++] = nd.left;
        if (nd.right >= 0)
          stack[sp++] = nd.right;
      }
    }
    return best;
  }

  HitResult closest_surface(
      Vec3 query, Vec3 ref_normal, double max_dist, double min_normal_dot,
      std::optional<character_anatomy::SemanticRegion> low_region,
      bool restrict_region,
      const HighSurfaceSource& high) const {
    HitResult best;
    best.abs_dist = max_dist;
    double best_d2 = max_dist * max_dist;

    auto search = [&](auto& self, int nid) -> void {
      const Node& nd = nodes[nid];
      if (box_dist_sq(query, nd.lo, nd.hi) > best_d2)
        return;
      if (nd.count > 0) {
        for (std::size_t i = nd.first; i < nd.first + nd.count; ++i) {
          const TriData& h = tris[order[i]];
          bool reg_ok = true;
          if (low_region && h.has_region) {
            reg_ok = are_regions_compatible(*low_region, h.region);
            if (restrict_region && !reg_ok)
              continue;
          }
          auto [cp, bary] = closest_point_on_triangle(query, h.p[0], h.p[1], h.p[2]);
          Vec3 diff = cp - query;
          double d2 = dot(diff, diff);
          if (d2 > best_d2)
            continue;
          Vec3 hn = eval_tri_normal(h, bary[0], bary[1], bary[2], high);
          if (dot(hn, ref_normal) <= min_normal_dot)
            continue;
          if (best.found && d2 == best_d2 && h.tri_id >= best.tri_id)
            continue;
          best.found = true;
          best.tri_id = h.tri_id;
          best.bary = bary;
          best.abs_dist = std::sqrt(d2);
          best.signed_dist = dot(diff, ref_normal);
          best.normal = hn;
          best.region_matched = reg_ok;
          best_d2 = d2;
        }
      } else {
        double dl = nd.left >= 0 ? box_dist_sq(query, nodes[nd.left].lo, nodes[nd.left].hi)
                                 : std::numeric_limits<double>::infinity();
        double dr = nd.right >= 0 ? box_dist_sq(query, nodes[nd.right].lo, nodes[nd.right].hi)
                                  : std::numeric_limits<double>::infinity();
        if (dl <= dr) {
          if (nd.left >= 0 && dl <= best_d2)
            self(self, nd.left);
          if (nd.right >= 0 && dr <= best_d2)
            self(self, nd.right);
        } else {
          if (nd.right >= 0 && dr <= best_d2)
            self(self, nd.right);
          if (nd.left >= 0 && dl <= best_d2)
            self(self, nd.left);
        }
      }
    };
    search(search, 0);
    return best;
  }
};

Vec3 sample_high_albedo(const HighSurfaceSource& high, const HighBvh::TriData& t,
                        const std::array<double, 3>& bary) {
  if (high.high_albedo_texture) {
    Vec2 uv{t.uv[0].x * bary[0] + t.uv[1].x * bary[1] + t.uv[2].x * bary[2],
            t.uv[0].y * bary[0] + t.uv[1].y * bary[1] + t.uv[2].y * bary[2]};
    return sample_bilinear_tex(*high.high_albedo_texture, uv);
  }
  if (!high.vertex_albedo_linear.empty()) {
    return high.vertex_albedo_linear[t.vid[0]] * bary[0] +
           high.vertex_albedo_linear[t.vid[1]] * bary[1] +
           high.vertex_albedo_linear[t.vid[2]] * bary[2];
  }
  return high.material_base_color;
}

double sample_high_roughness(const HighSurfaceSource& high, const HighBvh::TriData& t,
                             const std::array<double, 3>& bary) {
  if (high.high_roughness_texture) {
    Vec2 uv{t.uv[0].x * bary[0] + t.uv[1].x * bary[1] + t.uv[2].x * bary[2],
            t.uv[0].y * bary[0] + t.uv[1].y * bary[1] + t.uv[2].y * bary[2]};
    return std::clamp(sample_bilinear_tex(*high.high_roughness_texture, uv).x, 0.0, 1.0);
  }
  if (!high.vertex_roughness.empty()) {
    return std::clamp(high.vertex_roughness[t.vid[0]] * bary[0] +
                          high.vertex_roughness[t.vid[1]] * bary[1] +
                          high.vertex_roughness[t.vid[2]] * bary[2],
                      0.0, 1.0);
  }
  return high.material_roughness;
}

std::uint8_t linear_to_srgb8(double c) {
  double x = std::clamp(c, 0.0, 1.0);
  double s = (x <= 0.0031308) ? 12.92 * x : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055;
  return static_cast<std::uint8_t>(std::lround(std::clamp(s, 0.0, 1.0) * 255.0));
}

void dilate_gutter(unsigned res,
                   unsigned passes,
                   std::vector<unsigned char>& valid_mask,
                   std::vector<Vec3>& normal_rgb,
                   std::vector<float>& disp_m,
                   std::vector<Vec3>& albedo_lin,
                   std::vector<float>& rough,
                   bool has_norm,
                   bool has_disp,
                   bool has_alb,
                   bool has_rough) {
  const int R = static_cast<int>(res);
  for (unsigned pass = 0; pass < passes; ++pass) {
    auto next_valid = valid_mask;
    auto next_norm = normal_rgb;
    auto next_disp = disp_m;
    auto next_alb = albedo_lin;
    auto next_rough = rough;
    bool any = false;

    for (int y = 0; y < R; ++y) {
      for (int x = 0; x < R; ++x) {
        std::size_t idx = std::size_t(y) * res + x;
        if (valid_mask[idx] != 0)
          continue;
        int cnt = 0;
        Vec3 sn{};
        double sd = 0.0;
        Vec3 sa{};
        double sr = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0)
              continue;
            int nx = x + dx, ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= R || ny >= R)
              continue;
            std::size_t nidx = std::size_t(ny) * res + nx;
            if (valid_mask[nidx] != 2)
              continue;
            ++cnt;
            if (has_norm)
              sn = sn + normal_rgb[nidx];
            if (has_disp)
              sd += disp_m[nidx];
            if (has_alb)
              sa = sa + albedo_lin[nidx];
            if (has_rough)
              sr += rough[nidx];
          }
        }
        if (cnt > 0) {
          any = true;
          next_valid[idx] = 2;
          double inv = 1.0 / double(cnt);
          if (has_norm) {
            Vec3 av = sn * inv;
            // Re-normalize tangent normal around (0.5, 0.5, 0.5) center.
            Vec3 tv{av.x - 0.5, av.y - 0.5, av.z - 0.5};
            tv = unit_safe(tv);
            if (len(tv) > 0.5)
              next_norm[idx] = {0.5 + 0.5 * tv.x, 0.5 + 0.5 * tv.y, 0.5 + 0.5 * tv.z};
            else
              next_norm[idx] = av;
          }
          if (has_disp)
            next_disp[idx] = static_cast<float>(sd * inv);
          if (has_alb)
            next_alb[idx] = sa * inv;
          if (has_rough)
            next_rough[idx] = static_cast<float>(sr * inv);
        }
      }
    }
    valid_mask.swap(next_valid);
    if (has_norm)
      normal_rgb.swap(next_norm);
    if (has_disp)
      disp_m.swap(next_disp);
    if (has_alb)
      albedo_lin.swap(next_alb);
    if (has_rough)
      rough.swap(next_rough);
    if (!any)
      break;
  }
}

void validate_low_mesh_only(const Mesh& low, unsigned res) {
  auto uvr = character_topology::inspect_character_uvs(low, res);
  need(uvr.valid(),
       "low mesh requires valid, positive-winding, non-overlapping UVs inside [0, 1]^2");
  const std::size_t nf = low.indices.size() / 3;
  for (std::size_t f = 0; f < nf; ++f) {
    Vec3 p0 = low.vertices[low.indices[3 * f]].position;
    Vec3 p1 = low.vertices[low.indices[3 * f + 1]].position;
    Vec3 p2 = low.vertices[low.indices[3 * f + 2]].position;
    need(len(cross(p1 - p0, p2 - p0)) > 1e-20, "low mesh contains zero-area triangle");
  }
}

// Compute safe BVH correspondence from arbitrary vertex array to HighSurfaceSource.
SurfaceCorrespondence compute_correspondence_internal(
    const Mesh& low,
    const HighSurfaceSource& high,
    const HighBvh& bvh,
    std::span<const character_anatomy::SemanticRegion> low_vertex_regions,
    const CorrespondenceOptions& opts) {
  need(fin(opts.max_distance_m) && opts.max_distance_m > 0.0 && opts.max_distance_m <= 10.0,
       "invalid correspondence max_distance_m");
  need(fin(opts.min_normal_dot) && opts.min_normal_dot >= -1.0 && opts.min_normal_dot < 1.0,
       "invalid correspondence min_normal_dot");
  need(low_vertex_regions.empty() || low_vertex_regions.size() == low.vertices.size(),
       "low_vertex_regions size mismatch");

  SurfaceCorrespondence corr;
  corr.low_vertex_count = low.vertices.size();
  corr.high_vertex_count = high.mesh.vertices.size();
  corr.high_triangle_count = bvh.tris.size();
  corr.per_vertex.resize(low.vertices.size());

  std::vector<double> dists;
  dists.reserve(low.vertices.size());
  double sum_dist = 0.0;
  std::uint64_t hash = 14695981039346656037ULL;

  for (std::size_t vi = 0; vi < low.vertices.size(); ++vi) {
    const auto& v = low.vertices[vi];
    Vec3 ln = unit_safe(v.normal);
    if (len(ln) < 0.5)
      ln = Vec3{0.0, 1.0, 0.0};
    std::optional<character_anatomy::SemanticRegion> reg;
    if (!low_vertex_regions.empty())
      reg = low_vertex_regions[vi];

    double local_cage = opts.max_distance_m;
    if (reg && is_thin_feature_region(*reg))
      local_cage = std::min(local_cage, std::max(0.002, opts.max_distance_m * 0.4));

    auto hit = bvh.cast_cage_ray(
        v.position, ln, local_cage, opts.min_normal_dot,
        reg, opts.restrict_to_compatible_regions, high);
    bool used_fb = false;
    if (!hit.found && opts.allow_closest_point_fallback) {
      hit = bvh.closest_surface(
          v.position, ln, opts.max_distance_m, opts.min_normal_dot,
          reg, opts.restrict_to_compatible_regions, high);
      if (hit.found)
        used_fb = true;
    }

    CorrespondenceSample& cs = corr.per_vertex[vi];
    if (hit.found) {
      cs.high_triangle = hit.tri_id;
      cs.barycentric = hit.bary;
      cs.distance_m = hit.abs_dist;
      cs.signed_offset_m = hit.signed_dist;
      cs.matched = true;
      cs.used_closest_fallback = used_fb;
      cs.semantic_region_matched = hit.region_matched;
      ++corr.matched_count;
      if (used_fb)
        ++corr.closest_fallback_count;
      if (!hit.region_matched)
        ++corr.region_mismatch_count;
      dists.push_back(hit.abs_dist);
      sum_dist += hit.abs_dist;
      corr.max_distance_m = std::max(corr.max_distance_m, hit.abs_dist);
      hash ^= std::uint64_t(hit.tri_id + 1) * 0x9e3779b97f4a7c15ULL;
      hash = (hash << 13) | (hash >> 51);
    } else {
      ++corr.unmatched_count;
      hash ^= 0xbf58476d1ce4e5b9ULL + vi;
    }
  }
  if (!dists.empty()) {
    corr.mean_distance_m = sum_dist / double(dists.size());
    corr.p95_distance_m = quantile(dists, 0.95);
  }
  corr.deterministic_hash = hash;
  return corr;
}

} // namespace

bool WeightTransferReport::valid() const noexcept {
  return target_vertices > 0 && failed_vertices == 0 &&
         max_weight_sum_deviation <= 1e-4;
}

bool MorphTransferReport::valid() const noexcept {
  return failed_vertices == 0;
}

SurfaceCorrespondence build_correspondence(
    const Mesh& low,
    const HighSurfaceSource& high,
    std::span<const character_anatomy::SemanticRegion> low_vertex_regions,
    const CorrespondenceOptions& opts) {
  need(!low.vertices.empty() && !low.indices.empty() && low.indices.size() % 3 == 0,
       "low mesh empty or invalid");
  for (const auto& v : low.vertices)
    need(fin(v.position) && fin(v.normal), "low mesh has nonfinite position/normal");
  validate_high_source(high);
  HighBvh bvh(high);
  return compute_correspondence_internal(low, high, bvh, low_vertex_regions, opts);
}

CharacterBakeResult bake_character_maps(
    const Mesh& low,
    const HighSurfaceSource& high,
    std::span<const character_anatomy::SemanticRegion> low_vertex_regions,
    std::span<const character_anatomy::SemanticRegion> low_triangle_regions,
    std::span<const character_topology::ExplicitSeamEdge> explicit_seams,
    std::span<const std::uint32_t> split_to_canonical,
    const BakeOptions& opts) {
  need(opts.resolution >= 32 && opts.resolution <= 2048,
       "bake resolution outside [32, 2048]");
  need(fin(opts.max_cage_distance_m) && opts.max_cage_distance_m > 0.0 &&
           opts.max_cage_distance_m <= 1.0,
       "max_cage_distance_m outside (0, 1.0]");
  need(fin(opts.min_normal_dot) && opts.min_normal_dot >= -1.0 && opts.min_normal_dot < 1.0,
       "invalid min_normal_dot");
  need(fin(opts.thin_feature_cage_scale) && opts.thin_feature_cage_scale > 0.0 &&
           opts.thin_feature_cage_scale <= 1.0,
       "thin_feature_cage_scale outside (0, 1]");
  need(opts.gutter_dilation_px <= 32, "gutter_dilation_px exceeds 32");
  need(fin(opts.max_allowed_miss_fraction) && opts.max_allowed_miss_fraction >= 0.0 &&
           opts.max_allowed_miss_fraction <= 1.0,
       "invalid max_allowed_miss_fraction");
  need(opts.export_ppm_maxval == 255 || opts.export_ppm_maxval == 65535,
       "export_ppm_maxval must be 255 or 65535");
  need(low_vertex_regions.empty() || low_vertex_regions.size() == low.vertices.size(),
       "low_vertex_regions count mismatch");
  need(low_triangle_regions.empty() ||
           low_triangle_regions.size() == low.indices.size() / 3,
       "low_triangle_regions count mismatch");

  validate_low_mesh_only(low, opts.resolution);
  validate_high_source(high);
  if ((high.high_albedo_texture || high.high_normal_texture || high.high_roughness_texture)) {
    auto huv = character_topology::inspect_character_uvs(high.mesh, opts.resolution);
    need(huv.triangles > 0 && huv.flipped == 0 && huv.degenerate == 0 && huv.outside == 0,
         "high mesh requires valid UVs inside [0, 1]^2 when sampling high textures");
  }

  HighBvh bvh(high);
  const unsigned R = opts.resolution;
  const std::size_t npix = std::size_t(R) * R;
  const std::size_t nf = low.indices.size() / 3;

  CharacterBakeResult out;
  out.resolution = R;
  out.diagnostics.resolution = R;
  out.normal_rgb.assign(npix, {0.5, 0.5, 1.0});
  out.displacement_m.assign(npix, 0.0f);
  out.albedo_linear.assign(npix, high.material_base_color);
  out.roughness.assign(npix, static_cast<float>(high.material_roughness));
  out.mask.assign(npix, 0);

  if (opts.bake_albedo && high.has_baked_scene_lighting) {
    out.diagnostics.albedo_has_baked_lighting_warning = true;
    out.diagnostics.warnings.push_back(
        "HighSurfaceSource marked has_baked_scene_lighting=true; baked lighting in albedo "
        "should be de-lighted before final shading.");
  }
  if (opts.bake_albedo && high.vertex_albedo_linear.empty() && !high.high_albedo_texture &&
      !high.has_explicit_albedo_source) {
    out.diagnostics.limitations.push_back(
        "No per-vertex or textured albedo supplied on high source; albedo map contains uniform "
        "material_base_color scalar.");
  }
  if (opts.bake_roughness && high.vertex_roughness.empty() && !high.high_roughness_texture &&
      !high.has_explicit_roughness_source) {
    out.diagnostics.limitations.push_back(
        "No per-vertex or textured roughness supplied on high source; roughness map contains "
        "uniform material_roughness scalar.");
  }

  // Sample actual covered texels on triangles incident to each side of a seam.
  // Do not decode them using an arbitrary neighbouring triangle's tangent frame.
  struct SeamSample { size_t pixel{}; double d2{std::numeric_limits<double>::infinity()}; Vec3 normal{},source_normal{}; };
  std::vector<std::vector<Id>> seam_sides;
  std::vector<int> seam_slot;
  std::vector<SeamSample> seam_samples;
  if(!explicit_seams.empty()) {
    need(split_to_canonical.size()==low.vertices.size(),"invalid seam provenance size");
    Id max_can=*std::max_element(split_to_canonical.begin(),split_to_canonical.end());
    need(max_can<low.vertices.size(),"canonical seam index exceeds input vertex count");
    std::vector<bool> seam_vertex(size_t(max_can)+1);
    for(const auto& e:explicit_seams){
      need(e.canonical_v0<=max_can && e.canonical_v1<=max_can,"seam vertex outside canonical range");
      seam_vertex[e.canonical_v0]=true;seam_vertex[e.canonical_v1]=true;
    }
    seam_sides.resize(size_t(max_can)+1);seam_slot.assign(low.vertices.size(),-1);
    for(Id v=0;v<low.vertices.size();++v)if(seam_vertex[split_to_canonical[v]]){
      seam_slot[v]=static_cast<int>(seam_samples.size());seam_sides[split_to_canonical[v]].push_back(seam_samples.size());
      seam_samples.emplace_back();}
  }
  std::vector<double> normal_errors_deg;
  std::vector<double> abs_disps;
  double sum_sq_norm_err = 0.0;
  double sum_sq_disp = 0.0;

  for (std::size_t f = 0; f < nf; ++f) {
    const Vertex& v0 = low.vertices[low.indices[3 * f]];
    const Vertex& v1 = low.vertices[low.indices[3 * f + 1]];
    const Vertex& v2 = low.vertices[low.indices[3 * f + 2]];

    Vec2 d1 = sub2(v1.uv, v0.uv), d2 = sub2(v2.uv, v0.uv);
    double area_uv = det2(d1, d2);
    need(std::abs(area_uv) > kUvEps, "degenerate low UV triangle");

    Vec3 e1 = v1.position - v0.position;
    Vec3 e2 = v2.position - v0.position;
    Vec3 geom_n = unit_safe(cross(e1, e2));
    Vec3 n0 = unit_safe(dot(v0.normal, geom_n) < 0.0 ? v0.normal * (-1.0) : v0.normal);
    Vec3 n1 = unit_safe(dot(v1.normal, geom_n) < 0.0 ? v1.normal * (-1.0) : v1.normal);
    Vec3 n2 = unit_safe(dot(v2.normal, geom_n) < 0.0 ? v2.normal * (-1.0) : v2.normal);
    if (len(n0) < 0.5) n0 = geom_n;
    if (len(n1) < 0.5) n1 = geom_n;
    if (len(n2) < 0.5) n2 = geom_n;

    Vec3 dpdu = (e1 * d2.y - e2 * d1.y) * (1.0 / area_uv);
    Vec3 dpdv = (e2 * d1.x - e1 * d2.x) * (1.0 / area_uv);

    std::optional<character_anatomy::SemanticRegion> reg;
    if (!low_triangle_regions.empty())
      reg = low_triangle_regions[f];
    else if (!low_vertex_regions.empty())
      reg = low_vertex_regions[low.indices[3 * f]];

    double cage = opts.max_cage_distance_m;
    if (reg && is_thin_feature_region(*reg))
      cage = std::max(0.0015, opts.max_cage_distance_m * opts.thin_feature_cage_scale);

    double umin = std::min({v0.uv.x, v1.uv.x, v2.uv.x});
    double umax = std::max({v0.uv.x, v1.uv.x, v2.uv.x});
    double vmin = std::min({v0.uv.y, v1.uv.y, v2.uv.y});
    double vmax = std::max({v0.uv.y, v1.uv.y, v2.uv.y});
    int x0 = std::max(0, static_cast<int>(std::ceil(umin * R - 0.5 - 1e-9)));
    int x1 = std::min(static_cast<int>(R) - 1, static_cast<int>(std::floor(umax * R - 0.5 + 1e-9)));
    int y0 = std::max(0, static_cast<int>(std::ceil(vmin * R - 0.5 - 1e-9)));
    int y1 = std::min(static_cast<int>(R) - 1, static_cast<int>(std::floor(vmax * R - 0.5 + 1e-9)));

    for (int y = y0; y <= y1; ++y) {
      for (int x = x0; x <= x1; ++x) {
        std::size_t p = std::size_t(y) * R + x;
        if (out.mask[p] != 0)
          continue;
        Vec2 s = sub2({(double(x) + 0.5) / R, (double(y) + 0.5) / R}, v0.uv);
        double a = det2(s, d2) / area_uv;
        double b = det2(d1, s) / area_uv;
        if (a < -1e-9 || b < -1e-9 || a + b > 1.0 + 1e-9)
          continue;
        a = std::clamp(a, 0.0, 1.0);
        b = std::clamp(b, 0.0, 1.0 - a);
        double c = std::max(0.0, 1.0 - a - b);

        ++out.diagnostics.covered_texels;
        out.mask[p] = 1;

        Vec3 origin = v0.position * c + v1.position * a + v2.position * b;
        Vec3 n = unit_safe(n0 * c + n1 * a + n2 * b);
        if (dot(n, geom_n) < 0.0)
          n = n * (-1.0);

        auto hit = bvh.cast_cage_ray(
            origin, n, cage, opts.min_normal_dot, reg, opts.restrict_to_compatible_regions, high);
        bool used_fb = false;
        if (!hit.found && opts.allow_closest_point_fallback) {
          hit = bvh.closest_surface(
              origin, n, cage, opts.min_normal_dot, reg, opts.restrict_to_compatible_regions,
              high);
          if (hit.found)
            used_fb = true;
        }
        if (!hit.found) {
          ++out.diagnostics.missed_texels;
          continue;
        }

        out.mask[p] = 2;
        ++out.diagnostics.hit_texels;
        if (used_fb)
          ++out.diagnostics.closest_fallback_texels;
        else
          ++out.diagnostics.ray_hit_texels;

        Vec3 t = dpdu - n * dot(n, dpdu);
        need(len(t) > 1e-14, "degenerate UV tangent frame during bake");
        t = unit_safe(t);
        Vec3 bt = cross(n, t);
        if (dot(bt, dpdv) < 0.0)
          bt = bt * (-1.0);

        const auto& ht = bvh.tris[hit.tri_id];
        Vec3 quant_world{};
        if (opts.bake_normal) {
          auto enc = [](double val) { return std::clamp(0.5 + 0.5 * val, 0.0, 1.0); };
          double tx = dot(hit.normal, t);
          double ty = dot(hit.normal, bt);
          double tz = dot(hit.normal, n);
          Vec3 nrgb{enc(tx), enc(ty), enc(tz)};
          out.normal_rgb[p] = nrgb;

          // Quantize-consistent angular reconstruction check:
          double scale_q = double(opts.export_ppm_maxval);
          Vec3 qn{
              (std::lround(nrgb.x * scale_q) / scale_q) * 2.0 - 1.0,
              (std::lround(nrgb.y * scale_q) / scale_q) * 2.0 - 1.0,
              (std::lround(nrgb.z * scale_q) / scale_q) * 2.0 - 1.0};
          Vec3 rec = unit_safe(t * qn.x + bt * qn.y + n * qn.z);
          quant_world = rec;
          double ang_deg =
              std::acos(std::clamp(dot(rec, hit.normal), -1.0, 1.0)) * (180.0 / kPi);
          normal_errors_deg.push_back(ang_deg);
          sum_sq_norm_err += ang_deg * ang_deg;
          out.diagnostics.max_normal_angle_deg =
              std::max(out.diagnostics.max_normal_angle_deg, ang_deg);
        }
        if(!seam_slot.empty())for(size_t k=0;k<3;++k) {
          Id v=low.indices[3*f+k];int slot=seam_slot[v];if(slot<0)continue;
          auto delta=origin-low.vertices[v].position;double dd=dot(delta,delta);
          auto& ss=seam_samples[slot];if(dd<ss.d2){ss={p,dd,quant_world,hit.normal};}
        }
        if (opts.bake_displacement) {
          out.displacement_m[p] = static_cast<float>(hit.signed_dist);
          double ad = std::abs(hit.signed_dist);
          abs_disps.push_back(ad);
          sum_sq_disp += hit.signed_dist * hit.signed_dist;
          out.diagnostics.max_abs_displacement_m =
              std::max(out.diagnostics.max_abs_displacement_m, ad);
        }
        if (opts.bake_albedo)
          out.albedo_linear[p] = sample_high_albedo(high, ht, hit.bary);
        if (opts.bake_roughness)
          out.roughness[p] = static_cast<float>(sample_high_roughness(high, ht, hit.bary));
      }
    }
  }

  need(out.diagnostics.covered_texels > 0, "bake produced zero covered texels");
  out.diagnostics.hit_rate =
      double(out.diagnostics.hit_texels) / double(out.diagnostics.covered_texels);
  out.diagnostics.miss_fraction =
      double(out.diagnostics.missed_texels) / double(out.diagnostics.covered_texels);
  need(out.diagnostics.miss_fraction <= opts.max_allowed_miss_fraction,
       "bake miss_fraction exceeded max_allowed_miss_fraction (" +
           std::to_string(out.diagnostics.miss_fraction) + ")");

  if (!normal_errors_deg.empty()) {
    out.diagnostics.rms_normal_angle_deg =
        std::sqrt(sum_sq_norm_err / double(normal_errors_deg.size()));
    out.diagnostics.p95_normal_angle_deg = quantile(normal_errors_deg, 0.95);
  }
  if (!abs_disps.empty()) {
    out.diagnostics.rms_displacement_m = std::sqrt(sum_sq_disp / double(abs_disps.size()));
    out.diagnostics.p95_abs_displacement_m = quantile(abs_disps, 0.95);
  }

  // Compare nearest incident texels across split copies. These samples can
  // be at different 3D positions; report their spacing and unresolved corners.
  std::vector<double> seam_angles;
  for(const auto& sides:seam_sides) if(sides.size()>1)for(size_t j=1;j<sides.size();++j) {
    const auto& a=seam_samples[sides[0]];const auto& b=seam_samples[sides[j]];
    if(!fin(a.d2)||!fin(b.d2)){++out.diagnostics.unresolved_seam_pairs;continue;}
    ++out.diagnostics.sampled_seam_pairs;
    out.diagnostics.max_seam_sample_radius_m=std::max({out.diagnostics.max_seam_sample_radius_m,
        std::sqrt(a.d2),std::sqrt(b.d2)});
    if(opts.bake_normal) {
      auto angle=[](Vec3 x,Vec3 y){return 180./kPi*std::acos(std::clamp(dot(x,y),-1.,1.));};
      const double measured=angle(a.normal,b.normal), source=angle(a.source_normal,b.source_normal);
      seam_angles.push_back(measured);
      out.diagnostics.max_seam_normal_jump_deg=std::max(out.diagnostics.max_seam_normal_jump_deg,measured);
      out.diagnostics.max_seam_source_normal_jump_deg=std::max(out.diagnostics.max_seam_source_normal_jump_deg,source);
      out.diagnostics.max_seam_jump_residual_deg=std::max(out.diagnostics.max_seam_jump_residual_deg,std::abs(measured-source));
    }
    if(opts.bake_albedo)out.diagnostics.max_seam_albedo_jump=std::max(out.diagnostics.max_seam_albedo_jump,
        len(out.albedo_linear[a.pixel]-out.albedo_linear[b.pixel]));
  }
  if(!seam_angles.empty())out.diagnostics.p95_seam_normal_jump_deg=quantile(seam_angles,0.95);
  if(!seam_sides.empty())out.diagnostics.limitations.push_back(
    "Seam jumps compare quantized normals at the nearest covered incident texels on each side, not at identical positions. "
    "See sampled/unresolved counts and sample radius. Source jump uses the same two projected high-surface samples before tangent encoding; a small residual does not prove correct projection, filtering or seamless final renders.");

  out.diagnostics.limitations.push_back(
      "v1 Meshyni Scene Material attaches base_color_texture and normal_texture natively; "
      "per-texel roughness and displacement_m remain standalone asset maps (no render-time "
      "displacement tessellation or roughness_texture slot in Scene JSON v1).");

  // Dilate gutter padding pixels on output buffers while leaving `out.mask` exact!
  if (opts.gutter_dilation_px > 0) {
    auto dilated_mask = out.mask;
    dilate_gutter(R, opts.gutter_dilation_px, dilated_mask, out.normal_rgb,
                  out.displacement_m, out.albedo_linear, out.roughness,
                  opts.bake_normal, opts.bake_displacement, opts.bake_albedo,
                  opts.bake_roughness);
  }
  return out;
}

CharacterBakeResult bake_character_maps(
    const character_topology::CharacterTopologyAsset& low_asset,
    const HighSurfaceSource& high,
    const BakeOptions& opts) {
  return bake_character_maps(
      low_asset.character.skin, high, low_asset.character.vertex_regions,
      low_asset.character.triangle_regions, low_asset.explicit_seams,
      low_asset.split_to_canonical, opts);
}

BakeExportReport export_bake_bundle(
    const fs::path& new_dir,
    const CharacterBakeResult& bake,
    unsigned ppm_maxval) {
  need(!new_dir.empty() && !new_dir.filename().empty(), "invalid bake export directory");
  need(ppm_maxval == 255 || ppm_maxval == 65535, "ppm_maxval must be 255 or 65535");
  need(bake.resolution >= 32 && bake.resolution <= 2048, "invalid bake resolution");
  const std::size_t npix = std::size_t(bake.resolution) * bake.resolution;
  need(bake.normal_rgb.size() == npix && bake.displacement_m.size() == npix &&
           bake.albedo_linear.size() == npix && bake.roughness.size() == npix &&
           bake.mask.size() == npix,
       "bake buffer size mismatch");

  for (const auto& part : new_dir)
    need(part != "..", "parent directory traversal disallowed in export_bake_bundle");
  std::error_code ec;
  auto st = fs::symlink_status(new_dir, ec);
  need(!fs::exists(st) && !fs::is_symlink(st),
       "bake export requires a new non-existing directory (no-clobber)");
  auto parent = new_dir.parent_path();
  if (!parent.empty()) {
    need(fs::is_directory(parent), "parent directory does not exist for bake bundle");
  }
  need(fs::create_directory(new_dir), "cannot create bake output directory");

  const unsigned R = bake.resolution;

  // 1. normal.ppm (linear P6 PPM, 8-bit or 16-bit big-endian matching rt_texture.cpp)
  {
    std::ofstream f(new_dir / "normal.ppm", std::ios::binary);
    need(bool(f), "cannot open normal.ppm for writing");
    f << "P6\n" << R << " " << R << "\n" << ppm_maxval << "\n";
    for (const auto& col : bake.normal_rgb) {
      for (double val : {col.x, col.y, col.z}) {
        unsigned q = static_cast<unsigned>(
            std::lround(std::clamp(val, 0.0, 1.0) * double(ppm_maxval)));
        if (ppm_maxval == 65535) {
          f.put(static_cast<char>((q >> 8) & 255));
          f.put(static_cast<char>(q & 255));
        } else {
          f.put(static_cast<char>(q & 255));
        }
      }
    }
    f.close();
    need(bool(f), "failed writing normal.ppm");
  }

  // 2. albedo.ppm (sRGB-encoded P6 PPM, matching rt_texture.cpp decode)
  {
    std::ofstream f(new_dir / "albedo.ppm", std::ios::binary);
    need(bool(f), "cannot open albedo.ppm for writing");
    f << "P6\n" << R << " " << R << "\n255\n";
    for (const auto& col : bake.albedo_linear) {
      f.put(static_cast<char>(linear_to_srgb8(col.x)));
      f.put(static_cast<char>(linear_to_srgb8(col.y)));
      f.put(static_cast<char>(linear_to_srgb8(col.z)));
    }
    f.close();
    need(bool(f), "failed writing albedo.ppm");
  }

  // 3. roughness.pgm (linear P5 PGM)
  {
    std::ofstream f(new_dir / "roughness.pgm", std::ios::binary);
    need(bool(f), "cannot open roughness.pgm for writing");
    f << "P5\n" << R << " " << R << "\n255\n";
    for (float r : bake.roughness) {
      unsigned q = static_cast<unsigned>(std::lround(std::clamp(double(r), 0.0, 1.0) * 255.0));
      f.put(static_cast<char>(q & 255));
    }
    f.close();
    need(bool(f), "failed writing roughness.pgm");
  }

  // 4. displacement_m.json & displacement.pfm (signed metres)
  {
    std::ofstream fj(new_dir / "displacement_m.json");
    need(bool(fj), "cannot open displacement_m.json");
    fj << J{{"resolution", R},
            {"units", "meters"},
            {"orientation", "top-left row order"},
            {"pixels", bake.displacement_m}}
              .dump();
    fj.close();
    need(bool(fj), "failed writing displacement_m.json");

    std::ofstream fp(new_dir / "displacement.pfm", std::ios::binary);
    need(bool(fp), "cannot open displacement.pfm");
    fp << "PF\n" << R << " " << R << "\n-1.0\n";
    auto write_f = [&](float v) {
      auto u = std::bit_cast<std::uint32_t>(v);
      for (int i = 0; i < 4; ++i)
        fp.put(static_cast<char>((u >> (8 * i)) & 255));
    };
    for (std::size_t y = R; y-- > 0;) {
      for (std::size_t x = 0; x < R; ++x) {
        float d = bake.displacement_m[y * R + x];
        write_f(d);
        write_f(d);
        write_f(d);
      }
    }
    fp.close();
    need(bool(fp), "failed writing displacement.pfm");
  }

  // 5. mask.pgm (0=outside, 127=miss, 255=hit)
  {
    std::ofstream f(new_dir / "mask.pgm", std::ios::binary);
    need(bool(f), "cannot open mask.pgm");
    f << "P5\n" << R << " " << R << "\n255\n";
    for (unsigned char m : bake.mask)
      f.put(static_cast<char>(m == 2 ? 255 : (m == 1 ? 127 : 0)));
    f.close();
    need(bool(f), "failed writing mask.pgm");
  }

  // 6. bake_manifest.json
  BakeExportReport rep;
  rep.directory = new_dir.string();
  rep.normal_file = "normal.ppm";
  rep.displacement_json_file = "displacement_m.json";
  rep.displacement_pfm_file = "displacement.pfm";
  rep.albedo_file = "albedo.ppm";
  rep.roughness_file = "roughness.pgm";
  rep.mask_file = "mask.pgm";
  rep.manifest_file = "bake_manifest.json";
  rep.unsupported_scene_v1_channels = {"roughness_texture", "displacement_texture"};

  {
    J mf = J::parse(bake_result_to_json_string(bake));
    mf["files"] = {
        {"normal", rep.normal_file},
        {"albedo", rep.albedo_file},
        {"roughness", rep.roughness_file},
        {"displacement_json", rep.displacement_json_file},
        {"displacement_pfm", rep.displacement_pfm_file},
        {"mask", rep.mask_file},
    };
    mf["unsupported_scene_v1_channels"] = rep.unsupported_scene_v1_channels;
    std::ofstream fm(new_dir / rep.manifest_file);
    need(bool(fm), "cannot open bake_manifest.json");
    fm << mf.dump(2) << "\n";
    fm.close();
    need(bool(fm), "failed writing bake_manifest.json");
  }
  return rep;
}

SceneAttachmentReport attach_baked_textures_to_scene(
    const character_topology::CharacterTopologyAsset& low_asset,
    const BakeExportReport& bundle,
    const CharacterBakeResult& bake,
    const std::string& texture_rel_prefix,
    std::size_t skin_material_index) {
  need(texture_rel_prefix.find("..") == std::string::npos &&
           texture_rel_prefix.find(':') == std::string::npos &&
           texture_rel_prefix.find('\\') == std::string::npos,
       "invalid texture_rel_prefix (must be safe relative subpath)");
  need(texture_rel_prefix.empty() || texture_rel_prefix.front() != '/',
       "texture_rel_prefix cannot be absolute");
  for (unsigned char c : texture_rel_prefix)
    need(c >= 32 && c != 127, "control character in texture_rel_prefix");

  std::string prefix = texture_rel_prefix;
  if (!prefix.empty() && prefix.back() != '/')
    prefix.push_back('/');

  SceneAttachmentReport out;
  out.scene = character_anatomy::to_scene(low_asset.character);
  need(skin_material_index < out.scene.materials.size(),
       "skin_material_index out of range");

  auto& mat = out.scene.materials[skin_material_index];
  mat.base_color_texture = prefix + bundle.albedo_file;
  mat.normal_texture = prefix + bundle.normal_file;

  // Compute mean scalar roughness over hit texels as fallback for v1 Material::roughness:
  double sum_r = 0.0;
  std::size_t cnt_r = 0;
  for (std::size_t i = 0; i < bake.mask.size(); ++i) {
    if (bake.mask[i] == 2) {
      sum_r += bake.roughness[i];
      ++cnt_r;
    }
  }
  if (cnt_r > 0)
    mat.roughness = std::clamp(sum_r / double(cnt_r), 0.0, 1.0);

  validate_scene(out.scene);
  out.attached_channels = {"base_color_texture", "normal_texture", "roughness_scalar_mean"};
  out.unsupported_scene_v1_channels = {
      "roughness_texture (exported separately as roughness.pgm; Scene JSON v1 lacks per-texel roughness map slot)",
      "displacement_texture (exported separately as displacement_m.json / displacement.pfm; no render-time displacement tessellation in Scene v1)"};
  return out;
}

SkinBinding transfer_skin_weights(
    const Mesh& source_mesh,
    const SkinBinding& source_binding,
    const Mesh& target_mesh,
    std::span<const std::uint32_t> target_to_source_canonical,
    std::span<const character_anatomy::SemanticRegion> source_vertex_regions,
    std::span<const character_anatomy::SemanticRegion> target_vertex_regions,
    const WeightMorphTransferOptions& opts,
    WeightTransferReport* report_out) {
  need(!source_mesh.vertices.empty() && !source_mesh.indices.empty(), "empty source mesh");
  need(source_binding.vertices.size() == source_mesh.vertices.size(),
       "source SkinBinding vertex count mismatch");
  need(!target_mesh.vertices.empty(), "empty target mesh");
  need(target_to_source_canonical.empty() ||
           target_to_source_canonical.size() == target_mesh.vertices.size(),
       "target_to_source_canonical size mismatch");
  need(source_vertex_regions.empty() ||
           source_vertex_regions.size() == source_mesh.vertices.size(),
       "source_vertex_regions size mismatch");
  need(target_vertex_regions.empty() ||
           target_vertex_regions.size() == target_mesh.vertices.size(),
       "target_vertex_regions size mismatch");
  need(fin(opts.max_correspondence_distance_m) && opts.max_correspondence_distance_m > 0.0,
       "invalid max_correspondence_distance_m");
  need(fin(opts.max_allowed_weight_truncation_loss) &&
           opts.max_allowed_weight_truncation_loss >= 0.0,
       "invalid max_allowed_weight_truncation_loss");

  WeightTransferReport rep;
  rep.source_vertices = source_mesh.vertices.size();
  rep.target_vertices = target_mesh.vertices.size();

  SkinBinding out = source_binding;
  out.vertices.resize(target_mesh.vertices.size());

  // Validate source influences first.
  for (std::size_t i = 0; i < source_binding.vertices.size(); ++i) {
    const auto& inf = source_binding.vertices[i];
    double s = 0.0;
    for (int k = 0; k < 4; ++k) {
      need(fin(inf.weights[k]) && inf.weights[k] >= 0.0,
           "source SkinBinding contains negative/nonfinite weight");
      s += inf.weights[k];
    }
    need(std::abs(s - 1.0) <= 1e-3, "source SkinBinding vertex weights do not sum to 1");
  }

  std::optional<HighSurfaceSource> hsrc;
  std::optional<HighBvh> bvh;
  if (target_to_source_canonical.empty()) {
    HighSurfaceSource hs;
    hs.mesh = source_mesh;
    hs.vertex_regions.assign(source_vertex_regions.begin(), source_vertex_regions.end());
    validate_high_source(hs);
    hsrc = std::move(hs);
    bvh.emplace(*hsrc);
  }

  double total_dropped = 0.0;
  for (std::size_t vi = 0; vi < target_mesh.vertices.size(); ++vi) {
    if (!target_to_source_canonical.empty()) {
      Id sv = target_to_source_canonical[vi];
      need(sv < source_binding.vertices.size(),
           "target_to_source_canonical index out of bounds");
      out.vertices[vi] = source_binding.vertices[sv];
      double s = 0.0;
      for (double w : out.vertices[vi].weights)
        s += w;
      rep.max_weight_sum_deviation = std::max(rep.max_weight_sum_deviation, std::abs(s - 1.0));
      ++rep.exact_provenance_vertices;
      continue;
    }

    Vec3 p = target_mesh.vertices[vi].position;
    Vec3 n = unit_safe(target_mesh.vertices[vi].normal);
    if (len(n) < 0.5)
      n = Vec3{0.0, 1.0, 0.0};
    std::optional<character_anatomy::SemanticRegion> reg;
    if (!target_vertex_regions.empty())
      reg = target_vertex_regions[vi];

    auto hit = bvh->closest_surface(
        p, n, opts.max_correspondence_distance_m, -0.5,
        reg, opts.restrict_to_compatible_regions, *hsrc);
    if (!hit.found && opts.allow_closest_point_fallback) {
      hit = bvh->closest_surface(
          p, n, opts.max_correspondence_distance_m, -1.0, reg, opts.restrict_to_compatible_regions, *hsrc);
    }
    if (!hit.found) {
      ++rep.failed_vertices;
      if (opts.reject_on_correspondence_miss)
        fail("skin weight transfer failed correspondence within max_correspondence_distance_m");
      continue;
    }

    rep.max_correspondence_distance_m =
        std::max(rep.max_correspondence_distance_m, hit.abs_dist);
    const auto& tri = bvh->tris[hit.tri_id];
    std::map<Id, double> jw;
    for (int corner = 0; corner < 3; ++corner) {
      double bc = hit.bary[corner];
      if (bc <= 0.0)
        continue;
      const auto& inf = source_binding.vertices[tri.vid[corner]];
      for (int slot = 0; slot < 4; ++slot) {
        if (inf.weights[slot] > 0.0)
          jw[inf.joints[slot]] += bc * inf.weights[slot];
      }
    }
    std::vector<std::pair<double, Id>> sorted;
    sorted.reserve(jw.size());
    double all_sum = 0.0;
    for (auto [j, w] : jw) {
      if (w > 0.0) {
        sorted.push_back({w, j});
        all_sum += w;
      }
    }
    need(all_sum > 1e-12 && !sorted.empty(), "zero weight transferred to target vertex");
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first)
        return a.first > b.first;
      return a.second < b.second;
    });

    double kept_sum = 0.0;
    double dropped = 0.0;
    Influence dst{};
    for (std::size_t k = 0; k < sorted.size(); ++k) {
      if (k < 4) {
        dst.joints[k] = sorted[k].second;
        dst.weights[k] = sorted[k].first;
        kept_sum += sorted[k].first;
      } else {
        dropped += sorted[k].first;
      }
    }
    double dropped_frac = dropped / all_sum;
    if (dropped_frac > 1e-12) {
      ++rep.vertices_with_truncated_joints;
      rep.max_dropped_weight_per_vertex =
          std::max(rep.max_dropped_weight_per_vertex, dropped_frac);
      total_dropped += dropped_frac;
    }
    need(dropped_frac <= opts.max_allowed_weight_truncation_loss,
         "skin weight >4-joint truncation loss exceeded max_allowed_weight_truncation_loss");
    need(kept_sum > 1e-12, "kept skin weight sum degenerate");
    double final_sum = 0.0;
    for (int k = 0; k < 4; ++k) {
      dst.weights[k] /= kept_sum;
      final_sum += dst.weights[k];
    }
    rep.max_weight_sum_deviation =
        std::max(rep.max_weight_sum_deviation, std::abs(final_sum - 1.0));
    need(std::abs(final_sum - 1.0) <= opts.weight_normalization_tolerance,
         "transferred skin weights failed normalization tolerance");
    out.vertices[vi] = dst;
    ++rep.interpolated_vertices;
  }

  if (rep.interpolated_vertices > 0)
    rep.mean_dropped_weight = total_dropped / double(rep.interpolated_vertices);
  if (report_out)
    *report_out = rep;
  return out;
}

MeshMorph transfer_morph_targets(
    const Mesh& source_mesh,
    const MeshMorph& source_morph,
    const Mesh& target_mesh,
    std::span<const std::uint32_t> target_to_source_canonical,
    std::span<const character_anatomy::SemanticRegion> source_vertex_regions,
    std::span<const character_anatomy::SemanticRegion> target_vertex_regions,
    const WeightMorphTransferOptions& opts,
    MorphTransferReport* report_out) {
  need(!source_mesh.vertices.empty() && !target_mesh.vertices.empty(),
       "empty source or target mesh for morph transfer");
  need(target_to_source_canonical.empty() ||
           target_to_source_canonical.size() == target_mesh.vertices.size(),
       "target_to_source_canonical size mismatch");

  need(source_vertex_regions.empty() || source_vertex_regions.size()==source_mesh.vertices.size(),
       "source_vertex_regions size mismatch");
  need(target_vertex_regions.empty() || target_vertex_regions.size()==target_mesh.vertices.size(),
       "target_vertex_regions size mismatch");
  need(fin(opts.max_correspondence_distance_m) && opts.max_correspondence_distance_m>0.,
       "invalid max_correspondence_distance_m");
  for (const auto& tgt : source_morph.targets) {
    need(tgt.positions.empty() || tgt.positions.size() == source_mesh.vertices.size(),
         "source MorphTarget position delta count mismatch");
    need(tgt.normals.empty() || tgt.normals.size() == source_mesh.vertices.size(),
         "source MorphTarget normal delta count mismatch");
    for (Vec3 d : tgt.positions)
      need(fin(d), "nonfinite source morph position delta");
    for (Vec3 d : tgt.normals)
      need(fin(d), "nonfinite source morph normal delta");
  }

  MorphTransferReport rep;
  rep.target_count = source_morph.targets.size();
  rep.per_target.resize(source_morph.targets.size());

  // Compute or reuse correspondence once for all morph targets!
  struct CorrPt {
    bool exact{false};
    Id src_v{};
    Id src_tri{};
    std::array<double, 3> bary{};
    bool valid{false};
  };
  std::vector<CorrPt> corr(target_mesh.vertices.size());

  std::optional<HighSurfaceSource> hsrc;
  std::optional<HighBvh> bvh;
  if (target_to_source_canonical.empty()) {
    HighSurfaceSource hs;
    hs.mesh = source_mesh;
    hs.vertex_regions.assign(source_vertex_regions.begin(), source_vertex_regions.end());
    validate_high_source(hs);
    hsrc = std::move(hs);
    bvh.emplace(*hsrc);
  }

  for (std::size_t vi = 0; vi < target_mesh.vertices.size(); ++vi) {
    if (!target_to_source_canonical.empty()) {
      Id sv = target_to_source_canonical[vi];
      need(sv < source_mesh.vertices.size(), "target_to_source_canonical out of bounds");
      corr[vi] = {true, sv, 0, {1, 0, 0}, true};
    } else {
      Vec3 p = target_mesh.vertices[vi].position;
      Vec3 n = unit_safe(target_mesh.vertices[vi].normal);
      if (len(n) < 0.5)
        n = Vec3{0.0, 1.0, 0.0};
      std::optional<character_anatomy::SemanticRegion> reg;
      if (!target_vertex_regions.empty())
        reg = target_vertex_regions[vi];
      auto hit = bvh->closest_surface(
          p, n, opts.max_correspondence_distance_m, -0.5,
          reg, opts.restrict_to_compatible_regions, *hsrc);
      if (!hit.found && opts.allow_closest_point_fallback) {
        hit = bvh->closest_surface(
            p, n, opts.max_correspondence_distance_m, -1.0, reg, opts.restrict_to_compatible_regions, *hsrc);
      }
      if (!hit.found) {
        ++rep.failed_vertices;
        if (opts.reject_on_correspondence_miss)
          fail("morph target transfer failed correspondence within max_correspondence_distance_m");
        continue;
      }
      rep.max_correspondence_distance_m =
          std::max(rep.max_correspondence_distance_m, hit.abs_dist);
      corr[vi] = {false, 0, hit.tri_id, hit.bary, true};
    }
  }

  MeshMorph out = source_morph;
  out.targets.resize(source_morph.targets.size());
  for (std::size_t ti = 0; ti < source_morph.targets.size(); ++ti) {
    const auto& st = source_morph.targets[ti];
    auto& dt = out.targets[ti];
    auto& sum = rep.per_target[ti];
    sum.target_index = ti;
    sum.has_positions = !st.positions.empty();
    sum.has_normals = !st.normals.empty();

    double s_sq = 0.0, t_sq = 0.0;
    std::size_t s_nz = 0, t_nz = 0;
    if (sum.has_positions) {
      dt.positions.assign(target_mesh.vertices.size(), Vec3{});
      for (Vec3 d : st.positions) {
        double m = len(d);
        s_sq += m * m;
        sum.max_source_delta_m = std::max(sum.max_source_delta_m, m);
        if (m > 1e-8)
          ++s_nz;
      }
      for (std::size_t vi = 0; vi < target_mesh.vertices.size(); ++vi) {
        if (!corr[vi].valid)
          continue;
        Vec3 val{};
        if (corr[vi].exact) {
          val = st.positions[corr[vi].src_v];
        } else {
          const auto& tri = bvh->tris[corr[vi].src_tri];
          val = st.positions[tri.vid[0]] * corr[vi].bary[0] +
                st.positions[tri.vid[1]] * corr[vi].bary[1] +
                st.positions[tri.vid[2]] * corr[vi].bary[2];
        }
        dt.positions[vi] = val;
        double m = len(val);
        t_sq += m * m;
        sum.max_target_delta_m = std::max(sum.max_target_delta_m, m);
        if (m > 1e-8)
          ++t_nz;
      }
      sum.source_rms_pos_m = std::sqrt(s_sq / double(source_mesh.vertices.size()));
      sum.target_rms_pos_m = std::sqrt(t_sq / double(target_mesh.vertices.size()));
      double s_frac = double(s_nz) / double(source_mesh.vertices.size());
      double t_frac = double(t_nz) / double(target_mesh.vertices.size());
      sum.active_coverage_ratio = s_frac > 1e-12 ? std::min(1.5, t_frac / s_frac) : 1.0;
    }
    if (sum.has_normals) {
      dt.normals.assign(target_mesh.vertices.size(), Vec3{});
      for (std::size_t vi = 0; vi < target_mesh.vertices.size(); ++vi) {
        if (!corr[vi].valid)
          continue;
        if (corr[vi].exact) {
          dt.normals[vi] = st.normals[corr[vi].src_v];
        } else {
          const auto& tri = bvh->tris[corr[vi].src_tri];
          dt.normals[vi] = st.normals[tri.vid[0]] * corr[vi].bary[0] +
                           st.normals[tri.vid[1]] * corr[vi].bary[1] +
                           st.normals[tri.vid[2]] * corr[vi].bary[2];
        }
      }
    }
  }
  if (report_out)
    *report_out = rep;
  return out;
}

AnimatedAsset transfer_animated_asset(
    const AnimatedAsset& source_asset,
    std::size_t mesh_index,
    const Mesh& target_mesh,
    std::span<const std::uint32_t> target_to_source_canonical,
    std::span<const character_anatomy::SemanticRegion> source_vertex_regions,
    std::span<const character_anatomy::SemanticRegion> target_vertex_regions,
    const WeightMorphTransferOptions& opts,
    TransferredRigData* rig_data_out) {
  validate_asset(source_asset);
  need(mesh_index < source_asset.scene.meshes.size(), "mesh_index out of bounds");
  const Mesh& src_mesh = source_asset.scene.meshes[mesh_index];

  AnimatedAsset out = source_asset;
  out.scene.meshes[mesh_index] = target_mesh;
  out.scene.meshes[mesh_index].material = src_mesh.material;

  TransferredRigData rig_data;
  bool found_skin = false;
  for (auto& b : out.bindings) {
    if (b.mesh == mesh_index) {
      WeightTransferReport wr;
      b = transfer_skin_weights(
          src_mesh, b, target_mesh, target_to_source_canonical,
          source_vertex_regions, target_vertex_regions, opts, &wr);
      if (!found_skin) {
        rig_data.skin_binding = b;
        rig_data.weight_report = wr;
        found_skin = true;
      }
    }
  }
  for (auto& m : out.morphs) {
    if (m.mesh == mesh_index) {
      MorphTransferReport mr;
      m = transfer_morph_targets(
          src_mesh, m, target_mesh, target_to_source_canonical,
          source_vertex_regions, target_vertex_regions, opts, &mr);
      rig_data.mesh_morph = m;
      rig_data.morph_report = mr;
    }
  }

  validate_asset(out);
  if (rig_data_out)
    *rig_data_out = std::move(rig_data);
  return out;
}

std::string bake_result_to_json_string(const CharacterBakeResult& b) {
  const auto& d = b.diagnostics;
  return J{{"schema", "meshyni.character_bake.report.v1"},
           {"resolution", b.resolution},
           {"covered_texels", d.covered_texels},
           {"hit_texels", d.hit_texels},
           {"ray_hit_texels", d.ray_hit_texels},
           {"closest_fallback_texels", d.closest_fallback_texels},
           {"missed_texels", d.missed_texels},
           {"hit_rate", d.hit_rate},
           {"miss_fraction", d.miss_fraction},
           {"rms_normal_angle_deg", d.rms_normal_angle_deg},
           {"p95_normal_angle_deg", d.p95_normal_angle_deg},
           {"max_normal_angle_deg", d.max_normal_angle_deg},
           {"rms_displacement_m", d.rms_displacement_m},
           {"p95_abs_displacement_m", d.p95_abs_displacement_m},
           {"max_abs_displacement_m", d.max_abs_displacement_m},
           {"max_seam_normal_jump_deg", d.max_seam_normal_jump_deg},
           {"max_seam_albedo_jump", d.max_seam_albedo_jump},
           {"p95_seam_normal_jump_deg",d.p95_seam_normal_jump_deg},{"max_seam_source_normal_jump_deg",d.max_seam_source_normal_jump_deg},
           {"max_seam_jump_residual_deg",d.max_seam_jump_residual_deg},
           {"sampled_seam_pairs",d.sampled_seam_pairs},{"unresolved_seam_pairs",d.unresolved_seam_pairs},
           {"max_seam_sample_radius_m",d.max_seam_sample_radius_m},
           {"albedo_has_baked_lighting_warning", d.albedo_has_baked_lighting_warning},
           {"warnings", d.warnings},
           {"limitations", d.limitations}}
      .dump();
}

std::string bake_character_document(std::string_view input) {
  need(input.size() <= 32u * 1024u * 1024u, "character-bake JSON exceeds 32 MiB");
  auto j = J::parse(input.begin(), input.end(), [](int depth, J::parse_event_t, J&) {
    need(depth <= 36, "character-bake JSON too deeply nested");
    return true;
  });
  need(j.is_object() && j.at("schema") == "meshyni.character_bake.v1",
       "unsupported character bake schema");

  character_anatomy::Proportions low_p, high_p;
  if (j.contains("low_proportions"))
    low_p = character_anatomy::proportions_from_json_string(j.at("low_proportions").dump());
  if (j.contains("high_proportions"))
    high_p = character_anatomy::proportions_from_json_string(j.at("high_proportions").dump());
  else {
    high_p = low_p;
    high_p.resolution = 2;
  }

  character_topology::UvUnwrapOptions uv_opts;
  uv_opts.resolution = j.value("uv_resolution", 1024u);

  BakeOptions bopts;
  bopts.resolution = j.value("bake_resolution", 512u);
  bopts.max_cage_distance_m = j.value("max_cage_distance_m", bopts.max_cage_distance_m);
  bopts.gutter_dilation_px = j.value("gutter_dilation_px", bopts.gutter_dilation_px);
  bopts.max_allowed_miss_fraction =
      j.value("max_allowed_miss_fraction", bopts.max_allowed_miss_fraction);

  auto low_ch = character_anatomy::build_character(low_p);
  auto low_asset = character_topology::unwrap_character_uvs(low_ch, uv_opts);

  auto high_ch = character_anatomy::build_character(high_p);
  HighSurfaceSource high_src;
  high_src.mesh = high_ch.skin;
  high_src.vertex_regions = high_ch.vertex_regions;
  high_src.triangle_regions = high_ch.triangle_regions;
  high_src.has_baked_scene_lighting = j.value("has_baked_scene_lighting", false);
  high_src.treat_color_as_geometry = j.value("treat_color_as_geometry", false);

  if (j.contains("sculpt_displacement_m")) {
    double bump_m = j.at("sculpt_displacement_m").get<double>();
    need(fin(bump_m) && std::abs(bump_m) <= 0.05, "sculpt_displacement_m out of range");
    for (std::size_t i = 0; i < high_src.mesh.vertices.size(); ++i) {
      if (high_src.vertex_regions[i] == character_anatomy::SemanticRegion::TorsoUpper) {
        Vec3 pos = high_src.mesh.vertices[i].position;
        double w = std::exp(-((pos.x * pos.x) / 0.008 + ((pos.y - 1.25) * (pos.y - 1.25)) / 0.008));
        Vec3 n = unit_safe(high_src.mesh.vertices[i].normal);
        high_src.mesh.vertices[i].position = pos + n * (bump_m * w);
      }
    }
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
    for (auto& v : high_src.mesh.vertices)
      v.normal = unit_safe(v.normal);
  }
  if (j.value("synthetic_vertex_albedo", true)) {
    high_src.has_explicit_albedo_source = true;
    high_src.has_explicit_roughness_source = true;
    high_src.vertex_albedo_linear.resize(high_src.mesh.vertices.size());
    high_src.vertex_roughness.resize(high_src.mesh.vertices.size());
    for (std::size_t i = 0; i < high_src.mesh.vertices.size(); ++i) {
      auto reg = high_src.vertex_regions[i];
      if (reg == character_anatomy::SemanticRegion::LipUpper ||
          reg == character_anatomy::SemanticRegion::LipLower) {
        high_src.vertex_albedo_linear[i] = {0.42, 0.16, 0.15};
        high_src.vertex_roughness[i] = 0.34;
      } else if (character_anatomy::is_head_region(reg)) {
        high_src.vertex_albedo_linear[i] = {0.56, 0.38, 0.30};
        high_src.vertex_roughness[i] = 0.48;
      } else {
        high_src.vertex_albedo_linear[i] = {0.52, 0.35, 0.28};
        high_src.vertex_roughness[i] = 0.58;
      }
    }
  }

  auto baked = bake_character_maps(low_asset, high_src, bopts);
  return bake_result_to_json_string(baked);
}

} // namespace meshyni::character_bake
