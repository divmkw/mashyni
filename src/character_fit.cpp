#include "meshyni/character_fit.hpp"
#include "meshyni/geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace meshyni::character_fit {
namespace {

using namespace meshyni::character_anatomy;
using J = nlohmann::json;

[[noreturn]] void fail(const char* msg) { throw std::invalid_argument(msg); }
void req(bool ok, const char* msg) {
  if (!ok)
    fail(msg);
}

bool valid(double x) { return std::isfinite(x) && std::abs(x) <= 1.e9; }
bool valid(Vec2 v) { return valid(v.x) && valid(v.y); }
bool valid(Vec3 v) { return valid(v.x) && valid(v.y) && valid(v.z); }

double len(Vec3 v) { return std::hypot(v.x, v.y, v.z); }
Vec3 unit(Vec3 v) {
  double l = len(v);
  req(l > 1e-12, "character_fit: degenerate vector");
  return v * (1.0 / l);
}

double quantile(std::vector<double> xs, double q) {
  req(!xs.empty(), "character_fit: empty sample quantile");
  std::sort(xs.begin(), xs.end());
  double t = double(xs.size() - 1) * q;
  auto i = static_cast<std::size_t>(t);
  auto j = std::min(i + 1, xs.size() - 1);
  return xs[i] + (xs[j] - xs[i]) * (t - double(i));
}

struct PropField {
  const char* name;
  double min_val;
  double max_val;
  double fd_eps;
  double (*get)(const Proportions&);
  void (*set)(Proportions&, double);
};

#define MESHYNI_PROP_FIELD(FIELD, MINV, MAXV, EPS) \
  {#FIELD, MINV, MAXV, EPS, [](const Proportions& p) { return p.FIELD; }, \
   [](Proportions& p, double v) { p.FIELD = v; }}
#define MESHYNI_ASYM_FIELD(FIELD, MINV, MAXV, EPS) \
  {"asymmetry." #FIELD, MINV, MAXV, EPS, \
   [](const Proportions& p) { return p.asymmetry.FIELD; }, \
   [](Proportions& p, double v) { p.asymmetry.FIELD = v; }}

constexpr std::array<PropField, 22> kPropFields{{
    MESHYNI_PROP_FIELD(stature_m, 1.30, 2.15, 0.004),
    MESHYNI_PROP_FIELD(head_to_body_ratio, 0.85, 1.20, 0.002),
    MESHYNI_PROP_FIELD(shoulder_width, 0.80, 1.25, 0.002),
    MESHYNI_PROP_FIELD(chest_depth, 0.80, 1.25, 0.002),
    MESHYNI_PROP_FIELD(waist_width, 0.75, 1.30, 0.002),
    MESHYNI_PROP_FIELD(hip_width, 0.80, 1.25, 0.002),
    MESHYNI_PROP_FIELD(arm_length, 0.85, 1.15, 0.002),
    MESHYNI_PROP_FIELD(arm_muscularity, 0.75, 1.35, 0.003),
    MESHYNI_PROP_FIELD(leg_length, 0.85, 1.15, 0.002),
    MESHYNI_PROP_FIELD(leg_muscularity, 0.75, 1.35, 0.003),
    MESHYNI_PROP_FIELD(hand_scale, 0.85, 1.15, 0.002),
    MESHYNI_PROP_FIELD(foot_scale, 0.85, 1.15, 0.002),
    MESHYNI_PROP_FIELD(spine_lordosis, 0.70, 1.30, 0.003),
    MESHYNI_PROP_FIELD(head_width, 0.88, 1.12, 0.002),
    MESHYNI_PROP_FIELD(nose_projection, 0.75, 1.25, 0.003),
    MESHYNI_PROP_FIELD(ear_relief, 0.70, 1.30, 0.003),
    MESHYNI_PROP_FIELD(neck_width, 0.80, 1.20, 0.002),
    MESHYNI_ASYM_FIELD(shoulder_tilt_m, -0.015, 0.015, 0.0005),
    MESHYNI_ASYM_FIELD(nose_lateral_m, -0.004, 0.004, 0.0002),
    MESHYNI_ASYM_FIELD(brow_asymmetry_m, -0.004, 0.004, 0.0002),
    MESHYNI_ASYM_FIELD(cheek_asymmetry_m, -0.005, 0.005, 0.0002),
    MESHYNI_ASYM_FIELD(hip_shift_m, -0.012, 0.012, 0.0004),
}};

#undef MESHYNI_PROP_FIELD
#undef MESHYNI_ASYM_FIELD

const PropField& find_prop_field(std::string_view name) {
  for (const auto& f : kPropFields) {
    if (name == f.name)
      return f;
  }
  throw std::invalid_argument(std::string("character_fit: unknown proportion parameter: ") +
                              std::string(name));
}

struct CameraFrame {
  ref::CalibratedCamera c;
  Vec3 r, u, f;
};

CameraFrame make_frame(const ref::CalibratedCamera& c) {
  (void)ref::project(c, c.pose.target);
  Vec3 f = unit(c.pose.target - c.pose.position);
  Vec3 r = unit(cross(f, unit(c.pose.up)));
  Vec3 u = unit(cross(r, f));
  return {c, r, u, f};
}

double compute_bbox_diagonal_m(const std::vector<Vec3>& pts) {
  if (pts.empty())
    return 0.0;
  Vec3 lo = pts[0], hi = pts[0];
  for (const auto& p : pts) {
    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
  }
  return len(hi - lo);
}

double compute_bbox_diagonal_px(const CameraFrame& cf, const std::vector<Vec3>& pts) {
  if (pts.empty())
    return 0.0;
  Vec3 lo = pts[0], hi = pts[0];
  for (const auto& p : pts) {
    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
  }
  Vec3 center = (lo + hi) * 0.5;
  double diag_m = len(hi - lo);
  Vec3 p0 = center - cf.r * (0.5 * diag_m);
  Vec3 p1 = center + cf.r * (0.5 * diag_m);
  auto q0 = ref::project(cf.c, p0);
  auto q1 = ref::project(cf.c, p1);
  if (q0 && q1)
    return std::hypot(q1->pixel.x - q0->pixel.x, q1->pixel.y - q0->pixel.y);
  if (cf.c.projection == ref::Projection::orthographic)
    return cf.c.fx * diag_m;
  double depth = std::max(0.1, dot(center - cf.c.pose.position, cf.f));
  return cf.c.fx * diag_m / depth;
}

std::optional<double> transverse_error_mm(const CameraFrame& cf,
                                          Vec3 world_pos,
                                          Vec2 target_px,
                                          Vec2 contour_normal) {
  auto proj = ref::project(cf.c, world_pos);
  if (!proj)
    return std::nullopt;
  double ex = proj->pixel.x - target_px.x;
  double ey = proj->pixel.y - target_px.y;
  double k = (cf.c.projection == ref::Projection::perspective) ? proj->depth_m : 1.0;
  double cn_len = std::hypot(contour_normal.x, contour_normal.y);
  if (cn_len > 0.0) {
    double nx = contour_normal.x / cn_len;
    double ny = contour_normal.y / cn_len;
    double signed_px = ex * nx + ey * ny;
    double mm_per_px = 1000.0 * k * std::hypot(nx / cf.c.fx, ny / cf.c.fy);
    return std::abs(signed_px) * mm_per_px;
  }
  return 1000.0 * k * std::hypot(ex / cf.c.fx, ey / cf.c.fy);
}

// Wrapper around P3.6 facefit::reconstruct that respects facefit's 2M (k * base.size()) cap
// even at resolution=2 with many parameters by restricting solve arrays to active vertices.
facefit::Fit solve_via_facefit(const std::vector<Vec3>& base,
                               const std::vector<facefit::Channel>& channels,
                               const std::vector<facefit::View>& views,
                               const std::vector<facefit::Annotation>& obs,
                               const facefit::Options& opts,
                               const std::vector<facefit::SilhouetteTerm>& masks) {
  const std::size_t k = channels.size();
  if (base.size() <= 100000 && k * base.size() <= 2000000) {
    return facefit::reconstruct(base, channels, views, obs, opts, masks);
  }
  // Compact only vertices referenced by annotations or silhouette terms.
  std::vector<std::size_t> active;
  std::unordered_map<std::size_t, std::size_t> remap;
  auto reg = [&](std::size_t vid) -> std::size_t {
    req(vid < base.size(), "character_fit: vertex index out of range");
    auto [it, inserted] = remap.emplace(vid, active.size());
    if (inserted)
      active.push_back(vid);
    return it->second;
  };
  std::vector<facefit::Annotation> c_obs = obs;
  for (auto& a : c_obs)
    a.vertex = reg(a.vertex);
  std::vector<facefit::SilhouetteTerm> c_masks = masks;
  for (auto& m : c_masks) {
    for (auto& vid : m.contour_vertices)
      vid = reg(vid);
  }
  if (active.empty()) {
    reg(0);
  }
  std::vector<Vec3> c_base;
  c_base.reserve(active.size());
  for (std::size_t vid : active)
    c_base.push_back(base[vid]);
  std::vector<facefit::Channel> c_ch(k);
  for (std::size_t i = 0; i < k; ++i) {
    c_ch[i] = channels[i];
    c_ch[i].delta_m.resize(active.size());
    for (std::size_t j = 0; j < active.size(); ++j)
      c_ch[i].delta_m[j] = channels[i].delta_m[active[j]];
  }
  auto res = facefit::reconstruct(c_base, c_ch, views, c_obs, opts, c_masks);
  res.positions = base;
  for (std::size_t j = 0; j < base.size(); ++j) {
    for (std::size_t i = 0; i < k; ++i)
      res.positions[j] = res.positions[j] + channels[i].delta_m[j] * res.coefficients[i];
  }
  return res;
}

double seg_dist2(Vec3 p, Vec3 a, Vec3 b) {
  Vec3 ab = b - a;
  double d2 = dot(ab, ab);
  double t = d2 > 0.0 ? std::clamp(dot(p - a, ab) / d2, 0.0, 1.0) : 0.0;
  Vec3 q = p - (a + ab * t);
  return dot(q, q);
}

double tri_dist2(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  Vec3 ab = b - a, ac = c - a, n = cross(ab, ac);
  double nn = dot(n, n);
  if (nn > 1e-28) {
    Vec3 d = p - a;
    double u = dot(cross(d, ac), n) / nn;
    double v = dot(cross(ab, d), n) / nn;
    if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
      double h = dot(d, n);
      return (h * h) / nn;
    }
  }
  return std::min({seg_dist2(p, a, b), seg_dist2(p, b, c), seg_dist2(p, c, a)});
}

struct SpatialTriGrid {
  struct Key {
    int x, y, z;
    bool operator==(const Key& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept {
      std::size_t h = static_cast<std::size_t>(k.x) * 73856093u;
      h ^= static_cast<std::size_t>(k.y) * 19349663u;
      h ^= static_cast<std::size_t>(k.z) * 83492791u;
      return h;
    }
  };
  const Mesh& mesh;
  double cell_size{};
  std::unordered_map<Key, std::vector<std::size_t>, KeyHash> cells;
  std::vector<std::size_t> stamps;
  std::vector<std::size_t> large_faces;
  std::size_t cur_stamp{1};

  explicit SpatialTriGrid(const Mesh& m) : mesh(m) {
    req(m.indices.size() % 3 == 0 && !m.indices.empty(),
        "character_fit: invalid ground-truth mesh for surface distance");
    Vec3 lo = m.vertices.at(0).position, hi = lo;
    for (const auto& v : m.vertices) {
      req(valid(v.position), "character_fit: invalid ground-truth mesh vertex");
      lo = {std::min(lo.x, v.position.x), std::min(lo.y, v.position.y),
            std::min(lo.z, v.position.z)};
      hi = {std::max(hi.x, v.position.x), std::max(hi.y, v.position.y),
            std::max(hi.z, v.position.z)};
    }
    double diag = len(hi - lo);
    cell_size = std::max(diag / 48.0, 0.02);
    const std::size_t nt = m.indices.size() / 3;
    for(auto id:m.indices) req(id<m.vertices.size(),"character_fit: invalid synthetic surface index");
    stamps.assign(nt, 0);
    for (std::size_t t = 0; t < nt; ++t) {
      Vec3 a = m.vertices[m.indices[3 * t]].position;
      Vec3 b = m.vertices[m.indices[3 * t + 1]].position;
      Vec3 c = m.vertices[m.indices[3 * t + 2]].position;
      Vec3 tlo{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
      Vec3 thi{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
      int x0 = int(std::floor(tlo.x / cell_size)), x1 = int(std::floor(thi.x / cell_size));
      int y0 = int(std::floor(tlo.y / cell_size)), y1 = int(std::floor(thi.y / cell_size));
      int z0 = int(std::floor(tlo.z / cell_size)), z1 = int(std::floor(thi.z / cell_size));
      // Bound cell span per triangle to avoid blow-up on huge degenerate triangles.
      if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 512) {
        // AABB spans too many cells. Checking it once per query is exact;
        // indexing only the centroid could silently miss the closest face.
        large_faces.push_back(t);
        continue;
      }
      for (int z = z0; z <= z1; ++z)
        for (int y = y0; y <= y1; ++y)
          for (int x = x0; x <= x1; ++x)
            cells[{x, y, z}].push_back(t);
    }
  }

  double distance_mm(Vec3 q, double seed_d2) {
    double best_d2 = seed_d2;
    int cx = int(std::floor(q.x / cell_size));
    int cy = int(std::floor(q.y / cell_size));
    int cz = int(std::floor(q.z / cell_size));
    const std::size_t stamp = cur_stamp++;
    auto visit=[&](std::size_t t){
      Vec3 a=mesh.vertices[mesh.indices[3*t]].position;
      Vec3 b=mesh.vertices[mesh.indices[3*t+1]].position;
      Vec3 c=mesh.vertices[mesh.indices[3*t+2]].position;
      best_d2=std::min(best_d2,tri_dist2(q,a,b,c));
    };
    for(auto t:large_faces) visit(t);
    bool certified=false;
    int max_r=12; // fall back exactly instead of scanning a large empty cube
    for (int r = 0; r <= max_r; ++r) {
      double min_possible = (r <= 1) ? 0.0 : double(r - 1) * cell_size;
      if (min_possible * min_possible >= best_d2) { certified=true; break; }
      for (int z = cz - r; z <= cz + r; ++z) {
        for (int y = cy - r; y <= cy + r; ++y) {
          for (int x = cx - r; x <= cx + r; ++x) {
            if (r > 0 && std::abs(x - cx) < r && std::abs(y - cy) < r && std::abs(z - cz) < r)
              continue;
            auto it = cells.find({x, y, z});
            if (it == cells.end())
              continue;
            for (std::size_t t : it->second) {
              if (stamps[t] == stamp)
                continue;
              stamps[t] = stamp;
              Vec3 a = mesh.vertices[mesh.indices[3 * t]].position;
              Vec3 b = mesh.vertices[mesh.indices[3 * t + 1]].position;
              Vec3 c = mesh.vertices[mesh.indices[3 * t + 2]].position;
              best_d2 = std::min(best_d2, tri_dist2(q, a, b, c));
            }
          }
        }
      }
    }
    if (!certified) {
      for (std::size_t t = 0; t < stamps.size(); ++t) {
        Vec3 a = mesh.vertices[mesh.indices[3 * t]].position;
        Vec3 b = mesh.vertices[mesh.indices[3 * t + 1]].position;
        Vec3 c = mesh.vertices[mesh.indices[3 * t + 2]].position;
        best_d2 = std::min(best_d2, tri_dist2(q, a, b, c));
      }
    }
    return 1000.0 * std::sqrt(best_d2);
  }
};

std::vector<RegionReport> compute_region_observability(
    const CharacterMesh& cm,
    const std::vector<CameraFrame>& frames,
    const std::vector<facefit::View>& fviews,
    const std::vector<facefit::Annotation>& fobs,
    const std::vector<facefit::SilhouetteTerm>& masks,
    const std::vector<std::optional<double>>& obs_errors_px,
    const std::vector<CameraCalibrationMeta>& calibs,
    const std::vector<double>& view_bbox_px,
    bool bilateral_symmetry_prior) {
  std::vector<RegionReport> reports(semantic_region_count);
  std::array<std::vector<std::size_t>, semantic_region_count> verts_by_reg;
  for (std::size_t i = 0; i < cm.vertex_regions.size(); ++i)
    verts_by_reg[static_cast<std::size_t>(cm.vertex_regions[i])].push_back(i);

  // Build per-region Jacobian sensitivity proxy (projected angular baseline diversity & sensitivity)
  // over training views ONLY.
  struct ViewDirectionSet {
    std::vector<std::size_t> view_indices;
    void add(std::size_t v) {
      if (std::find(view_indices.begin(), view_indices.end(), v) == view_indices.end())
        view_indices.push_back(v);
    }
    std::size_t distinct_ray_count(const std::vector<CameraFrame>& fs) const {
      std::vector<std::size_t> kept;
      for (std::size_t vi : view_indices) {
        bool novel = true;
        for (std::size_t ki : kept) {
          bool same_dir = std::abs(dot(fs[vi].f, fs[ki].f)) > 0.985;
          bool ortho = (fs[vi].c.projection == ref::Projection::orthographic &&
                        fs[ki].c.projection == ref::Projection::orthographic);
          bool same_pos = len(fs[vi].c.pose.position - fs[ki].c.pose.position) < 1e-4;
          if (same_dir && (ortho || same_pos)) {
            novel = false;
            break;
          }
        }
        if (novel)
          kept.push_back(vi);
      }
      return kept.size();
    }
  };
  std::array<ViewDirectionSet, semantic_region_count> train_obs_views;
  std::array<std::vector<double>, semantic_region_count> held_px, held_bbox, held_mm;

  for (std::size_t ai = 0; ai < fobs.size(); ++ai) {
    const auto& a = fobs[ai];
    auto reg_idx = static_cast<std::size_t>(cm.vertex_regions[a.vertex]);
    auto& rep = reports[reg_idx];
    if (!fviews[a.view].held_out) {
      if (a.visibility == facefit::Visibility::occluded) {
        ++rep.training_occluded_landmarks;
      } else if (a.visibility == facefit::Visibility::uncertain) {
        ++rep.training_uncertain_landmarks;
        if (a.weight > 0.0) {
          train_obs_views[reg_idx].add(a.view);
          rep.jacobian_sensitivity_norm += a.weight * frames[a.view].c.fx;
        }
      } else {
        ++rep.training_visible_landmarks;
        if (a.weight > 0.0) {
          train_obs_views[reg_idx].add(a.view);
          rep.jacobian_sensitivity_norm += a.weight * frames[a.view].c.fx;
        }
      }
    } else if (a.visibility != facefit::Visibility::occluded && a.weight > 0.0 &&
               obs_errors_px[ai].has_value()) {
      ++rep.held_out_scored;
      double epx = *obs_errors_px[ai];
      held_px[reg_idx].push_back(epx);
      if (view_bbox_px[a.view] > 1e-9)
        held_bbox[reg_idx].push_back(epx / view_bbox_px[a.view]);
      if (calibs[a.view].kind == CalibrationKind::MetricCalibrated) {
        if (auto mm = transverse_error_mm(frames[a.view], cm.skin.vertices[a.vertex].position,
                                          a.pixel, a.contour_normal)) {
          held_mm[reg_idx].push_back(*mm);
        }
      }
    }
  }

  for (const auto& m : masks) {
    if (fviews[m.view].held_out)
      continue;
    for (std::size_t vid : m.contour_vertices) {
      auto reg_idx = static_cast<std::size_t>(cm.vertex_regions[vid]);
      ++reports[reg_idx].training_silhouette_support;
      train_obs_views[reg_idx].add(m.view);
      reports[reg_idx].jacobian_sensitivity_norm += m.weight * 0.25 * frames[m.view].c.fx;
    }
  }

  // First pass: direct training observability per region.
  for (std::size_t ri = 0; ri < semantic_region_count; ++ri) {
    auto reg = static_cast<SemanticRegion>(ri);
    auto& rep = reports[ri];
    rep.region = reg;
    rep.region_name = std::string(region_name(reg));
    std::size_t distinct_views = train_obs_views[ri].distinct_ray_count(frames);
    rep.distinct_training_views_covering = distinct_views;

    if (rep.training_visible_landmarks > 0 && distinct_views >= 2 &&
        rep.jacobian_sensitivity_norm > 1e-6) {
      rep.confidence = ConfidenceLevel::High;
      rep.unobserved_hidden_anatomy = false;
      rep.inferred_from_prior_only = false;
      rep.observability_note =
          "triangulated multiview training landmarks with multi-ray observability";
    } else if (rep.training_visible_landmarks > 0 || rep.training_uncertain_landmarks > 0 ||
               rep.training_silhouette_support > 0) {
      rep.confidence = ConfidenceLevel::Medium;
      rep.unobserved_hidden_anatomy = false;
      rep.inferred_from_prior_only = false;
      if (rep.training_visible_landmarks > 0 && distinct_views == 1) {
        rep.observability_note =
            "single-view landmark observation; viewing-ray depth remains partially ambiguous";
      } else if (rep.training_silhouette_support > 0 && rep.training_visible_landmarks == 0) {
        rep.observability_note = "silhouette contour constraint only; interior surface inferred";
      } else {
        rep.observability_note = "uncertain/partial training observation";
      }
    } else {
      rep.confidence = ConfidenceLevel::Unobserved;
      rep.unobserved_hidden_anatomy = true;
      rep.inferred_from_prior_only = true;
      rep.observability_note =
          "occluded/unobserved in training views; geometry reflects neutral anatomical prior only "
          "(no photo ground truth)";
    }

    if (!held_px[ri].empty()) {
      rep.held_out_median_px = quantile(held_px[ri], 0.5);
      rep.held_out_p95_px = quantile(held_px[ri], 0.95);
    }
    if (!held_bbox[ri].empty()) {
      rep.held_out_median_bbox_fraction = quantile(held_bbox[ri], 0.5);
      rep.held_out_p95_bbox_fraction = quantile(held_bbox[ri], 0.95);
    }
    if (!held_mm[ri].empty()) {
      rep.held_out_median_mm = quantile(held_mm[ri], 0.5);
      rep.held_out_p95_mm = quantile(held_mm[ri], 0.95);
    }
  }

  // Second pass: bilateral contralateral symmetry labeling for unobserved paired regions.
  if (bilateral_symmetry_prior) {
    for (std::size_t ri = 0; ri < semantic_region_count; ++ri) {
      auto& rep = reports[ri];
      if (rep.confidence != ConfidenceLevel::Unobserved)
        continue;
      auto mir = mirrored_region(rep.region);
      if (!mir || *mir == rep.region)
        continue;
      const auto& opp = reports[static_cast<std::size_t>(*mir)];
      if (opp.confidence == ConfidenceLevel::High || opp.confidence == ConfidenceLevel::Medium) {
        rep.confidence = ConfidenceLevel::Low;
        rep.unobserved_hidden_anatomy = true;
        rep.inferred_from_prior_only = true;
        rep.observability_note =
            "directly unobserved; inferred via bilateral symmetry prior from " + opp.region_name +
            " (no direct photo ground truth)";
      }
    }
  }

  return reports;
}

} // namespace

std::string_view confidence_name(ConfidenceLevel c) noexcept {
  switch (c) {
  case ConfidenceLevel::Unobserved:
    return "unobserved";
  case ConfidenceLevel::Low:
    return "low";
  case ConfidenceLevel::Medium:
    return "medium";
  case ConfidenceLevel::High:
    return "high";
  }
  return "unobserved";
}

std::string_view calibration_name(CalibrationKind k) noexcept {
  switch (k) {
  case CalibrationKind::MetricCalibrated:
    return "metric_calibrated";
  case CalibrationKind::WeakPerspective:
    return "weak_perspective";
  case CalibrationKind::Uncalibrated:
    return "uncalibrated";
  }
  return "uncalibrated";
}

std::vector<ParameterSpec> default_body_parameters() {
  return {{"stature_m"},     {"shoulder_width"},  {"chest_depth"},
          {"waist_width"},   {"hip_width"},       {"arm_length"},
          {"leg_length"},    {"arm_muscularity"}, {"leg_muscularity"},
          {"head_to_body_ratio"}};
}

std::vector<ParameterSpec> default_head_parameters() {
  return {{"head_width"}, {"nose_projection"}, {"ear_relief"}, {"neck_width"}};
}

std::vector<ParameterSpec> default_full_parameters() {
  auto out = default_body_parameters();
  auto head = default_head_parameters();
  out.insert(out.end(), head.begin(), head.end());
  out.push_back({"hand_scale"});
  out.push_back({"foot_scale"});
  out.push_back({"spine_lordosis"});
  return out;
}

std::vector<std::size_t> suggest_silhouette_support_vertices(const CharacterMesh& cm,
                                                             const ref::CalibratedCamera& cam,
                                                             double grazing_band_abs_dot,
                                                             std::size_t max_vertices) {
  req(grazing_band_abs_dot > 0.0 && grazing_band_abs_dot <= 1.0 && max_vertices >= 4 &&
          max_vertices <= 4096,
      "character_fit: invalid silhouette support selection bounds");
  auto cf = make_frame(cam);
  // Grazing normals alone also select eyelids, inside ears and the hidden
  // side of the far arm. Their residual pulls these points out to the mask
  // boundary, distorting the shape. Accept only current projected silhouette
  // pixels (rasterized from *this* mesh, never from a held-out annotation).
  const auto mask=ref::rasterize_silhouette(cm.skin,cam);
  struct Cand { double score; std::size_t vid; };
  std::map<std::pair<int,int>,Cand> pixels;
  for(std::size_t i=0;i<cm.skin.vertices.size();++i) {
    const auto& v=cm.skin.vertices[i];
    Vec3 ray=cam.projection==ref::Projection::perspective
        ? unit(cam.pose.position-v.position) : cf.f * -1.;
    double d=std::abs(dot(v.normal,ray)); if(d>grazing_band_abs_dot) continue;
    auto proj=ref::project(cam,v.position); if(!proj)continue;
    int x=int(std::floor(proj->pixel.x)),y=int(std::floor(proj->pixel.y));
    if(x<1 || y<1 || x>=mask.width-1 || y>=mask.height-1) continue;
    bool in=false,outside=false;
    for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
      bool solid=mask.pixels[std::size_t(y+dy)*mask.width+x+dx]!=0;
      in|=solid; outside|=!solid;
    }
    if(!(in && outside))continue;
    const auto key=std::pair{y,x};
    auto it=pixels.find(key);
    if(it==pixels.end() || d<it->second.score) pixels[key]={d,i};
  }
  std::vector<std::size_t> candidates;
  candidates.reserve(pixels.size());
  for(const auto& [_,v]:pixels)candidates.push_back(v.vid);
  std::vector<std::size_t> out;
  const auto count=std::min(max_vertices,candidates.size());
  out.reserve(count);
  for(std::size_t i=0;i<count;++i)
    out.push_back(candidates[i*candidates.size()/count]);
  std::sort(out.begin(), out.end());
  return out;
}

FitResult fit_character(const FitRequest& request) {
  req(request.views.size() >= 2 && request.views.size() <= 64,
      "character_fit: require 2 to 64 views");
  req(request.options.huber_px > 0.0 && valid(request.options.huber_px) &&
          request.options.max_inner_iterations > 0 &&
          request.options.max_inner_iterations <= 128 &&
          request.options.outer_iterations >= 1 &&
          request.options.outer_iterations <= 6,
      "character_fit: invalid optimizer settings");
  req(request.options.local_region_prior_strength >= 0.0 &&
          request.options.local_region_max_offset_m > 0.0 &&
          request.options.local_region_max_offset_m <= 0.10,
      "character_fit: invalid local refinement options");

  FitResult result;
  result.reference_color_isolated = true;

  // Enforce strict color/geometry separation and record reference appearance hygiene.
  for (const auto& v : request.views) {
    req(!v.name.empty(), "character_fit: empty view name");
    req(!v.appearance.treat_color_as_geometry,
        "character_fit: reference pixel color cannot be used or projected as geometry");
    if (v.appearance.has_reference_color) {
      if (v.appearance.has_baked_scene_lighting) {
        result.hygiene_warnings.push_back(
            "view '" + v.name +
            "': reference appearance carries baked scene lighting/highlights; kept isolated from "
            "geometry and flagged for albedo de-lighting");
      } else if (!v.appearance.de_lighted) {
        result.hygiene_warnings.push_back(
            "view '" + v.name +
            "': reference appearance not marked de-lighted; excluded from albedo synthesis");
      }
    }
    if (v.calibration.kind != CalibrationKind::MetricCalibrated) {
      result.hygiene_warnings.push_back(
          "view '" + v.name + "': calibration is " +
          std::string(calibration_name(v.calibration.kind)) +
          " (metric mm residuals withheld; scale ambiguity remains)");
    }
  }

  Proportions props = request.initial_proportions;
  CharacterMesh base_char = build_character(props);

  // Resolve views (estimating weak cameras from disjoint pose anchors where requested).
  std::vector<facefit::View> fviews(request.views.size());
  std::vector<std::string> camera_methods(request.views.size());
  std::vector<CameraCalibrationMeta> calibs(request.views.size());
  std::vector<std::set<std::size_t>> anchors_used(request.views.size());

  for (std::size_t vi = 0; vi < request.views.size(); ++vi) {
    const auto& src = request.views[vi];
    calibs[vi] = src.calibration;
    fviews[vi].name = src.name;
    fviews[vi].held_out = src.held_out;
    fviews[vi].normalization_px = src.calibration.normalization_px;
    if (src.weak_seed) {
      req(!src.pose_anchors.empty(),
          "character_fit: weak_seed requires disjoint pose_anchors");
      req(src.calibration.kind != CalibrationKind::MetricCalibrated,
          "character_fit: weak perspective camera estimate cannot claim MetricCalibrated scale");
      auto est = facefit::estimate_weak_camera(
          src.camera.width, src.camera.height, src.pose_anchors, *src.weak_seed,
          facefit::Options{request.options.huber_px, request.options.max_inner_iterations});
      fviews[vi].camera = est.camera;
      camera_methods[vi] = "weak_orthographic_pose_estimate";
      for (const auto& pa : src.pose_anchors) {
        for (std::size_t k = 0; k < base_char.skin.vertices.size(); ++k) {
          if (len(base_char.skin.vertices[k].position - pa.point_m) < 1e-12)
            anchors_used[vi].insert(k);
        }
      }
    } else {
      fviews[vi].camera = src.camera;
      camera_methods[vi] = "supplied_calibrated";
    }
  }

  // Resolve LandmarkAnnotations (by named semantic landmark or explicit vertex index).
  std::vector<facefit::Annotation> fobs;
  fobs.reserve(request.annotations.size());
  for (const auto& ann : request.annotations) {
    req(ann.view_index < request.views.size(), "character_fit: annotation view out of range");
    std::size_t vid = ann.vertex_index;
    if (!ann.landmark_name.empty()) {
      auto it = base_char.landmarks.find(ann.landmark_name);
      req(it != base_char.landmarks.end(),
          ("character_fit: unknown landmark name: " + ann.landmark_name).c_str());
      vid = it->second.vertex_index;
    }
    req(vid < base_char.skin.vertices.size(), "character_fit: annotation vertex out of range");
    req(!anchors_used[ann.view_index].contains(vid),
        "character_fit: pose anchor vertex cannot be scored again in the same view");
    facefit::Annotation fa;
    fa.vertex = vid;
    fa.view = ann.view_index;
    fa.pixel = ann.pixel;
    fa.weight = ann.weight;
    fa.visibility = ann.visibility;
    fa.contour_normal = ann.contour_normal;
    fa.feature = std::string(region_name(base_char.vertex_regions[vid]));
    fobs.push_back(std::move(fa));
  }

  // Optional global rigid similarity pre-fit (fixed orientation, metric landmarks).
  result.global_similarity = ref::Similarity{1.0, {}};
  if (request.options.fit_global_similarity) {
    std::vector<ref::CalibratedCamera> cams;
    for (const auto& fv : fviews)
      cams.push_back(fv.camera);
    std::vector<Vec3> pts(base_char.skin.vertices.size());
    for (std::size_t i = 0; i < pts.size(); ++i)
      pts[i] = base_char.skin.vertices[i].position;
    std::vector<ref::Observation> sim_obs;
    for (const auto& fa : fobs) {
      if (fa.visibility == facefit::Visibility::occluded || fa.weight == 0.0)
        continue;
      if (std::hypot(fa.contour_normal.x, fa.contour_normal.y) > 0.0)
        continue;
      sim_obs.push_back({fa.vertex, fa.view, fa.pixel, fa.weight, fviews[fa.view].held_out});
    }
    if (!sim_obs.empty()) {
      auto sim_res = ref::fit_similarity(pts, cams, sim_obs);
      result.global_similarity = sim_res.transform;
    }
  }

  // Resolve active proportion parameters.
  std::vector<ParameterSpec> active_specs =
      request.active_parameters.empty() && request.custom_channels.empty()
          ? default_body_parameters()
          : request.active_parameters;
  std::set<std::string> seen_param_names;
  std::vector<const PropField*> active_fields;
  for (const auto& ps : active_specs) {
    req(seen_param_names.insert(ps.name).second, "character_fit: duplicate parameter spec");
    const auto& pf = find_prop_field(ps.name);
    req(ps.prior_strength >= 0.0 && valid(ps.prior_strength),
        "character_fit: invalid parameter prior_strength");
    active_fields.push_back(&pf);
  }
  for (const auto& cc : request.custom_channels) {
    req(cc.delta_m.size() == base_char.skin.vertices.size(),
        "character_fit: custom channel delta_m size mismatch");
  }

  // Prepare silhouette masks (training + held-out masks kept for reporting).
  auto build_silhouette_terms = [&](const CharacterMesh& cm,
                                    bool only_training) -> std::vector<facefit::SilhouetteTerm> {
    std::vector<facefit::SilhouetteTerm> terms;
    for (std::size_t vi = 0; vi < request.views.size(); ++vi) {
      const auto& v = request.views[vi];
      if (!v.silhouette)
        continue;
      if (only_training && v.held_out)
        continue;
      std::vector<std::size_t> support = v.silhouette_support_vertices;
      if (support.empty() && v.auto_select_silhouette_support)
        support = suggest_silhouette_support_vertices(cm, fviews[vi].camera);
      if (support.empty())
        continue;
      terms.push_back({vi, *v.silhouette, std::move(support), v.silhouette_weight});
    }
    return terms;
  };

  // Initial silhouette IoU per view (before fitting).
  std::vector<std::optional<double>> iou_before(request.views.size());
  for (std::size_t vi = 0; vi < request.views.size(); ++vi) {
    if (request.views[vi].silhouette) {
      iou_before[vi] = ref::silhouette_iou(
          *request.views[vi].silhouette,
          ref::rasterize_silhouette(base_char.skin, fviews[vi].camera, result.global_similarity));
    }
  }

  // Outer Gauss-Newton re-linearization over `build_character(props)` + P3.6 `facefit::reconstruct`.
  const unsigned max_outer =
      active_fields.empty() ? 1u : request.options.outer_iterations;
  facefit::Fit last_fit;
  std::vector<double> custom_coeffs(request.custom_channels.size(), 0.0);
  for (const auto& cc : request.custom_channels)
    (void)cc;
  for (std::size_t i = 0; i < request.custom_channels.size(); ++i)
    custom_coeffs[i] = request.custom_channels[i].initial;

  const facefit::Options ff_opts{request.options.huber_px, request.options.max_inner_iterations};

  for (unsigned outer = 0; outer < max_outer; ++outer) {
    CharacterMesh cur_char = build_character(props);
    std::vector<Vec3> cur_pos(cur_char.skin.vertices.size());
    for (std::size_t i = 0; i < cur_pos.size(); ++i) {
      cur_pos[i] = ref::apply(result.global_similarity, cur_char.skin.vertices[i].position);
    }

    std::vector<facefit::Channel> channels;
    channels.reserve(active_fields.size() + request.custom_channels.size());
    for (std::size_t pi = 0; pi < active_specs.size(); ++pi) {
      const auto& ps = active_specs[pi];
      const auto& pf = *active_fields[pi];
      double cur_v = pf.get(props);
      double lo_v = ps.minimum ? std::max(pf.min_val, *ps.minimum) : pf.min_val;
      double hi_v = ps.maximum ? std::min(pf.max_val, *ps.maximum) : pf.max_val;
      req(lo_v < hi_v && cur_v >= lo_v - 1e-12 && cur_v <= hi_v + 1e-12,
          "character_fit: invalid active parameter bounds");
      cur_v = std::clamp(cur_v, lo_v, hi_v);

      double p_lo = std::max(lo_v, cur_v - pf.fd_eps);
      double p_hi = std::min(hi_v, cur_v + pf.fd_eps);
      double span = p_hi - p_lo;
      req(span > 1e-9, "character_fit: degenerate finite-difference span");

      Proportions prop_lo = props;
      Proportions prop_hi = props;
      pf.set(prop_lo, p_lo);
      pf.set(prop_hi, p_hi);
      CharacterMesh cm_lo = build_character(prop_lo);
      CharacterMesh cm_hi = build_character(prop_hi);

      facefit::Channel ch;
      ch.name = pf.name;
      ch.initial = 0.0;
      ch.minimum = lo_v - cur_v;
      ch.maximum = hi_v - cur_v;
      double prior_abs = ps.prior ? std::clamp(*ps.prior, lo_v, hi_v) : cur_v;
      ch.prior = prior_abs - cur_v;
      ch.prior_strength = ps.prior_strength;
      ch.delta_m.resize(cur_pos.size());
      for (std::size_t vi = 0; vi < cur_pos.size(); ++vi) {
        Vec3 p0 = ref::apply(result.global_similarity, cm_lo.skin.vertices[vi].position);
        Vec3 p1 = ref::apply(result.global_similarity, cm_hi.skin.vertices[vi].position);
        ch.delta_m[vi] = (p1 - p0) * (1.0 / span);
      }
      channels.push_back(std::move(ch));
    }

    for (std::size_t ci = 0; ci < request.custom_channels.size(); ++ci) {
      facefit::Channel cc = request.custom_channels[ci];
      cc.initial = custom_coeffs[ci];
      channels.push_back(std::move(cc));
    }

    auto masks = build_silhouette_terms(cur_char, false);
    last_fit = solve_via_facefit(cur_pos, channels, fviews, fobs, ff_opts, masks);
    result.outer_iterations_run = outer + 1;

    // Apply fitted increments to `props` and `custom_coeffs`.
    double max_step = 0.0;
    for (std::size_t pi = 0; pi < active_specs.size(); ++pi) {
      const auto& ps = active_specs[pi];
      const auto& pf = *active_fields[pi];
      double lo_v = ps.minimum ? std::max(pf.min_val, *ps.minimum) : pf.min_val;
      double hi_v = ps.maximum ? std::min(pf.max_val, *ps.maximum) : pf.max_val;
      double old_v = pf.get(props);
      double new_v = std::clamp(old_v + last_fit.coefficients[pi], lo_v, hi_v);
      max_step = std::max(max_step, std::abs(new_v - old_v));
      pf.set(props, new_v);
    }
    for (std::size_t ci = 0; ci < request.custom_channels.size(); ++ci) {
      double c_new = last_fit.coefficients[active_specs.size() + ci];
      max_step = std::max(max_step, std::abs(c_new - custom_coeffs[ci]));
      custom_coeffs[ci] = c_new;
    }

    if (max_step < 1e-6)
      break;
  }

  // Rebuild coherent parametric character mesh at final `props` + apply custom channels.
  CharacterMesh fitted = build_character(props);
  for (std::size_t vi = 0; vi < fitted.skin.vertices.size(); ++vi) {
    Vec3 p = ref::apply(result.global_similarity, fitted.skin.vertices[vi].position);
    for (std::size_t ci = 0; ci < request.custom_channels.size(); ++ci)
      p = p + request.custom_channels[ci].delta_m[vi] * custom_coeffs[ci];
    fitted.skin.vertices[vi].position = p;
  }
  for (int e = 0; e < 2; ++e) {
    for (auto& v : fitted.eyes[e].vertices)
      v.position = ref::apply(result.global_similarity, v.position);
    fitted.eye_centers[e] = ref::apply(result.global_similarity, fitted.eye_centers[e]);
  }
  fitted.eye_radius *= result.global_similarity.scale;

  // Build camera frames for observability & residual evaluation.
  std::vector<CameraFrame> frames;
  frames.reserve(fviews.size());
  for (const auto& fv : fviews)
    frames.push_back(make_frame(fv.camera));

  std::vector<Vec3> fitted_pos(fitted.skin.vertices.size());
  for (std::size_t i = 0; i < fitted_pos.size(); ++i)
    fitted_pos[i] = fitted.skin.vertices[i].position;

  auto final_masks = build_silhouette_terms(fitted, false);

  // Compute view errors on final coherent mesh (and optionally run local observed-region refinement).
  result.local_fit_offsets_m.assign(fitted_pos.size(), Vec3{});

  // Evaluate initial pre-local-refinement diagnostics via dummy zero-amplitude or exact projections.
  // Actually, if local refinement is enabled, run a second bounded solve on observed regions only!
  if (request.options.allow_local_region_refinement) {
    // First score current residuals & observability without leaking held-out views.
    std::vector<facefit::Channel> local_channels;
    std::set<std::size_t> prot(fitted.protected_margin_vertices.begin(),
                               fitted.protected_margin_vertices.end());

    // Identify regions with High or Medium training observability (never Unobserved/Low!).
    std::array<std::vector<std::size_t>, semantic_region_count> reg_train_obs;
    for (std::size_t ai = 0; ai < fobs.size(); ++ai) {
      const auto& a = fobs[ai];
      if (!fviews[a.view].held_out && a.visibility != facefit::Visibility::occluded &&
          a.weight > 0.0) {
        reg_train_obs[static_cast<std::size_t>(fitted.vertex_regions[a.vertex])].push_back(ai);
      }
    }
    for (std::size_t ri = 0; ri < semantic_region_count && local_channels.size() < 32; ++ri) {
      if (reg_train_obs[ri].empty())
        continue;
      auto reg = static_cast<SemanticRegion>(ri);
      // Skip eyelid/eye-socket/mouth margins so eyeball clearance & lip seals stay exact.
      if (reg == SemanticRegion::EyelidUpperLeft || reg == SemanticRegion::EyelidLowerLeft ||
          reg == SemanticRegion::EyelidUpperRight || reg == SemanticRegion::EyelidLowerRight ||
          reg == SemanticRegion::EyeSocketLeft || reg == SemanticRegion::EyeSocketRight ||
          reg == SemanticRegion::LipUpper || reg == SemanticRegion::LipLower ||
          reg == SemanticRegion::MouthCavity) {
        continue;
      }
      // Compute smooth outward normal basis over this region (scalar normal offset).
      facefit::Channel lc;
      lc.name = "local_" + std::string(region_name(reg));
      lc.minimum = -request.options.local_region_max_offset_m;
      lc.maximum = request.options.local_region_max_offset_m;
      lc.prior = 0.0;
      lc.prior_strength = request.options.local_region_prior_strength;
      lc.delta_m.assign(fitted_pos.size(), Vec3{});
      bool any_obs_active = false;
      for (std::size_t vi = 0; vi < fitted_pos.size(); ++vi) {
        if (fitted.vertex_regions[vi] == reg && !prot.contains(vi)) {
          lc.delta_m[vi] = fitted.skin.vertices[vi].normal;
        }
      }
      for (std::size_t ai : reg_train_obs[ri]) {
        std::size_t vid = fobs[ai].vertex;
        if (dot(lc.delta_m[vid], lc.delta_m[vid]) > 1e-6) {
          // Verify non-zero screen projection sensitivity in at least one training view.
          const auto& cf = frames[fobs[ai].view];
          Vec3 d = lc.delta_m[vid];
          if (std::hypot(dot(d, cf.r), dot(d, cf.u)) > 1e-3)
            any_obs_active = true;
        }
      }
      if (any_obs_active)
        local_channels.push_back(std::move(lc));
    }
    if (!local_channels.empty()) {
      try {
        auto local_fit =
            solve_via_facefit(fitted_pos, local_channels, fviews, fobs, ff_opts, final_masks);
        for (std::size_t vi = 0; vi < fitted_pos.size(); ++vi) {
          Vec3 d = local_fit.positions[vi] - fitted_pos[vi];
          result.local_fit_offsets_m[vi] = d;
          fitted.skin.vertices[vi].position = local_fit.positions[vi];
          fitted_pos[vi] = local_fit.positions[vi];
        }
        last_fit.objective = local_fit.objective;
        last_fit.converged = last_fit.converged && local_fit.converged;
      } catch (const std::invalid_argument&) {
        // If local basis subset is underconstrained in supplied views, fall back safely
        // to the parametric coherent fit and warn explicitly rather than inventing detail.
        result.hygiene_warnings.push_back(
            "local region refinement skipped: training observations underconstrained for radial "
            "per-region modes");
      }
    }
  }

  // Rebuild smooth normals on fitted skin mesh.
  {
    for (auto& v : fitted.skin.vertices) {
      v.normal = {};
      v.tangent.reset();
    }
    for (std::size_t k = 0; k < fitted.skin.indices.size(); k += 3) {
      auto& a = fitted.skin.vertices[fitted.skin.indices[k]];
      auto& b = fitted.skin.vertices[fitted.skin.indices[k + 1]];
      auto& c = fitted.skin.vertices[fitted.skin.indices[k + 2]];
      Vec3 n = cross(b.position - a.position, c.position - a.position);
      a.normal = a.normal + n;
      b.normal = b.normal + n;
      c.normal = c.normal + n;
    }
    for (auto& v : fitted.skin.vertices)
      v.normal = unit(v.normal);
  }

  // Compute exact final per-annotation pixel errors on `fitted` mesh.
  const double diag_m = compute_bbox_diagonal_m(fitted_pos);
  std::vector<double> view_bbox_px(fviews.size(), 0.0);
  for (std::size_t vi = 0; vi < fviews.size(); ++vi)
    view_bbox_px[vi] = compute_bbox_diagonal_px(frames[vi], fitted_pos);

  result.annotation_errors_px.assign(fobs.size(), std::nullopt);
  std::vector<std::vector<double>> view_px(fviews.size()), view_bbox(fviews.size()),
      view_mm(fviews.size());
  result.per_view.resize(fviews.size());
  for (std::size_t vi = 0; vi < fviews.size(); ++vi) {
    auto& vr = result.per_view[vi];
    vr.name = fviews[vi].name;
    vr.held_out = fviews[vi].held_out;
    vr.calibration_kind = calibs[vi].kind;
    vr.metric_scale_known = (calibs[vi].kind == CalibrationKind::MetricCalibrated);
    vr.scale_uncertainty_fraction = calibs[vi].scale_uncertainty_fraction;
    vr.camera_method = camera_methods[vi];
    vr.bbox_diagonal_m = diag_m;
    vr.bbox_diagonal_px = view_bbox_px[vi];
    vr.silhouette_iou_before = iou_before[vi];
  }

  for (std::size_t ai = 0; ai < fobs.size(); ++ai) {
    const auto& a = fobs[ai];
    auto& vr = result.per_view[a.view];
    if (a.visibility == facefit::Visibility::occluded)
      ++vr.occluded;
    else if (a.visibility == facefit::Visibility::uncertain)
      ++vr.uncertain;
    else
      ++vr.visible;

    if (a.visibility == facefit::Visibility::occluded || a.weight == 0.0) {
      ++vr.excluded;
      continue;
    }
    auto proj = ref::project(fviews[a.view].camera, fitted_pos[a.vertex]);
    if (!proj) {
      ++vr.clipped;
      continue;
    }
    double ex = proj->pixel.x - a.pixel.x;
    double ey = proj->pixel.y - a.pixel.y;
    double cn = std::hypot(a.contour_normal.x, a.contour_normal.y);
    double epx = cn > 0.0 ? std::abs((ex * a.contour_normal.x + ey * a.contour_normal.y) / cn)
                          : std::hypot(ex, ey);
    result.annotation_errors_px[ai] = epx;
    ++vr.scored;
    if (epx > request.options.huber_px)
      ++vr.outliers;
    view_px[a.view].push_back(epx);
    double norm_px = (calibs[a.view].normalization_px > 0.0) ? calibs[a.view].normalization_px
                                                             : view_bbox_px[a.view];
    if (norm_px > 1e-9)
      view_bbox[a.view].push_back(epx / norm_px);
    if (vr.metric_scale_known) {
      if (auto mm = transverse_error_mm(frames[a.view], fitted_pos[a.vertex], a.pixel,
                                        a.contour_normal))
        view_mm[a.view].push_back(*mm);
    }
  }

  for (std::size_t vi = 0; vi < fviews.size(); ++vi) {
    auto& vr = result.per_view[vi];
    if (!view_px[vi].empty()) {
      double s2 = 0.0;
      for (double e : view_px[vi])
        s2 += e * e;
      vr.rms_px = std::sqrt(s2 / double(view_px[vi].size()));
      vr.median_px = quantile(view_px[vi], 0.5);
      vr.p90_px = quantile(view_px[vi], 0.90);
      vr.p95_px = quantile(view_px[vi], 0.95);
    }
    if (!view_bbox[vi].empty()) {
      vr.median_bbox_fraction = quantile(view_bbox[vi], 0.5);
      vr.p95_bbox_fraction = quantile(view_bbox[vi], 0.95);
    }
    if (vr.metric_scale_known && !view_mm[vi].empty()) {
      vr.median_mm = quantile(view_mm[vi], 0.5);
      vr.p95_mm = quantile(view_mm[vi], 0.95);
    }
    if (request.views[vi].silhouette) {
      vr.silhouette_iou_after = ref::silhouette_iou(
          *request.views[vi].silhouette,
          ref::rasterize_silhouette(fitted.skin, fviews[vi].camera));
    }
    if (vi < last_fit.per_view.size()) {
      vr.mask_contour_scored = last_fit.per_view[vi].mask_contour_scored;
      vr.mask_contour_clipped = last_fit.per_view[vi].mask_contour_clipped;
      vr.mask_contour_mean_px = last_fit.per_view[vi].mask_contour_mean_px;
    }
  }

  result.fitted_proportions = props;
  result.fitted_character = std::move(fitted);
  result.custom_channel_coefficients = std::move(custom_coeffs);
  result.inner_iterations_last = last_fit.iterations;
  result.data_rank = last_fit.data_rank;
  result.data_pivot_ratio = last_fit.data_pivot_ratio;
  result.objective = last_fit.objective;
  result.converged = last_fit.converged;

  result.per_region = compute_region_observability(
      result.fitted_character, frames, fviews, fobs, final_masks, result.annotation_errors_px,
      calibs, view_bbox_px, request.options.bilateral_symmetry_prior);

  return result;
}

void evaluate_synthetic_surface_residuals(FitResult& fit, const Mesh& synthetic_gt) {
  req(!fit.fitted_character.skin.vertices.empty(),
      "character_fit: missing fitted character mesh");
  SpatialTriGrid grid(synthetic_gt);

  std::vector<Vec3> pos;
  pos.reserve(fit.fitted_character.skin.vertices.size());
  for (const auto& v : fit.fitted_character.skin.vertices)
    pos.push_back(v.position);
  double diag_m = compute_bbox_diagonal_m(pos);
  req(diag_m > 1e-6, "character_fit: degenerate fitted character bounds");

  const bool same_vertex_count =
      (fit.fitted_character.skin.vertices.size() == synthetic_gt.vertices.size());

  std::vector<double> all_mm;
  all_mm.reserve(pos.size());
  std::array<std::vector<double>, semantic_region_count> by_reg;
  std::vector<double> high_conf_mm, unobs_mm;

  for (std::size_t i = 0; i < pos.size(); ++i) {
    double seed_d2 = std::numeric_limits<double>::infinity();
    if (same_vertex_count) {
      Vec3 d = pos[i] - synthetic_gt.vertices[i].position;
      seed_d2 = dot(d, d);
    }
    double d_mm = grid.distance_mm(pos[i], seed_d2);
    all_mm.push_back(d_mm);
    auto ri = static_cast<std::size_t>(fit.fitted_character.vertex_regions[i]);
    by_reg[ri].push_back(d_mm);
    if (ri < fit.per_region.size()) {
      if (fit.per_region[ri].confidence == ConfidenceLevel::High)
        high_conf_mm.push_back(d_mm);
      else if (fit.per_region[ri].confidence == ConfidenceLevel::Unobserved)
        unobs_mm.push_back(d_mm);
    }
  }

  for (std::size_t ri = 0; ri < fit.per_region.size() && ri < semantic_region_count; ++ri) {
    auto& rr = fit.per_region[ri];
    if (by_reg[ri].empty())
      continue;
    rr.synthetic_surface_p50_mm = quantile(by_reg[ri], 0.50);
    rr.synthetic_surface_p95_mm = quantile(by_reg[ri], 0.95);
    rr.synthetic_surface_max_mm = *std::max_element(by_reg[ri].begin(), by_reg[ri].end());
    rr.synthetic_surface_p95_bbox_fraction = (*rr.synthetic_surface_p95_mm / 1000.0) / diag_m;
  }

  SyntheticSurfaceMetrics m;
  m.bbox_diagonal_m = diag_m;
  m.p50_mm = quantile(all_mm, 0.50);
  m.p95_mm = quantile(all_mm, 0.95);
  m.max_mm = *std::max_element(all_mm.begin(), all_mm.end());
  m.p95_bbox_fraction = (m.p95_mm / 1000.0) / diag_m;
  if (!high_conf_mm.empty())
    m.observed_high_conf_p95_mm = quantile(high_conf_mm, 0.95);
  if (!unobs_mm.empty())
    m.unobserved_p95_mm = quantile(unobs_mm, 0.95);
  fit.synthetic_surface = m;
}

std::uint64_t record_fit_revision(CharacterDocument& doc,
                                  std::uint64_t parent_revision_id,
                                  const FitResult& fit,
                                  std::string tag) {
  auto r1 = doc.add_proportions_revision(parent_revision_id, fit.fitted_proportions,
                                         tag + ".proportions");
  bool has_local = false;
  for (const auto& d : fit.local_fit_offsets_m) {
    if (dot(d, d) > 1e-24) {
      has_local = true;
      break;
    }
  }
  if (has_local)
    return doc.apply_fit_offsets(r1, fit.local_fit_offsets_m, std::move(tag));
  return r1;
}

namespace {
J opt_json(std::optional<double> v) { return v ? J(*v) : J(nullptr); }
} // namespace

std::string fit_result_to_json_string(const FitResult& f) {
  J views = J::array();
  for (const auto& v : f.per_view) {
    views.push_back({{"name", v.name},
                     {"held_out", v.held_out},
                     {"calibration_kind", calibration_name(v.calibration_kind)},
                     {"metric_scale_known", v.metric_scale_known},
                     {"scale_uncertainty_fraction", v.scale_uncertainty_fraction},
                     {"camera_method", v.camera_method},
                     {"bbox_diagonal_m", v.bbox_diagonal_m},
                     {"bbox_diagonal_px", v.bbox_diagonal_px},
                     {"visible", v.visible},
                     {"uncertain", v.uncertain},
                     {"occluded", v.occluded},
                     {"scored", v.scored},
                     {"excluded", v.excluded},
                     {"clipped", v.clipped},
                     {"outliers", v.outliers},
                     {"median_px", opt_json(v.median_px)},
                     {"p90_px", opt_json(v.p90_px)},
                     {"p95_px", opt_json(v.p95_px)},
                     {"rms_px", opt_json(v.rms_px)},
                     {"median_bbox_fraction", opt_json(v.median_bbox_fraction)},
                     {"p95_bbox_fraction", opt_json(v.p95_bbox_fraction)},
                     {"median_mm", opt_json(v.median_mm)},
                     {"p95_mm", opt_json(v.p95_mm)},
                     {"silhouette_iou_before", opt_json(v.silhouette_iou_before)},
                     {"silhouette_iou_after", opt_json(v.silhouette_iou_after)},
                     {"mask_contour_scored", v.mask_contour_scored},
                     {"mask_contour_clipped", v.mask_contour_clipped},
                     {"mask_contour_mean_px", opt_json(v.mask_contour_mean_px)}});
  }

  J regions = J::array();
  for (const auto& r : f.per_region) {
    regions.push_back({{"region", r.region_name},
                       {"confidence", confidence_name(r.confidence)},
                       {"unobserved_hidden_anatomy", r.unobserved_hidden_anatomy},
                       {"inferred_from_prior_only", r.inferred_from_prior_only},
                       {"observability_note", r.observability_note},
                       {"training_visible_landmarks", r.training_visible_landmarks},
                       {"training_uncertain_landmarks", r.training_uncertain_landmarks},
                       {"training_occluded_landmarks", r.training_occluded_landmarks},
                       {"training_silhouette_support", r.training_silhouette_support},
                       {"distinct_training_views_covering", r.distinct_training_views_covering},
                       {"jacobian_sensitivity_norm", r.jacobian_sensitivity_norm},
                       {"held_out_scored", r.held_out_scored},
                       {"held_out_median_px", opt_json(r.held_out_median_px)},
                       {"held_out_p95_px", opt_json(r.held_out_p95_px)},
                       {"held_out_median_bbox_fraction", opt_json(r.held_out_median_bbox_fraction)},
                       {"held_out_p95_bbox_fraction", opt_json(r.held_out_p95_bbox_fraction)},
                       {"held_out_median_mm", opt_json(r.held_out_median_mm)},
                       {"held_out_p95_mm", opt_json(r.held_out_p95_mm)},
                       {"synthetic_surface_p50_mm", opt_json(r.synthetic_surface_p50_mm)},
                       {"synthetic_surface_p95_mm", opt_json(r.synthetic_surface_p95_mm)},
                       {"synthetic_surface_max_mm", opt_json(r.synthetic_surface_max_mm)},
                       {"synthetic_surface_p95_bbox_fraction",
                        opt_json(r.synthetic_surface_p95_bbox_fraction)}});
  }

  J synth = nullptr;
  if (f.synthetic_surface) {
    const auto& s = *f.synthetic_surface;
    synth = {{"bbox_diagonal_m", s.bbox_diagonal_m},
             {"p50_mm", s.p50_mm},
             {"p95_mm", s.p95_mm},
             {"max_mm", s.max_mm},
             {"p95_bbox_fraction", s.p95_bbox_fraction},
             {"observed_high_conf_p95_mm", opt_json(s.observed_high_conf_p95_mm)},
             {"unobserved_p95_mm", opt_json(s.unobserved_p95_mm)}};
  }

  return J{{"schema", "meshyni.character_fit.report.v1"},
           {"fitted_proportions", J::parse(character_anatomy::proportions_to_json_string(
                                      f.fitted_proportions))},
           {"global_similarity",
            {{"scale", f.global_similarity.scale},
             {"translation",
              {f.global_similarity.translation.x, f.global_similarity.translation.y,
               f.global_similarity.translation.z}}}},
           {"outer_iterations_run", f.outer_iterations_run},
           {"inner_iterations_last", f.inner_iterations_last},
           {"data_rank", f.data_rank},
           {"scaled_gram_last_pivot", f.data_pivot_ratio},
           {"objective", f.objective},
           {"converged", f.converged},
           {"reference_color_isolated", f.reference_color_isolated},
           {"hygiene_warnings", f.hygiene_warnings},
           {"views", std::move(views)},
           {"regions", std::move(regions)},
           {"synthetic_surface", std::move(synth)}}
      .dump();
}

namespace {
Vec2 jvec2(const J& j) {
  req(j.is_array() && j.size() == 2, "expected 2D JSON vector");
  return {j.at(0).get<double>(), j.at(1).get<double>()};
}
Vec3 jvec3(const J& j) {
  req(j.is_array() && j.size() == 3, "expected 3D JSON vector");
  return {j.at(0).get<double>(), j.at(1).get<double>(), j.at(2).get<double>()};
}
} // namespace

DocumentFitResult fit_character_from_json_string(std::string_view input) {
  req(input.size() <= 32u * 1024u * 1024u, "character-fit document exceeds 32 MiB");
  auto j = J::parse(input.begin(), input.end(), [](int depth, J::parse_event_t, J&) {
    req(depth <= 36, "character-fit JSON too deeply nested");
    return true;
  });
  req(j.is_object() && j.at("schema") == "meshyni.character_fit.v1",
      "unsupported character fit schema");

  FitRequest req_obj;
  if (j.contains("initial_proportions")) {
    req_obj.initial_proportions =
        proportions_from_json_string(j.at("initial_proportions").dump());
  }

  if (j.contains("options")) {
    const auto& jo = j.at("options");
    req_obj.options.huber_px = jo.value("huber_px", req_obj.options.huber_px);
    req_obj.options.max_inner_iterations =
        jo.value("max_inner_iterations", req_obj.options.max_inner_iterations);
    req_obj.options.outer_iterations =
        jo.value("outer_iterations", req_obj.options.outer_iterations);
    req_obj.options.fit_global_similarity =
        jo.value("fit_global_similarity", req_obj.options.fit_global_similarity);
    req_obj.options.allow_local_region_refinement =
        jo.value("allow_local_region_refinement", req_obj.options.allow_local_region_refinement);
    req_obj.options.local_region_prior_strength =
        jo.value("local_region_prior_strength", req_obj.options.local_region_prior_strength);
    req_obj.options.local_region_max_offset_m =
        jo.value("local_region_max_offset_m", req_obj.options.local_region_max_offset_m);
    req_obj.options.bilateral_symmetry_prior =
        jo.value("bilateral_symmetry_prior", req_obj.options.bilateral_symmetry_prior);
  }

  if (j.contains("active_parameters")) {
    const auto& ap = j.at("active_parameters");
    req(ap.is_array() && ap.size() <= 32, "invalid active_parameters array");
    for (const auto& item : ap) {
      ParameterSpec ps;
      if (item.is_string()) {
        ps.name = item.get<std::string>();
      } else {
        req(item.is_object(), "expected string or object in active_parameters");
        ps.name = item.at("name").get<std::string>();
        if (item.contains("minimum"))
          ps.minimum = item.at("minimum").get<double>();
        if (item.contains("maximum"))
          ps.maximum = item.at("maximum").get<double>();
        if (item.contains("prior"))
          ps.prior = item.at("prior").get<double>();
        ps.prior_strength = item.value("prior_strength", ps.prior_strength);
      }
      req_obj.active_parameters.push_back(std::move(ps));
    }
  }

  const auto& jviews = j.at("views");
  req(jviews.is_array() && jviews.size() >= 2 && jviews.size() <= 64, "invalid views array");
  std::size_t mask_budget = 0;
  for (const auto& jv : jviews) {
    FitView fv;
    fv.name = jv.at("name").get<std::string>();
    fv.held_out = jv.value("held_out", false);
    fv.auto_select_silhouette_support = jv.value("auto_select_silhouette_support", false);
    fv.silhouette_weight = jv.value("silhouette_weight", 1.0);

    if (jv.contains("calibration")) {
      const auto& jc = jv.at("calibration");
      auto kind = jc.value("kind", std::string("metric_calibrated"));
      if (kind == "metric_calibrated")
        fv.calibration.kind = CalibrationKind::MetricCalibrated;
      else if (kind == "weak_perspective")
        fv.calibration.kind = CalibrationKind::WeakPerspective;
      else if (kind == "uncalibrated")
        fv.calibration.kind = CalibrationKind::Uncalibrated;
      else
        fail("unknown calibration kind");
      fv.calibration.scale_uncertainty_fraction =
          jc.value("scale_uncertainty_fraction", 0.0);
      fv.calibration.normalization_px = jc.value("normalization_px", 0.0);
    }

    if (jv.contains("appearance")) {
      const auto& ja = jv.at("appearance");
      fv.appearance.has_reference_color = ja.value("has_reference_color", false);
      fv.appearance.image_label = ja.value("image_label", std::string{});
      fv.appearance.de_lighted = ja.value("de_lighted", false);
      fv.appearance.has_baked_scene_lighting = ja.value("has_baked_scene_lighting", false);
      fv.appearance.color_space = ja.value("color_space", std::string("sRGB"));
      fv.appearance.treat_color_as_geometry = ja.value("treat_color_as_geometry", false);
    }

    fv.camera.width = jv.at("width").get<int>();
    fv.camera.height = jv.at("height").get<int>();
    if (jv.contains("weak_seed")) {
      req(!jv.contains("camera"), "ambiguous weak_seed and camera");
      const auto& pd = jv.at("weak_seed");
      req(pd.is_array() && pd.size() == 6, "weak_seed needs 6 values");
      fv.weak_seed = facefit::PoseSeed{pd.at(0), pd.at(1), pd.at(2),
                                       pd.at(3), pd.at(4), pd.at(5)};
      const auto& aj = jv.at("pose_anchors");
      req(aj.is_array() && aj.size() >= 4 && aj.size() <= 4096, "invalid pose_anchors");
      for (const auto& a : aj) {
        fv.pose_anchors.push_back(
            {jvec3(a.at("point_m")), jvec2(a.at("pixel")), a.value("weight", 1.0)});
      }
    } else {
      const auto& cp = jv.at("camera");
      auto proj = cp.at("projection").get<std::string>();
      req(proj == "perspective" || proj == "orthographic", "unknown camera projection");
      fv.camera.projection = (proj == "perspective") ? ref::Projection::perspective
                                                     : ref::Projection::orthographic;
      fv.camera.pose.position = jvec3(cp.at("position"));
      fv.camera.pose.target = jvec3(cp.at("target"));
      fv.camera.pose.up = jvec3(cp.at("up"));
      fv.camera.fx = cp.at("fx").get<double>();
      fv.camera.fy = cp.at("fy").get<double>();
      fv.camera.cx = cp.at("cx").get<double>();
      fv.camera.cy = cp.at("cy").get<double>();
      fv.camera.near_m = cp.value("near_m", 0.001);
      fv.camera.far_m = cp.value("far_m", 1000.0);
    }

    if (jv.contains("silhouette_rows")) {
      req(fv.camera.width >= 1 && fv.camera.height >= 1 && fv.camera.width <= 8192 &&
              fv.camera.height <= 8192,
          "invalid silhouette dimensions");
      mask_budget += std::size_t(fv.camera.width) * fv.camera.height;
      req(mask_budget <= 4194304, "cumulative silhouette budget exceeded");
      const auto& rows = jv.at("silhouette_rows");
      req(rows.is_array() && rows.size() == std::size_t(fv.camera.height),
          "invalid silhouette row count");
      ref::Mask m{fv.camera.width, fv.camera.height, {}};
      m.pixels.reserve(std::size_t(fv.camera.width) * fv.camera.height);
      for (const auto& row : rows) {
        const auto& line = row.get_ref<const std::string&>();
        req(line.size() == std::size_t(fv.camera.width), "invalid silhouette row width");
        for (char c : line) {
          req(c == '0' || c == '1', "invalid silhouette pixel");
          m.pixels.push_back(static_cast<std::uint8_t>(c == '1'));
        }
      }
      fv.silhouette = std::move(m);
      if (jv.contains("silhouette_vertices")) {
        fv.silhouette_support_vertices =
            jv.at("silhouette_vertices").get<std::vector<std::size_t>>();
      }
    } else {
      req(!jv.contains("silhouette_vertices"), "silhouette_vertices requires silhouette_rows");
    }
    req_obj.views.push_back(std::move(fv));
  }

  const auto& janns = j.at("annotations");
  req(janns.is_array() && janns.size() <= 100000, "invalid annotations array");
  for (const auto& ja : janns) {
    LandmarkAnnotation a;
    a.view_index = ja.at("view").get<std::size_t>();
    if (ja.contains("landmark"))
      a.landmark_name = ja.at("landmark").get<std::string>();
    if (ja.contains("vertex"))
      a.vertex_index = ja.at("vertex").get<std::size_t>();
    req(!a.landmark_name.empty() || ja.contains("vertex"),
        "annotation requires landmark name or vertex index");
    auto vis = ja.value("visibility", std::string("visible"));
    if (vis == "visible")
      a.visibility = facefit::Visibility::visible;
    else if (vis == "uncertain")
      a.visibility = facefit::Visibility::uncertain;
    else if (vis == "occluded")
      a.visibility = facefit::Visibility::occluded;
    else
      fail("invalid annotation visibility");
    if (a.visibility != facefit::Visibility::occluded || ja.contains("pixel"))
      a.pixel = jvec2(ja.at("pixel"));
    if (ja.contains("normal"))
      a.contour_normal = jvec2(ja.at("normal"));
    a.weight = ja.value("weight", 1.0);
    req_obj.annotations.push_back(std::move(a));
  }

  auto fit = fit_character(req_obj);

  // Optional synthetic ground-truth surface evaluation ONLY if original synthetic
  // target proportions are explicitly supplied in a synthetic benchmark fixture.
  if (j.contains("synthetic_ground_truth_proportions")) {
    auto gt_props =
        proportions_from_json_string(j.at("synthetic_ground_truth_proportions").dump());
    auto gt_mesh = build_character(gt_props);
    evaluate_synthetic_surface_residuals(fit, gt_mesh.skin);
  }

  return {req_obj.initial_proportions, std::move(fit)};
}

std::string fit_character_document(std::string_view input) {
  return fit_result_to_json_string(fit_character_from_json_string(input).result);
}

} // namespace meshyni::character_fit
