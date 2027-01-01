#include "meshyni/character_groom.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <unordered_map>

namespace meshyni::character_groom {
namespace {
using Reg = character_anatomy::SemanticRegion;
using Id = std::uint32_t;
using Anchor = CharacterSurfaceAnchor;
constexpr double tau = 2 * std::numbers::pi;
void need(bool b, const char *msg) {
  if (!b)
    throw std::invalid_argument(msg);
}
double len(Vec3 a) { return std::sqrt(dot(a, a)); }
Vec3 unit(Vec3 a) {
  double l = len(a);
  need(l > 1e-14 && std::isfinite(l), "degenerate attachment surface");
  return a * (1 / l);
}
struct Frame {
  Vec3 p, x, y, z;
  Vec3 local(Vec3 a) const { return {dot(a, x), dot(a, y), dot(a, z)}; }
  Vec3 world(Vec3 a) const { return x * a.x + y * a.y + z * a.z; }
};
groom::Anchor native(const Anchor &a) {
  double w = 0;
  for (auto v : a.barycentric) {
    need(v >= 0 && v <= 1, "invalid anchor weight");
    w += v;
  }
  need(std::abs(w - 1) < 2e-6, "anchor weights must sum to one");
  return {a.triangle,
          {a.barycentric[0] / w, a.barycentric[1] / w, a.barycentric[2] / w}};
}
Frame frame(const Mesh &s, const Anchor &a) {
  auto b = native(a);
  need(a.triangle < s.indices.size() / 3, "anchor triangle out of range");
  auto i = std::size_t(a.triangle) * 3;
  auto p = s.vertices.at(s.indices[i]).position,
       q = s.vertices.at(s.indices[i + 1]).position,
       r = s.vertices.at(s.indices[i + 2]).position;
  auto x = unit(q - p), z = unit(cross(x, r - p));
  return {p * b.barycentric.x + q * b.barycentric.y + r * b.barycentric.z, x,
          cross(z, x), z};
}
std::uint64_t key(const Mesh &m) {
  std::uint64_t k = 1469598103934665603ull ^ m.vertices.size();
  for (auto i : m.indices)
    k = (k ^ i) * 1099511628211ull;
  return k;
}
unsigned rng(std::uint32_t &n) {
  n = 1664525u * n + 1013904223u;
  return n >> 8;
}
double random(std::uint32_t &n) { return rng(n) / 16777216.; }
void recalc(Mesh &m) {
  for (auto &v : m.vertices) {
    v.normal = {};
    v.tangent.reset();
  }
  for (std::size_t i = 0; i < m.indices.size(); i += 3) {
    auto a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
    auto n = cross(m.vertices[b].position - m.vertices[a].position,
                   m.vertices[c].position - m.vertices[a].position);
    for (auto j : {a, b, c})
      m.vertices[j].normal = m.vertices[j].normal + n;
  }
  for (auto &v : m.vertices)
    v.normal = unit(v.normal);
}
struct Pool {
  std::vector<double> area;
  std::vector<Id> faces;
  void push(Id i, double a) {
    faces.push_back(i);
    area.push_back(a + (area.empty() ? 0 : area.back()));
  }
  Anchor pick(std::uint32_t &r) const {
    need(!area.empty() && area.back() > 0, "anatomical placement region empty");
    auto i =
        std::upper_bound(area.begin(), area.end(), random(r) * area.back()) -
        area.begin();
    double t = std::sqrt(random(r)), v = random(r);
    return {faces.at(i), {float(1 - t), float(t * (1 - v)), float(t * v)}};
  }
};
void tube(AttachedMesh &g, const Mesh &body, const std::vector<Vec3> &p,
          const std::vector<Anchor> &binds, double radius, bool loop) {
  constexpr int sides = 8;
  auto start = static_cast<Id>(g.rest.vertices.size());
  need(p.size() == binds.size() && p.size() >= 2, "invalid temple path");
  Vec3 axis{};
  for (std::size_t i = 0; i < p.size(); ++i) {
    Vec3 t = unit(p[(i + 1) % p.size()] - p[(i + p.size() - 1) % p.size()]);
    if (!loop && i == 0)
      t = unit(p[1] - p[0]);
    if (!loop && i + 1 == p.size())
      t = unit(p[i] - p[i - 1]);
    if (i == 0)
      axis = std::abs(t.z) < .85 ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
    axis = unit(axis - t * dot(axis, t));
    auto v = cross(t, axis);
    auto b = frame(body, binds[i]);
    for (int j = 0; j < sides; ++j) {
      double theta = tau * j / sides;
      auto n = axis * std::cos(theta) + v * std::sin(theta);
      auto pt = p[i] + n * radius;
      g.rest.vertices.push_back(
          {pt, n, {double(i) / p.size(), double(j) / sides}, {}});
      g.binding.push_back({binds[i], b.local(pt - b.p)});
    }
  }
  auto tri = [&](Id a, Id b, Id c) {
    g.rest.indices.insert(g.rest.indices.end(), {a, b, c});
  };
  for (std::size_t i = 0; i < (loop ? p.size() : p.size() - 1); ++i)
    for (unsigned j = 0; j < sides; ++j) {
      Id a = start + i * sides + j, b = start + i * sides + (j + 1) % sides,
         c = start + ((i + 1) % p.size()) * sides + j,
         d = start + ((i + 1) % p.size()) * sides + (j + 1) % sides;
      tri(a, b, c);
      tri(c, b, d);
    }
  if (!loop) {
    auto end = start + (p.size() - 1) * sides;
    for (unsigned j = 1; j + 1 < sides; ++j) {
      tri(start, start + j + 1, start + j);
      tri(end, end + j, end + j + 1);
    }
  }
}
} // namespace
Vec3 character_anchor_point(const Mesh &s, const Anchor &a) {
  return frame(s, a).p;
}
Vec3 character_attachment_point(const Mesh &s, const Anchor &a, Vec3 local) {
  auto f = frame(s, a);
  return f.p + f.world(local);
}
Design bind(const character_anatomy::CharacterMesh &c,
            const GroomSettings &settings) {
  const auto &m = c.skin;
  need(m.indices.size() % 3 == 0 &&
           m.indices.size() / 3 == c.triangle_regions.size() &&
           m.vertices.size() == c.vertex_regions.size(),
       "invalid character anatomy");
  need(settings.scalp_strands <= 8000 && settings.brows_per_side <= 900 &&
           settings.lashes_per_side <= 150 &&
           settings.garment_clearance_m >= .0003 &&
           settings.garment_clearance_m <= .025 &&
           settings.garment_thickness_m >= .0002 &&
           settings.garment_thickness_m <= .008,
       "invalid material/groom budget");
  Design d;
  d.topology_key = key(m);
  std::vector<Anchor> at_vertex(m.vertices.size());
  std::vector<bool> seen(m.vertices.size());
  std::map<std::pair<Id, Id>, std::pair<Id, int>> edges;
  std::uint32_t seed = settings.seed;
  Pool scalp;
  std::vector<std::array<int, 3>> adj(m.indices.size() / 3, {-1, -1, -1});
  std::unordered_map<std::uint64_t, std::pair<Id, int>> half;
  const Vec3 occiput =
      m.vertices.at(c.landmarks.at("head.occiput").vertex_index).position;
  const Vec3 nose_tip =
      m.vertices.at(c.landmarks.at("face.nose_tip").vertex_index).position;
  std::array<Pool, 2> brows;
  double scale = c.eye_radius / .014;
  auto eyes = (c.eye_centers[0] + c.eye_centers[1]) * .5;
  for (Id i = 0; i < m.indices.size() / 3; ++i) {
    Id tri[3] = {m.indices[i * 3], m.indices[i * 3 + 1], m.indices[i * 3 + 2]};
    for (unsigned k = 0; k < 3; ++k) {
      auto n = tri[k];
      need(n < m.vertices.size(), "skin vertex out of range");
      if (!seen[n]) {
        seen[n] = true;
        at_vertex[n] = {i, {0, 0, 0}};
        at_vertex[n].barycentric[k] = 1;
      }
    }
    auto p = m.vertices[tri[0]].position, q = m.vertices[tri[1]].position,
         r = m.vertices[tri[2]].position;
    auto mid = (p + q + r) * (1. / 3);
    double area = len(cross(q - p, r - p)) * .5;
    auto reg = c.triangle_regions[i];
    for (int k = 0; k < 3; ++k) {
      auto a = tri[(k + 1) % 3], b = tri[(k + 2) % 3];
      auto e = (std::uint64_t(std::min(a, b)) << 32) | std::max(a, b);
      auto [it, insert] = half.emplace(e, std::pair{i, k});
      if (!insert) {
        auto [other, ok] = it->second;
        adj[i][k] = static_cast<int>(other);
        adj[other][ok] = static_cast<int>(i);
      }
    }
    double frontal = std::clamp(
        (mid.z - occiput.z) / std::max(.025 * scale, nose_tip.z - occiput.z),
        0., 1.);
    auto smooth = [](double v) {
      v = std::clamp(v, 0., 1.);
      return v * v * (3. - 2. * v);
    };
    // Convex scalp mask over nose-to-occiput coordinates. Curved M-shaped
    // hairline, recessed at temples; nape may descend below eye level. Never
    // seed brow/orbit/ear.
    double lateral = std::abs(mid.x - eyes.x) / scale;
    double temple = std::exp(-std::pow((lateral - .051) / .016, 2));
    double line = eyes.y + scale * (-.042 + (.086 + .010 * temple) *
                                                smooth((frontal - .28) / .54));
    if ((reg == Reg::Cranium || reg == Reg::Forehead ||
         reg == Reg::FaceFront) &&
        mid.y > line)
      scalp.push(i, area * (.85 + .65 * frontal));
    for (unsigned side = 0; side < 2; ++side) {
      auto ec = c.eye_centers[side];
      if (reg == (side ? Reg::BrowRight : Reg::BrowLeft) &&
          std::abs(mid.x - ec.x) < .028 * scale && mid.z > ec.z - .014 * scale)
        brows[side].push(i, area);
    }
  }
  // Fallback to brow-shaped strip ABOVE the globe, never arbitrary front face.
  for (unsigned side = 0; side < 2; ++side)
    if (brows[side].faces.empty()) {
      auto ec = c.eye_centers[side];
      for (Id j = 0; j < m.indices.size() / 3; ++j) {
        auto f = frame(m, {j, {.25f, .5f, .25f}});
        auto q = f.p - ec;
        double dx = q.x / (.026 * scale);
        if (std::abs(dx) > 1 || q.z < -.014 * scale || f.z.z < .2)
          continue;
        double y = (.022 + .006 * (1. - dx * dx)) * scale;
        if (std::abs(q.y - y) < .006 * scale)
          brows[side].push(j, 1.);
      }
    }
  auto add = [&](unsigned groom, Anchor a, Vec3 c1, Vec3 c2, Vec3 end,
                 double radius) {
    auto f = frame(m, a);
    d.fibers[groom].push_back(
        {a, {{f.local(c1), f.local(c2), f.local(end)}}, radius});
  };
  // March across actual indexed scalp triangles rather than combing through a
  // guessed ellipsoid. Adjacent-face tangent transport retains the sculpt's
  // volume.
  struct Walker {
    Id tri;
    std::array<double, 3> w;
  };
  auto advance = [&](Walker &w, Vec3 comb, double travel) {
    for (unsigned step = 0; step < 80 && travel > 1e-7; ++step) {
      std::array<Id, 3> ids{};
      for (int k = 0; k < 3; ++k)
        ids[k] = m.indices[3 * w.tri + k];
      auto a = m.vertices[ids[0]].position, e = m.vertices[ids[1]].position - a,
           f = m.vertices[ids[2]].position - a;
      auto n = unit(cross(e, f));
      auto q = comb - n * dot(comb, n);
      if (len(q) < .001)
        break;
      q = unit(q);
      double ee = dot(e, e), ff = dot(f, f), ef = dot(e, f),
             den = ee * ff - ef * ef;
      if (!(den > 1e-24))
        break;
      double dq1 = (dot(q, e) * ff - dot(q, f) * ef) / den,
             dq2 = (dot(q, f) * ee - dot(q, e) * ef) / den;
      std::array<double, 3> dw{-dq1 - dq2, dq1, dq2};
      double amount = travel;
      int edge = -1;
      for (int k = 0; k < 3; ++k)
        if (dw[k] < -1e-8) {
          double t = std::max(0., -w.w[k] / dw[k]);
          if (t < amount) {
            amount = t;
            edge = k;
          }
        }
      for (int k = 0; k < 3; ++k)
        w.w[k] += amount * dw[k];
      travel -= amount;
      if (edge < 0 || adj[w.tri][edge] < 0)
        break;
      auto j = static_cast<Id>(adj[w.tri][edge]);
      std::array<double, 3> weights{};
      double total = 0;
      for (int k = 0; k < 3; ++k) {
        auto v = m.indices[3 * j + k];
        for (int l = 0; l < 3; ++l)
          if (ids[l] == v)
            weights[k] = std::max(0., w.w[l]);
        weights[k] += 0.0000001;
        total += weights[k];
      }
      w.tri = j;
      for (int k = 0; k < 3; ++k)
        w.w[k] = weights[k] / total;
    }
  };
  auto smooth_surface = [&](const Walker &w) {
    Vec3 p{}, n{};
    for (int k = 0; k < 3; ++k) {
      auto &v = m.vertices[m.indices[3 * w.tri + k]];
      p = p + v.position * w.w[k];
      n = n + v.normal * w.w[k];
    }
    return std::pair{p, unit(n)};
  };
  for (unsigned i = 0; i < settings.scalp_strands; ++i) {
    auto root = scalp.pick(seed);
    auto f = frame(m, root);
    auto nb = native(root).barycentric;
    Walker walk{root.triangle, {nb.x, nb.y, nb.z}};
    const double sign = f.p.x - eyes.x > -.021 * scale ? 1. : -1.;
    double length = (.047 + .044 * random(seed)) * scale,
           lift = (.0026 + .0036 * random(seed)) * scale;
    double lock = std::floor((f.p.x - eyes.x) / (.012 * scale));
    double lane = .16 * std::sin(lock * 1.7);
    std::array<Vec3, 5> path{};
    path[0] = f.p;
    auto initial = smooth_surface(walk).second;
    for (unsigned j = 1; j < 5; ++j) {
      auto [p, n] = smooth_surface(walk);
      double u = j * .25;
      double front = std::clamp(
          (p.z - occiput.z) / std::max(.025 * scale, nose_tip.z - occiput.z),
          0., 1.);
      Vec3 towards = {sign * (.58 + front * .67) * (1. - u * .43) + lane,
                      -.40 - (1. - front) * .64, -.62 - .27 * u};
      // Gently sweep the frontal fringe across forehead before it meets temple
      // hair.
      if (front > .69)
        towards.z = .17 - .56 * u;
      auto projected = towards - n * dot(towards, n);
      if (len(projected) < .08)
        towards = towards + Vec3{.35 * sign, 0, 0};
      advance(walk, towards, length * .25);
      auto [next, normal] = smooth_surface(walk);
      double arch = lift * (.40 + .85 * std::sin(std::numbers::pi * u));
      path[j] = next + normal * arch;
      // A sharp saddle may arrest surface integration; finish past that edge
      // rather than generating coincident knots or inward reversal.
      if (len(path[j] - path[j - 1]) < length * .075) {
        auto last = j > 1 ? unit(path[j - 1] - path[j - 2])
                          : unit(projected + initial * .3);
        path[j] = path[j - 1] + last * length * .12 + normal * lift * .06;
      }
    }
    Strand strand;
    strand.anchor = root;
    strand.radius_m = (.00018 + .00015 * random(seed)) * scale;
    for (unsigned j = 1; j < path.size(); ++j) {
      auto edge = path[j] - path[j - 1];
      auto from =
          j == 1 ? edge + initial * (lift * .85) : (path[j] - path[j - 2]) * .5;
      auto to = j == 4 ? edge : (path[j + 1] - path[j - 1]) * .5;
      double edgeL = len(edge);
      auto control = [&](Vec3 tangent) {
        if (dot(tangent, edge) < 0)
          return edge * .20;
        double l = len(tangent);
        return tangent * (std::min(l, edgeL * 1.5) / std::max(l, 1e-12) / 3.);
      };
      strand.local_spans.push_back({f.local(path[j - 1] + control(from) - f.p),
                                    f.local(path[j] - control(to) - f.p),
                                    f.local(path[j] - f.p)});
    }
    d.fibers[0].push_back(std::move(strand));
  }
  auto edge_anchor = [&](Id a, Id b, double t) {
    auto it = edges.find({std::min(a, b), std::max(a, b)});
    need(it != edges.end(), "eyelid rim does not form skin edges");
    auto i = it->second.first;
    Anchor out{i, {0, 0, 0}};
    for (int k = 0; k < 3; ++k) {
      auto id = m.indices[3 * i + k];
      if (id == a)
        out.barycentric[k] = float(1 - t);
      if (id == b)
        out.barycentric[k] = float(t);
    }
    return out;
  };
  for (unsigned side = 0; side < 2; ++side) {
    auto sign = side ? -1. : 1.;
    for (unsigned j = 0; j < settings.brows_per_side; ++j) {
      auto a = brows[side].pick(seed);
      auto f = frame(m, a);
      double l = (.0035 + .003 * random(seed)) * scale;
      auto d0 = Vec3{sign * .65, .72, .18} * l;
      add(1, a, f.z * (.0005 * scale) + d0 * .26, d0 * .68, d0,
          (.00012 + .00006 * random(seed)) * scale);
    }
    auto &lid = c.loops.at(side ? "eye.right.upper" : "eye.left.upper");
    need(lid.size() >= 3, "missing upper eyelid path");
    std::unordered_map<Id, bool> lidset;
    for (auto v : lid)
      lidset[v] = true;
    for (Id i = 0; i < m.indices.size() / 3; ++i)
      for (int j = 0; j < 3; ++j) {
        auto a = m.indices[3 * i + j], b = m.indices[3 * i + (j + 1) % 3];
        if (lidset.contains(a) && lidset.contains(b))
          edges.try_emplace({std::min(a, b), std::max(a, b)}, std::pair{i, j});
      }
    std::vector<std::pair<Id, Id>> segments;
    for (std::size_t j = 1; j < lid.size(); ++j) {
      auto a = lid[j - 1], b = lid[j];
      if (edges.contains({std::min(a, b), std::max(a, b)}))
        segments.emplace_back(a, b);
    }
    need(!segments.empty(), "no eyelid boundary support");
    for (unsigned j = 0; j < settings.lashes_per_side; ++j) {
      double u = (j + .25 + .5 * random(seed)) / settings.lashes_per_side,
             t = u * segments.size();
      auto [i, k] = segments.at(std::min(segments.size() - 1, std::size_t(t)));
      auto a = edge_anchor(i, k, t - std::floor(t));
      double l = (.004 + .0035 * std::sin(u * std::numbers::pi)) * scale;
      add(2, a, {sign * .04 * l, .03 * l, .31 * l},
          {sign * .15 * l, .22 * l, .78 * l},
          {sign * .27 * l, .75 * l, .82 * l}, .00011 * scale);
    }
  }
  // Close a fitted vest around authored torso regions using inner/outer copies
  // AND boundary welt faces.
  d.garment.rest.name = "double-surface woven body vest";
  std::unordered_map<Id, Id> gv;
  std::map<std::pair<Id, Id>, std::pair<unsigned, std::pair<Id, Id>>> boundary;
  auto garment_vertex = [&](Id id) {
    auto [it, added] =
        gv.emplace(id, static_cast<Id>(d.garment.rest.vertices.size()));
    if (added) {
      auto v = m.vertices[id];
      auto a = at_vertex[id];
      auto f = frame(m, a);
      auto n = unit(v.normal);
      for (int layer = 0; layer < 2; ++layer) {
        double dist =
            settings.garment_clearance_m + layer * settings.garment_thickness_m;
        auto w = v;
        w.position = w.position + n * dist;
        w.normal = n * (layer ? 1 : -1);
        d.garment.rest.vertices.push_back(w);
        d.garment.binding.push_back({a, f.local(n * dist)});
      }
    }
    return it->second;
  };
  for (Id i = 0; i < m.indices.size() / 3; ++i) {
    auto r = c.triangle_regions[i];
    if (r != Reg::TorsoMid && r != Reg::TorsoUpper)
      continue;
    Id t[3];
    for (int j = 0; j < 3; ++j)
      t[j] = garment_vertex(m.indices[3 * i + j]);
    d.garment.rest.indices.insert(
        d.garment.rest.indices.end(),
        {t[0], t[2], t[1], t[0] + 1, t[1] + 1, t[2] + 1});
    for (int j = 0; j < 3; ++j) {
      auto a = t[j], b = t[(j + 1) % 3];
      auto &count = boundary[{std::min(a, b), std::max(a, b)}];
      ++count.first;
      count.second = {a, b};
    }
  }
  for (auto &[id, val] : boundary) {
    if (val.first != 1)
      continue;
    auto [a, b] = val.second;
    d.garment.rest.indices.insert(d.garment.rest.indices.end(),
                                  {a, b, b + 1, a, b + 1, a + 1});
  }
  need(!gv.empty(), "no torso garment coverage");
  // Metal spectacles: elliptical rims, central bridge, straight temple and
  // short ear hook. All offsets bound to skull vertices.
  d.eyewear.rest.name = "eyewear frames with ear seats";
  std::array<Vec3, 2> bridges{};
  std::array<Anchor, 2> bridgeAnchors{};
  auto nose = c.landmarks.at("face.nose_tip").vertex_index;
  // Fit front depth at the actual lens-rim and bridge heights (NOT at the
  // nose tip, which formerly left the rims conspicuously far in front).
  std::vector<Id> face;
  for (Id i = 0; i < c.triangle_regions.size(); ++i)
    if (character_anatomy::is_head_region(c.triangle_regions[i]))
      face.push_back(i);
  auto anterior = [&](double x, double y) {
    double highest = -std::numeric_limits<double>::infinity();
    Anchor result{};
    for (auto i : face) {
      auto p = m.vertices[m.indices[3 * i]].position,
           q = m.vertices[m.indices[3 * i + 1]].position,
           r = m.vertices[m.indices[3 * i + 2]].position;
      if (x < std::min({p.x, q.x, r.x}) || x > std::max({p.x, q.x, r.x}) ||
          y < std::min({p.y, q.y, r.y}) || y > std::max({p.y, q.y, r.y}))
        continue;
      auto e = q - p, f = r - p;
      double det = e.x * f.y - e.y * f.x;
      if (det < 1e-14)
        continue;
      double u = ((x - p.x) * f.y - (y - p.y) * f.x) / det,
             v = (e.x * (y - p.y) - e.y * (x - p.x)) / det, w = 1. - u - v;
      if (std::min({u, v, w}) < 0)
        continue;
      double z = w * p.z + u * q.z + v * r.z;
      if (z > highest) {
        highest = z;
        result = {i, {float(w), float(u), float(v)}};
      }
    }
    return std::pair{highest, result};
  };
  double front = eyes.z + c.eye_radius + .0035 * scale;
  for (auto ec : c.eye_centers)
    for (unsigned j = 0; j < 48; ++j) {
      double ang = tau * j / 48.,
             wrap = .002 * scale * std::cos(ang) * std::cos(ang);
      auto [z, hit] =
          anterior(ec.x + .025 * scale * std::cos(ang),
                   ec.y + .002 * scale + .015 * scale * std::sin(ang));
      front = std::max(front, z + .0018 * scale + wrap);
    }
  for (int j = -5; j <= 5; ++j) {
    double u = j / 5.;
    auto [z, hit] =
        anterior(eyes.x + u * .011 * scale,
                 eyes.y + (.002 + .004 * (1. - std::abs(u))) * scale);
    front = std::max(front, z + .0020 * scale);
  }
  double templeX = .086 * scale;
  for (unsigned side = 0; side < 2; ++side) {
    auto sign = side ? -1. : 1.;
    auto ec = c.eye_centers[side];
    auto ear =
        c.landmarks.at(side ? "ear.right.helix_top" : "ear.left.helix_top")
            .vertex_index;
    auto brow =
        c.landmarks.at(side ? "eye.right.upper_mid" : "eye.left.upper_mid")
            .vertex_index;
    auto fa = at_vertex[brow], ea = at_vertex[ear];
    d.ear_contacts[side] = ea;
    double rx = .025 * scale, ry = .015 * scale;
    std::vector<Vec3> ring;
    std::vector<Anchor> pt;
    for (int j = 0; j < 40; ++j) {
      double ang = tau * j / 40.;
      ring.push_back({ec.x + rx * std::cos(ang),
                      ec.y + .002 * scale + ry * std::sin(ang),
                      front - .002 * scale * std::cos(ang) * std::cos(ang)});
      pt.push_back(fa);
    }
    tube(d.eyewear, m, ring, pt, .0009 * scale, true);
    auto part = [&](std::string name) {
      d.eyewear_parts.emplace_back(d.eyewear.rest.indices.size() / 3,
                                   (side ? "right " : "left ") + name);
    };
    part("rim");
    auto hinge = ring[side ? 20 : 0], ec0 = frame(m, ea).p;
    auto seat = ec0 + Vec3{sign * .0008 * scale, .0007 * scale, 0};
    auto outer =
        Vec3{eyes.x + sign * std::max(templeX,
                                      std::abs(ec0.x - eyes.x) + .004 * scale),
             hinge.y, front - .01 * scale};
    auto hook = Vec3{outer.x, ec0.y + .004 * scale, ec0.z + .009 * scale};
    tube(d.eyewear, m, {hinge, outer, hook, seat}, {fa, fa, ea, ea},
         .0008 * scale, false);
    part("temple");
    d.temple_contact_vertices[side] =
        static_cast<Id>(d.eyewear.rest.vertices.size() - 8);
    bridges[side] = ring[side ? 0 : 20];
    bridgeAnchors[side] = fa;
    // Separate curved pad with a real nasal contact and a stalk to the medial
    // rim. Back face is sampled from the original bridge, not guessed from the
    // nose-tip landmark.
    const double px = eyes.x + sign * .0078 * scale,
                 py = eyes.y + .0008 * scale;
    auto [z0, na] = anterior(px, py);
    need(std::isfinite(z0), "no anterior nasal pad support");
    d.nasal_contacts[side] = na;
    auto &pad = d.eyewear.rest;
    const double gap = .00042 * scale, thick = .00055 * scale;
    auto pv = [&](double x, double y, double off) {
      auto [z, b] = anterior(x, y);
      need(std::isfinite(z), "nasal pad leaves bridge");
      auto f = frame(m, b);
      Vec3 q{x, y, z + off};
      auto id = static_cast<Id>(pad.vertices.size());
      pad.vertices.push_back({q, {0, 0, 1}, {0, 0}, {}});
      d.eyewear.binding.push_back({b, f.local(q - f.p)});
      return id;
    };
    auto inner = pv(px, py, gap), outerPad = pv(px, py, gap + thick);
    d.nasal_contact_vertices[side] = inner;
    Id row = static_cast<Id>(pad.vertices.size());
    for (unsigned t = 0; t < 12; ++t) {
      auto ang = tau * t / 12.;
      auto x = px + .0012 * scale * std::cos(ang),
           y = py + .0023 * scale * std::sin(ang);
      pv(x, y, gap);
      pv(x, y, gap + thick);
    }
    for (Id t = 0; t < 12; ++t) {
      auto a = row + 2 * t, b = row + 2 * ((t + 1) % 12);
      pad.indices.insert(
          pad.indices.end(),
          {inner, b, a, outerPad, a + 1, b + 1, a, b, b + 1, a, b + 1, a + 1});
    }
    part("nasal pad");
    auto p1 = pad.vertices[outerPad].position, medial = ring[side ? 1 : 19];
    auto bend = Vec3{p1.x + sign * .0018 * scale, p1.y + .0008 * scale,
                     std::max(p1.z + .001 * scale, (p1.z + medial.z) * .5)};
    tube(d.eyewear, m, {medial, bend, p1}, {fa, na, na}, .00038 * scale, false);
    part("stalk");
  }
  // A straight interpolation between medial rims cut through the convex bridge
  // despite correct pad contact. Bow in BOTH y and z and fit the entire swept
  // tube (not just its center) against a small XY neighbourhood of the nose.
  std::vector<Vec3> bow;
  std::vector<Anchor> bow_anchors;
  for (int j = 0; j <= 16; ++j) {
    double u = j / 16., h = 4 * u * (1. - u);
    auto p = bridges[0] * (1. - u) + bridges[1] * u +
             Vec3{0, .004 * h * scale, .0075 * std::sqrt(h) * scale};
    if (j && j < 16) {
      double z = -std::numeric_limits<double>::infinity();
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
          z = std::max(
              z, anterior(p.x + dx * .00095 * scale, p.y + dy * .00095 * scale)
                     .first);
      p.z = std::max(p.z, z + .00155 * scale);
    }
    bow.push_back(p);
    bow_anchors.push_back(j == 0    ? bridgeAnchors[0]
                          : j == 16 ? bridgeAnchors[1]
                                    : at_vertex[nose]);
  }
  tube(d.eyewear, m, bow, bow_anchors, .0008 * scale, false);
  d.eyewear_parts.emplace_back(d.eyewear.rest.indices.size() / 3,
                               "medial bridge");
  // Spectacles are rigid, and must not follow blinking lids, raised eyebrows or
  // smiling cheeks. Transport using a single posterior cranium frame. The two
  // ear anchors remain independent fit probes.
  const auto skull_anchor =
      at_vertex.at(c.landmarks.at("head.occiput").vertex_index);
  const auto skull_frame = frame(m, skull_anchor);
  for (std::size_t i = 0; i < d.eyewear.binding.size(); ++i)
    d.eyewear.binding[i] = {
        skull_anchor,
        skull_frame.local(d.eyewear.rest.vertices[i].position - skull_frame.p)};
  return d;
}
Evaluation evaluate(const Design &d, const Mesh &skin) {
  need(d.topology_key == key(skin), "attachment topology mismatch: bind again");
  Evaluation o;
  for (unsigned j = 0; j < 3; ++j) {
    std::vector<face_groom::Guide> guides;
    for (auto &st : d.fibers[j]) {
      auto f = frame(skin, st.anchor);
      face_groom::Guide g;
      g.root = native(st.anchor);
      g.radius_m = st.radius_m;
      for (auto &b : st.local_spans)
        g.spans.push_back({f.world(b.c1), f.world(b.c2), f.world(b.end)});
      guides.push_back(std::move(g));
    }
    face_groom::Settings s;
    s.sides = 4;
    s.tolerance_m = .00025;
    s.max_triangles = 1400000;
    o.fibers[j] = face_groom::tessellate(skin, guides, s);
    o.max_root_gap_m =
        std::max(o.max_root_gap_m, o.fibers[j].stats.max_root_gap_m);
    o.fibers[j].mesh.name = std::array<const char *, 3>{
        "scalp / tapered clumped strands", "brows / rooted fibers",
        "lashes / rooted fibers"}[j];
  }
  auto posed = [&](const AttachedMesh &src, bool garment) {
    auto m = src.rest;
    need(m.vertices.size() == src.binding.size(),
         "incomplete attachment binding");
    for (std::size_t i = 0; i < m.vertices.size(); ++i) {
      auto a = src.binding[i];
      auto f = frame(skin, a.anchor);
      auto pos = f.p + f.world(a.local_m);
      m.vertices[i].position = pos;
      if (garment) {
        double signed_clear = dot(pos - f.p, f.z);
        o.min_garment_signed_clearance_m =
            std::min(o.min_garment_signed_clearance_m, signed_clear);
        if (signed_clear < 0)
          ++o.garment_vertices_below_support;
      }
    }
    recalc(m);
    return m;
  };
  o.min_garment_signed_clearance_m = std::numeric_limits<double>::infinity();
  o.garment = posed(d.garment, true);
  o.eyewear = posed(d.eyewear, false);
  for (unsigned j = 0; j < 2; ++j)
    o.max_ear_contact_distance_m = std::max(
        o.max_ear_contact_distance_m,
        len(o.eyewear.vertices.at(d.temple_contact_vertices[j]).position -
            character_anchor_point(skin, d.ear_contacts[j])));
  for (unsigned j = 0; j < 2; ++j)
    o.max_nasal_contact_distance_m = std::max(
        o.max_nasal_contact_distance_m,
        len(o.eyewear.vertices.at(d.nasal_contact_vertices[j]).position -
            character_anchor_point(skin, d.nasal_contacts[j])));
  return o;
}
void append_scene(Scene &s, const Evaluation &e) {
  auto add = [&](Mesh m, Vec3 color, double rough, double metal, double aniso) {
    if (m.indices.empty())
      return;
    Material mt;
    mt.name = m.name;
    mt.base_color = color;
    mt.roughness = rough;
    mt.metallic = metal;
    mt.anisotropy = aniso;
    m.material = s.materials.size();
    s.materials.push_back(mt);
    s.nodes.push_back({m.name, -1, {}, {s.meshes.size()}});
    s.meshes.push_back(std::move(m));
  };
  for (std::size_t i = 0; i < 3; ++i)
    add(e.fibers[i].mesh, i ? Vec3{.024, .015, .012} : Vec3{.055, .028, .018},
        i ? .45 : .34, 0, .6);
  add(e.garment, {.045, .135, .172}, .81, 0, .2);
  add(e.eyewear, {.40, .24, .12}, .29, .78, 0);
  validate_scene(s);
}
} // namespace meshyni::character_groom

namespace meshyni::character_groom {
namespace {
struct CrossTri {
  Vec3 p[3];
  Bounds box;
};
double component(Vec3 p, int a) { return a == 0 ? p.x : a == 1 ? p.y : p.z; }
Bounds union_box(Bounds a, Bounds b) {
  return {{std::min(a.min.x, b.min.x), std::min(a.min.y, b.min.y),
           std::min(a.min.z, b.min.z)},
          {std::max(a.max.x, b.max.x), std::max(a.max.y, b.max.y),
           std::max(a.max.z, b.max.z)}};
}
bool near_boxes(Bounds a, Bounds b) {
  for (int ax = 0; ax < 3; ++ax)
    if (component(a.max, ax) + 1.e-10 < component(b.min, ax) ||
        component(b.max, ax) + 1.e-10 < component(a.min, ax))
      return false;
  return true;
}
CrossTri face_at(const Mesh &m, std::size_t i) {
  CrossTri t{};
  for (unsigned k = 0; k < 3; ++k) {
    auto p = m.vertices.at(m.indices.at(i * 3 + k)).position;
    need(std::isfinite(dot(p, p)), "nonfinite clipping input");
    t.p[k] = p;
    t.box = k ? union_box(t.box, {p, p}) : Bounds{p, p};
  }
  need(len(cross(t.p[1] - t.p[0], t.p[2] - t.p[0])) > 1e-17,
       "cannot certify degenerate clipping triangle");
  return t;
}
bool intersects(const CrossTri &a, const CrossTri &b) {
  auto sep = [&](Vec3 axis) {
    double l = len(axis);
    if (l < 1e-18)
      return false;
    axis = axis * (1. / l);
    auto interval = [&](const CrossTri &t) {
      double v0 = dot(t.p[0] - a.p[0], axis), v1 = dot(t.p[1] - a.p[0], axis),
             v2 = dot(t.p[2] - a.p[0], axis);
      return std::pair{std::min({v0, v1, v2}), std::max({v0, v1, v2})};
    };
    auto [p, q] = interval(a);
    auto [r, s] = interval(b);
    return q < r - 1e-10 || s < p - 1e-10;
  };
  Vec3 ea[3], eb[3];
  for (int k = 0; k < 3; ++k) {
    ea[k] = a.p[(k + 1) % 3] - a.p[k];
    eb[k] = b.p[(k + 1) % 3] - b.p[k];
  }
  auto na = cross(ea[0], ea[1]), nb = cross(eb[0], eb[1]);
  if (sep(na) || sep(nb))
    return false;
  for (auto e : ea) {
    if (sep(cross(na, e)))
      return false;
    for (auto f : eb)
      if (sep(cross(e, f)))
        return false;
  }
  for (auto e : eb)
    if (sep(cross(nb, e)))
      return false;
  return true;
}
struct CN {
  Bounds b;
  std::size_t lo{}, hi{}, left{}, right{};
};
std::size_t make_tree(std::vector<CN> &nodes, std::vector<CrossTri> &ts,
                      std::size_t lo, std::size_t hi) {
  Bounds b = ts[lo].box;
  for (std::size_t i = lo + 1; i < hi; ++i)
    b = union_box(b, ts[i].box);
  auto ix = nodes.size();
  nodes.push_back({b, lo, hi, 0, 0});
  if (hi - lo > 12) {
    auto ext = b.max - b.min;
    int axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : ext.y >= ext.z ? 1 : 2;
    auto mid = lo + (hi - lo) / 2;
    std::nth_element(ts.begin() + lo, ts.begin() + mid, ts.begin() + hi,
                     [=](const auto &a, const auto &b) {
                       return component(a.box.min + a.box.max, axis) <
                              component(b.box.min + b.box.max, axis);
                     });
    auto left = make_tree(nodes, ts, lo, mid);
    auto right = make_tree(nodes, ts, mid, hi);
    nodes[ix].left = left;
    nodes[ix].right = right;
  }
  return ix;
}
} // namespace
CrossingReport inspect_crossings(const Mesh &a, const Mesh &b,
                                 std::size_t budget) {
  need(a.indices.size() % 3 == 0 && b.indices.size() % 3 == 0 &&
           a.indices.size() <= 3000000 && b.indices.size() <= 3000000 &&
           budget && budget <= 50000000,
       "clipping budget outside bounds");
  CrossingReport out;
  if (a.indices.empty() || b.indices.empty())
    return out;
  std::vector<CrossTri> tris;
  tris.reserve(a.indices.size() / 3);
  for (std::size_t i = 0; i < a.indices.size() / 3; ++i)
    tris.push_back(face_at(a, i));
  std::vector<CN> nodes;
  make_tree(nodes, tris, 0, tris.size());
  std::vector<std::size_t> stack;
  for (std::size_t i = 0; i < b.indices.size() / 3; ++i) {
    auto t = face_at(b, i);
    stack.assign(1, 0);
    while (!stack.empty()) {
      auto n = nodes[stack.back()];
      stack.pop_back();
      if (!near_boxes(n.b, t.box))
        continue;
      if (n.left) {
        stack.push_back(n.left);
        stack.push_back(n.right);
        continue;
      }
      for (auto k = n.lo; k < n.hi; ++k) {
        if (!near_boxes(tris[k].box, t.box))
          continue;
        need(++out.candidate_pairs <= budget,
             "clipping candidate budget exhausted (not certified)");
        if (intersects(tris[k], t)) {
          ++out.touching_or_crossing_pairs;
          if (out.right_face_samples.size() < 32 &&
              (out.right_face_samples.empty() ||
               out.right_face_samples.back() != i))
            out.right_face_samples.push_back(i);
        }
      }
    }
  }
  return out;
}
} // namespace meshyni::character_groom
