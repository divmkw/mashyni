#include "meshyni/surface_detail.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
namespace meshyni::surface {
namespace {
using Tri = std::array<Vertex, 3>;
using Id = std::size_t;
constexpr double eps = 1e-12;
void require(bool b, const char *why) {
  if (!b)
    throw std::runtime_error(why);
}
double norm(Vec3 a) { return std::sqrt(dot(a, a)); }
Vec3 unit(Vec3 a) {
  double l = norm(a);
  require(std::isfinite(l) && l > 1e-15, "surface: degenerate direction");
  return a * (1 / l);
}
Vec2 sub(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
double det(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
double orient(Vec2 a, Vec2 b, Vec2 c) { return det(sub(b, a), sub(c, a)); }
Tri face(const Mesh &m, Id f) {
  return {m.vertices[m.indices[3 * f]], m.vertices[m.indices[3 * f + 1]],
          m.vertices[m.indices[3 * f + 2]]};
}
void check_res(unsigned r) {
  require(r >= 1 && r <= 2048, "surface: resolution outside 1..2048");
}
void check_mesh(const Mesh &m) {
  require(!m.indices.empty() && m.indices.size() % 3 == 0 &&
              m.indices.size() / 3 <= 100000 && m.vertices.size() <= 300000,
          "surface: invalid mesh/budget");
  for (auto i : m.indices)
    require(i < m.vertices.size(), "surface: vertex index out of bounds");
  for (auto &v : m.vertices) {
    for (double x : {v.position.x, v.position.y, v.position.z, v.normal.x,
                     v.normal.y, v.normal.z, v.uv.x, v.uv.y})
      require(std::isfinite(x) && std::abs(x) < 1e12,
              "surface: invalid vertex");
  }
}
Vec3 geom(const Tri &f) {
  return cross(f[1].position - f[0].position, f[2].position - f[0].position);
}
Vec3 normal(const Tri &f, double a, double b) {
  Vec3 n = f[0].normal * (1 - a - b) + f[1].normal * a + f[2].normal * b;
  Vec3 g = geom(f);
  if (norm(n) < 1e-12)
    n = g;
  return unit(dot(n, g) < 0 ? n * (-1) : n);
}
struct Bounds2 {
  double l, r, t, b;
};
Bounds2 bounds(const Tri &f) {
  return {std::min({f[0].uv.x, f[1].uv.x, f[2].uv.x}),
          std::max({f[0].uv.x, f[1].uv.x, f[2].uv.x}),
          std::min({f[0].uv.y, f[1].uv.y, f[2].uv.y}),
          std::max({f[0].uv.y, f[1].uv.y, f[2].uv.y})};
}
// Separating axes; strict interior only, so a shared edge/vertex is valid.
bool disjoint_on_edges(const Tri &a, const Tri &b) {
  const double sign = orient(a[0].uv, a[1].uv, a[2].uv) > 0 ? 1 : -1;
  for (int i = 0; i < 3; ++i) {
    double m = -std::numeric_limits<double>::infinity();
    for (auto &v : b)
      m = std::max(m, sign * orient(a[i].uv, a[(i + 1) % 3].uv, v.uv));
    if (m <= eps)
      return true;
  }
  return false;
}
struct Local {
  Vec2 p[3];
  double w, h;
};
Local flatten(const Tri &f) {
  Vec3 a = f[1].position - f[0].position, b = f[2].position - f[0].position;
  double len = norm(a), height = norm(cross(a, b));
  require(len > 1e-15 && height > 1e-20, "surface: zero-area 3D chart");
  double x = dot(a, b) / len, y = height / len, left = std::min(0., x);
  return {
      {{-left, 0}, {len - left, 0}, {x - left, y}}, std::max(len, x) - left, y};
}
} // namespace
UvReport inspect_uv(const Mesh &m, unsigned resolution) {
  check_res(resolution);
  check_mesh(m);
  UvReport s{};
  s.triangles = m.indices.size() / 3;
  s.min_texels_per_m = std::numeric_limits<double>::infinity();
  struct Entry {
    Id id;
    Bounds2 b;
  };
  std::vector<Entry> ordered;
  ordered.reserve(s.triangles);
  for (Id i = 0; i < s.triangles; ++i) {
    auto f = face(m, i);
    double a = orient(f[0].uv, f[1].uv, f[2].uv), g = norm(geom(f));
    if (a < -eps)
      ++s.flipped;
    if (std::abs(a) <= eps || g <= 1e-20)
      ++s.degenerate;
    auto box = bounds(f);
    if (box.l < 0 || box.t < 0 || box.r > 1 || box.b > 1)
      ++s.outside;
    s.summed_uv_area += .5 * std::abs(a);
    if (std::abs(a) > eps) {
      ordered.push_back({i, box});
      if (g > 1e-20) {
        double d = resolution * std::sqrt(std::abs(a) / g);
        s.min_texels_per_m = std::min(s.min_texels_per_m, d);
        s.max_texels_per_m = std::max(s.max_texels_per_m, d);
      }
    }
  }
  if (!std::isfinite(s.min_texels_per_m))
    s.min_texels_per_m = 0;
  std::sort(ordered.begin(), ordered.end(), [](auto &a, auto &b) {
    return a.b.l < b.b.l || (a.b.l == b.b.l && a.id < b.id);
  });
  // Sweep in X. The active set contains exactly the earlier intervals with
  // right edge > the current left edge. Index active Y intervals by their top
  // edge and keep the largest active bottom edge of every segment-tree node.
  // A prefix query with top < current bottom and max(bottom) > current top
  // visits exactly the strict two-dimensional AABB candidates, including
  // those from invalid/out-of-range UVs that still need diagnostics.
  // Unlike the old X-only budget, vertically disjoint strips cannot exhaust
  // the 10M narrow-phase allowance. Every surviving pair still uses the same
  // original strict-interior SAT predicate (including its epsilon).
  if (ordered.empty())
    return s;
  const Id n = ordered.size();
  std::vector<Id> y_order(n), y_rank(n);
  std::iota(y_order.begin(), y_order.end(), Id{0});
  std::sort(y_order.begin(), y_order.end(), [&](Id a, Id b) {
    const auto &x = ordered[a], &y = ordered[b];
    return x.b.t < y.b.t || (x.b.t == y.b.t && x.id < y.id);
  });
  for (Id i = 0; i < n; ++i)
    y_rank[y_order[i]] = i;
  Id leaves = 1, height = 0;
  while (leaves < n) {
    leaves *= 2;
    ++height;
  }
  constexpr Id pair_budget = 10000000;
  constexpr double inactive = -std::numeric_limits<double>::infinity();
  std::vector<double> max_bottom(2 * leaves, inactive);
  auto set_bottom = [&](Id i, double bottom) {
    Id node = leaves + y_rank[i];
    max_bottom[node] = bottom;
    while ((node /= 2) != 0)
      max_bottom[node] = std::max(max_bottom[2 * node], max_bottom[2 * node + 1]);
  };
  // At most one insertion/removal per triangle; tie by original sweep index
  // for deterministic traversal. Endpoints touching only at X or Y are
  // excluded just as in the original sweep.
  using Expiry = std::pair<double, Id>;
  std::priority_queue<Expiry, std::vector<Expiry>, std::greater<Expiry>> expiry;
  Id candidates = 0, visits = 0;
  // A visited internal node either contains a reported leaf, shares the one
  // prefix-boundary path, or is a pruned child of such a node. Hence this
  // explicit bound covers tree traversal for every accepted exact pair plus
  // every query, independent of the magnitude or aspect ratio of UVs.
  const Id visit_budget = 2 * (height + 1) * (n + pair_budget + 1);
  for (Id i = 0; i < n; ++i) {
    const auto &e = ordered[i];
    while (!expiry.empty() && expiry.top().first <= e.b.l) {
      set_bottom(expiry.top().second, inactive);
      expiry.pop();
    }
    const Id prefix = static_cast<Id>(std::lower_bound(
        y_order.begin(), y_order.end(), e.b.b, [&](Id j, double bottom) {
          return ordered[j].b.t < bottom;
        }) - y_order.begin());
    const auto a = face(m, e.id);
    auto query = [&](auto &&self, Id node, Id lo, Id hi) -> void {
      require(++visits <= visit_budget, "surface: UV broad-phase visit budget exceeded");
      if (lo >= prefix || max_bottom[node] <= e.b.t)
        return;
      if (hi - lo == 1) {
        require(++candidates <= pair_budget,
                "surface: UV overlap comparison budget exceeded");
        const auto b = face(m, ordered[y_order[lo]].id);
        if (!disjoint_on_edges(a, b) && !disjoint_on_edges(b, a))
          ++s.overlapping_pairs;
        return;
      }
      const Id mid = lo + (hi - lo) / 2;
      self(self, 2 * node, lo, mid);
      self(self, 2 * node + 1, mid, hi);
    };
    if (prefix)
      query(query, 1, 0, leaves);
    set_bottom(i, e.b.b);
    expiry.emplace(e.b.r, i);
  }
  return s;
}
Mesh pack_charts(const Mesh &m, unsigned resolution, unsigned padding_px) {
  check_mesh(m);
  check_res(resolution);
  Id count = m.indices.size() / 3;
  unsigned grid = unsigned(std::ceil(std::sqrt(double(count))));
  double cell = 1. / grid, pad = double(padding_px) / resolution,
         room = cell - 2 * pad;
  require(room > 1. / resolution, "surface: atlas too small for chart gutters");
  std::vector<Local> locals;
  locals.reserve(count);
  double extent = 0;
  for (Id i = 0; i < count; ++i) {
    auto l = flatten(face(m, i));
    extent = std::max({extent, l.w, l.h});
    locals.push_back(l);
  }
  double scale = room / extent;
  Mesh out;
  out.name = m.name;
  out.material = m.material;
  out.vertices.reserve(count * 3);
  out.indices.reserve(count * 3);
  for (Id i = 0; i < count; ++i) {
    auto f = face(m, i);
    auto l = locals[i];
    double left = (i % grid) * cell + (cell - scale * l.w) * .5,
           top = (i / grid) * cell + (cell - scale * l.h) * .5;
    for (int k = 0; k < 3; ++k) {
      auto v = f[k];
      v.uv = {left + l.p[k].x * scale, top + l.p[k].y * scale};
      v.tangent.reset();
      out.indices.push_back(static_cast<unsigned>(out.vertices.size()));
      out.vertices.push_back(v);
    }
  }
  require(inspect_uv(out, resolution).valid(),
          "surface: packed chart below UV tolerance or overlap");
  return out;
}
Bake bake_detail(const Mesh &low, const Mesh &high, unsigned r, double cage) {
  check_res(r);
  check_mesh(high);
  require(r <= 1024, "surface: bake resolution exceeds 1024");
  require(cage > 0 && cage <= 1e6 && std::isfinite(cage),
          "surface: invalid bake cage");
  auto uv = inspect_uv(low, r);
  require(
      uv.valid(),
      "surface: low mesh requires valid, nonoverlapping, positive UV charts");
  // Precompute high triangle frames; cap time using the low UV bounds, before
  // allocation.
  struct High {
    Tri f;
    Vec3 e1, e2;
  };
  std::vector<High> hi;
  hi.reserve(high.indices.size() / 3);
  for (Id i = 0; i < high.indices.size() / 3; ++i) {
    auto f = face(high, i);
    require(norm(geom(f)) > 1e-20, "surface: zero-area high face");
    hi.push_back(
        {f, f[1].position - f[0].position, f[2].position - f[0].position});
  }
  auto box = [&](const Tri &f) {
    auto b = bounds(f);
    return std::array<int, 4>{
        std::max(0, int(std::ceil(b.l * r - .5))),
        std::min(int(r) - 1, int(std::floor(b.r * r - .5))),
        std::max(0, int(std::ceil(b.t * r - .5))),
        std::min(int(r) - 1, int(std::floor(b.b * r - .5)))};
  };
  Id cost = 0;
  for (Id i = 0; i < uv.triangles; ++i) {
    auto w = box(face(low, i));
    cost += Id(std::max(0, w[1] - w[0] + 1)) * std::max(0, w[3] - w[2] + 1);
    require(cost <= 40000000 / hi.size(),
            "surface: bake intersection budget exceeded");
  }
  Bake o;
  o.resolution = r;
  o.normal_rgb.assign(Id(r) * r, {.5, .5, 1});
  o.displacement_m.assign(Id(r) * r, 0);
  o.mask.assign(Id(r) * r, 0);
  for (Id i = 0; i < uv.triangles; ++i) {
    auto f = face(low, i);
    auto w = box(f);
    auto d1 = sub(f[1].uv, f[0].uv), d2 = sub(f[2].uv, f[0].uv);
    double area = det(d1, d2);
    Vec3 e1 = f[1].position - f[0].position, e2 = f[2].position - f[0].position,
         dpdu = (e1 * d2.y - e2 * d1.y) * (1 / area),
         dpdv = (e2 * d1.x - e1 * d2.x) * (1 / area);
    for (int y = w[2]; y <= w[3]; ++y)
      for (int x = w[0]; x <= w[1]; ++x) {
        Id p = Id(y) * r + x;
        if (o.mask[p])
          continue;
        Vec2 s = sub({(x + .5) / r, (y + .5) / r}, f[0].uv);
        double a = det(s, d2) / area, b = det(d1, s) / area;
        if (a < -eps || b < -eps || a + b > 1 + eps)
          continue;
        ++o.covered;
        o.mask[p] = 1;
        Vec3 origin = f[0].position + e1 * a + e2 * b, n = normal(f, a, b);
        double best = cage;
        bool found = false;
        Vec3 hn{};
        double dist = 0;
        for (auto &h : hi) {
          Vec3 pv = cross(n, h.e2);
          double determinant = dot(h.e1, pv);
          if (std::abs(determinant) <= 1e-12 * norm(h.e1) * norm(h.e2))
            continue;
          Vec3 off = origin - h.f[0].position, q = cross(off, h.e1);
          double u = dot(off, pv) / determinant, v = dot(n, q) / determinant,
                 delta = dot(h.e2, q) / determinant;
          if (u < -eps || v < -eps || u + v > 1 + eps ||
              std::abs(delta) > best || (found && std::abs(delta) == best))
            continue;
          Vec3 candidate = normal(h.f, u, v);
          if (dot(candidate, n) <= 0.)
            continue;
          best = std::abs(delta);
          dist = delta;
          hn = candidate;
          found = true;
        }
        if (!found) {
          ++o.missed;
          continue;
        }
        Vec3 t = dpdu - n * dot(n, dpdu);
        require(norm(t) > 1e-15, "surface: invalid tangent frame");
        t = unit(t);
        Vec3 bt = cross(n, t);
        if (dot(bt, dpdv) < 0)
          bt = bt * (-1);
        auto encode = [](double x) { return std::clamp(.5 + .5 * x, 0., 1.); };
        o.normal_rgb[p] = {encode(dot(hn, t)), encode(dot(hn, bt)),
                           encode(dot(hn, n))};
        o.displacement_m[p] = static_cast<float>(dist);
        o.mask[p] = 2;
        ++o.hit;
      }
  }
  return o;
}
} // namespace meshyni::surface
