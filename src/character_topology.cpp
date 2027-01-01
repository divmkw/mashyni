#include "meshyni/character_topology.hpp"
#include "meshyni/facial_pose.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace meshyni::character_topology {
namespace {

using Id = std::uint32_t;
using EdgeKey = std::pair<Id, Id>;
using J = nlohmann::json;
constexpr double kPi = std::numbers::pi;
constexpr double kUvEps = 1e-12;
constexpr std::size_t kMaxMeshVerts = 500000;
constexpr std::size_t kMaxMeshTris = 500000;

[[noreturn]] void fail(const std::string& msg) {
  throw std::invalid_argument("character_topology: " + msg);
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
EdgeKey make_edge(Id a, Id b) { return a < b ? EdgeKey{a, b} : EdgeKey{b, a}; }
std::uint64_t pack_edge(Id a, Id b) {
  Id lo = std::min(a, b), hi = std::max(a, b);
  return (std::uint64_t(lo) << 32) | std::uint64_t(hi);
}
Vec2 sub2(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
double det2(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
double dot2_helper(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
double orient2(Vec2 a, Vec2 b, Vec2 c) { return det2(sub2(b, a), sub2(c, a)); }

struct Dsu {
  std::vector<Id> p;
  std::vector<std::uint8_t> r;
  explicit Dsu(std::size_t n) : p(n), r(n, 0) { std::iota(p.begin(), p.end(), Id(0)); }
  Id find(Id x) {
    while (p[x] != x) {
      p[x] = p[p[x]];
      x = p[x];
    }
    return x;
  }
  bool unite(Id a, Id b) {
    a = find(a);
    b = find(b);
    if (a == b)
      return false;
    if (r[a] < r[b])
      std::swap(a, b);
    p[b] = a;
    if (r[a] == r[b])
      ++r[a];
    return true;
  }
};

void validate_mesh_basic(const Mesh& m) {
  need(!m.vertices.empty() && m.vertices.size() <= kMaxMeshVerts,
       "mesh empty or exceeds vertex budget");
  need(!m.indices.empty() && m.indices.size() % 3 == 0 &&
           m.indices.size() / 3 <= kMaxMeshTris,
       "mesh empty, non-triangular, or exceeds triangle budget");
  for (const auto& v : m.vertices) {
    need(fin(v.position) && fin(v.normal) && fin(v.uv), "nonfinite vertex attribute");
    need(std::abs(v.position.x) <= 1e12 && std::abs(v.position.y) <= 1e12 &&
             std::abs(v.position.z) <= 1e12,
         "vertex coordinate magnitude out of bounds");
    if (v.tangent) {
      need(fin({v.tangent->x, v.tangent->y, v.tangent->z}) && fin(v.tangent->w),
           "nonfinite tangent");
    }
  }
  for (Id idx : m.indices)
    need(idx < m.vertices.size(), "mesh index out of bounds");
}

// Normal accumulation is canonical across UV splits, so a chart boundary
// never creates a shading edge. Corner weighting is independent of tessellation.
void rebuild_normals_in_place(Mesh& m, std::span<const Id> split_to_canonical = {}) {
  std::vector<Vec3> accum(m.vertices.size());
  auto canon=[&](Id i){return split_to_canonical.empty()?i:split_to_canonical[i];};
  for(size_t f=0;f<m.indices.size();f+=3) for(size_t k=0;k<3;++k) {
    Id i=m.indices[f+k], j=m.indices[f+(k+1)%3], l=m.indices[f+(k+2)%3];
    Vec3 u=m.vertices[j].position-m.vertices[i].position,v=m.vertices[l].position-m.vertices[i].position;
    Vec3 n=cross(u,v);double area=len(n);
    if(area>1e-20)accum[canon(i)]=accum[canon(i)]+n*(std::atan2(area,dot(u,v))/area);
  }
  for(auto& n:accum)n=unit_safe(n);
  // A strongly concave or elongated QEM fan can make its corner-weighted
  // centroid shading normal face inward even when no triangle has flipped.
  // Project only violating average normals toward the oriented face normal.
  // The least common shift is found by monotone bisection, with normalization
  // at each trial; neighboring fans and both chart copies share the same DOFs.
  constexpr double margin=1e-5;
  for(unsigned pass=0;pass<48;++pass){
    bool changed=false;
    for(size_t f=0;f<m.indices.size();f+=3){
      Id i=m.indices[f],j=m.indices[f+1],k=m.indices[f+2];
      const auto fn=unit_safe(cross(m.vertices[j].position-m.vertices[i].position,
                                    m.vertices[k].position-m.vertices[i].position));
      if(dot(fn,fn)<.5)continue; // Degenerate geometry is rejected by its own validator.
      const std::array<Id,3> corners={canon(i),canon(j),canon(k)};
      if(dot(fn,accum[corners[0]]+accum[corners[1]]+accum[corners[2]])>0.)continue;
      double lo=0.,hi=2.;
      for(unsigned q=0;q<28;++q){
        const double mid=(lo+hi)*.5;
        double score=0.;
        for(Id id:corners)score+=dot(fn,unit_safe(accum[id]+fn*mid));
        if(score<margin)lo=mid;else hi=mid;
      }
      for(Id id:corners)accum[id]=unit_safe(accum[id]+fn*hi);
      changed=true;
    }
    if(!changed)break;
  }
  for(Id i=0;i<m.vertices.size();++i){m.vertices[i].normal=accum[canon(i)];m.vertices[i].tangent.reset();}
}

// ============================================================================
// BVH-Accelerated Triangle Self-Intersection Scanner
// (Equivalent geometric predicate to geometry::check_intersections, with
// canonical vertex ID support so UV seams never trigger false self-hits.)
// ============================================================================
struct BvhTri {
  std::array<Id, 3> can_ids{};
  std::array<Vec3, 3> p{};
  Vec3 n{};
  Vec3 lo{};
  Vec3 hi{};
  Vec3 centroid{};
};

struct BvhNode {
  Vec3 lo{};
  Vec3 hi{};
  int left{-1};
  int right{-1};
  std::size_t first{};
  std::size_t count{};
};

bool near_segment(Vec3 p, Vec3 a, Vec3 b, double t) {
  Vec3 v = b - a;
  double d2 = dot(v, v);
  double u = d2 > 0.0 ? std::clamp(dot(p - a, v) / d2, 0.0, 1.0) : 0.0;
  return len((p - a) - v * u) <= t;
}

bool point_in_tri(Vec3 p, const BvhTri& a, double tol) {
  for (int i = 0; i < 3; ++i) {
    Vec3 edge = a.p[(i + 1) % 3] - a.p[i];
    if (dot(cross(edge, p - a.p[i]), a.n) < -tol * len(edge))
      return false;
  }
  return true;
}

double at3(Vec3 v, unsigned axis) { return axis == 0 ? v.x : (axis == 1 ? v.y : v.z); }

bool tris_collide(const BvhTri& a, const BvhTri& b, double t) {
  std::vector<Vec3> shared;
  shared.reserve(3);
  for (unsigned i = 0; i < 3; ++i) {
    for (unsigned j = 0; j < 3; ++j) {
      if (a.can_ids[i] == b.can_ids[j])
        shared.push_back(a.p[i]);
    }
  }
  if (shared.size() >= 3)
    return true;
  auto beyond = [&](Vec3 p) {
    if (shared.empty())
      return true;
    if (shared.size() == 1)
      return len(p - shared[0]) > t;
    return !near_segment(p, shared[0], shared[1], t);
  };
  auto dist = [](Vec3 p, const BvhTri& q) { return dot(p - q.p[0], q.n); };
  auto one_side = [&](const BvhTri& p, const BvhTri& q) {
    double lo = dist(p.p[0], q), hi = lo;
    for (int j = 1; j < 3; ++j) {
      double d = dist(p.p[j], q);
      lo = std::min(lo, d);
      hi = std::max(hi, d);
    }
    return lo > t || hi < -t;
  };
  if (one_side(a, b) || one_side(b, a))
    return false;
  auto endpoints = [&](const BvhTri& p, const BvhTri& q) {
    for (int i = 0; i < 3; ++i) {
      Vec3 v = p.p[i], w = p.p[(i + 1) % 3];
      double da = dist(v, q), db = dist(w, q);
      if (std::abs(da) <= t && point_in_tri(v, q, t) && beyond(v))
        return true;
      if ((da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0)) {
        Vec3 hit = v + (w - v) * (da / (da - db));
        if (point_in_tri(hit, q, t) && beyond(hit))
          return true;
      }
    }
    return false;
  };
  if (endpoints(a, b) || endpoints(b, a))
    return true;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Vec3 p = a.p[i], q = b.p[j];
      Vec3 u = a.p[(i + 1) % 3] - p, v = b.p[(j + 1) % 3] - q, w = q - p;
      Vec3 axis = cross(u, v);
      unsigned k = 0;
      for (unsigned c = 1; c < 3; ++c) {
        if (std::abs(at3(axis, c)) > std::abs(at3(axis, k)))
          k = c;
      }
      double den = at3(axis, k);
      if (den == 0.0)
        continue;
      double s = at3(cross(w, v), k) / den;
      double r = at3(cross(w, u), k) / den;
      if (s < 0.0 || s > 1.0 || r < 0.0 || r > 1.0)
        continue;
      Vec3 pa = p + u * s, pb = q + v * r;
      if (len(pa - pb) <= t && beyond(pa))
        return true;
    }
  }
  return false;
}

bool boxes_overlap(Vec3 alo, Vec3 ahi, Vec3 blo, Vec3 bhi, double pad) {
  return alo.x <= bhi.x + pad && ahi.x >= blo.x - pad &&
         alo.y <= bhi.y + pad && ahi.y >= blo.y - pad &&
         alo.z <= bhi.z + pad && ahi.z >= blo.z - pad;
}

struct IntersectionScanResult {
  std::size_t comparisons{};
  std::size_t intersections{};
};

IntersectionScanResult scan_self_intersections_bvh(
    const Mesh& m,
    std::span<const Id> split_to_canonical,
    double tol,
    std::size_t budget) {
  const std::size_t nf = m.indices.size() / 3;
  std::vector<BvhTri> tris;
  tris.reserve(nf);
  for (std::size_t f = 0; f < nf; ++f) {
    BvhTri bt;
    for (int i = 0; i < 3; ++i) {
      Id vid = m.indices[3 * f + i];
      bt.can_ids[i] = split_to_canonical.empty() ? vid : split_to_canonical[vid];
      bt.p[i] = m.vertices[vid].position;
    }
    Vec3 u = bt.p[1] - bt.p[0], v = bt.p[2] - bt.p[0], n = cross(u, v);
    double max_e = std::max({len(u), len(v), len(v - u)});
    need(len(n) > tol * max_e, "cannot certify self-intersections with degenerate triangles");
    bt.n = unit_safe(n);
    bt.lo = {std::min({bt.p[0].x, bt.p[1].x, bt.p[2].x}),
             std::min({bt.p[0].y, bt.p[1].y, bt.p[2].y}),
             std::min({bt.p[0].z, bt.p[1].z, bt.p[2].z})};
    bt.hi = {std::max({bt.p[0].x, bt.p[1].x, bt.p[2].x}),
             std::max({bt.p[0].y, bt.p[1].y, bt.p[2].y}),
             std::max({bt.p[0].z, bt.p[1].z, bt.p[2].z})};
    bt.centroid = (bt.p[0] + bt.p[1] + bt.p[2]) * (1.0 / 3.0);
    tris.push_back(bt);
  }
  if (tris.empty())
    return {};

  std::vector<std::size_t> order(nf);
  std::iota(order.begin(), order.end(), std::size_t(0));
  std::vector<BvhNode> nodes;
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
    const std::size_t n = end - begin;
    if (n <= 4 || depth >= 56) {
      nodes[id].first = begin;
      nodes[id].count = n;
      return id;
    }
    Vec3 ext = chi - clo;
    int axis = 0;
    if (ext.y > ext.x && ext.y >= ext.z)
      axis = 1;
    else if (ext.z > ext.x && ext.z >= ext.y)
      axis = 2;
    std::size_t mid = begin + n / 2;
    std::nth_element(order.begin() + static_cast<std::ptrdiff_t>(begin),
                     order.begin() + static_cast<std::ptrdiff_t>(mid),
                     order.begin() + static_cast<std::ptrdiff_t>(end),
                     [&](std::size_t a, std::size_t b) {
                       return at3(tris[a].centroid, static_cast<unsigned>(axis)) <
                              at3(tris[b].centroid, static_cast<unsigned>(axis));
                     });
    int l = self(self, begin, mid, depth + 1);
    int r = self(self, mid, end, depth + 1);
    nodes[id].left = l;
    nodes[id].right = r;
    return id;
  };
  build(build, 0, nf, 0);

  IntersectionScanResult res;
  std::vector<int> stack;
  stack.reserve(128);
  for (std::size_t i = 0; i < nf; ++i) {
    const auto& a = tris[order[i]];
    stack.clear();
    stack.push_back(0);
    while (!stack.empty()) {
      int nid = stack.back();
      stack.pop_back();
      const auto& nd = nodes[nid];
      if (!boxes_overlap(a.lo, a.hi, nd.lo, nd.hi, tol))
        continue;
      if (nd.count > 0) {
        for (std::size_t k = nd.first; k < nd.first + nd.count; ++k) {
          if (k <= i)
            continue;
          need(res.comparisons < budget, "intersection pair budget exhausted");
          ++res.comparisons;
          const auto& b = tris[order[k]];
          if (boxes_overlap(a.lo, a.hi, b.lo, b.hi, tol) && tris_collide(a, b, tol))
            ++res.intersections;
        }
      } else {
        if (nd.left >= 0)
          stack.push_back(nd.left);
        if (nd.right >= 0)
          stack.push_back(nd.right);
      }
    }
  }
  return res;
}

// ============================================================================
// Globe Clearance & UV Helper Routines
// ============================================================================
double seg_dist(Vec3 p, Vec3 a, Vec3 b) {
  Vec3 ab = b - a;
  double d2 = dot(ab, ab);
  double t = d2 > 0.0 ? std::clamp(dot(p - a, ab) / d2, 0.0, 1.0) : 0.0;
  return len(p - (a + ab * t));
}

double tri_point_dist(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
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

double compute_globe_clearance(const Mesh& skin, Vec3 center, double radius) {
  double best = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < skin.indices.size(); k += 3) {
    const Vec3 a = skin.vertices[skin.indices[k]].position;
    const Vec3 b = skin.vertices[skin.indices[k + 1]].position;
    const Vec3 c = skin.vertices[skin.indices[k + 2]].position;
    double dx = center.x < std::min({a.x, b.x, c.x})
                    ? std::min({a.x, b.x, c.x}) - center.x
                    : (center.x > std::max({a.x, b.x, c.x})
                           ? center.x - std::max({a.x, b.x, c.x})
                           : 0.0);
    double dy = center.y < std::min({a.y, b.y, c.y})
                    ? std::min({a.y, b.y, c.y}) - center.y
                    : (center.y > std::max({a.y, b.y, c.y})
                           ? center.y - std::max({a.y, b.y, c.y})
                           : 0.0);
    double dz = center.z < std::min({a.z, b.z, c.z})
                    ? std::min({a.z, b.z, c.z}) - center.z
                    : (center.z > std::max({a.z, b.z, c.z})
                           ? center.z - std::max({a.z, b.z, c.z})
                           : 0.0);
    if (std::hypot(dx, dy, dz) >= best)
      continue;
    best = std::min(best, tri_point_dist(center, a, b, c));
  }
  return best - radius;
}

struct UvTriBox {
  double l, r, t, b;
};

bool uv_disjoint_on_edges(const std::array<Vec2, 3>& a, const std::array<Vec2, 3>& b) {
  const double sign = orient2(a[0], a[1], a[2]) > 0.0 ? 1.0 : -1.0;
  for (int i = 0; i < 3; ++i) {
    double m = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < 3; ++k)
      m = std::max(m, sign * orient2(a[i], a[(i + 1) % 3], b[k]));
    if (m <= kUvEps)
      return true;
  }
  return false;
}

// Compute 2D triangle singular values (stretch metric) for a 3D -> 2D triangle map.
std::pair<double, double> triangle_singular_values(Vec3 p0, Vec3 p1, Vec3 p2,
                                                   Vec2 u0, Vec2 u1, Vec2 u2) {
  Vec3 e1 = p1 - p0, e2 = p2 - p0;
  Vec2 d1 = sub2(u1, u0), d2 = sub2(u2, u0);
  double det_uv = det2(d1, d2);
  if (std::abs(det_uv) <= 1e-18)
    return {1e6, 1e6};
  // Surface partial derivatives dp/du, dp/dv (Jacobian J: R^2 -> R^3):
  Vec3 dpdu = (e1 * d2.y - e2 * d1.y) * (1.0 / det_uv);
  Vec3 dpdv = (e2 * d1.x - e1 * d2.x) * (1.0 / det_uv);
  double a = dot(dpdu, dpdu), b = dot(dpdu, dpdv), c = dot(dpdv, dpdv);
  double trace = a + c;
  double disc = std::sqrt(std::max(0.0, (a - c) * (a - c) + 4.0 * b * b));
  double lmax = std::sqrt(std::max(0.0, 0.5 * (trace + disc)));
  double lmin = std::sqrt(std::max(0.0, 0.5 * (trace - disc)));
  return {lmax, lmin}; // metres per unit UV
}

// ============================================================================
// Topological Diskifier + Floater Mean-Value UV Unwrapper + Skyline Packer
// ============================================================================
struct ChartMesh {
  std::string name;
  std::vector<Id> global_tri_indices;
  std::vector<Id> local_to_orig_vert;
  std::vector<Id> local_to_canonical_vert;
  std::vector<Vec3> positions;
  std::vector<Vec2> uvs;
  std::vector<std::array<Id, 3>> tris;
  std::vector<character_anatomy::SemanticRegion> regions;
  double density_weight{1.0};
  double surface_area_m2{0.0};
  std::optional<Vec3> up_hint; // optional world-up/dorsal hint for upright UV orientation
};

struct BoundaryLoopInfo {
  std::vector<Id> verts;
  std::vector<Id> halfedges; // outgoing boundary halfedge from verts[k]
};

struct SubMeshTopology {
  bool manifold{false};
  std::size_t components{0};
  std::size_t nonmanifold_edges{0};
  std::size_t nonmanifold_vertices{0};
  std::vector<Id> twins;
  std::vector<BoundaryLoopInfo> boundary_loops;
  long long euler_chi{0};
};

SubMeshTopology inspect_submesh(std::size_t nv, const std::vector<std::array<Id, 3>>& tris) {
  SubMeshTopology r;
  const std::size_t nf = tris.size();
  r.twins.assign(3 * nf, geometry::no_halfedge);
  std::map<EdgeKey, std::vector<Id>> edge_uses;
  Dsu face_dsu(nf), vert_fans(3 * nf);

  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k) {
      Id h = static_cast<Id>(3 * f + k);
      Id u = tris[f][k];
      Id v = tris[f][(k + 1) % 3];
      edge_uses[make_edge(u, v)].push_back(h);
    }
  }
  for (const auto& [ek, uses] : edge_uses) {
    (void)ek;
    if (uses.size() > 2) {
      ++r.nonmanifold_edges;
      continue;
    }
    if (uses.size() == 2) {
      Id h0 = uses[0], h1 = uses[1];
      Id f0 = h0 / 3, f1 = h1 / 3;
      face_dsu.unite(f0, f1);
      Id u0 = tris[f0][h0 % 3], u1 = tris[f1][h1 % 3];
      if (u0 == u1) {
        // Winding conflict.
        ++r.nonmanifold_edges;
        continue;
      }
      r.twins[h0] = h1;
      r.twins[h1] = h0;
      Id nh0 = static_cast<Id>(3 * f0 + (h0 + 1) % 3);
      Id nh1 = static_cast<Id>(3 * f1 + (h1 + 1) % 3);
      vert_fans.unite(h0, nh1);
      vert_fans.unite(nh0, h1);
    }
  }

  std::vector<Id> first_fan(nv, geometry::no_halfedge);
  std::vector<bool> split_v(nv, false);
  for (std::size_t h = 0; h < 3 * nf; ++h) {
    Id v = tris[h / 3][h % 3];
    Id root = vert_fans.find(static_cast<Id>(h));
    if (first_fan[v] == geometry::no_halfedge)
      first_fan[v] = root;
    else if (first_fan[v] != root)
      split_v[v] = true;
  }
  for (bool s : split_v)
    if (s)
      ++r.nonmanifold_vertices;

  std::set<Id> comp_roots;
  for (std::size_t f = 0; f < nf; ++f)
    comp_roots.insert(face_dsu.find(static_cast<Id>(f)));
  r.components = comp_roots.size();

  // Trace boundary loops along boundary halfedges (following vertex continuity):
  std::vector<std::vector<Id>> out_bhe(nv);
  for (std::size_t h = 0; h < 3 * nf; ++h) {
    if (r.twins[h] == geometry::no_halfedge) {
      Id u = tris[h / 3][h % 3];
      out_bhe[u].push_back(static_cast<Id>(h));
    }
  }
  std::vector<bool> used_bhe(3 * nf, false);
  for (std::size_t h = 0; h < 3 * nf; ++h) {
    if (r.twins[h] != geometry::no_halfedge || used_bhe[h])
      continue;
    BoundaryLoopInfo loop;
    Id cur_h = static_cast<Id>(h);
    bool clean = true;
    while (!used_bhe[cur_h]) {
      used_bhe[cur_h] = true;
      Id u = tris[cur_h / 3][cur_h % 3];
      Id v = tris[cur_h / 3][(cur_h + 1) % 3];
      loop.verts.push_back(u);
      loop.halfedges.push_back(cur_h);
      if (out_bhe[v].empty()) {
        clean = false;
        break;
      }
      // Pick unused outgoing boundary halfedge from v (prefer next around fan if >1).
      Id next_h = geometry::no_halfedge;
      for (Id cand : out_bhe[v]) {
        if (!used_bhe[cand]) {
          next_h = cand;
          break;
        }
      }
      if (next_h == geometry::no_halfedge)
        break;
      cur_h = next_h;
    }
    if (!clean || loop.verts.size() < 3)
      ++r.nonmanifold_vertices;
    r.boundary_loops.push_back(std::move(loop));
  }

  std::set<Id> used_verts;
  for (const auto& t : tris)
    for (Id v : t)
      used_verts.insert(v);
  r.euler_chi = static_cast<long long>(used_verts.size()) -
                static_cast<long long>(edge_uses.size()) +
                static_cast<long long>(nf);
  r.manifold = (r.nonmanifold_edges == 0 && r.nonmanifold_vertices == 0 &&
                r.components == 1);
  return r;
}

// Split a submesh along a set of cut edges (and split any pinched/non-manifold
// vertices by incident face-fans!) so every face-fan gets its own local vertex.
void split_chart_along_cut_edges(ChartMesh& cm,
                                 const std::set<EdgeKey>& cut_edges,
                                 std::vector<ExplicitSeamEdge>* seams_out,
                                 SeamKind seam_kind) {
  const std::size_t nf = cm.tris.size();
  const std::size_t nv = cm.positions.size();
  std::map<EdgeKey, std::vector<Id>> edge_uses;
  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k) {
      Id h = static_cast<Id>(3 * f + k);
      edge_uses[make_edge(cm.tris[f][k], cm.tris[f][(k + 1) % 3])].push_back(h);
    }
  }
  Dsu corner_dsu(3 * nf);
  for (const auto& [ek, uses] : edge_uses) {
    if (uses.size() != 2)
      continue;
    if (cut_edges.contains(ek)) {
      if (seams_out) {
        Id c0 = cm.local_to_canonical_vert[ek.first];
        Id c1 = cm.local_to_canonical_vert[ek.second];
        seams_out->push_back({std::min(c0, c1), std::max(c0, c1), seam_kind});
      }
      continue; // DO NOT stitch across cut edge!
    }
    Id h0 = uses[0], h1 = uses[1];
    Id f0 = h0 / 3, f1 = h1 / 3;
    Id nh0 = static_cast<Id>(3 * f0 + (h0 + 1) % 3);
    Id nh1 = static_cast<Id>(3 * f1 + (h1 + 1) % 3);
    corner_dsu.unite(h0, nh1);
    corner_dsu.unite(nh0, h1);
  }
  // Assign new vertex index per (old_vertex, fan_root):
  std::vector<std::map<Id, Id>> fan_to_new(nv);
  std::vector<Vec3> new_pos;
  std::vector<Id> new_orig;
  std::vector<Id> new_can;
  new_pos.reserve(nv + cut_edges.size());
  new_orig.reserve(nv + cut_edges.size());
  new_can.reserve(nv + cut_edges.size());

  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k) {
      Id h = static_cast<Id>(3 * f + k);
      Id old_v = cm.tris[f][k];
      Id root = corner_dsu.find(h);
      auto [it, ins] = fan_to_new[old_v].emplace(root, static_cast<Id>(new_pos.size()));
      if (ins) {
        new_pos.push_back(cm.positions[old_v]);
        new_orig.push_back(cm.local_to_orig_vert[old_v]);
        new_can.push_back(cm.local_to_canonical_vert[old_v]);
      }
      cm.tris[f][k] = it->second;
    }
  }
  cm.positions = std::move(new_pos);
  cm.local_to_orig_vert = std::move(new_orig);
  cm.local_to_canonical_vert = std::move(new_can);
  cm.uvs.assign(cm.positions.size(), Vec2{});
}

// Split a submesh into connected face components; also separate non-manifold edges.
std::vector<ChartMesh> split_connected_chart_pieces(const ChartMesh& in) {
  const std::size_t nf = in.tris.size();
  if (nf == 0)
    return {};
  std::map<EdgeKey, std::vector<Id>> edge_faces;
  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k) {
      edge_faces[make_edge(in.tris[f][k], in.tris[f][(k + 1) % 3])].push_back(
          static_cast<Id>(f));
    }
  }
  Dsu dsu(nf);
  for (const auto& [ek, fs] : edge_faces) {
    (void)ek;
    if (fs.size() == 2)
      dsu.unite(fs[0], fs[1]);
  }
  std::map<Id, std::vector<Id>> groups;
  for (std::size_t f = 0; f < nf; ++f)
    groups[dsu.find(static_cast<Id>(f))].push_back(static_cast<Id>(f));

  if (groups.size() == 1)
    return {in};

  std::vector<ChartMesh> out;
  int idx = 0;
  for (const auto& [root, fids] : groups) {
    (void)root;
    ChartMesh sub;
    sub.name = in.name + (groups.size() > 1 ? ("_" + std::to_string(idx++)) : "");
    sub.regions = in.regions;
    sub.density_weight = in.density_weight;
    sub.up_hint = in.up_hint;
    std::unordered_map<Id, Id> vmap;
    for (Id fid : fids) {
      sub.global_tri_indices.push_back(in.global_tri_indices[fid]);
      std::array<Id, 3> nt{};
      for (int k = 0; k < 3; ++k) {
        Id ov = in.tris[fid][k];
        auto [it, ins] = vmap.emplace(ov, static_cast<Id>(sub.positions.size()));
        if (ins) {
          sub.positions.push_back(in.positions[ov]);
          sub.local_to_orig_vert.push_back(in.local_to_orig_vert[ov]);
          sub.local_to_canonical_vert.push_back(in.local_to_canonical_vert[ov]);
        }
        nt[k] = it->second;
      }
      sub.tris.push_back(nt);
      Vec3 a = sub.positions[nt[0]], b = sub.positions[nt[1]], c = sub.positions[nt[2]];
      sub.surface_area_m2 += 0.5 * len(cross(b - a, c - a));
    }
    sub.uvs.assign(sub.positions.size(), Vec2{});
    out.push_back(std::move(sub));
  }
  return out;
}

// Compute Dijkstra shortest cut path between two vertex sets, avoiding protected vertices.
std::vector<EdgeKey> find_cut_path(
    const ChartMesh& cm,
    const std::vector<Id>& sources,
    const std::set<Id>& targets,
    const std::set<Id>& avoid_verts,
    const std::function<double(Id, Id)>& extra_edge_cost = {}) {
  const std::size_t nv = cm.positions.size();
  std::vector<std::vector<std::pair<Id, double>>> adj(nv);
  std::set<EdgeKey> seen_edges;
  for (const auto& t : cm.tris) {
    for (int k = 0; k < 3; ++k) {
      Id u = t[k], v = t[(k + 1) % 3];
      EdgeKey ek = make_edge(u, v);
      if (!seen_edges.insert(ek).second)
        continue;
      double d = len(cm.positions[u] - cm.positions[v]);
      double penalty = 0.0;
      if (avoid_verts.contains(u) || avoid_verts.contains(v))
        penalty += 1000.0;
      if (extra_edge_cost)
        penalty += extra_edge_cost(u, v);
      double w = std::max(1e-7, d) + penalty;
      adj[u].push_back({v, w});
      adj[v].push_back({u, w});
    }
  }
  std::vector<double> dist(nv, std::numeric_limits<double>::infinity());
  std::vector<Id> prev(nv, geometry::no_halfedge);
  using QItem = std::pair<double, Id>;
  std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
  for (Id s : sources) {
    dist[s] = 0.0;
    pq.push({0.0, s});
  }
  Id hit_target = geometry::no_halfedge;
  while (!pq.empty()) {
    auto [d, u] = pq.top();
    pq.pop();
    if (d > dist[u])
      continue;
    if (targets.contains(u)) {
      hit_target = u;
      break;
    }
    for (auto [v, w] : adj[u]) {
      double nd = d + w;
      if (nd < dist[v]) {
        dist[v] = nd;
        prev[v] = u;
        pq.push({nd, v});
      }
    }
  }
  std::vector<EdgeKey> path;
  if (hit_target == geometry::no_halfedge)
    return path;
  Id cur = hit_target;
  while (prev[cur] != geometry::no_halfedge) {
    path.push_back(make_edge(cur, prev[cur]));
    cur = prev[cur];
  }
  return path;
}

// Universal Tree-Cotree + Leaf-Pruned Cut-Graph Diskifier:
// Converts ANY connected orientable manifold submesh into a strict topological disk
// (components == 1, boundary_loops == 1, V - E + F == 1, nonmanifold_vertices == 0).
void diskify_by_tree_cotree(ChartMesh& cm,
                            const std::set<Id>& avoid_verts,
                            const std::set<EdgeKey>& preferred_cut_edges,
                            std::vector<ExplicitSeamEdge>* seams_out,
                            SeamKind seam_kind) {
  // First split any pre-existing nonmanifold vertices by face fans.
  split_chart_along_cut_edges(cm, {}, nullptr, seam_kind);
  auto topo = inspect_submesh(cm.positions.size(), cm.tris);
  if (topo.manifold && topo.boundary_loops.size() == 1 && topo.euler_chi == 1)
    return;

  const std::size_t nv = cm.positions.size();
  const std::size_t nf = cm.tris.size();
  std::vector<bool> on_orig_boundary(nv, false);
  for (const auto& bl : topo.boundary_loops) {
    for (Id v : bl.verts)
      on_orig_boundary[v] = true;
  }

  // Collect interior edges with priority for dual spanning tree (higher score => prefer to KEEP uncut).
  struct DualEdge {
    double cost; // lower cost => put in T_dual FIRST (keep uncut!)
    Id f0, f1;
    EdgeKey ek;
  };
  std::map<EdgeKey, std::vector<Id>> edge_faces;
  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k)
      edge_faces[make_edge(cm.tris[f][k], cm.tris[f][(k + 1) % 3])].push_back(static_cast<Id>(f));
  }
  std::vector<Vec3> fnorm(nf);
  for (std::size_t f = 0; f < nf; ++f) {
    const auto& t = cm.tris[f];
    fnorm[f] = unit_safe(cross(cm.positions[t[1]] - cm.positions[t[0]],
                               cm.positions[t[2]] - cm.positions[t[0]]));
  }
  std::vector<DualEdge> dual_edges;
  for (const auto& [ek, fs] : edge_faces) {
    if (fs.size() != 2)
      continue;
    double c = 1.0 - std::clamp(dot(fnorm[fs[0]], fnorm[fs[1]]), -1.0, 1.0);
    // Strongly prefer keeping protected margin edges uncut in T_dual!
    if (avoid_verts.contains(ek.first) || avoid_verts.contains(ek.second))
      c -= 100.0;
    // Strongly prefer cutting preferred_cut_edges by keeping them OUT of T_dual!
    if (preferred_cut_edges.contains(ek))
      c += 500.0;
    dual_edges.push_back({c, fs[0], fs[1], ek});
  }
  std::sort(dual_edges.begin(), dual_edges.end(),
            [](const DualEdge& a, const DualEdge& b) { return a.cost < b.cost; });

  Dsu dual_dsu(nf);
  std::set<EdgeKey> cut_edges;
  for (const auto& de : dual_edges) {
    if (!dual_dsu.unite(de.f0, de.f1)) {
      cut_edges.insert(de.ek);
    }
  }

  // Prune interior degree-1 leaves of cut_edges (preserving >=2 cut edges if initially closed).
  const bool originally_closed = topo.boundary_loops.empty();
  std::vector<std::set<Id>> cut_adj(nv);
  for (const auto& ek : cut_edges) {
    cut_adj[ek.first].insert(ek.second);
    cut_adj[ek.second].insert(ek.first);
  }
  std::queue<Id> q;
  for (Id v = 0; v < nv; ++v) {
    if (!on_orig_boundary[v] && cut_adj[v].size() == 1)
      q.push(v);
  }
  while (!q.empty()) {
    Id v = q.front();
    q.pop();
    if (on_orig_boundary[v] || cut_adj[v].size() != 1)
      continue;
    if (originally_closed && cut_edges.size() <= 2)
      break;
    Id nb = *cut_adj[v].begin();
    EdgeKey ek = make_edge(v, nb);
    if (preferred_cut_edges.contains(ek))
      continue;
    cut_edges.erase(ek);
    cut_adj[v].clear();
    cut_adj[nb].erase(v);
    if (!on_orig_boundary[nb] && cut_adj[nb].size() == 1)
      q.push(nb);
  }

  split_chart_along_cut_edges(cm, cut_edges, seams_out, seam_kind);
  auto post = inspect_submesh(cm.positions.size(), cm.tris);
  need(post.manifold && post.boundary_loops.size() == 1 && post.euler_chi == 1,
       "diskify_by_tree_cotree failed to produce a 1-boundary topological disk for chart " +
           cm.name);
}

// Solve flip-free Tutte / Floater Mean-Value UV embedding on a verified 1-boundary
// topological disk chart, followed by flip-guarded isometric relaxation.
void solve_disk_uvs(ChartMesh& cm, unsigned relax_iterations) {
  auto topo = inspect_submesh(cm.positions.size(), cm.tris);
  need(topo.manifold && topo.boundary_loops.size() == 1 && topo.euler_chi == 1,
       "solve_disk_uvs requires a topological disk chart");

  const std::size_t nv = cm.positions.size();
  const auto& bloop = topo.boundary_loops[0].verts;
  const std::size_t nb = bloop.size();
  need(nb >= 3, "chart boundary must have at least 3 vertices");

  // Compute 3D bounding aspect ratio to pick a strictly convex ellipse boundary.
  Vec3 c3{};
  for (const auto& p : cm.positions)
    c3 = c3 + p;
  c3 = c3 * (1.0 / double(nv));

  // Build local orthonormal 2D basis (e_u, e_v) for aligning chart orientation cleanly.
  Vec3 e_v = cm.up_hint ? unit_safe(*cm.up_hint) : Vec3{0.0, 1.0, 0.0};
  Vec3 e_u = unit_safe(cross(e_v, Vec3{0.0, 0.0, 1.0}));
  if (len(e_u) < 0.5)
    e_u = unit_safe(cross(e_v, Vec3{1.0, 0.0, 0.0}));
  Vec3 n_avg{};
  for (const auto& t : cm.tris) {
    n_avg = n_avg + cross(cm.positions[t[1]] - cm.positions[t[0]],
                          cm.positions[t[2]] - cm.positions[t[0]]);
  }
  n_avg = unit_safe(n_avg);
  if (len(n_avg) > 0.5) {
    Vec3 proj_v = e_v - n_avg * dot(e_v, n_avg);
    if (len(proj_v) > 0.2)
      e_v = unit_safe(proj_v);
    else
      e_v = unit_safe(cross(n_avg, std::abs(n_avg.x) < 0.8 ? Vec3{1, 0, 0} : Vec3{0, 1, 0}));
    e_u = unit_safe(cross(e_v, n_avg)); // e_u x (-e_v) = n_avg => +v down is upright!
  }

  double span_u = 0.0, span_v = 0.0;
  {
    double lo_u = 1e30, hi_u = -1e30, lo_v = 1e30, hi_v = -1e30;
    for (const auto& p : cm.positions) {
      double u = dot(p - c3, e_u), v = dot(p - c3, e_v);
      lo_u = std::min(lo_u, u);
      hi_u = std::max(hi_u, u);
      lo_v = std::min(lo_v, v);
      hi_v = std::max(hi_v, v);
    }
    span_u = std::max(1e-4, hi_u - lo_u);
    span_v = std::max(1e-4, hi_v - lo_v);
  }
  double aspect = std::clamp(span_u / span_v, 0.45, 2.25);
  double rx = 0.5 * std::sqrt(aspect);
  double ry = 0.5 / std::sqrt(aspect);

  // Compute cumulative arclength along boundary loop and map strictly CCW onto convex ellipse.
  std::vector<double> arc(nb + 1, 0.0);
  for (std::size_t k = 0; k < nb; ++k) {
    double l = len(cm.positions[bloop[k]] - cm.positions[bloop[(k + 1) % nb]]);
    arc[k + 1] = arc[k] + std::max(1e-6, l);
  }
  double total_arc = arc.back();

  // Pick rotation offset so boundary aligns best with 3D (e_u, -e_v) (upright in top-left UV).
  double sum_cos = 0.0, sum_sin = 0.0;
  for (std::size_t k = 0; k < nb; ++k) {
    double th = 2.0 * kPi * arc[k] / total_arc;
    Vec3 rel = cm.positions[bloop[k]] - c3;
    double pu = dot(rel, e_u);
    double pv = -dot(rel, e_v); // top-left UV: -Y is upward in 3D!
    sum_cos += pu * std::cos(th) + pv * std::sin(th);
    sum_sin += pv * std::cos(th) - pu * std::sin(th);
  }
  double phi0 = std::atan2(sum_sin, sum_cos);

  cm.uvs.assign(nv, Vec2{});
  std::vector<bool> is_boundary(nv, false);
  for (std::size_t k = 0; k < nb; ++k) {
    Id vid = bloop[k];
    is_boundary[vid] = true;
    double th = phi0 + 2.0 * kPi * arc[k] / total_arc;
    cm.uvs[vid] = {rx * std::cos(th), ry * std::sin(th)};
  }

  // Gather interior vertices & Floater Mean-Value Coordinate positive weights.
  std::vector<Id> interior;
  for (Id v = 0; v < nv; ++v) {
    if (!is_boundary[v])
      interior.push_back(v);
  }

  if (!interior.empty()) {
    std::vector<std::map<Id, double>> weights(nv);
    for (const auto& t : cm.tris) {
      for (int k = 0; k < 3; ++k) {
        Id i = t[k], j = t[(k + 1) % 3], l = t[(k + 2) % 3];
        if (is_boundary[i])
          continue;
        Vec3 u = cm.positions[j] - cm.positions[i];
        Vec3 v = cm.positions[l] - cm.positions[i];
        double lu = std::max(1e-8, len(u));
        double lv = std::max(1e-8, len(v));
        double cs = std::clamp(dot(u, v) / (lu * lv), -0.999999, 0.999999);
        double th_half = std::clamp(std::sqrt((1.0 - cs) / (1.0 + cs)), 1e-4, 1e3);
        weights[i][j] += th_half / lu;
        weights[i][l] += th_half / lv;
      }
    }
    struct Neighbor {
      Id v;
      double w;
    };
    std::vector<std::vector<Neighbor>> rows(interior.size());
    for (std::size_t idx = 0; idx < interior.size(); ++idx) {
      Id v = interior[idx];
      double sum_w = 0.0;
      for (auto [nbv, w] : weights[v]) {
        double cw = std::max(1e-6, w);
        sum_w += cw;
      }
      rows[idx].reserve(weights[v].size());
      for (auto [nbv, w] : weights[v])
        rows[idx].push_back({nbv, std::max(1e-6, w) / sum_w});
    }

    // Initialize interior vertices to centroid, then run SOR Gauss-Seidel (fast, stable, contraction).
    for (Id v : interior)
      cm.uvs[v] = {0.0, 0.0};

    // SOR Gauss-Seidel with omega=1.78 followed by pure omega=1.0 positive polish.
    const unsigned max_sor = 2500;
    for (unsigned it = 0; it < max_sor; ++it) {
      double omega = (it + 100 < max_sor) ? 1.75 : 1.0;
      double max_delta = 0.0;
      for (std::size_t idx = 0; idx < interior.size(); ++idx) {
        Id v = interior[idx];
        Vec2 target{};
        for (const auto& nb_e : rows[idx]) {
          target.x += nb_e.w * cm.uvs[nb_e.v].x;
          target.y += nb_e.w * cm.uvs[nb_e.v].y;
        }
        double nx = cm.uvs[v].x + omega * (target.x - cm.uvs[v].x);
        double ny = cm.uvs[v].y + omega * (target.y - cm.uvs[v].y);
        max_delta = std::max(max_delta, std::hypot(nx - cm.uvs[v].x, ny - cm.uvs[v].y));
        cm.uvs[v] = {nx, ny};
      }
      // Mean-value weights need not form a symmetric matrix. Over-relaxation
      // can diverge; a true harmonic map lies within its convex boundary.
      if (!fin(max_delta) || max_delta > 2.0 || (max_delta < 1e-11 && it > 20))
        break;
    }

    // Verify and if needed polish strictly with omega=1.0 positive contraction until all triangles positive.
    auto count_bad_tris = [&]() {
      std::size_t bad = 0;
      for (const auto& t : cm.tris) {
        if (orient2(cm.uvs[t[0]], cm.uvs[t[1]], cm.uvs[t[2]]) <= kUvEps)
          ++bad;
      }
      return bad;
    };
    if (count_bad_tris() > 0) {
      // Solve the original positive mean-value equations, not a different
      // smoothing objective. BiCGStab handles nonsymmetric row weights.
      std::vector<int> slot(nv, -1);
      const size_t ni = interior.size();
      for (size_t i=0;i<ni;++i) slot[interior[i]]=static_cast<int>(i);
      auto solve = [&](bool y) {
        std::vector<double> x(ni,0.), rhs(ni,0.), v(ni), p(ni), t(ni), w(ni);
        for(size_t i=0;i<ni;++i) for(auto z:rows[i]) if (slot[z.v]<0)
          rhs[i] += z.w*(y?cm.uvs[z.v].y:cm.uvs[z.v].x);
        auto mul=[&](const auto& a,auto& h){for(size_t i=0;i<ni;++i){
          double sum=a[i];for(auto z:rows[i])if(slot[z.v]>=0)sum-=z.w*a[slot[z.v]];h[i]=sum;}};
        auto dp=[](const auto& a,const auto& b){return std::inner_product(a.begin(),a.end(),b.begin(),0.);};
        auto r=rhs; const auto shadow=rhs; double rho=1.,alpha=1.,omega=1.;
        double tol=1e-12*std::max(1.,std::sqrt(dp(rhs,rhs)));
        for(size_t iter=0;iter<std::min<size_t>(ni,2048);++iter) {
          double rho_new=dp(shadow,r);
          if(!fin(rho_new)||std::abs(rho_new)<1e-35||std::abs(omega)<1e-24)break;
          double beta=rho_new/rho*alpha/omega;
          for(size_t i=0;i<ni;++i)p[i]=r[i]+beta*(p[i]-omega*v[i]);
          mul(p,v);double den=dp(shadow,v);if(std::abs(den)<1e-35)break;
          alpha=rho_new/den;
          for(size_t i=0;i<ni;++i){w[i]=r[i]-alpha*v[i];x[i]+=alpha*p[i];}
          if(dp(w,w)<=tol*tol)break;
          mul(w,t);den=dp(t,t);if(den<1e-35)break;omega=dp(t,w)/den;
          for(size_t i=0;i<ni;++i){x[i]+=omega*w[i];r[i]=w[i]-omega*t[i];}
          if(dp(r,r)<=tol*tol)break;rho=rho_new;
        }
        mul(x,v);double err=0.;for(size_t i=0;i<ni;++i)err=std::max(err,std::abs(v[i]-rhs[i]));
        if(!fin(err)||err>1e-9||std::any_of(x.begin(),x.end(),[](double u){return !fin(u)||std::abs(u)>2.;}))
          std::fill(x.begin(),x.end(),0.);
        for(size_t i=0;i<ni;++i)(y?cm.uvs[interior[i]].y:cm.uvs[interior[i]].x)=x[i];
      };
      solve(false); solve(true);
      // Convex Gauss-Seidel fallback remains bounded even if Krylov stalls.
      if(count_bad_tris()>0) for(unsigned it=0;it<6000;++it){
        for(size_t i=0;i<ni;++i){Vec2 q{};for(auto z:rows[i]){
          q.x+=z.w*cm.uvs[z.v].x;q.y+=z.w*cm.uvs[z.v].y;}cm.uvs[interior[i]]=q;}
        if(it%50==49&&count_bad_tris()==0)break;
      }
    }

    // Flip-guarded area/isometric stretch relaxation for interior vertices.
    if (relax_iterations > 0) {
      std::vector<std::vector<std::size_t>> v_tris(nv);
      std::vector<double> tri_area_3d(cm.tris.size(), 0.0);
      double total_uv_area = 0.0;
      for (std::size_t f = 0; f < cm.tris.size(); ++f) {
        const auto& t = cm.tris[f];
        tri_area_3d[f] = 0.5 * len(cross(cm.positions[t[1]] - cm.positions[t[0]],
                                         cm.positions[t[2]] - cm.positions[t[0]]));
        total_uv_area += 0.5 * std::max(0.0, orient2(cm.uvs[t[0]], cm.uvs[t[1]], cm.uvs[t[2]]));
        for (int k = 0; k < 3; ++k)
          v_tris[t[k]].push_back(f);
      }
      const double ideal_uv_per_3d =
          cm.surface_area_m2 > 1e-14 ? (total_uv_area / cm.surface_area_m2) : 1.0;

      // Precompute local flattened isometric 2D edge vectors for each triangle.
      struct FlatTri {
        Vec2 q1, q2;
      };
      std::vector<FlatTri> flat(cm.tris.size());
      double sqrt_scale = std::sqrt(std::max(1e-12, ideal_uv_per_3d));
      for (std::size_t f = 0; f < cm.tris.size(); ++f) {
        const auto& t = cm.tris[f];
        Vec3 e1 = cm.positions[t[1]] - cm.positions[t[0]];
        Vec3 e2 = cm.positions[t[2]] - cm.positions[t[0]];
        double l1 = std::max(1e-9, len(e1));
        double x2 = dot(e1, e2) / l1;
        double y2 = std::max(1e-9, len(cross(e1, e2)) / l1);
        flat[f] = {{l1 * sqrt_scale, 0.0}, {x2 * sqrt_scale, y2 * sqrt_scale}};
      }

      for (unsigned it = 0; it < relax_iterations; ++it) {
        for (Id v : interior) {
          Vec2 old_uv = cm.uvs[v];
          Vec2 acc{};
          double wsum = 0.0;
          double old_energy = 0.0;

          for (std::size_t f : v_tris[v]) {
            const auto& t = cm.tris[f];
            // Current 2D Jacobian matching best rigid rotation to flat triangle.
            Vec2 u0 = cm.uvs[t[0]], u1 = cm.uvs[t[1]], u2 = cm.uvs[t[2]];
            double cur_a = orient2(u0, u1, u2);
            double tar_a = std::max(1e-14, det2(flat[f].q1, flat[f].q2));
            double ratio = cur_a / tar_a;
            old_energy += (ratio - 1.0) * (ratio - 1.0) +
                          (ratio > 1e-6 ? 0.25 * (1.0 / ratio - 1.0) * (1.0 / ratio - 1.0) : 1e3);

            // Find best-fit 2D rotation aligning current uv triangle to flat[f].
            Vec2 e1_uv = sub2(u1, u0), e2_uv = sub2(u2, u0);
            Vec2 f1 = flat[f].q1, f2 = flat[f].q2;
            double cs = dot2_helper(e1_uv, f1) + dot2_helper(e2_uv, f2);
            double sn = det2(f1, e1_uv) + det2(f2, e2_uv);
            double rlen = std::hypot(cs, sn);
            if (rlen > 1e-12) {
              cs /= rlen;
              sn /= rlen;
            } else {
              cs = 1.0;
              sn = 0.0;
            }
            auto rot = [&](Vec2 q) -> Vec2 {
              return {cs * q.x - sn * q.y, sn * q.x + cs * q.y};
            };
            std::array<Vec2, 3> rf{Vec2{0.0, 0.0}, rot(f1), rot(f2)};
            // Ideal position of corner k relative to the other two corners' centroid:
            int slot = (t[0] == v) ? 0 : (t[1] == v ? 1 : 2);
            int s1 = (slot + 1) % 3, s2 = (slot + 2) % 3;
            Vec2 c_uv{(cm.uvs[t[s1]].x + cm.uvs[t[s2]].x) * 0.5,
                      (cm.uvs[t[s1]].y + cm.uvs[t[s2]].y) * 0.5};
            Vec2 c_rf{(rf[s1].x + rf[s2].x) * 0.5, (rf[s1].y + rf[s2].y) * 0.5};
            Vec2 ideal_v{c_uv.x + (rf[slot].x - c_rf.x), c_uv.y + (rf[slot].y - c_rf.y)};
            double w = std::max(1e-10, tri_area_3d[f]);
            acc.x += w * ideal_v.x;
            acc.y += w * ideal_v.y;
            wsum += w;
          }
          if (wsum <= 0.0)
            continue;
          Vec2 target_uv{acc.x / wsum, acc.y / wsum};
          Vec2 delta = sub2(target_uv, old_uv);
          for (double step : {0.5, 0.25, 0.125}) {
            Vec2 cand{old_uv.x + delta.x * step, old_uv.y + delta.y * step};
            cm.uvs[v] = cand;
            bool ok = true;
            double new_energy = 0.0;
            for (std::size_t f : v_tris[v]) {
              const auto& t = cm.tris[f];
              double a = orient2(cm.uvs[t[0]], cm.uvs[t[1]], cm.uvs[t[2]]);
              if (a <= kUvEps) {
                ok = false;
                break;
              }
              double tar_a = std::max(1e-14, det2(flat[f].q1, flat[f].q2));
              double ratio = a / tar_a;
              new_energy += (ratio - 1.0) * (ratio - 1.0) +
                            (ratio > 1e-6 ? 0.25 * (1.0 / ratio - 1.0) * (1.0 / ratio - 1.0) : 1e3);
            }
            if (ok && new_energy <= old_energy + 1e-12) {
              break;
            }
            cm.uvs[v] = old_uv;
          }
        }
      }
    }
  }

  for (const auto& t : cm.tris) {
    double area = orient2(cm.uvs[t[0]], cm.uvs[t[1]], cm.uvs[t[2]]);
    if (area <= kUvEps) {
      const auto &v = cm.positions[t[0]];
      throw std::invalid_argument("character_topology: UV solver could not guarantee positive orientation on chart " + cm.name +
        " at " + std::to_string(v.x) + "," + std::to_string(v.y) + "," + std::to_string(v.z) +
        " (signed picounits " + std::to_string(area * 1e12) + ")");
    }
  }
}


// Deep anatomical socket surfaces fold back behind their support contour. A
// single mean-value solve can compress the posterior rings below floating point.
// Solve on a temporary cap, then unfold the original concentric, indexed rings
// into that star-shaped cap, weighted by actual triangle area. No mesh or seam
// is added to the exported character. Unrecognized connectivity is not inferred.
void solve_character_disk(ChartMesh& cm, const character_anatomy::CharacterMesh& ch,
                          unsigned relax_iterations) {
  struct Patch {std::vector<std::vector<Id>> rings; std::vector<double> areas; Id tip{}, cap{}; std::vector<Id> faces;};
  std::vector<Patch> patches;
  std::map<EdgeKey,std::pair<Id,Id>> directed; // oriented edge -> (face, opposite)
  for(Id f=0;f<cm.tris.size();++f) for(int k=0;k<3;++k)
    directed[{cm.tris[f][k],cm.tris[f][(k+1)%3]}]={f,cm.tris[f][(k+2)%3]};
  std::map<Id,Id> local;
  for(Id i=0;i<cm.local_to_orig_vert.size();++i) {
    auto [it,ins]=local.emplace(cm.local_to_orig_vert[i],i);
    if(!ins) it->second=geometry::no_halfedge;
  }
  std::vector<bool> hidden(cm.tris.size());
  for(const char* tag:{"eye.left","eye.right","mouth","nose.left","nose.right","ear.left","ear.right"}) {
    auto rit=ch.loops.find(std::string(tag)+".support");
    if(rit==ch.loops.end())continue;
    Patch p; std::vector<Id> ring;
    for(Id g:rit->second){auto it=local.find(g); if(it==local.end()||it->second==geometry::no_halfedge){ring.clear();break;}ring.push_back(it->second);}
    if(ring.size()<3)continue;
    std::set<Id> seen_v(ring.begin(),ring.end()); bool ok=false;
    for(int step=0;step<256&&!ok;++step) {
      std::vector<Id> inner(ring.size()); double area=0;
      auto record=[&](Id f){p.faces.push_back(f);auto t=cm.tris[f];area+=.5*len(cross(cm.positions[t[1]]-cm.positions[t[0]],cm.positions[t[2]]-cm.positions[t[0]]));};
      bool found=true;for(size_t k=0;k<ring.size();++k){size_t j=(k+1)%ring.size();
        auto it=directed.find({ring[k],ring[j]}); if(it==directed.end()){found=false;break;}
        inner[j]=it->second.second; record(it->second.first);}
      if(!found)break;
      p.rings.push_back(ring);
      std::set<Id> unique(inner.begin(),inner.end());
      if(unique.size()==1&&!seen_v.count(inner[0])){p.tip=inner[0];p.areas.push_back(area);ok=true;break;}
      if(unique.size()!=ring.size())break;
      for(size_t k=0;k<ring.size();++k){size_t j=(k+1)%ring.size();auto it=directed.find({ring[k],inner[j]});
        if(seen_v.count(inner[k])||it==directed.end()||it->second.second!=inner[k]){found=false;break;}
        record(it->second.first);}
      if(!found)break;
      p.areas.push_back(area);seen_v.insert(unique.begin(),unique.end()); ring=std::move(inner);
    }
    if(!ok||std::any_of(p.faces.begin(),p.faces.end(),[&](Id f){return hidden[f];}))continue;
    for(Id f:p.faces)hidden[f]=true;patches.push_back(std::move(p));
  }
  if(patches.empty()){solve_disk_uvs(cm,relax_iterations);return;}
  ChartMesh coarse;coarse.name=cm.name;coarse.up_hint=cm.up_hint;
  std::vector<Id> remap(cm.positions.size(),geometry::no_halfedge);
  auto include=[&](Id v){if(remap[v]==geometry::no_halfedge){remap[v]=coarse.positions.size();coarse.positions.push_back(cm.positions[v]);}return remap[v];};
  auto add=[&](Id a,Id b,Id c){coarse.tris.push_back({a,b,c});coarse.surface_area_m2+=.5*len(cross(coarse.positions[b]-coarse.positions[a],coarse.positions[c]-coarse.positions[a]));};
  for(Id f=0;f<cm.tris.size();++f)if(!hidden[f]){auto t=cm.tris[f];Id a=include(t[0]),b=include(t[1]),c=include(t[2]);add(a,b,c);}
  for(auto& p:patches){const auto& rim=p.rings.front(); Vec3 center{};for(Id v:rim){include(v);center=center+cm.positions[v];}
    p.cap=coarse.positions.size();coarse.positions.push_back(center*(1./rim.size()));
    for(size_t k=0;k<rim.size();++k)add(remap[rim[k]],remap[rim[(k+1)%rim.size()]],p.cap);}
  solve_disk_uvs(coarse,relax_iterations);cm.uvs.resize(cm.positions.size());
  for(Id v=0;v<remap.size();++v)if(remap[v]!=geometry::no_halfedge)cm.uvs[v]=coarse.uvs[remap[v]];
  for(const auto& p:patches){const auto center=coarse.uvs[p.cap];cm.uvs[p.tip]=center;const auto& rim=p.rings[0];
    double total=std::accumulate(p.areas.begin(),p.areas.end(),0.),remaining=total;
    for(size_t r=1;r<p.rings.size();++r){remaining-=p.areas[r-1];double s=std::sqrt(std::max(0.,remaining)/total);
      for(size_t k=0;k<rim.size();++k){auto q=coarse.uvs[remap[rim[k]]];cm.uvs[p.rings[r][k]]={center.x+s*(q.x-center.x),center.y+s*(q.y-center.y)};}}
  }
  for(auto t:cm.tris) need(orient2(cm.uvs[t[0]],cm.uvs[t[1]],cm.uvs[t[2]])>kUvEps,
                           "nonpositive unfolded anatomical cavity UV in " + cm.name);
}

// Deterministic Skyline 2D rectangle packer inside [0, 1]^2 with strict pixel gutter.
std::vector<UVChartInfo> pack_charts_into_atlas(
    std::vector<ChartMesh>& charts,
    unsigned resolution,
    unsigned padding_px) {
  need(!charts.empty(), "no charts to pack");
  need(resolution >= 16 && resolution <= 4096, "UV resolution out of [16, 4096]");
  need(padding_px >= 1 && padding_px <= 64, "UV padding_px out of [1, 64]");

  struct RawIsland {
    std::size_t idx;
    Vec2 uv_min;
    double w;
    double h;
    double target_scale;
  };
  std::vector<RawIsland> islands;
  islands.reserve(charts.size());

  for (std::size_t ci = 0; ci < charts.size(); ++ci) {
    auto& cm = charts[ci];
    Vec2 lo{1e30, 1e30}, hi{-1e30, -1e30};
    double uv_area = 0.0;
    for (const auto& t : cm.tris) {
      uv_area += 0.5 * std::abs(orient2(cm.uvs[t[0]], cm.uvs[t[1]], cm.uvs[t[2]]));
      for (int k = 0; k < 3; ++k) {
        lo.x = std::min(lo.x, cm.uvs[t[k]].x);
        lo.y = std::min(lo.y, cm.uvs[t[k]].y);
        hi.x = std::max(hi.x, cm.uvs[t[k]].x);
        hi.y = std::max(hi.y, cm.uvs[t[k]].y);
      }
    }
    double w = std::max(1e-7, hi.x - lo.x);
    double h = std::max(1e-7, hi.y - lo.y);
    // Desired 2D area proportional to (surface_area_m2 * density_weight^2).
    double area_target = std::max(1e-9, cm.surface_area_m2) * cm.density_weight * cm.density_weight;
    double rel_scale = std::sqrt(area_target / std::max(1e-12, uv_area));
    islands.push_back({ci, lo, w, h, rel_scale});
  }

  // Sort deterministically by height * rel_scale descending, then name.
  std::sort(islands.begin(), islands.end(), [&](const RawIsland& a, const RawIsland& b) {
    double ha = a.h * a.target_scale, hb = b.h * b.target_scale;
    if (std::abs(ha - hb) > 1e-12)
      return ha > hb;
    return charts[a.idx].name < charts[b.idx].name;
  });

  const double gutter = (double(padding_px) + 0.5) / double(resolution);
  need(gutter * 2.0 < 0.45, "UV padding exceeds atlas capacity for given resolution");

  struct Placement {
    double x{}, y{}, w{}, h{}, total_scale{};
  };
  auto try_pack = [&](double global_scale, std::vector<Placement>& out_places) -> bool {
    out_places.assign(charts.size(), {});
    // Simple deterministic shelf-skyline packer inside [gutter, 1.0 - gutter]^2:
    const double usable_x0 = gutter;
    const double usable_y0 = gutter;
    const double usable_x1 = 1.0 - gutter;
    const double usable_y1 = 1.0 - gutter;

    double cur_x = usable_x0;
    double cur_y = usable_y0;
    double row_h = 0.0;
    for (const auto& isl : islands) {
      double s = isl.target_scale * global_scale;
      double pw = isl.w * s;
      double ph = isl.h * s;
      if (pw > (usable_x1 - usable_x0) || ph > (usable_y1 - usable_y0))
        return false;
      if (cur_x > usable_x0 && cur_x + pw > usable_x1) {
        cur_y += row_h + gutter;
        cur_x = usable_x0;
        row_h = 0.0;
      }
      if (cur_y + ph > usable_y1)
        return false;
      out_places[isl.idx] = {cur_x, cur_y, pw, ph, s};
      cur_x += pw + gutter;
      row_h = std::max(row_h, ph);
    }
    return true;
  };

  // Estimate initial upper bound on global_scale from sum of target areas.
  double total_target_area = 0.0;
  for (const auto& isl : islands)
    total_target_area += isl.w * isl.h * isl.target_scale * isl.target_scale;
  double hi_scale = std::sqrt(1.0 / std::max(1e-12, total_target_area)) * 1.4;
  double lo_scale = 0.0;
  std::vector<Placement> best_places;
  double best_scale = 0.0;

  while (try_pack(hi_scale, best_places)) {
    best_scale = hi_scale;
    lo_scale = hi_scale;
    hi_scale *= 1.5;
    if (hi_scale > 1e6)
      break;
  }
  for (int iter = 0; iter < 42; ++iter) {
    double mid = 0.5 * (lo_scale + hi_scale);
    std::vector<Placement> cand;
    if (try_pack(mid, cand)) {
      best_scale = mid;
      best_places = std::move(cand);
      lo_scale = mid;
    } else {
      hi_scale = mid;
    }
  }
  need(best_scale > 0.0 && best_places.size() == charts.size(),
       "failed to pack UV charts within [0, 1]^2 with requested gutter");

  std::vector<UVChartInfo> info(charts.size());
  for (std::size_t ci = 0; ci < charts.size(); ++ci) {
    auto& cm = charts[ci];
    const auto& isl = *std::find_if(islands.begin(), islands.end(),
                                    [&](const RawIsland& x) { return x.idx == ci; });
    const auto& pl = best_places[ci];
    for (auto& uv : cm.uvs) {
      uv.x = pl.x + (uv.x - isl.uv_min.x) * pl.total_scale;
      uv.y = pl.y + (uv.y - isl.uv_min.y) * pl.total_scale;
    }
    UVChartInfo ci_info;
    ci_info.name = cm.name;
    ci_info.regions = cm.regions;
    ci_info.vertex_count = static_cast<Id>(cm.positions.size());
    ci_info.triangle_count = static_cast<Id>(cm.tris.size());
    ci_info.surface_area_m2 = cm.surface_area_m2;
    ci_info.density_weight = cm.density_weight;
    ci_info.uv_bounds = {pl.x, pl.y, pl.x + pl.w, pl.y + pl.h};
    double uv_a = 0.0;
    std::vector<double> stretches;
    stretches.reserve(cm.tris.size());
    double conf_sum = 0.0;
    for (const auto& t : cm.tris) {
      uv_a += 0.5 * std::abs(orient2(cm.uvs[t[0]], cm.uvs[t[1]], cm.uvs[t[2]]));
      auto [lmax, lmin] = triangle_singular_values(
          cm.positions[t[0]], cm.positions[t[1]], cm.positions[t[2]],
          cm.uvs[t[0]], cm.uvs[t[1]], cm.uvs[t[2]]);
      double cr = (lmin > 1e-12) ? (lmax / lmin) : 1e3;
      conf_sum += cr;
      stretches.push_back(std::sqrt(0.5 * (lmax * lmax + lmin * lmin)));
    }
    ci_info.uv_area = uv_a;
    ci_info.mean_conformal_ratio =
        cm.tris.empty() ? 1.0 : conf_sum / double(cm.tris.size());
    if (!stretches.empty()) {
      std::sort(stretches.begin(), stretches.end());
      double med = stretches[stretches.size() / 2];
      ci_info.p95_stretch =
          med > 1e-12 ? stretches[std::min(stretches.size() - 1, (stretches.size() * 95) / 100)] / med
                      : 1.0;
    }
    info[ci] = std::move(ci_info);
  }
  return info;
}

// Assemble final UV-split Mesh + canonical provenance from packed disk charts.
Mesh assemble_split_mesh(
    const Mesh& source_mesh,
    const std::vector<ChartMesh>& charts,
    std::vector<Id>& split_to_canonical_out,
    std::vector<Id>& canonical_to_primary_split_out,
    std::vector<Id>& tri_chart_ids_out) {
  Mesh out;
  out.name = source_mesh.name;
  out.material = source_mesh.material;
  const std::size_t nf = source_mesh.indices.size() / 3;
  out.indices.resize(nf * 3, 0);
  tri_chart_ids_out.assign(nf, 0);
  split_to_canonical_out.clear();
  canonical_to_primary_split_out.assign(source_mesh.vertices.size(), geometry::no_halfedge);

  for (std::size_t ci = 0; ci < charts.size(); ++ci) {
    const auto& cm = charts[ci];
    const Id base_v = static_cast<Id>(out.vertices.size());
    for (std::size_t lv = 0; lv < cm.positions.size(); ++lv) {
      Id orig_v = cm.local_to_orig_vert[lv];
      Id can_v = cm.local_to_canonical_vert[lv];
      Vertex v = source_mesh.vertices[orig_v];
      v.uv = cm.uvs[lv];
      v.tangent.reset();
      Id sv = base_v + static_cast<Id>(lv);
      out.vertices.push_back(v);
      split_to_canonical_out.push_back(can_v);
      if (canonical_to_primary_split_out[can_v] == geometry::no_halfedge)
        canonical_to_primary_split_out[can_v] = sv;
    }
    for (std::size_t lf = 0; lf < cm.tris.size(); ++lf) {
      Id gf = cm.global_tri_indices[lf];
      tri_chart_ids_out[gf] = static_cast<Id>(ci);
      for (int k = 0; k < 3; ++k)
        out.indices[3 * gf + k] = base_v + cm.tris[lf][k];
    }
  }
  // Cutting texture coordinates does not change positions, normals or topology.
  // Preserve authored smooth normals (or hard splits); rebuild only absent normals.
  if (std::any_of(out.vertices.begin(),out.vertices.end(),[](const Vertex& v){return len(v.normal)<1e-10;}))
    rebuild_normals_in_place(out,split_to_canonical_out);
  return out;
}

// ============================================================================
// Semantic Partitioning & Seam Construction for CharacterMesh
// ============================================================================
int semantic_group_id(character_anatomy::SemanticRegion r, bool separate_ears) {
  using SR = character_anatomy::SemanticRegion;
  if (separate_ears) {
    if (r == SR::EarLeft)
      return 10;
    if (r == SR::EarRight)
      return 11;
  }
  if (character_anatomy::is_head_region(r) || r == SR::NeckBridge)
    return 0;
  switch (r) {
  case SR::TorsoUpper:
  case SR::TorsoMid:
  case SR::Pelvis:
    return 1;
  case SR::ShoulderLeft:
  case SR::ArmUpperLeft:
  case SR::ElbowLeft:
  case SR::ForearmLeft:
  case SR::WristLeft:
    return 2;
  case SR::ShoulderRight:
  case SR::ArmUpperRight:
  case SR::ElbowRight:
  case SR::ForearmRight:
  case SR::WristRight:
    return 3;
  case SR::HandPalmLeft:
  case SR::FingersLeft:
    return 4;
  case SR::HandPalmRight:
  case SR::FingersRight:
    return 5;
  case SR::ThighLeft:
  case SR::KneeLeft:
  case SR::ShinLeft:
  case SR::AnkleLeft:
    return 6;
  case SR::ThighRight:
  case SR::KneeRight:
  case SR::ShinRight:
  case SR::AnkleRight:
    return 7;
  case SR::FootLeft:
  case SR::ToesLeft:
    return 8;
  case SR::FootRight:
  case SR::ToesRight:
    return 9;
  default:
    return 0;
  }
}

void add_boundary_seams_between_charts(
    const Mesh& src,
    const std::vector<int>& tri_group,
    std::vector<ExplicitSeamEdge>& seams_out) {
  std::map<EdgeKey, std::vector<Id>> edge_tris;
  const std::size_t nf = src.indices.size() / 3;
  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k) {
      edge_tris[make_edge(src.indices[3 * f + k], src.indices[3 * f + (k + 1) % 3])]
          .push_back(static_cast<Id>(f));
    }
  }
  for (const auto& [ek, fs] : edge_tris) {
    if (fs.size() == 2 && tri_group[fs[0]] != tri_group[fs[1]]) {
      int g0 = tri_group[fs[0]], g1 = tri_group[fs[1]];
      int lo = std::min(g0, g1), hi = std::max(g0, g1);
      SeamKind sk = SeamKind::TopologicalCut;
      if (lo == 0 && hi == 1)
        sk = SeamKind::NeckCollar;
      else if (lo == 1 && (hi == 2 || hi == 3))
        sk = SeamKind::ShoulderRing;
      else if (lo == 1 && (hi == 6 || hi == 7))
        sk = SeamKind::HipRing;
      else if ((lo == 2 && hi == 4) || (lo == 3 && hi == 5))
        sk = SeamKind::WristRing;
      else if ((lo == 6 && hi == 8) || (lo == 7 && hi == 9))
        sk = SeamKind::AnkleRing;
      else if (hi == 10 || hi == 11)
        sk = SeamKind::EarBoundary;
      else if (lo == 1 && hi == 100)
        sk = SeamKind::TorsoLateral;
      else if ((lo == 4 || lo == 5) && hi >= 101)
        sk = SeamKind::HandPerimeter;
      else if ((lo == 8 || lo == 9) && hi >= 101)
        sk = SeamKind::FootPerimeter;
      seams_out.push_back({ek.first, ek.second, sk});
    }
  }
}

ChartMesh extract_chart_from_group(
    const Mesh& src,
    const std::vector<int>& tri_group,
    int target_group,
    std::string name,
    double density_weight,
    std::optional<Vec3> up_hint,
    const std::vector<character_anatomy::SemanticRegion>& tri_regions) {
  ChartMesh cm;
  cm.name = std::move(name);
  cm.density_weight = density_weight;
  cm.up_hint = up_hint;
  std::unordered_map<Id, Id> vmap;
  std::set<character_anatomy::SemanticRegion> reg_set;
  const std::size_t nf = src.indices.size() / 3;
  for (std::size_t f = 0; f < nf; ++f) {
    if (tri_group[f] != target_group)
      continue;
    cm.global_tri_indices.push_back(static_cast<Id>(f));
    if (f < tri_regions.size())
      reg_set.insert(tri_regions[f]);
    std::array<Id, 3> nt{};
    for (int k = 0; k < 3; ++k) {
      Id ov = src.indices[3 * f + k];
      auto [it, ins] = vmap.emplace(ov, static_cast<Id>(cm.positions.size()));
      if (ins) {
        cm.positions.push_back(src.vertices[ov].position);
        cm.local_to_orig_vert.push_back(ov);
        cm.local_to_canonical_vert.push_back(ov);
      }
      nt[k] = it->second;
    }
    cm.tris.push_back(nt);
    cm.surface_area_m2 += 0.5 * len(cross(cm.positions[nt[1]] - cm.positions[nt[0]],
                                          cm.positions[nt[2]] - cm.positions[nt[0]]));
  }
  cm.regions.assign(reg_set.begin(), reg_set.end());
  cm.uvs.assign(cm.positions.size(), Vec2{});
  return cm;
}

// Compute explicit posterior/medial seam cut path on a ChartMesh when appropriate.
void apply_anatomical_cuts_and_diskify(
    ChartMesh& cm,
    int group_id,
    const character_anatomy::CharacterMesh& ch,
    const std::set<Id>& global_protected,
    std::vector<ExplicitSeamEdge>& seams_out) {
  std::set<Id> local_avoid;
  std::unordered_map<Id, Id> orig_to_local;
  for (std::size_t lv = 0; lv < cm.local_to_orig_vert.size(); ++lv) {
    Id ov = cm.local_to_orig_vert[lv];
    orig_to_local[ov] = static_cast<Id>(lv);
    if (global_protected.contains(ov))
      local_avoid.insert(static_cast<Id>(lv));
  }

  std::set<EdgeKey> preferred_cuts;
  SeamKind seam_kind = SeamKind::TopologicalCut;

  if (group_id == 0) {
    // Head + Neck: cut posterior midline from neck.c7 -> head.occiput -> head.crown!
    seam_kind = SeamKind::PosteriorMidline;
    auto it_c7 = ch.landmarks.find("neck.c7");
    auto it_occ = ch.landmarks.find("head.occiput");
    auto it_crn = ch.landmarks.find("head.crown");
    auto topo0 = inspect_submesh(cm.positions.size(), cm.tris);
    std::vector<Id> bverts;
    if (!topo0.boundary_loops.empty())
      bverts = topo0.boundary_loops[0].verts;

    // Choose neck boundary start nearest posterior midline (`min |x|, min z`).
    Id start_local = geometry::no_halfedge;
    if (it_c7 != ch.landmarks.end() && orig_to_local.contains(it_c7->second.vertex_index)) {
      start_local = orig_to_local[it_c7->second.vertex_index];
    } else if (!bverts.empty()) {
      double best = 1e30;
      for (Id bv : bverts) {
        Vec3 p = cm.positions[bv];
        double sc = p.z + 2.0 * std::abs(p.x);
        if (sc < best) {
          best = sc;
          start_local = bv;
        }
      }
    }
    // Snap start onto actual boundary vertex if c7 was 1 ring below collar.
    if (!bverts.empty() && std::find(bverts.begin(), bverts.end(), start_local) == bverts.end()) {
      Vec3 ref_p = (start_local != geometry::no_halfedge) ? cm.positions[start_local] : Vec3{0, 0, -1};
      double best_d = 1e30;
      for (Id bv : bverts) {
        double d = len(cm.positions[bv] - ref_p);
        if (d < best_d) {
          best_d = d;
          start_local = bv;
        }
      }
    }
    Id crown_local = (it_crn != ch.landmarks.end() && orig_to_local.contains(it_crn->second.vertex_index))
                         ? orig_to_local[it_crn->second.vertex_index]
                         : geometry::no_halfedge;
    Id occ_local = (it_occ != ch.landmarks.end() && orig_to_local.contains(it_occ->second.vertex_index))
                       ? orig_to_local[it_occ->second.vertex_index]
                       : geometry::no_halfedge;
    auto posterior_cost = [&](Id u, Id v) {
      Vec3 mid = (cm.positions[u] + cm.positions[v]) * 0.5;
      double pen = 10.0 * std::abs(mid.x);
      if (mid.z > 0.015)
        pen += 50.0 * mid.z; // strongly avoid anterior face!
      return pen;
    };
    if (start_local != geometry::no_halfedge && crown_local != geometry::no_halfedge) {
      if (occ_local != geometry::no_halfedge) {
        for (const auto& e :
             find_cut_path(cm, {start_local}, {occ_local}, local_avoid, posterior_cost))
          preferred_cuts.insert(e);
        for (const auto& e :
             find_cut_path(cm, {occ_local}, {crown_local}, local_avoid, posterior_cost))
          preferred_cuts.insert(e);
      } else {
        for (const auto& e :
             find_cut_path(cm, {start_local}, {crown_local}, local_avoid, posterior_cost))
          preferred_cuts.insert(e);
      }
    }
    // Check if ear boundary holes exist (when separate_ear_islands == true):
    // Connect each interior boundary loop to posterior midline or start_local!
    if (topo0.boundary_loops.size() > 1 && start_local != geometry::no_halfedge) {
      std::set<Id> main_verts(bverts.begin(), bverts.end());
      for (std::size_t bi = 1; bi < topo0.boundary_loops.size(); ++bi) {
        auto p = find_cut_path(cm, topo0.boundary_loops[bi].verts, main_verts, local_avoid,
                               posterior_cost);
        for (const auto& e : p)
          preferred_cuts.insert(e);
      }
    }
    if (!preferred_cuts.empty()) {
      // Split along our clean posterior slit first; if already 1-boundary disk, we're done!
      ChartMesh trial = cm;
      std::vector<ExplicitSeamEdge> trial_seams;
      split_chart_along_cut_edges(trial, preferred_cuts, &trial_seams, seam_kind);
      auto t_topo = inspect_submesh(trial.positions.size(), trial.tris);
      if (t_topo.manifold && t_topo.boundary_loops.size() == 1 && t_topo.euler_chi == 1) {
        cm = std::move(trial);
        seams_out.insert(seams_out.end(), trial_seams.begin(), trial_seams.end());
        return;
      }
    }
  } else if (group_id == 2 || group_id == 3 || group_id == 6 || group_id == 7) {
    // Tube limbs (arms/legs): connect the 2 boundary loops along the hidden medial/inferior side!
    seam_kind = (group_id == 2 || group_id == 3) ? SeamKind::ArmMedial : SeamKind::LegMedial;
    auto topo0 = inspect_submesh(cm.positions.size(), cm.tris);
    if (topo0.boundary_loops.size() == 2) {
      // Pick medial/inferior seed on loop 0 and target set = loop 1:
      const auto& l0 = topo0.boundary_loops[0].verts;
      const auto& l1 = topo0.boundary_loops[1].verts;
      Id s0 = l0[0];
      double best0 = 1e30;
      for (Id v : l0) {
        double score = (group_id == 2 || group_id == 3)
                           ? cm.positions[v].y
                           : std::abs(cm.positions[v].x);
        if (score < best0) {
          best0 = score;
          s0 = v;
        }
      }
      std::set<Id> tset(l1.begin(), l1.end());
      auto medial_cost = [&](Id u, Id v) {
        Vec3 mid = (cm.positions[u] + cm.positions[v]) * 0.5;
        if (group_id == 2 || group_id == 3)
          return 0.5 * mid.y; // inferior edge of arm
        return 2.0 * std::abs(mid.x) + 0.2 * std::abs(mid.z); // medial thigh/shin seam
      };
      for (const auto& e : find_cut_path(cm, {s0}, tset, local_avoid, medial_cost))
        preferred_cuts.insert(e);
    }
  }

  diskify_by_tree_cotree(cm, local_avoid, preferred_cuts, &seams_out, seam_kind);
}

// ============================================================================
// Quad-Dominant Control Recovery & Deformation Zone Assessment
// ============================================================================
std::set<std::uint64_t> collect_semantic_loop_edges(const character_anatomy::CharacterMesh& ch) {
  std::set<std::uint64_t> loop_edges;
  for (const auto& [name, ring] : ch.loops) {
    if (ring.size() < 2)
      continue;
    bool open_arc = (name.ends_with(".upper") || name.ends_with(".lower"));
    std::size_t limit = open_arc ? (ring.size() - 1) : ring.size();
    for (std::size_t k = 0; k < limit; ++k) {
      Id a = ring[k];
      Id b = ring[(k + 1) % ring.size()];
      if (a != b)
        loop_edges.insert(pack_edge(a, b));
    }
  }
  return loop_edges;
}

// ============================================================================
// Anatomy-Guarded QEM Edge-Collapse Decimator
// ============================================================================
struct Quadric {
  std::array<double, 10> q{}; // symmetric 4x4 upper triangle: a00,a01,a02,a03,a11,a12,a13,a22,a23,a33

  void add_plane(Vec3 n, double d, double weight = 1.0) {
    double a = n.x, b = n.y, c = n.z;
    q[0] += weight * a * a;
    q[1] += weight * a * b;
    q[2] += weight * a * c;
    q[3] += weight * a * d;
    q[4] += weight * b * b;
    q[5] += weight * b * c;
    q[6] += weight * b * d;
    q[7] += weight * c * c;
    q[8] += weight * c * d;
    q[9] += weight * d * d;
  }

  Quadric operator+(const Quadric& o) const {
    Quadric r;
    for (int i = 0; i < 10; ++i)
      r.q[i] = q[i] + o.q[i];
    return r;
  }

  double evaluate(Vec3 p) const {
    double x = p.x, y = p.y, z = p.z;
    double val = q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x +
                 q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y + q[7] * z * z +
                 2.0 * q[8] * z + q[9];
    return std::max(0.0, val);
  }

  std::optional<Vec3> solve_optimal() const {
    // Solve 3x3 linear system A * p = -b:
    double a00 = q[0], a01 = q[1], a02 = q[2];
    double a11 = q[4], a12 = q[5];
    double a22 = q[7];
    double b0 = -q[3], b1 = -q[6], b2 = -q[8];
    double c00 = a11 * a22 - a12 * a12;
    double c01 = a02 * a12 - a01 * a22;
    double c02 = a01 * a12 - a02 * a11;
    double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::abs(det) <= 1e-14)
      return std::nullopt;
    double c11 = a00 * a22 - a02 * a02;
    double c12 = a01 * a02 - a00 * a12;
    double c22 = a00 * a11 - a01 * a01;
    Vec3 p{(c00 * b0 + c01 * b1 + c02 * b2) / det,
           (c01 * b0 + c11 * b1 + c12 * b2) / det,
           (c02 * b0 + c12 * b1 + c22 * b2) / det};
    if (!fin(p))
      return std::nullopt;
    return p;
  }
};

struct DecimateConfig {
  double target_ratio{0.35};
  std::size_t min_triangles{1500};
  double max_error_m{0.015};
  bool protect_uv_seams{true};
  bool protect_region_boundaries{true};
  std::vector<bool> pinned_vertices; // canonical vertices that cannot be collapsed away
  std::vector<character_anatomy::SemanticRegion> canonical_regions;
  std::optional<std::array<Vec3, 2>> eye_centers;
  double eye_radius{0.0};
  double min_globe_clearance_m{0.0002};
  bool check_uv_flips{true};
};

struct DecimateOutput {
  Mesh mesh; // UV-split mesh preserving chart seams
  std::vector<Id> split_to_canonical;
  std::vector<Id> canonical_to_primary_split;
  std::vector<Id> surviving_to_source_canonical;
  std::vector<Id> surviving_source_tris;
  std::vector<Id> triangle_chart_ids;
  double max_error_m{0.0};
};

DecimateOutput decimate_split_mesh_core(
    const Mesh& input_split_mesh,
    std::span<const Id> input_split_to_canonical,
    std::span<const Id> input_tri_chart_ids,
    const DecimateConfig& cfg) {
  validate_mesh_basic(input_split_mesh);
  need(cfg.target_ratio > 0.0 && cfg.target_ratio <= 1.0 && fin(cfg.target_ratio),
       "target_triangle_ratio must be in (0, 1]");
  need(fin(cfg.max_error_m) && cfg.max_error_m >= 0.0, "invalid max_geometric_error_m");

  const std::size_t n_split = input_split_mesh.vertices.size();
  const std::size_t nf = input_split_mesh.indices.size() / 3;

  // Build canonical index map.
  std::vector<Id> s2c(n_split);
  Id max_c = 0;
  for (std::size_t i = 0; i < n_split; ++i) {
    s2c[i] = input_split_to_canonical.empty() ? static_cast<Id>(i) : input_split_to_canonical[i];
    max_c = std::max(max_c, s2c[i]);
  }
  const std::size_t n_can = static_cast<std::size_t>(max_c) + 1;

  // Build canonical triangles + split triangles side-by-side.
  struct TriRec {
    std::array<Id, 3> can_v{};
    std::array<Id, 3> split_v{};
    Id chart_id{0};
    bool alive{true};
  };
  std::vector<TriRec> tris(nf);
  std::vector<Vec3> can_pos(n_can);
  std::vector<bool> can_has_pos(n_can, false);
  std::vector<std::vector<Id>> can_to_splits(n_can);
  std::vector<Vec2> split_uv(n_split);

  for (std::size_t i = 0; i < n_split; ++i) {
    split_uv[i] = input_split_mesh.vertices[i].uv;
    Id cv = s2c[i];
    if (!can_has_pos[cv]) {
      can_pos[cv] = input_split_mesh.vertices[i].position;
      can_has_pos[cv] = true;
    }
    can_to_splits[cv].push_back(static_cast<Id>(i));
  }

  // Mark seam canonical vertices (canonical vertices with > 1 split vertex or mesh boundary).
  std::vector<bool> is_seam_can(n_can, false);
  for (Id cv = 0; cv < n_can; ++cv) {
    if (can_to_splits[cv].size() > 1)
      is_seam_can[cv] = true;
  }

  std::vector<std::vector<Id>> can_v_tris(n_can);
  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k) {
      Id sv = input_split_mesh.indices[3 * f + k];
      Id cv = s2c[sv];
      tris[f].split_v[k] = sv;
      tris[f].can_v[k] = cv;
      can_v_tris[cv].push_back(static_cast<Id>(f));
    }
    tris[f].chart_id = input_tri_chart_ids.empty() ? 0 : input_tri_chart_ids[f];
  }

  // Detect any boundary edges on canonical mesh too.
  std::map<EdgeKey, int> can_edge_deg;
  for (std::size_t f = 0; f < nf; ++f) {
    for (int k = 0; k < 3; ++k)
      ++can_edge_deg[make_edge(tris[f].can_v[k], tris[f].can_v[(k + 1) % 3])];
  }
  for (const auto& [ek, cnt] : can_edge_deg) {
    if (cnt == 1) {
      is_seam_can[ek.first] = true;
      is_seam_can[ek.second] = true;
    }
  }

  std::vector<bool> pinned(n_can, false);
  for (Id cv = 0; cv < n_can; ++cv) {
    if (!can_has_pos[cv] || can_v_tris[cv].empty())
      pinned[cv] = true;
    if (cv < cfg.pinned_vertices.size() && cfg.pinned_vertices[cv])
      pinned[cv] = true;
    // Always protect split seam vertices (different UV islands) so seam pairs stay matched.
    if (can_to_splits[cv].size() > 1 || (cfg.protect_uv_seams && is_seam_can[cv]))
      pinned[cv] = true;
  }

  // Initialize Quadrics from face planes + region boundary guards.
  std::vector<Quadric> Q(n_can);
  for (std::size_t f = 0; f < nf; ++f) {
    Vec3 a = can_pos[tris[f].can_v[0]];
    Vec3 b = can_pos[tris[f].can_v[1]];
    Vec3 c = can_pos[tris[f].can_v[2]];
    Vec3 cross_n = cross(b - a, c - a);
    double area2 = len(cross_n);
    if (area2 <= 1e-18)
      continue;
    Vec3 n = cross_n * (1.0 / area2);
    double d = -dot(n, a);
    double w = 0.5 * area2;
    for (int k = 0; k < 3; ++k)
      Q[tris[f].can_v[k]].add_plane(n, d, w);
  }

  const std::size_t target_tris =
      std::max(cfg.min_triangles,
               static_cast<std::size_t>(std::llround(double(nf) * cfg.target_ratio)));

  if (nf <= target_tris) {
    DecimateOutput same;
    same.mesh = input_split_mesh;
    same.split_to_canonical.assign(s2c.begin(), s2c.end());
    same.canonical_to_primary_split.assign(n_can, geometry::no_halfedge);
    for (Id sv = 0; sv < n_split; ++sv) {
      if (same.canonical_to_primary_split[s2c[sv]] == geometry::no_halfedge)
        same.canonical_to_primary_split[s2c[sv]] = sv;
    }
    same.surviving_to_source_canonical.resize(n_can);
    std::iota(same.surviving_to_source_canonical.begin(),
              same.surviving_to_source_canonical.end(), Id(0));
    same.triangle_chart_ids.assign(nf, 0);
    same.surviving_source_tris.resize(nf);
    for (std::size_t f = 0; f < nf; ++f) {
      same.triangle_chart_ids[f] = tris[f].chart_id;
      same.surviving_source_tris[f] = static_cast<Id>(f);
    }
    return same;
  }

  struct EdgeEval {
    bool valid{false};
    double err{0.0};
    Vec3 p_new{};
    Id u{}, v{};
  };

  auto neighbors_of = [&](Id cv) {
    std::vector<Id> nbs;
    for (Id fid : can_v_tris[cv]) {
      if (!tris[fid].alive)
        continue;
      for (int k = 0; k < 3; ++k) {
        Id w = tris[fid].can_v[k];
        if (w != cv)
          nbs.push_back(w);
      }
    }
    std::sort(nbs.begin(), nbs.end());
    nbs.erase(std::unique(nbs.begin(), nbs.end()), nbs.end());
    return nbs;
  };

  auto evaluate_collapse = [&](Id u, Id v) -> EdgeEval {
    EdgeEval res;
    if (u == v || pinned[u] || pinned[v])
      return res;
    if (cfg.protect_region_boundaries && !cfg.canonical_regions.empty() &&
        cfg.canonical_regions[u] != cfg.canonical_regions[v]) {
      return res;
    }
    // Check Link condition on canonical closed/manifold neighborhood:
    auto nu = neighbors_of(u);
    auto nv = neighbors_of(v);
    std::vector<Id> common;
    std::set_intersection(nu.begin(), nu.end(), nv.begin(), nv.end(),
                          std::back_inserter(common));
    // Verify u-v is an active interior edge with exactly 2 common neighbors (link condition),
    // and check no common neighbor would drop below degree 3!
    std::size_t shared_tris = 0;
    for (Id fid : can_v_tris[u]) {
      if (!tris[fid].alive)
        continue;
      const auto& t = tris[fid].can_v;
      if (t[0] == v || t[1] == v || t[2] == v)
        ++shared_tris;
    }
    if (shared_tris != 2 || common.size() != 2)
      return res;
    // Check the 2 common neighbors (opposite vertices) won't collapse below degree 3:
    for (Id w : common) {
      if (neighbors_of(w).size() <= 3)
        return res;
    }

    Quadric Qsum = Q[u] + Q[v];
    Vec3 pu = can_pos[u], pv = can_pos[v], pm = (pu + pv) * 0.5;
    std::vector<Vec3> candidates{pm, pu, pv};
    if (auto opt = Qsum.solve_optimal()) {
      double seg_l = std::max(1e-6, len(pu - pv));
      if (len(*opt - pm) <= 1.25 * seg_l)
        candidates.insert(candidates.begin(), *opt);
    }

    // Also compute barycentric/segment parameter `alpha` along u->v for UV interpolation.
    // Note: since protect_uv_seams is enforced above (pinned[u]/pinned[v] on seam),
    // neither u nor v has split UVs, so each has a single unique UV!
    Id sv_u = can_to_splits[u][0];
    Id sv_v = can_to_splits[v][0];
    Vec2 uv_u = split_uv[sv_u], uv_v = split_uv[sv_v];
    Vec3 edge_vec = pv - pu;
    double edge_d2 = std::max(1e-18, dot(edge_vec, edge_vec));

    double best_err = std::numeric_limits<double>::infinity();
    Vec3 best_p{};
    bool any_ok = false;

    for (const Vec3& cand : candidates) {
      double err_sq = Qsum.evaluate(cand);
      double err_m = std::sqrt(err_sq / std::max(1e-12, Qsum.q[0] + Qsum.q[4] + Qsum.q[7]));
      // Use direct geometric distance bound too: point-to-segment + QEM sqrt error.
      double dist_seg = std::min(len(cand - pu), len(cand - pv));
      double metric = std::max(err_m * 0.1, dist_seg);
      if (metric > cfg.max_error_m)
        continue;

      double t_param = std::clamp(dot(cand - pu, edge_vec) / edge_d2, 0.0, 1.0);
      Vec2 uv_new{uv_u.x * (1.0 - t_param) + uv_v.x * t_param,
                  uv_u.y * (1.0 - t_param) + uv_v.y * t_param};

      bool geom_ok = true;
      for (Id s : {u, v}) {
        for (Id fid : can_v_tris[s]) {
          if (!tris[fid].alive)
            continue;
          const auto& cv = tris[fid].can_v;
          if ((cv[0] == u || cv[1] == u || cv[2] == u) &&
              (cv[0] == v || cv[1] == v || cv[2] == v)) {
            continue; // collapsed triangle
          }
          Vec3 old_p[3] = {can_pos[cv[0]], can_pos[cv[1]], can_pos[cv[2]]};
          Vec3 new_p[3] = {
              (cv[0] == u || cv[0] == v) ? cand : old_p[0],
              (cv[1] == u || cv[1] == v) ? cand : old_p[1],
              (cv[2] == u || cv[2] == v) ? cand : old_p[2],
          };
          Vec3 n0 = cross(old_p[1] - old_p[0], old_p[2] - old_p[0]);
          Vec3 n1 = cross(new_p[1] - new_p[0], new_p[2] - new_p[0]);
          double a0 = len(n0), a1 = len(n1);
          if (a0 <= 1e-18 || a1 <= 1e-14 || dot(n0, n1) <= 0.25 * a0 * a1) {
            geom_ok = false;
            break;
          }
          double e0 = len(new_p[1] - new_p[0]);
          double e1 = len(new_p[2] - new_p[1]);
          double e2 = len(new_p[0] - new_p[2]);
          double max_e = std::max({e0, e1, e2});
          double min_h = a1 / std::max(1e-14, max_e);
          if (max_e / std::max(1e-14, min_h) > 14.0) {
            geom_ok = false;
            break;
          }
          if (cfg.check_uv_flips) {
            const auto& sv = tris[fid].split_v;
            Vec2 new_uv[3] = {
                (sv[0] == sv_u || sv[0] == sv_v) ? uv_new : split_uv[sv[0]],
                (sv[1] == sv_u || sv[1] == sv_v) ? uv_new : split_uv[sv[1]],
                (sv[2] == sv_u || sv[2] == sv_v) ? uv_new : split_uv[sv[2]],
            };
            if (orient2(new_uv[0], new_uv[1], new_uv[2]) <= 1e-11) {
              geom_ok = false;
              break;
            }
          }
          if (cfg.eye_centers && cfg.eye_radius > 0.0) {
            for (int ei = 0; ei < 2; ++ei) {
              Vec3 ec = (*cfg.eye_centers)[ei];
              if (len(cand - ec) < 3.0 * cfg.eye_radius) {
                if (tri_point_dist(ec, new_p[0], new_p[1], new_p[2]) <
                    cfg.eye_radius + cfg.min_globe_clearance_m) {
                  geom_ok = false;
                  break;
                }
              }
            }
            if (!geom_ok)
              break;
          }
        }
        if (!geom_ok)
          break;
      }

      if (geom_ok && err_sq < best_err) {
        best_err = err_sq;
        best_p = cand;
        any_ok = true;
      }
    }

    if (any_ok) {
      res.valid = true;
      res.err = best_err;
      res.p_new = best_p;
      res.u = u;
      res.v = v;
    }
    return res;
  };

  struct HeapItem {
    double err;
    Id u, v;
    std::uint32_t stamp;
    bool operator>(const HeapItem& o) const {
      if (err != o.err)
        return err > o.err;
      return u != o.u ? u > o.u : v > o.v;
    }
  };
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;
  std::vector<std::uint32_t> v_stamp(n_can, 0);
  std::vector<bool> v_alive(n_can, true);

  for (const auto& [ek, cnt] : can_edge_deg) {
    if (cnt != 2)
      continue;
    auto ev = evaluate_collapse(ek.first, ek.second);
    if (ev.valid)
      heap.push({ev.err, ek.first, ek.second, 0});
  }

  std::size_t alive_tris = nf;
  double max_observed_err = 0.0;
  std::vector<Id> can_redirect(n_can);
  std::iota(can_redirect.begin(), can_redirect.end(), Id(0));

  while (!heap.empty() && alive_tris > target_tris) {
    auto item = heap.top();
    heap.pop();
    if (!v_alive[item.u] || !v_alive[item.v])
      continue;
    if (item.stamp != v_stamp[item.u] + v_stamp[item.v])
      continue;

    auto ev = evaluate_collapse(item.u, item.v);
    if (!ev.valid)
      continue;

    // Collapse u -> v!
    Id u = ev.u, v = ev.v;
    Id sv_u = can_to_splits[u][0];
    Id sv_v = can_to_splits[v][0];
    Vec3 pu = can_pos[u], pv = can_pos[v];
    Vec3 edge_vec = pv - pu;
    double edge_d2 = std::max(1e-18, dot(edge_vec, edge_vec));
    double t_param = std::clamp(dot(ev.p_new - pu, edge_vec) / edge_d2, 0.0, 1.0);
    Vec2 uv_new{split_uv[sv_u].x * (1.0 - t_param) + split_uv[sv_v].x * t_param,
                split_uv[sv_u].y * (1.0 - t_param) + split_uv[sv_v].y * t_param};

    double step_err = std::max(len(ev.p_new - pu), len(ev.p_new - pv));
    max_observed_err = std::max(max_observed_err, step_err);

    can_pos[v] = ev.p_new;
    split_uv[sv_v] = uv_new;
    Q[v] = Q[u] + Q[v];
    v_alive[u] = false;
    can_redirect[u] = v;
    ++v_stamp[v];

    // Move u's triangles onto v and kill shared triangles.
    std::vector<Id> moved;
    moved.reserve(can_v_tris[u].size());
    for (Id fid : can_v_tris[u]) {
      if (!tris[fid].alive)
        continue;
      auto& cv = tris[fid].can_v;
      if (cv[0] == v || cv[1] == v || cv[2] == v) {
        tris[fid].alive = false;
        --alive_tris;
        continue;
      }
      for (int k = 0; k < 3; ++k) {
        if (cv[k] == u) {
          cv[k] = v;
          tris[fid].split_v[k] = sv_v;
        }
      }
      moved.push_back(fid);
    }
    can_v_tris[v].insert(can_v_tris[v].end(), moved.begin(), moved.end());
    can_v_tris[u].clear();

    // Compact dead triangles from v's list and push updated neighbor edges.
    std::vector<Id> clean_vt;
    clean_vt.reserve(can_v_tris[v].size());
    for (Id fid : can_v_tris[v])
      if (tris[fid].alive)
        clean_vt.push_back(fid);
    can_v_tris[v].swap(clean_vt);

    for (Id nb : neighbors_of(v)) {
      Id a = std::min(v, nb), b = std::max(v, nb);
      auto nev = evaluate_collapse(a, b);
      if (nev.valid)
        heap.push({nev.err, a, b, v_stamp[a] + v_stamp[b]});
    }
  }

  // Compact surviving canonical & split vertices + surviving triangles!
  auto resolve_can = [&](Id c) {
    while (can_redirect[c] != c)
      c = can_redirect[c];
    return c;
  };

  DecimateOutput out;
  out.mesh.name = input_split_mesh.name;
  out.mesh.material = input_split_mesh.material;
  out.max_error_m = max_observed_err;

  std::vector<Id> old_can_to_new(n_can, geometry::no_halfedge);
  for (Id cv = 0; cv < n_can; ++cv) {
    if (!v_alive[cv])
      continue;
    bool used = false;
    for (Id fid : can_v_tris[cv]) {
      if (tris[fid].alive) {
        used = true;
        break;
      }
    }
    if (!used)
      continue;
    old_can_to_new[cv] = static_cast<Id>(out.surviving_to_source_canonical.size());
    out.surviving_to_source_canonical.push_back(cv);
  }
  out.canonical_to_primary_split.assign(out.surviving_to_source_canonical.size(),
                                        geometry::no_halfedge);

  std::vector<Id> old_split_to_new(n_split, geometry::no_halfedge);
  for (std::size_t f = 0; f < nf; ++f) {
    if (!tris[f].alive)
      continue;
    out.surviving_source_tris.push_back(static_cast<Id>(f));
    out.triangle_chart_ids.push_back(tris[f].chart_id);
    for (int k = 0; k < 3; ++k) {
      Id old_sv = tris[f].split_v[k];
      Id old_cv = resolve_can(tris[f].can_v[k]);
      Id new_cv = old_can_to_new[old_cv];
      need(new_cv != geometry::no_halfedge, "decimator lost surviving vertex");
      Id new_sv = old_split_to_new[old_sv];
      if (new_sv == geometry::no_halfedge) {
        new_sv = static_cast<Id>(out.mesh.vertices.size());
        old_split_to_new[old_sv] = new_sv;
        Vertex v = input_split_mesh.vertices[old_sv];
        v.position = can_pos[old_cv];
        v.uv = split_uv[old_sv];
        v.tangent.reset();
        out.mesh.vertices.push_back(v);
        out.split_to_canonical.push_back(new_cv);
        if (out.canonical_to_primary_split[new_cv] == geometry::no_halfedge)
          out.canonical_to_primary_split[new_cv] = new_sv;
      }
      out.mesh.indices.push_back(new_sv);
    }
  }
  rebuild_normals_in_place(out.mesh,out.split_to_canonical);
  return out;
}

} // namespace

std::string_view seam_kind_name(SeamKind k) noexcept {
  switch (k) {
  case SeamKind::PosteriorMidline:
    return "posterior_midline";
  case SeamKind::NeckCollar:
    return "neck_collar";
  case SeamKind::TorsoLateral:
    return "torso_lateral";
  case SeamKind::ShoulderRing:
    return "shoulder_ring";
  case SeamKind::HipRing:
    return "hip_ring";
  case SeamKind::ArmMedial:
    return "arm_medial";
  case SeamKind::LegMedial:
    return "leg_medial";
  case SeamKind::WristRing:
    return "wrist_ring";
  case SeamKind::AnkleRing:
    return "ankle_ring";
  case SeamKind::HandPerimeter:
    return "hand_perimeter";
  case SeamKind::FootPerimeter:
    return "foot_perimeter";
  case SeamKind::EarBoundary:
    return "ear_boundary";
  case SeamKind::EyePosteriorMeridian:
    return "eye_posterior_meridian";
  case SeamKind::TopologicalCut:
    return "topological_cut";
  }
  return "unknown";
}

std::string_view lod_tier_name(LodTier t) noexcept {
  switch (t) {
  case LodTier::High:
    return "high";
  case LodTier::Medium:
    return "medium";
  case LodTier::Low:
    return "low";
  case LodTier::Preview:
    return "preview";
  }
  return "unknown";
}

bool CharacterTopologyReport::valid() const noexcept {
  if (!finite || !welded_closed_oriented || welded_components != 1 ||
      welded_boundary_edges != 0 || unintended_boundary_edges != 0 ||
      seam_position_mismatches != 0 || nonmanifold_edges != 0 ||
      nonmanifold_vertices != 0 || degenerate_faces != 0 || duplicate_faces != 0 ||
      winding_conflicts != 0 || unused_vertices != 0 || bad_normals != 0 ||
      zero_area_faces != 0 || outward_normal_conflicts != 0 || signed_volume_m3 <= 0.0 ||
      split_margin_vertices != 0) {
    return false;
  }
  if (min_globe_clearance_m[0] <= 0.0 || min_globe_clearance_m[1] <= 0.0)
    return false;
  if (self_intersections && *self_intersections > 0)
    return false;
  return true;
}

double HybridControlMesh::quad_face_fraction() const noexcept {
  const std::size_t total = quads.size() + triangles.size();
  return total == 0 ? 0.0 : double(quads.size()) / double(total);
}

bool CharacterUvReport::valid() const noexcept {
  return triangles > 0 && flipped == 0 && degenerate == 0 && outside == 0 &&
         overlapping_pairs == 0 && protected_margin_splits == 0;
}

CharacterTopologyReport analyze_character_topology(
    const character_anatomy::CharacterMesh& ch,
    std::span<const std::uint32_t> split_to_canonical,
    std::span<const ExplicitSeamEdge> explicit_seams,
    bool check_self_intersections,
    std::size_t intersection_budget) {
  CharacterTopologyReport r;
  r.vertices = ch.skin.vertices.size();
  r.triangles = ch.skin.indices.size() / 3;
  if (ch.skin.vertices.empty() || ch.skin.indices.empty() || ch.skin.indices.size() % 3 != 0)
    return r;
  if (!split_to_canonical.empty() && split_to_canonical.size() != r.vertices)
    fail("split_to_canonical size mismatch");

  r.finite = true;
  r.min_foot_y_m = std::numeric_limits<double>::infinity();
  for (const auto& v : ch.skin.vertices) {
    if (!fin(v.position) || !fin(v.normal) || !fin(v.uv))
      r.finite = false;
    double nl = len(v.normal);
    if (!fin(nl) || std::abs(nl - 1.0) > 1e-3)
      ++r.bad_normals;
    r.min_foot_y_m = std::min(r.min_foot_y_m, v.position.y);
  }
  if (!r.finite)
    return r;

  // Check zero-area, aspect ratios, and outward normal agreement.
  r.min_triangle_area_m2 = std::numeric_limits<double>::infinity();
  for (std::size_t f = 0; f < r.triangles; ++f) {
    Id i0 = ch.skin.indices[3 * f];
    Id i1 = ch.skin.indices[3 * f + 1];
    Id i2 = ch.skin.indices[3 * f + 2];
    if (i0 >= r.vertices || i1 >= r.vertices || i2 >= r.vertices) {
      r.finite = false;
      return r;
    }
    Vec3 a = ch.skin.vertices[i0].position;
    Vec3 b = ch.skin.vertices[i1].position;
    Vec3 c = ch.skin.vertices[i2].position;
    Vec3 fn = cross(b - a, c - a);
    double area = 0.5 * len(fn);
    r.min_triangle_area_m2 = std::min(r.min_triangle_area_m2, area);
    if (area <= 1e-16)
      ++r.zero_area_faces;
    double e0 = len(b - a), e1 = len(c - b), e2 = len(a - c);
    double max_e = std::max({e0, e1, e2});
    double h = (2.0 * area) / std::max(1e-18, max_e);
    double aspect = max_e / std::max(1e-18, h);
    r.max_aspect_ratio = std::max(r.max_aspect_ratio, aspect);
    Vec3 avg_vn = ch.skin.vertices[i0].normal + ch.skin.vertices[i1].normal +
                  ch.skin.vertices[i2].normal;
    if (dot(fn, avg_vn) <= 0.0)
      ++r.outward_normal_conflicts;
  }

  auto raw_topo = geometry::analyze(ch.skin, 1e-9);
  r.closed_oriented = raw_topo.closed_oriented();
  r.components = raw_topo.components;
  r.boundary_edges = raw_topo.boundary_edges;
  r.nonmanifold_edges = raw_topo.nonmanifold_edges;
  r.nonmanifold_vertices = raw_topo.nonmanifold_vertices;
  r.degenerate_faces = raw_topo.degenerate_faces;
  r.duplicate_faces = raw_topo.duplicate_faces;
  r.winding_conflicts = raw_topo.winding_conflicts;
  r.unused_vertices = raw_topo.unused_vertices;
  r.signed_volume_m3 = raw_topo.signed_volume;

  // Build explicit seam edge set & verify welded manifoldness.
  std::set<std::uint64_t> seam_edge_set;
  for (const auto& se : explicit_seams)
    seam_edge_set.insert(pack_edge(se.canonical_v0, se.canonical_v1));
  r.seam_edge_count = seam_edge_set.size();

  if (split_to_canonical.empty()) {
    r.canonical_vertices = r.vertices;
    r.welded_closed_oriented = r.closed_oriented;
    r.welded_components = r.components;
    r.welded_boundary_edges = r.boundary_edges;
    r.unintended_boundary_edges = r.boundary_edges;
  } else {
    Id max_can = 0;
    for (Id c : split_to_canonical)
      max_can = std::max(max_can, c);
    need(max_can < r.vertices, "canonical vertex ID outside dense split-mesh provenance");
    r.canonical_vertices = static_cast<std::size_t>(max_can) + 1;

    std::vector<Vec3> can_pos(r.canonical_vertices);
    std::vector<bool> can_seen(r.canonical_vertices, false);
    std::vector<std::size_t> split_counts(r.canonical_vertices, 0);
    for (std::size_t i = 0; i < r.vertices; ++i) {
      Id c = split_to_canonical[i];
      ++split_counts[c];
      if (!can_seen[c]) {
        can_pos[c] = ch.skin.vertices[i].position;
        can_seen[c] = true;
      } else if (len(ch.skin.vertices[i].position - can_pos[c]) > 1e-11) {
        ++r.seam_position_mismatches;
      }
    }
    for (Id pm : ch.protected_margin_vertices) {
      if (pm < r.vertices && split_counts[split_to_canonical[pm]] > 1)
        ++r.split_margin_vertices;
    }

    // Build welded Mesh for canonical topology check & measure seam lengths + boundary containment.
    Mesh welded;
    welded.vertices.resize(r.canonical_vertices);
    for (Id c = 0; c < r.canonical_vertices; ++c)
      welded.vertices[c].position = can_pos[c];
    welded.indices.reserve(ch.skin.indices.size());
    for (Id idx : ch.skin.indices)
      welded.indices.push_back(split_to_canonical[idx]);

    auto wtopo = geometry::analyze(welded, 1e-9);
    r.welded_closed_oriented = wtopo.closed_oriented();
    r.welded_components = wtopo.components;
    r.welded_boundary_edges = wtopo.boundary_edges;
    r.nonmanifold_edges = std::max(r.nonmanifold_edges, wtopo.nonmanifold_edges);
    r.nonmanifold_vertices = std::max(r.nonmanifold_vertices, wtopo.nonmanifold_vertices);
    r.degenerate_faces = std::max(r.degenerate_faces, wtopo.degenerate_faces);
    r.duplicate_faces = std::max(r.duplicate_faces, wtopo.duplicate_faces);
    r.winding_conflicts = std::max(r.winding_conflicts, wtopo.winding_conflicts);
    r.signed_volume_m3 = wtopo.signed_volume;

    // Every boundary halfedge on the split mesh must map to a declared seam edge!
    for (std::size_t h = 0; h < raw_topo.twins.size(); ++h) {
      if (raw_topo.twins[h] == geometry::no_halfedge) {
        Id u = ch.skin.indices[h];
        Id v = ch.skin.indices[(h / 3) * 3 + (h + 1) % 3];
        Id cu = split_to_canonical[u], cv = split_to_canonical[v];
        if (!seam_edge_set.contains(pack_edge(cu, cv)))
          ++r.unintended_boundary_edges;
      }
    }
    for (std::uint64_t pk : seam_edge_set) {
      Id a = static_cast<Id>(pk >> 32);
      Id b = static_cast<Id>(pk & 0xffffffffULL);
      if (a < r.canonical_vertices && b < r.canonical_vertices)
        r.seam_length_m += len(can_pos[a] - can_pos[b]);
    }
  }

  for (int i = 0; i < 2; ++i)
    r.min_globe_clearance_m[i] = compute_globe_clearance(ch.skin, ch.eye_centers[i], ch.eye_radius);

  // Verify P3.6 facial rig compatibility dynamically (never assumed without checking).
  try {
    auto hv = character_anatomy::extract_head_view(ch);
    auto rig = facial::make_template_rig(hv);
    auto expr = facial::evaluate(hv.skin, hv.eyes, rig, {0.5, 0.5, 0.0, 0.0, 0.0});
    r.supports_p36_facial_rig = expr.diagnostics.passed;
  } catch (...) {
    r.supports_p36_facial_rig = false;
  }

  if (check_self_intersections) {
    auto scan = scan_self_intersections_bvh(ch.skin, split_to_canonical, 1e-9, intersection_budget);
    r.self_intersections = scan.intersections;
    r.intersection_comparisons = scan.comparisons;
  }
  return r;
}

CharacterUvReport inspect_character_uvs(
    const Mesh& m,
    unsigned resolution,
    std::span<const std::uint32_t> triangle_chart_ids,
    std::span<const std::uint32_t> split_to_canonical,
    std::span<const std::uint32_t> protected_margin_vertices) {
  need(resolution >= 1 && resolution <= 4096, "UV inspection resolution outside [1, 4096]");
  validate_mesh_basic(m);
  const std::size_t nf = m.indices.size() / 3;
  need(triangle_chart_ids.empty() || triangle_chart_ids.size() == nf,
       "triangle_chart_ids size mismatch");
  need(split_to_canonical.empty() || split_to_canonical.size() == m.vertices.size(),
       "split_to_canonical size mismatch");

  CharacterUvReport rep;
  rep.resolution = resolution;
  rep.triangles = nf;
  rep.min_texels_per_m = std::numeric_limits<double>::infinity();

  if (!split_to_canonical.empty()) {
    std::unordered_map<Id, std::size_t> counts;
    for (Id c : split_to_canonical)
      ++counts[c];
    for (const auto& [c, cnt] : counts) {
      (void)c;
      if (cnt > 1)
        rep.seam_split_vertices += (cnt - 1);
    }
    for (Id pm : protected_margin_vertices) {
      if (pm < split_to_canonical.size() && counts[split_to_canonical[pm]] > 1)
        ++rep.protected_margin_splits;
    }
  }

  struct Entry {
    std::size_t id;
    UvTriBox box;
  };
  std::vector<Entry> ordered;
  ordered.reserve(nf);
  std::vector<double> texels_per_m;
  texels_per_m.reserve(nf);
  std::vector<double> stretches;
  stretches.reserve(nf);
  std::set<Id> charts;

  for (std::size_t f = 0; f < nf; ++f) {
    Id c = triangle_chart_ids.empty() ? 0 : triangle_chart_ids[f];
    charts.insert(c);
    const Vertex& v0 = m.vertices[m.indices[3 * f]];
    const Vertex& v1 = m.vertices[m.indices[3 * f + 1]];
    const Vertex& v2 = m.vertices[m.indices[3 * f + 2]];
    double area_uv2 = orient2(v0.uv, v1.uv, v2.uv);
    double area_3d2 = len(cross(v1.position - v0.position, v2.position - v0.position));
    if (area_uv2 < -kUvEps)
      ++rep.flipped;
    if (std::abs(area_uv2) <= kUvEps || area_3d2 <= 1e-20)
      ++rep.degenerate;

    UvTriBox bx{std::min({v0.uv.x, v1.uv.x, v2.uv.x}),
                std::max({v0.uv.x, v1.uv.x, v2.uv.x}),
                std::min({v0.uv.y, v1.uv.y, v2.uv.y}),
                std::max({v0.uv.y, v1.uv.y, v2.uv.y})};
    if (bx.l < 0.0 || bx.t < 0.0 || bx.r > 1.0 || bx.b > 1.0)
      ++rep.outside;
    rep.summed_uv_area += 0.5 * std::abs(area_uv2);

    if (std::abs(area_uv2) > kUvEps) {
      ordered.push_back({f, bx});
      if (area_3d2 > 1e-20) {
        double d = double(resolution) * std::sqrt(std::abs(area_uv2) / area_3d2);
        texels_per_m.push_back(d);
        rep.min_texels_per_m = std::min(rep.min_texels_per_m, d);
        rep.max_texels_per_m = std::max(rep.max_texels_per_m, d);
        auto [lmax, lmin] = triangle_singular_values(
            v0.position, v1.position, v2.position, v0.uv, v1.uv, v2.uv);
        stretches.push_back(std::sqrt(0.5 * (lmax * lmax + lmin * lmin)));
      }
    }
  }
  rep.charts = charts.size();
  rep.uv_coverage_fraction = rep.summed_uv_area;
  if (!fin(rep.min_texels_per_m))
    rep.min_texels_per_m = 0.0;
  if (!texels_per_m.empty()) {
    std::sort(texels_per_m.begin(), texels_per_m.end());
    rep.p50_texels_per_m = texels_per_m[texels_per_m.size() / 2];
  }
  if (!stretches.empty()) {
    std::sort(stretches.begin(), stretches.end());
    double med = std::max(1e-12, stretches[stretches.size() / 2]);
    double sum_s = 0.0;
    for (double s : stretches)
      sum_s += s / med;
    rep.mean_stretch = sum_s / double(stretches.size());
    rep.p95_stretch = stretches[std::min(stretches.size() - 1, (stretches.size() * 95) / 100)] / med;
  }

  std::sort(ordered.begin(), ordered.end(), [](const Entry& a, const Entry& b) {
    return a.box.l < b.box.l || (a.box.l == b.box.l && a.id < b.id);
  });
  // Sweep in X. The active set contains exactly the earlier intervals with
  // right edge > the current left edge. Index active Y intervals by their top
  // edge and keep the largest active bottom edge of every segment-tree node.
  // A prefix query with top < current bottom and max(bottom) > current top
  // visits exactly the strict two-dimensional AABB candidates, including
  // those from invalid/out-of-range UVs that still need diagnostics.
  // Unlike the old X-only budget, vertically disjoint strips cannot exhaust
  // the 50M narrow-phase allowance. Every surviving pair still uses the same
  // original strict-interior SAT predicate (including its epsilon).
  if (ordered.empty())
    return rep;
  const size_t n = ordered.size();
  std::vector<size_t> y_order(n), y_rank(n);
  std::iota(y_order.begin(), y_order.end(), size_t{0});
  std::sort(y_order.begin(), y_order.end(), [&](size_t a, size_t b) {
    const auto &x = ordered[a], &y = ordered[b];
    return x.box.t < y.box.t || (x.box.t == y.box.t && x.id < y.id);
  });
  for (size_t i = 0; i < n; ++i)
    y_rank[y_order[i]] = i;
  size_t leaves = 1, height = 0;
  while (leaves < n) {
    leaves *= 2;
    ++height;
  }
  constexpr size_t pair_budget = 50000000;
  constexpr double inactive = -std::numeric_limits<double>::infinity();
  std::vector<double> max_bottom(2 * leaves, inactive);
  auto set_bottom = [&](size_t i, double bottom) {
    size_t node = leaves + y_rank[i];
    max_bottom[node] = bottom;
    while ((node /= 2) != 0)
      max_bottom[node] = std::max(max_bottom[2 * node], max_bottom[2 * node + 1]);
  };
  // At most one insertion/removal per triangle; tie by original sweep index
  // for deterministic traversal. Endpoints touching only at X or Y are
  // excluded just as in the original sweep.
  using Expiry = std::pair<double, size_t>;
  std::priority_queue<Expiry, std::vector<Expiry>, std::greater<Expiry>> expiry;
  size_t candidates = 0, visits = 0;
  // A visited internal node either contains a reported leaf, shares the one
  // prefix-boundary path, or is a pruned child of such a node. Hence this
  // explicit bound covers tree traversal for every accepted exact pair plus
  // every query, independent of the magnitude or aspect ratio of UVs.
  const size_t visit_budget = 2 * (height + 1) * (n + pair_budget + 1);
  for (size_t i = 0; i < n; ++i) {
    const auto &e = ordered[i];
    while (!expiry.empty() && expiry.top().first <= e.box.l) {
      set_bottom(expiry.top().second, inactive);
      expiry.pop();
    }
    const size_t prefix = static_cast<size_t>(std::lower_bound(
        y_order.begin(), y_order.end(), e.box.b, [&](size_t j, double bottom) {
          return ordered[j].box.t < bottom;
        }) - y_order.begin());
    auto uvs=[&](size_t f){return std::array<Vec2,3>{m.vertices[m.indices[3*f]].uv,m.vertices[m.indices[3*f+1]].uv,m.vertices[m.indices[3*f+2]].uv};};
    const auto a = uvs(e.id);
    auto query = [&](auto &&self, size_t node, size_t lo, size_t hi) -> void {
      need(++visits <= visit_budget, "character UV broad-phase visit budget exceeded");
      if (lo >= prefix || max_bottom[node] <= e.box.t)
        return;
      if (hi - lo == 1) {
        need(++candidates <= pair_budget,
                "character UV overlap comparison budget exceeded");
        const auto b = uvs(ordered[y_order[lo]].id);
        if (!uv_disjoint_on_edges(a, b) && !uv_disjoint_on_edges(b, a))
          ++rep.overlapping_pairs;
        return;
      }
      const size_t mid = lo + (hi - lo) / 2;
      self(self, 2 * node, lo, mid);
      self(self, 2 * node + 1, mid, hi);
    };
    if (prefix)
      query(query, 1, 0, leaves);
    set_bottom(i, e.box.b);
    expiry.emplace(e.box.r, i);
  }
  return rep;
}

HybridControlMesh extract_quad_dominant_topology(
    const character_anatomy::CharacterMesh& ch,
    std::span<const ExplicitSeamEdge> explicit_seams) {
  validate_mesh_basic(ch.skin);
  const std::size_t nf = ch.skin.indices.size() / 3;
  auto loop_edges = collect_semantic_loop_edges(ch);
  std::set<std::uint64_t> seam_set;
  for (const auto& se : explicit_seams)
    seam_set.insert(pack_edge(se.canonical_v0, se.canonical_v1));

  struct HalfUse {
    Id face{};
    Id a{}, b{}, opp{};
  };
  std::map<EdgeKey, std::vector<HalfUse>> edges;
  std::vector<Vec3> fnorm(nf);
  std::vector<double> farea(nf);
  for (std::size_t f = 0; f < nf; ++f) {
    Id v0 = ch.skin.indices[3 * f];
    Id v1 = ch.skin.indices[3 * f + 1];
    Id v2 = ch.skin.indices[3 * f + 2];
    Vec3 cr = cross(ch.skin.vertices[v1].position - ch.skin.vertices[v0].position,
                    ch.skin.vertices[v2].position - ch.skin.vertices[v0].position);
    farea[f] = 0.5 * len(cr);
    fnorm[f] = unit_safe(cr);
    Id vs[3] = {v0, v1, v2};
    for (int k = 0; k < 3; ++k) {
      Id a = vs[k], b = vs[(k + 1) % 3], c = vs[(k + 2) % 3];
      edges[make_edge(a, b)].push_back({static_cast<Id>(f), a, b, c});
    }
  }

  struct Candidate {
    double score;
    Id f0, f1;
    std::array<Id, 4> q{};
  };
  std::vector<Candidate> cands;
  cands.reserve(nf);

  for (const auto& [ek, uses] : edges) {
    if (uses.size() != 2)
      continue;
    if (uses[0].a == uses[1].a)
      continue; // winding mismatch
    std::uint64_t pk = pack_edge(ek.first, ek.second);
    if (loop_edges.contains(pk) || seam_set.contains(pk))
      continue; // NEVER break a semantic loop or cross a seam!

    Id a = uses[0].a, b = uses[0].b, c = uses[0].opp, d = uses[1].opp;
    if (c == d)
      continue;
    std::array<Id, 4> q{a, d, b, c};
    Vec3 navg = unit_safe(fnorm[uses[0].face] + fnorm[uses[1].face]);
    if (dot(fnorm[uses[0].face], fnorm[uses[1].face]) <= 0.25 || len(navg) < 0.5)
      continue;

    double angle_pen = 0.0;
    bool convex = true;
    for (int k = 0; k < 4; ++k) {
      Vec3 e1 = unit_safe(ch.skin.vertices[q[(k + 1) % 4]].position -
                          ch.skin.vertices[q[k]].position);
      Vec3 e2 = unit_safe(ch.skin.vertices[q[(k + 2) % 4]].position -
                          ch.skin.vertices[q[(k + 1) % 4]].position);
      if (dot(cross(e1, e2), navg) <= 1e-6) {
        convex = false;
        break;
      }
      angle_pen += std::abs(dot(e1, e2));
    }
    if (!convex)
      continue;

    // Prefer pairing triangles that belong to the same SemanticRegion and whose diagonal is longer than perimeter average.
    double diag_len = len(ch.skin.vertices[a].position - ch.skin.vertices[b].position);
    double perim_avg = 0.25 * (len(ch.skin.vertices[q[1]].position - ch.skin.vertices[q[0]].position) +
                               len(ch.skin.vertices[q[2]].position - ch.skin.vertices[q[1]].position) +
                               len(ch.skin.vertices[q[3]].position - ch.skin.vertices[q[2]].position) +
                               len(ch.skin.vertices[q[0]].position - ch.skin.vertices[q[3]].position));
    double diag_bonus = (diag_len > perim_avg) ? 0.0 : 1.0;
    double reg_pen = 0.0;
    if (uses[0].face < ch.triangle_regions.size() && uses[1].face < ch.triangle_regions.size() &&
        ch.triangle_regions[uses[0].face] != ch.triangle_regions[uses[1].face]) {
      reg_pen = 0.5;
    }
    cands.push_back({angle_pen + diag_bonus + reg_pen, uses[0].face, uses[1].face, q});
  }

  std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
    if (a.score != b.score)
      return a.score < b.score;
    return a.f0 != b.f0 ? a.f0 < b.f0 : a.f1 < b.f1;
  });

  HybridControlMesh out;
  out.name = ch.skin.name + " (quad-dominant control)";
  out.vertices = ch.skin.vertices;
  out.vertex_regions = ch.vertex_regions;
  out.explicit_seams.assign(explicit_seams.begin(), explicit_seams.end());
  out.total_input_triangles = nf;
  out.limitation_note =
      "Deterministic semantic quad-dominant recovery over structured character surface rings; "
      "poles and 96->36 / 20->38 transition zippers remain explicit triangles. Not arbitrary "
      "polygon-soup quad retopology.";

  std::vector<bool> used(nf, false);
  double quad_area = 0.0, total_area = 0.0;
  for (double a : farea)
    total_area += a;

  for (const auto& c : cands) {
    if (used[c.f0] || used[c.f1])
      continue;
    used[c.f0] = used[c.f1] = true;
    auto reg = (c.f0 < ch.triangle_regions.size()) ? ch.triangle_regions[c.f0]
                                                   : character_anatomy::SemanticRegion::Cranium;
    out.quads.push_back({c.q, reg});
    quad_area += farea[c.f0] + farea[c.f1];
  }
  for (std::size_t f = 0; f < nf; ++f) {
    if (used[f])
      continue;
    auto reg = (f < ch.triangle_regions.size()) ? ch.triangle_regions[f]
                                                : character_anatomy::SemanticRegion::Cranium;
    out.triangles.push_back(
        {{ch.skin.indices[3 * f], ch.skin.indices[3 * f + 1], ch.skin.indices[3 * f + 2]}, reg});
  }
  out.quad_area_fraction = total_area > 0.0 ? quad_area / total_area : 0.0;
  return out;
}

DeformationTopologyReport assess_deformation_topology(
    const character_anatomy::CharacterMesh& ch,
    std::span<const std::uint32_t> split_to_canonical,
    std::span<const ExplicitSeamEdge> explicit_seams) {
  DeformationTopologyReport rep;
  auto hybrid = extract_quad_dominant_topology(ch, explicit_seams);
  rep.quad_face_fraction = hybrid.quad_face_fraction();

  need(split_to_canonical.empty() || split_to_canonical.size()==ch.skin.vertices.size(),
       "invalid deformation seam provenance");
  auto edge_key=[&](Id a,Id b){return split_to_canonical.empty()?pack_edge(a,b)
       :pack_edge(split_to_canonical[a],split_to_canonical[b]);};
  std::set<std::uint64_t> quad_edge_set, mesh_edge_set;
  for (const auto& q : hybrid.quads) for (int k=0;k<4;++k)
    quad_edge_set.insert(edge_key(q.v[k], q.v[(k+1)%4]));
  for(size_t i=0;i<ch.skin.indices.size();i+=3)for(int k=0;k<3;++k)
    mesh_edge_set.insert(edge_key(ch.skin.indices[i+k],ch.skin.indices[i+(k+1)%3]));

  std::unordered_map<Id, std::size_t> can_split_counts;
  if (!split_to_canonical.empty()) {
    for (Id c : split_to_canonical)
      ++can_split_counts[c];
  }

  struct ZoneSpec {
    const char* zone;
    const char* loop;
    bool open_ok;
    bool require_unsplit;
  };
  constexpr std::array<ZoneSpec, 19> kZones{{
      {"eye_left", "eye.left.margin", false, true},
      {"eye_right", "eye.right.margin", false, true},
      {"mouth", "mouth.margin", false, true},
      {"neck", "neck.bridge.0", false, false},
      {"torso_waist", "torso.waist", false, false},
      {"shoulder_left", "shoulder.left", false, false},
      {"shoulder_right", "shoulder.right", false, false},
      {"elbow_left", "elbow.left", false, false},
      {"elbow_right", "elbow.right", false, false},
      {"wrist_left", "wrist.left", false, false},
      {"wrist_right", "wrist.right", false, false},
      {"knuckles_left", "hand.left.knuckles", false, false},
      {"knuckles_right", "hand.right.knuckles", false, false},
      {"hip_left", "hip.left", false, false},
      {"hip_right", "hip.right", false, false},
      {"knee_left", "knee.left", false, false},
      {"knee_right", "knee.right", false, false},
      {"ankle_left", "ankle.left", false, false},
      {"ankle_right", "ankle.right", false, false},
  }};

  rep.all_required_zones_ready = true;
  for (const auto& zs : kZones) {
    DeformationZoneReport zr;
    zr.zone_name = zs.zone;
    zr.loop_name = zs.loop;
    auto it = ch.loops.find(zs.loop);
    if (it == ch.loops.end() || it->second.size() < 4) {
      rep.all_required_zones_ready = false;
      rep.issues.push_back(std::string("Missing or degenerate deformation loop: ") + zs.loop);
      rep.zones.push_back(zr);
      continue;
    }
    const auto& ring = it->second;
    zr.loop_vertex_count = ring.size();
    zr.loop_unsplit = true;
    zr.min_edge_length_m = std::numeric_limits<double>::infinity();
    std::size_t quad_edges_hit = 0, mesh_edges_hit=0;
    for (std::size_t k = 0; k < ring.size(); ++k) {
      Id a = ring[k], b = ring[(k + 1) % ring.size()];
      if (a >= ch.skin.vertices.size() || b >= ch.skin.vertices.size()) {
        zr.loop_unsplit = false;
        rep.all_required_zones_ready = false;
        break;
      }
      if (!split_to_canonical.empty() && can_split_counts[split_to_canonical[a]] > 1)
        zr.loop_unsplit = false;
      double el = len(ch.skin.vertices[a].position - ch.skin.vertices[b].position);
      zr.min_edge_length_m = std::min(zr.min_edge_length_m, el);
      zr.max_edge_length_m = std::max(zr.max_edge_length_m, el);
      mesh_edges_hit+=mesh_edge_set.contains(edge_key(a,b));
      if (quad_edge_set.contains(edge_key(a,b)))
        ++quad_edges_hit;
    }
    if (!fin(zr.min_edge_length_m))
      zr.min_edge_length_m = 0.0;
    zr.loop_closed = !zs.open_ok && zr.min_edge_length_m > 1e-7 && mesh_edges_hit==ring.size();
    zr.quad_ring_present = quad_edges_hit >= (ring.size() / 2);
    if (zs.require_unsplit && !zr.loop_unsplit) {
      rep.all_required_zones_ready = false;
      rep.issues.push_back(std::string("Protected facial loop was split by UV seam: ") + zs.loop);
    }
    if (!zr.loop_closed) {
      rep.all_required_zones_ready = false;
      rep.issues.push_back(std::string("Deformation loop collapsed/open: ") + zs.loop);
    }
    if (!zr.quad_ring_present) {
      rep.all_required_zones_ready = false;
      rep.issues.push_back(std::string("Insufficient quad loop continuity on: ") + zs.loop);
    }
    rep.zones.push_back(zr);
  }
  return rep;
}

CharacterTopologyAsset unwrap_character_uvs(
    const character_anatomy::CharacterMesh& ch,
    const UvUnwrapOptions& opts) {
  validate_mesh_basic(ch.skin);
  need(ch.skin.indices.size() / 3 == ch.triangle_regions.size(),
       "CharacterMesh triangle_regions count mismatch");
  need(ch.skin.vertices.size() == ch.vertex_regions.size(),
       "CharacterMesh vertex_regions count mismatch");
  need(opts.resolution >= 64 && opts.resolution <= 4096, "UV resolution out of [64, 4096]");
  need(opts.padding_px >= 1 && opts.padding_px <= 32, "UV padding_px out of [1, 32]");
  need(fin(opts.face_density_boost) && opts.face_density_boost >= 1.0 &&
           opts.face_density_boost <= 3.0,
       "face_density_boost out of [1, 3]");
  need(fin(opts.hand_density_boost) && opts.hand_density_boost >= 1.0 &&
           opts.hand_density_boost <= 2.5,
       "hand_density_boost out of [1, 2.5]");
  need(opts.relax_iterations <= 64, "relax_iterations out of [0, 64]");

  // Validate input geometry is initially clean & manifold before UV cutting.
  auto pre_topo = analyze_character_topology(ch, {}, {}, false);
  need(pre_topo.finite && pre_topo.closed_oriented && pre_topo.components == 1,
       "input CharacterMesh must be finite, closed, outward-oriented, single-component");

  const std::size_t nf = ch.skin.indices.size() / 3;
  std::vector<int> tri_group(nf, 0);
  for (std::size_t f = 0; f < nf; ++f)
    tri_group[f] = semantic_group_id(ch.triangle_regions[f], opts.separate_ear_islands);

  // Split bilateral shells (Torso 1 -> 1/100; Hands 4,5 -> 4/101, 5/102; Feet 8,9 -> 8/103, 9/104)
  auto tri_centroid = [&](std::size_t f) {
    return (ch.skin.vertices[ch.skin.indices[3 * f]].position +
            ch.skin.vertices[ch.skin.indices[3 * f + 1]].position +
            ch.skin.vertices[ch.skin.indices[3 * f + 2]].position) *
           (1.0 / 3.0);
  };
  auto tri_normal = [&](std::size_t f) {
    Vec3 a = ch.skin.vertices[ch.skin.indices[3 * f]].position;
    Vec3 b = ch.skin.vertices[ch.skin.indices[3 * f + 1]].position;
    Vec3 c = ch.skin.vertices[ch.skin.indices[3 * f + 2]].position;
    return unit_safe(cross(b - a, c - a));
  };

  // Torso coronal split (1 = front, 100 = back) using vertical slice z midpoints:
  {
    double y_min = 1e30, y_max = -1e30;
    for (std::size_t f = 0; f < nf; ++f) {
      if (tri_group[f] == 1) {
        double y = tri_centroid(f).y;
        y_min = std::min(y_min, y);
        y_max = std::max(y_max, y);
      }
    }
    const int bins = 16;
    std::vector<double> z_sum(bins, 0.0);
    std::vector<int> z_cnt(bins, 0);
    for (std::size_t f = 0; f < nf; ++f) {
      if (tri_group[f] != 1)
        continue;
      Vec3 c = tri_centroid(f);
      int b = std::clamp(int((c.y - y_min) / std::max(1e-6, y_max - y_min) * bins), 0, bins - 1);
      z_sum[b] += c.z;
      ++z_cnt[b];
    }
    for (std::size_t f = 0; f < nf; ++f) {
      if (tri_group[f] != 1)
        continue;
      Vec3 c = tri_centroid(f);
      int b = std::clamp(int((c.y - y_min) / std::max(1e-6, y_max - y_min) * bins), 0, bins - 1);
      double z_mid = z_cnt[b] > 0 ? z_sum[b] / z_cnt[b] : 0.0;
      if (c.z < z_mid)
        tri_group[f] = 100;
    }
  }

  // Hand dorsal/palmar split (4/101 Left, 5/102 Right):
  auto split_hand = [&](int g_dorsal, int g_palmar, int side) {
    std::string side_tag = side > 0 ? "left" : "right";
    Vec3 n_dorsal{0.0, 1.0, 0.0};
    auto it_w = ch.landmarks.find("wrist." + side_tag + ".center");
    auto it_m = ch.landmarks.find("hand." + side_tag + ".middle_tip");
    auto it_t = ch.landmarks.find("hand." + side_tag + ".thumb_tip");
    auto it_k = ch.landmarks.find("hand." + side_tag + ".pinky_tip");
    if (it_w != ch.landmarks.end() && it_m != ch.landmarks.end() &&
        it_t != ch.landmarks.end() && it_k != ch.landmarks.end()) {
      Vec3 w_p = ch.skin.vertices[it_w->second.vertex_index].position;
      Vec3 m_p = ch.skin.vertices[it_m->second.vertex_index].position;
      Vec3 t_p = ch.skin.vertices[it_t->second.vertex_index].position;
      Vec3 k_p = ch.skin.vertices[it_k->second.vertex_index].position;
      Vec3 u_axis = unit_safe(m_p - w_p);
      Vec3 r_hint = unit_safe(t_p - k_p);
      Vec3 cand = unit_safe(cross(r_hint, u_axis) * double(side));
      if (len(cand) > 0.5)
        n_dorsal = cand;
    }

    std::vector<double> dots;
    for (std::size_t f = 0; f < nf; ++f) {
      if (tri_group[f] == g_dorsal)
        dots.push_back(dot(tri_centroid(f), n_dorsal));
    }
    if (dots.empty())
      return;
    std::sort(dots.begin(), dots.end());
    double d_mid = dots[dots.size() / 2];
    for (std::size_t f = 0; f < nf; ++f) {
      if (tri_group[f] == g_dorsal) {
        if (dot(tri_centroid(f), n_dorsal) < d_mid)
          tri_group[f] = g_palmar;
      }
    }
  };
  split_hand(4, 101, +1);
  split_hand(5, 102, -1);

  // Foot dorsal/plantar split (8/103 Left, 9/104 Right):
  auto split_foot = [&](int g_dorsal, int g_plantar) {
    double min_y = 1e30;
    for (std::size_t f = 0; f < nf; ++f) {
      if (tri_group[f] == g_dorsal)
        min_y = std::min(min_y, tri_centroid(f).y);
    }
    double sole_thresh = min_y + 0.015 * (ch.proportions.foot_scale * ch.proportions.stature_m / 1.72);
    for (std::size_t f = 0; f < nf; ++f) {
      if (tri_group[f] == g_dorsal) {
        Vec3 c = tri_centroid(f);
        Vec3 n = tri_normal(f);
        if (c.y <= sole_thresh && n.y < 0.15)
          tri_group[f] = g_plantar;
      }
    }
  };
  split_foot(8, 103);
  split_foot(9, 104);

  // Absorb any tiny stray disconnected sub-group island (< 12 tris) into majority neighbor group
  // so no tiny disconnected 1-triangle islands exist.
  {
    std::map<EdgeKey, std::vector<Id>> e_tris;
    for (std::size_t f = 0; f < nf; ++f) {
      for (int k = 0; k < 3; ++k)
        e_tris[make_edge(ch.skin.indices[3 * f + k], ch.skin.indices[3 * f + (k + 1) % 3])]
            .push_back(static_cast<Id>(f));
    }
    Dsu comp_dsu(nf);
    for (const auto& [ek, fs] : e_tris) {
      (void)ek;
      if (fs.size() == 2 && tri_group[fs[0]] == tri_group[fs[1]])
        comp_dsu.unite(fs[0], fs[1]);
    }
    std::map<Id, std::vector<Id>> comps;
    for (std::size_t f = 0; f < nf; ++f)
      comps[comp_dsu.find(static_cast<Id>(f))].push_back(static_cast<Id>(f));
    for (const auto& [root, fids] : comps) {
      (void)root;
      if (fids.size() >= 12)
        continue;
      std::map<int, int> nb_votes;
      for (Id f : fids) {
        for (int k = 0; k < 3; ++k) {
          EdgeKey ek = make_edge(ch.skin.indices[3 * f + k], ch.skin.indices[3 * f + (k + 1) % 3]);
          for (Id nf_id : e_tris[ek]) {
            if (tri_group[nf_id] != tri_group[f])
              ++nb_votes[tri_group[nf_id]];
          }
        }
      }
      if (!nb_votes.empty()) {
        int best_g = nb_votes.begin()->first;
        int best_v = -1;
        for (auto [g, v] : nb_votes) {
          if (v > best_v) {
            best_v = v;
            best_g = g;
          }
        }
        for (Id f : fids)
          tri_group[f] = best_g;
      }
    }
  }

  std::set<Id> global_protected(ch.protected_margin_vertices.begin(),
                                ch.protected_margin_vertices.end());

  std::vector<ExplicitSeamEdge> all_seams;
  add_boundary_seams_between_charts(ch.skin, tri_group, all_seams);

  struct GroupSpec {
    int id;
    const char* name;
    double boost;
    Vec3 up_hint;
  };
  double f_boost = opts.uniform_texel_density ? 1.0 : opts.face_density_boost;
  double h_boost = opts.uniform_texel_density ? 1.0 : opts.hand_density_boost;

  std::vector<GroupSpec> specs{
      {0, "head_neck", f_boost, {0, 1, 0}},
      {1, "torso_front", 1.0, {0, 1, 0}},
      {100, "torso_back", 1.0, {0, 1, 0}},
      {2, "arm_left", 1.0, {1, 0, 0}},
      {3, "arm_right", 1.0, {-1, 0, 0}},
      {4, "hand_left_dorsal", h_boost, {1, 0.3, 0}},
      {101, "hand_left_palmar", h_boost, {1, 0.3, 0}},
      {5, "hand_right_dorsal", h_boost, {-1, 0.3, 0}},
      {102, "hand_right_palmar", h_boost, {-1, 0.3, 0}},
      {6, "leg_left", 1.0, {0, 1, 0}},
      {7, "leg_right", 1.0, {0, 1, 0}},
      {8, "foot_left_dorsal", 1.0, {0, 0, 1}},
      {103, "foot_left_plantar", 1.0, {0, 0, 1}},
      {9, "foot_right_dorsal", 1.0, {0, 0, 1}},
      {104, "foot_right_plantar", 1.0, {0, 0, 1}},
  };
  if (opts.separate_ear_islands) {
    specs.push_back({10, "ear_left", f_boost, {0, 1, 0}});
    specs.push_back({11, "ear_right", f_boost, {0, 1, 0}});
  }

  std::vector<ChartMesh> disk_charts;
  for (const auto& sp : specs) {
    ChartMesh raw = extract_chart_from_group(ch.skin, tri_group, sp.id, sp.name, sp.boost,
                                             sp.up_hint, ch.triangle_regions);
    if (raw.tris.empty())
      continue;
    auto pieces = split_connected_chart_pieces(raw);
    for (auto& piece : pieces) {
      apply_anatomical_cuts_and_diskify(piece, sp.id, ch, global_protected, all_seams);
      if(sp.id==0 || sp.id==10 || sp.id==11) solve_character_disk(piece,ch,opts.relax_iterations);
      else solve_disk_uvs(piece, opts.relax_iterations);
      disk_charts.push_back(std::move(piece));
    }
  }

  auto chart_infos = pack_charts_into_atlas(disk_charts, opts.resolution, opts.padding_px);

  CharacterTopologyAsset out;
  out.character = ch;
  out.character.skin = assemble_split_mesh(
      ch.skin, disk_charts, out.split_to_canonical, out.canonical_to_primary_split,
      out.triangle_chart_ids);

  // Deduplicate explicit seams canonically.
  {
    std::map<std::uint64_t, ExplicitSeamEdge> uniq_seams;
    for (const auto& se : all_seams) {
      Id a = std::min(se.canonical_v0, se.canonical_v1);
      Id b = std::max(se.canonical_v0, se.canonical_v1);
      uniq_seams.try_emplace(pack_edge(a, b), ExplicitSeamEdge{a, b, se.kind});
    }
    out.explicit_seams.reserve(uniq_seams.size());
    for (const auto& [pk, se] : uniq_seams) {
      (void)pk;
      out.explicit_seams.push_back(se);
    }
  }

  // Remap vertex_regions, loops, landmarks, and protected_margin_vertices onto split indices.
  out.character.vertex_regions.resize(out.character.skin.vertices.size());
  for (std::size_t sv = 0; sv < out.character.skin.vertices.size(); ++sv) {
    out.character.vertex_regions[sv] = ch.vertex_regions[out.split_to_canonical[sv]];
  }
  for (auto& [lname, lvec] : out.character.loops) {
    (void)lname;
    for (Id& vid : lvec)
      vid = out.canonical_to_primary_split[vid];
  }
  for (auto& [lmname, lm] : out.character.landmarks) {
    (void)lmname;
    lm.vertex_index = out.canonical_to_primary_split[lm.vertex_index];
  }
  for (Id& pid : out.character.protected_margin_vertices)
    pid = out.canonical_to_primary_split[pid];

  // Unwrap eyes[0] and eyes[1] cleanly with posterior (-Z) meridian seam.
  if (opts.unwrap_eyes) {
    for (int ei = 0; ei < 2; ++ei) {
      auto generic_eye = unwrap_manifold_mesh_uvs(ch.eyes[ei], opts);
      out.character.eyes[ei] = std::move(generic_eye.mesh);
      out.eye_uv_reports[ei] = std::move(generic_eye.uv_report);
    }
  }

  out.skin_uv_report = inspect_character_uvs(
      out.character.skin, opts.resolution, out.triangle_chart_ids,
      out.split_to_canonical, out.character.protected_margin_vertices);
  out.skin_uv_report.per_chart = std::move(chart_infos);
  need(out.skin_uv_report.valid(),
       "unwrapped character UVs: flips=" + std::to_string(out.skin_uv_report.flipped) +
       ", degenerate=" + std::to_string(out.skin_uv_report.degenerate) +
       ", overlaps=" + std::to_string(out.skin_uv_report.overlapping_pairs) +
       ", margin splits=" + std::to_string(out.skin_uv_report.protected_margin_splits));

  out.topology_report = analyze_character_topology(
      out.character, out.split_to_canonical, out.explicit_seams, false);
  need(out.topology_report.valid(), "unwrapped character failed welded topology validation");
  out.source_canonical_map.resize(out.topology_report.canonical_vertices);
  std::iota(out.source_canonical_map.begin(), out.source_canonical_map.end(), Id(0));

  out.deformation_report = assess_deformation_topology(
      out.character, out.split_to_canonical, out.explicit_seams);
  return out;
}

CharacterTopologyAsset decimate_character_lod(
    const CharacterTopologyAsset& source,
    const LodSpec& spec) {
  validate_mesh_basic(source.character.skin);
  need(source.split_to_canonical.size() == source.character.skin.vertices.size(),
       "decimate_character_lod requires valid split_to_canonical provenance on source");
  need(spec.target_triangle_ratio > 0.0 && spec.target_triangle_ratio <= 1.0 &&
           fin(spec.target_triangle_ratio),
       "invalid target_triangle_ratio");

  Id max_can = 0;
  for (Id c : source.split_to_canonical)
    max_can = std::max(max_can, c);
  need(max_can < source.character.skin.vertices.size(),
       "canonical vertex ID outside dense split-mesh provenance");
  const std::size_t n_can = static_cast<std::size_t>(max_can) + 1;

  const auto nsv=source.character.skin.vertices.size();
  need(source.triangle_chart_ids.empty() || source.triangle_chart_ids.size()==source.character.skin.indices.size()/3,
       "invalid source triangle chart IDs");
  for(auto sv:source.character.protected_margin_vertices)need(sv<nsv,"invalid protected source vertex");
  for(const auto& l:source.character.landmarks)need(l.second.vertex_index<nsv,"invalid source landmark");
  for(const auto& ring:source.character.loops)for(auto sv:ring.second)need(sv<nsv,"invalid source loop vertex");
  DecimateConfig cfg;
  cfg.target_ratio = spec.target_triangle_ratio;
  cfg.min_triangles = spec.min_triangles;
  cfg.max_error_m = spec.max_geometric_error_m;
  cfg.protect_uv_seams = spec.protect_uv_seams;
  cfg.protect_region_boundaries = spec.protect_region_boundaries;
  cfg.eye_centers = source.character.eye_centers;
  cfg.eye_radius = source.character.eye_radius;
  cfg.min_globe_clearance_m = spec.min_globe_clearance_m;
  cfg.check_uv_flips = (source.skin_uv_report.triangles > 0 && source.skin_uv_report.valid());
  cfg.pinned_vertices.assign(n_can, false);
  cfg.canonical_regions.assign(n_can, character_anatomy::SemanticRegion::Cranium);

  for (std::size_t sv = 0; sv < source.character.skin.vertices.size(); ++sv) {
    Id cv = source.split_to_canonical[sv];
    if (sv < source.character.vertex_regions.size())
      cfg.canonical_regions[cv] = source.character.vertex_regions[sv];
  }
  if (spec.protect_margins_and_landmarks) {
    for (Id sv : source.character.protected_margin_vertices)
      cfg.pinned_vertices[source.split_to_canonical[sv]] = true;
    for (const auto& [name, lm] : source.character.landmarks) {
      (void)name;
      cfg.pinned_vertices[source.split_to_canonical[lm.vertex_index]] = true;
    }
  }
  if (spec.protect_joint_loops) {
    for (const auto& [lname, ring] : source.character.loops) {
      (void)lname;
      for (Id sv : ring)
        cfg.pinned_vertices[source.split_to_canonical[sv]] = true;
    }
  }

  if(spec.protect_joint_loops) {
    // Retain the strip adjacent to each deformation ring as well as the ring
    // itself. Pinning only its vertices allows QEM to erase the supporting quad.
    std::vector<bool> zone(n_can);
    for(const auto& z:source.deformation_report.zones) {
      auto it=source.character.loops.find(z.loop_name);if(it==source.character.loops.end())continue;
      for(Id v:it->second)zone[source.split_to_canonical[v]]=true;
    }
    for(size_t f=0;f<source.character.skin.indices.size();f+=3){
      std::array<Id,3> c{};for(size_t k=0;k<3;++k)c[k]=source.split_to_canonical[source.character.skin.indices[f+k]];
      if(zone[c[0]]||zone[c[1]]||zone[c[2]])for(Id v:c)cfg.pinned_vertices[v]=true;
    }
  }

  auto dec = decimate_split_mesh_core(
      source.character.skin, source.split_to_canonical, source.triangle_chart_ids, cfg);

  // Remap canonical vertex index in old space -> new canonical space.
  std::vector<Id> old_can_to_new(n_can, geometry::no_halfedge);
  for (Id new_c = 0; new_c < dec.surviving_to_source_canonical.size(); ++new_c)
    old_can_to_new[dec.surviving_to_source_canonical[new_c]] = new_c;

  CharacterTopologyAsset out;
  out.character = source.character;
  out.character.skin = std::move(dec.mesh);
  out.split_to_canonical = std::move(dec.split_to_canonical);
  out.canonical_to_primary_split = std::move(dec.canonical_to_primary_split);
  out.source_canonical_map = dec.surviving_to_source_canonical;
  out.triangle_chart_ids = std::move(dec.triangle_chart_ids);
  out.max_decimation_error_m = dec.max_error_m;

  out.character.vertex_regions.resize(out.character.skin.vertices.size());
  for (std::size_t sv = 0; sv < out.character.skin.vertices.size(); ++sv) {
    Id src_can = dec.surviving_to_source_canonical[out.split_to_canonical[sv]];
    out.character.vertex_regions[sv] = cfg.canonical_regions[src_can];
  }
  out.character.triangle_regions.resize(out.character.skin.indices.size() / 3);
  for (std::size_t f = 0; f < out.character.triangle_regions.size(); ++f) {
    Id src_f = dec.surviving_source_tris[f];
    out.character.triangle_regions[f] =
        src_f < source.character.triangle_regions.size()
            ? source.character.triangle_regions[src_f]
            : out.character.vertex_regions[out.character.skin.indices[3 * f]];
  }

  // Remap explicit seams (protected seam vertices survive verbatim!).
  for (const auto& se : source.explicit_seams) {
    Id c0 = se.canonical_v0 < n_can ? old_can_to_new[se.canonical_v0] : geometry::no_halfedge;
    Id c1 = se.canonical_v1 < n_can ? old_can_to_new[se.canonical_v1] : geometry::no_halfedge;
    if (c0 != geometry::no_halfedge && c1 != geometry::no_halfedge && c0 != c1)
      out.explicit_seams.push_back({c0, c1, se.kind});
  }

  // Remap protected margins, landmarks, and semantic loops safely.
  std::vector<Id> new_prot;
  for (Id old_sv : source.character.protected_margin_vertices) {
    Id old_c = source.split_to_canonical[old_sv];
    Id new_c = old_can_to_new[old_c];
    if (new_c != geometry::no_halfedge)
      new_prot.push_back(out.canonical_to_primary_split[new_c]);
  }
  out.character.protected_margin_vertices = std::move(new_prot);

  for (auto& [lmname, lm] : out.character.landmarks) {
    (void)lmname;
    Id old_c = source.split_to_canonical[lm.vertex_index];
    Id new_c = old_can_to_new[old_c];
    if (new_c != geometry::no_halfedge) {
      lm.vertex_index = out.canonical_to_primary_split[new_c];
      lm.region = out.character.vertex_regions[lm.vertex_index];
    }
  }
  for (auto& [lname, ring] : out.character.loops) {
    (void)lname;
    std::vector<Id> nr;
    nr.reserve(ring.size());
    for (Id old_sv : ring) {
      Id new_c = old_can_to_new[source.split_to_canonical[old_sv]];
      if (new_c != geometry::no_halfedge) {
        Id new_sv = out.canonical_to_primary_split[new_c];
        if (nr.empty() || nr.back() != new_sv)
          nr.push_back(new_sv);
      }
    }
    if (nr.size() > 1 && nr.front() == nr.back())
      nr.pop_back();
    ring = std::move(nr);
  }

  // Optionally decimate eye globes cleanly when targeting Low / Preview.
  if (spec.target_triangle_ratio < 0.75) {
    for (int ei = 0; ei < 2; ++ei) {
      if (source.character.eyes[ei].indices.size() / 3 > 360) {
        out.character.eyes[ei] =
            decimate_manifold_mesh(source.character.eyes[ei],
                                   std::max(0.25, spec.target_triangle_ratio), true);
        if (source.eye_uv_reports[ei].triangles > 0) {
          out.eye_uv_reports[ei] = inspect_character_uvs(
              out.character.eyes[ei], source.eye_uv_reports[ei].resolution);
        }
      }
    }
  }

  unsigned uv_res = source.skin_uv_report.resolution ? source.skin_uv_report.resolution : 1024;
  out.skin_uv_report = inspect_character_uvs(
      out.character.skin, uv_res, out.triangle_chart_ids,
      out.split_to_canonical, out.character.protected_margin_vertices);
  out.topology_report = analyze_character_topology(
      out.character, out.split_to_canonical, out.explicit_seams, false);
  out.deformation_report = assess_deformation_topology(
      out.character, out.split_to_canonical, out.explicit_seams);
  need(out.topology_report.valid(), "decimated LOD failed topology validation");
  need(out.skin_uv_report.valid(), "decimated LOD failed UV validation");
  return out;
}

CharacterLodSet build_character_lod_hierarchy(
    const character_anatomy::CharacterDocument& doc,
    std::uint64_t revision_id,
    const UvUnwrapOptions& uv_opts,
    bool include_high_res2) {
  const auto& rev = doc.revision(revision_id);
  CharacterLodSet set;

  // Evaluate requested revision at resolution 1 (Medium) and optionally resolution 2 (High).
  auto eval_at_res = [&](unsigned res) -> character_anatomy::CharacterMesh {
    if (rev.proportions.resolution == res)
      return doc.evaluate(revision_id);
    // The document owns semantic cross-resolution transfer. Reject ambiguous legacy offsets.
    if (!rev.fit_offsets.empty() &&
        rev.fit_offsets_resolution != 1 && rev.fit_offsets_resolution != 2) {
      throw std::invalid_argument(
          "CharacterRevision has fit_offsets without authored_resolution metadata; evaluate "
          "at native resolution or build LOD directly from evaluated CharacterMesh");
    }
    character_anatomy::CharacterDocument copy = doc;
    auto promoted = copy.add_proportions_revision(revision_id, [&] {
      auto p = rev.proportions;
      p.resolution = res;
      return p;
    }(), "lod_eval");
    return copy.evaluate(promoted);
  };

  if (include_high_res2) {
    try {
      auto high_mesh = eval_at_res(2);
      auto high_asset = unwrap_character_uvs(high_mesh, uv_opts);
      CharacterLodLevel lvl;
      lvl.tier = LodTier::High;
      lvl.supports_p36_facial_rig = high_asset.topology_report.supports_p36_facial_rig;
      lvl.asset = std::move(high_asset);
      lvl.reduction_ratio = 1.0;
      lvl.lod_to_source_canonical.resize(lvl.asset.topology_report.canonical_vertices);
      std::iota(lvl.lod_to_source_canonical.begin(), lvl.lod_to_source_canonical.end(), Id(0));
      set.levels.push_back(std::move(lvl));
    } catch (const std::exception& e) {
      set.warnings.push_back(std::string("High res=2 LOD skipped: ") + e.what());
    }
  }

  auto med_mesh = eval_at_res(1);
  auto med_set = build_character_lod_hierarchy(med_mesh, uv_opts);
  for (auto& lvl : med_set.levels) {
    if (!set.levels.empty()) {
      lvl.reduction_ratio = double(lvl.asset.character.skin.indices.size() / 3) /
                            double(set.levels.front().asset.character.skin.indices.size() / 3);
    }
    set.levels.push_back(std::move(lvl));
  }
  set.warnings.insert(set.warnings.end(), med_set.warnings.begin(), med_set.warnings.end());
  return set;
}

CharacterLodSet build_character_lod_hierarchy(
    const character_anatomy::CharacterMesh& base_mesh,
    const UvUnwrapOptions& uv_opts) {
  CharacterLodSet set;
  set.levels.reserve(3); // keep Medium reference valid while appending Low and Preview
  auto med_asset = unwrap_character_uvs(base_mesh, uv_opts);
  const double base_tris = double(med_asset.character.skin.indices.size() / 3);

  CharacterLodLevel med;
  med.tier = LodTier::Medium;
  med.supports_p36_facial_rig = med_asset.topology_report.supports_p36_facial_rig;
  med.lod_to_source_canonical.resize(med_asset.topology_report.canonical_vertices);
  std::iota(med.lod_to_source_canonical.begin(), med.lod_to_source_canonical.end(), Id(0));
  med.asset = std::move(med_asset);
  set.levels.push_back(std::move(med));

  const auto& med_ref = set.levels.back().asset;
  for (const auto& [tier, ratio, min_t, max_err] :
       std::array<std::tuple<LodTier, double, std::size_t, double>, 2>{
           {{LodTier::Low, 0.35, 3000, 0.010},
            {LodTier::Preview, 0.16, 1500, 0.025}}}) {
    LodSpec spec;
    spec.tier = tier;
    spec.target_triangle_ratio = ratio;
    spec.min_triangles = min_t;
    spec.max_geometric_error_m = max_err;
    spec.protect_joint_loops = (tier == LodTier::Low);
    spec.protect_region_boundaries = (tier == LodTier::Low);
    spec.protect_margins_and_landmarks = true;
    spec.protect_uv_seams = true;

    auto dec_asset = decimate_character_lod(med_ref, spec);
    CharacterLodLevel lvl;
    lvl.tier = tier;
    lvl.supports_p36_facial_rig = dec_asset.topology_report.supports_p36_facial_rig;
    lvl.reduction_ratio = double(dec_asset.character.skin.indices.size() / 3) / base_tris;
    lvl.max_qem_error_m = dec_asset.max_decimation_error_m;
    lvl.lod_to_source_canonical = dec_asset.source_canonical_map;
    lvl.asset = std::move(dec_asset);
    set.levels.push_back(std::move(lvl));
  }
  return set;
}

GenericUvResult unwrap_manifold_mesh_uvs(
    const Mesh& m,
    const UvUnwrapOptions& opts) {
  validate_mesh_basic(m);
  need(opts.resolution >= 16 && opts.resolution <= 4096, "UV resolution out of [16, 4096]");
  need(opts.padding_px >= 1 && opts.padding_px <= 32, "UV padding_px out of [1, 32]");

  auto topo = geometry::analyze(m, 1e-9);
  need(topo.nonmanifold_edges == 0 && topo.nonmanifold_vertices == 0 &&
           topo.degenerate_faces == 0 && topo.duplicate_faces == 0 &&
           topo.winding_conflicts == 0 && topo.unused_vertices == 0,
       "unwrap_manifold_mesh_uvs requires valid manifold non-degenerate mesh");

  ChartMesh raw;
  raw.name = m.name.empty() ? "mesh" : m.name;
  raw.positions.reserve(m.vertices.size());
  for (std::size_t i = 0; i < m.vertices.size(); ++i) {
    raw.positions.push_back(m.vertices[i].position);
    raw.local_to_orig_vert.push_back(static_cast<Id>(i));
    raw.local_to_canonical_vert.push_back(static_cast<Id>(i));
  }
  const std::size_t nf = m.indices.size() / 3;
  raw.tris.reserve(nf);
  raw.global_tri_indices.resize(nf);
  std::iota(raw.global_tri_indices.begin(), raw.global_tri_indices.end(), Id(0));
  for (std::size_t f = 0; f < nf; ++f) {
    std::array<Id, 3> t{m.indices[3 * f], m.indices[3 * f + 1], m.indices[3 * f + 2]};
    raw.tris.push_back(t);
    raw.surface_area_m2 += 0.5 * len(cross(raw.positions[t[1]] - raw.positions[t[0]],
                                           raw.positions[t[2]] - raw.positions[t[0]]));
  }

  auto pieces = split_connected_chart_pieces(raw);
  std::vector<ExplicitSeamEdge> seams;
  for (auto& p : pieces) {
    // Prefer posterior (-Z) minimal-|x| cut if closed sphere (e.g., eyeball globe).
    std::set<EdgeKey> pref;
    auto st = inspect_submesh(p.positions.size(), p.tris);
    if (st.boundary_loops.empty() && p.positions.size() >= 6) {
      Id lo = 0, hi = 0;
      double min_y = 1e30, max_y = -1e30;
      for (Id v = 0; v < p.positions.size(); ++v) {
        if (p.positions[v].y < min_y) {
          min_y = p.positions[v].y;
          lo = v;
        }
        if (p.positions[v].y > max_y) {
          max_y = p.positions[v].y;
          hi = v;
        }
      }
      Vec3 c{};
      for (const auto& vp : p.positions)
        c = c + vp;
      c = c * (1.0 / double(p.positions.size()));
      auto back_cost = [&](Id u, Id v) {
        Vec3 mid = (p.positions[u] + p.positions[v]) * 0.5 - c;
        return 10.0 * std::abs(mid.x) + (mid.z > 0.0 ? 100.0 * mid.z : 0.0);
      };
      for (const auto& e : find_cut_path(p, {lo}, {hi}, {}, back_cost))
        pref.insert(e);
    }
    diskify_by_tree_cotree(p, {}, pref, &seams, SeamKind::EyePosteriorMeridian);
    solve_disk_uvs(p, opts.relax_iterations);
  }

  auto infos = pack_charts_into_atlas(pieces, opts.resolution, opts.padding_px);

  GenericUvResult res;
  std::vector<Id> can_to_primary;
  res.mesh = assemble_split_mesh(m, pieces, res.split_to_canonical, can_to_primary,
                                 res.triangle_chart_ids);

  std::map<std::uint64_t, ExplicitSeamEdge> uniq;
  for (const auto& se : seams) {
    Id a = std::min(se.canonical_v0, se.canonical_v1);
    Id b = std::max(se.canonical_v0, se.canonical_v1);
    uniq.try_emplace(pack_edge(a, b), ExplicitSeamEdge{a, b, se.kind});
  }
  for (const auto& [pk, se] : uniq) {
    (void)pk;
    res.explicit_seams.push_back(se);
  }
  res.uv_report = inspect_character_uvs(res.mesh, opts.resolution, res.triangle_chart_ids,
                                        res.split_to_canonical);
  res.uv_report.per_chart = std::move(infos);
  need(res.uv_report.valid(), "unwrapped generic mesh failed UV validation");
  return res;
}

Mesh decimate_manifold_mesh(
    const Mesh& m,
    double target_triangle_ratio,
    bool protect_uv_seams,
    std::span<const std::uint32_t> protected_vertices) {
  validate_mesh_basic(m);
  auto topo = geometry::analyze(m, 1e-9);
  need(topo.nonmanifold_edges == 0 && topo.nonmanifold_vertices == 0 &&
           topo.degenerate_faces == 0 && topo.duplicate_faces == 0 &&
           topo.winding_conflicts == 0,
       "decimate_manifold_mesh requires valid manifold mesh");

  // Detect position-matched vertices (UV seams) via spatial weld map so seams move together.
  std::vector<Id> s2c(m.vertices.size());
  struct QPt {
    std::int64_t x, y, z;
    bool operator<(const QPt& o) const {
      return std::tie(x, y, z) < std::tie(o.x, o.y, o.z);
    }
  };
  std::map<QPt, Id> qmap;
  Id next_c = 0;
  for (std::size_t i = 0; i < m.vertices.size(); ++i) {
    Vec3 p = m.vertices[i].position;
    QPt key{static_cast<std::int64_t>(std::llround(p.x * 1e7)),
            static_cast<std::int64_t>(std::llround(p.y * 1e7)),
            static_cast<std::int64_t>(std::llround(p.z * 1e7))};
    auto [it, ins] = qmap.emplace(key, next_c);
    if (ins)
      ++next_c;
    s2c[i] = it->second;
  }

  DecimateConfig cfg;
  cfg.target_ratio = target_triangle_ratio;
  cfg.min_triangles = 12;
  cfg.max_error_m = 0.05;
  cfg.protect_uv_seams = protect_uv_seams;
  cfg.protect_region_boundaries = false;
  bool has_valid_uvs = true;
  for (std::size_t f = 0; f < m.indices.size(); f += 3) {
    if (orient2(m.vertices[m.indices[f]].uv, m.vertices[m.indices[f + 1]].uv,
                m.vertices[m.indices[f + 2]].uv) <= kUvEps) {
      has_valid_uvs = false;
      break;
    }
  }
  cfg.check_uv_flips = has_valid_uvs;
  cfg.pinned_vertices.assign(next_c, false);
  for (Id pv : protected_vertices) {
    need(pv < m.vertices.size(), "protected vertex index out of bounds");
    cfg.pinned_vertices[s2c[pv]] = true;
  }
  return decimate_split_mesh_core(m, s2c, {}, cfg).mesh;
}

namespace {
J uv_report_to_json(const CharacterUvReport& u) {
  J charts = J::array();
  for (const auto& c : u.per_chart) {
    charts.push_back({{"name", c.name},
                      {"vertices", c.vertex_count},
                      {"triangles", c.triangle_count},
                      {"surface_area_m2", c.surface_area_m2},
                      {"uv_area", c.uv_area},
                      {"density_weight", c.density_weight},
                      {"uv_bounds", c.uv_bounds},
                      {"mean_conformal_ratio", c.mean_conformal_ratio},
                      {"p95_stretch", c.p95_stretch}});
  }
  return {{"resolution", u.resolution},
          {"triangles", u.triangles},
          {"charts", u.charts},
          {"flipped", u.flipped},
          {"degenerate", u.degenerate},
          {"outside", u.outside},
          {"overlapping_pairs", u.overlapping_pairs},
          {"summed_uv_area", u.summed_uv_area},
          {"uv_coverage_fraction", u.uv_coverage_fraction},
          {"min_texels_per_m", u.min_texels_per_m},
          {"p50_texels_per_m", u.p50_texels_per_m},
          {"max_texels_per_m", u.max_texels_per_m},
          {"mean_stretch", u.mean_stretch},
          {"p95_stretch", u.p95_stretch},
          {"seam_split_vertices", u.seam_split_vertices},
          {"protected_margin_splits", u.protected_margin_splits},
          {"valid", u.valid()},
          {"per_chart", std::move(charts)}};
}

J topo_report_to_json(const CharacterTopologyReport& t) {
  return {{"valid", t.valid()},
          {"finite", t.finite},
          {"closed_oriented", t.closed_oriented},
          {"welded_closed_oriented", t.welded_closed_oriented},
          {"vertices", t.vertices},
          {"canonical_vertices", t.canonical_vertices},
          {"triangles", t.triangles},
          {"components", t.components},
          {"welded_components", t.welded_components},
          {"boundary_edges", t.boundary_edges},
          {"welded_boundary_edges", t.welded_boundary_edges},
          {"unintended_boundary_edges", t.unintended_boundary_edges},
          {"seam_edge_count", t.seam_edge_count},
          {"seam_length_m", t.seam_length_m},
          {"seam_position_mismatches", t.seam_position_mismatches},
          {"nonmanifold_edges", t.nonmanifold_edges},
          {"nonmanifold_vertices", t.nonmanifold_vertices},
          {"degenerate_faces", t.degenerate_faces},
          {"duplicate_faces", t.duplicate_faces},
          {"winding_conflicts", t.winding_conflicts},
          {"unused_vertices", t.unused_vertices},
          {"bad_normals", t.bad_normals},
          {"zero_area_faces", t.zero_area_faces},
          {"min_triangle_area_m2", t.min_triangle_area_m2},
          {"max_aspect_ratio", t.max_aspect_ratio},
          {"outward_normal_conflicts", t.outward_normal_conflicts},
          {"signed_volume_m3", t.signed_volume_m3},
          {"min_globe_clearance_m", t.min_globe_clearance_m},
          {"min_foot_y_m", t.min_foot_y_m},
          {"split_margin_vertices", t.split_margin_vertices},
          {"supports_p36_facial_rig", t.supports_p36_facial_rig},
          {"self_intersections",
           t.self_intersections ? J(*t.self_intersections) : J(nullptr)}};
}
} // namespace

std::string topology_report_to_json_string(const CharacterTopologyAsset& a) {
  J zones = J::array();
  for (const auto& z : a.deformation_report.zones) {
    zones.push_back({{"zone", z.zone_name},
                     {"loop", z.loop_name},
                     {"vertices", z.loop_vertex_count},
                     {"closed", z.loop_closed},
                     {"unsplit", z.loop_unsplit},
                     {"quad_ring_present", z.quad_ring_present},
                     {"min_edge_length_m", z.min_edge_length_m},
                     {"max_edge_length_m", z.max_edge_length_m}});
  }
  return J{{"schema", "meshyni.character_topology.report.v1"},
           {"topology", topo_report_to_json(a.topology_report)},
           {"skin_uv", uv_report_to_json(a.skin_uv_report)},
           {"deformation",
            {{"all_required_zones_ready", a.deformation_report.all_required_zones_ready},
             {"quad_face_fraction", a.deformation_report.quad_face_fraction},
             {"issues", a.deformation_report.issues},
             {"zones", std::move(zones)}}},
           {"limitations",
            {"Structured semantic quad-dominant recovery and feature-preserving QEM LOD "
             "decimation; arbitrary unstructured polygon-soup quad retopology is not claimed."}}}
      .dump();
}

std::string lod_set_summary_to_json_string(const CharacterLodSet& set) {
  J lvls = J::array();
  for (const auto& l : set.levels) {
    lvls.push_back({{"tier", lod_tier_name(l.tier)},
                    {"reduction_ratio", l.reduction_ratio},
                    {"supports_p36_facial_rig", l.supports_p36_facial_rig},
                    {"topology", topo_report_to_json(l.asset.topology_report)},
                    {"skin_uv", uv_report_to_json(l.asset.skin_uv_report)}});
  }
  return J{{"schema", "meshyni.character_lod_set.v1"},
           {"levels", std::move(lvls)},
           {"warnings", set.warnings}}
      .dump();
}

std::string retopologize_character_document(std::string_view input) {
  need(input.size() <= 32u * 1024u * 1024u, "character-topology JSON exceeds 32 MiB");
  auto j = J::parse(input.begin(), input.end(), [](int depth, J::parse_event_t, J&) {
    need(depth <= 36, "character-topology JSON too deeply nested");
    return true;
  });
  need(j.is_object() && j.at("schema") == "meshyni.character_topology.v1",
       "unsupported character topology schema");

  character_anatomy::Proportions props;
  if (j.contains("proportions"))
    props = character_anatomy::proportions_from_json_string(j.at("proportions").dump());

  UvUnwrapOptions uv_opts;
  if (j.contains("uv_options")) {
    const auto& ju = j.at("uv_options");
    uv_opts.resolution = ju.value("resolution", uv_opts.resolution);
    uv_opts.padding_px = ju.value("padding_px", uv_opts.padding_px);
    uv_opts.uniform_texel_density = ju.value("uniform_texel_density", uv_opts.uniform_texel_density);
    uv_opts.face_density_boost = ju.value("face_density_boost", uv_opts.face_density_boost);
    uv_opts.hand_density_boost = ju.value("hand_density_boost", uv_opts.hand_density_boost);
    uv_opts.relax_iterations = ju.value("relax_iterations", uv_opts.relax_iterations);
    uv_opts.separate_ear_islands = ju.value("separate_ear_islands", uv_opts.separate_ear_islands);
    uv_opts.unwrap_eyes = ju.value("unwrap_eyes", uv_opts.unwrap_eyes);
  }

  bool build_lods = j.value("build_lod_hierarchy", false);
  bool check_self_ix = j.value("check_self_intersections", false);

  if (build_lods) {
    bool include_high = j.value("include_high_res2", false);
    auto doc = character_anatomy::CharacterDocument::create(props, "topology_input");
    auto lods = build_character_lod_hierarchy(doc, doc.head_revision(), uv_opts, include_high);
    if (include_high && (lods.levels.empty() || lods.levels.front().tier!=LodTier::High))
      fail(lods.warnings.empty()?"requested High tier unavailable":lods.warnings.front());
    if (check_self_ix)
      for (auto& level:lods.levels) {
        auto& a=level.asset;
        a.topology_report=analyze_character_topology(a.character,a.split_to_canonical,a.explicit_seams,true);
        need(a.topology_report.valid(),"LOD failed requested topology/self-intersection validation");
      }
    return lod_set_summary_to_json_string(lods);
  }
  auto base = character_anatomy::build_character(props);
  auto unwrapped = unwrap_character_uvs(base, uv_opts);
  if (check_self_ix) {
    unwrapped.topology_report = analyze_character_topology(
        unwrapped.character, unwrapped.split_to_canonical, unwrapped.explicit_seams, true);
  }
  return topology_report_to_json_string(unwrapped);
}

} // namespace meshyni::character_topology
