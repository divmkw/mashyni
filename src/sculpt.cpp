#include "meshyni/sculpt.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

namespace meshyni::sculpt {
namespace {
using I = std::uint32_t;
using Edge = std::pair<I, I>;
using Tri = std::array<I, 3>;
constexpr std::size_t maxv = 250000, maxf = 1000000;
void require(bool b, const char *msg) {
  if (!b)
    throw std::invalid_argument(std::string("sculpt: ") + msg);
}
bool finite(Vec3 v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
double len(Vec3 v) { return std::hypot(v.x, v.y, v.z); }
Vec3 unit(Vec3 a) {
  auto l = len(a);
  require(std::isfinite(l) && l > 0, "undefined normal");
  return a * (1. / l);
}
Edge edge(I a, I b) { return std::minmax(a, b); }
Vec2 mix(Vec2 a, Vec2 b, double t) {
  return {a.x * (1 - t) + b.x * t, a.y * (1 - t) + b.y * t};
}
Vec3 mix(Vec3 a, Vec3 b, double t) { return a * (1 - t) + b * t; }
void attrs(const std::vector<Vertex> &vs) {
  require(!vs.empty() && vs.size() <= maxv, "vertex budget or empty mesh");
  for (auto &v : vs) {
    require(finite(v.position) && finite(v.normal) && std::isfinite(v.uv.x) &&
                std::isfinite(v.uv.y),
            "nonfinite attribute");
    require(!v.tangent, "tangent transfer unsupported; regenerate explicitly");
  }
}
struct Use {
  I face, a, b;
};
struct Graph {
  std::map<Edge, std::vector<Use>> es;
  std::vector<std::vector<I>> faces, adjacent;
};
template <class Face>
Graph topology(const std::vector<Vertex> &vs, const std::vector<Face> &fs) {
  attrs(vs);
  require(!fs.empty() && fs.size() <= maxf, "face budget or empty mesh");
  Graph g;
  g.faces.resize(vs.size());
  g.adjacent.resize(vs.size());
  for (I i = 0; i < fs.size(); ++i) {
    auto &f = fs[i];
    const auto n = f.size();
    for (std::size_t k = 0; k < n; k++) {
      I a = f[k], b = f[(k + 1) % n];
      require(a < vs.size() && b < vs.size() &&
                  std::count(f.begin(), f.end(), a) == 1,
              "bad index or repeated face vertex");
      g.faces[a].push_back(i);
      auto &u = g.es[edge(a, b)];
      require(u.size() < 2 && (u.empty() || u.front().a == b),
              "nonmanifold edge or inconsistent winding");
      u.push_back({i, a, b});
    }
    for (std::size_t k = 1; k + 1 < n; k++) {
      auto A = vs[f[k]].position - vs[f[0]].position,
           B = vs[f[k + 1]].position - vs[f[0]].position;
      require(len(cross(A, B)) > 1e-13 * len(A) * len(B), "degenerate face");
    }
  }
  for (auto &[e, us] : g.es) {
    g.adjacent[e.first].push_back(e.second);
    g.adjacent[e.second].push_back(e.first);
  }
  // A manifold vertex fan is a single connected component; degree alone misses
  // bow ties.
  for (I i = 0; i < vs.size(); ++i) {
    auto &incident = g.faces[i];
    require(!incident.empty(), "unused vertex");
    std::vector<I> todo{incident[0]};
    std::set<I> visited{incident[0]};
    for (std::size_t p = 0; p < todo.size(); ++p) {
      I fid = todo[p];
      auto &f = fs[fid];
      auto k = std::size_t(std::find(f.begin(), f.end(), i) - f.begin());
      for (I j : {f[(k + 1) % f.size()], f[(k + f.size() - 1) % f.size()]})
        for (auto use : g.es.at(edge(i, j)))
          if (visited.insert(use.face).second)
            todo.push_back(use.face);
    }
    require(visited.size() == incident.size(), "nonmanifold vertex");
  }
  return g;
}
std::vector<Tri> triangles(const Mesh &m) {
  require(m.indices.size() % 3 == 0 && m.indices.size() / 3 <= maxf,
          "triangle index count");
  std::vector<Tri> out;
  out.reserve(m.indices.size() / 3);
  for (std::size_t k = 0; k < m.indices.size(); k += 3)
    out.push_back({m.indices[k], m.indices[k + 1], m.indices[k + 2]});
  return out;
}
template <class Face>
std::vector<Vec3> normals(const std::vector<Vertex> &vs,
                          const std::vector<Face> &fs) {
  std::vector<Vec3> ns(vs.size());
  for (auto &f : fs) {
    Vec3 n{};
    for (std::size_t k = 1; k + 1 < f.size(); ++k)
      n = n + cross(vs[f[k]].position - vs[f[0]].position,
                    vs[f[k + 1]].position - vs[f[0]].position);
    for (I i : f)
      ns[i] = ns[i] + n;
  }
  for (auto &n : ns)
    n = unit(n);
  return ns;
}
std::map<Edge, double> sharp(const QuadCage &q, const Graph &g) {
  std::map<Edge, double> s;
  for (auto c : q.creases) {
    Edge k = edge(c.a, c.b);
    require(g.es.count(k) && std::isfinite(c.weight) && c.weight > 0 &&
                c.weight <= 1 && s.emplace(k, c.weight).second,
            "bad or repeated crease");
  }
  return s;
}
I third(Tri t, I a, I b) {
  for (I i : t)
    if (i != a && i != b)
      return i;
  throw std::logic_error("missing opposite");
}
void emit(Mesh &m, I a, I b, I c) {
  m.indices.insert(m.indices.end(), {a, b, c});
}
} // namespace
Mesh brush(const Mesh &m, const Brush &b) {
  require(finite(b.center) && std::isfinite(b.radius) && b.radius > 0 &&
              std::isfinite(b.strength),
          "invalid brush");
  require(b.mask.empty() || b.mask.size() == m.vertices.size(), "mask size");
  auto fs = triangles(m);
  auto g = topology(m.vertices, fs);
  auto ns = normals(m.vertices, fs);
  Mesh out = m;
  std::vector<bool> touched(m.vertices.size(), false);
  bool changed = false;
  for (I i = 0; i < m.vertices.size(); ++i) {
    double mask = b.mask.empty() ? 0 : b.mask[i];
    require(std::isfinite(mask) && mask >= 0 && mask <= 1, "invalid mask");
    auto p = m.vertices[i].position;
    double d = len(p - b.center);
    if (b.mirror_x)
      d = std::min(d, len(p - Vec3{-b.center.x, b.center.y, b.center.z}));
    if (d >= b.radius || mask == 1 || b.strength == 0)
      continue;
    double t = 1 - d / b.radius, w = t * t * (3 - 2 * t);
    out.vertices[i].position = p + ns[i] * (b.strength * w * (1 - mask));
    touched[i] = changed = true;
    for (I j : g.adjacent[i])
      touched[j] = true;
  }
  if (changed) {
    (void)topology(out.vertices, fs);
    for (auto &f : fs) {
      auto area = [&](const auto &v) {
        return cross(v[f[1]].position - v[f[0]].position,
                     v[f[2]].position - v[f[0]].position);
      };
      require(dot(area(m.vertices), area(out.vertices)) > 0,
              "brush would invert a face");
    }
    auto nn = normals(out.vertices, fs);
    for (I i = 0; i < nn.size(); ++i)
      if (touched[i])
        out.vertices[i].normal = nn[i];
  }
  return out;
}
static QuadCage pair_impl(const Mesh &m, double tol,
                          std::span<const Mesh> poses, double ptol) {
  require(std::isfinite(tol) && tol >= 0 && tol <= 1, "pair tolerance");
  auto fs = triangles(m);
  auto g = topology(m.vertices, fs);
  struct Candidate {
    double score;
    Edge e;
    I first, second;
    Quad q;
  };
  std::vector<Candidate> cs;
  auto pos = [&](I i) { return m.vertices[i].position; };
  auto uv = [&](I i) { return m.vertices[i].uv; };
  for (auto &[e, u] : g.es) {
    if (u.size() != 2)
      continue;
    I a = u[0].a, b = u[0].b, c = third(fs[u[0].face], a, b),
      d = third(fs[u[1].face], a, b);
    Quad q{a, d, b, c};
    auto n = unit(cross(pos(b) - pos(a), pos(c) - pos(a)));
    if (std::abs(dot(pos(d) - pos(a), n)) > tol)
      continue;
    double score = 0;
    bool convex = true;
    for (int k = 0; k < 4; ++k) {
      auto v = unit(pos(q[(k + 1) % 4]) - pos(q[k])),
           w = unit(pos(q[(k + 2) % 4]) - pos(q[(k + 1) % 4]));
      if (dot(cross(v, w), n) <= 1e-12) {
        convex = false;
        break;
      }
      score += std::abs(dot(v, w));
    }
    if (!convex)
      continue;
    // Requiring an affine chart protects texture interpolation in later
    // bilinear subdivision.
    auto ab = pos(b) - pos(a), ac = pos(c) - pos(a), ad = pos(d) - pos(a);
    auto area = cross(ab, ac);
    double den = dot(area, area);
    if (!(den > 0 && std::isfinite(den)))
      continue;
    double wb = dot(cross(ad, ac), area) / den,
           wc = dot(cross(ab, ad), area) / den, wa = 1 - wb - wc;
    if (std::hypot(wa * uv(a).x + wb * uv(b).x + wc * uv(c).x - uv(d).x,
                   wa * uv(a).y + wb * uv(b).y + wc * uv(c).y - uv(d).y) >
        std::max(1e-12, tol))
      continue;
    bool poses_ok = true;
    for (const Mesh &pose : poses) {
      auto pp = [&](I i) { return pose.vertices[i].position; };
      auto raw = cross(pp(b) - pp(a), pp(c) - pp(a));
      double length = len(raw);
      if (!(length > 0 && std::isfinite(length))) {
        poses_ok = false;
        break;
      }
      auto pn = raw * (1. / length);
      if (std::abs(dot(pp(d) - pp(a), pn)) > ptol) {
        poses_ok = false;
        break;
      }
      for (unsigned k = 0; k < 4; ++k) {
        auto v = pp(q[(k + 1) % 4]) - pp(q[k]),
             w = pp(q[(k + 2) % 4]) - pp(q[(k + 1) % 4]);
        double lv = len(v), lw = len(w);
        if (lv == 0 || lw == 0 || dot(cross(v, w), pn) <= 1e-12 * lv * lw) {
          poses_ok = false;
          break;
        }
      }
      if (!poses_ok)
        break;
    }
    if (poses_ok)
      cs.push_back({score, e, u[0].face, u[1].face, q});
  }
  std::sort(cs.begin(), cs.end(), [](const auto &a, const auto &b) {
    return a.score != b.score ? a.score < b.score : a.e < b.e;
  });
  QuadCage out{m.name, m.vertices, {}, m.material, {}};
  std::vector<bool> used(fs.size());
  for (auto &c : cs)
    if (!used[c.first] && !used[c.second]) {
      out.faces.push_back(c.q);
      used[c.first] = used[c.second] = true;
    }
  require(out.faces.size() * 2 == fs.size(),
          "no complete compatible planar quad pairing found");
  (void)topology(out.vertices, out.faces);
  return out;
}
QuadCage pair_planar_quads(const Mesh &m, double tol) {
  return pair_impl(m, tol, {}, 0);
}
const Mesh &static_mesh(const AnimatedAsset &a, std::size_t idx) {
  require(idx < a.scene.meshes.size(), "mesh index");
  for (auto &b : a.bindings)
    require(b.mesh != idx, "static topology edit would lose skin weights");
  for (auto &m : a.morphs)
    require(m.mesh != idx || m.targets.empty(),
            "static topology edit would lose morph targets");
  return a.scene.meshes[idx];
}
AnimatedQuadResult pair_for_animation(const AnimatedAsset &a, std::size_t idx,
                                      std::span<const Mesh> poses, double tol,
                                      double ptol) {
  require(idx < a.scene.meshes.size(), "mesh index");
  require(!poses.empty() && poses.size() <= 64 && std::isfinite(ptol) &&
              ptol >= 0,
          "invalid pose samples/tolerance");
  const auto &m = a.scene.meshes[idx];
  require(!m.vertices.empty() && m.vertices.size() <= maxv &&
              poses.size() <= 16000000u / m.vertices.size(),
          "pose sample budget");
  for (auto &b : a.bindings)
    if (b.mesh == idx)
      require(b.vertices.size() == m.vertices.size(),
              "bad skin correspondence");
  for (auto &mo : a.morphs)
    if (mo.mesh == idx)
      for (auto &t : mo.targets)
        require(
            (t.positions.empty() || t.positions.size() == m.vertices.size()) &&
                (t.normals.empty() || t.normals.size() == m.vertices.size()),
            "bad morph correspondence");
  for (auto &p : poses) {
    require(p.vertices.size() == m.vertices.size() && p.indices == m.indices,
            "pose topology differs from rest mesh");
    for (auto &v : p.vertices)
      require(finite(v.position), "nonfinite pose positions");
  }
  auto q = pair_impl(m, tol, poses, ptol);
  AnimatedQuadResult result{std::move(q), a};
  result.asset.scene.meshes[idx] = triangulate(result.cage);
  return result;
}
QuadCage subdivide(const QuadCage &in, unsigned levels) {
  require(levels <= 8, "subdivision levels");
  QuadCage q = in;
  for (unsigned l = 0;; l++) {
    auto g = topology(q.vertices, q.faces);
    auto s = sharp(q, g);
    if (l == levels)
      return q;
    require(q.vertices.size() + q.faces.size() + g.es.size() <= maxv &&
                q.faces.size() <= maxf / 4,
            "subdivision budget");
    QuadCage next{q.name, q.vertices, {}, q.material, {}};
    std::vector<I> face_id;
    std::map<Edge, I> edge_id;
    auto p = [&](I i) { return q.vertices[i].position; };
    for (auto &f : q.faces) {
      Vertex v;
      for (I i : f) {
        v.position = v.position + p(i) * .25;
        v.uv.x += q.vertices[i].uv.x * .25;
        v.uv.y += q.vertices[i].uv.y * .25;
      }
      face_id.push_back(static_cast<I>(next.vertices.size()));
      next.vertices.push_back(v);
    }
    for (auto &[e, u] : g.es) {
      auto [a, b] = e;
      auto mid = (p(a) + p(b)) * .5;
      Vertex v;
      v.position = mid;
      v.uv = mix(q.vertices[a].uv, q.vertices[b].uv, .5);
      double sw = s.contains(e) ? s[e] : 0;
      if (u.size() == 2)
        v.position =
            mix((p(a) + p(b) + next.vertices[face_id[u[0].face]].position +
                 next.vertices[face_id[u[1].face]].position) *
                    .25,
                mid, sw);
      auto id = static_cast<I>(next.vertices.size());
      edge_id[e] = id;
      next.vertices.push_back(v);
      if (sw > 0) {
        next.creases.push_back({a, id, sw});
        next.creases.push_back({id, b, sw});
      }
    }
    for (I i = 0; i < q.vertices.size(); ++i) {
      auto &adj = g.adjacent[i];
      double n = double(adj.size());
      Vec3 F{}, R{};
      std::vector<std::pair<double, I>> weights;
      for (I fi : g.faces[i])
        F = F + next.vertices[face_id[fi]].position *
                    (1. / double(g.faces[i].size()));
      for (I j : adj) {
        auto e = edge(i, j);
        R = R + (p(i) + p(j)) * (.5 / n);
        double sw = g.es[e].size() == 1 ? 1 : (s.contains(e) ? s[e] : 0);
        if (sw > 0)
          weights.push_back({sw, j});
      }
      Vec3 sm = (F + R * 2 + p(i) * (n - 3)) * (1. / n);
      std::sort(weights.begin(), weights.end(), std::greater<>());
      if (weights.size() >= 2) {
        auto cr =
            p(i) * .75 + (p(weights[0].second) + p(weights[1].second)) * .125;
        sm = mix(sm, cr, weights[1].first);
      }
      if (weights.size() >= 3)
        sm = mix(sm, p(i), weights[2].first);
      next.vertices[i].position = sm;
    }
    for (I k = 0; k < q.faces.size(); ++k) {
      auto f = q.faces[k];
      for (unsigned j = 0; j < 4; ++j)
        next.faces.push_back({f[j], edge_id.at(edge(f[j], f[(j + 1) % 4])),
                              face_id[k],
                              edge_id.at(edge(f[(j + 3) % 4], f[j]))});
    }
    auto nn = normals(next.vertices, next.faces);
    for (I i = 0; i < nn.size(); ++i)
      next.vertices[i].normal = nn[i];
    q = std::move(next);
  }
}
Mesh triangulate(const QuadCage &q) {
  auto g = topology(q.vertices, q.faces);
  auto s = sharp(q, g);
  Mesh m{q.name, q.vertices, {}, q.material};
  // Split only the shading vertex where a weight-one crease separates two face
  // fans.
  auto outfaces = q.faces;
  if (!s.empty())
    for (I i = 0; i < q.vertices.size(); ++i) {
      const auto &inc = g.faces[i];
      std::set<I> remaining(inc.begin(), inc.end());
      bool first = true;
      while (!remaining.empty()) {
        std::vector<I> component{*remaining.begin()};
        remaining.erase(remaining.begin());
        for (std::size_t k = 0; k < component.size(); ++k) {
          auto f = q.faces[component[k]];
          auto a = std::size_t(std::find(f.begin(), f.end(), i) - f.begin());
          for (I j : {f[(a + 1) % 4], f[(a + 3) % 4]}) {
            auto e = edge(i, j);
            if (s.contains(e) && s[e] >= 1)
              continue;
            for (auto u : g.es[e])
              if (remaining.erase(u.face))
                component.push_back(u.face);
          }
        }
        I id = i;
        if (!first) {
          require(m.vertices.size() < maxv, "sharp normal split budget");
          id = static_cast<I>(m.vertices.size());
          m.vertices.push_back(q.vertices[i]);
        }
        first = false;
        for (I fi : component)
          for (I &v : outfaces[fi])
            if (v == i)
              v = id;
      }
    }
  for (auto f : outfaces) {
    emit(m, f[0], f[1], f[2]);
    emit(m, f[0], f[2], f[3]);
  }
  if (!s.empty()) {
    auto ns = normals(m.vertices, outfaces);
    for (I i = 0; i < ns.size(); ++i)
      m.vertices[i].normal = ns[i];
  }
  return m;
}
Mesh refine(const Mesh &input, double target, unsigned rounds) {
  require(std::isfinite(target) && target > 0 && rounds <= 24,
          "invalid refinement target or rounds");
  Mesh m = input;
  for (unsigned r = 0;; ++r) {
    auto fs = triangles(m);
    auto g = topology(m.vertices, fs);
    std::map<Edge, I> cuts;
    for (auto &[e, uses] : g.es) {
      (void)uses;
      auto &a = m.vertices[e.first];
      auto &b = m.vertices[e.second];
      if (len(a.position - b.position) > target) {
        cuts.emplace(e, 0);
      }
    }
    if (cuts.empty())
      return m;
    require(r < rounds, "target not reached within refinement rounds");
    require(cuts.size() <= maxv - m.vertices.size(),
            "refinement vertex budget");
    std::size_t newtris = fs.size();
    for (auto &[e, id] : cuts) {
      (void)id;
      newtris += g.es[e].size();
    }
    require(newtris <= maxf, "refinement face budget");
    Mesh next{m.name, m.vertices, {}, m.material};
    next.indices.reserve(newtris * 3);
    for (auto &[e, id] : cuts) {
      auto &a = m.vertices[e.first];
      auto &b = m.vertices[e.second];
      Vertex v;
      v.position = mix(a.position, b.position, .5);
      v.uv = mix(a.uv, b.uv, .5);
      // Do not normalize here: a piecewise-linear input normal field
      // interpolates exactly at every original surface point; renderers
      // normalize after interpolation.
      v.normal = mix(a.normal, b.normal, .5);
      id = static_cast<I>(next.vertices.size());
      next.vertices.push_back(v);
    }
    for (auto f : fs) {
      std::array<I, 3> mid{};
      std::array<bool, 3> found{};
      unsigned count = 0;
      for (int k = 0; k < 3; ++k) {
        auto it = cuts.find(edge(f[k], f[(k + 1) % 3]));
        if (it != cuts.end()) {
          mid[k] = it->second;
          found[k] = true;
          ++count;
        }
      }
      if (count == 0) {
        emit(next, f[0], f[1], f[2]);
        continue;
      }
      if (count == 3) {
        emit(next, f[0], mid[0], mid[2]);
        emit(next, mid[0], f[1], mid[1]);
        emit(next, mid[2], mid[1], f[2]);
        emit(next, mid[0], mid[1], mid[2]);
        continue;
      }
      if (count == 1) {
        int k = found[0] ? 0 : found[1] ? 1 : 2;
        emit(next, f[k], mid[k], f[(k + 2) % 3]);
        emit(next, mid[k], f[(k + 1) % 3], f[(k + 2) % 3]);
        continue;
      }
      int k = !found[2] ? 0 : !found[0] ? 1 : 2;
      I a = f[k], b = f[(k + 1) % 3], c = f[(k + 2) % 3], u = mid[k],
        v = mid[(k + 1) % 3];
      emit(next, u, b, v);
      if (len(next.vertices[a].position - next.vertices[v].position) <=
          len(next.vertices[u].position - next.vertices[c].position)) {
        emit(next, a, u, v);
        emit(next, a, v, c);
      } else {
        emit(next, a, u, c);
        emit(next, u, v, c);
      }
    }
    m = std::move(next);
  }
}
Mesh simplify_planar(const Mesh &m, double tol) {
  require(std::isfinite(tol) && tol >= 0 && tol <= 1,
          "simplification tolerance");
  auto fs = triangles(m);
  auto g = topology(m.vertices, fs);
  std::vector<bool> locked(m.vertices.size()), removed(fs.size()),
      drop(m.vertices.size());
  std::vector<Tri> newfs;
  std::set<Tri> occupied;
  auto canonical = [](Tri t) {
    std::sort(t.begin(), t.end());
    return t;
  };
  for (auto f : fs)
    occupied.insert(canonical(f));
  for (I i = 0; i < m.vertices.size(); ++i) {
    auto &nbr = g.adjacent[i];
    auto &faces = g.faces[i];
    if (nbr.size() != 3 || faces.size() != 3 || locked[i])
      continue;
    if (std::any_of(nbr.begin(), nbr.end(), [&](I k) {
          return locked[k] || g.es[edge(i, k)].size() != 2;
        }))
      continue;
    Tri f = fs[faces[0]];
    auto k = std::size_t(std::find(f.begin(), f.end(), i) - f.begin());
    I a = f[(k + 1) % 3], b = f[(k + 2) % 3], c = 0;
    for (auto j : nbr)
      if (j != a && j != b)
        c = j;
    Tri outer{a, b, c};
    if (occupied.contains(canonical(outer)))
      continue;
    auto &A = m.vertices[a];
    auto &B = m.vertices[b];
    auto &C = m.vertices[c];
    auto &P = m.vertices[i];
    auto ab = B.position - A.position, ac = C.position - A.position,
         ap = P.position - A.position, n = cross(ab, ac);
    double den = dot(n, n);
    if (!(den > 0 && std::isfinite(den)) ||
        std::abs(dot(ap, n)) / std::sqrt(den) > tol)
      continue;
    double wb = dot(cross(ap, ac), n) / den, wc = dot(cross(ab, ap), n) / den,
           wa = 1 - wb - wc;
    if (std::min({wa, wb, wc}) <= 1e-12)
      continue;
    if (len((A.normal * wa + B.normal * wb + C.normal * wc) - P.normal) >
        std::max(1e-12, tol))
      continue;
    if (std::hypot(A.uv.x * wa + B.uv.x * wb + C.uv.x * wc - P.uv.x,
                   A.uv.y * wa + B.uv.y * wb + C.uv.y * wc - P.uv.y) >
        std::max(1e-12, tol))
      continue;
    for (auto j : nbr)
      locked[j] = true;
    locked[i] = true;
    drop[i] = true;
    for (auto j : faces)
      removed[j] = true;
    newfs.push_back(outer);
    occupied.insert(canonical(outer));
  }
  if (newfs.empty())
    return m;
  Mesh out{m.name, {}, {}, m.material};
  std::vector<I> remap(m.vertices.size());
  for (I i = 0; i < m.vertices.size(); ++i)
    if (!drop[i]) {
      remap[i] = static_cast<I>(out.vertices.size());
      out.vertices.push_back(m.vertices[i]);
    }
  auto write = [&](Tri f) { emit(out, remap[f[0]], remap[f[1]], remap[f[2]]); };
  for (I i = 0; i < fs.size(); ++i)
    if (!removed[i])
      write(fs[i]);
  for (auto f : newfs)
    write(f);
  (void)topology(out.vertices, triangles(out));
  return out;
}
} // namespace meshyni::sculpt
