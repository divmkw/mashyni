#include "meshyni/sculpt.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

using namespace meshyni;
using namespace meshyni::sculpt;
namespace {
int count = 0;
void ok(bool b, const char *msg) {
  ++count;
  if (!b)
    throw std::runtime_error(msg);
}
void near(double a, double b, const char *msg) {
  ok(std::abs(a - b) < 1e-12, msg);
}
template <class Fn> void rejects(Fn fn, const char *msg) {
  bool bad = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  ok(bad, msg);
}
Vertex vertex(double x, double y, double z = 0) {
  return {{x, y, z}, {0, 0, 1}, {x, y}, {}};
}
Mesh square() {
  return {"plane",
          {vertex(0, 0), vertex(1, 0), vertex(1, 1), vertex(0, 1)},
          {0, 1, 2, 0, 2, 3},
          7};
}
QuadCage cube() {
  QuadCage q{"cube",
             {},
             {{0, 3, 2, 1},
              {4, 5, 6, 7},
              {0, 1, 5, 4},
              {3, 7, 6, 2},
              {0, 4, 7, 3},
              {1, 2, 6, 5}},
             5,
             {}};
  for (auto p : std::array<Vec3, 8>{{{-1, -1, -1},
                                     {1, -1, -1},
                                     {1, 1, -1},
                                     {-1, 1, -1},
                                     {-1, -1, 1},
                                     {1, -1, 1},
                                     {1, 1, 1},
                                     {-1, 1, 1}}})
    q.vertices.push_back({p, p, {0, 0}, {}});
  return q;
}
void test_brush() {
  auto m = square();
  for (auto &v : m.vertices)
    v.position.x -= .5;
  auto a = brush(m, {{-.5, 0, 0}, .8, .2, true, {}});
  near(a.vertices[0].position.z, .2, "left center");
  near(a.vertices[1].position.z, .2, "right center");
  near(a.vertices[2].position.z, 0, "outside");
  near(a.vertices[3].position.z, 0, "outside left");
  near(m.vertices[0].position.z, 0, "source untouched");
  ok(a.material == 7, "material preserved");
  a = brush(m, {{-.5, 0, 0}, .8, .2, true, {1, .5, 0, 0}});
  near(a.vertices[0].position.z, 0, "mask complete");
  near(a.vertices[1].position.z, .1, "mask partial");
  a = brush(m, {{0, 0, 0}, 1, .2, true, {}});
  near(a.vertices[0].position.z, .1, "overlap not additive");
  near(a.vertices[1].position.z, .1, "smoothstep half");
  near(a.vertices[1].uv.x, 1, "brush uv");
  rejects([&] { (void)brush(m, {{}, 1, .1, false, {1}}); }, "short mask");
  rejects([&] { (void)brush(m, {{}, 1, .1, false, {1, 1, 1, 1.1}}); },
          "out of range mask");
  m.vertices[0].tangent = Vec4{1, 0, 0, 1};
  rejects([&] { (void)brush(m, {}); }, "unsupported tangent");
}
void test_quad() {
  auto m = square();
  auto q = pair_planar_quads(m);
  ok(q.faces.size() == 1 && q.material == 7, "pair");
  auto sub = subdivide(q);
  near(sub.vertices[0].position.x, .125, "boundary x");
  near(sub.vertices[0].position.y, .125, "boundary y");
  near(sub.vertices[0].uv.x, 0, "UV edge not relaxed");
  ok(sub.vertices.size() == 9 && sub.faces.size() == 4, "quad topology");
  auto dense = triangulate(sub);
  ok(dense.indices.size() == 24, "tri output");
  for (auto &v : dense.vertices)
    near(v.normal.z, 1, "smooth plane normal");
  auto c = cube(), sm = subdivide(c);
  near(sm.vertices[0].position.x, -5. / 9, "cube smooth corner");
  near(sm.vertices[0].position.z, -5. / 9, "cube smooth corner z");
  ok(sm.faces.size() == 24 && sm.vertices.size() == 26, "closed cube topology");
  auto ep = sm.vertices[14].position;
  near(ep.x, 0, "sorted edge 01");
  near(ep.y, -.75, "smooth edge");
  near(ep.z, -.75, "smooth edge z");
  c.creases = {{0, 1, .5}};
  auto semi = subdivide(c);
  near(semi.vertices[14].position.z, -.875, "fractional sharpness");
  ok(semi.creases.size() == 2, "crease inheritance");
  c.creases = {{0, 1, 1}, {0, 3, 1}, {0, 4, 1}};
  auto cs = subdivide(c);
  near(cs.vertices[0].position.x, -1, "hard corner");
  near(cs.vertices[14].position.z, -1, "sharp edge midpoint");
  auto split = triangulate(cs);
  ok(split.vertices.size() > cs.vertices.size(), "corner normal fan split");
  c.creases = {{0, 2, 1}};
  rejects([&] { (void)subdivide(c); }, "reject nonedge crease");
  m.vertices[2].uv.x = .7;
  rejects([&] { (void)pair_planar_quads(m); }, "nonaffine UV");
  m = square();
  m.vertices[2].position.z = .1;
  rejects([&] { (void)pair_planar_quads(m); }, "nonplanar quad");
  m = square();
  m.indices.resize(3);
  m.vertices.pop_back();
  rejects([&] { (void)pair_planar_quads(m); }, "odd triangles");
  auto b = cube();
  b.faces.push_back(b.faces[0]);
  rejects([&] { (void)subdivide(b); }, "nonmanifold");
  auto bow = square();
  bow.vertices.push_back(vertex(-1, 0));
  bow.vertices.push_back(vertex(0, -1));
  bow.indices.insert(bow.indices.end(), {0, 4, 5});
  rejects([&] { (void)refine(bow, 2); }, "bowtie fan");
}
void test_refine() {
  auto m = square();
  auto r = refine(m, 1.01);
  ok(r.indices.size() == 12 && r.vertices.size() == 5,
     "one diagonal cut (no T junction)");
  auto r2 = refine(m, .45);
  double area = 0, maxe = 0, me = 0;
  std::map<std::pair<unsigned, unsigned>, unsigned> counts;
  for (std::size_t t = 0; t < r2.indices.size(); t += 3) {
    auto i = r2.indices[t], j = r2.indices[t + 1], k = r2.indices[t + 2];
    auto p = r2.vertices[i].position, q = r2.vertices[j].position,
         s = r2.vertices[k].position;
    double a = cross(q - p, s - p).z * .5;
    ok(a > 0, "winding");
    area += a;
    for (auto [u, v] : std::array<std::pair<unsigned, unsigned>, 3>{
             {{i, j}, {j, k}, {k, i}}}) {
      ++counts[std::minmax(u, v)];
      auto d = r2.vertices[u].position - r2.vertices[v].position;
      maxe = std::max(maxe, std::sqrt(dot(d, d)));
    }
  }
  for (auto [e, n] : counts) {
    ok(n == 1 || n == 2, "edge manifold");
    if (n == 1) {
      auto a = r2.vertices[e.first].position,
           b = r2.vertices[e.second].position;
      ok((a.x == b.x && (a.x == 0 || a.x == 1)) ||
             (a.y == b.y && (a.y == 0 || a.y == 1)),
         "interior no cracks");
    }
  }
  for (auto &v : r2.vertices) {
    me = std::max({me, std::abs(v.position.z), std::abs(v.uv.x - v.position.x),
                   std::abs(v.uv.y - v.position.y), std::abs(1 - v.normal.z)});
  }
  near(area, 1, "refinement area");
  near(me, 0, "surface/uv/normal max error");
  ok(maxe <= .45 && r2.material == 7, "target + material");
  auto again = refine(m, .45);
  ok(r2.indices == again.indices && r2.vertices.size() == again.vertices.size(),
     "stable indices");
  for (unsigned i = 0; i < r2.vertices.size(); ++i) {
    near(r2.vertices[i].position.x, again.vertices[i].position.x,
         "deterministic positions");
  }
  rejects([&] { (void)refine(m, .45, 0); }, "unmet target explicit");
  rejects([&] { (void)refine(m, 0); }, "invalid target");
  std::cout << "plane: " << r2.indices.size() / 3 << " tris, max edge " << maxe
            << ", area " << area << ", max surface/UV/normal component error "
            << me << "\n";
}
void test_animation_pair() {
  AnimatedAsset a;
  auto m = square();
  m.material = 0;
  a.scene.meshes = {m};
  a.scene.materials.resize(1);
  a.scene.nodes = {
      {"patch", -1, {}, {0}}, {"root", -1, {}, {}}, {"tip", 1, {}, {}}};
  a.rest_trs.resize(3);
  a.node_morph_weights = {{0}, {}, {}};
  a.skins = {{"rig", {1, 2}, {Mat4{}, Mat4{}}}};
  SkinBinding binding{0, 0, 0, {}};
  MorphTarget target;
  for (auto &v : m.vertices) {
    double w = .1 + .8 * v.position.x;
    binding.vertices.push_back({{0, 1, 0, 0}, {1 - w, w, 0, 0}});
    target.positions.push_back({.04 * v.position.x, 0, 0});
    target.normals.push_back({0, .02 * v.position.x, 0});
  }
  a.bindings = {binding};
  a.morphs = {{0, {target}, {0}}};
  a.clips = {
      {"bend",
       1,
       {{2,
         ChannelPath::Translation,
         Interpolation::Linear,
         3,
         {0, 1},
         {0, 0, 0, 0, 0, .3}},
        {0, ChannelPath::Weights, Interpolation::Linear, 1, {0, 1}, {0, 1}}}}};
  validate_asset(a);
  std::vector<Mesh> samples;
  for (auto t : {0., .37, 1.}) {
    auto baked = bake_pose(a, sample_clip(a, 0, t));
    samples.push_back(baked.meshes[baked.nodes[0].meshes[0]]);
  }
  rejects([&] { (void)static_mesh(a, 0); }, "explicit skin loss refusal");
  auto morph_only = a;
  morph_only.bindings.clear();
  rejects([&] { (void)static_mesh(morph_only, 0); },
          "explicit morph loss refusal");
  auto result = pair_for_animation(a, 0, samples);
  validate_asset(result.asset);
  ok(result.cage.faces.size() == 1 &&
         result.asset.bindings[0].vertices.size() == 4,
     "compatible animated quad");
  double err = 0;
  for (auto t : {0., .23, .37, .77, 1.}) {
    auto pre = bake_pose(a, sample_clip(a, 0, t));
    auto post = bake_pose(result.asset, sample_clip(result.asset, 0, t));
    auto &A = pre.meshes[pre.nodes[0].meshes[0]],
         &B = post.meshes[post.nodes[0].meshes[0]];
    for (std::size_t i = 0; i < A.vertices.size(); ++i) {
      auto delta = A.vertices[i].position - B.vertices[i].position;
      auto nd = A.vertices[i].normal - B.vertices[i].normal;
      err =
          std::max({err, std::sqrt(dot(delta, delta)), std::sqrt(dot(nd, nd))});
    }
  }
  near(err, 0, "animated position and normal error");
  auto folded = samples;
  folded[1].vertices[2].position.z += .2;
  rejects([&] { (void)pair_for_animation(a, 0, folded); },
          "reject pair across posed hinge");
  auto mismatch = samples;
  mismatch[0].indices.pop_back();
  rejects([&] { (void)pair_for_animation(a, 0, mismatch); },
          "reject changed pose correspondence");
  std::cout << "animated: 2 joints + 1 morph, 3 acceptance poses, 2 held-out "
               "poses; max vertex/normal error "
            << err << "\n";
}
void test_decimate() {
  Mesh fan{"fan",
           {vertex(0, 0), vertex(1, 0), vertex(0, 1), vertex(.25, .25)},
           {0, 1, 3, 1, 2, 3, 2, 0, 3},
           9};
  auto r = simplify_planar(fan);
  ok(r.vertices.size() == 3 && r.indices.size() == 3 && r.material == 9,
     "3-to-1 dissolve");
  auto a = r.vertices[r.indices[0]].position,
       b = r.vertices[r.indices[1]].position,
       c = r.vertices[r.indices[2]].position;
  near(cross(b - a, c - a).z, 1, "decimated winding/area");
  fan.vertices[3].uv.x = .8;
  ok(simplify_planar(fan).vertices.size() == 4, "protect UV detail");
  fan.vertices[3] = vertex(.25, .25, .01);
  ok(simplify_planar(fan).vertices.size() == 4, "protect relief");
  fan.vertices[3] = vertex(.25, .25);
  fan.vertices[3].normal.x = .1;
  ok(simplify_planar(fan).vertices.size() == 4, "protect normal detail");
}
} // namespace
int main() {
  try {
    test_brush();
    test_quad();
    test_refine();
    test_decimate();
    test_animation_pair();
    std::cout << "sculpt/topology: " << count << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "after " << count << " checks: " << e.what() << "\n";
    return 1;
  }
}
