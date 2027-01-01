#include "meshyni/character_rig.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
namespace meshyni::character_rig {
using C = character_anatomy::CharacterMesh;
using V = Vec3;
namespace {
void need(bool v, const char *m) {
  if (!v)
    throw std::invalid_argument(m);
}
double norm(V p) { return std::hypot(p.x, p.y, p.z); }
bool finite(V p) { return std::isfinite(norm(p)); }
V unit(V p) {
  auto n = norm(p);
  need(n > 1e-12 && std::isfinite(n), "character rig: degenerate axis");
  return p * (1 / n);
}
V center(const C &c, const std::string &name) {
  auto &l = c.loops.at(name);
  need(!l.empty(), "empty loop");
  V v{};
  for (auto i : l)
    v = v + c.skin.vertices.at(i).position;
  return v * (1. / l.size());
}
V lm(const C &c, const std::string &name) {
  return c.skin.vertices.at(c.landmarks.at(name).vertex_index).position;
}
double segment(V p, V a, V b) {
  V v = b - a;
  return norm(
      p -
      (a + v * std::clamp(dot(p - a, v) / std::max(1e-14, dot(v, v)), 0., 1.)));
}
std::string mirror(std::string s) {
  auto p = s.find(".left");
  if (p != s.npos)
    s.replace(p, 5, ".right");
  else if ((p = s.find(".right")) != s.npos)
    s.replace(p, 6, ".left");
  return s;
}
struct Bone {
  V end;
  int group;
  double width;
};
void add_shape(Rig &r, std::string name, MorphTarget t) {
  auto &m = r.asset.morphs[0];
  r.shapes.emplace(name, m.targets.size());
  m.targets.push_back(std::move(t));
  m.default_weights.push_back(0);
}
std::string corrective_for(const std::string &n) {
  return n.find("elbow.") == 0 || n.find("knee.") == 0 ? "corrective." + n : "";
}
} // namespace
Rig build(const C &c, const Settings &opt) {
  need(!c.skin.vertices.empty() && c.skin.vertices.size() <= 150000 &&
           c.skin.indices.size() <= 1000000 && c.skin.indices.size() % 3 == 0 &&
           c.skin.vertices.size() == c.vertex_regions.size(),
       "character rig requires B canonical body and region labels");
  Rig r;
  auto &a = r.asset;
  r.stature_m = c.proportions.stature_m;
  double s = r.stature_m / 1.72;
  need(s > 0 && std::isfinite(s), "invalid stature");
  a.scene = character_anatomy::to_scene(c);
  a.scene.nodes.clear();
  for (auto n : {"body", "globe.left", "globe.right"}) {
    auto k = a.scene.nodes.size();
    a.scene.nodes.push_back({n, -1, {}, {k}});
    a.rest_trs.emplace_back();
  }
  a.skins.emplace_back();
  auto &skin = a.skins.back();
  skin.name = "semantic-humanoid";
  std::vector<Bone> bones;
  auto add = [&](std::string n, std::string parent, V pos, V end, int group,
                 double width, V axis, double lo, double hi) {
    auto node = a.scene.nodes.size(), slot = r.joints.size();
    int par = parent.empty() ? -1 : int(r.slots.at(parent));
    if (auto it = opt.placement.find(n); it != opt.placement.end()) {
      need(finite(it->second) && norm(it->second - pos) <= .20 * s,
           "joint replacement exceeds 20cm scaled bound");
      pos = it->second;
    }
    if (auto it = opt.limits_rad.find(n); it != opt.limits_rad.end()) {
      lo = it->second[0];
      hi = it->second[1];
    }
    need(std::isfinite(lo) && std::isfinite(hi) && lo >= -3.142 &&
             hi <= 3.142 && lo <= 0 && hi >= 0,
         "invalid authored joint range");
    r.slots[n] = slot;
    r.joints.push_back({n, par, node, slot, pos, unit(axis), lo, hi});
    bones.push_back({end, group, width * s});
    V local = par < 0 ? pos : pos - r.joints.at(par).bind;
    a.scene.nodes.push_back(
        {n, par < 0 ? -1 : int(r.joints[par].node), translation(local), {}});
    Transform t;
    t.translation = local;
    a.rest_trs.push_back(t);
    skin.joints.push_back(node);
    skin.inverse_bind.push_back(translation(pos * (-1.)));
  };
  V pelvis = center(c, "torso.pelvis"), waist = center(c, "torso.waist"),
    chest = center(c, "torso.chest"), collar = center(c, "torso.neck_collar"),
    head = center(c, "head.neck_seam"), crown = lm(c, "head.crown");
  add("pelvis", "", pelvis, waist, 0, .09, {1, 0, 0}, -.9, .9);
  add("spine", "pelvis", waist, chest, 0, .09, {1, 0, 0}, -.7, .7);
  add("chest", "spine", chest, collar, 0, .10, {1, 0, 0}, -.65, .65);
  add("neck", "chest", collar, head, 0, .045, {1, 0, 0}, -.50, .50);
  add("head", "neck", head, crown, 0, .06, {0, 1, 0}, -1.2, 1.2);
  for (int side : {1, -1}) {
    std::string z = side == 1 ? "left" : "right", q = "." + z;
    V sh = center(c, "shoulder" + q), el = center(c, "elbow" + q),
      wr = center(c, "wrist" + q), kn = center(c, "hand" + q + ".knuckles");
    V hp = center(c, "hip" + q), ke = center(c, "knee" + q),
      an = center(c, "ankle" + q), toe = center(c, "foot" + q + ".toe_base"),
      tip = lm(c, "foot" + q + ".big_toe_tip");
    int arm = side * 1, leg = side * 2, digit = side * 3;
    add("clavicle" + q, "chest", collar * .65 + sh * .35, sh, arm, .060,
        {0, 0, double(side)}, -.32, .32);
    add("shoulder" + q, "clavicle" + q, sh, el, arm, .055, {0, 0, double(side)},
        -.7, 2.35);
    V elbow_axis = unit(cross(wr - el, {0, 0, 1}));
    add("elbow" + q, "shoulder" + q, el, wr, arm, .040, elbow_axis, 0, 2.40);
    add("wrist" + q, "elbow" + q, wr, kn, arm, .029, elbow_axis, -.95, .95);
    V distal = unit(kn - wr),
      radial = unit(center(c, "finger" + q + ".index.base") -
                    center(c, "finger" + q + ".pinky.base"));
    V palmar = unit(cross(distal, radial)) * double(side);
    for (const std::string f : {"thumb", "index", "middle", "ring", "pinky"}) {
      std::string d = "finger" + q + "." + f;
      V base = center(c, d + ".base"), mid = center(c, d + ".mid"),
        dtip = center(c, d + ".tip");
      // Finger flexion is into the palm plane, not global back (-Z).
      // The thumb also opposes toward the radial side of the palm.
      V target = palmar;
      if (f == "thumb")
        target = unit(palmar * .75 - radial * .25);
      V axis = cross(dtip - base, target);
      add(d, "wrist" + q, base, mid, digit, .012, axis, 0, 1.50);
      add(d + ".mid", d, mid, dtip, digit, .009, axis, 0, 1.65);
    }
    add("hip" + q, "pelvis", hp, ke, leg, .070, {1, 0, 0}, -1.6, .7);
    add("knee" + q, "hip" + q, ke, an, leg, .050, {1, 0, 0}, 0, 2.35);
    add("ankle" + q, "knee" + q, an, toe, leg, .035, {1, 0, 0}, -.9, .9);
    add("toes" + q, "ankle" + q, toe, tip, leg, .021, {1, 0, 0}, -.6, .65);
    auto ep = c.eye_centers[side == 1 ? 0 : 1];
    add("eye" + q, "head", ep, ep + V{0, 0, c.eye_radius}, 9, .01, {1, 0, 0},
        -.30, .30);
  }
  for (auto &[n, _] : opt.placement)
    need(r.slots.contains(n), "unknown placement joint");
  for (auto &[n, _] : opt.limits_rad)
    need(r.slots.contains(n), "unknown limit joint");
  for (auto &j : r.joints)
    j.mirror = r.slots.at(mirror(j.name));
  // Child displacement follows edited pivot positions. Segment end follows the
  // matching child's authored joint when a segment originally met that pivot.
  for (std::size_t i = 0; i < bones.size(); ++i)
    for (auto &j : r.joints)
      if (j.parent == int(i) && opt.placement.contains(j.name)) {
        if (j.name.starts_with("elbow.") || j.name.starts_with("wrist.") ||
            j.name.starts_with("knee.") || j.name.starts_with("ankle.") ||
            j.name.starts_with("toes.") || j.name.ends_with(".mid"))
          bones[i].end = j.bind;
      }
  SkinBinding binding{0, 0, 0, {}};
  binding.vertices.resize(c.skin.vertices.size());
  const auto nj = r.joints.size(), nv = c.skin.vertices.size();
  std::vector<double> field(nv * nj, 0);
  using R = character_anatomy::SemanticRegion;
  for (std::size_t v = 0; v < nv; ++v) {
    auto reg = c.vertex_regions[v];
    V p = c.skin.vertices[v].position;
    std::string rn(character_anatomy::region_name(reg));
    bool body = reg >= R::Neck && reg <= R::Pelvis,
         headreg = character_anatomy::is_head_region(reg);
    bool hand = reg >= R::HandPalmLeft && reg <= R::FingersRight;
    bool arm = (reg >= R::ArmUpperLeft && reg <= R::FingersRight) ||
               reg == R::ShoulderLeft || reg == R::ShoulderRight;
    bool leg = reg >= R::ThighLeft && reg <= R::ToesRight;
    int vs = rn.find("left") != rn.npos    ? 1
             : rn.find("right") != rn.npos ? -1
             : p.x >= 0                    ? 1
                                           : -1;
    for (std::size_t j = 0; j < nj; j++) {
      auto &b = bones[j];
      auto &a0 = r.joints[j];
      int g = std::abs(b.group);
      if (headreg) {
        if (a0.name == "head")
          field[v * nj + j] = 1;
        continue;
      }
      bool upper = reg == R::ShoulderLeft || reg == R::ShoulderRight;
      bool allowed =
          g == 0
              ? body || upper || reg == R::ArmUpperLeft ||
                    reg == R::ArmUpperRight || reg == R::ThighLeft ||
                    reg == R::ThighRight
              : (b.group == vs && ((arm && !hand) || hand ||
                                   ((reg == R::TorsoUpper) &&
                                    a0.name.starts_with("clavicle.")))) ||
                    (g == 3 && b.group == vs * 3 && hand) ||
                    (g == 2 && b.group == vs * 2 && (leg || reg == R::Pelvis));
      if (!allowed || g == 9)
        continue;
      double d = segment(p, a0.bind, b.end);
      double w = b.width;
      // Soft capsule with comparable absolute influence at the adjoining joint.
      double den = (d * d + w * w * .40);
      field[v * nj + j] = 1. / (den * den * den);
    }
    double sum = std::accumulate(field.begin() + v * nj,
                                 field.begin() + (v + 1) * nj, 0.);
    need(sum > 0, "empty semantic weight mask");
    for (std::size_t j = 0; j < nj; j++)
      field[v * nj + j] /= sum;
  }
  std::vector<std::vector<unsigned>> adj(nv);
  for (std::size_t i = 0; i < c.skin.indices.size(); i += 3)
    for (unsigned k = 0; k < 3; k++) {
      auto x = c.skin.indices.at(i + k), y = c.skin.indices.at(i + (k + 1) % 3);
      adj.at(x).push_back(y);
      adj.at(y).push_back(x);
    }
  for (auto &n : adj) {
    std::sort(n.begin(), n.end());
    n.erase(std::unique(n.begin(), n.end()), n.end());
  }
  // A nearby finger must not steal another digit's skin. The named base ring is
  // a closed topological cut; flood from the mid ring through its own
  // fingertip. Joint-based neighbours still blend across the shared palm at the
  // base.
  for (int side : {1, -1})
    for (const std::string f : {"thumb", "index", "middle", "ring", "pinky"}) {
      const std::string d =
          "finger." + std::string(side == 1 ? "left" : "right") + "." + f;
      std::vector<unsigned char> visited(nv);
      for (auto i : c.loops.at(d + ".base"))
        visited.at(i) = 1;
      std::vector<unsigned> queue;
      for (auto i : c.loops.at(d + ".mid"))
        if (!visited.at(i)) {
          visited[i] = 1;
          queue.push_back(i);
        }
      for (std::size_t i = 0; i < queue.size(); i++)
        for (auto next : adj[queue[i]])
          if (!visited[next]) {
            visited[next] = 1;
            queue.push_back(next);
          }
      need(queue.size() < nv / 5, "finger loop does not isolate a digit");
      for (auto v : queue) {
        for (std::size_t j = 0; j < nj; j++)
          if (std::abs(bones[j].group) == 3 && r.joints[j].name != d &&
              r.joints[j].name != d + ".mid")
            field[std::size_t(v) * nj + j] = 0;
        auto row = field.begin() + std::size_t(v) * nj;
        double total = std::accumulate(row, row + nj, 0.);
        need(total > 0, "empty geodesic digit weight");
        for (auto j = row; j < row + nj; j++)
          *j /= total;
      }
    }
  for (int it = 0; it < 4; it++) {
    auto dst = field;
    for (std::size_t i = 0; i < nv; i++) {
      if (adj[i].empty())
        continue;
      for (std::size_t j = 0; j < nj; j++) {
        double sum = 0;
        for (auto n : adj[i])
          sum += field[n * nj + j];
        dst[i * nj + j] = field[i * nj + j] * .55 + .45 * sum / adj[i].size();
      }
    }
    field.swap(dst);
  }
  for (std::size_t i = 0; i < nv; i++) {
    // A planted sole cannot inherit calf rotation through Euclidean proximity
    // to the heel. Anchor foot/toe plantar surfaces to their own foot segments;
    // smooth back into ordinary skinning through the anatomical instep.
    auto region = c.vertex_regions[i];
    if (region == R::FootLeft || region == R::FootRight ||
        region == R::ToesLeft || region == R::ToesRight) {
      double t =
          std::clamp((c.skin.vertices[i].position.y / s - .016) / .045, 0., 1.);
      t = t * t * (3 - 2 * t);
      for (std::size_t j = 0; j < nj; j++)
        if (!r.joints[j].name.starts_with("ankle.") &&
            !r.joints[j].name.starts_with("toes."))
          field[i * nj + j] *= t;
    }
    auto &v = binding.vertices[i];
    std::vector<unsigned> order(nj);
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + 4, order.end(),
                      [&](auto x, auto y) {
                        return field[i * nj + x] != field[i * nj + y]
                                   ? field[i * nj + x] > field[i * nj + y]
                                   : x < y;
                      });
    double sum = 0;
    for (int k = 0; k < 4; k++) {
      v.joints[k] = order[k];
      sum += (v.weights[k] = field[i * nj + order[k]]);
    }
    for (auto &w : v.weights)
      w /= sum;
  }
  a.bindings.push_back(std::move(binding));
  for (unsigned i = 1; i <= 2; i++) {
    Influence in;
    in.joints[0] = unsigned(r.slots.at(i == 1 ? "eye.left" : "eye.right"));
    in.weights[0] = 1;
    a.bindings.push_back(
        {i, i, 0,
         std::vector<Influence>(a.scene.meshes[i].vertices.size(), in)});
  }
  a.morphs.push_back({0, {}, {}});
  if (opt.facial_shapes) {
    auto h = character_anatomy::extract_head_view(c);
    auto fr = facial::make_template_rig(h);
    for (auto n : {"blink.left", "blink.right", "jaw.open", "smile"}) {
      facial::Controls fc{};
      if (std::string(n) == "blink.left")
        fc.blink_left = 1;
      else if (std::string(n) == "blink.right")
        fc.blink_right = 1;
      else if (std::string(n) == "jaw.open")
        fc.jaw_open = 1;
      else
        fc.smile = 1;
      auto e = facial::evaluate(h.skin, h.eyes, fr, fc);
      r.face_reports.emplace(n, e.diagnostics);
      auto mt = facial::export_morph(c.skin, e.skin);
      for (std::size_t v = 0; v < nv; v++)
        if (!character_anatomy::is_head_region(c.vertex_regions[v])) {
          mt.positions[v] = {};
          if (!mt.normals.empty())
            mt.normals[v] = {};
        }
      add_shape(r, n, std::move(mt));
    }
    for (int side : {1, -1}) {
      MorphTarget m;
      m.positions.resize(nv);
      V ctr = c.eye_centers[side == 1 ? 0 : 1] +
              V{0, c.eye_radius * 1.9, c.eye_radius * .85};
      for (std::size_t v = 0; v < nv; v++) {
        auto reg = c.vertex_regions[v];
        if (reg != R::BrowLeft && reg != R::BrowRight && reg != R::Forehead)
          continue;
        V d = c.skin.vertices[v].position - ctr;
        m.positions[v].y = .004 * s * std::exp(-dot(d, d) / (.00048 * s * s));
      }
      add_shape(r, side == 1 ? "brow.left" : "brow.right", std::move(m));
    }
  }
  for (auto &j : r.joints)
    if (!corrective_for(j.name).empty()) {
      MorphTarget m;
      m.positions.resize(nv);
      double width = j.name.starts_with("knee") ? .059 * s : .038 * s;
      for (std::size_t v = 0; v < nv; v++) {
        V d = c.skin.vertices[v].position - j.bind;
        double L = norm(d);
        if (L > 1e-10 && L < 2.6 * width) {
          auto dir = unit(bones[r.slots.at(j.name)].end - j.bind);
          auto radial = d - dir * dot(d, dir);
          m.positions[v] =
              radial * (.10 * std::exp(-dot(d, d) / (width * width)));
        }
      }
      add_shape(r, corrective_for(j.name), std::move(m));
    }
  a.node_morph_weights.resize(a.scene.nodes.size());
  a.node_morph_weights[0] = a.morphs[0].default_weights;
  validate_asset(a);
  return r;
}

void set_shape(const Rig &r, Pose &p, const std::string &n, double v) {
  need(std::isfinite(v) && v >= 0 && v <= 1, "shape weight outside [0,1]");
  p.morph_weights.at(r.body_node).at(r.shapes.at(n)) = v;
}
double get_fk(const Rig &r, const Pose &p, const std::string &n) {
  auto &j = r.joints.at(r.slots.at(n));
  auto q = quat_normalized(p.local.at(j.node).rotation);
  if (q.w < 0)
    q = {-q.x, -q.y, -q.z, -q.w};
  V v{q.x, q.y, q.z};
  need(norm(v - j.axis * dot(v, j.axis)) < 1e-6,
       "non-semantic rotation on authored hinge");
  return 2 * std::atan2(dot(v, j.axis), q.w);
}
void set_fk(const Rig &r, Pose &p, const std::string &n, double rad) {
  auto &j = r.joints.at(r.slots.at(n));
  need(std::isfinite(rad) && rad >= j.min_rad - 1e-10 &&
           rad <= j.max_rad + 1e-10,
       "FK violates joint limit");
  p.local.at(j.node).rotation = quat_axis_angle(j.axis, rad);
  auto correct = corrective_for(n);
  if (!correct.empty()) {
    double w = std::sin(std::min(1.57079632679, std::abs(rad)));
    set_shape(r, p, correct, w * w);
  }
}
IKResult aim(const Rig &r, Pose &p, const std::vector<std::string> &chain,
             V target, unsigned rounds, double tol) {
  need(chain.size() >= 2 && chain.size() <= 16 && rounds <= 256 && rounds > 0 &&
           finite(target) && std::isfinite(tol) && tol > 0,
       "invalid constrained IK request");
  for (std::size_t i = 1; i < chain.size(); i++)
    need(r.joints.at(r.slots.at(chain[i])).parent ==
             int(r.slots.at(chain[i - 1])),
         "IK chain must be contiguous");
  auto end = r.joints[r.slots.at(chain.back())].node;
  auto origin = [](const Mat4 &m) { return transform_point(m, {}); };
  IKResult result{};
  for (unsigned iter = 0; iter <= rounds; iter++) {
    auto world = pose_world(r.asset, p);
    result = {false, iter, norm(origin(world[end]) - target)};
    if (result.error <= tol) {
      result.reached = true;
      break;
    }
    if (iter == rounds)
      break;
    for (std::size_t k = chain.size() - 1; k-- > 0;) {
      auto &j = r.joints.at(r.slots.at(chain[k]));
      V pivot = origin(world[j.node]);
      V axis = unit(transform_vector(world[j.node], j.axis));
      V to = target - pivot, from = origin(world[end]) - pivot;
      from = from - axis * dot(from, axis);
      to = to - axis * dot(to, axis);
      if (norm(to) < 1e-10 || norm(from) < 1e-10)
        continue;
      double phi = std::atan2(dot(axis, cross(from, to)), dot(from, to)),
             angle = get_fk(r, p, chain[k]);
      set_fk(r, p, chain[k], std::clamp(angle + phi, j.min_rad, j.max_rad));
      world = pose_world(r.asset, p);
    }
  }
  return result;
}
Pose retarget(const Rig &src, const Pose &p, const Rig &dest) {
  validate_pose(src.asset, p);
  need(src.slots.size() == dest.slots.size(),
       "retarget requires same semantic skeleton");
  auto out = rest_pose(dest.asset);
  for (auto &j : src.joints) {
    auto n = dest.slots.at(j.name);
    auto &d = dest.joints[n];
    need((j.parent < 0) == (d.parent < 0) &&
             (j.parent < 0 ||
              src.joints[j.parent].name == dest.joints[d.parent].name),
         "retarget hierarchy mismatch");
    auto &t = p.local[j.node];
    need(norm(t.scale - V{1, 1, 1}) < 1e-8,
         "scaled joint retarget unsupported");
    V delta = t.translation - src.asset.rest_trs[j.node].translation;
    if (j.parent < 0)
      out.local[d.node].translation = out.local[d.node].translation +
                                      delta * (dest.stature_m / src.stature_m);
    else
      need(norm(delta) < 1e-8, "non-root translation retarget unsupported");
    set_fk(dest, out, j.name, get_fk(src, p, j.name));
  }
  for (auto &[name, k] : src.shapes)
    if (!name.starts_with("corrective.")) {
      const double weight = p.morph_weights.at(src.body_node).at(k);
      if (dest.shapes.contains(name))
        set_shape(dest, out, name, weight);
      else
        need(weight == 0.0, "target is missing an active expression shape");
    }
  for (std::size_t n = 0; n < src.asset.scene.nodes.size(); ++n)
    if (!src.asset.scene.nodes[n].meshes.empty()) {
      auto actual = trs_matrix(p.local[n]),
           expected = trs_matrix(src.asset.rest_trs[n]);
      for (unsigned k = 0; k < 16; k++)
        need(std::abs(actual.m[k] - expected.m[k]) < 1e-8,
             "mesh-node transform cannot be silently retargeted");
    }
  return out;
}
Clip record_clip(const Rig &r, const std::vector<Frame> &f, std::string n) {
  need(!n.empty() && f.size() >= 2 && f.size() <= 2000 &&
           f.front().seconds == 0,
       "invalid motion samples");
  Clip out;
  out.name = std::move(n);
  out.duration = f.back().seconds;
  for (std::size_t i = 0; i < f.size(); i++) {
    need(std::isfinite(f[i].seconds) &&
             (i == 0 || f[i].seconds > f[i - 1].seconds),
         "non-increasing motion time");
    validate_pose(r.asset, f[i].pose);
  }
  for (std::size_t j = 0; j < r.asset.rest_trs.size(); j++)
    for (auto path : {ChannelPath::Translation, ChannelPath::Rotation,
                      ChannelPath::Scale, ChannelPath::Weights}) {
      auto count = path == ChannelPath::Weights
                       ? r.asset.node_morph_weights[j].size()
                   : path == ChannelPath::Rotation ? 4
                                                   : 3;
      if (!count)
        continue;
      AnimChannel c;
      c.node = j;
      c.path = path;
      c.components = count;
      bool used = false;
      auto vals = [&](const Transform &t, const std::vector<double> &w) {
        if (path == ChannelPath::Weights)
          return w;
        if (path == ChannelPath::Rotation)
          return std::vector<double>{t.rotation.x, t.rotation.y, t.rotation.z,
                                     t.rotation.w};
        auto v = path == ChannelPath::Scale ? t.scale : t.translation;
        return std::vector<double>{v.x, v.y, v.z};
      };
      auto rest = vals(r.asset.rest_trs[j], r.asset.node_morph_weights[j]);
      for (auto &frame : f) {
        auto v = vals(frame.pose.local[j], frame.pose.morph_weights[j]);
        for (std::size_t k = 0; k < count; k++)
          if (std::abs(v[k] - rest[k]) > 1e-12)
            used = true;
        c.values.insert(c.values.end(), v.begin(), v.end());
        c.times.push_back(frame.seconds);
      }
      if (used)
        out.channels.push_back(std::move(c));
    }
  need(!out.channels.empty(), "cannot record an empty motion");
  return out;
}
Probe inspect_deformation(const Mesh &a, const Mesh &b) {
  need(a.vertices.size() == b.vertices.size() && a.indices == b.indices &&
           !a.indices.empty() && a.indices.size() % 3 == 0,
       "mesh correspondence required");
  Probe o;
  std::vector<double> edges;
  for (std::size_t i = 0; i < a.indices.size(); i += 3) {
    V x[3], y[3], vn0{}, vn1{};
    for (int k = 0; k < 3; k++) {
      auto ix = a.indices[i + k];
      auto &v = a.vertices.at(ix);
      auto &w = b.vertices.at(ix);
      x[k] = v.position;
      y[k] = w.position;
      vn0 = vn0 + v.normal;
      vn1 = vn1 + w.normal;
      need(finite(x[k]) && finite(y[k]) && finite(v.normal) && finite(w.normal),
           "nonfinite deformation");
    }
    auto n0 = cross(x[1] - x[0], x[2] - x[0]),
         n1 = cross(y[1] - y[0], y[2] - y[0]);
    double area0 = norm(n0), area1 = norm(n1);
    need(area0 > 0, "degenerate source mesh");
    o.triangles++;
    if (area1 <= area0 * 1e-7)
      o.degenerate++;
    if (dot(n0, vn0) * dot(n1, vn1) < 0)
      ++o.different_orientation;
    o.min_area_ratio = std::min(o.min_area_ratio, area1 / area0);
    for (int k = 0; k < 3; k++) {
      double v = norm(y[(k + 1) % 3] - y[k]) / norm(x[(k + 1) % 3] - x[k]);
      edges.push_back(v);
      o.max_stretch = std::max(o.max_stretch, v);
    }
  }
  auto k = (edges.size() - 1) * 95 / 100;
  std::nth_element(edges.begin(), edges.begin() + k, edges.end());
  o.p95_stretch = edges[k];
  return o;
}
physics::cloth::ClothDiagnostics
step_garment(physics::cloth::ClothState &c, const Mesh &body,
             std::span<const Pin> pins,
             const physics::cloth::SolverConfig &cfg) {
  physics::cloth::CollisionWorld world;
  world.add_mesh(body);
  std::set<std::size_t> seen;
  std::vector<V> positions;
  for (auto &p : pins) {
    need(seen.insert(p.particle).second && p.particle < c.positions.size() &&
             p.triangle < body.indices.size() / 3 &&
             std::isfinite(p.offset_m) && std::abs(p.offset_m) <= .1,
         "invalid cloth pin");
    V pos{}, n{};
    double sum = 0;
    for (int k = 0; k < 3; k++) {
      auto w = p.bary[k];
      need(std::isfinite(w) && w >= 0 && w <= 1, "invalid pin barycentric");
      auto &v =
          body.vertices.at(body.indices.at(std::size_t(p.triangle) * 3 + k));
      pos = pos + v.position * w;
      n = n + v.normal * w;
      sum += w;
    }
    need(std::abs(sum - 1) < 1e-6, "non-unit pin barycentric");
    positions.push_back(pos + unit(n) * p.offset_m);
  }
  for (std::size_t i = 0; i < pins.size(); i++)
    c.pin_vertex(pins[i].particle, positions[i]);
  return physics::cloth::step(c, world, cfg);
}
} // namespace meshyni::character_rig
