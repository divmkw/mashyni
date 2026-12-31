#include "meshyni/face_fit.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

namespace meshyni::facefit {
namespace {
using V = std::vector<double>;
using M = std::vector<V>;
constexpr double inf = std::numeric_limits<double>::infinity();
void req(bool ok, const char *m) {
  if (!ok)
    throw std::invalid_argument(m);
}
bool valid(double x) { return std::isfinite(x) && std::abs(x) <= 1.e9; }
bool valid(Vec2 p) { return valid(p.x) && valid(p.y); }
bool valid(Vec3 p) { return valid(p.x) && valid(p.y) && valid(p.z); }
Vec3 unit(Vec3 x) {
  double n = std::sqrt(dot(x, x));
  req(n > 1.e-10, "invalid camera orientation");
  return x * (1 / n);
}
double quant(V xs, double q) {
  std::sort(xs.begin(), xs.end());
  double t = (xs.size() - 1) * q;
  auto i = std::size_t(t);
  return xs[i] + (xs[std::min(i + 1, xs.size() - 1)] - xs[i]) * (t - i);
}
struct System {
  M h;
  V g;
  double obj{};
  explicit System(std::size_t k) : h(k, V(k)), g(k) {}
  void row(const V &j, double residual, double w) {
    for (std::size_t a = 0; a < j.size(); ++a) {
      g[a] += w * j[a] * residual;
      for (std::size_t b = 0; b <= a; ++b)
        h[a][b] += w * j[a] * j[b];
    }
  }
  void mirror() {
    for (std::size_t i = 0; i < h.size(); ++i)
      for (std::size_t j = 0; j < i; ++j)
        h[j][i] = h[i][j];
  }
};
// Complete diagonal pivoting of a column-normalized Gram matrix. Ratios are
// pivots, not a condition number or a standard uncertainty. Measured before
// fitting priors.
std::pair<unsigned, double> rank(M a) {
  const auto n = a.size();
  V d(n);
  unsigned r = 0;
  double last = 0;
  for (std::size_t i = 0; i < n; ++i)
    d[i] = a[i][i] > 1e-24 ? std::sqrt(a[i][i]) : 1.;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      a[i][j] /= d[i] * d[j];
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (a[i][i] > a[p][p])
        p = i;
    if (a[p][p] < 1.e-9)
      break;
    std::swap(a[k], a[p]);
    for (auto &row : a)
      std::swap(row[k], row[p]);
    last = a[k][k];
    ++r;
    for (std::size_t i = k + 1; i < n; ++i)
      for (std::size_t j = k + 1; j < n; ++j)
        a[i][j] -= a[i][k] * a[k][j] / last;
  }
  return {r, last};
}
V solve(M a, V b) {
  const auto n = a.size();
  V d(n), x(n);
  for (std::size_t i = 0; i < n; ++i) {
    req(a[i][i] > 0, "zero diagonal in solve");
    d[i] = std::sqrt(a[i][i]);
  }
  for (std::size_t i = 0; i < n; ++i) {
    b[i] /= d[i];
    for (std::size_t j = 0; j < n; ++j)
      a[i][j] /= d[i] * d[j];
  }
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::abs(a[i][k]) > std::abs(a[p][k]))
        p = i;
    req(std::abs(a[p][k]) > 1e-15, "unstable solve");
    std::swap(a[k], a[p]);
    std::swap(b[k], b[p]);
    for (std::size_t i = k + 1; i < n; ++i) {
      double t = a[i][k] / a[k][k];
      b[i] -= t * b[k];
      for (std::size_t j = k; j < n; ++j)
        a[i][j] -= t * a[k][j];
    }
  }
  for (std::size_t i = n; i-- > 0;) {
    double s = b[i];
    for (std::size_t j = i + 1; j < n; ++j)
      s -= a[i][j] * x[j];
    x[i] = s / a[i][i];
  }
  for (std::size_t i = 0; i < n; ++i)
    x[i] /= d[i];
  return x;
}
double huber(double e, double delta) {
  return e <= delta ? 0.5 * e * e : delta * (e - .5 * delta);
}
void check_options(const Options &o) {
  req(o.huber_px > 0 && valid(o.huber_px) && o.max_iterations > 0 &&
          o.max_iterations <= 128,
      "invalid optimizer settings");
}
struct Iteration {
  unsigned count{}, r{};
  double pivot{}, obj{};
  bool converged{};
};
template <class F>
Iteration optimize(V &x, const V &lo, const V &hi, const V &prior,
                   const V &lambda, const Options &o, F eval) {
  auto objective = [&](const V &a, System *s) {
    double cost = eval(a, s);
    for (std::size_t i = 0; i < a.size(); ++i) {
      double z = a[i] - prior[i];
      cost += .5 * lambda[i] * z * z;
    }
    return cost;
  };
  double damp = 1.e-5;
  Iteration it;
  for (unsigned step = 0; step < o.max_iterations; ++step) {
    System s(x.size());
    it.obj = objective(x, &s);
    req(std::isfinite(it.obj), "training data clipped or invalid");
    s.mirror();
    auto [r, p] = rank(s.h);
    it.r = r;
    it.pivot = p;
    req(r == x.size(), "rank-deficient training data (before priors); fix "
                       "views, anchors or duplicate channels");
    double project_grad = 0;
    std::vector<bool> inactive(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      s.h[i][i] += lambda[i];
      s.g[i] += lambda[i] * (x[i] - prior[i]);
      inactive[i] =
          (x[i] <= lo[i] && s.g[i] > 0) || (x[i] >= hi[i] && s.g[i] < 0);
      if (!inactive[i])
        project_grad =
            std::max(project_grad, std::abs(s.g[i]) / std::sqrt(s.h[i][i]));
    }
    if (project_grad < 2.e-7) {
      it.converged = true;
      break;
    }
    for (std::size_t i = 0; i < x.size(); ++i)
      if (inactive[i]) {
        for (std::size_t j = 0; j < x.size(); ++j)
          s.h[i][j] = s.h[j][i] = 0;
        s.h[i][i] = 1;
        s.g[i] = 0;
      }
    bool moved = false;
    for (int trial = 0; trial < 14; ++trial) {
      auto h = s.h;
      for (std::size_t i = 0; i < x.size(); ++i)
        h[i][i] *= (1 + damp);
      auto dx = solve(h, s.g);
      V next = x;
      for (std::size_t i = 0; i < x.size(); ++i)
        next[i] = std::clamp(x[i] - dx[i], lo[i], hi[i]);
      double cost = objective(next, nullptr);
      if (cost < it.obj) {
        double diff = it.obj - cost;
        x.swap(next);
        it.obj = cost;
        ++it.count;
        moved = true;
        if (diff <= 1.e-12 * (1 + cost))
          it.converged = true;
        damp = std::max(damp * .3, 1e-10);
        break;
      }
      damp = std::min(1e8, damp * 10);
    }
    if (!moved || it.converged)
      break;
  }
  // Rank and objective at the returned point, including when iteration budget
  // was reached.
  System f(x.size());
  it.obj = objective(x, &f);
  f.mirror();
  auto [r, p] = rank(f.h);
  it.r = r;
  it.pivot = p;
  req(r == x.size(), "final shape fit lost rank");
  return it;
}
struct Axes {
  Vec3 r, u, b;
};
Axes rot(const V &p) {
  double a = std::cos(p[0]), b = std::sin(p[0]), c = std::cos(p[1]),
         d = std::sin(p[1]), e = std::cos(p[2]), f = std::sin(p[2]);
  return {{e * c, e * d * b - f * a, e * d * a + f * b},
          {f * c, f * d * b + e * a, f * d * a - e * b},
          {-d, c * b, c * a}};
}
Vec2 wproj(const Axes &a, const V &p, Vec3 v) {
  double k = std::exp(p[3]);
  return {p[4] + k * dot(a.r, v), p[5] - k * dot(a.u, v)};
}
struct Frame {
  ref::CalibratedCamera c;
  Vec3 r, u, f;
};
Frame frame(const ref::CalibratedCamera &c) {
  (void)ref::project(c, c.pose.target);
  auto f = unit(c.pose.target - c.pose.position), r = unit(cross(f, c.pose.up));
  return {c, r, unit(cross(r, f)), f};
}
bool jac(const Frame &f, Vec3 p, Vec2 &xy, Vec3 &jx, Vec3 &jy) {
  auto v = p - f.c.pose.position;
  double z = dot(v, f.f);
  if (z < f.c.near_m || z > f.c.far_m)
    return false;
  double a = dot(v, f.r), b = dot(v, f.u);
  if (f.c.projection == ref::Projection::perspective) {
    a /= z;
    b /= z;
    jx = (f.r - f.f * a) * (f.c.fx / z);
    jy = (f.u - f.f * b) * (-f.c.fy / z);
  } else {
    jx = f.r * f.c.fx;
    jy = f.u * (-f.c.fy);
  }
  xy = {f.c.cx + a * f.c.fx, f.c.cy - b * f.c.fy};
  return valid(xy);
}
// Exact squared Euclidean distance transform of a sampled binary set: lower
// envelope of parabolas.
void edt_1d(const std::vector<double> &f, std::vector<double> &d,
            std::vector<int> &v, V &z, int n) {
  int k = -1;
  for (int q = 0; q < n; ++q) {
    if (!std::isfinite(f[q]))
      continue;
    double s = 0;
    while (k >= 0) {
      int p = v[k];
      s = ((f[q] + double(q) * q) - (f[p] + double(p) * p)) / (2. * (q - p));
      if (s > z[k])
        break;
      --k;
    }
    ++k;
    v[k] = q;
    z[k] = k ? s : -inf;
    z[k + 1] = inf;
  }
  if (k < 0) {
    std::fill_n(d.begin(), n, inf);
    return;
  }
  int h = 0;
  for (int q = 0; q < n; ++q) {
    while (z[h + 1] < q)
      ++h;
    double dx = q - v[h];
    d[q] = dx * dx + f[v[h]];
  }
}
V edt(const ref::Mask &m, bool foreground) {
  int n = std::max(m.width, m.height);
  V t(m.pixels.size()), line(n), dist(n), z(n + 1);
  std::vector<int> sites(n);
  for (int y = 0; y < m.height; ++y) {
    for (int x = 0; x < m.width; ++x)
      line[x] = ((m.pixels[y * m.width + x] != 0) == foreground) ? 0 : inf;
    edt_1d(line, dist, sites, z, m.width);
    for (int x = 0; x < m.width; ++x)
      t[y * m.width + x] = dist[x];
  }
  for (int x = 0; x < m.width; ++x) {
    for (int y = 0; y < m.height; ++y)
      line[y] = t[y * m.width + x];
    edt_1d(line, dist, sites, z, m.height);
    for (int y = 0; y < m.height; ++y)
      t[y * m.width + x] = dist[y];
  }
  return t;
}
struct Sdf {
  int w, h;
  std::vector<float> d;
};
Sdf make_sdf(const ref::Mask &m) {
  req(m.width >= 3 && m.height >= 3 &&
          m.pixels.size() == std::size_t(m.width) * m.height,
      "invalid face mask");
  std::size_t fg = 0;
  for (int y = 0; y < m.height; ++y)
    for (int x = 0; x < m.width; ++x)
      if (m.pixels[y * m.width + x]) {
        req(x > 0 && y > 0 && x < m.width - 1 && y < m.height - 1,
            "silhouette constraint needs a background margin");
        ++fg;
      }
  req(fg > 0, "cannot fit empty silhouette");
  auto a = edt(m, true), b = edt(m, false);
  Sdf f{m.width, m.height, std::vector<float>(m.pixels.size())};
  for (std::size_t i = 0; i < a.size(); ++i)
    f.d[i] =
        m.pixels[i] ? float(.5 - std::sqrt(b[i])) : float(std::sqrt(a[i]) - .5);
  return f;
}
// Values centred at i+0.5,j+0.5. A foreground/background transition has zero
// at the cell edge; off-image points see distance extended outward at the
// border.
double sample_sdf(const Sdf &s, Vec2 p, Vec2 &g) {
  double u = p.x - .5, v = p.y - .5, x = std::clamp(u, 0., double(s.w - 1)),
         y = std::clamp(v, 0., double(s.h - 1));
  int i = std::min(int(x), s.w - 2), j = std::min(int(y), s.h - 2);
  double a = x - i, b = y - j;
  auto f = [&](int xx, int yy) { return s.d[yy * s.w + xx]; };
  double f00 = f(i, j), f10 = f(i + 1, j), f01 = f(i, j + 1),
         f11 = f(i + 1, j + 1);
  double val = (1 - a) * (1 - b) * f00 + a * (1 - b) * f10 + (1 - a) * b * f01 +
               a * b * f11;
  g = {(u == x) ? (1 - b) * (f10 - f00) + b * (f11 - f01) : 0,
       (v == y) ? (1 - a) * (f01 - f00) + a * (f11 - f10) : 0};
  double ext = std::hypot(u - x, v - y);
  if (ext > 0) {
    g.x += (u - x) / ext;
    g.y += (v - y) / ext;
  }
  return val + ext;
}

double normal_len(Vec2 n) { return std::hypot(n.x, n.y); }
} // namespace
CameraEstimate estimate_weak_camera(int w, int h,
                                    const std::vector<PoseAnchor> &anchors,
                                    const PoseSeed &s, const Options &o) {
  check_options(o);
  req(w > 0 && h > 0 && w <= 8192 && h <= 8192 && anchors.size() >= 4 &&
          anchors.size() <= 4096,
      "invalid weak-camera sizes");
  req(valid(s.rot_x) && valid(s.rot_y) && valid(s.rot_z) && valid(s.tx_px) &&
          valid(s.ty_px) && s.pixels_per_m >= .001 && s.pixels_per_m <= 1.e8,
      "invalid weak-camera seed");
  for (auto &a : anchors)
    req(valid(a.point_m) && valid(a.pixel) && valid(a.weight) && a.weight >= 0,
        "invalid camera anchor");
  V x{s.rot_x, s.rot_y, s.rot_z, std::log(s.pixels_per_m), s.tx_px, s.ty_px};
  V lo{-20, -20, -20, std::log(.001), -1e7, -1e7},
      hi{20, 20, 20, std::log(1e8), 1e7, 1e7};
  for (std::size_t i = 0; i < x.size(); ++i)
    req(x[i] >= lo[i] && x[i] <= hi[i], "camera seed outside search range");
  auto eval = [&](const V &p, System *sys) {
    auto a = rot(p);
    std::array<Axes, 3> pos{}, neg{};
    constexpr double eps = 1.e-6;
    if (sys)
      for (int i = 0; i < 3; ++i) {
        auto q = p;
        q[i] += eps;
        pos[i] = rot(q);
        q[i] -= 2 * eps;
        neg[i] = rot(q);
      }
    V jx(6), jy(6);
    double obj = 0, scl = std::exp(p[3]);
    for (const auto &t : anchors)
      if (t.weight > 0) {
        auto q = wproj(a, p, t.point_m);
        Vec2 e{q.x - t.pixel.x, q.y - t.pixel.y};
        double n = normal_len(e);
        obj += t.weight * huber(n, o.huber_px);
        if (sys) {
          for (int i = 0; i < 3; ++i) {
            jx[i] = scl * dot(pos[i].r - neg[i].r, t.point_m) / (2 * eps);
            jy[i] = -scl * dot(pos[i].u - neg[i].u, t.point_m) / (2 * eps);
          }
          jx[3] = q.x - p[4];
          jy[3] = q.y - p[5];
          jx[4] = jy[5] = 1;
          jx[5] = jy[4] = 0;
          double wt = t.weight * (n > o.huber_px ? o.huber_px / n : 1.);
          sys->row(jx, e.x, wt);
          sys->row(jy, e.y, wt);
        }
      }
    return obj;
  };
  auto it = optimize(x, lo, hi, V(6), V(6), o, eval);
  auto a = rot(x);
  CameraEstimate ret;
  ret.pose = {x[0], x[1], x[2], std::exp(x[3]), x[4], x[5]};
  auto &c = ret.camera;
  c.width = w;
  c.height = h;
  c.projection = ref::Projection::orthographic;
  c.fx = c.fy = ret.pose.pixels_per_m;
  c.cx = x[4];
  c.cy = x[5];
  double z = 1;
  for (auto &t : anchors)
    z = std::max(z, std::abs(dot(a.b, t.point_m)) + 1);
  c.pose.position = a.b * z;
  c.pose.target = {};
  c.pose.up = a.u;
  c.near_m = 1e-6;
  c.far_m = z * 2 + 1;
  V es;
  double sq = 0;
  for (auto &t : anchors)
    if (t.weight > 0) {
      auto q = wproj(a, x, t.point_m);
      double n = std::hypot(q.x - t.pixel.x, q.y - t.pixel.y);
      es.push_back(n);
      sq += n * n;
    }
  ret.median_px = quant(es, .5);
  ret.rms_px = std::sqrt(sq / es.size());
  ret.iterations = it.count;
  ret.rank = it.r;
  ret.converged = it.converged;
  ret.objective = it.obj;
  return ret;
}
Fit reconstruct(const std::vector<Vec3> &base, const std::vector<Channel> &ch,
                const std::vector<View> &views,
                const std::vector<Annotation> &obs, const Options &o,
                const std::vector<SilhouetteTerm> &masks) {
  check_options(o);
  std::size_t k = ch.size();
  req(!base.empty() && base.size() <= 100000 && k && k <= 40 &&
          k * base.size() <= 2000000 && views.size() >= 2 &&
          views.size() <= 64 && (!obs.empty() || !masks.empty()) &&
          obs.size() <= 100000 && obs.size() * k * k <= 16000000,
      "invalid or excessive face-fit size");
  for (auto p : base)
    req(valid(p), "invalid base vertex");
  V x, lo, hi, pr, l;
  std::set<std::string> names;
  for (auto &c : ch) {
    req(!c.name.empty() && names.insert(c.name).second &&
            c.delta_m.size() == base.size(),
        "invalid/duplicate semantic channel");
    req(valid(c.initial) && valid(c.minimum) && valid(c.maximum) &&
            valid(c.prior) && valid(c.prior_strength) &&
            c.prior_strength >= 0 && c.minimum < c.maximum &&
            c.initial >= c.minimum && c.initial <= c.maximum &&
            c.prior >= c.minimum && c.prior <= c.maximum,
        "invalid channel bounds/prior");
    x.push_back(c.initial);
    lo.push_back(c.minimum);
    hi.push_back(c.maximum);
    pr.push_back(c.prior);
    l.push_back(c.prior_strength);
    for (auto p : c.delta_m)
      req(valid(p), "invalid channel displacement");
  }
  std::vector<Frame> fs;
  names.clear();
  for (auto &v : views) {
    req(!v.name.empty() && names.insert(v.name).second &&
            valid(v.normalization_px) && v.normalization_px >= 0,
        "invalid view name/normalization");
    fs.push_back(frame(v.camera));
  }
  std::set<std::size_t> seen;
  for (auto &a : obs) {
    req(a.vertex < base.size() && a.view < views.size() && valid(a.weight) &&
            a.weight >= 0 && a.weight <= 1.e6 && valid(a.contour_normal),
        "invalid face annotation");
    req(a.visibility == Visibility::visible ||
            a.visibility == Visibility::occluded ||
            a.visibility == Visibility::uncertain,
        "invalid visibility");
    if (a.visibility != Visibility::occluded && a.weight > 0) {
      req(valid(a.pixel), "invalid observed landmark pixel");
      if (!views[a.view].held_out)
        seen.insert(a.view);
    }
  }
  req(masks.size() <= 64, "too many silhouette terms");
  std::vector<Sdf> fields;
  std::size_t pixels = 0, supports = 0;
  std::set<std::size_t> mask_views;
  for (auto &m : masks) {
    req(m.view < views.size() && mask_views.insert(m.view).second &&
            valid(m.weight) && m.weight > 0 && m.weight <= 1.e6,
        "invalid mask view/weight");
    auto &c = views[m.view].camera;
    req(m.target.width == c.width && m.target.height == c.height &&
            !m.contour_vertices.empty(),
        "mask/camera or contour mismatch");
    pixels += std::size_t(c.width) * c.height;
    supports += m.contour_vertices.size();
    req(pixels <= 4194304 && (supports + obs.size()) * k * k <= 16000000,
        "mask-fit budget exceeded");
    std::set<std::size_t> unique;
    for (auto id : m.contour_vertices)
      req(id < base.size() && unique.insert(id).second,
          "invalid/duplicate mask-contour vertex");
    if (!views[m.view].held_out)
      seen.insert(m.view);
    fields.push_back(make_sdf(m.target));
  }
  bool baseline = false;
  for (auto i : seen)
    for (auto j : seen)
      if (i < j) {
        if (std::abs(dot(fs[i].f, fs[j].f)) < .99999)
          baseline = true;
        else if (fs[i].c.projection == ref::Projection::perspective &&
                 fs[j].c.projection == ref::Projection::perspective) {
          Vec3 d = fs[i].c.pose.position - fs[j].c.pose.position;
          if (dot(d, d) > 1e-12)
            baseline = true;
        }
      }
  req(baseline, "multiple training views with distinct viewing directions or "
                "perspective centres required");
  auto deform = [&](std::size_t id, const V &p) {
    auto v = base[id];
    for (std::size_t i = 0; i < k; ++i)
      v = v + ch[i].delta_m[id] * p[i];
    return v;
  };
  auto eval = [&](const V &p, System *s) {
    double obj = 0;
    V jx(k), jy(k);
    for (auto &a : obs) {
      if (views[a.view].held_out || a.visibility == Visibility::occluded ||
          a.weight == 0)
        continue;
      Vec2 uv;
      Vec3 u, v;
      if (!jac(fs[a.view], deform(a.vertex, p), uv, u, v))
        return inf;
      double ex = uv.x - a.pixel.x, ey = uv.y - a.pixel.y,
             nn = normal_len(a.contour_normal), n = std::hypot(ex, ey);
      if (nn > 0) {
        ex = (ex * a.contour_normal.x + ey * a.contour_normal.y) / nn;
        n = std::abs(ex);
        u = (u * a.contour_normal.x + v * a.contour_normal.y) * (1 / nn);
      }
      obj += a.weight * huber(n, o.huber_px);
      if (s) {
        for (std::size_t i = 0; i < k; ++i) {
          auto d = ch[i].delta_m[a.vertex];
          jx[i] = dot(d, u);
          if (!nn)
            jy[i] = dot(d, v);
        }
        double w = a.weight * (n > o.huber_px ? o.huber_px / n : 1.);
        s->row(jx, ex, w);
        if (!nn)
          s->row(jy, ey, w);
      }
    }
    for (std::size_t mi = 0; mi < masks.size(); ++mi) {
      const auto &m = masks[mi];
      if (views[m.view].held_out)
        continue;
      for (auto id : m.contour_vertices) {
        Vec2 uv, grad;
        Vec3 u, v;
        if (!jac(fs[m.view], deform(id, p), uv, u, v))
          return inf;
        double d = sample_sdf(fields[mi], uv, grad), e = std::abs(d);
        obj += m.weight * huber(e, o.huber_px);
        if (s) {
          auto world_gradient = u * grad.x + v * grad.y;
          for (std::size_t i = 0; i < k; ++i)
            jx[i] = dot(world_gradient, ch[i].delta_m[id]);
          s->row(jx, d, m.weight * (e > o.huber_px ? o.huber_px / e : 1.));
        }
      }
    }
    return obj;
  };
  auto it = optimize(x, lo, hi, pr, l, o, eval);
  Fit f;
  f.coefficients = x;
  f.iterations = it.count;
  f.data_rank = it.r;
  f.data_pivot_ratio = it.pivot;
  f.converged = it.converged;
  f.objective = it.obj;
  for (std::size_t i = 0; i < base.size(); ++i)
    f.positions.push_back(deform(i, x));
  f.per_view.resize(views.size());
  std::vector<V> errs(views.size()), cont(views.size()), land(views.size());
  for (auto &a : obs) {
    auto &s = f.per_view[a.view];
    Vec2 uv;
    Vec3 u, v;
    if (a.visibility == Visibility::occluded)
      ++s.occluded;
    else if (a.visibility == Visibility::uncertain)
      ++s.uncertain;
    else
      ++s.visible;
    std::optional<double> e;
    if (a.visibility == Visibility::occluded || a.weight == 0)
      ++s.excluded;
    else if (!jac(fs[a.view], f.positions[a.vertex], uv, u, v))
      ++s.clipped;
    else {
      double ex = uv.x - a.pixel.x, ey = uv.y - a.pixel.y,
             n = normal_len(a.contour_normal);
      e = n > 0 ? std::abs((ex * a.contour_normal.x + ey * a.contour_normal.y) /
                           n)
                : std::hypot(ex, ey);
      errs[a.view].push_back(*e);
      if (n > 0)
        cont[a.view].push_back(*e);
      else
        land[a.view].push_back(*e);
      ++s.scored;
      if (*e > o.huber_px)
        ++s.outliers;
    }
    f.absolute_errors_px.push_back(e);
  }
  for (std::size_t mi = 0; mi < masks.size(); ++mi) {
    auto &m = masks[mi];
    auto &s = f.per_view[m.view];
    double sum = 0;
    for (auto id : m.contour_vertices) {
      Vec2 uv, g;
      Vec3 u, v;
      if (jac(fs[m.view], f.positions[id], uv, u, v)) {
        sum += std::abs(sample_sdf(fields[mi], uv, g));
        ++s.mask_contour_scored;
      } else
        ++s.mask_contour_clipped;
    }
    if (s.mask_contour_scored)
      s.mask_contour_mean_px = sum / s.mask_contour_scored;
  }
  for (std::size_t i = 0; i < views.size(); ++i) {
    auto &s = f.per_view[i];
    auto &z = errs[i];
    if (z.empty())
      continue;
    double sq = 0;
    for (double e : z)
      sq += e * e;
    s.rms_px = std::sqrt(sq / z.size());
    s.median_px = quant(z, .5);
    s.p90_px = quant(z, .9);
    if (views[i].normalization_px > 0 && !land[i].empty())
      s.median_ipd_fraction = quant(land[i], .5) / views[i].normalization_px;
    if (!cont[i].empty()) {
      double sum = 0;
      for (double e : cont[i])
        sum += e;
      s.contour_mean_px = sum / cont[i].size();
    }
  }
  return f;
}
namespace {
using J = nlohmann::json;
void arr(const J &j, std::size_t min, std::size_t max) {
  req(j.is_array() && j.size() >= min && j.size() <= max,
      "JSON array missing or outside size limits");
}
Vec2 vec2(const J &j) {
  arr(j, 2, 2);
  return {j.at(0), j.at(1)};
}
Vec3 vec3(const J &j) {
  arr(j, 3, 3);
  return {j.at(0), j.at(1), j.at(2)};
}
J jvec(Vec3 v) { return {v.x, v.y, v.z}; }
J opt(std::optional<double> v) { return v ? J(*v) : J(nullptr); }
} // namespace
std::string fit_document(std::string_view input) {
  req(input.size() <= 32u * 1024u * 1024u, "face-fit document exceeds 32 MiB");
  auto j = J::parse(input.begin(), input.end(),
                    [](int depth, J::parse_event_t, J &) {
                      req(depth <= 36, "face-fit JSON too deeply nested");
                      return true;
                    });
  req(j.at("schema") == "meshyni.face_fit.v1", "unsupported face fit schema");
  Options o;
  const auto opts = j.value("options", J::object());
  o.huber_px = opts.value("huber_px", o.huber_px);
  o.max_iterations = opts.value("max_iterations", o.max_iterations);
  check_options(o);
  std::vector<Vec3> b;
  std::vector<Channel> ch;
  std::vector<View> views;
  std::vector<Annotation> obs;
  auto &bj = j.at("vertices_m");
  arr(bj, 1, 100000);
  for (auto &p : bj)
    b.push_back(vec3(p));
  auto &cj = j.at("channels");
  arr(cj, 1, 40);
  req(b.size() * cj.size() <= 2000000, "excessive channels * vertices");
  for (auto &t : cj) {
    Channel c;
    c.name = t.at("name");
    c.initial = t.value("initial", c.initial);
    c.minimum = t.value("minimum", c.minimum);
    c.maximum = t.value("maximum", c.maximum);
    c.prior = t.value("prior", c.prior);
    c.prior_strength = t.value("prior_strength", c.prior_strength);
    arr(t.at("delta_m"), b.size(), b.size());
    for (auto &p : t.at("delta_m"))
      c.delta_m.push_back(vec3(p));
    ch.push_back(std::move(c));
  }
  const auto &vj = j.at("views");
  arr(vj, 2, 64);
  J estimates = J::array();
  std::vector<std::set<std::size_t>> anchors_used(vj.size());
  for (auto &t : vj) {
    View v;
    v.name = t.at("name");
    v.held_out = t.value("held_out", false);
    v.normalization_px = t.value("normalization_px", 0.);
    auto &c = v.camera;
    c.width = t.at("width");
    c.height = t.at("height");
    if (t.contains("weak_seed")) {
      req(!t.contains("camera"), "ambiguous camera");
      const auto &pd = t.at("weak_seed");
      arr(pd, 6, 6);
      PoseSeed seed{pd.at(0), pd.at(1), pd.at(2), pd.at(3), pd.at(4), pd.at(5)};
      std::vector<PoseAnchor> pa;
      auto &aj = t.at("pose_anchors");
      arr(aj, 4, 4096);
      for (auto &a : aj) {
        std::size_t id = a.at("vertex");
        req(id < b.size() && anchors_used[views.size()].insert(id).second,
            "invalid/duplicate pose anchor");
        pa.push_back({b[id], vec2(a.at("pixel")), a.value("weight", 1.)});
      }
      auto r = estimate_weak_camera(c.width, c.height, pa, seed, o);
      c = r.camera;
      auto &s = r.pose;
      estimates.push_back(
          {{"method",
            "weak_orthographic_pose_on_disjoint_fixed_template_anchors"},
           {"rank", r.rank},
           {"anchor_count", pa.size()},
           {"pose", J::array({s.rot_x, s.rot_y, s.rot_z, s.pixels_per_m,
                              s.tx_px, s.ty_px})},
           {"rms_px", r.rms_px},
           {"median_px", r.median_px},
           {"converged", r.converged},
           {"iterations", r.iterations}});
    } else {
      const auto &p = t.at("camera");
      auto proj = p.at("projection").get<std::string>();
      req(proj == "perspective" || proj == "orthographic",
          "unknown camera projection");
      c.projection = proj == "perspective" ? ref::Projection::perspective
                                           : ref::Projection::orthographic;
      c.pose.position = vec3(p.at("position"));
      c.pose.target = vec3(p.at("target"));
      c.pose.up = vec3(p.at("up"));
      c.fx = p.at("fx");
      c.fy = p.at("fy");
      c.cx = p.at("cx");
      c.cy = p.at("cy");
      c.near_m = p.value("near_m", .001);
      c.far_m = p.value("far_m", 1000.);
      estimates.push_back({{"method", "supplied"}});
    }
    views.push_back(v);
  }
  auto &oj = j.at("annotations");
  arr(oj, 0, 100000);
  req(oj.size() * ch.size() * ch.size() <= 16000000,
      "annotation solve budget exceeded");
  for (auto &t : oj) {
    Annotation a;
    a.view = t.at("view");
    a.vertex = t.at("vertex");
    req(a.view < views.size() && !anchors_used[a.view].contains(a.vertex),
        "pose anchors cannot be scored again in same view");
    auto vis = t.value("visibility", std::string("visible"));
    req(vis == "visible" || vis == "uncertain" || vis == "occluded",
        "invalid visibility");
    a.visibility = vis == "occluded"
                       ? Visibility::occluded
                       : (vis == "uncertain" ? Visibility::uncertain
                                             : Visibility::visible);
    if (a.visibility != Visibility::occluded || t.contains("pixel"))
      a.pixel = vec2(t.at("pixel"));
    if (t.contains("normal"))
      a.contour_normal = vec2(t.at("normal"));
    a.weight = t.value("weight", 1.);
    a.feature = t.value("feature", std::string("unlabelled"));
    obs.push_back(a);
  }
  std::size_t mask_budget = 0;
  std::vector<std::optional<ref::Mask>> target_masks(vj.size());
  std::vector<SilhouetteTerm> mask_terms;
  for (std::size_t i = 0; i < vj.size(); ++i) {
    if (!vj[i].contains("silhouette_rows")) {
      req(!vj[i].contains("silhouette_vertices"), "missing mask pixels");
      continue;
    }
    auto &c = views[i].camera;
    req(c.width >= 1 && c.height >= 1 && c.width <= 8192 && c.height <= 8192,
        "invalid mask dimensions");
    mask_budget += std::size_t(c.width) * c.height;
    req(mask_budget <= 4194304, "cumulative silhouette budget exceeded");
    auto &rows = vj[i].at("silhouette_rows");
    arr(rows, c.height, c.height);
    ref::Mask m{c.width, c.height, {}};
    m.pixels.reserve(std::size_t(c.width) * c.height);
    for (auto &row : rows) {
      const auto &line = row.get_ref<const std::string &>();
      req(line.size() == std::size_t(c.width), "invalid silhouette row width");
      for (auto v : line) {
        req(v == '0' || v == '1', "invalid silhouette pixel");
        m.pixels.push_back(v == '1');
      }
    }
    if (vj[i].contains("silhouette_vertices")) {
      auto &vert = vj[i].at("silhouette_vertices");
      arr(vert, 1, b.size());
      mask_terms.push_back({i, m, vert.get<std::vector<std::size_t>>(),
                            vj[i].value("silhouette_weight", 1.)});
    }
    target_masks[i] = std::move(m);
  }
  auto f = reconstruct(b, ch, views, obs, o, mask_terms);
  J out = {{"schema", "meshyni.face_fit.report.v1"},
           {"data_rank", f.data_rank},
           {"scaled_gram_last_pivot", f.data_pivot_ratio},
           {"iterations", f.iterations},
           {"converged", f.converged},
           {"objective", f.objective},
           {"coefficients", J::object()},
           {"positions_m", J::array()},
           {"views", J::array()},
           {"absolute_residuals_px", J::array()}};
  for (std::size_t i = 0; i < ch.size(); ++i)
    out["coefficients"][ch[i].name] = f.coefficients[i];
  for (auto p : f.positions)
    out["positions_m"].push_back(jvec(p));
  for (auto e : f.absolute_errors_px)
    out["absolute_residuals_px"].push_back(opt(e));
  Mesh mesh;
  if (j.contains("triangles")) {
    auto &tt = j.at("triangles");
    arr(tt, 1, 250000);
    for (auto p : f.positions)
      mesh.vertices.push_back({p});
    for (auto &t : tt) {
      arr(t, 3, 3);
      for (auto &i : t) {
        req(i.is_number_unsigned() && i.get<std::size_t>() < b.size(),
            "invalid triangle index");
        mesh.indices.push_back(i.get<std::uint32_t>());
      }
    }
  }
  for (std::size_t i = 0; i < views.size(); ++i) {
    auto &s = f.per_view[i];
    J r = {{"name", views[i].name},
           {"held_out", views[i].held_out},
           {"camera", estimates[i]},
           {"visible", s.visible},
           {"uncertain", s.uncertain},
           {"occluded", s.occluded},
           {"scored", s.scored},
           {"excluded", s.excluded},
           {"clipped", s.clipped},
           {"outliers", s.outliers},
           {"median_px", opt(s.median_px)},
           {"rms_px", opt(s.rms_px)},
           {"p90_px", opt(s.p90_px)},
           {"median_landmark_ipd_fraction", opt(s.median_ipd_fraction)},
           {"mean_annotated_contour_distance_px", opt(s.contour_mean_px)},
           {"silhouette_iou", nullptr},
           {"feature_median_px", J::object()}};
    std::map<std::string, V> features;
    for (std::size_t a = 0; a < obs.size(); ++a)
      if (obs[a].view == i && f.absolute_errors_px[a])
        features[obs[a].feature].push_back(*f.absolute_errors_px[a]);
    for (auto &[name, es] : features)
      r["feature_median_px"][name] = quant(es, .5);
    r["mask_contour_mean_px"] = opt(s.mask_contour_mean_px);
    r["mask_contour_scored"] = s.mask_contour_scored;
    r["mask_contour_clipped"] = s.mask_contour_clipped;
    if (target_masks[i] && !mesh.indices.empty())
      r["silhouette_iou"] = opt(ref::silhouette_iou(
          *target_masks[i], ref::rasterize_silhouette(mesh, views[i].camera)));
    out["views"].push_back(std::move(r));
  }
  return out.dump();
}
} // namespace meshyni::facefit
