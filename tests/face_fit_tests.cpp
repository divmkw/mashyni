#include "meshyni/face_fit.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numbers>
#include <stdexcept>
#include <vector>
using namespace meshyni;
using namespace meshyni::facefit;
namespace {
void check(bool ok, const char *s) {
  if (!ok)
    throw std::runtime_error(s);
}
template <class F> void fail(F f, const char *s) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error(s);
}
struct CameraOracle {
  Vec3 right, up, back;
  double scale, dist;
  bool perspective;
  Vec2 uv(Vec3 p) const {
    double s = perspective ? scale / (dist - dot(back, p)) : scale;
    return {128 + s * dot(right, p), 128 - s * dot(up, p)};
  }
  ref::CalibratedCamera convert() const {
    ref::CalibratedCamera c;
    c.width = c.height = 256;
    c.fx = c.fy = scale;
    c.cx = c.cy = 128;
    c.pose.position = back * dist;
    c.pose.target = {};
    c.pose.up = up;
    c.projection = perspective ? ref::Projection::perspective
                               : ref::Projection::orthographic;
    return c;
  }
};
CameraOracle look(double yaw, double pitch, bool per) {
  auto a = std::cos(yaw), b = std::sin(yaw), c = std::cos(pitch),
       d = std::sin(pitch);
  return {
      {a, 0, -b}, {-b * d, c, -a * d}, {c * b, d, c * a}, per ? 520. : 880., .6,
      per};
}
ref::Mask truthmask(const std::vector<Vec3> &vs,
                    const std::vector<unsigned> &ind, const CameraOracle &cam) {
  ref::Mask m{256, 256, std::vector<std::uint8_t>(256 * 256)};
  auto edge = [](Vec2 a, Vec2 b, Vec2 p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
  };
  for (std::size_t t = 0; t < ind.size(); t += 3) {
    Vec2 a = cam.uv(vs[ind[t]]), b = cam.uv(vs[ind[t + 1]]),
         c = cam.uv(vs[ind[t + 2]]);
    if (std::abs(edge(a, b, c)) < 1.e-12)
      continue;
    int x0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x})))),
        x1 = std::min(255, int(std::ceil(std::max({a.x, b.x, c.x}))));
    int y0 = std::max(0, int(std::floor(std::min({a.y, b.y, c.y})))),
        y1 = std::min(255, int(std::ceil(std::max({a.y, b.y, c.y}))));
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x) {
        Vec2 p{x + .5, y + .5};
        auto d = edge(a, b, p), e = edge(b, c, p), f = edge(c, a, p);
        if ((d >= 0 && e >= 0 && f >= 0) || (d <= 0 && e <= 0 && f <= 0))
          m.pixels[y * 256 + x] = 1;
      }
  }
  return m;
}
using J = nlohmann::json;
struct Fixture {
  std::vector<Vec3> base, gt, ns;
  std::vector<unsigned> idx;
  std::vector<Channel> ch{{"cheek_L"}, {"chin_length"}, {"bridge_depth"}};
  std::vector<CameraOracle> cams{look(0, .01, false), look(-.67, .1, true),
                                 look(.77, .03, false), look(1.45, 0, true),
                                 look(.10, -.59, false)};
  std::vector<View> views;
  std::vector<Annotation> obs;
  double expected[3]{.71, -.58, .64};
  Fixture() {
    const int ny = 12, nx = 20;
    double pi = std::numbers::pi;
    for (int i = 0; i <= ny; ++i)
      for (int j = 0; j < nx; ++j) {
        double a = pi * (i + .04) / (ny + .08), b = 2 * pi * j / nx;
        Vec3 n{std::sin(a) * std::sin(b), std::cos(a),
               std::sin(a) * std::cos(b)};
        ns.push_back(n);
        Vec3 p{.076 * n.x, .105 * n.y, .083 * n.z};
        base.push_back(p);
        double wl = std::max(0., n.x) * std::max(0., 1 - 1.8 * std::abs(n.y));
        double chin = std::max(0., -n.y);
        double nose =
            std::max(0., n.z) *
            std::exp(-12 * n.x * n.x - 13 * (n.y - .07) * (n.y - .07));
        ch[0].delta_m.push_back({.018 * wl, 0, 0});
        ch[1].delta_m.push_back({0, -.014 * chin, 0});
        ch[2].delta_m.push_back({0, 0, .022 * nose});
        for (int h = 0; h < 3; ++h)
          p = p + ch[h].delta_m.back() * expected[h];
        gt.push_back(p);
        if (i < ny) {
          unsigned a0 = i * nx + j, b0 = i * nx + (j + 1) % nx,
                   c0 = (i + 1) * nx + j, d0 = (i + 1) * nx + (j + 1) % nx;
          idx.insert(idx.end(), {a0, b0, c0, b0, d0, c0});
        }
      }
    // Two editable synthetic pupil anchors, 64 mm apart, define the
    // *frontal-equivalent* IPD at the image's own camera scale, avoiding
    // division by a foreshortened profile.
    Vec3 eyeA{-.032, .023, .067}, eyeB{.032, .023, .067};
    for (auto eye : {eyeA, eyeB}) {
      base.push_back(eye);
      gt.push_back(eye);
      ns.push_back({0, 0, 1});
      for (auto &channel : ch)
        channel.delta_m.push_back({});
    }
    for (unsigned v = 0; v < cams.size(); ++v) {
      CameraOracle frontal = look(0, 0, cams[v].perspective);
      double ipd = std::abs(frontal.uv(eyeA).x - frontal.uv(eyeB).x);
      views.push_back(
          {"view" + std::to_string(v), cams[v].convert(), v >= 3, ipd});
      for (unsigned i = 0; i < gt.size(); i += 2) {
        auto q = cams[v].uv(gt[i]);
        Annotation a{i, v, q};
        a.feature = i % 3 == 0 ? "cheek" : "face";
        bool hidden = dot(ns[i], cams[v].back) < -.02;
        if (hidden) {
          a.visibility = Visibility::occluded;
          a.pixel = {10000, -20000};
        } else {
          a.pixel.x += .17 * std::sin(2.4 * i + v);
          a.pixel.y += .19 * std::sin(1.14 * i + v);
          if (i % 34 == 0 && i > 10 && v < 3) {
            a.pixel.x += 14.;
            a.pixel.y -= 11.;
          }
          if (i % 14 == 0) {
            a.visibility = Visibility::uncertain;
            a.weight = .45;
          }
          if (i % 16 == 0) {
            a.contour_normal = {3, 4};
            a.pixel.x += 8.;
            a.pixel.y -= 6.;
            a.feature = "labelled_contour";
          }
        }
        obs.push_back(a);
      }
    }
  }
};
} // namespace
namespace {
J mask_only_test() {
  std::vector<Vec3> base{{.04, 0, 0},   {-.04, 0, 0}, {0, .057, 0},
                         {0, -.057, 0}, {0, 0, .046}, {0, 0, -.046}};
  Channel w{"horizontal", std::vector<Vec3>(6)},
      y{"vertical", std::vector<Vec3>(6)};
  w.delta_m[0] = {.02, 0, 0};
  w.delta_m[1] = {-.02, 0, 0};
  y.delta_m[2] = {0, .02, 0};
  y.delta_m[3] = {0, -.02, 0};
  std::vector<View> v;
  std::vector<SilhouetteTerm> ms;
  for (int i = 0; i < 3; ++i) {
    auto co = look(i == 1 ? std::numbers::pi / 2 : 0, 0, false);
    co.scale = 1000;
    v.push_back({"mask" + std::to_string(i), co.convert(), i == 2, 64});
    double rx = i == 1 ? 46. : 52.;
    ref::Mask m{256, 256, std::vector<std::uint8_t>(256 * 256)};
    for (int j = 0; j < 256; ++j)
      for (int k = 0; k < 256; ++k) {
        double x = (k + .5 - 128) / rx, y = (j + .5 - 128) / 49.;
        m.pixels[j * 256 + k] = x * x + y * y < 1;
      }
    ms.push_back({std::size_t(i), m,
                  i == 1 ? std::vector<std::size_t>{4, 5, 2, 3}
                         : std::vector<std::size_t>{0, 1, 2, 3},
                  1.});
  }
  auto f = reconstruct(base, {w, y}, v, {}, Options{}, ms);
  check(f.converged && f.data_rank == 2, "mask-only observability");
  check(std::abs(f.coefficients[0] - .60) < .025 &&
            std::abs(f.coefficients[1] + .40) < .025,
        "mask-derived size estimates");
  auto &held = f.per_view[2];
  check(held.mask_contour_scored == 4 && *held.mask_contour_mean_px < .18,
        "held-out SDF distance");
  auto changed = ms;
  changed[2].target.pixels[3 * 256 + 3] = 1;
  check(reconstruct(base, {w, y}, v, {}, Options{}, changed).coefficients ==
            f.coefficients,
        "held-out mask leakage");
  changed = ms;
  std::fill(changed[0].target.pixels.begin(), changed[0].target.pixels.end(),
            0);
  fail([&] { reconstruct(base, {w, y}, v, {}, Options{}, changed); },
       "empty contour mask");
  // Test JSON: raw binary mask optimization with no labelled landmark or
  // topology input.
  J j = {{"schema", "meshyni.face_fit.v1"},
         {"vertices_m", J::array()},
         {"annotations", J::array()},
         {"channels", J::array()},
         {"views", J::array()}};
  auto v3 = [](Vec3 v) { return J::array({v.x, v.y, v.z}); };
  for (auto p : base)
    j["vertices_m"].push_back(v3(p));
  for (auto &c : {w, y}) {
    J dl = J::array();
    for (auto p : c.delta_m)
      dl.push_back(v3(p));
    j["channels"].push_back({{"name", c.name}, {"delta_m", dl}});
  }
  for (int i = 0; i < 3; ++i) {
    auto &cf = v[i].camera;
    J rows = J::array();
    for (int y = 0; y < 256; ++y) {
      std::string r(256, '0');
      for (int x = 0; x < 256; ++x)
        if (ms[i].target.pixels[y * 256 + x])
          r[x] = '1';
      rows.push_back(r);
    }
    j["views"].push_back({{"name", v[i].name},
                          {"width", 256},
                          {"height", 256},
                          {"held_out", v[i].held_out},
                          {"camera",
                           {{"projection", "orthographic"},
                            {"position", v3(cf.pose.position)},
                            {"up", v3(cf.pose.up)},
                            {"target", {0, 0, 0}},
                            {"fx", 1000},
                            {"fy", 1000},
                            {"cx", 128},
                            {"cy", 128}}},
                          {"silhouette_rows", rows},
                          {"silhouette_vertices", ms[i].contour_vertices}});
  }
  auto jr = J::parse(fit_document(j.dump()));
  check(jr.at("views")[2].at("mask_contour_scored") == 4 &&
            jr.at("coefficients").at("horizontal") == f.coefficients[0],
        "mask JSON contract");
  return {{"target", {.6, -.4}},
          {"fit", f.coefficients},
          {"held_out_mean_contour_px", *held.mask_contour_mean_px},
          {"rank", f.data_rank},
          {"iterations", f.iterations}};
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--document") {
      std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
      if (!f || f.tellg() > 32 * 1024 * 1024)
        throw std::runtime_error("input missing or oversized");
      f.seekg(0);
      std::string s((std::istreambuf_iterator<char>(f)), {});
      std::cout << fit_document(s) << "\n";
      return 0;
    }
    Fixture d;
    Options o{1.2, 64};
    auto f = reconstruct(d.base, d.ch, d.views, d.obs, o);
    check(f.converged && f.data_rank == 3,
          "three independent channels must converge");
    for (int i = 0; i < 3; ++i)
      check(std::abs(f.coefficients[i] - d.expected[i]) < .025,
            "ground truth coefficient recovery");
    Mesh m, raw;
    m.indices = raw.indices = d.idx;
    for (auto p : f.positions)
      m.vertices.push_back({p});
    for (auto p : d.base)
      raw.vertices.push_back({p});
    J held = J::array();
    for (int i = 3; i < 5; ++i) {
      auto mask = truthmask(d.gt, d.idx, d.cams[i]);
      double iou = *ref::silhouette_iou(
          ref::rasterize_silhouette(m, d.views[i].camera), mask);
      double old = *ref::silhouette_iou(
          ref::rasterize_silhouette(raw, d.views[i].camera), mask);
      auto &s = f.per_view[i];
      check(*s.median_ipd_fraction <= .02 && iou >= .90 && iou > old &&
                s.occluded && s.uncertain,
            "held-out landmark and mask gate");
      check(s.contour_mean_px && *s.contour_mean_px < .5,
            "profile tangent displacement must not affect contour error");
      held.push_back({{"view", i},
                      {"median_ipd_fraction", *s.median_ipd_fraction},
                      {"median_px", *s.median_px},
                      {"p90_px", *s.p90_px},
                      {"old_iou", old},
                      {"iou", iou},
                      {"contour_mean_px", *s.contour_mean_px},
                      {"occluded", s.occluded}});
    }
    auto changed = d.obs;
    for (auto &a : changed)
      if (d.views[a.view].held_out)
        a.pixel.x += 16;
    auto f2 = reconstruct(d.base, d.ch, d.views, changed, o);
    check(f.coefficients == f2.coefficients && *f2.per_view[3].median_px > 10.,
          "held-out leakage");
    changed = d.obs;
    for (auto &a : changed)
      if (a.visibility == Visibility::occluded)
        a.pixel.y -= 100;
    check(reconstruct(d.base, d.ch, d.views, changed, o).coefficients ==
              f.coefficients,
          "occlusion leakage");
    auto dc = d.ch;
    dc[1].delta_m = dc[0].delta_m;
    fail([&] { reconstruct(d.base, dc, d.views, d.obs, o); },
         "duplicate modes must fail despite prior");
    dc = d.ch;
    dc[0].maximum = .45;
    auto bound = reconstruct(d.base, dc, d.views, d.obs, o);
    check(bound.coefficients[0] == .45, "hard parameter bounds");
    auto bad = d.views;
    for (auto &v : bad)
      v.camera = d.views[0].camera;
    fail([&] { reconstruct(d.base, d.ch, bad, d.obs, o); },
         "duplicate cameras");
    bad = d.views;
    bad[0].camera.near_m = 100;
    fail([&] { reconstruct(d.base, d.ch, bad, d.obs, o); }, "clipped train");
    auto posecam = look(-.61, .24, false);
    std::vector<PoseAnchor> anchors;
    for (std::size_t i = 10; i < d.base.size(); i += 5) {
      auto xy = posecam.uv(d.base[i]);
      xy.x += .09 * std::sin(i);
      if (i == 60) {
        xy.x += 15.;
        xy.y -= 13.;
      }
      anchors.push_back({d.base[i], xy});
    }
    auto c = estimate_weak_camera(256, 256, anchors,
                                  {0, -.2, .05, 700, 115, 139}, o);
    check(c.rank == 6 && c.converged && c.median_px < .14 &&
              std::abs(c.pose.pixels_per_m / 880. - 1) < .002,
          "weak camera solve");
    auto uv = ref::project(c.camera, {.021, .047, .044})->pixel,
         gtuv = posecam.uv({.021, .047, .044});
    check(std::hypot(uv.x - gtuv.x, uv.y - gtuv.y) < .15,
          "held-out camera projection");
    auto da = anchors;
    for (auto &t : da)
      t.point_m = {0, 0, 0};
    fail([&] { estimate_weak_camera(256, 256, da, {}, o); },
         "camera degeneracy");
    // Minimal end-to-end arbitrary document with one shape and two registered
    // views.
    J j = {{"schema", "meshyni.face_fit.v1"},
           {"vertices_m", {{0., 0., 0.}}},
           {"channels",
            J::array({J{{"name", "chin_x"}, {"delta_m", {{.01, 0., 0.}}}}})},
           {"annotations", J::array()},
           {"views", J::array()}};
    for (int i = 0; i < 2; ++i) {
      auto ca = d.cams[i].convert();
      auto vec = [](Vec3 a) { return J::array({a.x, a.y, a.z}); };
      auto q = d.cams[i].uv({.005, 0., 0.});
      j["views"].push_back(
          {{"name", std::to_string(i)},
           {"width", 256},
           {"height", 256},
           {"camera",
            {{"projection", i ? "perspective" : "orthographic"},
             {"position", vec(ca.pose.position)},
             {"target", {0., 0., 0.}},
             {"up", vec(ca.pose.up)},
             {"fx", ca.fx},
             {"fy", ca.fy},
             {"cx", 128.},
             {"cy", 128.}}}});
      j["annotations"].push_back({{"view", i},
                                  {"vertex", 0},
                                  {"pixel", {q.x, q.y}},
                                  {"feature", "jaw"}});
    }
    auto jr = J::parse(fit_document(j.dump()));
    check(std::abs(jr["coefficients"]["chin_x"].get<double>() - .5) < .001 &&
              jr.at("views")[0].at("feature_median_px").contains("jaw"),
          "JSON executable contract");
    J rep = {{"native_mask_only_fit", mask_only_test()},
             {"fixture", "calibrated_analytic_semantic_head_proxy"},
             {"fit", f.coefficients},
             {"expected", {.71, -.58, .64}},
             {"iterations", f.iterations},
             {"huber_px", o.huber_px},
             {"rank", f.data_rank},
             {"condition_pivot", f.data_pivot_ratio},
             {"held_out", held},
             {"weak_camera_median_anchor_px", c.median_px},
             {"weak_camera_pixels_per_m", c.pose.pixels_per_m},
             {"weak_camera_expected_pixels_per_m", 880.},
             {"weak_camera_off_anchor_px",
              std::hypot(uv.x - gtuv.x, uv.y - gtuv.y)}};
    std::cout << rep.dump(2) << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
