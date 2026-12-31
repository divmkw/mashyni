#include "meshyni/rt_scene.hpp"
#include "meshyni/rt_trace_shared.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/surface_detail.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace meshyni;
using namespace meshyni::surface;
namespace fs = std::filesystem;
namespace {
void ck(bool v, const char *m) {
  if (!v)
    throw std::runtime_error(m);
}
void near(double a, double b, double tol, const char *m) {
  ck(std::abs(a - b) <= tol, m);
}
template <typename F> void reject(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("expected failure");
}
Mesh plane(double dz = 0, double slope = 0) {
  Mesh m;
  m.name = "analytic patch";
  const Vec3 n = Vec3{-slope, 0, 1} * (1 / std::sqrt(1 + slope * slope));
  for (Vec2 u : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}})
    m.vertices.push_back({{u.x, u.y, dz + slope * u.x}, n, u, {}});
  m.indices = {0, 1, 2, 0, 2, 3};
  return m;
}
struct Temp {
  fs::path p;
  Temp() {
    for (int i = 0; i < 8; ++i) {
      auto q = fs::temp_directory_path() /
               ("meshyni_surface_" + std::to_string(std::random_device{}()));
      if (fs::create_directory(q)) {
        p = q;
        break;
      }
    }
    ck(!p.empty(), "temp dir");
  }
  ~Temp() {
    std::error_code ec;
    fs::remove_all(p, ec);
  }
};
} // namespace
int main() {
  try {
    Mesh low = plane();
    auto uv = inspect_uv(low, 64);
    ck(uv.valid() && uv.overlapping_pairs == 0,
       "shared diagonal is not overlap");
    near(uv.summed_uv_area, 1, 1e-12, "area");
    near(uv.min_texels_per_m, 64, 1e-10, "density");
    auto twin = low;
    twin.indices = {0, 1, 2, 0, 1, 2};
    ck(inspect_uv(twin, 64).overlapping_pairs == 1, "coincident triangles");
    auto flip = low;
    std::swap(flip.indices[1], flip.indices[2]);
    ck(inspect_uv(flip, 64).flipped == 1, "flips");
    reject([&] { bake_detail(flip, low, 16, 1); });
    auto bad = low;
    bad.vertices[2].uv = bad.vertices[1].uv;
    ck(inspect_uv(bad, 64).degenerate == 1, "degenerate UV");
    bad = low;
    bad.vertices[0].uv.x = -.1;
    ck(inspect_uv(bad, 64).outside == 2, "outside UV");
    bad = low;
    bad.indices.back() = 500;
    reject([&] { pack_charts(bad, 64); });
    reject([&] { pack_charts(low, 8, 2); });
    auto charts = pack_charts(low, 64, 2);
    auto charts2 = pack_charts(low, 64, 2);
    auto report = inspect_uv(charts, 64);
    ck(report.valid() && charts.vertices.size() == 6,
       "independent packed charts");
    near(report.min_texels_per_m, report.max_texels_per_m, 1e-10,
         "constant density");
    for (size_t i = 0; i < 6; ++i) {
      near(charts.vertices[i].uv.x, charts2.vertices[i].uv.x, 0,
           "deterministic charts");
      near(charts.vertices[i].position.x,
           low.vertices[low.indices[i]].position.x, 0, "geometry preserved");
    }
    near(low.vertices[0].uv.x, 0, 0, "original UV preserved");
    double slope = .2;
    auto hi = plane(.01, slope);
    auto baked = bake_detail(low, hi, 32, .25);
    ck(baked.covered == 1024 && baked.hit == 1024 && !baked.missed,
       "analytic coverage");
    for (unsigned y = 0; y < 32; ++y)
      for (unsigned x = 0; x < 32; ++x) {
        auto i = y * 32 + x;
        near(baked.displacement_m[i], .01 + slope * (x + .5) / 32, 2e-8,
             "signed offset");
        near(baked.normal_rgb[i].x,
             .5 - .5 * slope / std::sqrt(1 + slope * slope), 1e-10,
             "slope tangent x");
        near(baked.normal_rgb[i].y, .5, 1e-10, "tangent y");
      }
    near(bake_detail(low, plane(-.03), 8, .05).displacement_m[3], -.03, 1e-8,
         "negative signed offset");
    auto plain = bake_detail(low, low, 8, .1);
    near(plain.normal_rgb[3].z, 1, 0, "flat blue");
    near(plain.displacement_m[3], 0, 0, "coincident trace");
    auto miss = bake_detail(low, plane(.2), 8, .01);
    ck(miss.missed == 64 && miss.hit == 0 && miss.mask[4] == 1, "cage misses");
    // Native serialize, linear data decode under the same filename as an sRGB
    // map, CPU/CUDA shared shader tangent and actual direct-light change.
    Temp temp;
    std::ofstream(temp.p / "normal.ppm") << "P3\n1 1\n255\n204 128 230\n";
    Scene s;
    s.materials.emplace_back();
    s.materials[0].name = "test";
    s.meshes = {low};
    s.nodes.push_back({"patch", -1, {}, {0}});
    s.materials[0].base_color_texture = "normal.ppm";
    s.materials[0].normal_texture = "normal.ppm";
    save_scene(s, temp.p / "test.json");
    auto loaded = load_scene(temp.p / "test.json");
    ck(loaded.materials[0].normal_texture == "normal.ppm", "schema round trip");
    auto packed = rt::pack_scene(loaded);
    rt::populate_textures(packed, loaded, temp.p);
    auto view = packed.view();
    auto &mat = packed.materials.at(0);
    ck(mat.texture != mat.normal_texture && packed.textures.size() == 2,
       "semantic texture cache");
    near(rt::sample_texture(view, mat.normal_texture, {.5, .5}).y, 128. / 255,
         1e-6, "linear data");
    ck(rt::sample_texture(view, mat.texture, {.5, .5}).y < .23, "sRGB color");
    auto &tri = packed.triangles.at(0);
    auto n = rt::trace_mapped_normal(view, mat, tri, {.5, .5}, {0, 0, 1});
    ck(n.x > .57 && n.z > .78, "expected tangent slope");
    auto invalid = tri;
    for (auto &u : invalid.uv)
      u = {0, 0};
    ck(rt::trace_mapped_normal(view, mat, invalid, {.5, .5}, {0, 0, 1}).x == 0,
       "degenerate basis fallback");
    auto mirrored = tri;
    for (auto &u : mirrored.uv)
      u.x = -u.x;
    ck(rt::trace_mapped_normal(view, mat, mirrored, {.5, .5}, {0, 0, 1}).x <
           -.57,
       "mirrored chart sign");
    rt::Params p{};
    p.toward_light = rt::normalize(rt::F3{1, 0, .25});
    p.light_intensity = 2;
    p.light_color = {1, 1, 1};
    p.max_bounces = 1;
    rt::Ray ray{{.25f, .5f, 1}, {0, 0, -1}};
    unsigned state = 1;
    auto lit = rt::trace_sample(view, p, ray, state);
    mat.normal_texture = -1;
    auto unlit = rt::trace_sample(view, p, ray, state);
    ck(lit.x > unlit.x + .01f, "actual direct light changes");
    s.materials[0].anisotropy = .75;
    save_scene(s, temp.p / "aniso.json");
    near(rt::pack_scene(load_scene(temp.p / "aniso.json"))
             .materials[0]
             .anisotropy,
         .75, 1e-7, "anisotropy round trip and packing");
    s.materials[0].anisotropy = 1.1;
    reject([&] { validate_scene(s); });
    s.materials[0].anisotropy = .75;
    rt::F3 N{0, 0, 1}, T{1, 0, 0}, color{.52, .51, .50};
    const auto dx = rt::normalize(rt::F3{.9, 0, 1}),
               dy = rt::normalize(rt::F3{0, .9, 1});
    mat.metallic = .83f;
    mat.roughness = .55f;
    mat.anisotropy = .8f;
    auto af = rt::aniso_frame(mat, N, T);
    const auto ax = rt::aniso_eval(mat, color, N, N, dx, af).x,
               ay = rt::aniso_eval(mat, color, N, N, dy, af).x;
    ck(ax > 2 * ay, "directional anisotropic lobe");
    near(rt::aniso_eval(mat, color, N, dx, N, af).x, ax, 2e-6, "reciprocity");
    // Independent solid-angle quadrature on outgoing hemisphere compared to
    // sample mass and both azimuthal second moments, including null events.
    double pdf_integral[3]{}, sample_mass[3]{};
    constexpr int nq = 140, na = 180, ns = 60000;
    for (int j = 0; j < nq; ++j) {
      double z = (j + .5) / nq, rad = std::sqrt(1 - z * z);
      for (int k = 0; k < na; ++k) {
        double phi = (k + .5) * (2. * 3.14159265358979323846) / na;
        rt::F3 wi{float(rad * std::cos(phi)), float(rad * std::sin(phi)),
                  float(z)};
        double mass = rt::aniso_pdf(mat, color, N, N, wi, af) *
                      (2. * 3.14159265358979323846) / (nq * na);
        pdf_integral[0] += mass;
        pdf_integral[1] += mass * wi.x * wi.x;
        pdf_integral[2] += mass * wi.y * wi.y;
      }
    }
    unsigned seed = 622;
    for (int i = 0; i < ns; ++i) {
      auto bs = rt::sample_aniso(mat, color, N, N, seed, af);
      if (bs.pdf <= 0)
        continue;
      sample_mass[0] += 1. / ns;
      sample_mass[1] += bs.wi.x * bs.wi.x / ns;
      sample_mass[2] += bs.wi.y * bs.wi.y / ns;
      if (i < 100) {
        auto ev = rt::aniso_eval(mat, color, N, N, bs.wi, af);
        near(bs.weight.x, ev.x * bs.wi.z / bs.pdf, 3e-6,
             "sample importance weight");
      }
    }
    for (int i = 0; i < 3; ++i)
      near(pdf_integral[i], sample_mass[i], .012,
           "quadrature vs sample distribution");
    std::cout << "aniso: U/V BRDF=" << ax << "/" << ay
              << " PDF quadrature/sample mass=" << pdf_integral[0] << "/"
              << sample_mass[0] << "\n";
    mat.anisotropy = 0;
    af = rt::aniso_frame(mat, N, T);
    near(rt::aniso_eval(mat, color, N, N, dx, af).x,
         rt::brdf_eval(mat, color, N, N, dx).x, 2e-6, "isotropic limit");
    ck(!rt::trace_aniso_frame(tri, mat, N, af), "unchanged default trace path");
    mat.anisotropy = 1;
    ck(!rt::trace_aniso_frame(invalid, mat, N, af),
       "degenerate UV anisotropy fallback");
    ck(rt::trace_aniso_frame(tri, mat, N, af), "opt-in directional trace path");
    s.materials[0].normal_texture = "../secret";
    reject([&] { rt::populate_textures(packed, s, temp.p); });
    std::cout << "PASS UV topology + density, packing, analytic signed "
                 "slope/flat/miss cage, linear-data roundtrip and traced "
                 "normal mapping\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
