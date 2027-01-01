#include "meshyni/rt_scene.hpp"
#include "meshyni/rt_trace_shared.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/surface_detail.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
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
using UVTri = std::array<Vec2, 3>;
double uv_orient(Vec2 a, Vec2 b, Vec2 c) {
  return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
void append_uv_triangle(Mesh &m, UVTri tri) {
  const auto first = static_cast<unsigned>(m.vertices.size());
  const std::array<Vec3, 3> positions{{{0,0,0}, {1,0,0}, {0,1,0}}};
  for (unsigned k = 0; k < 3; ++k) {
    m.vertices.push_back({positions[k], {0,0,1}, tri[k], {}});
    m.indices.push_back(first+k);
  }
}
// Independent exhaustive reference (the pre-optimization strict interior
// tolerance and AABB semantics). Deliberately no candidate pruning structure.
std::size_t brute_uv_pairs(const std::vector<UVTri> &tris) {
  constexpr double eps_uv = 1e-12;
  auto bounds_on = [](const UVTri &t, bool y) {
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (auto u : t) {
      const double v = y ? u.y : u.x;
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
    return std::pair{lo,hi};
  };
  auto separated = [&](const UVTri &a, const UVTri &b) {
    const double w = uv_orient(a[0], a[1], a[2]) > 0 ? 1 : -1;
    for (unsigned i=0;i<3;++i) {
      bool inside = false;
      for (Vec2 v : b)
        inside |= w * uv_orient(a[i], a[(i+1)%3], v) > eps_uv;
      if (!inside)
        return true;
    }
    return false;
  };
  std::size_t pairs = 0;
  for (std::size_t a=0;a<tris.size();++a)
    for (std::size_t b=a+1;b<tris.size();++b) {
      const auto &ta=tris[a], &tb=tris[b];
      if (std::abs(uv_orient(ta[0],ta[1],ta[2]))<=eps_uv ||
          std::abs(uv_orient(tb[0],tb[1],tb[2]))<=eps_uv)
        continue;
      bool aabb_intersect = true;
      for (bool y : {false,true}) {
        auto [al,ar] = bounds_on(ta,y);
        auto [bl,br] = bounds_on(tb,y);
        aabb_intersect &= ar > bl && br > al;
      }
      if (aabb_intersect && !separated(ta,tb) && !separated(tb,ta))
        ++pairs;
    }
  return pairs;
}
void broadphase_contract() {
  std::mt19937 gen(0x3185abU);
  std::vector<UVTri> fixture;
  // Quantized coordinates produce equal endpoints and exact shared edges;
  // negative/out-of-range UVs participate in overlap reporting too.
  std::uniform_int_distribution<int> grid(-12, 44);
  for (int i=0;i<300;++i) {
    UVTri tri;
    for (auto &v : tri)
      v = {double(grid(gen))/32., double(grid(gen))/32.};
    fixture.push_back(tri);
  }
  fixture.push_back({Vec2{0,0},Vec2{1,0},Vec2{1,1}});
  fixture.push_back(fixture.back()); // coincident
  fixture.push_back({Vec2{1,1},Vec2{0,1},Vec2{0,0}}); // edge only
  fixture.push_back({Vec2{0,0},Vec2{0.3,0.3},Vec2{0.8,0.8}}); // degenerate
  fixture.push_back({Vec2{-1e-6,0},Vec2{0.5,0},Vec2{0.5,8e-12}});
  fixture.push_back({Vec2{0.5,8e-12},Vec2{0.5,0},Vec2{-1e-6,0}}); // flipped, thin
  const auto expected_pairs = brute_uv_pairs(fixture);
  ck(expected_pairs>0,"oracle fixture has no overlaps");
  Mesh mixed;
  for (const auto &t : fixture)
    append_uv_triangle(mixed,t);
  const auto forward = inspect_uv(mixed,1024);
  ck(forward.overlapping_pairs == expected_pairs && forward.flipped>0 &&
     forward.degenerate>0 && forward.outside>0,"2D sweep and exhaustive overlap report differ");
  std::shuffle(fixture.begin(),fixture.end(),gen);
  Mesh shuffled;
  for (const auto &t : fixture)
    append_uv_triangle(shuffled,t);
  const auto backward = inspect_uv(shuffled,1024);
  ck(backward.overlapping_pairs == expected_pairs && backward.flipped == forward.flipped &&
     backward.degenerate == forward.degenerate && backward.outside == forward.outside,
     "2D overlap diagnostics depend on face order");
  // The X-only implementation incurred 1,151,976,000 comparisons on this
  // 48k chart atlas, even though no two Y ranges overlap. Correctly validate
  // it without changing face or narrow-phase budgets.
  constexpr unsigned stripe_count=48000;
  Mesh sparse;
  sparse.vertices.reserve(stripe_count*3);
  sparse.indices.reserve(stripe_count*3);
  for (unsigned i=0;i<stripe_count;++i) {
    const double y=double(i)/stripe_count, h=0.5/stripe_count;
    append_uv_triangle(sparse,{Vec2{.05,y},Vec2{.95,y},Vec2{.95,y+h}});
  }
  const auto sparse_result = inspect_uv(sparse,1024);
  ck(sparse_result.valid() && sparse_result.triangles==stripe_count &&
     sparse_result.overlapping_pairs==0,"large Y-separated atlas rejected");
  // Actual dense two-dimensional candidates still trigger the original
  // 10M cap. Repeated faces keep this fixture tiny in vertex memory.
  Mesh dense = plane();
  dense.indices.clear();
  constexpr unsigned dense_count=4474;
  for (unsigned i=0;i<dense_count;++i)
    dense.indices.insert(dense.indices.end(),{0,1,2});
  bool exhausted=false;
  try {
    (void)inspect_uv(dense,64);
  } catch (const std::runtime_error &e) {
    exhausted=std::string(e.what())=="surface: UV overlap comparison budget exceeded";
  }
  ck(exhausted,"dense 2D overlap did not hit the original comparison cap");
  std::cout<<"UV broad-phase parity: "<<fixture.size()<<" triangles, "<<expected_pairs
           <<" strict overlaps; "<<stripe_count<<" disjoint strips; dense cap preserved\n";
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
    broadphase_contract();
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
