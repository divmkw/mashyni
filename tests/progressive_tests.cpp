#include "meshyni/progressive.hpp"
#include "meshyni/rt_softlight.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

using namespace meshyni::rt;
namespace {
void check(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
template <class Fn> void rejects(Fn &&f, const char *msg) {
  try {
    f();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error(msg);
}
void run() {
  ProgressivePlan p{2, 1, 5, 2, 1, 0xffffffffu, "fixture:v1", "cpu", 10};
  ProgressiveImage im(p);
  rejects([&] { (void)im.raw(); }, "empty image");
  auto b = im.next();
  auto data = [](float x) {
    return TraceResult{{{x, 2 * x, 0}, {x, 2 * x, 0}}, "cpu", .125};
  };
  auto broken = data(1);
  broken.linear_rgb.back().x = std::numeric_limits<float>::infinity();
  rejects([&] { im.add(b, broken); }, "nonfinite accepted");
  check(!im.samples(), "partial mutation");
  auto gpu = data(1);
  gpu.backend = "cuda";
  rejects([&] { im.add(b, gpu); }, "backend mismatch accepted");
  im.add(b, data(1));
  rejects([&] { im.add(b, data(1)); }, "duplicate accepted");
  std::stringstream st;
  im.save(st);
  const auto saved = st.str();
  auto resumed = ProgressiveImage::resume(st, p);
  check(resumed.next().seed == im.next().seed && resumed.samples() == 2,
        "resumed batch mismatch");
  auto seed0 = b.seed;
  im.add(im.next(), data(3));
  resumed.add(resumed.next(), data(3));
  check(im.next().spp == 1 && im.next().seed != seed0, "tail length/seeds");
  im.add(im.next(), data(10));
  resumed.add(resumed.next(), data(10));
  auto a = im.raw(), r = resumed.raw();
  check(im.finished() && im.samples() == 5 && im.passes() == 3 &&
            im.render_seconds() == .375,
        "totals wrong");
  check(a.linear_rgb[0].x == float(18. / 5) &&
            a.linear_rgb[1].y == float(36. / 5) &&
            linear_error(a.linear_rgb, r.linear_rgb).max_absolute == 0,
        "weighted mean/resume");
  rejects([&] { (void)im.next(); }, "finished still issues batches");
  auto other = p;
  other.scene_revision = "fixture:V1";
  rejects(
      [&] {
        std::istringstream s(saved);
        (void)ProgressiveImage::resume(s, other);
      },
      "wrong scene");
  other = p;
  other.bounces = 2;
  other.max_sample_bounces = 20;
  rejects(
      [&] {
        std::istringstream s(saved);
        (void)ProgressiveImage::resume(s, other);
      },
      "wrong config");
  for (auto invalid :
       {saved.substr(0, 13), saved.substr(0, saved.size() - 1), saved + "X"}) {
    rejects(
        [&] {
          std::istringstream s(invalid);
          (void)ProgressiveImage::resume(s, p);
        },
        "malformed checkpoint");
  }
  other = p;
  other.max_sample_bounces = 9;
  rejects([&] { ProgressiveImage bad(other); }, "total budget");
  other = p;
  other.width = 2048;
  other.height = 2048;
  rejects([&] { ProgressiveImage bad(other); }, "pixel budget");
  other = p;
  other.total_spp = 257;
  other.pass_spp = 1;
  other.max_sample_bounces = 1000;
  rejects([&] { ProgressiveImage bad(other); }, "pass cap");
  other = p;
  other.width = 1024;
  other.height = 1024;
  other.total_spp = 128;
  other.pass_spp = 128;
  other.bounces = 2;
  other.max_sample_bounces = 300000000;
  rejects([&] { ProgressiveImage bad(other); }, "per-batch budget");
  other = p;
  other.width = 1;
  other.total_spp = 256;
  other.pass_spp = 1;
  other.max_sample_bounces = 256;
  ProgressiveImage wide(other);
  std::set<unsigned> seeds;
  for (unsigned i = 0; i < 256; ++i) {
    auto batch = wide.next();
    seeds.insert(batch.seed);
    wide.add(batch, {{{0, 0, 0}}, "cpu", 0});
  }
  check(seeds.size() == 256, "colliding seeds");
  constexpr unsigned w = 64, h = 48;
  std::vector<F3> clean(w * h), noisy(w * h);
  unsigned seed = 123456;
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x) {
      float value = x < 32 ? .24f : .72f;
      if (x == 48)
        value = .18f; // a one-pixel dark line tests feature retention
      float n = (rng(seed) - .5f) * .12f;
      auto i = y * w + x;
      clean[i] = {value, value, value};
      noisy[i] = {value + n, value + n, value + n};
    }
  auto out = denoise_linear(noisy, w, h);
  DenoiseOptions opt;
  opt.tile = 7;
  auto small = denoise_linear(noisy, w, h, opt);
  check(linear_error(out, small).max_absolute == 0,
        "tile seam/size dependence");
  opt.strength = 0;
  check(linear_error(denoise_linear(noisy, w, h, opt), noisy).max_absolute == 0,
        "zero strength not identity");
  auto raw_e = linear_error(noisy, clean),
       filtered_e = linear_error(out, clean);
  auto contrast = [&](const std::vector<F3> &data, unsigned x, unsigned y) {
    double q = 0;
    for (unsigned j = 0; j < h; ++j)
      q += double(data[j * w + y].x) - data[j * w + x].x;
    return q / h;
  };
  double step = contrast(out, 31, 32) / contrast(clean, 31, 32),
         line = contrast(out, 48, 47) / contrast(clean, 48, 47);
  check(filtered_e.rmse < .8 * raw_e.rmse && step > .95 && step < 1.05 &&
            line > .95 && line < 1.05,
        "edge retention or noise gate");
  opt.tile = 0;
  rejects([&] { (void)denoise_linear(noisy, w, h, opt); },
          "invalid denoise tile");
  opt = {};
  opt.color_sigma = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { (void)denoise_linear(noisy, w, h, opt); },
          "invalid denoise sigma");
  F3 axis = normalize({.2f, -.3f, .97f});
  unsigned state = 19, unchanged = state;
  auto zero = sample_directional_cone(axis, 0, state);
  check(zero.x == axis.x && zero.y == axis.y && zero.z == axis.z &&
            state == unchanged,
        "legacy delta sun changed");
  float one_minus_cos = .1f;
  double mean = 0, mx = 0, my = 0;
  F3 t, u;
  make_basis(axis, t, u);
  for (int i = 0; i < 65536; ++i) {
    auto dir = sample_directional_cone(axis, one_minus_cos, state);
    check(std::abs(length(dir) - 1) < 1e-5 && dot(dir, axis) > .89999f,
          "cone sample out of support");
    mean += dot(dir, axis);
    mx += dot(dir, t);
    my += dot(dir, u);
  }
  check(std::abs(mean / 65536 - .95) < .0008 && std::abs(mx / 65536) < .003 &&
            std::abs(my / 65536) < .003 &&
            std::abs(directional_cone_solid_angle(.1f) - .2 * pi) < 1e-6,
        "uniform cone moment or solid angle");
  std::cout << "synthetic raw_RMSE " << raw_e.rmse << " filtered_RMSE "
            << filtered_e.rmse << " step_contrast_ratio " << step
            << " 1px_line_contrast_ratio " << line << " cone_mean_cosine "
            << mean / 65536 << "\n";
}
} // namespace
int main() {
  try {
    run();
    std::cout
        << "progressive render/denoise/checkpoint/soft-light fixture PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
