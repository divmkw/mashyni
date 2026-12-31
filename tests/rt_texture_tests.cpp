#include "meshyni/pathtrace.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace meshyni;
using namespace meshyni::rt;
void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <typename Fn> void rejects(Fn fn, const char *why) {
  try {
    fn();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(std::string("expected rejection: ") + why);
}
void near(float f, float expected, const char *why) {
  check(std::abs(f - expected) <= 2e-6f, why);
}
struct Temp {
  fs::path root;
  Temp() {
    for (int i = 0; i < 12; ++i) {
      auto p = fs::temp_directory_path() /
               ("meshyni_image_" + std::to_string(std::random_device{}()));
      if (fs::create_directory(p)) {
        root = std::move(p);
        return;
      }
    }
    throw std::runtime_error("cannot create temp directory");
  }
  ~Temp() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};
void write(const fs::path &p, const std::string &header,
           std::initializer_list<unsigned char> bytes = {}) {
  std::ofstream f(p, std::ios::binary);
  f << header;
  for (auto c : bytes)
    f.put(static_cast<char>(c));
  check(bool(f), "fixture write");
}
std::string read(const fs::path &p) {
  std::ifstream f(p, std::ios::binary);
  check(bool(f), "fixture read");
  return {std::istreambuf_iterator<char>(f), {}};
}
float little_float(const std::string &s, std::size_t n) {
  std::uint32_t v = 0;
  for (unsigned k = 0; k < 4; ++k)
    v |= static_cast<std::uint32_t>(static_cast<unsigned char>(s.at(n + k)))
         << (8 * k);
  return std::bit_cast<float>(v);
}
int main() {
  try {
    Temp temp;
    auto assets = temp.root / "assets";
    fs::create_directory(assets);
    write(assets / "p3.ppm",
          "P3\n# encoded sRGB\n2 1\n255\n0 128 255 255 0 128\n");
    write(assets / "p6.ppm", "P6\r\n1 2\r\n255\r\n",
          {10, 10, 32, 128, 255, 0}); // whitespace-valued first sample
    write(assets / "16.ppm", "P6\n1 1\n65535\n",
          {0x80, 0x00, 0xff, 0xff, 0x00, 0x00});
    write(assets / "short.ppm", "P6\n2 1\n255\n", {1, 2, 3});
    write(assets / "over.ppm", "P3\n1 1\n2\n3 0 0");
    write(assets / "huge.ppm", "P6\n4097 4096\n255\n");
    write(temp.root / "outside.ppm", "P3\n1 1\n1\n1 1 1");
    fs::create_symlink(temp.root / "outside.ppm", assets / "escape.ppm");
    Scene scene;
    scene.materials.resize(5);
    scene.materials[0].base_color_texture = "p3.ppm";
    scene.materials[1].base_color_texture = "./p3.ppm";
    scene.materials[2].base_color_texture = "p6.ppm";
    scene.materials[3].base_color_texture = "16.ppm";
    PackedScene p;
    p.materials.resize(5);
    populate_textures(p, scene, assets);
    check(p.textures.size() == 3 && p.pixels.size() == 5, "atlas dedup/size");
    check(p.materials[0].texture == 0 && p.materials[1].texture == 0 &&
              p.materials[2].texture == 1 && p.materials[3].texture == 2 &&
              p.materials[4].texture == -1,
          "material slots");
    check(p.textures[0].width == 2 && p.textures[0].height == 1 &&
              p.textures[0].offset == 0 && p.textures[1].width == 1 &&
              p.textures[1].height == 2 && p.textures[1].offset == 2 &&
              p.textures[2].offset == 4,
          "atlas dimensions and offsets");
    near(p.pixels[0].x, 0, "black");
    near(p.pixels[0].y, 0.2158605f, "linear midgray");
    near(p.pixels[0].z, 1, "white");
    near(p.pixels[2].x, 0.00303527f, "preserve binary whitespace byte");
    near(p.pixels[4].x, 0.2140482f, "16-bit PPM decode");
    for (const auto *wrong :
         {"../outside.ppm", "escape.ppm", "https://example.invalid/a.ppm",
          "embedded:image:0", "missing.png", "short.ppm", "huge.ppm",
          "over.ppm"}) {
      auto bad = scene;
      bad.materials[4].base_color_texture = wrong;
      rejects([&] { populate_textures(p, bad, assets); }, wrong);
      check(p.textures.size() == 3 && p.pixels.size() == 5 &&
                p.materials[4].texture == -1,
            "failure altered existing atlas");
    }
    auto bad = scene;
    bad.materials[4].base_color_texture = (temp.root / "outside.ppm").string();
    rejects([&] { populate_textures(p, bad, assets); }, "absolute path");
    bad.materials.resize(3);
    rejects([&] { populate_textures(p, bad, assets); }, "material mismatch");
    TraceResult result;
    result.linear_rgb = {{0, 1, 2}, {.5f, 0, 1}};
    const auto out = assets / "render.ppm",
               other = assets / "render-repeat.ppm", hdr = assets / "raw.pfm";
    write_trace_image(out, result, 2, 1, 0);
    const std::string expected = std::string("P6\n2 1\n255\n") +
                                 std::string({char(0), char(232), char(245),
                                              char(206), char(0), char(232)});
    check(read(out) == expected, "ACES+sRGB expected bytes");
    write_trace_image(other, result, 2, 1, 0);
    check(read(out) == read(other), "repeated image differs");
    write_trace_image(other, result, 2, 1, 1);
    check(static_cast<unsigned char>(read(other)[14]) >= 206 &&
              read(other) != read(out),
          "exposure must change LDR");
    auto nan = result;
    nan.linear_rgb[1].z = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { write_trace_image(out, nan, 2, 1, 0); }, "NaN");
    rejects([&] { write_trace_image(out, result, 1, 1, 0); }, "size mismatch");
    rejects([&] { write_trace_image(out, result, 2, 1, 100); },
            "invalid exposure");
    check(read(out) == expected, "invalid output overwrote old file");
    write_trace_image(hdr, result, 1, 2, 20);
    auto raw = read(hdr);
    std::string head = "PF\n1 2\n-1.0\n";
    check(raw.starts_with(head) && raw.size() == head.size() + 24,
          "PFM header/dims");
    near(little_float(raw, head.size()), .5f, "PFM bottom row first");
    near(little_float(raw, head.size() + 20), 2,
         "PFM preserves raw high range");
    auto png = assets / "render.png";
#if defined(MESHYNI_HAS_PNG) && MESHYNI_HAS_PNG
    write_trace_image(png, result, 2, 1, 0);
    check(read(png).starts_with(std::string("\x89PNG\r\n\x1a\n", 8)),
          "PNG magic");
    auto ps = scene;
    ps.materials[4].base_color_texture = "render.png";
    populate_textures(p, ps, assets);
    check(p.textures.size() == 4 && p.pixels.size() == 7 &&
              p.textures[3].width == 2 && p.materials[4].texture == 3,
          "PNG render decoded");
    near(p.pixels[5].y, .8069523f, "PNG sRGB transfer");
    write_trace_image(assets / "repeat.png", result, 2, 1, 0);
    check(read(png) == read(assets / "repeat.png"), "PNG nondeterminism");
    write(assets / "truncated.png", read(png).substr(0, 20));
    auto malformed = ps;
    malformed.materials[4].base_color_texture = "truncated.png";
    rejects([&] { populate_textures(p, malformed, assets); }, "truncated PNG");
    check(p.textures.size() == 4, "PNG failure altered atlas");
#else
    rejects([&] { write_trace_image(png, result, 2, 1, 0); }, "PNG disabled");
    check(!fs::exists(png), "disabled PNG produced a file");
#endif
    for (auto &m : scene.materials)
      m.base_color_texture.clear();
    populate_textures(p, scene, assets);
    check(p.textures.empty() && p.pixels.empty() &&
              p.materials[0].texture == -1,
          "texture reset");
    std::cout << "P2 texture/image contract passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
