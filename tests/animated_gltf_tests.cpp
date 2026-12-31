#include "meshyni/gltf.hpp"
#include "meshyni/rig.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>
using namespace meshyni;
namespace fs = std::filesystem;
using J = nlohmann::json;
void check(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
bool near(double a, double b) { return std::abs(a - b) < 1e-5; }
template <class F> void rejects(F f, const char *msg) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(msg);
}
struct Temp {
  fs::path dir;
  Temp()
      : dir(fs::temp_directory_path() /
            ("meshyni-animated-gltf-" +
             std::to_string(std::chrono::steady_clock::now()
                                .time_since_epoch()
                                .count()))) {
    check(fs::create_directory(dir), "create temp dir");
  }
  ~Temp() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};
int main() {
  try {
    const auto fixture = fs::path(__FILE__).parent_path().parent_path() /
                         "examples/p3_import/panels.glb";
    auto a = import_animated_gltf(fixture);
    check(a.skins.size() == 1 &&
              a.skins[0].joints == std::vector<std::size_t>({0, 1}),
          "joint node remap or order");
    check(near(a.skins[0].inverse_bind[1].m[12], -1),
          "inverse bind column-major");
    check(a.scene.nodes.size() == 4 && a.scene.nodes[1].name == "tip" &&
              a.scene.nodes[1].parent == 0,
          "nested pose");
    check(near(a.rest_trs[1].translation.x, 1),
          "imported joint rest transform");
    check(a.scene.materials[0].name == "clay" &&
              near(a.scene.materials[0].metallic, .2),
          "PBR material");
    check(a.bindings.size() == 4 && a.morphs.size() == 2,
          "per instance and primitive binding");
    auto binding = [&](std::size_t n, std::size_t m) -> const SkinBinding & {
      for (auto &b : a.bindings)
        if (b.node == n && b.mesh == m)
          return b;
      throw std::runtime_error("missing skin binding");
    };
    auto &flat = binding(2, 0);
    auto &smooth = binding(3, 1);
    check(flat.vertices.size() == 6 && smooth.vertices.size() == 4,
          "flat/smooth vertex count");
    check(near(flat.vertices[3].weights[0], 128. / 255) &&
              near(smooth.vertices[1].weights[1], 1),
          "UNORM8 weights / flat remap");
    check(a.morphs[0].targets[0].positions.size() == 6 &&
              near(a.morphs[0].targets[0].positions[3].x, .1) &&
              near(a.morphs[1].targets[0].normals[2].y, .1),
          "morph position/normal deltas");
    check(a.node_morph_weights[2] == std::vector<double>({.3, .4}) &&
              a.node_morph_weights[3] == std::vector<double>({.1, .2}),
          "node versus mesh default weight");
    check(a.clips.size() == 1 && a.clips[0].name == "gesture" &&
              near(a.clips[0].duration, 1),
          "clip metadata");
    auto &c = a.clips[0].channels;
    check(c.size() == 4 && c[0].node == 1 &&
              c[0].interpolation == Interpolation::Step &&
              c[1].path == ChannelPath::Rotation &&
              c[2].interpolation == Interpolation::CubicSpline &&
              c[2].values.size() == 18 && c[3].components == 2 &&
              c[3].values.size() == 12,
          "channel data/layout");
    // End-to-end key layout/pose check, not just counts of parsed metadata.
    const Pose mid = sample_clip(a, 0, .5, false);
    check(near(mid.local[1].translation.y, 0) &&
              near(mid.local[0].rotation.w, std::sqrt(.5)) &&
              near(mid.local[1].scale.y, 1.1) &&
              near(mid.morph_weights[2][0], .4) &&
              near(mid.morph_weights[2][1], .5) &&
              near(mid.morph_weights[3][0], .1),
          "actual STEP, quaternion SLERP, cubic scale and two-component cubic "
          "weights");
    rejects([&]() { import_gltf(fixture); }, "static importer accepted rig");
    std::ifstream in(fixture, std::ios::binary);
    std::vector<unsigned char> b((std::istreambuf_iterator<char>(in)), {});
    auto u32 = [&](std::size_t p) {
      return static_cast<std::uint32_t>(b.at(p)) |
             (std::uint32_t(b.at(p + 1)) << 8) |
             (std::uint32_t(b.at(p + 2)) << 16) |
             (std::uint32_t(b.at(p + 3)) << 24);
    };
    auto jl = u32(12);
    J source = J::parse(b.begin() + 20, b.begin() + 20 + jl);
    auto off = 28 + jl;
    Temp tmp;
    auto file = tmp.dir / "asset.gltf";
    source["buffers"][0]["uri"] = "asset.bin";
    auto savebin = [&]() {
      std::ofstream o(tmp.dir / "asset.bin", std::ios::binary);
      o.write(reinterpret_cast<const char *>(b.data() + off),
              source["buffers"][0]["byteLength"].get<std::streamsize>());
    };
    savebin();
    auto save = [&](const J &j) {
      std::ofstream o(file);
      o << j;
    };
    save(source);
    auto ext = import_animated_gltf(file);
    check(ext.bindings.size() == 4, "external buffer glTF input");
    auto bad = [&](auto mutate, const char *msg) {
      auto j = source;
      mutate(j);
      save(j);
      rejects([&]() { import_animated_gltf(file); }, msg);
    };
    bad([](J &j) { j["nodes"][1]["skin"] = 9; }, "accepted invalid skin");
    bad([](J &j) { j["skins"][0]["joints"][0] = 99; },
        "accepted bad joint node");
    bad([](J &j) { j["skins"][0]["skeleton"] = 3; },
        "accepted wrong skeleton root");
    bad(
        [](J &j) {
          j["meshes"][0]["primitives"][0]["attributes"]["JOINTS_1"] = 3;
        },
        "accepted eight influences");
    bad([](J &j) { j["animations"][0]["samplers"][3]["output"] = 9; },
        "accepted short cubic weights");
    bad([](J &j) { j["accessors"][0]["sparse"] = J::object(); },
        "accepted sparse accessor");
    bad([](J &j) { j["extensionsUsed"] = {"KHR_draco_mesh_compression"}; },
        "accepted unsupported extension");
    bad([](J &j) { j["nodes"][1]["weights"] = {.2}; },
        "accepted mismatched node weights");
    auto j = source;
    j["skins"][0].erase("inverseBindMatrices");
    save(j);
    check(import_animated_gltf(file).skins[0].inverse_bind[1].m == Mat4{}.m,
          "omitted inverse binds not identity");
    auto jointbuf = source["bufferViews"][3]["byteOffset"].get<std::size_t>();
    b.at(off + jointbuf) = 9;
    savebin();
    save(source);
    rejects([&]() { import_animated_gltf(file); },
            "accepted invalid skin-local vertex joint index");
    std::cout << "Animated glTF/GLB import checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
