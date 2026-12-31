#include "meshyni/gltf.hpp"
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using J = nlohmann::json;
using B = std::vector<std::uint8_t>;
struct Temp {
  fs::path root;
  Temp() {
    for (int i = 0; i < 12; ++i) {
      auto p = fs::temp_directory_path() /
               ("meshyni_gltf_" + std::to_string(std::random_device{}()));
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
void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
void u32(B &out, std::uint32_t n) {
  for (int i = 0; i < 4; ++i)
    out.push_back(static_cast<std::uint8_t>(n >> (8 * i)));
}
void save(const fs::path &p, const B &v) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char *>(v.data()), v.size());
  check(bool(f), "failed test write");
}
void jsonfile(const fs::path &p, const J &j) {
  std::ofstream f(p);
  f << j.dump();
  check(bool(f), "failed JSON write");
}
B glb(J j, B b) {
  j["buffers"][0].erase("uri");
  std::string t = j.dump();
  while (t.size() % 4)
    t += ' ';
  while (b.size() % 4)
    b.push_back(0);
  B o;
  u32(o, 0x46546c67);
  u32(o, 2);
  u32(o, 28 + t.size() + b.size());
  u32(o, t.size());
  u32(o, 0x4e4f534a);
  o.insert(o.end(), t.begin(), t.end());
  u32(o, b.size());
  u32(o, 0x004e4942);
  o.insert(o.end(), b.begin(), b.end());
  return o;
}
int main(int argc, char **argv) {
  try {
    Temp tmp;
    auto p = tmp.root / "t.gltf", bp = tmp.root / "t.glb";
    B bin;
    for (int i = 0; i < 3; ++i) {
      for (float v : {float(i == 1), float(i == 2), 0.f, 0.f, 0.f, 1.f, 1.f,
                      0.f, 0.f, -1.f})
        u32(bin, std::bit_cast<std::uint32_t>(v));
      bin.push_back(i == 1 ? 255 : 0);
      bin.push_back(i == 2 ? 255 : 0);
      bin.insert(bin.end(), 2, 0);
    }
    bin.insert(bin.end(), {0, 1, 2});
    save(tmp.root / "geo.bin", bin);
    auto j = J::parse(R"({
      "asset":{"version":"2.0"},"buffers":[{"uri":"geo.bin","byteLength":135}],
      "bufferViews":[{"buffer":0,"byteLength":132,"byteStride":44},{"buffer":0,"byteOffset":132,"byteLength":3}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
        {"bufferView":0,"byteOffset":12,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":0,"byteOffset":24,"componentType":5126,"count":3,"type":"VEC4"},
        {"bufferView":0,"byteOffset":40,"componentType":5121,"normalized":true,"count":3,"type":"VEC2"},
        {"bufferView":1,"componentType":5121,"count":3,"type":"SCALAR"}],
      "materials":[{"name":"Blue","pbrMetallicRoughness":{"baseColorFactor":[0.2,0.4,0.8,1],"metallicFactor":0.25,"roughnessFactor":0.6,"baseColorTexture":{"index":0}}}],
      "textures":[{"source":0}],"images":[{"uri":"dye.png"}],
      "meshes":[{"name":"Triangle","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TANGENT":2,"TEXCOORD_0":3},"indices":4,"material":0}]}],
      "nodes":[{"name":"origin","children":[1],"translation":[2,0,0],"scale":[2,2,2]},{"name":"leaf","mesh":0,"rotation":[0,0,0.7071067811865475,0.7071067811865475]},{"name":"not selected","mesh":0}],"scenes":[{"nodes":[2]},{"nodes":[0]}],"scene":1})");
    auto same = [&](const fs::path &file) {
      auto s = meshyni::import_gltf(file);
      check(s.nodes.size() == 2 && s.nodes[1].parent == 0, "scene graph");
      check(s.meshes.size() == 1 && s.meshes[0].vertices.size() == 3,
            "mesh count");
      auto &v = s.meshes[0].vertices[1];
      check(v.uv.x == 1 && v.normal.z == 1 && v.tangent && v.tangent->w == -1,
            "interleaved normalized UV, normal and tangent");
      check(s.materials[0].metallic == 0.25 &&
                s.materials[0].base_color.z == 0.8 &&
                s.materials[0].roughness == 0.6 &&
                s.materials[0].base_color_texture == "dye.png",
            "material factors and texture");
      auto b = meshyni::scene_bounds(s);
      check(std::abs(b.min.x) < 1e-8 && std::abs(b.max.x - 2) < 1e-8 &&
                std::abs(b.max.y - 2) < 1e-8,
            "TRS and bounds");
    };
    jsonfile(p, j);
    same(p);
    auto asset = glb(j, bin);
    save(bp, asset);
    same(bp);
    auto rej = [&](const fs::path &f, const char *reason) {
      try {
        (void)meshyni::import_gltf(f);
      } catch (const std::runtime_error &e) {
        if (std::string(e.what()).find(reason) != std::string::npos)
          return;
        throw;
      }
      throw std::runtime_error(std::string("expected rejection: ") + reason);
    };
    auto bad = [&](auto change, const char *reason) {
      auto k = j;
      change(k);
      jsonfile(p, k);
      rej(p, reason);
    };
    bad([](J &k) { k["accessors"][0]["count"] = 4; }, "outside bufferView");
    bad([](J &k) { k["accessors"][0]["byteOffset"] = 1; }, "alignment");
    bad([](J &k) { k["bufferViews"][0]["byteStride"] = 8; }, "stride");
    bad([](J &k) { k["buffers"][0]["uri"] = "%2e%2e/out.bin"; }, "parent");
    bad([](J &k) { k["buffers"][0]["uri"] = "https://example.invalid/z"; },
        "nonlocal");
    bad([](J &k) { k["extensionsRequired"] = {"EXT_unimplemented"}; },
        "required extension");
    bad([](J &k) { k["accessors"][0]["sparse"] = J::object(); }, "sparse");
    bad([](J &k) { k["animations"] = {J::object()}; }, "animation");
    bad(
        [](J &k) {
          k["meshes"][0]["primitives"][0]["targets"] = {J::object()};
        },
        "only static triangle");
    bad([](J &k) { k["nodes"][1]["children"] = {0}; }, "cycle");
    bad([](J &k) { k["nodes"][2]["children"] = {1}; }, "multiple parents");
    bad([](J &k) { k["nodes"][0]["rotation"] = {0, 0, 0, 0}; }, "unit length");
    bad(
        [](J &k) {
          k["buffers"][0]["uri"] = "data:application/octet-stream;base64,####";
        },
        "length mismatch");
    bad([](J &k) { k["accessors"][0]["max"] = {3, 1, 0}; }, "POSITION bounds");
    std::string duplicate = R"({"asset":{"version":"2.0","version":"2.0"}})";
    save(p, B(duplicate.begin(), duplicate.end()));
    rej(p, "duplicate JSON key");
    auto embedded_nul = duplicate;
    embedded_nul.push_back(0);
    save(p, B(embedded_nul.begin(), embedded_nul.end()));
    rej(p, "NUL in JSON");
    auto wrong = bin;
    wrong[134] = 5;
    save(bp, glb(j, wrong));
    rej(bp, "index outside");
    wrong = bin;
    wrong[39] = 0;
    save(bp, glb(j, wrong));
    rej(bp, "handedness");
    auto truncated = asset;
    truncated.pop_back();
    save(bp, truncated);
    rej(bp, "GLB version or length");
    auto wrongchunk = asset;
    wrongchunk[12] = 3;
    save(bp, wrongchunk);
    rej(bp, "chunk length");
    auto k = j;
    k["meshes"][0]["primitives"][0].erase("indices");
    k["meshes"][0]["primitives"][0]["attributes"].erase("TANGENT");
    k["meshes"][0]["primitives"][0]["attributes"].erase("NORMAL");
    k["nodes"][0].erase("translation");
    k["nodes"][0].erase("scale");
    k["nodes"][0]["matrix"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0, 1};
    jsonfile(p, k);
    auto sc = meshyni::import_gltf(p);
    check(sc.nodes[0].local.m[12] == 3 &&
              sc.meshes[0].vertices[0].normal.z == 1,
          "matrix node/nonindexed flat normals");
    if (argc > 1) {
      auto s = meshyni::import_gltf(fs::path(argv[1]) / "mobile.gltf");
      check(s.nodes.size() == 4 && s.meshes.size() == 2 &&
                s.materials.size() == 2,
            "embedded fixture");
    }
    std::cout << "glTF contract passed (external / GLB / TRS / scalar UV / "
                 "tangents / rejection cases)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
