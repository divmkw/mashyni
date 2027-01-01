#include "meshyni/character_groom.hpp"
#include "meshyni/character_material.hpp"
#include "meshyni/character_topology.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/pathtrace.hpp"
#include "meshyni/prepared_trace.hpp"
#include "meshyni/trace_cache.hpp"
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <tuple>
using namespace meshyni;
void check(bool b, const char *msg) {
  if (!b)
    throw std::runtime_error(msg);
}
int main(int argc, char **argv) {
  try {
    auto c = character_anatomy::build_character();
    if (argc > 1) { // deliberately explicit standalone rendering of the
                    // original D synthetic fixture only
      check(argc == 8 && std::string(argv[1]) == "--render",
            "--render fresh.png cpu|cuda 0..3 neutral|studio 64..1080 base|uv");
      std::filesystem::path dst = argv[2];
      std::string device = argv[3], light = argv[5], uv = argv[7];
      check(device == "cpu" || device == "cuda", "explicit backend required");
      check(light == "neutral" || light == "studio", "bad lighting preset");
      check(uv == "base" || uv == "uv", "bad atlas preset");
      unsigned view = std::stoul(argv[4]), w = std::stoul(argv[6]);
      check(view <= 3 && w >= 64 && w <= 1080, "outside diagnostic budget");
      check(!std::filesystem::exists(std::filesystem::symlink_status(dst)),
            "render output already exists");
      auto mesh = c;
      std::filesystem::path dir = dst.parent_path();
      if (dir.empty())
        dir = ".";
      std::string nm;
      if (uv == "uv") {
        auto uvAsset = character_topology::unwrap_character_uvs(c);
        mesh = std::move(uvAsset.character);
        auto a = character_material::bake_skin_microdetails(mesh, 1024);
        auto f = dst.stem().string() + "_linear_normal.ppm";
        character_material::write_microdetails(a, dir / f);
        nm = f;
        std::cout << "atlas covered=" << a.covered
                  << " pore band filtered=" << a.filtered << "\n";
      }
      auto s = character_material::surface_scene(mesh, {}, nm);
      auto g = character_groom::evaluate(character_groom::bind(c), c.skin);
      character_groom::append_scene(s, g);
      character_material::set_diagnostic_view(s, c, view, light == "studio");
      rt::TraceSettings ts;
      ts.width = w;
      ts.height = w;
      ts.samples = 8;
      ts.threads = 1;
      ts.max_bounces = 5;
      ts.seed = 172;
      std::size_t tris = 0;
      for (const auto &node : s.nodes)
        for (auto id : node.meshes)
          tris += s.meshes.at(id).indices.size() / 3;
      const auto bound =
          sizeof(rt::View) + sizeof(rt::Params) +
          std::size_t(w) * w * sizeof(rt::F3) +
          tris * (sizeof(rt::Triangle) + 2 * sizeof(rt::BvhNode) +
                  sizeof(unsigned)) +
          s.materials.size() * sizeof(rt::Surface) +
          (nm.empty() ? 0
                      : sizeof(rt::Texture) + 1024ull * 1024 * sizeof(rt::F3));
      std::cout << "source_triangles=" << tris
                << " scalp_guides=" << g.fibers[0].stats.guides
                << " scalp_triangles=" << g.fibers[0].stats.triangles
                << " GPU_explicit_upper_bound_bytes=" << bound
                << " (excludes CUDA driver/context)\n";
      rt::TraceResult result;
      if (device == "cuda") {
        rt::PreparedTraceScene snapshot(s, dir, ts.bvh_mode);
        rt::CudaTraceSession session;
        rt::TraceCacheStats stats;
        result = rt::render_prepared(snapshot, ts, device, &session, &stats);
        std::cout << "actual_cuda_explicit_resident_bytes="
                  << stats.resident_device_bytes
                  << " (excludes driver/context)\n";
      } else
        result = rt::render_pathtrace(s, dir, ts, device);
      rt::write_trace_image(dst, result, w, w, 0);
      std::cout << result.backend << " " << result.render_seconds << "s\n";
      return 0;
    }
    std::set<std::tuple<double, double, double, double, double>> original;
    for (auto &v : c.skin.vertices)
      original.emplace(v.position.x, v.position.y, v.position.z, v.uv.x,
                       v.uv.y);
    auto s = character_material::surface_scene(c);
    check(s.materials.size() >= 12, "missing material layers");
    std::size_t skin = 0, corneas = 0;
    for (const auto &m : s.meshes) {
      auto &mat = s.materials.at(m.material);
      if (mat.optical_model == 1) {
        skin += m.indices.size();
        for (auto &v : m.vertices)
          check(original.contains(
                    {v.position.x, v.position.y, v.position.z, v.uv.x, v.uv.y}),
                "surface material changed authored position or UV");
      }
      if (mat.optical_model == 2) {
        ++corneas;
        auto top = geometry::analyze(m);
        check(top.closed_oriented() && top.signed_volume > 0,
              "cornea not positive closed solid");
      }
    }
    check(skin == c.skin.indices.size() && corneas == 2,
          "material splitting lost skin or eyes");
    auto packed = rt::pack_scene(s);
    check(packed.materials.size() == s.materials.size(),
          "shader packing lost material");
    check(packed.materials[0].optical_model == 1 &&
              packed.materials.back().optical_model == 2,
          "optical models lost in pack");
    bool rejected = false;
    try {
      (void)character_material::surface_scene(c, {}, "../oops.ppm");
    } catch (const std::exception &) {
      rejected = true;
    }
    check(rejected, "unsafe texture ref");
    character_anatomy::CharacterMesh patch;
    patch.skin.vertices = {{{0, 0, 0}, {0, 0, 1}, {0, 0}, {}},
                           {{.003, 0, 0}, {0, 0, 1}, {1, 0}, {}},
                           {{0, .003, 0}, {0, 0, 1}, {0, 1}, {}}};
    patch.skin.indices = {0, 1, 2};
    patch.triangle_regions = {character_anatomy::SemanticRegion::CheekLeft};
    auto a = character_material::bake_skin_microdetails(patch, 128);
    auto a2 = character_material::bake_skin_microdetails(patch, 128);
    check(a.rgb_linear == a2.rgb_linear && a.covered > 8000 &&
              a.overlapping == 0,
          "atlas coverage/repeatability");
    std::size_t signal = 0;
    for (std::size_t i = 0; i < a.rgb_linear.size(); i += 3)
      if (a.rgb_linear[i] != 128 || a.rgb_linear[i + 1] != 128)
        ++signal;
    check(signal > 2000, "pore-scale featureless material");
    character_material::Appearance dark;
    dark.skin_linear = {.1, .05, .03};
    check(character_material::bake_skin_microdetails(patch, 128, dark)
                  .rgb_linear == a.rgb_linear,
          "color leaked into surface geometry");
    patch.skin.indices.insert(patch.skin.indices.end(), {0, 1, 2});
    patch.triangle_regions.push_back(patch.triangle_regions.front());
    rejected = false;
    try {
      (void)character_material::bake_skin_microdetails(patch, 64);
    } catch (const std::exception &) {
      rejected = true;
    }
    check(rejected, "overlapping UVs accepted");
    std::cout << "original surface: " << skin / 3 << " skin tris; " << corneas
              << " watertight optical boundaries; mapped detail pixels="
              << signal << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
