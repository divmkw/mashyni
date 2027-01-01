#include "meshyni/geometry.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/shot_sequence.hpp"
#include "meshyni/workflow.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>

using namespace meshyni;
namespace sq = meshyni::shot_sequence;
namespace fs = std::filesystem;
using J = nlohmann::json;
namespace {
void ck(bool v, const char *m) {
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void reject(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("expected rejection");
}
J read(const fs::path &p) {
  std::ifstream f(p);
  return J::parse(f);
}
void write(const fs::path &p, const J &j) {
  std::ofstream f(p);
  f << j.dump(2);
  ck(bool(f), "fixture write");
}
std::string img(unsigned i, std::string ext) {
  std::ostringstream s;
  s << 'f' << std::setfill('0') << std::setw(6) << i << ext;
  return s.str();
}
void fixture(const fs::path &root) {
  ck(fs::create_directory(root), "fixture root must be new");
  fs::create_directory(root / "assets");
  Scene s;
  s.materials = {{"Blue", {.1, .6, .9}, 0, .5}};
  s.meshes.push_back(geometry::make_box({-.25, -.25, -.25}, {.25, .25, .25}));
  s.nodes.push_back({"box", -1, translation({-3.6, 0, 0}), {0}});
  s.camera.position = {0, 0, 6};
  s.camera.target = {0, 0, 0};
  s.camera.fov_y_degrees = 43;
  save_scene(s, root / "assets/source.json");
  J track = {{"target", "node.translation"},
             {"node", "box"},
             {"interpolation", "linear"},
             {"keys", J::array({{{"frame", 0}, {"value", {-3.6, 0, 0}}},
                                {{"frame", 120}, {"value", {3.6, 0, 0}}}})}};
  write(root / "timeline.json", {{"schema", "meshyni.shot_timeline.v1"},
                                 {"fps", 24},
                                 {"frames", 121},
                                 {"tracks", J::array({track})}});
  write(root / "shot.json", {{"schema", "meshyni.shot.v1"},
                             {"source", "assets/source.json"},
                             {"timeline", "timeline.json"},
                             {"profile", "cpu-draft"},
                             {"width", 256},
                             {"height", 128},
                             {"chunk_size", 48}});
  J tiny = {{"schema", "meshyni.shot.v1"},
            {"source", "assets/source.json"},
            {"timeline", "timeline.json"},
            {"profile", "cpu-quality"},
            {"width", 16},
            {"height", 16},
            {"start_frame", 30},
            {"end_frame", 32},
            {"chunk_size", 1}};
  write(root / "quality.json", tiny);
  // GPU fixture, root validates only if actual device route available.
  tiny["profile"] = "cuda-draft";
  tiny["width"] = 64;
  tiny["height"] = 48;
  write(root / "cuda.json", tiny);
  tiny["profile"] = "cuda-quality";
  write(root / "cuda-quality.json", tiny);
}
struct Temp {
  fs::path root;
  ~Temp() {
    std::error_code e;
    fs::remove_all(root, e);
  }
};
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--fixture") {
      fixture(argv[2]);
      return 0;
    }
    auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    Temp tmp{fs::temp_directory_path() /
             ("meshyni-shot-contract-" + std::to_string(id))};
    fixture(tmp.root);
    auto root = tmp.root;
    auto go = [&](unsigned n = 96, const std::function<bool()> &stop = {}) {
      return sq::run(root, "shot.json", "out", n, stop);
    };
    auto r = go(7);
    ck(!r.complete && r.rendered == 7 && r.next_frame == 7 &&
           r.total_frames == 121,
       "first checkpoint");
    // Receipt interrupted after actual image publish; exact orphan rerender
    // required.
    fs::rename(root / "out/f000006.json", root / "saved-receipt.json");
    r = go(1);
    ck(!r.complete && r.rendered == 1 && r.reused == 6 && r.next_frame == 7,
       "orphan recovery");
    unsigned calls = 0;
    r = go(96, [&] { return ++calls > 5; });
    ck(r.rendered == 5 && r.next_frame == 12 && !r.complete,
       "graceful cancellation at frame boundary");
    r = go();
    ck(r.rendered == 48 && r.reused == 12 && r.next_frame == 60 && !r.complete,
       "chunk max");
    r = go();
    ck(r.rendered == 48 && r.reused == 60 && r.next_frame == 108 && !r.complete,
       "second chunk");
    r = go();
    ck(r.complete && r.rendered == 13 && r.reused == 108 && r.next_frame == 121,
       "long shot completion");
    r = go(0);
    ck(r.complete && r.rendered == 0 && r.reused == 121,
       "verified complete reuse");
    std::set<std::string> hashes;
    for (unsigned i = 0; i < 121; i++) {
      auto m = read(root / "out" / img(i, ".json"));
      ck(m.at("spec").at("frame") == i &&
             m.at("spec").at("time_base_den") == 24,
         "frame order/timebase");
      hashes.insert(m.at("image").at("sha256").get<std::string>());
    }
    ck(hashes.size() == 121, "not 121 unique native images");
    // Compare actual independent rerender digests at the same indices.
    auto cfg = read(root / "shot.json");
    cfg["start_frame"] = 55;
    cfg["end_frame"] = 58;
    write(root / "subset.json", cfg);
    r = sq::run(root, "subset.json", "subset");
    ck(r.complete && r.rendered == 3 && r.next_frame == 58,
       "absolute range handling");
    for (unsigned i = 55; i < 58; i++)
      ck(read(root / "out" / img(i, ".json")).at("image") ==
             read(root / "subset" / img(i, ".json")).at("image"),
         "range rerender differs");
    auto q = sq::run(root, "quality.json", "quality", 1);
    ck(!q.complete && q.next_frame == 31, "CPU path profile checkpoint");
    q = sq::run(root, "quality.json", "quality");
    ck(q.complete &&
           read(root / "quality/f000030.json").at("spec").at("backend") ==
               "cpu-path",
       "quality backend");
    auto source = root / "timeline.json";
    auto original = read(source);
    auto changed = original;
    changed["fps"] = 25;
    write(source, changed);
    reject([&] { go(); });
    write(source, original);
    // JSON formatting does not have byte identity; restore original fixture
    // writer.
    auto receipt = root / "out/f000014.json";
    auto good = read(receipt);
    auto bad = good;
    bad["resident_buffer_bytes"] = 1;
    write(receipt, bad);
    reject([&] { go(); });
    write(receipt, good);
    auto image = root / "out/f000018.ppm";
    char old;
    {
      std::fstream f(image, std::ios::in | std::ios::out | std::ios::binary);
      f.seekg(30);
      f.get(old);
      f.seekp(30);
      f.put(old ^ 1);
    }
    reject([&] { go(); });
    {
      std::fstream f(image, std::ios::in | std::ios::out | std::ios::binary);
      f.seekp(30);
      f.put(old);
    }
    ck(go(0).reused == 121, "checkpoint not restored");
    fs::create_symlink(root / "assets/source.json", root / "alias.json");
    cfg["source"] = "alias.json";
    write(root / "symlink.json", cfg);
    reject([&] { sq::run(root, "symlink.json", "no-go"); });
    cfg["source"] = "../outside.json";
    write(root / "escape.json", cfg);
    reject([&] { sq::run(root, "escape.json", "no-go"); });
    cfg["source"] = "assets/source.json";
    cfg["profile"] = "cuda-quality";
    cfg["vram_budget_mib"] = 64;
    write(root / "bad-vram.json", cfg);
    reject([&] { sq::run(root, "bad-vram.json", "no-go"); });
    // Immutable captured texture deps and actual workflow hook. Native texture
    // decoders receive only approved source-relative bytes.
    auto sc = load_scene(root / "assets/source.json");
    sc.materials[0].base_color_texture = "map.ppm";
    save_scene(sc, root / "assets/textured.json");
    auto map = root / "assets/map.ppm";
    auto ppm = [&](unsigned char v) {
      std::ofstream f(map, std::ios::binary);
      f << "P6\n1 1\n255\n";
      unsigned char px[3] = {v, 10, 240};
      f.write(reinterpret_cast<char *>(px), 3);
    };
    ppm(20);
    cfg["source"] = "assets/textured.json";
    cfg["profile"] = "cpu-quality";
    cfg["width"] = 16;
    cfg["height"] = 16;
    cfg["start_frame"] = 55;
    cfg["end_frame"] = 58;
    cfg["vram_budget_mib"] = 0;
    cfg["chunk_size"] = 1;
    write(root / "texture.json", cfg);
    r = sq::run(root, "texture.json", "tex");
    ck(!r.complete, "texture checkpoint expected");
    ppm(25);
    reject([&] { sq::run(root, "texture.json", "tex"); });
    ppm(20);
    r = sq::run(root, "texture.json", "tex");
    ck(r.next_frame == 57, "texture resumes after exact source restoration");
    workflow::CapabilityRegistry reg;
    sq::register_sequence_operations(reg);
    auto op = reg.find("shot.render_sequence");
    ck(op != nullptr, "missing native operation");
    J stage = cfg;
    stage.erase("schema");
    stage["output"] = "stage-proof";
    stage["textures"] = J::array({"assets/map.ppm"});
    auto e = op->estimator(stage, root, {});
    ck(!e.gpu_required && e.estimated_output_bytes_max >= 3 * 16 * 16 * 3,
       "estimator");
    auto dest = root / "stage-proof";
    workflow::StageContext ctx;
    ctx.project_root = root;
    ctx.resolve_input = [&](const std::string &p) { return root / p; };
    ctx.register_output_dir = [&](const std::string &p) {
      auto path = root / p;
      ck(fs::create_directory(path), "stage output allocation");
      return path;
    };
    auto done = op->executor(stage, ctx);
    ck(J::parse(done.metrics_json).at("complete") == true &&
           fs::exists(dest / "f000057.ppm"),
       "native workflow hook");
    stage["output"] = "undeclared-proof";
    stage["textures"] = J::array();
    reject([&] { op->executor(stage, ctx); });
    stage["output"] = "duplicate-proof";
    stage["textures"] = J::array({"assets/map.ppm", "assets/map.ppm"});
    reject([&] { op->executor(stage, ctx); });
    stage["output"] = "forbid-cuda";
    stage["textures"] = J::array({"assets/map.ppm"});
    stage["profile"] = "cuda-quality";
    stage["vram_budget_mib"] = 1536;
    ck(op->estimator(stage, root, {}).gpu_required, "CUDA estimate denied?");
    reject([&] { op->executor(stage, ctx); });
    ck(!fs::exists(root / "forbid-cuda"), "CUDA permission before writes");
    std::cout << "121 unique native images; deterministic chunk/resume, exact "
                 "source/texture/receipt/image checks; orphan recovery, "
                 "cancellation, CPU raster/path, stage dependency/permissions "
                 "validated\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "shot_sequence_contract: " << e.what() << '\n';
    return 1;
  }
}
