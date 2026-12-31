#include "meshyni/scene_io.hpp"
#include "meshyni/sequence.hpp"
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
namespace fs = std::filesystem;
using namespace meshyni;
void expect(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void reject(F fn) {
  bool bad = false;
  try {
    fn();
  } catch (const std::exception &) {
    bad = true;
  }
  expect(bad, "expected rejection");
}
int main(int argc, char **argv) {
  try {
    fs::path root;
    if (argc == 2)
      root = argv[1];
    else
      root = fs::temp_directory_path() /
             ("meshyni-seq-fixture-" + std::to_string(std::random_device{}()));
    expect(fs::create_directory(root), "fixture directory must be new");
    struct Clean {
      fs::path path;
      bool preserve;
      ~Clean() {
        if (!preserve) {
          std::error_code ec;
          fs::remove_all(path, ec);
        }
      }
    } cleanup{root, argc == 2};
    Scene s;
    s.camera.position = {0, 0, 4};
    s.camera.target = {0, 0, 0};
    s.materials.push_back({"warm", {.9, .2, .1}});
    Mesh m;
    m.name = "panel";
    m.vertices = {{{-1, -1, 0}, {0, 0, 1}, {0, 0}},
                  {{1, -1, 0}, {0, 0, 1}, {1, 0}},
                  {{0, 1, 0}, {0, 0, 1}, {.5, 1}}};
    m.indices = {0, 1, 2};
    s.meshes.push_back(m);
    s.nodes.push_back({"animated", -1, {}, {0}});
    sequence::Plan p;
    p.width = 64;
    p.height = 48;
    p.fps = 24;
    for (unsigned i = 0; i < 3; ++i) {
      auto f = std::to_string(i) + ".scene.json";
      s.nodes[0].local = translation({(double(i) - 1) * .6, 0, 0});
      save_scene(s, root / f);
      p.frames.push_back({f, false});
    }
    auto out = root / "frames";
    auto r = sequence::run(root, out, p, 1);
    expect(!r.complete && r.rendered == 1, "first paused run");
    r = sequence::run(root, out, p, 99, []() { return true; });
    expect(!r.complete && r.rendered == 0 && r.reused == 1, "cancellation");
    // Emulate a process killed after writing an image but before committing its
    // metadata.
    std::ofstream(out / "f000001.ppm") << "incomplete";
    r = sequence::run(root, out, p);
    expect(r.complete && r.reused == 1 && r.rendered == 2, "recovery");
    r = sequence::run(root, out, p);
    expect(r.complete && !r.rendered && r.reused == 3, "idempotent replay");
    auto q = p;
    q.fps++;
    reject([&]() { sequence::run(root, out, q); });
    q = p;
    q.frames[0].scene = "../bad";
    reject([&]() { sequence::run(root, root / "badpath", q); });
    q = p;
    q.frames[1] = q.frames[0];
    reject([&]() { sequence::run(root, root / "duplicate", q); });
    q.frames[1].intentional_hold = true;
    expect(sequence::run(root, root / "hold", q).complete, "intentional hold");
    q = p;
    q.frames[1].intentional_hold = true;
    reject([&]() { sequence::run(root, root / "falsehold", q); });
    q = p;
    q.backend = "cpu-path";
    q.spp = 2;
    q.denoiser = "cpu-bilateral";
    expect(sequence::run(root, root / "traced", q).complete,
           "CPU trace+denoise");
    std::fstream dirty(root / "traced/f000000.ppm",
                       std::ios::in | std::ios::out | std::ios::binary);
    dirty.seekp(-1, std::ios::end);
    dirty.put('\0');
    dirty.close();
    reject([&]() { sequence::run(root, root / "traced", q); });
    std::ofstream(root / "0.scene.json", std::ios::app) << ' ';
    reject([&]() { sequence::run(root, out, p); });
    std::cout
        << "PASS native sequence, cancellation, restart, config/input/output "
           "integrity, holds, true native CPU raster and CPU trace+denoise\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
