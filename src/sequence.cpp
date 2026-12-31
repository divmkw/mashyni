#include "meshyni/sequence.hpp"
#include "meshyni/denoise_cuda.hpp"
#include "meshyni/pathtrace.hpp"
#include "meshyni/progressive.hpp"
#include "meshyni/raster.hpp"
#include "meshyni/render.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/trace_cache.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <system_error>
#include <unistd.h>

namespace meshyni::sequence {
namespace fs = std::filesystem;
using J = nlohmann::json;
namespace {
using Clock = std::chrono::steady_clock;
void need(bool b, const std::string &reason) {
  if (!b)
    throw std::runtime_error("sequence: " + reason);
}
void regular(const fs::path &p) {
  need(fs::is_regular_file(fs::symlink_status(p)),
       "expected regular file: " + p.filename().string());
}
bool present(const fs::path &p) {
  return fs::symlink_status(p).type() != fs::file_type::not_found;
}
fs::path asset(const fs::path &root, const fs::path &p) {
  need(!p.empty() && p.is_relative() && p.string().size() < 4096 &&
           p.string().find('\0') == std::string::npos,
       "invalid relative asset path");
  auto q = root;
  for (const auto &s : p) {
    need(s != ".." && s != "." && !s.empty(), "invalid path component");
    q /= s;
    need(!fs::is_symlink(fs::symlink_status(q)), "symlink asset not allowed");
  }
  regular(q);
  return q;
}
struct FD {
  int v;
  explicit FD(int val) : v(val) {
    need(v >= 0, "cannot open file or directory");
  }
  ~FD() { close(v); }
  FD(const FD &) = delete;
};
struct Temporary {
  fs::path path;
  explicit Temporary(const fs::path &dir) {
    auto t = (dir / ".meshyni-seq-tmp-XXXXXX").string();
    int fd = mkstemp(t.data());
    need(fd >= 0, "cannot create temporary");
    close(fd);
    path = t;
  }
  ~Temporary() {
    std::error_code e;
    fs::remove(path, e);
  }
  Temporary(const Temporary &) = delete;
};
void publish(const fs::path &src, const fs::path &dst, int dfd) {
  if (present(dst))
    regular(dst);
  FD f(open(src.c_str(), O_RDONLY | O_NOFOLLOW));
  need(fsync(f.v) == 0, "file sync failed");
  fs::rename(src, dst);
  need(fsync(dfd) == 0, "directory sync failed");
}
void put(const fs::path &dest, const J &j, int fd) {
  Temporary t(dest.parent_path());
  std::ofstream out(t.path);
  out << j.dump(1) << '\n';
  out.close();
  need(bool(out), "metadata write failed");
  publish(t.path, dest, fd);
}
J get(const fs::path &p, std::uintmax_t lim) {
  regular(p);
  need(fs::file_size(p) <= lim, "metadata exceeds size bound");
  std::ifstream f(p);
  need(bool(f), "cannot read metadata");
  return J::parse(f);
}
std::string crc(const fs::path &p, std::uintmax_t lim) {
  regular(p);
  need(fs::file_size(p) <= lim, "input exceeds size bound");
  static const auto table = []() {
    std::array<std::uint32_t, 256> a{};
    for (unsigned j = 0; j < 256; ++j) {
      auto c = j;
      for (int k = 0; k < 8; ++k)
        c = (c >> 1) ^ ((c & 1) ? 0xedb88320U : 0U);
      a[j] = c;
    }
    return a;
  }();
  std::uint32_t c = 0xffffffffU;
  std::array<char, 65536> bytes;
  std::ifstream f(p, std::ios::binary);
  need(bool(f), "read failed");
  std::uintmax_t total = 0;
  while (f) {
    f.read(bytes.data(), bytes.size());
    const auto n = f.gcount();
    total += n;
    need(total <= lim, "grew beyond size bound");
    for (std::streamsize i = 0; i < n; ++i)
      c = table[(c ^
                 static_cast<unsigned char>(bytes[static_cast<size_t>(i)])) &
                255] ^
          (c >> 8);
  }
  need(f.eof() && !f.bad(), "incomplete read");
  std::ostringstream s;
  s << std::hex << std::setfill('0') << std::setw(8) << (c ^ 0xffffffffU);
  return s.str();
}
J signature(const fs::path &root, const Frame &f, const Scene &scene) {
  J deps = J::object();
  std::set<std::string> names;
  for (const auto &m : scene.materials)
    for (auto &n : {m.base_color_texture, m.normal_texture})
      if (!n.empty())
        names.insert(n);
  need(names.size() <= 512, "texture count exceeds budget");
  for (const auto &n : names)
    deps[n] = crc(asset(root, n), 256ULL << 20);
  return {{"scene", f.scene.generic_string()},
          {"source_crc32", crc(asset(root, f.scene), 32ULL << 20)},
          {"texture_crc32", deps}};
}
std::string stem(unsigned i) {
  std::ostringstream s;
  s << 'f' << std::setw(6) << std::setfill('0') << i;
  return s.str();
}
void ppm(const fs::path &p, unsigned w, unsigned h) {
  regular(p);
  std::string head =
      "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
  need(fs::file_size(p) == head.size() + std::uint64_t(w) * h * 3,
       "source is not a full native RGB frame");
  std::ifstream f(p, std::ios::binary);
  std::string got(head.size(), '\0');
  f.read(got.data(), got.size());
  need(got == head, "frame header does not match native dimensions");
}
void check(const Plan &p) {
  need(!p.frames.empty() && p.frames.size() <= 14400 && p.fps > 0 &&
           p.fps <= 120,
       "invalid timeline (frame cap 14400)");
  need(p.width && p.height && p.width <= 2048 && p.height <= 2048 &&
           std::uint64_t(p.width) * p.height <= 2097152,
       "invalid native size");
  need(p.spp && p.spp <= 128 && p.bounces && p.bounces <= 12 && p.threads &&
           p.threads <= 4 && std::isfinite(p.exposure) &&
           std::abs(p.exposure) <= 10,
       "invalid quality settings");
  need(p.backend == "cpu-raster" || p.backend == "cpu-path" ||
           (p.backend == "cuda-path" || p.backend == "cuda-path-opt" || p.backend == "cuda-raster"),
       "unknown or unavailable sequence backend");
  need(p.denoiser == "none" || p.denoiser == "cpu-bilateral" ||
           p.denoiser == "cuda-detail" || p.denoiser == "cuda-balanced",
       "unknown denoiser");
  if (p.backend == "cpu-raster")
    need(p.spp == 1 && p.denoiser == "none" && p.exposure == 0,
         "raster requires 1 spp, no denoising, exposure 0");
  else if (p.backend == "cuda-raster")
    need(p.spp == 1 || p.spp == 4,
         "CUDA raster requires 1 or 4 coverage samples");
  else
    need(std::uint64_t(p.width) * p.height * p.spp * p.bounces <= 128000000,
         "per-frame tracing budget exceeded");
  need(!p.frames.front().intentional_hold, "first frame cannot be a hold");
  need(std::uint64_t(p.width) * p.height * 3 * p.frames.size() <= (64ULL << 30),
       "sequence storage exceeds 64 GiB");
}
volatile std::sig_atomic_t cancelled = 0;
void handle(int) { cancelled = 1; }
unsigned num(const std::string &s) {
  unsigned u{};
  auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), u);
  need(e == std::errc{} && p == s.data() + s.size(),
       "expected unsigned integer");
  return u;
}
} // namespace
Result run(const fs::path &assets, const fs::path &out, const Plan &p,
           unsigned limit, const std::function<bool()> &stop) {
  check(p);
  auto root = fs::canonical(assets);
  need(fs::is_directory(root), "invalid asset root");
  need(!out.empty(), "missing output directory");
  if (!present(out))
    fs::create_directory(out);
  need(fs::is_directory(fs::symlink_status(out)), "invalid output directory");
  auto dir = fs::canonical(out);
  FD d(open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW));
  need(flock(d.v, LOCK_EX | LOCK_NB) == 0,
       "another renderer owns this directory");
  auto manifest = dir / "sequence.json";
  if (!present(manifest)) {
    for (const auto &e : fs::directory_iterator(dir))
      need(e.path().filename().string().starts_with(".meshyni-seq-tmp-") &&
               fs::is_regular_file(e.symlink_status()),
           "refusing nonempty unmanaged output");
  }
  J inputs = J::array();
  std::map<fs::path, J> seen;
  for (const auto &f : p.frames) {
    auto it = seen.find(f.scene);
    if (it == seen.end()) {
      auto sc = load_scene(asset(root, f.scene));
      it = seen.emplace(f.scene, signature(root, f, sc)).first;
    }
    J entry = it->second;
    entry["hold"] = f.intentional_hold;
    inputs.push_back(std::move(entry));
  }
  J config = {{"schema", "meshyni-sequence-1"},
              {"engine_version", std::string(meshyni::version())},
              {"sequence_renderer_revision", 1},
              {"native_width", p.width},
              {"native_height", p.height},
              {"fps", p.fps},
              {"frames", inputs},
              {"frame_count", inputs.size()},
              {"backend", p.backend},
              {"spp", p.spp},
              {"bounces", p.backend.ends_with("-raster") ? 0U : p.bounces},
              {"seed", p.seed},
              {"threads", p.threads},
              {"exposure", p.exposure},
              {"denoiser", p.denoiser},
              {"upscaled", false},
              {"format", "RGB8 P6 lossless"}};
  need(config.dump().size() <= (8U << 20), "timeline metadata too large");
  if (present(manifest))
    need(get(manifest, 16U << 20) == config,
         "plan, source or quality mismatch; use a new output directory");
  else
    put(manifest, config, d.v);
  Result result;
  std::string prev;
  std::unique_ptr<rt::CudaDenoiser> gpu_filter;
  rt::CudaTraceSession trace_session;
  rt::RasterCudaSession raster_session;
  const auto bytes = std::uint64_t(p.width) * p.height * 3 + 256;
  for (unsigned i = 0; i < p.frames.size(); ++i) {
    auto base = stem(i);
    auto image = dir / (base + ".ppm"), meta = dir / (base + ".json");
    const auto &spec = p.frames[i];
    J fixed = {{"frame", i},
               {"pts", i},
               {"time_base_num", 1},
               {"time_base_den", p.fps},
               {"native_width", p.width},
               {"native_height", p.height},
               {"file", image.filename().string()},
               {"upscaled", false},
               {"backend", p.backend},
               {"spp", p.spp},
               {"denoiser", p.denoiser},
               {"input", inputs[i]}};
    bool pending = !present(meta);
    std::string digest;
    if (!pending) {
      J m = get(meta, 1U << 20);
      need(m.at("spec") == fixed, "damaged frame metadata");
      ppm(image, p.width, p.height);
      digest = crc(image, bytes);
      need(m.at("output_crc32") == digest,
           "committed frame checksum differs; preserve this directory and "
           "start a new one");
      need(m.at("identical_previous") == (i > 0 && digest == prev),
           "corrupt previous-frame flag");
      ++result.reused;
    } else {
      if (result.rendered >= limit || (stop && stop()))
        return result;
      auto sc = load_scene(asset(root, spec.scene));
      auto current = signature(root, spec, sc);
      current["hold"] = spec.intentional_hold;
      need(current == inputs[i], "input changed during sequence run");
      need(fs::space(dir).available >= bytes * 2 + 65536,
           "insufficient output space");
      Temporary reserved(dir);
      auto raw = reserved.path;
      raw += ".ppm";
      struct Cleanup {
        fs::path p;
        ~Cleanup() {
          std::error_code e;
          fs::remove(p, e);
        }
      } cleanup{raw};
      need(!present(raw), "temporary name collision");
      rt::TraceCacheStats cache{};
      rt::RasterCacheStats raster_cache{};
      auto start = Clock::now();
      if (p.backend == "cpu-raster")
        render_ppm(sc, raw, {p.width, p.height});
      else {
        rt::TraceSettings s{p.width, p.height,  p.spp,     p.bounces,
                            p.seed,  p.threads, p.exposure};
        if(p.backend == "cuda-path-opt"){
          // Only the fixed-tree mode passed raw moving-camera parity. SAH is
          // deliberately limited to explicit trace-opt/trace-progressive-opt.
          s.bvh_mode = rt::BvhBuildMode::median;
          s.cuda_batch = rt::CudaBatchMode::offline;
          s.cached_traversal = true;
        }
        auto r = p.backend == "cuda-raster"
                     ? raster_session.render(sc, root,
                                              {p.width, p.height, p.spp, true}, &raster_cache)
                     : ((p.backend == "cuda-path" || p.backend == "cuda-path-opt")
                            ? rt::render_pathtrace_cached(trace_session, sc,
                                                          root, s, &cache)
                            : rt::render_pathtrace(sc, root, s, "cpu"));
        if (p.denoiser == "cpu-bilateral")
          r.linear_rgb = rt::denoise_linear(r.linear_rgb, p.width, p.height);
        else if (p.denoiser == "cuda-detail" || p.denoiser == "cuda-balanced") {
          if (!gpu_filter)
            gpu_filter = std::make_unique<rt::CudaDenoiser>();
          r.linear_rgb = gpu_filter
                             ->filter(r.linear_rgb, p.width, p.height,
                                      p.denoiser == "cuda-detail"
                                          ? rt::DenoisePreset::detail
                                          : rt::DenoisePreset::balanced)
                             .pixels;
        }
        rt::write_trace_image(raw, r, p.width, p.height, p.exposure);
      }
      const auto seconds =
          std::chrono::duration<double>(Clock::now() - start).count();
      ppm(raw, p.width, p.height);
      digest = crc(raw, bytes);
      need(!i || digest != prev || spec.intentional_hold,
           "identical adjacent frames without explicit hold at " +
               std::to_string(i));
      need(!spec.intentional_hold || digest == prev,
           "declared hold differs from previous frame");
      publish(raw, image, d.v);
      put(meta,
          {{"spec", fixed},
           {"output_crc32", digest},
           {"frame_seconds", seconds},
           {"cache_stats",
            (p.backend == "cuda-path" || p.backend == "cuda-path-opt")
                ? J{{"scene_upload_bytes", cache.uploaded_scene_bytes},
                    {"new_device_allocations", cache.device_allocations},
                    {"resident_bytes", cache.resident_device_bytes},
                    {"kernel_seconds", cache.kernel_seconds},
                    {"batch_pixels", cache.batch_pixels},
                    {"kernel_launches", cache.kernel_launches},
                    {"max_launch_wall_seconds", cache.max_launch_wall_seconds}}
                : (p.backend == "cuda-raster"
                    ? J{{"scene_upload_bytes", raster_cache.uploaded_scene_bytes},
                        {"new_device_allocations", raster_cache.device_allocations},
                        {"resident_bytes", raster_cache.resident_device_bytes},
                        {"texture_atlas_reused", raster_cache.texture_atlas_reused},
                        {"packing_seconds", raster_cache.packing_seconds},
                        {"texture_seconds", raster_cache.texture_seconds},
                        {"projection_seconds", raster_cache.projection_seconds},
                        {"upload_seconds", raster_cache.upload_seconds},
                        {"kernel_seconds", raster_cache.kernel_seconds},
                        {"readback_seconds", raster_cache.readback_seconds}}
                    : J(nullptr))},
           {"identical_previous", i > 0 && digest == prev}},
          d.v);
      ++result.rendered;
    }
    need(!i || ((digest == prev) == spec.intentional_hold),
         "hold/unique-frame contract violated");
    prev = digest;
  }
  result.complete = true;
  return result;
}
int cli(const std::vector<std::string> &a) {
  need(a.size() >= 9,
       "usage: sequence ASSET_ROOT OUTPUT_DIR WIDTH HEIGHT FPS BACKEND SPP "
       "DENOISER [--max-new=N] FRAME.scene.json [hold:FRAME.scene.json ...]");
  Plan p;
  p.width = num(a[2]);
  p.height = num(a[3]);
  p.fps = num(a[4]);
  p.backend = a[5];
  p.spp = num(a[6]);
  p.denoiser = a[7];
  unsigned cap = ~0U;
  size_t k = 8;
  while (k < a.size() && a[k].starts_with("--")) {
    if (a[k].starts_with("--max-new=")) cap = num(a[k].substr(10));
    else if (a[k].starts_with("--bounces=")) p.bounces = num(a[k].substr(10));
    else throw std::runtime_error("unknown sequence option");
    ++k;
  }
  for (; k < a.size(); ++k) {
    bool h = a[k].starts_with("hold:");
    p.frames.push_back({h ? a[k].substr(5) : a[k], h});
  }
  cancelled = 0;
  auto prior = std::signal(SIGINT, handle);
  struct Restore {
    decltype(prior) old;
    ~Restore() { std::signal(SIGINT, old); }
  } restore{prior};
  auto r = run(a[0], a[1], p, cap, []() { return cancelled != 0; });
  std::cout << J{{"complete", r.complete},
                 {"rendered", r.rendered},
                 {"reused", r.reused}}
                   .dump()
            << '\n';
  return cancelled ? 130 : 0;
}
} // namespace meshyni::sequence
