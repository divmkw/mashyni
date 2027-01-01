#include "meshyni/shot_sequence.hpp"
#include "meshyni/pathtrace.hpp"
#include "meshyni/raster.hpp"
#include "meshyni/render.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/shot_timeline.hpp"
#include "meshyni/trace_cache.hpp"
#include "meshyni/workflow.hpp"
#include "shot_sha256.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <csignal>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>

namespace meshyni::shot_sequence {
namespace fs = std::filesystem;
using J = nlohmann::json;
namespace {
constexpr std::uint64_t MiB = 1ULL << 20, kGpuBuffers = 512 * MiB;
constexpr std::uint64_t kInvocationWork = 256000000ull;
void need(bool b, const std::string &m) {
  if (!b)
    throw std::runtime_error("shot sequence: " + m);
}
bool present(const fs::path &p) {
  return fs::symlink_status(p).type() != fs::file_type::not_found;
}
void regular(const fs::path &p) {
  need(fs::is_regular_file(fs::symlink_status(p)),
       "expected regular file: " + p.filename().string());
}
bool contained(const fs::path &root, const fs::path &p) {
  auto a = root.begin(), b = p.begin();
  for (; a != root.end() && b != p.end() && *a == *b; ++a, ++b) {
  }
  return a == root.end();
}
fs::path safe_relative(const fs::path &p) {
  need(!p.empty() && p.is_relative() && p.string().size() < 4096 &&
           p.string().find('\0') == std::string::npos,
       "invalid relative input path");
  for (auto &part : p)
    need(part != ".." && part != "." && !part.empty(),
         "invalid input component");
  return p;
}
fs::path input(const fs::path &root, const fs::path &name) {
  auto p = root;
  for (auto &part : safe_relative(name)) {
    p /= part;
    need(!fs::is_symlink(fs::symlink_status(p)), "symlink input rejected");
  }
  regular(p);
  return p;
}
struct FD {
  int fd;
  explicit FD(int f) : fd(f) { need(fd >= 0, "cannot open file"); }
  FD(const FD &) = delete;
  ~FD() { close(fd); }
};
struct Scratch {
  fs::path dir;
  explicit Scratch(const fs::path &parent) {
    auto s = (parent / ".meshyni-shot-XXXXXX").string();
    need(mkdtemp(s.data()) != nullptr, "cannot create private shot snapshot");
    dir = s;
  }
  ~Scratch() {
    std::error_code e;
    fs::remove_all(dir, e);
  }
};
void sync_file(const fs::path &p) {
  FD f(open(p.c_str(), O_RDONLY | O_NOFOLLOW));
  need(fsync(f.fd) == 0, "file sync failed");
}
void put(const fs::path &temp, const fs::path &target, int dirfd) {
  sync_file(temp);
  // hard link is atomic and will not replace an existing target (including
  // symlink).
  fs::create_hard_link(temp, target);
  need(fsync(dirfd) == 0, "output directory sync failed");
  fs::remove(temp);
}
void put_json(const fs::path &scratch, const fs::path &dest, const J &j,
              int fd) {
  std::ofstream f(scratch);
  need(bool(f), "metadata staging failed");
  f << j.dump(1) << '\n';
  f.close();
  need(bool(f), "metadata write failed");
  put(scratch, dest, fd);
}
J read_json(const fs::path &p, std::uintmax_t limit) {
  regular(p);
  need(fs::file_size(p) <= limit, "JSON size budget exceeded");
  std::ifstream f(p, std::ios::binary);
  need(bool(f), "cannot read JSON");
  std::string s((std::istreambuf_iterator<char>(f)), {});
  need(s.size() <= limit, "JSON grew past budget");
  return J::parse(s, [](int depth, J::parse_event_t, J &) {
    need(depth <= 40, "nested JSON limit exceeded");
    return true;
  });
}
// Capture source bytes into a private immutable-by-contract snapshot once per
// invocation. The same bytes are hashed; no mtime or path-only identity.
J digest_file(const fs::path &p, std::uintmax_t limit,
              const fs::path &copy = {}) {
  regular(p);
  need(fs::file_size(p) <= limit, "file exceeds input/output digest budget");
  FD f(open(p.c_str(), O_RDONLY | O_NOFOLLOW));
  std::ofstream out;
  if (!copy.empty()) {
    fs::create_directories(copy.parent_path());
    need(!present(copy), "snapshot input filename collision");
    out.open(copy, std::ios::binary);
    need(bool(out), "cannot snapshot file");
  }
  detail::Sha256 h;
  std::array<std::uint8_t, 65536> buf{};
  std::uint64_t total = 0;
  while (true) {
    auto n = ::read(f.fd, buf.data(), buf.size());
    need(n >= 0, "cannot read file");
    if (!n)
      break;
    total += n;
    need(total <= limit, "file grew past budget");
    h.update(std::span<const std::uint8_t>(buf.data(), n));
    if (!copy.empty())
      out.write(reinterpret_cast<const char *>(buf.data()), n);
  }
  if (!copy.empty()) {
    out.close();
    need(bool(out), "cannot write input snapshot");
  }
  return {{"sha256", h.hex_digest()}, {"bytes", total}};
}
struct Profile {
  std::string backend;
  unsigned spp, bounces;
  bool gpu;
};
Profile profile(const std::string &n) {
  if (n == "cpu-draft")
    return {"cpu-raster", 1, 1, false};
  if (n == "cpu-quality")
    return {"cpu-path", 16, 4, false};
  if (n == "cuda-draft")
    return {"cuda-raster", 1, 1, true};
  if (n == "cuda-quality")
    return {"cuda-path", 16, 4, true};
  throw std::runtime_error("shot sequence: unsupported profile '" + n +
                           "' (no implicit fallback)");
}
struct Config {
  std::string logical_source, logical_timeline, profile_name;
  unsigned width{640}, height{360}, begin{}, end{}, chunk{24}, vram{1536},
      seed{42};
  bool has_end{};
};
unsigned number(const J &j, const char *key, unsigned d, unsigned low,
                unsigned hi) {
  if (!j.contains(key))
    return d;
  auto &x = j.at(key);
  need(x.is_number_integer(), "expected integer: " + std::string(key));
  if (x.is_number_unsigned()) {
    auto u = x.get<std::uint64_t>();
    need(u >= low && u <= hi, "range violation: " + std::string(key));
    return static_cast<unsigned>(u);
  }
  auto v = x.get<std::int64_t>();
  need(v >= low && v <= hi, "range violation: " + std::string(key));
  return static_cast<unsigned>(v);
}
Config parse(const J &j, bool stage) {
  need(j.is_object(), "shot manifest must be an object");
  std::set<std::string> keys = {
      "source",      "timeline",  "profile",    "width",           "height",
      "start_frame", "end_frame", "chunk_size", "vram_budget_mib", "seed"};
  keys.insert(stage ? "output" : "schema");
  if (stage)
    keys.insert("textures");
  for (auto it = j.begin(); it != j.end(); ++it)
    need(keys.contains(it.key()), "unsupported field: " + it.key());
  if (!stage)
    need(j.at("schema") == "meshyni.shot.v1", "unsupported shot schema");
  Config c;
  c.logical_source = j.at("source").get<std::string>();
  c.logical_timeline = j.at("timeline").get<std::string>();
  c.profile_name = j.value("profile", "cpu-draft");
  c.width = number(j, "width", 640, 1, 2048);
  c.height = number(j, "height", 360, 1, 2048);
  c.begin = number(j, "start_frame", 0, 0, 3599);
  c.has_end = j.contains("end_frame");
  c.end = number(j, "end_frame", 0, 1, 3600);
  c.chunk = number(j, "chunk_size", 24, 1, 96);
  c.vram = number(j, "vram_budget_mib", 1536, 0, 4608);
  c.seed = number(j, "seed", 42, 0, std::numeric_limits<unsigned>::max());
  auto q = profile(c.profile_name);
  auto pixels = std::uint64_t(c.width) * c.height;
  need(pixels <= 2097152 && pixels * q.spp * q.bounces <= 128000000,
       "per-frame work budget exceeded");
  if (q.gpu)
    need(std::uint64_t(c.vram) * MiB >= kGpuBuffers,
         "CUDA needs >=512 MiB explicit-buffer budget (driver/context overhead "
         "additional)");
  if (c.has_end)
    need(c.end > c.begin, "empty or reverse range");
  if (stage) {
    need(c.has_end && c.end - c.begin <= 96,
         "workflow range must explicitly contain 1..96 frames");
    need(pixels * (c.end - c.begin) * q.spp * q.bounces <= kInvocationWork,
         "workflow range exceeds work budget; split into smaller stages");
    need((pixels * 3 + 4096) * (c.end - c.begin) + 2 * MiB <= 1024 * MiB,
         "workflow bundle size exceeds 1 GiB");
  }
  return c;
}
fs::path output_dir(const fs::path &root, const fs::path &out) {
  need(!out.empty(), "output directory required");
  auto p = out.is_absolute() ? out : root / out;
  auto normal = p.lexically_normal();
  need(contained(root, normal) && normal != root,
       "output directory must be below project root");
  auto dir = root;
  for (auto it =
           std::next(normal.begin(), std::distance(root.begin(), root.end()));
       it != normal.end(); ++it) {
    dir /= *it;
    if (dir != normal)
      need(fs::is_directory(fs::symlink_status(dir)),
           "missing or symlink output parent");
    else if (!present(dir))
      need(fs::create_directory(dir), "output creation failed");
  }
  need(fs::is_directory(fs::symlink_status(normal)),
       "output must be a real directory");
  return normal;
}
std::string stem(unsigned i) {
  std::ostringstream o;
  o << "f" << std::setfill('0') << std::setw(6) << i;
  return o.str();
}
std::string json_hash(const J &j) {
  detail::Sha256 h;
  h.update(j.dump());
  return h.hex_digest();
}
J verify_image(const fs::path &p, const Config &c) {
  const auto header = "P6\n" + std::to_string(c.width) + " " +
                      std::to_string(c.height) + "\n255\n";
  const auto bytes = header.size() + std::uint64_t(c.width) * c.height * 3;
  regular(p);
  need(fs::file_size(p) == bytes, "invalid native frame length");
  std::ifstream f(p, std::ios::binary);
  std::string got(header.size(), '\0');
  f.read(got.data(), got.size());
  need(got == header, "invalid native frame header");
  auto d = digest_file(p, bytes);
  need(d.at("bytes") == bytes, "incomplete native frame");
  return d;
}
struct SourceFiles {
  fs::path source, timeline;
  bool workflow{};
  std::map<std::string, fs::path> declared_textures;
};
Result perform(const Config &input_config, const SourceFiles &source,
               const fs::path &dir, unsigned maxnew,
               const std::function<bool()> &stop) {
  need(maxnew <= 96, "max_new_frames must be 0..96");
  Config c = input_config;
  const auto p = profile(c.profile_name);
  FD lock(open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW));
  need(flock(lock.fd, LOCK_EX | LOCK_NB) == 0,
       "another invocation holds output lock");
  auto manifest = dir / "shot.json";
  bool resume = present(manifest);
  need(!contained(dir, source.source) && !contained(dir, source.timeline),
       "cannot place inputs inside shot output");
  // Any unmanaged path is a blocker. Interrupted private scratch directories
  // are preserved, never mistaken for committed frames; explicit clean-up/new
  // dir.
  std::set<std::string> abandoned;
  for (auto &e : fs::directory_iterator(dir)) {
    auto n = e.path().filename().string();
    // SIGKILL/power failure may leave a scratch directory with no receipts.
    // Never delete it automatically. Its bytes cannot enter a resumed render.
    if (fs::is_directory(e.symlink_status()) &&
        n.starts_with(".meshyni-shot-") && n.size() == 20 &&
        std::all_of(n.begin() + 14, n.end(),
                    [](unsigned char ch) { return std::isalnum(ch); })) {
      abandoned.insert(n);
      continue;
    }
    if (!resume)
      need(false, "unmanaged output directory is not empty");
    need(fs::is_regular_file(e.symlink_status()),
         "unexpected non-file in managed output");
    need(n == "shot.json" ||
             ((n.size() == 11 || n.size() == 12) && n[0] == 'f' &&
              std::all_of(
                  n.begin() + 1, n.begin() + 7,
                  [](unsigned char ch) { return ch >= '0' && ch <= '9'; }) &&
              (n.substr(7) == ".json" || n.substr(7) == ".ppm")),
         "unexpected output entry");
  }
  Scratch scratch(dir);
  auto sp = scratch.dir / "asset" / source.source.filename(),
       tp = scratch.dir / "timeline" / source.timeline.filename();
  J sources = {{"source", digest_file(source.source, 256 * MiB, sp)},
               {"timeline", digest_file(source.timeline, 2 * MiB, tp)}};
  J textures = J::object();
  std::set<std::string> used;
  std::uint64_t dep_bytes = 0;
  auto project =
      shot_timeline::load_project(sp, tp, [&](const std::string &name) {
        auto rel = safe_relative(fs::path(name));
        auto dest = sp.parent_path() / rel;
        if (textures.contains(name))
          return dest;
        need(textures.size() < 128, "texture count budget");
        fs::path original;
        if (source.workflow) {
          bool run = c.logical_source.starts_with("@run:");
          auto parent =
              fs::path(run ? c.logical_source.substr(5) : c.logical_source)
                  .parent_path();
          auto logical = (run ? "@run:" : "") + (parent / rel).generic_string();
          need(source.declared_textures.contains(logical),
               "undeclared texture dependency: " + logical);
          used.insert(logical);
          original = source.declared_textures.at(logical);
        } else
          original = input(source.source.parent_path(), rel);
        need(!contained(dir, original), "texture cannot reside inside output");
        auto d = digest_file(original, 128 * MiB, dest);
        dep_bytes += d.at("bytes").get<std::uint64_t>();
        need(dep_bytes <= 512 * MiB,
             "texture snapshot storage budget exceeded");
        textures[name] = std::move(d);
        return dest;
      });
  need(!source.workflow || used.size() == source.declared_textures.size(),
       "unused declared texture dependency");
  sources["textures"] = textures;
  if (!c.has_end)
    c.end = project.timeline.frames;
  need(c.begin < c.end && c.end <= project.timeline.frames && c.end <= 3600,
       "frame range exceeds timeline");
  auto total = c.end - c.begin;
  auto pixels = std::uint64_t(c.width) * c.height;
  need(pixels * 3 * total <= 64ull * 1024 * MiB, "shot storage exceeds 64 GiB");
  const auto work = pixels * p.spp * p.bounces;
  const auto allowance =
      std::min({maxnew, c.chunk,
                static_cast<unsigned>(
                    std::min<std::uint64_t>(96, kInvocationWork / work))});
  J spec = {{"schema", "meshyni.shot_sequence.v1"},
            {"engine_version", std::string(meshyni::version())},
            {"revision", 1},
            {"source", c.logical_source},
            {"timeline", c.logical_timeline},
            {"input_hashes", sources},
            {"profile", c.profile_name},
            {"backend", p.backend},
            {"spp", p.spp},
            {"bounces", p.backend.ends_with("-raster") ? 0u : p.bounces},
            {"seed", c.seed},
            {"width", c.width},
            {"height", c.height},
            {"fps", project.timeline.fps},
            {"start_frame", c.begin},
            {"end_frame", c.end},
            {"chunk_size", c.chunk},
            {"vram_budget_mib", c.vram},
            {"format", "P6 RGB8 native"},
            {"upscaled", false}};
  if (resume)
    need(read_json(manifest, 3 * MiB) == spec,
         "plan or input digest differs; preserve output, start new directory");
  else
    put_json(scratch.dir / "manifest.tmp", manifest, spec, lock.fd);
  Result result{0, 0, total, c.begin, false};
  std::set<std::string> expected = abandoned;
  expected.insert("shot.json");
  // First validate the ENTIRE existing completed prefix; no output changes
  // until any corrupt checkpoint/future gap/source mismatch is rejected.
  bool gap = false;
  unsigned next = c.end;
  for (unsigned i = c.begin; i < c.end; ++i) {
    auto base = stem(i);
    auto image = dir / (base + ".ppm"), meta = dir / (base + ".json");
    if (present(meta)) {
      need(!gap, "committed receipt after missing frame");
      need(present(image), "receipt without frame");
      auto m = read_json(meta, 64 * 1024);
      auto mh = m.at("receipt_sha256").get<std::string>();
      m.erase("receipt_sha256");
      need(json_hash(m) == mh, "receipt checksum mismatch");
      J fixed = {{"frame", i},
                 {"pts", i},
                 {"time_base_den", project.timeline.fps},
                 {"time_base_num", 1},
                 {"file", image.filename().string()},
                 {"backend", p.backend}};
      need(m.at("spec") == fixed && m.at("image") == verify_image(image, c),
           "frame receipt or SHA256 mismatch");
      expected.insert(base + ".ppm");
      expected.insert(base + ".json");
      result.reused++;
    } else {
      if (!gap) {
        next = i;
        gap = true;
        if (present(image)) {
          regular(image);
          expected.insert(base + ".ppm");
        }
      } else
        need(!present(image), "orphan frame after first gap");
    }
  }
  for (auto &e : fs::directory_iterator(dir))
    if (e.path() != scratch.dir)
      need(expected.contains(e.path().filename().string()),
           "unexpected/out-of-range frame path");
  result.next_frame = next;
  rt::RasterCudaSession ras;
  rt::CudaTraceSession trace;
  bool pinned = false;
  for (unsigned i = next; i < c.end && result.rendered < allowance; ++i) {
    if (stop && stop())
      break;
    auto sc = shot_timeline::evaluate_frame(project, i);
    auto base = stem(i);
    auto img = dir / (base + ".ppm"), receipt = dir / (base + ".json"),
         raw = scratch.dir / "frame.ppm";
    need(fs::space(dir).available >= pixels * 6 + 65536,
         "insufficient output storage");
    std::uint64_t resident = 0, uploads = 0;
    if (p.backend == "cpu-raster")
      render_ppm(sc, raw, {c.width, c.height});
    else {
      rt::TraceSettings s{c.width, c.height, p.spp, p.bounces, c.seed, 2, 0};
      rt::TraceResult r;
      if (p.backend == "cuda-raster") {
        rt::RasterCacheStats stats;
        if (!pinned) {
          ras.pin_textures(sc, project.asset_root);
          pinned = true;
        }
        r = ras.render_pinned(sc, {c.width, c.height, p.spp, true}, &stats);
        resident = stats.resident_device_bytes;
        uploads = stats.uploaded_scene_bytes;
        need(r.backend == "cuda-raster", "backend mismatch");
      } else if (p.backend == "cuda-path") {
        rt::TraceCacheStats stats;
        r = rt::render_pathtrace_cached(trace, sc, project.asset_root, s,
                                        &stats);
        resident = stats.resident_device_bytes;
        uploads = stats.uploaded_scene_bytes;
        need(r.backend == "cuda", "backend mismatch");
      } else {
        r = rt::render_pathtrace(sc, project.asset_root, s, "cpu");
        need(r.backend == "cpu", "backend mismatch");
      }
      need(!p.gpu || resident <= std::uint64_t(c.vram) * MiB,
           "native GPU explicit-buffer budget exceeded");
      rt::write_trace_image(raw, r, c.width, c.height, 0);
    }
    auto hash = verify_image(raw, c);
    // Handle interruption exactly between image publish and receipt publish:
    // require a fresh deterministic rerender with an identical SHA256.
    if (present(img)) {
      need(verify_image(img, c) == hash,
           "orphan frame corrupt or nonreproducible");
      fs::remove(raw);
    } else
      put(raw, img, lock.fd);
    J fixed = {{"frame", i},
               {"pts", i},
               {"time_base_den", project.timeline.fps},
               {"time_base_num", 1},
               {"file", img.filename().string()},
               {"backend", p.backend}};
    J rec = {{"spec", fixed},
             {"image", hash},
             {"resident_buffer_bytes", resident},
             {"uploaded_scene_bytes", uploads},
             {"pinned_texture_snapshot", pinned}};
    rec["receipt_sha256"] = json_hash(rec);
    put_json(scratch.dir / "receipt.tmp", receipt, rec, lock.fd);
    ++result.rendered;
    result.next_frame = i + 1;
  }
  result.complete = result.next_frame == c.end;
  return result;
}
J as_json(const Result &r) {
  return {{"rendered", r.rendered},
          {"reused", r.reused},
          {"total_frames", r.total_frames},
          {"next_frame", r.next_frame},
          {"complete", r.complete}};
}
volatile std::sig_atomic_t cancelled = 0;
void interrupt(int) { cancelled = 1; }
} // namespace
Result run(const fs::path &root_arg, const fs::path &mf, const fs::path &output,
           unsigned maxnew, const std::function<bool()> &stop) {
  auto root = fs::canonical(root_arg);
  need(fs::is_directory(root), "bad asset root");
  auto manifest = input(root, mf);
  auto c = parse(read_json(manifest, 64 * 1024), false);
  auto s = input(root, c.logical_source), t = input(root, c.logical_timeline);
  return perform(c, {s, t, false}, output_dir(root, output), maxnew, stop);
}
int cli(const std::vector<std::string> &a) {
  need(a.size() == 3 || a.size() == 4,
       "usage: shot-sequence ASSET_ROOT OUTPUT_DIR MANIFEST.shot.json "
       "[--max-new=N]");
  unsigned cap = 96;
  if (a.size() == 4) {
    need(a[3].starts_with("--max-new="), "unsupported option");
    auto s = a[3].substr(10);
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), cap);
    need(e == std::errc{} && p == s.data() + s.size(), "invalid max-new");
  }
  cancelled = 0;
  auto before = std::signal(SIGINT, interrupt);
  struct Restore {
    decltype(before) old;
    ~Restore() { std::signal(SIGINT, old); }
  } restore{before};
  auto r = run(a[0], a[2], a[1], cap, []() { return cancelled != 0; });
  std::cout << as_json(r).dump() << '\n';
  return cancelled ? 130 : 0;
}
void register_sequence_operations(workflow::CapabilityRegistry &registry) {
  using namespace meshyni::workflow;
  OperationDescriptor d;
  d.id = "shot.render_sequence";
  d.track_phase = "3.8F";
  d.summary = "Render an explicitly bounded timeline range at native size into "
              "a transactional lossless frame bundle";
  d.permission = PermissionLevel::Render;
  d.status = SupportStatus::Supported;
  d.backends = {"cpu", "cuda"};
  d.input_roles = {"source", "timeline", "textures"};
  d.output_roles = {"output"};
  d.cli_equivalents = {"meshyni shot-sequence"};
  d.sdk_equivalents = {"workflow_execute"};
  d.mcp_equivalents = {"workflow_execute"};
  d.limits = {
      "Workflow range <=96 frames and 256M pixel-sample-bounces, flat "
      "bundle <=1GiB; standalone resumes ranges <=3600 frames",
      "All referenced source-relative textures must be declared exactly; "
      "bounded private snapshots are SHA256 verified",
      "GPU explicit-buffer budget >=512MiB; native driver and desktop "
      "overhead additional"};
  d.approximations = {
      "cpu-draft is native simple raster; cuda-draft is native CUDA raster; "
      "quality profiles use 16 spp 4-bounce path tracing (not denoised)",
      "No video/audio encoder, frame interpolation or silent fallback"};
  auto field = [](std::string n, std::string type, bool req, std::string desc,
                  std::string def = {}, std::string bounds = {}) {
    return ParamFieldSpec{std::move(n),    std::move(type), req,
                          std::move(desc), std::move(def),  std::move(bounds)};
  };
  d.params = {
      field("source", "path", true, "native scene or supported rigged GLB"),
      field("timeline", "path", true, "shot timeline manifest"),
      field("textures", "array", false,
            "exact source-relative texture input paths", "[]",
            R"({"maxItems":128})"),
      field("output", "directory", true, "new managed directory"),
      field(
          "profile", "enum", false, "native quality profile", "\"cpu-draft\"",
          R"({"enum":["cpu-draft","cpu-quality","cuda-draft","cuda-quality"]})"),
      field("width", "integer", false, "native width", "640",
            R"({"minimum":1,"maximum":2048})"),
      field("height", "integer", false, "native height", "360",
            R"({"minimum":1,"maximum":2048})"),
      field("start_frame", "integer", false, "inclusive frame", "0",
            R"({"minimum":0,"maximum":3599})"),
      field("end_frame", "integer", true, "exclusive frame", "",
            R"({"minimum":1,"maximum":3600})"),
      field("chunk_size", "integer", false,
            "maximum new frames per internal chunk", "24",
            R"({"minimum":1,"maximum":96})"),
      field("seed", "integer", false, "deterministic sampling seed", "42",
            R"({"minimum":0,"maximum":4294967295})"),
      field("vram_budget_mib", "integer", false, "native buffer cap", "1536",
            R"({"minimum":0,"maximum":4608})")};
  registry.register_operation(
      {std::move(d),
       [](const J &j, const fs::path &,
          const std::map<std::string, std::uint64_t> &known) {
         auto c = parse(j, true);
         auto p = profile(c.profile_name);
         auto n = c.end - c.begin;
         auto pixels = std::uint64_t(c.width) * c.height;
         ResourceEstimate r;
         r.estimated_output_bytes_min = pixels * 3 * n;
         r.estimated_output_bytes_max = (pixels * 3 + 4096) * n + 2 * MiB;
         r.output_size_confidence = "bounded_upper_estimate";
         r.gpu_required = p.gpu;
         r.estimated_vram_bytes = p.gpu ? kGpuBuffers : 0;
         r.estimated_ram_bytes = 1024 * MiB;
         for (auto &[_, x] : known)
           r.estimated_ram_bytes += x * 2;
         r.estimated_seconds_min = .002 * n;
         r.estimated_seconds_max =
             double(pixels * n * p.spp * p.bounces) / 100000. + n * 0.1;
         r.time_basis = "conservative_pixel_work_heuristic_not_benchmark";
         return r;
       },
       [](const J &j, const StageContext &ctx) {
         auto c = parse(j, true);
         auto p = profile(c.profile_name);
         need(!p.gpu || ctx.allow_cuda, "CUDA permission missing");
         auto source = ctx.resolve_input(c.logical_source),
              timeline = ctx.resolve_input(c.logical_timeline);
         auto rel = j.at("output").get<std::string>();
         auto dir = fs::canonical(ctx.register_output_dir(rel));
         std::map<std::string, fs::path> deps;
         if (j.contains("textures")) {
           need(j.at("textures").is_array() && j.at("textures").size() <= 128,
                "invalid declared texture list");
           for (const auto &x : j.at("textures")) {
             auto path = x.get<std::string>();
             need(deps.emplace(path, fs::canonical(ctx.resolve_input(path)))
                      .second,
                  "duplicate declared texture dependency");
           }
         }
         Result r;
         unsigned rendered = 0;
         do {
           r = perform(
               c, {fs::canonical(source), fs::canonical(timeline), true, deps},
               dir, 96, ctx.should_cancel);
           rendered += r.rendered;
           if (!r.complete &&
               ((ctx.should_cancel && ctx.should_cancel()) || r.rendered == 0))
             throw WorkflowIssue(
                 "cancelled",
                 "shot stage did not complete; no incomplete result published");
         } while (!r.complete);
         r.rendered = rendered;
         r.reused = 0;
         return ExtensionResult{{rel}, as_json(r).dump(), {}};
       }});
}
} // namespace meshyni::shot_sequence
