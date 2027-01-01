#include "meshyni/workflow.hpp"
#include "meshyni/character_workflow.hpp"
#include "meshyni/shot_timeline.hpp"
#include "meshyni/shot_sequence.hpp"
#include "meshyni/agent_scene.hpp"
#include "meshyni/core.hpp"
#include "meshyni/denoise_cuda.hpp"
#include "meshyni/face_anatomy.hpp"
#include "meshyni/facial_pose.hpp"
#include "meshyni/geometry.hpp"
#include "meshyni/gltf.hpp"
#include "meshyni/groom.hpp"
#include "meshyni/obj.hpp"
#include "meshyni/pathtrace.hpp"
#include "meshyni/physics.hpp"
#include "meshyni/progressive.hpp"
#include "meshyni/raster.hpp"
#include "meshyni/render.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/scene.hpp"
#include "meshyni/scene_io.hpp"
#include "meshyni/sequence.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/syscall.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace meshyni::workflow {
namespace {
namespace fs = std::filesystem;
using J = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kMaxSpecBytes = 262144;
constexpr std::size_t kMaxBatchBytes = 65536;
constexpr std::size_t kMaxInputBytes = 256ULL << 20;
constexpr std::size_t kMaxSceneBytes = 32ULL << 20;
constexpr std::size_t kMaxStages = 64;
constexpr std::uint64_t kGpuTargetVramMiB = 6144;
constexpr std::uint64_t kGpuHeadroomMiB = 1536;
constexpr std::uint64_t kGpuBudgetCapMiB = kGpuTargetVramMiB - kGpuHeadroomMiB; // 4608 MiB
constexpr std::uint64_t kMaxTracePixels = 2097152ULL;
constexpr std::uint64_t kMaxTraceWork = 128000000ULL;
constexpr std::uint64_t kMaxSequenceWork = 16000000ULL;

[[noreturn]] void fail_issue(std::string code, std::string msg, std::string stage = {},
                             std::string remediation = {}, std::string details = "{}") {
    throw WorkflowIssue(std::move(code), std::move(msg), std::move(stage),
                        std::move(remediation), std::move(details));
}

// Pure C++20 FIPS 180-4 SHA-256 for deterministic plan, checkpoint, and lineage identities.
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(std::span<const std::uint8_t> data) {
        total_bytes_ += data.size();
        std::size_t pos = 0;
        if (buf_len_ > 0) {
            const std::size_t take = std::min(64 - buf_len_, data.size());
            std::memcpy(buf_.data() + buf_len_, data.data(), take);
            buf_len_ += take;
            pos += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (pos + 64 <= data.size()) {
            compress(data.data() + pos);
            pos += 64;
        }
        if (pos < data.size()) {
            buf_len_ = data.size() - pos;
            std::memcpy(buf_.data(), data.data() + pos, buf_len_);
        }
    }

    void update(std::string_view text) {
        update(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    }

    std::string hex_digest() {
        const std::uint64_t total_bits = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_.data() + buf_len_, 0, 64 - buf_len_);
            compress(buf_.data());
            buf_len_ = 0;
        }
        std::memset(buf_.data() + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + static_cast<std::size_t>(i)] =
                static_cast<std::uint8_t>((total_bits >> ((7 - i) * 8)) & 0xffu);
        }
        compress(buf_.data());
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (std::uint32_t w : state_) oss << std::setw(8) << w;
        return oss.str();
    }

private:
    void compress(const std::uint8_t* block) {
        static constexpr std::array<std::uint32_t, 64> K = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            const std::size_t b = i * 4;
            w[i] = (static_cast<std::uint32_t>(block[b]) << 24) |
                   (static_cast<std::uint32_t>(block[b + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[b + 2]) << 8) |
                   static_cast<std::uint32_t>(block[b + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = state_;
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + s1 + ch + K[i] + w[i];
            const std::uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{};
    std::uint64_t total_bytes_{0};
    std::array<std::uint8_t, 64> buf_{};
    std::size_t buf_len_{0};
};

std::string sha256_string(std::string_view text) {
    Sha256 hasher;
    hasher.update(text);
    return hasher.hex_digest();
}

std::string extension_lower(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return ext;
}

std::vector<std::string> split_relative_segments(std::string_view rel, const std::string& stage_id = {}) {
    if (rel.empty() || rel.size() > 1024 || rel.front() == '-')
        fail_issue("path_error", "Expected a non-empty project-relative path.", stage_id);
    for (unsigned char c : rel) {
        if (c < 32 || c == 127 || c == '\\' || c == ':')
            fail_issue("path_error", "Path contains forbidden characters or drive/URI prefix.", stage_id);
    }
    if (rel.front() == '/')
        fail_issue("path_error", "Absolute paths are not allowed.", stage_id);
    std::vector<std::string> segs;
    std::size_t pos = 0;
    while (pos <= rel.size()) {
        const std::size_t slash = rel.find('/', pos);
        const std::string_view seg = (slash == std::string_view::npos)
                                         ? rel.substr(pos)
                                         : rel.substr(pos, slash - pos);
        if (seg.empty() || seg == "." || seg == ".." || seg.size() > 255)
            fail_issue("path_error", "Path cannot contain empty, '.', or '..' components.", stage_id);
        segs.emplace_back(seg);
        if (slash == std::string_view::npos) break;
        pos = slash + 1;
    }
    if (segs.size() > 64)
        fail_issue("path_error", "Path depth exceeds 64 components.", stage_id);
    return segs;
}

bool valid_stage_id(std::string_view id) {
    if (id.empty() || id.size() > 64) return false;
    for (unsigned char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool valid_printable_label(std::string_view text, std::size_t max_len) {
    if (text.empty() || text.size() > max_len) return false;
    for (unsigned char c : text) {
        if (c < 32 || c == 127) return false;
    }
    return true;
}

struct StageRef { std::string stage, role; };
std::optional<StageRef> parse_stage_ref(std::string_view val) {
    constexpr std::string_view prefix = "@stage:";
    if (!val.starts_with(prefix)) return std::nullopt;
    const auto rest = val.substr(prefix.size());
    const auto dot = rest.rfind('.');
    if (dot == std::string_view::npos) return std::nullopt;
    auto stage = rest.substr(0, dot), role = rest.substr(dot+1);
    if (!valid_stage_id(stage) || role.empty() || role.size() > 64) return std::nullopt;
    for (unsigned char c : role)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_')) return std::nullopt;
    return StageRef{std::string(stage), std::string(role)};
}

bool directory_role(const OperationDescriptor& desc, std::string_view role) {
    for (const auto& pf : desc.params)
        if (pf.name == role) return pf.type == "directory";
    return false;
}

std::optional<std::string> parse_run_artifact_rel(std::string_view val, const std::string& stage_id = {}) {
    constexpr std::string_view prefix = "@run:";
    if (!val.starts_with(prefix)) return std::nullopt;
    const std::string_view sub = val.substr(prefix.size());
    (void)split_relative_segments(sub, stage_id);
    return std::string(sub);
}

std::string resolve_run_output_rel(const std::string& run_dir_rel, const std::string& declared_output) {
    if (auto sub = parse_run_artifact_rel(declared_output)) {
        return run_dir_rel + "/artifacts/" + *sub;
    }
    return declared_output;
}

J parse_bounded_json(std::string_view bytes, std::size_t max_bytes, std::size_t max_string_len,
                     const std::string& label, std::size_t max_events = 64000) {
    if (bytes.empty() || bytes.size() > max_bytes)
        fail_issue("limit_exceeded", label + " size outside bounded JSON limit");
    if (bytes.find('\0') != std::string_view::npos)
        fail_issue("invalid_request", label + " contains raw NUL byte");
    std::array<std::unordered_set<std::string>, 36> keys{};
    std::size_t events = 0;
    auto guard = [&](int d, J::parse_event_t e, J& v) {
        if (d < 0 || d > 30 || ++events > max_events)
            fail_issue("limit_exceeded", label + " exceeds JSON depth/token budget");
        if (e == J::parse_event_t::object_start) keys[static_cast<std::size_t>(d + 1)].clear();
        if (e == J::parse_event_t::key) {
            const auto& k = v.get_ref<const std::string&>();
            if (k.size() > 64 || !keys[static_cast<std::size_t>(d)].insert(k).second)
                fail_issue("invalid_request", label + " contains overlong or duplicate field: " + k.substr(0, 64));
        }
        if (e == J::parse_event_t::value && v.is_string() &&
            v.get_ref<const std::string&>().size() > max_string_len) {
            fail_issue("limit_exceeded", label + " contains string exceeding size limit");
        }
        return true;
    };
    try {
        J parsed = J::parse(bytes.begin(), bytes.end(), guard);
        std::function<void(const J&)> check_finite = [&](const J& node) {
            if (node.is_number_float()) {
                if (!std::isfinite(node.get<double>()))
                    fail_issue("invalid_request", label + " contains non-finite number");
            } else if (node.is_array()) {
                for (const auto& item : node) check_finite(item);
            } else if (node.is_object()) {
                for (auto it = node.begin(); it != node.end(); ++it) check_finite(it.value());
            }
        };
        check_finite(parsed);
        return parsed;
    } catch (const WorkflowIssue&) {
        throw;
    } catch (const J::exception& e) {
        fail_issue("invalid_request", label + " is malformed JSON: " + e.what());
    }
}

void fit_camera_default(Scene& scene) {
    if (scene.nodes.empty() || scene.meshes.empty()) return;
    bool has = false;
    for (const auto& n : scene.nodes) {
        if (!n.meshes.empty()) {
            has = true;
            break;
        }
    }
    if (!has) return;
    const Bounds bounds = scene_bounds(scene);
    const Vec3 center = bounds.min * 0.5 + bounds.max * 0.5;
    const Vec3 half_extent = bounds.max * 0.5 - bounds.min * 0.5;
    double radius = std::hypot(half_extent.x, half_extent.y, half_extent.z);
    if (!std::isfinite(radius)) throw std::runtime_error("Scene bounds too large for automatic camera");
    radius = std::max(radius, 0.05);
    Vec3 direction{3, 2, 4};
    direction = direction * (1.0 / std::sqrt(dot(direction, direction)));
    constexpr double pi = 3.14159265358979323846;
    scene.camera.target = center;
    scene.camera.position = center + direction * (radius / std::tan(45.0 * pi / 360.0) * 1.35 + radius);
    scene.camera.fov_y_degrees = 45.0;
}

Scene load_scene_or_asset(const fs::path& path) {
    const std::string ext = extension_lower(path);
    Scene scene;
    if (ext == ".obj") {
        scene = import_obj(path);
        for (auto& mesh : scene.meshes) {
            for (auto& v : mesh.vertices) v.uv.y = 1.0 - v.uv.y;
        }
        fit_camera_default(scene);
    } else if (ext == ".gltf" || ext == ".glb") {
        scene = import_gltf(path);
        fit_camera_default(scene);
    } else if (ext == ".json") {
        scene = load_scene(path);
    } else {
        throw std::runtime_error("Unsupported input extension (expected .obj, .gltf, .glb or .json)");
    }
    validate_scene(scene);
    return scene;
}

AnimatedAsset load_rig_asset(const fs::path& path) {
    const std::string ext = extension_lower(path);
    if (ext != ".gltf" && ext != ".glb")
        throw std::runtime_error("Rig input must be .gltf or .glb");
    auto asset = import_animated_gltf(path);
    validate_asset(asset);
    fit_camera_default(asset.scene);
    return asset;
}

std::size_t select_rig_clip(const AnimatedAsset& a, std::string_view s) {
    for (std::size_t i = 0; i < a.clips.size(); ++i) {
        if (a.clips[i].name == s) return i;
    }
    std::size_t i{};
    auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), i);
    if (err == std::errc{} && end == s.data() + s.size() && i < a.clips.size()) return i;
    throw std::runtime_error("Animation clip not found in asset");
}

void check_texture_root_preserved(const Scene& s, std::string_view input_rel,
                                  std::string_view output_rel, const std::string& stage_id) {
    if (input_rel == "@new") return;
    bool has_tex = false;
    for (const auto& m : s.materials) {
        if (!m.base_color_texture.empty() || !m.normal_texture.empty()) {
            has_tex = true;
            break;
        }
    }
    if (!has_tex) return;
    const bool in_run = input_rel.starts_with("@run:");
    const bool out_run = output_rel.starts_with("@run:");
    const fs::path in_parent = fs::path(in_run ? input_rel.substr(5) : input_rel).parent_path();
    const fs::path out_parent = fs::path(out_run ? output_rel.substr(5) : output_rel).parent_path();
    if (in_run != out_run || in_parent != out_parent) {
        fail_issue("asset_dependency",
                   "Textured scene edits/conversions must save beside their input directory to preserve relative texture paths.",
                   stage_id,
                   "Set output path in the same directory as input '" + std::string(input_rel) + "'.");
    }
}

J vec3_json(Vec3 v) { return {v.x, v.y, v.z}; }

void consume_scene_textures(const Scene& s, const std::string& logical_scene, const StageContext& ctx) {
    const bool run = logical_scene.starts_with("@run:");
    const fs::path parent = fs::path(run ? logical_scene.substr(5) : logical_scene).parent_path();
    std::set<std::string> textures;
    for (const auto& mat : s.materials) for (const auto* name : {&mat.base_color_texture,&mat.normal_texture}) {
        if (name->empty()) continue;
        // Import decoders can preserve an embedded marker. This workflow
        // handles explicit local file dependencies only, never a fake file.
        (void)split_relative_segments(*name);
        textures.insert(std::string(run ? "@run:" : "") + (parent / *name).generic_string());
    }
    for (const auto& path : textures) (void)ctx.resolve_input(path);
}

Vec3 parse_vec3(const J& j, const std::string& field, const std::string& stage_id) {
    if (!j.is_array() || j.size() != 3)
        fail_issue("invalid_params", field + " must be a 3-element numeric array.", stage_id);
    Vec3 v{};
    for (int i = 0; i < 3; ++i) {
        if (!j[static_cast<std::size_t>(i)].is_number())
            fail_issue("invalid_params", field + " elements must be finite numbers.", stage_id);
    }
    v.x = j[0].get<double>();
    v.y = j[1].get<double>();
    v.z = j[2].get<double>();
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
        fail_issue("invalid_params", field + " contains non-finite coordinate.", stage_id);
    return v;
}

#ifdef __linux__
struct FD {
    int n{-1};
    explicit FD(int fd = -1) : n(fd) {}
    ~FD() { if (n >= 0) ::close(n); }
    FD(const FD&) = delete;
    FD& operator=(const FD&) = delete;
    FD(FD&& o) noexcept : n(std::exchange(o.n, -1)) {}
    FD& operator=(FD&& o) noexcept {
        if (n >= 0) ::close(n);
        n = std::exchange(o.n, -1);
        return *this;
    }
};

std::string fdpath(int fd) { return "/proc/self/fd/" + std::to_string(fd); }

FD open_project_root(const fs::path& root, const std::string& stage_id = {}) {
    std::error_code ec;
    const auto st = fs::symlink_status(root, ec);
    if (ec || fs::is_symlink(st) || !fs::is_directory(st))
        fail_issue("path_error", "Project root must be an existing non-symlink directory.", stage_id);
    FD fd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (fd.n < 0) fail_issue("path_error", "Cannot open project root directory.", stage_id);
    return fd;
}

struct DirTarget {
    FD parent;
    std::string leaf;
};

DirTarget resolve_dir_target(int root_fd, std::string_view rel, bool create_missing_parents = false,
                             const std::string& stage_id = {}) {
    const auto segs = split_relative_segments(rel, stage_id);
    FD cur(::fcntl(root_fd, F_DUPFD_CLOEXEC, 0));
    if (cur.n < 0) fail_issue("io_error", "Cannot duplicate directory descriptor.", stage_id);
    for (std::size_t i = 0; i + 1 < segs.size(); ++i) {
        FD next(::openat(cur.n, segs[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (next.n < 0) {
            if (create_missing_parents && errno == ENOENT) {
                if (::mkdirat(cur.n, segs[i].c_str(), 0700) != 0 && errno != EEXIST)
                    fail_issue("io_error", "Cannot create parent directory: " + segs[i], stage_id);
                next = FD(::openat(cur.n, segs[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            }
            if (next.n < 0)
                fail_issue("path_error", "Parent directory missing or contains symbolic link: " + segs[i], stage_id);
        }
        cur = std::move(next);
    }
    return {std::move(cur), segs.back()};
}

FD open_existing_dir(int root_fd, std::string_view rel, const std::string& stage_id = {}) {
    const auto segs = split_relative_segments(rel, stage_id);
    FD cur(::fcntl(root_fd, F_DUPFD_CLOEXEC, 0));
    if (cur.n < 0) fail_issue("io_error", "Cannot duplicate directory descriptor.", stage_id);
    for (const auto& seg : segs) {
        FD next(::openat(cur.n, seg.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (next.n < 0)
            fail_issue("not_found", "Directory not found or symbolic link encountered: " + seg, stage_id);
        cur = std::move(next);
    }
    return cur;
}

bool path_exists_nofollow(int parent_fd, const std::string& leaf, bool* is_reg_out = nullptr,
                          std::uint64_t* size_out = nullptr) {
    struct stat st{};
    if (::fstatat(parent_fd, leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
        if (errno == ENOENT) return false;
        fail_issue("path_error", "Cannot inspect path '" + leaf + "' safely.");
    }
    if (is_reg_out) *is_reg_out = S_ISREG(st.st_mode);
    if (size_out && st.st_size >= 0) *size_out = static_cast<std::uint64_t>(st.st_size);
    return true;
}

FD open_regular_file(int root_fd, std::string_view rel, std::size_t max_bytes,
                       std::uint64_t* size_out = nullptr, const std::string& stage_id = {}) {
    auto target = resolve_dir_target(root_fd, rel, false, stage_id);
    FD fd(::openat(target.parent.n, target.leaf.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
    struct stat st{};
    if (fd.n < 0) {
        if (errno == ELOOP)
            fail_issue("path_error", "Input symbolic link blocked: " + std::string(rel), stage_id);
        fail_issue("not_found", "Input file missing or inaccessible: " + std::string(rel), stage_id);
    }
    if (::fstat(fd.n, &st) != 0)
        fail_issue("path_error", "Cannot inspect input file safely: " + std::string(rel), stage_id);
    if (!S_ISREG(st.st_mode))
        fail_issue("path_error", "Input must be a regular file (not link/dir): " + std::string(rel), stage_id);
    if (st.st_size < 0 || static_cast<std::uint64_t>(st.st_size) > max_bytes)
        fail_issue("limit_exceeded", "Input file exceeds byte limit: " + std::string(rel), stage_id);
    if (size_out) *size_out = static_cast<std::uint64_t>(st.st_size);
    return fd;
}

std::string read_fd_bytes(int fd, std::size_t max_bytes) {
    std::string out;
    std::array<char, 16384> buf{};
    for (;;) {
        const ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            fail_issue("io_error", "Failed reading file descriptor");
        }
        if (n == 0) break;
        if (static_cast<std::size_t>(n) > max_bytes - out.size())
            fail_issue("limit_exceeded", "File grew beyond read size cap");
        out.append(buf.data(), static_cast<std::size_t>(n));
    }
    return out;
}

std::pair<std::string, std::uint64_t> hash_fd_sha256(int fd, std::size_t max_bytes) {
    Sha256 hasher;
    std::uint64_t total = 0;
    std::array<std::uint8_t, 32768> buf{};
    for (;;) {
        const ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            fail_issue("io_error", "Failed reading file for SHA-256");
        }
        if (n == 0) break;
        total += static_cast<std::uint64_t>(n);
        if (total > max_bytes) fail_issue("limit_exceeded", "File exceeds hash size limit");
        hasher.update(std::span<const std::uint8_t>(buf.data(), static_cast<std::size_t>(n)));
    }
    return {hasher.hex_digest(), total};
}

std::pair<std::string, std::uint64_t> hash_regular_rel_sha256(int root_fd, std::string_view rel,
                                                              std::size_t max_bytes,
                                                              const std::string& stage_id = {}) {
    FD fd = open_regular_file(root_fd, rel, max_bytes, nullptr, stage_id);
    return hash_fd_sha256(fd.n, max_bytes);
}

// Directory outputs (the native sequence contract is a flat frame bundle) must
// be checked by content, not merely by the existence of their top-level path.
J flat_directory_inventory_fd(int dir_fd, const std::string& sid) {
    J entries = J::object();
    std::uint64_t total = 0;
    for (const auto& e : fs::directory_iterator(fdpath(dir_fd))) {
        if (entries.size() >= 4096) fail_issue("limit_exceeded", "Directory output has too many members.", sid);
        const std::string name = e.path().filename().string();
        (void)split_relative_segments(name, sid);
        const auto [digest, bytes] = hash_regular_rel_sha256(dir_fd, name, 1ULL << 30, sid);
        total += bytes;
        if (total > (1ULL << 30)) fail_issue("limit_exceeded", "Directory verification exceeds byte budget.", sid);
        entries[name] = {{"sha256", digest}, {"bytes", bytes}};
    }
    return entries;
}

J flat_directory_inventory(int root_fd, const std::string& rel, const std::string& sid) {
    FD dir = open_existing_dir(root_fd,rel,sid);
    return flat_directory_inventory_fd(dir.n,sid);
}

std::uint64_t inventory_bytes(const J& entries) {
    std::uint64_t total = 0;
    for (const auto& item : entries) total += item.at("bytes").get<std::uint64_t>();
    return total;
}

J directory_receipt_from_members(const std::string& rel, J inventory) {
    return {{"rel_path",rel}, {"kind","directory"}, {"sha256",sha256_string(inventory.dump())},
            {"bytes",inventory_bytes(inventory)}, {"members",std::move(inventory)}};
}
J directory_receipt(int root_fd, const std::string& rel, const std::string& sid) {
    return directory_receipt_from_members(rel,flat_directory_inventory(root_fd,rel,sid));
}


void verify_checkpoint_record(int root_fd, const std::string& run_dir, const J& cp, const J& stage,
                              const std::string& plan_id, const std::string& spec_sha) {
    const std::string sid = stage.at("id").get<std::string>();
    try {
        if (!valid_stage_id(sid) || cp.at("schema") != "meshyni.workflow_checkpoint.v1" ||
            cp.at("plan_id") != plan_id || cp.at("spec_sha256") != spec_sha ||
            cp.at("stage_id") != sid || cp.at("stage_spec_sha256") != stage.at("stage_spec_sha256") ||
            cp.at("op") != stage.at("op"))
            throw std::runtime_error("checkpoint identity differs from plan");
        std::set<std::string> inputs, outputs, seen_inputs, seen_outputs;
        for (const auto& i : stage.at("declared_inputs"))
            inputs.insert(resolve_run_output_rel(run_dir, i.get<std::string>()));
        std::set<std::string> dirs_in, dirs_out;
        for (const auto& i : stage.value("directory_inputs",J::array()))
            dirs_in.insert(resolve_run_output_rel(run_dir,i.get<std::string>()));
        for (const auto& o : stage.value("directory_outputs",J::array()))
            dirs_out.insert(o.get<std::string>());

        for (const auto& o : stage.at("declared_outputs")) outputs.insert(o.get<std::string>());
        for (const char* field : {"input_hashes", "output_files", "output_dirs"})
            if (!cp.at(field).is_array()) throw std::runtime_error("checkpoint record list is invalid");
        const auto verify_file = [&](const J& rec, const std::string& rel, std::size_t limit) {
            const auto [digest, bytes] = hash_regular_rel_sha256(root_fd, rel, limit, sid);
            if (digest != rec.at("sha256").get<std::string>() || bytes != rec.at("bytes").get<std::uint64_t>())
                throw std::runtime_error("file contents changed: " + rel);
        };
        for (const auto& rec : cp.at("input_hashes")) {
            const auto rel = rec.at("rel_path").get<std::string>();
            if (!inputs.contains(rel) || !seen_inputs.insert(rel).second)
                throw std::runtime_error("unexpected or duplicate checkpoint input");
            const bool is_dir = rec.value("kind","file") == "directory";
            if (is_dir != dirs_in.contains(rel)) throw std::runtime_error("checkpoint input kind differs from plan");
            if (is_dir) {
                if (directory_receipt(root_fd,rel,sid) != rec) throw std::runtime_error("directory input changed: " + rel);
            } else {
                verify_file(rec, rel, kMaxInputBytes);
            }
        }
        for (const char* field : {"output_files", "output_dirs"}) for (const auto& rec : cp.at(field)) {
            const auto logical = rec.at("logical_path").get<std::string>();
            const auto rel = rec.at("rel_path").get<std::string>();
            if (!outputs.contains(logical) || resolve_run_output_rel(run_dir, logical) != rel ||
                !seen_outputs.insert(logical).second) throw std::runtime_error("checkpoint output differs from plan");
            if (stage.contains("directory_outputs") && dirs_out.contains(logical) != (std::string_view(field) == "output_dirs"))
                throw std::runtime_error("checkpoint output kind differs from plan");
            if (std::string_view(field) == "output_files") {
                verify_file(rec, rel, 1ULL << 30);
            } else if (flat_directory_inventory(root_fd, rel, sid) != rec.at("members"))
                throw std::runtime_error("directory contents changed: " + rel);
        }
        if (inputs != seen_inputs || outputs != seen_outputs)
            throw std::runtime_error("checkpoint omits planned input or output");
    } catch (const std::exception& e) {
        fail_issue("checkpoint_mismatch", "Cannot reuse checkpoint '" + sid + "': " + e.what(), sid,
                   "Restore the original files and checkpoint or start a fresh run directory.");
    }
}

fs::path resolve_checked_input_path(int root_fd, const fs::path& canonical_root,
                                    std::string_view rel, std::size_t max_bytes,
                                    const std::string& stage_id = {}) {
    FD fd = open_regular_file(root_fd, rel, max_bytes, nullptr, stage_id);
    (void)fd;
    return canonical_root / fs::path(rel);
}

void write_atomic_replace_in_dir(int dir_fd, const std::string& leaf, std::string_view content) {
    std::string tmpl = fdpath(dir_fd) + "/.meshyni-wf-meta-XXXXXX";
    const int tfd = ::mkstemp(tmpl.data());
    if (tfd < 0) fail_issue("io_error", "Cannot create temporary metadata file");
    const std::string tmp_leaf = fs::path(tmpl).filename().native();
    struct TempGuard {
        int dir;
        std::string name;
        int fd;
        ~TempGuard() {
            if (fd >= 0) ::close(fd);
            if (!name.empty()) ::unlinkat(dir, name.c_str(), 0);
        }
    } guard{dir_fd, tmp_leaf, tfd};

    std::size_t off = 0;
    while (off < content.size()) {
        const ssize_t w = ::write(tfd, content.data() + off, content.size() - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            fail_issue("io_error", "Cannot write metadata temporary file");
        }
        off += static_cast<std::size_t>(w);
    }
    if (::fsync(tfd) != 0) fail_issue("io_error", "Cannot fsync metadata temporary file");
    ::close(std::exchange(guard.fd, -1));
    if (::renameat(dir_fd, tmp_leaf.c_str(), dir_fd, leaf.c_str()) != 0)
        fail_issue("io_error", "Cannot atomically publish metadata file: " + leaf);
    guard.name.clear();
    if (::fsync(dir_fd) != 0) fail_issue("io_error", "Cannot fsync metadata directory");
}

struct StagedOutputFile {
    std::string logical_output;
    std::string rel_output;
    FD target_parent;
    std::string target_leaf;
    FD stage_dir;
    std::string stage_dir_leaf;
    fs::path staged_path;
    bool published{false};

    StagedOutputFile(std::string logical, std::string rel, FD parent, std::string leaf,
                     FD staging, std::string staging_leaf, fs::path staged, bool was_published)
        : logical_output(std::move(logical)), rel_output(std::move(rel)),
          target_parent(std::move(parent)), target_leaf(std::move(leaf)),
          stage_dir(std::move(staging)), stage_dir_leaf(std::move(staging_leaf)),
          staged_path(std::move(staged)), published(was_published) {}
    ~StagedOutputFile() {
        if (!stage_dir_leaf.empty() && stage_dir.n >= 0 && target_parent.n >= 0) {
            // Unlink just our known staged file through the held directory FD. Never
            // remove_all a /proc/self/fd link or recurse into an unknown replacement.
            ::unlinkat(stage_dir.n, target_leaf.c_str(), 0);
            struct stat owned{}, named{};
            if (::fstat(stage_dir.n, &owned) == 0 &&
                ::fstatat(target_parent.n, stage_dir_leaf.c_str(), &named, AT_SYMLINK_NOFOLLOW) == 0 &&
                S_ISDIR(named.st_mode) && named.st_dev == owned.st_dev && named.st_ino == owned.st_ino)
                ::unlinkat(target_parent.n, stage_dir_leaf.c_str(), AT_REMOVEDIR);
        }
    }
    StagedOutputFile(const StagedOutputFile&) = delete;
    StagedOutputFile& operator=(const StagedOutputFile&) = delete;
    StagedOutputFile(StagedOutputFile&&) noexcept = default;
    StagedOutputFile& operator=(StagedOutputFile&&) noexcept = default;
};

StagedOutputFile create_staged_output(int root_fd, const std::string& logical_out,
                                      const std::string& resolved_rel_out,
                                      bool create_parents, const std::string& stage_id) {
    auto target = resolve_dir_target(root_fd, resolved_rel_out, create_parents, stage_id);
    if (path_exists_nofollow(target.parent.n, target.leaf)) {
        fail_issue("already_exists",
                   "Output already exists; choose a new path (no-clobber): " + resolved_rel_out,
                   stage_id, "Choose a new output filename or use @run:<file> inside a fresh run directory.");
    }
    std::string tmpl = fdpath(target.parent.n) + "/.meshyni-wf-stage-XXXXXX";
    if (!::mkdtemp(tmpl.data()))
        fail_issue("io_error", "Cannot create private staging directory for output: " + resolved_rel_out, stage_id);
    const std::string sname = fs::path(tmpl).filename().native();
    FD sfd(::openat(target.parent.n, sname.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (sfd.n < 0) {
        ::unlinkat(target.parent.n, sname.c_str(), AT_REMOVEDIR);
        fail_issue("io_error", "Cannot open staging directory.", stage_id);
    }
    const fs::path real_stage = fs::path(fdpath(sfd.n)) / target.leaf;
    return {logical_out, resolved_rel_out, std::move(target.parent), std::move(target.leaf),
            std::move(sfd), sname, real_stage, false};
}

bool same_named_dir(int parent, const std::string& name, int held) {
    struct stat a{}, b{};
    return ::fstat(held, &a) == 0 &&
           ::fstatat(parent, name.c_str(), &b, AT_SYMLINK_NOFOLLOW) == 0 &&
           S_ISDIR(b.st_mode) && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

struct StagedDirectory {
    std::string logical, rel, private_leaf, destination;
    FD parent, dir;
    bool published = false;
    ~StagedDirectory() {
        if (published || dir.n < 0 || !same_named_dir(parent.n, private_leaf, dir.n)) return;
        // A fresh private staging directory owned by this operation; no recursion.
        std::error_code ec;
        for (fs::directory_iterator i(fdpath(dir.n), ec), end; !ec && i != end; i.increment(ec)) {
            const auto leaf = i->path().filename().string();
            ::unlinkat(dir.n, leaf.c_str(), 0);
        }
        if (same_named_dir(parent.n, private_leaf, dir.n))
            ::unlinkat(parent.n, private_leaf.c_str(), AT_REMOVEDIR);
    }
};

struct PublishedOutputRecord {
    std::string logical_path;
    std::string rel_path;
    std::string sha256;
    std::uint64_t bytes{0};
    bool is_dir{false};
    std::string stage_id;
    J members = nullptr;
    dev_t device{};
    ino_t inode{};
};

PublishedOutputRecord commit_staged_file(StagedOutputFile& st, const std::string& stage_id) {
    struct stat info{};
    if (::fstatat(st.stage_dir.n, st.target_leaf.c_str(), &info, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISREG(info.st_mode) || info.st_size <= 0) {
        fail_issue("invalid_output",
                   "Stage did not produce expected regular non-empty output: " + st.rel_output, stage_id);
    }
    FD sfile(::openat(st.stage_dir.n, st.target_leaf.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    if (sfile.n < 0) fail_issue("invalid_output", "Cannot verify staged output file.", stage_id);
    if (::fsync(sfile.n) != 0) fail_issue("io_error", "Failed syncing staged output file.", stage_id);
    const auto [digest, bytes] = hash_fd_sha256(sfile.n, 1024ULL << 20);
    if (::linkat(st.stage_dir.n, st.target_leaf.c_str(), st.target_parent.n, st.target_leaf.c_str(), 0) != 0) {
        if (errno == EEXIST)
            fail_issue("already_exists", "Destination appeared concurrently (no-clobber): " + st.rel_output, stage_id);
        fail_issue("io_error", "Atomic no-clobber publish failed for: " + st.rel_output, stage_id);
    }
    if (::fsync(st.target_parent.n) != 0)
        fail_issue("io_error", "Failed syncing output parent directory.", stage_id);
    st.published = true;
    return {st.logical_output, st.rel_output, digest, bytes, false, stage_id, nullptr, info.st_dev, info.st_ino};
}

void publish_json_file_no_clobber(int root_fd, std::string_view rel_out, std::string_view text) {
    auto target = resolve_dir_target(root_fd, rel_out, false);
    if (path_exists_nofollow(target.parent.n, target.leaf))
        fail_issue("already_exists", "Plan output already exists; choose a new filename: " + std::string(rel_out));
    std::string tmpl = fdpath(target.parent.n) + "/.meshyni-wf-plan-XXXXXX";
    if (!::mkdtemp(tmpl.data())) fail_issue("io_error", "Cannot create temporary plan staging directory");
    const std::string sname = fs::path(tmpl).filename().native();
    FD sfd(::openat(target.parent.n, sname.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    struct Cleanup {
        int pfd;
        std::string dir;
        std::string leaf;
        ~Cleanup() {
            if (!dir.empty()) {
                FD d(::openat(pfd, dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
                if (d.n >= 0) ::unlinkat(d.n, leaf.c_str(), 0);
                ::unlinkat(pfd, dir.c_str(), AT_REMOVEDIR);
            }
        }
    } cleanup{target.parent.n, sname, target.leaf};
    if (sfd.n < 0) fail_issue("io_error", "Cannot open temporary plan staging directory");
    const int pfd = ::openat(sfd.n, target.leaf.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (pfd < 0) fail_issue("io_error", "Cannot create staged plan file");
    FD pf(pfd);
    std::size_t off = 0;
    while (off < text.size()) {
        const ssize_t w = ::write(pf.n, text.data() + off, text.size() - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            fail_issue("io_error", "Failed writing staged plan file");
        }
        off += static_cast<std::size_t>(w);
    }
    if (::fsync(pf.n) != 0) fail_issue("io_error", "Failed syncing staged plan file");
    if (::linkat(sfd.n, target.leaf.c_str(), target.parent.n, target.leaf.c_str(), 0) != 0) {
        if (errno == EEXIST) fail_issue("already_exists", "Plan output already exists: " + std::string(rel_out));
        fail_issue("io_error", "Atomic no-clobber plan publish failed");
    }
    if (::fsync(target.parent.n) != 0) fail_issue("io_error", "Failed syncing plan parent directory");
}
#endif

// ---- Parameter normalization and schema validation ----

J validate_and_normalize_params(const OperationDescriptor& desc, const J& raw_params,
                                      const std::string& stage_id) {
    if (!raw_params.is_object())
        fail_issue("invalid_params", "Stage 'params' must be a JSON object.", stage_id);

    std::map<std::string, const ParamFieldSpec*> schema_map;
    for (const auto& pf : desc.params) schema_map[pf.name] = &pf;

    for (auto it = raw_params.begin(); it != raw_params.end(); ++it) {
        if (schema_map.find(it.key()) == schema_map.end()) {
            fail_issue("invalid_params",
                       "Unknown parameter '" + it.key() + "' for operation '" + desc.id + "'.",
                       stage_id);
        }
    }

    J out = J::object();
    const auto is_input_role = [&](std::string_view key) {
        return std::find(desc.input_roles.begin(), desc.input_roles.end(), key) != desc.input_roles.end();
    };
    const auto is_output_role = [&](std::string_view key) {
        return std::find(desc.output_roles.begin(), desc.output_roles.end(), key) != desc.output_roles.end();
    };

    for (const auto& pf : desc.params) {
        if (!raw_params.contains(pf.name)) {
            if (pf.required) {
                fail_issue("invalid_params",
                           "Missing required parameter '" + pf.name + "' for operation '" + desc.id + "'.",
                           stage_id);
            }
            if (!pf.default_json.empty()) {
                out[pf.name] = J::parse(pf.default_json);
            }
            continue;
        }
        const J& val = raw_params.at(pf.name);
        const J constraints = pf.constraints_json.empty() ? J::object() : J::parse(pf.constraints_json);

        if (pf.type == "path" || pf.type == "directory") {
            if (!val.is_string())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be a path string.", stage_id);
            const std::string& s = val.get_ref<const std::string&>();
            if (is_input_role(pf.name) && parse_stage_ref(s)) {
                // Valid @stage:<id>.output reference
            } else if (is_output_role(pf.name) && parse_run_artifact_rel(s, stage_id)) {
                // Valid @run:<subpath>
            } else {
                (void)split_relative_segments(s, stage_id);
            }
        } else if (pf.type == "string") {
            if (!val.is_string())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be a string.", stage_id);
            const std::string& s = val.get_ref<const std::string&>();
            if (!valid_printable_label(s, 4096))
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be 1..4096 printable bytes.", stage_id);
            if (pf.name == "asset" && desc.id == "scene.edit" && s != "@new" && !parse_stage_ref(s)) {
                (void)split_relative_segments(s, stage_id);
            }
        } else if (pf.type == "enum") {
            if (!val.is_string())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be a string enum.", stage_id);
            const auto& allowed = constraints.at("enum");
            if (std::find(allowed.begin(), allowed.end(), val) == allowed.end())
                fail_issue("invalid_params", "Invalid value for enum parameter '" + pf.name + "'.", stage_id);
        } else if (pf.type == "integer") {
            if (!val.is_number_integer())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be an integer.", stage_id);
            const auto iv = val.get<std::int64_t>();
            if (constraints.contains("minimum") && iv < constraints.at("minimum").get<std::int64_t>())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' below minimum.", stage_id);
            if (constraints.contains("maximum") && iv > constraints.at("maximum").get<std::int64_t>())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' exceeds maximum.", stage_id);
            if (constraints.contains("enum")) {
                const auto& allowed = constraints.at("enum");
                if (std::find(allowed.begin(), allowed.end(), val) == allowed.end())
                    fail_issue("invalid_params", "Parameter '" + pf.name + "' not in allowed set.", stage_id);
            }
        } else if (pf.type == "number") {
            if (!val.is_number())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be numeric.", stage_id);
            const double nv = val.get<double>();
            if (!std::isfinite(nv))
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be finite.", stage_id);
            if (constraints.contains("minimum") && nv < constraints.at("minimum").get<double>())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' below minimum.", stage_id);
            if (constraints.contains("maximum") && nv > constraints.at("maximum").get<double>())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' exceeds maximum.", stage_id);
        } else if (pf.type == "boolean") {
            if (!val.is_boolean())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be boolean.", stage_id);
        } else if (pf.type == "array") {
            if (!val.is_array())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be an array.", stage_id);
            if (constraints.contains("minItems") && val.size() < constraints.at("minItems").get<std::size_t>())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' has too few items.", stage_id);
            if (constraints.contains("maxItems") && val.size() > constraints.at("maxItems").get<std::size_t>())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' has too many items.", stage_id);
        } else if (pf.type == "object") {
            if (!val.is_object())
                fail_issue("invalid_params", "Parameter '" + pf.name + "' must be an object.", stage_id);
        }
        out[pf.name] = val;
    }

    // Operation-specific structural & budget validation
    auto check_ext = [&](const std::string& p, std::initializer_list<const char*> exts, const char* label) {
        const std::string actual_p = parse_run_artifact_rel(p).value_or(p);
        const std::string e = extension_lower(fs::path(actual_p));
        bool ok = false;
        for (const char* x : exts) if (e == x) ok = true;
        if (!ok) fail_issue("invalid_params", std::string(label) + " has unsupported file extension: " + e, stage_id);
    };

    if (desc.id == "scene.edit") {
        const bool has_ops = out.contains("ops");
        const bool has_batch = out.contains("batch");
        if (has_ops == has_batch)
            fail_issue("invalid_params", "scene.edit requires exactly one of 'ops' or 'batch'.", stage_id);
        if (has_ops) {
            if (out.at("ops").empty() || out.at("ops").size() > 128)
                fail_issue("limit_exceeded", "scene.edit 'ops' must contain 1..128 operations.", stage_id);
        } else {
            check_ext(out.at("batch").get<std::string>(), {".json"}, "batch");
        }
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (asset_s != "@new" && !parse_stage_ref(asset_s)) check_ext(asset_s, {".json"}, "asset");
        check_ext(out.at("output").get<std::string>(), {".json"}, "output");
    } else if (desc.id == "asset.inspect") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".obj", ".gltf", ".glb", ".json"}, "asset");
        if (out.contains("output")) check_ext(out.at("output").get<std::string>(), {".json"}, "output");
    } else if (desc.id == "asset.convert") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".obj", ".gltf", ".glb", ".json"}, "asset");
        check_ext(out.at("output").get<std::string>(), {".json"}, "output");
    } else if (desc.id == "scene.inspect" || desc.id == "model.topology") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".json"}, "asset");
        if (out.contains("output")) check_ext(out.at("output").get<std::string>(), {".json"}, "output");
    } else if (desc.id == "rig.inspect") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".gltf", ".glb"}, "asset");
        if (out.contains("output")) check_ext(out.at("output").get<std::string>(), {".json"}, "output");
    } else if (desc.id == "rig.pose") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".gltf", ".glb"}, "asset");
        check_ext(out.at("output").get<std::string>(), {".json"}, "output");
        if (out.contains("ik_chain") != out.contains("ik_target"))
            fail_issue("invalid_params", "rig.pose requires both ik_chain and ik_target when using IK.", stage_id);
        if (out.contains("ik_chain")) {
            const auto& chain = out.at("ik_chain");
            if (chain.size() < 2 || chain.size() > 64)
                fail_issue("invalid_params", "ik_chain must contain 2..64 node indices.", stage_id);
            for (const auto& idx : chain) {
                if (!idx.is_number_integer() || idx.get<std::int64_t>() < 0)
                    fail_issue("invalid_params", "ik_chain indices must be nonnegative integers.", stage_id);
            }
            (void)parse_vec3(out.at("ik_target"), "ik_target", stage_id);
        }
    } else if (desc.id == "model.box") {
        const Vec3 lo = parse_vec3(out.at("lo"), "lo", stage_id);
        const Vec3 hi = parse_vec3(out.at("hi"), "hi", stage_id);
        if (!(hi.x > lo.x && hi.y > lo.y && hi.z > lo.z))
            fail_issue("invalid_params", "model.box requires hi > lo on every axis.", stage_id);
        check_ext(out.at("output").get<std::string>(), {".json"}, "output");
    } else if (desc.id == "render.preview") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".obj", ".gltf", ".glb", ".json"}, "asset");
        const std::uint64_t w = out.at("width").get<std::uint64_t>();
        const std::uint64_t h = out.at("height").get<std::uint64_t>();
        if (w * h > kMaxTracePixels)
            fail_issue("limit_exceeded", "render.preview resolution exceeds 2,097,152 pixels.", stage_id);
        check_ext(out.at("output").get<std::string>(), {".ppm"}, "output");
    } else if (desc.id == "render.trace") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".obj", ".gltf", ".glb", ".json"}, "asset");
        const std::uint64_t w = out.at("width").get<std::uint64_t>();
        const std::uint64_t h = out.at("height").get<std::uint64_t>();
        const std::uint64_t spp = out.at("spp").get<std::uint64_t>();
        const std::uint64_t b = out.at("bounces").get<std::uint64_t>();
        if (w * h > kMaxTracePixels || w * h * spp * b > kMaxTraceWork)
            fail_issue("limit_exceeded", "render.trace exceeds pixel or sample-bounce budget.", stage_id);
        check_ext(out.at("output").get<std::string>(), {".ppm", ".png", ".pfm"}, "output");
    } else if (desc.id == "render.raster") {
        const std::string& asset_s = out.at("asset").get_ref<const std::string&>();
        if (!parse_stage_ref(asset_s)) check_ext(asset_s, {".obj", ".gltf", ".glb", ".json"}, "asset");
        const std::uint64_t w = out.at("width").get<std::uint64_t>();
        const std::uint64_t h = out.at("height").get<std::uint64_t>();
        if (w * h > kMaxTracePixels)
            fail_issue("limit_exceeded", "render.raster exceeds 2,097,152 pixels.", stage_id);
        check_ext(out.at("output").get<std::string>(), {".ppm", ".png", ".pfm"}, "output");
    } else if (desc.id == "render.sequence") {
        const auto& frames = out.at("frames");
        if (frames.empty() || frames.size() > 96)
            fail_issue("limit_exceeded", "render.sequence frames must contain 1..96 scenes.", stage_id);
        for (const auto& f : frames) {
            if (!f.is_string()) fail_issue("invalid_params", "render.sequence frames must be strings.", stage_id);
            const std::string& fs_str = f.get_ref<const std::string&>();
            if (!parse_stage_ref(fs_str)) {
                (void)split_relative_segments(fs_str, stage_id);
                check_ext(fs_str, {".json"}, "frames element");
            }
        }
        const std::uint64_t w = out.at("width").get<std::uint64_t>();
        const std::uint64_t h = out.at("height").get<std::uint64_t>();
        const std::uint64_t spp = out.at("spp").get<std::uint64_t>();
        if (w * h > kMaxTracePixels || w * h * frames.size() * spp > kMaxSequenceWork)
            fail_issue("limit_exceeded", "render.sequence exceeds 16M pixel-sample budget.", stage_id);
        const std::string& backend = out.at("backend").get_ref<const std::string&>();
        const std::string& denoise = out.at("denoiser").get_ref<const std::string&>();
        if (backend == "cpu-raster" && (spp != 1 || denoise != "none"))
            fail_issue("invalid_params", "cpu-raster sequence requires spp=1 and denoiser='none'.", stage_id);
        if (backend == "cuda-raster" && spp != 1 && spp != 4)
            fail_issue("invalid_params", "cuda-raster sequence requires spp=1 or 4.", stage_id);
    } else if (desc.id == "physics.drop" || desc.id == "face.anatomy_demo" ||
               desc.id == "face.expression_demo" || desc.id == "groom.demo") {
        check_ext(out.at("output").get<std::string>(), {".json"}, "output");
    }

    return out;
}

bool operation_requires_cuda(const OperationDescriptor& desc, const J& resolved_params) {
    if (desc.id == "render.raster") return true;
    if (desc.id == "shot.render_sequence")
        return resolved_params.value("profile",std::string{"cpu-draft"}).starts_with("cuda-");
    if (desc.id == "render.trace") {
        const std::string b = resolved_params.value("backend", "cpu");
        const std::string d = resolved_params.value("denoise", "off");
        return b == "cuda" || d.starts_with("cuda-");
    }
    if (desc.id == "render.sequence") {
        const std::string b = resolved_params.value("backend", "cpu-raster");
        const std::string d = resolved_params.value("denoiser", "none");
        return b.starts_with("cuda") || d.starts_with("cuda");
    }
    if (desc.backends.size() == 1 && desc.backends[0] == "cuda") return true;
    if (resolved_params.contains("backend") && resolved_params.at("backend").is_string()) {
        const std::string& b = resolved_params.at("backend").get_ref<const std::string&>();
        if (b == "cuda" || b.starts_with("cuda-")) return true;
    }
    return false;
}

// ---- Grounded Estimators ----

std::uint64_t sum_known_bytes(const std::map<std::string, std::uint64_t>& known) {
    std::uint64_t s = 0;
    for (const auto& kv : known) s += kv.second;
    return s;
}

ResourceEstimate default_estimate_from_desc(const OperationDescriptor& desc, const J& params,
                                            const std::map<std::string, std::uint64_t>& known) {
    ResourceEstimate est;
    const bool cuda = operation_requires_cuda(desc, params);
    est.gpu_required = cuda;
    est.estimated_vram_bytes = cuda ? (256ULL << 20) : 0ULL;
    est.estimated_ram_bytes = std::max<std::uint64_t>(16ULL << 20, sum_known_bytes(known) * 3);
    est.estimated_output_bytes_min = 0;
    est.estimated_output_bytes_max = params.contains("output") ? (16ULL << 20) : 0ULL;
    est.output_size_confidence = params.contains("output") ? "bounded_estimate" : "exact";
    est.estimated_seconds_min = cuda ? 0.25 : 0.01;
    est.estimated_seconds_max = cuda ? 5.0 : 2.0;
    est.time_basis = "extension_default_bound";
    return est;
}

std::uint64_t exact_ppm_bytes(unsigned w, unsigned h) {
    const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    return static_cast<std::uint64_t>(hdr.size()) + static_cast<std::uint64_t>(w) * h * 3ULL;
}

std::uint64_t exact_pfm_bytes(unsigned w, unsigned h) {
    const std::string hdr = "PF\n" + std::to_string(w) + " " + std::to_string(h) + "\n-1.0\n";
    return static_cast<std::uint64_t>(hdr.size()) + static_cast<std::uint64_t>(w) * h * 12ULL;
}

std::uint64_t estimate_packed_gpu_scene_bytes(std::uint64_t input_bytes) {
    const std::uint64_t raw = std::max<std::uint64_t>(4ULL << 20, input_bytes * 2ULL);
    return std::min<std::uint64_t>(512ULL << 20, raw);
}

// ---- Built-in Execution + Estimation Registration ----

void attach_builtin_handlers(CapabilityRegistry& reg) {
    auto attach = [&](const char* id, EstimateFn est, ExecuteFn exec) {
        auto* op = reg.find_mutable(id);
        if (!op) throw std::logic_error(std::string("Missing builtin descriptor: ") + id);
        op->estimator = std::move(est);
        op->executor = std::move(exec);
    };

    // 1. asset.inspect
    attach("asset.inspect",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const auto in_bytes = sum_known_bytes(known);
            e.estimated_output_bytes_min = params.contains("output") ? 256ULL : 0ULL;
            e.estimated_output_bytes_max = params.contains("output") ? 4096ULL : 0ULL;
            e.output_size_confidence = params.contains("output") ? "bounded_estimate" : "exact";
            const double mb = static_cast<double>(in_bytes) / (1024.0 * 1024.0);
            e.estimated_seconds_min = 0.002 + mb * 0.005;
            e.estimated_seconds_max = 0.05 + mb * 0.03;
            e.time_basis = "input_byte_parse_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(16ULL << 20, in_bytes * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const fs::path src = ctx.resolve_input(params.at("asset").get<std::string>());
            const Scene scene = load_scene_or_asset(src);
            std::size_t vertices = 0, triangles = 0, instances = 0;
            for (const auto& m : scene.meshes) {
                vertices += m.vertices.size();
                triangles += m.indices.size() / 3;
            }
            for (const auto& n : scene.nodes) instances += n.meshes.size();
            J bounds = nullptr;
            if (instances) {
                const auto b = scene_bounds(scene);
                bounds = {{"min", vec3_json(b.min)}, {"max", vec3_json(b.max)}};
            }
            const J report = {
                {"mesh_count", scene.meshes.size()},
                {"node_count", scene.nodes.size()},
                {"material_count", scene.materials.size()},
                {"vertex_count", vertices},
                {"triangle_count", triangles},
                {"mesh_instances", instances},
                {"bounds", bounds},
                {"units", "meters"},
                {"axes", "right-handed Y-up"}
            };
            ExtensionResult res;
            res.metrics_json = report.dump();
            if (params.contains("output")) {
                const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
                std::ofstream out(staged);
                if (!out || !(out << report.dump(2) << "\n"))
                    throw std::runtime_error("Failed writing asset inspection report");
            }
            return res;
        });

    // 2. asset.convert
    attach("asset.convert",
        [](const J&, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const auto in_bytes = std::max<std::uint64_t>(4096ULL, sum_known_bytes(known));
            e.estimated_output_bytes_min = std::max<std::uint64_t>(1024ULL, in_bytes / 2ULL);
            e.estimated_output_bytes_max = std::min<std::uint64_t>(kMaxSceneBytes, in_bytes * 4ULL + 4096ULL);
            e.output_size_confidence = "bounded_estimate";
            const double mb = static_cast<double>(in_bytes) / (1024.0 * 1024.0);
            e.estimated_seconds_min = 0.005 + mb * 0.01;
            e.estimated_seconds_max = 0.1 + mb * 0.08;
            e.time_basis = "asset_import_json_serialize_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(16ULL << 20, in_bytes * 5ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const std::string asset_rel = params.at("asset").get<std::string>();
            const std::string out_rel = params.at("output").get<std::string>();
            const fs::path src = ctx.resolve_input(asset_rel);
            const Scene scene = load_scene_or_asset(src);
            check_texture_root_preserved(scene, asset_rel, out_rel, "asset.convert");
            const fs::path staged = ctx.register_output_file(out_rel);
            save_scene(scene, staged);
            ExtensionResult res;
            res.metrics_json = J{{"mesh_count", scene.meshes.size()},
                                 {"node_count", scene.nodes.size()},
                                 {"material_count", scene.materials.size()}}.dump();
            return res;
        });

    // 3. scene.inspect
    attach("scene.inspect",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const auto in_bytes = sum_known_bytes(known);
            e.estimated_output_bytes_min = params.contains("output") ? 512ULL : 0ULL;
            e.estimated_output_bytes_max = params.contains("output") ? 65536ULL : 0ULL;
            e.output_size_confidence = params.contains("output") ? "bounded_estimate" : "exact";
            const double mb = static_cast<double>(in_bytes) / (1024.0 * 1024.0);
            e.estimated_seconds_min = 0.003 + mb * 0.01;
            e.estimated_seconds_max = 0.08 + mb * 0.05;
            e.time_basis = "scene_json_and_topology_audit_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(16ULL << 20, in_bytes * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const fs::path src = ctx.resolve_input(params.at("asset").get<std::string>());
            const Scene scene = load_scene(src);
            const J report = inspect_agent_scene(scene);
            ExtensionResult res;
            res.metrics_json = report.dump();
            if (report.contains("warnings") && report.at("warnings").is_array()) {
                for (const auto& w : report.at("warnings")) {
                    res.warnings.push_back(w.value("code", "warning") + ": " + w.value("kind", "scene"));
                }
            }
            if (params.contains("output")) {
                const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
                std::ofstream out(staged);
                if (!out || !(out << report.dump(2) << "\n"))
                    throw std::runtime_error("Failed writing scene inspection report");
            }
            return res;
        });

    // 4. scene.edit
    attach("scene.edit",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const std::size_t n_ops = params.contains("ops") ? params.at("ops").size() : 16;
            const auto in_bytes = sum_known_bytes(known);
            e.estimated_output_bytes_min = std::max<std::uint64_t>(512ULL, in_bytes / 2ULL + n_ops * 256ULL);
            e.estimated_output_bytes_max = std::min<std::uint64_t>(kMaxSceneBytes, in_bytes * 2ULL + n_ops * 4096ULL + 4096ULL);
            e.output_size_confidence = "bounded_estimate";
            e.estimated_seconds_min = 0.003;
            e.estimated_seconds_max = 0.06 + static_cast<double>(n_ops) * 0.001;
            e.time_basis = "agent_scene_edit_op_count_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(16ULL << 20, in_bytes * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const std::string asset_rel = params.at("asset").get<std::string>();
            const std::string out_rel = params.at("output").get<std::string>();
            Scene scene;
            if (asset_rel != "@new") {
                const fs::path src = ctx.resolve_input(asset_rel);
                scene = load_scene(src);
                check_texture_root_preserved(scene, asset_rel, out_rel, "scene.edit");
            }
            J batch;
            if (params.contains("ops")) {
                batch = {{"version", 1}, {"ops", params.at("ops")}};
            } else {
                const fs::path batch_path = ctx.resolve_input(params.at("batch").get<std::string>());
                std::ifstream bf(batch_path, std::ios::binary);
                if (!bf) throw std::runtime_error("Cannot open edit batch JSON");
                std::string raw((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());
                batch = parse_bounded_json(raw, kMaxBatchBytes, 512, "scene.edit batch");
            }
            Scene edited = apply_agent_edits(std::move(scene), batch);
            consume_scene_textures(edited,out_rel,ctx);
            const J report = inspect_agent_scene(edited);
            const fs::path staged = ctx.register_output_file(out_rel);
            save_scene(edited, staged);
            ExtensionResult res;
            res.metrics_json = report.dump();
            if (report.contains("warnings")) {
                for (const auto& w : report.at("warnings")) {
                    res.warnings.push_back(w.value("code", "warning") + ": " + w.value("kind", "scene"));
                }
            }
            return res;
        });

    // 5. rig.inspect
    attach("rig.inspect",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const auto in_bytes = sum_known_bytes(known);
            e.estimated_output_bytes_min = params.contains("output") ? 256ULL : 0ULL;
            e.estimated_output_bytes_max = params.contains("output") ? 16384ULL : 0ULL;
            e.output_size_confidence = params.contains("output") ? "bounded_estimate" : "exact";
            const double mb = static_cast<double>(in_bytes) / (1024.0 * 1024.0);
            e.estimated_seconds_min = 0.005 + mb * 0.01;
            e.estimated_seconds_max = 0.1 + mb * 0.05;
            e.time_basis = "animated_gltf_parse_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(24ULL << 20, in_bytes * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const fs::path src = ctx.resolve_input(params.at("asset").get<std::string>());
            const AnimatedAsset a = load_rig_asset(src);
            J clips = J::array(), nodes = J::array();
            std::size_t nj = 0, nv = 0, nm = 0;
            for (const auto& s : a.skins) nj += s.joints.size();
            for (const auto& b : a.bindings) nv += b.vertices.size();
            for (const auto& m : a.morphs) nm += m.targets.size();
            for (const auto& c : a.clips) {
                clips.push_back({{"name", c.name}, {"duration", c.duration}, {"channel_count", c.channels.size()}});
            }
            for (std::size_t i = 0; i < a.scene.nodes.size(); ++i) {
                const auto& n = a.scene.nodes[i];
                nodes.push_back({{"index", i}, {"name", n.name}, {"parent", n.parent}});
            }
            const J report = {
                {"node_count", a.scene.nodes.size()}, {"mesh_count", a.scene.meshes.size()},
                {"skin_count", a.skins.size()}, {"joint_count", nj},
                {"binding_count", a.bindings.size()}, {"weighted_vertices", nv},
                {"morph_target_count", nm}, {"clips", std::move(clips)}, {"nodes", std::move(nodes)}
            };
            ExtensionResult res;
            res.metrics_json = report.dump();
            if (params.contains("output")) {
                const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
                std::ofstream out(staged);
                if (!out || !(out << report.dump(2) << "\n"))
                    throw std::runtime_error("Failed writing rig inspection report");
            }
            return res;
        });

    // 6. rig.pose
    attach("rig.pose",
        [](const J&, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const auto in_bytes = std::max<std::uint64_t>(8192ULL, sum_known_bytes(known));
            e.estimated_output_bytes_min = std::max<std::uint64_t>(2048ULL, in_bytes / 2ULL);
            e.estimated_output_bytes_max = std::min<std::uint64_t>(kMaxSceneBytes, in_bytes * 6ULL + 8192ULL);
            e.output_size_confidence = "bounded_estimate";
            const double mb = static_cast<double>(in_bytes) / (1024.0 * 1024.0);
            e.estimated_seconds_min = 0.01 + mb * 0.015;
            e.estimated_seconds_max = 0.25 + mb * 0.08;
            e.time_basis = "rig_bake_pose_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(32ULL << 20, in_bytes * 6ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const std::string asset_rel = params.at("asset").get<std::string>();
            const std::string out_rel = params.at("output").get<std::string>();
            const fs::path src = ctx.resolve_input(asset_rel);
            const AnimatedAsset a = load_rig_asset(src);
            check_texture_root_preserved(a.scene, asset_rel, out_rel, "rig.pose");
            const std::string clip = params.at("clip").get<std::string>();
            const double seconds = params.at("seconds").get<double>();
            Pose p = (clip == "@rest") ? rest_pose(a) : sample_clip(a, select_rig_clip(a, clip), seconds, false);
            J ik_json = nullptr;
            if (params.contains("ik_chain")) {
                std::vector<std::size_t> chain;
                for (const auto& idx : params.at("ik_chain")) chain.push_back(idx.get<std::size_t>());
                const Vec3 tgt = parse_vec3(params.at("ik_target"), "ik_target", "rig.pose");
                const IKResult ikr = solve_ik(a, p, chain, tgt);
                ik_json = {{"reached", ikr.reached}, {"iterations", ikr.iterations}, {"error_m", ikr.error}};
            }
            const Scene posed = bake_pose(a, p);
            validate_scene(posed);
            const DeformationReport d = deformation_report(a, posed);
            const fs::path staged = ctx.register_output_file(out_rel);
            save_scene(posed, staged);
            J metrics = {
                {"vertices", d.vertices}, {"triangles", d.triangles},
                {"degenerate_triangles", d.degenerate_triangles}, {"flagged_edges", d.flagged_edges},
                {"max_edge_stretch", d.max_edge_stretch}, {"max_displacement", d.max_displacement}
            };
            if (!ik_json.is_null()) metrics["ik"] = ik_json;
            ExtensionResult res;
            res.metrics_json = metrics.dump();
            if (d.degenerate_triangles > 0 || d.flagged_edges > 0)
                res.warnings.push_back("pose deformation reported flagged edges or degenerate triangles");
            return res;
        });

    // 7. model.box
    attach("model.box",
        [](const J&, const fs::path&, const std::map<std::string, std::uint64_t>&) {
            ResourceEstimate e;
            e.estimated_output_bytes_min = 1200ULL;
            e.estimated_output_bytes_max = 6144ULL;
            e.output_size_confidence = "bounded_estimate";
            e.estimated_seconds_min = 0.001;
            e.estimated_seconds_max = 0.02;
            e.time_basis = "analytic_12_triangle_box";
            e.estimated_ram_bytes = 8ULL << 20;
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const Vec3 lo = parse_vec3(params.at("lo"), "lo", "model.box");
            const Vec3 hi = parse_vec3(params.at("hi"), "hi", "model.box");
            Mesh m = geometry::make_box(lo, hi);
            Scene s;
            s.materials.push_back({"Model material", {0.65, 0.74, 0.82}, 0.05, 0.45});
            m.material = 0;
            s.meshes.push_back(std::move(m));
            s.nodes.push_back({"Model", -1, {}, {0}});
            fit_camera_default(s);
            validate_scene(s);
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            save_scene(s, staged);
            ExtensionResult res;
            res.metrics_json = J{{"triangles", 12}, {"vertices", 24}}.dump();
            return res;
        });

    // 8. model.topology
    attach("model.topology",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const auto in_bytes = sum_known_bytes(known);
            const bool inter = params.value("check_intersections", false);
            e.estimated_output_bytes_min = params.contains("output") ? 256ULL : 0ULL;
            e.estimated_output_bytes_max = params.contains("output") ? 4096ULL : 0ULL;
            e.output_size_confidence = params.contains("output") ? "bounded_estimate" : "exact";
            const double mb = static_cast<double>(in_bytes) / (1024.0 * 1024.0);
            e.estimated_seconds_min = 0.002 + mb * 0.01;
            e.estimated_seconds_max = (inter ? 0.5 : 0.05) + mb * (inter ? 0.4 : 0.05);
            e.time_basis = inter ? "halfedge_plus_intersection_scan" : "halfedge_topology_audit";
            e.estimated_ram_bytes = std::max<std::uint64_t>(16ULL << 20, in_bytes * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const fs::path src = ctx.resolve_input(params.at("asset").get<std::string>());
            const Scene s = load_scene(src);
            const std::size_t mi = params.value("mesh_index", std::size_t{0});
            if (mi >= s.meshes.size()) throw std::runtime_error("Mesh index out of range");
            const auto t = geometry::analyze(s.meshes[mi]);
            J report = {
                {"edges", t.edges}, {"boundary_edges", t.boundary_edges},
                {"nonmanifold_edges", t.nonmanifold_edges}, {"winding_conflicts", t.winding_conflicts},
                {"degenerate_faces", t.degenerate_faces}, {"duplicate_faces", t.duplicate_faces},
                {"nonmanifold_vertices", t.nonmanifold_vertices}, {"unused_vertices", t.unused_vertices},
                {"components", t.components}, {"signed_volume", t.signed_volume},
                {"closed_oriented", t.closed_oriented()},
                {"bounds", {{"min", vec3_json(t.bounds.min)}, {"max", vec3_json(t.bounds.max)}}}
            };
            if (params.value("check_intersections", false)) {
                const auto ir = geometry::check_intersections(s.meshes[mi]);
                report["intersections"] = {{"comparisons", ir.comparisons}, {"count", ir.intersections}};
            }
            ExtensionResult res;
            res.metrics_json = report.dump();
            if (params.contains("output")) {
                const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
                std::ofstream out(staged);
                if (!out || !(out << report.dump(2) << "\n"))
                    throw std::runtime_error("Failed writing topology report");
            }
            return res;
        });

    // 9. render.preview
    attach("render.preview",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const unsigned w = params.value("width", 320u);
            const unsigned h = params.value("height", 240u);
            const std::uint64_t sz = exact_ppm_bytes(w, h);
            e.estimated_output_bytes_min = sz;
            e.estimated_output_bytes_max = sz;
            e.output_size_confidence = "exact";
            const double px = static_cast<double>(w) * static_cast<double>(h);
            e.estimated_seconds_min = 0.005 + px * 1.0e-7;
            e.estimated_seconds_max = 0.15 + px * 1.2e-6;
            e.time_basis = "cpu_reference_rasterizer_pixel_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(24ULL << 20, sz * 4ULL + sum_known_bytes(known) * 3ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const fs::path src = ctx.resolve_input(params.at("asset").get<std::string>());
            const Scene scene = load_scene_or_asset(src);
            const unsigned w = params.at("width").get<unsigned>();
            const unsigned h = params.at("height").get<unsigned>();
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            render_ppm(scene, staged, {w, h});
            ExtensionResult res;
            res.metrics_json = J{{"backend", "cpu-preview"}, {"width", w}, {"height", h}, {"format", "PPM P6"}}.dump();
            return res;
        });

    // 10. render.trace
    attach("render.trace",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const unsigned w = params.value("width", 160u);
            const unsigned h = params.value("height", 120u);
            const unsigned spp = params.value("spp", 4u);
            const unsigned bounces = params.value("bounces", 4u);
            const std::string backend = params.value("backend", "cpu");
            const std::string denoise = params.value("denoise", "off");
            const std::string out_rel = params.at("output").get<std::string>();
            const std::string ext = extension_lower(fs::path(parse_run_artifact_rel(out_rel).value_or(out_rel)));
            if (ext == ".ppm") {
                const auto sz = exact_ppm_bytes(w, h);
                e.estimated_output_bytes_min = sz;
                e.estimated_output_bytes_max = sz;
                e.output_size_confidence = "exact";
            } else if (ext == ".pfm") {
                const auto sz = exact_pfm_bytes(w, h);
                e.estimated_output_bytes_min = sz;
                e.estimated_output_bytes_max = sz;
                e.output_size_confidence = "exact";
            } else {
                e.estimated_output_bytes_min = std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(w) * h / 4ULL);
                e.estimated_output_bytes_max = static_cast<std::uint64_t>(w) * h * 3ULL + 4096ULL;
                e.output_size_confidence = "bounded_upper_estimate";
            }
            const double work = static_cast<double>(w) * h * spp * bounces;
            const bool cuda = backend == "cuda" || denoise.starts_with("cuda-");
            e.gpu_required = cuda;
            if (cuda) {
                const std::uint64_t fb = static_cast<std::uint64_t>(w) * h * (denoise.starts_with("cuda-") ? 40ULL : 16ULL);
                const std::uint64_t scene_est = estimate_packed_gpu_scene_bytes(sum_known_bytes(known));
                const std::uint64_t ctx_overhead = 96ULL << 20;
                e.estimated_vram_bytes = fb + scene_est + ctx_overhead;
                e.estimated_seconds_min = 0.25 + work * 3.0e-8;
                e.estimated_seconds_max = 1.5 + work * 5.0e-7;
                e.time_basis = "cuda_driver_jit_plus_work_heuristic";
            } else {
                e.estimated_vram_bytes = 0;
                e.estimated_seconds_min = 0.02 + work * 2.0e-7;
                e.estimated_seconds_max = 0.5 + work * 3.0e-6;
                e.time_basis = "cpu_pathtrace_sample_bounces_heuristic";
            }
            e.estimated_ram_bytes = std::max<std::uint64_t>(48ULL << 20,
                static_cast<std::uint64_t>(w) * h * 32ULL + sum_known_bytes(known) * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const std::string backend = params.at("backend").get<std::string>();
            const std::string denoise = params.at("denoise").get<std::string>();
            if ((backend == "cuda" || denoise.starts_with("cuda-")) && !ctx.allow_cuda)
                fail_issue("permission_denied", "CUDA trace/denoise requires allow_cuda permission.", "render.trace");
            const fs::path src = ctx.resolve_input(params.at("asset").get<std::string>());
            const Scene scene = load_scene_or_asset(src);
            consume_scene_textures(scene,params.at("asset").get<std::string>(),ctx);
            rt::TraceSettings s;
            s.width = params.at("width").get<unsigned>();
            s.height = params.at("height").get<unsigned>();
            s.samples = params.at("spp").get<unsigned>();
            s.max_bounces = params.at("bounces").get<unsigned>();
            s.seed = params.at("seed").get<unsigned>();
            s.exposure = static_cast<float>(params.at("exposure").get<double>());
            auto result = rt::render_pathtrace(scene, src.parent_path(), s, backend);
            bool denoise_cuda = false;
            if (denoise != "off") {
                const auto preset = denoise.ends_with("detail") ? rt::DenoisePreset::detail : rt::DenoisePreset::balanced;
                if (denoise.starts_with("cuda-")) {
                    rt::CudaDenoiser session;
                    auto frame = session.filter(result.linear_rgb, s.width, s.height, preset);
                    result.linear_rgb = std::move(frame.pixels);
                    denoise_cuda = frame.used_cuda;
                } else {
                    result.linear_rgb = rt::denoise_linear(result.linear_rgb, s.width, s.height,
                                                           rt::denoise_preset_options(preset));
                }
            }
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            rt::write_trace_image(staged, result, s.width, s.height, s.exposure);
            ExtensionResult res;
            res.metrics_json = J{{"backend", result.backend},
                                 {"width", s.width}, {"height", s.height},
                                 {"samples", s.samples}, {"bounces", s.max_bounces},
                                 {"denoiser", denoise}, {"denoise_used_cuda", denoise_cuda},
                                 {"compute_seconds", result.render_seconds}}.dump();
            return res;
        });

    // 11. render.raster
    attach("render.raster",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const unsigned w = params.value("width", 320u);
            const unsigned h = params.value("height", 240u);
            const unsigned spp = params.value("samples", 1u);
            const std::string out_rel = params.at("output").get<std::string>();
            const std::string ext = extension_lower(fs::path(parse_run_artifact_rel(out_rel).value_or(out_rel)));
            if (ext == ".ppm") {
                e.estimated_output_bytes_min = e.estimated_output_bytes_max = exact_ppm_bytes(w, h);
                e.output_size_confidence = "exact";
            } else if (ext == ".pfm") {
                e.estimated_output_bytes_min = e.estimated_output_bytes_max = exact_pfm_bytes(w, h);
                e.output_size_confidence = "exact";
            } else {
                e.estimated_output_bytes_min = std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(w) * h / 4ULL);
                e.estimated_output_bytes_max = static_cast<std::uint64_t>(w) * h * 3ULL + 4096ULL;
                e.output_size_confidence = "bounded_upper_estimate";
            }
            e.gpu_required = true;
            e.estimated_vram_bytes = static_cast<std::uint64_t>(w) * h * 16ULL +
                                     estimate_packed_gpu_scene_bytes(sum_known_bytes(known)) + (96ULL << 20);
            const double work = static_cast<double>(w) * h * spp;
            e.estimated_seconds_min = 0.2 + work * 4.0e-8;
            e.estimated_seconds_max = 1.2 + work * 4.0e-7;
            e.time_basis = "cuda_raster_driver_jit_plus_pixel_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(48ULL << 20, sum_known_bytes(known) * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            if (!ctx.allow_cuda)
                fail_issue("permission_denied", "render.raster requires allow_cuda permission.", "render.raster");
            const fs::path src = ctx.resolve_input(params.at("asset").get<std::string>());
            const Scene scene = load_scene_or_asset(src);
            consume_scene_textures(scene,params.at("asset").get<std::string>(),ctx);
            rt::RasterSettings s;
            s.width = params.at("width").get<unsigned>();
            s.height = params.at("height").get<unsigned>();
            s.samples = params.at("samples").get<unsigned>();
            s.shadows = params.at("shadows").get<bool>();
            const std::string mode = params.at("mode").get<std::string>();
            s.mode = (mode == "base_color") ? rt::RasterMode::BaseColor
                   : (mode == "world_normal") ? rt::RasterMode::WorldNormal
                                              : rt::RasterMode::Shaded;
            const auto result = rt::render_raster_cuda(scene, src.parent_path(), s);
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            rt::write_trace_image(staged, result, s.width, s.height, 0.0f);
            ExtensionResult res;
            res.metrics_json = J{{"backend", result.backend}, {"width", s.width}, {"height", s.height},
                                 {"coverage_samples", s.samples}, {"shadows", s.shadows},
                                 {"compute_seconds", result.render_seconds}}.dump();
            return res;
        });

    // 12. render.sequence
    attach("render.sequence",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>& known) {
            ResourceEstimate e;
            const unsigned w = params.value("width", 160u);
            const unsigned h = params.value("height", 120u);
            const unsigned spp = params.value("spp", 1u);
            const unsigned bounces = params.value("bounces", 3u);
            const std::size_t n_frames = params.at("frames").size();
            const std::string backend = params.value("backend", "cpu-raster");
            const std::string den = params.value("denoiser", "none");
            const std::uint64_t per_frame = exact_ppm_bytes(w, h) + 2048ULL;
            e.estimated_output_bytes_min = per_frame * n_frames;
            e.estimated_output_bytes_max = per_frame * n_frames + 16384ULL;
            e.output_size_confidence = "bounded_estimate";
            const bool cuda = backend.starts_with("cuda") || den.starts_with("cuda");
            e.gpu_required = cuda;
            if (cuda) {
                e.estimated_vram_bytes = static_cast<std::uint64_t>(w) * h * 24ULL +
                                         estimate_packed_gpu_scene_bytes(sum_known_bytes(known)) + (112ULL << 20);
            }
            const double work = static_cast<double>(w) * h * spp * (backend.ends_with("-raster") ? 1 : bounces);
            const double per_sec_lo = (backend == "cpu-raster") ? (0.005 + static_cast<double>(w) * h * 1e-7)
                                    : (cuda ? (0.02 + work * 3e-8) : (0.02 + work * 2e-7));
            const double per_sec_hi = (backend == "cpu-raster") ? (0.08 + static_cast<double>(w) * h * 1e-6)
                                    : (cuda ? (0.5 + work * 5e-7) : (0.4 + work * 3e-6));
            e.estimated_seconds_min = (cuda ? 0.25 : 0.0) + per_sec_lo * static_cast<double>(n_frames);
            e.estimated_seconds_max = (cuda ? 1.5 : 0.05) + per_sec_hi * static_cast<double>(n_frames);
            e.time_basis = "sequence_per_frame_work_heuristic";
            e.estimated_ram_bytes = std::max<std::uint64_t>(64ULL << 20, sum_known_bytes(known) * 4ULL);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const std::string backend = params.at("backend").get<std::string>();
            const std::string denoiser = params.at("denoiser").get<std::string>();
            if ((backend.starts_with("cuda") || denoiser.starts_with("cuda")) && !ctx.allow_cuda)
                fail_issue("permission_denied", "CUDA sequence rendering/denoising requires allow_cuda permission.", "render.sequence");
            sequence::Plan p;
            p.width = params.at("width").get<unsigned>();
            p.height = params.at("height").get<unsigned>();
            p.fps = params.at("fps").get<unsigned>();
            p.backend = backend;
            p.spp = params.at("spp").get<unsigned>();
            p.bounces = params.at("bounces").get<unsigned>();
            p.denoiser = denoiser;
            p.seed = params.at("seed").get<unsigned>();
            for (const auto& f : params.at("frames")) {
                const fs::path abs = ctx.resolve_input(f.get<std::string>());
                consume_scene_textures(load_scene(abs),f.get<std::string>(),ctx);
                const fs::path rel = abs.lexically_relative(ctx.project_root);
                p.frames.push_back({rel, false});
            }
            const fs::path out_dir = ctx.register_output_dir(params.at("output").get<std::string>());
            const auto seq_res = sequence::run(ctx.project_root, out_dir, p, ~0U, ctx.should_cancel);
            if (!seq_res.complete) fail_issue("cancelled", "Frame sequence did not complete.", "render.sequence");
            ExtensionResult res;
            res.metrics_json = J{{"complete", seq_res.complete},
                                 {"rendered", seq_res.rendered},
                                 {"reused", seq_res.reused},
                                 {"frame_count", p.frames.size()},
                                 {"backend", p.backend}}.dump();
            return res;
        });

    // 13. physics.drop
    attach("physics.drop",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>&) {
            ResourceEstimate e;
            const unsigned steps = params.value("steps", 30u);
            const unsigned substeps = params.value("substeps", 8u);
            e.estimated_output_bytes_min = 32768ULL;
            e.estimated_output_bytes_max = 262144ULL;
            e.output_size_confidence = "bounded_estimate";
            e.estimated_seconds_min = 0.002 + static_cast<double>(steps * substeps) * 5e-6;
            e.estimated_seconds_max = 0.08 + static_cast<double>(steps * substeps) * 1e-4;
            e.time_basis = "rigid_drop_steps_substeps_heuristic";
            e.estimated_ram_bytes = 24ULL << 20;
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            physics::DropSpec spec;
            spec.initial_y_m = params.at("y0").get<double>();
            spec.steps = params.at("steps").get<std::size_t>();
            spec.dt_s = params.at("dt").get<double>();
            spec.substeps = params.at("substeps").get<unsigned>();
            spec.restitution = params.at("restitution").get<double>();
            const auto r = physics::run_rigid_drop(spec);
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            save_scene(r.scene, staged);
            ExtensionResult res;
            res.metrics_json = J{
                {"scenario", "rigid_drop"}, {"steps", r.spec.steps},
                {"final_y_m", r.final_y_m}, {"final_vy_mps", r.final_vy_mps},
                {"max_penetration_m", r.max_penetration_m},
                {"max_bounce_y_m", r.max_bounce_y_m},
                {"bounce_height_above_contact_m", r.bounce_height_above_contact_m}
            }.dump();
            return res;
        });

    // 14. face.anatomy_demo
    attach("face.anatomy_demo",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>&) {
            ResourceEstimate e;
            const unsigned res_lvl = params.value("resolution", 1u);
            e.estimated_output_bytes_min = res_lvl == 2 ? (8ULL << 20) : (2ULL << 20);
            e.estimated_output_bytes_max = res_lvl == 2 ? (28ULL << 20) : (10ULL << 20);
            e.output_size_confidence = "bounded_estimate";
            e.estimated_seconds_min = res_lvl == 2 ? 0.15 : 0.04;
            e.estimated_seconds_max = res_lvl == 2 ? 1.5 : 0.4;
            e.time_basis = "p36_procedural_head_template_heuristic";
            e.estimated_ram_bytes = res_lvl == 2 ? (128ULL << 20) : (64ULL << 20);
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            face_anatomy::Parameters fp;
            fp.resolution = params.at("resolution").get<unsigned>();
            fp.head_width = params.at("head_width").get<double>();
            fp.nose_projection = params.at("nose_projection").get<double>();
            fp.ear_relief = params.at("ear_relief").get<double>();
            fp.neck_width = params.at("neck_width").get<double>();
            const Scene s = face_anatomy::demo_scene(fp);
            validate_scene(s);
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            save_scene(s, staged);
            std::size_t tris = 0;
            for (const auto& m : s.meshes) tris += m.indices.size() / 3;
            ExtensionResult res;
            res.metrics_json = J{{"resolution", fp.resolution}, {"mesh_count", s.meshes.size()}, {"triangles", tris}}.dump();
            return res;
        });

    // 15. face.expression_demo
    attach("face.expression_demo",
        [](const J&, const fs::path&, const std::map<std::string, std::uint64_t>&) {
            ResourceEstimate e;
            e.estimated_output_bytes_min = 2ULL << 20;
            e.estimated_output_bytes_max = 10ULL << 20;
            e.output_size_confidence = "bounded_estimate";
            e.estimated_seconds_min = 0.05;
            e.estimated_seconds_max = 0.5;
            e.time_basis = "p36_template_expression_heuristic";
            e.estimated_ram_bytes = 64ULL << 20;
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const std::string preset = params.at("preset").get<std::string>();
            facial::Controls ctrl;
            if (preset == "blink") { ctrl.blink_left = 1; ctrl.blink_right = 1; }
            else if (preset == "smile") ctrl.smile = 1;
            else if (preset == "jaw-open") ctrl.jaw_open = 1;
            else if (preset == "look-up") ctrl.look = 1;
            else if (preset == "look-down") ctrl.look = -1;
            const auto head = face_anatomy::build();
            facial::Report q;
            const Scene s = facial::demo_scene(head, ctrl, &q);
            validate_scene(s);
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            save_scene(s, staged);
            ExtensionResult res;
            res.metrics_json = J{
                {"preset", preset}, {"passed", q.passed}, {"topology_preserved", q.topology_preserved},
                {"finite", q.finite}, {"min_globe_clearance_m", q.min_globe_clearance},
                {"worst_edge_ratio", q.worst_edge_ratio}, {"degenerate_triangles", q.degenerate_triangles},
                {"flipped_triangles", q.flipped_triangles}
            }.dump();
            return res;
        });

    // 16. groom.demo
    attach("groom.demo",
        [](const J& params, const fs::path&, const std::map<std::string, std::uint64_t>&) {
            ResourceEstimate e;
            const unsigned sides = params.value("sides", 3u);
            e.estimated_output_bytes_min = static_cast<std::uint64_t>(sides) * 512ULL * 1024ULL;
            e.estimated_output_bytes_max = static_cast<std::uint64_t>(sides) * 2ULL * 1024ULL * 1024ULL;
            e.output_size_confidence = "bounded_estimate";
            e.estimated_seconds_min = 0.03;
            e.estimated_seconds_max = 0.4 + static_cast<double>(sides) * 0.05;
            e.time_basis = "p35_groom_tube_tessellation_heuristic";
            e.estimated_ram_bytes = 64ULL << 20;
            return e;
        },
        [](const J& params, const StageContext& ctx) {
            const unsigned sides = params.at("sides").get<unsigned>();
            const Scene s = groom::demo_scene(sides);
            validate_scene(s);
            const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
            save_scene(s, staged);
            std::size_t tris = 0;
            for (const auto& m : s.meshes) tris += m.indices.size() / 3;
            ExtensionResult res;
            res.metrics_json = J{{"sides", sides}, {"mesh_count", s.meshes.size()}, {"triangles", tris}}.dump();
            return res;
        });
}

// ---- Workflow Planning & Topological Analysis ----

struct PlannedStage {
    std::string id;
    std::string op_id;
    std::size_t spec_index{0};
    bool checkpoint{true};
    bool is_supported{false};
    bool permission_ok{true};
    bool dependencies_ok{true};
    bool resource_ok{true};
    bool gpu_required{false};
    std::vector<std::string> explicit_depends_on;
    std::vector<std::string> dependencies; // resolved stage IDs
    std::vector<std::string> blockers;     // blocker codes
    std::string unsupported_reason;
    std::string remediation;
    J raw_params;
    J normalized_params;     // @stage: replaced by producer's logical output
    std::string stage_spec_sha256;
    std::vector<std::string> declared_inputs;
    std::vector<std::string> declared_outputs;
    std::set<std::string> directory_inputs, directory_outputs;
    std::map<std::string, std::uint64_t> external_input_bytes;
    std::map<std::string, std::string> external_input_sha256;
    ResourceEstimate estimate;
    PermissionLevel required_permission{PermissionLevel::Read};
};

struct ParsedPlan {
    std::string workflow_id;
    std::string description;
    std::uint64_t seed{42};
    TransactionMode transaction{TransactionMode::Resumable};
    std::uint64_t max_output_bytes{1024ULL << 20};
    double max_estimated_seconds{3600.0};
    std::uint64_t max_vram_mib{kGpuBudgetCapMiB};
    unsigned max_stages{static_cast<unsigned>(kMaxStages)};
    J canonical_spec;
    std::string spec_sha256;
    std::string plan_id;
    std::vector<PlannedStage> stages; // spec order
    std::vector<std::size_t> execution_order; // topological indices into stages
    bool can_execute{true};
    std::vector<std::string> global_blockers;
    std::uint64_t total_output_bytes_min{0};
    std::uint64_t total_output_bytes_max{0};
    double total_seconds_min{0.0};
    double total_seconds_max{0.0};
    std::uint64_t peak_vram_bytes{0};
    std::uint64_t peak_ram_bytes{0};
    bool gpu_required{false};
    std::optional<std::string> gpu_probe;
};

J unwrap_plan_if_frozen(const J& input) {
    if (!input.is_object()) fail_issue("invalid_request", "Workflow input must be a JSON object.");
    if (input.contains("schema") && input.at("schema") == "meshyni.workflow_plan.v1" &&
        input.contains("canonical_spec")) {
        return input.at("canonical_spec");
    }
    return input;
}

ParsedPlan build_plan_internal(const CapabilityRegistry& registry,
                               const fs::path& project_root,
                               const J& raw_input,
                               const PlanOptions& opts,
                               const std::set<std::string>& resume_skip_existing_outputs = {}) {
#ifdef __linux__
    FD root_fd = open_project_root(project_root);
    const fs::path canonical_root = fs::canonical(project_root);
#else
    fail_issue("unsupported_platform", "Scoped workflow filesystem sandbox requires Linux.");
#endif

    const J spec = unwrap_plan_if_frozen(raw_input);
    if (!spec.is_object()) fail_issue("invalid_request", "Workflow spec must be a JSON object.");

    for (auto it = spec.begin(); it != spec.end(); ++it) {
        static const std::unordered_set<std::string> allowed = {
            "schema", "version", "workflow_id", "description", "seed", "transaction", "budgets", "stages"
        };
        if (allowed.find(it.key()) == allowed.end())
            fail_issue("invalid_request", "Unknown top-level workflow field: " + it.key());
    }

    if (!spec.contains("schema") && !spec.contains("version"))
        fail_issue("invalid_request", "Workflow spec must declare 'schema': 'meshyni.workflow.v1'.");
    if (spec.contains("schema") && spec.at("schema") != kWorkflowSchemaVersion)
        fail_issue("invalid_request", "Unsupported workflow schema; expected '" + std::string(kWorkflowSchemaVersion) + "'.");
    if (spec.contains("version") && (!spec.at("version").is_number_integer() || spec.at("version").get<std::int64_t>() != 1))
        fail_issue("invalid_request", "Unsupported workflow version; expected integer 1.");

    if (!spec.contains("workflow_id") || !spec.at("workflow_id").is_string())
        fail_issue("invalid_request", "Workflow spec requires string 'workflow_id'.");
    const std::string workflow_id = spec.at("workflow_id").get<std::string>();
    if (!valid_stage_id(workflow_id))
        fail_issue("invalid_request", "workflow_id must be 1..64 alphanumeric/._- characters.");

    ParsedPlan plan;
    plan.workflow_id = workflow_id;
    if (spec.contains("description")) {
        if (!spec.at("description").is_string() ||
            (!spec.at("description").get_ref<const std::string&>().empty() &&
             !valid_printable_label(spec.at("description").get_ref<const std::string&>(), 512)))
            fail_issue("invalid_request", "description must be at most 512 printable characters.");
        plan.description = spec.at("description").get<std::string>();
    }
    if (spec.contains("seed")) {
        if (!spec.at("seed").is_number_unsigned() &&
            (!spec.at("seed").is_number_integer() || spec.at("seed").get<std::int64_t>() < 0))
            fail_issue("invalid_request", "seed must be an unsigned integer.");
        plan.seed = spec.at("seed").get<std::uint64_t>();
    }
    if (spec.contains("transaction")) {
        if (!spec.at("transaction").is_string())
            fail_issue("invalid_request", "transaction must be 'resumable' or 'atomic'.");
        const std::string& tx = spec.at("transaction").get_ref<const std::string&>();
        if (tx == "resumable") plan.transaction = TransactionMode::Resumable;
        else if (tx == "atomic") plan.transaction = TransactionMode::Atomic;
        else fail_issue("invalid_request", "transaction must be 'resumable' or 'atomic'.");
    }

    bool requested_vram_over_headroom = false;
    std::uint64_t requested_vram_mib = kGpuBudgetCapMiB;
    if (spec.contains("budgets")) {
        const J& b = spec.at("budgets");
        if (!b.is_object()) fail_issue("invalid_request", "budgets must be an object.");
        for (auto it = b.begin(); it != b.end(); ++it) {
            static const std::unordered_set<std::string> bkeys = {
                "max_output_bytes", "max_estimated_seconds", "max_vram_mib", "max_stages"
            };
            if (bkeys.find(it.key()) == bkeys.end())
                fail_issue("invalid_request", "Unknown budget field: " + it.key());
        }
        if (b.contains("max_output_bytes")) {
            if (!b.at("max_output_bytes").is_number_integer() || b.at("max_output_bytes").get<std::int64_t>() < 0)
                fail_issue("invalid_request", "budgets.max_output_bytes must be nonnegative integer.");
            plan.max_output_bytes = b.at("max_output_bytes").get<std::uint64_t>();
        }
        if (b.contains("max_estimated_seconds")) {
            if (!b.at("max_estimated_seconds").is_number() ||
                b.at("max_estimated_seconds").get<double>() <= 0.0)
                fail_issue("invalid_request", "budgets.max_estimated_seconds must be positive.");
            plan.max_estimated_seconds = b.at("max_estimated_seconds").get<double>();
        }
        if (b.contains("max_vram_mib")) {
            if (!b.at("max_vram_mib").is_number_integer() || b.at("max_vram_mib").get<std::int64_t>() < 0)
                fail_issue("invalid_request", "budgets.max_vram_mib must be nonnegative integer.");
            requested_vram_mib = b.at("max_vram_mib").get<std::uint64_t>();
            if (requested_vram_mib > kGpuBudgetCapMiB) requested_vram_over_headroom = true;
            plan.max_vram_mib = std::min(requested_vram_mib, kGpuBudgetCapMiB);
        }
        if (b.contains("max_stages")) {
            if (!b.at("max_stages").is_number_integer() || b.at("max_stages").get<std::int64_t>() < 1 ||
                b.at("max_stages").get<std::int64_t>() > static_cast<std::int64_t>(kMaxStages))
                fail_issue("invalid_request", "budgets.max_stages must be in [1, 64].");
            plan.max_stages = b.at("max_stages").get<unsigned>();
        }
    }

    if (!spec.contains("stages") || !spec.at("stages").is_array())
        fail_issue("invalid_request", "Workflow spec requires 'stages' array.");
    const J& raw_stages = spec.at("stages");
    if (raw_stages.empty() || raw_stages.size() > kMaxStages)
        fail_issue("limit_exceeded", "Workflow must contain 1..64 stages.");
    if (raw_stages.size() > plan.max_stages)
        fail_issue("limit_exceeded", "Workflow stage count exceeds declared budgets.max_stages.");

    std::map<std::string, std::size_t> stage_index_by_id;
    plan.stages.reserve(raw_stages.size());

    for (std::size_t i = 0; i < raw_stages.size(); ++i) {
        const J& rs = raw_stages[i];
        if (!rs.is_object()) fail_issue("invalid_request", "Each stage entry must be an object.");
        for (auto it = rs.begin(); it != rs.end(); ++it) {
            static const std::unordered_set<std::string> skeys = {
                "id", "op", "depends_on", "params", "checkpoint"
            };
            if (skeys.find(it.key()) == skeys.end())
                fail_issue("invalid_request", "Unknown stage field: " + it.key());
        }
        if (!rs.contains("id") || !rs.at("id").is_string())
            fail_issue("invalid_request", "Stage missing string 'id'.");
        const std::string sid = rs.at("id").get<std::string>();
        if (!valid_stage_id(sid))
            fail_issue("invalid_request", "Invalid stage id: " + sid);
        if (!stage_index_by_id.emplace(sid, i).second)
            fail_issue("duplicate_stage_id", "Duplicate stage id: " + sid, sid);

        if (!rs.contains("op") || !rs.at("op").is_string())
            fail_issue("invalid_request", "Stage missing string 'op'.", sid);
        const std::string op_id = rs.at("op").get<std::string>();

        const RegisteredOperation* reg_op = registry.find(op_id);
        if (!reg_op) {
            fail_issue("unknown_operation",
                       "Unknown workflow operation '" + op_id + "' in stage '" + sid + "'.",
                       sid, "Query 'meshyni capabilities' for supported and planned operations.");
        }
        if (!rs.contains("params") || !rs.at("params").is_object())
            fail_issue("invalid_request", "Stage missing object 'params'.", sid);

        PlannedStage ps;
        ps.id = sid;
        ps.op_id = op_id;
        ps.spec_index = i;
        ps.checkpoint = rs.value("checkpoint", true);
        if (rs.contains("checkpoint") && !rs.at("checkpoint").is_boolean())
            fail_issue("invalid_request", "Stage 'checkpoint' must be boolean.", sid);
        if (!ps.checkpoint) fail_issue("unsupported_feature", "Checkpoint-free workflow stages are not supported.", sid,
                                      "Remove checkpoint:false to retain verified, resumable output receipts.");
        ps.raw_params = rs.at("params");
        ps.required_permission = reg_op->descriptor.permission;

        if (rs.contains("depends_on")) {
            if (!rs.at("depends_on").is_array())
                fail_issue("invalid_request", "Stage 'depends_on' must be an array of stage ids.", sid);
            for (const auto& d : rs.at("depends_on")) {
                if (!d.is_string() || !valid_stage_id(d.get_ref<const std::string&>()))
                    fail_issue("invalid_request", "Invalid stage id in depends_on.", sid);
                ps.explicit_depends_on.push_back(d.get<std::string>());
            }
        }

        if (reg_op->descriptor.status == SupportStatus::Unsupported) {
            ps.is_supported = false;
            ps.unsupported_reason = reg_op->descriptor.unsupported_reason;
            ps.remediation = reg_op->descriptor.remediation;
            ps.blockers.push_back("unsupported_operation");
            ps.normalized_params = ps.raw_params;
            // Still validate path syntax of any output/input strings so escapes can never hide in unsupported stages.
            for (const auto& role : reg_op->descriptor.output_roles) {
                if (ps.raw_params.contains(role) && ps.raw_params.at(role).is_string()) {
                    const std::string& s = ps.raw_params.at(role).get_ref<const std::string&>();
                    if (!parse_run_artifact_rel(s, sid)) (void)split_relative_segments(s, sid);
                    ps.declared_outputs.push_back(s);
                }
            }
            for (const auto& role : reg_op->descriptor.input_roles) {
                if (ps.raw_params.contains(role) && ps.raw_params.at(role).is_string()) {
                    const std::string& s = ps.raw_params.at(role).get_ref<const std::string&>();
                    if (!parse_stage_ref(s)) (void)split_relative_segments(s, sid);
                }
            }
        } else {
            ps.is_supported = true;
            ps.normalized_params = validate_and_normalize_params(reg_op->descriptor, ps.raw_params, sid);
            ps.gpu_required = operation_requires_cuda(reg_op->descriptor, ps.normalized_params);
            for (const auto& role : reg_op->descriptor.output_roles) {
                if (ps.normalized_params.contains(role) && ps.normalized_params.at(role).is_string()) {
                    ps.declared_outputs.push_back(ps.normalized_params.at(role).get<std::string>());
                }
            }
        }
        for (const auto& role : reg_op->descriptor.output_roles)
            if (directory_role(reg_op->descriptor, role) && ps.normalized_params.contains(role) &&
                ps.normalized_params.at(role).is_string())
                ps.directory_outputs.insert(ps.normalized_params.at(role).get<std::string>());
        plan.stages.push_back(std::move(ps));
    }

    // Check unique outputs across workflow stages and build output producer lookup
    std::map<std::string, std::size_t> producer_by_output;
    for (std::size_t i = 0; i < plan.stages.size(); ++i) {
        for (const auto& out_rel : plan.stages[i].declared_outputs) {
            auto [it, inserted] = producer_by_output.emplace(out_rel, i);
            if (!inserted) {
                fail_issue("output_conflict",
                           "Multiple stages declare the same output path: " + out_rel,
                           plan.stages[i].id,
                           "Assign distinct output paths per stage.");
            }
        }
    }

    // Collect explicit and @stage:<id>.output dependency edges
    const std::size_t n = plan.stages.size();
    std::vector<std::set<std::size_t>> adj(n);
    std::vector<std::set<std::size_t>> preds(n);
    std::vector<std::size_t> indegree(n, 0);

    auto add_dep = [&](std::size_t from_idx, std::size_t to_idx) {
        if (from_idx == to_idx)
            fail_issue("dependency_cycle", "Stage cannot depend on itself: " + plan.stages[to_idx].id, plan.stages[to_idx].id);
        if (adj[from_idx].insert(to_idx).second) {
            preds[to_idx].insert(from_idx);
            ++indegree[to_idx];
        }
    };

    for (std::size_t i = 0; i < n; ++i) {
        auto& st = plan.stages[i];
        const auto* reg_op = registry.find(st.op_id);
        for (const auto& dep_id : st.explicit_depends_on) {
            auto it = stage_index_by_id.find(dep_id);
            if (it == stage_index_by_id.end()) {
                fail_issue("missing_dependency",
                           "Stage '" + st.id + "' depends_on unknown stage '" + dep_id + "'.",
                           st.id, "Declare stage '" + dep_id + "' or fix depends_on.");
            }
            add_dep(it->second, i);
        }
        // Scan input_roles for @stage:<id>.output
        auto resolve_ref_str = [&](const std::string& val, const std::string& field_name) -> std::string {
            if (auto ref = parse_stage_ref(val)) {
                auto it = stage_index_by_id.find(ref->stage);
                if (it == stage_index_by_id.end())
                    fail_issue("missing_dependency", "Stage references unknown stage '" + ref->stage + "' in '" + field_name + "'.", st.id);
                const auto& prod = plan.stages[it->second];
                const auto& producer_desc = registry.find(prod.op_id)->descriptor;
                std::string out_role = ref->role;
                // Preserve legacy .output for producers with a sole non-named
                // output; explicit roles disambiguate multi-artifact stages.
                if (out_role == "output" &&
                    std::find(producer_desc.output_roles.begin(), producer_desc.output_roles.end(), out_role) == producer_desc.output_roles.end()
                    && prod.declared_outputs.size() == 1) {
                    for (const auto& role : producer_desc.output_roles)
                        if (prod.normalized_params.contains(role) && prod.normalized_params.at(role).is_string()) out_role = role;
                }
                if (std::find(producer_desc.output_roles.begin(), producer_desc.output_roles.end(), out_role) == producer_desc.output_roles.end() ||
                    !prod.normalized_params.contains(out_role) || !prod.normalized_params.at(out_role).is_string())
                    fail_issue("invalid_dependency", "Unknown or absent output role '" + ref->role + "' on stage '" + prod.id + "'.", st.id);
                const auto output = prod.normalized_params.at(out_role).get<std::string>();
                if (directory_role(producer_desc,out_role) != directory_role(reg_op->descriptor,field_name))
                    fail_issue("invalid_dependency", "Directory/file output role type mismatch.", st.id);
                add_dep(it->second, i);
                return output;
            }
            return val;
        };

        for (const auto& role : reg_op->descriptor.input_roles) {
            if (!st.normalized_params.contains(role)) continue;
            auto& val = st.normalized_params[role];
            auto check_resolved_ext = [&](const std::string& resolved) {
                if (role == "textures") return;
                const std::string actual = parse_run_artifact_rel(resolved).value_or(resolved);
                const std::string ext = extension_lower(fs::path(actual));
                auto allowed = [&](std::initializer_list<const char*> ok) {
                    for (const char* x : ok) if (ext == x) return true;
                    return false;
                };
                if ((st.op_id == "scene.inspect" || st.op_id == "model.topology" ||
                     (st.op_id == "scene.edit" && resolved != "@new") || st.op_id == "render.sequence") &&
                    !allowed({".json"})) {
                    fail_issue("invalid_params", "Resolved input '" + resolved + "' must have .json extension.", st.id);
                }
                if ((st.op_id == "rig.inspect" || st.op_id == "rig.pose") && !allowed({".gltf", ".glb"})) {
                    fail_issue("invalid_params", "Resolved rig input '" + resolved + "' must be .gltf or .glb.", st.id);
                }
                if ((st.op_id == "asset.inspect" || st.op_id == "asset.convert" || st.op_id == "render.preview" ||
                     st.op_id == "render.trace" || st.op_id == "render.raster") &&
                    !allowed({".obj", ".gltf", ".glb", ".json"})) {
                    fail_issue("invalid_params", "Resolved asset input '" + resolved + "' has unsupported extension: " + ext, st.id);
                }
            };
            if (val.is_string()) {
                const std::string resolved = resolve_ref_str(val.get<std::string>(), role);
                val = resolved;
                if (!(st.op_id == "scene.edit" && resolved == "@new")) {
                    check_resolved_ext(resolved);
                    st.declared_inputs.push_back(resolved);
                    if (directory_role(reg_op->descriptor, role)) st.directory_inputs.insert(resolved);
                }
            } else if (val.is_array()) {
                for (auto& item : val) {
                    if (!item.is_string()) fail_issue("invalid_params","Input role array elements must be paths.",st.id);
                    if (item.is_string()) {
                        const std::string resolved = resolve_ref_str(item.get<std::string>(), role);
                        item = resolved;
                        check_resolved_ext(resolved);
                        st.declared_inputs.push_back(resolved);
                    if (directory_role(reg_op->descriptor, role)) st.directory_inputs.insert(resolved);
                    }
                }
            }
        }
    }

    // Kahn topological sort preserving spec index order where dependencies allow
    std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> pq;
    for (std::size_t i = 0; i < n; ++i) {
        if (indegree[i] == 0) pq.push(i);
    }
    while (!pq.empty()) {
        const std::size_t u = pq.top();
        pq.pop();
        plan.execution_order.push_back(u);
        for (const std::size_t v : adj[u]) {
            if (--indegree[v] == 0) pq.push(v);
        }
    }
    if (plan.execution_order.size() != n)
        fail_issue("dependency_cycle", "Workflow stages contain a dependency cycle.");

    // Compute transitive ancestors per stage
    std::vector<std::set<std::size_t>> ancestors(n);
    for (const std::size_t u : plan.execution_order) {
        for (const std::size_t p : preds[u]) {
            ancestors[u].insert(p);
            ancestors[u].insert(ancestors[p].begin(), ancestors[p].end());
        }
    }

    // Record ordered dependencies, verify inputs/outputs/permissions/estimates
    std::map<std::string, std::uint64_t> estimated_produced_bytes;
    for (const std::size_t idx : plan.execution_order) {
        auto& st = plan.stages[idx];
        const auto* reg_op = registry.find(st.op_id);
        for (const std::size_t p : preds[idx]) st.dependencies.push_back(plan.stages[p].id);

        // Permission check
        if (!opts.permissions.allow_write) {
            st.permission_ok = false;
            st.blockers.push_back("permission_denied");
            if (st.remediation.empty()) st.remediation = "Re-run with --allow-write permission.";
        } else if (st.required_permission == PermissionLevel::Render && !opts.permissions.allow_render) {
            st.permission_ok = false;
            st.blockers.push_back("permission_denied");
            if (st.remediation.empty()) st.remediation = "Re-run with --allow-render permission.";
        }
        if (st.gpu_required && !opts.permissions.allow_cuda) {
            st.permission_ok = false;
            st.blockers.push_back("permission_denied");
            st.remediation = "Re-run with --allow-cuda permission or switch backend/denoiser to CPU.";
        }

        // Input existence & dependency causality check
        for (const auto& in_rel : st.declared_inputs) {
            auto pit = producer_by_output.find(in_rel);
            if (pit != producer_by_output.end()) {
                if (ancestors[idx].find(pit->second) == ancestors[idx].end()) {
                    st.dependencies_ok = false;
                    st.blockers.push_back("missing_dependency");
                    st.remediation = "Add '" + plan.stages[pit->second].id + "' to depends_on or use @stage:" +
                                     plan.stages[pit->second].id + ".output.";
                } else {
                    if (st.directory_inputs.contains(in_rel) != plan.stages[pit->second].directory_outputs.contains(in_rel))
                        fail_issue("invalid_dependency", "Generated input type differs from upstream output.", st.id);
                    auto eit = estimated_produced_bytes.find(in_rel);
                    if (eit != estimated_produced_bytes.end()) st.external_input_bytes[in_rel] = eit->second;
                }
                continue;
            }
            if (parse_run_artifact_rel(in_rel, st.id)) {
                st.dependencies_ok = false;
                st.blockers.push_back("missing_dependency");
                st.remediation = "Input '" + in_rel + "' has no upstream producer stage.";
                continue;
            }
#ifdef __linux__
            try {
                auto hashed = [&]() -> std::pair<std::string,std::uint64_t> {
                    if (!st.directory_inputs.contains(in_rel))
                        return hash_regular_rel_sha256(root_fd.n,in_rel,kMaxInputBytes,st.id);
                    auto receipt = directory_receipt(root_fd.n,in_rel,st.id);
                    return {receipt.at("sha256").get<std::string>(), receipt.at("bytes").get<std::uint64_t>()};
                }();
                st.external_input_bytes[in_rel] = hashed.second;
                st.external_input_sha256[in_rel] = hashed.first;
                if (st.op_id == "scene.edit" && st.normalized_params.contains("batch") &&
                    st.normalized_params.at("batch") == in_rel && hashed.second > kMaxBatchBytes) {
                    fail_issue("limit_exceeded", "scene.edit batch JSON exceeds 65536 bytes: " + in_rel, st.id);
                }
            } catch (const WorkflowIssue& e) {
                if (e.code == "path_error" || e.code == "limit_exceeded") throw;
                st.dependencies_ok = false;
                st.blockers.push_back(e.code);
                if (st.remediation.empty())
                    st.remediation = "Ensure regular input file '" + in_rel + "' exists inside project root.";
            }
#endif
        }

        // Output no-clobber preflight check (skip @run: because run_dir is fresh, and skip resumed completed outputs)
        for (const auto& out_rel : st.declared_outputs) {
            if (parse_run_artifact_rel(out_rel, st.id)) continue;
            if (resume_skip_existing_outputs.count(out_rel)) continue;
#ifdef __linux__
            try {
                auto target = resolve_dir_target(root_fd.n, out_rel, false, st.id);
                if (path_exists_nofollow(target.parent.n, target.leaf)) {
                    st.resource_ok = false;
                    st.blockers.push_back("already_exists");
                    if (st.remediation.empty())
                        st.remediation = "Output '" + out_rel + "' already exists; choose a new filename or use @run:.";
                }
            } catch (const WorkflowIssue& e) {
                if (e.code == "path_error") throw;
                st.resource_ok = false;
                st.blockers.push_back(e.code);
            }
#endif
        }

        // Grounded resource estimate
        if (reg_op->estimator) {
            st.estimate = reg_op->estimator(st.normalized_params, project_root, st.external_input_bytes);
        } else {
            st.estimate = default_estimate_from_desc(reg_op->descriptor, st.normalized_params, st.external_input_bytes);
        }
        for (const auto& out_rel : st.declared_outputs) {
            estimated_produced_bytes[out_rel] = st.estimate.estimated_output_bytes_max;
        }

        if (st.estimate.estimated_vram_bytes > plan.max_vram_mib * 1024ULL * 1024ULL) {
            st.resource_ok = false;
            st.blockers.push_back("vram_budget_exceeded");
            st.remediation = "Reduce resolution or scene complexity to stay within " +
                             std::to_string(plan.max_vram_mib) + " MiB VRAM budget (leaving 1536 MiB free).";
        }

        plan.total_output_bytes_min += st.estimate.estimated_output_bytes_min;
        plan.total_output_bytes_max += st.estimate.estimated_output_bytes_max;
        plan.total_seconds_min += st.estimate.estimated_seconds_min;
        plan.total_seconds_max += st.estimate.estimated_seconds_max;
        plan.peak_vram_bytes = std::max(plan.peak_vram_bytes, st.estimate.estimated_vram_bytes);
        plan.peak_ram_bytes = std::max(plan.peak_ram_bytes, st.estimate.estimated_ram_bytes);
        if (st.gpu_required) plan.gpu_required = true;

        if (!st.is_supported || !st.permission_ok || !st.dependencies_ok || !st.resource_ok) {
            plan.can_execute = false;
        }
    }

    if (requested_vram_over_headroom) {
        plan.can_execute = false;
        plan.global_blockers.push_back("vram_headroom_policy_violated");
    }
    if (plan.total_output_bytes_max > plan.max_output_bytes) {
        plan.can_execute = false;
        plan.global_blockers.push_back("output_size_budget_exceeded");
    }
    if (plan.total_seconds_max > plan.max_estimated_seconds) {
        plan.can_execute = false;
        plan.global_blockers.push_back("time_budget_exceeded");
    }
#ifdef __linux__
    {
        std::error_code ec;
        const auto sp = fs::space(canonical_root, ec);
        if (!ec && sp.available < plan.total_output_bytes_max * 2ULL + 65536ULL) {
            plan.can_execute = false;
            plan.global_blockers.push_back("insufficient_disk_space");
        }
    }
#endif

    if (opts.probe_gpu || plan.gpu_required) {
        plan.gpu_probe = rt::cuda_diagnostic();
    }

    // Build canonical spec and compute deterministic SHA-256 identities
    J canon_stages = J::array();
    for (const auto& st : plan.stages) {
        // Canonical specs must be valid source specs when reopened with @resume.
        // Keep typed dependency references, rather than replacing them with internal @run paths.
        J canonical_params = st.normalized_params;
        const auto* operation = registry.find(st.op_id);
        for (const auto& role : operation->descriptor.input_roles) {
            if (!st.raw_params.contains(role)) continue;
            const auto& original = st.raw_params.at(role);
            if ((original.is_string() && parse_stage_ref(original.get<std::string>())) ||
                (original.is_array() && std::any_of(original.begin(), original.end(), [](const J& x) {
                    return x.is_string() && parse_stage_ref(x.get<std::string>()).has_value();
                }))) canonical_params[role] = original;
        }
        canon_stages.push_back({
            {"id", st.id},
            {"op", st.op_id},
            {"depends_on", st.dependencies},
            {"params", std::move(canonical_params)},
            {"checkpoint", st.checkpoint}
        });
    }
    plan.canonical_spec = {
        {"schema", std::string(kWorkflowSchemaVersion)},
        {"workflow_id", plan.workflow_id},
        {"description", plan.description},
        {"seed", plan.seed},
        {"transaction", to_string(plan.transaction)},
        {"budgets", {
            {"max_output_bytes", plan.max_output_bytes},
            {"max_estimated_seconds", plan.max_estimated_seconds},
            {"max_vram_mib", plan.max_vram_mib},
            {"max_stages", plan.max_stages}
        }},
        {"stages", std::move(canon_stages)}
    };
    plan.spec_sha256 = sha256_string(plan.canonical_spec.dump());

    J order_names = J::array();
    for (std::size_t idx : plan.execution_order) {
        order_names.push_back(plan.stages[idx].id);
        plan.stages[idx].stage_spec_sha256 = sha256_string(J{
            {"id", plan.stages[idx].id},
            {"op", plan.stages[idx].op_id},
            {"depends_on", plan.stages[idx].dependencies},
            {"params", plan.stages[idx].normalized_params},
            {"checkpoint", plan.stages[idx].checkpoint}
        }.dump());
    }
    plan.plan_id = sha256_string(J{
        {"capabilities_schema", std::string(kCapabilitiesSchemaVersion)},
        {"engine_version", std::string(meshyni::version())},
        {"spec_sha256", plan.spec_sha256},
        {"execution_order", order_names}
    }.dump());

    return plan;
}

J plan_to_json(const ParsedPlan& plan, const PlanOptions& opts) {
    J order_names = J::array();
    for (std::size_t idx : plan.execution_order) order_names.push_back(plan.stages[idx].id);

    J stages_json = J::array();
    J diagnostics = J::array();
    for (const auto& st : plan.stages) {
        J ext_inputs = J::object();
        for (const auto& kv : st.external_input_sha256) {
            ext_inputs[kv.first] = {{"sha256", kv.second}, {"bytes", st.external_input_bytes.at(kv.first)}};
        }
        stages_json.push_back({
            {"id", st.id},
            {"op", st.op_id},
            {"stage_spec_sha256", st.stage_spec_sha256},
            {"supported", st.is_supported},
            {"required_permission", to_string(st.required_permission)},
            {"gpu_required", st.gpu_required},
            {"permission_ok", st.permission_ok},
            {"dependencies_ok", st.dependencies_ok},
            {"resource_ok", st.resource_ok},
            {"dependencies", st.dependencies},
            {"declared_inputs", st.declared_inputs},
            {"declared_outputs", st.declared_outputs},
            {"directory_inputs", st.directory_inputs},
            {"directory_outputs", st.directory_outputs},
            {"external_input_hashes", std::move(ext_inputs)},
            {"normalized_params", st.normalized_params},
            {"checkpoint", st.checkpoint},
            {"estimates", {
                {"output_bytes_min", st.estimate.estimated_output_bytes_min},
                {"output_bytes_max", st.estimate.estimated_output_bytes_max},
                {"output_size_confidence", st.estimate.output_size_confidence},
                {"seconds_min", st.estimate.estimated_seconds_min},
                {"seconds_max", st.estimate.estimated_seconds_max},
                {"time_basis", st.estimate.time_basis},
                {"vram_bytes", st.estimate.estimated_vram_bytes},
                {"ram_bytes", st.estimate.estimated_ram_bytes},
                {"gpu_required", st.estimate.gpu_required}
            }},
            {"blockers", st.blockers},
            {"unsupported_reason", st.unsupported_reason.empty() ? J(nullptr) : J(st.unsupported_reason)},
            {"remediation", st.remediation.empty() ? J(nullptr) : J(st.remediation)}
        });
        if (!st.blockers.empty() || !st.is_supported) {
            diagnostics.push_back({
                {"stage_id", st.id},
                {"op", st.op_id},
                {"supported", st.is_supported},
                {"blockers", st.blockers},
                {"unsupported_reason", st.unsupported_reason.empty() ? J(nullptr) : J(st.unsupported_reason)},
                {"remediation", st.remediation.empty() ? J(nullptr) : J(st.remediation)}
            });
        }
    }

    return {
        {"ok", true},
        {"schema", "meshyni.workflow_plan.v1"},
        {"capabilities_schema", std::string(kCapabilitiesSchemaVersion)},
        {"engine_version", std::string(meshyni::version())},
        {"workflow_id", plan.workflow_id},
        {"description", plan.description},
        {"plan_id", plan.plan_id},
        {"spec_sha256", plan.spec_sha256},
        {"transaction", to_string(plan.transaction)},
        {"can_execute", plan.can_execute},
        {"preflight_passed", plan.can_execute},
        {"permissions_checked", {
            {"allow_write", opts.permissions.allow_write},
            {"allow_render", opts.permissions.allow_render},
            {"allow_cuda", opts.permissions.allow_cuda}
        }},
        {"execution_order", std::move(order_names)},
        {"estimates", {
            {"total_output_bytes_min", plan.total_output_bytes_min},
            {"total_output_bytes_max", plan.total_output_bytes_max},
            {"total_seconds_min", plan.total_seconds_min},
            {"total_seconds_max", plan.total_seconds_max},
            {"peak_vram_bytes", plan.peak_vram_bytes},
            {"peak_ram_bytes", plan.peak_ram_bytes},
            {"gpu_required", plan.gpu_required},
            {"vram_budget_cap_mib", plan.max_vram_mib},
            {"required_free_vram_headroom_mib", kGpuHeadroomMiB}
        }},
        {"gpu_probe", plan.gpu_probe ? J(*plan.gpu_probe) : J(nullptr)},
        {"global_blockers", plan.global_blockers},
        {"stage_diagnostics", std::move(diagnostics)},
        {"stages", std::move(stages_json)},
        {"canonical_spec", plan.canonical_spec}
    };
}

[[noreturn]] void throw_preflight_failure(const ParsedPlan& plan, const PlanOptions& opts) {
    const J pj = plan_to_json(plan, opts);
    for (const auto& st : plan.stages) {
        if (!st.blockers.empty()) {
            const std::string& code = st.blockers.front();
            const std::string msg = !st.unsupported_reason.empty()
                                        ? st.unsupported_reason
                                        : ("Stage '" + st.id + "' (" + st.op_id + ") blocked by: " + code);
            fail_issue(code, msg, st.id, st.remediation,
                       J{{"stage_diagnostics", pj.at("stage_diagnostics")},
                         {"global_blockers", pj.at("global_blockers")}}.dump());
        }
    }
    const std::string gcode = plan.global_blockers.empty() ? "preflight_failed" : plan.global_blockers.front();
    fail_issue(gcode, "Workflow failed global resource/budget preflight: " + gcode, {}, {},
               J{{"global_blockers", pj.at("global_blockers")}}.dump());
}

std::string read_spec_text_from_root(int root_fd, std::string_view spec_rel) {
#ifdef __linux__
    FD fd = open_regular_file(root_fd, spec_rel, kMaxSpecBytes);
    return read_fd_bytes(fd.n, kMaxSpecBytes);
#else
    (void)root_fd; (void)spec_rel;
    fail_issue("unsupported_platform", "Linux required.");
#endif
}

} // namespace

std::string to_string(TransactionMode m) {
    return m == TransactionMode::Atomic ? "atomic" : "resumable";
}

CapabilityRegistry builtin_workflow_registry() {
    auto reg = CapabilityRegistry::builtin();
    attach_builtin_handlers(reg);
    character_workflow::register_operations(reg);
    shot_timeline::register_timeline_operations(reg);
    shot_sequence::register_sequence_operations(reg);
    return reg;
}

WorkflowEngine::WorkflowEngine(CapabilityRegistry registry)
    : registry_(std::move(registry)) {}

J WorkflowEngine::plan_json(const fs::path& project_root, const J& spec, const PlanOptions& opts) const {
    const auto plan = build_plan_internal(registry_, project_root, spec, opts);
    return plan_to_json(plan, opts);
}

J WorkflowEngine::plan_from_root(const fs::path& project_root, std::string_view spec_rel_or_inline,
                                 bool spec_is_inline_json, std::string_view new_plan_rel_output,
                                 const PlanOptions& opts) const {
#ifdef __linux__
    FD root_fd = open_project_root(project_root);
    const std::string raw = spec_is_inline_json
                                ? std::string(spec_rel_or_inline)
                                : read_spec_text_from_root(root_fd.n, spec_rel_or_inline);
    const J spec_json = parse_bounded_json(raw, kMaxSpecBytes, 4096, "workflow spec");
    const auto plan = build_plan_internal(registry_, project_root, spec_json, opts);
    J out = plan_to_json(plan, opts);
    if (!new_plan_rel_output.empty()) {
        if (!opts.permissions.allow_write) {
            const auto target = resolve_dir_target(root_fd.n, new_plan_rel_output, false);
            if (path_exists_nofollow(target.parent.n, target.leaf)) fail_issue("already_exists", "Plan already exists.");
            fail_issue("permission_denied", "Saving a plan requires --allow-write; use @stdout for a read-only dry run.");
        }
        out["plan_output"] = std::string(new_plan_rel_output);
        publish_json_file_no_clobber(root_fd.n, new_plan_rel_output, out.dump(2) + "\n");
    }
    return out;
#else
    (void)project_root; (void)spec_rel_or_inline; (void)spec_is_inline_json;
    (void)new_plan_rel_output; (void)opts;
    fail_issue("unsupported_platform", "Linux required.");
#endif
}

J WorkflowEngine::inspect_run(const fs::path& project_root, const std::string& run_dir_rel) const {
#ifdef __linux__
    FD root_fd = open_project_root(project_root);
    FD run_fd = open_existing_dir(root_fd.n, run_dir_rel);
    auto read_in_run = [&](const std::string& leaf, std::size_t cap) -> J {
        FD fd(::openat(run_fd.n, leaf.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
        struct stat st{};
        if (fd.n < 0 || ::fstat(fd.n, &st) != 0 || !S_ISREG(st.st_mode))
            fail_issue("not_found", "Missing or invalid run file: " + leaf);
        return parse_bounded_json(read_fd_bytes(fd.n, cap), cap, 16384, leaf, 2000000);
    };

    const J saved_plan = read_in_run("workflow.plan.json", 4ULL << 20);
    const J manifest = read_in_run("manifest.json", 4ULL << 20);
    FD cp_dir(::openat(run_fd.n, "checkpoints", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (cp_dir.n < 0) fail_issue("invalid_run", "Workflow run missing checkpoints directory.");

    J integrity_issues = J::array();
    J stage_checks = J::array();
    const std::string plan_id = saved_plan.at("plan_id").get<std::string>();

    for (const auto& st : manifest.at("stages")) {
        const std::string sid = st.at("id").get<std::string>();
        if (!valid_stage_id(sid)) fail_issue("invalid_run", "Invalid stage identity in workflow metadata.");
        const std::string cp_name = sid + ".checkpoint.json";
        bool cp_present = path_exists_nofollow(cp_dir.n, cp_name);
        bool cp_valid = false;
        if (cp_present) {
            try {
                FD cfd(::openat(cp_dir.n, cp_name.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
                if (cfd.n < 0) throw std::runtime_error("cannot open checkpoint");
                const J cp = parse_bounded_json(read_fd_bytes(cfd.n, 4ULL << 20), 4ULL << 20, 16384, cp_name, 2000000);
                const auto& stages = saved_plan.at("stages");
                const auto expected = std::find_if(stages.begin(), stages.end(), [&](const J& p){return p.at("id") == sid;});
                if (expected == stages.end()) throw std::runtime_error("stage not found in plan");
                verify_checkpoint_record(root_fd.n, run_dir_rel, cp, *expected, plan_id, saved_plan.at("spec_sha256"));
                cp_valid = true;
            } catch (const std::exception& e) {
                integrity_issues.push_back({{"stage_id", sid}, {"reason", e.what()}});
            }
        }
        if (st.value("status", "") == "completed" || st.value("status", "") == "reused") {
            if (!cp_present || !cp_valid) {
                integrity_issues.push_back({{"stage_id", sid}, {"reason", "completed stage missing valid checkpoint/output"}});
            }
        }
        stage_checks.push_back({
            {"id", sid},
            {"status", st.value("status", "unknown")},
            {"checkpoint_present", cp_present},
            {"checkpoint_verified", cp_valid}
        });
    }

    return {
        {"ok", true},
        {"schema", "meshyni.workflow_inspect.v1"},
        {"run_dir", run_dir_rel},
        {"plan_id", plan_id},
        {"spec_sha256", saved_plan.at("spec_sha256")},
        {"status", manifest.at("status")},
        {"complete", manifest.at("complete")},
        {"transaction", manifest.at("transaction")},
        {"integrity_ok", integrity_issues.empty()},
        {"integrity_issues", std::move(integrity_issues)},
        {"checkpoint_checks", std::move(stage_checks)},
        {"manifest", manifest}
    };
#else
    (void)project_root; (void)run_dir_rel;
    fail_issue("unsupported_platform", "Linux required.");
#endif
}

J WorkflowEngine::execute(const fs::path& project_root, std::string_view spec_or_plan_rel_or_inline,
                          bool spec_is_inline_json, bool reuse_saved_plan_on_resume,
                          const std::string& run_dir_rel, const ExecuteOptions& opts) const {
#ifdef __linux__
    FD root_fd = open_project_root(project_root);
    const fs::path canonical_root = fs::canonical(project_root);
    const auto run_target = resolve_dir_target(root_fd.n, run_dir_rel, false);

    FD run_fd;
    J saved_plan_json;
    J existing_manifest;
    std::set<std::string> resume_skip_outputs;

    if (opts.resume) {
        run_fd = open_existing_dir(root_fd.n, run_dir_rel);
        if (::flock(run_fd.n, LOCK_EX | LOCK_NB) != 0)
            fail_issue("lock_conflict", "Another workflow process owns run directory: " + run_dir_rel);
        auto read_run_meta = [&](const std::string& leaf) -> J {
            FD fd(::openat(run_fd.n, leaf.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
            struct stat st{};
            if (fd.n < 0 || ::fstat(fd.n, &st) != 0 || !S_ISREG(st.st_mode))
                fail_issue("invalid_run", "Run directory missing regular " + leaf);
            return parse_bounded_json(read_fd_bytes(fd.n, 4ULL << 20), 4ULL << 20, 16384, leaf, 2000000);
        };
        saved_plan_json = read_run_meta("workflow.plan.json");
        existing_manifest = read_run_meta("manifest.json");
        if (existing_manifest.value("status", "") == "rolled_back") {
            fail_issue("rolled_back",
                       "Cannot resume a rolled-back atomic workflow run; start a fresh run directory.",
                       {}, "Choose a new run directory.");
        }
        // Check existing checkpoints so preflight won't reject already-committed outputs as clobbering
        FD cp_dir(::openat(run_fd.n, "checkpoints", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (cp_dir.n < 0) fail_issue("invalid_run", "Missing checkpoints directory in run_dir.");
        for (const auto& st : saved_plan_json.at("stages")) {
            const std::string sid = st.at("id").get<std::string>();
            if (!valid_stage_id(sid)) fail_issue("invalid_run", "Invalid stage identity in workflow metadata.");
        const std::string cp_name = sid + ".checkpoint.json";
            if (path_exists_nofollow(cp_dir.n, cp_name)) {
                FD cfd(::openat(cp_dir.n, cp_name.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
                if (cfd.n < 0) fail_issue("checkpoint_mismatch", "Cannot open checkpoint for " + sid, sid);
                const J cp = parse_bounded_json(read_fd_bytes(cfd.n, 4ULL << 20), 4ULL << 20, 16384, cp_name, 2000000);
                verify_checkpoint_record(root_fd.n, run_dir_rel, cp, st, saved_plan_json.at("plan_id"),
                                         saved_plan_json.at("spec_sha256"));
                for (const auto& orec : cp.at("output_files")) {
                    resume_skip_outputs.insert(orec.at("logical_path").get<std::string>());
                }
                for (const auto& drec : cp.at("output_dirs")) {
                    resume_skip_outputs.insert(drec.at("logical_path").get<std::string>());
                }
            }
        }
    } else {
        if (path_exists_nofollow(run_target.parent.n, run_target.leaf)) {
            fail_issue("already_exists",
                       "Run directory already exists (no-clobber): " + run_dir_rel,
                       {}, "Choose a new run directory or pass --resume to continue an existing resumable run.");
        }
    }

    J input_spec_json;
    if (opts.resume && reuse_saved_plan_on_resume) {
        input_spec_json = saved_plan_json.at("canonical_spec");
    } else {
        const std::string raw = spec_is_inline_json
                                    ? std::string(spec_or_plan_rel_or_inline)
                                    : read_spec_text_from_root(root_fd.n, spec_or_plan_rel_or_inline);
        input_spec_json = parse_bounded_json(raw, kMaxSpecBytes, 4096, "workflow spec");
    }

    const PlanOptions popts{opts.permissions, false};
    ParsedPlan plan = build_plan_internal(registry_, project_root, input_spec_json, popts, resume_skip_outputs);
    if (opts.has_transaction_override) {
        plan.transaction = opts.transaction;
    }

    if (opts.resume) {
        if (to_string(plan.transaction) != existing_manifest.value("transaction", "")) {
            fail_issue("plan_mismatch",
                       "Cannot change transaction mode when resuming an existing workflow run.",
                       {}, "Resume with matching transaction mode.");
        }
        if (plan.spec_sha256 != saved_plan_json.at("spec_sha256").get<std::string>() ||
            plan.plan_id != saved_plan_json.at("plan_id").get<std::string>()) {
            fail_issue("plan_mismatch",
                       "Resume spec/plan does not match saved run plan_id; start a fresh run directory.",
                       {}, "Pass @resume or the identical unmodified spec.");
        }
    }

    if (opts.resume || input_spec_json.value("schema","") == "meshyni.workflow_plan.v1") {
        const auto& prior = opts.resume ? saved_plan_json : input_spec_json;
        const auto actual = plan_to_json(plan,popts);
        if (prior.at("plan_id") != plan.plan_id || prior.at("spec_sha256") != plan.spec_sha256 ||
            prior.at("stages").size() != actual.at("stages").size())
            fail_issue("plan_mismatch","Frozen plan no longer matches validated specification.");
        for (std::size_t i=0;i<actual.at("stages").size();++i) {
            if (prior.at("stages").at(i).at("external_input_hashes") != actual.at("stages").at(i).at("external_input_hashes"))
                fail_issue("checkpoint_mismatch","External input changed since the workflow plan was frozen.",
                           actual.at("stages").at(i).at("id").get<std::string>());
        }
    }
    if (!plan.can_execute) throw_preflight_failure(plan, popts);

    std::set<std::string> resolved_outputs;
    for (const auto& st : plan.stages) for (const auto& logical : st.declared_outputs) {
        const auto resolved = resolve_run_output_rel(run_dir_rel,logical);
        // The workflow owns its run directory. Only @run references can
        // address infrastructure-relative artifacts, never metadata paths.
        if (!parse_run_artifact_rel(logical) &&
            (resolved == run_dir_rel || resolved.starts_with(run_dir_rel + "/")))
            fail_issue("path_error", "Use @run: for outputs inside the run directory.", st.id);
        if (!resolved_outputs.insert(resolved).second)
            fail_issue("invalid_output","Two outputs resolve to the same destination.",st.id);
    }
    for (const auto& output : resolved_outputs) {
        auto next = resolved_outputs.lower_bound(output + "/");
        if (next != resolved_outputs.end() && next->starts_with(output + "/"))
            fail_issue("invalid_output","Output paths overlap a managed artifact bundle: " + output);
    }
    // Create run_dir exclusively if not resuming
    if (!opts.resume) {
        if (::mkdirat(run_target.parent.n, run_target.leaf.c_str(), 0700) != 0) {
            if (errno == EEXIST) fail_issue("already_exists", "Run directory appeared concurrently: " + run_dir_rel);
            fail_issue("io_error", "Cannot create workflow run directory: " + run_dir_rel);
        }
        run_fd = open_existing_dir(root_fd.n, run_dir_rel);
        if (::flock(run_fd.n, LOCK_EX | LOCK_NB) != 0)
            fail_issue("lock_conflict", "Cannot lock newly created run directory.");
        if (::mkdirat(run_fd.n, "checkpoints", 0700) != 0 || ::mkdirat(run_fd.n, "artifacts", 0700) != 0)
            fail_issue("io_error", "Cannot create workflow checkpoints/artifacts subdirectories.");
    }

    FD cp_dir(::openat(run_fd.n, "checkpoints", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (cp_dir.n < 0) fail_issue("invalid_run", "Cannot open checkpoints directory.");

    const J frozen_plan_json = plan_to_json(plan, popts);
    if (!opts.resume) {
        write_atomic_replace_in_dir(run_fd.n, "workflow.plan.json", frozen_plan_json.dump(2) + "\n");
    }

    // Track per-stage state in manifest
    std::map<std::string, J> stage_state;
    for (const auto& st : plan.stages) {
        stage_state[st.id] = {
            {"id", st.id},
            {"op", st.op_id},
            {"status", "pending"},
            {"stage_spec_sha256", st.stage_spec_sha256},
            {"outputs", J::array()},
            {"metrics", J::object()},
            {"warnings", J::array()},
            {"elapsed_seconds", 0.0}
        };
    }

    J lineage = J::array();
    if (opts.resume && existing_manifest.contains("lineage") && existing_manifest.at("lineage").is_array()) {
        lineage = existing_manifest.at("lineage");
    }

    std::vector<PublishedOutputRecord> attempt_published;
    std::uint64_t actual_output_bytes = 0;
    auto add_output_bytes = [&](std::uint64_t n,const std::string& sid) {
        if (n > plan.max_output_bytes - actual_output_bytes)
            fail_issue("limit_exceeded","Actual artifact bytes exceed workflow budget.",sid);
        actual_output_bytes += n;
    };

    auto build_manifest = [&](const std::string& status, bool complete, const J& error_obj = nullptr,
                              const J& rolled_back_arr = J::array()) -> J {
        J stages_arr = J::array();
        for (std::size_t idx : plan.execution_order) stages_arr.push_back(stage_state.at(plan.stages[idx].id));
        J m = {
            {"schema", "meshyni.workflow_manifest.v1"},
            {"engine_version", std::string(meshyni::version())},
            {"workflow_id", plan.workflow_id},
            {"plan_id", plan.plan_id},
            {"spec_sha256", plan.spec_sha256},
            {"run_dir", run_dir_rel},
            {"transaction", to_string(plan.transaction)},
            {"status", status},
            {"complete", complete},
            {"stages", std::move(stages_arr)},
            {"lineage", lineage},
            {"estimates", frozen_plan_json.at("estimates")},
            {"actual_output_bytes",actual_output_bytes}
        };
        if (!error_obj.is_null()) m["error"] = error_obj;
        if (!rolled_back_arr.empty()) m["rolled_back_outputs"] = rolled_back_arr;
        return m;
    };

    write_atomic_replace_in_dir(run_fd.n, "manifest.json", build_manifest("running", false).dump(2) + "\n");

    auto rollback_attempt_outputs = [&](std::size_t keep) -> J {
        J rolled = J::array();
        for (auto it = attempt_published.rbegin(); it != attempt_published.rend()-static_cast<std::ptrdiff_t>(keep); ++it) {
            try {
                auto t = resolve_dir_target(root_fd.n, it->rel_path, false);
                struct stat named{};
                if (::fstatat(t.parent.n, t.leaf.c_str(), &named, AT_SYMLINK_NOFOLLOW) != 0 ||
                    named.st_dev != it->device || named.st_ino != it->inode) continue;
                if (it->is_dir) {
                    FD held = open_existing_dir(t.parent.n, t.leaf);
                    if (flat_directory_inventory(t.parent.n, t.leaf, it->stage_id) != it->members) continue;
                    for (const auto& [leaf, contents] : it->members.items()) {
                        if (!same_named_dir(t.parent.n, t.leaf, held.n)) break;
                        const auto [digest, bytes] = hash_regular_rel_sha256(held.n, leaf, 1ULL << 30);
                        if (digest == contents.at("sha256").get<std::string>() && bytes == contents.at("bytes"))
                            ::unlinkat(held.n, leaf.c_str(), 0);
                    }
                    if (!same_named_dir(t.parent.n, t.leaf, held.n) ||
                        ::unlinkat(t.parent.n, t.leaf.c_str(), AT_REMOVEDIR) != 0) continue;
                } else {
                    const auto [digest, bytes] = hash_regular_rel_sha256(t.parent.n, t.leaf, 1ULL << 30);
                    if (digest != it->sha256 || bytes != it->bytes || ::unlinkat(t.parent.n, t.leaf.c_str(), 0) != 0) continue;
                }
                ::fsync(t.parent.n);
                rolled.push_back(it->rel_path);
            } catch (...) { /* Never recursively remove unknown or changed output. */ }
        }
        attempt_published.resize(keep);
        return rolled;
    };
    auto perform_atomic_rollback = [&](const WorkflowIssue& cause) -> J {
        const J rolled = rollback_attempt_outputs(0);
        actual_output_bytes = 0;
        // Remove checkpoints from this atomic run so it cannot be resumed
        for (const auto& st : plan.stages) {
            const std::string cp_name = st.id + ".checkpoint.json";
            ::unlinkat(cp_dir.n, cp_name.c_str(), 0);
            if (stage_state[st.id].value("status", "") == "completed") {
                stage_state[st.id]["status"] = "rolled_back";
            } else if (!cause.stage_id.empty() && st.id == cause.stage_id) {
                stage_state[st.id]["status"] = "failed";
            }
        }
        lineage = J::array();
        const J err_obj = {
            {"code", cause.code},
            {"message", cause.what()},
            {"stage_id", cause.stage_id},
            {"remediation", cause.remediation}
        };
        const J final_manifest = build_manifest("rolled_back", false, err_obj, rolled);
        write_atomic_replace_in_dir(run_fd.n, "manifest.json", final_manifest.dump(2) + "\n");
        return rolled;
    };

    unsigned executed_new = 0;
    unsigned reused_count = 0;

    for (const std::size_t idx : plan.execution_order) {
        const auto& st = plan.stages[idx];
        const std::string cp_name = st.id + ".checkpoint.json";

        // 1. Check checkpoint for resume
        if (opts.resume && path_exists_nofollow(cp_dir.n, cp_name)) {
            FD cfd(::openat(cp_dir.n, cp_name.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC));
            if (cfd.n < 0) fail_issue("checkpoint_mismatch", "Cannot read checkpoint for stage: " + st.id, st.id);
            const J cp = parse_bounded_json(read_fd_bytes(cfd.n, 4ULL << 20), 4ULL << 20, 16384, cp_name, 2000000);
            verify_checkpoint_record(root_fd.n, run_dir_rel, cp, frozen_plan_json.at("stages").at(st.spec_index),
                                     plan.plan_id, plan.spec_sha256);
            for (const auto& rec : cp.at("output_files"))
                add_output_bytes(rec.at("bytes").get<std::uint64_t>(),st.id);
            for (const auto& rec : cp.at("output_dirs"))
                add_output_bytes(inventory_bytes(rec.at("members")),st.id);
            J out_paths = J::array();
            for (const auto& o : st.declared_outputs) out_paths.push_back(resolve_run_output_rel(run_dir_rel, o));
            stage_state[st.id]["status"] = "reused";
            stage_state[st.id]["outputs"] = std::move(out_paths);
            stage_state[st.id]["metrics"] = cp.value("metrics", J::object());
            stage_state[st.id]["warnings"] = cp.value("warnings", J::array());
            ++reused_count;
            continue;
        }

        // 2. Cooperative cancellation or bounded max-stages pause BEFORE executing stage
        if (opts.stop && opts.stop()) {
            if (plan.transaction == TransactionMode::Atomic) {
                WorkflowIssue cancel_err("cancelled", "Atomic workflow run cancelled before completion.", st.id);
                const J rolled = perform_atomic_rollback(cancel_err);
                fail_issue("cancelled", cancel_err.what(), st.id, {},
                           J{{"status", "rolled_back"}, {"rolled_back_outputs", rolled}}.dump());
            }
            const J final_manifest = build_manifest("cancelled", false);
            write_atomic_replace_in_dir(run_fd.n, "manifest.json", final_manifest.dump(2) + "\n");
            return {
                {"ok", true},
                {"schema", "meshyni.workflow_run.v1"},
                {"workflow_id", plan.workflow_id},
                {"plan_id", plan.plan_id},
                {"run_dir", run_dir_rel},
                {"status", "cancelled"},
                {"complete", false},
                {"executed_stages", executed_new},
                {"reused_stages", reused_count},
                {"remaining_stages", plan.execution_order.size() - (executed_new + reused_count)},
                {"manifest", final_manifest}
            };
        }

        if (executed_new >= opts.max_stages) {
            if (plan.transaction == TransactionMode::Atomic) {
                WorkflowIssue pause_err("paused_disallowed", "Atomic workflow cannot pause mid-transaction via max_stages.", st.id);
                const J rolled = perform_atomic_rollback(pause_err);
                fail_issue("paused_disallowed", pause_err.what(), st.id, {},
                           J{{"status", "rolled_back"}, {"rolled_back_outputs", rolled}}.dump());
            }
            const J final_manifest = build_manifest("paused", false);
            write_atomic_replace_in_dir(run_fd.n, "manifest.json", final_manifest.dump(2) + "\n");
            return {
                {"ok", true},
                {"schema", "meshyni.workflow_run.v1"},
                {"workflow_id", plan.workflow_id},
                {"plan_id", plan.plan_id},
                {"run_dir", run_dir_rel},
                {"status", "paused"},
                {"complete", false},
                {"executed_stages", executed_new},
                {"reused_stages", reused_count},
                {"remaining_stages", plan.execution_order.size() - (executed_new + reused_count)},
                {"manifest", final_manifest}
            };
        }

        // 3. Execute stage inside private staging environment
        const auto* reg_op = registry_.find(st.op_id);
        if (!reg_op || !reg_op->executor) {
            WorkflowIssue err("missing_executor", "Operation '" + st.op_id + "' has no bound executor.", st.id);
            if (plan.transaction == TransactionMode::Atomic) {
                const J rolled = perform_atomic_rollback(err);
                fail_issue(err.code, err.what(), st.id, {}, J{{"rolled_back_outputs", rolled}}.dump());
            }
            stage_state[st.id]["status"] = "failed";
            write_atomic_replace_in_dir(run_fd.n, "manifest.json",
                build_manifest("failed", false, {{"code", err.code}, {"message", err.what()}, {"stage_id", st.id}}).dump(2) + "\n");
            throw err;
        }

        // Prepare stage context
        std::vector<StagedOutputFile> staged_files;
        std::vector<std::unique_ptr<StagedDirectory>> created_dirs;
        J input_hashes_arr = J::array();
        std::set<std::string> hashed_inputs_seen;

        std::string stage_tmp_tmpl = fdpath(run_fd.n) + "/.meshyni-work-XXXXXX";
        if (!::mkdtemp(stage_tmp_tmpl.data()))
            fail_issue("io_error", "Cannot allocate stage working directory.", st.id);
        struct WorkDirGuard {
            fs::path path;
            ~WorkDirGuard() {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
        } work_guard{fs::path(stage_tmp_tmpl)};

        StageContext ctx;
        ctx.project_root = canonical_root;
        ctx.run_dir = canonical_root / fs::path(run_dir_rel);
        ctx.stage_work_dir = work_guard.path;
        ctx.allow_cuda = opts.permissions.allow_cuda;
        ctx.should_cancel = opts.stop;

        // New directory-role consumers use an exact pinned directory. Hash the
        // same held FD and retain it for the stage lifetime; never reopen by
        // mutable directory name after validation. Native consumers open
        // declared flat member names relative to this validated directory.
        std::map<std::string,FD> pinned_input_dirs;
        auto consume_input = [&](const std::string& rel_in, bool is_dir) -> fs::path {
            if (std::find(st.declared_inputs.begin(), st.declared_inputs.end(), rel_in) == st.declared_inputs.end() ||
                st.directory_inputs.contains(rel_in) != is_dir)
                fail_issue("operation_contract", "Executor attempted to read undeclared or mistyped input: " + rel_in, st.id);
            const std::string resolved = resolve_run_output_rel(run_dir_rel, rel_in);
            FD* pinned = nullptr;
            if (is_dir) {
                auto it = pinned_input_dirs.find(resolved);
                if (it == pinned_input_dirs.end())
                    it = pinned_input_dirs.emplace(resolved,open_existing_dir(root_fd.n,resolved,st.id)).first;
                pinned = &it->second;
            }
            if (hashed_inputs_seen.insert(resolved).second) {
                auto record = [&]() -> J {
                    if (pinned) return directory_receipt_from_members(resolved,flat_directory_inventory_fd(pinned->n,st.id));
                    const auto [digest,bytes] = hash_regular_rel_sha256(root_fd.n,resolved,kMaxInputBytes,st.id);
                    return {{"rel_path",resolved},{"sha256",digest},{"bytes",bytes}};
                }();
                if (auto expected = st.external_input_sha256.find(rel_in); expected != st.external_input_sha256.end() &&
                    (record.at("sha256").get<std::string>() != expected->second || record.at("bytes").get<std::uint64_t>() != st.external_input_bytes.at(rel_in)))
                    fail_issue("checkpoint_mismatch", "Input changed after preflight: " + rel_in, st.id);
                input_hashes_arr.push_back(std::move(record));
            }
            if (pinned) return fs::path(fdpath(pinned->n)) / ".";
            return resolve_checked_input_path(root_fd.n,canonical_root,resolved,kMaxInputBytes,st.id);
        };
        ctx.resolve_input = [&](const std::string& rel_in) { return consume_input(rel_in,false); };
        ctx.resolve_input_dir = [&](const std::string& rel_in) { return consume_input(rel_in,true); };

        ctx.register_output_file = [&](const std::string& logical_out) -> fs::path {
            if (st.directory_outputs.contains(logical_out))
                fail_issue("operation_contract","Executor tried to publish a directory output as a file.",st.id);

            if (std::find(st.declared_outputs.begin(), st.declared_outputs.end(), logical_out) == st.declared_outputs.end()) {
                fail_issue("invalid_output", "Stage attempted to write undeclared output: " + logical_out, st.id);
            }
            const bool is_run_art = parse_run_artifact_rel(logical_out, st.id).has_value();
            const std::string resolved = resolve_run_output_rel(run_dir_rel, logical_out);
            staged_files.push_back(create_staged_output(root_fd.n, logical_out, resolved, is_run_art, st.id));
            return staged_files.back().staged_path;
        };

        ctx.register_output_dir = [&](const std::string& logical_out) -> fs::path {
            if (!st.directory_outputs.contains(logical_out))
                fail_issue("operation_contract","Executor tried to publish a file output as a directory.",st.id);

            if (std::find(st.declared_outputs.begin(), st.declared_outputs.end(), logical_out) == st.declared_outputs.end()) {
                fail_issue("invalid_output", "Stage attempted to create undeclared output directory: " + logical_out, st.id);
            }
            const bool is_run_art = parse_run_artifact_rel(logical_out, st.id).has_value();
            const std::string resolved = resolve_run_output_rel(run_dir_rel, logical_out);
            auto target = resolve_dir_target(root_fd.n, resolved, is_run_art, st.id);
            if (path_exists_nofollow(target.parent.n, target.leaf))
                fail_issue("already_exists", "Output directory already exists (no-clobber): " + resolved, st.id);
            auto d = std::make_unique<StagedDirectory>();
            d->logical = logical_out; d->rel = resolved; d->destination = target.leaf;
            d->parent = std::move(target.parent);
            std::string tmp = fdpath(d->parent.n) + "/.meshyni-wf-bundle-XXXXXX";
            if (!::mkdtemp(tmp.data())) fail_issue("io_error", "Cannot create private bundle staging directory.", st.id);
            d->private_leaf = fs::path(tmp).filename();
            d->dir = FD(::openat(d->parent.n, d->private_leaf.c_str(), O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC));
            if (d->dir.n < 0) fail_issue("io_error", "Cannot pin private bundle directory.", st.id);
            const fs::path work = fs::path(fdpath(d->dir.n)) / ".";
            created_dirs.push_back(std::move(d));
            return work;

        };

        // Pass resolved normalized params where @run: outputs are preserved in logical form
        // (resolve_input / register_output_* handles mapping transparently)
        const auto before_stage_outputs = attempt_published.size(), before_lineage = lineage.size();
        const auto before_stage_bytes = actual_output_bytes;
        const auto t0 = Clock::now();
        ExtensionResult exec_res;
        try {
            exec_res = reg_op->executor(st.normalized_params, ctx);

            std::set<std::string> expected_outputs(st.declared_outputs.begin(), st.declared_outputs.end()), actual_outputs;
            std::set<std::string> expected_inputs;
            for (const auto& i : st.declared_inputs) expected_inputs.insert(resolve_run_output_rel(run_dir_rel, i));
            for (const auto& f : staged_files) if (!actual_outputs.insert(f.logical_output).second)
                fail_issue("invalid_output", "Executor registered the same output twice.", st.id);
            for (const auto& d : created_dirs) if (!actual_outputs.insert(d->logical).second)
                fail_issue("invalid_output", "Executor registered the same output twice.", st.id);
            if (actual_outputs != expected_outputs || hashed_inputs_seen != expected_inputs)
                fail_issue("operation_contract", "Executor did not register exactly its declared input/output set.", st.id);

            for (const auto& f : staged_files) {
                struct stat info{};
                if (::fstatat(f.stage_dir.n,f.target_leaf.c_str(),&info,AT_SYMLINK_NOFOLLOW)!=0 ||
                    !S_ISREG(info.st_mode) || info.st_size<=0)
                    fail_issue("invalid_output","Executor did not produce a non-empty regular file.",st.id);
                add_output_bytes(static_cast<std::uint64_t>(info.st_size),st.id);
            }
            for (const auto& d : created_dirs)
                add_output_bytes(inventory_bytes(flat_directory_inventory(d->parent.n,d->private_leaf,st.id)),st.id);
            // Commit staged output files atomically (no-clobber linkat)
            J published_files_cp = J::array();
            J published_dirs_cp = J::array();
            J stage_out_list = J::array();
            for (auto& sf : staged_files) {
                const auto rec = commit_staged_file(sf, st.id);
                attempt_published.push_back(rec);
                stage_out_list.push_back(rec.rel_path);
                published_files_cp.push_back({
                    {"logical_path", rec.logical_path},
                    {"rel_path", rec.rel_path},
                    {"sha256", rec.sha256},
                    {"bytes", rec.bytes}
                });
                const std::string rev_id = sha256_string(plan.plan_id + "|" + st.id + "|" + rec.sha256).substr(0, 16);
                lineage.push_back({
                    {"revision_id", rev_id},
                    {"stage_id", st.id},
                    {"op", st.op_id},
                    {"output", rec.rel_path},
                    {"output_sha256", rec.sha256},
                    {"bytes", rec.bytes},
                    {"inputs", input_hashes_arr}
                });
            }
            for (auto& d : created_dirs) {
                const auto& rel_d = d->rel;
                const auto& logical_d = d->logical;
                auto members = flat_directory_inventory(d->parent.n, d->private_leaf, st.id);
                struct stat owned{};
                if (!same_named_dir(d->parent.n, d->private_leaf, d->dir.n) || ::fstat(d->dir.n, &owned) != 0)
                    fail_issue("invalid_output", "Staged directory identity changed.", st.id);
                if (::syscall(SYS_renameat2, d->parent.n, d->private_leaf.c_str(), d->parent.n,
                              d->destination.c_str(), RENAME_NOREPLACE) != 0)
                    fail_issue(errno == EEXIST ? "already_exists" : "io_error", "Cannot publish new output bundle.", st.id);
                d->published = true;
                attempt_published.push_back({logical_d, rel_d, {}, 0, true, st.id, members, owned.st_dev, owned.st_ino});
                if (::fsync(d->parent.n) != 0) fail_issue("io_error", "Failed syncing bundle output parent.", st.id);
                stage_out_list.push_back(rel_d);
                published_dirs_cp.push_back({{"logical_path", logical_d}, {"rel_path", rel_d}, {"members", members}});
                lineage.push_back({
                    {"revision_id", sha256_string(plan.plan_id + "|" + st.id + "|" + rel_d).substr(0, 16)},
                    {"stage_id", st.id},
                    {"op", st.op_id},
                    {"output", rel_d},
                    {"output_type", "directory"},
                    {"inputs", input_hashes_arr}
                });
            }
            const double elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
            const J parsed_metrics = exec_res.metrics_json.empty() ? J::object() : J::parse(exec_res.metrics_json);

            if (st.checkpoint) {
                const J cp_json = {
                    {"schema", "meshyni.workflow_checkpoint.v1"},
                    {"plan_id", plan.plan_id},
                    {"spec_sha256", plan.spec_sha256},
                    {"stage_id", st.id},
                    {"op", st.op_id},
                    {"stage_spec_sha256", st.stage_spec_sha256},
                    {"input_hashes", input_hashes_arr},
                    {"output_files", published_files_cp},
                    {"output_dirs", published_dirs_cp},
                    {"metrics", parsed_metrics},
                    {"warnings", exec_res.warnings},
                    {"elapsed_seconds", elapsed_s}
                };
                write_atomic_replace_in_dir(cp_dir.n, cp_name, cp_json.dump(2) + "\n");
            }

            stage_state[st.id]["status"] = "completed";
            stage_state[st.id]["outputs"] = std::move(stage_out_list);
            stage_state[st.id]["metrics"] = parsed_metrics;
            stage_state[st.id]["warnings"] = exec_res.warnings;
            stage_state[st.id]["elapsed_seconds"] = elapsed_s;
            write_atomic_replace_in_dir(run_fd.n, "manifest.json", build_manifest("running", false).dump(2) + "\n");
            ++executed_new;
        } catch (const WorkflowIssue& wi) {
            if (plan.transaction == TransactionMode::Atomic) {
                const J rolled = perform_atomic_rollback(wi);
                fail_issue(wi.code, wi.what(), st.id, wi.remediation,
                           J{{"status", "rolled_back"}, {"rolled_back_outputs", rolled}}.dump());
            }
            const J stage_rollback = rollback_attempt_outputs(before_stage_outputs);
            actual_output_bytes = before_stage_bytes;
            while (lineage.size() > before_lineage) lineage.erase(lineage.end()-1);
            ::unlinkat(cp_dir.n,cp_name.c_str(),0);
            stage_state[st.id]["status"] = "failed";
            const J err_obj = {{"code", wi.code}, {"message", wi.what()}, {"stage_id", st.id}, {"remediation", wi.remediation}};
            write_atomic_replace_in_dir(run_fd.n, "manifest.json", build_manifest("failed", false, err_obj).dump(2) + "\n");
            throw;
        } catch (const std::exception& e) {
            WorkflowIssue wrapped("stage_execution_error", e.what(), st.id);
            if (plan.transaction == TransactionMode::Atomic) {
                const J rolled = perform_atomic_rollback(wrapped);
                fail_issue(wrapped.code, wrapped.what(), st.id, {},
                           J{{"status", "rolled_back"}, {"rolled_back_outputs", rolled}}.dump());
            }
            const J stage_rollback = rollback_attempt_outputs(before_stage_outputs);
            actual_output_bytes = before_stage_bytes;
            while (lineage.size() > before_lineage) lineage.erase(lineage.end()-1);
            ::unlinkat(cp_dir.n,cp_name.c_str(),0);
            stage_state[st.id]["status"] = "failed";
            const J err_obj = {{"code", wrapped.code}, {"message", wrapped.what()}, {"stage_id", st.id}};
            write_atomic_replace_in_dir(run_fd.n, "manifest.json", build_manifest("failed", false, err_obj).dump(2) + "\n");
            throw wrapped;
        }
    }

    const J final_manifest = build_manifest("completed", true);
    write_atomic_replace_in_dir(run_fd.n, "manifest.json", final_manifest.dump(2) + "\n");

    J all_outputs = J::array();
    for (const std::size_t idx : plan.execution_order) {
        for (const auto& o : stage_state[plan.stages[idx].id]["outputs"]) all_outputs.push_back(o);
    }

    return {
        {"ok", true},
        {"schema", "meshyni.workflow_run.v1"},
        {"workflow_id", plan.workflow_id},
        {"plan_id", plan.plan_id},
        {"spec_sha256", plan.spec_sha256},
        {"run_dir", run_dir_rel},
        {"status", "completed"},
        {"complete", true},
        {"executed_stages", executed_new},
        {"reused_stages", reused_count},
        {"outputs", std::move(all_outputs)},
        {"manifest", final_manifest}
    };
#else
    (void)project_root; (void)spec_or_plan_rel_or_inline; (void)spec_is_inline_json;
    (void)reuse_saved_plan_on_resume; (void)run_dir_rel; (void)opts;
    fail_issue("unsupported_platform", "Linux required.");
#endif
}

namespace {
volatile std::sig_atomic_t g_wf_cancelled = 0;
void wf_sig_handler(int) { g_wf_cancelled = 1; }

std::string read_bounded_stdin() {
    std::string out;
    std::array<char, 8192> buf{};
    while (std::cin.good()) {
        std::cin.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = std::cin.gcount();
        if (got <= 0) break;
        if (static_cast<std::size_t>(got) > kMaxSpecBytes - out.size())
            fail_issue("limit_exceeded", "Stdin workflow spec exceeds 256 KiB limit.");
        out.append(buf.data(), static_cast<std::size_t>(got));
    }
    return out;
}
} // namespace

int workflow_cli(const std::vector<std::string>& args) {
    try {
        if (args.empty()) {
            fail_issue("invalid_request",
                       "Usage: workflow capabilities|plan|execute|inspect ... (run meshyni --help)");
        }
        const std::string_view sub = args[0];
        if (sub == "capabilities") {
            std::vector<std::string> rest(args.begin() + 1, args.end());
            return capabilities_cli(rest);
        }
        WorkflowEngine engine;
        if (sub == "plan") {
            if (args.size() < 4) {
                fail_issue("invalid_request",
                           "Usage: workflow plan ROOT SPEC.json|@stdin NEW_PLAN.json|@stdout [--allow-write] [--allow-render] [--allow-cuda] [--probe-gpu]");
            }
            const std::string& root = args[1];
            const std::string& spec_arg = args[2];
            const std::string& out_arg = args[3];
            PlanOptions popts;
            for (std::size_t i = 4; i < args.size(); ++i) {
                if (args[i] == "--allow-write") popts.permissions.allow_write = true;
                else if (args[i] == "--allow-render") popts.permissions.allow_render = true;
                else if (args[i] == "--allow-cuda") popts.permissions.allow_cuda = true;
                else if (args[i] == "--probe-gpu") popts.probe_gpu = true;
                else fail_issue("invalid_request", "Unknown workflow plan flag: " + args[i]);
            }
            const bool is_inline = (spec_arg == "@stdin");
            const std::string inline_data = is_inline ? read_bounded_stdin() : std::string{};
            const std::string_view out_rel = (out_arg == "@stdout") ? std::string_view{} : std::string_view(out_arg);
            const J res = engine.plan_from_root(root, is_inline ? inline_data : spec_arg, is_inline, out_rel, popts);
            std::cout << res.dump() << "\n";
            return 0;
        }
        if (sub == "execute") {
            if (args.size() < 4) {
                fail_issue("invalid_request",
                           "Usage: workflow execute ROOT SPEC.json|@stdin|@resume RUN_DIR [--allow-write] [--allow-render] [--allow-cuda] [--max-stages=N] [--resume] [--atomic]");
            }
            const std::string& root = args[1];
            const std::string& spec_arg = args[2];
            const std::string& run_dir = args[3];
            ExecuteOptions eopts;
            for (std::size_t i = 4; i < args.size(); ++i) {
                const std::string& flag = args[i];
                if (flag == "--allow-write") eopts.permissions.allow_write = true;
                else if (flag == "--allow-render") eopts.permissions.allow_render = true;
                else if (flag == "--allow-cuda") eopts.permissions.allow_cuda = true;
                else if (flag == "--resume") eopts.resume = true;
                else if (flag == "--atomic") {
                    eopts.transaction = TransactionMode::Atomic;
                    eopts.has_transaction_override = true;
                } else if (flag.rfind("--max-stages=", 0) == 0) {
                    const std::string num_s = flag.substr(13);
                    unsigned n{};
                    auto [p, ec] = std::from_chars(num_s.data(), num_s.data() + num_s.size(), n);
                    if (ec != std::errc{} || p != num_s.data() + num_s.size() || n > kMaxStages)
                        fail_issue("invalid_request", "--max-stages must be an integer in [0, 64].");
                    eopts.max_stages = n;
                } else {
                    fail_issue("invalid_request", "Unknown workflow execute flag: " + flag);
                }
            }
            const bool reuse_saved = (spec_arg == "@resume");
            if (reuse_saved && !eopts.resume)
                fail_issue("invalid_request", "@resume input requires --resume flag.");
            const bool is_inline = (spec_arg == "@stdin");
            const std::string inline_data = is_inline ? read_bounded_stdin() : std::string{};

            g_wf_cancelled = 0;
            auto prior_sigint = std::signal(SIGINT, wf_sig_handler);
            struct RestoreSig {
                decltype(prior_sigint) prev;
                ~RestoreSig() { std::signal(SIGINT, prev); }
            } sig_guard{prior_sigint};
            eopts.stop = []() { return g_wf_cancelled != 0; };

            const J res = engine.execute(root, is_inline ? inline_data : spec_arg, is_inline, reuse_saved, run_dir, eopts);
            std::cout << res.dump() << "\n";
            if (res.value("status", "") == "cancelled") return 130;
            return 0;
        }
        if (sub == "inspect") {
            if (args.size() != 3)
                fail_issue("invalid_request", "Usage: workflow inspect ROOT RUN_DIR");
            const J res = engine.inspect_run(args[1], args[2]);
            std::cout << res.dump() << "\n";
            return 0;
        }
        fail_issue("invalid_request", "Unknown workflow subcommand: " + std::string(sub));
    } catch (const WorkflowIssue& e) {
        J err = {{"code", e.code}, {"message", e.what()}};
        if (!e.stage_id.empty()) err["stage_id"] = e.stage_id;
        if (!e.remediation.empty()) err["remediation"] = e.remediation;
        J out = {{"ok", false}, {"schema", std::string(kWorkflowSchemaVersion)}, {"error", std::move(err)}};
        if (!e.details_json.empty() && e.details_json != "{}") {
            try {
                const J details = J::parse(e.details_json);
                for (auto it = details.begin(); it != details.end(); ++it) out[it.key()] = it.value();
            } catch (...) {}
        }
        std::cout << out.dump(-1, ' ', false, J::error_handler_t::replace) << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cout << J{{"ok", false},
                       {"schema", std::string(kWorkflowSchemaVersion)},
                       {"error", {{"code", "workflow_error"}, {"message", e.what()}}}}
                         .dump(-1, ' ', false, J::error_handler_t::replace)
                  << "\n";
        return 2;
    }
}

} // namespace meshyni::workflow
