#pragma once
#include "meshyni/rig.hpp"
#include "meshyni/character_workflow.hpp"
#include <nlohmann/json_fwd.hpp>
#include <filesystem>
#include <functional>
#include <optional>
#include <variant>
#include <string>
#include <vector>
#include <cstdint>

namespace meshyni::workflow { class CapabilityRegistry; }
namespace meshyni::shot_timeline {
// Separate schema; native P1 scene JSON remains unchanged. All times are
// integer frame numbers, zero based. Frame n = n/fps seconds. World camera,
// parent-local TRS, XYZW rotation, metres, existing morph ordering.
inline constexpr char schema[] = "meshyni.shot_timeline.v1";
inline constexpr std::uint32_t max_frames = 3600;
enum class Target { CameraPosition, CameraTarget, CameraUp, CameraFov,
                    NodeTranslation, NodeRotation, NodeScale, NodeWeights, ClipTime };
enum class Curve { Step, Linear, Cubic, Bezier };
enum class SourceKind { Auto, NativeCharacter };
using Selector = std::variant<std::size_t, std::string>;
struct Key {
    std::uint32_t frame{};
    std::vector<double> value, in, out;
};
struct Track {
    Target target{};
    std::optional<Selector> node;
    Curve curve{Curve::Linear};
    std::vector<Key> keys;
};
struct ClipTrack {
    Selector id;
    bool loop{};
    std::optional<Track> time;
};
struct Timeline {
    std::uint32_t fps{}, frames{};
    std::vector<Track> tracks;
    std::optional<ClipTrack> clip;
    SourceKind source_kind{SourceKind::Auto};
    // Only on native_character: source-relative authenticated C normal-map
    // dependency. The loader must obtain the exact approved bytes.
    std::optional<std::string> native_normal_map;
};
Timeline parse_timeline(const nlohmann::json&);
Timeline read_timeline(const std::filesystem::path&);
double frame_seconds(const Timeline&, std::uint32_t frame);

struct Project {
    Timeline timeline;
    std::variant<Scene, AnimatedAsset, character_workflow::NativeCharacter> source;
    std::filesystem::path asset_root;
    std::vector<std::string> texture_dependencies;
    // Resolved stable node indices; camera tracks use nullopt. Compiled clip
    // index. Construct using make_project/load_project, not a hand-edited struct.
    std::vector<std::optional<std::size_t>> nodes;
    std::optional<std::size_t> clip_index;
};
Project make_project(Scene, Timeline);
Project make_project(AnimatedAsset, Timeline);
// Reads a .json native scene or a .glb animated asset + independent timeline.
// source_kind=native_character explicitly selects a self-contained F2
// recipe JSON and camera/authored clip tracks, preserving native D groom and
// optics. Its optional normal map is resolved and authenticated as a texture.
// No embedded source paths (only exact declared image dependency); GLB external geometry and unresolved embedded
// textures are rejected. Callback must resolve/authorize a relative texture
// dependency in the source's lexical directory; no path escapes or symlinks.
using ResolveTexture = std::function<std::filesystem::path(const std::string&)>;
Project load_project(const std::filesystem::path& source,
                     const std::filesystem::path& timeline,
                     const ResolveTexture& resolve_texture = {});
const Scene& base_scene(const Project&);
// Sample clip first (rest if none), then apply explicit absolute local tracks.
// Returns independent native renderable scene. Validation/failure is per frame
// as well as at load; source never mutated. No background worker/render.
Scene evaluate_frame(const Project&, std::uint32_t frame);
std::optional<Pose> evaluate_pose(const Project&, std::uint32_t frame);
void register_timeline_operations(workflow::CapabilityRegistry&);
} // namespace meshyni::shot_timeline
