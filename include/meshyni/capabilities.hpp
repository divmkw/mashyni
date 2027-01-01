#pragma once
#include <nlohmann/json_fwd.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace meshyni::workflow {

inline constexpr std::string_view kCapabilitiesSchemaVersion = "meshyni.capabilities.v1";
inline constexpr std::string_view kWorkflowSchemaVersion = "meshyni.workflow.v1";
inline constexpr std::string_view kExtensionAbiVersion = "meshyni.extension.v1";

enum class PermissionLevel { Read, Write, Render };

enum class SupportStatus { Supported, Experimental, Unsupported };

struct ParamFieldSpec {
    std::string name;
    std::string type;             // "string", "integer", "number", "boolean", "array", "object", "enum", "path", "directory"
    bool required{false};
    std::string description;
    std::string default_json;     // optional serialized JSON literal
    std::string constraints_json; // optional serialized JSON object (minimum, maximum, enum, etc.)
};

struct ResourceEstimate {
    std::uint64_t estimated_output_bytes_min{0};
    std::uint64_t estimated_output_bytes_max{0};
    std::string output_size_confidence{"bounded_estimate"}; // "exact", "bounded_upper_estimate", "bounded_estimate", "unknown"
    double estimated_seconds_min{0.0};
    double estimated_seconds_max{0.0};
    std::string time_basis{"metadata_only"};
    std::uint64_t estimated_vram_bytes{0};
    std::uint64_t estimated_ram_bytes{0};
    bool gpu_required{false};
    std::vector<std::string> notes;
};

struct StageContext {
    std::filesystem::path project_root;
    std::filesystem::path run_dir;
    std::filesystem::path stage_work_dir;
    // Resolve a project-relative path (or already-expanded @stage output path) to a validated local path.
    std::function<std::filesystem::path(const std::string& rel_path)> resolve_input;
    // Resolve a declared, flat directory input; record its exact member hashes.
    std::function<std::filesystem::path(const std::string& rel_path)> resolve_input_dir;
    // Allocate a staging path inside stage_work_dir for a declared relative output file.
    // Published atomically (no-clobber linkat) upon stage completion.
    std::function<std::filesystem::path(const std::string& rel_output)> register_output_file;
    // Allocate an exclusive new output directory for directory-producing stages (e.g. render.sequence).
    std::function<std::filesystem::path(const std::string& rel_output)> register_output_dir;
    std::function<bool()> should_cancel;
    bool allow_cuda{false};
};

struct ExtensionResult {
    std::vector<std::string> published_outputs;
    std::string metrics_json{"{}"};
    std::vector<std::string> warnings;
};

// Typed hook descriptor for 3.8B-E (and future modules) to register native C++ operations
// into the 3.8A workflow kernel without modifying core 3.8A source or schema definitions.
struct OperationDescriptor {
    std::string id;                    // e.g. "scene.edit", "character.fit"
    std::string track_phase;           // e.g. "P5/3.8A", "3.8B", "3.8C", "3.8D", "3.8E", "3.8F"
    std::string summary;
    PermissionLevel permission{PermissionLevel::Read};
    SupportStatus status{SupportStatus::Supported};
    std::string unsupported_reason;    // required when status == Unsupported
    std::string remediation;           // actionable fix-or-clear hint
    std::vector<std::string> backends; // e.g. {"cpu"}, {"cpu", "cuda"}, {"cuda"}
    std::vector<std::string> input_roles;  // param names holding input files/frames
    std::vector<std::string> output_roles; // param names holding output files/dirs
    std::vector<std::string> cli_equivalents;
    std::vector<std::string> sdk_equivalents;
    std::vector<std::string> mcp_equivalents;
    std::vector<std::string> limits;
    std::vector<std::string> approximations;
    std::vector<ParamFieldSpec> params;
    bool supports_checkpoint{true};
    bool supports_dry_run_estimate{true};
    std::string abi_version{std::string(kExtensionAbiVersion)};
};

using EstimateFn = std::function<ResourceEstimate(
    const nlohmann::json& resolved_params,
    const std::filesystem::path& project_root,
    const std::map<std::string, std::uint64_t>& known_input_bytes)>;

using ExecuteFn = std::function<ExtensionResult(
    const nlohmann::json& resolved_params,
    const StageContext& ctx)>;

struct RegisteredOperation {
    OperationDescriptor descriptor;
    EstimateFn estimator;
    ExecuteFn executor;
};

class CapabilityRegistry {
public:
    // Builds the audited built-in registry of actual P0-P5/3.8A capabilities plus
    // explicitly marked unsupported slots for unimplemented 3.8B-F tools.
    static CapabilityRegistry builtin();

    // Register or override a typed operation hook (used by 3.8B-E integration or tests).
    // Validates identifier syntax, ABI version, and unsupported diagnostics.
    void register_operation(RegisteredOperation op);

    bool has(std::string_view id) const;
    const RegisteredOperation* find(std::string_view id) const;
    RegisteredOperation* find_mutable(std::string_view id);
    std::vector<std::string> operation_ids() const;

    nlohmann::json to_json(std::string_view filter_op = {}) const;
    std::string to_json_string(std::string_view filter_op = {}, int indent = 2) const;

private:
    std::map<std::string, RegisteredOperation, std::less<>> ops_;
};

std::string to_string(PermissionLevel);
std::string to_string(SupportStatus);

// Native CLI entry point:
//   capabilities [--op=OP] [--compact]
// Returns 0 on success, 2 on bad usage or unknown filter operation.
int capabilities_cli(const std::vector<std::string>& args);

} // namespace meshyni::workflow
