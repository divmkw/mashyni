#pragma once
#include "meshyni/capabilities.hpp"
#include <nlohmann/json_fwd.hpp>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace meshyni::workflow {

struct PermissionGrant {
    bool allow_write{false};
    bool allow_render{false};
    bool allow_cuda{false};
};

enum class TransactionMode { Resumable, Atomic };

struct PlanOptions {
    PermissionGrant permissions{};
    bool probe_gpu{false};
};

struct ExecuteOptions {
    PermissionGrant permissions{};
    TransactionMode transaction{TransactionMode::Resumable};
    bool has_transaction_override{false};
    unsigned max_stages{64};
    bool resume{false};
    std::function<bool()> stop;
};

struct WorkflowIssue : std::runtime_error {
    std::string code;
    std::string stage_id;
    std::string remediation;
    std::string details_json{"{}"};

    WorkflowIssue(std::string error_code, std::string message,
                  std::string stage = {}, std::string fix_hint = {},
                  std::string details = "{}")
        : std::runtime_error(std::move(message)),
          code(std::move(error_code)),
          stage_id(std::move(stage)),
          remediation(std::move(fix_hint)),
          details_json(std::move(details)) {}
};

// Returns the built-in audited CapabilityRegistry populated with real native
// C++ estimators and executors for all supported P0-P5/3.8A operations.
// Unimplemented 3.8B-F operations remain explicitly Unsupported until registered.
CapabilityRegistry builtin_workflow_registry();

class WorkflowEngine {
public:
    explicit WorkflowEngine(CapabilityRegistry registry = builtin_workflow_registry());

    const CapabilityRegistry& registry() const noexcept { return registry_; }
    CapabilityRegistry& mutable_registry() noexcept { return registry_; }

    // Pure dry-run over an in-memory workflow spec JSON object.
    // Validates schema, relative paths, dependency DAG, permissions,
    // size/time/VRAM estimates, and unsupported operations. Never writes outputs
    // or starts rendering.
    nlohmann::json plan_json(const std::filesystem::path& project_root,
                             const nlohmann::json& spec,
                             const PlanOptions& opts = {}) const;

    // Reads spec from a project-relative .json file (or inline JSON text),
    // builds the dry-run plan, and optionally publishes it atomically (no-clobber)
    // to new_plan_rel_output inside project_root.
    nlohmann::json plan_from_root(const std::filesystem::path& project_root,
                                  std::string_view spec_rel_or_inline,
                                  bool spec_is_inline_json,
                                  std::string_view new_plan_rel_output,
                                  const PlanOptions& opts = {}) const;

    // Executes or resumes a workflow inside project_root / run_dir_rel.
    // Stage outputs are staged privately and published atomically via no-clobber
    // hard links. Preserves source assets and enforces permission/budget gates.
    nlohmann::json execute(const std::filesystem::path& project_root,
                           std::string_view spec_or_plan_rel_or_inline,
                           bool spec_is_inline_json,
                           bool reuse_saved_plan_on_resume,
                           const std::string& run_dir_rel,
                           const ExecuteOptions& opts = {}) const;

    // Read-only inspection of an existing workflow run directory, verifying
    // checkpoint and output SHA-256 integrity, lineage, timings, and diagnostics.
    nlohmann::json inspect_run(const std::filesystem::path& project_root,
                               const std::string& run_dir_rel) const;

private:
    CapabilityRegistry registry_;
};

std::string to_string(TransactionMode);

// Native CLI entry point:
//   workflow capabilities [--op=OP] [--compact]
//   workflow plan ROOT SPEC.json|@stdin NEW_PLAN.json|@stdout [--allow-write] [--allow-render] [--allow-cuda] [--probe-gpu]
//   workflow execute ROOT SPEC.json|@stdin|@resume RUN_DIR [--allow-write] [--allow-render] [--allow-cuda] [--max-stages=N] [--resume] [--atomic]
//   workflow inspect ROOT RUN_DIR
int workflow_cli(const std::vector<std::string>& args);

} // namespace meshyni::workflow
