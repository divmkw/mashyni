// Phase 3.8A capabilities audit and extension registration contract tests.
#include "meshyni/capabilities.hpp"
#include "meshyni/workflow.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace meshyni::workflow;
using J = nlohmann::json;

namespace {
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct CliReply {
    int rc{};
    J json;
};

CliReply run_cap_cli(std::vector<std::string> args) {
    std::ostringstream oss;
    auto* prev = std::cout.rdbuf(oss.rdbuf());
    const int rc = capabilities_cli(args);
    std::cout.rdbuf(prev);
    return {rc, J::parse(oss.str())};
}
} // namespace

int main() {
    try {
        const auto reg = CapabilityRegistry::builtin();
        const J full = reg.to_json();

        check(full.at("schema") == "meshyni.capabilities.v1", "capabilities schema mismatch");
        check(full.at("extension_abi") == "meshyni.extension.v1", "extension ABI mismatch");
        check(full.at("workflow_schema") == "meshyni.workflow.v1", "workflow schema mismatch");

        // Audit check: agent-scene already includes plane alongside box and material/camera/light/transform.
        std::set<std::string> scene_ops;
        for (const auto& item : full.at("agent_scene_ops")) {
            scene_ops.insert(item.at("op").get<std::string>());
        }
        for (const char* expected : {"material", "edit_material", "box", "plane", "transform",
                                     "assign_material", "camera", "light"}) {
            check(scene_ops.count(expected) == 1, "missing audited agent-scene op");
        }

        // Verify VRAM headroom policy limits
        check(full.at("limits").at("gpu_required_free_headroom_mib") == 1536, "VRAM headroom limit mismatch");
        check(full.at("limits").at("gpu_workflow_budget_cap_mib") == 4608, "VRAM cap mismatch");

        // Audit supported vs unsupported operations (never claim unimplemented 3.8B-F tools as supported)
        std::map<std::string, J> ops_by_id;
        for (const auto& op : full.at("operations")) {
            ops_by_id[op.at("id").get<std::string>()] = op;
        }
        for (const char* sup : {"asset.inspect", "asset.convert", "scene.inspect", "scene.edit",
                                "rig.inspect", "rig.pose", "model.box", "model.topology",
                                "render.preview", "render.trace", "render.raster", "render.sequence",
                                "physics.drop", "face.anatomy_demo", "face.expression_demo", "groom.demo"}) {
            check(ops_by_id.count(sup) == 1, sup);
            check(ops_by_id.at(sup).at("status") == "supported", sup);
        }
        for (const char* unsup : {"character.fit", "character.retopologize", "character.surface_bake",
                                  "character.groom", "character.autorig", "character.validate",
                                  "scene.primitive_extended", "shot.timeline", "shot.framing_preset"}) {
            check(ops_by_id.count(unsup) == 1, unsup);
            const auto& entry = ops_by_id.at(unsup);
            check(entry.at("status") == "unsupported", unsup);
            check(!entry.value("unsupported_reason", std::string{}).empty(), "missing unsupported_reason");
            check(!entry.value("remediation", std::string{}).empty(), "missing remediation hint");
        }

        // Verify CLI, SDK, and MCP catalogs cover 3.8A entrypoints
        auto has_entry = [](const J& arr, const char* key, const char* val) {
            for (const auto& x : arr) {
                if (x.contains(key) && x.at(key) == val) return true;
            }
            return false;
        };
        check(has_entry(full.at("cli_catalog"), "command", "capabilities"), "CLI catalog missing capabilities");
        check(has_entry(full.at("cli_catalog"), "command", "workflow"), "CLI catalog missing workflow");
        check(has_entry(full.at("cli_catalog"), "command", "agent-scene edit"), "CLI catalog missing agent-scene edit");
        check(has_entry(full.at("sdk_catalog"), "operation", "workflow_plan"), "SDK catalog missing workflow_plan");
        check(has_entry(full.at("mcp_catalog"), "tool", "workflow_execute"), "MCP catalog missing workflow_execute");

        // CLI invocation tests
        const auto single = run_cap_cli({"--op=scene.edit", "--compact"});
        check(single.rc == 0 && single.json.at("operation").at("id") == "scene.edit", "single-op capabilities CLI");
        const auto bad = run_cap_cli({"--op=does.not.exist"});
        check(bad.rc == 2 && bad.json.at("ok") == false, "unknown --op should fail cleanly");

        // Typed 3.8B-E extension registration hook test
        auto ext_reg = builtin_workflow_registry();
        OperationDescriptor b_desc;
        b_desc.id = "character.fit";
        b_desc.track_phase = "3.8B";
        b_desc.summary = "Test-only 3.8B hook registration verification";
        b_desc.permission = PermissionLevel::Write;
        b_desc.status = SupportStatus::Supported;
        b_desc.backends = {"cpu"};
        b_desc.input_roles = {"reference_manifest"};
        b_desc.output_roles = {"output"};
        b_desc.params = {
            {"reference_manifest", "path", true, "Reference manifest", {}, {}},
            {"output", "path", true, "Output scene JSON", {}, {}}
        };
        ext_reg.register_operation({
            std::move(b_desc),
            {},
            [](const J&, const StageContext&) { return ExtensionResult{}; }
        });
        const J after_reg = ext_reg.to_json("character.fit");
        check(after_reg.at("operation").at("status") == "supported", "extension registration transitions status");

        // Invalid extension registration rejections
        bool rejected_abi = false;
        try {
            OperationDescriptor bad_abi;
            bad_abi.id = "character.custom";
            bad_abi.abi_version = "wrong.abi.v0";
            ext_reg.register_operation({bad_abi, {}, {}});
        } catch (const std::invalid_argument&) {
            rejected_abi = true;
        }
        check(rejected_abi, "must reject mismatched extension ABI version");

        bool rejected_unsup = false;
        try {
            OperationDescriptor no_reason;
            no_reason.id = "character.custom2";
            no_reason.status = SupportStatus::Unsupported;
            ext_reg.register_operation({no_reason, {}, {}});
        } catch (const std::invalid_argument&) {
            rejected_unsup = true;
        }
        check(rejected_unsup, "must require unsupported_reason for Unsupported extension");

        std::cout << "PASS: capability audit, plane/box verification, unsupported reasons, and typed B-hook ABI\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
