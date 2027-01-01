// Phase 3.8A transactional workflow plan/execute/inspect contract tests.
// CPU-only bounded fixtures in temporary workspace; no source assets altered.
#include "meshyni/workflow.hpp"
#include "meshyni/scene_io.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

namespace fs = std::filesystem;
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

CliReply run_wf_cli(std::vector<std::string> args) {
    std::ostringstream oss;
    auto* prev = std::cout.rdbuf(oss.rdbuf());
    const int rc = workflow_cli(args);
    std::cout.rdbuf(prev);
    return {rc, J::parse(oss.str())};
}

std::string read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

void write_text(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f << text;
    if (!f) throw std::runtime_error("failed writing test fixture: " + p.string());
}

void verify_ppm_rendered(const fs::path& ppm_path, unsigned w, unsigned h) {
    const std::string raw = read_bytes(ppm_path);
    const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    check(raw.size() == hdr.size() + std::size_t(w) * h * 3, "unexpected PPM byte size");
    check(raw.compare(0, hdr.size(), hdr) == 0, "unexpected PPM P6 header");
    std::set<std::string> colors;
    for (std::size_t i = hdr.size(); i + 2 < raw.size(); i += 3) {
        colors.insert(raw.substr(i, 3));
    }
    check(colors.size() > 5, "PPM preview lacks expected rendered color variation");
}

J procedural_workflow_spec(const std::string& out_scene, const std::string& out_inspect,
                             const std::string& out_ppm, const std::string& tx = "resumable") {
    return {
        {"schema", "meshyni.workflow.v1"},
        {"workflow_id", "p38a_procedural_e2e"},
        {"description", "Procedural box + plane + inspection + CPU preview"},
        {"seed", 42},
        {"transaction", tx},
        {"budgets", {
            {"max_output_bytes", 16777216},
            {"max_estimated_seconds", 60.0},
            {"max_vram_mib", 4608},
            {"max_stages", 8}
        }},
        {"stages", {
            {
                {"id", "author"},
                {"op", "scene.edit"},
                {"params", {
                    {"asset", "@new"},
                    {"output", out_scene},
                    {"ops", {
                        {{"op", "material"}, {"name", "amber"}, {"base_color", {0.92, 0.42, 0.08}}, {"roughness", 0.35}},
                        {{"op", "material"}, {"name", "slate"}, {"base_color", {0.20, 0.25, 0.30}}, {"roughness", 0.80}},
                        {{"op", "plane"}, {"name", "floor"}, {"size", {5.0, 5.0}}, {"material", "slate"}},
                        {{"op", "box"}, {"name", "beacon"}, {"size", {1.0, 2.0, 1.0}}, {"material", "amber"}, {"translation", {0.0, 1.0, 0.0}}},
                        {{"op", "camera"}, {"position", {3.5, 2.5, 4.5}}, {"target", {0.0, 0.8, 0.0}}, {"fov_y_degrees", 42}},
                        {{"op", "light"}, {"direction", {-1.0, -2.0, -1.0}}, {"intensity", 2.2}}
                    }}
                }}
            },
            {
                {"id", "inspect_stage"},
                {"op", "scene.inspect"},
                {"params", {
                    {"asset", "@stage:author.output"},
                    {"output", out_inspect}
                }}
            },
            {
                {"id", "preview"},
                {"op", "render.preview"},
                {"params", {
                    {"asset", "@stage:author.output"},
                    {"width", 96},
                    {"height", 72},
                    {"output", out_ppm}
                }}
            }
        }}
    };
}
} // namespace

int main() {
    try {
#ifdef __linux__
        std::string temp = (fs::temp_directory_path() / "meshyni-p38a-wf-XXXXXX").string();
        if (!::mkdtemp(temp.data())) throw std::runtime_error("mkdtemp failed");
        const fs::path root(temp);
        struct Cleanup {
            fs::path p;
            ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
        } guard{root};

        // 1. Real end-to-end procedural workflow (plan -> execute -> inspect)
        const J spec = procedural_workflow_spec("@run:beacon.scene.json", "@run:inspect.json", "@run:preview.ppm");
        write_text(root / "proc.workflow.json", spec.dump(2));

        const auto plan1 = run_wf_cli({"plan", temp, "proc.workflow.json", "frozen.plan.json",
                                       "--allow-write", "--allow-render"});
        const auto plan2 = run_wf_cli({"plan", temp, "proc.workflow.json", "@stdout",
                                       "--allow-write", "--allow-render"});
        check(plan1.rc == 0 && plan2.rc == 0, "workflow plan failed");
        check(plan1.json.at("can_execute") == true, "valid plan should be executable");
        check(plan1.json.at("plan_id") == plan2.json.at("plan_id"), "plan_id must be deterministic");
        check(plan1.json.at("spec_sha256") == plan2.json.at("spec_sha256"), "spec_sha256 must be deterministic");
        check(plan1.json.at("execution_order") == J::array({"author", "inspect_stage", "preview"}), "topological order");
        const std::uint64_t expected_ppm_bytes = std::string("P6\n96 72\n255\n").size() + 96ULL * 72 * 3;
        check(plan1.json.at("stages")[2].at("estimates").at("output_bytes_min") == expected_ppm_bytes &&
              plan1.json.at("stages")[2].at("estimates").at("output_size_confidence") == "exact",
              "exact PPM byte estimate");
        check(plan1.json.at("estimates").at("peak_vram_bytes") == 0 &&
              plan1.json.at("estimates").at("gpu_required") == false, "CPU workflow VRAM must be zero");
        // Plan no-clobber check
        const auto plan_clobber = run_wf_cli({"plan", temp, "proc.workflow.json", "frozen.plan.json"});
        check(plan_clobber.rc == 2 && plan_clobber.json.at("error").at("code") == "already_exists", "plan must not clobber");

        const auto exec_full = run_wf_cli({"execute", temp, "proc.workflow.json", "run_full",
                                           "--allow-write", "--allow-render"});
        check(exec_full.rc == 0 && exec_full.json.at("status") == "completed" && exec_full.json.at("complete") == true,
              "full workflow execute failed");
        check(exec_full.json.at("executed_stages") == 3 && exec_full.json.at("reused_stages") == 0, "stage execution counts");
        const fs::path full_ppm = root / "run_full/artifacts/preview.ppm";
        verify_ppm_rendered(full_ppm, 96, 72);
        const std::string ref_ppm_bytes = read_bytes(full_ppm);
        const std::string ref_scene_bytes = read_bytes(root / "run_full/artifacts/beacon.scene.json");

        const auto insp_full = run_wf_cli({"inspect", temp, "run_full"});
        check(insp_full.rc == 0 && insp_full.json.at("integrity_ok") == true &&
              insp_full.json.at("manifest").at("lineage").size() == 3, "inspect verified lineage & checkpoints");

        // 2. Permission boundaries (read-only / write-only / cuda-without-permission)
        const auto perm_none = run_wf_cli({"plan", temp, "proc.workflow.json", "@stdout"});
        check(perm_none.rc == 0 && perm_none.json.at("can_execute") == false, "no permissions must fail preflight");
        check(perm_none.json.at("stages")[0].at("blockers")[0] == "permission_denied", "write permission denied");
        const auto exec_denied = run_wf_cli({"execute", temp, "proc.workflow.json", "run_denied"});
        check(exec_denied.rc == 2 && exec_denied.json.at("error").at("code") == "permission_denied", "execute denied");
        check(!fs::exists(root / "run_denied"), "denied execute must not create run_dir");

        const auto perm_write_only = run_wf_cli({"execute", temp, "proc.workflow.json", "run_write_only", "--allow-write"});
        check(perm_write_only.rc == 2 && perm_write_only.json.at("error").at("code") == "permission_denied" &&
              perm_write_only.json.at("error").at("stage_id") == "preview", "render permission denied on preview stage");

        const J cuda_spec = {
            {"schema", "meshyni.workflow.v1"},
            {"workflow_id", "cuda_perm_check"},
            {"stages", {{
                {"id", "trace_gpu"},
                {"op", "render.trace"},
                {"params", {
                    {"asset", "run_full/artifacts/beacon.scene.json"},
                    {"output", "@run:cuda.png"},
                    {"width", 64}, {"height", 48}, {"spp", 2}, {"bounces", 2}, {"backend", "cuda"}
                }}
            }}}
        };
        write_text(root / "cuda.workflow.json", cuda_spec.dump());
        const auto cuda_plan = run_wf_cli({"plan", temp, "cuda.workflow.json", "@stdout", "--allow-write", "--allow-render"});
        check(cuda_plan.rc == 0 && cuda_plan.json.at("can_execute") == false &&
              cuda_plan.json.at("estimates").at("gpu_required") == true &&
              cuda_plan.json.at("estimates").at("peak_vram_bytes").get<std::uint64_t>() > 0 &&
              cuda_plan.json.at("stages")[0].at("blockers")[0] == "permission_denied",
              "CUDA stage estimates VRAM and denies without --allow-cuda");
        const auto cuda_exec_denied = run_wf_cli({"execute", temp, "cuda.workflow.json", "run_cuda_denied",
                                                  "--allow-write", "--allow-render"});
        check(cuda_exec_denied.rc == 2 && cuda_exec_denied.json.at("error").at("code") == "permission_denied",
              "CUDA execute denied without --allow-cuda");

        // Headroom policy rejection (requesting > 4608 MiB on 6 GiB GPU)
        J bad_vram = cuda_spec;
        bad_vram["budgets"] = {{"max_vram_mib", 5500}};
        write_text(root / "vram_bad.workflow.json", bad_vram.dump());
        const auto vram_plan = run_wf_cli({"plan", temp, "vram_bad.workflow.json", "@stdout",
                                           "--allow-write", "--allow-render", "--allow-cuda"});
        check(vram_plan.rc == 0 && vram_plan.json.at("can_execute") == false &&
              vram_plan.json.at("global_blockers")[0] == "vram_headroom_policy_violated",
              "VRAM headroom policy enforced");

        // 3. Unsupported 3.8B-F diagnostics (never placeholder success)
        const J unsup_spec = {
            {"schema", "meshyni.workflow.v1"},
            {"workflow_id", "unsup_char_check"},
            {"stages", {{
                {"id", "fit"},
                {"op", "shot.framing_preset"},
                {"params", {{"asset", "frozen.plan.json"}, {"output", "@run:char.json"}}}
            }}}
        };
        write_text(root / "unsup.workflow.json", unsup_spec.dump());
        const auto unsup_plan = run_wf_cli({"plan", temp, "unsup.workflow.json", "@stdout", "--allow-write"});
        check(unsup_plan.rc == 0 && unsup_plan.json.at("can_execute") == false, "unsupported dry-run blocks execute");
        check(unsup_plan.json.at("stage_diagnostics")[0].at("supported") == false &&
              !unsup_plan.json.at("stage_diagnostics")[0].at("unsupported_reason").get<std::string>().empty() &&
              !unsup_plan.json.at("stage_diagnostics")[0].at("remediation").get<std::string>().empty(),
              "unsupported stage diagnostics include reason and remediation");
        const auto unsup_exec = run_wf_cli({"execute", temp, "unsup.workflow.json", "run_unsup", "--allow-write"});
        check(unsup_exec.rc == 2 && unsup_exec.json.at("error").at("code") == "unsupported_operation" &&
              !fs::exists(root / "run_unsup"), "unsupported execute rejected cleanly");

        // 4. Invalid specs, path escapes, symlinks, and external no-clobber
        write_text(root / "cycle.workflow.json", J{
            {"schema", "meshyni.workflow.v1"}, {"workflow_id", "cyc"},
            {"stages", {
                {{"id", "a"}, {"op", "scene.inspect"}, {"depends_on", {"b"}}, {"params", {{"asset", "run_full/artifacts/beacon.scene.json"}}}},
                {{"id", "b"}, {"op", "scene.inspect"}, {"depends_on", {"a"}}, {"params", {{"asset", "run_full/artifacts/beacon.scene.json"}}}}
            }}
        }.dump());
        check(run_wf_cli({"plan", temp, "cycle.workflow.json", "@stdout"}).json.at("error").at("code") == "dependency_cycle",
              "cycle detection");

        write_text(root / "escape.workflow.json", J{
            {"schema", "meshyni.workflow.v1"}, {"workflow_id", "esc"},
            {"stages", {{{"id", "bad"}, {"op", "model.box"},
                         {"params", {{"lo", {0, 0, 0}}, {"hi", {1, 1, 1}}, {"output", "../outside.json"}}}}}}
        }.dump());
        check(run_wf_cli({"plan", temp, "escape.workflow.json", "@stdout", "--allow-write"}).json.at("error").at("code") == "path_error",
              "path traversal blocked");

        fs::create_symlink(root / "run_full/artifacts/beacon.scene.json", root / "sym_scene.json");
        write_text(root / "sym.workflow.json", J{
            {"schema", "meshyni.workflow.v1"}, {"workflow_id", "sym"},
            {"stages", {{{"id", "s"}, {"op", "scene.inspect"}, {"params", {{"asset", "sym_scene.json"}}}}}}
        }.dump());
        const auto sym_plan = run_wf_cli({"plan", temp, "sym.workflow.json", "@stdout"});
        check(sym_plan.rc == 2 && sym_plan.json.at("error").at("code") == "path_error", "symlink input rejected");

        write_text(root / "sentinel.json", "untouched_sentinel");
        write_text(root / "noclobber.workflow.json", J{
            {"schema", "meshyni.workflow.v1"}, {"workflow_id", "noclob"},
            {"stages", {{{"id", "b"}, {"op", "model.box"},
                         {"params", {{"lo", {0, 0, 0}}, {"hi", {1, 1, 1}}, {"output", "sentinel.json"}}}}}}
        }.dump());
        const auto noclob_exec = run_wf_cli({"execute", temp, "noclobber.workflow.json", "run_noclob", "--allow-write"});
        check(noclob_exec.rc == 2 && noclob_exec.json.at("error").at("code") == "already_exists" &&
              read_bytes(root / "sentinel.json") == "untouched_sentinel", "no-clobber protected existing file");

        // 5. Atomic transaction rollback (Stage 1 publishes external file; Stage 2 fails at runtime -> Stage 1 rolled back)
        const J atomic_fail_spec = {
            {"schema", "meshyni.workflow.v1"},
            {"workflow_id", "atomic_rollback_test"},
            {"transaction", "atomic"},
            {"stages", {
                {{"id", "step1_box"}, {"op", "model.box"},
                 {"params", {{"lo", {0, 0, 0}}, {"hi", {1, 1, 1}}, {"output", "atomic_box.json"}}}},
                {{"id", "step2_fail"}, {"op", "scene.edit"},
                 {"params", {
                     {"asset", "@stage:step1_box.output"},
                     {"output", "atomic_edited.json"},
                     {"ops", {{{"op", "edit_material"}, {"material", "nonexistent_mat"}, {"roughness", 0.2}}}}
                 }}}
            }}
        };
        write_text(root / "atomic_fail.workflow.json", atomic_fail_spec.dump());
        const auto atomic_exec = run_wf_cli({"execute", temp, "atomic_fail.workflow.json", "run_atomic_fail", "--allow-write"});
        check(atomic_exec.rc == 2 && atomic_exec.json.at("status") == "rolled_back", "atomic failure should roll back");
        check(!fs::exists(root / "atomic_box.json") && !fs::exists(root / "atomic_edited.json"),
              "atomic rollback must remove published outputs from failed run");
        const auto atomic_insp = run_wf_cli({"inspect", temp, "run_atomic_fail"});
        check(atomic_insp.rc == 0 && atomic_insp.json.at("status") == "rolled_back" &&
              atomic_insp.json.at("integrity_ok") == true, "inspect shows rolled_back status with clean integrity");
        const auto atomic_resume = run_wf_cli({"execute", temp, "@resume", "run_atomic_fail", "--resume", "--allow-write"});
        check(atomic_resume.rc == 2 && atomic_resume.json.at("error").at("code") == "rolled_back", "cannot resume rolled_back run");

        // 6. Pause (--max-stages=1), Resume, Cancel (stop callback), and Checkpoint Tamper checks
        const auto paused = run_wf_cli({"execute", temp, "proc.workflow.json", "run_resume_case",
                                        "--allow-write", "--allow-render", "--max-stages=1"});
        check(paused.rc == 0 && paused.json.at("status") == "paused" && paused.json.at("complete") == false &&
              paused.json.at("executed_stages") == 1 && paused.json.at("remaining_stages") == 2,
              "max-stages pause failed");
        check(fs::exists(root / "run_resume_case/checkpoints/author.checkpoint.json") &&
              !fs::exists(root / "run_resume_case/artifacts/preview.ppm"), "only stage 1 should exist after pause");

        // Mismatched spec on resume rejected
        J changed_spec = spec;
        changed_spec["seed"] = 999;
        write_text(root / "changed.workflow.json", changed_spec.dump());
        const auto mismatch_res = run_wf_cli({"execute", temp, "changed.workflow.json", "run_resume_case",
                                              "--resume", "--allow-write", "--allow-render"});
        check(mismatch_res.rc == 2 && mismatch_res.json.at("error").at("code") == "plan_mismatch",
              "changed spec on resume must fail plan_mismatch");

        // Resume to completion using @resume
        const auto resumed = run_wf_cli({"execute", temp, "@resume", "run_resume_case",
                                         "--resume", "--allow-write", "--allow-render"});
        check(resumed.rc == 0 && resumed.json.at("status") == "completed" && resumed.json.at("complete") == true &&
              resumed.json.at("reused_stages") == 1 && resumed.json.at("executed_stages") == 2,
              "resume completion counts failed");
        check(read_bytes(root / "run_resume_case/artifacts/preview.ppm") == ref_ppm_bytes &&
              read_bytes(root / "run_resume_case/artifacts/beacon.scene.json") == ref_scene_bytes,
              "resumed outputs must be byte-identical to uninterrupted run");

        // Cooperative cancel after stage 1 via C++ WorkflowEngine::execute stop callback + resume + tamper check
        WorkflowEngine engine;
        ExecuteOptions cancel_opts;
        cancel_opts.permissions = {true, true, false};
        cancel_opts.stop = [&]() {
            return fs::exists(root / "run_cancel_case/checkpoints/author.checkpoint.json");
        };
        const J cancelled = engine.execute(root, spec.dump(), true, false, "run_cancel_case", cancel_opts);
        check(cancelled.at("status") == "cancelled" && cancelled.at("complete") == false &&
              cancelled.at("executed_stages") == 1, "cooperative cancel after stage 1");

        // Resume cancelled run cleanly
        ExecuteOptions resume_opts;
        resume_opts.permissions = {true, true, false};
        resume_opts.resume = true;
        const J cancel_resumed = engine.execute(root, {}, false, true, "run_cancel_case", resume_opts);
        check(cancel_resumed.at("status") == "completed" && cancel_resumed.at("reused_stages") == 1 &&
              read_bytes(root / "run_cancel_case/artifacts/preview.ppm") == ref_ppm_bytes,
              "resume after cancel must match reference");

        // A checkpoint is a receipt for the exact planned input/output set, not an
        // independent list of paths. Invalid receipts must not change run metadata.
        const auto cp_path = root / "run_cancel_case/checkpoints/inspect_stage.checkpoint.json";
        const auto cp_orig = J::parse(read_bytes(cp_path));
        const auto clean_manifest = read_bytes(root / "run_cancel_case/manifest.json");
        for (int i=0; i<6; ++i) {
            auto changed = cp_orig;
            if (i==0) changed["output_files"] = J::array();
            if (i==1) changed["output_files"].push_back(cp_orig.at("output_files").at(0));
            if (i==2) changed["output_files"][0]["logical_path"] = "@run:unexpected.json";
            if (i==3) changed["output_files"][0]["rel_path"] = "run_full/artifacts/beacon.scene.json";
            if (i==4) { changed["output_dirs"] = cp_orig.at("output_files"); changed["output_files"] = J::array(); }
            if (i==5) changed["input_hashes"] = J::array();
            write_text(cp_path, changed.dump());
            const auto result = run_wf_cli({"execute",temp,"@resume","run_cancel_case","--resume","--allow-write","--allow-render"});
            check(result.rc == 2 && result.json.at("error").at("code") == "checkpoint_mismatch",
                  "resume accepted checkpoint with missing, unexpected or mistyped records");
            const auto inspected = run_wf_cli({"inspect",temp,"run_cancel_case"});
            check(inspected.rc == 0 && !inspected.json.at("integrity_ok").get<bool>(), "inspect accepted damaged receipt");
            check(read_bytes(root / "run_cancel_case/manifest.json") == clean_manifest, "failed resume rewrote manifest");
        }
        write_text(cp_path, cp_orig.dump());
        // A frame bundle is only visible once complete. Reuse checks every member.
        auto bundle = spec;
        bundle["stages"].erase(2); bundle["stages"].erase(1);
        bundle["stages"].push_back({{"id","clip"},{"op","render.sequence"},{"params",{
            {"frames",J::array({"@stage:author.output"})},{"width",64},{"height",48},
            {"backend","cpu-raster"},{"output","@run:clip"}}}});
        ExecuteOptions first_opts; first_opts.permissions = {true,true,false};
        const auto run_bundle = engine.execute(root,bundle.dump(),true,false,"run_bundle",first_opts);
        check(run_bundle.at("complete") == true, "native sequence bundle did not finish");
        const auto seq_cp = J::parse(read_bytes(root / "run_bundle/checkpoints/clip.checkpoint.json"));
        const auto& members = seq_cp.at("output_dirs").at(0).at("members");
        check(members.contains("sequence.json") && members.size() >= 2, "frame bundle omitted members");
        const auto good_bundle = engine.execute(root,{},false,true,"run_bundle",resume_opts);
        check(good_bundle.at("reused_stages") == 2,"valid frame bundle failed to resume");
        write_text(root/"run_bundle/artifacts/clip/sequence.json","changed");
        const auto damaged = run_wf_cli({"inspect",temp,"run_bundle"});
        check(damaged.rc == 0 && damaged.json.at("integrity_ok") == false,"changed frame bundle passed inspect");
        for (const auto& entry : fs::recursive_directory_iterator(root)) {
            const auto name = entry.path().filename().string();
            check(!name.starts_with(".meshyni-wf-stage-") && !name.starts_with(".meshyni-wf-bundle-") &&
                  !name.starts_with(".meshyni-work-"),"workflow left private staging data behind");
        }

        // Corrupt checkpoint output tamper test
        {
            std::ofstream tamper(root / "run_cancel_case/artifacts/beacon.scene.json", std::ios::app);
            tamper << " ";
        }
        const auto insp_tampered = run_wf_cli({"inspect", temp, "run_cancel_case"});
        check(insp_tampered.rc == 0 && insp_tampered.json.at("integrity_ok") == false,
              "inspect must detect modified output checksum");
        bool tamper_resume_rejected = false;
        try {
            (void)engine.execute(root, {}, false, true, "run_cancel_case", resume_opts);
        } catch (const WorkflowIssue& wi) {
            tamper_resume_rejected = (wi.code == "checkpoint_mismatch");
        }
        check(tamper_resume_rejected, "resume must reject tampered checkpoint output");

        // 7. End-to-end execution of registered 3.8B-E typed extension hook
        auto ext_reg = builtin_workflow_registry();
        OperationDescriptor fit_desc;
        fit_desc.id = "character.fit";
        fit_desc.track_phase = "3.8B";
        fit_desc.summary = "Test-only registered B hook";
        fit_desc.permission = PermissionLevel::Write;
        fit_desc.status = SupportStatus::Supported;
        fit_desc.backends = {"cpu"};
        fit_desc.input_roles = {"reference_manifest"};
        fit_desc.output_roles = {"output"};
        fit_desc.params = {
            {"reference_manifest", "path", true, "Manifest", {}, {}},
            {"output", "path", true, "Output scene", {}, {}}
        };
        ext_reg.register_operation({
            std::move(fit_desc),
            {},
            [](const J& params, const StageContext& ctx) {
                (void)ctx.resolve_input(params.at("reference_manifest").get<std::string>());
                auto s = meshyni::load_scene(ctx.project_root / "run_full/artifacts/beacon.scene.json");
                const fs::path staged = ctx.register_output_file(params.at("output").get<std::string>());
                meshyni::save_scene(s, staged);
                ExtensionResult res;
                res.metrics_json = R"({"synthetic_hook": true})";
                return res;
            }
        });
        WorkflowEngine ext_engine(std::move(ext_reg));
        const J ext_spec = {
            {"schema", "meshyni.workflow.v1"},
            {"workflow_id", "ext_hook_e2e"},
            {"stages", {
                {{"id", "fit"}, {"op", "character.fit"},
                 {"params", {{"reference_manifest", "proc.workflow.json"}, {"output", "@run:fitted.scene.json"}}}},
                {{"id", "prev"}, {"op", "render.preview"},
                 {"params", {{"asset", "@stage:fit.output"}, {"width", 64}, {"height", 48}, {"output", "@run:fit.ppm"}}}}
            }}
        };
        ExecuteOptions ext_opts;
        ext_opts.permissions = {true, true, false};
        const J ext_res = ext_engine.execute(root, ext_spec.dump(), true, false, "run_ext_hook", ext_opts);
        check(ext_res.at("status") == "completed" && ext_res.at("complete") == true, "B-hook execute");
        verify_ppm_rendered(root / "run_ext_hook/artifacts/fit.ppm", 64, 48);

        // F named roles: each downstream stage receives the declared kind,
        // exact directory members, and a real topological dependency.
        auto role_reg = builtin_workflow_registry();
        OperationDescriptor producer;
        producer.id = "contract.bundle";
        producer.track_phase = "contract";
        producer.summary = "Test-only typed bundle producer";
        producer.permission = PermissionLevel::Write;
        producer.output_roles = {"output","bundle"};
        producer.params = {{"output","path",true,"report",{},{}},{"bundle","directory",true,"flat bundle",{},{}}};
        role_reg.register_operation({producer,{},[](const J& p,const StageContext& c){
            write_text(c.register_output_file(p.at("output").get<std::string>()),"report");
            auto folder=c.register_output_dir(p.at("bundle").get<std::string>());
            write_text(folder/"member.txt","bundle member");
            return ExtensionResult{};
        }});
        OperationDescriptor reader;
        reader.id = "contract.consume_bundle";
        reader.track_phase = "contract";
        reader.summary = "Test-only typed bundle consumer";
        reader.permission = PermissionLevel::Write;
        reader.input_roles = {"bundle","report"};
        reader.output_roles = {"output"};
        reader.params = {{"bundle","directory",true,"bundle",{},{}},{"report","path",true,"report",{},{}},
                         {"output","path",true,"saved result",{},{}}};
        role_reg.register_operation({reader,{},[](const J& p,const StageContext& c){
            auto bundle=c.resolve_input_dir(p.at("bundle").get<std::string>());
            auto report=c.resolve_input(p.at("report").get<std::string>());
            // A harmless rename of this test-owned temporary bundle verifies
            // that the StageContext retains the approved directory FD, not
            // a mutable name. Restore before publishing and checkpointing.
            const auto orig=fs::canonical(bundle), parked=orig.parent_path()/"bundle-test-held";
            fs::rename(orig,parked);
            std::string captured;
            try {
                auto same=c.resolve_input_dir(p.at("bundle").get<std::string>());
                check(same==bundle,"directory input was reopened by name");
                captured=read_bytes(same/"member.txt");
            } catch (...) { fs::rename(parked,orig); throw; }
            fs::rename(parked,orig);
            write_text(c.register_output_file(p.at("output").get<std::string>()),captured+read_bytes(report));
            return ExtensionResult{};
        }});
        WorkflowEngine role_engine(std::move(role_reg));
        J rolespec={{"schema","meshyni.workflow.v1"},{"workflow_id","role_contract"},
            {"stages",J::array({
                {{"id","writer.1"},{"op","contract.bundle"},{"params",{{"output","@run:report.txt"},{"bundle","@run:bundle"}}}},
                {{"id","reader"},{"op","contract.consume_bundle"},{"params",{{"bundle","@stage:writer.1.bundle"},{"report","@stage:writer.1.output"},{"output","@run:result.txt"}}}}
            })}};
        auto good_plan=role_engine.plan_json(root,rolespec,PlanOptions{{true,false,false},false});
        check(good_plan.at("can_execute") == true, "named directory/file roles failed plan");
        auto explicit_empty=rolespec; explicit_empty["description"]="";
        auto empty_plan=role_engine.plan_json(root,explicit_empty,PlanOptions{{true,false,false},false});
        check(empty_plan.at("plan_id")==good_plan.at("plan_id") &&
              empty_plan.at("spec_sha256")==good_plan.at("spec_sha256"),
              "optional empty metadata changed canonical plan identity");

        for (auto bad_ref : {"@stage:writer.1.missing","@stage:writer.1.output","@stage:writer.1.bundle/../escape"}) {
            auto bad=rolespec; bad["stages"][1]["params"]["bundle"]=bad_ref;
            bool denied=false;try {(void)role_engine.plan_json(root,bad,PlanOptions{{true,false,false},false});}catch(const WorkflowIssue&){denied=true;}
            check(denied,"unknown, mistyped or escaping named dependency accepted");
        }
        ExecuteOptions role_pause;role_pause.permissions={true,false,false};role_pause.max_stages=1;
        const auto half=role_engine.execute(root,rolespec.dump(),true,false,"run_roles",role_pause);
        check(half.at("status")=="paused","bundle stage pause");
        ExecuteOptions role_resume;role_resume.permissions={true,false,false};role_resume.resume=true;
        auto done=role_engine.execute(root,{},false,true,"run_roles",role_resume);
        check(done.at("complete")==true && done.at("reused_stages")==1 &&
              read_bytes(root/"run_roles/artifacts/result.txt")=="bundle memberreport",
              "named bundle role resume/consumer contents");
        auto receipt=J::parse(read_bytes(root/"run_roles/checkpoints/reader.checkpoint.json"));
        bool hashed_dir=false;for(const auto& x:receipt.at("input_hashes"))
            hashed_dir|=x.value("kind","")=="directory"&&x.at("members").contains("member.txt");
        check(hashed_dir,"directory input not bound to member receipts");
        write_text(root/"run_roles/artifacts/bundle/member.txt","changed");
        check(role_engine.inspect_run(root,"run_roles").at("integrity_ok") == false,"directory mutation undetected");
        std::cout << "PASS: 3.8A e2e procedural workflow, dry-run/permissions/VRAM, atomic rollback, cancel/resume, tamper, B-hook\n";
        return 0;
#else
        std::cout << "SKIP: Linux-scoped workflow test\n";
        return 0;
#endif
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
