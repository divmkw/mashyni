# Meshyni Phase 3.8A Workflow & Capability Schema

**Schema versions:**
- Capabilities registry: `meshyni.capabilities.v1`
- Workflow specification: `meshyni.workflow.v1`
- Frozen plan / dry-run output: `meshyni.workflow_plan.v1`
- Per-stage checkpoint: `meshyni.workflow_checkpoint.v1`
- Run manifest: `meshyni.workflow_manifest.v1`
- Run inspection report: `meshyni.workflow_inspect.v1`
- Extension hook ABI: `meshyni.extension.v1`

## 1. Audited Capability Discovery

Query the native engine's exact supported, experimental, and unsupported operations:

```sh
./build/meshyni capabilities
./build/meshyni capabilities --op=scene.edit
./build/meshyni capabilities --compact
```

Or via Python SDK (`Meshyni.capabilities()`) and stdio MCP (`--enable-workflow` -> `capabilities`).

### Key Audit Facts (3.8A Baseline)
- `agent-scene` already implements **8** strict v1 operations: `material`, `edit_material`, `box`, `plane` (`size: [width_x, depth_z]`, `+Y` normal), `transform`, `assign_material`, `camera`, `light`.
- Phase 3.8B–E character operations (`character.fit`, `character.retopologize`, `character.surface_bake`, `character.groom`, `character.autorig`, `character.validate`) and Phase 3.8F ergonomic operations (`scene.primitive_extended`, `shot.timeline`, `shot.framing_preset`) are **explicitly marked `"status": "unsupported"`** with `unsupported_reason` and `remediation` until their respective C++ modules integrate.
- Native CLI, SDK, and MCP catalogs and exact bounds (`32 MiB` scene JSON, `64 KiB` / `128` ops batch, `256 MiB` SDK input, `4608 MiB` GPU budget cap leaving `>= 1536 MiB` free VRAM headroom on 6 GiB GTX 1660 SUPER) are published directly in `meshyni.capabilities.v1`.

## 2. Workflow Specification (`meshyni.workflow.v1`)

```json
{
  "schema": "meshyni.workflow.v1",
  "workflow_id": "procedural_beacon_demo",
  "description": "Small end-to-end procedural scene and CPU preview",
  "seed": 42,
  "transaction": "resumable",
  "budgets": {
    "max_output_bytes": 67108864,
    "max_estimated_seconds": 120.0,
    "max_vram_mib": 4608,
    "max_stages": 16
  },
  "stages": [
    {
      "id": "author",
      "op": "scene.edit",
      "params": {
        "asset": "@new",
        "output": "@run:beacon.scene.json",
        "ops": [
          {"op": "material", "name": "amber", "base_color": [0.9, 0.45, 0.1], "roughness": 0.35},
          {"op": "box", "name": "beacon", "size": [1, 2, 1], "material": "amber", "translation": [0, 1, 0]},
          {"op": "plane", "name": "floor", "size": [5, 5]},
          {"op": "camera", "position": [4, 3, 5], "target": [0, 1, 0], "fov_y_degrees": 45},
          {"op": "light", "direction": [-1, -2, -1], "intensity": 2.0}
        ]
      }
    },
    {
      "id": "inspect",
      "op": "scene.inspect",
      "params": {
        "asset": "@stage:author.output",
        "output": "@run:inspect.json"
      }
    },
    {
      "id": "preview",
      "op": "render.preview",
      "params": {
        "asset": "@stage:author.output",
        "width": 128,
        "height": 96,
        "output": "@run:preview.ppm"
      }
    }
  ]
}
```

### Stage References & Path Rules
- All paths are relative to `project_root` (no `..`, no leading `/`, no symlinks, no control characters).
- `@stage:<stage_id>.output`: binds an input parameter directly to an upstream stage's declared output and adds the dependency edge automatically.
- `@run:<relative_subpath>`: resolves inside `<run_dir>/artifacts/<relative_subpath>`, keeping workflow runs self-contained and collision-free.
- All external file outputs are staged privately and published atomically via POSIX `linkat` (strict no-clobber; pre-existing files never overwritten).

## 3. Permissions, Dry-Run, Transactions, Cancel & Resume

- **Permission levels:**
  - `read`: inspect/topology/dry-run operations.
  - `write`: requires `--allow-write` (`scene.edit`, `asset.convert`, `rig.pose`, `model.box`, `physics.drop`, etc.).
  - `render`: requires `--allow-render` (`render.preview`, `render.trace`, `render.raster`, `render.sequence`).
  - `cuda`: requires `--allow-cuda` whenever a stage selects CUDA (`backend: "cuda*"`, `denoise: "cuda-*"`, or `render.raster`). Zero silent fallback to CPU.
- **Dry-run (`workflow plan`):**
  - Validates schema, path containment, acyclic DAG, topological order, permissions, input existence, output no-clobber, disk free space, output byte bounds, analytical time bounds, VRAM estimates, and unsupported feature diagnostics (`unsupported_reason` + `remediation`).
  - Pass `@stdout` as the plan destination (or omit `output` in Python SDK / MCP) for pure read-only dry runs.
- **Transaction modes:**
  - `resumable` (default): commits `<run_dir>/checkpoints/<stage_id>.checkpoint.json` (with SHA-256 input/output verification and `plan_id` / `spec_sha256` binding) after each stage. Supports `--max-stages=N` pause, `SIGINT` / cooperative cancellation, and `--resume` (verifying intact checkpoints and reusing completed stages without re-running them).
  - `atomic` (`"transaction": "atomic"` or `--atomic`): if any stage fails or cancels before workflow completion, unlinks all outputs published during that run (verified by SHA-256), removes partial checkpoints, and marks `manifest.json` `"status": "rolled_back"`.

## 4. Typed Extension Hook Contract for Phases 3.8B–E

Modules in Phases 3.8B–E remain completely independent C++ libraries until integration. At serial integration time, register native operations without modifying 3.8A core logic via `meshyni::workflow::CapabilityRegistry::register_operation`:

```cpp
#include "meshyni/capabilities.hpp"
#include "meshyni/workflow.hpp"

void register_p38b_character_extensions(meshyni::workflow::CapabilityRegistry& reg) {
    using namespace meshyni::workflow;
    OperationDescriptor desc;
    desc.id = "character.fit";
    desc.track_phase = "3.8B";
    desc.summary = "Calibrated multi-view anatomical character reconstruction.";
    desc.permission = PermissionLevel::Write;
    desc.status = SupportStatus::Supported; // transitions slot from Unsupported -> Supported
    desc.backends = {"cpu"};
    desc.input_roles = {"reference_manifest"};
    desc.output_roles = {"output"};
    desc.params = {
        {"reference_manifest", "path", true, "Calibrated multi-view reference manifest JSON.", {}, {}},
        {"output", "path", true, "New editable character .scene.json path.", {}, {}}
    };

    reg.register_operation({
        std::move(desc),
        [](const nlohmann::json& params, const std::filesystem::path&,
           const std::map<std::string, std::uint64_t>& known_bytes) {
            ResourceEstimate est;
            est.estimated_output_bytes_min = 1024ULL * 1024ULL;
            est.estimated_output_bytes_max = 24ULL * 1024ULL * 1024ULL;
            est.output_size_confidence = "bounded_estimate";
            est.estimated_seconds_min = 0.5;
            est.estimated_seconds_max = 15.0;
            est.time_basis = "38b_multiview_irls_heuristic";
            return est;
        },
        [](const nlohmann::json& params, const StageContext& ctx) {
            auto manifest_path = ctx.resolve_input(params.at("reference_manifest").get<std::string>());
            auto staged_scene = ctx.register_output_file(params.at("output").get<std::string>());
            // Call 3.8B native fitting library, save scene to staged_scene, return metrics JSON.
            ExtensionResult res;
            res.metrics_json = R"({"median_ipd_error": 0.012})";
            return res;
        }
    });
}
```

### Extension Integration Guarantees
1. **Validation & Dependency Wiring:** Declaring `input_roles` and `output_roles` automatically gives the extension `@stage:<id>.output` resolution, `@run:` artifact staging, topological sorting, path sandboxing (`O_NOFOLLOW`), and atomic no-clobber publication (`linkat`).
2. **Checkpoint & Lineage:** Every published file is SHA-256 hashed, checkpointed, and recorded in `manifest.json` lineage automatically.
3. **ABI Check:** `OperationDescriptor::abi_version` must equal `meshyni.extension.v1`.
4. **Honesty Rule:** Do NOT mark a hook `SupportStatus::Supported` until its native C++ implementation and regression tests are integrated and verified.

**Receipt and publication rules (3.8A candidate):** Printing a dry-run plan needs no write permission. Saving a new plan or executing any workflow (including read-only operations that would create a run manifest) requires explicit write permission. Checkpoints are mandatory; an explicit `checkpoint:false` is rejected rather than yielding a non-resumable half-run. Receipts bind the exact logical and resolved input/output set, operation, stage and plan identity. Directory outputs are bounded flat bundles (up to 4096 regular files and 1 GiB); hashes and lengths of all members are checked at inspect/resume. Sequence bundles are staged in a private directory and published without replacing a destination. If cancellation interrupts the stage, resume repeats that stage, not a partial checkpoint. Digests detect accidental changes, not adversarial rewriting of every metadata file by the project owner.

## 3.8F native authoring additions

The capability CLI now reports the same executable registry used by the workflow engine. Inspect the schema for each operation rather than assuming that a legacy placeholder capability is an executable alias. Character fit/retopology/bake/groom/rig/validation/export use typed native character revisions; new primitives, framing and lighting use the existing native scene.edit operation, and shot.animate / shot.render_sequence use the separately versioned native timeline. Unsupported standalone placeholder names continue to fail explicitly with remediation.

A typed dependency is @stage:stage_id.output_role. For example @stage:bake.bundle names a directory-producing role while @stage:pose.output_scene names a native scene file produced by shot.animate. The historical @stage:id.output remains supported for a declared output named output and aliases a sole output when its name differs. File versus directory kinds are verified and unknown output roles, invalid names, directory-member suffixes and mismatched kinds are rejected. Directory inputs/outputs are flat, bounded regular-file bundles (4096 files, 1 GiB, no links); receipts bind their actual inventory and member hashes. A declared directory input can be resolved only through the vetted native StageContext resolver. Published output paths cannot overlap a managed directory bundle or overwrite workflow metadata. Successful multi-artifact stages count actual bytes against the workflow output budget.

For scene.edit and textured render.trace/render.raster/render.sequence operations, declare every external texture file in textures (each is an exact project-relative path or a typed upstream file reference, not a wildcard). New inline material texture paths are interpreted relative to the resulting scene. Source-relative texture paths must be preserved when moving textured scene files; undeclared, unused and path-escaping texture paths cannot produce a successful workflow stage. Native shot operations declare their exact additional dependencies as documented in their capabilities.

SDK: workflow_operation(operation, params, run_dir, allow_write=False, allow_render=False, allow_cuda=False, budgets=None) builds a one-stage native workflow and returns the same verified receipt as workflow_execute. The opt-in MCP workflow_operation mirrors native operator-level permissions; P5 default read-only tools are unchanged. Multi-stage callers should use workflow_execute and typed output references. See examples/p38f_workflow/ for a full native synthetic reference pipeline and its explicit export limitations.

Native moving character template: a native timeline can select source_kind native_character and an optional native_normal_map basename. The source is the editable rigged recipe; the explicit named map file from asset.export is produced from a verified native bake_bundle and sits beside the recipe. Pass exact typed file references in textures. This preserves native groom/rig during motion without relying on lossy GLB conversion; no implicit read of members inside a producer directory. The native recipe verifies the bake-normal map's provenance before linking. The other bake channels remain inspectable maps; they are not all automatically applied to the native motion path.

Optional workflow description may be omitted or empty; frozen plan serialization retains the canonical empty description and accepts it at resume, with unchanged deterministic plan identity. A directory role's verified member inventory is read from the same opened directory FD retained during native consumer execution; consumers must use the held directory and declared flat members. This is bounded project data handling, not an arbitrary path-reading capability.
