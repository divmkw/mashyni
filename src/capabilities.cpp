#include "meshyni/capabilities.hpp"
#include "meshyni/workflow.hpp"
#include "meshyni/core.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cctype>
#include <iostream>
#include <stdexcept>

namespace meshyni::workflow {
namespace {
using J = nlohmann::json;

bool valid_op_id(std::string_view id) {
    if (id.empty() || id.size() > 64) return false;
    bool has_alpha = false;
    for (unsigned char c : id) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-') {
            if (c >= 'a' && c <= 'z') has_alpha = true;
        } else {
            return false;
        }
    }
    return has_alpha && id.front() != '.' && id.back() != '.';
}

ParamFieldSpec p_req(std::string name, std::string type, std::string desc, std::string constraints = {}) {
    return {std::move(name), std::move(type), true, std::move(desc), {}, std::move(constraints)};
}

ParamFieldSpec p_opt(std::string name, std::string type, std::string desc, std::string def_json = {},
                     std::string constraints = {}) {
    return {std::move(name), std::move(type), false, std::move(desc), std::move(def_json), std::move(constraints)};
}

J parse_optional_json(const std::string& raw) {
    if (raw.empty()) return nullptr;
    return J::parse(raw);
}

J cli_entry(std::string cmd, std::string synopsis, std::string phase, std::string permission,
            std::string backends, std::string notes) {
    return {{"command", std::move(cmd)},
            {"synopsis", std::move(synopsis)},
            {"phase", std::move(phase)},
            {"permission", std::move(permission)},
            {"backends", std::move(backends)},
            {"status", "supported"},
            {"notes", std::move(notes)}};
}

J sdk_entry(std::string op, std::string signature, std::string permission, std::string limits, std::string notes) {
    return {{"operation", std::move(op)},
            {"signature", std::move(signature)},
            {"permission", std::move(permission)},
            {"status", "supported"},
            {"limits", std::move(limits)},
            {"notes", std::move(notes)}};
}

J mcp_entry(std::string tool, std::string mode, std::string gate, std::string limits, std::string notes) {
    return {{"tool", std::move(tool)},
            {"mode", std::move(mode)},
            {"launch_gate", std::move(gate)},
            {"status", "supported"},
            {"limits", std::move(limits)},
            {"notes", std::move(notes)}};
}

J cli_catalog_json() {
    return J::array({
        cli_entry("--version", "meshyni --version", "P0", "read", "cpu", "Print engine version string."),
        cli_entry("--help", "meshyni --help", "P0", "read", "cpu", "Print CLI usage summary."),
        cli_entry("doctor", "meshyni doctor", "P0", "read", "cpu", "Report engine core and CUDA runtime discovery."),
        cli_entry("gpu-doctor", "meshyni gpu-doctor", "P2", "read", "cuda", "Probe NVIDIA driver PTX/device compatibility without rendering."),
        cli_entry("capabilities", "meshyni capabilities [--op=OP] [--compact]", "3.8A", "read", "cpu",
                  "Emit versioned machine-readable capability, schema, limits, and extension audit JSON."),
        cli_entry("workflow",
                  "meshyni workflow capabilities|plan|execute|inspect ...",
                  "3.8A", "read|write|render", "cpu|cuda",
                  "Bounded transactional workflow dry-run, checkpointed execution, rollback, resume, and run inspection."),
        cli_entry("inspect", "meshyni inspect <asset.obj|asset.gltf|asset.glb|scene.json>", "P1", "read", "cpu",
                  "Inspect native scene geometry counts, instances, and world bounds."),
        cli_entry("convert", "meshyni convert <asset-or-scene> <new-scene.json>", "P1", "write", "cpu",
                  "Import OBJ/glTF/GLB/JSON, fit camera when imported, validate, and save new native v1 scene JSON."),
        cli_entry("render", "meshyni render <asset-or-scene> <new-preview.ppm> [width height]", "P1", "render", "cpu",
                  "Deterministic single-sample CPU reference rasterizer outputting RGB8 P6 PPM (<=2048px)."),
        cli_entry("trace", "meshyni trace <asset-or-scene> <new.ppm|new.png|new.pfm> [width height samples bounces cpu|cuda]",
                  "P2", "render", "cpu|cuda",
                  "Shared CPU/CUDA GGX path tracer; explicit backend selection with zero silent CPU fallback."),
        cli_entry("trace-opt",
                  "meshyni trace-opt <asset> <out> <w> <h> <spp> <bounces> <cpu|cuda> <bvh> <batch> <trav> <samp> [kernel]",
                  "P3.7", "render", "cpu|cuda",
                  "Opt-in BVH/batch/cached/stratified/opaque-specialized path tracing."),
        cli_entry("trace-progressive",
                  "meshyni trace-progressive <asset> <out> <w> <h> <total-spp> <pass-spp> <bounces> <cpu|cuda> [filtered]",
                  "P3.6", "render", "cpu|cuda",
                  "Deterministic progressive linear accumulation (<=1B sample-bounces) + optional separate filtered output."),
        cli_entry("trace-progressive-opt",
                  "meshyni trace-progressive-opt <asset> <out> <w> <h> <total> <pass> <bounces> <cpu|cuda> <bvh> <batch> <trav> <samp> [filtered]",
                  "P3.7", "render", "cpu|cuda",
                  "Opt-in progressive accumulation with BVH/batch/traversal/sampling flags."),
        cli_entry("raster", "meshyni raster <asset-or-scene> <new.png|ppm|pfm> <width> <height> <1|4> [shadows|no-shadows]",
                  "P3.7", "render", "cuda",
                  "Headless CUDA tiled depth-buffered rasterizer (1 or 4 coverage samples; no silent CPU fallback)."),
        cli_entry("trace-quality",
                  "meshyni trace-quality <asset> <out> <w> <h> <spp> <bounces> <cpu|cuda> <off|cpu-detail|cpu-balanced|cuda-detail|cuda-balanced>",
                  "P3.7", "render", "cpu|cuda",
                  "Path tracing with optional spatial edge-aware linear denoiser and timings."),
        cli_entry("agent-scene inspect", "meshyni agent-scene inspect <project-root> <relative.scene.json>",
                  "P5", "read", "cpu",
                  "Project-scoped dir-fd inspection returning node/mesh/material IDs, topology, and 4:3 frustum diagnostics."),
        cli_entry("agent-scene edit", "meshyni agent-scene edit <project-root> <relative.scene.json|@new> <relative-batch.json> <new-relative.scene.json>",
                  "P5", "write", "cpu",
                  "Transactional no-clobber v1 batch edit (<=64 KiB, <=128 ops): Typed native scene.edit operations; see agent_scene_ops audit for primitives, framing, lighting and limits."),
        cli_entry("shot-sequence", "meshyni shot-sequence <project-root> <output-dir> <manifest.shot.json> [--max-new=N]",
                  "3.8F","render","cpu|cuda",
                  "Native timeline scheduler with explicit bounded chunks (<=96 new frames per call), verified checkpoint resume and profiles; no MP4/audio mux."),
        cli_entry("sequence", "meshyni sequence <asset-root> <output-dir> <w> <h> <fps> <backend> <spp> <denoiser> [--max-new=N] [--bounces=B] <frame...>",
                  "P3.7/P5", "render", "cpu|cuda",
                  "Resumable lossless P6 frame sequence + per-frame CRC32/JSON sidecars; does not encode MP4 or mux audio."),
        cli_entry("rig-inspect", "meshyni rig-inspect <rigged.glb|gltf>", "P3", "read", "cpu",
                  "Inspect joints, skins, bindings, morph target counts, nodes, and clips."),
        cli_entry("pose", "meshyni pose <rigged.glb> <clip|@rest> <seconds> <new-scene.json>", "P3", "write", "cpu",
                  "Evaluate clip or rest pose, bake morph-then-LBS into static v1 scene JSON, and report deformation metrics."),
        cli_entry("pose-ik", "meshyni pose-ik <rigged.glb> <clip> <seconds> <node-indices> <x> <y> <z> <new-scene.json>", "P3", "write", "cpu",
                  "Constrained positional CCD IK solve + baked static scene JSON."),
        cli_entry("pose-render", "meshyni pose-render <rigged.glb> <clip> <seconds> <new.png|ppm|pfm> [w h spp bounces cpu|cuda]", "P3", "render", "cpu|cuda",
                  "Bake posed frame and path-trace directly."),
        cli_entry("pose-sequence", "meshyni pose-sequence <rigged.glb> <clip> <new-dir> [fps w h]", "P3", "render", "cpu",
                  "CPU raster preview sequence across an animation clip (<=10s, <=241 frames)."),
        cli_entry("model-box", "meshyni model-box <new.json> <loX> <loY> <loZ> <hiX> <hiY> <hiZ>", "P3.5", "write", "cpu",
                  "Construct axis-aligned outward-wound box mesh scene."),
        cli_entry("model-boolean", "meshyni model-boolean <a.json> <b.json> <union|intersection|difference> <new.json>", "P3.5", "write", "cpu",
                  "Exact analytic CSG on two untransformed axis-aligned box scenes (not general arbitrary mesh CSG)."),
        cli_entry("model-topology", "meshyni model-topology <scene> <mesh-index>", "P3.5", "read", "cpu",
                  "Half-edge topology, boundary/non-manifold/winding/degeneracy/volume diagnostics."),
        cli_entry("model-refine", "meshyni model-refine <scene> <mesh-index> <max-edge-m> <new.json>", "P3.5", "write", "cpu",
                  "Conforming longest-edge triangle refinement."),
        cli_entry("model-subdivide", "meshyni model-subdivide <scene> <mesh-index> <levels<=5> <new.json>", "P3.5", "write", "cpu",
                  "Planar quad pairing + Catmull-Clark subdivision + triangulation."),
        cli_entry("model-simplify", "meshyni model-simplify <scene> <mesh-index> <tolerance> <new.json>", "P3.5", "write", "cpu",
                  "Conservative planar degree-3 fan simplification."),
        cli_entry("model-weld", "meshyni model-weld <scene> <mesh-index> <tolerance> <new.json>", "P3.5", "write", "cpu",
                  "Position/attribute vertex welding within tolerance."),
        cli_entry("model-brush", "meshyni model-brush <scene> <mesh-index> <cx> <cy> <cz> <radius> <strength> <new.json>", "P3.5", "write", "cpu",
                  "Spherical falloff normal-displacement brush on static mesh."),
        cli_entry("model-mirror", "meshyni model-mirror <scene> <mesh-index> <axis 0|1|2> <plane> <new.json>", "P3.5", "write", "cpu",
                  "Reflect mesh across coordinate axis plane."),
        cli_entry("model-extrude", "meshyni model-extrude <scene> <mesh-index> <face-index> <distance> <new.json>", "P3.5", "write", "cpu",
                  "Single-face local extrusion along face normal."),
        cli_entry("model-inset", "meshyni model-inset <scene> <mesh-index> <face-index> <fraction> <new.json>", "P3.5", "write", "cpu",
                  "Single-face inset."),
        cli_entry("model-split-edge", "meshyni model-split-edge <scene> <mesh-index> <from> <to> <fraction> <new.json>", "P3.5", "write", "cpu",
                  "Topological edge split."),
        cli_entry("model-cut-plane", "meshyni model-cut-plane <scene> <mesh-index> <nx> <ny> <nz> <offset-m> <new.json>", "P3.5", "write", "cpu",
                  "Split crossing triangles along plane without deleting or capping."),
        cli_entry("model-reference-fit", "meshyni model-reference-fit <spec.json>", "P3.5", "read", "cpu",
                  "Calibrated camera similarity or single authored delta_m basis fit + held-out residuals."),
        cli_entry("model-intersections", "meshyni model-intersections <scene> <mesh-index>", "P3.5", "read", "cpu",
                  "Bounded triangle intersection scan (<=1M candidate pairs)."),
        cli_entry("model-bevel-box", "meshyni model-bevel-box <scene> <mesh-index> <setback-m> <new.json>", "P3.5", "write", "cpu",
                  "Analytic planar chamfer on box mesh only."),
        cli_entry("model-apply-normal", "meshyni model-apply-normal <scene> <mesh-index> <relative-map.ppm> <new.json>", "P3.5", "write", "cpu",
                  "Attach validated raw linear PPM normal map in same asset directory."),
        cli_entry("model-groom-demo", "meshyni model-groom-demo <new.json> [tube-sides]", "P3.5", "write", "cpu",
                  "Original curved white-fiber geometric tube fixture."),
        cli_entry("model-groom", "meshyni model-groom <scene> <mesh-index> <density/m2> <length-m> <root-radius-m> <seed> <new.json>", "P3.5", "write", "cpu",
                  "Deterministic barycentric surface-rooted tapered geometric tubes (not optical fiber BSDF)."),
        cli_entry("model-uv-inspect", "meshyni model-uv-inspect <scene> <mesh-index> <resolution>", "P3.5", "read", "cpu",
                  "UV bounds, flipped/degenerate triangles, overlap pairs, and texel density check."),
        cli_entry("model-uv-pack", "meshyni model-uv-pack <scene> <mesh-index> <resolution> <padding-px> <new.json>", "P3.5", "write", "cpu",
                  "Uniform-cell independent triangle chart UV packer."),
        cli_entry("model-bake-detail", "meshyni model-bake-detail <low> <low-idx> <high> <high-idx> <res> <max-dist-m> <new-dir>", "P3.5", "write", "cpu",
                  "Signed projection-cage normal.ppm, displacement_m.json, and mask.pgm bake."),
        cli_entry("face-fit", "meshyni face-fit <bounded-spec.json>", "P3.6", "read", "cpu",
                  "IRLS semantic channel reconstruction + weak perspective camera estimate (<=16 MiB JSON)."),
        cli_entry("face-anatomy-demo", "meshyni face-anatomy-demo <new-scene.json>", "P3.6", "write", "cpu",
                  "Original closed semantic head + globe template fixture (angular baseline)."),
        cli_entry("face-expression-demo", "meshyni face-expression-demo <new-scene.json> <neutral|blink|smile|jaw-open|look-up|look-down>", "P3.6", "write", "cpu",
                  "Evaluate semantic facial pose preset with clearance/inversion diagnostics."),
        cli_entry("face-bridge-loops", "meshyni face-bridge-loops <scene> <mesh-index> <loops.json> <interior-rows> <new.json>", "P3.6", "write", "cpu",
                  "Bridge two disjoint opposing boundary loops without moving original vertices."),
        cli_entry("face-groom-demo", "meshyni face-groom-demo <new-scene.json> [fine|coarse]", "P3.6", "write", "cpu",
                  "Original anchored Bezier scalp/brow/lash geometric tube fixture."),
        cli_entry("sim-drop", "meshyni sim-drop <new-scene.json> [y0 steps dt substeps restitution]", "P4", "write", "cpu",
                  "Rigid sphere drop onto ground plane with trajectory diagnostics."),
        cli_entry("sim-collide", "meshyni sim-collide <new-scene.json> [boxes steps dt substeps stack|impact|ramp]", "P4", "write", "cpu",
                  "Multi-body rigid stack/impact/ramp simulation."),
        cli_entry("sim-cloth", "meshyni sim-cloth <new-scene.json> [sphere|softbody|rig ...]", "P4", "write", "cpu",
                  "XPBD cloth drape, soft-body drop, or posed-rig garment collision."),
        cli_entry("sim-particles", "meshyni sim-particles <new-scene.json> [steps dt seed emit-count point|disk|mesh]", "P4", "write", "cpu",
                  "Deterministic particle emitter and turbulence simulation."),
        cli_entry("sim-fluid", "meshyni sim-fluid <new-scene.json> [dambreak|cloth-coupled [steps dt substeps]]", "P4", "write", "cpu",
                  "PBF fluid simulation and optional two-way cloth coupling."),
        cli_entry("sim-fracture", "meshyni sim-fracture <new-scene.json> [impulse fragments seed steps dt]", "P4", "write", "cpu",
                  "Watertight Voronoi fracture + secondary dust simulation."),
        cli_entry("sim-cuda-check", "meshyni sim-cuda-check [cpu|cuda|parity [particle-count steps dt]]", "P4", "read", "cpu|cuda",
                  "Verify XPBD particle/distance constraint CPU vs CUDA PTX parity.")
    });
}

J sdk_catalog_json() {
    return J::array({
        sdk_entry("capabilities", "capabilities(operation=None)", "read", "read-only JSON query", "3.8A machine-readable capability audit."),
        sdk_entry("workflow_plan", "workflow_plan(spec, output=None, allow_write=False, allow_render=False, allow_cuda=False)", "read|write",
                  "spec<=256KiB; stages<=64", "3.8A dry-run plan, dependencies, permissions, estimates, diagnostics."),
        sdk_entry("workflow_execute", "workflow_execute(spec, run_dir, allow_write=False, allow_render=False, allow_cuda=False, max_stages=None, resume=False, atomic=False)",
                  "read|write|render", "bounded stages, explicit permissions", "3.8A transactional checkpointed workflow runner."),
        sdk_entry("shot_sequence","shot_sequence(manifest, output, max_new=96, resume=False, allow_write=False, allow_render=False, allow_cuda=False)",
                  "render","<=96 new frames/call, total native timeline <=3600, explicit resume","Native shot manifest and verified frame receipts."),
        sdk_entry("workflow_operation", "workflow_operation(operation, params, run_dir, allow_write=False, allow_render=False, allow_cuda=False, budgets=None)",
                  "read|write|render","one registered typed operation; verified run receipt","3.8F direct authoring stage, no custom script."),
        sdk_entry("workflow_inspect", "workflow_inspect(run_dir)", "read", "read-only directory inspect", "3.8A inspect workflow manifest, checkpoints, and lineage."),
        sdk_entry("inspect", "inspect(asset)", "read", "input<=256MiB", "Native geometry/bounds inspection."),
        sdk_entry("validate", "validate(asset)", "read", "input<=256MiB", "Project-scoped preflight + native inspection."),
        sdk_entry("rig_inspect", "rig_inspect(asset)", "read", "glTF/GLB<=256MiB", "Inspect skeleton, morphs, and clips."),
        sdk_entry("scene_inspect", "scene_inspect(asset)", "read", ".json<=32MiB", "Inspect scene IDs, topology, and 4:3 framing."),
        sdk_entry("convert", "convert(asset, output)", "write", "preserve texture dir", "Convert asset to native v1 JSON."),
        sdk_entry("scene_edit", "scene_edit(asset, batch, output)", "write", "batch<=64KiB, ops<=128", "Apply version-1 edit ops (includes plane and box)."),
        sdk_entry("prepare_gltf", "prepare_gltf(asset, output)", "write", "dense<=64MiB, Pillow optional", "Materialize sparse/strided glTF accessors & extract images."),
        sdk_entry("pose", "pose(asset, clip, seconds, output)", "write", "0<=seconds<=86400", "Bake animated clip or @rest to static JSON."),
        sdk_entry("sim_drop", "sim_drop(output, y0=2.0, steps=30, dt=1/60, substeps=2, restitution=0.3)", "write", "steps<=600", "Bounded rigid drop."),
        sdk_entry("render", "render(asset, output, width=320, height=240)", "render", "1..2048px, <=2,097,152 px", "CPU reference PPM preview."),
        sdk_entry("raster", "raster(asset, output, width=320, height=240, samples=1, shadows=True)", "render", "CUDA, samples in {1,4}", "Explicit CUDA raster render; no CPU fallback."),
        sdk_entry("trace_quality", "trace_quality(asset, output, width=160, height=120, spp=2, bounces=2, backend='cpu', denoise='off')", "render", "w*h*spp*b<=32M", "CPU or CUDA path trace + optional denoise."),
        sdk_entry("trace_opt", "trace_opt(asset, output, ...)", "render", "w*h*spp*b<=32M", "Opt-in BVH/batch/cached/stratified/opaque-auto path trace."),
        sdk_entry("sequence", "sequence(frames, output, width=160, height=120, fps=12, backend='cpu', spp=1, denoise='off')", "render", "1..96 frames, w*h*frames*spp<=16M, no MP4 mux", "Resumable lossless PPM sequence directory.")
    });
}

J mcp_catalog_json() {
    return J::array({
        mcp_entry("inspect", "read", "default", "input<=32MiB (max 128MiB)", "Native asset inspection."),
        mcp_entry("rig_inspect", "read", "default", "glTF/GLB", "Native rig/clip inspection."),
        mcp_entry("validate", "read", "default", "input<=32MiB", "Asset preflight + native inspection."),
        mcp_entry("scene_inspect", "read", "default", "scene JSON", "Native scene ID/topology/framing inspection."),
        mcp_entry("capabilities", "read", "--enable-workflow", "read-only JSON", "3.8A capability/schema discovery (behind --enable-workflow to preserve P5 default tool list)."),
        mcp_entry("workflow_plan", "read", "--enable-workflow", "inline spec<=64KiB, dry-run", "3.8A read-only dry-run plan, estimates, and unsupported diagnostics."),
        mcp_entry("workflow_inspect", "read", "--enable-workflow", "existing run dir", "3.8A inspect workflow manifest and checkpoints."),
        mcp_entry("convert", "write", "--allow-write", "new output only", "Convert asset to native scene JSON."),
        mcp_entry("prepare_gltf", "write", "--allow-write", "new directory", "Prepare glTF/GLB for native rig import."),
        mcp_entry("scene_edit", "write", "--allow-write", "batch file<=64KiB", "Apply v1 edit batch file."),
        mcp_entry("scene_edit_inline", "write", "--allow-write", "1..32 inline ops (box/plane/...)", "Apply inline v1 edit ops without batch file."),
        mcp_entry("pose", "write", "--allow-write", "0<=seconds<=3600", "Bake pose to static scene JSON."),
        mcp_entry("sim_drop", "write", "--allow-write", "steps<=120", "Bounded rigid drop."),
        mcp_entry("shot_sequence","render","--enable-workflow --allow-write --allow-render (+ --allow-cuda)",
                  "<=96 new frames/call; explicit resume","Native longer timeline chunking with checkpoint identity verification."),
        mcp_entry("workflow_operation", "write", "--enable-workflow --allow-write (+ --allow-render / --allow-cuda)",
                  "one registered typed operation; params bounded","3.8F native single-operation shortcut."),
        mcp_entry("workflow_execute", "write", "--enable-workflow --allow-write (+ --allow-render / --allow-cuda)", "stages<=32, explicit permissions", "3.8A bounded transactional workflow execution."),
        mcp_entry("render", "render", "--allow-write --allow-render", "<=512x512, inline PNG<=512KiB", "Small CPU preview PPM + optional inline PNG."),
        mcp_entry("raster", "render", "--allow-write --allow-render", "<=512x512, samples in {1,4}", "Bounded CUDA raster preview."),
        mcp_entry("trace_quality", "render", "--allow-write --allow-render", "<=256x256, spp<=4, bounces<=4, denoise=off", "Small path-trace preview."),
        mcp_entry("trace_opt", "render", "--allow-write --allow-render", "<=256x256, spp<=4, bounces<=4", "Small opt-in optimized trace preview."),
        mcp_entry("sequence", "render", "--allow-write --allow-render", "1..4 frames, <=256x256, spp<=2", "Bounded multi-frame PPM sequence.")
    });
}

J agent_scene_ops_json() {
    return J::array({
        {{"op", "material"}, {"required", {"name"}}, {"optional", {"base_color", "metallic", "roughness","base_color_texture","normal_texture"}}, {"notes", "Create new material; RGB [0,1], roughness/metallic [0,1]."}},
        {{"op", "edit_material"}, {"required", {"material"}}, {"optional", {"base_color", "metallic", "roughness","base_color_texture","normal_texture"}}, {"notes", "Edit existing material by name or numeric ID."}},
        {{"op", "box"}, {"required", {"name"}}, {"optional", {"size", "material", "translation", "parent"}}, {"notes", "Axis-aligned box centered at local origin; default size [1,1,1]."}},
        {{"op", "plane"}, {"required", {"name"}}, {"optional", {"size", "material", "translation", "parent"}}, {"notes", "Already implemented: XZ quad with +Y normal; size=[width_x, depth_z]."}},
        {{"op", "transform"}, {"required", {"node"}}, {"optional", {"translation", "matrix"}}, {"notes", "Set local translation OR 16-element affine column-major matrix."}},
        {{"op", "assign_material"}, {"required", {"mesh", "material"}}, {"optional", J::array()}, {"notes", "Bind material index/name to mesh index/name."}},
        {{"op", "camera"}, {"required", J::array()}, {"optional", {"position", "target", "up", "fov_y_degrees"}}, {"notes", "Update scene camera (fov_y in [1,175])."}},
        {{"op", "light"}, {"required", J::array()}, {"optional", {"direction", "color", "intensity", "angular_radius_degrees"}}, {"notes", "Update directional light (intensity [0,1e4], angular radius [0,90])."}},
        {{"op","sphere"},{"required",{"name","radius"}},{"optional",{"segments","rings","material","translation","parent"}},{"notes","Bounded UV sphere with positive radius and pole-safe topology."}},
        {{"op","cylinder"},{"required",{"name","radius","height"}},{"optional",{"segments","material","translation","parent"}},{"notes","Capped cylinder oriented along local Y."}},
        {{"op","capsule"},{"required",{"name","radius","height"}},{"optional",{"segments","rings","material","translation","parent"}},{"notes","Capped capsule; total height includes both caps and must be >= diameter."}},
        {{"op","torus"},{"required",{"name","major_radius","minor_radius"}},{"optional",{"segments","rings","material","translation","parent"}},{"notes","Ring torus; positive major radius must exceed minor."}},
        {{"op","floor"},{"required",{"name"}},{"optional",{"size","material","translation","parent","around_node","margin_m"}},{"notes","Manual horizontal plane; around_node fits a floor under exact subtree bounds with margin, replacing size/translation/parent."}},
        {{"op","tube"},{"required",{"name","points","radius"}},{"optional",{"segments","material","translation","parent"}},{"notes","Capped polyline, 2..64 points, segments at least 4 radii, bend <=60 degrees, nonadjacent clearance >2.5 radii."}},
        {{"op","curve_tube"},{"required",{"name","points","radius"}},{"optional",{"segments","material","translation","parent"}},{"notes","Alias for capped polyline tube; not an unrestricted spline."}},
        {{"op","extruded_text"},{"required",{"name","text","height","depth"}},{"optional",{"spacing","material","translation","parent"}},{"notes","Original bounded extruded block glyphs; 1..32 ASCII uppercase A-Z, 0-9 and spaces only."}},
        {{"op","ground"},{"required",{"node"}},{"optional",{"floor_y"}},{"notes","Move selected subtree onto an explicit floor height."}},
        {{"op","frame_camera"},{"required",J::array()},{"optional",{"node","azimuth_degrees","elevation_degrees","aspect","padding","fov_y_degrees"}},{"notes","Bounded framing of actual scene or subtree bounds."}},
        {{"op","fix_warning"},{"required",{"code"}},{"optional",{"node","azimuth_degrees","elevation_degrees","aspect","padding","fov_y_degrees"}},{"notes","Only possible_crop, outside_frustum, nothing_in_frustum support framing remediation; other warning codes fail explicitly."}},
        {{"op","light_preset"},{"required",{"preset"}},{"optional",J::array()},{"notes","Directional presets three_point, rim, overcast, hard_key. Three-point uses additional directional lights; not HDR/area lights."}}
    });
}

J descriptor_to_json(const OperationDescriptor& d) {
    J params = J::array();
    for (const auto& p : d.params) {
        J pj = {{"name", p.name}, {"type", p.type}, {"required", p.required}, {"description", p.description}};
        if (!p.default_json.empty()) pj["default"] = parse_optional_json(p.default_json);
        if (!p.constraints_json.empty()) pj["constraints"] = parse_optional_json(p.constraints_json);
        params.push_back(std::move(pj));
    }
    J j = {
        {"id", d.id},
        {"track_phase", d.track_phase},
        {"summary", d.summary},
        {"permission", to_string(d.permission)},
        {"status", to_string(d.status)},
        {"backends", d.backends},
        {"input_roles", d.input_roles},
        {"output_roles", d.output_roles},
        {"cli_equivalents", d.cli_equivalents},
        {"sdk_equivalents", d.sdk_equivalents},
        {"mcp_equivalents", d.mcp_equivalents},
        {"limits", d.limits},
        {"approximations", d.approximations},
        {"params", std::move(params)},
        {"supports_checkpoint", d.supports_checkpoint},
        {"supports_dry_run_estimate", d.supports_dry_run_estimate},
        {"abi_version", d.abi_version}
    };
    if (!d.unsupported_reason.empty()) j["unsupported_reason"] = d.unsupported_reason;
    if (!d.remediation.empty()) j["remediation"] = d.remediation;
    return j;
}

void add_builtin_ops(CapabilityRegistry& reg) {
    auto add = [&](OperationDescriptor d) {
        reg.register_operation({std::move(d), {}, {}});
    };

    // 1. asset.inspect
    add({
        "asset.inspect", "P1/3.8A",
        "Inspect native scene, OBJ, or glTF/GLB geometry counts, instances, and world bounds.",
        PermissionLevel::Read, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset"}, {"output"},
        {"meshyni inspect <asset>"}, {"inspect", "validate"}, {"inspect", "validate"},
        {"Max scene JSON 32 MiB; OBJ 32 MiB; glTF 64 MiB; max 8M instantiated triangles."},
        {"Reports geometry/bounds validity only; not a visual quality certificate."},
        {
            p_req("asset", "path", "Project-relative .obj, .gltf, .glb, or .json asset path (or @stage:<id>.output)."),
            p_opt("output", "path", "Optional new .json file to write the inspection report.")
        },
        true, true
    });

    // 2. asset.convert
    add({
        "asset.convert", "P1/3.8A",
        "Convert OBJ, glTF/GLB, or JSON asset into a validated new native v1 scene JSON.",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset"}, {"output"},
        {"meshyni convert <asset> <new-scene.json>"}, {"convert"}, {"convert"},
        {"Textured scenes must save in the same directory as input to preserve relative texture paths."},
        {"OBJ UVs flip V on import; static glTF omits animations, skins, morphs, and embedded textures."},
        {
            p_req("asset", "path", "Project-relative .obj, .gltf, .glb, or .json asset path."),
            p_req("output", "path", "New project-relative .json scene path.")
        },
        true, true
    });

    // 3. scene.inspect
    add({
        "scene.inspect", "P5/3.8A",
        "Inspect native v1 scene node/mesh/material IDs, topology health, and 4:3 camera framing diagnostics.",
        PermissionLevel::Read, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset"}, {"output"},
        {"meshyni agent-scene inspect <root> <rel.json>"}, {"scene_inspect"}, {"scene_inspect"},
        {"Scene <=32 MiB; topology budget 16,384 tris/mesh and 65,536 tris cumulative."},
        {"Conservative world-AABB 4:3 frustum test (1 mm near plane); not occlusion or collision validation."},
        {
            p_req("asset", "path", "Project-relative .json scene (or @stage:<id>.output)."),
            p_opt("output", "path", "Optional new .json file to write the full inspection report.")
        },
        true, true
    });

    // 4. scene.edit
    add({
        "scene.edit", "P5/3.8A/3.8F",
        "Apply strict native v1 primitives, materials, transforms, grounding, camera/framing and lighting edits to @new or existing scene.",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset", "batch","textures"}, {"output"},
        {"meshyni agent-scene edit <root> <input|@new> <batch.json> <new.json>"},
        {"scene_edit"}, {"scene_edit", "scene_edit_inline"},
        {"1..128 ops; batch<=64 KiB; collection cap 4096; 250k vertices and 500k triangles; explicit texture paths and preserved relative roots."},
        {"Bounded native procedural geometry; no arbitrary script, imported-font system or simulation."},
        {
            p_req("asset", "string", "Existing project-relative .json path, '@new', or '@stage:<id>.output'."),
            p_req("output", "path", "New project-relative .json scene path."),
            p_opt("ops", "array", "Inline array of 1..128 typed v1 edit objects (mutually exclusive with batch).", {}, R"({"minItems":1,"maxItems":128})"),
            p_opt("batch", "path", "Project-relative v1 batch .json file (mutually exclusive with ops)."),
            p_opt("textures","array","Exact texture dependency paths or typed stage output references; required when the result uses external textures.",{},R"({"maxItems":128})")
        },
        true, true
    });

    // 5. rig.inspect
    add({
        "rig.inspect", "P3/3.8A",
        "Inspect rigged glTF/GLB skeleton hierarchy, skins, morph targets, and animation clips.",
        PermissionLevel::Read, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset"}, {"output"},
        {"meshyni rig-inspect <rig.glb|gltf>"}, {"rig_inspect"}, {"rig_inspect"},
        {"glTF/GLB<=64 MiB native; <=4 joint weights per vertex; no sparse accessors without prepare_gltf."},
        {"Reports rig structure only; use prepare_gltf first if sparse/strided accessors exist."},
        {
            p_req("asset", "path", "Project-relative .gltf or .glb rigged asset."),
            p_opt("output", "path", "Optional new .json file to save rig report.")
        },
        true, true
    });

    // 6. rig.pose
    add({
        "rig.pose", "P3/3.8A",
        "Sample @rest or clip time (with optional positional CCD IK) and bake morph-then-LBS into a new static v1 scene JSON.",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset"}, {"output"},
        {"meshyni pose ...", "meshyni pose-ik ..."}, {"pose"}, {"pose"},
        {"seconds in [0, 86400]; optional ik_chain 2..64 node indices; preserves texture directory rule."},
        {"Deformation report checks edge stretch and degeneracy only, not physical collision clearance."},
        {
            p_req("asset", "path", "Project-relative .gltf or .glb rigged asset."),
            p_req("clip", "string", "Clip name, clip index string, or '@rest'."),
            p_opt("seconds", "number", "Clip evaluation timestamp in seconds [0, 86400].", "0", R"({"minimum":0,"maximum":86400})"),
            p_req("output", "path", "New project-relative .json scene path."),
            p_opt("ik_chain", "array", "Optional 2..64 integer node indices for positional CCD IK."),
            p_opt("ik_target", "array", "Optional [x,y,z] target in meters when ik_chain is supplied.")
        },
        true, true
    });

    // 7. model.box
    add({
        "model.box", "P3.5/3.8A",
        "Construct a valid outward-wound axis-aligned box scene from min/max coordinates in meters.",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {}, {"output"},
        {"meshyni model-box <new.json> loX loY loZ hiX hiY hiZ"}, {}, {},
        {"hi > lo componentwise; finite coordinates."},
        {"Creates single-material static scene with auto-fitted camera."},
        {
            p_req("lo", "array", "Minimum [x,y,z] corner in meters."),
            p_req("hi", "array", "Maximum [x,y,z] corner in meters."),
            p_req("output", "path", "New project-relative .json scene path.")
        },
        true, true
    });

    // 8. model.topology
    add({
        "model.topology", "P3.5/3.8A",
        "Run half-edge topology validation and optional bounded triangle intersection check on a scene mesh.",
        PermissionLevel::Read, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset"}, {"output"},
        {"meshyni model-topology <scene> <mesh-index>", "meshyni model-intersections <scene> <mesh-index>"}, {}, {},
        {"Intersection pair scan capped at 1,000,000 candidate pairs."},
        {"Topology checks index adjacency; split UV/normal seams report open edges intentionally."},
        {
            p_req("asset", "path", "Project-relative .json scene (or @stage:<id>.output)."),
            p_opt("mesh_index", "integer", "Target mesh index in scene.", "0", R"({"minimum":0,"maximum":4095})"),
            p_opt("check_intersections", "boolean", "Also run bounded self-intersection scan.", "false"),
            p_opt("output", "path", "Optional new .json file to store topology report.")
        },
        true, true
    });

    // 9. render.preview
    add({
        "render.preview", "P1/3.8A",
        "Render a deterministic single-sample CPU reference preview to a new RGB8 P6 PPM file.",
        PermissionLevel::Render, SupportStatus::Supported, {}, {},
        {"cpu"}, {"asset"}, {"output"},
        {"meshyni render <asset> <new.ppm> [w h]"}, {"render"}, {"render"},
        {"width/height in [1, 2048], total pixels <= 2,097,152."},
        {"Reference flat/Lambertian CPU rasterizer without shadows, textures, or indirect lighting."},
        {
            p_req("asset", "path", "Project-relative .obj, .gltf, .glb, or .json (or @stage:<id>.output)."),
            p_req("output", "path", "New project-relative .ppm image path."),
            p_opt("width", "integer", "Image width in pixels.", "320", R"({"minimum":1,"maximum":2048})"),
            p_opt("height", "integer", "Image height in pixels.", "240", R"({"minimum":1,"maximum":2048})")
        },
        true, true
    });

    // 10. render.trace
    add({
        "render.trace", "P2/P3.7/3.8A",
        "Render a path-traced image using explicit CPU or CUDA backend and optional spatial denoiser (no silent CPU fallback).",
        PermissionLevel::Render, SupportStatus::Supported, {}, {},
        {"cpu", "cuda"}, {"asset","textures"}, {"output"},
        {"meshyni trace ...", "meshyni trace-quality ..."}, {"trace_quality"}, {"trace_quality"},
        {"w/h in [1,2048], pixels<=2,097,152, spp in [1,128], bounces in [1,12], w*h*spp*bounces<=128M; CUDA requires allow_cuda."},
        {"CUDA requests never silently fall back to CPU; spatial denoiser is optional and edge-aware."},
        {
            p_req("asset", "path", "Project-relative asset/scene (or @stage:<id>.output)."),
            p_req("output", "path", "New .ppm, .png, or .pfm output image path."),
            p_opt("width", "integer", "Image width.", "160", R"({"minimum":1,"maximum":2048})"),
            p_opt("height", "integer", "Image height.", "120", R"({"minimum":1,"maximum":2048})"),
            p_opt("spp", "integer", "Samples per pixel.", "4", R"({"minimum":1,"maximum":128})"),
            p_opt("bounces", "integer", "Maximum path bounces.", "4", R"({"minimum":1,"maximum":12})"),
            p_opt("backend", "enum", "Explicit execution backend.", "\"cpu\"", R"({"enum":["cpu","cuda"]})"),
            p_opt("denoise", "enum", "Optional spatial linear denoiser.", "\"off\"", R"({"enum":["off","cpu-detail","cpu-balanced","cuda-detail","cuda-balanced"]})"),
            p_opt("seed", "integer", "Deterministic RNG seed.", "42", R"({"minimum":0,"maximum":4294967295})"),
            p_opt("exposure", "number", "Exposure EV offset.", "0", R"({"minimum":-10,"maximum":10})"),
            p_opt("textures","array","Exact texture dependency paths or typed stage output references; required when the result uses external textures.",{},R"({"maxItems":128})")
        },
        true, true
    });

    // 11. render.raster
    add({
        "render.raster", "P3.7/3.8A",
        "Render using native headless CUDA depth-buffered rasterizer (1 or 4 coverage samples; requires allow_cuda).",
        PermissionLevel::Render, SupportStatus::Supported, {}, {},
        {"cuda"}, {"asset","textures"}, {"output"},
        {"meshyni raster ..."}, {"raster"}, {"raster"},
        {"Requires allow_cuda and NVIDIA driver/PTX; w/h<=2048, samples in {1,4}, no CPU fallback."},
        {"Hard directional shadows only; no indirect diffuse or multi-bounce reflections."},
        {
            p_req("asset", "path", "Project-relative asset/scene (or @stage:<id>.output)."),
            p_req("output", "path", "New .png, .ppm, or .pfm output image path."),
            p_opt("width", "integer", "Image width.", "320", R"({"minimum":1,"maximum":2048})"),
            p_opt("height", "integer", "Image height.", "240", R"({"minimum":1,"maximum":2048})"),
            p_opt("samples", "integer", "Coverage samples per pixel (1 or 4).", "1", R"({"enum":[1,4]})"),
            p_opt("shadows", "boolean", "Enable BVH-assisted hard directional shadows.", "true"),
            p_opt("mode", "enum", "Raster shading mode.", "\"shaded\"", R"({"enum":["shaded","base_color","world_normal"]})"),
            p_opt("textures","array","Exact texture dependency paths or typed stage output references; required when the result uses external textures.",{},R"({"maxItems":128})")
        },
        true, true
    });

    // 12. render.sequence
    add({
        "render.sequence", "P3.7/P5/3.8A",
        "Render a deterministic resumable lossless PPM frame sequence directory with per-frame CRC32 manifests.",
        PermissionLevel::Render, SupportStatus::Supported, {}, {},
        {"cpu-raster", "cpu-path", "cuda-raster", "cuda-path", "cuda-path-opt"}, {"frames","textures"}, {"output"},
        {"meshyni sequence ..."}, {"sequence"}, {"sequence"},
        {"1..96 frames per workflow stage; w*h*frames*spp<=16M; CUDA backends require allow_cuda."},
        {"Emits lossless RGB8 P6 frames and metadata only; no automatic MP4 video encoding or audio mux."},
        {
            p_req("frames", "array", "Array of 1..96 project-relative .json scene paths (or @stage:<id>.output)."),
            p_req("output", "directory", "New project-relative output directory path."),
            p_opt("width", "integer", "Frame width.", "160", R"({"minimum":1,"maximum":2048})"),
            p_opt("height", "integer", "Frame height.", "120", R"({"minimum":1,"maximum":2048})"),
            p_opt("fps", "integer", "Frames per second.", "12", R"({"minimum":1,"maximum":60})"),
            p_opt("backend", "enum", "Explicit sequence render backend.", "\"cpu-raster\"", R"({"enum":["cpu-raster","cpu-path","cuda-raster","cuda-path","cuda-path-opt"]})"),
            p_opt("spp", "integer", "Samples per pixel.", "1", R"({"minimum":1,"maximum":32})"),
            p_opt("bounces", "integer", "Path bounces (path backends only).", "3", R"({"minimum":1,"maximum":12})"),
            p_opt("denoiser", "enum", "Optional denoiser.", "\"none\"", R"({"enum":["none","cpu-bilateral","cuda-detail","cuda-balanced"]})"),
            p_opt("seed", "integer", "RNG seed.", "42", R"({"minimum":0,"maximum":4294967295})"),
            p_opt("textures","array","Exact texture dependency paths or typed stage output references; required when the result uses external textures.",{},R"({"maxItems":128})")
        },
        true, true
    });

    // 13. physics.drop
    add({
        "physics.drop", "P4/3.8A",
        "Run deterministic rigid sphere drop simulation and save final scene plus trajectory metrics.",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {}, {"output"},
        {"meshyni sim-drop <new.json> [y0 steps dt substeps restitution]"}, {"sim_drop"}, {"sim_drop"},
        {"y0 in [0.5, 100], steps in [1, 1200], dt in [1e-5, 0.1], substeps in [1, 64], restitution in [0, 1]."},
        {"Fixed discrete substep stepping without continuous TOI/CCD."},
        {
            p_req("output", "path", "New project-relative .json scene path."),
            p_opt("y0", "number", "Initial sphere center height in meters.", "2.25", R"({"minimum":0.5,"maximum":100})"),
            p_opt("steps", "integer", "Simulation steps.", "30", R"({"minimum":1,"maximum":1200})"),
            p_opt("dt", "number", "Timestep in seconds.", "0.016666666666666666", R"({"minimum":0.00001,"maximum":0.1})"),
            p_opt("substeps", "integer", "Substeps per frame.", "8", R"({"minimum":1,"maximum":64})"),
            p_opt("restitution", "number", "Coefficient of restitution [0,1].", "0.3", R"({"minimum":0,"maximum":1})")
        },
        true, true
    });

    // 14. face.anatomy_demo
    add({
        "face.anatomy_demo", "P3.6/3.8A",
        "Generate original closed semantic facial anatomy template fixture (not real-photo likeness reconstruction).",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {}, {"output"},
        {"meshyni face-anatomy-demo <new.json>"}, {}, {},
        {"resolution in {1,2}; head_width [0.88,1.12]; nose_projection [0.75,1.25]; ear_relief [0.7,1.3]; neck_width [0.8,1.2]."},
        {"Original parametric template only; full body/face reference authoring awaits 3.8B."},
        {
            p_req("output", "path", "New project-relative .json scene path."),
            p_opt("resolution", "integer", "Template subdivision level (1 or 2).", "1", R"({"enum":[1,2]})"),
            p_opt("head_width", "number", "Width proportion.", "1.0", R"({"minimum":0.88,"maximum":1.12})"),
            p_opt("nose_projection", "number", "Nose projection factor.", "1.0", R"({"minimum":0.75,"maximum":1.25})"),
            p_opt("ear_relief", "number", "Auricular fold factor.", "1.0", R"({"minimum":0.7,"maximum":1.3})"),
            p_opt("neck_width", "number", "Neck width proportion.", "1.0", R"({"minimum":0.8,"maximum":1.2})")
        },
        true, true
    });

    // 15. face.expression_demo
    add({
        "face.expression_demo", "P3.6/3.8A",
        "Evaluate P3.6 semantic template facial expression preset and record clearance/inversion diagnostics.",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {}, {"output"},
        {"meshyni face-expression-demo <new.json> <preset>"}, {}, {},
        {"Presets: neutral, blink, smile, jaw-open, look-up, look-down."},
        {"Template-only expression checks; full FACS rig and arbitrary character rigs await 3.8E."},
        {
            p_req("output", "path", "New project-relative .json scene path."),
            p_opt("preset", "enum", "Facial expression preset.", "\"neutral\"", R"({"enum":["neutral","blink","smile","jaw-open","look-up","look-down"]})")
        },
        true, true
    });

    // 16. groom.demo
    add({
        "groom.demo", "P3.5/3.8A",
        "Generate original curved white-fiber tapered geometric tube groom sample.",
        PermissionLevel::Write, SupportStatus::Supported, {}, {},
        {"cpu"}, {}, {"output"},
        {"meshyni model-groom-demo <new.json> [sides]"}, {}, {},
        {"sides in [3, 16]."},
        {"Tessellated opaque anisotropic geometric tubes, not optical fiber BSDF or native curve ray primitives."},
        {
            p_req("output", "path", "New project-relative .json scene path."),
            p_opt("sides", "integer", "Tube cross-section sides.", "3", R"({"minimum":3,"maximum":16})")
        },
        true, true
    });

    // Documented UNSUPPORTED extension slots (3.8B-F) — never faked or silently degraded.
    add({
        "character.fit", "3.8B",
        "Anatomically coherent full-character generation and multi-view calibrated reference fitting.",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Phase 3.8B full-body/face anatomical construction and multi-view reference fitting is not yet integrated into this 3.8A kernel.",
        "Fix-or-clear: Wait for 3.8B extension registration, or use existing 'face.anatomy_demo' / CLI 'face-fit' / 'model-reference-fit' for calibrated fixture studies.",
        {"cpu"}, {"reference_manifest"}, {"output"},
        {}, {}, {},
        {"Requires 3.8B native module registration via meshyni::workflow::CapabilityRegistry."},
        {"Will emit confidence-labeled reconstructions rather than exact unseen-anatomy claims once integrated."},
        {p_req("reference_manifest", "path", "Calibrated reference manifest JSON."), p_req("output", "path", "New character scene JSON.")},
        true, true
    });

    add({
        "character.retopologize", "3.8C",
        "Feature-aware deformation-ready quad retopology and semantic loop transfer.",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Phase 3.8C general deformation-aware character retopology is not yet integrated.",
        "Fix-or-clear: Wait for 3.8C extension registration, or use CLI 'model-subdivide' / 'model-simplify' for planar static quads.",
        {"cpu"}, {"asset"}, {"output"},
        {}, {}, {},
        {"Requires 3.8C native module registration."}, {},
        {p_req("asset", "path", "Source character sculpt JSON."), p_req("output", "path", "Retopologized character scene JSON.")},
        true, true
    });

    add({
        "character.surface_bake", "3.8C",
        "Seam-aware character UV layout, high-to-low surface detail bake, and weight/morph transfer.",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Phase 3.8C integrated character UV/detail/weight transfer pipeline is not yet integrated.",
        "Fix-or-clear: Wait for 3.8C extension registration, or use CLI 'model-uv-pack' + 'model-bake-detail' for standalone triangle meshes.",
        {"cpu"}, {"low_asset", "high_asset"}, {"output"},
        {}, {}, {},
        {"Requires 3.8C native module registration."}, {},
        {p_req("low_asset", "path", "Low-poly deformable mesh."), p_req("high_asset", "path", "High-res sculpt mesh."), p_req("output", "path", "Baked asset directory or scene.")},
        true, true
    });

    add({
        "character.groom", "3.8D",
        "Character hair, brows, lashes, garments, and physically grounded skin/eye/fabric material authoring.",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Phase 3.8D integrated character groom, accessory, and layered material system is not yet integrated.",
        "Fix-or-clear: Wait for 3.8D extension registration, or use 'groom.demo' / CLI 'model-groom' / 'face-groom-demo' for geometric tube baselines.",
        {"cpu"}, {"asset"}, {"output"},
        {}, {}, {},
        {"Requires 3.8D native module registration."}, {},
        {p_req("asset", "path", "Character mesh scene."), p_req("output", "path", "Groomed character scene JSON.")},
        true, true
    });

    add({
        "character.autorig", "3.8E",
        "Semantic humanoid skeleton placement, normalized auto-skinning, corrective shapes, and GLB round-trip export.",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Phase 3.8E automatic rigging, weight synthesis, retargeting, and GLB export are not yet integrated.",
        "Fix-or-clear: Wait for 3.8E extension registration, or use 'rig.inspect' and 'rig.pose' on an already-rigged glTF/GLB asset.",
        {"cpu"}, {"asset"}, {"output"},
        {}, {}, {},
        {"Requires 3.8E native module registration."}, {},
        {p_req("asset", "path", "Character mesh scene."), p_req("output", "path", "Rigged character output.")},
        true, true
    });

    add({
        "character.validate", "3.8E",
        "Full character pose, garment clearance, contact drift, and deformation QA gate.",
        PermissionLevel::Read, SupportStatus::Unsupported,
        "Phase 3.8E/3.8G full character deformation and garment clearance validator is not yet integrated.",
        "Fix-or-clear: Wait for 3.8E integration, or use 'model.topology' + 'scene.inspect' + 'rig.pose' deformation metrics.",
        {"cpu"}, {"asset"}, {"output"},
        {}, {}, {},
        {"Requires 3.8E native module registration."}, {},
        {p_req("asset", "path", "Character rig or scene."), p_opt("output", "path", "Optional validation JSON report.")},
        true, true
    });

    add({
        "scene.primitive_extended", "3.8F",
        "Extended procedural primitives (sphere, cylinder, capsule, torus, curve/tube, extruded_text).",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Extended procedural primitives are native scene.edit operations, not a separate workflow operation.",
        "Use scene.edit with the audited typed primitive operations in agent_scene_ops.",
        {"cpu"}, {"asset"}, {"output"},
        {}, {}, {},
        {"Use actual scene.edit operations; no duplicate primitive executor."}, {},
        {p_req("primitive", "string", "Primitive kind."), p_req("output", "path", "Output scene path.")},
        true, true
    });

    add({
        "shot.timeline", "3.8F",
        "Declarative single-scene keyframed timelines for cameras, transforms, morphs, and skeletal clips.",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Use the separately registered shot.animate or shot.render_sequence capability; this legacy name has no executor.",
        "Use shot.animate or shot.render_sequence with an explicitly authored native timeline.",
        {"cpu"}, {"asset"}, {"output"},
        {}, {}, {},
        {"Planned for 3.8F."}, {},
        {p_req("asset", "path", "Base scene."), p_req("output", "path", "Timeline scene.")},
        true, true
    });

    add({
        "shot.framing_preset", "3.8F",
        "One-call auto-grounding, bounding-box orbit framing, and named studio lighting presets.",
        PermissionLevel::Write, SupportStatus::Unsupported,
        "Auto-framing and lighting are native scene.edit operations, not a duplicate standalone workflow operation.",
        "Use scene.edit ground, frame_camera, and light_preset operations.",
        {"cpu"}, {"asset"}, {"output"},
        {}, {}, {},
        {"Planned for 3.8F."}, {},
        {p_req("asset", "path", "Scene path."), p_req("output", "path", "Framed scene path.")},
        true, true
    });
}

} // namespace

std::string to_string(PermissionLevel p) {
    switch (p) {
        case PermissionLevel::Read: return "read";
        case PermissionLevel::Write: return "write";
        case PermissionLevel::Render: return "render";
    }
    return "read";
}

std::string to_string(SupportStatus s) {
    switch (s) {
        case SupportStatus::Supported: return "supported";
        case SupportStatus::Experimental: return "experimental";
        case SupportStatus::Unsupported: return "unsupported";
    }
    return "unsupported";
}

CapabilityRegistry CapabilityRegistry::builtin() {
    CapabilityRegistry reg;
    add_builtin_ops(reg);
    return reg;
}

void CapabilityRegistry::register_operation(RegisteredOperation op) {
    const auto& d = op.descriptor;
    if (!valid_op_id(d.id))
        throw std::invalid_argument("Invalid capability operation id: " + d.id);
    if (d.abi_version != kExtensionAbiVersion)
        throw std::invalid_argument("Incompatible extension ABI version for " + d.id);
    if (d.status == SupportStatus::Unsupported && d.unsupported_reason.empty())
        throw std::invalid_argument("Unsupported operation must declare unsupported_reason: " + d.id);
    ops_[d.id] = std::move(op);
}

bool CapabilityRegistry::has(std::string_view id) const {
    return ops_.find(id) != ops_.end();
}

const RegisteredOperation* CapabilityRegistry::find(std::string_view id) const {
    auto it = ops_.find(id);
    return it == ops_.end() ? nullptr : &it->second;
}

RegisteredOperation* CapabilityRegistry::find_mutable(std::string_view id) {
    auto it = ops_.find(id);
    return it == ops_.end() ? nullptr : &it->second;
}

std::vector<std::string> CapabilityRegistry::operation_ids() const {
    std::vector<std::string> out;
    out.reserve(ops_.size());
    for (const auto& kv : ops_) out.push_back(kv.first);
    return out;
}

J CapabilityRegistry::to_json(std::string_view filter_op) const {
    if (!filter_op.empty()) {
        const auto* op = find(filter_op);
        if (!op) throw std::invalid_argument("Unknown capability operation: " + std::string(filter_op));
        return {
            {"schema", std::string(kCapabilitiesSchemaVersion)},
            {"engine_version", std::string(meshyni::version())},
            {"extension_abi", std::string(kExtensionAbiVersion)},
            {"workflow_schema", std::string(kWorkflowSchemaVersion)},
            {"operation", descriptor_to_json(op->descriptor)}
        };
    }

    J operations = J::array();
    std::size_t n_supported = 0, n_experimental = 0, n_unsupported = 0;
    for (const auto& kv : ops_) {
        const auto& entry = kv.second;
        switch (entry.descriptor.status) {
            case SupportStatus::Supported: ++n_supported; break;
            case SupportStatus::Experimental: ++n_experimental; break;
            case SupportStatus::Unsupported: ++n_unsupported; break;
        }
        operations.push_back(descriptor_to_json(entry.descriptor));
    }

    const auto cli_cat = cli_catalog_json();
    const auto sdk_cat = sdk_catalog_json();
    const auto mcp_cat = mcp_catalog_json();

    return {
        {"schema", std::string(kCapabilitiesSchemaVersion)},
        {"engine_version", std::string(meshyni::version())},
        {"extension_abi", std::string(kExtensionAbiVersion)},
        {"workflow_schema", std::string(kWorkflowSchemaVersion)},
        {"audited_scopes", {
            {"native_cli", true},
            {"agent_scene_v1", true},
            {"python_sdk", true},
            {"stdio_mcp", true},
            {"character_38b_e_placeholders_marked_unsupported", true}
        }},
        {"limits", {
            {"scene_json_max_bytes", 32ULL << 20},
            {"agent_batch_max_bytes", 65536},
            {"agent_batch_max_ops", 128},
            {"workflow_spec_max_bytes", 262144},
            {"workflow_max_stages", 64},
            {"sdk_input_max_bytes", 256ULL << 20},
            {"mcp_default_asset_max_bytes", 32ULL << 20},
            {"mcp_max_asset_limit_bytes", 128ULL << 20},
            {"mcp_reply_max_bytes", 128ULL << 10},
            {"render_max_axis_px", 2048},
            {"render_max_pixels", 2097152},
            {"trace_max_sample_bounces_native", 128000000ULL},
            {"trace_max_sample_bounces_sdk", 32000000ULL},
            {"sequence_max_frames_sdk", 96},
            {"sequence_max_pixel_samples_sdk", 16000000ULL},
            {"sequence_max_frames_native", 14400},
            {"gpu_target_total_vram_mib", 6144},
            {"gpu_required_free_headroom_mib", 1536},
            {"gpu_workflow_budget_cap_mib", 4608}
        }},
        {"agent_scene_ops", agent_scene_ops_json()},
        {"summary", {
            {"total_operations", ops_.size()},
            {"supported_operations", n_supported},
            {"experimental_operations", n_experimental},
            {"unsupported_operations", n_unsupported},
            {"cli_commands", cli_cat.size()},
            {"sdk_operations", sdk_cat.size()},
            {"mcp_tools", mcp_cat.size()}
        }},
        {"operations", std::move(operations)},
        {"cli_catalog", cli_cat},
        {"sdk_catalog", sdk_cat},
        {"mcp_catalog", mcp_cat},
        {"extension_contract", {
            {"abi_version", std::string(kExtensionAbiVersion)},
            {"doc_path", "docs/WORKFLOW_SCHEMA.md"},
            {"registration_api", "meshyni::workflow::CapabilityRegistry::register_operation"},
            {"stage_reference_syntax", "@stage:<stage_id>.output"},
            {"run_artifact_syntax", "@run:<relative_path>"}
        }}
    };
}

std::string CapabilityRegistry::to_json_string(std::string_view filter_op, int indent) const {
    const auto j = to_json(filter_op);
    return indent >= 0 ? j.dump(indent) : j.dump();
}

int capabilities_cli(const std::vector<std::string>& args) {
    try {
        std::string filter_op;
        bool compact = false;
        for (const auto& a : args) {
            if (a.rfind("--op=", 0) == 0) {
                filter_op = a.substr(5);
                if (filter_op.empty()) throw std::invalid_argument("--op= requires an operation id");
            } else if (a == "--compact") {
                compact = true;
            } else {
                throw std::invalid_argument("Usage: meshyni capabilities [--op=<operation-id>] [--compact]");
            }
        }
        const auto reg = builtin_workflow_registry();
        std::cout << reg.to_json_string(filter_op, compact ? -1 : 2) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cout << J{{"ok", false},
                       {"schema", std::string(kCapabilitiesSchemaVersion)},
                       {"error", {{"code", "invalid_request"}, {"message", e.what()}}}}
                         .dump(-1, ' ', false, J::error_handler_t::replace)
                  << "\n";
        return 2;
    }
}

} // namespace meshyni::workflow
