# Phase 3.8A Baseline Fixtures

Synthetic, non-destructive workflow specifications and measurement record templates for Phase 3.8A:

- `workload1_procedural.workflow.json`: Standalone procedural beacon + floor `plane` + inspection + `320x240` CPU preview + `160x120` 4-spp CPU path trace. Runs inside an isolated temporary workspace with zero pre-existing assets required.
- `workload3_rig_shot.workflow.json`: Animated rig shot workflow consuming a disposable workspace copy of `examples/p3_demo/beacon_bot.glb` (named `beacon_bot.glb` in the workspace root), baking `Walk` at `0.4 s`, adding a `plane` floor and camera/light via `scene.edit`, inspecting framing, and rendering previews.
- `baseline_record_template.json`: Machine-readable record schema for logging timed Meshyni and Blender comparison runs without guessing unmeasured fields.

Workload 2 (detailed multi-view reference-fit character) awaits Phase 3.8B–E module integration before measurement. Never modify `examples/p3_demo/beacon_bot.glb` in place; copy it to a temporary workspace before running `workload3_rig_shot.workflow.json`.
