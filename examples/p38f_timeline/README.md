# Native shot timeline — Phase 3.8F

A single JSON manifest with `schema: "meshyni.shot_timeline.v1"`, integer `fps` (1–120), integer `frames` (1–3600), `tracks` (0–1024), optional `clip`. Frame 0 occurs at time zero; frame n is n/fps seconds. The last frame is frames-1, not an additional endpoint. Source and timeline are separate declared input roles; no source paths embedded in timeline. The optional native recipe normal map is an explicit declared texture dependency.

`shot.animate` is a native workflow operation which evaluates one frame and writes a new native scene JSON; no hand-generated frame files or Python renderer. E's native sequence scheduler consumes the same evaluated Scene directly.

Each track uses `target`, optional `node` (numeric index or unique exact name; required for node targets), optional `interpolation` (linear default), and `keys` sorted by strictly increasing integer frame within the project. Scalar tracks accept a number or a singleton array. Vector tracks require exact width.

| Target | Width | Semantics |
|---|---:|---|
| camera.position / camera.target / camera.up | 3 | World-space, metres for xyz positions and direction for up |
| camera.fov_y_degrees | 1 | Vertical degrees, (0.01,179) |
| node.translation / node.scale | 3 | Parent-local metres, scale; no continuous singular scale crossing |
| node.rotation | 4 | Unit XYZW quaternion, parent-local |
| node.weights | asset morph width | Existing GLB target ordering, absolute weights in [-8,8] |

Supported interpolation:
- step holds the previous key; linear uses component interpolation, except rotation uses shortest-arc quaternion slerp.
- cubic uses component Hermite slopes in **value units per frame** via per-key `in` / `out` vectors. For quaternion rotation, cubic specifically means eased slerp (smoothstep), no component tangents.
- bezier uses outgoing/incoming **absolute value control points** of neighboring keys and normalized linear segment time. Rotation uses spherical de Casteljau with unit quaternion controls. Controls are mandatory on every key even when one endpoint control is not used.
- Before first key and after last key, hold the exact endpoint. Clip can provide `id` (unique name or index), `loop` (false default), optional `time` track of same `interpolation` and `keys` fields with values in clip seconds. Otherwise clip time is frame/fps; native sampler clamps or wraps. Sample clip first, then override explicitly authored local components/morph weights. No blend layers.
- Inspect each requested pose/camera; an invalid intermediate camera, singular scale or invalid interpolated component rejects rather than silently changing the shot.

`turntable.json` shows a curved camera glide with native animation; use the bundled `examples/p3_demo/beacon_bot.glb` (clip Walk). To use for a static scene remove the clip field. Other examples use the already validated source camera and arbitrary node name or numeric IDs.

Within a workflow, the stage params are:
```json
{"source":"examples/p3_demo/beacon_bot.glb",
 "timeline":"examples/p38f_timeline/turntable.json",
 "frame":18,
 "output_scene":"@run:turntable-frame.scene.json"}
```

Native scene-v1 JSON and self-contained GLB geometry retain existing import, UV, material and skinning limits. External GLB geometry buffers, sparse/exotic extensions, animated/imported GLB cameras, embedded image metadata, arbitrary paths, retargeting/blends, dynamics and non-TRS targeted nodes are unsupported. For real external PNG/PPM textures, declare every exact input path in `textures` alongside source, and save a textured static frame in the same logical parent as that source (preserving relative texture names). For continuous sequences use the in-memory timeline/texture-root contract instead of serializing baked per-frame scene files. No quality or performance claim beyond the tests.


## Native character recipe (no lossy GLB conversion)

Select a self-contained F2 output from `character.autorig` directly by using `"source_kind":"native_character"`; use an authored named clip (e.g. IndependentBend), optional time retiming and camera tracks. With no clip the authored rest pose is rendered. Native evaluation drives the actual E rig, C transferred geometry, D eyes/skin/groom and attached accessories; it is not a hand-built per-frame scene. To preserve F2 named hinge constraints, this mode rejects arbitrary node/morph override tracks; author FK and expression keys through `character.autorig`. Static JSON/GLB modes continue to support all the tracks above.

Optional `"native_normal_map":"skin_normal.ppm"` binds the authenticated C bake normal texture to the native posed skin. The exact PPM must be explicitly exported from that same bake bundle to the same logical parent as the native recipe, declared in the stage's `textures` input list, and pass the recipe's geometry and byte-content identity; mismatches reject. F4 reads only the checked dependency (max 2 MiB) and F5 snapshots it. For example, `source:"@stage:rig.output"`, `textures:["@stage:export_maps.normal_map"]` where the export stage publishes `@run:skin_normal.ppm`. There is no automatic bundle lookup, hidden file access, animated albedo map, arbitrary retargeting, volumetric hair, cloth dynamics, or general contact guarantee. The rendered normal map is rest-space C detail carried through the posed UV and tangent frame.
