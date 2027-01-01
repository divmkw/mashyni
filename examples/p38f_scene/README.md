# Native procedural studio example (Phase 3.8F)
An original editable scene made using only typed operations. No external asset generator, model download, private reference or custom rendering code.

From the project root, using the rebuilt native CLI:
```sh
meshyni agent-scene edit . @new examples/p38f_scene/primitive_studio.batch.json examples/p38f_scene/primitive_studio.scene.json
meshyni agent-scene inspect . examples/p38f_scene/primitive_studio.scene.json
```
The output path must not exist. The supplied checker texture is relative to that output scene. The batch explicitly frames the plinth subtree at 16:9; the surrounding studio floor can intentionally extend outside the camera, and the legacy static inspector reports framing at 4:3, not the final render aspect. Use a 16:9 render with that camera.

## Typed edit reference
Every created mesh takes a fresh `name` and optional existing `material` name/ID, `translation` (metres), and `parent` node name/ID. Existing material IDs and texture references survive edits. Scene edits are transactional and output to a fresh file.
- `sphere`: radius, segments (3–128, default 32), rings (4–64, default 16).
- `cylinder`: radius, height, segments (3–128, default 32), capped.
- `capsule`: radius, total height (≥ diameter), segments (3–128), rings per cap (2–32, default 8); exactly diameter yields a sphere, almost-degenerate straight sections are rejected.
- `torus`: major_radius, minor_radius (major > 1.001 × minor), segments (3–128, default 48), rings (6–64, default 16).
- `plane` / `floor`: size [width_x, depth_z]. For floor only, use around_node and optional margin_m instead of size/translation/parent to place and fit a plane at the exact world-space bottom of that subtree.
- `curve_tube` / `tube`: radius, points (2–64), segments (6–64, default 16). Capped, transported cross-sections on a piecewise-linear path. Each segment ≥4 radii; bends ≤60°; nonadjacent centerline clearance >2.5 radii. Not a general spline or self-intersection repair.
- `extruded_text`: text (1–32 characters, uppercase A–Z, 0–9 and spaces), height, depth, spacing (fraction of character height, 0.05–2, default .16). Original geometric block glyph union, front at +Z, centered horizontally, y=0 baseline. Not typography/font loading or arbitrary Unicode. Checkerboard corner pinches are joined deterministically. Each visible glyph is a closed solid. Disjoint letters are separate components.
- New solid dimensions: 0.0001–10000 m; manual plane/box retain the existing size limits. Geometric seams duplicate attributes rather than positions. Newly generated planes now use positive UV winding.
- `ground`: node, optional floor_y (default 0); translate the whole subtree so its lowest actual indexed world vertex meets that plane. Solves the parent’s affine transform; a singular parent is rejected.
- `frame_camera`: optional node (otherwise all instantiated geometry), azimuth_degrees (from +Z toward +X, default 35), elevation_degrees (default 15), aspect (default 4/3), padding (1.01–3, default 1.12), fov_y_degrees (10–120, default 45). Fits the eight corners of the actual world AABB. It is static camera placement, not timeline motion.
- `light_preset`: preset = three_point, rim, overcast, hard_key. Three_point uses three independently evaluated directional emitters (key/fill/rim); the other presets replace this rig with one directional emitter. Overcast uses a wide cone in path tracing, not a true HDR environment or extended area source. Legacy light op edits only the key, preserving any extra emitters. No claim that all preview backends reproduce wide-cone shadow softness.
- `fix_warning`: code = possible_crop / outside_frustum / nothing_in_frustum, plus the optional frame_camera fields. It reframes rather than changing geometry. Inspector emits a suggested edit for these warnings; other warnings explain why unsafe automatic repair is not performed.
- `material` / `edit_material`: optional base_color_texture and normal_texture, scene-relative paths or empty to clear. File-backed authoring verifies existing regular files via no-follow project paths before publishing. In-memory callers must supply their own scoped storage and asset validation.
