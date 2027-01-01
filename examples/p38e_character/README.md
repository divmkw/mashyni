# 3.8E: editable humanoid & GLB
This example is the original B adult humanoid, not a captured person or an imported production rig. Coordinates are metres, anatomical left +X, up +Y, anterior +Z. The source fixture is the C++ contract in `tests/character_rig_tests.cpp`. It actually builds the character, animates and reimports it. It does not render proof from photographs.

## Run (CPU)
Build target `meshyni_character_rig_tests`. Run it alone for an ephemeral GLB; to retain the generated model:
```sh
build-p38ab/meshyni_character_rig_tests --export /path/to/new-humanoid.glb
```
The destination must be a new filename on a local filesystem that supports hard links. The export is a reusable, skinned full body and eyes, not a sequence of baked vertex positions. Two animation clips accompany it. No private assets or external software are required.

## Native authoring
```cpp
auto model = meshyni::character_anatomy::build_character();
namespace cr = meshyni::character_rig;
cr::Settings config;
config.limits_rad["elbow.left"] = {0.0, 2.2};
auto rig = cr::build(model, config);
auto pose = meshyni::rest_pose(rig.asset);
cr::set_fk(rig, pose, "elbow.left", .45);
cr::set_shape(rig, pose, "smile", .4);
auto mesh = meshyni::bake_pose(rig.asset, pose).meshes.at(0);
// D: character_groom::evaluate(design, mesh) for fixed-topology pose-follow.
// P4 cloth: cr::step_garment(cloth, mesh, pins, solverConfig) for physics.
```
`Settings::placement` accepts body-space joint pivots, `limits_rad` accepts authored ranges, applied and validated when rebuilding the asset. Each `Joint` exposes its pivot, local hinge axis, range, parent, skin slot and mirrored partner. The bone-to-skin maps are deterministic, semantically masked capsule falloffs, topology smoothing, then four-weight normalization. Disjoint eye globes are rigidly parented to eye bones. Facial endpoint morphs are derived from P3.6; each elbow and knee also has a localized joint-angle-driven radial corrective. Shape drivers are evaluated during native editing and written to animation weight channels on export.

`aim()` enforces hinge constraints and returns the actual unachieved distance rather than treating an unreachable target as solved. `retarget()` transfers single-axis semantic rotations, proportions-scaled root translation and named face shapes between the same anatomy schema; arbitrary imported joint conventions, scale, and non-root translations are not silently retargeted. `record_clip()` compiles independently evaluated poses to legal glTF channels.

## Fixture and limits
33 uniquely timed samples (0–1 second, step in place), an arm raise and bend, shallow squat with planted soles, finger grasp, asymmetrical blink/smile, driven versus undriven knee deformation, and small pinned cloth patch. Contact gates: planted sole ≤5 mm; reachable wrist ≤2 mm; GLB round-trip sampled geometry delta <0.01 mm. This is not proof for a deep squat, full two-bone ball-and-socket rig, arbitrary imported assets or every possible combination of FKs and morphs. The diagnostic distinguishes geometric degeneration and orientation changes relative to transported normals. Per-triangle corner edge-ratio p95/max is reported, not a topological proof of nonintersection. Do not substitute average accuracy for an observed local defect.

GLB preserves unique single-primitive mesh-node geometry, normals/UVs/optional consistent tangents, constant metallic-roughness material, normalized four-joint binding, inverse binds, morph deltas, TRS hierarchy and supported animation interpolation. Optical layers, textures and Meshyni authoring constraints are not serialized; unsupported represented material channels are rejected. Cameras/lights are not exported by this character asset writer. Phase F's end-to-end agent workflow is separate.

Run `build-p38ab/meshyni_character_rig_tests --audit` for the more expensive full mesh collision test: it checks every sampled gait frame as well as the named holds and multiple fractions of the grasp, and rejects any crossing, inverted or degenerate tested triangle. The separate `meshyni_character_rig_groom_tests` executable applies the rig to D's grooming origin, garment and rigid spectacles, sweeps expressive articulated states, checks whole garment/body and eyewear/body intersections, and ensures that blinking does not pull on the glasses. `character_rig::write_glb(rig, destination)` additionally writes ordered morph names; use this overload for the editable character. Filesystem and path permission are inherited from the caller.
