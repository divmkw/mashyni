# Phase 3.8C — Production Topology, UVs, LOD & High-to-Low Bake/Transfer

Original synthetic fixture, native C++20 API contract, and C/D/E interface handoff for Phase **3.8C** (`meshyni::character_topology` and `meshyni::character_bake`).

## 1. Modules & CMake Registration (for Serial Integration Owner)

Add the new C++20 source files to `meshyni_core` in `CMakeLists.txt`:
- `src/character_topology.cpp`
- `src/character_bake.cpp`

Add the new test executables/CTests to the `foreach(module ...)` list in `CMakeLists.txt` (which links `meshyni_core` and includes `${MESHYNI_JSON_INCLUDE_DIR}`):
- `character_topology` -> `tests/character_topology_tests.cpp`
- `character_bake` -> `tests/character_bake_tests.cpp`

Public headers (`include/meshyni/character_topology.hpp`, `include/meshyni/character_bake.hpp`) do **not** include `<nlohmann/json*.hpp>`, preserving `MESHYNI_JSON_INCLUDE_DIR` as `PRIVATE` on `meshyni_core`.

### Suggested Serial CPU Compile & Test Commands
```sh
cmake -S . -B build-p38 -DCMAKE_BUILD_TYPE=Release -DMESHYNI_ENABLE_CUDA=OFF -DMESHYNI_ENABLE_DRIVER_PTX=OFF
cmake --build build-p38 --target meshyni_character_topology_tests meshyni_character_bake_tests --parallel 1
ctest --test-dir build-p38 -R "character_topology_contract|character_bake_contract" --output-on-failure
./build-p38/meshyni_character_topology_tests --document examples/p38c_character/topology_bake_fixture.json
./build-p38/meshyni_character_bake_tests --document examples/p38c_character/topology_bake_fixture.json
```

## 2. Real Capabilities & Explicit Limitations
- **Topology & Diagnostics (`character_topology`):**
  - Verifies finite coordinates/normals/UVs, welded single-component watertightness across explicit UV seams (`split_to_canonical` + `explicit_seams`), zero unintended boundary edges, zero-area triangles, outward normal consistency, ocular globe clearances, and BVH-accelerated self-intersection checks (`scan_self_intersections_bvh`).
  - Recovers curved animation-aware quad-dominant loops (`extract_quad_dominant_topology`) across structured anatomical surface strips while strictly keeping poles (crown, eye sockets, nose/mouth floors, ears, finger/toe tips, heel) and `96->36` / `20->38` transitions as explicit triangles. **Does not claim arbitrary unstructured polygon-soup quad retopology.**
- **Seam-Aware UV Unwrapping (`character_topology`):**
  - Decomposes `CharacterMesh` into semantic anatomical disk charts (head/neck slit along posterior midline `neck.c7 -> head.occiput -> head.crown`, torso front/back coronal tailoring seams, medial limb seams, dorsal/palmar hands, dorsal/plantar feet, optional separate ear islands, plus posterior-meridian unwrapped eye globes).
  - Never splits `protected_margin_vertices` (eyelids, waterlines, lip margins), preserving direct compatibility with P3.6 `extract_head_view` and `facial::make_template_rig` / `facial::evaluate`.
  - Uses positive Floater Mean-Value Coordinates onto strictly convex boundaries + flip-guarded relaxation + anatomical cavity unfolding, guarded harmonic solving and deterministic packing with pixel gutters (`padding_px`), validated against both `inspect_character_uvs` and P3.5 `surface::inspect_uv` (up to `100k` tris).
- **LOD Hierarchy (`character_topology`):**
  - `High` (`resolution=2`, when enabled and compatible), `Medium` (`resolution=1`), `Low` (`~0.35x` via anatomy-guarded QEM edge collapse protecting seams, margins, landmarks, and joint loops), and `Preview` (`~0.16x`).
  - Enforces manifold Link condition, triangle flip/aspect-ratio guards, UV flip guards, and eyeball clearance bounds.
- **High-to-Low Correspondence, Baking & Weight/Morph Transfer (`character_bake`):**
  - Uses a median-split 3D `HighBvh` to overcome `surface::bake_detail`'s brute-force 40M work limit on `res=2` (`186,360` tri) characters.
  - Enforces semantic region compatibility (`EyelidUpper*` never hits `EyelidLower*`, `LipUpper` never hits `LipLower`) and tightened thin-feature cages on fingers/toes/ears/lids/lips.
  - Bakes tangent-space normals (linear PPM matching `rt_trace_shared.hpp`), signed displacement (`displacement_m.json` + `displacement.pfm`), sRGB albedo (`albedo.ppm`), and linear roughness (`roughness.pgm`) with UV seam gutter dilation and measured angular/seam/hit-rate diagnostics.
  - **Scene v1 schema boundary:** `attach_baked_textures_to_scene` binds `base_color_texture` and `normal_texture` (plus mean `roughness`) onto `Scene::materials`, and explicitly reports `roughness_texture` and `displacement_texture` as unsupported in Meshyni Scene JSON v1 (no render-time displacement tessellation or per-texel roughness map slot in v1).

## 3. Data Ownership & C / D / E Interface Handoff

| Owner | Consumed From 3.8C | Data Ownership & Guarantees |
|---|---|---|
| **3.8D (Skin / Eye / Hair / Garment Materials)** | `CharacterTopologyAsset::character` (`skin`, `eyes[0/1]`), `skin_uv_report.per_chart`, `CharacterBakeResult`, `BakeExportReport`, `SceneAttachmentReport` | **3.8C owns** UV parameterization, split-vertex seam provenance (`split_to_canonical`), seam gutter dilation, and high-to-low baked map synthesis (`normal.ppm`, `albedo.ppm`, `roughness.pgm`, `displacement_m.json`, `displacement.pfm`, `mask.pgm`). **3.8D owns** optical/layered skin/eye/cloth shading, procedural micro-detail/pore shaders, groom placement, and deciding how to consume standalone `roughness.pgm`/`displacement_m.json` (or extended v2 shader params) without re-cutting 3.8C UV islands. Baked `albedo` respects 3.8B `has_baked_scene_lighting` / `treat_color_as_geometry` guards. |
| **3.8E (Rigging / Weights / Expressions / Cloth)** | `CharacterLodSet` (`Medium` / `Low` / `Preview`), `CharacterTopologyAsset::{character, split_to_canonical, canonical_to_primary_split, deformation_report}`, `transfer_skin_weights`, `transfer_morph_targets`, `transfer_animated_asset`, `SurfaceCorrespondence` | **3.8C owns** canonical-to-split UV vertex mappings, decimated LOD survival mappings (`lod_to_source_canonical`), preserved semantic `loops`/`landmarks`/`protected_margin_vertices`, and BVH correspondence/weight/morph transfer (<=4 joints/vertex, sum=1 within `1e-5`, explicit truncation loss bounds). **3.8E owns** joint generation from `landmarks`, automatic weight synthesis, corrective shapes, facial animations via `extract_head_view`, cloth coupling, and GLB export. **Important:** When `CharacterMesh` is UV-split by 3.8C, vertices on posterior/limb seams have >1 split vertex sharing one `canonical` ID; 3.8E should either compute weights/correctives on canonical vertices and propagate via `split_to_canonical`, or call `transfer_animated_asset` directly. Facial `eye.*` and `mouth.*` margins have **zero** UV splits (`protected_margin_splits == 0`). |
| **3.8A / 3.8F (Workflow Registration)** | `retopologize_character_document` (`meshyni.character_topology.v1`), `bake_character_document` (`meshyni.character_bake.v1`) | At serial integration time, register `character.retopologize` and `character.surface_bake` in `meshyni::workflow::CapabilityRegistry` (`docs/WORKFLOW_SCHEMA.md` §4) only after `character_topology_contract` and `character_bake_contract` pass. |

## 4. Workflow Hook Snippet (for Serial Integration Owner)
```cpp
// During serial integration (3.8A + 3.8C), transition slots from Unsupported -> Supported:
// - "character.retopologize" -> calls character_topology::retopologize_character_document(...)
// - "character.surface_bake" -> calls character_bake::bake_character_document(...) / export_bake_bundle(...)
```

## 5. Reported Observations on Upstream 3.8B API (Read-Only, Unmodified)
1. The B revision records fit_offsets_resolution and owns cross-resolution transfer. The C LOD builder delegates fit evaluation to B when the authored grid is known (1 or 2). Ambiguous offsets are rejected rather than blindly reinterpreted.
2. `character_anatomy::CharacterMesh` produces triangle meshes with `uv = {0, 0}` on skin and eyes; `resolution=2` (186,360 tris) exceeds P3.5 `surface::inspect_uv`'s 100k-triangle cap and `surface::bake_detail`'s 40M brute-force pair budget. 3.8C uses a bounded two-dimensional sweep for UV validation and a 3D BVH for surface projection. The 500k triangle bound is an input ceiling, not a guarantee that a particular topology or overlap-heavy atlas will pass.


## Reading the checks
- Spatial validity and image quality are different gates. The native regression validates closed topology, 19 deformation rings on Medium/Low, full protected facial expressions on Medium, bounded projection, and zero flipped, overlapping or split-protected atlas faces. Resolution-dependent sampling can still change reflected highlights or leave some seam corners without a measured pair.
- The bake reports the post-quantization angle between pairs of nearest covered incident texels, the underlying source-normal angle evaluated at the same two projected points, the worst per-pair difference between those angles, and unmeasured pairs. These are not samples at the identical surface point. They do **not** certify correct projection, filtering, or seamless final shots. The flat inclined control checks the actual native packed normal-map shader with tangent axes rotated 90°. The positive-winding exporter rejects genuinely mirrored charts.
- Native tangent-space convention is tested; cross-DCC MikkTSpace interchange and arbitrary organic retopology are not certified. Use a delivery-sized texture and a rendered close-up before approving a production asset.
