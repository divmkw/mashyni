# Phase 3.8B — Full Character Anatomy & Calibrated Multiview Fitting

Original synthetic fixture and native API reference for Phase **3.8B** (`character_anatomy` and `character_fit`).

## Native Modules & Integration Notes

### 1. CMake Registration (for Serial Integration Owner)
Add the new sources to `meshyni_core` in `CMakeLists.txt`:
- `src/character_anatomy.cpp`
- `src/character_fit.cpp`

Add the new test executables/CTests in `CMakeLists.txt` (linking `meshyni_core` + `${MESHYNI_JSON_INCLUDE_DIR}`):
- `character_anatomy` -> `tests/character_anatomy_tests.cpp`
- `character_fit` -> `tests/character_fit_tests.cpp`

### 2. Downstream Contracts (3.8C / 3.8D / 3.8E / 3.8A)
- **3.8C (Retopology / UV / LOD / Detail Transfer):**
  - `character_anatomy::CharacterMesh` exposes stable `SemanticRegion` enums (`vertex_regions`, `triangle_regions`), named closed loops (`loops["shoulder.left"]`, `loops["elbow.left"]`, `loops["wrist.left"]`, `loops["hand.left.knuckles"]`, `loops["finger.left.<digit>.{base,mid,tip}"]`, `loops["hip.left"]`, `loops["knee.left"]`, `loops["ankle.left"]`, `loops["foot.left.arch"]`, `loops["neck.bridge.*"]`, and all P3.6 facial/eye/ear/mouth loops), plus resolution `1` and `2` parameter-invariant topology.
- **3.8D (Skin / Eye / Hair / Garment Materials):**
  - `eyes[0]`, `eyes[1]`, `eye_centers`, and `eye_radius` keep eyeballs strictly separate from closed skin (`skin`).
  - `character_fit::ReferenceAppearanceMeta` keeps reference-derived colors strictly separated from geometry and flags un-delighted / baked-lighting sheets.
- **3.8E (Auto-Rig / Weights / Expressions / Cloth):**
  - `extract_head_view(const CharacterMesh&)` produces a `face_anatomy::Head` directly consumable by `facial::make_template_rig` and `facial::evaluate` for eyelids, jaw, smile, and gaze.
  - `landmarks` provides bilateral joint anchors (`shoulder.*.acromion`, `elbow.*.olecranon`, `wrist.*.center`, `hip.*.greater_trochanter`, `knee.*.patella`, `ankle.*.malleolus_lat`, `foot.*.heel`, `head.crown`, `neck.c7`, `torso.pelvis_pubic`, etc.) for humanoid skeleton generation and skin-weight binding.
- **3.8A / 3.8F (Workflow Registration):**
  - `CharacterDocument` provides immutable append-only revisions (`to_json` / `from_json`, schema `meshyni.character_document.v1`) and non-destructive `SculptLayer` / `fit_offsets` separation.
  - `character_fit::fit_character_document` provides the pure data-only JSON schema (`meshyni.character_fit.v1` -> `meshyni.character_fit.report.v1`) with explicit per-region `ConfidenceLevel` (`high`, `medium`, `low`, `unobserved`) and guarded calibration/hygiene diagnostics.

## Synthetic Fixture (`calibrated_synthetic_spec.json`)
- Wholly synthetic original 2-parameter fixture (`stature_m = 1.80`, `shoulder_width = 1.12`) observed from calibrated front/left orthographic cameras plus a held-out three-quarter perspective camera (`held_out = true`).
- No private images or external assets are referenced.

### Geometry/edit guarantees and limits
- At a fixed resolution, proportions and supported asymmetric edits preserve the index buffer, semantic labels, attachment loops, and named landmark vertex identities. Ring 0 of each seam has an authored reference direction; current arclength does not decide tessellation.
- Region-locked sculpt strokes treat strength as a maximum. A stroke is shortened if it would invert a triangle or violate the requested eye clearance; an unsatisfiable stroke is rejected without creating a revision. This guards local orientation, not arbitrary self-collision from multiple combined layers.
- Fit offsets include their authored grid resolution. Changing resolution transfers offsets only within the matching semantic region, protecting eye and lip margins. This is an approximate transfer, not the same vertex being present at both resolutions.
- Automatic silhouette support uses the current projected mesh's foreground boundary (not the target or a held-out image) to avoid internal grazing surfaces contaminating the contour loss. It is a pixel-resolution approximation, not a visibility certificate for arbitrary occluded structures.
- The numeric acceptance fixture uses known cameras, manual synthetic semantic correspondence and one body template. These results cannot establish photoreal likeness or reconstruct arbitrary unobserved human anatomy.
