# Original "Moss" character surface and bound grooming study — Phase 3.8D

This fixture uses **only the synthetic native character** from `character_anatomy::build_character()`, never a photographed person or an imported model. `character_material::surface_scene` constructs the surfaces. `character_groom::bind` authors the groom, hollow vest, and spectacles once from the canonical skin; `evaluate` repositions every fiber control and accessory vertex against the posed skin. `append_scene` combines them. Body/garment geometry, eye shells, scalp fibers, eyebrows, eyelashes, and eyewear remain separate mesh objects. Nothing is pasted from a photograph.

## Native diagnostic rendering

Supervisor builds `meshyni_character_material_tests`. No fixture is rendered by default during CTest. To explicitly render a new file:

```sh
./build-p38ab/meshyni_character_material_tests --render front-neutral.png cpu 0 neutral 512 base
./build-p38ab/meshyni_character_material_tests --render side-studio.png cuda 1 studio 512 base
./build-p38ab/meshyni_character_material_tests --render back-neutral.png cuda 2 neutral 512 base
./build-p38ab/meshyni_character_material_tests --render threeq-neutral-atlas.png cuda 3 neutral 512 uv
```

Each native single frame is square at the requested **true** resolution (64–1080), fixed seed, 8 samples, 5 bounces, one thread in CPU mode, no upscaling/denoising. No 8-spp image is a final production quality claim. Views: 0 front, 1 profile, 2 rear, 3 three-quarter. `neutral` and `studio` use distinct key directions, angular sizes, intensity and color. The optional `uv` path invokes C’s actual unwrapper, writes a new, linear RGB P6 tangent-space normal atlas next to the output, then renders. It rejects overlapping/degenerate UVs rather than guessing an unwrap. `base` does not bind a normal texture. Preview rows are **not** photographs, independent likeness grading or animation QA. Capture facial/groom/temple/neck intersections from the profile and back, not just the front.

## Inputs and honest optical boundaries

- Skin tone and pigment appearance inputs never move vertices. Semantic triangles share exact input position, UV, smooth normal and tangent data; each material uses a compact local re-index only. Nose/forehead, lips, eyelids, ears and mouth receive distinct bounded native optical parameters. Sclera is the supplied independent globe, iris an explicit radial surface with pupil, pigmented fiber sectors, collarette and dark limbus. A positive-volume clear corneal lens uses the existing smooth dielectric; sclera/iris intentionally sit under rather than on top of the lens.
- `bake_skin_microdetails` evaluates a deterministic, seedable, scale-calibrated procedural height field at points on the actual surface and stores **only tangent normals** in the atlas, independent of skin albedo. Pore frequency is attenuated if a texel cannot sample it. Subpixel pores therefore cannot be promised visible in an ordinary full-body 1k atlas. This is not high-frequency silhouette displacement.
- The native tissue mode models a coated thin sheet with bounded absorption, not volumetric/multilayer random-walk SSS. Its roughness changes specular-film coverage; no unsupported per-texel roughness/displacement maps are implicitly activated. Face hairs are actual tapering tessellated curves with anisotropic GGX shading, not a measured fiber BSDF. Eye materials are not a medical optics model; no volumetric iris scatter, true pupil hole, tearduct wet film, caustic promise or inclusion of eyeball gaze rig is claimed here. Both backends use existing native material channels; direct CPU/GPU parity needs a measured matched render. No changes to the renderer.
- Eyewear is an open metal frame, not tinted glass lenses. Temples are straight over the long side span, terminate in a small hook fitted to each actual left/right ear-helix landmark. All frame vertices share one posterior skull binding, so blinking cannot warp the rims. The two physical surfaces of the fitted procedural vest are joined at the neck, sleeve and lower edges. This is an offset mesh, not a cloth drape or collision solver. Hair is a finite synthetic comb design, not a reference fit or a dynamics simulation.

## Deformation / QC handoff to E
`character_groom::CharacterSurfaceAnchor{triangle, barycentric[3]}` uses an immutable canonical B skin triangle, in indexed corner order. X is the first edge, Z the unit geometric normal, Y = Z cross X. Positions and control offsets are in metres; normals/frames are reevaluated on the posed mesh (do **not** normalize or reinterpret coordinates as UV). Garment/spectacle mesh holds one anchor and local offset for every render vertex. Topology/ordering mismatch is rejected. Pose in canonical B topology, **not** a C decimated or reindexed skin; use C for render UV and a matching canonical E mesh for attachments. Rebind when topology changes. Controls follow the root frame; long strand physics and multi-bone propagation along strands are not provided.

`evaluate` measures root distance, ear-seat distance, signed clearance to each bound garment triangle plane, and negative distances. Root attachment alone does **not** guarantee a collision-free strand, garment, or pair of glasses. `inspect_crossings(body, accessory)` separately builds a bounded BVH and applies full triangle separation tests including coplanar pairs, counts intersecting/touching pairs only across meshes, and throws on exhausted budgets. These are surface intersection tests, not a solid-inside detector; pair counts are not physical penetration depths. Rerun these checks for each exported pose. Reject untested poses for promotional claims.

## Verification
The two test entry points independently exercise positive and negative examples (material channels, bounded optics, atlas generation, anatomical pose attachment, pairwise crossings and surface-failure injection). Measured current evidence and limitations belong in the local agent audit and integration report. No F/G production acceptance or source assets are implied.


### Measured candidate fixture (2027-01-01, CPU)

The first low-density version read nearly bald from the front. The revised synthetic style uses a curved hairline over the actual cranium, temples and forehead, 4,200 barycentric roots and paths that cross indexed scalp triangles instead of pointing backward through the head. The neutral front, profile and rear at 192 px showed an identifiable parted crop and tapering nape; individual fibers are intentionally thickened at diagnostic resolution. This is a stylized fixture, not a measured natural-hair diameter model, volume hair simulation, or photographic likeness.

The 1,024², full-body C UV → D material case completed on the repaired head/neck atlas: 523,910 texels covered, zero overlapping filled interiors; all 523,910 suppressed the pore band at that footprint. This is *correct filtering*, not evidence of visible pores in the full-body shot. A dedicated 3 mm fine-feature patch was checked separately. A genuinely close facial render at pore scale should first allocate higher facial texel density or a dedicated head atlas. Do not enlarge the 128px smoke image to pretend it proves facial microdetail.

The synthetic bridge pads are separate geometric seats derived from surface intersections at the sides of the nasal bridge. Nasal gap and ear gap are independent from full body/accessory triangle intersection counts. Visible skin intersections reject the fixture even if the anchor gap alone passes. The solid frame has no lenses. The diagnostic renderer prints a conservative maximum for explicit CUDA buffers from the scene counts and framebuffer size; a real CUDA run also reports resident explicit buffers. Neither number includes CUDA driver/context overhead.
