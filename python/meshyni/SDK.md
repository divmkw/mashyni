# Meshyni SDK (Linux, local native engine)

Start with an explicit data workspace: the caller's files stay here. No pip
install, shell command, browser, hosted model, credentials, listener, downloads
or automatic rendering. Build Meshyni normally first. From the source checkout:

```sh
PYTHONPATH="$PWD/python" python3
```

```python
from meshyni import Meshyni, MeshyniError
api = Meshyni("/path/to/my/project", executable="/path/to/build/meshyni")
known = api.inspect("models/character.glb")              # geometry summary
rig = api.rig_inspect("models/character.glb")            # joints and available clips
pose = api.pose("models/character.glb", "@rest", 0, "models/rest.json")
preview = api.render("models/rest.json", "preview.ppm", width=320, height=240)
print(preview["outputs"])                                 # ["preview.ppm"]
```

The engine path is trusted **host configuration**, never a tool argument. Without
an explicit path the SDK checks this installation's own `build-p5/meshyni`, then
`build-p37/meshyni`. An older binary must be explicitly rebuilt to expose new
native operations (`agent-scene` requires Phase 5). With an installed package,
supply an explicit absolute executable path. `timeout_s` defaults to 60 s;
maximum 300 s. Each native launch uses fixed positional arguments, no shell,
a minimal environment and bounded stdout/stderr. Linux and a local filesystem
supporting hard links are required for file publication.

Methods below are also available through the closed dispatcher
`api.call("inspect", asset="models/character.glb")`. Success returns
`{"ok":true,"operation":"…","data":{…},"outputs":[…]}`. Errors raise
`MeshyniError` with `.code`, `.message`, `.to_dict()`. Output paths are
project-relative. Parent directories must already exist. Inputs reject absolute
paths, traversal, control characters, symlink request components and files above
256 MiB. Native loaders apply independent bounds to geometry and texture files.
Keep the workspace under its owner's control; this is an authoring SDK,
not an OS sandbox for mutually hostile processes changing directories concurrently.

| Operation | Parameters | Intended result |
|---|---|---|
| inspect / validate | asset | Native scene geometry summary, or successful load validation; not a visual-quality certificate. |
| rig_inspect | asset | Native rig, joint, morph and clip report. |
| prepare_gltf | asset, output | New destination directory with compatible glTF and approximation report; uses local Pillow for images when available. Not a universal glTF importer. |
| convert | asset, output | Editable JSON; save beside the input if it references textures. Source is unchanged. |
| scene_edit | asset, batch, output | New scene or edited copy. Use `@new` for a blank scene; batch is a version-1 JSON file of native edits (≤64 KiB). |
| scene_inspect | asset | Materials, nodes, camera, world bounds and a static diagnostic report. |
| render | asset, output, width=320, height=240 | CPU preview PPM. |
| raster | asset, output, width=320, height=240, samples=1, shadows=True | Explicit CUDA raster request; no silent CPU fallback. Samples 1 or 4. |
| trace_quality | asset, output, width=160, height=120, spp=2, bounces=2, backend="cpu", denoise="off" | CPU or CUDA trace; PNG, PPM or PFM, optional CPU/CUDA denoiser and timings. |
| pose | asset, clip, seconds, output | Bake clip name/index string or `@rest` to editable static JSON. No edits to the source rig. |
| sim_drop | output, y0=2, steps=30, dt=1/60, substeps=2, restitution=.3 | Native bounded rigid-body drop report and new sample scene; not a general physics editor. |
| sequence | frames, output, width=160, height=120, fps=12, backend="cpu", spp=1, denoise="off" | Fresh directory of lossless images and native checkpoints; **not an encoded video**. Max 96 frames and 16M total pixel-samples. New names only; no implicit resume. |

For `sequence`, `cpu` means `cpu-raster` (no denoiser, 1 sample). Specify
`cpu-path`, `cuda-path` or `cuda-raster` explicitly for another renderer.
Native sequence texture names resolve relative to the declared workspace root.
To sequence scenes with scene-relative textures, make their asset directory the
workspace and pass filenames relative to it. A cancelled/failed sequence or
timed-out import may leave a partial **new** directory; inspect it before
retrying with a fresh name. Single-file outputs are published only after success.
Trace and raster calls are explicit; inspection never initiates them. Rendering
is capped at 2048 per edge and 2,097,152 pixels; traces additionally cap total
pixel-samples × bounces at 32M. Set smaller application-specific limits if needed.

Example `edits.json` for `api.scene_edit("@new","edits.json","crate.json")`:

```json
{"version":1,"ops":[
  {"op":"material","name":"blue","base_color":[0.1,0.3,0.8]},
  {"op":"box","name":"crate","size":[1,1,1],"material":"blue"},
  {"op":"transform","node":"crate","translation":[0,0.5,0]}
]}
```

Typical workflow: inspect → prepare only if unsupported → inspect the prepared
asset and read any reported approximations → convert/pose or edit to a fresh
scene → preview cheaply → explicitly request traced output if worthwhile.


### Opt-in optimized tracing
`trace_opt(asset, output, width=160, height=120, spp=2, bounces=2, backend="cpu", bvh="median", batch="interactive", traversal="cached", sampling="random")` accepts the explicit validated modes. CUDA offline and cached traversal passed raw bit parity with fixed median tree. `bvh="sah12"` is experimental (strict moving-camera raw parity not yet met); `sampling="stratified"` changes sample positions intentionally. `sequence(..., backend="cuda-path-opt")` chooses median + cached + offline on CUDA. Existing methods retain original behavior. MCP only exposes these as bounded render tools when render permission is enabled.
