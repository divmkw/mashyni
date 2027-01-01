# Native timeline-driven chunked shots (Phase 3.8F5)

The standalone command takes a project-relative manifest and a managed output directory. It evaluates real timeline frames and renders the selected native profile. It does not read or generate a list of pre-rendered images.

```sh
# Produce the original 121-frame moving-box fixture in a NEW project directory:
build-f-cpu/meshyni_shot_sequence_tests --fixture /tmp/meshyni-shot-proof
# Each invocation handles at most the declared chunk size (48 here), the
# command cap (96), and the invocation sample-work budget.
build-f-cpu/meshyni shot-sequence /tmp/meshyni-shot-proof images shot.json
build-f-cpu/meshyni shot-sequence /tmp/meshyni-shot-proof images shot.json
build-f-cpu/meshyni shot-sequence /tmp/meshyni-shot-proof images shot.json
```
Results contain `rendered`, `reused`, `total_frames`, `next_frame`, `complete`. Resume only with the identical manifest and exact source/timeline/image dependency bytes. The scheduler verifies ALL existing frame receipts before generating any next frame. A successful repeat returns rendered=0 and complete=true. Do not reuse output directories with another scene or profile.

## Shot manifest
```json
{
  "schema":"meshyni.shot.v1",
  "source":"assets/source.json",
  "timeline":"timeline.json",
  "profile":"cpu-draft",
  "width":256,
  "height":128,
  "start_frame":0,
  "end_frame":121,
  "chunk_size":48,
  "vram_budget_mib":1536,
  "seed":42
}
```
The native scene JSON or supported animated GLB is separate from the typed timeline JSON (see F4). A timeline has 1–3600 frames and defines fps; ranges use inclusive start and exclusive end, both absolute indices. Missing start/end means complete timeline. Every PPM and receipt uses the absolute frame number and time base 1/fps (not a per-chunk counter). Static holds are legal but a new frame is always evaluated; no reused still masquerades as newly rendered animation.

| Profile | Actual backend | Samples/coverage | Scope |
|---|---|---|---|
| cpu-draft | Native CPU reference raster | 1 | Simple geometry/light preview; no texture or layered optics fidelity claim |
| cpu-quality | Native CPU path tracing | 16 spp, 4 bounces | Supported PBR/textures |
| cuda-draft | Native CUDA raster | 1 | Native textured preview with retained pinned texture atlas within invocation |
| cuda-quality | Native CUDA path tracer | 16 spp, 4 bounces | Supported PBR, retained CUDA scene buffers within invocation |

No silent fallback. Per-frame cap 2 Mi pixels and 128M pixel-sample-bounces; each invocation additionally capped at 256M pixel-sample-bounces, max 96 new frames, and the chosen chunk size. Explicit native device-buffer cap ≤512 MiB through existing CUDA backends (requires declared VRAM budget ≥512 MiB; total CUDA context memory not represented). No denoising or AI enhancement; native RGB8 P6 output. No encoder/audio mux.

## Files, checkpoints and cancellation
- Root-relative source and timeline; all source-relative texture dependencies are validated, copied into a private per-invocation snapshot, SHA256-hashed, and bounded. Driver-side caches exist only for the active native invocation, not persisted across process exit.
- The output must be a real new or already-managed directory under asset root (no symlink input), using the immutable `shot.json` schedule and `f000000.ppm`, `f000000.json`, etc. Every receipt includes native frame index, PTS/timebase, actual selected backend, SHA256/image byte count, device-buffer diagnostics where relevant, and SHA256 over canonical receipt contents.
- File publication uses atomic no-replace hard links, file and directory fsync. SIGINT pauses at a completed-frame boundary with a nonzero CLI exit 130. On next invocation resume verifies data, then continues. If a crash happened between image and receipt commits, a fresh deterministic render must match the orphan image byte-for-byte before publishing its receipt. Missing/corrupt committed bytes, unknown output paths or prefix gaps cause hard failure, never replacement. A hard kill may leave private .meshyni-shot-* scratch directories; later runs ignore those abandoned scratch bytes and never delete them automatically.
- SHA256 detects accidental corruption and changes; this is not a signature against an adversary able to rewrite both data and receipts.

## Workflow integration
Native `shot.render_sequence` accepts source/timeline as explicit input roles, exact optional texture dependency array (full logical root-relative or @run paths), output directory role, profile and dimensions, explicit half-open start/end, chunk_size, seed and vram budget. It completes a bounded 1–96-frame range in private transactional staging, internally using bounded chunks, and only publishes completed stages. Larger shots use the standalone native command (or the SDK bounded resume wrapper). Workflow file receipts validate all declared inputs and flat output bundle (≤1GiB); undeclared, duplicate or unused texture input roles rejected. Render and GPU grants enforced by workflow planning and execution. Authoring/animation comes from F4; independent production render/quality gates still separate.

## Verification
`meshyni_shot_sequence_tests` tests the native API, actual unique-frame output, deterministic resumption/rerender, source/dependency snapshot hashes, metadata/data corruption rejection, orphan recovery, bounds, cancellation, explicit GPU permission guard, and workflow operation hook. Root additionally invokes standalone CLI and CUDA smoke on actual device. Source fixtures are synthetic; no user assets.
