# Meshyni

**Agent-first native C++ 3D modeling, animation, simulation and rendering engine.**

Meshyni is an experimental standalone engine that gives programmatic tools and AI agents a direct way to build, edit, animate, render and validate reproducible 3D scenes. Its native core does not depend on Blender, Unreal or a hosted video generator.

## Features

- C++20 scene graph, JSON scene persistence, OBJ and glTF/GLB import.
- CPU reference rendering and optional native CUDA path tracing and raster rendering, BVH acceleration, physically based materials, shadows, texture sampling, and PNG/PPM/PFM output.
- Skeletal animation, keyframes, morph targets, skinning, FK and constrained positional IK.
- Procedural geometry, bounded box CSG, sculpting, subdivision, UV diagnostics, surface detail, reference fitting and strand grooming.
- Experimental facial anatomy, layered materials, progressive rendering, and expression diagnostics.
- Rigid-body, cloth, particle and soft-body simulation with bounded CPU/GPU operations.
- Resumable image sequences, structured CLI, local Python SDK and permission-scoped MCP interface.

The engine is under active development (v0.7.0). The native reference scenes and tests establish a working baseline, not full parity with a mature DCC or production renderer. General-purpose retopology, advanced character realism, comprehensive physics and production workflows remain areas for development.

## Build (Linux)

Requirements: CMake 3.22+, C++20 compiler, nlohmann/json headers; Python 3 for SDK/integration tests, optional libpng for PNG output. For GPU rendering use a supported NVIDIA driver and a Clang build with NVPTX support, or the optional CUDA toolkit. No external DCC is required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
./build/meshyni doctor
./build/meshyni gpu-doctor
```

For CPU-only use, configure with `-DMESHYNI_ENABLE_CUDA=OFF -DMESHYNI_ENABLE_DRIVER_PTX=OFF`. For native driver PTX choose an architecture appropriate for the device (default `MESHYNI_PTX_ARCH=sm_75`). GPU-dependent tests may skip when unavailable. GPU requests never silently fall back to CPU.

## Quick start

```sh
mkdir -p out
./build/meshyni inspect examples/p1_demo/beacon.obj
./build/meshyni convert examples/p1_demo/beacon.obj out/beacon.scene.json
./build/meshyni render out/beacon.scene.json out/beacon.ppm 640 480
./build/meshyni trace examples/p2_demo/materials.scene.json out/materials.ppm 640 480 16 4 cpu
./build/meshyni rig-inspect examples/p3_demo/beacon_bot.glb
./build/meshyni pose examples/p3_demo/beacon_bot.glb Walk 0.4 out/walk.scene.json
./build/meshyni --help
```

Use new output filenames for repeated commands. The bundled synthetic fixtures exercise the import, rendering and animation paths.

## Agent integration

See the [Python SDK quickstart](python/README.md), [SDK reference](python/meshyni/SDK.md) and [local MCP configuration](plugins/README.md). Choose a dedicated workspace containing only authorized assets and explicitly configure the trusted engine executable. MCP is read-only by default; writes and rendering require operator permission.

### Native character and shot workflows

The Phase 3.8A–F engine baseline adds a capability catalog, permission-scoped typed workflows with resumable hashed checkpoints, editable anatomical character recipes, landmark-driven fitting, LOD/UV/baking, rooted groom and semantic facial/body rigs, native declarative shot timelines, and checkpointed sequences via CLI, SDK and MCP. The integrated CUDA-enabled build passed all 79 regression tests on the tested Linux configuration. The included [synthetic character-to-shot example](examples/p38f_workflow/README.md) exercises these paths without external assets. See [workflow schema](docs/WORKFLOW_SCHEMA.md) for the operation contracts.

```sh
./build/meshyni capabilities
./build/meshyni workflow plan . examples/p38f_character/author.workflow.json @stdout --allow-write
./build/meshyni --help
```

These are verified engineering capabilities, not photorealistic human reconstruction or Blender parity. Real-reference likeness, advanced expression shapes, full native materials across exchange formats, and end-to-end production acceptance remain open.

## Source layout

- `src/` and `include/meshyni/`: native engine and public headers.
- `cmake/`: native build and optional PTX support.
- `python/` and `plugins/`: SDK and local agent integration.
- `tests/`: native contracts and CLI/SDK integration tests.
- `examples/`: small synthetic fixtures needed by the examples and tests.

## Status

This repository contains the verified engine baseline. Experimental local builds, private assets, internal work logs and render outputs are excluded. A fresh build and the test suite are the recommended starting point for evaluation.
