# Meshyni Python SDK

The SDK wraps **native Meshyni**, not Blender. It runs fixed CLI operations through
a project-scoped API, with bounded timeouts and structured results. The runtime uses the built native executable.

## Quick start

Build the native executable first. An existing workspace directory should contain only assets the agent is authorized to read/edit.

```bash
 # Run from the repository root.
PYTHONPATH="$PWD/python" python3 -B - <<'PY'
from meshyni import Meshyni
from pathlib import Path
root = Path.cwd() / "examples" / "p5_qa"
# Choose an authorized isolated asset workspace and trusted executable.
sdk = Meshyni(root, Path.cwd() / "build" / "meshyni")
print(sdk.operations)
PY
```

Use the Python API's typed methods or its closed `call(operation, **arguments)`
dispatcher: inspect/validate, rig inspection and poses, native scene editing,
GLB/glTF preparation, conversion, raster or path-trace previews, rigid drop
simulation, and bounded scene sequence. All data paths are relative to the
configured workspace. Supply already-existing parent directories and new
output names. No automatic rewriting of original assets.

Structured success: `{"ok":true,"operation":"...","data":{...},"outputs":[...]}`.
`MeshyniError.to_dict()` returns a machine-readable error; do not report
success from a failed or incomplete native call. Return paths are local,
not external links. The glTF adapter reports approximated material channels
and unsupported features; it does not silently claim optical fidelity.

## MCP agent access (stdio, local only)

Set the trusted host paths and explicit permissions in the example
`../plugins/meshyni_mcp.example.json` or launch:

```bash
PYTHONPATH="$PWD/python" python3 -B -P -m meshyni.mcp_server \
  --root /absolute/path/to/isolated-asset-workspace \
  --executable "$PWD/build/meshyni"
```

Read-only is the default. Add `--allow-write` only when the operator authorizes
new artifacts; also add `--allow-render` for small bounded previews. Do not
point MCP at the home directory or a workspace containing unrelated private
files; choose a dedicated asset directory. The server does not register
itself in global agent configuration, expose a network port, obtain secrets,
or expose arbitrary executable/shell operations. Local filesystem sandboxing
and host permissions remain independently required; a hostile concurrent local
filesystem writer is outside the trust model.

The `scene_edit_inline` tool accepts typed scene operations and returns
native edit results; preview tools can supply bounded output. Use the
server's actual tools/list schema and the SDK's explicit error messages.
Production render settings still require a separate deliberate native job
rather than a background MCP action.

Tests: tests/p5_sdk_tests.py, tests/p5_gltf_prepare_tests.py,
tests/p5_mcp_stdio.py, tests/p5_integration_check.py.
