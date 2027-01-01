"""Meshyni Phase 5 MCP stdio transport. No shell, network or global config."""
from __future__ import annotations

import argparse
import base64
from collections import deque
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import time
import zlib

PROTOCOL = "2025-06-18"
VERSION = "1.0.0"
LINE_LIMIT = 65536
REPLY_LIMIT = 128 * 1024
INPUT_LIMIT = 32 * 1024 * 1024


class RPCError(Exception):
    def __init__(self, code, message):
        self.code, self.message = code, message


def invalid(message):
    raise RPCError(-32602, message)


def integer(lo, hi):
    return {"type": "integer", "minimum": lo, "maximum": hi}


def number(lo, hi):
    return {"type": "number", "minimum": lo, "maximum": hi}


def string(limit):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def choices(*values):
    return {"type": "string", "enum": list(values)}


PATH = string(512)
SIZE = integer(16, 512)
RENDER_SIZE = integer(16, 256)
FILENAME = {"description": "Project-relative, non-symlink path.", **PATH}
OUTPUT = {"description": "New path below project root. Must not already exist.", **PATH}

# The tool name maps only to a fixed SDK method name, never to user-supplied argv.
def tool(description, mode, fields, required, input_names=(), output_names=()):
    return {"description": description, "mode": mode, "inputSchema": {
        "type": "object", "properties": fields, "required": required.split(),
        "additionalProperties": False}, "inputs": input_names, "outputs": output_names}


TOOLS = {
    "inspect": tool("Inspect an existing supported asset with Meshyni's native validator.", "read",
                    {"asset": FILENAME}, "asset", ("asset",)),
    "rig_inspect": tool("Inspect a rigged asset's joints and animations.", "read",
                        {"asset": FILENAME}, "asset", ("asset",)),
    "convert": tool("Convert a supported project asset to a fresh native scene file.", "write",
                    {"asset": FILENAME, "output": OUTPUT}, "asset output", ("asset",), ("output",)),
    "render": tool("Render a small CPU preview, at most 512 pixels per side.", "render",
                   {"asset": FILENAME, "output": OUTPUT, "width": SIZE, "height": SIZE},
                   "asset output", ("asset",), ("output",)),
    "raster": tool("Render a bounded native raster preview.", "render",
                   {"asset": FILENAME, "output": OUTPUT, "width": SIZE, "height": SIZE,
                    "samples": {"type": "integer", "enum": [1, 4]}, "shadows": {"type": "boolean"}},
                   "asset output", ("asset",), ("output",)),
    "trace_quality": tool("Trace a small preview; no production-sized renders.", "render",
                          {"asset": FILENAME, "output": OUTPUT, "width": RENDER_SIZE,
                           "height": RENDER_SIZE, "spp": integer(1, 4), "bounces": integer(1, 4),
                           "backend": choices("cpu", "cuda"), "denoise": choices("off")},
                          "asset output", ("asset",), ("output",)),
    "trace_opt": tool("Trace a bounded preview with explicitly selected rendering optimizations.", "render",
                      {"asset": FILENAME, "output": OUTPUT, "width": RENDER_SIZE, "height": RENDER_SIZE,
                       "spp": integer(1, 4), "bounces": integer(1, 4), "backend": choices("cpu", "cuda"),
                       "bvh": choices("median", "sah12", "canonical-median", "canonical-sah12"), "batch": choices("interactive", "offline"),
                       "traversal": choices("legacy", "cached"), "sampling": choices("random", "stratified"),
                       "kernel": choices("general", "opaque-auto")},
                      "asset output", ("asset",), ("output",)),
    "pose": tool("Sample an animation clip into a fresh posed scene.", "write",
                 {"asset": FILENAME, "clip": string(128), "seconds": number(0, 3600), "output": OUTPUT},
                 "asset clip seconds output", ("asset",), ("output",)),
    "sim_drop": tool("Run a bounded native drop simulation and write the result to a new path.", "write",
                     {"output": OUTPUT, "y0": number(0.5, 100), "steps": integer(1, 120),
                      "dt": number(0.001, 0.05), "substeps": integer(1, 4), "restitution": number(0, 1)},
                     "output", (), ("output",)),
    "sequence": tool("Render up to four already-posed scene files to a new output directory.", "render",
                     {"frames": {"type": "array", "items": FILENAME, "minItems": 1, "maxItems": 4},
                      "output": OUTPUT, "width": RENDER_SIZE, "height": RENDER_SIZE,
                      "fps": integer(1, 30), "backend": choices("cpu", "cuda", "cuda-path-opt"), "spp": integer(1, 2),
                      "denoise": choices("off")}, "frames output", ("frames",), ("output",)),
}
def vector(size, lo=-10000, hi=10000):
    return {"type": "array", "minItems": size, "maxItems": size, "items": number(lo, hi)}


def edit(op, required, fields):
    return {"type": "object", "required": ["op"] + required.split(),
            "properties": {"op": choices(op), **fields}, "additionalProperties": False}


LABEL = string(96)
VEC3 = vector(3)
RGB = vector(3, 0, 1)
BASE_PRIMITIVE = {"name": LABEL, "material": LABEL, "translation": VEC3}
# A small documented subset of native operations. Discriminator values never overlap.
EDITS = [
    edit("material", "name base_color", {"name": LABEL, "base_color": RGB, "roughness": number(0, 1),
                                         "metallic": number(0, 1)}),
    edit("edit_material", "material", {"material": LABEL, "base_color": RGB, "roughness": number(0, 1),
                                      "metallic": number(0, 1)}),
    edit("box", "name size", {**BASE_PRIMITIVE, "size": vector(3, 0.0001, 1000)}),
    edit("plane", "name size", {**BASE_PRIMITIVE, "size": vector(2, 0.0001, 1000)}),
    edit("transform", "node translation", {"node": LABEL, "translation": VEC3}),
    edit("assign_material", "mesh material", {"mesh": LABEL, "material": LABEL}),
    edit("camera", "position target", {"position": VEC3, "target": VEC3, "up": vector(3, -1, 1),
                                       "fov_y_degrees": number(1, 175)}),
    edit("light", "direction", {"direction": VEC3, "color": RGB, "intensity": number(0, 20),
                                "angular_radius_degrees": number(0, 10)}),
]
SCENE_INPUT = {**FILENAME, "description": "Existing native scene path, or @new for an empty scene."}
TOOLS.update({
    "validate": tool("Validate using project-aware preflight and the native asset inspector.", "read",
                     {"asset": FILENAME}, "asset", ("asset",)),
    "scene_inspect": tool("Inspect native scene structure, materials, bounds, camera and light.", "read",
                          {"asset": FILENAME}, "asset", ("asset",)),
    "scene_edit": tool("Apply an existing project-local version 1 edit batch to @new or an existing native scene.",
                       "write", {"asset": SCENE_INPUT, "batch": FILENAME, "output": OUTPUT}, "asset batch output",
                       ("asset", "batch"), ("output",)),
    "scene_edit_inline": tool("Create or edit a native scene from up to 32 typed operations; no batch file required. "
                              "Use @new for a fresh scene. For the full native edit schema, use scene_edit.", "write",
                              {"asset": SCENE_INPUT, "ops": {"type": "array", "minItems": 1, "maxItems": 32,
                                                             "items": {"oneOf": EDITS}}, "output": OUTPUT},
                              "asset ops output", ("asset",), ("output",)),
    "prepare_gltf": tool("Prepare a project-local glTF/GLB and write a new asset directory with its compatibility report.",
                         "write", {"asset": FILENAME, "output": OUTPUT}, "asset output", ("asset",), ("output",)),
})

WORKFLOW_TOOLS = {
    "capabilities": tool("Query Meshyni's versioned machine-readable capability, schema, limits, and extension audit.",
                         "read", {"operation": string(64)}, ""),
    "workflow_plan": tool("Dry-run validate a workflow spec: dependency DAG, permissions, size/time/VRAM estimates, and unsupported diagnostics.",
                          "read", {"spec": {"type": "object"}, "allow_write": {"type": "boolean"},
                                   "allow_render": {"type": "boolean"}, "allow_cuda": {"type": "boolean"}},
                          "spec"),
    "workflow_inspect": tool("Inspect an existing workflow run directory, verifying checkpoints, lineage, and output SHA-256 integrity.",
                             "read", {"run_dir": FILENAME}, "run_dir"),
    "workflow_execute": tool("Execute or resume a bounded transactional workflow under operator permissions.",
                             "write", {"spec": {"type": "object"}, "run_dir": string(512),
                                       "max_stages": integer(0, 32), "resume": {"type": "boolean"},
                                       "atomic": {"type": "boolean"}},
                             "run_dir"),
    "workflow_operation": tool("Run one registered native capability; discover parameters via capabilities(operation). A verified run receipt is created; no arbitrary code or shell.",
                               "write", {"operation": string(64), "params": {"type":"object"},
                                         "run_dir": OUTPUT, "budgets": {"type":"object"}},
                               "operation params run_dir"),
    "shot_sequence": tool("Render or explicitly resume at most 96 new frames of a bounded native shot manifest. Committed native receipts are verified before reuse.",
                          "render", {"manifest": FILENAME,"output": FILENAME,"max_new":integer(1,96),
                                     "resume":{"type":"boolean"}},
                          "manifest output"),
}

def safe_dir(root, name):
    parts = name.split("/")
    if any(x in ("", ".", "..") for x in parts) or "\\" in name or ":" in name or name.startswith("-"):
        invalid("Expected an unambiguous project-relative directory path")
    current = root
    for part in parts:
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            invalid("Directory does not exist")
        except OSError:
            invalid("Directory is inaccessible")
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            invalid("Target must be an existing non-symlink directory")


def check(value, schema, field="arguments"):
    if "oneOf" in schema:
        if type(value) is not dict or type(value.get("op")) is not str:
            invalid("Each edit must declare an operation")
        selected = next((s for s in schema["oneOf"] if value["op"] in s["properties"]["op"]["enum"]), None)
        if selected is None:
            invalid("Unsupported inline edit operation")
        return check(value, selected, "edit")
    kind = schema["type"]
    if kind == "object":
        if type(value) is not dict:
            invalid(field + " must be an object")
        if "properties" not in schema:
            try:
                encoded = json.dumps(value, allow_nan=False, separators=(",", ":"))
            except (TypeError, ValueError):
                invalid(field + " must be finite JSON")
            if len(encoded) > 65536:
                invalid(field + " exceeds 64 KiB MCP payload limit")
            return
        fields = schema["properties"]
        if set(value) - fields.keys() or set(schema["required"]) - value.keys():
            invalid(field + " contains unknown or missing fields")
        for k, v in value.items():
            check(v, fields[k], k)
    elif kind == "array":
        if type(value) is not list or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            invalid(field + " is not an array of the permitted size")
        for item in value:
            check(item, schema["items"], field)
    elif kind == "string":
        if (type(value) is not str or not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 512)
                or any(ord(c) < 32 or ord(c) == 127 for c in value)):
            invalid(field + " must be a bounded string without control characters")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            invalid(field + " must be valid UTF-8 text")
    elif kind in ("integer", "number"):
        allowed = (int,) if kind == "integer" else (int, float)
        if (type(value) not in allowed or not schema.get("minimum", -1e10) <= value <= schema.get("maximum", 1e10)
                or not math.isfinite(value)):
            invalid(field + " is outside its numerical bounds")
    elif kind == "boolean" and type(value) is not bool:
        invalid(field + " must be a boolean")
    if "enum" in schema and value not in schema["enum"]:
        invalid(field + " is not a supported value")


def safe_path(root, name, output=False, input_limit=INPUT_LIMIT):
    """Preflight; the SDK and native importer handle dependency paths and publication."""
    parts = name.split("/")
    if any(x in ("", ".", "..") for x in parts) or "\\" in name or ":" in name:
        invalid("Expected an unambiguous project-relative path")
    current = root
    for i, part in enumerate(parts):
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            if output:
                break
            invalid("Input does not exist")
        except OSError:
            invalid("Path is inaccessible")
        if stat.S_ISLNK(mode):
            invalid("Symlink paths are not accepted")
        if i < len(parts) - 1 and not stat.S_ISDIR(mode):
            invalid("Path component is not a directory")
        if i == len(parts) - 1:
            if output:
                invalid("Output already exists; choose a new name")
            if not stat.S_ISREG(mode) or current.stat().st_size > input_limit:
                invalid(f"Input must be a regular file within the {input_limit // (1024**2)} MiB MCP limit")


def text_result(payload, error=False):
    message = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    if len(message) > REPLY_LIMIT:
        payload = {"ok": not error, "summaryTruncated": True, "operation": payload.get("operation"),
                   "outputs": list(payload.get("outputs", []))[:10],
                   "note": "The detailed report exceeds the MCP transport limit; inspect it locally via the SDK."}
        message = json.dumps(payload, ensure_ascii=True)
    return {"content": [{"type": "text", "text": message}], "structuredContent": payload, "isError": error}


def preview_png(root, relative, width, height):
    """Encode only the fresh native P6 preview; never serve arbitrary project files."""
    parts = relative.split("/")
    parent = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return None
            header = f"P6\n{width} {height}\n255\n".encode("ascii")
            if stream.read(len(header)) != header:
                return None
            pixels = stream.read(width * height * 3 + 1)
            if len(pixels) != width * height * 3:
                return None
    finally:
        os.close(parent)
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    row = width * 3
    filtered = b"".join(b"\x00" + pixels[i:i + row] for i in range(0, len(pixels), row))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(filtered, 5)) + chunk(b"IEND", b""))
    if len(png) > 512 * 1024:
        return None  # Still retain native file + SDK report; never emit large inline payloads.
    return {"type": "image", "mimeType": "image/png", "data": base64.b64encode(png).decode("ascii")}


class Server:
    def __init__(self, api, root, write=False, render=False, asset_limit_mib=32, *,
                 enable_workflow=False, allow_cuda=False):
        self.api, self.root = api, root
        self.input_limit = asset_limit_mib * 1024**2
        self.allowed = {"read"} | ({"write"} if write else set()) | ({"render"} if write and render else set())
        self.enable_workflow = bool(enable_workflow)
        self.allow_cuda = bool(allow_cuda and write and render)
        self.phase = "new"
        self.calls = deque()

    def _active_tools(self):
        if not self.enable_workflow:
            return TOOLS
        return {**TOOLS, **WORKFLOW_TOOLS}

    def dispatch(self, request):
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            raise RPCError(-32600, "Invalid JSON-RPC 2.0 request")
        method = request.get("method")
        if not isinstance(method, str) or not method or "result" in request or "error" in request:
            raise RPCError(-32600, "Invalid request method")
        params = request.get("params", {})
        if "id" not in request:
            if method == "notifications/initialized" and self.phase == "initializing":
                self.phase = "ready"
            return None
        if type(request["id"]) not in (int, str):
            raise RPCError(-32600, "Expected a string or integer request id")
        if type(params) is not dict:
            invalid("params must be an object")
        if method == "initialize":
            if self.phase != "new":
                raise RPCError(-32600, "Already initialized")
            client = params.get("clientInfo")
            if not (isinstance(params.get("protocolVersion"), str) and isinstance(params.get("capabilities"), dict)
                    and isinstance(client, dict) and isinstance(client.get("name"), str)
                    and isinstance(client.get("version"), str)):
                invalid("Missing initialize client info, capabilities or protocol version")
            self.phase = "initializing"
            return {"protocolVersion": PROTOCOL, "serverInfo": {"name": "meshyni", "version": VERSION},
                    "capabilities": {"tools": {"listChanged": False}},
                    "instructions": "Only project-relative paths are accepted. Write to fresh output names. "
                                    "Tool availability reflects the local operator's launch permissions."}
        if method == "ping":
            return {}
        if self.phase != "ready":
            raise RPCError(-32002, "Initialize this client before calling tools")
        if method == "tools/list":
            if set(params) - {"_meta"}:
                invalid("This server does not offer pagination")
            return {"tools": [{"name": name, "description": spec["description"], "inputSchema": spec["inputSchema"],
                               "annotations": {"readOnlyHint": spec["mode"] == "read", "destructiveHint": False,
                                               "openWorldHint": False}} for name, spec in self._active_tools().items()
                              if spec["mode"] in self.allowed]}
        if method != "tools/call":
            raise RPCError(-32601, "Method not found")
        if set(params) - {"name", "arguments", "_meta"}:
            invalid("Unexpected tools/call fields")
        active_tools = self._active_tools()
        name = params.get("name")
        if type(name) is not str or name not in active_tools:
            invalid("Unknown tool")
        spec = active_tools[name]
        if spec["mode"] not in self.allowed:
            invalid("Tool not enabled by operator")
        args = params.get("arguments", {})
        check(args, spec["inputSchema"])
        if name == "workflow_inspect":
            safe_dir(self.root, args["run_dir"])
        elif name == "shot_sequence":
            safe_path(self.root,args["manifest"],input_limit=65536)
            if args.get("resume",False):
                safe_dir(self.root,args["output"])
            else:
                safe_path(self.root,args["output"],output=True)
        elif name == "workflow_operation":
            safe_path(self.root, args["run_dir"], output=True)
        elif name == "workflow_execute":
            resuming = bool(args.get("resume", False))
            if resuming:
                safe_dir(self.root, args["run_dir"])
            else:
                safe_path(self.root, args["run_dir"], output=True)
                if "spec" not in args:
                    invalid("workflow_execute requires 'spec' when not resuming")
        for key in spec["inputs"]:
            for path in args[key] if type(args[key]) is list else [args[key]]:
                if name in ("scene_edit", "scene_edit_inline") and key == "asset" and path == "@new":
                    continue
                safe_path(self.root, path, input_limit=self.input_limit)
        for key in spec["outputs"]:
            safe_path(self.root, args[key], output=True)
        now = time.monotonic()
        while self.calls and now - self.calls[0] >= 60:
            self.calls.popleft()
        if len(self.calls) >= 60:
            raise RPCError(-32029, "Sixty native calls per minute allowed; retry later")
        self.calls.append(now)
        from .sdk import MeshyniError
        try:
            if name == "scene_edit_inline":
                # Fresh private, exclusive dir under the configured workspace. The caller
                # does not choose its path, and the project-scoped SDK still validates it.
                with tempfile.TemporaryDirectory(prefix="meshyni_mcp_batch_", dir=self.root) as temp:
                    batch = Path(temp) / "edits.json"
                    with batch.open("x", encoding="utf-8") as stream:
                        json.dump({"version": 1, "ops": args["ops"]}, stream, allow_nan=False)
                    result = self.api.call("scene_edit", asset=args["asset"], batch=str(batch.relative_to(self.root)),
                                           output=args["output"])
                return text_result({**result, "operation": name})
            if name == "shot_sequence":
                result=self.api.shot_sequence(args["manifest"],args["output"],max_new=args.get("max_new",96),
                    resume=args.get("resume",False),allow_write=("write" in self.allowed),
                    allow_render=("render" in self.allowed),allow_cuda=self.allow_cuda)
                return text_result(result)
            if name == "workflow_operation":
                result = self.api.workflow_operation(args["operation"],args["params"],args["run_dir"],
                    allow_write=("write" in self.allowed),allow_render=("render" in self.allowed),
                    allow_cuda=self.allow_cuda,budgets=args.get("budgets"))
                return text_result(result)
            if name == "workflow_execute":
                wf_spec = args["spec"] if "spec" in args else "@resume"
                result = self.api.workflow_execute(
                    wf_spec,
                    args["run_dir"],
                    allow_write=("write" in self.allowed),
                    allow_render=("render" in self.allowed),
                    allow_cuda=self.allow_cuda,
                    max_stages=args.get("max_stages"),
                    resume=bool(args.get("resume", False)),
                    atomic=bool(args.get("atomic", False)),
                )
                return text_result(result)
            result = self.api.call(name, **args)
            reply = text_result(result)
            if name == "render" and result["ok"] and result["outputs"] == [args["output"]]:
                try:
                    image = preview_png(self.root, args["output"], result["data"]["width"], result["data"]["height"])
                except OSError:
                    image = None
                if image is not None:
                    reply["content"].append(image)
            return reply
        except MeshyniError as err:
            err_payload = {"code": str(err.code), "message": str(err)[:1024]}
            if getattr(err, "details", None):
                err_payload["details"] = err.details
            return text_result({"ok": False, "operation": name, "error": err_payload}, True)


def decode(raw):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj
    def nonfinite(_):
        raise ValueError("non-finite")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=nonfinite)


def serve(server, input_stream, output_stream):
    def write(result):
        output_stream.write((json.dumps(result, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode())
        output_stream.flush()
    while True:
        line = input_stream.readline(LINE_LIMIT + 1)
        if not line:
            return
        req_id, notice = None, False
        try:
            if len(line) > LINE_LIMIT:
                while line and not line.endswith(b"\n"):
                    line = input_stream.readline(LINE_LIMIT + 1)
                raise RPCError(-32600, "Message exceeds transport limit")
            try:
                req = decode(line)
            except (ValueError, RecursionError):
                raise RPCError(-32700, "Invalid JSON") from None
            if isinstance(req, dict):
                if type(req.get("id")) in (str, int):
                    req_id = req["id"]
                notice = req.get("jsonrpc") == "2.0" and "id" not in req and isinstance(req.get("method"), str)
            result = server.dispatch(req)
            if not notice:
                write({"jsonrpc": "2.0", "id": req_id, "result": result})
        except RPCError as err:
            if not notice:
                write({"jsonrpc": "2.0", "id": req_id, "error": {"code": err.code, "message": err.message}})
        except Exception:
            if not notice:
                write({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": "Internal server error"}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Absolute root of an operator-owned asset workspace")
    parser.add_argument("--executable", type=Path, required=True, help="Absolute path to trusted Meshyni executable")
    parser.add_argument("--allow-write", action="store_true", help="Allow creation of new project files")
    parser.add_argument("--allow-render", action="store_true", help="Also allow small renders; requires --allow-write")
    parser.add_argument("--allow-cuda", action="store_true", help="Allow CUDA stages in workflow_execute; requires --allow-write and --allow-render")
    parser.add_argument("--enable-workflow", action="store_true", help="Expose Phase 3.8A capabilities and workflow plan/execute/inspect tools")
    parser.add_argument("--asset-limit-mib", type=int, default=32, metavar="1..128",
                        help="Top-level local input limit; default 32 MiB, hard maximum 128 MiB")
    args = parser.parse_args()
    if not 1 <= args.asset_limit_mib <= 128:
        parser.error("--asset-limit-mib must be in [1, 128]")
    if not args.root.is_absolute() or not args.executable.is_absolute():
        parser.error("root and executable must be explicit absolute paths")
    if args.allow_render and not args.allow_write:
        parser.error("--allow-render requires --allow-write")
    if args.allow_cuda and not (args.allow_write and args.allow_render):
        parser.error("--allow-cuda requires --allow-write and --allow-render")
    if args.root.resolve() != args.root or not args.root.is_dir():
        parser.error("workspace root must be an existing canonical directory, not a symlink")
    from .sdk import Meshyni, MeshyniError
    try:
        api = Meshyni(args.root, executable=args.executable, timeout_s=30)
    except (MeshyniError, OSError, ValueError) as err:
        parser.exit(2, "Cannot open Meshyni workspace: " + str(err) + "\n")
    try:
        serve(Server(api, args.root, args.allow_write, args.allow_render, args.asset_limit_mib,
                     enable_workflow=args.enable_workflow, allow_cuda=args.allow_cuda),
              sys.stdin.buffer, sys.stdout.buffer)
    except (KeyboardInterrupt, BrokenPipeError):
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
