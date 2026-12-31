#!/usr/bin/env python3
"""End-to-end, stdlib-only stdio MCP regression with a temporary native scene."""
import argparse
import base64
import struct
import zlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
N = 0


def ok(condition, message):
    global N
    if not condition:
        raise AssertionError(message)
    N += 1


def rpc(id_, method, **params):
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}


def call(id_, name, **args):
    return rpc(id_, "tools/call", name=name, arguments=args)


HELLO = rpc(1, "initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo={"name": "qa", "version": "1"})
READY = {"jsonrpc": "2.0", "method": "notifications/initialized"}


def player(root, exe, requests, *flags):
    env = {**os.environ, "PYTHONPATH": str(REPO / "python"), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, "-B", "-P", "-m", "meshyni.mcp_server",
           "--root", str(root), "--executable", str(exe), *flags]
    body = b"".join((v if type(v) is bytes else json.dumps(v).encode()) + b"\n" for v in requests)
    r = subprocess.run(cmd, input=body, capture_output=True, env=env, cwd=root, timeout=75)
    ok(r.returncode == 0, "server failed: " + r.stderr.decode(errors="replace"))
    out = [json.loads(line) for line in r.stdout.splitlines()]
    ok(all(isinstance(v, dict) and v.get("jsonrpc") == "2.0" and "id" in v for v in out), "non-protocol output")
    return out


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("executable", nargs="?", type=Path, default=REPO / "build-p37" / "meshyni")
    arg.add_argument("--require-scene", action="store_true", help="Exercise the new Phase 5 scene CLI")
    args = arg.parse_args()
    exe = args.executable.resolve(strict=True)
    with TemporaryDirectory(prefix="meshyni-mcp-smoke-") as tmp:
        base = Path(tmp).resolve()
        workspace = base / "project"
        workspace.mkdir()
        model = workspace / "fixture.scene.json"
        model.write_bytes((REPO / "examples/p1_demo/verified/beacon.scene.json").read_bytes())
        original = hashlib.sha256(model.read_bytes()).hexdigest()
        (workspace / "broken.scene.json").write_text("{")
        (workspace / "outside").symlink_to(base)
        (workspace / "linked.json").symlink_to(model)
        # Sparse placeholder: rejected by size gate BEFORE attempting to parse the data.
        with (workspace / "over-limit.json").open("xb") as f:
            f.truncate(33 * 1024**2)
        frozen = workspace / "frozen.ppm"
        frozen.write_bytes(b"untouched")
        init = [HELLO, READY]
        first = player(workspace, exe, [rpc(0, "tools/list"), *init, rpc(2, "tools/list"),
            call(3, "inspect", asset=model.name), call(4, "render", asset=model.name, output="bad.ppm"),
            call(5, "validate", asset=model.name), call(6, "inspect", asset="broken.scene.json"),
            {"jsonrpc": "2.0", "method": "notifications/unknown"}, rpc(7, "ping")])
        by = {m["id"]: m for m in first}
        ok(len(first) == 8, "notifications must have no output")
        ok(by[0]["error"]["code"] == -32002, "uninitialized access")
        ok(by[1]["result"]["protocolVersion"] == "2025-06-18", "protocol version")
        ok({t["name"] for t in by[2]["result"]["tools"]} == {"inspect","rig_inspect","validate","scene_inspect"},
           "read-only tool list")
        ok(by[3]["result"]["structuredContent"]["ok"] and not by[3]["result"]["isError"], "native inspection")
        ok(by[4]["error"]["code"] == -32602 and not (workspace/"bad.ppm").exists(), "read-only render")
        ok(by[5]["result"]["structuredContent"]["data"]["valid"], "native validate")
        ok(by[6]["result"]["isError"] and by[6]["result"]["structuredContent"]["error"]["code"],
           "native error classification")
        ok(by[7]["result"] == {}, "ping")
        fails = [
            call(10, "inspect", asset="../outside.json"), call(11, "inspect", asset="/tmp/anything"),
            call(12, "inspect", asset="linked.json"), call(13, "inspect", asset="outside/anything"),
            call(14, "render", asset=model.name, output="outside/new.ppm"),
            call(15, "render", asset=model.name, output="frozen.ppm"),
            call(16, "render", asset=model.name, output="never.ppm", width=True),
            call(17, "render", asset=model.name, output="never.ppm", width=4096, height=4096),
            call(18, "render", asset=model.name, output="never.ppm", width="192"),
            call(19, "sequence", frames=[model.name]*5, output="neverframes"),
            call(20, "inspect", asset=model.name, command="unused"),
            call(21, "unknown_tool"), call(22, "trace_quality", asset=model.name, output="never.png", spp=32),
            call(23, "scene_edit_inline", asset="@new", output="never.json", ops=[{"op":"unknown"}]),
            call(24, "scene_edit_inline", asset="@new", output="never.json",
                 ops=[{"op":"box","name":"x","size":[1,1,True]}]),
        ]
        fails.append(call(28, "inspect", asset="over-limit.json"))
        seq = [*init, rpc(2, "tools/list"), *fails, rpc(25, "unknown/method"),
               b"{", b'{"jsonrpc":"2.0","method":"ping","id":99,"id":98}', b"y"*65537,
               call(26, "render", asset=model.name, output="good.ppm", width=48, height=32), rpc(27,"ping")]
        later = player(workspace, exe, seq, "--allow-write", "--allow-render")
        matches = {m["id"]: m for m in later if m["id"] is not None}
        ok({t["name"] for t in matches[2]["result"]["tools"]} >=
           {"inspect","render","raster","pose","sim_drop","scene_edit_inline","prepare_gltf"}, "permitted tools")
        for request in fails:
            ok(matches[request["id"]]["error"]["code"] == -32602, "invalid args accepted: " + str(request["id"]))
        ok(matches[25]["error"]["code"] == -32601, "unknown method")
        ok([m["error"]["code"] for m in later if m["id"] is None] == [-32700,-32700,-32600],
           "bad JSON, duplicate keys and over-limit isolation")
        good = matches[26]["result"]["structuredContent"]
        ok(good["outputs"] == ["good.ppm"] and good["data"]["width"] == 48, "native preview")
        ok((workspace/"good.ppm").read_bytes().startswith(b"P6\n48 32\n"), "PPM not 48x32")
        image = matches[26]["result"]["content"][1]
        png = base64.b64decode(image["data"], validate=True)
        ok(image["mimeType"] == "image/png" and png[:8] == b"\x89PNG\r\n\x1a\n"
           and struct.unpack(">II", png[16:24]) == (48,32), "inline native preview")
        pos = png.index(b"IDAT")
        image_data = zlib.decompress(png[pos+4:pos+4+int.from_bytes(png[pos-4:pos], "big")])
        pixels = b"".join(image_data[i+1:i+145] for i in range(0, len(image_data), 145))
        ok(pixels == (workspace/"good.ppm").read_bytes().split(b"\n",3)[3], "inline pixels differ")
        ok(not (base / "new.ppm").exists() and frozen.read_bytes() == b"untouched", "wrote forbidden output")
        ok(not (workspace/"never.ppm").exists() and matches[27]["result"] == {}, "invalid call leaked file")
        # Additional tools go through the exact same protocol (no shell and no GPU).
        rig = workspace / "probe.glb"
        rig.write_bytes((REPO / "examples/p3_demo/beacon_bot.glb").read_bytes())
        probe = player(workspace, exe, [*init, call(31, "rig_inspect", asset=rig.name),
               call(32, "pose", asset=rig.name, clip="Walk", seconds=0.4, output="walk.scene.json"),
               call(33, "sim_drop", steps=4, output="drop.scene.json"),
               call(34, "trace_quality", asset=model.name, output="tiny.png",
                    width=32, height=24, spp=1, bounces=1, backend="cpu"),
               call(35, "prepare_gltf", asset=rig.name, output="prepared")],
               "--allow-write", "--allow-render")
        for message in probe[1:]:
            ok(message.get("result", {}).get("structuredContent", {}).get("ok") is True,
               "tool workflow: " + str(message)[:1500])
        ok((workspace/"walk.scene.json").stat().st_size > 0 and (workspace/"drop.scene.json").stat().st_size > 0,
           "native pose/simulation output")
        ok((workspace/"tiny.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "CPU native trace")
        ok((workspace/"prepared/prepared.gltf").is_file() and (workspace/"prepared/prepare-report.json").is_file(),
           "rig preparation output")
        if args.require_scene:
            edits = [{"op":"material","name":"Blue","base_color":[0.1,0.2,0.7]},
                     {"op":"box","name":"Cube","size":[1,1,1],"material":"Blue"},
                     {"op":"transform","node":"Cube","translation":[0,0.5,0]}]
            es = player(workspace, exe, [*init,
                call(3, "scene_edit_inline", asset="@new", ops=edits, output="inline.scene.json"),
                call(4, "scene_inspect", asset="inline.scene.json"),
                call(5, "render", asset="inline.scene.json", width=48, height=32, output="inline.ppm")],
                "--allow-write", "--allow-render")
            for m in es[1:]:
                ok(m.get("result",{}).get("structuredContent",{}).get("ok"), "inline workflow: "+str(m)[:1000])
            ok(not list(workspace.glob("meshyni_mcp_batch_*")), "left private batch dirs")
        ok(hashlib.sha256(model.read_bytes()).hexdigest() == original, "original changed")
    print(json.dumps({"ok":True, "assertions":N, "native_scene_authoring":args.require_scene,
                      "protocol":"2025-06-18", "preview":"48x32 native CPU"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
