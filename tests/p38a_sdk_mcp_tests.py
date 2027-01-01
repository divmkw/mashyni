#!/usr/bin/env python3
"""Phase 3.8A SDK and stdio MCP contract tests; CPU-only temporary fixtures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from meshyni.sdk import Meshyni, MeshyniError


def need(ok, msg):
    if not ok:
        raise AssertionError(msg)


def rpc(id_, method, params=None):
    r = {"jsonrpc": "2.0", "method": method}
    if id_ is not None:
        r["id"] = id_
    if params is not None:
        r["params"] = params
    return r


def call_tool(id_, name, **args):
    return rpc(id_, "tools/call", {"name": name, "arguments": args})


def run_mcp(exe, root, requests, *flags):
    start = [
        rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                              "clientInfo": {"name": "p38a-qa", "version": "1.0"}}),
        rpc(None, "notifications/initialized", {}),
        rpc(2, "tools/list", {}),
    ]
    env = {
        "PATH": os.defpath,
        "PYTHONPATH": str(REPO / "python"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    cmd = [sys.executable, "-B", "-P", "-m", "meshyni.mcp_server",
           "--root", str(root), "--executable", str(exe), *flags]
    proc = subprocess.run(cmd, input="".join(json.dumps(r) + "\n" for r in start + requests),
                          capture_output=True, text=True, cwd=root, env=env, timeout=60)
    need(proc.returncode == 0, f"MCP exited {proc.returncode}: {proc.stderr[-600:]}")
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    return {r["id"]: r for r in rows if "id" in r}


def run_all(exe: Path):
    fixture_w1 = json.loads((REPO / "examples/p38a_baseline/workload1_procedural.workflow.json").read_text())
    # Keep test lightweight by using 80x60 trace & 120x90 preview inside temp tests
    fixture_w1["stages"][3]["params"]["width"] = 120
    fixture_w1["stages"][3]["params"]["height"] = 90
    fixture_w1["stages"][4]["params"]["width"] = 64
    fixture_w1["stages"][4]["params"]["height"] = 48
    fixture_w1["stages"][4]["params"]["spp"] = 1
    fixture_w1["stages"][4]["params"]["bounces"] = 2

    with tempfile.TemporaryDirectory(prefix="meshyni-p38a-sdk-mcp-") as tmp:
        base = Path(tmp).resolve()
        sdk_root = base / "sdk_ws"
        mcp_root = base / "mcp_ws"
        sdk_root.mkdir()
        mcp_root.mkdir()

        # 1. SDK capability audit (plane exists; character.* explicitly unsupported)
        api = Meshyni(sdk_root, executable=exe, timeout_s=30)
        caps = api.call("capabilities")["data"]
        need(caps["schema"] == "meshyni.capabilities.v1", "capabilities schema mismatch")
        need(any(op["op"] == "plane" for op in caps["agent_scene_ops"]), "plane op missing from audit")
        by_id = {op["id"]: op for op in caps["operations"]}
        need(by_id["scene.edit"]["status"] == "supported", "scene.edit must be supported")
        need(by_id["shot.framing_preset"]["status"] == "unsupported" and by_id["shot.framing_preset"].get("unsupported_reason"),
             "unimplemented standalone alias must disclose unsupported_reason")

        # 2. SDK dry-run permission & unsupported checks (no files created)
        dry_none = api.workflow_plan(fixture_w1)["data"]
        need(dry_none["can_execute"] is False and dry_none["estimates"]["gpu_required"] is False,
             "dry-run without permissions must report can_execute=False")
        need(set(sdk_root.iterdir()) == set(), "inline dry-run wrote unexpected workspace files")

        unsup_spec = {
            "schema": "meshyni.workflow.v1",
            "workflow_id": "unsup_sdk_check",
            "stages": [{"id": "fit", "op": "shot.framing_preset",
                        "params": {"asset": "missing.json", "output": "@run:c.json"}}],
        }
        dry_unsup = api.workflow_plan(unsup_spec, allow_write=True)["data"]
        need(dry_unsup["can_execute"] is False and dry_unsup["stage_diagnostics"][0]["supported"] is False,
             "unsupported op flagged in dry-run")
        try:
            api.workflow_execute(unsup_spec, "run_unsup", allow_write=True)
            raise AssertionError("unsupported execute should fail")
        except MeshyniError as err:
            need(err.code == "unsupported_operation", f"unexpected error code {err.code}")
        need(not (sdk_root / "run_unsup").exists(), "failed execute created run_dir")

        # 3. SDK real end-to-end procedural workflow (pause -> inspect -> resume -> verify)
        paused = api.workflow_execute(fixture_w1, "run_sdk", allow_write=True, allow_render=True, max_stages=2)["data"]
        need(paused["status"] == "paused" and paused["executed_stages"] == 2 and not paused["complete"],
             "SDK max_stages pause failed")
        insp = api.workflow_inspect("run_sdk")["data"]
        need(insp["integrity_ok"] is True and insp["status"] == "paused", "SDK inspect paused failed")

        completed = api.workflow_execute("@resume", "run_sdk", allow_write=True, allow_render=True, resume=True)["data"]
        need(completed["status"] == "completed" and completed["complete"] is True and completed["reused_stages"] == 2,
             "SDK resume failed")
        sdk_ppm = (sdk_root / "run_sdk/artifacts/preview.ppm").read_bytes()
        sdk_scene = (sdk_root / "run_sdk/artifacts/beacon.scene.json").read_bytes()
        need(sdk_ppm.startswith(b"P6\n120 90\n255\n") and len(sdk_ppm) > 120 * 90 * 3, "invalid SDK preview PPM")

        # Real process entrypoint: protect an existing artifact and reject an
        # out-of-workspace path before publishing metadata. Scope is a temporary fixture.
        cli_fixture = sdk_root / "bounded.workflow.json"
        sentinel = sdk_root / "artist.scene.json"
        sentinel.write_bytes(b"original user revision")
        for bad, codes in (("artist.scene.json", {"already_exists"}), ("../outside.scene.json", {"path_error"})):
            single = dict(fixture_w1)
            single["stages"] = [json.loads(json.dumps(fixture_w1["stages"][0]))]
            single["stages"][0]["params"]["output"] = bad
            cli_fixture.write_text(json.dumps(single))
            proc = subprocess.run([str(exe),"workflow","execute",str(sdk_root),cli_fixture.name,"run_rejected","--allow-write"],
                                  text=True,capture_output=True,timeout=15)
            need(proc.returncode == 2 and json.loads(proc.stdout)["error"]["code"] in codes,
                 f"native CLI did not reject {bad}: {proc.stdout[:500]}")
            need(sentinel.read_bytes() == b"original user revision" and not (sdk_root/"run_rejected").exists(),
                 "native CLI rejection modified original project state")

        for cmd in (["plan",str(sdk_root),cli_fixture.name,"plan-without-write.json"],
                    ["execute",str(sdk_root),cli_fixture.name,"run_read_op"]):
            readonly={"schema":"meshyni.workflow.v1","workflow_id":"metadata_requires_write",
                      "stages":[{"id":"read","op":"scene.inspect","params":{"asset":"run_sdk/artifacts/beacon.scene.json"}}]}
            cli_fixture.write_text(json.dumps(readonly))
            proc=subprocess.run([str(exe),"workflow",*cmd],text=True,capture_output=True,timeout=15)
            need(proc.returncode==2 and json.loads(proc.stdout)["error"]["code"]=="permission_denied",
                 "saving workflow metadata requires explicit write permission")
        need(not (sdk_root/"run_read_op").exists() and not (sdk_root/"plan-without-write.json").exists(),
             "read-only workflow wrote metadata")
        need(api.call(operation="capabilities")["ok"] and api.call("capabilities",operation="scene.edit")["ok"],
             "dispatcher must support both legacy keyword dispatch and filtered capabilities")

        # Independent native processes race for the same *new* filename.
        # Either writer may win, but only one can commit the visible revision.
        racers=[]
        for n in range(2):
            single=dict(fixture_w1)
            stage=json.loads(json.dumps(fixture_w1["stages"][0]))
            stage["params"]["output"]="single-winner.scene.json"
            single["stages"]=[stage]
            single["workflow_id"]=f"writer_{n}"
            f=sdk_root/f"writer{n}.json"; f.write_text(json.dumps(single))
            racers.append(subprocess.Popen([str(exe),"workflow","execute",str(sdk_root),f.name,f"writer_run_{n}","--allow-write"],
                                           text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE))
        replies=[(r,json.loads(r.communicate(timeout=20)[0])) for r in racers]
        winners=[(r,j) for r,j in replies if r.returncode==0]
        losers=[(r,j) for r,j in replies if r.returncode!=0]
        need(len(winners)==len(losers)==1 and winners[0][1]["complete"] and losers[0][1]["error"]["code"]=="already_exists",
             "independent publishers failed to select one no-clobber winner")
        need((sdk_root/"single-winner.scene.json").read_bytes()==sdk_scene,"committed revision differs from intended original")

        # 4. SDK atomic rollback & CUDA permission denial
        atomic_fail = {
            "schema": "meshyni.workflow.v1",
            "workflow_id": "sdk_atomic_fail",
            "transaction": "atomic",
            "stages": [
                {"id": "s1", "op": "model.box", "params": {"lo": [0, 0, 0], "hi": [1, 1, 1], "output": "box.json"}},
                {"id": "s2", "op": "scene.edit", "params": {
                    "asset": "@stage:s1.output", "output": "edited.json",
                    "ops": [{"op": "edit_material", "material": "missing_mat", "roughness": 0.2}]
                }},
            ],
        }
        try:
            api.workflow_execute(atomic_fail, "run_atomic", allow_write=True)
            raise AssertionError("atomic fail should raise")
        except MeshyniError as err:
            need(err.code == "stage_execution_error", f"expected stage_execution_error, got {err.code}")
        need(not (sdk_root / "box.json").exists(), "atomic rollback left box.json behind")
        need(api.workflow_inspect("run_atomic")["data"]["status"] == "rolled_back", "inspect rolled_back")

        # 5. MCP P5 default surface preserved (no --enable-workflow)
        p5_default = run_mcp(exe, mcp_root, [])
        need({t["name"] for t in p5_default[2]["result"]["tools"]} ==
             {"inspect", "rig_inspect", "validate", "scene_inspect"},
             "default MCP read-only surface changed unexpectedly")

        # 6. MCP --enable-workflow read-only mode
        mcp_ro = run_mcp(exe, mcp_root, [
            call_tool(3, "capabilities", operation="scene.edit"),
            call_tool(4, "workflow_plan", spec=fixture_w1),
            call_tool(5, "workflow_execute", spec=fixture_w1, run_dir="never_run"),
        ], "--enable-workflow")
        ro_names = {t["name"] for t in mcp_ro[2]["result"]["tools"]}
        need({"capabilities", "workflow_plan", "workflow_inspect"} <= ro_names and "workflow_execute" not in ro_names,
             "MCP read-only workflow tools mismatch")
        need(mcp_ro[3]["result"]["structuredContent"]["data"]["operation"]["id"] == "scene.edit", "MCP capabilities")
        need(mcp_ro[4]["result"]["structuredContent"]["data"]["can_execute"] is False, "MCP dry-run")
        need(mcp_ro[5]["error"]["code"] == -32602 and not (mcp_root / "never_run").exists(),
             "MCP read-only blocked workflow_execute")
        need(set(mcp_root.iterdir()) == set(), "read-only MCP modified workspace")

        # 7. MCP --enable-workflow --allow-write without --allow-render denies render stages
        mcp_wo = run_mcp(exe, mcp_root, [
            call_tool(3, "workflow_execute", spec=fixture_w1, run_dir="mcp_wo_denied"),
        ], "--enable-workflow", "--allow-write")
        need(mcp_wo[3]["result"]["isError"] is True and
             mcp_wo[3]["result"]["structuredContent"]["error"]["code"] == "permission_denied",
             "MCP write-only must deny render stage")
        need(not (mcp_root / "mcp_wo_denied").exists(), "denied MCP execute left directory")

        # 8. MCP --enable-workflow --allow-write --allow-render executes identical pause->inspect->resume workflow
        mcp_pause = run_mcp(exe, mcp_root, [
            call_tool(3, "workflow_execute", spec=fixture_w1, run_dir="run_mcp", max_stages=2),
            call_tool(4, "workflow_inspect", run_dir="run_mcp"),
            call_tool(5, "workflow_execute", run_dir="run_mcp", resume=True),
        ], "--enable-workflow", "--allow-write", "--allow-render")
        for idx in (3, 4, 5):
            sc = mcp_pause[idx]["result"]["structuredContent"]
            need(sc["ok"] is True, f"MCP tool call {idx} failed: {sc}")
        need(mcp_pause[3]["result"]["structuredContent"]["data"]["status"] == "paused", "MCP pause")
        need(mcp_pause[4]["result"]["structuredContent"]["data"]["integrity_ok"] is True, "MCP inspect")
        need(mcp_pause[5]["result"]["structuredContent"]["data"]["status"] == "completed", "MCP resume")
        need((mcp_root / "run_mcp/artifacts/preview.ppm").read_bytes() == sdk_ppm and
             (mcp_root / "run_mcp/artifacts/beacon.scene.json").read_bytes() == sdk_scene,
             "SDK and MCP must produce identical deterministic artifacts")

        params={"asset":"@new","output":"@run:studio.scene.json","ops":[
            {"op":"material","name":"white","base_color":[0.7,0.7,0.7]},
            {"op":"sphere","name":"orb","radius":0.5,"material":"white"},
            {"op":"frame_camera"},{"op":"light_preset","preset":"rim"}]}
        op_result=api.workflow_operation("scene.edit",params,"run_single",allow_write=True)
        need(op_result["data"]["complete"],"native direct workflow operation")
        op_mcp=run_mcp(exe,mcp_root,[call_tool(3,"workflow_operation",operation="scene.edit",params=params,run_dir="mcp_single")],
                       "--enable-workflow","--allow-write")
        need(op_mcp[3]["result"]["structuredContent"]["data"]["complete"],"MCP direct typed primitive")
        need((mcp_root/"mcp_single/artifacts/studio.scene.json").read_bytes()==
             (sdk_root/"run_single/artifacts/studio.scene.json").read_bytes(),"direct SDK and MCP differ")
        # 3.8F actual native texture path checks: relative to the *resulting*
        # authored scene. Every material reference must be an exact declared input.
        texture=sdk_root/"approved.ppm"
        texture.write_bytes(b"P6\n2 2\n255\n"+bytes([200,40,50,20,200,40,40,70,200,200,190,80]))
        textured={"asset":"@new","output":"texture_scene.json","textures":["approved.ppm"],"ops":[
            {"op":"material","name":"cloth","base_color":[0.7,0.7,0.7],"base_color_texture":"approved.ppm"},
            {"op":"box","name":"tile","size":[1,1,1],"material":"cloth"},{"op":"frame_camera"}]}
        texture_run=api.workflow_operation("scene.edit",textured,"run_texture",allow_write=True)
        need(texture_run["data"]["complete"] and (sdk_root/"texture_scene.json").exists(),"declared texture edit rejected")
        receipt=json.loads((sdk_root/"run_texture/checkpoints/operation.checkpoint.json").read_text())
        need(receipt["input_hashes"][0]["rel_path"]=="approved.ppm" and
             receipt["input_hashes"][0]["sha256"]==hashlib.sha256(texture.read_bytes()).hexdigest(),
             "material dependency missing from receipt")
        wrong={**textured,"output":"missing_dependency.scene.json","textures":[]}
        try:
            api.workflow_operation("scene.edit",wrong,"run_unapproved_texture",allow_write=True)
            raise AssertionError("undeclared texture edit unexpectedly succeeded")
        except MeshyniError as err:
            need(err.code=="operation_contract","undeclared texture did not hit native path gate")
        need(not (sdk_root/"missing_dependency.scene.json").exists(),"undeclared texture wrote scene")
        (sdk_root/"symlink.ppm").symlink_to(texture)
        linked={**textured,"output":"linked.scene.json","textures":["symlink.ppm"]}
        linked["ops"]=json.loads(json.dumps(textured["ops"]))
        linked["ops"][0]["base_color_texture"]="symlink.ppm"
        try:
            api.workflow_operation("scene.edit",linked,"run_symlink_texture",allow_write=True)
            raise AssertionError("symlink texture unexpectedly accepted")
        except MeshyniError as err:
            need(err.code=="path_error","symlink texture rejected by wrong route")
        need(not (sdk_root/"linked.scene.json").exists(),"symlink texture published")

        # 9. MCP denies CUDA workflow unless --allow-cuda is granted at server launch
        cuda_spec = {
            "schema": "meshyni.workflow.v1",
            "workflow_id": "mcp_cuda_deny",
            "stages": [{"id": "t", "op": "render.trace", "params": {
                "asset": "run_mcp/artifacts/beacon.scene.json", "output": "@run:cu.png",
                "width": 32, "height": 24, "spp": 1, "bounces": 1, "backend": "cuda"
            }}],
        }
        mcp_cu = run_mcp(exe, mcp_root, [
            call_tool(3, "workflow_execute", spec=cuda_spec, run_dir="run_mcp_cu"),
        ], "--enable-workflow", "--allow-write", "--allow-render")
        need(mcp_cu[3]["result"]["isError"] is True and
             mcp_cu[3]["result"]["structuredContent"]["error"]["code"] == "permission_denied",
             "MCP without --allow-cuda must deny CUDA workflow")

        # 10. Traversal & symlink rejections via SDK
        for bad_dir in ("../escape", str(sdk_root / "abs"), "a/../b"):
            try:
                api.workflow_inspect(bad_dir)
                raise AssertionError(f"accepted invalid run_dir {bad_dir}")
            except MeshyniError as err:
                need(err.code == "invalid_path", f"unexpected error {err.code}")

        print(json.dumps({
            "ok": True,
            "sdk_and_mcp_identical_scene_sha256": hashlib.sha256(sdk_scene).hexdigest(),
            "sdk_and_mcp_identical_ppm_sha256": hashlib.sha256(sdk_ppm).hexdigest(),
            "assertions": "capabilities, dry-run, unsupported, permission, atomic rollback, pause/resume, MCP P5 default preserved"
        }))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", nargs="?", type=Path, default=REPO / "build" / "meshyni")
    args = p.parse_args()
    run_all(args.binary.resolve(strict=True))
