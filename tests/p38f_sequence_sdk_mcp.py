#!/usr/bin/env python3
"""Native long shot scheduler API proof: 101 actual CPU frames, verified SDK→MCP resume."""
from pathlib import Path
import json
import sys
import tempfile
import hashlib

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"python"))
from meshyni.sdk import Meshyni,MeshyniError
from p38a_sdk_mcp_tests import run_mcp,call_tool,need

BINARY=Path(sys.argv[1]).resolve(strict=True)


def main():
    with tempfile.TemporaryDirectory(prefix="meshyni-f-shot-sdk-") as tmp:
        root=Path(tmp)
        api=Meshyni(root,executable=BINARY,timeout_s=180)
        author={"asset":"@new","output":"@run:demo.scene.json","ops":[
            {"op":"material","name":"red","base_color":[0.85,0.15,0.1]},
            {"op":"box","name":"subject","size":[1,1,1],"material":"red"},
            {"op":"frame_camera"},
            {"op":"light_preset","preset":"hard_key"}]}
        made=api.workflow_operation("scene.edit",author,"author",allow_write=True)
        need(made["data"]["complete"],"native source authoring failed")
        timeline={"schema":"meshyni.shot_timeline.v1","fps":24,"frames":101,
                  "tracks":[{"target":"camera.position","keys":[{"frame":0,"value":[2,2,3]},
                                                               {"frame":100,"value":[2.5,2,2.5]}]},
                            {"target":"camera.target","keys":[{"frame":0,"value":[0,0,0]}]}]}
        (root/"timeline.json").write_text(json.dumps(timeline))
        manifest={"schema":"meshyni.shot.v1","source":"author/artifacts/demo.scene.json",
                  "timeline":"timeline.json","profile":"cpu-draft","width":16,"height":16,
                  "start_frame":0,"end_frame":101,"chunk_size":96,"vram_budget_mib":1536}
        (root/"manifest.shot.json").write_text(json.dumps(manifest))
        try:
            api.shot_sequence("manifest.shot.json","denied")
            raise AssertionError("render permission not enforced")
        except MeshyniError as e:
            need(e.code=="permission_denied","wrong permission failure")
        gpu={**manifest,"profile":"cuda-draft"}
        (root/"gpu.shot.json").write_text(json.dumps(gpu))
        try:
            api.shot_sequence("gpu.shot.json","denied_gpu",allow_write=True,allow_render=True)
            raise AssertionError("CUDA permission not enforced")
        except MeshyniError as e:
            need(e.code=="permission_denied","wrong CUDA failure")
        need(not (root/"denied").exists() and not (root/"denied_gpu").exists(),
             "permission rejection created output")
        part=api.shot_sequence("manifest.shot.json","shot",allow_write=True,allow_render=True)["data"]
        need(part["rendered"]==96 and part["next_frame"]==96 and part["total_frames"]==101 and not part["complete"],
             f"first native bounded chunk: {part}")
        previous={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/"shot").glob("*.ppm")}
        need(len(previous)==96,"first chunk frame files missing")
        try:
            api.shot_sequence("manifest.shot.json","shot",allow_write=True,allow_render=True)
            raise AssertionError("existing output accepted without resume opt-in")
        except MeshyniError:
            pass
        responses=run_mcp(BINARY,root,[call_tool(3,"shot_sequence",manifest="manifest.shot.json",output="shot",
                                               max_new=5,resume=True)],
                          "--enable-workflow","--allow-write","--allow-render")
        result=responses[3]["result"]["structuredContent"]["data"]
        need(result["complete"] and result["rendered"]==5 and result["reused"]==96 and result["next_frame"]==101,
             f"MCP native resume: {result}")
        frames={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/"shot").glob("*.ppm")}
        need(len(frames)==101 and len(set(frames.values()))>1 and all(frames[name]==digest for name,digest in previous.items()),
             "resumed native shot lost integrity or meaningful frame differences")
        print(json.dumps({"ok":True,"SDK_new_frames":part["rendered"],"MCP_new_frames":result["rendered"],
                          "verified_reused_frames":result["reused"],"unique_pixel_payloads":len(set(frames.values())),
                          "complete":result["complete"],"total_frames":len(frames)}))


if __name__=="__main__":
    main()
