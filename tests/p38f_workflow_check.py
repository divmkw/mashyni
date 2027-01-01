#!/usr/bin/env python3
"""Actual native CPU character-to-shot workflow; synthetic fixture, no source edits."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
BINARY = Path(sys.argv[1]).resolve(strict=True)
EXAMPLES = REPO / "examples/p38f_workflow"


def need(ok, msg):
    if not ok:
        raise AssertionError(msg)


def cli(*args, expected=0):
    p = subprocess.run([str(BINARY), *map(str, args)], capture_output=True, text=True,
                       timeout=900, env={**os.environ, "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"})
    result = json.loads(p.stdout)
    need(p.returncode == expected, f"{args[:2]} exit={p.returncode}: {result.get('error',p.stderr[-500:])}")
    return result


def ppm(path, width, height):
    expected = f"P6\n{width} {height}\n255\n".encode()
    d = path.read_bytes()
    need(d.startswith(expected) and len(d) == len(expected) + width * height * 3,
         f"invalid native PPM: {path.name}")
    pixels = d[len(expected):]
    need(len(set(pixels[::3])) > 1 or len(set(pixels[1::3])) > 1, "render is uniform")
    return hashlib.sha256(d).hexdigest()


def main():
    f = EXAMPLES / "character_to_shot.workflow.json"
    spec = json.loads(f.read_text())
    caps = cli("capabilities", "--compact")
    catalog = {row["id"]:row for row in caps["operations"]}
    for st in spec["stages"]:
        need(catalog[st["op"]]["status"] == "supported", f"operation not registered: {st['op']}")
    with tempfile.TemporaryDirectory(prefix="meshyni-f-character-shot-") as tmp:
        root = Path(tmp)
        for src in [f,EXAMPLES/"character_shot.timeline.json",
                    REPO/"examples/p38b_character/calibrated_synthetic_spec.json"]:
            shutil.copyfile(src, root/src.name)
        flags = ("--allow-write","--allow-render")
        plan = cli("workflow","plan",root,f.name,"@stdout",*flags)
        need(plan["can_execute"], f"native full workflow plan blocked: {plan['stage_diagnostics']}")
        gpu = json.loads(f.read_text())
        gpu["stages"][-1]["params"]["profile"] = "cuda-draft"
        (root/"gpu-denied.json").write_text(json.dumps(gpu))
        denied = cli("workflow","plan",root,"gpu-denied.json","@stdout",*flags)
        need(not denied["can_execute"] and any("permission_denied" in s["blockers"] for s in denied["stages"] if s["id"]=="sequence"),
             "CUDA profile escaped explicit opt-in")
        half = cli("workflow","execute",root,f.name,"run",*flags,"--max-stages=5")
        need(half["status"] == "paused" and half["executed_stages"] == 5,"partial actual character workflow not paused")
        inspected = cli("workflow","inspect",root,"run")
        need(inspected["integrity_ok"] and not inspected["complete"],"partial character artifacts failed receipts")
        done=cli("workflow","execute",root,"@resume","run",*flags,"--resume")
        need(done["complete"] and done["reused_stages"] == 5 and done["executed_stages"] == len(spec["stages"])-5,
             "resume did not reuse committed authoring stages")
        final=cli("workflow","inspect",root,"run")
        need(final["integrity_ok"] and final["complete"], "completed workflow did not validate")
        art=root/"run/artifacts"
        need(json.loads((art/"fit.character.json").read_text())["schema"]=="meshyni.character_workflow_asset.v1",
             "native editable fit artifact missing")
        for name in ("topology.character.json","baked.character.json","groomed.character.json","rigged.character.json","validation.json"):
            need((art/name).is_file() and (art/name).stat().st_size>100,"missing diagnosed character revision "+name)
        validation=json.loads((art/"validation.json").read_text())
        need(validation.get("valid") is True, "native neutral QA report failed")
        for name in ("normal.ppm","albedo.ppm","roughness.pgm","displacement_m.json","mask.pgm","manifest.json"):
            need((art/"bake_maps"/name).is_file() and (art/"bake_maps"/name).stat().st_size>0,
                 "missing actual detail bake map "+name)
        recipe=json.loads((art/"rigged.character.json").read_text())
        need("rig" in recipe and "groom" in recipe and "bake" in recipe,
             "native editable motion recipe does not retain rig, groom and C bake provenance")
        normal=(art/"skin_normal.ppm").read_bytes()
        need(normal==(art/"bake_maps/normal.ppm").read_bytes() and len(normal)>100,
             "explicit exported C normal map differs from the actual baked map")
        for name in ("baked_static.scene.json","startshot.scene.json","midshot.scene.json"):
            scene=json.loads((art/name).read_text())
            mats=scene.get("materials",[])
            need(any(m.get("normal_texture")=="skin_normal.ppm" for m in mats),
                 "edited native scene does not link exact verified baked normal map: "+name)
            need(len(scene.get("meshes",[]))>1, "native groomed character geometry missing from "+name)
        start_scene=json.loads((art/"startshot.scene.json").read_text())
        moving_scene=json.loads((art/"midshot.scene.json").read_text())
        starts={m["name"]:m for m in start_scene["meshes"]}
        mids={m["name"]:m for m in moving_scene["meshes"]}
        hair=[n for n in starts if "scalp" in n.lower() and n in mids]
        need(hair, "native scalp mesh not retained across motion evaluation")
        def vertex_change(name):
            a,b=starts[name]["vertices"],mids[name]["vertices"]
            need(len(a)==len(b) and a,"motion remeshed a declared native mesh")
            return max(abs(x-y) for p,q in zip(a,b) for x,y in zip(p["position"],q["position"]))
        hair_delta=max(vertex_change(n) for n in hair)
        mapped=[name for name,m in starts.items() if name in mids and
                start_scene["materials"][m["material"]].get("normal_texture")=="skin_normal.ppm"]
        need(mapped, "no mapped native skin mesh retained across motion evaluation")
        skin_delta=max(vertex_change(name) for name in mapped)
        need(hair_delta>1e-5 and skin_delta>1e-5,
             "camera-independent authored head/arm animation failed to move native geometry")
        pose_receipt=json.loads((root/"run/checkpoints/pose.checkpoint.json").read_text())
        seq_receipt=json.loads((root/"run/checkpoints/sequence.checkpoint.json").read_text())
        for receipt in (pose_receipt,seq_receipt):
            need(any(x["sha256"]==hashlib.sha256(normal).hexdigest() and x["rel_path"].endswith("/skin_normal.ppm")
                     for x in receipt["input_hashes"]), "motion stage receipt omitted baked normal-map input")
        preview=ppm(art/"preview.ppm",160,120)
        frames=sorted((art/"frames").glob("*.ppm"))
        need(len(frames)==3,"native timeline did not render three new frames")
        digest=[ppm(p,128,96) for p in frames]
        need(len(set(digest))>1,"distinct shot frames were not evaluated")
        result={"ok":True,"stages":len(spec["stages"]),"reused":done["reused_stages"],
                "preview_sha256":preview,"frame_sha256":digest,
                "actual_output_bytes":done["manifest"].get("actual_output_bytes"),
                 "baked_normal_sha256":hashlib.sha256(normal).hexdigest(),
                "native_recipe_motion":True,"motion_hair_delta_m":hair_delta,"motion_skin_delta_m":skin_delta,
                "note":"Synthetic native CPU path-traced motion with explicit C bake-normal provenance. Native assets retain groom/rig; no real-photo likeness, encoder, CUDA speed or Blender parity claim."}
        print(json.dumps(result))


if __name__=="__main__":
    main()
