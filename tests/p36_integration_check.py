"""A–F integration smoke on temporary files; never reads private photo references.
Usage: python3 tests/p36_integration_check.py path/to/meshyni
The CTest suite separately exercises numerical/negative A, C, D and E contracts.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

def run(args, ok=True):
    p = subprocess.run([binary, *map(str, args)], text=True, capture_output=True, timeout=120)
    if (p.returncode == 0) != ok:
        raise RuntimeError(f"{args[0]} returned {p.returncode}: {p.stderr[-600:]}")
    return p.stdout

def expect(value, msg):
    if not value:
        raise RuntimeError(msg)

def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()

def summary(meshes):
    return [(len(m["vertices"]), digest(m["indices"]),
             digest([v["position"] for v in m["vertices"]])) for m in meshes]

if __name__ == "__main__":
    binary = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory(prefix="meshyni_p36_contract_") as tmp:
        d = Path(tmp)
        badspec = d / "bad-fit.json"; badspec.write_text("{}")
        run(["face-fit", badspec], ok=False)  # A: parser rejects non-contract input
        anatomy = d / "b.json"; run(["face-anatomy-demo", anatomy])
        native_b = summary(json.loads(anatomy.read_text())["meshes"])
        expect(len(native_b) == 3, "B original head + two globes expected")
        anatomy.unlink()
        states, gaps, faces = {}, {}, {}
        for preset in ("neutral", "blink", "look-up", "look-down", "smile", "jaw-open"):
            path = d / (preset+".json")
            q = json.loads(run(["face-expression-demo", path, preset]))
            expect(q["preset"] == preset and q["passed"] and q["finite"] and q["topology_preserved"], preset)
            expect(min(q["min_globe_clearance_m"]) > 0 and q["bad_normals"] == 0 and q["worst_edge_ratio"] <= 3., preset+" health")
            meshes = json.loads(path.read_text())["meshes"]
            states[preset] = summary(meshes)
            expect([a[:2] for a in states[preset]] == [a[:2] for a in native_b], "topology drift from B")
            faces[preset] = q["max_lid_gap_m"][0]
            gaps[preset] = q["max_lip_gap_m"]
            if preset == "neutral":
                raw, filtered = d/"raw.ppm", d/"filt.ppm"
                run(["trace-progressive", path, raw, "40", "40", "2", "1", "2", "cpu", filtered])
                expect(raw.read_bytes().startswith(b"P6") and filtered.read_bytes().startswith(b"P6"), "E raw & filtered outputs")
                expect(len(raw.read_bytes()) > 4600 and len(set(raw.read_bytes()[-4800:])) > 4, "empty progressive render")
            path.unlink()
        expect(faces["neutral"] > .005 and abs(faces["blink"]-.0002) < 1e-7, "closure not achieved")
        expect(gaps["jaw-open"] > gaps["neutral"]+.002, "no useful jaw travel")
        expect(states["look-down"][0][2] == states["neutral"][0][2] == states["look-up"][0][2], "gaze moved skin")
        for si in (1,2):
            expect(len({states[p][si][2] for p in ("look-up","look-down","neutral")}) == 3, "eye did not rotate")
        expect(states["neutral"][0][2] != states["smile"][0][2] != states["blink"][0][2], "static expression")
        run(["face-expression-demo", d/"bad.json", "typo"],ok=False)
        expect(not (d/"bad.json").exists(), "invalid preset created scene")
        counts = {}
        for lod in ("coarse","fine"):
            path=d/("groom-"+lod+".json");run(["face-groom-demo",path,lod])
            m=json.loads(path.read_text())["meshes"]
            counts[lod]=sum(len(x["indices"])//3 for x in m);path.unlink()
        expect(counts["fine"] > counts["coarse"] > 0,"groom LOD not reducing triangles")
        print("P3.6 integration PASS: fit refusal; B original head to six F poses; jaw/blink/gaze targets; D LOD; E raw+filtered CPU. See rt_layered_contract for C.")
