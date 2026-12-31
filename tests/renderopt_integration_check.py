#!/usr/bin/env python3
"""Independent opt-in path-tracer CLI test; standard library only; serial; CUDA never falls back."""
import argparse
import array
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

FIXTURE = Path(__file__).resolve().parents[1] / "examples/p2_demo/materials.scene.json"
MODES = ("median", "interactive", "legacy", "random")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_pfm(file, w, h):
    magic, wh, scale, body = file.read_bytes().split(b"\n", 3)
    require(magic == b"PF" and tuple(map(int, wh.split())) == (w, h)
            and float(scale) == -1 and len(body) == 12*w*h, "bad native PFM: " + str(file))
    values = array.array("f")
    values.frombytes(body)
    if sys.byteorder != "little":
        values.byteswap()
    require(all(math.isfinite(x) and x >= 0 for x in values)
            and max(values) - min(values) > 0.01, "invalid or flat linear image")
    return body, values


def delta(ref, other, label, limit=None):
    a, b = ref[1], other[1]
    require(len(a) == len(b), label + ": size")
    d = math.sqrt(math.fsum((x-y)**2 for x, y in zip(a, b)) / math.fsum(x*x for x in a))
    m = max(abs(x-y) for x, y in zip(a, b))
    print(f"{label}: raw_rel_l2={d:.8g} max_abs={m:.8g} byte_exact={ref[0] == other[0]}")
    if limit is not None:
        require(d <= limit, label + ": linear error exceeds " + str(limit))
    return d


def run(work, binary, old, cuda):
    scene = json.loads(FIXTURE.read_text())
    paths = []
    for k in range(3):
        s = copy.deepcopy(scene)
        if k == 1:
            s["camera"]["position"][0] += 1.1
        if k == 2:
            s["nodes"][1]["local"][12] += 0.9
        p = work / f"pose{k}.scene.json"
        p.write_text(json.dumps(s))
        paths.append(p)
    w, h, samples, bounces = 57, 41, 8, 3
    idx = 0

    def call(exe, args, success):
        p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=90)
        require((p.returncode == 0) if success else (p.returncode > 0),
                f"exit {p.returncode}: {args}; {p.stdout[-300:]} {p.stderr[-500:]}")
        return p

    def render(s, modes=None, backend="cpu", exe=None):
        nonlocal idx
        idx += 1
        dest = work / f"result{idx}.pfm"
        cmd = ["trace" if modes is None else "trace-opt", s, dest, w, h, samples, bounces, backend]
        p = call(exe or binary, cmd + list(modes or ()), True)
        if modes is not None:
            rec = json.loads(p.stdout)
            require(rec["backend"] == backend and rec["native_resolution"] is True
                    and rec["samples"] == samples and rec["bounces"] == bounces
                    and tuple(rec[k] for k in ("bvh", "batch", "traversal", "sampling")) == modes,
                    f"unexpected report {rec}")
        return load_pfm(dest, w, h)

    def exact(a, b, what):
        require(a[0] == b[0], what + " changed linear float bits")

    generic = work / "invalid.pfm"
    good = [paths[0], generic, w, h, samples, bounces, "cpu", *MODES]
    for i, invalid in [(2, 0), (2, 2049), (4, 129), (5, 13), (6, "automatic"),
                       (7, "bogus"), (8, "bogus"), (8, "offline"), (9, "bogus"), (10, "bogus")]:
        args = good[:]
        args[i] = invalid
        call(binary, ["trace-opt", *args], False)
        require(not generic.exists(), "invalid mode left output")
    for dw, dh, ds, db in [(2048, 2048, 1, 1), (1024, 1024, 128, 2)]:
        call(binary, ["trace-opt", *good[:2], dw, dh, ds, db, *good[6:]], False)
        require(not generic.exists(), "over budget output")
    sentinel = work / "sentinel.pfm"
    sentinel.write_bytes(b"preserve me")
    symlink = work / "link.pfm"
    symlink.symlink_to(sentinel)
    missing_dest = work / "dangling-target.pfm"
    dangling = work / "dangling.pfm"
    dangling.symlink_to(missing_dest)
    old_input = paths[0].read_bytes()
    for out in (sentinel, symlink, dangling, paths[0], work/"unsupported.jpg"):
        call(binary, ["trace-opt", paths[0], out, *good[2:]], False)
    require(sentinel.read_bytes() == b"preserve me" and symlink.is_symlink()
            and dangling.is_symlink() and not missing_dest.exists() and old_input == paths[0].read_bytes()
            and not (work/"unsupported.jpg").exists(), "protected file changed")

    cp = []
    for k, p in enumerate(paths):
        base = render(p)
        cp.append(base)
        exact(base, render(p, MODES), f"CPU legacy CLI vs opt pose {k}")
        if old:
            exact(base, render(p, exe=old), f"candidate vs installed baseline pose {k}")
        for bvh, walk in [("median", "cached"), ("sah12", "legacy"), ("sah12", "cached")]:
            calc = render(p, (bvh, "interactive", walk, "random"))
            delta(base, calc, f"CPU pose {k} {bvh}/{walk}", 1e-5)
        if k:
            require(delta(cp[0], base, f"animated fixture {k}") > .01, "motion not visible")
    strat = ("sah12", "interactive", "cached", "stratified")
    img = render(paths[0], strat)
    exact(img, render(paths[0], strat), "stratified repeat")
    require(img[0] != cp[0][0], "opt-in sampler inactive")
    exact(cp[0], render(paths[0], MODES), "repeat baseline")
    if cuda:
        # Odd camera dimensions cross interactive launch boundaries. The scheduler may partition
        # work differently, but coordinates and RNG addresses must remain identical.
        w, h, samples, bounces = 151, 97, 32, 4
        for k, p in enumerate(paths):
            ref = render(p, MODES, "cuda")
            exact(ref, render(p, ("median", "offline", "legacy", "random"), "cuda"),
                  f"GPU scheduler pose {k}")
            for walk in ("legacy", "cached"):
                a = render(p, ("sah12", "interactive", walk, "random"), "cuda")
                b = render(p, ("sah12", "offline", walk, "random"), "cuda")
                exact(a, b, f"GPU scheduler SAH {walk} pose {k}")
                delta(ref, a, f"GPU pose {k} sah12/{walk}", 1e-5)
    print(f"PASS: {idx} fresh render calls; CUDA checks {'executed' if cuda else 'NOT RUN'}; "
          f"installed baseline {'verified' if old else 'not supplied'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--require-cuda", action="store_true")
    a = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="meshyni-renderopt-") as d:
        run(Path(d), a.binary.resolve(strict=True), a.baseline.resolve(strict=True) if a.baseline else None, a.require_cuda)
