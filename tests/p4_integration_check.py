#!/usr/bin/env python3
"""Independent Phase 4 black-box CLI acceptance verification.

Pure Python stdlib; executes ./build/meshyni in temporary directories without
modifying repository sources or assets. Optionally writes a machine-readable
report and preserves verified renders/scenes under --keep.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

try:
    import resource
except ImportError:
    resource = None


ROOT = Path(__file__).resolve().parents[1]
RIG_GLB = ROOT / "examples" / "p3_demo" / "beacon_bot.glb"
RENDER_W, RENDER_H, RENDER_SPP, RENDER_BOUNCES = 256, 192, 8, 3


def require(cond, message):
    if not cond:
        raise AssertionError(message)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross3(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm3(a):
    return math.sqrt(dot3(a, a))


def dist3(a, b):
    return norm3(sub3(a, b))


def mm4(a, b):
    return [sum(a[r + 4 * k] * b[k + 4 * c] for k in range(4)) for c in range(4) for r in range(4)]


def xp4(m, p):
    return (
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    )


def xv4(m, v):
    return (
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    )


def world_matrices(scene):
    nodes = scene["nodes"]
    cache = {}

    def walk(idx):
        if idx not in cache:
            n = nodes[idx]
            local = n["local"]
            parent = n["parent"]
            cache[idx] = mm4(walk(parent), local) if parent >= 0 else list(local)
        return cache[idx]

    return [walk(i) for i in range(len(nodes))]


def world_mesh_vertices(scene, mesh_idx):
    mats = world_matrices(scene)
    mesh = scene["meshes"][mesh_idx]
    node_mat = None
    for i, node in enumerate(scene["nodes"]):
        if mesh_idx in node["meshes"]:
            node_mat = mats[i]
            break
    if node_mat is None:
        node_mat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    pts = []
    norms = []
    for v in mesh["vertices"]:
        p = xp4(node_mat, v["position"])
        n = xv4(node_mat, v["normal"])
        require(all(math.isfinite(c) for c in p), "nonfinite mesh vertex position")
        require(all(math.isfinite(c) for c in n), "nonfinite mesh vertex normal")
        nl = norm3(n)
        require(abs(nl - 1.0) < 1e-3, f"non-unit vertex normal length {nl}")
        pts.append(p)
        norms.append(n)
    return pts, norms, list(mesh["indices"])


def mesh_edges(indices):
    edges = set()
    require(len(indices) % 3 == 0, "invalid triangle index count")
    for k in range(0, len(indices), 3):
        a, b, c = indices[k], indices[k + 1], indices[k + 2]
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((min(u, v), max(u, v)))
    return edges


def closed_mesh_oracle(mesh, weld_tol=1e-6):
    """Independent topology & divergence-theorem volume check with vertex welding."""
    raw_pts = [tuple(float(x) for x in v["position"]) for v in mesh["vertices"]]
    idx = mesh["indices"]
    require(len(idx) > 0 and len(idx) % 3 == 0, "empty or non-triangle mesh")
    for i in idx:
        require(0 <= i < len(raw_pts), "triangle index out of range")
    for p in raw_pts:
        require(all(math.isfinite(x) for x in p), "nonfinite vertex position")

    # Spatial welding for split-normal meshes (e.g. shard corners).
    canon_pts = []
    remap = [-1] * len(raw_pts)
    tol2 = weld_tol * weld_tol
    for i, p in enumerate(raw_pts):
        found = -1
        for cid, cp in enumerate(canon_pts):
            dx, dy, dz = p[0] - cp[0], p[1] - cp[1], p[2] - cp[2]
            if dx * dx + dy * dy + dz * dz <= tol2:
                found = cid
                break
        if found < 0:
            found = len(canon_pts)
            canon_pts.append(p)
        remap[i] = found

    directed = Counter()
    undirected = Counter()
    area = 0.0
    volume = 0.0
    degen = 0
    for k in range(0, len(idx), 3):
        ia, ib, ic = remap[idx[k]], remap[idx[k + 1]], remap[idx[k + 2]]
        if ia == ib or ib == ic or ic == ia:
            degen += 1
            continue
        a, b, c = canon_pts[ia], canon_pts[ib], canon_pts[ic]
        cr = cross3(sub3(b, a), sub3(c, a))
        tri_area = 0.5 * norm3(cr)
        if tri_area <= 1e-13:
            degen += 1
        area += tri_area
        volume += dot3(a, cross3(b, c)) / 6.0
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            directed[(u, v)] += 1
            undirected[(min(u, v), max(u, v))] += 1

    watertight = (
        degen == 0
        and len(undirected) > 0
        and all(n == 2 for n in undirected.values())
        and all(n == 1 and directed[(v, u)] == 1 for (u, v), n in directed.items())
    )
    return {
        "triangles": len(idx) // 3,
        "degenerate_triangles": degen,
        "watertight_oriented": watertight,
        "signed_volume_m3": volume,
        "surface_area_m2": area,
    }


def point_triangle_distance_sq(p, a, b, c):
    ab = sub3(b, a)
    ac = sub3(c, a)
    ap = sub3(p, a)
    d1 = dot3(ab, ap)
    d2 = dot3(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return dist3(p, a) ** 2
    bp = sub3(p, b)
    d3 = dot3(ab, bp)
    d4 = dot3(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return dist3(p, b) ** 2
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        q = add3(a, (ab[0] * v, ab[1] * v, ab[2] * v))
        return dist3(p, q) ** 2
    cp = sub3(p, c)
    d5 = dot3(ab, cp)
    d6 = dot3(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return dist3(p, c) ** 2
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = add3(a, (ac[0] * w, ac[1] * w, ac[2] * w))
        return dist3(p, q) ** 2
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        bc = sub3(c, b)
        q = add3(b, (bc[0] * w, bc[1] * w, bc[2] * w))
        return dist3(p, q) ** 2
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    q = (
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    )
    return dist3(p, q) ** 2


def min_unsigned_distance_to_scene_colliders(cloth_pts, scene, collider_mesh_indices):
    """Spatial-hashed exact point-to-triangle distance from cloth points to collider meshes."""
    tris = []
    mats = world_matrices(scene)
    for mi in collider_mesh_indices:
        mesh = scene["meshes"][mi]
        # Skip large ground plane meshes (large triangles spanning > 4m) so we measure rig contact.
        node_mat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        for ni, node in enumerate(scene["nodes"]):
            if mi in node["meshes"]:
                node_mat = mats[ni]
                break
        verts = [xp4(node_mat, v["position"]) for v in mesh["vertices"]]
        idx = mesh["indices"]
        for k in range(0, len(idx), 3):
            a, b, c = verts[idx[k]], verts[idx[k + 1]], verts[idx[k + 2]]
            if max(dist3(a, b), dist3(b, c), dist3(c, a)) > 2.5:
                continue
            bmin = (min(a[0], b[0], c[0]), min(a[1], b[1], c[1]), min(a[2], b[2], c[2]))
            bmax = (max(a[0], b[0], c[0]), max(a[1], b[1], c[1]), max(a[2], b[2], c[2]))
            tris.append((a, b, c, bmin, bmax))
    require(len(tris) > 0, "no collider rig triangles found")

    cell = 0.08
    grid = {}
    for ti, (_, _, _, bmin, bmax) in enumerate(tris):
        x0, y0, z0 = int(math.floor(bmin[0] / cell)), int(math.floor(bmin[1] / cell)), int(math.floor(bmin[2] / cell))
        x1, y1, z1 = int(math.floor(bmax[0] / cell)), int(math.floor(bmax[1] / cell)), int(math.floor(bmax[2] / cell))
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                for iz in range(z0, z1 + 1):
                    grid.setdefault((ix, iy, iz), []).append(ti)

    global_min_d = float("inf")
    for p in cloth_pts:
        cx, cy, cz = int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)), int(math.floor(p[2] / cell))
        candidates = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for ti in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        candidates.add(ti)
        if not candidates:
            # Fallback to AABB distance scan if vertex is further than 1 cell.
            best_d2 = float("inf")
            for a, b, c, bmin, bmax in tris:
                dx = max(bmin[0] - p[0], 0.0, p[0] - bmax[0])
                dy = max(bmin[1] - p[1], 0.0, p[1] - bmax[1])
                dz = max(bmin[2] - p[2], 0.0, p[2] - bmax[2])
                if dx * dx + dy * dy + dz * dz < best_d2:
                    best_d2 = min(best_d2, point_triangle_distance_sq(p, a, b, c))
            global_min_d = min(global_min_d, math.sqrt(best_d2))
        else:
            best_d2 = float("inf")
            for ti in candidates:
                a, b, c, bmin, bmax = tris[ti]
                dx = max(bmin[0] - p[0], 0.0, p[0] - bmax[0])
                dy = max(bmin[1] - p[1], 0.0, p[1] - bmax[1])
                dz = max(bmin[2] - p[2], 0.0, p[2] - bmax[2])
                if dx * dx + dy * dy + dz * dz < best_d2:
                    best_d2 = min(best_d2, point_triangle_distance_sq(p, a, b, c))
            global_min_d = min(global_min_d, math.sqrt(best_d2))
    return global_min_d


def read_ppm(path, expected_w, expected_h):
    data = Path(path).read_bytes()
    tok = re.compile(rb"(?:\s+|\#[^\r\n]*\n)*([^\s#]+)")
    pos = 0
    header = []
    for _ in range(4):
        m = tok.match(data, pos)
        require(m is not None, "PPM incomplete header")
        header.append(m[1])
        pos = m.end()
    require(
        header[:3] == [b"P6", str(expected_w).encode(), str(expected_h).encode()] and header[3] == b"255",
        f"unexpected PPM header {header}",
    )
    require(data[pos : pos + 1].isspace(), "PPM separator missing")
    pixels = data[pos + (2 if data[pos : pos + 2] == b"\r\n" else 1) :]
    require(len(pixels) == expected_w * expected_h * 3, "invalid PPM pixel length")
    return pixels


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def read_png(path, expected_w, expected_h):
    data = Path(path).read_bytes()
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "invalid PNG signature")
    at = 8
    z = b""
    channels = 0
    ended = False
    while at < len(data):
        n = struct.unpack_from(">I", data, at)[0]
        kind = data[at + 4 : at + 8]
        val = data[at + 8 : at + 8 + n]
        require(at + 12 + n <= len(data), "PNG chunk overruns file")
        require(zlib.crc32(kind + val) == struct.unpack_from(">I", data, at + 8 + n)[0], "PNG CRC mismatch")
        at += 12 + n
        if kind == b"IHDR":
            w, h, depth, col, comp, filt, inter = struct.unpack(">IIBBBBB", val)
            require(
                (w, h, depth, comp, filt, inter) == (expected_w, expected_h, 8, 0, 0, 0) and col in (2, 6),
                f"unexpected PNG IHDR {(w, h, depth, col)}",
            )
            channels = 3 if col == 2 else 4
        elif kind == b"IDAT":
            z += val
        elif kind == b"IEND":
            ended = True
            break
    require(ended and at == len(data) and channels, "malformed PNG")
    raw = zlib.decompress(z)
    stride = expected_w * channels
    require(len(raw) == expected_h * (stride + 1), "PNG inflated length mismatch")
    prev = [0] * stride
    pixels = bytearray()
    for y in range(expected_h):
        flt = raw[y * (stride + 1)]
        line = list(raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        require(flt in range(5), "invalid PNG filter byte")
        for i in range(stride):
            a = line[i - channels] if i >= channels else 0
            b = prev[i]
            c = prev[i - channels] if i >= channels else 0
            line[i] = (line[i] + (0, a, b, (a + b) // 2, _paeth(a, b, c))[flt]) % 256
        for i in range(0, stride, channels):
            pixels.extend(line[i : i + 3])
        prev = line
    return bytes(pixels)


def run_qa(binary, report_path=None, keep_dir=None, only_sections=None):
    require(RIG_GLB.is_file(), f"missing fixture {RIG_GLB}")
    rig_sha_before = sha256_file(RIG_GLB)

    calls = []
    checks = {}
    failures = {}
    t_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="meshyni-p4-qa-") as tmp:
        d = Path(tmp)

        def call(*args, ok=True, timeout=60):
            sargs = [str(a) for a in args]
            t0 = time.monotonic()
            proc = subprocess.run([str(binary), *sargs], cwd=d, text=True, capture_output=True, timeout=timeout)
            rec = {
                "args": [s.replace(str(d) + "/", "").replace(str(ROOT) + "/", "") for s in sargs],
                "returncode": proc.returncode,
                "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
            calls.append(rec)
            if ok is True:
                require(proc.returncode == 0, f"{sargs[0]} failed ({proc.returncode}): {proc.stderr[-600:]}")
            elif ok is False:
                require(proc.returncode > 0, f"{sargs[0]} unexpectedly succeeded: {proc.stdout[:300]}")
                require(bool(proc.stderr.strip() or proc.stdout.strip()), f"{sargs[0]} failed without diagnostic")
            return proc

        def inspect_scene(scene_path):
            r = call("inspect", scene_path)
            info = json.loads(r.stdout)
            require(info["units"] == "meters" and info["axes"] == "right-handed Y-up", "unexpected scene units/axes")
            return info

        def sec_drop():
            # 1. Default restitution 0.6 drop from y0=2.25, r=0.25, g=9.81
            out_default = d / "drop_default.json"
            rep = json.loads(call("sim-drop", out_default).stdout)
            inspect_scene(out_default)
            y0 = rep["initial_y_m"]
            r = rep["body_radius_m"]
            g = abs(rep["gravity_y_mps2"])
            dt = rep["dt_s"]
            traj = rep["trajectory"]
            require(len(traj) == rep["steps"] + 1, "trajectory length mismatch")
            t_impact_exact = math.sqrt(2.0 * (y0 - r) / g)
            max_y_err = 0.0
            max_vy_err = 0.0
            e_init = traj[0]["kinetic_energy_j"] + traj[0]["potential_energy_j"]
            max_energy_gain = 0.0
            pre_impact_steps = 0
            for row in traj:
                t = row["time_s"]
                require(abs(t - row["step"] * dt) < 1e-9, "trajectory time step mismatch")
                require(row["max_penetration_m"] <= 2e-3, f"drop penetration exceeded 2 mm: {row['max_penetration_m']}")
                e_tot = row["kinetic_energy_j"] + row["potential_energy_j"]
                max_energy_gain = max(max_energy_gain, e_tot - e_init)
                if t < t_impact_exact - 1e-6:
                    pre_impact_steps += 1
                    y_exact = y0 - 0.5 * g * t * t
                    vy_exact = -g * t
                    max_y_err = max(max_y_err, abs(row["y"] - y_exact))
                    max_vy_err = max(max_vy_err, abs(row["vy"] - vy_exact))
            require(pre_impact_steps >= 20, "too few free-fall steps before impact")
            require(max_y_err < 1e-7, f"free-fall y(t) error too large: {max_y_err}")
            require(max_vy_err < 1e-7, f"free-fall vy(t) error too large: {max_vy_err}")
            require(max_energy_gain < 1e-2, f"spurious energy increase during drop: {max_energy_gain}")

            ideal_bounce_h = (rep["restitution"] ** 2) * (y0 - r)
            bounce_rel_err = abs(rep["bounce_height_above_contact_m"] - ideal_bounce_h) / ideal_bounce_h
            require(bounce_rel_err <= 0.08, f"e=0.6 bounce height mismatch: got {rep['bounce_height_above_contact_m']} vs {ideal_bounce_h}")
            require(rep["max_penetration_m"] <= 2e-3, f"drop max penetration too high: {rep['max_penetration_m']}")

            # Verify exported scene sphere center matches final_y_m
            scene = json.loads(out_default.read_text())
            sphere_ys = []
            for mi, m in enumerate(scene["meshes"]):
                if len(m["vertices"]) > 12:  # sphere mesh, not 4-vertex ground plane
                    pts, _, _ = world_mesh_vertices(scene, mi)
                    sphere_ys.extend(p[1] for p in pts)
            require(sphere_ys, "missing sphere mesh in exported drop scene")
            sphere_center_y = 0.5 * (min(sphere_ys) + max(sphere_ys))
            require(abs(sphere_center_y - rep["final_y_m"]) < 1e-3, "exported sphere y disagrees with reported final_y_m")

            # 2. Inelastic drop (e=0.0) & nearly elastic drop (e=1.0)
            inelastic = json.loads(call("sim-drop", d / "drop_e0.json", 2.25, 120, 1.0 / 60.0, 8, 0.0).stdout)
            require(inelastic["bounce_height_above_contact_m"] <= 0.005, f"e=0 bounced too high: {inelastic['bounce_height_above_contact_m']}")
            require(abs(inelastic["final_y_m"] - 0.25) <= 2e-3, f"e=0 did not settle at radius height: {inelastic['final_y_m']}")
            require(inelastic["max_penetration_m"] <= 2e-3, "e=0 penetration bound failed")

            elastic = json.loads(call("sim-drop", d / "drop_e1.json", 2.25, 90, 1.0 / 60.0, 8, 1.0).stdout)
            require(abs(elastic["bounce_height_above_contact_m"] - 2.0) <= 0.08, f"e=1 bounce height err: {elastic['bounce_height_above_contact_m']}")
            require(elastic["max_penetration_m"] <= 2e-3, "e=1 penetration bound failed")

            return {
                "pre_impact_steps": pre_impact_steps,
                "freefall_max_y_err_m": max_y_err,
                "freefall_max_vy_err_mps": max_vy_err,
                "bounce_e06_height_m": rep["bounce_height_above_contact_m"],
                "bounce_e06_ideal_m": ideal_bounce_h,
                "bounce_e06_rel_err": bounce_rel_err,
                "bounce_e00_height_m": inelastic["bounce_height_above_contact_m"],
                "bounce_e10_height_m": elastic["bounce_height_above_contact_m"],
                "max_penetration_m": max(rep["max_penetration_m"], inelastic["max_penetration_m"], elastic["max_penetration_m"]),
            }

        def sec_collide():
            # Determinism & stability on 4-box rotated stack over 150 steps
            stack_a = d / "collide_stack_a.json"
            stack_b = d / "collide_stack_b.json"
            out_a = call("sim-collide", stack_a, 4, 150, 1.0 / 60.0, 6, "stack").stdout
            out_b = call("sim-collide", stack_b, 4, 150, 1.0 / 60.0, 6, "stack").stdout
            require(out_a == out_b, "sim-collide stdout not deterministic")
            require(sha256_file(stack_a) == sha256_file(stack_b), "sim-collide exported JSON not byte-identical")
            inspect_scene(stack_a)

            rep = json.loads(out_a)
            require(len(rep["bodies"]) == 4, "expected 4 dynamic bodies in stack")
            require(rep["max_penetration_m"] <= 5e-3, f"stack max penetration exceeded 5 mm: {rep['max_penetration_m']}")
            require(rep["final_penetration_m"] <= 2e-3, f"stack final penetration exceeded 2 mm: {rep['final_penetration_m']}")
            require(rep["max_lateral_drift_m"] <= 0.05, f"stack drifted excessively: {rep['max_lateral_drift_m']}")
            require(rep["max_linear_speed_mps"] <= 0.05, f"stack failed to settle: {rep['max_linear_speed_mps']}")

            ys = [b["position"][1] for b in rep["bodies"]]
            require(all(ys[i] + 0.78 < ys[i + 1] for i in range(3)), f"stacked boxes collapsed or passed through: {ys}")
            require(ys[0] >= 0.39, f"bottom box sank into ground: {ys[0]}")
            for b in rep["bodies"]:
                q = b["orientation"]
                require(abs(math.sqrt(sum(c * c for c in q)) - 1.0) < 1e-4, "non-unit quaternion in body summary")

            # Deterministic CPU render PPM parity on repeated collide runs
            ppm_a = d / "collide_a.ppm"
            ppm_b = d / "collide_b.ppm"
            call("render", stack_a, ppm_a, 128, 96)
            call("render", stack_b, ppm_b, 128, 96)
            pix_a = read_ppm(ppm_a, 128, 96)
            pix_b = read_ppm(ppm_b, 128, 96)
            require(pix_a == pix_b, "repeat PPM render of deterministic sim-collide not byte-identical")
            color_counts = Counter(zip(pix_a[0::3], pix_a[1::3], pix_a[2::3]))
            require(len(color_counts) >= 8, f"PPM render has too few distinct colors: {len(color_counts)}")
            non_bg_pixels = len(pix_a) // 3 - color_counts.most_common(1)[0][1]
            require(non_bg_pixels >= 500, f"PPM render has too few foreground pixels: {non_bg_pixels}")

            # Impact & ramp modes
            imp = json.loads(call("sim-collide", d / "collide_impact.json", 4, 120, 1.0 / 60.0, 6, "impact").stdout)
            inspect_scene(d / "collide_impact.json")
            require(imp["max_penetration_m"] <= 5e-3, f"impact penetration exceeded 5 mm: {imp['max_penetration_m']}")
            require(len(imp["bodies"]) == 4, "impact mode missing projectile/stack bodies")

            ramp = json.loads(call("sim-collide", d / "collide_ramp.json", 4, 120, 1.0 / 60.0, 6, "ramp").stdout)
            inspect_scene(d / "collide_ramp.json")
            require(ramp["max_penetration_m"] <= 2e-2, f"ramp mesh collision penetration too high: {ramp['max_penetration_m']}")
            require(any(b["position"][0] > -0.5 for b in ramp["bodies"]), "bodies failed to slide down ramp")

            return {
                "stack_json_sha256": sha256_file(stack_a),
                "stack_deterministic_json_and_ppm": True,
                "stack_max_penetration_m": rep["max_penetration_m"],
                "stack_final_penetration_m": rep["final_penetration_m"],
                "stack_max_lateral_drift_m": rep["max_lateral_drift_m"],
                "stack_max_speed_mps": rep["max_linear_speed_mps"],
                "impact_max_penetration_m": imp["max_penetration_m"],
                "ramp_max_penetration_m": ramp["max_penetration_m"],
            }

        def sec_cloth():
            # 1. Sphere drape (plus quasi-rest step=1 dt=1e-6 to measure independent rest edges)
            rest_sphere_p = d / "cloth_sphere_rest.json"
            call("sim-cloth", rest_sphere_p, "sphere", 1, 1e-6, 1)
            rest_pts, _, rest_idx = world_mesh_vertices(json.loads(rest_sphere_p.read_text()), 0)
            edges = mesh_edges(rest_idx)
            rest_lens = {e: dist3(rest_pts[e[0]], rest_pts[e[1]]) for e in edges}

            sphere_p = d / "cloth_sphere.json"
            sp_rep = json.loads(call("sim-cloth", sphere_p, "sphere", 90, 1.0 / 60.0, 8).stdout)
            inspect_scene(sphere_p)
            sp_scene = json.loads(sphere_p.read_text())
            sp_pts, _, sp_idx = world_mesh_vertices(sp_scene, 0)
            require(sp_idx == rest_idx, "cloth topology changed during sim")
            ratios = [dist3(sp_pts[u], sp_pts[v]) / rest_lens[(u, v)] for u, v in edges]
            ind_max_stretch = max(ratios)
            ind_min_ratio = min(ratios)
            require(ind_max_stretch <= 1.15, f"sphere cloth stretch exceeded 1.15: {ind_max_stretch}")
            require(ind_min_ratio >= 0.80, f"sphere cloth compressed below 0.80: {ind_min_ratio}")

            sc = sp_rep["collider_sphere"]["center"]
            sr = sp_rep["collider_sphere"]["radius"]
            clearances = [dist3(p, sc) - sr for p in sp_pts]
            ind_min_clear = min(clearances)
            ind_max_pen = max(0.0, -ind_min_clear)
            require(ind_max_pen <= 2e-3, f"independent sphere cloth penetration exceeded 2 mm: {ind_max_pen}")
            require(sp_rep["max_penetration_m"] <= 2e-3, f"reported sphere cloth penetration too high: {sp_rep['max_penetration_m']}")
            require(min(p[1] for p in sp_pts) < sc[1], "cloth failed to drape around sphere")

            # 2. Posed rig drape (Jump 0.9s)
            rest_rig_p = d / "cloth_rig_rest.json"
            call("sim-cloth", rest_rig_p, "rig", RIG_GLB, "Jump", 0.9, 1, 1e-6, 1)
            rr_pts, _, rr_idx = world_mesh_vertices(json.loads(rest_rig_p.read_text()), 0)
            rr_edges = mesh_edges(rr_idx)
            rr_lens = {e: dist3(rr_pts[e[0]], rr_pts[e[1]]) for e in rr_edges}

            rig_p = d / "cloth_rig.json"
            rig_rep = json.loads(call("sim-cloth", rig_p, "rig", RIG_GLB, "Jump", 0.9, 90, 1.0 / 60.0, 8).stdout)
            inspect_scene(rig_p)
            rig_scene = json.loads(rig_p.read_text())
            rig_pts, _, rig_idx = world_mesh_vertices(rig_scene, 0)
            require(rig_idx == rr_idx, "rig cloth topology altered")
            rig_ratios = [dist3(rig_pts[u], rig_pts[v]) / rr_lens[(u, v)] for u, v in rr_edges]
            rig_ind_stretch = max(rig_ratios)
            require(rig_ind_stretch <= 1.15, f"rig garment stretch exceeded 1.15: {rig_ind_stretch}")
            require(rig_rep["max_penetration_m"] <= 2e-3, f"rig garment penetration exceeded 2 mm: {rig_rep['max_penetration_m']}")
            require(rig_rep["min_clearance_m"] >= 0.0, f"rig garment negative clearance: {rig_rep['min_clearance_m']}")
            collider_indices = list(range(1, len(rig_scene["meshes"])))
            ind_rig_prox = min_unsigned_distance_to_scene_colliders(rig_pts, rig_scene, collider_indices)
            require(ind_rig_prox < 0.03, f"cloth never contacted posed rig (min dist {ind_rig_prox} m)")

            # 3. Soft-body drop + independent closed signed divergence volume check
            soft_p = d / "softbody.json"
            sb_rep = json.loads(call("sim-cloth", soft_p, "softbody", 90, 1.0 / 60.0, 8).stdout)
            inspect_scene(soft_p)
            sb_scene = json.loads(soft_p.read_text())
            sb_oracle = closed_mesh_oracle(sb_scene["meshes"][0], weld_tol=1e-7)
            require(sb_oracle["watertight_oriented"], "softbody exported surface mesh not closed/oriented")
            require(sb_oracle["degenerate_triangles"] == 0, "softbody has degenerate faces")
            ind_vol_ratio = sb_oracle["signed_volume_m3"] / sb_rep["rest_volume_m3"]
            require(0.95 <= ind_vol_ratio <= 1.05, f"softbody volume ratio out of [0.95, 1.05]: {ind_vol_ratio}")
            require(abs(ind_vol_ratio - sb_rep["volume_ratio"]) < 1e-4, "reported softbody volume_ratio disagrees with mesh oracle")
            require(sb_rep["max_penetration_m"] <= 2e-3, f"softbody penetration too high: {sb_rep['max_penetration_m']}")
            sb_pts, _, _ = world_mesh_vertices(sb_scene, 0)
            require(min(p[1] for p in sb_pts) >= -2e-3, "softbody fell through ground plane")

            return {
                "sphere_ind_min_clearance_m": ind_min_clear,
                "sphere_ind_max_penetration_m": ind_max_pen,
                "sphere_ind_max_edge_stretch": ind_max_stretch,
                "rig_reported_min_clearance_m": rig_rep["min_clearance_m"],
                "rig_reported_max_penetration_m": rig_rep["max_penetration_m"],
                "rig_ind_max_edge_stretch": rig_ind_stretch,
                "rig_ind_min_surface_dist_m": ind_rig_prox,
                "softbody_rest_volume_m3": sb_rep["rest_volume_m3"],
                "softbody_ind_volume_m3": sb_oracle["signed_volume_m3"],
                "softbody_ind_volume_ratio": ind_vol_ratio,
                "softbody_max_penetration_m": sb_rep["max_penetration_m"],
            }

        def sec_particles_fluid_fracture():
            # 1. Particle emitters: determinism, seed sensitivity, count conservation
            pa = d / "particles_42a.json"
            pb = d / "particles_42b.json"
            pc = d / "particles_43.json"
            ra_txt = call("sim-particles", pa, 45, 1.0 / 60.0, 42, 200, "disk").stdout
            rb_txt = call("sim-particles", pb, 45, 1.0 / 60.0, 42, 200, "disk").stdout
            rc_txt = call("sim-particles", pc, 45, 1.0 / 60.0, 43, 200, "disk").stdout
            require(ra_txt == rb_txt and sha256_file(pa) == sha256_file(pb), "particle emitter seed 42 not deterministic")
            ra = json.loads(ra_txt)
            rc = json.loads(rc_txt)
            require(ra["active_positions"] != rc["active_positions"], "different particle seeds yielded identical positions")
            inspect_scene(pa)

            for etype in ("point", "disk", "mesh"):
                ep = d / f"particles_{etype}.json"
                er = json.loads(call("sim-particles", ep, 40, 1.0 / 60.0, 77, 150, etype).stdout)
                inspect_scene(ep)
                require(er["conserved"], f"particle count not conserved for {etype}")
                require(er["dropped_on_capacity"] == 0, f"unexpected dropped particles for {etype}")
                require(
                    er["active_count"] + er["total_culled"] + er["dropped_on_capacity"] == er["total_emitted"],
                    f"particle accounting mismatch for {etype}",
                )
                require(
                    all(all(math.isfinite(c) for c in p) for p in er["active_positions"]),
                    f"nonfinite particle positions for {etype}",
                )

            # 2. PBF Fluid: dam-break containment & density error + cloth-coupled mode
            fl_p = d / "fluid_dambreak.json"
            fl = json.loads(call("sim-fluid", fl_p, "dambreak", 60, 1.0 / 60.0, 2).stdout)
            inspect_scene(fl_p)
            require(fl["count_conserved"] and fl["particle_count"] == fl["initial_particle_count"] > 0, "fluid count lost")
            require(fl["contained"], "fluid escaped container")
            for k in range(3):
                require(fl["min_particle_pos"][k] >= fl["container_min"][k] - 5e-3, "fluid min outside container")
                require(fl["max_particle_pos"][k] <= fl["container_max"][k] + 5e-3, "fluid max outside container")
            require(fl["max_boundary_penetration_m"] <= 5e-3, f"fluid boundary penetration high: {fl['max_boundary_penetration_m']}")
            require(fl["avg_density_error"] <= 0.05, f"fluid avg compression density error > 5%: {fl['avg_density_error']}")
            require(fl["max_density_error"] <= 0.15, f"fluid max compression density error > 15%: {fl['max_density_error']}")
            require(fl["max_particle_pos"][0] > 0.25, "dam-break fluid did not spread in +X")

            # Independent check directly against exported fluid particle nodes
            fl_scene = json.loads(fl_p.read_text())
            fl_nodes = [n for n in fl_scene["nodes"] if n["name"].startswith("particle_")]
            require(len(fl_nodes) == fl["particle_count"], "exported fluid node count mismatch")
            for n in fl_nodes:
                pos_xyz = (n["local"][12], n["local"][13], n["local"][14])
                for k in range(3):
                    require(
                        fl["container_min"][k] - 5e-3 <= pos_xyz[k] <= fl["container_max"][k] + 5e-3,
                        f"exported fluid node {n['name']} escaped container: {pos_xyz}",
                    )

            fc_p = d / "fluid_coupled.json"
            fc = json.loads(call("sim-fluid", fc_p, "cloth-coupled", 50, 1.0 / 60.0, 2).stdout)
            inspect_scene(fc_p)
            require(fc["count_conserved"] and fc["contained"], "cloth-coupled fluid count/containment failed")
            require(fc["wetted_triangles"] > 0 and fc["reflected_particles"] > 0, "cloth-fluid coupling showed zero contact")
            require(norm3(fc["net_cloth_drag_impulse"]) > 0.0 or norm3(fc["net_cloth_contact_impulse"]) > 0.0, "zero hydrodynamic impulse")

            # 3. Fracture + dust: below-threshold intact vs above-threshold watertight conservation
            below = json.loads(call("sim-fracture", d / "fracture_below.json", 5.0, 8, 42, 12, 1.0 / 60.0).stdout)
            require(not below["fractured"] and below["fragment_count"] == 1 and below["dust_count"] == 0, "below-threshold fractured unexpectedly")
            require(below["volume_error_rel"] < 1e-4, "below-threshold volume mismatch")

            frac_a = d / "fracture_a.json"
            frac_b = d / "fracture_b.json"
            fa_txt = call("sim-fracture", frac_a, 25.0, 8, 42, 24, 1.0 / 60.0).stdout
            fb_txt = call("sim-fracture", frac_b, 25.0, 8, 42, 24, 1.0 / 60.0).stdout
            require(fa_txt == fb_txt and sha256_file(frac_a) == sha256_file(frac_b), "fracture not deterministic")
            inspect_scene(frac_a)

            fa = json.loads(fa_txt)
            require(fa["fractured"] and 2 <= fa["fragment_count"] <= 8, f"unexpected shard count: {fa['fragment_count']}")
            require(fa["all_watertight"] and fa["dust_count"] > 0, "fracture shards not watertight or missing dust")
            require(fa["volume_error_rel"] < 1e-4 and fa["mass_error_rel"] < 1e-4, "reported fracture conservation error")

            # Independent closed-mesh & volume sum oracle on every exported shard mesh
            f_scene = json.loads(frac_a.read_text())
            require(len(fa["shard_mesh_indices"]) == fa["fragment_count"], "shard mesh index count mismatch")
            ind_shard_vols = []
            for mi in fa["shard_mesh_indices"]:
                sh_oracle = closed_mesh_oracle(f_scene["meshes"][mi], weld_tol=1e-6)
                require(sh_oracle["watertight_oriented"], f"shard mesh {mi} failed independent watertight check")
                require(sh_oracle["signed_volume_m3"] > 0.0, f"shard mesh {mi} non-positive volume")
                ind_shard_vols.append(sh_oracle["signed_volume_m3"])
            ind_vol_sum = sum(ind_shard_vols)
            ind_vol_rel_err = abs(ind_vol_sum - fa["initial_volume_m3"]) / fa["initial_volume_m3"]
            require(ind_vol_rel_err < 1e-4, f"independent shard volume sum mismatch: {ind_vol_rel_err}")

            return {
                "particles_deterministic": True,
                "particles_active_count_disk": ra["active_count"],
                "fluid_particle_count": fl["particle_count"],
                "fluid_avg_density_error": fl["avg_density_error"],
                "fluid_max_density_error": fl["max_density_error"],
                "fluid_max_boundary_pen_m": fl["max_boundary_penetration_m"],
                "fluid_coupled_wetted_tris": fc["wetted_triangles"],
                "fluid_coupled_reflected": fc["reflected_particles"],
                "fracture_fragment_count": fa["fragment_count"],
                "fracture_dust_count": fa["dust_count"],
                "fracture_ind_volume_rel_err": ind_vol_rel_err,
                "fracture_mass_rel_err": fa["mass_error_rel"],
            }

        def sec_cuda_parity():
            doc = call("gpu-doctor").stdout
            cpu_only = json.loads(call("sim-cuda-check", "cpu", 1024, 20, 1.0 / 60.0).stdout)
            require(cpu_only["cpu_ran"] and not cpu_only["cuda_ran"], "cpu mode ran cuda unexpectedly")
            require("cpu" in cpu_only["backend_cpu"].lower(), "cpu backend label missing")

            parity_proc = call("sim-cuda-check", "parity", 1024, 20, 1.0 / 60.0, ok=None)
            cuda_proc = call("sim-cuda-check", "cuda", 1024, 20, 1.0 / 60.0, ok=None)

            if parity_proc.returncode == 0:
                require(cuda_proc.returncode == 0, "parity succeeded but cuda-only mode failed")
                par = json.loads(parity_proc.stdout)
                cu = json.loads(cuda_proc.stdout)
                require(par["cpu_ran"] and par["cuda_ran"], "parity did not run both backends")
                require(cu["cuda_ran"] and not cu["cpu_ran"], "cuda-only mode ran cpu unexpectedly")
                for b_str in (par["backend_cuda"], cu["backend_cuda"]):
                    require("cuda" in b_str.lower() and "cpu" not in b_str.lower(), f"suspicious CUDA backend string: {b_str}")
                require(par["pos_max_abs_error"] <= 1e-4, f"CUDA pos max abs error too high: {par['pos_max_abs_error']}")
                require(par["pos_rel_l2"] <= 1e-4, f"CUDA pos rel L2 too high: {par['pos_rel_l2']}")
                require(par["vel_max_abs_error"] <= 1e-4, f"CUDA vel max abs error too high: {par['vel_max_abs_error']}")
                require(par["vel_rel_l2"] <= 1e-4, f"CUDA vel rel L2 too high: {par['vel_rel_l2']}")
                require(par["gpu_alloc_bytes"] > 0, "expected nonzero GPU allocation")
                require(par["vram_free_after_bytes"] >= 512 * 1024 * 1024, "GPU VRAM headroom < 512 MiB")
                return {
                    "status": "PASS",
                    "gpu_doctor": doc.strip(),
                    "backend_cuda": par["backend_cuda"],
                    "particle_count": par["particle_count"],
                    "constraint_count": par["constraint_count"],
                    "pos_max_abs_error": par["pos_max_abs_error"],
                    "pos_rel_l2": par["pos_rel_l2"],
                    "vel_max_abs_error": par["vel_max_abs_error"],
                    "vel_rel_l2": par["vel_rel_l2"],
                    "cpu_compute_s": par["cpu_compute_seconds"],
                    "cuda_compute_s": par["cuda_compute_seconds"],
                    "gpu_alloc_bytes": par["gpu_alloc_bytes"],
                    "vram_free_after_mib": round(par["vram_free_after_bytes"] / (1024 * 1024), 1),
                }
            else:
                # Verify zero silent fallback to CPU when GPU is requested or unavailable.
                require(parity_proc.returncode > 0 and cuda_proc.returncode > 0, "GPU failure did not exit non-zero")
                diag = (cuda_proc.stderr + " " + cuda_proc.stdout).lower()
                require("cuda" in diag or "ptx" in diag or "gpu" in diag, f"CUDA refusal lacked diagnostic: {diag}")
                return {"status": "SKIP_UNAVAILABLE", "reason": (cuda_proc.stderr or cuda_proc.stdout).strip()}

        def sec_negative_and_safety():
            invalid_cases = [
                ("sim-drop", d / "bad_dt0.json", 2.0, 10, 0, 4, 0.5),
                ("sim-drop", d / "bad_dtneg.json", 2.0, 10, -0.016, 4, 0.5),
                ("sim-drop", d / "bad_dt_nan.json", 2.0, 10, "nan", 4, 0.5),
                ("sim-drop", d / "bad_sub0.json", 2.0, 10, 0.016, 0, 0.5),
                ("sim-drop", d / "bad_rest.json", 2.0, 10, 0.016, 4, 1.5),
                ("sim-drop", d / "bad_y0.json", -1.0, 10, 0.016, 4, 0.5),
                ("sim-drop", d / "bad_budget.json", 2.0, 99999, 0.016, 4, 0.5),
                ("sim-collide", d / "bad_mode.json", 4, 30, 0.016, 4, "bogus"),
                ("sim-collide", d / "bad_boxes.json", 999, 30, 0.016, 4, "stack"),
                ("sim-cloth", d / "bad_cloth_sub.json", "sphere", 10, 0.016, -2),
                ("sim-cloth", d / "bad_cloth_dt.json", "sphere", 10, -0.016, 4),
                ("sim-cloth", d / "bad_rig_missing.json", "rig", d / "missing.glb", "Jump", 0.5, 10, 0.016, 4),
                ("sim-cloth", d / "bad_rig_clip.json", "rig", RIG_GLB, "NoSuchClip", 0.5, 10, 0.016, 4),
                ("sim-particles", d / "bad_emit_budget.json", 10, 0.016, 1, 999999, "disk"),
                ("sim-particles", d / "bad_emit_type.json", 10, 0.016, 1, 10, "cone"),
                ("sim-fluid", d / "bad_fluid_mode.json", "ocean", 10, 0.016, 2),
                ("sim-fluid", d / "bad_fluid_dt.json", "dambreak", 10, "inf", 2),
                ("sim-fracture", d / "bad_frac_cap.json", 25.0, 999, 1, 10, 0.016),
                ("sim-fracture", d / "bad_frac_imp.json", -5.0, 4, 1, 10, 0.016),
                ("sim-cuda-check", "bogus_backend", 128, 5, 0.016),
            ]
            for args in invalid_cases:
                call(*args, ok=False)
                if len(args) >= 2 and isinstance(args[1], Path):
                    require(not args[1].exists(), f"rejected command created output file {args[1].name}")

            # Sentinel overwrite protection across all scene-writing commands + trace
            sentinel_bytes = b"MESHYNI_PROTECTED_SENTINEL_V070"
            sentinel_sha = hashlib.sha256(sentinel_bytes).hexdigest()
            overwrite_cmds = [
                ("sim-drop",),
                ("sim-collide",),
                ("sim-cloth",),
                ("sim-particles",),
                ("sim-fluid",),
                ("sim-fracture",),
            ]
            rejected_overwrites = 0
            for idx, base_args in enumerate(overwrite_cmds):
                sp = d / f"sentinel_{idx}.json"
                sp.write_bytes(sentinel_bytes)
                call(*base_args, sp, ok=False)
                require(sha256_file(sp) == sentinel_sha, f"{base_args[0]} overwrote existing output!")
                rejected_overwrites += 1

            # Also verify trace refuses invalid dimensions & existing output
            src_scene = d / "drop_default.json"
            if not src_scene.exists():
                call("sim-drop", src_scene)
            bad_png = d / "bad_dim.png"
            call("trace", src_scene, bad_png, 0, 128, 4, 2, "cpu", ok=False)
            require(not bad_png.exists(), "trace created output for 0 width")
            broken_json = d / "broken.json"
            broken_json.write_text("{broken")
            bad_broken_png = d / "bad_broken.png"
            call("trace", broken_json, bad_broken_png, 64, 64, 2, 1, "cpu", ok=False)
            require(not bad_broken_png.exists(), "trace created output for malformed JSON")
            bad_missing_png = d / "bad_missing.png"
            call("trace", d / "missing_scene.json", bad_missing_png, 64, 64, 2, 1, "cpu", ok=False)
            require(not bad_missing_png.exists(), "trace created output for missing JSON")
            sentinel_png = d / "sentinel.png"
            sentinel_png.write_bytes(sentinel_bytes)
            call("trace", src_scene, sentinel_png, 64, 64, 2, 1, "cpu", ok=False)
            require(sha256_file(sentinel_png) == sentinel_sha, "trace overwrote existing PNG")
            rejected_overwrites += 1

            require(sha256_file(RIG_GLB) == rig_sha_before, "source beacon_bot.glb was modified")
            return {
                "invalid_input_rejections": len(invalid_cases) + 3,
                "existing_output_overwrite_rejections": rejected_overwrites,
                "source_assets_unchanged": True,
            }

        def sec_visual_proof():
            # Use CUDA trace if CUDA parity/diagnostic works, otherwise CPU; also verify CPU repeat determinism.
            cuda_ok = call("sim-cuda-check", "cuda", 64, 2, 1.0 / 60.0, ok=None).returncode == 0
            render_backend = "cuda" if cuda_ok else "cpu"

            # Ensure source scenes exist even if --only visual_proof was invoked
            if not (d / "drop_default.json").exists():
                call("sim-drop", d / "drop_default.json")
            if not (d / "collide_stack_a.json").exists():
                call("sim-collide", d / "collide_stack_a.json", 4, 150, 1.0 / 60.0, 6, "stack")
            if not (d / "cloth_sphere.json").exists():
                call("sim-cloth", d / "cloth_sphere.json", "sphere", 90, 1.0 / 60.0, 8)
            if not (d / "cloth_rig.json").exists():
                call("sim-cloth", d / "cloth_rig.json", "rig", RIG_GLB, "Jump", 0.9, 90, 1.0 / 60.0, 8)
            if not (d / "fluid_coupled.json").exists():
                call("sim-fluid", d / "fluid_coupled.json", "cloth-coupled", 50, 1.0 / 60.0, 2)
            if not (d / "fracture_a.json").exists():
                call("sim-fracture", d / "fracture_a.json", 25.0, 8, 42, 24, 1.0 / 60.0)

            targets = [
                ("drop_final.png", d / "drop_default.json"),
                ("collide_stack.png", d / "collide_stack_a.json"),
                ("cloth_sphere.png", d / "cloth_sphere.json"),
                ("cloth_rig.png", d / "cloth_rig.json"),
                ("fluid_coupled.png", d / "fluid_coupled.json"),
                ("fracture_shards.png", d / "fracture_a.json"),
            ]
            rendered = {}
            for png_name, scene_path in targets:
                out_png = d / png_name
                tproc = call("trace", scene_path, out_png, RENDER_W, RENDER_H, RENDER_SPP, RENDER_BOUNCES, render_backend)
                t_out = tproc.stdout.lower()
                if render_backend == "cuda":
                    require("cuda" in t_out and "cpu" not in t_out, f"CUDA trace fell back or omitted backend: {tproc.stdout}")
                else:
                    require("cpu" in t_out, f"CPU trace omitted backend: {tproc.stdout}")
                rgb = read_png(out_png, RENDER_W, RENDER_H)
                unique_colors = len(set(zip(rgb[0::3], rgb[1::3], rgb[2::3])))
                require(unique_colors > 30, f"rendered proof {png_name} appears blank/uniform ({unique_colors} colors)")
                rendered[png_name] = {"sha256": sha256_file(out_png), "unique_colors": unique_colors, "backend": render_backend}

            # Trace determinism check on CPU
            det1 = d / "trace_det1.png"
            det2 = d / "trace_det2.png"
            call("trace", d / "collide_stack_a.json", det1, 96, 72, 4, 2, "cpu")
            call("trace", d / "collide_stack_a.json", det2, 96, 72, 4, 2, "cpu")
            require(read_png(det1, 96, 72) == read_png(det2, 96, 72), "CPU trace repeat pixels not identical")
            require(sha256_file(det1) == sha256_file(det2), "CPU trace repeat PNG bytes not identical")

            return {
                "dimensions": [RENDER_W, RENDER_H],
                "samples": RENDER_SPP,
                "bounces": RENDER_BOUNCES,
                "trace_backend": render_backend,
                "trace_cpu_determinism": True,
                "images": rendered,
            }

        sections = {
            "drop": sec_drop,
            "collide": sec_collide,
            "cloth": sec_cloth,
            "particles_fluid_fracture": sec_particles_fluid_fracture,
            "cuda_parity": sec_cuda_parity,
            "negative_and_safety": sec_negative_and_safety,
            "visual_proof": sec_visual_proof,
        }
        for name in only_sections or sections:
            try:
                checks[name] = sections[name]()
            except (AssertionError, KeyError, IndexError, ValueError, ZeroDivisionError, OSError, struct.error, zlib.error, subprocess.SubprocessError) as exc:
                failures[name] = str(exc)

        require(sha256_file(RIG_GLB) == rig_sha_before, "beacon_bot.glb modified during verification")

        summary = {
            "status": "FAIL" if failures else "PASS",
            "exercised_cli_calls": len(calls),
            "wall_seconds": round(time.monotonic() - t_start, 4),
            "checks": checks,
            "failures": failures,
            "commands": calls,
            "scope": "Phase 4 independent black-box CLI QA on fixed-timestep rigid, cloth/softbody, particles/PBF fluid, fracture, CUDA/CPU parity, safety rejections, and bounded renders.",
        }
        if resource and sys.platform.startswith("linux"):
            summary["max_single_cli_child_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

        if keep_dir and not failures:
            keep_dir.mkdir(parents=True, exist_ok=False)
            for fname in (
                "drop_default.json",
                "collide_stack_a.json",
                "cloth_sphere.json",
                "cloth_rig.json",
                "softbody.json",
                "fluid_coupled.json",
                "fracture_a.json",
                "drop_final.png",
                "collide_stack.png",
                "cloth_sphere.png",
                "cloth_rig.png",
                "fluid_coupled.png",
                "fracture_shards.png",
            ):
                src = d / fname
                if src.exists():
                    shutil.copy2(src, keep_dir / fname)
            if not report_path:
                (keep_dir / "p4-qa-report.json").write_text(json.dumps(summary, indent=2) + "\n")

        if report_path:
            with report_path.open("x") as f:
                json.dump(summary, f, indent=2)
                f.write("\n")

        print(json.dumps({k: v for k, v in summary.items() if k != "commands"}, indent=2))
        return not failures


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("binary", type=Path)
    pa.add_argument("--report", type=Path, help="new JSON path; never overwrite")
    pa.add_argument("--keep", type=Path, help="new directory to preserve verified scenes, PNGs, and p4-qa-report.json")
    pa.add_argument(
        "--only",
        action="append",
        choices=("drop", "collide", "cloth", "particles_fluid_fracture", "cuda_parity", "negative_and_safety", "visual_proof"),
    )
    args = pa.parse_args()
    try:
        ok = run_qa(args.binary.resolve(strict=True), args.report, args.keep, args.only)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
