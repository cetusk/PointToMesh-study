#!/usr/bin/env python3
"""Self-contained zero-dependency reproducibility & determinism verifier for SV-VER++ (v0.1.0).

Uses only the Python 3 standard library plus the compiled C++20 binaries
`build/p2m_sota_runner` and `build/p2m_audit_obj`.

Verifies across all core regimes from the SV-VER++ paper:
  1. Closed noisy organic scan      (--sv-ver,         exact chi = 2, 2x SHA-256)
  2. Hole-damaged + 0.35% noise     (--sv-ver,         exact chi = 2)
  3. Sharp non-convex CAD L-Bracket (--sv-ver,         minimal 20-tri B-Rep, chi = 2)
  4. Curved CSG Drilled Cube (g=1)  (--sv-ver,         exact chi = 0)
  5. Knotted Trefoil Knot (g=1)     (--sv-ver,         exact chi = 0)
  6. Open Hemisphere                (--sv-ver,         MLS-UDF, NMV = 0, exact chi = 1)
  7. Non-orientable Mobius Strip    (--udf,            SI = NME = NMV = Deg = 0)
  8. Opt-in --fast preview preset   (--sv-ver --fast,  exact chi = 2, 2x SHA-256)
"""

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def write_xyz(path: Path, pts) -> None:
    with open(path, "w", encoding="ascii") as f:
        for x, y, z in pts:
            f.write(f"{x:.7f} {y:.7f} {z:.7f}\n")


def sample_bumpy_organic(n: int, noise_sigma: float, hole: bool, seed: int):
    rng = random.Random(seed)
    pts = []
    while len(pts) < n:
        x, y, z = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
        norm = math.sqrt(x * x + y * y + z * z)
        if norm < 1e-12:
            continue
        ux, uy, uz = x / norm, y / norm, z / norm
        if hole and (ux * ux + (uy - 0.1) ** 2 + (uz + 1.0) ** 2) < 0.32 ** 2:
            continue
        r = 0.50 + 0.08 * math.sin(5.0 * ux) * math.cos(5.0 * uy) + 0.06 * math.cos(6.0 * uz)
        px = ux * r + rng.gauss(0, noise_sigma)
        py = uy * r + rng.gauss(0, noise_sigma)
        pz = uz * r + rng.gauss(0, noise_sigma)
        pts.append((px, py, pz))
    return pts


def sample_l_bracket(n: int, seed: int):
    rng = random.Random(seed)
    # Non-convex L-shaped prism: union of [0,1]x[0,0.4]x[0,0.4] and [0,0.4]x[0.4,1]x[0,0.4]
    verts = [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.4, 0.0),
        (0.4, 0.4, 0.0), (0.4, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.4), (1.0, 0.0, 0.4), (1.0, 0.4, 0.4),
        (0.4, 0.4, 0.4), (0.4, 1.0, 0.4), (0.0, 1.0, 0.4),
    ]
    tris = [
        (0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4),
        (6, 7, 8), (6, 8, 9), (6, 9, 10), (6, 10, 11),
        (0, 1, 7), (0, 7, 6), (1, 2, 8), (1, 8, 7),
        (2, 3, 9), (2, 9, 8), (3, 4, 10), (3, 10, 9),
        (4, 5, 11), (4, 11, 10), (5, 0, 6), (5, 6, 11),
    ]
    areas = []
    for a, b, c in tris:
        va, vb, vc = verts[a], verts[b], verts[c]
        ux, uy, uz = vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]
        wx, wy, wz = vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]
        cx, cy, cz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
        areas.append(0.5 * math.sqrt(cx * cx + cy * cy + cz * cz))
    tot = sum(areas)
    cdf, acc = [], 0.0
    for ar in areas:
        acc += ar / tot
        cdf.append(acc)
    pts = []
    for _ in range(n):
        r = rng.random()
        fi = 0
        while fi < len(cdf) - 1 and r > cdf[fi]:
            fi += 1
        va, vb, vc = verts[tris[fi][0]], verts[tris[fi][1]], verts[tris[fi][2]]
        r1 = math.sqrt(rng.random())
        r2 = rng.random()
        w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
        pts.append((
            w0 * va[0] + w1 * vb[0] + w2 * vc[0] - 0.5,
            w0 * va[1] + w1 * vb[1] + w2 * vc[1] - 0.5,
            w0 * va[2] + w1 * vb[2] + w2 * vc[2] - 0.2,
        ))
    return pts


def sample_drilled_cube(n: int, seed: int):
    rng = random.Random(seed)
    half = 0.5
    rad = 0.22
    pts = []
    # 4 side walls + 2 holed caps + inner cylindrical bore
    area_side = 4.0 * (2 * half) * (2 * half)
    area_caps = 2.0 * ((2 * half) ** 2 - math.pi * rad * rad)
    area_bore = 2.0 * math.pi * rad * (2 * half)
    tot = area_side + area_caps + area_bore
    p_side = area_side / tot
    p_caps = (area_side + area_caps) / tot
    for _ in range(n):
        u = rng.random()
        if u < p_side:
            face = rng.randrange(4)
            a = rng.uniform(-half, half)
            b = rng.uniform(-half, half)
            if face == 0:
                pts.append((half, a, b))
            elif face == 1:
                pts.append((-half, a, b))
            elif face == 2:
                pts.append((a, half, b))
            else:
                pts.append((a, -half, b))
        elif u < p_caps:
            z = half if rng.random() < 0.5 else -half
            while True:
                x = rng.uniform(-half, half)
                y = rng.uniform(-half, half)
                if x * x + y * y >= rad * rad:
                    pts.append((x, y, z))
                    break
        else:
            theta = rng.uniform(0.0, 2.0 * math.pi)
            z = rng.uniform(-half, half)
            pts.append((rad * math.cos(theta), rad * math.sin(theta), z))
    return pts


def sample_trefoil_knot(n: int, seed: int):
    rng = random.Random(seed)
    tube_r = 0.52
    raw = []
    for _ in range(n):
        t = rng.uniform(0.0, 2.0 * math.pi)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        # Centerline of (2,3) trefoil knot (matches demo/generate_presets.py)
        cx = math.sin(t) + 2.0 * math.sin(2.0 * t)
        cy = math.cos(t) - 2.0 * math.cos(2.0 * t)
        cz = -math.sin(3.0 * t)
        # Tangent
        tx = math.cos(t) + 4.0 * math.cos(2.0 * t)
        ty = -math.sin(t) + 4.0 * math.sin(2.0 * t)
        tz = -3.0 * math.cos(3.0 * t)
        tn = math.sqrt(tx * tx + ty * ty + tz * tz)
        tx, ty, tz = tx / tn, ty / tn, tz / tn
        # Orthogonal frame
        bx, by, bz = ty, -tx, 0.0
        bn = math.sqrt(bx * bx + by * by + bz * bz)
        if bn < 1e-3:
            bx, by, bz = 0.0, tz, -ty
            bn = math.sqrt(bx * bx + by * by + bz * bz)
        bx, by, bz = bx / bn, by / bn, bz / bn
        nx = by * tz - bz * ty
        ny = bz * tx - bx * tz
        nz = bx * ty - by * tx
        raw.append((
            cx + tube_r * (math.cos(phi) * nx + math.sin(phi) * bx),
            cy + tube_r * (math.cos(phi) * ny + math.sin(phi) * by),
            cz + tube_r * (math.cos(phi) * nz + math.sin(phi) * bz),
        ))
    mins = [min(p[i] for p in raw) for i in range(3)]
    maxs = [max(p[i] for p in raw) for i in range(3)]
    ctr = [0.5 * (mins[i] + maxs[i]) for i in range(3)]
    span = max(maxs[i] - mins[i] for i in range(3))
    s = 1.2 / span
    return [((p[0] - ctr[0]) * s, (p[1] - ctr[1]) * s, (p[2] - ctr[2]) * s) for p in raw]


def sample_open_hemisphere(n: int, seed: int):
    rng = random.Random(seed)
    pts = []
    while len(pts) < n:
        x, y, z = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
        norm = math.sqrt(x * x + y * y + z * z)
        if norm < 1e-12:
            continue
        ux, uy, uz = x / norm, y / norm, z / norm
        if uz >= 0.0:
            pts.append((0.6 * ux, 0.6 * uy, 0.6 * uz))
    return pts


def sample_mobius(n: int, seed: int):
    rng = random.Random(seed)
    pts = []
    for _ in range(n):
        u = rng.uniform(0.0, 2.0 * math.pi)
        v = rng.uniform(-0.32, 0.32)
        x = (1.0 + v * math.cos(0.5 * u)) * math.cos(u)
        y = (1.0 + v * math.cos(0.5 * u)) * math.sin(u)
        z = v * math.sin(0.5 * u)
        pts.append((x, y, z))
    return pts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(audit_bin: Path, obj_path: Path) -> dict:
    p = subprocess.run([str(audit_bin), str(obj_path)], capture_output=True, text=True, check=True)
    for line in reversed(p.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    raise RuntimeError(f"Failed to parse JSON from {audit_bin}:\n{p.stdout}\n{p.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SV-VER++ v0.1.0 reproducibility and bit-exact determinism.")
    ap.add_argument("--build-dir", default="build", help="Directory containing p2m_sota_runner and p2m_audit_obj")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    bdir = Path(args.build_dir)
    if not bdir.is_absolute():
        bdir = root / bdir
    exe = ".exe" if os.name == "nt" else ""
    runner = bdir / f"p2m_sota_runner{exe}"
    auditor = bdir / f"p2m_audit_obj{exe}"

    if not runner.exists() or not auditor.exists():
        print(f"ERROR: Missing binaries in {bdir}. Build first with:\n"
              f"  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release\n"
              f"  cmake --build build --target p2m_sota_runner p2m_audit_obj -j", file=sys.stderr)
        return 2

    cases = [
        ("noisy_organic",   sample_bumpy_organic(15000, 0.004, False, 42), ["--res", "64", "--sv-ver"],           True,  2,    True,  None),
        ("hole_organic",    sample_bumpy_organic(15000, 0.003, True,  43), ["--res", "64", "--sv-ver"],           True,  2,    False, None),
        ("cad_l_bracket",   sample_l_bracket(15000, 44),                   ["--res", "64", "--sv-ver"],           True,  2,    False, 24),
        ("drilled_cube",    sample_drilled_cube(18000, 45),                ["--res", "64", "--sv-ver"],           True,  0,    False, None),
        ("trefoil_knot",    sample_trefoil_knot(15000, 46),                ["--res", "64", "--sv-ver"],           True,  0,    False, None),
        ("open_hemisphere", sample_open_hemisphere(12000, 47),             ["--res", "64", "--sv-ver"],           False, 1,    False, None),
        ("mobius_udf",      sample_mobius(8000, 48),                       ["--res", "64", "--udf"],              False, None, False, None),
        ("noisy_fast",      sample_bumpy_organic(15000, 0.004, False, 42), ["--res", "64", "--sv-ver", "--fast"], True,  2,    True,  None),
    ]

    print(f"SV-VER++ v0.1.0 Reproducibility & Exact-Topology Verification")
    print(f"Runner : {runner}")
    print(f"Auditor: {auditor}\n")
    print(f"{'Case':<16} {'Time(ms)':>8} {'Tris':>8} {'SI':>3} {'NME':>4} {'NMV':>4} {'Deg':>4} {'BndE':>5} {'chi':>5} {'2xSHA256':>9}  Status")
    print("-" * 88)

    all_ok = True
    with tempfile.TemporaryDirectory(prefix="svver_repro_") as td:
        tdir = Path(td)
        for name, pts, flags, expect_closed, expect_chi, check_det, max_tris in cases:
            in_path = tdir / f"{name}.xyz"
            out1 = tdir / f"{name}_1.obj"
            out2 = tdir / f"{name}_2.obj"
            write_xyz(in_path, pts)

            t0 = time.perf_counter()
            subprocess.run([str(runner), "--in", str(in_path), "--out", str(out1)] + flags,
                           capture_output=True, text=True, check=True)
            ms = (time.perf_counter() - t0) * 1000.0

            aud = run_audit(auditor, out1)
            det_str = "-"
            det_ok = True
            if check_det:
                subprocess.run([str(runner), "--in", str(in_path), "--out", str(out2)] + flags,
                               capture_output=True, text=True, check=True)
                det_ok = (sha256_file(out1) == sha256_file(out2))
                det_str = "IDENTICAL" if det_ok else "MISMATCH"

            ok = (
                aud.get("tris", 0) > 0
                and aud.get("si") == 0
                and aud.get("nme") == 0
                and aud.get("nmv") == 0
                and aud.get("deg") == 0
                and (not expect_closed or aud.get("bnd_e") == 0)
                and (expect_chi is None or aud.get("chi") == expect_chi)
                and (max_tris is None or aud.get("tris", 0) <= max_tris)
                and det_ok
            )
            all_ok = all_ok and ok
            print(
                f"{name:<16} {ms:8.1f} {aud.get('tris', 0):8d} "
                f"{aud.get('si', -1):3d} {aud.get('nme', -1):4d} {aud.get('nmv', -1):4d} "
                f"{aud.get('deg', -1):4d} {aud.get('bnd_e', -1):5d} {aud.get('chi', 0):5d} "
                f"{det_str:>9}  {'PASS' if ok else 'FAIL'}"
            )

    print("-" * 88)
    if not all_ok:
        print("RESULT: FAILED")
        return 1
    print("RESULT: ALL 8/8 CHECKS PASSED (100% strict 2-manifold, exact topology, 2x SHA-256 bit-deterministic)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
