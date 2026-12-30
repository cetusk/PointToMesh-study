#!/usr/bin/env python3
"""Phase 39 Head-to-Head Benchmark & 4-Pillar Ablation Suite:
SV-VER (Spatially-Varying Viscous Envelope Reconstruction) vs
Baseline OD-GWN, Phase 37 Uniform Viscous, and Phase 38 Auto-Brush Painter."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / ("p2m_sota_runner.exe" if os.name == "nt" else "p2m_sota_runner")
OUT_JSON = ROOT / "docs" / "phase39_sv_ver_benchmark.json"
OUT_MD = ROOT / "docs" / "phase39_sv_ver_benchmark.md"


def write_ply_xyz(path: Path, pts: np.ndarray) -> None:
    pts = np.asarray(pts, dtype=np.float64)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def load_obj(path: Path):
    verts, tris = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def sample_mesh(verts: np.ndarray, tris: np.ndarray, n: int = 10000, seed: int = 42) -> np.ndarray:
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot = areas.sum()
    if tot <= 1e-18:
        return verts
    idx = rng.choice(len(tris), size=n, p=areas / tot)
    r1 = np.sqrt(rng.random(n))[:, None]
    r2 = rng.random(n)[:, None]
    return (1.0 - r1) * v0[idx] + r1 * (1.0 - r2) * v1[idx] + r1 * r2 * v2[idx]


def chamfer_rms_p95(a: np.ndarray, b: np.ndarray):
    if len(a) == 0 or len(b) == 0:
        return float("inf"), float("inf"), float("inf")
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    cd = 0.5 * (float(da.mean()) + float(db.mean()))
    rms = float(np.sqrt(0.5 * (np.mean(da ** 2) + np.mean(db ** 2))))
    p95 = float(max(np.percentile(da, 95), np.percentile(db, 95)))
    return cd, rms, p95


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cli(args):
    proc = subprocess.run([str(BIN)] + args, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed: {args}\n{proc.stderr}\n{proc.stdout}")
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON output: {proc.stdout}")


def fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    th = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], axis=1)


def sample_cube(n: int, rng) -> np.ndarray:
    pts = []
    per = n // 6
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            u = rng.uniform(-1.0, 1.0, per)
            v = rng.uniform(-1.0, 1.0, per)
            c = np.full(per, sgn)
            arr = [None, None, None]
            arr[axis] = c
            rem = [a for a in range(3) if a != axis]
            arr[rem[0]] = u
            arr[rem[1]] = v
            pts.append(np.stack(arr, axis=1))
    return np.concatenate(pts, axis=0)


def main():
    if not BIN.exists():
        print(f"Missing binary: {BIN}", file=sys.stderr)
        sys.exit(1)

    results = []
    ablations = []
    det_checks = []

    with tempfile.TemporaryDirectory(prefix="p2m_p39_") as td:
        tmp = Path(td)
        rng = np.random.default_rng(39)

        # Build 7 diverse benchmark shapes
        gt_sph = fib_sphere(12000)

        # 1. 32-deg Circular Polar Hole Sphere
        holed32 = gt_sph[gt_sph[:, 1] < math.cos(math.radians(32.0))]
        p_holed32 = tmp / "holed32.ply"
        write_ply_xyz(p_holed32, holed32)

        # 2. Non-circular L-shaped missing slot on sphere (tests Pillar 1 Biharmonic PDE!)
        in_arm1 = (gt_sph[:, 2] > 0.55) & (np.abs(gt_sph[:, 0]) < 0.22) & (gt_sph[:, 1] > -0.15) & (gt_sph[:, 1] < 0.65)
        in_arm2 = (gt_sph[:, 2] > 0.55) & (gt_sph[:, 0] > -0.22) & (gt_sph[:, 0] < 0.60) & (gt_sph[:, 1] > -0.15) & (gt_sph[:, 1] < 0.20)
        l_hole = gt_sph[~(in_arm1 | in_arm2)]
        p_lhole = tmp / "l_hole.ply"
        write_ply_xyz(p_lhole, l_hole)

        # 3. Mixed Defect: 30-deg top hole + clean equatorial ridges + noisy bottom cap
        u = fib_sphere(14000)
        phi = np.arccos(np.clip(u[:, 1], -1.0, 1.0))
        th = np.arctan2(u[:, 2], u[:, 0])
        rad = 1.0 + 0.14 * np.sin(6.0 * th) * np.sin(4.0 * phi)
        gt_mixed = u * rad[:, None]
        obs_mixed = gt_mixed[u[:, 1] < math.cos(math.radians(30.0))].copy()
        bot = obs_mixed[:, 1] < -0.55
        obs_mixed[bot] += rng.normal(0.0, 0.024, size=obs_mixed[bot].shape)
        p_mixed = tmp / "mixed.ply"
        write_ply_xyz(p_mixed, obs_mixed)

        # 4. Bumpy Ribbed Sphere (clean fine micro-relief — tests Pillar 2 Adaptive 2x!)
        p_bumpy = tmp / "bumpy.ply"
        write_ply_xyz(p_bumpy, gt_mixed)

        # 5. Noisy Sharp 90-deg Cube (0.6% Gaussian noise — tests Pillar 3 Anisotropic Tensor!)
        gt_cube = sample_cube(12000, rng)
        noisy_cube = gt_cube + rng.normal(0.0, 0.016, size=gt_cube.shape)
        p_ncube = tmp / "noisy_cube.ply"
        write_ply_xyz(p_ncube, noisy_cube)

        # 6. Heavy 1.2% Noisy Sphere
        noisy_sph = gt_sph + rng.normal(0.0, 0.024, size=gt_sph.shape)
        p_nsph = tmp / "noisy_sph.ply"
        write_ply_xyz(p_nsph, noisy_sph)

        # 7. Open Wavy Sheet (tests Pillar 4 Zero-Thickness Open-Sheet!)
        gx, gz = np.meshgrid(np.linspace(-1.0, 1.0, 85), np.linspace(-1.0, 1.0, 85))
        gy = 0.22 * np.sin(2.5 * gx) * np.cos(2.5 * gz) + 0.08 * np.cos(5.0 * gx)
        gt_sheet = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        p_sheet = tmp / "open_sheet.ply"
        write_ply_xyz(p_sheet, gt_sheet)

        cases = [
            ("holed_sphere_32deg", p_holed32, gt_sph, True),
            ("l_shaped_hole_sphere", p_lhole, gt_sph, False),
            ("mixed_hole_ridges_noise", p_mixed, gt_mixed, False),
            ("bumpy_ribbed_sphere", p_bumpy, gt_mixed, False),
            ("noisy_cube_90deg", p_ncube, gt_cube, False),
            ("noisy_sphere_1.2pct", p_nsph, gt_sph, False),
            ("open_wavy_sheet", p_sheet, gt_sheet, False),
        ]

        methods = [
            ("OD-GWN (N=48)", ["--res", "48", "--no-sor", "--no-cad-lock", "--no-analytic-csg", "--no-brep"]),
            ("Uniform Viscous (v=0.55)", ["--res", "48", "--no-sor", "--viscous", "--viscosity", "0.55"]),
            ("Auto-Brush (Phase 38)", ["--res", "48", "--no-sor", "--viscous-auto"]),
            ("SV-VER (4-Pillar, N=48->96)", ["--res", "48", "--no-sor", "--sv-ver"]),
        ]

        for cname, cpath, gt, calc_sag in cases:
            for mname, margs in methods:
                out = tmp / f"{cname}_{len(results)}.obj"
                j = run_cli(["--in", str(cpath)] + margs + ["--out", str(out)])
                v, t = load_obj(out)
                pts = sample_mesh(v, t, 10000)
                cd, rms, p95 = chamfer_rms_p95(pts, gt)
                note = ""
                if calc_sag:
                    rn = np.linalg.norm(pts, axis=1)
                    cap = pts[(pts[:, 1] / np.maximum(rn, 1e-9)) > math.cos(math.radians(28.0))]
                    sag = max(0.0, 1.0 - float(np.linalg.norm(cap, axis=1).min())) if len(cap) > 0 else 1.0
                    note = f"max_sag={sag:.3f}"
                elif j.get("sv_ver"):
                    if j.get("sv_zopen"):
                        note = f"ZeroThickOpen (N={j['sv_eff_N']})"
                    else:
                        b_pct = 100.0 * j["sv_bricks"] / max(1, j["sv_total_bricks"])
                        note = f"N_eff={j['sv_eff_N']}, bricks={b_pct:.1f}%, pde={j['sv_pde_ms']:.0f}ms"
                is_open_case = (cname == "open_wavy_sheet" and j.get("sv_zopen"))
                results.append({
                    "case": cname, "method": mname,
                    "tris": j["tris"], "ms": j["total_ms"],
                    "si": j["si"], "bnd_e": j["bnd_e"], "nme": j["nme"], "deg": j["deg"], "chi": j["chi"],
                    "cd": round(cd, 5), "rms": round(rms, 5), "p95": round(p95, 5),
                    "open_ok": is_open_case, "note": note,
                })

        # 4-Pillar Targeted Ablations (showing exact gain of Pillars 2, 3, and 4!)
        ab_specs = [
            ("Pillar 2 (Adaptive 2x Bricks)", "bumpy_ribbed_sphere", p_bumpy, gt_mixed,
             "No Adapt (N=48)", ["--res", "48", "--no-sor", "--sv-ver-no-adapt"],
             "Full SV-VER (N=48->96)", ["--res", "48", "--no-sor", "--sv-ver"]),
            ("Pillar 3 (Anisotropic Crease)", "noisy_cube_90deg", p_ncube, gt_cube,
             "Isotropic Diffusion", ["--res", "48", "--no-sor", "--sv-ver-no-aniso"],
             "Anisotropic Tensor", ["--res", "48", "--no-sor", "--sv-ver"]),
            ("Pillar 4 (Zero-Thick Open)", "open_wavy_sheet", p_sheet, gt_sheet,
             "Double-Walled Wafer", ["--res", "48", "--no-sor", "--sv-ver-no-zopen"],
             "Zero-Thickness Sheet", ["--res", "48", "--no-sor", "--sv-ver"]),
        ]
        for pname, cname, cpath, gt, off_lbl, off_args, on_lbl, on_args in ab_specs:
            o_off, o_on = tmp / f"ab_off_{len(ablations)}.obj", tmp / f"ab_on_{len(ablations)}.obj"
            j_off = run_cli(["--in", str(cpath)] + off_args + ["--out", str(o_off)])
            j_on = run_cli(["--in", str(cpath)] + on_args + ["--out", str(o_on)])
            cd_off, rms_off, p95_off = chamfer_rms_p95(sample_mesh(*load_obj(o_off), 10000), gt)
            cd_on, rms_on, p95_on = chamfer_rms_p95(sample_mesh(*load_obj(o_on), 10000), gt)
            gain_cd = (1.0 - cd_on / max(cd_off, 1e-9)) * 100.0
            gain_p95 = (1.0 - p95_on / max(p95_off, 1e-9)) * 100.0
            ablations.append({
                "pillar": pname, "case": cname,
                "off_label": off_lbl, "off_cd": round(cd_off, 5), "off_p95": round(p95_off, 5), "off_ms": j_off["total_ms"],
                "on_label": on_lbl, "on_cd": round(cd_on, 5), "on_p95": round(p95_on, 5), "on_ms": j_on["total_ms"],
                "cd_gain_pct": round(gain_cd, 1), "p95_gain_pct": round(gain_p95, 1),
                "si_on": j_on["si"], "nme_on": j_on["nme"], "deg_on": j_on["deg"],
            })

        # 2x SHA-256 Bit-Identical Determinism across SV-VER modes
        for label, cpath in [
            ("sv_ver_l_hole", p_lhole),
            ("sv_ver_mixed", p_mixed),
            ("sv_ver_noisy_cube", p_ncube),
            ("sv_ver_open_sheet", p_sheet),
        ]:
            o1, o2 = tmp / f"d1_{label}.obj", tmp / f"d2_{label}.obj"
            run_cli(["--in", str(cpath), "--res", "48", "--no-sor", "--sv-ver", "--out", str(o1)])
            run_cli(["--in", str(cpath), "--res", "48", "--no-sor", "--sv-ver", "--out", str(o2)])
            h1, h2 = sha256_file(o1), sha256_file(o2)
            det_checks.append({"case": label, "match": (h1 == h2), "sha256": h1[:16]})

    all_zero_defect = all(
        r["si"] == 0 and r["nme"] == 0 and r["deg"] == 0 and (r["open_ok"] or r["bnd_e"] == 0)
        for r in results
    )
    all_det = all(d["match"] for d in det_checks)

    payload = {
        "results": results,
        "ablations": ablations,
        "determinism": det_checks,
        "all_zero_defect": all_zero_defect,
        "all_deterministic": all_det,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Phase 39: SV-VER (Spatially-Varying Viscous Envelope Reconstruction) Head-to-Head Benchmark",
        "",
        "## 1. 4-Method Comparison across 7 Benchmark Shapes",
        "| Case | Method | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['case']}` | {r['method']} | {r['tris']:,} | {r['ms']:.1f} | {r['si']} | {r['bnd_e']} | {r['nme']} | {r['deg']} | {r['chi']} | {r['cd']:.5f} | {r['rms']:.5f} | {r['p95']:.5f} | {r['note']} |"
        )
    lines.extend([
        "",
        "## 2. Targeted 4-Pillar Ablation Study",
        "| Pillar | Case | Off (CD / P95) | On (CD / P95) | CD Gain | P95 Gain | Audit |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for a in ablations:
        lines.append(
            f"| {a['pillar']} | `{a['case']}` | {a['off_cd']:.5f} / {a['off_p95']:.5f} | {a['on_cd']:.5f} / {a['on_p95']:.5f} | **{a['cd_gain_pct']:+.1f}%** | **{a['p95_gain_pct']:+.1f}%** | SI={a['si_on']}, NME={a['nme_on']}, Deg={a['deg_on']} |"
        )
    lines.extend(["", "## 3. 2x SHA-256 Bit-Identical Determinism"])
    for d in det_checks:
        lines.append(f"- `{d['case']}`: **{'MATCH' if d['match'] else 'MISMATCH'}** (`{d['sha256']}...`)")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(OUT_MD.read_text(encoding="utf-8"))
    if not all_zero_defect or not all_det:
        print("FAILED PHASE 39 GATES!", file=sys.stderr)
        sys.exit(1)
    print("ALL PHASE 39 GATES PASSED: 100% ZERO-DEFECT & 100% 2x SHA-256 BIT-IDENTICAL!")


if __name__ == "__main__":
    main()
