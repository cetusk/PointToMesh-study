#!/usr/bin/env python3
"""Phase 38 Benchmark & Verification Suite:
Autonomous Viscous Painter (--viscous-auto) vs Uniform Viscosity & Baseline OD-GWN.
Verifies automatic hole detection & bridging, noise leveling, clean relief thinning,
blank-canvas autonomous painting, SI=BndE=NME=Deg=0, and 2x SHA-256 determinism."""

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
OUT_JSON = ROOT / "docs" / "phase38_auto_painter_benchmark.json"
OUT_MD = ROOT / "docs" / "phase38_auto_painter_benchmark.md"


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


def sample_mesh(verts: np.ndarray, tris: np.ndarray, n: int = 8000, seed: int = 42) -> np.ndarray:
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


def main():
    if not BIN.exists():
        print(f"Missing binary: {BIN}", file=sys.stderr)
        sys.exit(1)

    results = []
    det_checks = []

    with tempfile.TemporaryDirectory(prefix="p2m_p38_") as td:
        tmp = Path(td)
        rng = np.random.default_rng(38)

        # 1. 32-deg Holed Sphere (autonomous hole detection + bridging without manual coordinates!)
        gt_sph = fib_sphere(10000)
        holed = gt_sph[gt_sph[:, 1] < math.cos(math.radians(32.0))]
        p_holed = tmp / "holed_sphere.ply"
        write_ply_xyz(p_holed, holed)

        def eval_holed(obj: Path):
            v, t = load_obj(obj)
            pts = sample_mesh(v, t, 8000)
            cd, rms, p95 = chamfer_rms_p95(pts, gt_sph)
            rn = np.linalg.norm(pts, axis=1)
            cap = pts[(pts[:, 1] / np.maximum(rn, 1e-9)) > math.cos(math.radians(28.0))]
            sag = max(0.0, 1.0 - float(np.linalg.norm(cap, axis=1).min())) if len(cap) > 0 else 1.0
            return cd, rms, p95, sag

        for label, extra in [
            ("Uniform Viscous v=0.55", ["--viscous", "--viscosity", "0.55"]),
            ("Autonomous Painter (--viscous-auto)", ["--viscous-auto"]),
            ("Autonomous From Blank (--viscous-auto --viscous-blank)", ["--viscous-auto", "--viscous-blank"]),
        ]:
            out = tmp / f"holed_{len(results)}.obj"
            j = run_cli(["--in", str(p_holed), "--res", "48", "--no-sor"] + extra + ["--out", str(out)])
            cd, rms, p95, sag = eval_holed(out)
            results.append({
                "case": "holed_sphere_32deg", "mode": label,
                "tris": j["tris"], "ms": j["total_ms"],
                "si": j["si"], "bnd_e": j["bnd_e"], "nme": j["nme"], "deg": j["deg"], "chi": j["chi"],
                "cd": round(cd, 5), "rms": round(rms, 5), "p95": round(p95, 5),
                "extra": f"max_sag={sag:.3f}, holes={j.get('auto_holes',0)}, strokes={j.get('viscous_strokes',0)}",
            })

        # 2. Mixed-Defect Bumpy Sphere: 30-deg top hole + clean equatorial ridges + noisy bottom cap!
        u = fib_sphere(12000)
        phi = np.arccos(np.clip(u[:, 1], -1.0, 1.0))
        th = np.arctan2(u[:, 2], u[:, 0])
        rad = 1.0 + 0.14 * np.sin(6.0 * th) * np.sin(4.0 * phi)
        gt_mixed = u * rad[:, None]
        obs_mixed = gt_mixed[u[:, 1] < math.cos(math.radians(30.0))].copy()
        bot_mask = obs_mixed[:, 1] < -0.55
        obs_mixed[bot_mask] += rng.normal(0.0, 0.025, size=obs_mixed[bot_mask].shape)
        p_mixed = tmp / "mixed_defect.ply"
        write_ply_xyz(p_mixed, obs_mixed)

        for label, extra in [
            ("Uniform Thick Paste (v=0.85)", ["--viscous", "--viscosity", "0.85"]),
            ("Autonomous Painter (--viscous-auto)", ["--viscous-auto"]),
        ]:
            out = tmp / f"mixed_{len(results)}.obj"
            j = run_cli(["--in", str(p_mixed), "--res", "52", "--no-sor"] + extra + ["--out", str(out)])
            v, t = load_obj(out)
            cd, rms, p95 = chamfer_rms_p95(sample_mesh(v, t, 9000), gt_mixed)
            results.append({
                "case": "mixed_hole_ridges_noise", "mode": label,
                "tris": j["tris"], "ms": j["total_ms"],
                "si": j["si"], "bnd_e": j["bnd_e"], "nme": j["nme"], "deg": j["deg"], "chi": j["chi"],
                "cd": round(cd, 5), "rms": round(rms, 5), "p95": round(p95, 5),
                "extra": f"holes={j.get('auto_holes',0)}, noisy={j.get('auto_noisy',0)}, relief={j.get('auto_relief',0)}, strokes={j.get('viscous_strokes',0)}",
            })

        # 3. Noisy Sphere (1.2% 3D Gaussian noise)
        noisy_sph = gt_sph + rng.normal(0.0, 0.024, size=gt_sph.shape)
        p_noisy = tmp / "noisy_sphere.ply"
        write_ply_xyz(p_noisy, noisy_sph)
        for label, extra in [
            ("Uniform Low Viscous (v=0.10)", ["--viscous", "--viscosity", "0.10"]),
            ("Autonomous Painter (--viscous-auto)", ["--viscous-auto"]),
        ]:
            out = tmp / f"noisy_{len(results)}.obj"
            j = run_cli(["--in", str(p_noisy), "--res", "48", "--no-sor"] + extra + ["--out", str(out)])
            v, t = load_obj(out)
            cd, rms, p95 = chamfer_rms_p95(sample_mesh(v, t, 8000), gt_sph)
            results.append({
                "case": "noisy_sphere_1.2pct", "mode": label,
                "tris": j["tris"], "ms": j["total_ms"],
                "si": j["si"], "bnd_e": j["bnd_e"], "nme": j["nme"], "deg": j["deg"], "chi": j["chi"],
                "cd": round(cd, 5), "rms": round(rms, 5), "p95": round(p95, 5),
                "extra": f"noise={j.get('auto_noise_score',0):.2f}, noisy={j.get('auto_noisy',0)}, strokes={j.get('viscous_strokes',0)}",
            })

        # 4. Open Wavy Sheet (Autonomous Open-Sheet Painting from Blank Canvas!)
        gx, gz = np.meshgrid(np.linspace(-1.0, 1.0, 80), np.linspace(-1.0, 1.0, 80))
        gy = 0.22 * np.sin(2.5 * gx) * np.cos(2.5 * gz) + 0.08 * np.cos(5.0 * gx)
        sheet = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        p_sheet = tmp / "open_sheet.ply"
        write_ply_xyz(p_sheet, sheet)
        out_sh = tmp / "sheet_auto.obj"
        j_sh = run_cli(["--in", str(p_sheet), "--res", "48", "--no-sor", "--viscous-auto", "--out", str(out_sh)])
        v_s, t_s = load_obj(out_sh)
        cd_s, rms_s, p95_s = chamfer_rms_p95(sample_mesh(v_s, t_s, 8000), sheet)
        results.append({
            "case": "open_wavy_sheet", "mode": "Autonomous Painter (--viscous-auto)",
            "tris": j_sh["tris"], "ms": j_sh["total_ms"],
            "si": j_sh["si"], "bnd_e": j_sh["bnd_e"], "nme": j_sh["nme"], "deg": j_sh["deg"], "chi": j_sh["chi"],
            "cd": round(cd_s, 5), "rms": round(rms_s, 5), "p95": round(p95_s, 5),
            "extra": f"open_sheet={j_sh['viscous_open_sheet']}, strokes={j_sh['viscous_strokes']}",
        })

        # 5. 2x SHA-256 Bit-Identical Determinism + Recipe Save/Replay Roundtrip Audit!
        for label, cli_args in [
            ("auto_holed_sphere", ["--in", str(p_holed), "--res", "48", "--no-sor", "--viscous-auto"]),
            ("auto_holed_from_blank", ["--in", str(p_holed), "--res", "48", "--no-sor", "--viscous-auto", "--viscous-blank"]),
            ("auto_mixed_defect", ["--in", str(p_mixed), "--res", "52", "--no-sor", "--viscous-auto"]),
            ("auto_noisy_sphere", ["--in", str(p_noisy), "--res", "48", "--no-sor", "--viscous-auto"]),
        ]:
            o1, o2 = tmp / f"d1_{label}.obj", tmp / f"d2_{label}.obj"
            run_cli(cli_args + ["--out", str(o1)])
            run_cli(cli_args + ["--out", str(o2)])
            h1, h2 = sha256_file(o1), sha256_file(o2)
            det_checks.append({"case": label, "match": (h1 == h2), "sha256": h1[:16]})

        # Recipe roundtrip check: --viscous-auto --viscous-blank --save-recipe -> replay via --viscous-blank --paste-recipe!
        rec_p = tmp / "auto_saved.json"
        o_auto = tmp / "rt_auto.obj"
        o_rep = tmp / "rt_replay.obj"
        run_cli(["--in", str(p_holed), "--res", "44", "--no-sor", "--viscous-auto", "--viscous-blank",
                 "--save-recipe", str(rec_p), "--out", str(o_auto)])
        run_cli(["--in", str(p_holed), "--res", "44", "--no-sor", "--viscous", "--viscosity", "0.55",
                 "--viscous-blank", "--paste-recipe", str(rec_p), "--out", str(o_rep)])
        ha, hr = sha256_file(o_auto), sha256_file(o_rep)
        det_checks.append({"case": "auto_recipe_save_replay_roundtrip", "match": (ha == hr), "sha256": ha[:16]})

    payload = {
        "results": results,
        "determinism": det_checks,
        "all_zero_defect": all(r["si"] == 0 and r["bnd_e"] == 0 and r["nme"] == 0 and r["deg"] == 0 for r in results),
        "all_deterministic": all(d["match"] for d in det_checks),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Phase 38: Autonomous Viscous Painter (`--viscous-auto`) Benchmark",
        "",
        "| Case | Mode | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Diagnostics |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['case']}` | {r['mode']} | {r['tris']:,} | {r['ms']:.1f} | {r['si']} | {r['bnd_e']} | {r['nme']} | {r['deg']} | {r['chi']} | {r['cd']:.5f} | {r['rms']:.5f} | {r['p95']:.5f} | {r['extra']} |"
        )
    lines.append("")
    lines.append("## 2x SHA-256 Bit-Identical Determinism & Recipe Roundtrip")
    for d in det_checks:
        lines.append(f"- `{d['case']}`: **{'MATCH' if d['match'] else 'MISMATCH'}** (`{d['sha256']}...`)")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(OUT_MD.read_text(encoding="utf-8"))
    if not payload["all_zero_defect"] or not payload["all_deterministic"]:
        print("FAILED PHASE 38 GATES!", file=sys.stderr)
        sys.exit(1)
    print("ALL PHASE 38 GATES PASSED: 100% SI=BndE=NME=Deg=0 & 100% 2x SHA-256 + RECIPE ROUNDTRIP BIT-IDENTICAL!")


if __name__ == "__main__":
    main()
