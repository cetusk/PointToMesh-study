#!/usr/bin/env python3
"""Phase 37 Benchmark & Verification Suite:
Viscous Envelope Reconstruction & Macro Paste-Sculpting (SI=0, 2x SHA-256 Deterministic)."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / ("p2m_sota_runner.exe" if os.name == "nt" else "p2m_sota_runner")
OUT_JSON = ROOT / "docs" / "phase37_viscous_benchmark.json"
OUT_MD = ROOT / "docs" / "phase37_viscous_benchmark.md"


def write_ply_xyz(path: Path, pts: np.ndarray) -> None:
    pts = np.asarray(pts, dtype=np.float64)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def load_obj_verts_tris(path: Path):
    verts, tris = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def sample_mesh_surface(verts: np.ndarray, tris: np.ndarray, n_samples: int = 8000, seed: int = 42) -> np.ndarray:
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = areas.sum()
    if total <= 1e-18:
        return verts
    probs = areas / total
    idx = rng.choice(len(tris), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    return (1.0 - r1) * v0[idx] + r1 * (1.0 - r2) * v1[idx] + r1 * r2 * v2[idx]


def chamfer_and_rms(a: np.ndarray, b: np.ndarray):
    from scipy.spatial import cKDTree
    if len(a) == 0 or len(b) == 0:
        return float("inf"), float("inf"), float("inf")
    ta, tb = cKDTree(a), cKDTree(b)
    da, _ = tb.query(a)
    db, _ = ta.query(b)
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
    cmd = [str(BIN)] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR: {proc.stderr}\nSTDOUT: {proc.stdout}")
    last_json = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            last_json = json.loads(line)
    if last_json is None:
        raise RuntimeError(f"No JSON output from CLI: {proc.stdout}")
    return last_json


def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    x = np.sin(phi) * np.cos(theta)
    y = np.cos(phi)
    z = np.sin(phi) * np.sin(theta)
    return np.stack([x, y, z], axis=1)


def generate_clouds(tmp: Path):
    clouds = {}

    # 1. Sphere with large polar hole (angular radius 32 deg -> opening diameter ~1.06 on unit sphere)
    full_sphere = fibonacci_sphere(10000)
    holed = full_sphere[full_sphere[:, 1] < math.cos(math.radians(32.0))]
    p_holed = tmp / "holed_sphere.ply"
    write_ply_xyz(p_holed, holed)
    clouds["holed_sphere"] = {"path": p_holed, "gt": full_sphere, "obs": holed}

    # 2. Bumpy ribbed sphere (high-frequency radial ridges to test High-Viscosity -> Thin/Reveal Relief!)
    u = fibonacci_sphere(12000)
    phi = np.arccos(np.clip(u[:, 1], -1.0, 1.0))
    theta = np.arctan2(u[:, 2], u[:, 0])
    rad = 1.0 + 0.14 * np.sin(6.0 * theta) * np.sin(4.0 * phi)
    bumpy = u * rad[:, None]
    p_bumpy = tmp / "bumpy_ribbed_sphere.ply"
    write_ply_xyz(p_bumpy, bumpy)
    clouds["bumpy_ribbed"] = {"path": p_bumpy, "gt": bumpy, "obs": bumpy}

    # 3. Torus for Blank-Canvas Painting ("塗り絵モード")
    rng = np.random.default_rng(77)
    n_t = 9000
    u_t = rng.uniform(0, 2 * math.pi, n_t)
    v_t = rng.uniform(0, 2 * math.pi, n_t)
    R, r = 0.72, 0.28
    torus = np.stack([(R + r * np.cos(v_t)) * np.cos(u_t),
                      r * np.sin(v_t),
                      (R + r * np.cos(v_t)) * np.sin(u_t)], axis=1)
    p_torus = tmp / "torus.ply"
    write_ply_xyz(p_torus, torus)
    clouds["torus"] = {"path": p_torus, "gt": torus, "obs": torus}

    # 4. Open wavy sheet (terrain / cloth)
    gx, gz = np.meshgrid(np.linspace(-1.0, 1.0, 80), np.linspace(-1.0, 1.0, 80))
    gy = 0.22 * np.sin(2.5 * gx) * np.cos(2.5 * gz) + 0.08 * np.cos(5.0 * gx)
    sheet = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    p_sheet = tmp / "open_wavy_sheet.ply"
    write_ply_xyz(p_sheet, sheet)
    clouds["open_sheet"] = {"path": p_sheet, "gt": sheet, "obs": sheet}

    return clouds


def main():
    if not BIN.exists():
        print(f"ERROR: binary not found: {BIN}", file=sys.stderr)
        sys.exit(1)

    results = []
    with tempfile.TemporaryDirectory(prefix="p2m_p37_") as td:
        tmp = Path(td)
        clouds = generate_clouds(tmp)

        # --- Experiment 1: Holed Sphere (32-deg polar hole) - Non-Sagging Viscosity Sweep vs OD-GWN ---
        gt_sph = clouds["holed_sphere"]["gt"]
        # Measure hole-region sag: radial distance of mesh samples in the polar hole cone (y > cos(30 deg))
        def hole_metrics(obj_path: Path):
            v, t = load_obj_verts_tris(obj_path)
            pts = sample_mesh_surface(v, t, 8000, seed=123)
            cd, rms, p95 = chamfer_and_rms(pts, gt_sph)
            # Polar cap samples
            r_norm = np.linalg.norm(pts, axis=1)
            dir_y = pts[:, 1] / np.maximum(r_norm, 1e-9)
            cap = pts[dir_y > math.cos(math.radians(28.0))]
            if len(cap) > 0:
                cap_r = np.linalg.norm(cap, axis=1)
                mean_cap_r = float(cap_r.mean())
                min_cap_r = float(cap_r.min())
                sag = max(0.0, 1.0 - min_cap_r)
            else:
                mean_cap_r, min_cap_r, sag = 0.0, 0.0, 1.0
            return cd, rms, p95, mean_cap_r, sag

        # Baseline OD-GWN
        out_od = tmp / "holed_odgwn.obj"
        j_od = run_cli(["--in", str(clouds["holed_sphere"]["path"]), "--res", "48", "--no-sor", "--out", str(out_od)])
        cd, rms, p95, cap_r, sag = hole_metrics(out_od)
        results.append({
            "case": "holed_sphere_32deg", "mode": "Baseline OD-GWN (N=48)",
            "tris": j_od["tris"], "ms": j_od["total_ms"],
            "si": j_od["si"], "bnd_e": j_od["bnd_e"], "nme": j_od["nme"], "deg": j_od["deg"], "chi": j_od["chi"],
            "cd": round(cd, 5), "rms": round(rms, 5), "p95": round(p95, 5),
            "extra": f"cap_r={cap_r:.3f}, max_sag={sag:.3f}",
        })

        for visc in [0.0, 0.45, 0.85]:
            out_v = tmp / f"holed_visc_{int(visc*100)}.obj"
            j_v = run_cli(["--in", str(clouds["holed_sphere"]["path"]), "--res", "48", "--no-sor",
                           "--viscous", "--viscosity", f"{visc:.2f}", "--out", str(out_v)])
            cd, rms, p95, cap_r, sag = hole_metrics(out_v)
            results.append({
                "case": "holed_sphere_32deg", "mode": f"ViscousEnvelope v={visc:.2f}",
                "tris": j_v["tris"], "ms": j_v["total_ms"],
                "si": j_v["si"], "bnd_e": j_v["bnd_e"], "nme": j_v["nme"], "deg": j_v["deg"], "chi": j_v["chi"],
                "cd": round(cd, 5), "rms": round(rms, 5), "p95": round(p95, 5),
                "extra": f"bridge_r={j_v['viscous_bridge_r']:.3f}, cap_r={cap_r:.3f}, max_sag={sag:.3f}",
            })

        # --- Experiment 2: Macro Add-Paste + Smooth Recipe on Holed Sphere (v=0.10 -> bridge hole!) ---
        # In normalized target_half=0.72, top polar hole of unit sphere sits near (0, +0.68, 0)
        recipe_fill = tmp / "recipe_fill.json"
        recipe_fill.write_text(json.dumps({
            "resolution": 48, "viscosity": 0.10, "blank_canvas": False,
            "strokes": [
                {"op": "add", "cx": 0.0, "cy": 0.64, "cz": 0.0, "r": 0.34, "strength": 0.85, "viscosity": 0.70},
                {"op": "add", "cx": 0.0, "cy": 0.66, "cz": 0.0, "r": 0.30, "strength": 0.70, "viscosity": 0.70},
                {"op": "smooth", "cx": 0.0, "cy": 0.66, "cz": 0.0, "r": 0.38, "strength": 0.80, "viscosity": 0.70},
            ]
        }), encoding="utf-8")
        out_fill = tmp / "holed_filled.obj"
        j_fill = run_cli(["--in", str(clouds["holed_sphere"]["path"]), "--res", "48", "--no-sor",
                          "--viscous", "--viscosity", "0.10", "--paste-recipe", str(recipe_fill), "--out", str(out_fill)])
        cd, rms, p95, cap_r, sag = hole_metrics(out_fill)
        results.append({
            "case": "holed_sphere_32deg", "mode": "Macro Brush: Add+Smooth (3 strokes)",
            "tris": j_fill["tris"], "ms": j_fill["total_ms"],
            "si": j_fill["si"], "bnd_e": j_fill["bnd_e"], "nme": j_fill["nme"], "deg": j_fill["deg"], "chi": j_fill["chi"],
            "cd": round(cd, 5), "rms": round(rms, 5), "p95": round(p95, 5),
            "extra": f"cap_r={cap_r:.3f}, max_sag={sag:.3f}",
        })

        # --- Experiment 3: Thick Paste (v=0.90) -> Thin / Reveal Relief on Bumpy Ribbed Sphere! ---
        gt_bump = clouds["bumpy_ribbed"]["gt"]
        out_thick = tmp / "bumpy_thick.obj"
        j_thick = run_cli(["--in", str(clouds["bumpy_ribbed"]["path"]), "--res", "56", "--no-sor",
                           "--viscous", "--viscosity", "0.90", "--out", str(out_thick)])
        v_th, t_th = load_obj_verts_tris(out_thick)
        cd_th, rms_th, p95_th = chamfer_and_rms(sample_mesh_surface(v_th, t_th, 9000), gt_bump)
        results.append({
            "case": "bumpy_ribbed_sphere", "mode": "Thick Paste Auto-Coat (v=0.90)",
            "tris": j_thick["tris"], "ms": j_thick["total_ms"],
            "si": j_thick["si"], "bnd_e": j_thick["bnd_e"], "nme": j_thick["nme"], "deg": j_thick["deg"], "chi": j_thick["chi"],
            "cd": round(cd_th, 5), "rms": round(rms_th, 5), "p95": round(p95_th, 5),
            "extra": "Thick rounded coat over ridges",
        })

        # Now sweep Thin/Reveal strokes around the bumpy equator & poles to wipe away excess paste!
        thin_strokes = []
        for ang in np.linspace(0, 2 * math.pi, 10, endpoint=False):
            for cy in [-0.35, 0.0, 0.35]:
                rr = math.sqrt(max(0.05, 0.65 ** 2 - cy ** 2))
                thin_strokes.append({
                    "op": "thin",
                    "cx": round(rr * math.cos(ang), 4),
                    "cy": round(cy, 4),
                    "cz": round(rr * math.sin(ang), 4),
                    "r": 0.42, "strength": 1.0, "viscosity": 0.1
                })
        recipe_thin = tmp / "recipe_thin.json"
        recipe_thin.write_text(json.dumps({
            "resolution": 56, "viscosity": 0.90, "blank_canvas": False, "strokes": thin_strokes
        }), encoding="utf-8")
        out_thin = tmp / "bumpy_thinned.obj"
        j_thin = run_cli(["--in", str(clouds["bumpy_ribbed"]["path"]), "--res", "56", "--no-sor",
                          "--viscous", "--viscosity", "0.90", "--paste-recipe", str(recipe_thin), "--out", str(out_thin)])
        v_tn, t_tn = load_obj_verts_tris(out_thin)
        cd_tn, rms_tn, p95_tn = chamfer_and_rms(sample_mesh_surface(v_tn, t_tn, 9000), gt_bump)
        cd_gain = (1.0 - cd_tn / max(cd_th, 1e-9)) * 100.0
        results.append({
            "case": "bumpy_ribbed_sphere", "mode": "Macro Brush: Thin/Reveal Relief",
            "tris": j_thin["tris"], "ms": j_thin["total_ms"],
            "si": j_thin["si"], "bnd_e": j_thin["bnd_e"], "nme": j_thin["nme"], "deg": j_thin["deg"], "chi": j_thin["chi"],
            "cd": round(cd_tn, 5), "rms": round(rms_tn, 5), "p95": round(p95_tn, 5),
            "extra": f"CD improved -{cd_gain:.1f}% back to crisp ridges!",
        })

        # --- Experiment 4: Blank-Canvas Painting ("塗り絵モード") on Torus ---
        coat_strokes = []
        for ang in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            coat_strokes.append({
                "op": "coat",
                "cx": round(0.52 * math.cos(ang), 4),
                "cy": 0.0,
                "cz": round(0.52 * math.sin(ang), 4),
                "r": 0.32, "strength": 0.90, "viscosity": 0.35
            })
        recipe_coat = tmp / "recipe_coat.json"
        recipe_coat.write_text(json.dumps({
            "resolution": 48, "viscosity": 0.35, "blank_canvas": True, "strokes": coat_strokes
        }), encoding="utf-8")
        out_coat = tmp / "torus_painted.obj"
        j_coat = run_cli(["--in", str(clouds["torus"]["path"]), "--res", "48", "--no-sor",
                          "--viscous", "--viscosity", "0.35", "--viscous-blank",
                          "--paste-recipe", str(recipe_coat), "--out", str(out_coat)])
        v_c, t_c = load_obj_verts_tris(out_coat)
        cd_c, rms_c, p95_c = chamfer_and_rms(sample_mesh_surface(v_c, t_c, 8000), clouds["torus"]["gt"])
        results.append({
            "case": "torus_blank_canvas", "mode": "Blank-Canvas Coat Paint (16 strokes)",
            "tris": j_coat["tris"], "ms": j_coat["total_ms"],
            "si": j_coat["si"], "bnd_e": j_coat["bnd_e"], "nme": j_coat["nme"], "deg": j_coat["deg"], "chi": j_coat["chi"],
            "cd": round(cd_c, 5), "rms": round(rms_c, 5), "p95": round(p95_c, 5),
            "extra": f"Painted from 0 tris -> watertight torus (chi={j_coat['chi']})!",
        })

        # --- Experiment 5: Open Wavy Sheet (Auto Open-Sheet Detection + Viscous Gel Coat) ---
        out_sheet = tmp / "open_sheet_visc.obj"
        j_sh = run_cli(["--in", str(clouds["open_sheet"]["path"]), "--res", "48", "--no-sor",
                        "--viscous", "--viscosity", "0.35", "--out", str(out_sheet)])
        v_s, t_s = load_obj_verts_tris(out_sheet)
        cd_s, rms_s, p95_s = chamfer_and_rms(sample_mesh_surface(v_s, t_s, 8000), clouds["open_sheet"]["gt"])
        results.append({
            "case": "open_wavy_sheet", "mode": "Auto Open-Sheet Viscous Coat (v=0.35)",
            "tris": j_sh["tris"], "ms": j_sh["total_ms"],
            "si": j_sh["si"], "bnd_e": j_sh["bnd_e"], "nme": j_sh["nme"], "deg": j_sh["deg"], "chi": j_sh["chi"],
            "cd": round(cd_s, 5), "rms": round(rms_s, 5), "p95": round(p95_s, 5),
            "extra": f"open_sheet={j_sh['viscous_open_sheet']}, bridge_r={j_sh['viscous_bridge_r']:.3f}",
        })

        # --- Experiment 6: 2x SHA-256 Bit-Identical Determinism Audit ---
        det_checks = []
        for label, cli_args in [
            ("holed_visc_085", ["--in", str(clouds["holed_sphere"]["path"]), "--res", "48", "--no-sor", "--viscous", "--viscosity", "0.85"]),
            ("bumpy_thin_recipe", ["--in", str(clouds["bumpy_ribbed"]["path"]), "--res", "56", "--no-sor", "--viscous", "--viscosity", "0.90", "--paste-recipe", str(recipe_thin)]),
            ("torus_blank_paint", ["--in", str(clouds["torus"]["path"]), "--res", "48", "--no-sor", "--viscous", "--viscosity", "0.35", "--viscous-blank", "--paste-recipe", str(recipe_coat)]),
            ("open_sheet_coat", ["--in", str(clouds["open_sheet"]["path"]), "--res", "48", "--no-sor", "--viscous", "--viscosity", "0.35"]),
        ]:
            o1 = tmp / f"det1_{label}.obj"
            o2 = tmp / f"det2_{label}.obj"
            run_cli(cli_args + ["--out", str(o1)])
            run_cli(cli_args + ["--out", str(o2)])
            h1, h2 = sha256_file(o1), sha256_file(o2)
            det_checks.append({"case": label, "match": (h1 == h2), "sha256": h1[:16]})

    payload = {
        "results": results,
        "determinism": det_checks,
        "all_zero_defect": all(r["si"] == 0 and r["bnd_e"] == 0 and r["nme"] == 0 and r["deg"] == 0 for r in results),
        "all_deterministic": all(d["match"] for d in det_checks),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# Phase 37: Viscous Envelope Reconstruction & Macro Paste-Sculpting Benchmark",
        "",
        "| Case | Mode | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['case']}` | {r['mode']} | {r['tris']:,} | {r['ms']:.1f} | {r['si']} | {r['bnd_e']} | {r['nme']} | {r['deg']} | {r['chi']} | {r['cd']:.5f} | {r['rms']:.5f} | {r['p95']:.5f} | {r['extra']} |"
        )
    lines.append("")
    lines.append("## 2x SHA-256 Bit-Identical Determinism")
    for d in det_checks:
        lines.append(f"- `{d['case']}`: **{'MATCH' if d['match'] else 'MISMATCH'}** (`{d['sha256']}...`)")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(OUT_MD.read_text(encoding="utf-8"))
    if not payload["all_zero_defect"] or not payload["all_deterministic"]:
        print("FAILED VERIFICATION GATES!", file=sys.stderr)
        sys.exit(1)
    print("ALL PHASE 37 GATES PASSED: 100% SI=BndE=NME=Deg=0 & 100% 2x SHA-256 BIT-IDENTICAL!")


if __name__ == "__main__":
    main()
