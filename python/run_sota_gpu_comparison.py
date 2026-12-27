#!/usr/bin/env python3
# Copyright 2026 PointToMesh-study contributors
# Licensed under the Apache License, Version 2.0
"""Phase 13 Publication-Grade Same-GPU SOTA Benchmark Runner.

Runs black-box official external SIGGRAPH GPU baselines on the exact same
23-shape 4-track dataset and Tesla T4 GPU as Phase 12 PointToMesh-study:
  1. DWG_CUDA (SIGGRAPH 2025, DWGTech/DWG) — official GPU end-to-end reconstruction
  2. WNNC (SIGGRAPH Asia 2024 / TOG, jsnln/WNNC) + Open3D SPSR (d=8)
     - Reports pure GPU WNNC orientation time (excluding Python/PyTorch cold start)
     - Reports pure SPSR reconstruction time (oriented-only SPSR)
     - Reports combined end-to-end time = WNNC_gpu_ms + SPSR_ms

Every output mesh is converted to deduplicated indexed OBJ and audited by the
exact same independent FixedInt binary `p2m_audit_obj` (orient3d_exact).
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_comprehensive_benchmark import (
    prepare_datasets,
    run_json_cmd,
    eval_geom,
    extract_gt_edges,
)


def convert_stl_to_welded_obj(stl_path: str, obj_path: str) -> int:
    """Read DWG STL triangle soup and weld bit-identical STL vertices fairly into an indexed OBJ."""
    m = o3d.io.read_triangle_mesh(stl_path)
    if len(m.triangles) == 0:
        return 0
    m.remove_duplicated_vertices()
    m.remove_duplicated_triangles()
    o3d.io.write_triangle_mesh(obj_path, m)
    return len(m.triangles)


def run_wnnc_spsr(xyz_path: str, out_dir: str, stem: str, width_cfg: str, depth: int = 8, timeout: int = 180):
    os.makedirs(out_dir, exist_ok=True)
    cmd = (
        f'python3 /content/baselines/WNNC/main_wnnc.py "{xyz_path}" '
        f'--width_config {width_cfg} --out_dir "{out_dir}"'
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"TIMEOUT>{timeout}s"}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        return {"error": f"RC={proc.returncode}: {(proc.stderr or proc.stdout)[-250:]}"}

    # Parse WNNC's own internal GPU timings (excludes Python/PyTorch import overhead!)
    m_pre = re.search(r"time_preproc:\s*([0-9.eE+-]+)", proc.stdout)
    m_main = re.search(r"time_main:\s*([0-9.eE+-]+)", proc.stdout)
    if m_pre and m_main:
        wnnc_gpu_ms = (float(m_pre.group(1)) + float(m_main.group(1))) * 1000.0
    else:
        wnnc_gpu_ms = wall_ms

    out_xyz = os.path.join(out_dir, os.path.basename(xyz_path)[:-4] + ".xyz")
    if not os.path.exists(out_xyz):
        return {"error": f"Missing WNNC output {out_xyz}"}

    arr = np.loadtxt(out_xyz)
    if arr.ndim != 2 or arr.shape[1] < 6:
        return {"error": f"Bad WNNC output shape {arr.shape}"}
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(arr[:, :3])
    pcd.normals = o3d.utility.Vector3dVector(arr[:, 3:6])

    t_spsr0 = time.perf_counter()
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    spsr_ms = (time.perf_counter() - t_spsr0) * 1000.0

    obj_path = os.path.join(out_dir, f"{stem}_wnnc_spsr.obj")
    o3d.io.write_triangle_mesh(obj_path, mesh)
    return {
        "obj": obj_path,
        "wnnc_gpu_ms": round(wnnc_gpu_ms, 2),
        "wnnc_wall_ms": round(wall_ms, 2),
        "spsr_only_ms": round(spsr_ms, 2),
        "total_ms": round(wnnc_gpu_ms + spsr_ms, 2),
        "width_cfg": width_cfg,
    }


def run_dwg_cuda(xyz_dir: str, xyz_name: str, out_dir: str, stem: str,
                 grid_reso: int, final_reso: int, noisy: bool = False, timeout: int = 180):
    os.makedirs(out_dir, exist_ok=True)
    # Clean any stale STL for this stem
    for old in glob.glob(os.path.join(out_dir, f"{stem}*.stl")):
        try:
            os.remove(old)
        except OSError:
            pass
    leaves_flag = "--use_leaves_generate 1" if noisy else "--use_leaves_generate 0"
    cmd = (
        f'/content/baselines/DWG/build/bin/DWG_CUDA '
        f'--in_path "{xyz_dir}/" --in_name "{xyz_name}" --out_path "{out_dir}/" '
        f'--grid_reso {grid_reso} --final_reso {final_reso} {leaves_flag}'
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"TIMEOUT>{timeout}s"}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        return {"error": f"RC={proc.returncode}: {(proc.stderr or proc.stdout)[-250:]}"}

    stls = sorted(glob.glob(os.path.join(out_dir, f"{stem}*.stl")), key=os.path.getmtime)
    if not stls:
        return {"error": f"No STL emitted by DWG_CUDA (stdout tail: {proc.stdout[-200:]})"}
    stl_path = stls[-1]
    obj_path = os.path.join(out_dir, f"{stem}_dwg_cuda.obj")
    ntris = convert_stl_to_welded_obj(stl_path, obj_path)
    try:
        os.remove(stl_path)
    except OSError:
        pass
    if ntris == 0:
        return {"error": "DWG emitted 0 triangles"}
    return {
        "obj": obj_path,
        "total_ms": round(wall_ms, 2),
        "grid_reso": grid_reso,
        "final_reso": final_reso,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/bench_data")
    ap.add_argument("--out", default="/content/p13_out")
    ap.add_argument("--audit", default="/content/PointToMesh-study/build/p2m_audit_obj")
    ap.add_argument("--tracks", default="ALL")
    ap.add_argument("--out-json", default="phase13_sota_gpu_results.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    xyz_in_dir = os.path.join(args.out, "xyz_inputs")
    os.makedirs(xyz_in_dir, exist_ok=True)

    datasets = prepare_datasets(args.data)
    if args.tracks != "ALL":
        wanted = set(t.strip() for t in args.tracks.split(",") if t.strip())
        datasets = [d for d in datasets if d["track"] in wanted]

    print(f"\n=== Phase 13 Same-GPU SIGGRAPH SOTA Comparison ({len(datasets)} shapes) ===\n", flush=True)
    hdr = (
        f"{'Track':<9} {'Dataset':<22} {'Method':<24} {'TimeMs':>8} {'OriMs':>7} {'RecMs':>7} "
        f"{'Tris':>8} {'SI':>6} {'BndE':>5} {'NME':>4} {'Deg':>4} {'Chi':>5} {'WT':>3} "
        f"{'CD(e-3)':>8} {'ECD':>7} {'F1@.5%':>7} {'F1@1%':>7} {'NC':>6}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    rows = []
    for ds in datasets:
        track, dname, ply = ds["track"], ds["name"], ds["ply"]
        pcd_in = o3d.io.read_point_cloud(ply)
        pts_in = np.asarray(pcd_in.points)
        xyz_name = f"{dname}.xyz"
        xyz_path = os.path.join(xyz_in_dir, xyz_name)
        np.savetxt(xyz_path, pts_in, fmt="%.6f")

        if ds["gt_obj"] is not None:
            gt_m = o3d.io.read_triangle_mesh(ds["gt_obj"])
            gt_m.compute_triangle_normals()
            np.random.seed(42)
            gp = gt_m.sample_points_uniformly(number_of_points=40000, use_triangle_normal=True)
            gt_pts, gt_nrm = np.asarray(gp.points), np.asarray(gp.normals)
            gt_edges = extract_gt_edges(gt_m) if ds["is_cad"] else None
        else:
            rng = np.random.default_rng(42)
            gt_pts = pts_in[rng.choice(len(pts_in), size=min(40000, len(pts_in)), replace=False)]
            gt_nrm, gt_edges = None, None

        def record(method_label, obj_path, total_ms, ori_ms=0.0, rec_ms=0.0, extra=None, err=None):
            if err is not None:
                print(f"{track:<9} {dname:<22} {method_label:<24} ERROR: {err}", flush=True)
                rows.append({"track": track, "dataset": dname, "method": method_label, "error": err})
                return
            au = run_json_cmd(f'"{args.audit}" "{obj_path}"', timeout=240)
            if "error" in au:
                print(f"{track:<9} {dname:<22} {method_label:<24} AUDIT_ERR: {au['error']}", flush=True)
                rows.append({"track": track, "dataset": dname, "method": method_label, "error": au["error"]})
                return
            gm = eval_geom(obj_path, gt_pts, gt_nrm, gt_edges)
            wt_s = "YES" if au.get("wt") else "NO"
            ecd_s = f"{gm['ecd']*1e3:7.3f}" if gm["ecd"] is not None else f"{'--':>7}"
            nc_s = f"{gm['nc']:6.4f}" if not math.isnan(gm["nc"]) else f"{'--':>6}"
            cd_s = f"{gm['cd']*1e3:8.3f}" if not math.isnan(gm["cd"]) else f"{'NaN':>8}"
            print(
                f"{track:<9} {dname:<22} {method_label:<24} {total_ms:>8.1f} {ori_ms:>7.1f} {rec_ms:>7.1f} "
                f"{au['tris']:>8} {au['si']:>6} {au['bnd_e']:>5} {au['nme']:>4} {au['deg']:>4} {au.get('chi',0):>5} {wt_s:>3} "
                f"{cd_s} {ecd_s} {gm['f1_05']*100:>6.2f}% {gm['f1_10']*100:>6.2f}% {nc_s}",
                flush=True,
            )
            row = {
                "track": track, "dataset": dname, "method": method_label,
                "n_pts": ds["n_pts"], "chi_gt": ds["chi_gt"],
                "time_ms": round(total_ms, 2),
                "orient_ms": round(ori_ms, 2),
                "recon_ms": round(rec_ms, 2),
                "tris": au["tris"], "si": au["si"], "bnd_e": au["bnd_e"],
                "nme": au["nme"], "nmv": au.get("nmv", 0), "deg": au["deg"],
                "chi": au.get("chi", 0), "wt": bool(au.get("wt", False)),
                "cd_1e3": None if math.isnan(gm["cd"]) else round(gm["cd"] * 1e3, 4),
                "ecd_1e3": None if gm["ecd"] is None else round(gm["ecd"] * 1e3, 4),
                "f1_05": round(gm["f1_05"] * 100.0, 2),
                "f1_10": round(gm["f1_10"] * 100.0, 2),
                "nc": None if math.isnan(gm["nc"]) else round(gm["nc"], 4),
            }
            if extra:
                row.update(extra)
            rows.append(row)

        # 1. WNNC (SIGGRAPH Asia 2024 GPU) + Open3D SPSR (d=8)
        if "noise_1.0" in dname:
            wcfg = "l3"
        elif "noise_0.5" in dname:
            wcfg = "l2"
        else:
            wcfg = "l0"
        wnnc_out = os.path.join(args.out, "wnnc_out")
        rw = run_wnnc_spsr(xyz_path, wnnc_out, dname, wcfg, depth=8, timeout=240)
        if "error" in rw:
            record("WNNC (GPU) + SPSR(d=8)", "", 0.0, err=rw["error"])
        else:
            record(
                "WNNC (GPU) + SPSR(d=8)",
                rw["obj"],
                rw["total_ms"],
                ori_ms=rw["wnnc_gpu_ms"],
                rec_ms=rw["spsr_only_ms"],
                extra={"width_cfg": wcfg, "wnnc_wall_ms": rw["wnnc_wall_ms"]},
            )

        # 2. DWG_CUDA (SIGGRAPH 2025 GPU official binary)
        is_noisy = "noise_" in dname
        if ds["n_pts"] > 200000:
            gr, fr = 200, 260
        else:
            gr, fr = 128, 200
        dwg_out = os.path.join(args.out, "dwg_out")
        rd = run_dwg_cuda(xyz_in_dir, xyz_name, dwg_out, dname, gr, fr, noisy=is_noisy, timeout=240)
        if "error" in rd:
            record("DWG_CUDA (SIGGRAPH25)", "", 0.0, err=rd["error"])
        else:
            record(
                "DWG_CUDA (SIGGRAPH25)",
                rd["obj"],
                rd["total_ms"],
                ori_ms=0.0,
                rec_ms=rd["total_ms"],
                extra={"grid_reso": gr, "final_reso": fr},
            )

        # Clean large temporary outputs on Track D
        if track == "D_Scale":
            for sub in (wnnc_out, dwg_out):
                if os.path.isdir(sub):
                    for fn in os.listdir(sub):
                        if fn.startswith(dname):
                            try:
                                os.remove(os.path.join(sub, fn))
                            except OSError:
                                pass

    out_path = os.path.join(args.out, args.out_json)
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved {len(rows)} Phase 13 SOTA GPU rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
