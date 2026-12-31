#!/usr/bin/env python3
"""Comprehensive Multi-Dataset Benchmark:
SV-VER++ (Phase 45) vs Famous Surface Reconstruction Methods:
  1. SV-VER++ (Phase 45, Ours --sv-ver, N_eff=128)
  2. OD-GWN (Ours Classical --no-cad, N=64)
  3. Open3D Screened Poisson (Kazhdan & Hoppe TOG 2013, d=8 + Hoppe MST)
  4. MeshLab Screened Poisson (Kazhdan & Hoppe TOG 2013, d=8)
  5. MeshLab RIMLS (Oztireli et al. Eurographics 2009, res=128)
  6. Open3D Ball Pivoting (Bernardini et al. IEEE TVCG 1999)
  7. CGAL AlphaWrap (Portaneri et al. SIGGRAPH 2022, alpha=2%, offset=0.3%)

All 7 methods run LIVE on the exact same 13 normalized datasets across 4 tracks
and are audited identically by the exact integer verifier p2m_audit_obj.
"""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import open3d as o3d
import pymeshlab
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / ("p2m_sota_runner.exe" if os.name == "nt" else "p2m_sota_runner")
AUDIT_BIN = ROOT / "build" / ("p2m_audit_obj.exe" if os.name == "nt" else "p2m_audit_obj")
PCC_DATA = ROOT.parent / "PCC-study" / "data"
PRESETS_DIR = ROOT / "demo" / "presets"
OUT_JSON = ROOT / "docs" / "phase45_svver_famous_benchmark.json"
OUT_PLATE = ROOT / "build" / "svver_vs_famous_plate.png"


def normalize_cloud(pts: np.ndarray, ref_pts: np.ndarray | None = None):
    """Normalize pts (and optional ref_pts) using ref_pts bbox so diagonal == 1.0."""
    src = ref_pts if ref_pts is not None else pts
    bmin = src.min(axis=0)
    bmax = src.max(axis=0)
    center = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag < 1e-12:
        diag = 1.0
    p_norm = (pts - center) / diag
    r_norm = ((ref_pts - center) / diag) if ref_pts is not None else p_norm
    return p_norm.astype(np.float64), r_norm.astype(np.float64)


def write_ply_bin_le(path: Path, pts: np.ndarray) -> None:
    pts32 = np.asarray(pts, dtype=np.float32)
    hdr = (
        f"ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts32)}\n"
        f"property float x\nproperty float y\nproperty float z\nend_header\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(pts32.tobytes())


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        path.write_text("", encoding="ascii")
        return
    valid_v = np.all(np.isfinite(verts), axis=1)
    if not np.all(valid_v):
        remap = np.full(len(verts), -1, dtype=np.int64)
        remap[valid_v] = np.arange(int(valid_v.sum()), dtype=np.int64)
        verts = verts[valid_v]
        keep_f = (
            (faces[:, 0] >= 0) & (faces[:, 1] >= 0) & (faces[:, 2] >= 0) &
            (remap[faces[:, 0]] >= 0) & (remap[faces[:, 1]] >= 0) & (remap[faces[:, 2]] >= 0)
        )
        faces = remap[faces[keep_f]]
    with open(path, "w", encoding="ascii") as f:
        for v in verts:
            f.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        for t in faces:
            f.write(f"f {t[0]+1} {t[1]+1} {t[2]+1}\n")


def load_obj(path: Path):
    verts, faces = [], []
    with open(path, "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                for i in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[i], idx[i + 1]))
    if not verts or not faces:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def audit_obj_exact(obj_path: Path) -> dict:
    if not obj_path.exists() or obj_path.stat().st_size == 0:
        return {"verts": 0, "tris": 0, "si": -1, "bnd_e": -1, "nme": -1, "nmv": -1, "deg": -1, "chi": 0, "wt": False}
    try:
        p = subprocess.run([str(AUDIT_BIN), str(obj_path)], capture_output=True, text=True, timeout=60)
        for line in p.stdout.splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                return json.loads(line)
    except Exception:
        pass
    return {"verts": 0, "tris": 0, "si": -1, "bnd_e": -1, "nme": -1, "nmv": -1, "deg": -1, "chi": 0, "wt": False}


def estimate_ref_normals(ref_pts: np.ndarray) -> np.ndarray:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ref_pts)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=16))
    return np.asarray(pcd.normals, dtype=np.float64)


def _empty_metrics() -> dict:
    return {
        "cd": None, "rms": None, "p95": None, "hd": None,
        "f1_025": None, "f1_05": None, "f1_10": None, "nc": None,
        "mean_min_ang": None, "p05_min_ang": None, "mean_q": None,
        "sliver_pct": None, "edge_cv": None,
        "mean_dih": None, "p90_dih": None, "fold_pct": None,
        "n_comp": 0, "extra_comp": None, "giant_comp_pct": None,
        "n_bnd_loops": None, "n_flip_e": None,
    }


def compute_metrics(verts: np.ndarray, faces: np.ndarray, ref_pts: np.ndarray, ref_normals: np.ndarray, rng: np.random.Generator) -> dict:
    if len(verts) == 0 or len(faces) == 0:
        return _empty_metrics()

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e0 = v1 - v0
    e1 = v2 - v0
    e2 = v2 - v1
    cross = np.cross(e0, e1)
    area2 = np.linalg.norm(cross, axis=1)
    areas = 0.5 * area2
    areas = np.where(np.isfinite(areas) & (areas > 0.0), areas, 0.0)
    tot_area = float(areas.sum())
    if not math.isfinite(tot_area) or tot_area <= 1e-18:
        return _empty_metrics()

    # --- Mesh Element Quality ---
    l0 = np.linalg.norm(e0, axis=1) + 1e-15
    l1 = np.linalg.norm(e1, axis=1) + 1e-15
    l2 = np.linalg.norm(e2, axis=1) + 1e-15
    c0 = np.clip(np.sum(e0 * e1, axis=1) / (l0 * l1), -1.0, 1.0)
    c1 = np.clip(np.sum((-e0) * e2, axis=1) / (l0 * l2), -1.0, 1.0)
    c2 = np.clip(np.sum((-e1) * (-e2), axis=1) / (l1 * l2), -1.0, 1.0)
    min_ang = np.degrees(np.minimum(np.arccos(c0), np.minimum(np.arccos(c1), np.arccos(c2))))
    mean_min_ang = float(np.mean(min_ang))
    p05_min_ang = float(np.percentile(min_ang, 5))
    sliver_pct = float(100.0 * np.mean(min_ang < 15.0))
    # Equilateral triangle quality Q = 4*sqrt(3)*A / (l0^2 + l1^2 + l2^2) in [0, 1]
    tri_q = np.clip((4.0 * math.sqrt(3.0) * areas) / np.maximum(l0 * l0 + l1 * l1 + l2 * l2, 1e-30), 0.0, 1.0)
    mean_q = float(np.mean(tri_q))

    fn = cross / np.maximum(area2[:, None], 1e-15)

    # --- Topological Cleanliness & Dihedral Smoothness ---
    # Connected components over active (face-referenced) vertices
    active_v, inv_f = np.unique(faces.ravel(), return_inverse=True)
    f_loc = inv_f.reshape(-1, 3)
    n_av = len(active_v)
    u_cc = np.concatenate([f_loc[:, 0], f_loc[:, 1], f_loc[:, 2]])
    v_cc = np.concatenate([f_loc[:, 1], f_loc[:, 2], f_loc[:, 0]])
    adj = coo_matrix((np.ones(len(u_cc), dtype=np.int8), (u_cc, v_cc)), shape=(n_av, n_av))
    n_comp, v_labels = connected_components(adj, directed=False)
    n_comp = int(n_comp)
    extra_comp = max(0, n_comp - 1)
    f_comp = v_labels[f_loc[:, 0]]
    comp_areas = np.bincount(f_comp, weights=areas, minlength=n_comp)
    giant_comp_pct = float(100.0 * comp_areas.max() / tot_area) if tot_area > 0 else 0.0

    # Directed half-edges -> undirected edge grouping
    n_f = len(faces)
    he_u = np.concatenate([f_loc[:, 0], f_loc[:, 1], f_loc[:, 2]]).astype(np.int64)
    he_v = np.concatenate([f_loc[:, 1], f_loc[:, 2], f_loc[:, 0]]).astype(np.int64)
    he_f = np.tile(np.arange(n_f, dtype=np.int64), 3)
    lo = np.minimum(he_u, he_v)
    hi = np.maximum(he_u, he_v)
    ekey = lo * np.int64(n_av) + hi
    sgn = (he_u < he_v)

    order = np.argsort(ekey, kind="mergesort")
    ks = ekey[order]
    fs = he_f[order]
    ss = sgn[order]
    los = lo[order]
    his = hi[order]

    # Run-length encoding of identical undirected edges
    change = np.empty(len(ks) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(change[:-1])
    counts = np.diff(np.flatnonzero(change))

    # Unique edge-length CV (regularity)
    uniq_u = active_v[los[starts]]
    uniq_v = active_v[his[starts]]
    elens = np.linalg.norm(verts[uniq_u] - verts[uniq_v], axis=1)
    el_mean = float(np.mean(elens)) if len(elens) > 0 else 0.0
    edge_cv = float(np.std(elens) / el_mean) if el_mean > 1e-15 else 0.0

    # Boundary loops (connected components of degree-1 boundary edges)
    bnd_idx = starts[counts == 1]
    if len(bnd_idx) == 0:
        n_bnd_loops = 0
    else:
        bu = los[bnd_idx]
        bv = his[bnd_idx]
        b_nodes, b_inv = np.unique(np.concatenate([bu, bv]), return_inverse=True)
        bu_loc = b_inv[: len(bu)]
        bv_loc = b_inv[len(bu) :]
        b_adj = coo_matrix((np.ones(len(bu_loc), dtype=np.int8), (bu_loc, bv_loc)), shape=(len(b_nodes), len(b_nodes)))
        n_bnd_loops = int(connected_components(b_adj, directed=False)[0])

    # Interior manifold edges (count == 2): orientation consistency & dihedral angles
    int_idx = starts[counts == 2]
    if len(int_idx) > 0:
        fa = fs[int_idx]
        fb = fs[int_idx + 1]
        sa = ss[int_idx]
        sb = ss[int_idx + 1]
        flipped = (sa == sb)
        n_flip_e = int(np.sum(flipped))
        dots = np.sum(fn[fa] * fn[fb], axis=1)
        # Align normal sign on flipped pairs to measure true geometric bending angle
        dots_aligned = np.where(flipped, -dots, dots)
        dih = np.degrees(np.arccos(np.clip(dots_aligned, -1.0, 1.0)))
        mean_dih = float(np.mean(dih))
        p90_dih = float(np.percentile(dih, 90))
        fold_pct = float(100.0 * np.mean(dih > 120.0))
    else:
        n_flip_e = 0
        mean_dih = None
        p90_dih = None
        fold_pct = None

    # --- Standard Academic Geometric Metrics ---
    # Area-weighted uniform surface sampling (40K samples)
    n_samp = 40000
    probs = areas / tot_area
    f_idx = rng.choice(len(faces), size=n_samp, p=probs)
    r1 = np.sqrt(rng.random(n_samp))
    r2 = rng.random(n_samp)
    w0 = (1.0 - r1)[:, None]
    w1 = (r1 * (1.0 - r2))[:, None]
    w2 = (r1 * r2)[:, None]
    samp_pts = w0 * v0[f_idx] + w1 * v1[f_idx] + w2 * v2[f_idx]
    samp_n = fn[f_idx]

    # Subsample ref if huge (>80K) for speed
    if len(ref_pts) > 80000:
        ridx = rng.choice(len(ref_pts), size=80000, replace=False)
        r_eval = ref_pts[ridx]
        rn_eval = ref_normals[ridx]
    else:
        r_eval = ref_pts
        rn_eval = ref_normals

    t_ref = cKDTree(r_eval)
    t_mesh = cKDTree(samp_pts)
    d_m2r, idx_m2r = t_ref.query(samp_pts, workers=-1)
    d_r2m, idx_r2m = t_mesh.query(r_eval, workers=-1)

    cd = float(0.5 * (d_m2r.mean() + d_r2m.mean()) * 1000.0)
    rms = float(math.sqrt(0.5 * (float(np.mean(d_m2r * d_m2r)) + float(np.mean(d_r2m * d_r2m)))) * 1000.0)
    p95 = float(max(np.percentile(d_m2r, 95), np.percentile(d_r2m, 95)) * 1000.0)
    hd = float(max(float(d_m2r.max()), float(d_r2m.max())) * 1000.0)

    def _f1(tau: float) -> float:
        prec = float(np.mean(d_m2r <= tau))
        rec = float(np.mean(d_r2m <= tau))
        return float(100.0 * (2.0 * prec * rec / (prec + rec))) if (prec + rec) > 0 else 0.0

    f1_025 = _f1(0.0025)
    f1_05 = _f1(0.0050)
    f1_10 = _f1(0.0100)

    # Unsigned normal consistency (invariant to arbitrary global flip)
    nc1 = float(np.mean(np.abs(np.sum(samp_n * rn_eval[idx_m2r], axis=1))))
    nc2 = float(np.mean(np.abs(np.sum(rn_eval * samp_n[idx_r2m], axis=1))))
    nc = 0.5 * (nc1 + nc2)

    return {
        "cd": round(cd, 3),
        "rms": round(rms, 3),
        "p95": round(p95, 3),
        "hd": round(hd, 3),
        "f1_025": round(f1_025, 2),
        "f1_05": round(f1_05, 2),
        "f1_10": round(f1_10, 2),
        "nc": round(nc, 4),
        "mean_min_ang": round(mean_min_ang, 2),
        "p05_min_ang": round(p05_min_ang, 2),
        "mean_q": round(mean_q, 4),
        "sliver_pct": round(sliver_pct, 2),
        "edge_cv": round(edge_cv, 3),
        "mean_dih": round(mean_dih, 2) if mean_dih is not None else None,
        "p90_dih": round(p90_dih, 2) if p90_dih is not None else None,
        "fold_pct": round(fold_pct, 2) if fold_pct is not None else None,
        "n_comp": n_comp,
        "extra_comp": extra_comp,
        "giant_comp_pct": round(giant_comp_pct, 2),
        "n_bnd_loops": n_bnd_loops,
        "n_flip_e": n_flip_e,
    }


def load_cloud_o3d(path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float64)
    # Deduplicate NaNs/Infs
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return pts


def build_datasets(work_dir: Path):
    """Build 13 diverse normalized datasets across 4 tracks."""
    rng = np.random.default_rng(42)
    datasets = []

    def add_ds(key, label, track, is_open, chi_gt, pts_in, pts_gt=None):
        p_norm, r_norm = normalize_cloud(pts_in, pts_gt if pts_gt is not None else pts_in)
        ply_path = work_dir / f"{key}.ply"
        write_ply_bin_le(ply_path, p_norm)
        ref_n = estimate_ref_normals(r_norm)
        datasets.append({
            "key": key,
            "label": label,
            "track": track,
            "is_open": is_open,
            "chi_gt": chi_gt,
            "n_pts": len(p_norm),
            "ply_path": ply_path,
            "pts_in": p_norm,
            "pts_gt": r_norm,
            "ref_n": ref_n,
        })

    # Track 1: Classic Real Closed Scans (Stanford)
    arma_full = load_cloud_o3d(PCC_DATA / "raw/stanford/Armadillo.ply")
    arma_50k = arma_full[rng.choice(len(arma_full), 50000, replace=False)]
    add_ds("stanford_armadillo", "Armadillo (50K)", "Closed Scans", False, 2, arma_50k, arma_full)

    bunny_full = load_cloud_o3d(PCC_DATA / "raw/stanford/bunny/reconstruction/bun_zipper.ply")
    add_ds("stanford_bunny", "Bunny (35.9K)", "Closed Scans", False, 2, bunny_full, bunny_full)

    dragon_full = load_cloud_o3d(PCC_DATA / "raw/stanford/dragon_recon/dragon_vrip.ply")
    dragon_50k = dragon_full[rng.choice(len(dragon_full), 50000, replace=False)]
    add_ds("stanford_dragon", "Dragon (50K, g=1)", "Closed Scans", False, 0, dragon_50k, dragon_full)

    # Track 2: Damaged & Noisy Stress Scans
    # Armadillo Hole + 0.35% noise (carve realistic front-chest occlusion + 0.35% Gaussian noise)
    a_norm, a_gt = normalize_cloud(arma_50k, arma_full)
    a_span = float(np.max(a_gt.max(axis=0) - a_gt.min(axis=0)))
    rel = a_norm / (0.5 * a_span)
    hole_c = np.array([0.0, 0.05, -0.45])
    keep = np.linalg.norm(rel - hole_c, axis=1) > 0.32
    arma_dmg = a_norm[keep] + rng.normal(0.0, 0.0035, size=(int(keep.sum()), 3))
    add_ds("armadillo_hole_035", "Armadillo Hole+0.35%", "Damaged / Noisy", False, 2, arma_dmg, a_gt)

    b_norm, b_gt = normalize_cloud(bunny_full, bunny_full)
    bunny_noisy = b_norm + rng.normal(0.0, 0.0050, size=b_norm.shape)
    add_ds("bunny_noise_050", "Bunny +0.5% Noise", "Damaged / Noisy", False, 2, bunny_noisy, b_gt)

    noisy_org = load_cloud_o3d(PRESETS_DIR / "noisy_organic.ply")
    # True clean analytic ground-truth surface matching demo/generate_presets.py sample_bumpy_organic
    g_org = rng.normal(size=(40000, 3))
    g_org /= np.linalg.norm(g_org, axis=1, keepdims=True)
    r_org = 0.50 + 0.08 * np.sin(5.0 * g_org[:, 0]) * np.cos(5.0 * g_org[:, 1]) + 0.06 * np.cos(6.0 * g_org[:, 2])
    clean_org_gt = g_org * r_org[:, None]
    add_ds("noisy_organic_050", "Noisy Organic (0.5%)", "Damaged / Noisy", False, 2, noisy_org, clean_org_gt)

    # Track 3: Sharp CAD & High-Genus
    cad_l = load_cloud_o3d(PRESETS_DIR / "cad_l_bracket.ply")
    add_ds("cad_l_bracket", "CAD L-Bracket", "CAD / High-Genus", False, 2, cad_l, cad_l)

    drilled = load_cloud_o3d(PRESETS_DIR / "drilled_cube.ply")
    add_ds("drilled_cube", "Drilled Cube (g=1)", "CAD / High-Genus", False, 0, drilled, drilled)

    trefoil = load_cloud_o3d(PRESETS_DIR / "trefoil_knot.ply")
    add_ds("trefoil_knot", "Trefoil Knot (g=1)", "CAD / High-Genus", False, 0, trefoil, trefoil)

    # Track 4: Real Open Single-View Scans & Airborne LiDAR
    bun_sv = load_cloud_o3d(PCC_DATA / "raw/stanford/bunny/data/bun000.ply")
    add_ds("bunny_single_view", "Bunny Range Scan", "Open / LiDAR", True, None, bun_sv, bun_sv)

    drg_sv = load_cloud_o3d(PCC_DATA / "raw/stanford/dragon_stand/dragonStandRight_0.ply")
    add_ds("dragon_single_view", "Dragon Range Scan", "Open / LiDAR", True, None, drg_sv, drg_sv)

    ahn3_full = load_cloud_o3d(PCC_DATA / "work/ahn3_d16.ply")
    ahn3_40k = ahn3_full[rng.choice(len(ahn3_full), 40000, replace=False)]
    add_ds("ahn3_lidar_urban", "AHN3 Airborne LiDAR", "Open / LiDAR", True, None, ahn3_40k, ahn3_full)

    open_hemi = load_cloud_o3d(PRESETS_DIR / "open_bowl.ply")
    add_ds("open_hemisphere", "Open Hemisphere", "Open / LiDAR", True, 1, open_hemi, open_hemi)

    return datasets


# ---- Method Runners (each outputs obj_path and returns elapsed_ms) ----

def run_sv_ver(ds, out_obj: Path):
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(BIN), "--in", str(ds["ply_path"]), "--out", str(out_obj), "--sv-ver", "--res", "64"],
        capture_output=True, text=True, timeout=90,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-300:])
    return ms


def run_od_gwn(ds, out_obj: Path):
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(BIN), "--in", str(ds["ply_path"]), "--out", str(out_obj), "--res", "64",
         "--no-cad-lock", "--no-analytic-csg", "--no-brep"],
        capture_output=True, text=True, timeout=90,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-300:])
    return ms


def _o3d_oriented_pcd(pts: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=16))
    try:
        pcd.orient_normals_consistent_tangent_plane(15)
    except Exception:
        pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, 2.0]))
    return pcd


def run_open3d_spsr(ds, out_obj: Path):
    t0 = time.perf_counter()
    pcd = _o3d_oriented_pcd(ds["pts_in"])
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
    ms = (time.perf_counter() - t0) * 1000.0
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    write_obj(out_obj, v, f)
    return ms


def run_meshlab_spsr(ds, out_obj: Path):
    t0 = time.perf_counter()
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=ds["pts_in"]))
    ms.compute_normal_for_point_clouds(k=16, smoothiter=2)
    ms.generate_surface_reconstruction_screened_poisson(depth=8)
    m = ms.current_mesh()
    elapsed = (time.perf_counter() - t0) * 1000.0
    write_obj(out_obj, m.vertex_matrix(), m.face_matrix())
    return elapsed


def run_meshlab_rimls(ds, out_obj: Path):
    t0 = time.perf_counter()
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=ds["pts_in"]))
    ms.compute_normal_for_point_clouds(k=16, smoothiter=2)
    ms.generate_marching_cubes_rimls(resolution=128)
    m = ms.current_mesh()
    elapsed = (time.perf_counter() - t0) * 1000.0
    write_obj(out_obj, m.vertex_matrix(), m.face_matrix())
    return elapsed


def run_open3d_bpa(ds, out_obj: Path):
    t0 = time.perf_counter()
    pcd = _o3d_oriented_pcd(ds["pts_in"])
    dists = np.asarray(pcd.compute_nearest_neighbor_distance())
    r = float(np.median(dists))
    radii = o3d.utility.DoubleVector([1.5 * r, 2.5 * r, 4.5 * r])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)
    ms = (time.perf_counter() - t0) * 1000.0
    write_obj(out_obj, np.asarray(mesh.vertices), np.asarray(mesh.triangles))
    return ms


def run_meshlab_apss(ds, out_obj: Path):
    t0 = time.perf_counter()
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=ds["pts_in"]))
    ms.compute_normal_for_point_clouds(k=16, smoothiter=2)
    ms.generate_marching_cubes_apss(resolution=128)
    m = ms.current_mesh()
    elapsed = (time.perf_counter() - t0) * 1000.0
    write_obj(out_obj, m.vertex_matrix(), m.face_matrix())
    return elapsed


METHODS = [
    ("sv_ver", "SV-VER++ (Ours)", run_sv_ver),
    ("od_gwn", "OD-GWN (Ours Base)", run_od_gwn),
    ("o3d_spsr", "Open3D SPSR (d=8)", run_open3d_spsr),
    ("ml_spsr", "MeshLab SPSR (d=8)", run_meshlab_spsr),
    ("ml_apss", "MeshLab APSS (SIG'07)", run_meshlab_apss),
    ("ml_rimls", "MeshLab RIMLS (EG'09)", run_meshlab_rimls),
    ("o3d_bpa", "Open3D BPA (TVCG'99)", run_open3d_bpa),
]


# ---- Fast 2x2 SSAA Soft-Phong Software Renderer for Visual Plate ----

def render_mesh_tile(verts: np.ndarray, faces: np.ndarray, yaw_deg: float, pitch_deg: float, size: int = 340) -> Image.Image:
    W = H = size * 2
    bg = np.full((H, W, 3), 248, dtype=np.uint8)
    if len(verts) == 0 or len(faces) == 0:
        return Image.fromarray(bg).resize((size, size), Image.LANCZOS)

    c = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    span = float(np.max(verts.max(axis=0) - verts.min(axis=0)))
    v = (verts - c) / max(span, 1e-9)

    ry = math.radians(yaw_deg)
    rp = math.radians(pitch_deg)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(rp), -math.sin(rp)], [0, math.sin(rp), math.cos(rp)]])
    vr = (v @ Ry.T) @ Rx.T

    # Project orthographic
    scale = 0.41 * W
    px = vr[:, 0] * scale + W * 0.5
    py = -vr[:, 1] * scale + H * 0.5
    pz = vr[:, 2]

    # Per-vertex smooth normals
    v0 = vr[faces[:, 0]]
    v1 = vr[faces[:, 1]]
    v2 = vr[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_u = fn / np.maximum(fl, 1e-12)

    # Color per face (two-sided lighting for open scans!)
    l1 = np.array([0.45, 0.55, 0.70]); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.50, -0.25, 0.65]); l2 /= np.linalg.norm(l2)
    nd1 = np.abs(fn_u @ l1)
    nd2 = np.abs(fn_u @ l2)
    spec = np.power(np.clip(np.abs(fn_u @ np.array([0.25, 0.35, 0.90])), 0.0, 1.0), 22.0) * 0.25
    shade = np.clip(0.24 + 0.62 * nd1 + 0.18 * nd2, 0.0, 1.0)
    base_rgb = np.array([118.0, 174.0, 224.0])
    col = np.clip(base_rgb[None, :] * shade[:, None] + 255.0 * spec[:, None], 0, 255).astype(np.uint8)

    # Painter's algorithm with PIL polygon drawing (fast & clean even for 300K tris!)
    # Subsample/sort back-to-front by face z-centroid
    fz = (pz[faces[:, 0]] + pz[faces[:, 1]] + pz[faces[:, 2]]) / 3.0
    order = np.argsort(fz)
    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)
    p0x, p0y = px[faces[:, 0]], py[faces[:, 0]]
    p1x, p1y = px[faces[:, 1]], py[faces[:, 1]]
    p2x, p2y = px[faces[:, 2]], py[faces[:, 2]]
    for fi in order:
        c_rgb = (int(col[fi, 0]), int(col[fi, 1]), int(col[fi, 2]))
        draw.polygon(
            [(float(p0x[fi]), float(p0y[fi])), (float(p1x[fi]), float(p1y[fi])), (float(p2x[fi]), float(p2y[fi]))],
            fill=c_rgb,
        )
    return img.resize((size, size), Image.LANCZOS)


def build_visual_plate(saved_meshes: dict, results_map: dict, out_path: Path):
    rows = [
        ("armadillo_hole_035", "Armadillo Hole+0.35%", 180.0, 8.0),
        ("bunny_noise_050", "Bunny +0.5% Noise", 20.0, 10.0),
        ("drilled_cube", "Drilled Cube (g=1)", 38.0, 26.0),
        ("bunny_single_view", "Bunny Open Scan", 15.0, 10.0),
        ("open_hemisphere", "Open Hemisphere", 35.0, -32.0),
    ]
    cols = [
        ("sv_ver", "SV-VER++ (Ours)"),
        ("o3d_spsr", "Open3D SPSR"),
        ("ml_spsr", "MeshLab SPSR"),
        ("ml_apss", "MeshLab APSS"),
        ("ml_rimls", "MeshLab RIMLS"),
        ("o3d_bpa", "Open3D BPA"),
    ]
    tile = 260
    pad_x, pad_y = 14, 16
    left_w, top_h, cap_h = 180, 42, 34
    W = left_w + len(cols) * (tile + pad_x) + pad_x
    H = top_h + len(rows) * (tile + cap_h + pad_y) + pad_y
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 17)
        f_row = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 15)
        f_cap = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 12)
    except Exception:
        f_title = f_row = f_cap = ImageFont.load_default()

    for ci, (mkey, mlabel) in enumerate(cols):
        cx = left_w + ci * (tile + pad_x) + tile // 2
        draw.text((cx, 12), mlabel, fill=(20, 28, 42), font=f_title, anchor="ma")

    for ri, (dkey, dlabel, yaw, pitch) in enumerate(rows):
        ry = top_h + ri * (tile + cap_h + pad_y)
        draw.text((14, ry + tile // 2), dlabel, fill=(25, 35, 52), font=f_row, anchor="lm")
        for ci, (mkey, _) in enumerate(cols):
            rx = left_w + ci * (tile + pad_x)
            obj_path = saved_meshes.get((dkey, mkey))
            if obj_path and obj_path.exists():
                v, f = load_obj(obj_path)
                im = render_mesh_tile(v, f, yaw, pitch, size=tile)
            else:
                im = Image.new("RGB", (tile, tile), (242, 244, 248))
            canvas.paste(im, (rx, ry))
            draw.rectangle([rx, ry, rx + tile - 1, ry + tile - 1], outline=(205, 213, 225), width=1)
            rec = results_map.get((dkey, mkey), {})
            cd = rec.get("cd")
            si = rec.get("si", -1)
            be = rec.get("bnd_e", -1)
            chi = rec.get("chi", 0)
            cd_s = f"CD={cd:.2f}" if cd is not None else "FAIL"
            stat = f"{cd_s} | SI={si} | BE={be}"
            c_txt = (15, 118, 110) if (si == 0 and rec.get("zero_defect")) else (180, 50, 50)
            draw.text((rx + tile // 2, ry + tile + 14), stat, fill=c_txt, font=f_cap, anchor="mm")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"\nSaved visual comparison plate: {out_path} ({W}x{H})")


def main():
    work_dir = Path(tempfile.mkdtemp(prefix="p2m_svver_famous_"))
    print(f"Work dir: {work_dir}")
    datasets = build_datasets(work_dir)
    print(f"Prepared {len(datasets)} datasets x {len(METHODS)} methods = {len(datasets)*len(METHODS)} live runs\n")

    results = []
    results_map = {}
    saved_meshes = {}
    rng = np.random.default_rng(12345)

    plate_keys = {"armadillo_hole_035", "bunny_noise_050", "drilled_cube", "bunny_single_view", "open_hemisphere"}

    for ds in datasets:
        print(f"=== [{ds['track']}] {ds['label']} (pts={ds['n_pts']}, open={ds['is_open']}) ===")
        for mkey, mlabel, mfn in METHODS:
            out_obj = work_dir / f"{ds['key']}__{mkey}.obj"
            err = None
            t_ms = None
            try:
                t_ms = mfn(ds, out_obj)
            except Exception as e:
                err = str(e)[:140]

            if err is None and out_obj.exists():
                aud = audit_obj_exact(out_obj)
                v, f = load_obj(out_obj)
                met = compute_metrics(v, f, ds["pts_gt"], ds["ref_n"], rng)
            else:
                aud = {"verts": 0, "tris": 0, "si": -1, "bnd_e": -1, "nme": -1, "nmv": -1, "deg": -1, "chi": 0, "wt": False}
                met = _empty_metrics()

            if ds["is_open"]:
                zero_defect = (aud["tris"] >= 4 and aud["si"] == 0 and aud["nme"] == 0 and aud["deg"] == 0)
            else:
                zero_defect = (aud["tris"] >= 4 and aud["si"] == 0 and aud["bnd_e"] == 0 and aud["nme"] == 0 and aud["deg"] == 0)

            n_flip = met.get("n_flip_e")
            strict_manifold = bool(zero_defect and aud["nmv"] == 0 and n_flip == 0)
            chi_gt = ds["chi_gt"]
            chi_err = abs(aud["chi"] - chi_gt) if (chi_gt is not None and aud["tris"] >= 4) else None
            exact_chi = bool(aud["chi"] == chi_gt and aud["tris"] >= 4) if chi_gt is not None else None
            expected_loops_ok = (
                (met.get("n_bnd_loops") == 0) if not ds["is_open"]
                else (met.get("n_bnd_loops") == 1 if ds["key"] == "open_hemisphere" else True)
            )
            exact_topo = (
                bool(strict_manifold and met.get("n_comp") == 1 and exact_chi and expected_loops_ok)
                if chi_gt is not None else None
            )
            total_defects = (
                int(aud["si"] + aud["nme"] + aud["nmv"] + aud["deg"] + (n_flip or 0) + (0 if ds["is_open"] else aud["bnd_e"]))
                if aud["tris"] >= 4 else None
            )

            rec = {
                "dataset": ds["key"],
                "label": ds["label"],
                "track": ds["track"],
                "is_open": ds["is_open"],
                "chi_gt": chi_gt,
                "n_pts": ds["n_pts"],
                "method": mkey,
                "method_label": mlabel,
                "time_ms": round(t_ms, 1) if t_ms is not None else None,
                "tris": aud["tris"],
                "si": aud["si"],
                "bnd_e": aud["bnd_e"],
                "nme": aud["nme"],
                "nmv": aud["nmv"],
                "deg": aud["deg"],
                "chi": aud["chi"],
                "chi_err": chi_err,
                "exact_chi": exact_chi,
                "exact_topo": exact_topo,
                "wt": aud["wt"],
                "zero_defect": zero_defect,
                "strict_manifold": strict_manifold,
                "total_defects": total_defects,
                **met,
                "error": err,
            }
            results.append(rec)
            results_map[(ds["key"], mkey)] = rec

            if ds["key"] in plate_keys and out_obj.exists():
                saved_meshes[(ds["key"], mkey)] = out_obj
            elif out_obj.exists():
                out_obj.unlink(missing_ok=True)

            zd_tag = "PASS" if zero_defect else "FAIL"
            print(
                f"  {mlabel:24s} | {str(rec['time_ms']):>7s}ms | tris={rec['tris']:>7d} | "
                f"CD={str(rec['cd']):>6s} RMS={str(rec['rms']):>6s} HD={str(rec['hd']):>6s} F1@25={str(rec['f1_025']):>5s}% NC={str(rec['nc']):>6s} | "
                f"Q={str(rec['mean_q']):>6s} Ang={str(rec['mean_min_ang']):>5s} Fold={str(rec['fold_pct']):>5s}% | "
                f"SI={rec['si']:>4d} BE={rec['bnd_e']:>5d} NME={rec['nme']:>4d} NMV={rec['nmv']:>4d} Flip={str(rec['n_flip_e']):>4s} "
                f"Comp={rec['n_comp']:>4d} Loop={str(rec['n_bnd_loops']):>4s} chi={rec['chi']:>4d} [{zd_tag}]"
                + (f" ERR:{err}" if err else "")
            )
        print()

    # Build summary aggregates per method
    def _mean(vals, nd=3):
        v = [x for x in vals if x is not None]
        return round(float(np.mean(v)), nd) if v else None

    def _med(vals, nd=3):
        v = [x for x in vals if x is not None]
        return round(float(np.median(v)), nd) if v else None

    summary = []
    for mkey, mlabel, _ in METHODS:
        rows = [r for r in results if r["method"] == mkey]
        closed = [r for r in rows if not r["is_open"]]
        opens = [r for r in rows if r["is_open"]]
        known_chi = [r for r in rows if r["chi_gt"] is not None]
        summary.append({
            "method": mkey,
            "method_label": mlabel,
            # Pillar 1: Topological Cleanliness
            "zd_all": sum(1 for r in rows if r["zero_defect"]),
            "zd_closed": sum(1 for r in closed if r["zero_defect"]),
            "zd_open": sum(1 for r in opens if r["zero_defect"]),
            "strict_mf_all": sum(1 for r in rows if r["strict_manifold"]),
            "si0_all": sum(1 for r in rows if r["si"] == 0 and r["tris"] >= 4),
            "wt_closed": sum(1 for r in closed if r["bnd_e"] == 0 and r["tris"] >= 4),
            "orient_ok_all": sum(1 for r in rows if r["n_flip_e"] == 0 and r["tris"] >= 4),
            "single_comp_all": sum(1 for r in rows if r["n_comp"] == 1),
            "exact_chi_n": sum(1 for r in known_chi if r["exact_chi"]),
            "exact_topo_n": sum(1 for r in known_chi if r["exact_topo"]),
            "n_known_chi": len(known_chi),
            "mean_chi_err": _mean([r["chi_err"] for r in known_chi], 2),
            "mean_extra_comp": _mean([r["extra_comp"] for r in rows], 2),
            "mean_giant_comp_pct": _mean([r["giant_comp_pct"] for r in rows], 2),
            "mean_bnd_loops_closed": _mean([r["n_bnd_loops"] for r in closed], 2),
            "mean_bnd_loops_open": _mean([r["n_bnd_loops"] for r in opens], 2),
            "total_defects_sum": int(sum(r["total_defects"] for r in rows if r["total_defects"] is not None)),
            "median_defects": _med([r["total_defects"] for r in rows], 1),
            # Pillar 2: Mesh Element Quality & Smoothness
            "mean_q": _mean([r["mean_q"] for r in rows], 4),
            "mean_min_ang": _mean([r["mean_min_ang"] for r in rows], 2),
            "mean_p05_min_ang": _mean([r["p05_min_ang"] for r in rows], 2),
            "mean_sliver_pct": _mean([r["sliver_pct"] for r in rows], 2),
            "mean_edge_cv": _mean([r["edge_cv"] for r in rows], 3),
            "mean_dih": _mean([r["mean_dih"] for r in rows], 2),
            "mean_fold_pct": _mean([r["fold_pct"] for r in rows], 2),
            # Pillar 3: Standard Academic Geometric Accuracy
            "n_all": len(rows),
            "n_closed": len(closed),
            "n_open": len(opens),
            "mean_cd_all": _mean([r["cd"] for r in rows], 3),
            "mean_cd_closed": _mean([r["cd"] for r in closed], 3),
            "mean_cd_open": _mean([r["cd"] for r in opens], 3),
            "mean_rms_all": _mean([r["rms"] for r in rows], 3),
            "mean_rms_closed": _mean([r["rms"] for r in closed], 3),
            "mean_p95_all": _mean([r["p95"] for r in rows], 3),
            "mean_hd_all": _mean([r["hd"] for r in rows], 3),
            "mean_hd_closed": _mean([r["hd"] for r in closed], 3),
            "mean_f1_025": _mean([r["f1_025"] for r in rows], 2),
            "mean_f1_05": _mean([r["f1_05"] for r in rows], 2),
            "mean_f1_10": _mean([r["f1_10"] for r in rows], 2),
            "mean_nc": _mean([r["nc"] for r in rows], 4),
            # Pillar 4: Efficiency
            "median_time_ms": _med([r["time_ms"] for r in rows], 1),
            "mean_time_ms": _mean([r["time_ms"] for r in rows], 1),
        })

    print("=== AGGREGATE SUMMARY (13 DATASETS: 9 CLOSED + 4 OPEN/LIDAR) ===")
    for s in summary:
        print(
            f"{s['method_label']:22s} | ZD={s['zd_all']:2d}/13 SMF={s['strict_mf_all']:2d}/13 "
            f"Topo={s['exact_topo_n']:2d}/{s['n_known_chi']} Comp1={s['single_comp_all']:2d}/13 "
            f"Loops(cl/op)={s['mean_bnd_loops_closed']}/{s['mean_bnd_loops_open']} DefSum={s['total_defects_sum']:>7d} | "
            f"Q={s['mean_q']} Ang={s['mean_min_ang']} Sliv={s['mean_sliver_pct']}% CV={s['mean_edge_cv']} Fold={s['mean_fold_pct']}% | "
            f"CD={s['mean_cd_all']} RMS={s['mean_rms_all']} HD={s['mean_hd_all']} F1@25={s['mean_f1_025']}% F1@50={s['mean_f1_05']}% NC={s['mean_nc']} | "
            f"med={s['median_time_ms']}ms"
        )

    OUT_JSON.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {OUT_JSON}")

    build_visual_plate(saved_meshes, results_map, OUT_PLATE)


if __name__ == "__main__":
    main()
