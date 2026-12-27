#!/usr/bin/env python3
# Copyright 2026 PointToMesh-study contributors
# Licensed under the Apache License, Version 2.0
"""Phase 11 Comprehensive External Benchmark Suite.

Evaluates PointToMesh-study (Phase 10 optimized OD-GWN + Weingarten-CSG + SubSec-1M)
against external SOTA baselines (Open3D 0.20 SPSR/BPA, PCL 1.14 Poisson/GP3/MCHoppe)
across four tracks:
  - Track A: Famous / Real Organic & High-Genus Meshes (unoriented 30K-50K pts)
  - Track B: Sharp Polyhedral & Mixed Analytic-CAD (incl. Fandisk + CSG shapes)
  - Track C: Robustness Stress Matrix (Sparsity 3K-5K & Noise 0.5%-1.0%)
  - Track D: Massive-Scale 1M-Point & Real Laser Scan (Armadillo-1M & Eagle-797K)

Every output mesh from every method is exhaustively audited by the exact same
independent binary `p2m_audit_obj` (exact FixedInt `orient3d_exact` predicates:
SI, BndE, NME, NMV, Deg, Chi, WT).
"""
import argparse
import json
import math
import os
import subprocess
import time
import urllib.request
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree


def run_json_cmd(cmd, timeout=180):
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, shell=True, text=True, capture_output=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return {"error": f"TIMEOUT>{timeout}s", "wall_ms": timeout * 1000.0}
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-300:]
        return {"error": f"RC={proc.returncode}: {err}", "wall_ms": wall_ms}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            d = json.loads(line)
            d["wall_ms"] = wall_ms
            return d
    return {"error": f"NO_JSON: {proc.stdout[-200:]}", "wall_ms": wall_ms}


def write_binary_ply_xyz(path, pts):
    pts = np.asarray(pts, dtype=np.float32)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    o3d.io.write_point_cloud(path, pcd, write_ascii=False)


def normalize_mesh_o3d(mesh):
    verts = np.asarray(mesh.vertices)
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    center = 0.5 * (lo + hi)
    extent = float(np.max(hi - lo))
    if extent > 1e-12:
        verts = (verts - center) * (1.2 / extent)
        mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_triangle_normals()
    return mesh


def trimesh_to_o3d(tm):
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(np.asarray(tm.vertices, dtype=np.float64))
    m.triangles = o3d.utility.Vector3iVector(np.asarray(tm.faces, dtype=np.int32))
    m.compute_triangle_normals()
    return m


def download_if_needed(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 100:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PointToMesh-study-bench/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if len(data) < 100:
            return False
        with open(dst, "wb") as f:
            f.write(data)
        return True
    except Exception as e:
        print(f"[WARN] Download failed for {url}: {e}", flush=True)
        return False


def build_analytic_cad_meshes():
    """Construct exact watertight polyhedral & mixed analytic-CAD GT meshes."""
    meshes = {}

    # 1. Rotated Cube (off-axis Euler 23, 37, 19 deg)
    cube = o3d.geometry.TriangleMesh.create_box(1.04, 1.04, 1.04)
    cube.translate([-0.52, -0.52, -0.52])
    R = cube.get_rotation_matrix_from_xyz(np.deg2rad([23.0, 37.0, 19.0]))
    cube.rotate(R, center=[0, 0, 0])
    cube.compute_triangle_normals()
    meshes["cad_rotated_cube"] = (cube, 20000, 2)

    # 2. Non-convex L-Bracket (exact watertight polygon extrusion)
    from shapely.geometry import Polygon
    poly_l = Polygon([(0, 0), (1.0, 0), (1.0, 0.45), (0.45, 0.45), (0.45, 1.0), (0, 1.0)])
    tm_l = trimesh.creation.extrude_polygon(poly_l, height=0.6)
    meshes["cad_l_bracket"] = (normalize_mesh_o3d(trimesh_to_o3d(tm_l)), 25000, 2)

    # 3. Thin Plate (20:1 aspect ratio)
    plate = o3d.geometry.TriangleMesh.create_box(1.2, 1.2, 0.06)
    plate.translate([-0.6, -0.6, -0.03])
    plate.compute_triangle_normals()
    meshes["thin_plate_20to1"] = (plate, 25000, 2)

    # 4. Acute Wedge (20 degree dihedral angle)
    ang = math.radians(20.0)
    poly_w = Polygon([(0.0, 0.0), (1.2, 0.0), (1.2 * math.cos(ang), 1.2 * math.sin(ang))])
    tm_w = trimesh.creation.extrude_polygon(poly_w, height=0.8)
    meshes["acute_wedge_20deg"] = (normalize_mesh_o3d(trimesh_to_o3d(tm_w)), 25000, 2)

    # 5. Tilted Closed Cylinder (planes + outer cylinder)
    tm_cyl = trimesh.creation.cylinder(radius=0.42, height=1.1, sections=128)
    R_cyl = trimesh.transformations.euler_matrix(
        math.radians(17.0), math.radians(29.0), math.radians(11.0)
    )
    tm_cyl.apply_transform(R_cyl)
    meshes["csg_cylinder"] = (normalize_mesh_o3d(trimesh_to_o3d(tm_cyl)), 25000, 2)

    # 6. Genus-1 Hollow Cylindrical Ring (outer cyl + inner cyl + 2 planar caps, chi=0)
    tm_ring = trimesh.creation.annulus(r_min=0.25, r_max=0.55, height=0.45, sections=128)
    meshes["genus1_ring"] = (normalize_mesh_o3d(trimesh_to_o3d(tm_ring)), 25000, 0)

    # 7. Drilled Cube (box minus through-cylinder, chi=0) via exact polygonal extrusion
    box_poly = Polygon([(-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)])
    theta = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    hole = [(0.28 * math.cos(t), 0.28 * math.sin(t)) for t in theta[::-1]]
    drilled_poly = Polygon(box_poly.exterior.coords, [hole])
    tm_drilled = trimesh.creation.extrude_polygon(drilled_poly, height=1.2)
    meshes["drilled_cube"] = (normalize_mesh_o3d(trimesh_to_o3d(tm_drilled)), 30000, 0)

    # 8. Sphere-Cut Cube (box with spherical boolean indentation, chi=2)
    # Build exact analytical sampling mesh via dense marching cubes on exact CSG SDF
    # so zero external boolean engine (manifold3d/blender) is required!
    res = 128
    lin = np.linspace(-0.75, 0.75, res)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    # Box [-0.55, 0.55]^3 minus sphere centered at (0.45, 0.45, 0.45) radius 0.42
    qx = np.abs(X) - 0.55
    qy = np.abs(Y) - 0.55
    qz = np.abs(Z) - 0.55
    d_box = (
        np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
        + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
    )
    d_sph = np.sqrt((X - 0.45) ** 2 + (Y - 0.45) ** 2 + (Z - 0.45) ** 2) - 0.42
    sdf = np.maximum(d_box, -d_sph)
    try:
        from skimage.measure import marching_cubes
        v_mc, f_mc, _, _ = marching_cubes(sdf, level=0.0, spacing=(lin[1] - lin[0],) * 3)
        v_mc = v_mc + np.array([-0.75, -0.75, -0.75])
        m_sc = o3d.geometry.TriangleMesh()
        m_sc.vertices = o3d.utility.Vector3dVector(v_mc)
        m_sc.triangles = o3d.utility.Vector3iVector(f_mc)
        m_sc.compute_triangle_normals()
        meshes["sphere_cut_cube"] = (m_sc, 30000, 2)
    except Exception:
        pass

    return meshes


def sample_sphere_cut_cube_exact(n_pts=30000, seed=42):
    """Exact rejection-sampled points directly on the analytic CSG boundary:
    Box [-0.55, 0.55]^3 \\ Sphere((0.45, 0.45, 0.45), R=0.42)."""
    rng = np.random.default_rng(seed)
    c = np.array([0.45, 0.45, 0.45])
    R = 0.42
    pts = []
    # Sample box faces outside sphere
    while len(pts) < int(n_pts * 0.85):
        face = rng.integers(0, 6, size=40000)
        u = rng.uniform(-0.55, 0.55, size=40000)
        v = rng.uniform(-0.55, 0.55, size=40000)
        p = np.zeros((40000, 3))
        for fi in range(6):
            m = face == fi
            ax = fi // 2
            sgn = -0.55 if (fi % 2 == 0) else 0.55
            other = [0, 1, 2]
            other.remove(ax)
            p[m, ax] = sgn
            p[m, other[0]] = u[m]
            p[m, other[1]] = v[m]
        keep = np.linalg.norm(p - c, axis=1) > R + 1e-4
        pts.extend(p[keep].tolist())
    pts_box = np.array(pts[: int(n_pts * 0.85)])
    # Sample sphere surface inside box
    spts = []
    while len(spts) < n_pts - len(pts_box):
        g = rng.normal(size=(20000, 3))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        p = c + R * g
        keep = np.all(np.abs(p) < 0.55 - 1e-4, axis=1)
        spts.extend(p[keep].tolist())
    pts_sph = np.array(spts[: n_pts - len(pts_box)])
    return np.vstack([pts_box, pts_sph])


def prepare_datasets(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    datasets = []

    # --- TRACK A: Famous / Real Organic & High-Genus Meshes ---
    o3d_real = [
        ("stanford_bunny", lambda: o3d.data.BunnyMesh().path, 35000, 2),
        ("stanford_armadillo", lambda: o3d.data.ArmadilloMesh().path, 50000, 2),
        ("trefoil_knot", lambda: o3d.data.KnotMesh().path, 35000, 0),
    ]
    for name, loader, npts, chi_gt in o3d_real:
        gt_obj = os.path.join(data_dir, f"{name}_gt.obj")
        ply = os.path.join(data_dir, f"{name}_raw.ply")
        m = normalize_mesh_o3d(o3d.io.read_triangle_mesh(loader()))
        o3d.io.write_triangle_mesh(gt_obj, m)
        rng = np.random.default_rng(42)
        np.random.seed(42)
        pcd = m.sample_points_uniformly(number_of_points=npts)
        write_binary_ply_xyz(ply, np.asarray(pcd.points))
        datasets.append({
            "track": "A_Organic", "name": name, "ply": ply, "gt_obj": gt_obj,
            "is_cad": False, "chi_gt": chi_gt, "n_pts": npts,
        })

    # External libigl-tutorial-data meshes (diverse real benchmarks incl. genus-4 fertility & fandisk!)
    libigl_base = "https://raw.githubusercontent.com/libigl/libigl-tutorial-data/master"
    libigl_specs = [
        ("A_Organic", "fertility_g4", "fertility.off", 50000, False, -6),   # genus 4 => chi = 2 - 2*4 = -6
        ("A_Organic", "rocker_arm_g1", "rocker-arm.off", 50000, False, 0),  # genus 1 => chi = 0
        ("A_Organic", "cow", "cow.off", 40000, False, 2),
        ("A_Organic", "bumpy", "bumpy.off", 40000, False, 2),
        ("A_Organic", "cheburashka", "cheburashka.off", 40000, False, 2),
        ("B_CAD", "fandisk", "fandisk.off", 40000, True, 2),
    ]
    for track, name, fname, npts, is_cad, chi_gt in libigl_specs:
        raw_dl = os.path.join(data_dir, fname)
        if download_if_needed(f"{libigl_base}/{fname}", raw_dl):
            try:
                tm = trimesh.load(raw_dl, force="mesh")
                if len(tm.faces) > 100:
                    m = normalize_mesh_o3d(trimesh_to_o3d(tm))
                    gt_obj = os.path.join(data_dir, f"{name}_gt.obj")
                    ply = os.path.join(data_dir, f"{name}_raw.ply")
                    o3d.io.write_triangle_mesh(gt_obj, m)
                    np.random.seed(42)
                    pcd = m.sample_points_uniformly(number_of_points=npts)
                    write_binary_ply_xyz(ply, np.asarray(pcd.points))
                    datasets.append({
                        "track": track, "name": name, "ply": ply, "gt_obj": gt_obj,
                        "is_cad": is_cad, "chi_gt": chi_gt, "n_pts": npts,
                    })
                    print(f"[DATA] Prepared external mesh: {name} ({len(m.triangles)} GT tris)", flush=True)
            except Exception as e:
                print(f"[WARN] Failed loading {fname}: {e}", flush=True)

    # --- TRACK B: Sharp Polyhedral & Mixed Analytic-CAD ---
    cad_meshes = build_analytic_cad_meshes()
    for name, (m, npts, chi_gt) in cad_meshes.items():
        gt_obj = os.path.join(data_dir, f"{name}_gt.obj")
        ply = os.path.join(data_dir, f"{name}_raw.ply")
        o3d.io.write_triangle_mesh(gt_obj, m)
        if name == "sphere_cut_cube":
            pts = sample_sphere_cut_cube_exact(npts, seed=42)
            write_binary_ply_xyz(ply, pts)
        else:
            np.random.seed(42)
            pcd = m.sample_points_uniformly(number_of_points=npts)
            write_binary_ply_xyz(ply, np.asarray(pcd.points))
        datasets.append({
            "track": "B_CAD", "name": name, "ply": ply, "gt_obj": gt_obj,
            "is_cad": True, "chi_gt": chi_gt, "n_pts": npts,
        })

    # --- TRACK C: Robustness Stress Matrix (Sparsity & Noise on Bunny & Armadillo) ---
    bunny_gt = os.path.join(data_dir, "stanford_bunny_gt.obj")
    arm_gt = os.path.join(data_dir, "stanford_armadillo_gt.obj")
    m_bunny = o3d.io.read_triangle_mesh(bunny_gt)
    m_arm = o3d.io.read_triangle_mesh(arm_gt)
    b_diag = float(np.linalg.norm(m_bunny.get_max_bound() - m_bunny.get_min_bound()))
    a_diag = float(np.linalg.norm(m_arm.get_max_bound() - m_arm.get_min_bound()))

    stress_specs = [
        ("bunny_sparse_3k", m_bunny, bunny_gt, 3000, 0.0, b_diag, 2),
        ("bunny_noise_0.5pct", m_bunny, bunny_gt, 35000, 0.005, b_diag, 2),
        ("bunny_noise_1.0pct", m_bunny, bunny_gt, 35000, 0.010, b_diag, 2),
        ("armadillo_sparse_5k", m_arm, arm_gt, 5000, 0.0, a_diag, 2),
        ("armadillo_noise_0.5pct", m_arm, arm_gt, 40000, 0.005, a_diag, 2),
    ]
    for name, mesh_gt, gt_path, npts, sigma_frac, diag, chi_gt in stress_specs:
        ply = os.path.join(data_dir, f"{name}_raw.ply")
        np.random.seed(123)
        pcd = mesh_gt.sample_points_uniformly(number_of_points=npts)
        pts = np.asarray(pcd.points)
        if sigma_frac > 0.0:
            rng = np.random.default_rng(123)
            pts = pts + rng.normal(0.0, sigma_frac * diag, size=pts.shape)
        write_binary_ply_xyz(ply, pts)
        datasets.append({
            "track": "C_Stress", "name": name, "ply": ply, "gt_obj": gt_path,
            "is_cad": False, "chi_gt": chi_gt, "n_pts": npts,
        })

    # --- TRACK D: Massive-Scale 1M-Point & Real Laser Scan ---
    ply_1m = os.path.join(data_dir, "armadillo_1M_raw.ply")
    np.random.seed(7)
    pcd_1m = m_arm.sample_points_uniformly(number_of_points=1_000_000)
    write_binary_ply_xyz(ply_1m, np.asarray(pcd_1m.points))
    datasets.append({
        "track": "D_Scale", "name": "armadillo_1M", "ply": ply_1m, "gt_obj": arm_gt,
        "is_cad": False, "chi_gt": 2, "n_pts": 1_000_000,
    })

    # Real Laser Scan: Open3D EaglePointCloud (~797K real scanned points, no GT mesh -> compare vs input scan)
    try:
        eagle_pcd = o3d.io.read_point_cloud(o3d.data.EaglePointCloud().path)
        pts_e = np.asarray(eagle_pcd.points)
        lo, hi = pts_e.min(axis=0), pts_e.max(axis=0)
        pts_e = (pts_e - 0.5 * (lo + hi)) * (1.2 / float(np.max(hi - lo)))
        ply_e = os.path.join(data_dir, "eagle_real_scan_raw.ply")
        write_binary_ply_xyz(ply_e, pts_e)
        datasets.append({
            "track": "D_Scale", "name": "eagle_real_scan", "ply": ply_e, "gt_obj": None,
            "is_cad": False, "chi_gt": None, "n_pts": len(pts_e),
        })
        print(f"[DATA] Prepared real scan: eagle_real_scan ({len(pts_e)} pts)", flush=True)
    except Exception as e:
        print(f"[WARN] EaglePointCloud unavailable: {e}", flush=True)

    return datasets


def extract_gt_edges(gt_mesh):
    gt_mesh.compute_triangle_normals()
    verts = np.asarray(gt_mesh.vertices)
    tris = np.asarray(gt_mesh.triangles)
    fn = np.asarray(gt_mesh.triangle_normals)
    ef = {}
    for ti, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            ef.setdefault(k, []).append(ti)
    cos_t = np.cos(np.deg2rad(30.0))
    pts = []
    for (u, v), fl in ef.items():
        if len(fl) == 2 and float(np.dot(fn[fl[0]], fn[fl[1]])) < cos_t:
            for t in np.linspace(0.05, 0.95, 50):
                pts.append(verts[u] * (1 - t) + verts[v] * t)
    if not pts:
        return None
    pts = np.asarray(pts)
    if len(pts) > 8000:
        rng = np.random.default_rng(42)
        pts = pts[rng.choice(len(pts), size=8000, replace=False)]
    return pts


def eval_geom(mesh_path, gt_pts, gt_nrm=None, gt_edges=None):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.triangles) == 0:
        return {"cd": float("nan"), "f1_05": 0.0, "f1_10": 0.0, "nc": float("nan"), "ecd": None}
    mesh.compute_triangle_normals()
    np.random.seed(42)
    pcd = mesh.sample_points_uniformly(number_of_points=30000, use_triangle_normal=True)
    pr_pts = np.asarray(pcd.points)
    pr_nrm = np.asarray(pcd.normals)
    diag = float(np.linalg.norm(gt_pts.max(axis=0) - gt_pts.min(axis=0)))

    t_gt = cKDTree(gt_pts)
    t_pr = cKDTree(pr_pts)
    d1, i1 = t_gt.query(pr_pts, k=1)
    d2, i2 = t_pr.query(gt_pts, k=1)
    cd = 0.5 * (float(np.mean(d1)) + float(np.mean(d2))) / diag

    def f1(frac):
        tau = frac * diag
        p = float(np.mean(d1 < tau))
        r = float(np.mean(d2 < tau))
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    nc = float("nan")
    if gt_nrm is not None:
        nc = 0.5 * (
            float(np.mean(np.abs(np.sum(pr_nrm * gt_nrm[i1], axis=1))))
            + float(np.mean(np.abs(np.sum(gt_nrm * pr_nrm[i2], axis=1))))
        )

    ecd = None
    if gt_edges is not None and len(gt_edges) > 0:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        fn = np.asarray(mesh.triangle_normals)
        ef = {}
        for ti, (a, b, c) in enumerate(tris):
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                ef.setdefault(k, []).append(ti)
        cos_t = np.cos(np.deg2rad(30.0))
        segs, lens = [], []
        for (u, v), fl in ef.items():
            if len(fl) == 2 and float(np.dot(fn[fl[0]], fn[fl[1]])) < cos_t:
                L = float(np.linalg.norm(verts[v] - verts[u]))
                if L > 1e-12:
                    segs.append((u, v))
                    lens.append(L)
        if segs:
            probs = np.asarray(lens) / np.sum(lens)
            rng = np.random.default_rng(42)
            ch = rng.choice(len(segs), size=4000, p=probs)
            t = rng.random(4000)[:, None]
            pe = verts[[segs[i][0] for i in ch]] * (1 - t) + verts[[segs[i][1] for i in ch]] * t
            de1, _ = cKDTree(gt_edges).query(pe, k=1)
            de2, _ = cKDTree(pe).query(gt_edges, k=1)
            ecd = 0.5 * (float(np.mean(de1)) + float(np.mean(de2))) / diag
        else:
            ecd = 1.0
    return {"cd": cd, "f1_05": f1(0.005), "f1_10": f1(0.010), "nc": nc, "ecd": ecd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracks", default="ALL", help="Comma-separated track names or ALL")
    ap.add_argument("--out-json", default="phase11_benchmark_results.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sota_bin = os.path.join(args.build, "p2m_sota_runner")
    pcl_bin = os.path.join(args.build, "p2m_pcl_baseline")
    aud_bin = os.path.join(args.build, "p2m_audit_obj")
    has_pcl = os.path.exists(pcl_bin)

    datasets = prepare_datasets(args.data)
    if args.tracks != "ALL":
        wanted = set(t.strip() for t in args.tracks.split(",") if t.strip())
        datasets = [d for d in datasets if d["track"] in wanted]
    print(f"\n=== Running {len(datasets)} benchmark shapes (tracks={args.tracks}) ===\n", flush=True)

    hdr = (
        f"{'Track':<9} {'Dataset':<22} {'Method':<22} {'TimeMs':>8} {'Tris':>8} "
        f"{'SI':>6} {'BndE':>6} {'NME':>4} {'Deg':>4} {'Chi':>5} {'WT':>3} "
        f"{'CD(e-3)':>8} {'ECD':>7} {'F1@.5%':>7} {'F1@1%':>7} {'NC':>6}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    all_rows = []
    for ds in datasets:
        track = ds["track"]
        dname = ds["name"]
        ply = ds["ply"]

        if ds["gt_obj"] is not None:
            gt_mesh = o3d.io.read_triangle_mesh(ds["gt_obj"])
            gt_mesh.compute_triangle_normals()
            np.random.seed(42)
            gt_pcd = gt_mesh.sample_points_uniformly(number_of_points=40000, use_triangle_normal=True)
            gt_pts = np.asarray(gt_pcd.points)
            gt_nrm = np.asarray(gt_pcd.normals)
            gt_edges = extract_gt_edges(gt_mesh) if ds["is_cad"] else None
        else:
            # Real scan without GT mesh: evaluate fidelity vs subsampled raw scan
            raw_pcd = o3d.io.read_point_cloud(ply)
            pts_all = np.asarray(raw_pcd.points)
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pts_all), size=min(40000, len(pts_all)), replace=False)
            gt_pts = pts_all[idx]
            gt_nrm = None
            gt_edges = None

        def record(method_label, obj_path, total_ms, pre_audit=None, err=None, pipeline_tag=None):
            if err is not None:
                print(f"{track:<9} {dname:<22} {method_label:<22} ERROR: {err}", flush=True)
                all_rows.append({"track": track, "dataset": dname, "method": method_label, "error": err})
                return
            if pre_audit is not None and "si" in pre_audit:
                aud = pre_audit
            else:
                aud = run_json_cmd(f'"{aud_bin}" "{obj_path}"', timeout=240)
                if "error" in aud:
                    print(f"{track:<9} {dname:<22} {method_label:<22} AUDIT_ERR: {aud['error']}", flush=True)
                    all_rows.append({"track": track, "dataset": dname, "method": method_label, "error": aud["error"]})
                    return
            gm = eval_geom(obj_path, gt_pts, gt_nrm, gt_edges)
            wt_s = "YES" if aud.get("wt") else "NO"
            ecd_s = f"{gm['ecd']*1e3:7.3f}" if gm["ecd"] is not None else f"{'--':>7}"
            nc_s = f"{gm['nc']:6.4f}" if not math.isnan(gm["nc"]) else f"{'--':>6}"
            cd_s = f"{gm['cd']*1e3:8.3f}" if not math.isnan(gm["cd"]) else f"{'NaN':>8}"
            print(
                f"{track:<9} {dname:<22} {method_label:<22} {total_ms:>8.1f} {aud['tris']:>8} "
                f"{aud['si']:>6} {aud['bnd_e']:>6} {aud['nme']:>4} {aud['deg']:>4} {aud.get('chi', 0):>5} {wt_s:>3} "
                f"{cd_s} {ecd_s} {gm['f1_05']*100:>6.2f}% {gm['f1_10']*100:>6.2f}% {nc_s}",
                flush=True,
            )
            row = {
                "track": track, "dataset": dname, "method": method_label,
                "pipeline": pipeline_tag,
                "n_pts": ds["n_pts"], "chi_gt": ds["chi_gt"],
                "time_ms": round(total_ms, 2),
                "tris": aud["tris"], "si": aud["si"], "bnd_e": aud["bnd_e"],
                "nme": aud["nme"], "nmv": aud.get("nmv", 0), "deg": aud["deg"],
                "chi": aud.get("chi", 0), "wt": bool(aud.get("wt", False)),
                "cd_1e3": None if math.isnan(gm["cd"]) else round(gm["cd"] * 1e3, 4),
                "ecd_1e3": None if gm["ecd"] is None else round(gm["ecd"] * 1e3, 4),
                "f1_05": round(gm["f1_05"] * 100.0, 2),
                "f1_10": round(gm["f1_10"] * 100.0, 2),
                "nc": None if math.isnan(gm["nc"]) else round(gm["nc"], 4),
            }
            all_rows.append(row)

        # ---- 1. OURS (PointToMesh-study Phase 10, T4 GPU) ----
        if track == "D_Scale":
            res_list = [128, 256, 512] if dname == "armadillo_1M" else [128, 256]
            for res in res_list:
                obj = os.path.join(args.out, f"{dname}_ours_N{res}.obj")
                r = run_json_cmd(f'"{sota_bin}" --ply "{ply}" --res {res} --out "{obj}" --skip-audit', timeout=180)
                if "error" in r:
                    record(f"Ours (N={res})", obj, 0.0, err=r["error"])
                else:
                    record(f"Ours (N={res})", obj, r["total_ms"], pipeline_tag=r.get("method"))
        elif track == "B_CAD":
            # Zero-flag unified Auto-Dispatch (automatically selects BRepCAD / WeingartenCSG / OD-GWN)
            obj_auto = os.path.join(args.out, f"{dname}_ours_auto_N64.obj")
            r = run_json_cmd(f'"{sota_bin}" --ply "{ply}" --res 64 --out "{obj_auto}" --skip-audit', timeout=120)
            if "error" in r:
                record("Ours Auto (N=64)", obj_auto, 0.0, err=r["error"])
            else:
                record("Ours Auto (N=64)", obj_auto, r["total_ms"], pipeline_tag=r.get("method"))
            if dname == "fandisk":
                obj_std = os.path.join(args.out, f"{dname}_ours_N128.obj")
                r2 = run_json_cmd(f'"{sota_bin}" --ply "{ply}" --res 128 --out "{obj_std}" --skip-audit', timeout=120)
                if "error" not in r2:
                    record("Ours Auto (N=128)", obj_std, r2["total_ms"], pipeline_tag=r2.get("method"))
        else:
            for res in (64, 128):
                obj = os.path.join(args.out, f"{dname}_ours_N{res}.obj")
                r = run_json_cmd(f'"{sota_bin}" --ply "{ply}" --res {res} --out "{obj}" --skip-audit', timeout=120)
                if "error" in r:
                    record(f"Ours (N={res})", obj, 0.0, err=r["error"])
                else:
                    record(f"Ours (N={res})", obj, r["total_ms"], pipeline_tag=r.get("method"))

        # ---- Prepare MST-oriented normals once for fair Open3D / PCL comparison ----
        pcd_raw = o3d.io.read_point_cloud(ply)
        t_ori0 = time.perf_counter()
        pcd_raw.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=16))
        pcd_raw.orient_normals_consistent_tangent_plane(k=10)
        ori_ms = (time.perf_counter() - t_ori0) * 1000.0
        ori_ply = os.path.join(args.out, f"{dname}_oriented_o3d.ply")
        o3d.io.write_point_cloud(ori_ply, pcd_raw, write_ascii=False)

        # ---- 2. Open3D 0.20 SPSR (depth=8) ----
        t0 = time.perf_counter()
        spsr_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd_raw, depth=8)
        spsr_ms = ori_ms + (time.perf_counter() - t0) * 1000.0
        obj_spsr = os.path.join(args.out, f"{dname}_o3d_spsr_d8.obj")
        o3d.io.write_triangle_mesh(obj_spsr, spsr_mesh)
        record("Open3D SPSR (d=8)", obj_spsr, spsr_ms)

        # ---- 3. Open3D 0.20 BPA (skip on >200K pts to avoid multi-minute runtime) ----
        if ds["n_pts"] <= 200000:
            t0 = time.perf_counter()
            avg_d = float(np.mean(pcd_raw.compute_nearest_neighbor_distance()))
            radii = o3d.utility.DoubleVector([avg_d * 1.5, avg_d * 3.0, avg_d * 5.0])
            bpa_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd_raw, radii)
            bpa_ms = ori_ms + (time.perf_counter() - t0) * 1000.0
            obj_bpa = os.path.join(args.out, f"{dname}_o3d_bpa.obj")
            o3d.io.write_triangle_mesh(obj_bpa, bpa_mesh)
            record("Open3D BPA", obj_bpa, bpa_ms)

        # ---- 4, 5, 6. PCL 1.14 (Poisson d=8, GP3, MCHoppe N=64) ----
        if has_pcl:
            obj_pp = os.path.join(args.out, f"{dname}_pcl_poisson_d8.obj")
            r_pp = run_json_cmd(f'"{pcl_bin}" --ply "{ori_ply}" --out "{obj_pp}" --method poisson --depth 8', timeout=180)
            if "error" in r_pp:
                record("PCL Poisson (d=8)", obj_pp, 0.0, err=r_pp["error"])
            else:
                record("PCL Poisson (d=8)", obj_pp, ori_ms + r_pp["time_ms"])

            if ds["n_pts"] <= 200000:
                obj_gp3 = os.path.join(args.out, f"{dname}_pcl_gp3.obj")
                r_gp3 = run_json_cmd(f'"{pcl_bin}" --ply "{ply}" --out "{obj_gp3}" --method gp3 --estimate-normals', timeout=120)
                if "error" in r_gp3:
                    record("PCL GP3", obj_gp3, 0.0, err=r_gp3["error"])
                else:
                    record("PCL GP3", obj_gp3, r_gp3["time_ms"])

                obj_mc = os.path.join(args.out, f"{dname}_pcl_mchoppe64.obj")
                r_mc = run_json_cmd(f'"{pcl_bin}" --ply "{ori_ply}" --out "{obj_mc}" --method mchoppe --res 64', timeout=120)
                if "error" in r_mc:
                    record("PCL MCHoppe (N=64)", obj_mc, 0.0, err=r_mc["error"])
                else:
                    record("PCL MCHoppe (N=64)", obj_mc, ori_ms + r_mc["time_ms"])

        # Clean up large temp OBJ/PLY files on Track D to avoid filling Colab disk
        if track == "D_Scale":
            for fn in os.listdir(args.out):
                if fn.startswith(dname) and (fn.endswith(".obj") or fn.endswith(".ply")):
                    try:
                        os.remove(os.path.join(args.out, fn))
                    except OSError:
                        pass

    out_json = os.path.join(args.out, args.out_json)
    with open(out_json, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved {len(all_rows)} benchmark rows to {out_json}", flush=True)


if __name__ == "__main__":
    main()
