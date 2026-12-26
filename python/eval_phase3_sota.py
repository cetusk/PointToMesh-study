#!/usr/bin/env python3
"""Phase 3 Real-World Dataset Preparation & External SOTA Comparison (Open3D SPSR & BPA vs DWG-RG+OctBSP).
Prepares unoriented point clouds from Open3D BunnyMesh, KnotMesh, and Stanford Armadillo,
runs Open3D Screened Poisson (SPSR) & Ball Pivoting (BPA) as real external SOTA baselines,
and evaluates all Exp A/C/D outputs with Chamfer Distance, F1@0.5%, Normal Consistency, ECD, and topology.
"""
import argparse
import json
import os
import time
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def prepare_real_datasets(data_dir, armadillo_ply=None):
    os.makedirs(data_dir, exist_ok=True)
    gt_info = {}

    # 1. Stanford Bunny (Open3D official dataset)
    bunny_mesh = o3d.io.read_triangle_mesh(o3d.data.BunnyMesh().path)
    bunny_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(data_dir, "stanford_bunny_gt.obj"), bunny_mesh)
    pcd_b = bunny_mesh.sample_points_uniformly(number_of_points=30000)
    pcd_b_un = o3d.geometry.PointCloud(pcd_b.points)  # strip normals strictly!
    o3d.io.write_point_cloud(os.path.join(data_dir, "bunny_unoriented.ply"), pcd_b_un, write_ascii=False)
    gt_info["stanford_bunny"] = os.path.join(data_dir, "stanford_bunny_gt.obj")

    # 2. Trefoil Knot (genus-1 closed organic mesh from Open3D)
    knot_mesh = o3d.io.read_triangle_mesh(o3d.data.KnotMesh().path)
    knot_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(data_dir, "trefoil_knot_gt.obj"), knot_mesh)
    pcd_k = knot_mesh.sample_points_uniformly(number_of_points=30000)
    pcd_k_un = o3d.geometry.PointCloud(pcd_k.points)
    o3d.io.write_point_cloud(os.path.join(data_dir, "knot_unoriented.ply"), pcd_k_un, write_ascii=False)
    gt_info["trefoil_knot"] = os.path.join(data_dir, "trefoil_knot_gt.obj")

    # 3. Stanford Armadillo (if provided or Open3D ArmadilloMesh)
    if armadillo_ply and os.path.exists(armadillo_ply):
        arm_mesh = o3d.io.read_triangle_mesh(armadillo_ply)
    else:
        arm_mesh = o3d.io.read_triangle_mesh(o3d.data.ArmadilloMesh().path)
    arm_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(data_dir, "stanford_armadillo_gt.obj"), arm_mesh)
    pcd_a = arm_mesh.sample_points_uniformly(number_of_points=40000)
    pcd_a_un = o3d.geometry.PointCloud(pcd_a.points)
    o3d.io.write_point_cloud(os.path.join(data_dir, "armadillo_unoriented.ply"), pcd_a_un, write_ascii=False)
    gt_info["stanford_armadillo"] = os.path.join(data_dir, "stanford_armadillo_gt.obj")

    with open(os.path.join(data_dir, "gt_manifest.json"), "w") as f:
        json.dump(gt_info, f, indent=2)
    print("Prepared real unoriented datasets:", list(gt_info.keys()))


def eval_mesh_vs_gt_pts(mesh_path, gt_pts, gt_nrm, gt_edges=None):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.triangles) == 0:
        return {"cd": np.nan, "f1_05": 0.0, "f1_10": 0.0, "nc": 0.0, "ecd": None, "tris": 0}
    mesh.compute_triangle_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=25000, use_triangle_normal=True)
    pr_pts = np.asarray(pcd.points)
    pr_nrm = np.asarray(pcd.normals)
    diag = float(np.linalg.norm(gt_pts.max(axis=0) - gt_pts.min(axis=0)))

    t_gt = cKDTree(gt_pts)
    t_pr = cKDTree(pr_pts)
    d1, i1 = t_gt.query(pr_pts, k=1)
    d2, i2 = t_pr.query(gt_pts, k=1)
    cd = 0.5 * (float(np.mean(d1)) + float(np.mean(d2))) / diag  # normalized by bbox diag!

    def f1(frac):
        tau = frac * diag
        p = float(np.mean(d1 < tau))
        r = float(np.mean(d2 < tau))
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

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

    return {
        "cd": cd, "f1_05": f1(0.005), "f1_10": f1(0.010), "nc": nc, "ecd": ecd,
        "tris": len(mesh.triangles),
        "is_watertight": bool(mesh.is_watertight()),
        "is_edge_manifold": bool(mesh.is_edge_manifold()),
    }


def run_open3d_baselines(data_dir, out_dir):
    with open(os.path.join(data_dir, "gt_manifest.json")) as f:
        gt_info = json.load(f)

    with open(os.path.join(out_dir, "phase3_audit.json")) as f:
        p3_records = json.load(f)

    # 1. Evaluate Exp A (PCA-Locked DWG-RG + OctBSP N=48) & Exp C (Open Room)
    print("\n================ EXP A & C: Geometric Accuracy Summary (Normalized by BBox Diag) ================")
    print(f"{'Exp':<14} {'Shape':<17} {'Method':<16} {'Tris':>6} {'SI':>3} {'BndE':>5} {'NME':>4} {'CD(1e-3)':>9} {'ECD(1e-3)':>10} {'F1@0.5%':>8} {'NC':>7}")
    print("-" * 108)
    for r in p3_records:
        if r["exp"] in ("ExpA_ThinLock", "ExpC_Open"):
            s_path = os.path.join(out_dir, f"{r['shape']}_gt_surf.csv")
            e_path = os.path.join(out_dir, f"{r['shape']}_gt_edges.csv")
            sd = np.loadtxt(s_path, delimiter=",")
            ed = np.loadtxt(e_path, delimiter=",").reshape(-1, 3) if os.path.getsize(e_path) > 0 else None
            m = eval_mesh_vs_gt_pts(os.path.join(out_dir, r["obj"]), sd[:, :3], sd[:, 3:6], ed)
            ecds = f"{m['ecd']*1e3:10.3f}" if m["ecd"] is not None else f"{'--':>10}"
            print(f"{r['exp']:<14} {r['shape']:<17} {r['method']:<16} {r['num_tris']:>6} {r['si']:>3} {r['boundary_edges']:>5} {r['non_manifold_edges']:>4} {m['cd']*1e3:>9.3f} {ecds} {m['f1_05']*100:>7.2f}% {m['nc']:>7.4f}")

    # 2. Evaluate Exp D: Real-World Unoriented Datasets vs External SOTA (Open3D SPSR & BPA)!
    print("\n================ EXP D: Real-World Public Datasets vs External SOTA (Open3D SPSR & BPA) ================")
    print(f"{'Dataset':<19} {'Method':<22} {'TimeMs':>8} {'Tris':>7} {'SI(O3D/Ex)':>10} {'WT':>4} {'CD(1e-3)':>9} {'F1@0.5%':>8} {'F1@1.0%':>8} {'NC':>7}")
    print("-" * 112)

    ply_map = {
        "stanford_bunny": os.path.join(data_dir, "bunny_unoriented.ply"),
        "stanford_armadillo": os.path.join(data_dir, "armadillo_unoriented.ply"),
        "trefoil_knot": os.path.join(data_dir, "knot_unoriented.ply"),
    }

    for dname, gt_obj in gt_info.items():
        gt_mesh = o3d.io.read_triangle_mesh(gt_obj)
        gt_mesh.compute_triangle_normals()
        gt_pcd = gt_mesh.sample_points_uniformly(number_of_points=30000, use_triangle_normal=True)
        gt_pts = np.asarray(gt_pcd.points)
        gt_nrm = np.asarray(gt_pcd.normals)

        # (a) Our DWG-RG + OctBSP (Tesla T4 GPU-fed N=64)
        ours = [r for r in p3_records if r["exp"] == "ExpD_Real" and r["shape"] == dname]
        for r in ours:
            m = eval_mesh_vs_gt_pts(os.path.join(out_dir, r["obj"]), gt_pts, gt_nrm)
            si_str = f"EXACT:{r['si']}"
            wt_str = "YES" if r["boundary_edges"] == 0 else "NO"
            print(f"{dname:<19} {'DWG-RG+OctBSP(T4)':<22} {r['time_ms']:>8.1f} {r['num_tris']:>7} {si_str:>10} {wt_str:>4} {m['cd']*1e3:>9.3f} {m['f1_05']*100:>7.2f}% {m['f1_10']*100:>7.2f}% {m['nc']:>7.4f}", flush=True)

        # (b) External SOTA 1: Open3D Screened Poisson (SPSR, depth=8, unoriented -> MST tangent plane orientation)
        pcd_raw = o3d.io.read_point_cloud(ply_map[dname])
        t0 = time.perf_counter()
        pcd_raw.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=16))
        pcd_raw.orient_normals_consistent_tangent_plane(k=10)
        spsr_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd_raw, depth=8)
        spsr_ms = (time.perf_counter() - t0) * 1000.0
        spsr_path = os.path.join(out_dir, f"expD_{dname}_Open3D_SPSR_d8.obj")
        o3d.io.write_triangle_mesh(spsr_path, spsr_mesh)
        ms = eval_mesh_vs_gt_pts(spsr_path, gt_pts, gt_nrm)
        wt_str = "YES" if ms["is_watertight"] else "NO"
        print(f"{dname:<19} {'Open3D SPSR (d=8)':<22} {spsr_ms:>8.1f} {ms['tris']:>7} {'--':>10} {wt_str:>4} {ms['cd']*1e3:>9.3f} {ms['f1_05']*100:>7.2f}% {ms['f1_10']*100:>7.2f}% {ms['nc']:>7.4f}", flush=True)

        # (c) External SOTA 2: Open3D Ball Pivoting (BPA)
        t0 = time.perf_counter()
        dists = pcd_raw.compute_nearest_neighbor_distance()
        avg_d = float(np.mean(dists))
        radii = o3d.utility.DoubleVector([avg_d * 1.5, avg_d * 3.0, avg_d * 5.0])
        bpa_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd_raw, radii)
        bpa_ms = (time.perf_counter() - t0) * 1000.0
        bpa_path = os.path.join(out_dir, f"expD_{dname}_Open3D_BPA.obj")
        o3d.io.write_triangle_mesh(bpa_path, bpa_mesh)
        mb = eval_mesh_vs_gt_pts(bpa_path, gt_pts, gt_nrm)
        wt_str = "YES" if mb["is_watertight"] else "NO"
        print(f"{dname:<19} {'Open3D BPA':<22} {bpa_ms:>8.1f} {mb['tris']:>7} {'--':>10} {wt_str:>4} {mb['cd']*1e3:>9.3f} {mb['f1_05']*100:>7.2f}% {mb['f1_10']*100:>7.2f}% {mb['nc']:>7.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep", "eval"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="bench_phase3")
    ap.add_argument("--armadillo", default="")
    args = ap.parse_args()
    if args.mode == "prep":
        prepare_real_datasets(args.data, args.armadillo or None)
    else:
        run_open3d_baselines(args.data, args.out)


if __name__ == "__main__":
    main()
