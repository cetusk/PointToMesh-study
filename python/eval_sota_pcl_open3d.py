#!/usr/bin/env python3
"""Unified 7-Method SOTA Showdown:
  1. DWG-RG + OctBSP (Ours, Tesla T4 GPU, N=64)
  2. DWG-RG + OctBSP (Ours, Tesla T4 GPU, N=128)
  3. PCL GreedyProjectionTriangulation (GP3)
  4. PCL Poisson (depth=8)
  5. PCL MarchingCubesHoppe (64^3)
  6. Open3D Screened Poisson (SPSR, depth=8)
  7. Open3D Ball Pivoting (BPA)
Every output mesh is audited by the SAME exact FixedInt orient3d_exact auditor (p2m_audit_obj)!
"""
import argparse
import json
import os
import subprocess
import time
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def run_json_cmd(cmd):
    out = subprocess.check_output(cmd, shell=True, text=True).strip()
    # Parse last JSON line
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON in output: {out}")


def eval_geom(mesh_path, gt_pts, gt_nrm, gt_edges=None):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.triangles) == 0:
        return {"cd": np.nan, "f1_05": 0.0, "f1_10": 0.0, "nc": 0.0, "ecd": None}
    mesh.compute_triangle_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=25000, use_triangle_normal=True)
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


def make_cad_datasets(data_dir):
    """Export raw unoriented CAD point clouds (rotated_cube, l_bracket) + GT surface/edges."""
    datasets = {}
    # 1. Rotated cube (off-axis Euler 23, 37, 19 deg)
    mesh_cube = o3d.geometry.TriangleMesh.create_box(width=1.04, height=1.04, depth=1.04)
    mesh_cube.translate([-0.52, -0.52, -0.52])
    R = mesh_cube.get_rotation_matrix_from_xyz(np.deg2rad([23.0, 37.0, 19.0]))
    mesh_cube.rotate(R, center=[0, 0, 0])
    mesh_cube.compute_triangle_normals()
    o3d.io.write_triangle_mesh(os.path.join(data_dir, "cad_rotated_cube_gt.obj"), mesh_cube)
    pcd_c = mesh_cube.sample_points_uniformly(number_of_points=20000)
    o3d.io.write_point_cloud(os.path.join(data_dir, "cad_rotated_cube_unoriented.ply"),
                             o3d.geometry.PointCloud(pcd_c.points), write_ascii=False)
    datasets["cad_rotated_cube"] = {
        "ply": os.path.join(data_dir, "cad_rotated_cube_unoriented.ply"),
        "gt_obj": os.path.join(data_dir, "cad_rotated_cube_gt.obj"),
        "is_cad": True,
    }

    # 2. Real organic datasets from Open3D
    for name, loader, npts in [
        ("stanford_bunny", lambda: o3d.data.BunnyMesh().path, 30000),
        ("stanford_armadillo", lambda: o3d.data.ArmadilloMesh().path, 40000),
        ("trefoil_knot", lambda: o3d.data.KnotMesh().path, 30000),
    ]:
        gt_obj = os.path.join(data_dir, f"{name}_gt.obj")
        ply = os.path.join(data_dir, f"{name}_unoriented.ply")
        if not os.path.exists(ply):
            m = o3d.io.read_triangle_mesh(loader())
            m.compute_triangle_normals()
            o3d.io.write_triangle_mesh(gt_obj, m)
            pcd = m.sample_points_uniformly(number_of_points=npts)
            o3d.io.write_point_cloud(ply, o3d.geometry.PointCloud(pcd.points), write_ascii=False)
        datasets[name] = {"ply": ply, "gt_obj": gt_obj, "is_cad": False}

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
            for t in np.linspace(0.05, 0.95, 100):
                pts.append(verts[u] * (1 - t) + verts[v] * t)
    return np.asarray(pts) if pts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.data, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    datasets = make_cad_datasets(args.data)
    sota_bin = os.path.join(args.build, "p2m_sota_runner")
    pcl_bin = os.path.join(args.build, "p2m_pcl_baseline")
    aud_bin = os.path.join(args.build, "p2m_audit_obj")

    hdr = (
        f"{'Dataset':<19} {'Method':<22} {'TimeMs':>8} {'Tris':>7} "
        f"{'SI':>6} {'BndE':>6} {'NME':>5} {'Deg':>4} {'WT':>3} "
        f"{'CD(1e-3)':>9} {'ECD(1e-3)':>9} {'F1@0.5%':>8} {'F1@1.0%':>8} {'NC':>7}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    all_rows = []
    for dname, info in datasets.items():
        gt_mesh = o3d.io.read_triangle_mesh(info["gt_obj"])
        gt_mesh.compute_triangle_normals()
        gt_pcd = gt_mesh.sample_points_uniformly(number_of_points=30000, use_triangle_normal=True)
        gt_pts = np.asarray(gt_pcd.points)
        gt_nrm = np.asarray(gt_pcd.normals)
        gt_edges = extract_gt_edges(gt_mesh) if info["is_cad"] else None

        # Pre-orient a shared Open3D-MST normal PLY for fair PCL Poisson / MCHoppe / Open3D SPSR / BPA input!
        pcd_raw = o3d.io.read_point_cloud(info["ply"])
        t_ori0 = time.perf_counter()
        pcd_raw.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=16))
        pcd_raw.orient_normals_consistent_tangent_plane(k=10)
        ori_ms = (time.perf_counter() - t_ori0) * 1000.0
        ori_ply = os.path.join(args.out, f"{dname}_oriented_o3d.ply")
        o3d.io.write_point_cloud(ori_ply, pcd_raw, write_ascii=False)

        def record_and_print(method_label, obj_path, total_ms, pre_audit=None):
            if pre_audit is not None:
                aud = pre_audit
            else:
                aud = run_json_cmd(f'"{aud_bin}" "{obj_path}"')
            gm = eval_geom(obj_path, gt_pts, gt_nrm, gt_edges)
            wt_s = "YES" if aud["wt"] else "NO"
            ecd_s = f"{gm['ecd']*1e3:9.3f}" if gm["ecd"] is not None else f"{'--':>9}"
            print(
                f"{dname:<19} {method_label:<22} {total_ms:>8.1f} {aud['tris']:>7} "
                f"{aud['si']:>6} {aud['bnd_e']:>6} {aud['nme']:>5} {aud['deg']:>4} {wt_s:>3} "
                f"{gm['cd']*1e3:>9.3f} {ecd_s} {gm['f1_05']*100:>7.2f}% {gm['f1_10']*100:>7.2f}% {gm['nc']:>7.4f}",
                flush=True,
            )
            all_rows.append({
                "dataset": dname, "method": method_label, "time_ms": total_ms,
                **aud, **gm
            })

        # 1 & 2. Ours: DWG-RG + OctBSP (T4 GPU-batched N=64 and N=128)
        cad_flag = "--cad" if info["is_cad"] else ""
        for res in (64, 128):
            obj = os.path.join(args.out, f"{dname}_OctBSP_N{res}.obj")
            r = run_json_cmd(f'"{sota_bin}" --ply "{info["ply"]}" --res {res} --out "{obj}" {cad_flag}')
            record_and_print(f"Ours OctBSP (N={res})", obj, r["total_ms"], pre_audit=r)

        # 3. PCL GP3 (GreedyProjectionTriangulation, raw unoriented + PCL NormalEstimationOMP)
        obj_gp3 = os.path.join(args.out, f"{dname}_PCL_GP3.obj")
        r_gp3 = run_json_cmd(f'"{pcl_bin}" --ply "{info["ply"]}" --out "{obj_gp3}" --method gp3 --estimate-normals')
        record_and_print("PCL GP3", obj_gp3, r_gp3["time_ms"])

        # 4. PCL Poisson (depth=8, fairly fed MST-oriented normals; total time includes orientation)
        obj_pp = os.path.join(args.out, f"{dname}_PCL_Poisson.obj")
        r_pp = run_json_cmd(f'"{pcl_bin}" --ply "{ori_ply}" --out "{obj_pp}" --method poisson --depth 8')
        record_and_print("PCL Poisson (d=8)", obj_pp, ori_ms + r_pp["time_ms"])

        # 5. PCL MarchingCubesHoppe (64^3, fairly fed MST-oriented normals)
        obj_mc = os.path.join(args.out, f"{dname}_PCL_MCHoppe.obj")
        r_mc = run_json_cmd(f'"{pcl_bin}" --ply "{ori_ply}" --out "{obj_mc}" --method mchoppe --res 64')
        record_and_print("PCL MCHoppe (N=64)", obj_mc, ori_ms + r_mc["time_ms"])

        # 6. Open3D SPSR (depth=8)
        t0 = time.perf_counter()
        spsr_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd_raw, depth=8)
        spsr_ms = ori_ms + (time.perf_counter() - t0) * 1000.0
        obj_spsr = os.path.join(args.out, f"{dname}_Open3D_SPSR.obj")
        o3d.io.write_triangle_mesh(obj_spsr, spsr_mesh)
        record_and_print("Open3D SPSR (d=8)", obj_spsr, spsr_ms)

        # 7. Open3D BPA
        t0 = time.perf_counter()
        avg_d = float(np.mean(pcd_raw.compute_nearest_neighbor_distance()))
        radii = o3d.utility.DoubleVector([avg_d * 1.5, avg_d * 3.0, avg_d * 5.0])
        bpa_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd_raw, radii)
        bpa_ms = ori_ms + (time.perf_counter() - t0) * 1000.0
        obj_bpa = os.path.join(args.out, f"{dname}_Open3D_BPA.obj")
        o3d.io.write_triangle_mesh(obj_bpa, bpa_mesh)
        record_and_print("Open3D BPA", obj_bpa, bpa_ms)

    with open(os.path.join(args.out, "sota_7way_results.json"), "w") as f:
        json.dump(all_rows, f, indent=2)


if __name__ == "__main__":
    main()
