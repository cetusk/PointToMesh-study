#!/usr/bin/env python3
"""Phase 0-1 Quantitative Geometric & Topological Evaluation Script.
Computes Chamfer Distance (L1/L2), F-score (@0.5%, @1.0%), Normal Consistency (NC),
and Edge Chamfer Distance (ECD) on sharp features (dihedral angle > 30 deg).
"""
import argparse
import json
import os
import numpy as np
from scipy.spatial import cKDTree


def load_obj(path):
    verts = []
    tris = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                for k in range(1, len(idx) - 1):
                    tris.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def sample_mesh_surface(verts, tris, n_samples=20000, seed=42):
    if len(tris) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    total_area = np.sum(areas)
    if total_area <= 1e-18:
        return np.zeros((0, 3)), np.zeros((0, 3))
    face_normals = cross / np.maximum(norms[:, None], 1e-18)
    probs = areas / total_area

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(tris), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    pts = w0[:, None] * v0[chosen] + w1[:, None] * v1[chosen] + w2[:, None] * v2[chosen]
    nrm = face_normals[chosen]
    return pts, nrm


def sample_mesh_sharp_edges(verts, tris, dihedral_deg=30.0, n_samples=4000, seed=42):
    if len(tris) == 0:
        return np.zeros((0, 3))
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    face_normals = cross / np.maximum(norms[:, None], 1e-18)

    edge_faces = {}
    for ti, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            edge_faces.setdefault(k, []).append(ti)

    cos_thresh = np.cos(np.deg2rad(dihedral_deg))
    sharp_segs = []
    lengths = []
    for (u, v), flist in edge_faces.items():
        if len(flist) == 2:
            d = float(np.dot(face_normals[flist[0]], face_normals[flist[1]]))
            if d < cos_thresh:
                seg_len = float(np.linalg.norm(verts[v] - verts[u]))
                if seg_len > 1e-12:
                    sharp_segs.append((u, v))
                    lengths.append(seg_len)
    if not sharp_segs:
        return np.zeros((0, 3))
    lengths = np.asarray(lengths, dtype=np.float64)
    probs = lengths / np.sum(lengths)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(sharp_segs), size=n_samples, p=probs)
    t = rng.random(n_samples)[:, None]
    u_arr = np.asarray([sharp_segs[i][0] for i in chosen])
    v_arr = np.asarray([sharp_segs[i][1] for i in chosen])
    return verts[u_arr] * (1.0 - t) + verts[v_arr] * t


def eval_pair(pred_pts, pred_nrm, gt_pts, gt_nrm, bbox_diag):
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return {"cd_l1": np.nan, "fscore_05": 0.0, "fscore_10": 0.0, "nc": 0.0}
    tree_gt = cKDTree(gt_pts)
    tree_pr = cKDTree(pred_pts)
    d_p2g, i_p2g = tree_gt.query(pred_pts, k=1)
    d_g2p, i_g2p = tree_pr.query(gt_pts, k=1)

    cd_l1 = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p)))

    def fscore(frac):
        tau = frac * bbox_diag
        prec = float(np.mean(d_p2g < tau))
        rec = float(np.mean(d_g2p < tau))
        return 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    nc_p2g = float(np.mean(np.abs(np.sum(pred_nrm * gt_nrm[i_p2g], axis=1))))
    nc_g2p = float(np.mean(np.abs(np.sum(gt_nrm * pred_nrm[i_g2p], axis=1))))
    nc = 0.5 * (nc_p2g + nc_g2p)
    return {
        "cd_l1": cd_l1,
        "fscore_05": fscore(0.005),
        "fscore_10": fscore(0.010),
        "nc": nc,
    }


def eval_ecd(pred_edge_pts, gt_edge_pts):
    if len(gt_edge_pts) == 0:
        return None
    if len(pred_edge_pts) == 0:
        return 1.0  # penalty when sharp edges are completely missing
    tree_gt = cKDTree(gt_edge_pts)
    tree_pr = cKDTree(pred_edge_pts)
    d1, _ = tree_gt.query(pred_edge_pts, k=1)
    d2, _ = tree_pr.query(gt_edge_pts, k=1)
    return 0.5 * (float(np.mean(d1)) + float(np.mean(d2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.dir, "audit_results.json"), "r", encoding="utf-8") as f:
        records = json.load(f)

    gt_cache = {}
    enriched = []
    for rec in records:
        shape = rec["shape"]
        if shape not in gt_cache:
            surf_data = np.loadtxt(os.path.join(args.dir, f"{shape}_gt_surf.csv"), delimiter=",")
            gt_pts = surf_data[:, :3]
            gt_nrm = surf_data[:, 3:6]
            edge_path = os.path.join(args.dir, f"{shape}_gt_edges.csv")
            if os.path.getsize(edge_path) > 0:
                gt_edges = np.loadtxt(edge_path, delimiter=",").reshape(-1, 3)
            else:
                gt_edges = np.zeros((0, 3))
            diag = float(np.linalg.norm(gt_pts.max(axis=0) - gt_pts.min(axis=0)))
            gt_cache[shape] = (gt_pts, gt_nrm, gt_edges, diag)

        gt_pts, gt_nrm, gt_edges, diag = gt_cache[shape]
        verts, tris = load_obj(os.path.join(args.dir, rec["obj"]))
        pr_pts, pr_nrm = sample_mesh_surface(verts, tris)
        m = eval_pair(pr_pts, pr_nrm, gt_pts, gt_nrm, diag)
        if rec["has_sharp"]:
            pr_edges = sample_mesh_sharp_edges(verts, tris, dihedral_deg=30.0)
            ecd = eval_ecd(pr_edges, gt_edges)
        else:
            ecd = None

        rec_out = dict(rec)
        rec_out.update(m)
        rec_out["ecd"] = ecd
        enriched.append(rec_out)

    out_json = os.path.join(args.dir, "full_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=2)

    # Print formatted summary table
    hdr = (
        f"{'Shape':<19} {'N':>3} {'Method':<11} {'Tris':>6} {'ms':>6} "
        f"{'SI':>4} {'BndE':>4} {'NME':>4} {'Deg':>3} "
        f"{'CD(1e-3)':>9} {'ECD(1e-3)':>10} {'F1@0.5%':>8} {'NC':>7} {'Vol%':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in enriched:
        ecd_s = f"{r['ecd']*1e3:10.3f}" if r["ecd"] is not None else f"{'--':>10}"
        print(
            f"{r['shape']:<19} {r['N']:>3} {r['method']:<11} {r['num_tris']:>6} {r['time_ms']:>6.1f} "
            f"{r['si']:>4} {r['boundary_edges']:>4} {r['non_manifold_edges']:>4} {r['degenerate_tris']:>3} "
            f"{r['cd_l1']*1e3:>9.3f} {ecd_s} {r['fscore_05']*100:>7.2f}% {r['nc']:>7.4f} {r['vol_err_pct']:>6.2f}"
        )


if __name__ == "__main__":
    main()
