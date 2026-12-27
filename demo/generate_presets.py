#!/usr/bin/env python3
# Copyright 2026 PointToMesh-study contributors
# Licensed under the Apache License, Version 2.0
"""Generate deterministic unoriented showcase point clouds for the local 3D demo.
Zero external 3D library dependencies (NumPy only!).
"""
import math
import os
import struct
import numpy as np


def write_binary_ply(path: str, pts: np.ndarray) -> None:
    pts = np.asarray(pts, dtype=np.float32)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(pts.tobytes())


def rot_euler(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def sample_box_surface(lx: float, ly: float, lz: float, n: int, rng: np.random.Generator) -> np.ndarray:
    areas = np.array([ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly], dtype=np.float64)
    probs = areas / areas.sum()
    faces = rng.choice(6, size=n, p=probs)
    pts = np.zeros((n, 3), dtype=np.float64)
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    for fi in range(6):
        m = faces == fi
        k = int(m.sum())
        if k == 0:
            continue
        if fi in (0, 1):
            pts[m, 0] = -hx if fi == 0 else hx
            pts[m, 1] = rng.uniform(-hy, hy, k)
            pts[m, 2] = rng.uniform(-hz, hz, k)
        elif fi in (2, 3):
            pts[m, 0] = rng.uniform(-hx, hx, k)
            pts[m, 1] = -hy if fi == 2 else hy
            pts[m, 2] = rng.uniform(-hz, hz, k)
        else:
            pts[m, 0] = rng.uniform(-hx, hx, k)
            pts[m, 1] = rng.uniform(-hy, hy, k)
            pts[m, 2] = -hz if fi == 4 else hz
    return pts


def sample_polygon_prism(verts_2d, height: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly sample the closed boundary of an arbitrary extruded 2D polygon (convex or non-convex)."""
    v = np.asarray(verts_2d, dtype=np.float64)
    m = len(v)
    # Triangulate polygon via ear clipping (works for L-bracket, wedge, etc.)
    idx = list(range(m))
    tris = []
    # Ensure CCW
    signed_a = 0.5 * sum(v[i, 0] * v[(i + 1) % m, 1] - v[(i + 1) % m, 0] * v[i, 1] for i in range(m))
    if signed_a < 0:
        v = v[::-1]

    def cross2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def pt_in_tri(p, a, b, c):
        c1 = cross2(a, b, p)
        c2 = cross2(b, c, p)
        c3 = cross2(c, a, p)
        return (c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12)

    guard = 0
    while len(idx) > 3 and guard < 1000:
        guard += 1
        found = False
        L = len(idx)
        for i in range(L):
            a, b, c = idx[(i - 1) % L], idx[i], idx[(i + 1) % L]
            if cross2(v[a], v[b], v[c]) > 1e-12:
                ok = True
                for j in idx:
                    if j in (a, b, c):
                        continue
                    if pt_in_tri(v[j], v[a], v[b], v[c]):
                        ok = False
                        break
                if ok:
                    tris.append((a, b, c))
                    idx.pop(i)
                    found = True
                    break
        if not found:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))

    cap_areas = [0.5 * abs(cross2(v[a], v[b], v[c])) for a, b, c in tris]
    cap_total = sum(cap_areas)
    edge_lens = [float(np.linalg.norm(v[(i + 1) % m] - v[i])) for i in range(m)]
    wall_areas = [el * height for el in edge_lens]
    all_areas = np.array(cap_areas + cap_areas + wall_areas, dtype=np.float64)
    probs = all_areas / all_areas.sum()
    choice = rng.choice(len(all_areas), size=n, p=probs)

    pts = np.zeros((n, 3), dtype=np.float64)
    hz = 0.5 * height
    nt = len(tris)
    for k in range(len(all_areas)):
        mask = choice == k
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        if k < 2 * nt:
            ti = k % nt
            z = -hz if k < nt else hz
            a, b, c = tris[ti]
            r1 = np.sqrt(rng.random(cnt))
            r2 = rng.random(cnt)
            p2 = (1 - r1)[:, None] * v[a] + (r1 * (1 - r2))[:, None] * v[b] + (r1 * r2)[:, None] * v[c]
            pts[mask, :2] = p2
            pts[mask, 2] = z
        else:
            ei = k - 2 * nt
            p0, p1 = v[ei], v[(ei + 1) % m]
            t = rng.random(cnt)[:, None]
            pts[mask, :2] = p0 * (1 - t) + p1 * t
            pts[mask, 2] = rng.uniform(-hz, hz, cnt)

    pts -= 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    scale = 1.2 / float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    return pts * scale


def sample_genus1_ring(r_in: float, r_out: float, h: float, n: int, rng: np.random.Generator) -> np.ndarray:
    a_out = 2 * math.pi * r_out * h
    a_in = 2 * math.pi * r_in * h
    a_cap = math.pi * (r_out**2 - r_in**2)
    probs = np.array([a_out, a_in, a_cap, a_cap])
    probs /= probs.sum()
    c = rng.choice(4, size=n, p=probs)
    pts = np.zeros((n, 3))
    for k in range(4):
        m = c == k
        cnt = int(m.sum())
        if cnt == 0:
            continue
        th = rng.uniform(0, 2 * math.pi, cnt)
        if k == 0:
            pts[m, 0] = r_out * np.cos(th)
            pts[m, 1] = r_out * np.sin(th)
            pts[m, 2] = rng.uniform(-0.5 * h, 0.5 * h, cnt)
        elif k == 1:
            pts[m, 0] = r_in * np.cos(th)
            pts[m, 1] = r_in * np.sin(th)
            pts[m, 2] = rng.uniform(-0.5 * h, 0.5 * h, cnt)
        else:
            r = np.sqrt(rng.uniform(r_in**2, r_out**2, cnt))
            pts[m, 0] = r * np.cos(th)
            pts[m, 1] = r * np.sin(th)
            pts[m, 2] = -0.5 * h if k == 2 else 0.5 * h
    return pts


def sample_drilled_cube(half: float, r_hole: float, n: int, rng: np.random.Generator) -> np.ndarray:
    a_side = (2 * half) ** 2
    a_cap = a_side - math.pi * r_hole**2
    a_cyl = 2 * math.pi * r_hole * (2 * half)
    probs = np.array([a_side, a_side, a_side, a_side, a_cap, a_cap, a_cyl])
    probs /= probs.sum()
    c = rng.choice(7, size=n, p=probs)
    pts = []
    for k in range(7):
        cnt = int((c == k).sum())
        if cnt == 0:
            continue
        if k < 4:
            u = rng.uniform(-half, half, cnt)
            v = rng.uniform(-half, half, cnt)
            p = np.zeros((cnt, 3))
            if k == 0: p[:, 0], p[:, 1], p[:, 2] = -half, u, v
            elif k == 1: p[:, 0], p[:, 1], p[:, 2] = half, u, v
            elif k == 2: p[:, 0], p[:, 1], p[:, 2] = u, -half, v
            else: p[:, 0], p[:, 1], p[:, 2] = u, half, v
            pts.append(p)
        elif k < 6:
            z = -half if k == 4 else half
            acc = []
            while sum(len(x) for x in acc) < cnt:
                u = rng.uniform(-half, half, cnt * 2)
                v = rng.uniform(-half, half, cnt * 2)
                keep = (u * u + v * v) > (r_hole * r_hole + 1e-6)
                p = np.column_stack([u[keep], v[keep], np.full(int(keep.sum()), z)])
                acc.append(p)
            pts.append(np.vstack(acc)[:cnt])
        else:
            th = rng.uniform(0, 2 * math.pi, cnt)
            z = rng.uniform(-half, half, cnt)
            pts.append(np.column_stack([r_hole * np.cos(th), r_hole * np.sin(th), z]))
    return np.vstack(pts)


def sample_sphere_cut_cube(half: float, center, radius: float, n: int, rng: np.random.Generator) -> np.ndarray:
    cen = np.asarray(center, dtype=np.float64)
    n_box = int(n * 0.84)
    bpts = []
    while sum(len(x) for x in bpts) < n_box:
        p = sample_box_surface(2 * half, 2 * half, 2 * half, n_box * 2, rng)
        keep = np.linalg.norm(p - cen, axis=1) > radius + 1e-4
        bpts.append(p[keep])
    pts_b = np.vstack(bpts)[:n_box]

    n_sph = n - n_box
    spts = []
    while sum(len(x) for x in spts) < n_sph:
        g = rng.normal(size=(n_sph * 4, 3))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        p = cen + radius * g
        keep = np.all(np.abs(p) < half - 1e-4, axis=1)
        spts.append(p[keep])
    pts_s = np.vstack(spts)[:n_sph]
    return np.vstack([pts_b, pts_s])


def sample_trefoil_knot(n: int, rng: np.random.Generator) -> np.ndarray:
    t = rng.uniform(0, 2 * math.pi, n)
    phi = rng.uniform(0, 2 * math.pi, n)
    # Centerline C(t)
    cx = np.sin(t) + 2.0 * np.sin(2.0 * t)
    cy = np.cos(t) - 2.0 * np.cos(2.0 * t)
    cz = -np.sin(3.0 * t)
    # Tangent C'(t)
    tx = np.cos(t) + 4.0 * np.cos(2.0 * t)
    ty = -np.sin(t) + 4.0 * np.sin(2.0 * t)
    tz = -3.0 * np.cos(3.0 * t)
    T = np.column_stack([tx, ty, tz])
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    # Arbitrary orthogonal frame
    up = np.zeros_like(T)
    up[:, 2] = 1.0
    B = np.cross(T, up)
    bn = np.linalg.norm(B, axis=1, keepdims=True)
    bad = (bn[:, 0] < 1e-3)
    if np.any(bad):
        up2 = np.zeros_like(T[bad]); up2[:, 0] = 1.0
        B[bad] = np.cross(T[bad], up2)
        bn = np.linalg.norm(B, axis=1, keepdims=True)
    B /= bn
    N = np.cross(B, T)
    r = 0.52
    C = np.column_stack([cx, cy, cz])
    pts = C + r * (np.cos(phi)[:, None] * N + np.sin(phi)[:, None] * B)
    pts -= 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    pts *= 1.2 / float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    return pts


def sample_bumpy_organic(n: int, noise_sigma: float, rng: np.random.Generator) -> np.ndarray:
    g = rng.normal(size=(n, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    x, y, z = g[:, 0], g[:, 1], g[:, 2]
    r = 0.50 + 0.08 * np.sin(5 * x) * np.cos(5 * y) + 0.06 * np.cos(6 * z)
    pts = g * r[:, None]
    if noise_sigma > 0.0:
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        pts += rng.normal(0.0, noise_sigma * diag, size=pts.shape)
    return pts


def sample_open_bowl(n: int, rng: np.random.Generator) -> np.ndarray:
    """Open hemisphere shell (missing top cap -> tests --open balloon trimming!)."""
    pts = []
    while sum(len(x) for x in pts) < n:
        g = rng.normal(size=(n * 2, 3))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        keep = g[:, 2] < 0.15
        pts.append(g[keep] * 0.55)
    return np.vstack(pts)[:n]


def write_las_rgb(path: str, pts: np.ndarray, cols_u8: np.ndarray) -> None:
    """Write compact ASPRS LAS 1.2 Format 2 (XYZ + 16-bit RGB)."""
    n = len(pts)
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    scale = np.array([1e-3, 1e-3, 1e-3], dtype=np.float64)
    offset = bmin.astype(np.float64)

    hdr = bytearray(227)
    hdr[0:4] = b"LASF"
    hdr[24] = 1
    hdr[25] = 2
    struct.pack_into("<H", hdr, 94, 227)
    struct.pack_into("<I", hdr, 96, 227)
    hdr[104] = 2
    struct.pack_into("<H", hdr, 105, 26)
    struct.pack_into("<I", hdr, 107, n)
    struct.pack_into("<ddd", hdr, 131, *scale)
    struct.pack_into("<ddd", hdr, 155, *offset)
    struct.pack_into("<dddddd", hdr, 179, bmax[0], bmin[0], bmax[1], bmin[1], bmax[2], bmin[2])

    dt = np.dtype([
        ("x", "<i4"), ("y", "<i4"), ("z", "<i4"),
        ("i", "<u2"), ("b1", "u1"), ("b2", "u1"), ("b3", "i1"), ("b4", "u1"), ("b5", "<u2"),
        ("r", "<u2"), ("g", "<u2"), ("b", "<u2"),
    ])
    arr = np.zeros(n, dtype=dt)
    arr["x"] = np.rint((pts[:, 0] - offset[0]) / scale[0]).astype("<i4")
    arr["y"] = np.rint((pts[:, 1] - offset[1]) / scale[1]).astype("<i4")
    arr["z"] = np.rint((pts[:, 2] - offset[2]) / scale[2]).astype("<i4")
    arr["r"] = cols_u8[:, 0].astype("<u2") << 8
    arr["g"] = cols_u8[:, 1].astype("<u2") << 8
    arr["b"] = cols_u8[:, 2].astype("<u2") << 8
    with open(path, "wb") as f:
        f.write(hdr)
        arr.tofile(f)


def sample_urban_als_rgb(n: int, rng: np.random.Generator):
    """Compact 100m x 100m x 18m colored urban ALS block (ASPRS .las 1.2 Format 2 with 16-bit RGB)."""
    buildings = [
        (14, 42, 16, 40, 12.0, True,  214, 124,  96),
        (56, 86, 14, 42, 16.5, False, 158, 178, 202),
        (16, 44, 58, 86, 14.0, False, 198, 174, 136),
        (58, 86, 58, 84, 11.0, True,  196, 118,  98),
    ]
    n_top = int(n * 0.78)
    gx = rng.uniform(0.0, 100.0, n_top)
    gy = rng.uniform(0.0, 100.0, n_top)
    gz = 1.6 * np.sin(gx * 0.05) * np.cos(gy * 0.05)
    cols = np.zeros((n_top, 3), dtype=np.uint8)
    road = (np.abs(gx - 50.0) < 4.5) | (np.abs(gy - 50.0) < 4.5)
    cols[~road, 0] = 84
    cols[~road, 1] = 152
    cols[~road, 2] = 76
    cols[road] = np.array([96, 102, 110], dtype=np.uint8)
    for (x0, x1, y0, y1, bh, gable, cr, cg, cb) in buildings:
        m = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
        if gable:
            mid = 0.5 * (y0 + y1)
            gz[m] = bh + 3.0 * (1.0 - np.abs(gy[m] - mid) / (0.5 * (y1 - y0)))
        else:
            gz[m] = bh
        cols[m] = np.array([cr, cg, cb], dtype=np.uint8)

    # Vertical facades
    wall_pts, wall_cols = [], []
    n_each = (n - n_top) // len(buildings)
    for (x0, x1, y0, y1, bh, gable, cr, cg, cb) in buildings:
        wcol = np.array([min(240, cr + 28), min(240, cg + 28), min(240, cb + 28)], dtype=np.uint8)
        for side in range(4):
            ns = n_each // 4
            t = rng.uniform(0.0, 1.0, ns)
            u = rng.uniform(0.0, 1.0, ns)
            if side == 0: wx = np.full(ns, x0); wy = y0 + t * (y1 - y0)
            elif side == 1: wx = np.full(ns, x1); wy = y0 + t * (y1 - y0)
            elif side == 2: wx = x0 + t * (x1 - x0); wy = np.full(ns, y0)
            else: wx = x0 + t * (x1 - x0); wy = np.full(ns, y1)
            wz = 1.6 * np.sin(wx * 0.05) * np.cos(wy * 0.05) + u * bh
            wall_pts.append(np.column_stack([wx, wy, wz]))
            wall_cols.append(np.tile(wcol, (ns, 1)))

    pts = np.vstack([np.column_stack([gx, gy, gz])] + wall_pts)
    all_cols = np.vstack([cols] + wall_cols)
    # Swap Y/Z so Y is up in WebGL2 viewer
    pts_yup = np.column_stack([pts[:, 0], pts[:, 2], -pts[:, 1]])
    return pts_yup, all_cols


def sample_lidar_road_32ch(rng: np.random.Generator) -> np.ndarray:
    """Compact 32-ring rotating LiDAR urban street scan (.bin float32 XYZI, ~23K pts)."""
    rows = []
    for r in range(32):
        elev = math.radians(-22.0 + r * (24.0 / 31.0))
        for c in range(720):
            az = math.pi - c * (2.0 * math.pi / 720.0)
            ca, sa = math.cos(az), math.sin(az)
            ce, se = math.cos(elev), math.sin(elev)
            # Ground plane z = -1.75m and roadside building walls at |y| = 14m
            d_ground = (-1.75 / se) if se < -0.025 else 999.0
            d_wall = (14.0 / max(abs(sa * ce), 1e-4)) if abs(sa * ce) > 0.05 else 999.0
            dist = min(d_ground, d_wall, 42.0)
            # Add two parked cars at (x=10, y=-4.5) and (x=-12, y=4.5)
            x, y, z = dist * ce * ca, dist * ce * sa, dist * se
            for (cx, cy) in ((10.0, -4.2), (-12.0, 4.2)):
                # Ray-box hit approximation along ray
                dx, dy = ce * ca, ce * sa
                t_c = cx * dx + cy * dy
                if 2.0 < t_c < dist:
                    px, py, pz = t_c * dx, t_c * dy, t_c * se
                    if abs(px - cx) < 2.2 and abs(py - cy) < 1.0 and -1.75 <= pz <= 0.1:
                        dist = max(2.0, t_c - 1.1)
                        x, y, z = dist * ce * ca, dist * ce * sa, dist * se
            rows.append((x, y, z, 0.5))
    return np.asarray(rows, dtype=np.float32)


PRESET_META = [
    {
        "id": "rotated_cube",
        "name": "Rotated CAD Cube",
        "category": "Exact B-Rep",
        "n_pts": 12000,
        "default_res": 32,
        "default_open": False,
        "desc": "Off-axis rotated cube (23/37/19 deg). Auto-reconstructs to theoretical-minimum 12 exact triangles.",
    },
    {
        "id": "acute_wedge_20deg",
        "name": "20-deg Acute Wedge",
        "category": "Exact B-Rep",
        "n_pts": 12000,
        "default_res": 32,
        "default_open": False,
        "desc": "Extreme 20-deg sharp dihedral prism. Exact integer half-space clipping yields 8 triangles with zero tip rounding.",
    },
    {
        "id": "thin_plate_20to1",
        "name": "20:1 Thin CAD Plate",
        "category": "Exact B-Rep",
        "n_pts": 12000,
        "default_res": 32,
        "default_open": False,
        "desc": "Ultra-thin 20:1 aspect-ratio slab. Reconstructs all 6 faces cleanly to 12 exact triangles.",
    },
    {
        "id": "cad_l_bracket",
        "name": "Non-Convex L-Bracket",
        "category": "Non-Convex CAD",
        "n_pts": 15000,
        "default_res": 32,
        "default_open": False,
        "desc": "Non-convex extruded CAD bracket with concave 90-deg notch. CSG-VHO + Link-Condition coplanar collapse.",
    },
    {
        "id": "genus1_ring",
        "name": "Genus-1 Hollow Ring",
        "category": "Weingarten-CSG",
        "n_pts": 16000,
        "default_res": 48,
        "default_open": False,
        "desc": "Hollow bushing (Euler chi=0): Weingarten shape operator peels 2 planes + inner/outer cylinders deterministically.",
    },
    {
        "id": "drilled_cube",
        "name": "Drilled CAD Block",
        "category": "Weingarten-CSG",
        "n_pts": 18000,
        "default_res": 48,
        "default_open": False,
        "desc": "Cube with cylindrical through-hole (chi=0): 6 planes + 1 inner cylinder with razor-sharp circular rims.",
    },
    {
        "id": "sphere_cut_cube",
        "name": "Sphere-Cut Cube",
        "category": "Weingarten-CSG",
        "n_pts": 18000,
        "default_res": 48,
        "default_open": False,
        "desc": "Boolean box minus sphere cavity (chi=2): 6 planes + 1 inner sphere + Crease-Snap + flat collapse.",
    },
    {
        "id": "trefoil_knot",
        "name": "Trefoil Knot (Genus 1)",
        "category": "Smooth Organic",
        "n_pts": 15000,
        "default_res": 48,
        "default_open": False,
        "desc": "Smooth knotted tube (chi=0). OD-GWN + Patch-DWG reconstructs strict 2-manifold with zero self-intersections.",
    },
    {
        "id": "noisy_organic",
        "name": "Noisy Organic (0.5% Noise)",
        "category": "Noise Stress",
        "n_pts": 15000,
        "default_res": 48,
        "default_open": False,
        "desc": "Corrugated organic surface with 0.5% 3D Gaussian noise. Gauss-integral self-calibration stays watertight & SI=0.",
    },
    {
        "id": "open_bowl",
        "name": "Open Hemisphere Scan",
        "category": "Open Surface",
        "n_pts": 12000,
        "default_res": 48,
        "default_open": True,
        "desc": "Incomplete open scan missing its top cap. Toggle Open-Surface Balloon Trimming to compare closed vs open.",
    },
]


def ensure_presets(presets_dir: str) -> None:
    os.makedirs(presets_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    generators = {
        "rotated_cube": lambda n: sample_box_surface(1.04, 1.04, 1.04, n, rng) @ rot_euler(23, 37, 19).T,
        "acute_wedge_20deg": lambda n: sample_polygon_prism(
            [(0.0, 0.0), (1.2, 0.0), (1.2 * math.cos(math.radians(20)), 1.2 * math.sin(math.radians(20)))],
            0.8, n, rng,
        ),
        "thin_plate_20to1": lambda n: sample_box_surface(1.2, 1.2, 0.06, n, rng),
        "cad_l_bracket": lambda n: sample_polygon_prism(
            [(0, 0), (1.0, 0), (1.0, 0.45), (0.45, 0.45), (0.45, 1.0), (0, 1.0)],
            0.6, n, rng,
        ),
        "genus1_ring": lambda n: sample_genus1_ring(0.25, 0.55, 0.45, n, rng),
        "drilled_cube": lambda n: sample_drilled_cube(0.55, 0.27, n, rng),
        "sphere_cut_cube": lambda n: sample_sphere_cut_cube(0.55, [0.45, 0.45, 0.45], 0.42, n, rng),
        "trefoil_knot": lambda n: sample_trefoil_knot(n, rng),
        "noisy_organic": lambda n: sample_bumpy_organic(n, 0.005, rng),
        "open_bowl": lambda n: sample_open_bowl(n, rng),
    }

    for meta in PRESET_META:
        pid = meta["id"]
        path = os.path.join(presets_dir, f"{pid}.ply")
        if not os.path.exists(path):
            pts = generators[pid](meta["n_pts"])
            write_binary_ply(path, pts)

    # Phase 18 Real-World Format Presets (.las 1.2 with 16-bit RGB, and rotating LiDAR .bin)
    las_path = os.path.join(presets_dir, "urban_als_rgb.las")
    if not os.path.exists(las_path):
        als_pts, als_cols = sample_urban_als_rgb(12000, rng)
        write_las_rgb(las_path, als_pts, als_cols)

    bin_path = os.path.join(presets_dir, "lidar_road_32ch.bin")
    if not os.path.exists(bin_path):
        lidar_xyzi = sample_lidar_road_32ch(rng)
        lidar_xyzi.tofile(bin_path)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ensure_presets(os.path.join(here, "presets"))
    print("Generated all demo presets.")
