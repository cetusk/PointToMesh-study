#!/usr/bin/env python3
"""Real-World Stanford 3D Scan Dataset Benchmark & 3D Shaded Renderer:
Tests OD-GWN, Uniform Viscous, Auto-Brush (Phase 38), and SV-VER 4-Pillar (Phase 39)
on Stanford Armadillo, Damaged Armadillo (Missing Patch + Noise), Stanford Bunny,
Stanford Dragon, and Real Single-View Optical Range Scan (ArmadilloStandFrontCarve_0)."""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / ("p2m_sota_runner.exe" if os.name == "nt" else "p2m_sota_runner")
STANFORD_DIR = ROOT.parent / "PCC-study" / "data" / "raw" / "stanford"
OUT_JSON = ROOT / "docs" / "phase39_stanford_real_benchmark.json"
OUT_MD = ROOT / "docs" / "phase39_stanford_real_benchmark.md"
IMG_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "build" / "stanford_renders")


def write_png_rgb(path: Path, img: np.ndarray) -> None:
    """Zero-dependency PNG writer from HxWx3 uint8 array."""
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def load_ply_xyz(path: Path) -> np.ndarray:
    """Read ASCII or binary_little_endian / binary_big_endian PLY vertices (Stanford PLYs are big-endian!)."""
    with open(path, "rb") as f:
        fmt = "ascii"
        n_verts = 0
        in_v = False
        props = []
        type_map = {
            "char": ("b", 1), "int8": ("b", 1), "uchar": ("B", 1), "uint8": ("B", 1),
            "short": ("h", 2), "int16": ("h", 2), "ushort": ("H", 2), "uint16": ("H", 2),
            "int": ("i", 4), "int32": ("i", 4), "uint": ("I", 4), "uint32": ("I", 4),
            "float": ("f", 4), "float32": ("f", 4), "double": ("d", 8), "float64": ("d", 8),
        }
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line == "end_header":
                break
            toks = line.split()
            if not toks:
                continue
            if toks[0] == "format":
                fmt = toks[1]
            elif toks[0] == "element":
                in_v = (toks[1] == "vertex")
                if in_v:
                    n_verts = int(toks[2])
            elif toks[0] == "property" and in_v and toks[1] != "list":
                props.append((toks[2], toks[1]))
        if fmt == "ascii":
            pts = np.zeros((n_verts, 3), dtype=np.float64)
            names = [p[0] for p in props]
            ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
            for i in range(n_verts):
                vals = f.readline().decode("ascii").split()
                pts[i] = (float(vals[ix]), float(vals[iy]), float(vals[iz]))
            return pts
        endian = ">" if "big" in fmt else "<"
        dt = np.dtype([(name, endian + type_map[t][0]) for name, t in props])
        arr = np.frombuffer(f.read(n_verts * dt.itemsize), dtype=dt, count=n_verts)
        return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)


def write_ply_bin_le(path: Path, pts: np.ndarray) -> None:
    pts32 = np.asarray(pts, dtype=np.float32)
    with open(path, "wb") as f:
        hdr = (
            f"ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(pts32)}\n"
            f"property float x\nproperty float y\nproperty float z\nend_header\n"
        ).encode("ascii")
        f.write(hdr)
        f.write(np.ascontiguousarray(pts32, dtype="<f4").tobytes())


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


def sample_mesh(verts: np.ndarray, tris: np.ndarray, n: int = 16000, seed: int = 42) -> np.ndarray:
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


def chamfer_rms_p95_permille(a: np.ndarray, b: np.ndarray, diag: float):
    if len(a) == 0 or len(b) == 0:
        return float("inf"), float("inf"), float("inf")
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    sc = 1000.0 / max(diag, 1e-9)
    cd = 0.5 * (float(da.mean()) + float(db.mean())) * sc
    rms = float(np.sqrt(0.5 * (np.mean(da ** 2) + np.mean(db ** 2)))) * sc
    p95 = float(max(np.percentile(da, 95), np.percentile(db, 95))) * sc
    return cd, rms, p95


def render_mesh_phong(verts: np.ndarray, tris: np.ndarray, yaw_deg: float, pitch_deg: float,
                      w: int = 320, h: int = 320, base_col=(0.48, 0.76, 0.96),
                      flip_y: bool = False) -> np.ndarray:
    """Fast vectorized orthographic Z-buffered Phong 3D mesh renderer (pure NumPy!)."""
    bg = np.array([15, 20, 30], dtype=np.uint8)
    img = np.broadcast_to(bg, (h, w, 3)).copy()
    if len(verts) == 0 or len(tris) == 0:
        return img

    # Normalize to [-1, 1]
    mn, mx = verts.min(axis=0), verts.max(axis=0)
    ctr = 0.5 * (mn + mx)
    ext = max(float(np.max(mx - mn)), 1e-9)
    V = (verts - ctr) / (0.55 * ext)
    if flip_y:
        V[:, 1] = -V[:, 1]

    # Rotate by yaw (around Y) then pitch (around X)
    ya, pa = math.radians(yaw_deg), math.radians(pitch_deg)
    cy, sy = math.cos(ya), math.sin(ya)
    cp, sp = math.cos(pa), math.sin(pa)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    R = Rx @ Ry
    Vr = V @ R.T

    v0 = Vr[tris[:, 0]]
    v1 = Vr[tris[:, 1]]
    v2 = Vr[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fl[:, 0] > 1e-12
    v0, v1, v2, fn = v0[valid], v1[valid], v2[valid], fn[valid] / fl[valid]

    # Flip normals facing away from camera (+Z) so open sheets & both sides shade cleanly
    fn = np.where(fn[:, 2:3] < 0, -fn, fn)

    # Studio 3-point Phong lighting
    L1 = np.array([0.45, 0.55, 0.70]); L1 /= np.linalg.norm(L1)
    L2 = np.array([-0.65, -0.25, 0.45]); L2 /= np.linalg.norm(L2)
    Vdir = np.array([0.0, 0.0, 1.0])
    H1 = L1 + Vdir; H1 /= np.linalg.norm(H1)

    d1 = np.clip(fn @ L1, 0.0, 1.0)
    d2 = np.clip(fn @ L2, 0.0, 1.0) * 0.38
    spec = (np.clip(fn @ H1, 0.0, 1.0) ** 28.0) * 0.30
    rim = ((1.0 - np.clip(fn[:, 2], 0.0, 1.0)) ** 2.6) * 0.22
    bc = np.array(base_col, dtype=np.float64)[None, :]
    lit = bc * (0.20 + 0.78 * d1[:, None] + d2[:, None]) + spec[:, None] * 0.85 + rim[:, None] * np.array([[0.25, 0.65, 0.98]])
    tri_rgb = np.clip(lit * 255.0, 0, 255).astype(np.uint8)

    # Project to pixel coords
    sx0 = (v0[:, 0] * 0.46 + 0.5) * (w - 1); sy0 = (0.5 - v0[:, 1] * 0.46) * (h - 1)
    sx1 = (v1[:, 0] * 0.46 + 0.5) * (w - 1); sy1 = (0.5 - v1[:, 1] * 0.46) * (h - 1)
    sx2 = (v2[:, 0] * 0.46 + 0.5) * (w - 1); sy2 = (0.5 - v2[:, 1] * 0.46) * (h - 1)
    z0, z1, z2 = v0[:, 2], v1[:, 2], v2[:, 2]

    # Painter's algorithm sorted back-to-front + fast pixel splatting for tiny tris & barycentric fill for larger tris
    zc = (z0 + z1 + z2) / 3.0
    order = np.argsort(zc)
    zbuf = np.full((h, w), -1e9, dtype=np.float32)

    # Vectorized centroid splat for sub-pixel/tiny triangles + exact bbox raster for larger triangles
    bx0 = np.clip(np.floor(np.minimum(np.minimum(sx0, sx1), sx2)).astype(np.int32), 0, w - 1)
    bx1 = np.clip(np.ceil(np.maximum(np.maximum(sx0, sx1), sx2)).astype(np.int32), 0, w - 1)
    by0 = np.clip(np.floor(np.minimum(np.minimum(sy0, sy1), sy2)).astype(np.int32), 0, h - 1)
    by1 = np.clip(np.ceil(np.maximum(np.maximum(sy0, sy1), sy2)).astype(np.int32), 0, h - 1)

    for idx in order:
        x0, x1, y0, y1 = int(bx0[idx]), int(bx1[idx]), int(by0[idx]), int(by1[idx])
        if x1 - x0 <= 1 and y1 - y0 <= 1:
            zc_v = float(zc[idx])
            if zc_v > zbuf[y0, x0]:
                zbuf[y0, x0] = zc_v
                img[y0, x0] = tri_rgb[idx]
            continue
        ax, ay = sx0[idx], sy0[idx]
        bx, by = sx1[idx], sy1[idx]
        cx, cy = sx2[idx], sy2[idx]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom
        xs = np.arange(x0, x1 + 1, dtype=np.float64)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float64)[:, None]
        l0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) * inv_d
        l1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) * inv_d
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not np.any(inside):
            continue
        zp = (l0 * z0[idx] + l1 * z1[idx] + l2 * z2[idx]).astype(np.float32)
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (zp > sub_z)
        if np.any(upd):
            sub_z[upd] = zp[upd]
            img[y0:y1 + 1, x0:x1 + 1][upd] = tri_rgb[idx]

    return img


def run_cli(args):
    proc = subprocess.run([str(BIN)] + args, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed: {args}\n{proc.stderr}\n{proc.stdout}")
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON: {proc.stdout}")


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    results = []

    with tempfile.TemporaryDirectory(prefix="p2m_stanford_") as td:
        tmp = Path(td)

        # Load real Stanford clouds (convert big-endian PLYs to fast binary_little_endian for CLI!)
        print("Loading Stanford datasets...")
        arma_pts = load_ply_xyz(STANFORD_DIR / "Armadillo.ply")
        bunny_pts = load_ply_xyz(STANFORD_DIR / "bunny" / "reconstruction" / "bun_zipper.ply")
        dragon_pts = load_ply_xyz(STANFORD_DIR / "dragon_recon" / "dragon_vrip_res2.ply")
        arma_scan_pts = load_ply_xyz(STANFORD_DIR / "Armadillo_scans" / "ArmadilloStandFrontCarve_0.ply")

        # Subsample huge scans deterministically to 50K for crisp fast benchmarking (GT remains full!)
        def sub_pts(pts, max_n=50000):
            if len(pts) <= max_n:
                return pts.copy()
            idx = np.linspace(0, len(pts) - 1, max_n, dtype=np.int64)
            return pts[idx].copy()

        arma_in = sub_pts(arma_pts, 50000)
        bunny_in = sub_pts(bunny_pts, 40000)
        dragon_in = sub_pts(dragon_pts, 50000)
        scan_in = sub_pts(arma_scan_pts, 45000)

        # Create Damaged Armadillo: carve a realistic front chest hole + inject 0.35% scanner noise!
        a_mn, a_mx = arma_pts.min(axis=0), arma_pts.max(axis=0)
        a_ctr = 0.5 * (a_mn + a_mx)
        a_diag = float(np.linalg.norm(a_mx - a_mn))
        # Armadillo faces -Z in Stanford coords; carve circular chest occlusion on front (-Z) torso!
        rel = (arma_in - a_ctr) / (0.5 * np.max(a_mx - a_mn))
        hole_c = np.array([0.0, 0.05, -0.45])
        d_hole = np.linalg.norm(rel - hole_c, axis=1)
        arma_dmg = arma_in[d_hole > 0.32].copy()
        arma_dmg += rng.normal(0.0, 0.0035 * a_diag, size=arma_dmg.shape)

        p_arma = tmp / "armadillo.ply"; write_ply_bin_le(p_arma, arma_in)
        p_arma_dmg = tmp / "armadillo_damaged.ply"; write_ply_bin_le(p_arma_dmg, arma_dmg)
        p_bunny = tmp / "bunny.ply"; write_ply_bin_le(p_bunny, bunny_in)
        p_dragon = tmp / "dragon.ply"; write_ply_bin_le(p_dragon, dragon_in)
        p_scan = tmp / "armadillo_front_scan.ply"; write_ply_bin_le(p_scan, scan_in)

        datasets = [
            # (id, title, path, gt_pts, base_res, yaw, pitch, is_open_scan)
            ("armadillo", "Stanford Armadillo (50K pts)", p_arma, arma_pts, 64, 180.0, 8.0, False),
            ("armadillo_damaged", "Armadillo Damaged (Hole + 0.35% Noise)", p_arma_dmg, arma_pts, 64, 180.0, 8.0, False),
            ("bunny", "Stanford Bunny (35.9K pts)", p_bunny, bunny_pts, 64, 18.0, 10.0, False),
            ("dragon", "Stanford Dragon (50K pts)", p_dragon, dragon_pts, 64, 18.0, 12.0, False),
            ("armadillo_partial_scan", "Armadillo Real Front Range Scan (45K)", p_scan, arma_scan_pts, 64, 180.0, 8.0, True),
        ]

        methods = [
            ("OD-GWN", "odgwn", lambda res: ["--res", str(res), "--no-sor", "--no-cad-lock", "--no-analytic-csg", "--no-brep"]),
            ("Uniform Viscous", "visc", lambda res: ["--res", str(res), "--no-sor", "--viscous", "--viscosity", "0.45"]),
            ("Auto-Brush (Ph38)", "autobrush", lambda res: ["--res", str(res), "--no-sor", "--viscous-auto"]),
            ("SV-VER (4-Pillar)", "svver", lambda res: ["--res", str(res), "--no-sor", "--sv-ver"]),
        ]

        for did, title, dpath, gt_pts, res, yaw, pitch, is_open in datasets:
            diag = float(np.linalg.norm(gt_pts.max(axis=0) - gt_pts.min(axis=0)))
            print(f"\n=== {title} (N_base={res}) ===")
            for mlabel, mtag, args_fn in methods:
                out_obj = tmp / f"{did}_{mtag}.obj"
                j = run_cli(["--in", str(dpath)] + args_fn(res) + ["--out", str(out_obj)])
                v, t = load_obj(out_obj)
                spts = sample_mesh(v, t, 18000, seed=42)
                cd, rms, p95 = chamfer_rms_p95_permille(spts, gt_pts, diag)

                # Render 3D shaded PNG for OD-GWN, Auto-Brush, and SV-VER
                img_path = ""
                if mtag in ("odgwn", "autobrush", "svver"):
                    col_map = {
                        "odgwn": (0.62, 0.72, 0.88),
                        "autobrush": (0.36, 0.82, 0.76),
                        "svver": (0.42, 0.76, 0.98),
                    }
                    im = render_mesh_phong(v, t, yaw, pitch, 300, 300, base_col=col_map[mtag])
                    ip = IMG_DIR / f"{did}_{mtag}.png"
                    write_png_rgb(ip, im)
                    img_path = ip.name

                eff_n = j.get("sv_eff_N", res) if mtag == "svver" else res
                row = {
                    "dataset": did, "title": title, "method": mlabel, "tag": mtag,
                    "eff_N": eff_n, "tris": j["tris"], "ms": round(j["total_ms"], 1),
                    "si": j["si"], "bnd_e": j["bnd_e"], "nme": j["nme"], "deg": j["deg"], "chi": j["chi"],
                    "cd_pm": round(cd, 3), "rms_pm": round(rms, 3), "p95_pm": round(p95, 3),
                    "zopen": bool(j.get("sv_zopen", False)), "img": img_path,
                }
                results.append(row)
                print(f"  {mlabel:18s} | N={eff_n:3d} | {j['tris']:7,d} tris | {j['total_ms']:6.1f} ms | "
                      f"CD={cd:5.3f}‰ RMS={rms:5.3f}‰ P95={p95:5.3f}‰ | SI={j['si']} NME={j['nme']} Deg={j['deg']} chi={j['chi']}")

    OUT_JSON.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    lines = [
        "# Phase 39 Real Stanford 3D Scan Benchmark (Armadillo, Bunny, Dragon & Partial Range Scan)",
        "",
        "Metrics `CD`, `RMS`, `P95` are in **permille (‰ = 10⁻³ of bounding-box diagonal)** — lower is better.",
        "",
        "| Dataset | Method | N_eff | Tris | Time (ms) | CD (‰) | RMS (‰) | P95 (‰) | SI | BndE | NME | Deg | χ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['dataset']}` | {r['method']} | {r['eff_N']} | {r['tris']:,} | {r['ms']:.1f} | "
            f"{r['cd_pm']:.3f} | {r['rms_pm']:.3f} | {r['p95_pm']:.3f} | "
            f"{r['si']} | {r['bnd_e']} | {r['nme']} | {r['deg']} | {r['chi']} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSAVED:", OUT_MD)


if __name__ == "__main__":
    main()
