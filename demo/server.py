#!/usr/bin/env python3
# Copyright 2026 PointToMesh-study contributors
# Licensed under the Apache License, Version 2.0
"""Zero-framework local interactive 3D WebGL2 demo server for PointToMesh-study.
Requires ONLY Python 3 stdlib + NumPy + native p2m_sota_runner / p2m_audit_obj.

Launch:
    python demo/server.py
Then open http://127.0.0.1:8765 in your browser.
"""
import argparse
import base64
import json
import math
import os
import subprocess
import tempfile
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from generate_presets import PRESET_META, ensure_presets, write_binary_ply

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(DEMO_DIR)
PRESETS_DIR = os.path.join(DEMO_DIR, "presets")
OUTPUTS_DIR = os.path.join(DEMO_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def find_binary(base_name: str) -> str:
    candidates = [
        os.path.join(REPO_DIR, "build", f"{base_name}.exe"),
        os.path.join(REPO_DIR, "build_cuda", f"{base_name}.exe"),
        os.path.join(REPO_DIR, "build_local", f"{base_name}.exe"),
        os.path.join(REPO_DIR, "build", base_name),
        os.path.join(REPO_DIR, "build_cuda", base_name),
        os.path.join(REPO_DIR, "build_local", base_name),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Binary '{base_name}' not found. Checked: {candidates}")


def read_ply_xyz(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        fmt = "ascii"
        n_verts = 0
        props = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                break
            s = line.decode("ascii", errors="ignore").strip()
            if s.startswith("format"):
                fmt = s.split()[1]
            elif s.startswith("element vertex"):
                n_verts = int(s.split()[2])
                in_vertex = True
            elif s.startswith("element "):
                in_vertex = False
            elif s.startswith("property ") and in_vertex:
                parts = s.split()
                if parts[1] != "list":
                    props.append((parts[1], parts[2]))
            elif s == "end_header":
                break

        if n_verts <= 0:
            return np.zeros((0, 3), dtype=np.float32)

        type_map = {
            "float": "f", "float32": "f", "double": "d", "float64": "d",
            "uchar": "B", "uint8": "B", "char": "b", "int8": "b",
            "ushort": "H", "uint16": "H", "short": "h", "int16": "h",
            "uint": "I", "uint32": "I", "int": "i", "int32": "i",
        }
        if fmt == "ascii":
            pts = np.zeros((n_verts, 3), dtype=np.float32)
            xi = next((i for i, (_, n) in enumerate(props) if n == "x"), 0)
            yi = next((i for i, (_, n) in enumerate(props) if n == "y"), 1)
            zi = next((i for i, (_, n) in enumerate(props) if n == "z"), 2)
            for i in range(n_verts):
                parts = f.readline().decode("ascii", errors="ignore").split()
                if len(parts) >= 3:
                    pts[i, 0] = float(parts[xi])
                    pts[i, 1] = float(parts[yi])
                    pts[i, 2] = float(parts[zi])
            return pts
        endian = "<" if "little" in fmt else ">"
        dt_fields = []
        used = set()
        for idx, (pt, pn) in enumerate(props):
            code = type_map.get(pt, "f")
            name = pn if pn not in used else f"p{idx}"
            used.add(name)
            dt_fields.append((name, endian + code))
        dt = np.dtype(dt_fields)
        raw = np.frombuffer(f.read(n_verts * dt.itemsize), dtype=dt, count=n_verts)
        return np.column_stack([raw["x"], raw["y"], raw["z"]]).astype(np.float32)


def parse_uploaded_pointcloud(filename: str, data: bytes) -> np.ndarray:
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".ply":
        with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as tf:
            tf.write(data)
            tmp = tf.name
        try:
            return read_ply_xyz(tmp)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    pts = []
    for raw_line in data.decode("utf-8", errors="ignore").splitlines():
        s = raw_line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()[1:4] if s.startswith("v ") else s.replace(",", " ").split()[:3]
        if len(parts) == 3:
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                    pts.append((x, y, z))
            except ValueError:
                pass
    return np.asarray(pts, dtype=np.float32)


def read_obj_mesh(path: str):
    verts, tris = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                p = line.split()[1:]
                idx = [int(tok.split("/")[0]) - 1 for tok in p]
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.uint32)


def extract_mesh_render_buffers(verts: np.ndarray, tris: np.ndarray):
    if len(verts) == 0 or len(tris) == 0:
        return {
            "verts_b64": "", "tris_b64": "", "creases_b64": "",
            "num_verts": 0, "num_tris": 0, "num_crease_segs": 0,
        }
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

    edges = np.vstack([
        np.sort(tris[:, [0, 1]], axis=1),
        np.sort(tris[:, [1, 2]], axis=1),
        np.sort(tris[:, [2, 0]], axis=1),
    ])
    tri_ids = np.tile(np.arange(len(tris), dtype=np.int32), 3)
    keys = edges[:, 0].astype(np.uint64) * np.uint64(len(verts) + 1) + edges[:, 1].astype(np.uint64)
    order = np.argsort(keys)
    keys_s, edges_s, tids_s = keys[order], edges[order], tri_ids[order]
    pair_idx = np.nonzero(keys_s[:-1] == keys_s[1:])[0]

    crease_pts = np.zeros((0, 3), dtype=np.float32)
    if len(pair_idx) > 0:
        dots = np.sum(fn[tids_s[pair_idx]] * fn[tids_s[pair_idx + 1]], axis=1)
        sharp = dots < math.cos(math.radians(28.0))
        if np.any(sharp):
            se = edges_s[pair_idx[sharp]]
            crease_pts = np.empty((len(se) * 2, 3), dtype=np.float32)
            crease_pts[0::2] = verts[se[:, 0]]
            crease_pts[1::2] = verts[se[:, 1]]

    return {
        "verts_b64": base64.b64encode(verts.astype(np.float32).tobytes()).decode("ascii"),
        "tris_b64": base64.b64encode(tris.astype(np.uint32).tobytes()).decode("ascii"),
        "creases_b64": base64.b64encode(crease_pts.tobytes()).decode("ascii"),
        "num_verts": int(len(verts)),
        "num_tris": int(len(tris)),
        "num_crease_segs": int(len(crease_pts) // 2),
    }


def run_json_binary(args_list, timeout=180):
    proc = subprocess.run(args_list, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    raise RuntimeError(f"No JSON found in output: {proc.stdout[-300:]}")


ensure_presets(PRESETS_DIR)
SOTA_BIN = find_binary("p2m_sota_runner")
AUDIT_BIN = find_binary("p2m_audit_obj")
LAST_OBJ_PATH = os.path.join(OUTPUTS_DIR, "latest_reconstructed.obj")


class DemoHandler(BaseHTTPRequestHandler):
    def _send_bytes(self, code: int, body: bytes, ctype: str, extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj):
        self._send_bytes(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            with open(os.path.join(DEMO_DIR, "index.html"), "rb") as f:
                self._send_bytes(200, f.read(), "text/html; charset=utf-8")
            return
        if path == "/api/presets":
            self._send_json(200, {"presets": PRESET_META, "runner": os.path.basename(SOTA_BIN)})
            return
        if path == "/api/download/latest.obj":
            if not os.path.isfile(LAST_OBJ_PATH):
                self._send_json(404, {"detail": "No reconstructed mesh yet"})
                return
            with open(LAST_OBJ_PATH, "rb") as f:
                self._send_bytes(
                    200, f.read(), "text/plain; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="reconstructed_p2m.obj"'},
                )
            return
        self._send_json(404, {"detail": f"Not found: {path}"})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/reconstruct":
            self._send_json(404, {"detail": "Not found"})
            return

        tmp_in = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            preset_id = req.get("preset_id")
            resolution = max(16, min(128, int(req.get("resolution", 32))))
            noise_pct = float(req.get("noise_pct", 0.0))
            open_mode = bool(req.get("open_mode", False))
            open_mult = float(req.get("open_mult", 3.0))
            smooth_only = bool(req.get("smooth_only", False))
            engine_mode = str(req.get("engine_mode", "sv_ver"))
            decimate = bool(req.get("decimate", False))
            custom_name = req.get("custom_name")
            custom_b64 = req.get("custom_b64")

            if custom_b64 and custom_name:
                pts = parse_uploaded_pointcloud(custom_name, base64.b64decode(custom_b64))
                if len(pts) < 16:
                    self._send_json(400, {"detail": "Uploaded point cloud has fewer than 16 valid XYZ points."})
                    return
                source_name = custom_name
            elif preset_id:
                ply_path = os.path.join(PRESETS_DIR, f"{preset_id}.ply")
                if not os.path.isfile(ply_path):
                    self._send_json(404, {"detail": f"Preset '{preset_id}' not found."})
                    return
                pts = read_ply_xyz(ply_path)
                source_name = preset_id
            else:
                self._send_json(400, {"detail": "Provide either preset_id or custom file."})
                return

            if noise_pct > 0.0:
                rng = np.random.default_rng(42)
                diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
                pts = (pts + rng.normal(0.0, (noise_pct / 100.0) * diag, size=pts.shape)).astype(np.float32)

            with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as tf:
                tmp_in = tf.name
            write_binary_ply(tmp_in, pts)

            cmd = [SOTA_BIN, "--ply", tmp_in, "--res", str(resolution), "--out", LAST_OBJ_PATH, "--skip-audit"]
            if engine_mode == "sv_ver":
                cmd.append("--sv-ver")
            elif engine_mode == "sv_ver_4x":
                cmd.append("--sv-ver-4x")
            elif engine_mode == "udf":
                cmd.append("--udf")
            elif open_mode:
                cmd.extend(["--open", "--open-mult", f"{open_mult:.2f}"])
            if decimate:
                cmd.append("--decimate")
            if smooth_only:
                cmd.extend(["--no-analytic-csg", "--no-cad-lock"])

            t0 = time.perf_counter()
            run_info = run_json_binary(cmd, timeout=180)
            wall_ms = (time.perf_counter() - t0) * 1000.0

            t_aud0 = time.perf_counter()
            audit_info = run_json_binary([AUDIT_BIN, LAST_OBJ_PATH], timeout=120)
            audit_ms = (time.perf_counter() - t_aud0) * 1000.0

            verts, tris = read_obj_mesh(LAST_OBJ_PATH)
            mesh_bufs = extract_mesh_render_buffers(verts, tris)

            self._send_json(200, {
                "source": source_name,
                "num_pts": int(len(pts)),
                "pts_b64": base64.b64encode(pts.astype(np.float32).tobytes()).decode("ascii"),
                "bounds": {"min": pts.min(axis=0).tolist(), "max": pts.max(axis=0).tolist()},
                "mesh": mesh_bufs,
                "run": run_info,
                "audit": audit_info,
                "wall_ms": round(wall_ms, 1),
                "audit_ms": round(audit_ms, 1),
            })
        except Exception as e:
            self._send_json(500, {"detail": str(e)})
        finally:
            if tmp_in and os.path.exists(tmp_in):
                try:
                    os.remove(tmp_in)
                except OSError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"[PointToMesh-study Demo] Runner : {SOTA_BIN}", flush=True)
    print(f"[PointToMesh-study Demo] Auditor: {AUDIT_BIN}", flush=True)
    print(f"[PointToMesh-study Demo] Ready  : http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
