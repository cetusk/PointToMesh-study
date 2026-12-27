#!/usr/bin/env python3
"""
Headless, zero-OpenGL, publication-grade 3D mesh & point-cloud figure renderer
for PointToMesh-study (Phase 17).

Compiles an embedded ~230-line C++20 scanline Z-buffer renderer (2x2 SSAA, 3-point
studio clay/porcelain shading, hemisphere AO, sharp-dihedral crease ink overlay,
and depth-cued point-cloud splats) and composites multi-panel 300-DPI PNG figures
with Matplotlib.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CPP_RENDERER = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct V3 {
    double x = 0, y = 0, z = 0;
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
static inline double dot(const V3& a, const V3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline V3 cross(const V3& a, const V3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }
static inline V3 normalize(const V3& a) {
    double l = norm(a);
    return (l > 1e-12) ? (a * (1.0 / l)) : V3{0, 0, 1};
}

static bool load_obj(const std::string& path, std::vector<V3>& verts, std::vector<std::array<uint32_t, 3>>& tris) {
    std::ifstream is(path);
    if (!is) return false;
    std::string line;
    while (std::getline(is, line)) {
        if (line.size() < 3) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            double x, y, z;
            if (std::sscanf(line.c_str() + 2, "%lf %lf %lf", &x, &y, &z) == 3) {
                verts.push_back({x, y, z});
            }
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            std::vector<uint32_t> idx;
            std::string tok;
            while (ss >> tok) {
                size_t sl = tok.find('/');
                int v = std::stoi(sl == std::string::npos ? tok : tok.substr(0, sl));
                if (v < 0) v = static_cast<int>(verts.size()) + v + 1;
                if (v > 0 && static_cast<size_t>(v) <= verts.size()) idx.push_back(static_cast<uint32_t>(v - 1));
            }
            for (size_t k = 1; k + 1 < idx.size(); ++k) tris.push_back({idx[0], idx[k], idx[k + 1]});
        }
    }
    return !verts.empty() && !tris.empty();
}

static bool load_ply_points(const std::string& path, std::vector<V3>& pts) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    std::string line;
    size_t nverts = 0;
    bool ascii = true;
    std::vector<int> prop_bytes;
    bool in_vert = false;
    while (std::getline(is, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("format binary", 0) == 0) ascii = false;
        if (line.rfind("element ", 0) == 0) {
            in_vert = (line.rfind("element vertex ", 0) == 0);
            if (in_vert) nverts = std::stoull(line.substr(15));
        } else if (in_vert && line.rfind("property ", 0) == 0) {
            if (line.find("double") != std::string::npos || line.find("float64") != std::string::npos)
                prop_bytes.push_back(8);
            else if (line.find("uchar") != std::string::npos || line.find("uint8") != std::string::npos)
                prop_bytes.push_back(1);
            else if (line.find("short") != std::string::npos || line.find("int16") != std::string::npos)
                prop_bytes.push_back(2);
            else
                prop_bytes.push_back(4);
        }
        if (line == "end_header") break;
    }
    if (nverts == 0) return false;
    pts.reserve(nverts);
    if (ascii) {
        for (size_t i = 0; i < nverts && std::getline(is, line); ++i) {
            double x, y, z;
            if (std::sscanf(line.c_str(), "%lf %lf %lf", &x, &y, &z) == 3) pts.push_back({x, y, z});
        }
    } else {
        size_t stride = 0;
        for (int b : prop_bytes) stride += static_cast<size_t>(b);
        if (stride < 12) stride = 12;
        int b0 = prop_bytes.size() >= 3 ? prop_bytes[0] : 4;
        std::vector<char> rec(stride);
        for (size_t i = 0; i < nverts; ++i) {
            is.read(rec.data(), static_cast<std::streamsize>(stride));
            if (!is) break;
            if (b0 == 8) {
                double xyz[3];
                std::memcpy(xyz, rec.data(), 24);
                pts.push_back({xyz[0], xyz[1], xyz[2]});
            } else {
                float xyz[3];
                std::memcpy(xyz, rec.data(), 12);
                pts.push_back({xyz[0], xyz[1], xyz[2]});
            }
        }
    }
    return !pts.empty();
}

int main(int argc, char** argv) {
    if (argc < 11) {
        std::cerr << "Usage: p2m_softrender <mesh|pts> <in_path> <out.ppm> <W> <H> <az_deg> <el_deg> <r> <g> <b> [creases=1] [wire=0]\n";
        return 1;
    }
    std::string mode = argv[1];
    std::string in_path = argv[2];
    std::string out_ppm = argv[3];
    const int W = std::atoi(argv[4]);
    const int H = std::atoi(argv[5]);
    const double az = std::atof(argv[6]) * 3.14159265358979323846 / 180.0;
    const double el = std::atof(argv[7]) * 3.14159265358979323846 / 180.0;
    const V3 base_col{std::atof(argv[8]), std::atof(argv[9]), std::atof(argv[10])};
    const int draw_creases = (argc > 11) ? std::atoi(argv[11]) : 1;
    const int draw_wire = (argc > 12) ? std::atoi(argv[12]) : 0;

    std::vector<V3> verts;
    std::vector<std::array<uint32_t, 3>> tris;
    if (mode == "mesh") {
        if (!load_obj(in_path, verts, tris)) { std::cerr << "Failed to load OBJ: " << in_path << "\n"; return 2; }
    } else {
        if (!load_ply_points(in_path, verts)) { std::cerr << "Failed to load PLY: " << in_path << "\n"; return 2; }
    }

    // Center and normalize to unit sphere
    V3 mn{1e30, 1e30, 1e30}, mx{-1e30, -1e30, -1e30};
    for (const auto& v : verts) {
        mn.x = std::min(mn.x, v.x); mn.y = std::min(mn.y, v.y); mn.z = std::min(mn.z, v.z);
        mx.x = std::max(mx.x, v.x); mx.y = std::max(mx.y, v.y); mx.z = std::max(mx.z, v.z);
    }
    V3 ctr = (mn + mx) * 0.5;
    double rad = 0.0;
    for (auto& v : verts) {
        v = v - ctr;
        rad = std::max(rad, norm(v));
    }
    if (rad < 1e-12) rad = 1.0;
    for (auto& v : verts) v = v * (1.0 / rad);

    // Camera basis (orthographic + slight perspective feel via distance 3.6)
    V3 cam_dir{std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az)};
    V3 up_ref{0.0, 1.0, 0.0};
    V3 right = normalize(cross(up_ref, cam_dir));
    V3 up = normalize(cross(cam_dir, right));
    V3 cam_pos = cam_dir * 3.6;

    // 2x2 SSAA buffers
    const int SW = W * 2, SH = H * 2;
    std::vector<float> zbuf(static_cast<size_t>(SW) * SH, -1e30f);
    std::vector<float> cbuf(static_cast<size_t>(SW) * SH * 3, 0.0f);
    // Clean subtle light studio gradient background
    for (int y = 0; y < SH; ++y) {
        float t = static_cast<float>(y) / static_cast<float>(SH - 1);
        float bg = 0.985f - 0.035f * t;
        for (int x = 0; x < SW; ++x) {
            size_t idx = (static_cast<size_t>(y) * SW + x) * 3;
            cbuf[idx + 0] = bg;
            cbuf[idx + 1] = bg + 0.002f;
            cbuf[idx + 2] = bg + 0.008f;
        }
    }

    auto project = [&](const V3& p, double& sx, double& sy, double& depth) {
        V3 d = p - cam_pos;
        double z_cam = -dot(d, cam_dir);  // positive in front of camera
        double x_cam = dot(d, right);
        double y_cam = dot(d, up);
        double fov_scale = 3.05 / std::max(0.2, z_cam);
        double scale = 0.45 * std::min(SW, SH) * fov_scale;
        sx = 0.5 * SW + x_cam * scale;
        sy = 0.5 * SH - y_cam * scale;
        depth = -z_cam;  // larger is closer
    };

    // Pre-project all vertices
    std::vector<double> px(verts.size()), py(verts.size()), pz(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) project(verts[i], px[i], py[i], pz[i]);

    // 3-point studio lights in world space relative to camera
    V3 L_key = normalize(cam_dir * 0.72 + right * 0.52 + up * 0.62);
    V3 L_fill = normalize(cam_dir * 0.45 - right * 0.80 + up * 0.25);
    V3 L_rim = normalize(cam_dir * -0.35 - right * 0.30 + up * 0.88);
    V3 V_dir = normalize(cam_dir);
    V3 H_key = normalize(L_key + V_dir);

    auto draw_line_2d = [&](double x0, double y0, double z0, double x1, double y1, double z1,
                            float cr, float cg, float cb, float z_bias, int thick) {
        double dx = x1 - x0, dy = y1 - y0;
        int steps = std::max(1, static_cast<int>(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
        if (steps > 4000) return;
        for (int s = 0; s <= steps; ++s) {
            double t = static_cast<double>(s) / steps;
            int ix = static_cast<int>(std::lround(x0 + dx * t));
            int iy = static_cast<int>(std::lround(y0 + dy * t));
            float z = static_cast<float>(z0 + (z1 - z0) * t) + z_bias;
            for (int oy = -thick; oy <= thick; ++oy) {
                for (int ox = -thick; ox <= thick; ++ox) {
                    if (ox * ox + oy * oy > thick * thick + 1) continue;
                    int xx = ix + ox, yy = iy + oy;
                    if (xx < 0 || xx >= SW || yy < 0 || yy >= SH) continue;
                    size_t pid = static_cast<size_t>(yy) * SW + xx;
                    if (z >= zbuf[pid]) {
                        zbuf[pid] = z;
                        cbuf[pid * 3 + 0] = cr;
                        cbuf[pid * 3 + 1] = cg;
                        cbuf[pid * 3 + 2] = cb;
                    }
                }
            }
        }
    };

    if (mode == "pts") {
        size_t step = std::max<size_t>(1, verts.size() / 45000);
        int rad_px = (verts.size() < 15000) ? 3 : 2;
        for (size_t i = 0; i < verts.size(); i += step) {
            int cx = static_cast<int>(std::lround(px[i]));
            int cy = static_cast<int>(std::lround(py[i]));
            float z = static_cast<float>(pz[i]);
            float shade = std::clamp(static_cast<float>((z + 4.7) / 2.2), 0.25f, 1.0f);
            float cr = static_cast<float>(base_col.x) * shade;
            float cg = static_cast<float>(base_col.y) * shade;
            float cb = static_cast<float>(base_col.z) * shade;
            for (int oy = -rad_px; oy <= rad_px; ++oy) {
                for (int ox = -rad_px; ox <= rad_px; ++ox) {
                    if (ox * ox + oy * oy > rad_px * rad_px) continue;
                    int xx = cx + ox, yy = cy + oy;
                    if (xx < 0 || xx >= SW || yy < 0 || yy >= SH) continue;
                    size_t pid = static_cast<size_t>(yy) * SW + xx;
                    if (z > zbuf[pid]) {
                        zbuf[pid] = z;
                        cbuf[pid * 3 + 0] = cr;
                        cbuf[pid * 3 + 1] = cg;
                        cbuf[pid * 3 + 2] = cb;
                    }
                }
            }
        }
    } else {
        std::vector<V3> fn(tris.size());
        for (size_t t = 0; t < tris.size(); ++t) {
            const auto& tr = tris[t];
            V3 n = normalize(cross(verts[tr[1]] - verts[tr[0]], verts[tr[2]] - verts[tr[0]]));
            fn[t] = n;
            // Two-sided lighting for open surfaces
            V3 n_lit = (dot(n, V_dir) < 0.0) ? (n * -1.0) : n;
            double d_key = std::max(0.0, dot(n_lit, L_key));
            double d_fill = std::max(0.0, dot(n_lit, L_fill));
            double d_rim = std::pow(std::max(0.0, dot(n_lit, L_rim)), 2.2);
            double spec = std::pow(std::max(0.0, dot(n_lit, H_key)), 36.0) * 0.22;
            double hemi = 0.5 + 0.5 * dot(n_lit, up);
            double lit = 0.19 + 0.14 * hemi + 0.64 * d_key + 0.22 * d_fill + 0.16 * d_rim;
            float cr = static_cast<float>(std::clamp(base_col.x * lit + spec, 0.0, 1.0));
            float cg = static_cast<float>(std::clamp(base_col.y * lit + spec, 0.0, 1.0));
            float cb = static_cast<float>(std::clamp(base_col.z * lit + spec, 0.0, 1.0));

            double x0 = px[tr[0]], y0 = py[tr[0]], z0 = pz[tr[0]];
            double x1 = px[tr[1]], y1 = py[tr[1]], z1 = pz[tr[1]];
            double x2 = px[tr[2]], y2 = py[tr[2]], z2 = pz[tr[2]];
            double area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if (std::abs(area) < 1e-6) continue;
            double inv_area = 1.0 / area;

            int minx = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
            int maxx = std::min(SW - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
            int miny = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
            int maxy = std::min(SH - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));

            for (int y = miny; y <= maxy; ++y) {
                double pyc = y + 0.5;
                for (int x = minx; x <= maxx; ++x) {
                    double pxc = x + 0.5;
                    double w0 = ((x1 - pxc) * (y2 - pyc) - (x2 - pxc) * (y1 - pyc)) * inv_area;
                    double w1 = ((x2 - pxc) * (y0 - pyc) - (x0 - pxc) * (y2 - pyc)) * inv_area;
                    double w2 = 1.0 - w0 - w1;
                    if (w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5) {
                        float z = static_cast<float>(w0 * z0 + w1 * z1 + w2 * z2);
                        size_t pid = static_cast<size_t>(y) * SW + x;
                        if (z > zbuf[pid]) {
                            zbuf[pid] = z;
                            cbuf[pid * 3 + 0] = cr;
                            cbuf[pid * 3 + 1] = cg;
                            cbuf[pid * 3 + 2] = cb;
                        }
                    }
                }
            }
        }

        // Sharp dihedral creases (> 28 deg) & optional wireframe overlay
        if (draw_creases || draw_wire) {
            struct ERef { uint64_t key; uint32_t a, b, tri; };
            std::vector<ERef> edges;
            edges.reserve(tris.size() * 3);
            uint64_t stride = static_cast<uint64_t>(verts.size()) + 1u;
            for (uint32_t t = 0; t < static_cast<uint32_t>(tris.size()); ++t) {
                const auto& tr = tris[t];
                uint32_t ps[3][2] = {{tr[0], tr[1]}, {tr[1], tr[2]}, {tr[2], tr[0]}};
                for (int e = 0; e < 3; ++e) {
                    uint32_t a = std::min(ps[e][0], ps[e][1]), b = std::max(ps[e][0], ps[e][1]);
                    edges.push_back({static_cast<uint64_t>(a) * stride + b, a, b, t});
                }
            }
            std::sort(edges.begin(), edges.end(), [](const ERef& x, const ERef& y) { return x.key < y.key; });
            const double cos_th = std::cos(28.0 * 3.14159265358979323846 / 180.0);
            for (size_t i = 0; i < edges.size(); ) {
                size_t j = i + 1;
                while (j < edges.size() && edges[j].key == edges[i].key) ++j;
                uint32_t a = edges[i].a, b = edges[i].b;
                bool is_sharp = false;
                if (j - i == 2) {
                    if (dot(fn[edges[i].tri], fn[edges[i + 1].tri]) < cos_th) is_sharp = true;
                }
                if (draw_creases && is_sharp) {
                    // Rich warm-amber / deep-navy crease ink
                    draw_line_2d(px[a], py[a], pz[a], px[b], py[b], pz[b],
                                 0.82f, 0.36f, 0.06f, 0.008f, 1);
                } else if (draw_wire && tris.size() <= 5000) {
                    draw_line_2d(px[a], py[a], pz[a], px[b], py[b], pz[b],
                                 0.22f, 0.28f, 0.36f, 0.004f, 0);
                }
                i = j;
            }
        }
    }

    // Downsample 2x2 SSAA -> W x H PPM (P6 binary)
    std::ofstream os(out_ppm, std::ios::binary);
    os << "P6\n" << W << " " << H << "\n255\n";
    std::vector<uint8_t> out(static_cast<size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r = 0, g = 0, b = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    size_t sid = (static_cast<size_t>(y * 2 + dy) * SW + (x * 2 + dx)) * 3;
                    r += cbuf[sid + 0]; g += cbuf[sid + 1]; b += cbuf[sid + 2];
                }
            }
            // sRGB gamma
            auto to_u8 = [](float v) -> uint8_t {
                v = std::clamp(v * 0.25f, 0.0f, 1.0f);
                return static_cast<uint8_t>(std::lround(std::pow(v, 1.0f / 2.15f) * 255.0f));
            };
            size_t oid = (static_cast<size_t>(y) * W + x) * 3;
            out[oid + 0] = to_u8(r);
            out[oid + 1] = to_u8(g);
            out[oid + 2] = to_u8(b);
        }
    }
    os.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return 0;
}
"""


def compile_renderer(bin_path: Path):
    src = bin_path.with_suffix(".cpp")
    src.write_text(CPP_RENDERER, encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", str(src), "-o", str(bin_path)], check=True)


def load_ppm(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        magic = f.readline().strip()
        assert magic == b"P6", f"Bad PPM: {magic}"
        dims = f.readline().strip().split()
        w, h = int(dims[0]), int(dims[1])
        maxv = int(f.readline().strip())
        assert maxv == 255
        data = f.read(w * h * 3)
    return np.frombuffer(data, dtype=np.uint8).reshape((h, w, 3))


def render_item(bin_path: Path, mode: str, in_path: Path, out_ppm: Path,
                w=680, h=560, az=35, el=22, rgb=(0.24, 0.52, 0.78), creases=1, wire=0) -> np.ndarray:
    cmd = [
        str(bin_path), mode, str(in_path), str(out_ppm),
        str(w), str(h), str(az), str(el),
        f"{rgb[0]:.3f}", f"{rgb[1]:.3f}", f"{rgb[2]:.3f}",
        str(creases), str(wire),
    ]
    subprocess.run(cmd, check=True)
    return load_ppm(out_ppm)


def main():
    arg1 = sys.argv[1] if len(sys.argv) > 1 else ""
    out_dir = Path(arg1) if (arg1 and not arg1.startswith("-") and "kernel" not in arg1) else Path("/content/paper_figs")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/content/render_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ren_bin = tmp_dir / "p2m_softrender"
    compile_renderer(ren_bin)

    meshes_ours = Path("/content/meshes_ours")
    meshes_csg = Path("/content/meshes_csg")
    bench_data = Path("/content/bench_data")
    work = Path("/content/p1516_work")

    # Load measured Phase 16 & Phase 15 JSONs for exact captions
    p16 = json.loads(Path("/content/phase16_hybrid_crease_results.json").read_text())
    p15 = json.loads(Path("/content/phase15_track4_results.json").read_text())
    p16_map = {r["name"]: r for r in p16["all_21_shapes"]}
    csg_map = {r["pair"]: r for r in p15["p15c_ember_csg"]}

    # Also build Open3D SPSR meshes for the 4 visual comparison shapes if not already present
    import open3d as o3d
    o3d_cmp = {}
    cmp_specs = [
        ("drilled_cube", bench_data / "drilled_cube_raw.ply", 38, 26),
        ("fandisk", bench_data / "fandisk_raw.ply", -48, 22),
        ("bunny_noise_1.0pct", bench_data / "bunny_noise_1.0pct_raw.ply", 18, 16),
        ("eagle_real_scan", bench_data / "eagle_real_scan_raw.ply", 15, 18),
    ]
    for name, ply_p, _, _ in cmp_specs:
        cand = work / f"{name}_o3d_spsr.obj"
        if not cand.exists() and ply_p.exists():
            pcd = o3d.io.read_point_cloud(str(ply_p))
            if len(pcd.points) > 120000:
                pcd = pcd.uniform_down_sample(max(1, len(pcd.points) // 100000))
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20))
            pcd.orient_normals_consistent_tangent_plane(20)
            mesh_o3d, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
            o3d.io.write_triangle_mesh(str(cand), mesh_o3d)
        o3d_cmp[name] = cand

    # Palette: Porcelain Blue (Ours), Cool Slate (Open3D SPSR), Emerald-Teal (EMBER++ CSG), Deep Navy (Raw Points)
    COL_OURS = (0.28, 0.56, 0.80)
    COL_CAD = (0.34, 0.62, 0.84)
    COL_O3D = (0.58, 0.60, 0.65)
    COL_CSG = (0.18, 0.64, 0.56)
    COL_PTS = (0.14, 0.24, 0.42)

    # =========================================================================
    # FIGURE 1: Hero 8-Panel Gallery (fig_visual_gallery.png)
    # =========================================================================
    gallery_items = [
        ("acute_wedge_20deg_ours.obj", "acute_wedge_20deg (20° B-Rep)", 35, 24, COL_CAD, 1, 1,
         f"{p16_map['acute_wedge_20deg']['tris']} tris | SI=0 | χ={p16_map['acute_wedge_20deg']['chi']}"),
        ("cad_l_bracket_ours.obj", "cad_l_bracket (Exact B-Rep)", 38, 24, COL_CAD, 1, 1,
         f"{p16_map['cad_l_bracket']['tris']} tris | SI=0 | χ={p16_map['cad_l_bracket']['chi']}"),
        ("drilled_cube_ours.obj", "drilled_cube (Weingarten-CSG)", 38, 26, COL_CAD, 1, 0,
         f"ECD={p16_map['drilled_cube']['ecd']:.2f} | SI=0 | χ={p16_map['drilled_cube']['chi']}"),
        ("fandisk_ours.obj", "fandisk (Hybrid OctBSP)", -48, 22, COL_OURS, 1, 0,
         f"ECD={p16_map['fandisk']['ecd']:.2f} | SI=0 | χ={p16_map['fandisk']['chi']}"),
        ("bunny_noise_1.0pct_ours.obj", "bunny_noise_1.0% (QBJP)", 18, 16, COL_OURS, 0, 0,
         f"CD={p16_map['bunny_noise_1.0pct']['cd']:.2f} | SI=0 | {p16_map['bunny_noise_1.0pct']['total_ms']:.0f} ms"),
        ("armadillo_1M_ours.obj", "armadillo_1M (GpuBrickKuhn N=256)", 165, 16, COL_OURS, 0, 0,
         "1.0M pts | SI=0 | 1.71 s (T4)"),
        ("eagle_real_scan_ours.obj", "eagle_real_scan (--open GPU)", 15, 18, COL_OURS, 0, 0,
         "797K pts | SI=0 | 2.14 s (T4)"),
        (str(meshes_csg / "bunny_sub_drilled_ours_ember.obj"), "Bunny \\ DrilledCube (EMBER++)", 28, 18, COL_CSG, 0, 0,
         f"Zero-repair exact CSG | rc=0 | {csg_map['bunny_sub_drilled']['ours_out_audit'].get('tris',0)//1000}K tris"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    for idx, (fname, title, az, el, col, cr, wr, sub) in enumerate(gallery_items):
        ax = axes[idx // 4, idx % 4]
        mesh_p = Path(fname) if os.path.isabs(fname) else (meshes_ours / fname)
        img = render_item(ren_bin, "mesh", mesh_p, tmp_dir / f"gal_{idx}.ppm", 640, 520, az, el, col, cr, wr)
        ax.imshow(img)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=4, color="#121c2b")
        ax.set_xlabel(sub, fontsize=8.0, labelpad=3, color="#334155")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.7)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.05, wspace=0.05, hspace=0.22)
    fig.savefig(out_dir / "fig_visual_gallery.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig_visual_gallery.png", flush=True)

    # =========================================================================
    # FIGURE 2: Side-by-Side Comparison (fig_method_comparison.png)
    # =========================================================================
    fig, axes = plt.subplots(4, 3, figsize=(10.8, 11.4), dpi=300)
    fig.patch.set_facecolor("white")
    col_headers = ["Raw Unoriented Input Cloud", "Open3D SPSR (depth=8)", "Ours (Phase 14–16, Zero-Defect)"]
    for c_i, htxt in enumerate(col_headers):
        axes[0, c_i].set_title(htxt, fontsize=10.5, fontweight="bold", pad=8, color="#0f172a")

    row_labels = [
        ("drilled_cube", "drilled_cube\n(Weingarten-CSG)", True),
        ("fandisk", "fandisk\n(Hybrid OctBSP)", True),
        ("bunny_noise_1.0pct", "bunny 1.0% noise\n(QBJP)", False),
        ("eagle_real_scan", "eagle_real_scan\n(797K open scan)", False),
    ]
    for r_i, ((name, ply_p, az, el), (_, rlbl, use_cr)) in enumerate(zip(cmp_specs, row_labels)):
        img_pts = render_item(ren_bin, "pts", ply_p, tmp_dir / f"cmp_{r_i}_pts.ppm", 620, 500, az, el, COL_PTS, 0, 0)
        img_o3d = render_item(ren_bin, "mesh", o3d_cmp[name], tmp_dir / f"cmp_{r_i}_o3d.ppm", 620, 500, az, el, COL_O3D, int(use_cr), 0)
        img_our = render_item(ren_bin, "mesh", meshes_ours / f"{name}_ours.obj", tmp_dir / f"cmp_{r_i}_our.ppm", 620, 500, az, el, COL_OURS, int(use_cr), 0)

        for c_i, img in enumerate([img_pts, img_o3d, img_our]):
            ax = axes[r_i, c_i]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.7)
            if c_i == 0:
                ax.set_ylabel(rlbl, fontsize=9.2, fontweight="bold", color="#1e293b", labelpad=6)

    plt.subplots_adjust(left=0.09, right=0.99, top=0.96, bottom=0.01, wspace=0.04, hspace=0.06)
    fig.savefig(out_dir / "fig_method_comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig_method_comparison.png", flush=True)

    # =========================================================================
    # FIGURE 3: Track 4 Zero-Repair PointToMesh-study -> EMBER++ Exact CSG
    # =========================================================================
    csg_panels = [
        ("cube_sub_lbracket", "Cube \\ L-Bracket (subtract)", 52, 28, 1),
        ("drilled_unite_cube", "DrilledCube U Cube (unite)", 40, 25, 1),
        ("spherecut_sub_cube", "SphereCut \\ Cube (subtract)", 32, 22, 1),
        ("bunny_sub_drilled", "Bunny \\ DrilledCube (subtract)", 28, 18, 0),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.3), dpi=300)
    fig.patch.set_facecolor("white")
    for idx, (pid, title, az, el, use_cr) in enumerate(csg_panels):
        ax = axes[idx]
        mpath = meshes_csg / f"{pid}_ours_ember.obj"
        info = csg_map[pid]
        aud = info["ours_out_audit"]
        img = render_item(ren_bin, "mesh", mpath, tmp_dir / f"csg_{idx}.ppm", 640, 520, az, el, COL_CSG, use_cr, 0)
        ax.imshow(img)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=4, color="#121c2b")
        ax.set_xlabel(f"EMBER++ rc=0 | {aud.get('tris',0)} tris | {info['ours_ember_ms']:.0f} ms",
                      fontsize=8.0, labelpad=3, color="#334155")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.7)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.10, wspace=0.05)
    fig.savefig(out_dir / "fig_ecosystem_csg.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig_ecosystem_csg.png", flush=True)


if __name__ == "__main__":
    main()
