// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// WebAssembly (Emscripten) bridge exposing the exact C++20 PointToMesh-study
// Phase 18 engine (universal .ply/.las/.xyz/.bin/.obj I/O, RGB color transfer,
// Auto-SOR, Auto-Open, SensorLattice LiDAR, SI=0 spatial tiling, binary .ply
// export, and FixedInt orient3d_exact topology auditor) to browsers.

#define main p2m_sota_runner_main
#include "../src/p2m_sota_runner.cpp"
#undef main

#include "p2m/viscous_envelope.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define P2M_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define P2M_EXPORT
#endif

namespace {

std::string g_json;
std::vector<float> g_in_pts;
std::vector<float> g_in_cols;
std::vector<float> g_verts;
std::vector<float> g_vcols;
std::vector<uint32_t> g_tris;
std::vector<float> g_creases;
std::string g_obj_text;
std::vector<uint8_t> g_ply_bytes;
std::string g_recipe_json;

// Phase 37: Persistent interactive Viscous Envelope session in WASM memory
p2m::ViscousEnvelopeSession g_visc_sess;
p2m::PointCloudData g_visc_cloud;
bool g_visc_has_rgb = false;
int g_visc_stroke_count = 0;

bool load_obj_file(const std::string& path, p2m::TriMesh& mesh, std::string& raw_out, std::vector<float>& out_vcols) {
    mesh.clear();
    raw_out.clear();
    out_vcols.clear();
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    std::ostringstream raw_ss;
    raw_ss << is.rdbuf();
    raw_out = raw_ss.str();

    bool any_rgb = false;
    std::vector<std::array<float, 3>> cols_tmp;
    std::istringstream lines(raw_out);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.size() < 3) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            double x, y, z;
            if (ss >> x >> y >> z) {
                mesh.verts.push_back({x, y, z});
                double r, g, b;
                if (ss >> r >> g >> b) {
                    any_rgb = true;
                    cols_tmp.push_back({
                        static_cast<float>(std::clamp(r, 0.0, 1.0)),
                        static_cast<float>(std::clamp(g, 0.0, 1.0)),
                        static_cast<float>(std::clamp(b, 0.0, 1.0))
                    });
                } else {
                    cols_tmp.push_back({0.42f, 0.72f, 0.94f});
                }
            }
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            std::vector<uint32_t> idx;
            std::string tok;
            bool ok = true;
            while (ss >> tok) {
                size_t sl = tok.find('/');
                int v = 0;
                try {
                    v = std::stoi(sl == std::string::npos ? tok : tok.substr(0, sl));
                } catch (...) {
                    ok = false;
                    break;
                }
                if (v < 0) v = static_cast<int>(mesh.verts.size()) + v + 1;
                if (v <= 0 || static_cast<size_t>(v) > mesh.verts.size()) {
                    ok = false;
                    break;
                }
                idx.push_back(static_cast<uint32_t>(v - 1));
            }
            if (!ok) continue;
            for (size_t k = 1; k + 1 < idx.size(); ++k) {
                mesh.tris.push_back({idx[0], idx[k], idx[k + 1]});
            }
        }
    }
    if (any_rgb && cols_tmp.size() == mesh.verts.size()) {
        out_vcols.resize(cols_tmp.size() * 3);
        for (size_t i = 0; i < cols_tmp.size(); ++i) {
            out_vcols[i * 3 + 0] = cols_tmp[i][0];
            out_vcols[i * 3 + 1] = cols_tmp[i][1];
            out_vcols[i * 3 + 2] = cols_tmp[i][2];
        }
    }
    return true;
}

bool load_obj_points_to_xyz(const std::string& obj_path, const std::string& xyz_path) {
    std::ifstream is(obj_path);
    if (!is) return false;
    std::ofstream os(xyz_path);
    if (!os) return false;
    std::string line;
    size_t cnt = 0;
    while (std::getline(is, line)) {
        if (line.size() < 4 || line[0] != 'v' || line[1] != ' ') continue;
        os << line.substr(2) << '\n';
        ++cnt;
    }
    return cnt >= 4;
}

void add_noise_to_cloud(p2m::PointCloudData& cloud, double noise_pct) {
    if (!(noise_pct > 0.0) || cloud.pts.size() < 4) return;
    p2m::Vec3d mn = cloud.pts[0], mx = cloud.pts[0];
    for (const auto& p : cloud.pts) {
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
    }
    const double diag = p2m::norm(mx - mn);
    const double sigma = (noise_pct / 100.0) * diag;
    uint32_t s = 42u;
    auto next_u01 = [&]() -> double {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (static_cast<double>(s) + 1.0) / 4294967297.0;
    };
    bool has_spare = false;
    double spare = 0.0;
    auto gauss = [&]() -> double {
        if (has_spare) { has_spare = false; return spare; }
        double u = std::max(1e-12, next_u01());
        double v = next_u01();
        double r = std::sqrt(-2.0 * std::log(u));
        double th = 2.0 * 3.14159265358979323846 * v;
        spare = r * std::sin(th);
        has_spare = true;
        return r * std::cos(th);
    };
    for (auto& p : cloud.pts) {
        p.x += sigma * gauss();
        p.y += sigma * gauss();
        p.z += sigma * gauss();
    }
}

bool write_temp_ply(const std::string& path, const p2m::PointCloudData& cloud) {
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const bool has_rgb = (cloud.colors.size() == cloud.pts.size() && !cloud.colors.empty());
    os << "ply\nformat binary_little_endian 1.0\n"
       << "element vertex " << cloud.pts.size() << "\n"
       << "property float x\nproperty float y\nproperty float z\n";
    if (has_rgb) {
        os << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    }
    os << "end_header\n";
    for (size_t i = 0; i < cloud.pts.size(); ++i) {
        float xyz[3] = {
            static_cast<float>(cloud.pts[i].x),
            static_cast<float>(cloud.pts[i].y),
            static_cast<float>(cloud.pts[i].z)
        };
        os.write(reinterpret_cast<const char*>(xyz), 12);
        if (has_rgb) {
            os.write(reinterpret_cast<const char*>(cloud.colors[i].data()), 3);
        }
    }
    return static_cast<bool>(os);
}

void build_render_buffers(const p2m::TriMesh& mesh) {
    g_verts.resize(mesh.verts.size() * 3);
    for (size_t i = 0; i < mesh.verts.size(); ++i) {
        g_verts[i * 3 + 0] = static_cast<float>(mesh.verts[i].x);
        g_verts[i * 3 + 1] = static_cast<float>(mesh.verts[i].y);
        g_verts[i * 3 + 2] = static_cast<float>(mesh.verts[i].z);
    }

    g_tris.resize(mesh.tris.size() * 3);
    std::vector<p2m::Vec3d> fn(mesh.tris.size());
    for (size_t t = 0; t < mesh.tris.size(); ++t) {
        uint32_t i0 = mesh.tris[t][0], i1 = mesh.tris[t][1], i2 = mesh.tris[t][2];
        g_tris[t * 3 + 0] = i0;
        g_tris[t * 3 + 1] = i1;
        g_tris[t * 3 + 2] = i2;
        p2m::Vec3d e1 = mesh.verts[i1] - mesh.verts[i0];
        p2m::Vec3d e2 = mesh.verts[i2] - mesh.verts[i0];
        p2m::Vec3d c = p2m::cross(e1, e2);
        double l = p2m::norm(c);
        fn[t] = (l > 1e-12) ? (c / l) : p2m::Vec3d{0.0, 0.0, 1.0};
    }

    // Extract sharp crease edges (dihedral angle > 28 deg)
    struct EdgeRef {
        uint64_t key;
        uint32_t a, b, tri;
    };
    std::vector<EdgeRef> edges;
    edges.reserve(mesh.tris.size() * 3);
    const uint64_t nv_stride = static_cast<uint64_t>(mesh.verts.size()) + 1u;
    for (uint32_t t = 0; t < static_cast<uint32_t>(mesh.tris.size()); ++t) {
        const auto& tr = mesh.tris[t];
        const uint32_t pairs[3][2] = {{tr[0], tr[1]}, {tr[1], tr[2]}, {tr[2], tr[0]}};
        for (int e = 0; e < 3; ++e) {
            uint32_t a = std::min(pairs[e][0], pairs[e][1]);
            uint32_t b = std::max(pairs[e][0], pairs[e][1]);
            edges.push_back({static_cast<uint64_t>(a) * nv_stride + b, a, b, t});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeRef& x, const EdgeRef& y) {
        return x.key < y.key;
    });

    g_creases.clear();
    const double cos_thresh = std::cos(28.0 * 3.14159265358979323846 / 180.0);
    for (size_t i = 0; i + 1 < edges.size(); ++i) {
        if (edges[i].key == edges[i + 1].key) {
            double d = p2m::dot(fn[edges[i].tri], fn[edges[i + 1].tri]);
            if (d < cos_thresh) {
                const auto& pa = mesh.verts[edges[i].a];
                const auto& pb = mesh.verts[edges[i].b];
                g_creases.push_back(static_cast<float>(pa.x));
                g_creases.push_back(static_cast<float>(pa.y));
                g_creases.push_back(static_cast<float>(pa.z));
                g_creases.push_back(static_cast<float>(pb.x));
                g_creases.push_back(static_cast<float>(pb.y));
                g_creases.push_back(static_cast<float>(pb.z));
            }
        }
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (static_cast<unsigned char>(c) >= 0x20) out += c;
    }
    return out;
}

// Helper: Extract live viscous mesh, update WebGL2 buffers, optionally run exact audit & export buffers.
void finalize_viscous_frame(double edit_ms, double init_ms, bool run_audit, bool export_files) {
    double ext_ms = 0.0;
    p2m::TriMesh mesh = g_visc_sess.extract_mesh_normalized(&ext_ms);

    p2m::TopologyAuditResult aud{};
    double audit_ms = 0.0;
    if (run_audit && !mesh.tris.empty()) {
        auto ta0 = std::chrono::steady_clock::now();
        aud = p2m::audit_mesh_exact(mesh);
        audit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ta0).count();
    } else {
        aud.num_verts = mesh.verts.size();
        aud.num_tris = mesh.tris.size();
        aud.watertight = !mesh.tris.empty();
    }

    p2m::unnormalize_mesh(mesh, g_visc_sess.tf);

    g_vcols.clear();
    if (g_visc_has_rgb && !mesh.verts.empty()) {
        p2m::transfer_vertex_colors(mesh, g_visc_cloud.pts, g_visc_cloud.colors, 3);
        if (mesh.vert_colors.size() == mesh.verts.size()) {
            g_vcols.resize(mesh.verts.size() * 3);
            for (size_t i = 0; i < mesh.verts.size(); ++i) {
                g_vcols[i * 3 + 0] = mesh.vert_colors[i][0] / 255.0f;
                g_vcols[i * 3 + 1] = mesh.vert_colors[i][1] / 255.0f;
                g_vcols[i * 3 + 2] = mesh.vert_colors[i][2] / 255.0f;
            }
        }
    }

    build_render_buffers(mesh);

    if (export_files) {
        g_obj_text.clear();
        g_ply_bytes.clear();
        if (!mesh.tris.empty()) {
            if (mesh.write_obj("/out_visc.obj")) {
                std::ifstream ifs("/out_visc.obj", std::ios::binary);
                if (ifs) {
                    std::ostringstream ss;
                    ss << ifs.rdbuf();
                    g_obj_text = ss.str();
                }
            }
            if (mesh.write_ply("/out_visc.ply")) {
                std::ifstream pf("/out_visc.ply", std::ios::binary | std::ios::ate);
                if (pf) {
                    auto sz = pf.tellg();
                    if (sz > 0) {
                        g_ply_bytes.resize(static_cast<size_t>(sz));
                        pf.seekg(0, std::ios::beg);
                        pf.read(reinterpret_cast<char*>(g_ply_bytes.data()), sz);
                    }
                }
            }
        }
        g_recipe_json = g_visc_sess.serialize_recipe_json();
    }

    const double total_ms = init_ms + edit_ms + ext_ms;
    std::ostringstream out;
    out << "{\"ok\":true,\"viscous\":true,\"wall_ms\":" << std::fixed << std::setprecision(1) << total_ms
        << ",\"edit_ms\":" << edit_ms
        << ",\"extract_ms\":" << ext_ms
        << ",\"audit_ms\":" << audit_ms
        << ",\"audited\":" << (run_audit ? "true" : "false")
        << ",\"num_pts\":" << g_visc_cloud.pts.size()
        << ",\"has_rgb\":" << (!g_vcols.empty() ? "true" : "false")
        << ",\"strokes\":" << g_visc_sess.recipe_strokes.size()
        << ",\"can_undo\":" << (!g_visc_sess.undo_stack.empty() ? "true" : "false")
        << ",\"can_redo\":" << (!g_visc_sess.redo_stack.empty() ? "true" : "false")
        << ",\"tf\":{\"cx\":" << std::setprecision(6) << g_visc_sess.tf.center.x
        << ",\"cy\":" << g_visc_sess.tf.center.y
        << ",\"cz\":" << g_visc_sess.tf.center.z
        << ",\"scale\":" << g_visc_sess.tf.scale << "}"
        << ",\"run\":{\"method\":\"ViscousPaste(v=" << std::setprecision(2) << g_visc_sess.opts.viscosity
        << ")+N" << g_visc_sess.N << "\""
        << ",\"total_ms\":" << std::setprecision(1) << total_ms
        << ",\"tree_ms\":" << g_visc_sess.init_stats.tight_ms
        << ",\"prim_ms\":" << g_visc_sess.init_stats.envelope_ms
        << ",\"contour_ms\":" << ext_ms
        << ",\"viscous\":true"
        << ",\"viscosity\":" << std::setprecision(2) << g_visc_sess.opts.viscosity
        << ",\"viscous_open_sheet\":" << (g_visc_sess.init_stats.detected_open_sheet ? "true" : "false")
        << ",\"viscous_bridge_r\":" << std::setprecision(4) << g_visc_sess.init_stats.bridge_radius
        << ",\"viscous_strokes\":" << g_visc_sess.recipe_strokes.size()
        << ",\"has_rgb\":" << (g_visc_has_rgb ? "true" : "false")
        << ",\"input_fmt\":\"" << json_escape(g_visc_cloud.format) << "\"}"
        << ",\"audit\":{\"verts\":" << aud.num_verts
        << ",\"tris\":" << aud.num_tris
        << ",\"si\":" << aud.self_intersections
        << ",\"bnd_e\":" << aud.boundary_edges
        << ",\"nme\":" << aud.non_manifold_edges
        << ",\"nmv\":" << aud.non_manifold_verts
        << ",\"deg\":" << aud.degenerate_tris
        << ",\"chi\":" << aud.euler_chi
        << ",\"wt\":" << (aud.watertight ? "true" : "false")
        << "}}";
    g_json = out.str();
}

}  // namespace

extern "C" {

// Phase 20 extended entry point:
//   fmt_code: 0=/in.ply, 1=/in.las, 2=/in.xyz, 3=/in.bin (KITTI LiDAR), 4=/in.obj (point cloud)
//   open_mode: 0=off, 1=--open, 2=--auto-open
//   sor_mode:  0=--no-sor, 1=--auto-sor, 2=--sor
//   tile_grid: 0=off, 2=2x2x1, 3=3x3x1, 4=4x4x1
//   fair_mode: 0=fast (--no-fair), 1=Smooth FairOD (--smooth --fair-flips 1 --fair-iters 1), 2=Ultra Fine Detail (--detail)
P2M_EXPORT int p2m_wasm_reconstruct_v20(int res, int open_mode, double open_mult,
                                        int smooth_only, int sor_mode, int fmt_code,
                                        int tile_grid, double noise_pct, int fair_mode) {
    g_json.clear();
    g_in_pts.clear();
    g_in_cols.clear();
    g_verts.clear();
    g_vcols.clear();
    g_tris.clear();
    g_creases.clear();
    g_obj_text.clear();
    g_ply_bytes.clear();

    if (res < 16) res = 16;
    if (res > 96) res = 96;

    std::string in_path = "/in.ply";
    if (fmt_code == 1) in_path = "/in.las";
    else if (fmt_code == 2) in_path = "/in.xyz";
    else if (fmt_code == 3) in_path = "/in.bin";
    else if (fmt_code == 4) {
        if (!load_obj_points_to_xyz("/in.obj", "/in_obj.xyz")) {
            g_json = "{\"ok\":false,\"error\":\"Failed to extract vertices from OBJ file\"}";
            return 0;
        }
        in_path = "/in_obj.xyz";
    }

    // Load cloud once so we can export raw input points + RGB colors to WebGL2 and optionally inject noise
    p2m::PointCloudData in_cloud;
    if (!p2m::load_point_cloud_auto(in_path, in_cloud) || in_cloud.pts.size() < 16) {
        g_json = "{\"ok\":false,\"error\":\"Failed to load point cloud (>= 16 valid XYZ points; note .laz requires decompression to .las)\"}";
        return 0;
    }

    std::string run_in_path = in_path;
    if (noise_pct > 0.0 && !in_cloud.is_lidar_scan) {
        add_noise_to_cloud(in_cloud, noise_pct);
        run_in_path = "/in_noisy.ply";
        if (!write_temp_ply(run_in_path, in_cloud)) {
            g_json = "{\"ok\":false,\"error\":\"Failed to stage noisy input buffer\"}";
            return 0;
        }
    }

    // Populate input point buffers for WebGL2 left split pane
    g_in_pts.resize(in_cloud.pts.size() * 3);
    for (size_t i = 0; i < in_cloud.pts.size(); ++i) {
        g_in_pts[i * 3 + 0] = static_cast<float>(in_cloud.pts[i].x);
        g_in_pts[i * 3 + 1] = static_cast<float>(in_cloud.pts[i].y);
        g_in_pts[i * 3 + 2] = static_cast<float>(in_cloud.pts[i].z);
    }
    if (in_cloud.colors.size() == in_cloud.pts.size() && !in_cloud.colors.empty()) {
        g_in_cols.resize(in_cloud.colors.size() * 3);
        for (size_t i = 0; i < in_cloud.colors.size(); ++i) {
            g_in_cols[i * 3 + 0] = in_cloud.colors[i][0] / 255.0f;
            g_in_cols[i * 3 + 1] = in_cloud.colors[i][1] / 255.0f;
            g_in_cols[i * 3 + 2] = in_cloud.colors[i][2] / 255.0f;
        }
    }

    std::vector<std::string> args = {
        "p2m_sota_runner",
        "--in", run_in_path,
        "--res", std::to_string(res),
        "--out", "/out.obj",
        "--out-ply", "/out.ply",
        "--skip-audit"
    };
    if (open_mode == 1) {
        args.push_back("--open");
        std::ostringstream ms;
        ms << std::fixed << std::setprecision(2) << open_mult;
        args.push_back("--open-mult");
        args.push_back(ms.str());
    } else if (open_mode == 2) {
        args.push_back("--auto-open");
        std::ostringstream ms;
        ms << std::fixed << std::setprecision(2) << open_mult;
        args.push_back("--open-mult");
        args.push_back(ms.str());
    } else if (open_mode == 3) {
        args.push_back("--udf");
    } else if (open_mode == 4) {
        args.push_back("--sv-ver");
    } else if (open_mode == 5) {
        args.push_back("--sv-ver-4x");
    }
    if (smooth_only) {
        args.push_back("--no-analytic-csg");
        args.push_back("--no-cad-lock");
        args.push_back("--no-hybrid-crease");
    }
    if (sor_mode == 0) args.push_back("--no-sor");
    else if (sor_mode == 2) args.push_back("--sor");
    else args.push_back("--auto-sor");

    if (tile_grid >= 2 && tile_grid <= 4 && !in_cloud.is_lidar_scan) {
        args.push_back("--tiles");
        args.push_back(std::to_string(tile_grid) + "," + std::to_string(tile_grid) + ",1");
        args.push_back("--tile-res");
        args.push_back(std::to_string(std::min(res, 48)));
    }
    if (fair_mode == 1) {
        args.push_back("--smooth");
        args.push_back("--fair-flips");
        args.push_back("1");
        args.push_back("--fair-iters");
        args.push_back("1");
    } else if (fair_mode >= 2) {
        args.push_back("--detail");
        args.push_back("--crease-snap");
        args.push_back("--fair-flips");
        args.push_back("2");
        args.push_back("--fair-iters");
        args.push_back("1");
        if (fair_mode >= 3) {
            args.push_back("--peel-pinholes");
            args.push_back("--decimate");
        }
    } else {
        args.push_back("--no-fair");
    }

    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& s : args) argv.push_back(s.data());

    std::ostringstream cap_out, cap_err;
    auto* old_out = std::cout.rdbuf(cap_out.rdbuf());
    auto* old_err = std::cerr.rdbuf(cap_err.rdbuf());

    auto t0 = std::chrono::steady_clock::now();
    int rc = 1;
    try {
        rc = p2m_sota_runner_main(static_cast<int>(argv.size()), argv.data());
    } catch (const std::exception& ex) {
        cap_err << ex.what();
        rc = 1;
    } catch (...) {
        cap_err << "Unknown C++ exception during reconstruction";
        rc = 1;
    }
    double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    std::cout.rdbuf(old_out);
    std::cerr.rdbuf(old_err);

    if (rc != 0) {
        std::string msg = cap_err.str();
        if (msg.empty()) msg = cap_out.str();
        if (msg.empty()) msg = "Reconstruction exited with non-zero status";
        g_json = "{\"ok\":false,\"error\":\"" + json_escape(msg) + "\"}";
        return 0;
    }

    std::string run_json = "{}";
    {
        std::istringstream iss(cap_out.str());
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.size() >= 2 && line.front() == '{' && line.back() == '}') {
                run_json = line;
            }
        }
    }

    p2m::TriMesh mesh;
    if (!load_obj_file("/out.obj", mesh, g_obj_text, g_vcols)) {
        g_json = "{\"ok\":false,\"error\":\"Failed to read reconstructed OBJ\"}";
        return 0;
    }
    {
        std::ifstream pf("/out.ply", std::ios::binary | std::ios::ate);
        if (pf) {
            auto sz = pf.tellg();
            if (sz > 0) {
                g_ply_bytes.resize(static_cast<size_t>(sz));
                pf.seekg(0, std::ios::beg);
                pf.read(reinterpret_cast<char*>(g_ply_bytes.data()), sz);
            }
        }
    }

    auto ta0 = std::chrono::steady_clock::now();
    p2m::TopologyAuditResult aud = p2m::audit_mesh_exact(mesh);
    double audit_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - ta0).count();

    build_render_buffers(mesh);

    std::ostringstream out;
    out << "{\"ok\":true,\"wall_ms\":" << std::fixed << std::setprecision(1) << wall_ms
        << ",\"audit_ms\":" << audit_ms
        << ",\"num_pts\":" << in_cloud.pts.size()
        << ",\"has_rgb\":" << (!g_vcols.empty() ? "true" : "false")
        << ",\"run\":" << run_json
        << ",\"audit\":{\"verts\":" << aud.num_verts
        << ",\"tris\":" << aud.num_tris
        << ",\"si\":" << aud.self_intersections
        << ",\"bnd_e\":" << aud.boundary_edges
        << ",\"nme\":" << aud.non_manifold_edges
        << ",\"nmv\":" << aud.non_manifold_verts
        << ",\"deg\":" << aud.degenerate_tris
        << ",\"chi\":" << aud.euler_chi
        << ",\"wt\":" << (aud.watertight ? "true" : "false")
        << "}}";
    g_json = out.str();
    return 1;
}

P2M_EXPORT int p2m_wasm_reconstruct_ex(int res, int open_mode, double open_mult,
                                       int smooth_only, int sor_mode, int fmt_code,
                                       int tile_grid, double noise_pct) {
    return p2m_wasm_reconstruct_v20(res, open_mode, open_mult, smooth_only, sor_mode, fmt_code, tile_grid, noise_pct, 1);
}

P2M_EXPORT int p2m_wasm_reconstruct(int res, int open_mode, double open_mult, int smooth_only) {
    return p2m_wasm_reconstruct_v20(res, open_mode, open_mult, smooth_only, 1, 0, 0, 0.0, 1);
}

P2M_EXPORT const char* p2m_get_json_ptr() { return g_json.c_str(); }
P2M_EXPORT const float* p2m_get_in_pts_ptr() { return g_in_pts.data(); }
P2M_EXPORT int p2m_get_in_pts_cnt() { return static_cast<int>(g_in_pts.size()); }
P2M_EXPORT const float* p2m_get_in_cols_ptr() { return g_in_cols.data(); }
P2M_EXPORT int p2m_get_in_cols_cnt() { return static_cast<int>(g_in_cols.size()); }
P2M_EXPORT const float* p2m_get_verts_ptr() { return g_verts.data(); }
P2M_EXPORT int p2m_get_verts_cnt() { return static_cast<int>(g_verts.size()); }
P2M_EXPORT const float* p2m_get_vcols_ptr() { return g_vcols.data(); }
P2M_EXPORT int p2m_get_vcols_cnt() { return static_cast<int>(g_vcols.size()); }
P2M_EXPORT const uint32_t* p2m_get_tris_ptr() { return g_tris.data(); }
P2M_EXPORT int p2m_get_tris_cnt() { return static_cast<int>(g_tris.size()); }
P2M_EXPORT const float* p2m_get_creases_ptr() { return g_creases.data(); }
P2M_EXPORT int p2m_get_creases_cnt() { return static_cast<int>(g_creases.size()); }
P2M_EXPORT const char* p2m_get_obj_ptr() { return g_obj_text.data(); }
P2M_EXPORT int p2m_get_obj_len() { return static_cast<int>(g_obj_text.size()); }
P2M_EXPORT const uint8_t* p2m_get_ply_ptr() { return g_ply_bytes.data(); }
P2M_EXPORT int p2m_get_ply_len() { return static_cast<int>(g_ply_bytes.size()); }
P2M_EXPORT const char* p2m_get_recipe_ptr() { return g_recipe_json.data(); }
P2M_EXPORT int p2m_get_recipe_len() { return static_cast<int>(g_recipe_json.size()); }

// ---- Phase 37: Interactive Viscous Envelope & Paste-Sculpting WASM API ----

P2M_EXPORT int p2m_viscous_init(int res, double viscosity, int blank_canvas,
                                int open_sheet, int fmt_code, double noise_pct) {
    g_json.clear();
    g_in_pts.clear();
    g_in_cols.clear();
    g_verts.clear();
    g_vcols.clear();
    g_tris.clear();
    g_creases.clear();
    g_obj_text.clear();
    g_ply_bytes.clear();
    g_recipe_json.clear();

    res = std::clamp(res, 20, 72);
    std::string in_path = "/in.ply";
    if (fmt_code == 1) in_path = "/in.las";
    else if (fmt_code == 2) in_path = "/in.xyz";
    else if (fmt_code == 3) in_path = "/in.bin";
    else if (fmt_code == 4) {
        if (!load_obj_points_to_xyz("/in.obj", "/in_obj.xyz")) {
            g_json = "{\"ok\":false,\"error\":\"Failed to extract vertices from OBJ file\"}";
            return 0;
        }
        in_path = "/in_obj.xyz";
    }

    g_visc_cloud = p2m::PointCloudData{};
    if (!p2m::load_point_cloud_auto(in_path, g_visc_cloud) || g_visc_cloud.pts.size() < 16) {
        g_json = "{\"ok\":false,\"error\":\"Failed to load point cloud (>= 16 points)\"}";
        return 0;
    }
    if (noise_pct > 0.0 && !g_visc_cloud.is_lidar_scan) {
        add_noise_to_cloud(g_visc_cloud, noise_pct);
    }

    g_in_pts.resize(g_visc_cloud.pts.size() * 3);
    for (size_t i = 0; i < g_visc_cloud.pts.size(); ++i) {
        g_in_pts[i * 3 + 0] = static_cast<float>(g_visc_cloud.pts[i].x);
        g_in_pts[i * 3 + 1] = static_cast<float>(g_visc_cloud.pts[i].y);
        g_in_pts[i * 3 + 2] = static_cast<float>(g_visc_cloud.pts[i].z);
    }
    g_visc_has_rgb = (g_visc_cloud.colors.size() == g_visc_cloud.pts.size() && !g_visc_cloud.colors.empty());
    if (g_visc_has_rgb) {
        g_in_cols.resize(g_visc_cloud.colors.size() * 3);
        for (size_t i = 0; i < g_visc_cloud.colors.size(); ++i) {
            g_in_cols[i * 3 + 0] = g_visc_cloud.colors[i][0] / 255.0f;
            g_in_cols[i * 3 + 1] = g_visc_cloud.colors[i][1] / 255.0f;
            g_in_cols[i * 3 + 2] = g_visc_cloud.colors[i][2] / 255.0f;
        }
    }

    p2m::ViscousEnvelopeOptions vopt{};
    vopt.grid_res = res;
    vopt.viscosity = std::clamp(viscosity, 0.0, 1.0);
    vopt.blank_canvas = (blank_canvas != 0);
    vopt.force_open_sheet = (open_sheet != 0);

    if (!g_visc_sess.initialize(g_visc_cloud.pts, vopt)) {
        g_json = "{\"ok\":false,\"error\":\"ViscousEnvelopeSession initialization failed\"}";
        return 0;
    }
    g_visc_stroke_count = 0;
    finalize_viscous_frame(0.0, g_visc_sess.init_stats.total_ms, true, true);
    return 1;
}

P2M_EXPORT int p2m_viscous_raycast(double ox, double oy, double oz,
                                   double dx, double dy, double dz, int prefer_env) {
    if (!g_visc_sess.initialized) {
        g_json = "{\"hit\":false}";
        return 0;
    }
    p2m::Vec3d on = g_visc_sess.tf.to_norm({ox, oy, oz});
    p2m::Vec3d dn = p2m::normalize({dx, dy, dz});
    auto hit = g_visc_sess.raycast(on, dn, prefer_env != 0);
    if (!hit.hit) {
        g_json = "{\"hit\":false}";
        return 0;
    }
    p2m::Vec3d pw = g_visc_sess.tf.to_world(hit.pos);
    std::ostringstream os;
    os << std::fixed << std::setprecision(6)
       << "{\"hit\":true,\"paste\":" << (hit.hit_paste ? "true" : "false")
       << ",\"x\":" << pw.x << ",\"y\":" << pw.y << ",\"z\":" << pw.z
       << ",\"nx\":" << hit.normal.x << ",\"ny\":" << hit.normal.y << ",\"nz\":" << hit.normal.z << "}";
    g_json = os.str();
    return 1;
}

P2M_EXPORT int p2m_viscous_stroke(int op_code, double wx, double wy, double wz,
                                  double norm_radius, double strength, double viscosity, int run_audit) {
    if (!g_visc_sess.initialized) {
        g_json = "{\"ok\":false,\"error\":\"Viscous session not initialized\"}";
        return 0;
    }
    p2m::PasteStroke s{};
    s.op = static_cast<p2m::PasteBrushOp>(std::clamp(op_code, 0, 4));
    s.center = g_visc_sess.tf.to_norm({wx, wy, wz});
    s.radius = norm_radius;
    s.strength = strength;
    s.viscosity = viscosity;

    auto st = g_visc_sess.apply_stroke(s, true);
    ++g_visc_stroke_count;
    finalize_viscous_frame(st.edit_ms, 0.0, run_audit != 0, run_audit != 0);
    return 1;
}

P2M_EXPORT int p2m_viscous_reset(double viscosity, int blank_canvas) {
    if (!g_visc_sess.initialized) {
        g_json = "{\"ok\":false,\"error\":\"Viscous session not initialized\"}";
        return 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    g_visc_sess.opts.blank_canvas = (blank_canvas != 0);
    if (blank_canvas != 0) {
        if (std::abs(viscosity - g_visc_sess.opts.viscosity) > 1e-4) {
            g_visc_sess.rebuild_envelope_field(viscosity);
        }
        g_visc_sess.reset_blank_canvas();
    } else {
        g_visc_sess.reset_auto_coat(viscosity);
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    finalize_viscous_frame(ms, 0.0, true, true);
    return 1;
}

P2M_EXPORT int p2m_viscous_undo() {
    if (!g_visc_sess.initialized || !g_visc_sess.undo()) {
        g_json = "{\"ok\":false,\"error\":\"Nothing to undo\"}";
        return 0;
    }
    finalize_viscous_frame(0.1, 0.0, true, true);
    return 1;
}

P2M_EXPORT int p2m_viscous_redo() {
    if (!g_visc_sess.initialized || !g_visc_sess.redo()) {
        g_json = "{\"ok\":false,\"error\":\"Nothing to redo\"}";
        return 0;
    }
    finalize_viscous_frame(0.1, 0.0, true, true);
    return 1;
}

P2M_EXPORT int p2m_viscous_audit_export() {
    if (!g_visc_sess.initialized) {
        g_json = "{\"ok\":false,\"error\":\"Viscous session not initialized\"}";
        return 0;
    }
    finalize_viscous_frame(0.0, 0.0, true, true);
    return 1;
}

// Phase 38: Autonomous Viscous Painter WASM API
P2M_EXPORT int p2m_viscous_auto_plan(int from_blank) {
    if (!g_visc_sess.initialized) {
        g_json = "{\"ok\":false,\"error\":\"Viscous session not initialized\"}";
        return 0;
    }
    g_visc_sess.opts.blank_canvas = (from_blank != 0);
    if (from_blank != 0) {
        if (std::abs(g_visc_sess.opts.viscosity - 0.55) > 0.05) {
            g_visc_sess.rebuild_envelope_field(0.55);
        }
        g_visc_sess.reset_blank_canvas();
    } else {
        g_visc_sess.reset_auto_coat(0.55);
    }
    auto plan = g_visc_sess.plan_auto_paint(from_blank != 0);
    g_json = g_visc_sess.serialize_auto_plan_json(plan);
    return 1;
}

P2M_EXPORT int p2m_viscous_auto_run(int from_blank) {
    if (!g_visc_sess.initialized) {
        g_json = "{\"ok\":false,\"error\":\"Viscous session not initialized\"}";
        return 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    g_visc_sess.opts.blank_canvas = (from_blank != 0);
    auto plan = g_visc_sess.run_auto_paint(from_blank != 0);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    (void)plan;
    finalize_viscous_frame(ms, 0.0, true, true);
    return 1;
}

}  // extern "C"
