// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// WebAssembly (Emscripten) bridge exposing the exact C++20 PointToMesh-study
// reconstruction engine and FixedInt orient3d_exact topology auditor to browsers.

#define main p2m_sota_runner_main
#include "../src/p2m_sota_runner.cpp"
#undef main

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
std::vector<float> g_verts;
std::vector<uint32_t> g_tris;
std::vector<float> g_creases;
std::string g_obj_text;

bool load_obj_file(const std::string& path, p2m::TriMesh& mesh, std::string& raw_out) {
    mesh.clear();
    raw_out.clear();
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    std::ostringstream raw_ss;
    raw_ss << is.rdbuf();
    raw_out = raw_ss.str();

    std::istringstream lines(raw_out);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.size() < 3) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            std::istringstream ss(line.substr(2));
            double x, y, z;
            if (ss >> x >> y >> z) mesh.verts.push_back({x, y, z});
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
    return true;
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

}  // namespace

extern "C" {

P2M_EXPORT int p2m_wasm_reconstruct(int res, int open_mode, double open_mult, int smooth_only) {
    g_json.clear();
    g_verts.clear();
    g_tris.clear();
    g_creases.clear();
    g_obj_text.clear();

    if (res < 16) res = 16;
    if (res > 96) res = 96;

    std::vector<std::string> args = {
        "p2m_sota_runner",
        "--ply", "/in.ply",
        "--res", std::to_string(res),
        "--out", "/out.obj",
        "--skip-audit"
    };
    if (open_mode) {
        args.push_back("--open");
        std::ostringstream ms;
        ms << std::fixed << std::setprecision(2) << open_mult;
        args.push_back("--open-mult");
        args.push_back(ms.str());
    }
    if (smooth_only) {
        args.push_back("--no-analytic-csg");
        args.push_back("--no-cad-lock");
        args.push_back("--no-hybrid-crease");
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

    // Extract JSON line emitted by p2m_sota_runner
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
    if (!load_obj_file("/out.obj", mesh, g_obj_text)) {
        g_json = "{\"ok\":false,\"error\":\"Failed to read reconstructed OBJ\"}";
        return 0;
    }

    auto ta0 = std::chrono::steady_clock::now();
    p2m::TopologyAuditResult aud = p2m::audit_mesh_exact(mesh);
    double audit_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - ta0).count();

    build_render_buffers(mesh);

    std::ostringstream out;
    out << "{\"ok\":true,\"wall_ms\":" << std::fixed << std::setprecision(1) << wall_ms
        << ",\"audit_ms\":" << audit_ms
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

P2M_EXPORT const char* p2m_get_json_ptr() { return g_json.c_str(); }
P2M_EXPORT const float* p2m_get_verts_ptr() { return g_verts.data(); }
P2M_EXPORT int p2m_get_verts_cnt() { return static_cast<int>(g_verts.size()); }
P2M_EXPORT const uint32_t* p2m_get_tris_ptr() { return g_tris.data(); }
P2M_EXPORT int p2m_get_tris_cnt() { return static_cast<int>(g_tris.size()); }
P2M_EXPORT const float* p2m_get_creases_ptr() { return g_creases.data(); }
P2M_EXPORT int p2m_get_creases_cnt() { return static_cast<int>(g_creases.size()); }
P2M_EXPORT const char* p2m_get_obj_ptr() { return g_obj_text.data(); }
P2M_EXPORT int p2m_get_obj_len() { return static_cast<int>(g_obj_text.size()); }

}  // extern "C"
