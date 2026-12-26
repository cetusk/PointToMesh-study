// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0

#include "p2m/dc_baseline.hpp"
#include "p2m/field.hpp"
#include "p2m/mc_baseline.hpp"
#include "p2m/octbsp_contouring.hpp"
#include "p2m/topology_audit.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void write_gt_csv(const std::string& surf_path, const std::string& edge_path,
                         const std::vector<p2m::HermiteSample>& surf,
                         const std::vector<p2m::Vec3d>& edges) {
    {
        std::ofstream os(surf_path);
        os << std::setprecision(10);
        for (const auto& s : surf) {
            os << s.pos.x << "," << s.pos.y << "," << s.pos.z << ","
               << s.normal.x << "," << s.normal.y << "," << s.normal.z << "\n";
        }
    }
    {
        std::ofstream os(edge_path);
        os << std::setprecision(10);
        for (const auto& e : edges) {
            os << e.x << "," << e.y << "," << e.z << "\n";
        }
    }
}

int main(int argc, char** argv) {
    std::string out_dir = "bench_out";
    std::vector<int> resolutions = {16, 32};
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--res" && i + 1 < argc) {
            resolutions.clear();
            std::string s = argv[++i];
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                resolutions.push_back(std::stoi(tok));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
    }

    fs::create_directories(out_dir);
    auto suite = p2m::make_phase1_benchmark_suite();

    std::ofstream json_os(out_dir + "/audit_results.json");
    json_os << "[\n";
    bool first_json = true;

    std::cout << std::left << std::setw(20) << "Shape"
              << std::setw(5) << "N"
              << std::setw(14) << "Method"
              << std::right << std::setw(8) << "Tris"
              << std::setw(8) << "TimeMs"
              << std::setw(6) << "SI"
              << std::setw(6) << "BndE"
              << std::setw(6) << "NME"
              << std::setw(6) << "NMV"
              << std::setw(6) << "Deg"
              << std::setw(6) << "Chi"
              << std::setw(10) << "VolErr%"
              << "\n";
    std::cout << std::string(101, '-') << "\n";

    for (const auto& field : suite) {
        // Export ground-truth surface & sharp-edge samples once per shape
        std::vector<p2m::HermiteSample> gt_surf;
        std::vector<p2m::Vec3d> gt_edges;
        field->sample_ground_truth(gt_surf, gt_edges);
        write_gt_csv(out_dir + "/" + field->name() + "_gt_surf.csv",
                     out_dir + "/" + field->name() + "_gt_edges.csv",
                     gt_surf, gt_edges);

        const double gt_vol = field->exact_volume();

        for (int N : resolutions) {
            struct MethodSpec {
                std::string name;
                std::function<p2m::TriMesh(p2m::OctBSPStats*)> fn;
            };
            std::vector<MethodSpec> methods = {
                {"MT", [&](p2m::OctBSPStats*) {
                    return p2m::extract_marching_tetrahedra(*field, N);
                }},
                {"DC_clamp", [&](p2m::OctBSPStats*) {
                    return p2m::extract_dual_contouring(*field, N, /*clamp=*/true);
                }},
                {"DC_unclamp", [&](p2m::OctBSPStats*) {
                    return p2m::extract_dual_contouring(*field, N, /*clamp=*/false);
                }},
                {"OctBSP", [&](p2m::OctBSPStats* st) {
                    p2m::OctBSPOptions opt;
                    opt.grid_res = N;
                    return p2m::extract_octbsp_contouring(*field, opt, st);
                }}
            };

            for (const auto& m : methods) {
                p2m::OctBSPStats bsp_stats{};
                auto t0 = std::chrono::steady_clock::now();
                p2m::TriMesh mesh = m.fn(&bsp_stats);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                auto audit = p2m::audit_mesh_exact(mesh);
                double vol_err_pct = 100.0 * std::abs(audit.signed_volume - gt_vol) / std::max(gt_vol, 1e-12);

                std::string obj_name = field->name() + "_N" + std::to_string(N) + "_" + m.name + ".obj";
                mesh.write_obj(out_dir + "/" + obj_name);

                std::cout << std::left << std::setw(20) << field->name()
                          << std::setw(5) << N
                          << std::setw(14) << m.name
                          << std::right << std::setw(8) << audit.num_tris
                          << std::setw(8) << std::fixed << std::setprecision(1) << ms
                          << std::setw(6) << audit.self_intersections
                          << std::setw(6) << audit.boundary_edges
                          << std::setw(6) << audit.non_manifold_edges
                          << std::setw(6) << audit.non_manifold_verts
                          << std::setw(6) << audit.degenerate_tris
                          << std::setw(6) << audit.euler_chi
                          << std::setw(10) << std::setprecision(3) << vol_err_pct
                          << "\n";

                if (!first_json) json_os << ",\n";
                first_json = false;
                json_os << "  {"
                        << "\"shape\": \"" << field->name() << "\", "
                        << "\"N\": " << N << ", "
                        << "\"method\": \"" << m.name << "\", "
                        << "\"obj\": \"" << obj_name << "\", "
                        << "\"has_sharp\": " << (field->has_sharp_features() ? "true" : "false") << ", "
                        << "\"expected_chi\": " << field->expected_euler_chi() << ", "
                        << "\"gt_volume\": " << std::setprecision(10) << gt_vol << ", "
                        << "\"num_verts\": " << audit.num_verts << ", "
                        << "\"num_tris\": " << audit.num_tris << ", "
                        << "\"time_ms\": " << std::setprecision(3) << ms << ", "
                        << "\"si\": " << audit.self_intersections << ", "
                        << "\"boundary_edges\": " << audit.boundary_edges << ", "
                        << "\"non_manifold_edges\": " << audit.non_manifold_edges << ", "
                        << "\"non_manifold_verts\": " << audit.non_manifold_verts << ", "
                        << "\"degenerate_tris\": " << audit.degenerate_tris << ", "
                        << "\"euler_chi\": " << audit.euler_chi << ", "
                        << "\"components\": " << audit.connected_components << ", "
                        << "\"signed_volume\": " << std::setprecision(10) << audit.signed_volume << ", "
                        << "\"vol_err_pct\": " << std::setprecision(5) << vol_err_pct << ", "
                        << "\"watertight\": " << (audit.watertight ? "true" : "false") << ", "
                        << "\"manifold_2\": " << (audit.manifold_2 ? "true" : "false") << ", "
                        << "\"smooth_cells\": " << bsp_stats.smooth_cells << ", "
                        << "\"flat_cells\": " << bsp_stats.flat_cells << ", "
                        << "\"sharp_cells\": " << bsp_stats.sharp_cells << ", "
                        << "\"global_planes\": " << bsp_stats.global_planes << ", "
                        << "\"seam_2d_resolves\": " << bsp_stats.seam_2d_resolves << ", "
                        << "\"seam_polys\": " << bsp_stats.seam_polys_emitted << ", "
                        << "\"tjunc_splits\": " << bsp_stats.tjunc_splits << ", "
                        << "\"hash\": \"" << std::hex << mesh.hash_fnv1a() << std::dec << "\""
                        << "}";
            }
        }
    }
    json_os << "\n]\n";
    return 0;
}
