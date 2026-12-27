// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Phase 2 End-to-End Benchmark:
//   Exp 1: Unoriented Point Cloud Normal Orientation Ablation (DWG-Flat vs DWG-RG vs Harmonic-DWG)
//   Exp 2: End-to-End Raw Unoriented Point Cloud -> MT vs DC vs OctBSP-Contouring (clean + noisy)
//   Exp 3: Tesla T4 CUDA GPU Parity & Scalability (10K -> 200K points)

#include "p2m/dc_baseline.hpp"
#include "p2m/field.hpp"
#include "p2m/harmonic_dwg.hpp"
#include "p2m/mc_baseline.hpp"
#include "p2m/octbsp_contouring.hpp"
#include "p2m/topology_audit.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct NormalEval {
    double mean_ang_deg = 0.0;
    double pct_lt_10deg = 0.0;
    double pct_flipped = 0.0;  // angle > 90 deg
};

static NormalEval eval_normals_vs_gt(const p2m::MortonTreecode& tree,
                                     const std::vector<p2m::Vec3d>& est_n,
                                     const std::vector<p2m::Vec3d>& gt_n_orig) {
    constexpr double R2D = 180.0 / 3.14159265358979323846;
    const size_t N = tree.points.size();
    double sum_ang = 0.0;
    size_t lt10 = 0, flipped = 0;
    for (size_t i = 0; i < N; ++i) {
        const p2m::Vec3d& gt = gt_n_orig[tree.orig_indices[i]];
        double d = std::clamp(p2m::dot(est_n[i], gt), -1.0, 1.0);
        double ang = std::acos(d) * R2D;
        sum_ang += ang;
        if (ang < 10.0) ++lt10;
        if (ang > 90.0) ++flipped;
    }
    return {
        sum_ang / static_cast<double>(N),
        100.0 * static_cast<double>(lt10) / static_cast<double>(N),
        100.0 * static_cast<double>(flipped) / static_cast<double>(N)
    };
}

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
    std::string out_dir = "bench_phase2";
    int grid_N = 24;
    bool run_gpu_scale = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--res" && i + 1 < argc) grid_N = std::stoi(argv[++i]);
        else if (a == "--no-gpu-scale") run_gpu_scale = false;
    }
    fs::create_directories(out_dir);

    // Select 7 distinct clean shapes (+ noisy version of rotated_cube)
    std::vector<std::unique_ptr<p2m::AnalyticField>> shapes;
    shapes.push_back(std::make_unique<p2m::RotatedCubeField>());
    shapes.push_back(std::make_unique<p2m::AcuteWedgeField>());
    shapes.push_back(std::make_unique<p2m::ThinPlateField>());
    shapes.push_back(std::make_unique<p2m::LBracketField>());
    shapes.push_back(std::make_unique<p2m::CylinderSharpField>());
    shapes.push_back(std::make_unique<p2m::NarrowSlitBoxField>());
    shapes.push_back(std::make_unique<p2m::TorusOrganicField>());

    std::cout << "=====================================================================================\n";
    std::cout << "EXP 1: Unoriented Point Cloud Orientation Ablation (DWG-Flat vs DWG-RG vs Harmonic-DWG)\n";
    std::cout << "=====================================================================================\n";
    std::cout << std::left << std::setw(18) << "Shape"
              << std::setw(6) << "Pts"
              << std::setw(15) << "Mode"
              << std::right << std::setw(7) << "DiffMs"
              << std::setw(9) << "RawAng"
              << std::setw(8) << "Flip%"
              << std::setw(9) << "FiltAng"
              << std::setw(9) << "<10deg%"
              << std::setw(8) << "w_iso"
              << "\n";
    std::cout << std::string(89, '-') << "\n";

    std::ofstream json_os(out_dir + "/audit_results.json");
    json_os << "[\n";
    bool first_json = true;

    for (size_t si = 0; si < shapes.size(); ++si) {
        const auto& field = shapes[si];
        std::vector<p2m::HermiteSample> gt_surf;
        std::vector<p2m::Vec3d> gt_edges;
        field->sample_ground_truth(gt_surf, gt_edges);

        // Build clean raw unoriented point cloud (strip all normals! keep GT normals only for evaluation!)
        std::vector<p2m::Vec3d> raw_pts;
        std::vector<p2m::Vec3d> gt_nrms;
        raw_pts.reserve(gt_surf.size());
        gt_nrms.reserve(gt_surf.size());
        for (const auto& s : gt_surf) {
            raw_pts.push_back(s.pos);
            gt_nrms.push_back(s.normal);
        }

        // Test 3 orientation modes
        struct ModeCase { std::string label; p2m::DwgMode mode; int fine_iters; };
        std::vector<ModeCase> cases = {
            {"DWG-Flat(20)",    p2m::DwgMode::DwgFlat,     20},
            {"DWG-RG(10)",      p2m::DwgMode::DwgRG,       10},
            {"Harmonic-DWG",    p2m::DwgMode::HarmonicDwg, 10}
        };

        p2m::MortonTreecode best_tree;
        p2m::HarmonicDwgResult best_res;

        for (const auto& mc : cases) {
            p2m::MortonTreecode tree;
            p2m::HarmonicDwgOptions opt;
            opt.mode = mc.mode;
            opt.fine_iters = mc.fine_iters;
            opt.coarse_iters = 20;
            opt.bilateral_passes = 3;
            auto res = p2m::solve_harmonic_dwg_cpu(tree, raw_pts, opt);

            auto raw_ev = eval_normals_vs_gt(tree, res.raw_normals, gt_nrms);
            auto flt_ev = eval_normals_vs_gt(tree, res.normals, gt_nrms);

            std::cout << std::left << std::setw(18) << field->name()
                      << std::setw(6) << raw_pts.size()
                      << std::setw(15) << mc.label
                      << std::right << std::setw(7) << std::fixed << std::setprecision(0) << res.diffuse_ms
                      << std::setw(9) << std::setprecision(2) << raw_ev.mean_ang_deg
                      << std::setw(8) << std::setprecision(2) << raw_ev.pct_flipped
                      << std::setw(9) << std::setprecision(2) << flt_ev.mean_ang_deg
                      << std::setw(9) << std::setprecision(2) << flt_ev.pct_lt_10deg
                      << std::setw(8) << std::setprecision(3) << res.w_iso
                      << "\n";

            if (mc.mode == p2m::DwgMode::DwgRG) {
                best_tree = std::move(tree);
                best_res = std::move(res);
            }
        }

        // Write GT CSV for Python evaluation
        write_gt_csv(out_dir + "/" + field->name() + "_gt_surf.csv",
                     out_dir + "/" + field->name() + "_gt_edges.csv",
                     gt_surf, gt_edges);

        // EXP 2: End-to-End Unoriented Point Cloud -> MT vs DC vs OctBSP-Contouring!
        p2m::PointCloudGwnField gwn_field;
        gwn_field.field_name = field->name();
        gwn_field.tree = &best_tree;
        gwn_field.normals = &best_res.normals;
        gwn_field.w_iso = best_res.w_iso;
        gwn_field.theta = 0.5;
        gwn_field.gt_vol = field->exact_volume();
        gwn_field.exp_chi = field->expected_euler_chi();
        gwn_field.sharp_flag = field->has_sharp_features();

        // Pre-detect dominant CAD planes from the oriented point cloud (returns 0 on organic torus!)
        const double cell_h = 2.0 / static_cast<double>(grid_N);
        auto dom_planes = p2m::detect_dominant_planes_from_cloud(best_tree, best_res.normals, cell_h);

        struct ExtSpec {
            std::string name;
            std::function<p2m::TriMesh(p2m::OctBSPStats*)> fn;
        };
        std::vector<ExtSpec> exts = {
            {"DWG+MT", [&](p2m::OctBSPStats*) {
                return p2m::extract_marching_tetrahedra(gwn_field, grid_N);
            }},
            {"DWG+DC", [&](p2m::OctBSPStats*) {
                return p2m::extract_dual_contouring(gwn_field, grid_N, /*clamp=*/true);
            }},
            {"DWG+OctBSP", [&](p2m::OctBSPStats* st) {
                p2m::OctBSPOptions opt;
                opt.grid_res = grid_N;
                opt.preseeded_planes = dom_planes;
                // Snap cell planes cleanly onto pre-seeded exact least-squares CAD planes!
                opt.flat_cos_thresh = 0.985;   // ~10 deg within cell -> flat planar cell
                opt.flat_err_frac = 0.06;
                opt.pool_cos_thresh = 0.965;   // ~15 deg -> snap crease/edge cells to exact PCA face plane!
                opt.pool_dist_frac = 0.20;
                return p2m::extract_octbsp_contouring(gwn_field, opt, st);
            }}
        };

        for (const auto& ex : exts) {
            p2m::OctBSPStats bsp_st{};
            auto t0 = std::chrono::steady_clock::now();
            p2m::TriMesh mesh = ex.fn(&bsp_st);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            auto audit = p2m::audit_mesh_exact(mesh);
            double vol_err = 100.0 * std::abs(audit.signed_volume - gwn_field.gt_vol) / std::max(gwn_field.gt_vol, 1e-12);
            std::string obj_name = field->name() + "_N" + std::to_string(grid_N) + "_" + ex.name + ".obj";
            mesh.write_obj(out_dir + "/" + obj_name);

            if (!first_json) json_os << ",\n";
            first_json = false;
            json_os << "  {"
                    << "\"shape\": \"" << field->name() << "\", "
                    << "\"N\": " << grid_N << ", "
                    << "\"method\": \"" << ex.name << "\", "
                    << "\"obj\": \"" << obj_name << "\", "
                    << "\"has_sharp\": " << (field->has_sharp_features() ? "true" : "false") << ", "
                    << "\"expected_chi\": " << field->expected_euler_chi() << ", "
                    << "\"gt_volume\": " << std::setprecision(10) << gwn_field.gt_vol << ", "
                    << "\"num_verts\": " << audit.num_verts << ", "
                    << "\"num_tris\": " << audit.num_tris << ", "
                    << "\"time_ms\": " << std::setprecision(2) << ms << ", "
                    << "\"si\": " << audit.self_intersections << ", "
                    << "\"boundary_edges\": " << audit.boundary_edges << ", "
                    << "\"non_manifold_edges\": " << audit.non_manifold_edges << ", "
                    << "\"non_manifold_verts\": " << audit.non_manifold_verts << ", "
                    << "\"degenerate_tris\": " << audit.degenerate_tris << ", "
                    << "\"euler_chi\": " << audit.euler_chi << ", "
                    << "\"signed_volume\": " << std::setprecision(10) << audit.signed_volume << ", "
                    << "\"vol_err_pct\": " << std::setprecision(4) << vol_err << ", "
                    << "\"gplanes\": " << bsp_st.global_planes
                    << "}";
        }
    }

    // Also test NOISY unoriented point cloud: rotated_cube + 0.25% Gaussian position noise!
    {
        p2m::RotatedCubeField cube;
        std::vector<p2m::HermiteSample> gt_surf;
        std::vector<p2m::Vec3d> gt_edges;
        cube.sample_ground_truth(gt_surf, gt_edges);
        write_gt_csv(out_dir + "/noisy_cube_025_gt_surf.csv",
                     out_dir + "/noisy_cube_025_gt_edges.csv",
                     gt_surf, gt_edges);

        std::mt19937_64 rng(2026);
        std::normal_distribution<double> nd(0.0, 0.0025 * 1.8);  // 0.25% of bbox diag
        std::vector<p2m::Vec3d> noisy_pts, gt_nrms;
        for (const auto& s : gt_surf) {
            noisy_pts.push_back({s.pos.x + nd(rng), s.pos.y + nd(rng), s.pos.z + nd(rng)});
            gt_nrms.push_back(s.normal);
        }
        p2m::MortonTreecode ntree;
        p2m::HarmonicDwgOptions opt;
        opt.mode = p2m::DwgMode::DwgRG;
        opt.fine_iters = 12;
        opt.bilateral_passes = 4;
        auto nres = p2m::solve_harmonic_dwg_cpu(ntree, noisy_pts, opt);
        auto raw_ev = eval_normals_vs_gt(ntree, nres.raw_normals, gt_nrms);
        auto flt_ev = eval_normals_vs_gt(ntree, nres.normals, gt_nrms);
        std::cout << std::left << std::setw(18) << "noisy_cube_025"
                  << std::setw(6) << noisy_pts.size()
                  << std::setw(15) << "DWG-RG(12)"
                  << std::right << std::setw(7) << std::fixed << std::setprecision(0) << nres.diffuse_ms
                  << std::setw(9) << std::setprecision(2) << raw_ev.mean_ang_deg
                  << std::setw(8) << std::setprecision(2) << raw_ev.pct_flipped
                  << std::setw(9) << std::setprecision(2) << flt_ev.mean_ang_deg
                  << std::setw(9) << std::setprecision(2) << flt_ev.pct_lt_10deg
                  << std::setw(8) << std::setprecision(3) << nres.w_iso
                  << "\n";

        p2m::PointCloudGwnField gwn_field;
        gwn_field.field_name = "noisy_cube_025";
        gwn_field.tree = &ntree;
        gwn_field.normals = &nres.normals;
        gwn_field.w_iso = nres.w_iso;
        gwn_field.gt_vol = cube.exact_volume();
        gwn_field.exp_chi = 2;
        gwn_field.sharp_flag = true;

        auto noisy_dom_planes = p2m::detect_dominant_planes_from_cloud(ntree, nres.normals, 2.0 / grid_N);
        for (const char* mname_c : {"DWG+MT", "DWG+DC", "DWG+OctBSP"}) {
            std::string mname(mname_c);
            p2m::OctBSPStats bsp_st{};
            auto t0 = std::chrono::steady_clock::now();
            p2m::TriMesh mesh;
            if (mname == "DWG+MT") mesh = p2m::extract_marching_tetrahedra(gwn_field, grid_N);
            else if (mname == "DWG+DC") mesh = p2m::extract_dual_contouring(gwn_field, grid_N, true);
            else {
                p2m::OctBSPOptions bo;
                bo.grid_res = grid_N;
                bo.preseeded_planes = noisy_dom_planes;
                bo.flat_cos_thresh = 0.980;
                bo.flat_err_frac = 0.08;
                bo.pool_cos_thresh = 0.955;
                bo.pool_dist_frac = 0.25;
                mesh = p2m::extract_octbsp_contouring(gwn_field, bo, &bsp_st);
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            auto audit = p2m::audit_mesh_exact(mesh);
            double vol_err = 100.0 * std::abs(audit.signed_volume - gwn_field.gt_vol) / gwn_field.gt_vol;
            std::string obj_name = "noisy_cube_025_N" + std::to_string(grid_N) + "_" + mname + ".obj";
            mesh.write_obj(out_dir + "/" + obj_name);
            json_os << ",\n  {"
                    << "\"shape\": \"noisy_cube_025\", "
                    << "\"N\": " << grid_N << ", "
                    << "\"method\": \"" << mname << "\", "
                    << "\"obj\": \"" << obj_name << "\", "
                    << "\"has_sharp\": true, \"expected_chi\": 2, "
                    << "\"gt_volume\": " << std::setprecision(10) << gwn_field.gt_vol << ", "
                    << "\"num_verts\": " << audit.num_verts << ", "
                    << "\"num_tris\": " << audit.num_tris << ", "
                    << "\"time_ms\": " << std::setprecision(2) << ms << ", "
                    << "\"si\": " << audit.self_intersections << ", "
                    << "\"boundary_edges\": " << audit.boundary_edges << ", "
                    << "\"non_manifold_edges\": " << audit.non_manifold_edges << ", "
                    << "\"non_manifold_verts\": " << audit.non_manifold_verts << ", "
                    << "\"degenerate_tris\": " << audit.degenerate_tris << ", "
                    << "\"euler_chi\": " << audit.euler_chi << ", "
                    << "\"signed_volume\": " << std::setprecision(10) << audit.signed_volume << ", "
                    << "\"vol_err_pct\": " << std::setprecision(4) << vol_err << ", "
                    << "\"gplanes\": " << bsp_st.global_planes
                    << "}";
        }
    }
    json_os << "\n]\n";

#ifdef P2M_HAS_CUDA
    if (run_gpu_scale) {
        std::cout << "\n=====================================================================================\n";
        std::cout << "EXP 3: CUDA Tesla T4 Parity & Scalability Benchmark (12K -> 200K Unoriented Points)\n";
        std::cout << "=====================================================================================\n";

        // 3a. CPU vs CUDA parity on rotated_cube (~12,150 points, 10 Jacobi iterations from identical init!)
        {
            p2m::RotatedCubeField cube;
            std::vector<p2m::HermiteSample> gt_surf;
            std::vector<p2m::Vec3d> gt_edges;
            cube.sample_ground_truth(gt_surf, gt_edges);
            std::vector<p2m::Vec3d> pts;
            for (const auto& s : gt_surf) pts.push_back(s.pos);

            p2m::MortonTreecode t_cpu, t_gpu;
            t_cpu.build(pts); t_cpu.estimate_areas_and_eps();
            t_gpu.build(pts); t_gpu.estimate_areas_and_eps();
            auto n_cpu = p2m::init_random_normals(pts.size(), 123);
            auto n_gpu = n_cpu;

            auto c0 = std::chrono::steady_clock::now();
            p2m::run_dwg_jacobi_cpu(t_cpu, n_cpu, 15, 0.5, 0.25, false, 0.0);
            auto c1 = std::chrono::steady_clock::now();
            double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

            p2m::CudaDwgTiming gt{};
            auto g0 = std::chrono::steady_clock::now();
            p2m::run_dwg_jacobi_cuda(t_gpu, n_gpu, 15, 0.5, 0.25, false, 0.0, &gt);
            auto g1 = std::chrono::steady_clock::now();
            double gpu_e2e_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();

            double min_cos = 1.0, mean_cos = 0.0;
            for (size_t i = 0; i < pts.size(); ++i) {
                double c = p2m::dot(n_cpu[i], n_gpu[i]);
                min_cos = std::min(min_cos, c);
                mean_cos += c;
            }
            mean_cos /= static_cast<double>(pts.size());
            std::cout << "CPU vs CUDA Parity (N=" << pts.size() << ", 15 iters): "
                      << "mean_cos=" << std::fixed << std::setprecision(9) << mean_cos
                      << " min_cos=" << min_cos
                      << " | CPU=" << std::setprecision(1) << cpu_ms << "ms"
                      << " | GPU_kernel=" << gt.diffuse_kernel_ms << "ms"
                      << " (Speedup=" << std::setprecision(1) << (cpu_ms / gt.diffuse_kernel_ms) << "x kernel, "
                      << (cpu_ms / gpu_e2e_ms) << "x E2E)\n";
        }

        // 3b. Scalability on synthetic rotated_cube point clouds (20K -> 500K points) + 64^3 GWN grid eval (FP32 T4!)
        std::cout << std::left << std::setw(10) << "NumPts"
                  << std::right << std::setw(10) << "BuildMs"
                  << std::setw(12) << "GPU10itMs"
                  << std::setw(12) << "Grid64Ms"
                  << std::setw(12) << "Mpts/s(it)"
                  << std::setw(10) << "MeanAng"
                  << std::setw(8) << "Flip%"
                  << "\n";
        std::cout << std::string(74, '-') << "\n";
        p2m::RotatedCubeField cube;
        for (int n_side : {58, 92, 130, 183, 289}) {  // ~20K, ~50K, ~101K, ~201K, ~501K points
            std::vector<p2m::HermiteSample> s;
            std::vector<p2m::Vec3d> e;
            p2m::sample_rotated_box(cube.R, {0,0,0}, cube.h, n_side, 10, s, e);
            std::vector<p2m::Vec3d> pts, gtn;
            pts.reserve(s.size()); gtn.reserve(s.size());
            for (const auto& hs : s) { pts.push_back(hs.pos); gtn.push_back(hs.normal); }

            p2m::MortonTreecode tree;
            auto b0 = std::chrono::steady_clock::now();
            tree.build(pts, 16, 12);
            tree.estimate_areas_and_eps(8, 1.6);
            auto b1 = std::chrono::steady_clock::now();
            double build_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();

            // RG-Prolongation coarse init from depth 2 -> 4 on CPU (< 5ms!) -> 10 fine iterations on Tesla T4 FP32!
            std::vector<p2m::Vec3d> prev_sn;
            std::vector<int32_t> prev_f2s;
            for (int d : {2, 3, 4}) {
                std::vector<p2m::Vec3d> sp;
                std::vector<double> sa, se;
                std::vector<int32_t> f2s;
                p2m::extract_rg_superpoints(tree, d, sp, sa, se, f2s);
                p2m::MortonTreecode ctree;
                ctree.build(sp, 8, 10);
                ctree.areas.resize(sp.size()); ctree.eps.resize(sp.size());
                for (size_t i = 0; i < sp.size(); ++i) {
                    ctree.areas[i] = sa[ctree.orig_indices[i]];
                    ctree.eps[i] = se[ctree.orig_indices[i]];
                }
                std::vector<p2m::Vec3d> cn(sp.size());
                if (prev_sn.empty()) {
                    p2m::Vec3d gcen{0,0,0}; double ga = 0;
                    for (size_t i = 0; i < sp.size(); ++i) { gcen = gcen + sp[i]*sa[i]; ga += sa[i]; }
                    if (ga > 1e-18) gcen = gcen / ga;
                    for (size_t i = 0; i < sp.size(); ++i) cn[i] = p2m::normalize(ctree.points[i] - gcen);
                } else {
                    std::vector<p2m::Vec3d> acc(sp.size(), {0,0,0});
                    for (size_t fi = 0; fi < pts.size(); ++fi) acc[f2s[fi]] = acc[f2s[fi]] + prev_sn[prev_f2s[fi]];
                    for (size_t i = 0; i < sp.size(); ++i) cn[i] = p2m::normalize(acc[ctree.orig_indices[i]]);
                }
                p2m::run_dwg_jacobi_cpu(ctree, cn, 20, 0.5, 0.25, false, 0.0);
                prev_sn.resize(sp.size());
                for (size_t i = 0; i < sp.size(); ++i) prev_sn[ctree.orig_indices[i]] = cn[i];
                prev_f2s = std::move(f2s);
            }
            std::vector<p2m::Vec3d> nrm(pts.size());
            if (!prev_sn.empty() && prev_f2s.size() == pts.size()) {
                for (size_t i = 0; i < pts.size(); ++i) nrm[i] = prev_sn[prev_f2s[i]];
            } else {
                for (size_t i = 0; i < pts.size(); ++i) nrm[i] = p2m::normalize(tree.points[i]);
            }

            p2m::CudaDwgTiming gt{};
            double w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 10, 0.5, 0.25, false, 0.0, &gt, /*use_fp32=*/true);
            std::vector<double> gvals;
            double grid_ms = 0.0;
            p2m::eval_gwn_grid_cuda(tree, nrm, 64, 1.0, w_iso, 0.5, gvals, &grid_ms, /*use_fp32=*/true);
            auto ev = eval_normals_vs_gt(tree, nrm, gtn);
            double mpts_per_s = (static_cast<double>(pts.size()) * 10.0 / 1e6) / (gt.diffuse_kernel_ms / 1e3);

            std::cout << std::left << std::setw(10) << pts.size()
                      << std::right << std::setw(10) << std::fixed << std::setprecision(1) << build_ms
                      << std::setw(12) << gt.diffuse_kernel_ms
                      << std::setw(12) << grid_ms
                      << std::setw(12) << std::setprecision(2) << mpts_per_s
                      << std::setw(10) << ev.mean_ang_deg
                      << std::setw(8) << ev.pct_flipped
                      << "\n";
        }
    }
#endif
    return 0;
}
