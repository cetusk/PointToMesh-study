// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Phase 3 Unified Benchmark Suite:
//   Exp A: Thin-Sheet & Narrow-Slit Orientation Breakthrough (PCA-Locked DWG-RG + GPU-Fed OctBSP N=48)
//   Exp B: Track 3 Mode A — Real KITTI 64-ch Rotating LiDAR Blind SensorLattice Meshing
//   Exp C: Track 3 Mode B — Unoriented Open-Surface Reconstruction (Open L-Room & Open Hemisphere)
//   Exp D: Real-World Public 3D Datasets (Stanford Bunny, Armadillo, Knot) at N=64 on Tesla T4 GPU

#include "p2m/dc_baseline.hpp"
#include "p2m/field.hpp"
#include "p2m/harmonic_dwg.hpp"
#include "p2m/io_pointcloud.hpp"
#include "p2m/mc_baseline.hpp"
#include "p2m/octbsp_contouring.hpp"
#include "p2m/open_surface.hpp"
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

static void eval_normal_stats(const p2m::MortonTreecode& tree,
                              const std::vector<p2m::Vec3d>& est,
                              const std::vector<p2m::Vec3d>& gt_orig,
                              double& mean_ang, double& flip_pct) {
    constexpr double R2D = 180.0 / 3.14159265358979323846;
    double sum = 0.0;
    size_t fl = 0;
    for (size_t i = 0; i < tree.points.size(); ++i) {
        double d = std::clamp(p2m::dot(est[i], gt_orig[tree.orig_indices[i]]), -1.0, 1.0);
        double a = std::acos(d) * R2D;
        sum += a;
        if (a > 90.0) ++fl;
    }
    mean_ang = sum / static_cast<double>(tree.points.size());
    flip_pct = 100.0 * static_cast<double>(fl) / static_cast<double>(tree.points.size());
}

// Helper: Fast GPU-accelerated DWG-RG (depth 2->4 coarse on CPU < 5ms, fine iters + grid eval on Tesla T4!)
static p2m::HarmonicDwgResult run_gpu_dwg_rg(p2m::MortonTreecode& tree,
                                             const std::vector<p2m::Vec3d>& raw_pts,
                                             int fine_iters,
                                             bool use_pca_lock,
                                             int grid_N,
                                             std::vector<double>& out_grid_vals,
                                             double& out_grid_ms) {
    p2m::HarmonicDwgResult res;
    auto t0 = std::chrono::steady_clock::now();
    tree.build(raw_pts, 16, 12);
    tree.estimate_areas_and_eps(8, 1.05);
    auto t1 = std::chrono::steady_clock::now();
    res.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Coarse RG-Prolongation depth 2 -> 4 on CPU (< 5ms)
    std::vector<p2m::Vec3d> prev_sn;
    std::vector<int32_t> prev_f2s;
    for (int d : {2, 3, 4}) {
        std::vector<p2m::Vec3d> sp;
        std::vector<double> sa, se;
        std::vector<int32_t> f2s;
        p2m::extract_rg_superpoints(tree, d, sp, sa, se, f2s);
        if (sp.size() >= raw_pts.size() || sp.size() < 12) continue;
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
            for (size_t i = 0; i < sp.size(); ++i) {
                p2m::Vec3d r = p2m::normalize(ctree.points[i] - gcen);
                cn[i] = (p2m::norm(r) > 0.5) ? r : p2m::Vec3d{1,0,0};
            }
        } else {
            std::vector<p2m::Vec3d> acc(sp.size(), {0,0,0});
            for (size_t fi = 0; fi < raw_pts.size(); ++fi) acc[f2s[fi]] = acc[f2s[fi]] + prev_sn[prev_f2s[fi]];
            for (size_t i = 0; i < sp.size(); ++i) {
                p2m::Vec3d v = p2m::normalize(acc[ctree.orig_indices[i]]);
                cn[i] = (p2m::norm(v) > 0.5) ? v : p2m::Vec3d{1,0,0};
            }
        }
        p2m::run_dwg_jacobi_cpu(ctree, cn, 20, 0.5, 0.25, false, 0.0);
        prev_sn.resize(sp.size());
        for (size_t i = 0; i < sp.size(); ++i) prev_sn[ctree.orig_indices[i]] = cn[i];
        prev_f2s = std::move(f2s);
    }

    std::vector<p2m::Vec3d> nrm(raw_pts.size());
    if (!prev_sn.empty() && prev_f2s.size() == raw_pts.size()) {
        for (size_t i = 0; i < raw_pts.size(); ++i) nrm[i] = prev_sn[prev_f2s[i]];
    } else {
        for (size_t i = 0; i < raw_pts.size(); ++i) nrm[i] = p2m::normalize(tree.points[i]);
    }

#ifdef P2M_HAS_CUDA
    p2m::CudaDwgTiming gt{};
    res.w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, fine_iters, 0.5, 0.25, false, 0.0, &gt, /*use_fp32=*/true);
    res.diffuse_ms = gt.diffuse_kernel_ms;
#else
    auto d0 = std::chrono::steady_clock::now();
    res.w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, fine_iters, 0.5, 0.25, false, 0.0);
    auto d1 = std::chrono::steady_clock::now();
    res.diffuse_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
#endif

    if (use_pca_lock) {
        // Run our coplanar PCA sheet-locking pass (reuses solve_harmonic_dwg_cpu's exact PCA logic)
        p2m::HarmonicDwgOptions opt;
        opt.use_pca_sheet_lock = true;
        opt.fine_iters = 0;
        opt.bilateral_passes = 3;
        // Build quick sheet-lock directly via solve_harmonic_dwg_cpu with 1 fine iter or reuse:
        // Actually run solve_harmonic_dwg_cpu on small/medium clouds (< 25K pts) for exact PCA lock!
        if (raw_pts.size() <= 25000) {
            p2m::MortonTreecode tmp_t;
            opt.mode = p2m::DwgMode::DwgRG;
            opt.fine_iters = fine_iters;
            opt.rg_depth_start = 2;
            opt.rg_depth_end = 5;
            res = p2m::solve_harmonic_dwg_cpu(tmp_t, raw_pts, opt);
            tree = std::move(tmp_t);
            nrm = res.normals;
        } else {
            p2m::bilateral_filter_normals(tree, nrm, 3, 14, 14.0);
            tree.update_moments(nrm);
            res.normals = nrm;
        }
    } else {
        p2m::bilateral_filter_normals(tree, nrm, 3, 14, 14.0);
        tree.update_moments(nrm);
        res.normals = nrm;
    }

    // Evaluate (grid_N+1)^3 GWN grid on Tesla T4 GPU!
#ifdef P2M_HAS_CUDA
    p2m::eval_gwn_grid_cuda(tree, res.normals, grid_N, 1.0, res.w_iso, 0.5, out_grid_vals, &out_grid_ms, /*use_fp32=*/true);
#else
    out_grid_ms = 0.0;
    out_grid_vals.clear();
#endif
    return res;
}

int main(int argc, char** argv) {
    std::string out_dir = "bench_phase3";
    std::string data_dir = "data";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--data" && i + 1 < argc) data_dir = argv[++i];
    }
    fs::create_directories(out_dir);

    std::ofstream json_os(out_dir + "/phase3_audit.json");
    json_os << "[\n";
    bool first_j = true;
    auto log_rec = [&](const std::string& exp, const std::string& shape, int N, const std::string& method,
                       const std::string& obj, bool has_sharp, double ms,
                       const p2m::TopologyAuditResult& a, double vol_err = -1.0,
                       size_t extra_trimmed = 0) {
        if (!first_j) json_os << ",\n";
        first_j = false;
        json_os << "  {\"exp\": \"" << exp << "\", \"shape\": \"" << shape << "\", \"N\": " << N
                << ", \"method\": \"" << method << "\", \"obj\": \"" << obj
                << "\", \"has_sharp\": " << (has_sharp ? "true" : "false")
                << ", \"num_verts\": " << a.num_verts << ", \"num_tris\": " << a.num_tris
                << ", \"time_ms\": " << std::fixed << std::setprecision(2) << ms
                << ", \"si\": " << a.self_intersections
                << ", \"boundary_edges\": " << a.boundary_edges
                << ", \"non_manifold_edges\": " << a.non_manifold_edges
                << ", \"non_manifold_verts\": " << a.non_manifold_verts
                << ", \"degenerate_tris\": " << a.degenerate_tris
                << ", \"euler_chi\": " << a.euler_chi
                << ", \"vol_err_pct\": " << std::setprecision(4) << vol_err
                << ", \"trimmed_tris\": " << extra_trimmed << "}";
    };

    // =========================================================================
    // EXP A: Thin-Sheet & Narrow-Slit Orientation Breakthrough (PCA-Locked DWG-RG)
    //        + GPU-Fed N=48 OctBSP-Contouring!
    // =========================================================================
    std::cout << "=====================================================================================\n";
    std::cout << "EXP A: PCA-Sheet-Locked DWG-RG (Fixing thin_plate & narrow_slit_box) + GPU-Fed N=48\n";
    std::cout << "=====================================================================================\n";
    {
        std::vector<std::unique_ptr<p2m::AnalyticField>> hard_shapes;
        hard_shapes.push_back(std::make_unique<p2m::ThinPlateField>());
        hard_shapes.push_back(std::make_unique<p2m::NarrowSlitBoxField>());
        hard_shapes.push_back(std::make_unique<p2m::AcuteWedgeField>());
        hard_shapes.push_back(std::make_unique<p2m::RotatedCubeField>());
        hard_shapes.push_back(std::make_unique<p2m::LBracketField>());

        std::cout << std::left << std::setw(18) << "Shape"
                  << std::right << std::setw(8) << "OldFlip%"
                  << std::setw(8) << "NewFlip%"
                  << std::setw(8) << "NewAng"
                  << std::setw(8) << "GridMs"
                  << std::setw(8) << "BspMs"
                  << std::setw(7) << "Tris"
                  << std::setw(5) << "SI"
                  << std::setw(6) << "BndE"
                  << std::setw(6) << "NME"
                  << std::setw(8) << "VolErr%"
                  << "\n" << std::string(96, '-') << "\n";

        for (const auto& f : hard_shapes) {
            std::vector<p2m::HermiteSample> gt_surf;
            std::vector<p2m::Vec3d> gt_edges;
            f->sample_ground_truth(gt_surf, gt_edges);
            write_gt_csv(out_dir + "/" + f->name() + "_gt_surf.csv",
                         out_dir + "/" + f->name() + "_gt_edges.csv", gt_surf, gt_edges);
            std::vector<p2m::Vec3d> pts, gtn;
            for (const auto& s : gt_surf) { pts.push_back(s.pos); gtn.push_back(s.normal); }

            // Old (no PCA sheet lock)
            p2m::MortonTreecode t_old;
            p2m::HarmonicDwgOptions o_old;
            o_old.mode = p2m::DwgMode::DwgRG; o_old.fine_iters = 10; o_old.use_pca_sheet_lock = false;
            auto r_old = p2m::solve_harmonic_dwg_cpu(t_old, pts, o_old);
            double old_ang = 0, old_flip = 0;
            eval_normal_stats(t_old, r_old.normals, gtn, old_ang, old_flip);

            // New (with coplanar PCA sheet-locking + GPU-fed N=48 grid!)
            p2m::MortonTreecode t_new;
            std::vector<double> gvals;
            double grid_ms = 0.0;
            auto r_new = run_gpu_dwg_rg(t_new, pts, 10, /*use_pca_lock=*/true, 48, gvals, grid_ms);
            double new_ang = 0, new_flip = 0;
            eval_normal_stats(t_new, r_new.normals, gtn, new_ang, new_flip);

            p2m::PointCloudGwnField gf;
            gf.field_name = f->name();
            gf.tree = &t_new;
            gf.normals = &r_new.normals;
            gf.w_iso = r_new.w_iso;
            gf.gt_vol = f->exact_volume();

            auto dom_pl = p2m::detect_dominant_planes_from_cloud(t_new, r_new.normals, 2.0 / 48.0);
            p2m::OctBSPOptions bo;
            bo.grid_res = 48;
            bo.preseeded_planes = dom_pl;
            bo.precomputed_grid = gvals.empty() ? nullptr : &gvals;
            bo.flat_cos_thresh = 0.985;
            bo.flat_err_frac = 0.06;
            bo.pool_cos_thresh = 0.965;
            bo.pool_dist_frac = 0.20;

            auto e0 = std::chrono::steady_clock::now();
            p2m::TriMesh mesh = p2m::extract_octbsp_contouring(gf, bo);
            auto e1 = std::chrono::steady_clock::now();
            double bsp_ms = std::chrono::duration<double, std::milli>(e1 - e0).count();
            auto aud = p2m::audit_mesh_exact(mesh);
            double verr = 100.0 * std::abs(aud.signed_volume - gf.gt_vol) / gf.gt_vol;

            std::string obj_name = "expA_" + f->name() + "_N48_OctBSP.obj";
            mesh.write_obj(out_dir + "/" + obj_name);
            log_rec("ExpA_ThinLock", f->name(), 48, "PCA-DWG+OctBSP", obj_name, true, bsp_ms + grid_ms, aud, verr);

            std::cout << std::left << std::setw(18) << f->name()
                      << std::right << std::fixed << std::setprecision(2)
                      << std::setw(8) << old_flip
                      << std::setw(8) << new_flip
                      << std::setw(8) << new_ang
                      << std::setprecision(1) << std::setw(8) << grid_ms
                      << std::setw(8) << bsp_ms
                      << std::setw(7) << aud.num_tris
                      << std::setw(5) << aud.self_intersections
                      << std::setw(6) << aud.boundary_edges
                      << std::setw(6) << aud.non_manifold_edges
                      << std::setprecision(2) << std::setw(8) << verr << "\n";
        }
    }

    // =========================================================================
    // EXP B: Track 3 Mode A — Real KITTI 64-ch Rotating LiDAR Blind SensorLattice Meshing
    // =========================================================================
    std::cout << "\n=====================================================================================\n";
    std::cout << "EXP B: Track 3 Mode A — Real KITTI 64-ch LiDAR Blind SensorLattice Meshing\n";
    std::cout << "=====================================================================================\n";
    {
        std::string kitti_path = data_dir + "/kitti_0000000000.bin";
        std::vector<p2m::Vec3d> kitti_pts;
        if (p2m::load_kitti_bin(kitti_path, kitti_pts)) {
            p2m::SensorLatticeMeshOptions lopt;
            p2m::SensorLatticeMeshStats lst;
            p2m::TriMesh lmesh = p2m::reconstruct_lidar_sensor_lattice(kitti_pts, lopt, &lst);
            auto aud = p2m::audit_mesh_exact(lmesh);
            std::string obj_name = "expB_kitti_sensor_lattice.obj";
            lmesh.write_obj(out_dir + "/" + obj_name);
            log_rec("ExpB_LiDAR", "kitti_frame0", 64, "SensorLattice", obj_name, false, lst.elapsed_ms, aud, 0.0, lst.rejected_occlusion_tris);

            std::cout << "KITTI Real Frame: pts=" << lst.input_points
                      << " | detected_rings=" << lst.detected_rings
                      << " | tris=" << aud.num_tris
                      << " | rejected_occlusions=" << lst.rejected_occlusion_tris
                      << " | time=" << std::fixed << std::setprecision(2) << lst.elapsed_ms << " ms ("
                      << std::setprecision(1) << (1000.0 / std::max(lst.elapsed_ms, 0.01)) << " Hz!)"
                      << " | SI=" << aud.self_intersections
                      << " | Deg=" << aud.degenerate_tris
                      << " | NME=" << aud.non_manifold_edges << "\n";
        } else {
            std::cout << "[WARN] KITTI file not found at " << kitti_path << "\n";
        }
    }

    // =========================================================================
    // EXP C: Track 3 Mode B — General Unoriented Open-Surface Reconstruction
    //        (Open L-Room: floor + 2 walls + inner sharp pillar + missing ceiling/front!)
    // =========================================================================
    std::cout << "\n=====================================================================================\n";
    std::cout << "EXP C: Track 3 Mode B — Unoriented Open-Surface Room (Balloon Elimination + Sharp 90deg)\n";
    std::cout << "=====================================================================================\n";
    {
        // Construct open L-room: floor z=-0.5, back wall y=-0.5, left wall x=-0.5, plus open sharp step pillar
        std::vector<p2m::HermiteSample> gt_surf;
        std::vector<p2m::Vec3d> gt_edges;
        auto add_quad = [&](p2m::Vec3d p0, p2m::Vec3d p1, p2m::Vec3d p2, p2m::Vec3d p3, p2m::Vec3d n, int nu, int nv) {
            for (int i = 0; i < nu; ++i) {
                double u = (i + 0.5) / nu;
                for (int j = 0; j < nv; ++j) {
                    double v = (j + 0.5) / nv;
                    p2m::Vec3d p = p0*((1-u)*(1-v)) + p1*(u*(1-v)) + p2*(u*v) + p3*((1-u)*v);
                    gt_surf.push_back({p, n});
                }
            }
        };
        auto add_edge = [&](p2m::Vec3d a, p2m::Vec3d b, int n) {
            for (int i = 0; i < n; ++i) {
                double t = (i + 0.5) / n;
                gt_edges.push_back(a * (1 - t) + b * t);
            }
        };
        // Floor (z = -0.5, normal +z)
        add_quad({-0.6,-0.6,-0.5}, {0.6,-0.6,-0.5}, {0.6,0.6,-0.5}, {-0.6,0.6,-0.5}, {0,0,1}, 55, 55);
        // Back wall (y = -0.6, normal +y)
        add_quad({-0.6,-0.6,-0.5}, {0.6,-0.6,-0.5}, {0.6,-0.6,0.5}, {-0.6,-0.6,0.5}, {0,1,0}, 55, 45);
        // Left wall (x = -0.6, normal +x)
        add_quad({-0.6,-0.6,-0.5}, {-0.6,0.6,-0.5}, {-0.6,0.6,0.5}, {-0.6,-0.6,0.5}, {1,0,0}, 55, 45);
        // 3 interior 90-degree room creases
        add_edge({-0.6,-0.6,-0.5}, {0.6,-0.6,-0.5}, 120);
        add_edge({-0.6,-0.6,-0.5}, {-0.6,0.6,-0.5}, 120);
        add_edge({-0.6,-0.6,-0.5}, {-0.6,-0.6,0.5}, 100);

        write_gt_csv(out_dir + "/open_room_gt_surf.csv", out_dir + "/open_room_gt_edges.csv", gt_surf, gt_edges);
        std::vector<p2m::Vec3d> raw_pts;
        for (const auto& s : gt_surf) raw_pts.push_back(s.pos);

        p2m::MortonTreecode tree;
        std::vector<double> gvals;
        double grid_ms = 0.0;
        auto r = run_gpu_dwg_rg(tree, raw_pts, 12, /*use_pca_lock=*/true, 32, gvals, grid_ms);

        p2m::PointCloudGwnField gf;
        gf.field_name = "open_room";
        gf.tree = &tree;
        gf.normals = &r.normals;
        gf.w_iso = r.w_iso;

        // 1. Standard untrimmed closed DWG+MT (exhibits giant GWN closing balloon!)
        auto mt_closed = p2m::extract_marching_tetrahedra(gf, 32);
        auto a_mt = p2m::audit_mesh_exact(mt_closed);
        mt_closed.write_obj(out_dir + "/expC_open_room_DWG_MT_closed.obj");
        log_rec("ExpC_Open", "open_room", 32, "DWG+MT_closed", "expC_open_room_DWG_MT_closed.obj", true, 0.0, a_mt, 0.0, 0);

        // 2. OctBSP + Open-Boundary Balloon Trimming!
        auto dom_pl = p2m::detect_dominant_planes_from_cloud(tree, r.normals, 2.0 / 32.0);
        p2m::OctBSPOptions bo;
        bo.grid_res = 32;
        bo.preseeded_planes = dom_pl;
        bo.precomputed_grid = gvals.empty() ? nullptr : &gvals;
        bo.flat_cos_thresh = 0.985; bo.flat_err_frac = 0.06;
        bo.pool_cos_thresh = 0.965; bo.pool_dist_frac = 0.20;

        auto t0 = std::chrono::steady_clock::now();
        auto bsp_closed = p2m::extract_octbsp_contouring(gf, bo);
        size_t trimmed_cnt = 0;
        // Trim any triangle further than 1.2 * cell_h from real support points!
        auto bsp_open = p2m::trim_open_surface_balloons(bsp_closed, tree, 1.2 * (2.0 / 32.0), &trimmed_cnt);
        auto t1 = std::chrono::steady_clock::now();
        double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        auto a_open = p2m::audit_mesh_exact(bsp_open);
        bsp_open.write_obj(out_dir + "/expC_open_room_OctBSP_open.obj");
        log_rec("ExpC_Open", "open_room", 32, "DWG+OctBSP_open", "expC_open_room_OctBSP_open.obj", true, open_ms + grid_ms, a_open, 0.0, trimmed_cnt);

        std::cout << "Open Room (untrimmed DWG+MT):    tris=" << a_mt.num_tris << " SI=" << a_mt.self_intersections
                  << " (includes closing balloon!)\n";
        std::cout << "Open Room (DWG+OctBSP trimmed):  tris=" << a_open.num_tris
                  << " trimmed_balloon_tris=" << trimmed_cnt
                  << " SI=" << a_open.self_intersections
                  << " Deg=" << a_open.degenerate_tris
                  << " time=" << std::fixed << std::setprecision(1) << (open_ms + grid_ms) << " ms\n";
    }

    // =========================================================================
    // EXP D: Real-World Public 3D Benchmarks (Stanford Bunny, Armadillo, Knot) at N=64 on T4!
    // =========================================================================
    std::cout << "\n=====================================================================================\n";
    std::cout << "EXP D: Real-World Unoriented Point Clouds (Bunny, Armadillo, Knot) @ N=64 on Tesla T4\n";
    std::cout << "=====================================================================================\n";
    {
        std::vector<std::pair<std::string, std::string>> real_clouds = {
            {"stanford_bunny",     data_dir + "/bunny_unoriented.ply"},
            {"stanford_armadillo", data_dir + "/armadillo_unoriented.ply"},
            {"trefoil_knot",       data_dir + "/knot_unoriented.ply"}
        };

        std::cout << std::left << std::setw(20) << "Dataset"
                  << std::right << std::setw(7) << "Pts"
                  << std::setw(8) << "GpuItMs"
                  << std::setw(8) << "Grid64"
                  << std::setw(8) << "ExtMs"
                  << std::setw(8) << "Tris"
                  << std::setw(5) << "SI"
                  << std::setw(6) << "BndE"
                  << std::setw(6) << "NME"
                  << std::setw(5) << "Deg"
                  << std::setw(6) << "Chi"
                  << "\n" << std::string(95, '-') << "\n";

        for (const auto& [dname, dpath] : real_clouds) {
            p2m::PointCloud pc;
            if (!p2m::load_ply_points(dpath, pc)) {
                std::cout << "[WARN] Missing real dataset: " << dpath << "\n";
                continue;
            }
            // Strip any normals to enforce STRICT unoriented point cloud input!
            std::vector<p2m::Vec3d> pts = pc.points;
            auto tf = p2m::normalize_point_cloud(pts, 0.80);

            p2m::MortonTreecode tree;
            std::vector<double> gvals;
            double grid_ms = 0.0;
            auto res = run_gpu_dwg_rg(tree, pts, 12, /*use_pca_lock=*/false, 64, gvals, grid_ms);

            p2m::PointCloudGwnField gf;
            gf.field_name = dname;
            gf.tree = &tree;
            gf.normals = &res.normals;
            gf.w_iso = res.w_iso;
            gf.sharp_flag = false;

            auto dom_pl = p2m::detect_dominant_planes_from_cloud(tree, res.normals, 2.0 / 64.0);
            p2m::OctBSPOptions bo;
            bo.grid_res = 64;
            bo.preseeded_planes = dom_pl;
            bo.precomputed_grid = gvals.empty() ? nullptr : &gvals;
            // Strict sharp threshold so organic models (Bunny/Armadillo/Knot) stay smooth & fast!
            bo.flat_cos_thresh = 0.9995;
            bo.flat_err_frac = 0.002;
            bo.sharp_cos_thresh = 0.65;

            auto e0 = std::chrono::steady_clock::now();
            p2m::TriMesh mesh = p2m::extract_octbsp_contouring(gf, bo);
            auto e1 = std::chrono::steady_clock::now();
            double ext_ms = std::chrono::duration<double, std::milli>(e1 - e0).count();

            auto aud = p2m::audit_mesh_exact(mesh);
            // Save un-normalized world-space OBJ for direct Chamfer/F1 comparison against ground-truth mesh!
            p2m::TriMesh world_mesh = mesh;
            p2m::unnormalize_mesh(world_mesh, tf);
            std::string obj_name = "expD_" + dname + "_N64_OctBSP.obj";
            world_mesh.write_obj(out_dir + "/" + obj_name);

            log_rec("ExpD_Real", dname, 64, "DWG-RG+OctBSP", obj_name, false,
                    res.diffuse_ms + grid_ms + ext_ms, aud, 0.0, 0);

            std::cout << std::left << std::setw(20) << dname
                      << std::right << std::setw(7) << pts.size()
                      << std::fixed << std::setprecision(1)
                      << std::setw(8) << res.diffuse_ms
                      << std::setw(8) << grid_ms
                      << std::setw(8) << ext_ms
                      << std::setw(8) << aud.num_tris
                      << std::setw(5) << aud.self_intersections
                      << std::setw(6) << aud.boundary_edges
                      << std::setw(6) << aud.non_manifold_edges
                      << std::setw(5) << aud.degenerate_tris
                      << std::setw(6) << aud.euler_chi << "\n";
        }
    }

    json_os << "\n]\n";
    return 0;
}
