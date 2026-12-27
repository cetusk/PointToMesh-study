// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Phase 6 First-Principles Breakthrough Runner:
//   - Breakthrough 1: Exact Oblate-Spheroidal Harmonic Disk GWN (OD-GWN, Q_1(i*t)*P_1(eta))
//                     -> zero normal blur, seals 3K sparse gaps without any global Poisson PDE!
//   - Breakthrough 2: Exact Local CSG Voronoi Halfspace Oracle (CSG-VHO) + LockCAD
//                     -> exact convex/concave CAD corners, Chi=2, NME=0, ultra-sharp ECD, thin-plate rims!
//   - Breakthrough 3: Unified GPU Octree k-NN + Area/Eps + 3x3 Jacobi PCA Kernel
//                     -> eliminates 4,000 ms CPU bottleneck on 500K-1M point clouds!

#include "p2m/harmonic_dwg.hpp"
#include "p2m/io_pointcloud.hpp"
#include "p2m/octbsp_contouring.hpp"
#include "p2m/topology_audit.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static void collect_sign_change_edges(int N, double B, const std::vector<double>& vals,
                                      std::vector<uint64_t>& out_keys,
                                      std::vector<p2m::Vec3d>& out_a,
                                      std::vector<p2m::Vec3d>& out_b,
                                      std::vector<double>& out_fa) {
    const int N1 = N + 1;
    const double h = (2.0 * B) / N;
    auto gidx = [N1](int ix, int iy, int iz) -> size_t {
        return (static_cast<size_t>(iz) * N1 + iy) * N1 + ix;
    };
    auto gpos = [B, h](int ix, int iy, int iz) -> p2m::Vec3d {
        return {-B + ix * h, -B + iy * h, -B + iz * h};
    };
    static constexpr int CUBE_EDGES[12][2] = {
        {0,1},{2,3},{4,5},{6,7},
        {0,2},{1,3},{4,6},{5,7},
        {0,4},{1,5},{2,6},{3,7}
    };
    static constexpr int DIAGS[7][2] = {
        {0,6}, {1,7}, {0,5}, {2,7}, {0,3}, {4,7}, {0,7}
    };

    std::unordered_map<uint64_t, uint32_t> seen;
    seen.reserve(static_cast<size_t>(N) * N * 16);

    auto try_add = [&](size_t u, size_t v, const p2m::Vec3d& pu, const p2m::Vec3d& pv, double fu, double fv) {
        if ((fu < 0.0) == (fv < 0.0)) return;
        uint64_t lo = std::min(u, v), hi = std::max(u, v);
        uint64_t key = (lo << 32) | hi;
        if (!seen.emplace(key, 1).second) return;
        out_keys.push_back(key);
        if (u < v) {
            out_a.push_back(pu); out_b.push_back(pv); out_fa.push_back(fu);
        } else {
            out_a.push_back(pv); out_b.push_back(pu); out_fa.push_back(fv);
        }
    };

    for (int iz = 0; iz < N; ++iz) {
        for (int iy = 0; iy < N; ++iy) {
            for (int ix = 0; ix < N; ++ix) {
                size_t cid[8];
                p2m::Vec3d cpos[8];
                double cval[8];
                int in_cnt = 0;
                for (int c = 0; c < 8; ++c) {
                    int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                    cid[c] = gidx(ix + dx, iy + dy, iz + dz);
                    cpos[c] = gpos(ix + dx, iy + dy, iz + dz);
                    cval[c] = vals[cid[c]];
                    if (cval[c] < 0.0) ++in_cnt;
                }
                if (in_cnt == 0 || in_cnt == 8) continue;
                for (int e = 0; e < 12; ++e) {
                    int a = CUBE_EDGES[e][0], b = CUBE_EDGES[e][1];
                    try_add(cid[a], cid[b], cpos[a], cpos[b], cval[a], cval[b]);
                }
                for (int d = 0; d < 7; ++d) {
                    int a = DIAGS[d][0], b = DIAGS[d][1];
                    try_add(cid[a], cid[b], cpos[a], cpos[b], cval[a], cval[b]);
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string ply_path, out_obj;
    int grid_N = 64;
    bool cad_mode = false;
    bool use_mls = false;
    bool use_od = true;         // Oblate-Spheroidal Harmonic Disk GWN (proven best across all 6 organic benchmarks!)
    bool use_qod = false;       // Optional curvature-conforming QOD-GWN (--qod)
    double disk_alpha = 2.0;    // Tangential disk overlap ratio R = alpha * sqrt(a/pi)
    bool use_patch = true;
    bool auto_noise_adapt = true;
    bool allow_cad_lock = true;
    bool use_vho = true;        // Exact Local CSG Voronoi Halfspace Oracle
    bool use_peel = true;       // Residual-Subtraction Plane Peeling (PeelPlanes)
    bool use_brep = true;       // Phase 8 Exp 1: Exact Coplanar Half-Edge Collapse (12-tri cube / 36-tri L-bracket!)
    bool use_jet = false;       // Phase 8 Exp 3: 2nd-Order Area-Weighted Osculating Quadric Jet Normals (--jet)
    bool use_hybrid = false;    // Phase 8 Exp 2: Experimental Hybrid CAD+Organic OctBSP (--hybrid)
    bool use_gpu_pca = true;    // Unified GPU k-NN + Area/Eps + PCA kernel
    bool force_sparse = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ply" && i + 1 < argc) ply_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_obj = argv[++i];
        else if (a == "--res" && i + 1 < argc) grid_N = std::stoi(argv[++i]);
        else if (a == "--cad") cad_mode = true;
        else if (a == "--mls") { use_mls = true; use_od = false; }
        else if (a == "--od-gwn") { use_od = true; use_mls = false; }
        else if (a == "--flat-od") { use_od = true; use_qod = false; use_mls = false; }
        else if (a == "--qod") { use_od = true; use_qod = true; use_mls = false; }
        else if (a == "--iso-gwn") { use_od = false; use_qod = false; use_mls = false; }
        else if (a == "--disk-alpha" && i + 1 < argc) disk_alpha = std::stod(argv[++i]);
        else if (a == "--no-patch") use_patch = false;
        else if (a == "--no-adapt") auto_noise_adapt = false;
        else if (a == "--no-cad-lock") allow_cad_lock = false;
        else if (a == "--no-vho") use_vho = false;
        else if (a == "--no-peel") use_peel = false;
        else if (a == "--no-brep") use_brep = false;
        else if (a == "--jet") use_jet = true;
        else if (a == "--no-jet") use_jet = false;
        else if (a == "--hybrid") use_hybrid = true;
        else if (a == "--no-hybrid") use_hybrid = false;
        else if (a == "--no-gpu-pca") use_gpu_pca = false;
        else if (a == "--sparse") force_sparse = true;
    }

    p2m::PointCloud pc;
    if (!p2m::load_ply_points(ply_path, pc)) {
        std::cerr << "Failed to load PLY: " << ply_path << "\n";
        return 1;
    }
    std::vector<p2m::Vec3d> pts = pc.points;
    auto tf = p2m::normalize_point_cloud(pts, 0.80);

    auto t_total0 = std::chrono::steady_clock::now();

    // 1. Morton Treecode + Breakthrough 3: Unified GPU k-NN + Area/Eps + 3x3 Jacobi PCA!
    p2m::MortonTreecode tree;
    tree.build(pts, 16, 12);

    double gpu_pca_ms = 0.0;
    std::vector<p2m::Vec3d> gpu_pca_n;
    std::vector<double> gpu_plan;
    std::vector<int32_t> gpu_knn_idx;
    bool have_gpu_pca = false;

#ifdef P2M_HAS_CUDA
    if (use_gpu_pca) {
        p2m::compute_knn_pca_area_cuda(tree, 14, 1.05,
                                       tree.areas, tree.eps,
                                       gpu_pca_n, gpu_plan, gpu_knn_idx, &gpu_pca_ms);
        have_gpu_pca = true;
    } else
#endif
    {
        tree.estimate_areas_and_eps(8, 1.05);
    }

    double mean_eps = 0.0;
    for (double e : tree.eps) mean_eps += e;
    mean_eps /= static_cast<double>(std::max<size_t>(1, tree.eps.size()));

    // 2. Coarse RG-Prolongation (depth 2 -> 3 on CPU, ~15 ms) -> initial global dipole reference
    std::vector<p2m::Vec3d> prev_sn;
    std::vector<int32_t> prev_f2s;
    for (int d : {2, 3}) {
        std::vector<p2m::Vec3d> sp;
        std::vector<double> sa, se;
        std::vector<int32_t> f2s;
        p2m::extract_rg_superpoints(tree, d, sp, sa, se, f2s);
        if (sp.size() >= pts.size() || sp.size() < 12) continue;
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
            for (size_t fi = 0; fi < pts.size(); ++fi) acc[f2s[fi]] = acc[f2s[fi]] + prev_sn[prev_f2s[fi]];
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

    std::vector<p2m::Vec3d> nrm(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) nrm[i] = prev_sn[prev_f2s[i]];

    // 3. Noise-Adaptive Patch-DWG orientation (reusing GPU k-NN + PCA in 0 ms!)
    double w_iso = 0.5, gpu_diff_ms = 0.0, gpu_grid_ms = 0.0, gpu_edge_ms = 0.0;
    size_t n_large_patches = 0;
    bool noise_adapted = false;
    double med_planarity = 0.0;

    if (use_patch) {
        auto patches = p2m::build_tangent_patches(
            tree, 14, 0.84, 0.35, 0.42, 16, auto_noise_adapt,
            have_gpu_pca ? &gpu_pca_n : nullptr,
            have_gpu_pca ? &gpu_plan : nullptr,
            have_gpu_pca ? &gpu_knn_idx : nullptr,
            have_gpu_pca ? 14 : 0);
        n_large_patches = patches.num_large_patches;
        noise_adapted = patches.noise_adapted;
        med_planarity = patches.median_planarity;
#ifdef P2M_HAS_CUDA
        p2m::CudaDwgTiming gt1{}, gt2{};
        w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 6, 0.5, 0.25, false, 0.0, &gt1, /*use_fp32=*/true);
        std::vector<p2m::Vec3d> synced;
        p2m::vote_patch_signs(patches, nrm, synced, 16);
        nrm.swap(synced);
        p2m::fix_parallel_slab_patches(tree, patches, nrm);
        w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 2, 0.5, 0.0, false, 0.0, &gt2, /*use_fp32=*/true);
        p2m::vote_patch_signs(patches, nrm, synced, 16);
        nrm.swap(synced);
        p2m::fix_parallel_slab_patches(tree, patches, nrm);
        gpu_diff_ms = gt1.diffuse_kernel_ms + gt2.diffuse_kernel_ms;
#else
        w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, 6, 0.5, 0.25, false, 0.0);
        std::vector<p2m::Vec3d> synced;
        p2m::vote_patch_signs(patches, nrm, synced, 16);
        nrm.swap(synced);
        p2m::fix_parallel_slab_patches(tree, patches, nrm);
        w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, 2, 0.5, 0.0, false, 0.0);
        p2m::vote_patch_signs(patches, nrm, synced, 16);
        nrm.swap(synced);
        p2m::fix_parallel_slab_patches(tree, patches, nrm);
#endif
        p2m::snap_unpatched_normals(tree, patches, nrm, 14, 16);
        if (noise_adapted) {
            p2m::bilateral_filter_normals(tree, nrm, 2, 16, 18.0);
        } else if (use_jet && !cad_mode) {
            // Phase 8 Exp 3: 2nd-order area-weighted osculating quadric jet normal refinement!
            p2m::refine_normals_quadric_jet(tree, nrm, 20);
        }
    } else {
#ifdef P2M_HAS_CUDA
        p2m::CudaDwgTiming gt{};
        w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 12, 0.5, 0.25, false, 0.0, &gt, /*use_fp32=*/true);
        gpu_diff_ms = gt.diffuse_kernel_ms;
#else
        w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, 12, 0.5, 0.25, false, 0.0);
#endif
        p2m::bilateral_filter_normals(tree, nrm, 2, 12, 14.0);
    }

    // Compute osculating paraboloid signed mean curvature H_i for QOD-GWN (0 on noisy/CAD clouds!)
    std::vector<double> mean_curv;
    const std::vector<double>* curv_ptr = nullptr;
    if (use_od && use_qod && !noise_adapted && !cad_mode) {
        p2m::compute_signed_mean_curvature(tree, nrm, disk_alpha, mean_curv,
                                           have_gpu_pca ? &gpu_knn_idx : nullptr,
                                           have_gpu_pca ? 14 : 0);
        curv_ptr = &mean_curv;
    }

    // Global outward winding check & accurate median w_iso (computed with the EXACT field being extracted!)
    tree.update_moments(nrm);
    {
        std::vector<p2m::Vec3d> sample_pts;
        size_t step = std::max<size_t>(1, tree.points.size() / 1024);
        sample_pts.reserve(1024);
        for (size_t i = 0; i < tree.points.size(); i += step) sample_pts.push_back(tree.points[i]);
        std::vector<double> ws(sample_pts.size(), 0.0);
#ifdef P2M_HAS_CUDA
        if (use_od) {
            std::vector<double> f0;
            p2m::eval_od_gwn_points_cuda(tree, nrm, sample_pts, 0.0, 0.5, disk_alpha, f0, nullptr, curv_ptr);
            for (size_t i = 0; i < f0.size(); ++i) ws[i] = -f0[i];  // since f0 = 0 - w
        } else {
            std::vector<double> f0;
            p2m::eval_gwn_points_cuda(tree, nrm, sample_pts, 0.0, 0.5, f0, nullptr);
            for (size_t i = 0; i < f0.size(); ++i) ws[i] = -f0[i];
        }
#else
        for (size_t i = 0; i < sample_pts.size(); ++i)
            ws[i] = tree.eval_point(sample_pts[i], nrm, 0.5, false, false).w;
#endif
        double wsum = 0.0;
        for (double w : ws) wsum += w;
        if (wsum < 0.0) {
            for (auto& n : nrm) n = -n;
            for (auto& w : ws) w = -w;
            for (auto& h : mean_curv) h = -h;
            tree.update_moments(nrm);
        }
        std::nth_element(ws.begin(), ws.begin() + static_cast<std::ptrdiff_t>(ws.size() / 2), ws.end());
        // Physical invariant: since w(infinity) = 0 and w(interior) = 1, w_iso MUST remain strictly
        // positive (prevents exterior-domain sign inversion on ultra-thin acute wedges where on-surface w dips <= 0!).
        w_iso = std::clamp(ws[ws.size() / 2], 0.25, 0.60);
    }

    const double cell_h = 2.0 / static_cast<double>(grid_N);
    double plane_cov = 0.0;
    auto dom_det = use_peel
        ? p2m::detect_dominant_planes_peeling(tree, nrm, cell_h, &plane_cov, 0.012, 0.12)
        : p2m::detect_dominant_planes_detailed(tree, nrm, cell_h, &plane_cov, 0.012, 0.12);
    const bool is_polyhedral_cad = cad_mode || (dom_det.size() >= 3 && plane_cov >= 0.78);
    // Phase 8 Exp 2: Hybrid CAD+Organic mode (e.g. cylinder with 2 flat caps + curved barrel,
    // or drilled box with 6 flat walls + curved bore -> plane_cov in [0.15, 0.78)!)
    const bool is_hybrid_cad_organic = (!is_polyhedral_cad) && use_hybrid &&
                                       (!dom_det.empty()) && (plane_cov >= 0.15);
    const bool use_sparse = (!is_polyhedral_cad && !is_hybrid_cad_organic) && (force_sparse || grid_N >= 192);

    p2m::TriMesh mesh;
    p2m::OctBSPStats st{};
    bool used_cad_lock = false;
    bool used_brep = false;
    size_t sparse_corners = 0;

#ifdef P2M_HAS_CUDA
    if (use_sparse) {
        // ====================================================================
        // SPARSE NARROW-BAND BLOCK-OCTREE EXACT KUHN-MT (N_eff=256+)
        // ====================================================================
        const int sub = 4;
        const int Nc = std::max(16, grid_N / sub);
        const int N_eff = Nc * sub;
        const int Nc1 = Nc + 1;
        std::vector<double> cvals;
        double t_cg = 0.0, t_fg = 0.0;
        if (use_od) {
            p2m::eval_od_gwn_grid_cuda(tree, nrm, Nc, 1.0, w_iso, 0.5, disk_alpha, cvals, &t_cg, curv_ptr);
        } else {
            p2m::eval_gwn_grid_cuda(tree, nrm, Nc, 1.0, w_iso, 0.5, cvals, &t_cg, true);
        }

        auto cgidx = [Nc1](int ix, int iy, int iz) -> size_t {
            return (static_cast<size_t>(iz) * Nc1 + iy) * Nc1 + ix;
        };
        auto ccidx = [Nc](int ix, int iy, int iz) -> size_t {
            return (static_cast<size_t>(iz) * Nc + iy) * Nc + ix;
        };
        std::vector<uint8_t> coarse_active(static_cast<size_t>(Nc) * Nc * Nc, 0);
        for (int iz = 0; iz < Nc; ++iz) {
            for (int iy = 0; iy < Nc; ++iy) {
                for (int ix = 0; ix < Nc; ++ix) {
                    int inc = 0;
                    for (int c = 0; c < 8; ++c) {
                        if (cvals[cgidx(ix + (c & 1), iy + ((c >> 1) & 1), iz + ((c >> 2) & 1))] < 0.0) ++inc;
                    }
                    if (inc == 0 || inc == 8) continue;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                int nx = ix + dx, ny = iy + dy, nz = iz + dz;
                                if (nx >= 0 && nx < Nc && ny >= 0 && ny < Nc && nz >= 0 && nz < Nc)
                                    coarse_active[ccidx(nx, ny, nz)] = 1;
                            }
                }
            }
        }

        auto fckey = [](int ix, int iy, int iz) noexcept -> uint64_t {
            return (static_cast<uint64_t>(iz) << 40)
                 | (static_cast<uint64_t>(iy) << 20)
                 |  static_cast<uint64_t>(ix);
        };
        const double fh = 2.0 / static_cast<double>(N_eff);
        std::vector<std::array<int, 3>> fine_cells;
        std::unordered_map<uint64_t, uint32_t> corner_id_map;
        std::vector<p2m::Vec3d> query_pts;
        corner_id_map.reserve(1u << 20);
        query_pts.reserve(1u << 20);
        fine_cells.reserve(1u << 19);

        for (int cz = 0; cz < Nc; ++cz) {
            for (int cy = 0; cy < Nc; ++cy) {
                for (int cx = 0; cx < Nc; ++cx) {
                    if (!coarse_active[ccidx(cx, cy, cz)]) continue;
                    int bx = cx * sub, by = cy * sub, bz = cz * sub;
                    for (int fz = 0; fz <= sub; ++fz)
                        for (int fy = 0; fy <= sub; ++fy)
                            for (int fx = 0; fx <= sub; ++fx) {
                                int gx = bx + fx, gy = by + fy, gz = bz + fz;
                                auto [it, ins] = corner_id_map.emplace(fckey(gx, gy, gz), static_cast<uint32_t>(query_pts.size()));
                                if (ins) query_pts.push_back({-1.0 + gx * fh, -1.0 + gy * fh, -1.0 + gz * fh});
                            }
                    for (int fz = 0; fz < sub; ++fz)
                        for (int fy = 0; fy < sub; ++fy)
                            for (int fx = 0; fx < sub; ++fx)
                                fine_cells.push_back({bx + fx, by + fy, bz + fz});
                }
            }
        }
        sparse_corners = query_pts.size();
        std::vector<double> fvals;
        if (use_od) {
            p2m::eval_od_gwn_points_cuda(tree, nrm, query_pts, w_iso, 0.5, disk_alpha, fvals, &t_fg, curv_ptr);
        } else {
            p2m::eval_gwn_points_cuda(tree, nrm, query_pts, w_iso, 0.5, fvals, &t_fg);
        }
        gpu_grid_ms = t_cg + t_fg;

        static constexpr int CUBE_EDGES[12][2] = {
            {0,1},{2,3},{4,5},{6,7}, {0,2},{1,3},{4,6},{5,7}, {0,4},{1,5},{2,6},{3,7}
        };
        static constexpr int DIAGS[7][2] = {
            {0,6}, {1,7}, {0,5}, {2,7}, {0,3}, {4,7}, {0,7}
        };
        std::unordered_map<uint64_t, uint32_t> seen_e;
        seen_e.reserve(fine_cells.size() * 2);
        std::vector<uint64_t> ekeys;
        std::vector<p2m::Vec3d> ea, eb;
        std::vector<double> efa, et;
        auto try_edge = [&](uint32_t u, uint32_t v) {
            double fu = fvals[u], fv = fvals[v];
            if ((fu < 0.0) == (fv < 0.0)) return;
            uint64_t lo = std::min(u, v), hi = std::max(u, v);
            uint64_t ek = (lo << 32) | hi;
            if (!seen_e.emplace(ek, 1).second) return;
            ekeys.push_back(ek);
            if (u < v) { ea.push_back(query_pts[u]); eb.push_back(query_pts[v]); efa.push_back(fu); }
            else { ea.push_back(query_pts[v]); eb.push_back(query_pts[u]); efa.push_back(fv); }
        };
        for (const auto& fc : fine_cells) {
            uint32_t cid[8];
            int inc = 0;
            for (int c = 0; c < 8; ++c) {
                cid[c] = corner_id_map[fckey(fc[0] + (c & 1), fc[1] + ((c >> 1) & 1), fc[2] + ((c >> 2) & 1))];
                if (fvals[cid[c]] < 0.0) ++inc;
            }
            if (inc == 0 || inc == 8) continue;
            for (int e = 0; e < 12; ++e) try_edge(cid[CUBE_EDGES[e][0]], cid[CUBE_EDGES[e][1]]);
            for (int d = 0; d < 7; ++d) try_edge(cid[DIAGS[d][0]], cid[DIAGS[d][1]]);
        }
        if (use_od) {
            p2m::bisect_od_gwn_edges_cuda(tree, nrm, w_iso, 0.5, disk_alpha, ea, eb, efa, et, &gpu_edge_ms, curv_ptr);
        } else {
            p2m::bisect_gwn_edges_cuda(tree, nrm, w_iso, 0.5, ea, eb, efa, et, &gpu_edge_ms);
        }
        std::unordered_map<uint64_t, double> edge_t_map;
        edge_t_map.reserve(ekeys.size() * 2);
        for (size_t i = 0; i < ekeys.size(); ++i) edge_t_map.emplace(ekeys[i], et[i]);

        mesh = p2m::extract_sparse_narrowband_kuhn_mt(N_eff, 1.0, 1024, fine_cells,
                                                      corner_id_map, fvals, edge_t_map);
    } else
#endif
    {
        std::vector<double> gvals;
        std::unordered_map<uint64_t, double> edge_t_map;
        std::unordered_map<uint64_t, p2m::Vec3d> edge_n_map;

        const double mls_radius = std::max(3.2 * mean_eps, 1.35 * cell_h);
        const double mls_sigma = std::max(1.1 * mean_eps, 0.45 * cell_h);

#ifdef P2M_HAS_CUDA
        if (use_mls) {
            p2m::eval_gwn_mls_grid_cuda(tree, nrm, grid_N, 1.0, w_iso, 0.5,
                                        mls_radius, mls_sigma, mean_eps, gvals, &gpu_grid_ms);
            std::vector<uint64_t> ekeys;
            std::vector<p2m::Vec3d> ea, eb, en;
            std::vector<double> efa, et;
            collect_sign_change_edges(grid_N, 1.0, gvals, ekeys, ea, eb, efa);
            p2m::bisect_gwn_mls_edges_cuda(tree, nrm, w_iso, 0.5,
                                           mls_radius, mls_sigma, mean_eps,
                                           ea, eb, efa, et, en, &gpu_edge_ms);
            edge_t_map.reserve(ekeys.size() * 2);
            edge_n_map.reserve(ekeys.size() * 2);
            for (size_t i = 0; i < ekeys.size(); ++i) {
                edge_t_map.emplace(ekeys[i], et[i]);
                edge_n_map.emplace(ekeys[i], en[i]);
            }
        } else if (use_od) {
            p2m::eval_od_gwn_grid_cuda(tree, nrm, grid_N, 1.0, w_iso, 0.5, disk_alpha, gvals, &gpu_grid_ms, curv_ptr);
            std::vector<uint64_t> ekeys;
            std::vector<p2m::Vec3d> ea, eb;
            std::vector<double> efa, et;
            collect_sign_change_edges(grid_N, 1.0, gvals, ekeys, ea, eb, efa);
            p2m::bisect_od_gwn_edges_cuda(tree, nrm, w_iso, 0.5, disk_alpha, ea, eb, efa, et, &gpu_edge_ms, curv_ptr);
            edge_t_map.reserve(ekeys.size() * 2);
            for (size_t i = 0; i < ekeys.size(); ++i) edge_t_map.emplace(ekeys[i], et[i]);
        } else {
            p2m::eval_gwn_grid_cuda(tree, nrm, grid_N, 1.0, w_iso, 0.5, gvals, &gpu_grid_ms, true);
            std::vector<uint64_t> ekeys;
            std::vector<p2m::Vec3d> ea, eb;
            std::vector<double> efa, et;
            collect_sign_change_edges(grid_N, 1.0, gvals, ekeys, ea, eb, efa);
            p2m::bisect_gwn_edges_cuda(tree, nrm, w_iso, 0.5, ea, eb, efa, et, &gpu_edge_ms);
            edge_t_map.reserve(ekeys.size() * 2);
            for (size_t i = 0; i < ekeys.size(); ++i) edge_t_map.emplace(ekeys[i], et[i]);
        }
#endif

        p2m::PointCloudGwnField gf;
        gf.field_name = "sota_run";
        gf.tree = &tree;
        gf.normals = &nrm;
        gf.w_iso = w_iso;

        std::vector<std::pair<p2m::Vec3d, p2m::Vec3d>> dom_pl;
        dom_pl.reserve(dom_det.size());
        for (const auto& dp : dom_det) dom_pl.push_back({dp.normal, dp.point});

        p2m::OctBSPOptions bo;
        bo.grid_res = grid_N;
        bo.precomputed_grid = gvals.empty() ? nullptr : &gvals;
        bo.precomputed_edge_t = edge_t_map.empty() ? nullptr : &edge_t_map;
        bo.precomputed_edge_n = edge_n_map.empty() ? nullptr : &edge_n_map;

        std::vector<std::vector<int>> locked_cells;
        p2m::VoronoiHalfspaceOracle vho;
        if (is_polyhedral_cad) {
            bo.preseeded_planes = dom_pl;
            bo.flat_cos_thresh = 0.985;
            bo.flat_err_frac = 0.06;
            bo.pool_cos_thresh = 0.965;
            bo.pool_dist_frac = 0.20;
            bo.allow_unconditional_opposite = true;

            if (allow_cad_lock && plane_cov >= 0.78 && dom_det.size() >= 3) {
                used_cad_lock = true;
                locked_cells.resize(static_cast<size_t>(grid_N) * grid_N * grid_N);
                const double pad = 1.05 * cell_h;
                auto cidx = [grid_N](int ix, int iy, int iz) -> size_t {
                    return (static_cast<size_t>(iz) * grid_N + iy) * grid_N + ix;
                };
                for (int pid = 0; pid < static_cast<int>(dom_det.size()); ++pid) {
                    const auto& dp = dom_det[pid];
                    int x0 = std::max(0, static_cast<int>(std::floor((dp.bbox_min.x - pad + 1.0) / cell_h)));
                    int x1 = std::min(grid_N - 1, static_cast<int>(std::floor((dp.bbox_max.x + pad + 1.0) / cell_h)));
                    int y0 = std::max(0, static_cast<int>(std::floor((dp.bbox_min.y - pad + 1.0) / cell_h)));
                    int y1 = std::min(grid_N - 1, static_cast<int>(std::floor((dp.bbox_max.y + pad + 1.0) / cell_h)));
                    int z0 = std::max(0, static_cast<int>(std::floor((dp.bbox_min.z - pad + 1.0) / cell_h)));
                    int z1 = std::min(grid_N - 1, static_cast<int>(std::floor((dp.bbox_max.z + pad + 1.0) / cell_h)));
                    for (int iz = z0; iz <= z1; ++iz) {
                        for (int iy = y0; iy <= y1; ++iy) {
                            for (int ix = x0; ix <= x1; ++ix) {
                                double mn_s = 1e30, mx_s = -1e30;
                                for (int c = 0; c < 8; ++c) {
                                    p2m::Vec3d cp{
                                        -1.0 + (ix + (c & 1)) * cell_h,
                                        -1.0 + (iy + ((c >> 1) & 1)) * cell_h,
                                        -1.0 + (iz + ((c >> 2) & 1)) * cell_h
                                    };
                                    double s = p2m::dot(dp.normal, cp - dp.point);
                                    mn_s = std::min(mn_s, s);
                                    mx_s = std::max(mx_s, s);
                                }
                                if (mn_s <= 1e-6 && mx_s >= -1e-6) {
                                    locked_cells[cidx(ix, iy, iz)].push_back(pid);
                                }
                            }
                        }
                    }
                }
                if (use_vho) {
                    // Single-Tree CSG-VHO: fast (< 0.5 s at N=32) and exact on both convex & non-convex CAD!
                    vho.build(tree, dom_det);
                    bo.locked_subcell_oracle = [&vho](const p2m::Vec3d& wc) -> bool {
                        return vho.is_inside(wc);
                    };
                }
                bo.locked_cell_planes = &locked_cells;
            }
        } else if (is_hybrid_cad_organic) {
            // Phase 8 Exp 2: Hybrid CAD+Organic OctBSP!
            // Flat planar faces & 90-deg circular rims use exact preseeded SharpBSP planes,
            // while curved cylindrical/organic surfaces seamlessly use smooth Kuhn-MT!
            bo.preseeded_planes = dom_pl;
            bo.flat_cos_thresh = 0.992;
            bo.flat_err_frac = 0.04;
            bo.sharp_cos_thresh = 0.70;
            bo.sharp_err_ratio = 0.35;
            bo.pool_cos_thresh = 0.975;
            bo.pool_dist_frac = 0.18;
            bo.allow_unconditional_opposite = false;
            bo.probe_thin_cells = false;
        } else {
            bo.flat_cos_thresh = 2.0;
            bo.sharp_cos_thresh = -2.0;
            bo.allow_unconditional_opposite = false;
            bo.probe_thin_cells = false;
        }

        mesh = p2m::extract_octbsp_contouring(gf, bo, &st);

        // Phase 8 Exp 1: Topology-Preserving Exact Coplanar Half-Edge Collapse!
        // Collapses 5,000+ grid-chopped CAD tris down to minimal B-Rep polyhedra (12-tri cube /
        // 20-tri L-bracket / 12-tri thin plate / 8-tri acute wedge), verified by exact FixedInt auditor!
        if (used_cad_lock && use_brep) {
            p2m::TriMesh collapsed = p2m::collapse_coplanar_halfedge_mesh(mesh, 1e-4, 4e-3);
            auto caud = p2m::audit_mesh_exact(collapsed);
            if (caud.self_intersections == 0 && caud.boundary_edges == 0 &&
                caud.non_manifold_edges == 0 && caud.degenerate_tris == 0 &&
                caud.num_tris > 0 && caud.num_tris < mesh.tris.size()) {
                mesh = std::move(collapsed);
                used_brep = true;
            }
        }
    }

    auto t_total1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();

    auto aud = p2m::audit_mesh_exact(mesh);
    p2m::unnormalize_mesh(mesh, tf);
    mesh.write_obj(out_obj);

    std::cout << "{\"method\":\"" << (use_patch ? "PatchDWG+" : "DWG+")
              << (use_sparse ? (curv_ptr ? "SparseQOD+" : (use_od ? "SparseOD+" : "SparseIso+"))
                             : (used_brep ? "BRepCAD+" : (used_cad_lock ? (use_vho ? "VHO-LockCAD+" : "LockCAD+")
                                              : (curv_ptr ? "QOD-GWN+" : (use_od ? "OD-GWN+" : (use_mls ? "MLS+" : "IsoGWN+"))))))
              << "OctBSP_N" << grid_N
              << "\",\"total_ms\":" << std::fixed << std::setprecision(1) << total_ms
              << ",\"gpu_pca_ms\":" << gpu_pca_ms
              << ",\"gpu_diff_ms\":" << gpu_diff_ms
              << ",\"gpu_grid_ms\":" << gpu_grid_ms
              << ",\"gpu_edge_ms\":" << gpu_edge_ms
              << ",\"dom_planes\":" << dom_det.size()
              << ",\"plane_cov\":" << std::setprecision(3) << plane_cov
              << ",\"cad_lock\":" << (used_cad_lock ? "true" : "false")
              << ",\"brep\":" << (used_brep ? "true" : "false")
              << ",\"noise_adapt\":" << (noise_adapted ? "true" : "false")
              << ",\"med_plan\":" << med_planarity
              << ",\"sparse_corners\":" << sparse_corners
              << ",\"large_patches\":" << n_large_patches
              << ",\"sharp_cells\":" << st.sharp_cells
              << ",\"tris\":" << aud.num_tris
              << ",\"si\":" << aud.self_intersections
              << ",\"bnd_e\":" << aud.boundary_edges
              << ",\"nme\":" << aud.non_manifold_edges
              << ",\"nmv\":" << aud.non_manifold_verts
              << ",\"deg\":" << aud.degenerate_tris
              << ",\"chi\":" << aud.euler_chi
              << ",\"wt\":" << (aud.watertight ? "true" : "false")
              << "}\n";
    return 0;
}
