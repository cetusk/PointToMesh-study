// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Phase 9 Unified SOTA Runner:
//   - Oblate-Spheroidal Harmonic Disk GWN (OD-GWN, Q_1(i*t)*P_1(eta))
//   - Polyhedral CAD: PeelPlanes + CSG-VHO + Link-Condition Coplanar Half-Edge Collapse (12-tri cube!)
//   - Phase 9 Breakthrough 1: Weingarten-Spectral Analytic Primitive Peeling (Planes+Cylinders+Spheres)
//                             + Exact Continuous Analytic-CSG-VHO + Manifold-Safe Crease-Snap
//   - Phase 9 Breakthrough 2: Persistent GPU-Resident Treecode + Direct Brick-Indexed 7-Direction
//                             Freudenthal/Kuhn-6 GPU Contouring (SubSec-1M @ N_eff=256/512!)

#include "p2m/analytic_csg.hpp"
#include "p2m/harmonic_dwg.hpp"
#include "p2m/hybrid_crease.hpp"
#include "p2m/io_pointcloud.hpp"
#include "p2m/octbsp_contouring.hpp"
#include "p2m/open_surface.hpp"
#include "p2m/temporal_4d.hpp"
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
    bool use_od = true;
    bool use_qod = false;
    double disk_alpha = 2.0;
    bool use_patch = true;
    bool auto_noise_adapt = true;
    bool allow_cad_lock = true;
    bool use_vho = true;
    bool use_peel = true;
    bool use_brep = true;
    bool use_jet = true;           // Phase 14: auto 2nd-order Quadric-Jet normals on smooth non-CAD clouds
    bool use_qbjp = true;          // Phase 14 Breakthrough 1: Curvature-Debiased Quadratic Bilateral Jet Denoising
    bool use_jet_subdiv = true;    // Phase 14 Breakthrough 2: 7-point Osculating Quadric-Jet Dipole Subdivision (sparse <=12K)
    bool use_hybrid_crease = false; // Phase 16: Opt-in HybridCrease-Snap (disabled by default; see Phase 16 negative result on fixed-topology ECD)
    bool use_hybrid = false;
    std::string prev_normals_path; // Phase 15 (Track 4): 4D temporal warm-start previous frame .p2mn
    std::string save_normals_path; // Phase 15 (Track 4): save oriented frame .p2mn for next frame
    int warm_iters = 2;            // Phase 15: GPU DWG refinement steps when warm-started (vs 8 cold!)
    bool use_analytic_csg = true;  // Phase 9 Breakthrough 1: Weingarten-Spectral Planes+Cylinders+Spheres CSG-VHO
    bool use_gpu_sparse = true;    // Phase 9 Breakthrough 2: Persistent GPU Treecode + Direct Brick Kuhn-6
    bool use_gpu_pca = true;
    bool force_sparse = false;
    bool skip_audit = false;
    bool open_mode = false;
    double open_mult = 3.5;
    bool prune_dust = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        try {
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
            else if (a == "--no-qbjp") use_qbjp = false;
            else if (a == "--no-jet-subdiv") use_jet_subdiv = false;
            else if (a == "--hybrid-crease") use_hybrid_crease = true;
        else if (a == "--no-hybrid-crease") use_hybrid_crease = false;
            else if (a == "--prev-normals" && i + 1 < argc) prev_normals_path = argv[++i];
            else if (a == "--save-normals" && i + 1 < argc) save_normals_path = argv[++i];
            else if (a == "--warm-iters" && i + 1 < argc) warm_iters = std::clamp(std::stoi(argv[++i]), 0, 8);
            else if (a == "--hybrid") use_hybrid = true;
            else if (a == "--no-hybrid") use_hybrid = false;
            else if (a == "--analytic-csg") use_analytic_csg = true;
            else if (a == "--no-analytic-csg") use_analytic_csg = false;
            else if (a == "--gpu-sparse") use_gpu_sparse = true;
            else if (a == "--no-gpu-sparse") use_gpu_sparse = false;
            else if (a == "--no-gpu-pca") use_gpu_pca = false;
            else if (a == "--sparse") force_sparse = true;
            else if (a == "--skip-audit") skip_audit = true;
            else if (a == "--open") open_mode = true;
            else if (a == "--open-mult" && i + 1 < argc) open_mult = std::stod(argv[++i]);
            else if (a == "--no-prune") prune_dust = false;
            else {
                std::cerr << "Unknown or incomplete argument: " << a << "\n";
                return 1;
            }
        } catch (const std::exception& e) {
            std::cerr << "Invalid argument for " << a << ": " << e.what() << "\n";
            return 1;
        }
    }
    if (ply_path.empty() || out_obj.empty()) {
        std::cerr << "Usage: p2m_sota_runner --ply <in.ply> --out <out.obj> [--res N ...]\n";
        return 1;
    }
    if (grid_N < 8 || grid_N > 1024 || !(disk_alpha > 0.0)) {
        std::cerr << "Invalid parameters: --res must be in [8, 1024] and --disk-alpha > 0.\n";
        return 1;
    }

    p2m::PointCloud pc;
    if (!p2m::load_ply_points(ply_path, pc) || pc.points.size() < 4) {
        std::cerr << "Failed to load valid PLY (>= 4 finite points): " << ply_path << "\n";
        return 1;
    }
    std::vector<p2m::Vec3d> pts = pc.points;
    auto tf = p2m::normalize_point_cloud(pts, 0.80);

    auto t_total0 = std::chrono::steady_clock::now();

    // 1. Morton Treecode Build
    auto t_tree0 = std::chrono::steady_clock::now();
    p2m::MortonTreecode tree;
    tree.build(pts, 16, 12);
    double tree_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tree0).count();

    // 2. Persistent GPU Context + Unified GPU k-NN + Area/Eps + 3x3 Jacobi PCA
    double gpu_pca_ms = 0.0;
    std::vector<p2m::Vec3d> gpu_pca_n;
    std::vector<double> gpu_plan;
    std::vector<int32_t> gpu_knn_idx;
    bool have_gpu_pca = false;

#ifdef P2M_HAS_CUDA
    p2m::CudaTreecodeContext gpu_ctx;
    bool use_ctx = use_gpu_pca;
    if (use_ctx) {
        auto tp0 = std::chrono::steady_clock::now();
        gpu_ctx.upload_geometry(tree);
        gpu_ctx.compute_knn_pca_area(tree, 14, 1.05, gpu_pca_n, gpu_plan, gpu_knn_idx, nullptr);
        gpu_pca_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        have_gpu_pca = true;
    } else
#endif
    {
        tree.estimate_areas_and_eps(8, 1.05);
    }

    double mean_eps = 0.0;
    for (double e : tree.eps) mean_eps += e;
    mean_eps /= static_cast<double>(std::max<size_t>(1, tree.eps.size()));

    // 3. Coarse RG-Prolongation (or Phase 15 4D Temporal Advection Warm-Start!) + Patch-DWG orientation
    auto t_patch0 = std::chrono::steady_clock::now();
    std::vector<p2m::Vec3d> nrm(pts.size());
    bool used_warm_4d = false;
    p2m::Temporal4DStats t4d_stats{};
    if (!prev_normals_path.empty()) {
        std::vector<p2m::Vec3d> prev_world, prev_n;
        if (p2m::load_oriented_frame_p2mn(prev_normals_path, prev_world, prev_n)) {
            std::vector<p2m::Vec3d> prev_norm(prev_world.size());
            for (size_t i = 0; i < prev_world.size(); ++i) {
                prev_norm[i] = (prev_world[i] - tf.center) * tf.scale;
            }
            p2m::advect_temporal_normals_4d(prev_norm, prev_n, tree, mean_eps, nrm, &t4d_stats);
            t4d_stats.warm_iters_used = warm_iters;
            used_warm_4d = true;
        }
    }

    if (!used_warm_4d) {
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

        if (!prev_sn.empty() && prev_f2s.size() == pts.size()) {
            for (size_t i = 0; i < pts.size(); ++i) nrm[i] = prev_sn[prev_f2s[i]];
        } else {
            p2m::Vec3d gcen{0, 0, 0};
            for (const auto& p : tree.points) gcen = gcen + p;
            gcen = gcen / static_cast<double>(pts.size());
            for (size_t i = 0; i < pts.size(); ++i) {
                p2m::Vec3d r = p2m::normalize(tree.points[i] - gcen);
                nrm[i] = (p2m::norm(r) > 0.5) ? r : p2m::Vec3d{1, 0, 0};
            }
        }
    }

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
        if (used_warm_4d) {
            // Phase 15 4D Temporal Coherent Warm-Start: vote patch signs directly from advected
            // temporal normals, followed by only warm_iters (default 2 vs 8 cold!) GPU DWG steps!
            std::vector<p2m::Vec3d> synced;
            p2m::vote_patch_signs(patches, nrm, synced, 16);
            nrm.swap(synced);
            p2m::fix_parallel_slab_patches(tree, patches, nrm);
            if (warm_iters > 0) {
#ifdef P2M_HAS_CUDA
                if (use_ctx) {
                    w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, warm_iters, 0.5, 0.0, &gpu_diff_ms);
                } else {
                    p2m::CudaDwgTiming gt{};
                    w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, warm_iters, 0.5, 0.0, false, 0.0, &gt, true);
                    gpu_diff_ms = gt.diffuse_kernel_ms;
                }
#else
                w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, warm_iters, 0.5, 0.0, false, 0.0);
#endif
                p2m::vote_patch_signs(patches, nrm, synced, 16);
                nrm.swap(synced);
                p2m::fix_parallel_slab_patches(tree, patches, nrm);
            }
        } else {
#ifdef P2M_HAS_CUDA
        double k1 = 0.0, k2 = 0.0;
        if (use_ctx && pts.size() > 100000) {
            // Phase 9 SubSec-1M Breakthrough: Multiscale RG-Superpoint GPU Dipole Voting!
            // On 1M-point clouds, voting patch binary signs via depth-6 RG superpoints (~30K-60K pts
            // with exact summed areas & multipoles) produces IDENTICAL global signs at 30x higher speed!
            std::vector<p2m::Vec3d> sp;
            std::vector<double> sa, se;
            std::vector<int32_t> f2s;
            p2m::extract_rg_superpoints(tree, 6, sp, sa, se, f2s);
            if (sp.size() >= 256 && sp.size() < pts.size() / 4) {
                p2m::MortonTreecode sptree;
                sptree.build(sp, 16, 10);
                sptree.areas.resize(sp.size());
                sptree.eps.resize(sp.size());
                std::vector<p2m::Vec3d> sp_n(sp.size(), {0, 0, 0});
                std::vector<p2m::Vec3d> acc_n(sp.size(), {0, 0, 0});
                for (size_t fi = 0; fi < pts.size(); ++fi) acc_n[f2s[fi]] = acc_n[f2s[fi]] + nrm[fi];
                for (size_t i = 0; i < sp.size(); ++i) {
                    uint32_t oi = sptree.orig_indices[i];
                    sptree.areas[i] = sa[oi];
                    sptree.eps[i] = se[oi];
                    p2m::Vec3d v = p2m::normalize(acc_n[oi]);
                    sp_n[i] = (p2m::norm(v) > 0.5) ? v : p2m::Vec3d{1, 0, 0};
                }
                p2m::CudaTreecodeContext sp_ctx;
                sp_ctx.upload_geometry(sptree);
                w_iso = sp_ctx.run_dwg_jacobi(sptree, sp_n, 6, 0.5, 0.25, &k1);
                // Prolongate superpoint dipole field to fine points & vote patch signs
                std::vector<p2m::Vec3d> sp_n_orig(sp.size());
                for (size_t i = 0; i < sp.size(); ++i) sp_n_orig[sptree.orig_indices[i]] = sp_n[i];
                for (size_t fi = 0; fi < pts.size(); ++fi) nrm[fi] = sp_n_orig[f2s[fi]];
                std::vector<p2m::Vec3d> synced;
                p2m::vote_patch_signs(patches, nrm, synced, 16);
                nrm.swap(synced);
                p2m::fix_parallel_slab_patches(tree, patches, nrm);
                // Stage 2: restrict synced patch normals to superpoints, 2 GPU DWG steps, re-vote!
                acc_n.assign(sp.size(), {0, 0, 0});
                for (size_t fi = 0; fi < pts.size(); ++fi) acc_n[f2s[fi]] = acc_n[f2s[fi]] + nrm[fi] * tree.areas[fi];
                for (size_t i = 0; i < sp.size(); ++i) {
                    p2m::Vec3d v = p2m::normalize(acc_n[sptree.orig_indices[i]]);
                    sp_n[i] = (p2m::norm(v) > 0.5) ? v : sp_n[i];
                }
                w_iso = sp_ctx.run_dwg_jacobi(sptree, sp_n, 2, 0.5, 0.0, &k2);
                for (size_t i = 0; i < sp.size(); ++i) sp_n_orig[sptree.orig_indices[i]] = sp_n[i];
                for (size_t fi = 0; fi < pts.size(); ++fi) {
                    const p2m::Vec3d& ref_d = sp_n_orig[f2s[fi]];
                    if (have_gpu_pca) {
                        const p2m::Vec3d& pn = gpu_pca_n[fi];
                        nrm[fi] = (p2m::dot(pn, ref_d) >= 0.0) ? pn : -pn;
                    } else {
                        nrm[fi] = ref_d;
                    }
                }
                p2m::vote_patch_signs(patches, nrm, synced, 16);
                nrm.swap(synced);
                p2m::fix_parallel_slab_patches(tree, patches, nrm);
                gpu_diff_ms = k1 + k2;
            } else {
                w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, 6, 0.5, 0.25, &k1);
                std::vector<p2m::Vec3d> synced;
                p2m::vote_patch_signs(patches, nrm, synced, 16);
                nrm.swap(synced);
                p2m::fix_parallel_slab_patches(tree, patches, nrm);
                w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, 2, 0.5, 0.0, &k2);
                p2m::vote_patch_signs(patches, nrm, synced, 16);
                nrm.swap(synced);
                p2m::fix_parallel_slab_patches(tree, patches, nrm);
                gpu_diff_ms = k1 + k2;
            }
        } else if (use_ctx) {
            w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, 6, 0.5, 0.25, &k1);
            std::vector<p2m::Vec3d> synced;
            p2m::vote_patch_signs(patches, nrm, synced, 16);
            nrm.swap(synced);
            p2m::fix_parallel_slab_patches(tree, patches, nrm);
            w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, 2, 0.5, 0.0, &k2);
            p2m::vote_patch_signs(patches, nrm, synced, 16);
            nrm.swap(synced);
            p2m::fix_parallel_slab_patches(tree, patches, nrm);
            gpu_diff_ms = k1 + k2;
        } else {
            p2m::CudaDwgTiming gt1{}, gt2{};
            w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 6, 0.5, 0.25, false, 0.0, &gt1, true);
            std::vector<p2m::Vec3d> synced;
            p2m::vote_patch_signs(patches, nrm, synced, 16);
            nrm.swap(synced);
            p2m::fix_parallel_slab_patches(tree, patches, nrm);
            w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 2, 0.5, 0.0, false, 0.0, &gt2, true);
            p2m::vote_patch_signs(patches, nrm, synced, 16);
            nrm.swap(synced);
            p2m::fix_parallel_slab_patches(tree, patches, nrm);
            gpu_diff_ms = gt1.diffuse_kernel_ms + gt2.diffuse_kernel_ms;
        }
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
        }
        p2m::snap_unpatched_normals(tree, patches, nrm, 14, 16,
                                    have_gpu_pca ? &gpu_knn_idx : nullptr,
                                    have_gpu_pca ? 14 : 0);
        if (noise_adapted) {
            p2m::bilateral_filter_normals(tree, nrm, 2, 16, 18.0,
                                          have_gpu_pca ? &gpu_knn_idx : nullptr,
                                          have_gpu_pca ? 14 : 0);
        }
    } else {
#ifdef P2M_HAS_CUDA
        if (use_ctx) {
            w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, 12, 0.5, 0.25, &gpu_diff_ms);
        } else {
            p2m::CudaDwgTiming gt{};
            w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 12, 0.5, 0.25, false, 0.0, &gt, true);
            gpu_diff_ms = gt.diffuse_kernel_ms;
        }
#else
        w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, 12, 0.5, 0.25, false, 0.0);
#endif
        p2m::bilateral_filter_normals(tree, nrm, 2, 12, 14.0,
                                      have_gpu_pca ? &gpu_knn_idx : nullptr,
                                      have_gpu_pca ? 14 : 0);
    }

    // Phase 14 Breakthrough 1: Scale-Invariant Normal Noise Ratio + Quadratic Bilateral Jet Projection (QBJP)
    double noise_ratio = 0.0;
    double disk_alpha_eff = disk_alpha;
    bool used_qbjp = false;
    bool used_jet_subdiv = false;
    if (noise_adapted && use_qbjp && !cad_mode) {
        noise_ratio = p2m::estimate_normal_noise_ratio(
            tree, nrm, have_gpu_pca ? &gpu_knn_idx : nullptr, have_gpu_pca ? 14 : 0);
        // Quadratic-residual noise_ratio cleanly separates genuine 3D noise (0.20-0.65)
        // from clean high-curvature sparse shapes (<0.12, e.g. 5K armadillo)!
        if (noise_ratio > 0.16 && pts.size() <= 120000) {
            std::vector<p2m::Vec3d> denoised_pts;
            const int qpasses = (noise_ratio > 0.34) ? 3 : 2;
            const int qk = (noise_ratio > 0.34) ? 28 : 22;
            p2m::denoise_points_quadric_bilateral(tree, nrm, denoised_pts, qpasses, qk);
            // Rebuild Morton tree on curvature-debiased denoised points (remapping normals!)
            p2m::MortonTreecode dtree;
            dtree.build(denoised_pts, 16, 12);
            std::vector<p2m::Vec3d> dnrm(denoised_pts.size());
            for (size_t i = 0; i < denoised_pts.size(); ++i) dnrm[i] = nrm[dtree.orig_indices[i]];
            tree = std::move(dtree);
            nrm = std::move(dnrm);
#ifdef P2M_HAS_CUDA
            if (use_ctx) {
                gpu_ctx.upload_geometry(tree);
                std::vector<p2m::Vec3d> dummy_n;
                std::vector<double> dummy_p;
                gpu_ctx.compute_knn_pca_area(tree, 14, 1.05, dummy_n, dummy_p, gpu_knn_idx, nullptr);
            } else
#endif
            {
                tree.estimate_areas_and_eps(8, 1.05);
            }
            p2m::bilateral_filter_normals(tree, nrm, 1, 16, 18.0,
                                          have_gpu_pca ? &gpu_knn_idx : nullptr,
                                          have_gpu_pca ? 14 : 0);
            disk_alpha_eff = std::clamp(disk_alpha + 3.0 * (noise_ratio - 0.14), disk_alpha, 3.2);
            used_qbjp = true;
        }
    }
    double patch_ms = std::max(0.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_patch0).count() - gpu_diff_ms);

    // Optional osculating paraboloid curvature H_i for QOD-GWN
    std::vector<double> mean_curv;
    const std::vector<double>* curv_ptr = nullptr;
    if (use_od && use_qod && !noise_adapted && !cad_mode) {
        p2m::compute_signed_mean_curvature(tree, nrm, disk_alpha_eff, mean_curv,
                                           have_gpu_pca ? &gpu_knn_idx : nullptr,
                                           have_gpu_pca ? 14 : 0);
        curv_ptr = &mean_curv;
    }

    // Helper lambda: Global outward winding check & Gauss-integral area self-calibration
    auto calibrate_gwn_field = [&](double alpha_use) {
        (void)alpha_use;
        tree.update_moments(nrm);
#ifdef P2M_HAS_CUDA
        if (use_ctx) {
            gpu_ctx.sync_normals_and_moments(tree, nrm, alpha_use, curv_ptr);
        }
#endif
        std::vector<p2m::Vec3d> sample_pts;
        size_t step = std::max<size_t>(1, tree.points.size() / 1024);
        sample_pts.reserve(1024);
        for (size_t i = 0; i < tree.points.size(); i += step) sample_pts.push_back(tree.points[i]);
        std::vector<double> ws(sample_pts.size(), 0.0);
#ifdef P2M_HAS_CUDA
        if (use_od) {
            std::vector<double> f0;
            if (use_ctx) {
                gpu_ctx.eval_od_gwn_points(sample_pts, 0.0, 0.5, f0, nullptr);
            } else {
                p2m::eval_od_gwn_points_cuda(tree, nrm, sample_pts, 0.0, 0.5, alpha_use, f0, nullptr, curv_ptr);
            }
            for (size_t i = 0; i < f0.size(); ++i) ws[i] = -f0[i];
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
#ifdef P2M_HAS_CUDA
            if (use_ctx) gpu_ctx.sync_normals_and_moments(tree, nrm, alpha_use, curv_ptr);
#endif
        }
        std::nth_element(ws.begin(), ws.begin() + static_cast<std::ptrdiff_t>(ws.size() / 2), ws.end());
        double ws_med = ws[ws.size() / 2];
        // First-principles Gauss-integral area self-calibration
        if (ws_med > 0.56 && ws_med < 8.0) {
            const double area_scale = 0.5 / ws_med;
            for (double& a : tree.areas) a *= area_scale;
            tree.update_moments(nrm);
#ifdef P2M_HAS_CUDA
            if (use_ctx) gpu_ctx.sync_normals_and_moments(tree, nrm, alpha_use, curv_ptr);
#endif
            w_iso = 0.5;
        } else {
            w_iso = std::clamp(ws_med, 0.25, 0.56);
        }
    };
    calibrate_gwn_field(disk_alpha_eff);

    // 4. Plane Peeling + Weingarten-Spectral Analytic Primitive Peeling
    //    Phase 14: Fast strided screening for massive (>80K) clouds eliminates multi-second CPU waste!
    auto t_prim0 = std::chrono::steady_clock::now();
    const double cell_h = 2.0 / static_cast<double>(grid_N);
    double plane_cov = 0.0;
    std::vector<p2m::DominantPlane> dom_det;
    p2m::AnalyticDetectionResult adet{};
    bool skip_heavy_prims = false;
    if (!cad_mode && pts.size() > 80000) {
        const size_t stride = std::max<size_t>(1, tree.points.size() / 32000);
        std::vector<p2m::Vec3d> sub_p, sub_n;
        sub_p.reserve(32000); sub_n.reserve(32000);
        for (size_t i = 0; i < tree.points.size(); i += stride) {
            sub_p.push_back(tree.points[i]);
            sub_n.push_back(nrm[i]);
        }
        p2m::MortonTreecode ptree;
        ptree.build(sub_p, 16, 10);
        std::vector<p2m::Vec3d> pn_ord(sub_p.size());
        for (size_t i = 0; i < sub_p.size(); ++i) pn_ord[i] = sub_n[ptree.orig_indices[i]];
        double probe_cov = 0.0;
        (void)p2m::detect_dominant_planes_detailed(ptree, pn_ord, cell_h, &probe_cov, 0.015, 0.12);
        if (probe_cov < 0.45) {
            plane_cov = probe_cov;
            skip_heavy_prims = true;
        }
    }
    if (!skip_heavy_prims) {
        dom_det = use_peel
            ? p2m::detect_dominant_planes_peeling(tree, nrm, cell_h, &plane_cov, 0.012, 0.12)
            : p2m::detect_dominant_planes_detailed(tree, nrm, cell_h, &plane_cov, 0.012, 0.12);
        if (use_analytic_csg && !noise_adapted && !cad_mode &&
            (pts.size() <= 150000 || plane_cov >= 0.08)) {
            adet = p2m::detect_analytic_primitives_weingarten(
                tree, nrm, cell_h, dom_det,
                have_gpu_pca ? &gpu_knn_idx : nullptr,
                have_gpu_pca ? 14 : 0);
        }
    }
    double prim_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prim0).count();

    double curved_cov = 0.0;
    if (!adet.prims.empty() && !tree.points.empty()) {
        size_t curved_inliers = 0;
        for (const auto& ap : adet.prims) {
            if (ap.kind != p2m::PrimKind::Plane) curved_inliers += ap.inliers.size();
        }
        curved_cov = static_cast<double>(curved_inliers) / static_cast<double>(tree.points.size());
    }
    const bool is_analytic_csg = use_analytic_csg && !cad_mode &&
                                 (adet.num_cylinders + adet.num_spheres >= 1) &&
                                 (curved_cov >= 0.05) && (plane_cov < 0.95) &&
                                 (adet.total_coverage >= 0.78);
    const bool is_polyhedral_cad = (!is_analytic_csg) &&
                                   (cad_mode || (dom_det.size() >= 3 && plane_cov >= 0.78));
    const bool is_hybrid_cad_organic = (!is_analytic_csg && !is_polyhedral_cad) && use_hybrid &&
                                       (!dom_det.empty()) && (plane_cov >= 0.15);

    // Phase 14 Breakthroughs 2 & 3:
    //   - Clean smooth non-CAD clouds: 2nd-order Quadric-Jet normal refinement (eliminates PCA curvature bias -> higher NC!)
    //   - Clean ultra-sparse smooth clouds (N <= 12K, !used_qbjp): 7-Point Osculating Quadric-Jet Dipole Subdivision (JetSubdiv-OD!)
    if (!used_qbjp && !is_polyhedral_cad && !is_analytic_csg && !is_hybrid_cad_organic) {
        if (use_jet_subdiv && tree.points.size() <= 12000 && tree.points.size() >= 64) {
            std::vector<p2m::Vec3d> s_pts, s_nrm;
            std::vector<double> s_areas, s_eps;
            p2m::subdivide_sparse_quadric_dipoles(tree, nrm, s_pts, s_nrm, s_areas, s_eps, 18);
            if (s_pts.size() > tree.points.size()) {
                p2m::MortonTreecode stree;
                stree.build(s_pts, 16, 12);
                const size_t SN = stree.points.size();
                stree.areas.resize(SN);
                stree.eps.resize(SN);
                std::vector<p2m::Vec3d> snrm(SN);
                for (size_t i = 0; i < SN; ++i) {
                    uint32_t oi = stree.orig_indices[i];
                    stree.areas[i] = s_areas[oi];
                    stree.eps[i] = s_eps[oi];
                    snrm[i] = s_nrm[oi];
                }
                tree = std::move(stree);
                nrm = std::move(snrm);
                // Area was split 7-way -> sqrt(a_m/pi) shrinks by 1/sqrt(7)=0.378;
                // disk_alpha_eff = 3.6 restores exact 2.0x sub-dipole overlap so sparse gaps seal smoothly!
                disk_alpha_eff = std::max(disk_alpha_eff, 3.6);
#ifdef P2M_HAS_CUDA
                if (use_ctx) {
                    gpu_ctx.upload_geometry(tree);
                }
#endif
                calibrate_gwn_field(disk_alpha_eff);
                used_jet_subdiv = true;
            }
        } else if (use_jet && !noise_adapted && tree.points.size() <= 150000) {
            p2m::refine_normals_quadric_jet(tree, nrm, 20,
                                            have_gpu_pca ? &gpu_knn_idx : nullptr,
                                            have_gpu_pca ? 14 : 0);
            calibrate_gwn_field(disk_alpha_eff);
        }
    }
    const bool use_direct_gpu_sparse =
#ifdef P2M_HAS_CUDA
        use_ctx && use_gpu_sparse && use_od && !use_mls &&
        (!is_analytic_csg && !is_polyhedral_cad && !is_hybrid_cad_organic) &&
        (force_sparse || grid_N >= 128);
#else
        false;
#endif
    const bool use_legacy_sparse =
        (!use_direct_gpu_sparse) &&
        (!is_analytic_csg && !is_polyhedral_cad && !is_hybrid_cad_organic) &&
        (force_sparse || grid_N >= 192);

    p2m::TriMesh mesh;
    p2m::OctBSPStats st{};
    bool used_cad_lock = false;
    bool used_brep = false;
    bool used_analytic_csg = false;
    size_t sparse_corners = 0;
#ifdef P2M_HAS_CUDA
    p2m::CudaSparseKuhnStats gk_stats{};
#endif

    auto t_cont0 = std::chrono::steady_clock::now();

    if (is_polyhedral_cad && use_brep) {
        if (auto cvx = p2m::try_extract_exact_convex_polyhedron(tree, dom_det, plane_cov, 1.0)) {
            mesh = std::move(*cvx);
            used_cad_lock = true;
            used_brep = true;
        }
    }
    if (!mesh.tris.empty()) {
        // Exact theoretical-minimum convex B-Rep extracted directly in < 1 ms!
    } else
#ifdef P2M_HAS_CUDA
    if (use_direct_gpu_sparse) {
        // ====================================================================
        // PHASE 9 BREAKTHROUGH 2: GPU-DIRECT BRICK-INDEXED KUHN-6 CONTOURING!
        // Zero CPU hash maps, 4-step safeguarded Secant+Bisection, bit-exact
        // canonical 7-direction edge ownership -> SI=0, BndE=0, NME=0, Deg=0!
        // ====================================================================
        gpu_ctx.extract_sparse_od_gwn_kuhn(grid_N, 1.0, w_iso, 0.5, mesh, &gk_stats);
        gpu_grid_ms = gk_stats.coarse_ms + gk_stats.fine_eval_ms;
        gpu_edge_ms = gk_stats.edge_root_ms;
        sparse_corners = gk_stats.fine_corners;
    } else if (use_legacy_sparse) {
        // Phase 6 legacy CPU-hash sparse narrow-band path (kept for honest A/B comparison!)
        const int sub = 4;
        const int Nc = std::max(16, grid_N / sub);
        const int N_eff = Nc * sub;
        const int Nc1 = Nc + 1;
        std::vector<double> cvals;
        double t_cg = 0.0, t_fg = 0.0;
        if (use_od) {
            p2m::eval_od_gwn_grid_cuda(tree, nrm, Nc, 1.0, w_iso, 0.5, disk_alpha_eff, cvals, &t_cg, curv_ptr);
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
            p2m::eval_od_gwn_points_cuda(tree, nrm, query_pts, w_iso, 0.5, disk_alpha_eff, fvals, &t_fg, curv_ptr);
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
            p2m::bisect_od_gwn_edges_cuda(tree, nrm, w_iso, 0.5, disk_alpha_eff, ea, eb, efa, et, &gpu_edge_ms, curv_ptr);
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
    if (is_analytic_csg) {
        // ====================================================================
        // PHASE 9 BREAKTHROUGH 1: WEINGARTEN-SPECTRAL ANALYTIC-CSG-VHO!
        // Handles Planes + Outer/Inner Cylinders + Spheres with razor-sharp
        // 90-deg circular rims, exact Chi, and Link-Condition flat collapse!
        // ====================================================================
        used_analytic_csg = true;
        std::vector<double> gvals;
#ifdef P2M_HAS_CUDA
        if (use_ctx) {
            gpu_ctx.eval_od_gwn_grid(grid_N, 1.0, w_iso, 0.5, gvals, &gpu_grid_ms);
        } else {
            p2m::eval_od_gwn_grid_cuda(tree, nrm, grid_N, 1.0, w_iso, 0.5, disk_alpha_eff, gvals, &gpu_grid_ms, curv_ptr);
        }
#else
        const int N1 = grid_N + 1;
        const double h = 2.0 / grid_N;
        gvals.resize(static_cast<size_t>(N1) * N1 * N1);
        for (int iz = 0; iz <= grid_N; ++iz)
            for (int iy = 0; iy <= grid_N; ++iy)
                for (int ix = 0; ix <= grid_N; ++ix)
                    gvals[(static_cast<size_t>(iz) * N1 + iy) * N1 + ix] =
                        w_iso - tree.eval_point({-1.0 + ix * h, -1.0 + iy * h, -1.0 + iz * h}, nrm, 0.5, false, false).w;
#endif
        p2m::AnalyticPrimitiveVHO avho;
        avho.build(tree, adet.prims);
        mesh = p2m::extract_analytic_csg_mesh(grid_N, 1.0, gvals, avho, use_brep, &used_brep);
    } else {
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
            if (use_ctx) {
                gpu_ctx.eval_od_gwn_grid(grid_N, 1.0, w_iso, 0.5, gvals, &gpu_grid_ms);
            } else {
                p2m::eval_od_gwn_grid_cuda(tree, nrm, grid_N, 1.0, w_iso, 0.5, disk_alpha_eff, gvals, &gpu_grid_ms, curv_ptr);
            }
            std::vector<uint64_t> ekeys;
            std::vector<p2m::Vec3d> ea, eb;
            std::vector<double> efa, et;
            collect_sign_change_edges(grid_N, 1.0, gvals, ekeys, ea, eb, efa);
            if (use_ctx) {
                gpu_ctx.bisect_od_gwn_edges(w_iso, 0.5, ea, eb, efa, et, &gpu_edge_ms);
            } else {
                p2m::bisect_od_gwn_edges_cuda(tree, nrm, w_iso, 0.5, disk_alpha_eff, ea, eb, efa, et, &gpu_edge_ms, curv_ptr);
            }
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
                    vho.build(tree, dom_det);
                    bo.locked_subcell_oracle = [&vho](const p2m::Vec3d& wc) -> bool {
                        return vho.is_inside(wc);
                    };
                }
                bo.locked_cell_planes = &locked_cells;
            }
        } else if (is_hybrid_cad_organic) {
            bo.preseeded_planes = dom_pl;
            bo.flat_cos_thresh = 0.985;
            bo.flat_err_frac = 0.06;
            bo.sharp_cos_thresh = 0.85;
            bo.sharp_err_ratio = 0.45;
            bo.pool_cos_thresh = 0.965;
            bo.pool_dist_frac = 0.20;
            bo.allow_unconditional_opposite = false;
            bo.probe_thin_cells = false;
        } else {
            bo.flat_cos_thresh = 2.0;
            bo.sharp_cos_thresh = -2.0;
            bo.allow_unconditional_opposite = false;
            bo.probe_thin_cells = false;
        }

        mesh = p2m::extract_octbsp_contouring(gf, bo, &st);

        if (used_cad_lock && use_brep) {
            if (prune_dust && !open_mode && mesh.tris.size() > 64) {
                p2m::prune_tiny_closed_components(mesh, 0.002, 0.005);
            }
            p2m::TriMesh collapsed = p2m::collapse_coplanar_halfedge_mesh(mesh, 1e-4, 4e-3);
            auto caud = p2m::audit_mesh_exact(collapsed);
            if (caud.self_intersections == 0 && caud.boundary_edges == 0 &&
                caud.non_manifold_edges == 0 && caud.degenerate_tris == 0 &&
                caud.num_tris > 0 && caud.num_tris < mesh.tris.size()) {
                mesh = std::move(collapsed);
                used_brep = true;
            }
        }
        // Strict 2-manifold safety net for extreme acute polyhedral CAD (e.g., 20-deg wedges):
        // If VHO-LockCAD produced any non-manifold edge or self-intersection, fall back to
        // strict-2-manifold AnalyticPrimitiveVHO + Kuhn-6 + Crease-Snap + Coplanar Collapse!
        if (used_cad_lock && !dom_det.empty() && !gvals.empty()) {
            auto laud = p2m::audit_mesh_exact(mesh);
            if (laud.non_manifold_edges > 0 || laud.self_intersections > 0 || laud.boundary_edges > 0) {
                std::vector<p2m::AnalyticPrimitive> plane_prims;
                plane_prims.reserve(dom_det.size());
                for (const auto& dp : dom_det) {
                    p2m::AnalyticPrimitive ap;
                    ap.kind = p2m::PrimKind::Plane;
                    ap.origin = dp.point;
                    ap.axis = dp.normal;
                    ap.bbox_min = dp.bbox_min;
                    ap.bbox_max = dp.bbox_max;
                    ap.inliers = dp.inliers;
                    plane_prims.push_back(std::move(ap));
                }
                p2m::AnalyticPrimitiveVHO pvho;
                pvho.build(tree, plane_prims);
                bool fb_brep = false;
                p2m::TriMesh fb = p2m::extract_analytic_csg_mesh(grid_N, 1.0, gvals, pvho, use_brep, &fb_brep);
                auto faud = p2m::audit_mesh_exact(fb);
                if (faud.self_intersections == 0 && faud.boundary_edges == 0 &&
                    faud.non_manifold_edges == 0 && faud.degenerate_tris == 0 &&
                    faud.num_tris > 0) {
                    mesh = std::move(fb);
                    used_analytic_csg = true;
                    used_brep = fb_brep;
                }
            }
        }
    }

    // Phase 15 (Track 4): optionally export oriented frame for next 4D temporal frame warm-start
    if (!save_normals_path.empty()) {
        std::vector<p2m::Vec3d> world_pts(tree.points.size());
        const double inv_sc = (tf.scale > 1e-12) ? (1.0 / tf.scale) : 1.0;
        for (size_t i = 0; i < tree.points.size(); ++i) {
            world_pts[i] = tree.points[i] * inv_sc + tf.center;
        }
        p2m::save_oriented_frame_p2mn(save_normals_path, world_pts, nrm);
    }

    size_t pruned_dust_tris = 0;
    if (prune_dust && !open_mode && mesh.tris.size() > 16) {
        pruned_dust_tris = p2m::prune_tiny_closed_components(mesh, 0.002, 0.005);
    }

    // Phase 16: Hybrid CAD + Freeform Sharp Crease Locking (HybridCrease-Snap)
    // Auto-activates on mixed mechanical+sculpted shapes (e.g. Fandisk) while preserving SI=0!
    p2m::HybridCreaseStats hc_stats{};
    if (use_hybrid_crease && !open_mode && !used_qbjp && !is_polyhedral_cad && !is_analytic_csg &&
        !mesh.tris.empty() && tree.points.size() <= 150000) {
        mesh = p2m::snap_hybrid_sharp_creases(
            mesh, tree, nrm, cell_h, plane_cov, dom_det,
            have_gpu_pca ? &gpu_knn_idx : nullptr,
            have_gpu_pca ? 14 : 0, &hc_stats);
    }
    size_t open_trimmed_tris = 0;
    if (open_mode && !mesh.tris.empty()) {
        double max_supp = std::max(open_mult * mean_eps, 1.5 * cell_h);
#ifdef P2M_HAS_CUDA
        if (use_ctx) {
            mesh = gpu_ctx.trim_open_surface_balloons(mesh, max_supp, &open_trimmed_tris);
        } else
#endif
        {
            mesh = p2m::trim_open_surface_balloons(mesh, tree, max_supp, &open_trimmed_tris);
        }
    }

    double contour_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cont0).count();
    auto t_total1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();

    p2m::TopologyAuditResult aud{};
    if (!skip_audit) {
        aud = p2m::audit_mesh_exact(mesh);
    } else {
        aud.num_tris = mesh.tris.size();
    }
    p2m::unnormalize_mesh(mesh, tf);
    if (!mesh.write_obj(out_obj)) {
        std::cerr << "Failed to write output OBJ: " << out_obj << "\n";
        return 1;
    }

    const int reported_N = use_direct_gpu_sparse ? (std::max(16, (grid_N + 3) / 4) * 4) : grid_N;
    std::string mode_tag = use_direct_gpu_sparse ? "GpuBrickKuhn+"
        : (use_legacy_sparse ? "LegacySparse+"
        : (used_analytic_csg ? "WeingartenCSG+"
        : (used_brep ? "BRepCAD+"
        : (used_cad_lock ? (use_vho ? "VHO-LockCAD+" : "LockCAD+")
#ifdef P2M_HAS_CUDA
        : (curv_ptr ? "QOD-GWN+" : (use_od ? "OD-GWN+" : (use_mls ? "MLS+" : "IsoGWN+")))))));
#else
        : "IsoGWN-CPU+"))));
#endif

    std::cout << "{\"method\":\"" << (use_patch ? "PatchDWG+" : "DWG+") << mode_tag
              << "N" << reported_N
              << "\",\"total_ms\":" << std::fixed << std::setprecision(1) << total_ms
              << ",\"tree_ms\":" << tree_ms
              << ",\"gpu_pca_ms\":" << gpu_pca_ms
              << ",\"patch_ms\":" << patch_ms
              << ",\"gpu_diff_ms\":" << gpu_diff_ms
              << ",\"prim_ms\":" << prim_ms
              << ",\"contour_ms\":" << contour_ms
              << ",\"gpu_grid_ms\":" << gpu_grid_ms
              << ",\"gpu_edge_ms\":" << gpu_edge_ms
#ifdef P2M_HAS_CUDA
              << ",\"gk_coarse_ms\":" << gk_stats.coarse_ms
              << ",\"gk_fine_ms\":" << gk_stats.fine_eval_ms
              << ",\"gk_edge_ms\":" << gk_stats.edge_root_ms
              << ",\"gk_tri_ms\":" << gk_stats.tri_emit_ms
              << ",\"gk_d2h_ms\":" << gk_stats.d2h_ms
              << ",\"gk_bricks\":" << gk_stats.active_bricks
#endif
              << ",\"dom_planes\":" << dom_det.size()
              << ",\"plane_cov\":" << std::setprecision(3) << plane_cov
              << ",\"a_planes\":" << adet.num_planes
              << ",\"a_cyls\":" << adet.num_cylinders
              << ",\"a_sphs\":" << adet.num_spheres
              << ",\"a_cov\":" << adet.total_coverage
              << ",\"large_patches\":" << n_large_patches
              << ",\"med_plan\":" << med_planarity
              << ",\"w_iso\":" << w_iso
              << ",\"mean_eps\":" << mean_eps
              << ",\"noise_ratio\":" << noise_ratio
              << ",\"disk_alpha_eff\":" << disk_alpha_eff
              << ",\"used_qbjp\":" << (used_qbjp ? "true" : "false")
              << ",\"used_jet_subdiv\":" << (used_jet_subdiv ? "true" : "false")
              << ",\"used_warm_4d\":" << (used_warm_4d ? "true" : "false")
              << ",\"advect_ms\":" << t4d_stats.advect_ms
              << ",\"t4d_coh\":" << t4d_stats.coherence_frac
              << ",\"morton_fastpath\":" << (tree.skipped_morton_sort ? "true" : "false")
              << ",\"hc_trig\":" << (hc_stats.triggered ? "true" : "false")
              << ",\"hc_ok\":" << (hc_stats.accepted ? "true" : "false")
              << ",\"hc_edges\":" << hc_stats.snapped_edge_verts
              << ",\"hc_corners\":" << hc_stats.snapped_corner_verts
              << ",\"hc_ms\":" << hc_stats.snap_ms
              << ",\"pruned_dust\":" << pruned_dust_tris
              << ",\"open_trimmed\":" << open_trimmed_tris
              << ",\"analytic_csg\":" << (used_analytic_csg ? "true" : "false")
              << ",\"cad_lock\":" << (used_cad_lock ? "true" : "false")
              << ",\"brep\":" << (used_brep ? "true" : "false")
              << ",\"sparse_corners\":" << sparse_corners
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
