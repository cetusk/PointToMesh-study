// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Unified SOTA Runner (Phases 9-18):
//   - Oblate-Spheroidal Harmonic Disk GWN (OD-GWN, Q_1(i*t)*P_1(eta))
//   - Polyhedral CAD: PeelPlanes + CSG-VHO + Link-Condition Coplanar Half-Edge Collapse (12-tri cube!)
//   - Weingarten-Spectral Analytic Primitive Peeling (Planes+Cylinders+Spheres) + Analytic-CSG-VHO
//   - Persistent GPU-Resident Treecode + Direct Brick-Indexed 7-Direction Kuhn-6 GPU Contouring
//   - Phase 14: Curvature-Debiased QBJP + 7-pt JetSubdiv-OD + GPU Open-Surface Trimming
//   - Phase 15: 4D Temporal Normal Advection Warm-Start (.p2mn)
//   - Phase 16: Opt-in HybridCrease-Snap
//   - Phase 18: Universal Real-World Point-Cloud Support:
//       * Multi-format zero-dep I/O (.ply, .las 1.0-1.4, .xyz/.txt/.pts, KITTI .bin) + RGB color transfer + .ply mesh export
//       * Robust Median/MAD Statistical Outlier Removal (--sor / --auto-sor / --no-sor)
//       * Automatic Open-Surface Balloon Cap Detection (--auto-open)
//       * Unified Blind Rotating LiDAR SensorLattice Mode (--lidar / auto on .bin)
//       * Out-of-Core / Anisotropic Spatial Tiling (--tile-size / --tiles / --tile-res) with SI=0 guarantee

#include "p2m/analytic_csg.hpp"
#include "p2m/harmonic_dwg.hpp"
#include "p2m/homotopy_peel.hpp"
#include "p2m/hybrid_crease.hpp"
#include "p2m/io_pointcloud.hpp"
#include "p2m/mesh_udf.hpp"
#include "p2m/octbsp_contouring.hpp"
#include "p2m/open_surface.hpp"
#include "p2m/polyfit_lite.hpp"
#include "p2m/real_world_io.hpp"
#include "p2m/spatial_tiling.hpp"
#include "p2m/surface_fairing.hpp"
#include "p2m/temporal_4d.hpp"
#include "p2m/topology_audit.hpp"
#include "p2m/viscous_envelope.hpp"
#include "p2m/sv_ver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef P2M_HAS_CUDA
namespace {
std::thread g_cuda_warm_thread;
void start_cuda_warmup_async() {
    if (!g_cuda_warm_thread.joinable()) {
        g_cuda_warm_thread = std::thread([]() { p2m::warmup_cuda_context(); });
    }
}
void wait_cuda_warmup() {
    if (g_cuda_warm_thread.joinable()) {
        g_cuda_warm_thread.join();
    }
}
}  // namespace
#endif

#ifdef P2M_HAS_CUDA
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
#endif

struct RunnerOptions {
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
    bool use_jet = true;
    bool use_qbjp = true;
    bool use_legacy_qbjp = false;  // Phase 22: false = RG-BNF + Chord-HQEF (default); true = Phase 21 Wide-QBJP
    bool use_jet_subdiv = true;
    bool use_hybrid_crease = false;
    bool use_hybrid = false;
    std::string prev_normals_path;
    std::string save_normals_path;
    int warm_iters = 2;
    bool use_analytic_csg = true;
    bool use_gpu_sparse = true;
    bool use_gpu_pca = true;
    bool force_sparse = false;
    bool open_mode = false;
    bool auto_open = false;
    double open_mult = 3.5;
    bool prune_dust = true;
    // Phase 20: Ultra-Smooth & Fine-Detail Zero-Defect Curved Surface Engine (FairOD + AdaptSubdiv-OD)
    // Opt-in on CLI (--smooth / --fair / --detail) to preserve Phase 19 256 ms warm hyper-speed default!
    bool use_fair = false;
    int fair_flips = 2;
    int fair_iters = 2;
    int subdiv_iters = 0;
    int sdf_extract_res = 0;      // Phase 29: optional coarse base resolution for --sdf-grid adaptive refinement
    bool use_crease_snap = false; // Phase 30: Exact-SI=0 Strict-f=0 Dual-Sheet QEF Crease-Snap Subdivision
    bool use_decimate = false;    // Phase 31: Deterministic Exact-SI=0 Flat/Smooth Half-Edge Decimation
    double decimate_ang_deg = 2.2;// Max triangle normal rotation on flat collapse
    bool use_peel_pinholes = false;// Phase 31: Deterministic C++20 Top-Down Homotopy Pinhole Peeling
    bool use_udf = false;         // Phase 33: Clean-Room Edge-Canonical Kuhn-6 MeshUDF (Zero-Thickness / Non-Orientable)
    // Phase 37/38: Viscous Envelope Reconstruction & Autonomous Paste-Sculpting
    bool use_viscous = false;
    bool use_viscous_auto = false;
    double viscosity = 0.45;
    bool viscous_blank = false;
    std::string paste_recipe_path;
    std::string save_recipe_path;
    // Phase 39-41: SV-VER++ (Spatially-Varying Viscous Envelope Reconstruction — All 4 Pillars + 4x SuperRes + HomotopyPeel)
    bool use_sv_ver = false;
    bool sv_ver_adapt = true;
    bool sv_ver_aniso = true;
    bool sv_ver_zopen = true;
    bool sv_ver_4x = false;
    bool sv_ver_peel = true;
    bool sv_ver_groove = true;
    bool sv_ver_fast = false;     // Phase 51: Opt-in preview --fast preset (strict SI=0, 2x faster!)
};

struct SingleRunStats {
    double tree_ms = 0.0;
    double gpu_pca_ms = 0.0;
    double patch_ms = 0.0;
    double gpu_diff_ms = 0.0;
    double prim_ms = 0.0;
    double contour_ms = 0.0;
    double gpu_grid_ms = 0.0;
    double gpu_edge_ms = 0.0;
#ifdef P2M_HAS_CUDA
    p2m::CudaSparseKuhnStats gk_stats{};
#endif
    size_t dom_planes = 0;
    double plane_cov = 0.0;
    p2m::AnalyticDetectionResult adet{};
    size_t n_large_patches = 0;
    double med_planarity = 0.0;
    double w_iso = 0.5;
    double mean_eps = 0.0;
    double noise_ratio = 0.0;
    double disk_alpha_eff = 2.0;
    bool used_qbjp = false;
    bool used_jet_subdiv = false;
    bool used_warm_4d = false;
    p2m::Temporal4DStats t4d_stats{};
    bool morton_fastpath = false;
    p2m::HybridCreaseStats hc_stats{};
    size_t pruned_dust_tris = 0;
    size_t open_trimmed_tris = 0;
    bool auto_open_trig = false;
    bool used_analytic_csg = false;
    bool used_cad_lock = false;
    bool used_brep = false;
    bool used_polyfit_lite = false;
    p2m::PolyFitLiteStats pf_stats{};
    size_t sparse_corners = 0;
    bool use_direct_gpu_sparse = false;
    bool use_legacy_sparse = false;
    bool used_curv = false;
    p2m::SmoothFairingStats fair_stats{};
    p2m::HomotopyPeelStats peel_stats{};
    p2m::MeshUdfStats udf_stats{};
    bool used_udf = false;
    bool used_viscous = false;
    bool used_viscous_auto = false;
    p2m::ViscousEnvelopeInitStats viscous_init{};
    p2m::AutoPaintPlan viscous_auto_plan{};
    size_t viscous_strokes_applied = 0;
    bool used_sv_ver = false;
    p2m::SvVerStats sv_ver_stats{};
    int reported_N = 64;
    p2m::NormTransform tf{};
    bool has_normalized_mesh = false;
};

static bool reconstruct_single_cloud(const std::vector<p2m::Vec3d>& raw_world_pts,
                                     const RunnerOptions& opt,
                                     p2m::TriMesh& out_mesh,
                                     SingleRunStats& out_st,
                                     bool unnormalize_output = true) {
    out_mesh.clear();
    out_st = SingleRunStats{};
    if (raw_world_pts.size() < 4) return false;

    std::vector<p2m::Vec3d> pts = raw_world_pts;
    auto tf = p2m::normalize_point_cloud(pts, 0.80);
    out_st.tf = tf;

    // Phase 39-46: SV-VER++ (Spatially-Varying Viscous Envelope Reconstruction — 4-Pillar PDE + MLS-UDF)
    // Phase 46: Zero-false-positive Exact CAD / Analytic-CSG fast pre-screen:
    //   When clean planar/analytic CAD faces dominate (>= 58% ultra-flat local PCA patches, ~3 ms check),
    //   allow deterministic Convex B-Rep / PolyFit-Lite / Weingarten-CSG to extract exact minimal CAD solids
    //   (12-24 exact tris in ~150 ms) and seamlessly fall back to 4-Pillar SV-VER++ if no exact CAD matches!
    auto run_sv_ver_now = [&]() -> bool {
        p2m::SvVerOptions sopt{};
        sopt.base_res = std::clamp(opt.grid_N, 20, 96);
        sopt.adaptive_2x = opt.sv_ver_adapt;
        sopt.anisotropic = opt.sv_ver_aniso;
        sopt.zero_thick_open = opt.sv_ver_zopen;
        sopt.super_res_4x = opt.sv_ver_4x;
        sopt.peel_pinholes = opt.sv_ver_peel;
        sopt.groove_rescue = opt.sv_ver_groove;
        sopt.enable_decimate = opt.use_decimate;
        sopt.decimate_ang_deg = opt.decimate_ang_deg;
        sopt.force_open_sheet = opt.open_mode;
        sopt.fast_mode = opt.sv_ver_fast;
        out_mesh = p2m::reconstruct_sv_ver(raw_world_pts, sopt, &out_st.sv_ver_stats, unnormalize_output);
        out_st.tf = out_st.sv_ver_stats.tf;
        out_st.tree_ms = out_st.sv_ver_stats.core_ms;
        out_st.prim_ms = out_st.sv_ver_stats.pde_ms;
        out_st.contour_ms = out_st.sv_ver_stats.refine_ms + out_st.sv_ver_stats.extract_ms;
        out_st.used_sv_ver = true;
        out_st.reported_N = out_st.sv_ver_stats.eff_N;
        out_st.has_normalized_mesh = !unnormalize_output;
        return !out_mesh.tris.empty();
    };

    bool sv_ver_cad_screen = false;
    if (opt.use_sv_ver) {
        if (opt.use_brep && opt.allow_cad_lock && !opt.open_mode &&
            pts.size() >= 256 && pts.size() <= 80000) {
            p2m::MortonTreecode ctree;
            ctree.build(pts, 16, 10);
            const size_t n_check = std::min<size_t>(384, ctree.points.size());
            const size_t step = std::max<size_t>(1, ctree.points.size() / n_check);
            std::vector<std::pair<double, int32_t>> nn;
            nn.reserve(16);
            size_t flat_cnt = 0, tested = 0;
            for (size_t i = 0; i < ctree.points.size() && tested < n_check; i += step, ++tested) {
                ctree.knn_query(ctree.points[i], 12, nn);
                if (nn.size() < 6) continue;
                p2m::Vec3d cen{0, 0, 0};
                for (const auto& pr : nn) cen = cen + ctree.points[static_cast<size_t>(pr.second)];
                cen = cen * (1.0 / static_cast<double>(nn.size()));
                double C[3][3] = {{0.0}};
                for (const auto& pr : nn) {
                    const p2m::Vec3d d = ctree.points[static_cast<size_t>(pr.second)] - cen;
                    C[0][0] += d.x * d.x; C[0][1] += d.x * d.y; C[0][2] += d.x * d.z;
                    C[1][1] += d.y * d.y; C[1][2] += d.y * d.z; C[2][2] += d.z * d.z;
                }
                C[1][0] = C[0][1]; C[2][0] = C[0][2]; C[2][1] = C[1][2];
                const double tr = C[0][0] + C[1][1] + C[2][2];
                if (tr <= 1e-18) continue;
                const p2m::Vec3d nv = p2m::smallest_eigenvector_3x3(C);
                const double lmin = nv.x * (C[0][0] * nv.x + C[0][1] * nv.y + C[0][2] * nv.z)
                                  + nv.y * (C[1][0] * nv.x + C[1][1] * nv.y + C[1][2] * nv.z)
                                  + nv.z * (C[2][0] * nv.x + C[2][1] * nv.y + C[2][2] * nv.z);
                if (lmin / tr < 1.5e-5) ++flat_cnt;
            }
            if (tested > 0 && static_cast<double>(flat_cnt) / static_cast<double>(tested) >= 0.58) {
                sv_ver_cad_screen = true;
            }
        }
        if (!sv_ver_cad_screen) {
            return run_sv_ver_now();
        }
    }

    // Phase 37/38: Opt-in Viscous Envelope Reconstruction, Autonomous Painter & Paste-Recipe Replay
    if (opt.use_viscous) {
        p2m::ViscousEnvelopeOptions vopt{};
        vopt.grid_res = std::clamp(opt.grid_N, 16, 128);
        vopt.viscosity = std::clamp(opt.viscosity, 0.0, 1.0);
        vopt.blank_canvas = opt.viscous_blank;
        vopt.force_open_sheet = opt.open_mode;
        p2m::ViscousEnvelopeSession sess;
        if (!sess.initialize(raw_world_pts, vopt)) return false;
        size_t applied = 0;
        if (opt.use_viscous_auto) {
            out_st.viscous_auto_plan = sess.run_auto_paint(opt.viscous_blank);
            out_st.used_viscous_auto = true;
            applied += out_st.viscous_auto_plan.steps.size();
        }
        if (!opt.paste_recipe_path.empty()) {
            applied += sess.apply_recipe_file(opt.paste_recipe_path);
        }
        if (!opt.save_recipe_path.empty()) {
            std::ofstream ofs(opt.save_recipe_path);
            if (ofs) ofs << sess.serialize_recipe_json();
        }
        double ext_ms = 0.0;
        out_mesh = sess.extract_mesh_normalized(&ext_ms);
        out_st.tf = sess.tf;
        out_st.tree_ms = sess.init_stats.tight_ms;
        out_st.prim_ms = sess.init_stats.envelope_ms;
        out_st.contour_ms = ext_ms;
        out_st.used_viscous = true;
        out_st.viscous_init = sess.init_stats;
        out_st.viscous_strokes_applied = applied;
        out_st.reported_N = sess.N;
        if (unnormalize_output) {
            p2m::unnormalize_mesh(out_mesh, sess.tf);
            out_st.has_normalized_mesh = false;
        } else {
            out_st.has_normalized_mesh = true;
        }
        return !out_mesh.tris.empty();
    }

    // Phase 33: Opt-in Edge-Canonical Kuhn-6 MeshUDF mode for zero-thickness / non-orientable / T-junction sheets
    if (opt.use_udf) {
        p2m::MeshUdfOptions uopt{};
        uopt.grid_N = std::clamp(opt.grid_N, 16, 256);
        out_mesh = p2m::reconstruct_mesh_udf_normalized(pts, uopt, &out_st.udf_stats);
        out_st.tree_ms = out_st.udf_stats.tree_ms;
        out_st.contour_ms = out_st.udf_stats.field_ms + out_st.udf_stats.extract_ms;
        out_st.used_udf = true;
        out_st.reported_N = uopt.grid_N;
        if (unnormalize_output) {
            p2m::unnormalize_mesh(out_mesh, tf);
            out_st.has_normalized_mesh = false;
        } else {
            out_st.has_normalized_mesh = true;
        }
        return !out_mesh.tris.empty();
    }

    // 1. Morton Treecode Build
    auto t_tree0 = std::chrono::steady_clock::now();
    p2m::MortonTreecode tree;
    tree.build(pts, 16, 12);
    out_st.tree_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tree0).count();
    out_st.morton_fastpath = tree.skipped_morton_sort;

    // 2. Persistent GPU Context + Unified GPU k-NN + Area/Eps + 3x3 Jacobi PCA
    std::vector<p2m::Vec3d> gpu_pca_n;
    std::vector<double> gpu_plan;
    std::vector<int32_t> gpu_knn_idx;
    bool have_gpu_pca = false;
    bool have_cpu_knn = false;

#ifdef P2M_HAS_CUDA
    p2m::CudaTreecodeContext gpu_ctx;
    bool use_ctx = opt.use_gpu_pca;
    if (use_ctx) {
        auto tp0 = std::chrono::steady_clock::now();
        wait_cuda_warmup();
        gpu_ctx.upload_geometry(tree);
        // Phase 19: On massive clouds (>150K), keep d_knn strictly in VRAM (skip 56MB D2H transfer!),
        // since GPU edge extraction, GPU unpatched snap, and GPU bilateral filter all run in VRAM!
        const bool need_cpu_knn = (pts.size() <= 150000);
        gpu_ctx.compute_knn_pca_area(tree, 14, 1.05, gpu_pca_n, gpu_plan, gpu_knn_idx, nullptr, need_cpu_knn);
        out_st.gpu_pca_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        have_gpu_pca = true;
        have_cpu_knn = need_cpu_knn;
    } else
#endif
    {
        tree.estimate_areas_and_eps(8, 1.05);
    }

    double mean_eps = 0.0;
    for (double e : tree.eps) mean_eps += e;
    mean_eps /= static_cast<double>(std::max<size_t>(1, tree.eps.size()));
    out_st.mean_eps = mean_eps;

    // 3. Coarse RG-Prolongation (or Phase 15 4D Temporal Advection Warm-Start) + Patch-DWG orientation
    auto t_patch0 = std::chrono::steady_clock::now();
    std::vector<p2m::Vec3d> nrm(pts.size());
    bool used_warm_4d = false;
    if (!opt.prev_normals_path.empty()) {
        std::vector<p2m::Vec3d> prev_world, prev_n;
        if (p2m::load_oriented_frame_p2mn(opt.prev_normals_path, prev_world, prev_n)) {
            std::vector<p2m::Vec3d> prev_norm(prev_world.size());
            for (size_t i = 0; i < prev_world.size(); ++i) {
                prev_norm[i] = (prev_world[i] - tf.center) * tf.scale;
            }
            p2m::advect_temporal_normals_4d(prev_norm, prev_n, tree, mean_eps, nrm, &out_st.t4d_stats);
            out_st.t4d_stats.warm_iters_used = opt.warm_iters;
            used_warm_4d = true;
        }
    }
    out_st.used_warm_4d = used_warm_4d;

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

    double w_iso = 0.5;
    bool noise_adapted = false;

    if (opt.use_patch) {
        // Phase 19: If noisy cloud detected (median k=14 planarity > 0.18, N <= 100K),
        // run wide k=28 PCA directly on GPU (~4 ms vs 350 ms on CPU!)
        std::vector<p2m::Vec3d> wide_pca_n;
        std::vector<double> wide_plan;
        std::vector<int32_t> wide_knn_idx;
        std::vector<p2m::PatchEdgeCompact> gpu_patch_edges;
        bool use_gpu_wide = false;
        bool use_gpu_edges = false;
        double orig_med_plan = 0.0;
#ifdef P2M_HAS_CUDA
        if (use_ctx && have_gpu_pca && !gpu_plan.empty()) {
            std::vector<double> tmp_p = gpu_plan;
            std::nth_element(tmp_p.begin(), tmp_p.begin() + static_cast<std::ptrdiff_t>(tmp_p.size() / 2), tmp_p.end());
            orig_med_plan = tmp_p[tmp_p.size() / 2];
            if (opt.auto_noise_adapt && pts.size() <= 100000 && orig_med_plan > 0.18) {
                gpu_ctx.compute_wide_knn_pca(28, wide_pca_n, wide_plan, wide_knn_idx, nullptr);
                use_gpu_wide = true;
            } else if (!have_cpu_knn) {
                const bool na = (opt.auto_noise_adapt && orig_med_plan > 0.18);
                const double e_cos = na ? std::min(0.84, 0.78) : 0.84;
                const double e_tan = na ? std::max(0.35, 0.55) : 0.35;
                const double e_plan = na ? std::max(0.42, 0.68) : 0.42;
                gpu_ctx.extract_patch_edges_gpu(9, e_cos, e_tan, e_plan, gpu_patch_edges, nullptr);
                use_gpu_edges = true;
            }
        }
#endif
        auto patches = p2m::build_tangent_patches(
            tree, 14, 0.84, 0.35, 0.42, 16, opt.auto_noise_adapt,
            use_gpu_wide ? &wide_pca_n : (have_gpu_pca ? &gpu_pca_n : nullptr),
            use_gpu_wide ? &wide_plan : (have_gpu_pca ? &gpu_plan : nullptr),
            use_gpu_wide ? &wide_knn_idx : (have_cpu_knn ? &gpu_knn_idx : nullptr),
            use_gpu_wide ? 28 : (have_cpu_knn ? 14 : 0),
            use_gpu_wide,
            use_gpu_edges ? &gpu_patch_edges : nullptr);
        out_st.n_large_patches = patches.num_large_patches;
        noise_adapted = patches.noise_adapted;
        out_st.med_planarity = use_gpu_wide ? orig_med_plan : patches.median_planarity;
        if (used_warm_4d) {
            std::vector<p2m::Vec3d> synced;
            p2m::vote_patch_signs(patches, nrm, synced, 16);
            nrm.swap(synced);
            p2m::fix_parallel_slab_patches(tree, patches, nrm);
            if (opt.warm_iters > 0) {
#ifdef P2M_HAS_CUDA
                if (use_ctx) {
                    w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, opt.warm_iters, 0.5, 0.0, &out_st.gpu_diff_ms);
                } else {
                    p2m::CudaDwgTiming gt{};
                    w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, opt.warm_iters, 0.5, 0.0, false, 0.0, &gt, true);
                    out_st.gpu_diff_ms = gt.diffuse_kernel_ms;
                }
#else
                w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, opt.warm_iters, 0.5, 0.0, false, 0.0);
#endif
                p2m::vote_patch_signs(patches, nrm, synced, 16);
                nrm.swap(synced);
                p2m::fix_parallel_slab_patches(tree, patches, nrm);
            }
        } else {
#ifdef P2M_HAS_CUDA
            double k1 = 0.0, k2 = 0.0;
            if (use_ctx && pts.size() > 100000) {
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
                    std::vector<p2m::Vec3d> sp_n_orig(sp.size());
                    for (size_t i = 0; i < sp.size(); ++i) sp_n_orig[sptree.orig_indices[i]] = sp_n[i];
                    for (size_t fi = 0; fi < pts.size(); ++fi) nrm[fi] = sp_n_orig[f2s[fi]];
                    std::vector<p2m::Vec3d> synced;
                    p2m::vote_patch_signs(patches, nrm, synced, 16);
                    nrm.swap(synced);
                    p2m::fix_parallel_slab_patches(tree, patches, nrm);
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
                    out_st.gpu_diff_ms = k1 + k2;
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
                    out_st.gpu_diff_ms = k1 + k2;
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
                out_st.gpu_diff_ms = k1 + k2;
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
                out_st.gpu_diff_ms = gt1.diffuse_kernel_ms + gt2.diffuse_kernel_ms;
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
#ifdef P2M_HAS_CUDA
        if (use_ctx && have_gpu_pca) {
            std::vector<uint8_t> is_large(pts.size(), 0);
            for (size_t i = 0; i < pts.size(); ++i) {
                int32_t pid = patches.patch_id[i];
                if (pid >= 0 && static_cast<int>(patches.patches[pid].size()) >= 16) is_large[i] = 1;
            }
            gpu_ctx.snap_unpatched_normals_gpu(is_large, nrm, nullptr);
            if (noise_adapted) {
                gpu_ctx.bilateral_filter_normals_gpu(nrm, 2, 18.0, nullptr);
            }
        } else
#endif
        {
            p2m::snap_unpatched_normals(tree, patches, nrm, 14, 16,
                                        have_gpu_pca ? &gpu_knn_idx : nullptr,
                                        have_gpu_pca ? 14 : 0);
            if (noise_adapted) {
                p2m::bilateral_filter_normals(tree, nrm, 2, 16, 18.0,
                                              have_gpu_pca ? &gpu_knn_idx : nullptr,
                                              have_gpu_pca ? 14 : 0);
            }
        }
    } else {
#ifdef P2M_HAS_CUDA
        if (use_ctx) {
            w_iso = gpu_ctx.run_dwg_jacobi(tree, nrm, 12, 0.5, 0.25, &out_st.gpu_diff_ms);
        } else {
            p2m::CudaDwgTiming gt{};
            w_iso = p2m::run_dwg_jacobi_cuda(tree, nrm, 12, 0.5, 0.25, false, 0.0, &gt, true);
            out_st.gpu_diff_ms = gt.diffuse_kernel_ms;
        }
#else
        w_iso = p2m::run_dwg_jacobi_cpu(tree, nrm, 12, 0.5, 0.25, false, 0.0);
#endif
#ifdef P2M_HAS_CUDA
        if (use_ctx && have_gpu_pca) {
            gpu_ctx.bilateral_filter_normals_gpu(nrm, 2, 14.0, nullptr);
        } else
#endif
        {
            p2m::bilateral_filter_normals(tree, nrm, 2, 12, 14.0,
                                          have_gpu_pca ? &gpu_knn_idx : nullptr,
                                          have_gpu_pca ? 14 : 0);
        }
    }

    // Phase 22: Detail-Preserving High-Noise Surface Recovery (RG-BNF + Chord-HQEF)
    //   (--legacy-qbjp restores Phase 21 Wide-QBJP for reproducible A/B comparison)
    double disk_alpha_eff = opt.disk_alpha;
    if (noise_adapted && opt.use_qbjp && !opt.cad_mode) {
        out_st.noise_ratio = p2m::estimate_normal_noise_ratio(
            tree, nrm, have_cpu_knn ? &gpu_knn_idx : nullptr, have_cpu_knn ? 14 : 0);
        if (out_st.noise_ratio > 0.16 && pts.size() <= 120000) {
            // Phase 32: Scale-aware heavy-noise guard! Dense 0.2-0.3% clouds (cow_03, arm_02, fertility)
            // have small mean_eps (~0.005) so relative noise_ratio reaches 0.58-0.72 even though absolute
            // noise sigma = noise_ratio * mean_eps is only ~0.0035. Require BOTH relative > 0.50 AND
            // absolute > 0.0060 so only genuine heavy 0.7-1.0% noise triggers k=60 Cauchy-QBJP!
            const bool heavy_noise = (out_st.noise_ratio > 0.50) && (out_st.noise_ratio * mean_eps > 0.0060);
            if (opt.use_legacy_qbjp) {
                std::vector<p2m::Vec3d> denoised_pts;
#ifdef P2M_HAS_CUDA
                if (use_ctx) {
                    std::vector<int> qk_sched = heavy_noise ? std::vector<int>{72, 64, 56, 48}
                                                            : std::vector<int>{44, 40, 36};
                    std::vector<p2m::Vec3d> cur_nrm = nrm;
                    std::vector<p2m::Vec3d> next_pts, next_nrm;
                    for (size_t qp = 0; qp < qk_sched.size(); ++qp) {
                        gpu_ctx.denoise_qbjp_step(qk_sched[qp], cur_nrm, next_pts, next_nrm, nullptr);
                        p2m::MortonTreecode dtree;
                        dtree.build(next_pts, 16, 12);
                        std::vector<p2m::Vec3d> dnrm(next_pts.size());
                        for (size_t i = 0; i < next_pts.size(); ++i) dnrm[i] = next_nrm[dtree.orig_indices[i]];
                        tree = std::move(dtree);
                        cur_nrm = std::move(dnrm);
                        gpu_ctx.upload_geometry(tree);
                    }
                    nrm = std::move(cur_nrm);
                    std::vector<p2m::Vec3d> dummy_n;
                    std::vector<double> dummy_p;
                    gpu_ctx.compute_knn_pca_area(tree, 14, 1.05, dummy_n, dummy_p, gpu_knn_idx, nullptr);
                } else
#endif
                {
                    const int qpasses = heavy_noise ? 3 : 2;
                    const int qk = heavy_noise ? 48 : 32;
                    p2m::denoise_points_quadric_bilateral(tree, nrm, denoised_pts, qpasses, qk);
                    p2m::MortonTreecode dtree;
                    dtree.build(denoised_pts, 16, 12);
                    std::vector<p2m::Vec3d> dnrm(denoised_pts.size());
                    for (size_t i = 0; i < denoised_pts.size(); ++i) dnrm[i] = nrm[dtree.orig_indices[i]];
                    tree = std::move(dtree);
                    nrm = std::move(dnrm);
                    tree.estimate_areas_and_eps(8, 1.05);
                }
#ifdef P2M_HAS_CUDA
                if (use_ctx && have_gpu_pca) {
                    gpu_ctx.bilateral_filter_normals_gpu(nrm, heavy_noise ? 3 : 2, heavy_noise ? 28.0 : 20.0, nullptr);
                } else
#endif
                {
                    p2m::bilateral_filter_normals(tree, nrm, heavy_noise ? 2 : 1, 16, heavy_noise ? 26.0 : 18.0,
                                                  have_gpu_pca ? &gpu_knn_idx : nullptr,
                                                  have_gpu_pca ? 14 : 0);
                }
                disk_alpha_eff = std::clamp(opt.disk_alpha + 3.2 * (out_st.noise_ratio - 0.14), opt.disk_alpha, 3.6);
            } else {
                // Phase 22 Final (Hybrid-HQEF):
                //   - Heavy noise (>0.50, e.g. 1.0%): 1 pass Cauchy-QBJP seed (k=60, immune to raw normal waves!)
                //     -> 8-iter unlocked DWG thin-ear healing -> 2 passes P0-anchored RG-BNF + Chord-HQEF
                //     (recovers eye/cheek/ear/haunch details from P0 with ZERO curvature shrinkage!)
                //   - Moderate noise (0.16..0.50, e.g. 0.5%): Direct 2-pass P0-anchored RG-BNF + Chord-HQEF
                //     with 6-iter unlocked DWG thin-finger/ear healing between passes!
                std::vector<p2m::Vec3d> anchor_pts = tree.points;  // Permanent P0 data-fidelity tether!
                std::vector<p2m::Vec3d> cur_nrm = nrm;
                std::vector<p2m::Vec3d> next_pts, next_nrm;

                if (heavy_noise) {
                    // Stage 1: Cauchy-QBJP base seed (collapses 1% noise haze without integrating noisy normal waves!)
#ifdef P2M_HAS_CUDA
                    if (use_ctx) {
                        gpu_ctx.denoise_qbjp_step(60, cur_nrm, next_pts, next_nrm, nullptr);
                    } else
#endif
                    {
                        next_nrm = cur_nrm;
                        p2m::denoise_points_quadric_bilateral(tree, next_nrm, next_pts, 1, 48);
                    }
                    p2m::MortonTreecode dtree;
                    dtree.build(next_pts, 16, 12);
                    std::vector<p2m::Vec3d> dnrm(next_pts.size()), danc(next_pts.size());
                    for (size_t i = 0; i < next_pts.size(); ++i) {
                        uint32_t oi = dtree.orig_indices[i];
                        dnrm[i] = next_nrm[oi];
                        danc[i] = anchor_pts[oi];
                    }
                    tree = std::move(dtree);
                    cur_nrm = std::move(dnrm);
                    anchor_pts = std::move(danc);
                    tree.estimate_areas_and_eps(8, 1.05);
#ifdef P2M_HAS_CUDA
                    if (use_ctx) {
                        gpu_ctx.upload_geometry(tree);
                        gpu_ctx.run_dwg_jacobi(tree, cur_nrm, 8, 0.5, 0.18, nullptr);
                    } else
#endif
                    {
                        p2m::run_dwg_jacobi_cpu(tree, cur_nrm, 5, 0.5, 0.18, false, 0.0);
                    }
                }

                struct P22Pass {
                    int k; int rg_it; double rg_deg; double lam0; double cpos_deg;
                    int pca_refresh_k; double pca_blend; int heal_dwg_iters; double heal_dwg_damp;
                };
                std::vector<P22Pass> sched = heavy_noise
                    ? std::vector<P22Pass>{
                        {48, 4, 21.0, 0.025, 38.0, 0,  0.00, 0, 0.00},
                        {34, 4, 17.0, 0.045, 34.0, 26, 0.30, 0, 0.00}
                      }
                    : std::vector<P22Pass>{
                        {36, 4, 18.0, 0.060, 36.0, 0,  0.00, 0, 0.00},
                        {24, 4, 15.0, 0.100, 32.0, 18, 0.42, 6, 0.22}
                      };

                for (size_t sp = 0; sp < sched.size(); ++sp) {
                    const auto& ps = sched[sp];
                    if (ps.heal_dwg_iters > 0) {
                        tree.estimate_areas_and_eps(8, 1.05);
#ifdef P2M_HAS_CUDA
                        if (use_ctx) {
                            gpu_ctx.upload_geometry(tree);
                            gpu_ctx.run_dwg_jacobi(tree, cur_nrm, ps.heal_dwg_iters, 0.5, ps.heal_dwg_damp, nullptr);
                        } else
#endif
                        {
                            p2m::run_dwg_jacobi_cpu(tree, cur_nrm, std::min(ps.heal_dwg_iters, 5), 0.5, ps.heal_dwg_damp, false, 0.0);
                        }
                    }
                    if (ps.pca_refresh_k > 0) {
                        p2m::refresh_pca_normals_aligned_cpu(tree, ps.pca_refresh_k, ps.pca_blend, cur_nrm);
                    }
#ifdef P2M_HAS_CUDA
                    if (use_ctx) {
                        gpu_ctx.denoise_rg_chord_hqef_step(
                            ps.k, ps.rg_it, ps.rg_deg, ps.lam0, ps.cpos_deg,
                            anchor_pts, cur_nrm, next_pts, next_nrm, nullptr);
                    } else
#endif
                    {
                        p2m::rg_bilateral_filter_normals_cpu(tree, cur_nrm, next_nrm, ps.k, ps.rg_it, ps.rg_deg);
                        p2m::denoise_chord_hqef_step_cpu(tree, anchor_pts, next_nrm, ps.k, ps.lam0, ps.cpos_deg, next_pts);
                    }
                    p2m::MortonTreecode dtree;
                    dtree.build(next_pts, 16, 12);
                    std::vector<p2m::Vec3d> dnrm(next_pts.size()), danc(next_pts.size());
                    for (size_t i = 0; i < next_pts.size(); ++i) {
                        uint32_t oi = dtree.orig_indices[i];
                        dnrm[i] = next_nrm[oi];
                        danc[i] = anchor_pts[oi];
                    }
                    tree = std::move(dtree);
                    cur_nrm = std::move(dnrm);
                    anchor_pts = std::move(danc);
#ifdef P2M_HAS_CUDA
                    if (use_ctx) gpu_ctx.upload_geometry(tree);
#endif
                }
                nrm = std::move(cur_nrm);
#ifdef P2M_HAS_CUDA
                if (use_ctx) {
                    std::vector<p2m::Vec3d> dummy_n;
                    std::vector<double> dummy_p;
                    gpu_ctx.compute_knn_pca_area(tree, 14, 1.05, dummy_n, dummy_p, gpu_knn_idx, nullptr);
                    have_cpu_knn = true;
                    gpu_ctx.bilateral_filter_normals_gpu(nrm, heavy_noise ? 2 : 1, heavy_noise ? 22.0 : 16.0, nullptr);
                } else
#endif
                {
                    tree.estimate_areas_and_eps(8, 1.05);
                    p2m::bilateral_filter_normals(tree, nrm, heavy_noise ? 2 : 1, 16, heavy_noise ? 20.0 : 15.0,
                                                  nullptr, 0);
                }
                // Post-denoise residual-adaptive disk radius: crisp details without pancake blur,
                // while sealing thin 1% noisy ear rims!
                double post_nr = p2m::estimate_normal_noise_ratio(
                    tree, nrm, have_cpu_knn ? &gpu_knn_idx : nullptr, have_cpu_knn ? 14 : 0);
                double min_alpha = heavy_noise ? std::max(opt.disk_alpha, 2.45) : opt.disk_alpha;
                disk_alpha_eff = std::clamp(
                    min_alpha + 1.5 * std::max(0.0, post_nr - 0.06),
                    min_alpha, heavy_noise ? 2.85 : 2.25);
            }
            out_st.used_qbjp = true;
        }
    }
    out_st.disk_alpha_eff = disk_alpha_eff;
    out_st.patch_ms = std::max(0.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_patch0).count() - out_st.gpu_diff_ms);

    std::vector<double> mean_curv;
    const std::vector<double>* curv_ptr = nullptr;
    (void)curv_ptr;
    if (opt.use_od && opt.use_qod && !noise_adapted && !opt.cad_mode) {
        p2m::compute_signed_mean_curvature(tree, nrm, disk_alpha_eff, mean_curv,
                                           have_cpu_knn ? &gpu_knn_idx : nullptr,
                                           have_cpu_knn ? 14 : 0);
        curv_ptr = &mean_curv;
        out_st.used_curv = true;
    }

    auto calibrate_gwn_field = [&](double alpha_use) {
        (void)alpha_use;
#ifdef P2M_HAS_CUDA
        if (use_ctx) {
            gpu_ctx.sync_normals_and_moments(tree, nrm, alpha_use, curv_ptr);
        } else {
            tree.update_moments(nrm);
        }
#else
        tree.update_moments(nrm);
#endif
        std::vector<p2m::Vec3d> sample_pts;
        size_t step = std::max<size_t>(1, tree.points.size() / 1024);
        sample_pts.reserve(1024);
        for (size_t i = 0; i < tree.points.size(); i += step) sample_pts.push_back(tree.points[i]);
        std::vector<double> ws(sample_pts.size(), 0.0);
#ifdef P2M_HAS_CUDA
        if (opt.use_od) {
            std::vector<double> f0;
            if (use_ctx) gpu_ctx.eval_od_gwn_points(sample_pts, 0.0, 0.5, f0, nullptr);
            else p2m::eval_od_gwn_points_cuda(tree, nrm, sample_pts, 0.0, 0.5, alpha_use, f0, nullptr, curv_ptr);
            for (size_t i = 0; i < f0.size(); ++i) ws[i] = -f0[i];
        } else {
            std::vector<double> f0;
            p2m::eval_gwn_points_cuda(tree, nrm, sample_pts, 0.0, 0.5, f0, nullptr);
            for (size_t i = 0; i < f0.size(); ++i) ws[i] = -f0[i];
        }
#else
        for (size_t i = 0; i < sample_pts.size(); ++i)
            ws[i] = opt.use_od
                ? tree.eval_point_od(sample_pts[i], nrm, alpha_use, 0.5, curv_ptr)
                : tree.eval_point(sample_pts[i], nrm, 0.5, false, false).w;
#endif
        double wsum = 0.0;
        for (double w : ws) wsum += w;
        if (wsum < 0.0) {
            for (auto& n : nrm) n = -n;
            for (auto& w : ws) w = -w;
            for (auto& h : mean_curv) h = -h;
#ifdef P2M_HAS_CUDA
            if (use_ctx) gpu_ctx.sync_normals_and_moments(tree, nrm, alpha_use, curv_ptr);
            else tree.update_moments(nrm);
#else
            tree.update_moments(nrm);
#endif
        }
        std::nth_element(ws.begin(), ws.begin() + static_cast<std::ptrdiff_t>(ws.size() / 2), ws.end());
        double ws_med = ws[ws.size() / 2];
        if (ws_med > 0.56 && ws_med < 8.0) {
            const double area_scale = 0.5 / ws_med;
            for (double& a : tree.areas) a *= area_scale;
#ifdef P2M_HAS_CUDA
            if (use_ctx) gpu_ctx.sync_normals_and_moments(tree, nrm, alpha_use, curv_ptr);
            else tree.update_moments(nrm);
#else
            tree.update_moments(nrm);
#endif
            w_iso = 0.5;
        } else {
            w_iso = std::clamp(ws_med, 0.25, 0.56);
        }
        // Keep CPU moments synced for <= 100K clouds (used by Pass-2 residual plane peeling check)
#ifdef P2M_HAS_CUDA
        if (use_ctx && tree.points.size() <= 100000) tree.update_moments(nrm);
#endif
    };
    calibrate_gwn_field(disk_alpha_eff);
    out_st.w_iso = w_iso;

    // 4. Plane Peeling + Weingarten-Spectral Analytic Primitive Peeling
    auto t_prim0 = std::chrono::steady_clock::now();
    const double cell_h = 2.0 / static_cast<double>(opt.grid_N);
    double plane_cov = 0.0;
    std::vector<p2m::DominantPlane> dom_det;
    p2m::AnalyticDetectionResult adet{};
    bool skip_heavy_prims = (!opt.allow_cad_lock && !opt.use_brep && !opt.use_analytic_csg && !opt.use_hybrid && !opt.use_hybrid_crease);
    if (!skip_heavy_prims && !opt.cad_mode && pts.size() > 80000) {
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
        dom_det = opt.use_peel
            ? p2m::detect_dominant_planes_peeling(tree, nrm, cell_h, &plane_cov, 0.012, 0.12)
            : p2m::detect_dominant_planes_detailed(tree, nrm, cell_h, &plane_cov, 0.012, 0.12);
        if (opt.use_analytic_csg && !noise_adapted && !opt.cad_mode &&
            (pts.size() <= 150000 || plane_cov >= 0.08)) {
            adet = p2m::detect_analytic_primitives_weingarten(
                tree, nrm, cell_h, dom_det,
                have_cpu_knn ? &gpu_knn_idx : nullptr,
                have_cpu_knn ? 14 : 0);
        }
    }
    out_st.prim_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prim0).count();
    out_st.dom_planes = dom_det.size();
    out_st.plane_cov = plane_cov;
    out_st.adet = adet;

    double curved_cov = 0.0;
    if (!adet.prims.empty() && !tree.points.empty()) {
        size_t curved_inliers = 0;
        for (const auto& ap : adet.prims) {
            if (ap.kind != p2m::PrimKind::Plane) curved_inliers += ap.inliers.size();
        }
        curved_cov = static_cast<double>(curved_inliers) / static_cast<double>(tree.points.size());
    }
    const bool is_analytic_csg = opt.use_analytic_csg && !opt.cad_mode &&
                                 (adet.num_cylinders + adet.num_spheres >= 1) &&
                                 (curved_cov >= 0.05) && (plane_cov < 0.95) &&
                                 (adet.total_coverage >= 0.85);
    // Phase 33: Guard polyhedral CAD lock against curved ruled surfaces (e.g., cones peeled into
    // >14 thin tangent strips with multiple curved cylinder detections and plane_cov < 0.92).
    const bool ruled_curved_artifact = (dom_det.size() > 14 && plane_cov < 0.92 && adet.num_cylinders >= 2);
    const bool is_polyhedral_cad = (!is_analytic_csg) &&
                                   (opt.cad_mode || (opt.allow_cad_lock && !ruled_curved_artifact &&
                                                     dom_det.size() >= 3 && plane_cov >= 0.78));
    const bool is_hybrid_cad_organic = (!is_analytic_csg && !is_polyhedral_cad) && opt.use_hybrid &&
                                       (!dom_det.empty()) && (plane_cov >= 0.15);

    if (!out_st.used_qbjp && !is_polyhedral_cad && !is_analytic_csg && !is_hybrid_cad_organic) {
        if (opt.use_jet_subdiv && tree.points.size() <= 12000 && tree.points.size() >= 64) {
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
                disk_alpha_eff = std::max(disk_alpha_eff, 3.6);
                out_st.disk_alpha_eff = disk_alpha_eff;
#ifdef P2M_HAS_CUDA
                if (use_ctx) gpu_ctx.upload_geometry(tree);
#endif
                calibrate_gwn_field(disk_alpha_eff);
                out_st.w_iso = w_iso;
                out_st.used_jet_subdiv = true;
            }
        } else if (opt.use_jet && !noise_adapted && tree.points.size() <= 150000) {
            p2m::refine_normals_quadric_jet(tree, nrm, 20,
                                            have_cpu_knn ? &gpu_knn_idx : nullptr,
                                            have_cpu_knn ? 14 : 0);
            calibrate_gwn_field(disk_alpha_eff);
            out_st.w_iso = w_iso;
        }
    }

    const bool use_direct_gpu_sparse =
#ifdef P2M_HAS_CUDA
        use_ctx && opt.use_gpu_sparse && opt.use_od && !opt.use_mls &&
        (!opt.use_peel_pinholes || opt.grid_N > 320) &&
        (!is_analytic_csg && !is_polyhedral_cad && !is_hybrid_cad_organic) &&
        (opt.force_sparse || opt.grid_N >= 128);
#else
        false;
#endif
    const bool use_legacy_sparse =
        (!use_direct_gpu_sparse) &&
        (!is_analytic_csg && !is_polyhedral_cad && !is_hybrid_cad_organic) &&
        (opt.force_sparse || opt.grid_N >= 192 || (opt.use_peel_pinholes && opt.grid_N >= 128));
    out_st.use_direct_gpu_sparse = use_direct_gpu_sparse;
    out_st.use_legacy_sparse = use_legacy_sparse;
    out_st.reported_N = use_direct_gpu_sparse ? (std::max(16, (opt.grid_N + 3) / 4) * 4) : opt.grid_N;

    p2m::TriMesh mesh;
    p2m::OctBSPStats st{};

    auto t_cont0 = std::chrono::steady_clock::now();

    if (is_polyhedral_cad && opt.use_brep) {
        if (auto cvx = p2m::try_extract_exact_convex_polyhedron(tree, dom_det, plane_cov, 1.0)) {
            mesh = std::move(*cvx);
            out_st.used_cad_lock = true;
            out_st.used_brep = true;
        }
    }
    // Phase 34: Non-convex exact PolyFit-Lite (FixedInt Global Plane-Arrangement BSP + Dinic s-t Min-Cut)
    // Fires for P in [5..16] high-geometric-coverage planar polyhedra (e.g. L-buildings, L-brackets)
    // with mandatory exact SI=BndE=NME=NMV=Deg=0 + 95th-percentile geometric fidelity gates.
    if (mesh.tris.empty() && opt.use_brep && opt.allow_cad_lock && !is_analytic_csg &&
        dom_det.size() >= 2 && dom_det.size() <= 16) {
        if (auto pf = p2m::try_extract_polyfit_lite(tree, nrm, dom_det, w_iso, disk_alpha_eff, 1.0, &out_st.pf_stats)) {
            mesh = std::move(*pf);
            out_st.used_cad_lock = true;
            out_st.used_brep = true;
            out_st.used_polyfit_lite = true;
        }
    }
    if (!mesh.tris.empty()) {
        // Exact convex B-Rep extracted in < 1 ms
    } else
#ifdef P2M_HAS_CUDA
    if (use_direct_gpu_sparse) {
        gpu_ctx.extract_sparse_od_gwn_kuhn(opt.grid_N, 1.0, w_iso, 0.5, mesh, &out_st.gk_stats);
        out_st.gpu_grid_ms = out_st.gk_stats.coarse_ms + out_st.gk_stats.fine_eval_ms;
        out_st.gpu_edge_ms = out_st.gk_stats.edge_root_ms;
        out_st.sparse_corners = out_st.gk_stats.fine_corners;
    } else if (use_legacy_sparse) {
        const int sub = 4;
        const int Nc = std::max(16, opt.grid_N / sub);
        const int N_eff = Nc * sub;
        const int Nc1 = Nc + 1;
        std::vector<double> cvals;
        double t_cg = 0.0, t_fg = 0.0;
        if (opt.use_od) {
            if (use_ctx) gpu_ctx.eval_od_gwn_grid(Nc, 1.0, w_iso, 0.5, cvals, &t_cg);
            else p2m::eval_od_gwn_grid_cuda(tree, nrm, Nc, 1.0, w_iso, 0.5, disk_alpha_eff, cvals, &t_cg, curv_ptr);
        }
        else p2m::eval_gwn_grid_cuda(tree, nrm, Nc, 1.0, w_iso, 0.5, cvals, &t_cg, true);

        auto cgidx = [Nc1](int ix, int iy, int iz) -> size_t {
            return (static_cast<size_t>(iz) * Nc1 + iy) * Nc1 + ix;
        };
        auto ccidx = [Nc](int ix, int iy, int iz) -> size_t {
            return (static_cast<size_t>(iz) * Nc + iy) * Nc + ix;
        };
        std::vector<uint8_t> coarse_active(static_cast<size_t>(Nc) * Nc * Nc, 0);
        for (int iz = 0; iz < Nc; ++iz)
            for (int iy = 0; iy < Nc; ++iy)
                for (int ix = 0; ix < Nc; ++ix) {
                    int inc = 0;
                    for (int c = 0; c < 8; ++c)
                        if (cvals[cgidx(ix + (c & 1), iy + ((c >> 1) & 1), iz + ((c >> 2) & 1))] < 0.0) ++inc;
                    if (inc == 0 || inc == 8) continue;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                int nx = ix + dx, ny = iy + dy, nz = iz + dz;
                                if (nx >= 0 && nx < Nc && ny >= 0 && ny < Nc && nz >= 0 && nz < Nc)
                                    coarse_active[ccidx(nx, ny, nz)] = 1;
                            }
                }
        auto fckey = [](int ix, int iy, int iz) noexcept -> uint64_t {
            return (static_cast<uint64_t>(iz) << 40) | (static_cast<uint64_t>(iy) << 20) | static_cast<uint64_t>(ix);
        };
        const double fh = 2.0 / static_cast<double>(N_eff);
        std::vector<std::array<int, 3>> fine_cells;
        std::unordered_map<uint64_t, uint32_t> corner_id_map;
        std::vector<p2m::Vec3d> query_pts;
        corner_id_map.reserve(1u << 20);
        query_pts.reserve(1u << 20);
        fine_cells.reserve(1u << 19);
        for (int cz = 0; cz < Nc; ++cz)
            for (int cy = 0; cy < Nc; ++cy)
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
        out_st.sparse_corners = query_pts.size();
        std::vector<double> fvals;
        if (opt.use_od) {
            if (use_ctx) gpu_ctx.eval_od_gwn_points(query_pts, w_iso, 0.5, fvals, &t_fg);
            else p2m::eval_od_gwn_points_cuda(tree, nrm, query_pts, w_iso, 0.5, disk_alpha_eff, fvals, &t_fg, curv_ptr);
        }
        else p2m::eval_gwn_points_cuda(tree, nrm, query_pts, w_iso, 0.5, fvals, &t_fg);
        out_st.gpu_grid_ms = t_cg + t_fg;

        // Phase 32: Sparse Narrow-Band HomotopyPeel-3D directly on N=128..320 GPU sparse corners!
        std::vector<uint8_t> peeled_corner(fvals.size(), 0);
        if (opt.use_peel_pinholes && !is_polyhedral_cad && N_eff <= 320) {
            std::vector<double> fvals_before = fvals;
            const double w_rad = std::max(2.10 * fh, 2.40 * mean_eps);
            out_st.peel_stats = p2m::peel_pinholes_sparse_exact(
                N_eff, Nc, 1.0, cvals, corner_id_map, fvals, &tree, w_rad, 2, 0.75);
            for (size_t i = 0; i < fvals.size(); ++i) {
                if ((fvals_before[i] >= 0.0) && (fvals[i] < 0.0)) peeled_corner[i] = 1u;
            }
        }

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
        std::unordered_map<uint64_t, double> edge_t_map;
        auto try_edge = [&](uint32_t u, uint32_t v) {
            double fu = fvals[u], fv = fvals[v];
            if ((fu < 0.0) == (fv < 0.0)) return;
            uint64_t lo = std::min(u, v), hi = std::max(u, v);
            uint64_t ek = (lo << 32) | hi;
            if (!seen_e.emplace(ek, 1).second) return;
            if (peeled_corner[u] || peeled_corner[v]) {
                // Healed pinhole edge: use exact linear zero-crossing so unhealed OD-GWN bisection never undoes healing!
                double fl = (u < v) ? fu : fv;
                double fh_v = (u < v) ? fv : fu;
                double t_lin = std::clamp(fl / (fl - fh_v), 0.05, 0.95);
                edge_t_map.emplace(ek, t_lin);
                return;
            }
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
        if (opt.use_od) {
            if (use_ctx) gpu_ctx.bisect_od_gwn_edges(w_iso, 0.5, ea, eb, efa, et, &out_st.gpu_edge_ms);
            else p2m::bisect_od_gwn_edges_cuda(tree, nrm, w_iso, 0.5, disk_alpha_eff, ea, eb, efa, et, &out_st.gpu_edge_ms, curv_ptr);
        }
        else p2m::bisect_gwn_edges_cuda(tree, nrm, w_iso, 0.5, ea, eb, efa, et, &out_st.gpu_edge_ms);
        edge_t_map.reserve(edge_t_map.size() + ekeys.size() * 2);
        for (size_t i = 0; i < ekeys.size(); ++i) edge_t_map.emplace(ekeys[i], et[i]);
        mesh = p2m::extract_sparse_narrowband_kuhn_mt(N_eff, 1.0, 1024, fine_cells, corner_id_map, fvals, edge_t_map);
    } else
#endif
    if (is_analytic_csg && (!sv_ver_cad_screen || (dom_det.size() >= 4 && plane_cov >= 0.45))) {
        out_st.used_analytic_csg = true;
        std::vector<double> gvals;
#ifdef P2M_HAS_CUDA
        if (use_ctx) gpu_ctx.eval_od_gwn_grid(opt.grid_N, 1.0, w_iso, 0.5, gvals, &out_st.gpu_grid_ms);
        else p2m::eval_od_gwn_grid_cuda(tree, nrm, opt.grid_N, 1.0, w_iso, 0.5, disk_alpha_eff, gvals, &out_st.gpu_grid_ms, curv_ptr);
#else
        const int N1 = opt.grid_N + 1;
        const double h = 2.0 / opt.grid_N;
        gvals.resize(static_cast<size_t>(N1) * N1 * N1);
        p2m::parallel_for_range(static_cast<size_t>(N1), 16, 2, [&](size_t z0, size_t z1) {
            for (size_t iz = z0; iz < z1; ++iz)
                for (int iy = 0; iy <= opt.grid_N; ++iy)
                    for (int ix = 0; ix <= opt.grid_N; ++ix) {
                        p2m::Vec3d qp{-1.0 + ix * h, -1.0 + iy * h, -1.0 + static_cast<int>(iz) * h};
                        double wv = opt.use_od
                            ? tree.eval_point_od(qp, nrm, disk_alpha_eff, 0.5, curv_ptr)
                            : tree.eval_point(qp, nrm, 0.5, false, false).w;
                        gvals[(iz * static_cast<size_t>(N1) + static_cast<size_t>(iy)) * static_cast<size_t>(N1) + static_cast<size_t>(ix)] = w_iso - wv;
                    }
        });
#endif
        p2m::AnalyticPrimitiveVHO avho;
        avho.build(tree, adet.prims);
        mesh = p2m::extract_analytic_csg_mesh(opt.grid_N, 1.0, gvals, avho, opt.use_brep, &out_st.used_brep);
    } else if (sv_ver_cad_screen) {
        // Phase 46: No exact Convex B-Rep / PolyFit-Lite / Weingarten-CSG matched -> run full 4-Pillar SV-VER++!
        return run_sv_ver_now();
    } else {
        // Phase 19: Non-convex exact-plane B-Rep CAD (e.g. L-bracket) collapses to exact minimal polyhedron
        // regardless of grid_N; when every anti-parallel plane pair is >= 4 cells thick at N=32 (>= 0.25)
        // or N=64 (>= 0.125), extracting exact PlaneD intersections on the coarser grid is 8-15x faster
        // and yields the exact same minimal B-Rep polyhedron!
        int eff_cad_N = opt.grid_N;
        if (is_polyhedral_cad && opt.allow_cad_lock && opt.use_brep && plane_cov >= 0.88 &&
            dom_det.size() >= 4 && opt.grid_N > 32) {
            double min_slab = 1e30;
            for (size_t a = 0; a < dom_det.size(); ++a) {
                for (size_t b = a + 1; b < dom_det.size(); ++b) {
                    if (p2m::dot(dom_det[a].normal, dom_det[b].normal) < -0.96) {
                        double sep = std::abs(p2m::dot(dom_det[a].normal, dom_det[a].point - dom_det[b].point));
                        if (sep > 1e-4 && sep < min_slab) min_slab = sep;
                    }
                }
            }
            if (min_slab >= 0.25) eff_cad_N = 32;
            else if (min_slab >= 0.125 && opt.grid_N > 64) eff_cad_N = 64;
        }
        const double eff_cell_h = 2.0 / static_cast<double>(eff_cad_N);

        std::vector<double> gvals;
        std::unordered_map<uint64_t, double> edge_t_map;
        std::unordered_map<uint64_t, p2m::Vec3d> edge_n_map;

        const double mls_radius = std::max(3.2 * mean_eps, 1.35 * eff_cell_h);
        const double mls_sigma = std::max(1.1 * mean_eps, 0.45 * eff_cell_h);
        (void)mls_radius; (void)mls_sigma;

#ifdef P2M_HAS_CUDA
        if (opt.use_mls) {
            p2m::eval_gwn_mls_grid_cuda(tree, nrm, eff_cad_N, 1.0, w_iso, 0.5,
                                        mls_radius, mls_sigma, mean_eps, gvals, &out_st.gpu_grid_ms);
            std::vector<uint64_t> ekeys;
            std::vector<p2m::Vec3d> ea, eb, en;
            std::vector<double> efa, et;
            collect_sign_change_edges(eff_cad_N, 1.0, gvals, ekeys, ea, eb, efa);
            p2m::bisect_gwn_mls_edges_cuda(tree, nrm, w_iso, 0.5,
                                           mls_radius, mls_sigma, mean_eps,
                                           ea, eb, efa, et, en, &out_st.gpu_edge_ms);
            edge_t_map.reserve(ekeys.size() * 2);
            edge_n_map.reserve(ekeys.size() * 2);
            for (size_t i = 0; i < ekeys.size(); ++i) {
                edge_t_map.emplace(ekeys[i], et[i]);
                edge_n_map.emplace(ekeys[i], en[i]);
            }
        } else if (opt.use_od) {
            if (use_ctx) gpu_ctx.eval_od_gwn_grid(eff_cad_N, 1.0, w_iso, 0.5, gvals, &out_st.gpu_grid_ms);
            else p2m::eval_od_gwn_grid_cuda(tree, nrm, eff_cad_N, 1.0, w_iso, 0.5, disk_alpha_eff, gvals, &out_st.gpu_grid_ms, curv_ptr);
            if (opt.use_peel_pinholes && !is_polyhedral_cad && !gvals.empty()) {
                const double w_rad = std::max(1.85 * eff_cell_h, 2.20 * mean_eps);
                out_st.peel_stats = p2m::peel_pinholes_homotopy_exact(gvals, eff_cad_N, 1.0, &tree, w_rad, 2, 0.75);
            }
            std::vector<uint64_t> ekeys;
            std::vector<p2m::Vec3d> ea, eb;
            std::vector<double> efa, et;
            collect_sign_change_edges(eff_cad_N, 1.0, gvals, ekeys, ea, eb, efa);
            if (use_ctx) gpu_ctx.bisect_od_gwn_edges(w_iso, 0.5, ea, eb, efa, et, &out_st.gpu_edge_ms);
            else p2m::bisect_od_gwn_edges_cuda(tree, nrm, w_iso, 0.5, disk_alpha_eff, ea, eb, efa, et, &out_st.gpu_edge_ms, curv_ptr);
            edge_t_map.reserve(ekeys.size() * 2);
            for (size_t i = 0; i < ekeys.size(); ++i) edge_t_map.emplace(ekeys[i], et[i]);
        } else {
            p2m::eval_gwn_grid_cuda(tree, nrm, eff_cad_N, 1.0, w_iso, 0.5, gvals, &out_st.gpu_grid_ms, true);
            std::vector<uint64_t> ekeys;
            std::vector<p2m::Vec3d> ea, eb;
            std::vector<double> efa, et;
            collect_sign_change_edges(eff_cad_N, 1.0, gvals, ekeys, ea, eb, efa);
            p2m::bisect_gwn_edges_cuda(tree, nrm, w_iso, 0.5, ea, eb, efa, et, &out_st.gpu_edge_ms);
            edge_t_map.reserve(ekeys.size() * 2);
            for (size_t i = 0; i < ekeys.size(); ++i) edge_t_map.emplace(ekeys[i], et[i]);
        }
#endif

        // CPU/WASM fallback dense grid + deterministic Top-Down Homotopy Peeling when requested!
        if (opt.use_peel_pinholes && !is_polyhedral_cad && gvals.empty() && eff_cad_N <= 192) {
            const int N1 = eff_cad_N + 1;
            gvals.resize(static_cast<size_t>(N1) * N1 * N1);
            p2m::parallel_for_range(static_cast<size_t>(N1), 16, 2, [&](size_t z0, size_t z1) {
                for (size_t iz = z0; iz < z1; ++iz)
                    for (int iy = 0; iy <= eff_cad_N; ++iy)
                        for (int ix = 0; ix <= eff_cad_N; ++ix) {
                            p2m::Vec3d qp{-1.0 + ix * eff_cell_h, -1.0 + iy * eff_cell_h, -1.0 + static_cast<int>(iz) * eff_cell_h};
                            double wv = opt.use_od
                                ? tree.eval_point_od(qp, nrm, disk_alpha_eff, 0.5, curv_ptr)
                                : tree.eval_point(qp, nrm, 0.5, false, false).w;
                            gvals[(iz * static_cast<size_t>(N1) + static_cast<size_t>(iy)) * static_cast<size_t>(N1) + static_cast<size_t>(ix)] = w_iso - wv;
                        }
            });
            const double w_rad = std::max(1.85 * eff_cell_h, 2.20 * mean_eps);
            out_st.peel_stats = p2m::peel_pinholes_homotopy_exact(gvals, eff_cad_N, 1.0, &tree, w_rad, 2, 0.75);
        }

        p2m::PointCloudGwnField gf;
        gf.field_name = "sota_run";
        gf.tree = &tree;
        gf.normals = &nrm;
        gf.w_iso = w_iso;
        gf.use_od = opt.use_od;
        gf.disk_alpha = disk_alpha_eff;
        gf.mean_curv = curv_ptr;

        std::vector<std::pair<p2m::Vec3d, p2m::Vec3d>> dom_pl;
        dom_pl.reserve(dom_det.size());
        for (const auto& dp : dom_det) dom_pl.push_back({dp.normal, dp.point});

        p2m::OctBSPOptions bo;
        bo.grid_res = eff_cad_N;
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

            if (opt.allow_cad_lock && plane_cov >= 0.78 && dom_det.size() >= 3) {
                out_st.used_cad_lock = true;
                locked_cells.resize(static_cast<size_t>(eff_cad_N) * eff_cad_N * eff_cad_N);
                const double pad = 1.05 * eff_cell_h;
                auto cidx = [N = eff_cad_N](int ix, int iy, int iz) -> size_t {
                    return (static_cast<size_t>(iz) * N + iy) * N + ix;
                };
                for (int pid = 0; pid < static_cast<int>(dom_det.size()); ++pid) {
                    const auto& dp = dom_det[pid];
                    int x0 = std::max(0, static_cast<int>(std::floor((dp.bbox_min.x - pad + 1.0) / eff_cell_h)));
                    int x1 = std::min(eff_cad_N - 1, static_cast<int>(std::floor((dp.bbox_max.x + pad + 1.0) / eff_cell_h)));
                    int y0 = std::max(0, static_cast<int>(std::floor((dp.bbox_min.y - pad + 1.0) / eff_cell_h)));
                    int y1 = std::min(eff_cad_N - 1, static_cast<int>(std::floor((dp.bbox_max.y + pad + 1.0) / eff_cell_h)));
                    int z0 = std::max(0, static_cast<int>(std::floor((dp.bbox_min.z - pad + 1.0) / eff_cell_h)));
                    int z1 = std::min(eff_cad_N - 1, static_cast<int>(std::floor((dp.bbox_max.z + pad + 1.0) / eff_cell_h)));
                    for (int iz = z0; iz <= z1; ++iz)
                        for (int iy = y0; iy <= y1; ++iy)
                            for (int ix = x0; ix <= x1; ++ix) {
                                double mn_s = 1e30, mx_s = -1e30;
                                for (int c = 0; c < 8; ++c) {
                                    p2m::Vec3d cp{
                                        -1.0 + (ix + (c & 1)) * eff_cell_h,
                                        -1.0 + (iy + ((c >> 1) & 1)) * eff_cell_h,
                                        -1.0 + (iz + ((c >> 2) & 1)) * eff_cell_h
                                    };
                                    double s = p2m::dot(dp.normal, cp - dp.point);
                                    mn_s = std::min(mn_s, s);
                                    mx_s = std::max(mx_s, s);
                                }
                                if (mn_s <= 1e-6 && mx_s >= -1e-6) locked_cells[cidx(ix, iy, iz)].push_back(pid);
                            }
                }
                if (opt.use_vho) {
                    vho.build(tree, dom_det);
                    bo.locked_subcell_oracle = [&vho](const p2m::Vec3d& wc) -> bool { return vho.is_inside(wc); };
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

        bool cad_already_clean = false;
        if (out_st.used_cad_lock && opt.use_brep) {
            if (opt.prune_dust && !opt.open_mode && mesh.tris.size() > 64) {
                p2m::prune_tiny_closed_components(mesh, 0.002, 0.005);
            }
            p2m::TriMesh collapsed = p2m::collapse_coplanar_halfedge_mesh(mesh, 1e-4, 4e-3);
            auto caud = p2m::audit_mesh_exact(collapsed);
            if (caud.self_intersections == 0 && caud.boundary_edges == 0 &&
                caud.non_manifold_edges == 0 && caud.degenerate_tris == 0 &&
                caud.num_tris > 0 && caud.num_tris < mesh.tris.size()) {
                mesh = std::move(collapsed);
                out_st.used_brep = true;
                cad_already_clean = true;
            }
        }
        if (out_st.used_cad_lock && !cad_already_clean && !dom_det.empty() && !gvals.empty()) {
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
                p2m::TriMesh fb = p2m::extract_analytic_csg_mesh(eff_cad_N, 1.0, gvals, pvho, opt.use_brep, &fb_brep);
                auto faud = p2m::audit_mesh_exact(fb);
                if (faud.self_intersections == 0 && faud.boundary_edges == 0 &&
                    faud.non_manifold_edges == 0 && faud.degenerate_tris == 0 &&
                    faud.num_tris > 0) {
                    mesh = std::move(fb);
                    out_st.used_analytic_csg = true;
                    out_st.used_brep = fb_brep;
                }
            }
        }
    }

    // Phase 15 (Track 4): optionally export oriented frame for next 4D temporal frame warm-start
    if (!opt.save_normals_path.empty()) {
        std::vector<p2m::Vec3d> world_pts(tree.points.size());
        const double inv_sc = (tf.scale > 1e-12) ? (1.0 / tf.scale) : 1.0;
        for (size_t i = 0; i < tree.points.size(); ++i) {
            world_pts[i] = tree.points[i] * inv_sc + tf.center;
        }
        p2m::save_oriented_frame_p2mn(opt.save_normals_path, world_pts, nrm);
    }

    if (opt.prune_dust && !opt.open_mode && mesh.tris.size() > 16) {
        out_st.pruned_dust_tris = p2m::prune_tiny_closed_components(mesh, 0.002, 0.005);
    }

    // Phase 16: Opt-in HybridCrease-Snap
    if (opt.use_hybrid_crease && !opt.open_mode && !out_st.used_qbjp && !is_polyhedral_cad && !is_analytic_csg &&
        !mesh.tris.empty() && tree.points.size() <= 150000) {
        mesh = p2m::snap_hybrid_sharp_creases(
            mesh, tree, nrm, cell_h, plane_cov, dom_det,
            have_cpu_knn ? &gpu_knn_idx : nullptr,
            have_cpu_knn ? 14 : 0, &out_st.hc_stats);
    }

    // Phase 18: Automatic Open-Surface Balloon Cap Detection (--auto-open)
    bool do_open_trim = opt.open_mode;
    const double max_supp = std::max(opt.open_mult * mean_eps, 1.5 * cell_h);
    if (!do_open_trim && opt.auto_open && !mesh.tris.empty()) {
        p2m::AutoOpenStats ao{};
        if (p2m::detect_open_surface_balloon(mesh, tree, max_supp, &ao)) {
            do_open_trim = true;
            out_st.auto_open_trig = true;
        }
    }

    if (do_open_trim && !mesh.tris.empty()) {
#ifdef P2M_HAS_CUDA
        if (use_ctx) {
            mesh = gpu_ctx.trim_open_surface_balloons(mesh, max_supp, &out_st.open_trimmed_tris);
        } else
#endif
        {
            mesh = p2m::trim_open_surface_balloons(mesh, tree, max_supp, &out_st.open_trimmed_tris);
        }
    }

    // Phase 20: Ultra-Smooth & Fine-Detail Zero-Defect Curved Surface Fairing (FairOD + AdaptSubdiv-OD)
    // Never touches exact polyhedral B-Rep or analytic Weingarten-CSG meshes!
    if (opt.use_fair && !is_polyhedral_cad && !is_analytic_csg && !out_st.used_brep &&
        !out_st.used_cad_lock && !opt.cad_mode && mesh.tris.size() >= 8) {
        const double fair_h = 2.0 / static_cast<double>(std::max(16, out_st.reported_N));
        const double probe_eps = std::max(1e-5, std::min(0.15 * fair_h, 0.85 * mean_eps));

        p2m::OdEvalFn eval_fn = [&](const std::vector<p2m::Vec3d>& qpts, std::vector<double>& out_f) {
#ifdef P2M_HAS_CUDA
            if (use_ctx && opt.use_od) {
                gpu_ctx.eval_od_gwn_points(qpts, w_iso, 0.5, out_f, nullptr);
                return;
            }
#endif
            out_f.resize(qpts.size());
            #pragma omp parallel for schedule(static) if(qpts.size() > 1024)
            for (int64_t i = 0; i < static_cast<int64_t>(qpts.size()); ++i) {
                double wv = opt.use_od
                    ? tree.eval_point_od(qpts[static_cast<size_t>(i)], nrm, disk_alpha_eff, 0.5, curv_ptr)
                    : tree.eval_point(qpts[static_cast<size_t>(i)], nrm, 0.5, false, false).w;
                out_f[static_cast<size_t>(i)] = w_iso - wv;
            }
        };

        p2m::OdProjectFn proj_fn = [&](const std::vector<p2m::Vec3d>& iv,
                                       const std::vector<p2m::Vec3d>& dirs,
                                       double max_sh,
                                       std::vector<p2m::Vec3d>& ov) {
#ifdef P2M_HAS_CUDA
            if (use_ctx && opt.use_od) {
                gpu_ctx.project_verts_od_gwn(iv, dirs, w_iso, 0.5, probe_eps, max_sh, ov, nullptr);
                return;
            }
#endif
            const size_t nv = iv.size();
            ov = iv;
            #pragma omp parallel for schedule(dynamic, 128) if(nv > 1024)
            for (int64_t ii = 0; ii < static_cast<int64_t>(nv); ++ii) {
                size_t i = static_cast<size_t>(ii);
                const p2m::Vec3d p0 = iv[i];
                const p2m::Vec3d d = dirs[i];
                double dm = p2m::norm(d);
                if (dm < 1e-8) continue;
                p2m::Vec3d dn = d / dm;
                auto eval_f = [&](double s) -> double {
                    p2m::Vec3d q = p0 + dn * s;
                    double wv = opt.use_od
                        ? tree.eval_point_od(q, nrm, disk_alpha_eff, 0.5, curv_ptr)
                        : tree.eval_point(q, nrm, 0.5, false, false).w;
                    return w_iso - wv;
                };
                double s = 0.0;
                double f = eval_f(0.0);
                if (std::abs(f) < 1e-5) continue;
                double dir_sign = (f > 0.0) ? -1.0 : 1.0;
                double step = std::min(probe_eps, 0.25 * max_sh);
                double s_lo = 0.0, f_lo = f;
                double s_hi = dir_sign * step, f_hi = eval_f(s_hi);
                if ((f_lo < 0.0) == (f_hi < 0.0)) {
                    double s_try = dir_sign * std::min(max_sh, 4.0 * step);
                    double f_try = eval_f(s_try);
                    if ((f_lo < 0.0) != (f_try < 0.0)) {
                        s_lo = s_hi; f_lo = f_hi; s_hi = s_try; f_hi = f_try;
                    } else {
                        if (std::abs(f_try) < std::abs(f_hi) && std::abs(f_try) < std::abs(f_lo)) s = s_try;
                        else if (std::abs(f_hi) < std::abs(f_lo)) s = s_hi;
                        ov[i] = p0 + dn * s;
                        continue;
                    }
                }
                for (int it = 0; it < 3; ++it) {
                    double denom = f_lo - f_hi;
                    double sm = (std::abs(denom) > 1e-9)
                        ? (s_lo + (s_hi - s_lo) * std::clamp(f_lo / denom, 0.08, 0.92))
                        : (0.5 * (s_lo + s_hi));
                    double fm = eval_f(sm);
                    if ((f_lo < 0.0) == (fm < 0.0)) { s_lo = sm; f_lo = fm; }
                    else { s_hi = sm; f_hi = fm; }
                    if (std::abs(fm) < 5e-5) break;
                }
                double denom = f_lo - f_hi;
                s = (std::abs(denom) > 1e-9)
                    ? (s_lo + (s_hi - s_lo) * std::clamp(f_lo / denom, 0.0, 1.0))
                    : (0.5 * (s_lo + s_hi));
                s = std::clamp(s, -max_sh, max_sh);
                ov[i] = p0 + dn * s;
            }
        };

        p2m::SmoothFairingOptions fopt;
        fopt.flip_passes = (mesh.tris.size() > 800000) ? std::min(opt.fair_flips, 1) : opt.fair_flips;
        fopt.fair_iters = (mesh.tris.size() > 800000) ? std::min(opt.fair_iters, 1) : opt.fair_iters;
        fopt.subdiv_iters = (mesh.tris.size() > 350000) ? 0 : opt.subdiv_iters;
        fopt.taubin_post_weight = 0.0;
        if (out_st.used_qbjp) {
            const bool heavy_n = (out_st.noise_ratio > 0.50) && (out_st.noise_ratio * mean_eps > 0.0060);
            if (opt.use_legacy_qbjp) {
                // Phase 21 legacy settings (for reproducible A/B comparison)
                fopt.bilateral_iters = heavy_n ? 12 : 6;
                fopt.bilateral_sigma_n = heavy_n ? 0.52 : 0.38;
                fopt.bilateral_anchor_w = 0.0;
            } else {
                // Phase 22 Final: Guided Data-Anchored Bilateral Fairing (SI=0 guaranteed!)
                // Smooth on flat/curved patches while preserving eyes, cheeks, ears & muscle ridges!
                fopt.bilateral_iters = heavy_n ? 9 : 6;
                fopt.bilateral_sigma_n = heavy_n ? 0.36 : 0.26;
                fopt.bilateral_anchor_w = heavy_n ? 0.05 : 0.10;
            }
            if (!opt.use_crease_snap || heavy_n) fopt.subdiv_iters = 0;
        }
        // Phase 31-32: Wire deterministic Strict-f=0 CreaseSnap-QEF & Exact-SI=0 Decimate into Classical OD-GWN!
        const bool is_heavy_for_cs = out_st.used_qbjp && (out_st.noise_ratio > 0.50) && (out_st.noise_ratio * mean_eps > 0.0060);
        fopt.enable_crease_snap = opt.use_crease_snap && !is_heavy_for_cs;
        fopt.enable_decimate = opt.use_decimate;
        fopt.decimate_ang_deg = opt.decimate_ang_deg;
        p2m::OdGradFn grad_fn = [&](const std::vector<p2m::Vec3d>& qpts, std::vector<p2m::Vec3d>& out_g) {
            const size_t nq = qpts.size();
            out_g.assign(nq, {0, 0, 0});
            if (nq == 0) return;
            const double d = std::max(1e-5, std::min(0.45 * fair_h, 1.10 * mean_eps));
            std::vector<p2m::Vec3d> probe(nq * 6);
            for (size_t i = 0; i < nq; ++i) {
                const auto& p = qpts[i];
                probe[i * 6 + 0] = {p.x + d, p.y, p.z};
                probe[i * 6 + 1] = {p.x - d, p.y, p.z};
                probe[i * 6 + 2] = {p.x, p.y + d, p.z};
                probe[i * 6 + 3] = {p.x, p.y - d, p.z};
                probe[i * 6 + 4] = {p.x, p.y, p.z + d};
                probe[i * 6 + 5] = {p.x, p.y, p.z - d};
            }
            std::vector<double> fv;
            eval_fn(probe, fv);
            for (size_t i = 0; i < nq; ++i) {
                p2m::Vec3d g{
                    fv[i * 6 + 0] - fv[i * 6 + 1],
                    fv[i * 6 + 2] - fv[i * 6 + 3],
                    fv[i * 6 + 4] - fv[i * 6 + 5]
                };
                double gm = p2m::norm(g);
                out_g[i] = (gm > 1e-12) ? (g / gm) : p2m::Vec3d{0, 0, 0};
            }
        };
        p2m::fair_and_refine_smooth_surface(mesh, fair_h, eval_fn, proj_fn, fopt, &out_st.fair_stats,
                                            fopt.enable_crease_snap ? &grad_fn : nullptr);
    }

    out_st.contour_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cont0).count();
    if (unnormalize_output) {
        p2m::unnormalize_mesh(mesh, tf);
        out_st.has_normalized_mesh = false;
    } else {
        out_st.has_normalized_mesh = true;
    }
    out_mesh = std::move(mesh);
    return !out_mesh.tris.empty();
}

static bool parse_tiles_arg(const std::string& s, int& tx, int& ty, int& tz) {
    std::string t = s;
    for (char& c : t) if (c == ',' || c == 'x' || c == 'X') c = ' ';
    std::istringstream ss(t);
    if (!(ss >> tx >> ty >> tz)) return false;
    return tx >= 1 && ty >= 1 && tz >= 1 && tx <= 64 && ty <= 64 && tz <= 64;
}

// Phase 24: Exact SI=0 Kuhn-6 + FairOD Extraction Bridge for Continuous Neural Implicit SDF Grids (.p2msdf)
struct TrilinearSdfGridField final : p2m::AnalyticField {
    int N = 0;
    double B = 1.0;
    double h = 1.0;
    const std::vector<double>* vals = nullptr;

    std::string name() const override { return "HyperManifold-SDF"; }
    double exact_volume() const override { return 0.0; }
    bool has_sharp_features() const override { return false; }
    void sample_ground_truth(std::vector<p2m::HermiteSample>&, std::vector<p2m::Vec3d>&) const override {}

    double sdf(const p2m::Vec3d& p) const override {
        const int N1 = N + 1;
        double fx = std::clamp((p.x + B) / h, 0.0, static_cast<double>(N) - 1e-9);
        double fy = std::clamp((p.y + B) / h, 0.0, static_cast<double>(N) - 1e-9);
        double fz = std::clamp((p.z + B) / h, 0.0, static_cast<double>(N) - 1e-9);
        int ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
        double tx = fx - ix, ty = fy - iy, tz = fz - iz;
        auto at = [&](int x, int y, int z) -> double {
            return (*vals)[(static_cast<size_t>(z) * N1 + y) * N1 + x];
        };
        double c00 = at(ix, iy, iz) * (1.0 - tx) + at(ix + 1, iy, iz) * tx;
        double c10 = at(ix, iy + 1, iz) * (1.0 - tx) + at(ix + 1, iy + 1, iz) * tx;
        double c01 = at(ix, iy, iz + 1) * (1.0 - tx) + at(ix + 1, iy, iz + 1) * tx;
        double c11 = at(ix, iy + 1, iz + 1) * (1.0 - tx) + at(ix + 1, iy + 1, iz + 1) * tx;
        double c0 = c00 * (1.0 - ty) + c10 * ty;
        double c1 = c01 * (1.0 - ty) + c11 * ty;
        return c0 * (1.0 - tz) + c1 * tz;
    }
};

static int run_sdf_grid_mode(const std::string& grid_path,
                             const std::string& ref_cloud_path,
                             const std::string& out_obj,
                             const std::string& out_ply,
                             const RunnerOptions& opt,
                             bool skip_audit) {
    auto t0 = std::chrono::steady_clock::now();
    std::ifstream is(grid_path, std::ios::binary);
    if (!is) {
        std::cerr << "Failed to open SDF grid: " << grid_path << "\n";
        return 1;
    }
    uint32_t magic = 0;
    int32_t N = 0;
    double B = 1.0, cx = 0.0, cy = 0.0, cz = 0.0, sc = 1.0;
    is.read(reinterpret_cast<char*>(&magic), 4);
    is.read(reinterpret_cast<char*>(&N), 4);
    is.read(reinterpret_cast<char*>(&B), 8);
    is.read(reinterpret_cast<char*>(&cx), 8);
    is.read(reinterpret_cast<char*>(&cy), 8);
    is.read(reinterpret_cast<char*>(&cz), 8);
    is.read(reinterpret_cast<char*>(&sc), 8);
    if (!is || magic != 0x46445332u || N < 8 || N > 512 || !(B > 0.0) || !(sc > 0.0)) {
        std::cerr << "Invalid .p2msdf header in: " << grid_path << "\n";
        return 1;
    }
    const size_t N1 = static_cast<size_t>(N) + 1;
    const size_t total = N1 * N1 * N1;
    std::vector<float> f32(total);
    is.read(reinterpret_cast<char*>(f32.data()), static_cast<std::streamsize>(total * sizeof(float)));
    if (!is) {
        std::cerr << "Truncated .p2msdf payload in: " << grid_path << "\n";
        return 1;
    }
    std::vector<double> gvals(total);
    for (size_t i = 0; i < total; ++i) gvals[i] = static_cast<double>(f32[i]);

    TrilinearSdfGridField gf;
    gf.N = N;
    gf.B = B;
    gf.h = (2.0 * B) / static_cast<double>(N);
    gf.vals = &gvals;

    p2m::OctBSPOptions bo;
    std::vector<double> gvals_base;
    int ext_N = (opt.sdf_extract_res >= 32 && opt.sdf_extract_res < N) ? opt.sdf_extract_res : N;
    if (ext_N < N) {
        const size_t eN1 = static_cast<size_t>(ext_N) + 1;
        gvals_base.resize(eN1 * eN1 * eN1);
        const double eh = (2.0 * B) / static_cast<double>(ext_N);
        #pragma omp parallel for schedule(static)
        for (int64_t iz = 0; iz <= ext_N; ++iz) {
            double z = -B + iz * eh;
            for (int64_t iy = 0; iy <= ext_N; ++iy) {
                double y = -B + iy * eh;
                size_t row = (static_cast<size_t>(iz) * eN1 + static_cast<size_t>(iy)) * eN1;
                for (int64_t ix = 0; ix <= ext_N; ++ix) {
                    gvals_base[row + static_cast<size_t>(ix)] = gf.sdf({-B + ix * eh, y, z});
                }
            }
        }
        bo.grid_res = ext_N;
        bo.domain_half = B;
        bo.precomputed_grid = &gvals_base;
    } else {
        bo.grid_res = N;
        bo.domain_half = B;
        bo.precomputed_grid = &gvals;
    }
    bo.flat_cos_thresh = 2.0;
    bo.sharp_cos_thresh = -2.0;
    bo.allow_unconditional_opposite = false;
    bo.probe_thin_cells = false;

    p2m::OctBSPStats ost{};
    p2m::TriMesh mesh = p2m::extract_octbsp_contouring(gf, bo, &ost);

    if (opt.prune_dust && mesh.tris.size() > 64) {
        p2m::prune_tiny_closed_components(mesh, 0.002, 0.005);
    }

    p2m::SmoothFairingStats fst{};
    if (opt.use_fair && mesh.tris.size() >= 8) {
        const double cell_h = (2.0 * B) / static_cast<double>(ext_N);
        p2m::OdEvalFn eval_fn = [&](const std::vector<p2m::Vec3d>& qpts, std::vector<double>& out_f) {
            out_f.resize(qpts.size());
            #pragma omp parallel for schedule(static) if(qpts.size() > 2048)
            for (int64_t i = 0; i < static_cast<int64_t>(qpts.size()); ++i) {
                out_f[static_cast<size_t>(i)] = gf.sdf(qpts[static_cast<size_t>(i)]);
            }
        };
        p2m::OdProjectFn proj_fn = [&](const std::vector<p2m::Vec3d>& iv,
                                       const std::vector<p2m::Vec3d>& dirs,
                                       double max_sh,
                                       std::vector<p2m::Vec3d>& ov) {
            const size_t nv = iv.size();
            ov = iv;
            #pragma omp parallel for schedule(static) if(nv > 2048)
            for (int64_t ii = 0; ii < static_cast<int64_t>(nv); ++ii) {
                size_t i = static_cast<size_t>(ii);
                p2m::Vec3d p0 = iv[i], d = dirs[i];
                double dm = p2m::norm(d);
                if (dm < 1e-8) continue;
                p2m::Vec3d dn = d / dm;
                double f0 = gf.sdf(p0);
                if (std::abs(f0) < 1e-6) continue;
                double s_lo = 0.0, f_lo = f0;
                double dir_s = (f0 > 0.0) ? -1.0 : 1.0;
                double s_hi = dir_s * std::min(max_sh, 0.5 * cell_h);
                double f_hi = gf.sdf(p0 + dn * s_hi);
                if ((f_lo < 0.0) == (f_hi < 0.0)) {
                    double s_try = dir_s * max_sh;
                    double f_try = gf.sdf(p0 + dn * s_try);
                    if ((f_lo < 0.0) != (f_try < 0.0)) { s_lo = s_hi; f_lo = f_hi; s_hi = s_try; f_hi = f_try; }
                    else continue;
                }
                for (int it = 0; it < 6; ++it) {
                    double sm = 0.5 * (s_lo + s_hi);
                    double fm = gf.sdf(p0 + dn * sm);
                    if ((f_lo < 0.0) == (fm < 0.0)) { s_lo = sm; f_lo = fm; }
                    else { s_hi = sm; f_hi = fm; }
                }
                double denom = f_lo - f_hi;
                double s = (std::abs(denom) > 1e-12) ? (s_lo + (s_hi - s_lo) * std::clamp(f_lo / denom, 0.0, 1.0)) : (0.5 * (s_lo + s_hi));
                ov[i] = p0 + dn * std::clamp(s, -max_sh, max_sh);
            }
        };
        p2m::SmoothFairingOptions fopt;
        fopt.flip_passes = (mesh.tris.size() > 600000) ? std::min(opt.fair_flips, 1) : opt.fair_flips;
        fopt.fair_iters = (mesh.tris.size() > 600000) ? std::min(opt.fair_iters, 1) : opt.fair_iters;
        fopt.subdiv_iters = opt.subdiv_iters;
        if (ext_N < N && fopt.subdiv_iters > 0) {
            fopt.subdiv_curv_deg = 12.0;
            fopt.subdiv_resid_frac = 0.12 * cell_h;
            fopt.max_split_frac = 0.35;
        }
        fopt.taubin_post_weight = 0.0;
        fopt.bilateral_iters = 0;
        fopt.enable_crease_snap = opt.use_crease_snap;
        fopt.enable_decimate = opt.use_decimate;
        fopt.decimate_ang_deg = opt.decimate_ang_deg;
        p2m::OdGradFn grad_fn = [&](const std::vector<p2m::Vec3d>& qpts, std::vector<p2m::Vec3d>& out_g) {
            out_g.resize(qpts.size());
            const double d = 0.80 * gf.h;
            #pragma omp parallel for schedule(static) if(qpts.size() > 2048)
            for (int64_t i = 0; i < static_cast<int64_t>(qpts.size()); ++i) {
                const p2m::Vec3d& p = qpts[static_cast<size_t>(i)];
                double gx = gf.sdf({p.x + d, p.y, p.z}) - gf.sdf({p.x - d, p.y, p.z});
                double gy = gf.sdf({p.x, p.y + d, p.z}) - gf.sdf({p.x, p.y - d, p.z});
                double gz = gf.sdf({p.x, p.y, p.z + d}) - gf.sdf({p.x, p.y, p.z - d});
                p2m::Vec3d g{gx, gy, gz};
                double gm = p2m::norm(g);
                out_g[static_cast<size_t>(i)] = (gm > 1e-12) ? (g / gm) : p2m::Vec3d{0, 0, 0};
            }
        };
        p2m::fair_and_refine_smooth_surface(mesh, cell_h, eval_fn, proj_fn, fopt, &fst,
                                            opt.use_crease_snap ? &grad_fn : nullptr);
    }

    // Phase 31: Optional Open-Surface Balloon Trimming & RGB Color Transfer on --sdf-grid using --in ref cloud!
    size_t open_trimmed_tris = 0;
    bool auto_open_trig = false;
    p2m::NormTransform tf{{cx, cy, cz}, sc};
    p2m::PointCloudData ref_cloud;
    bool has_ref_cloud = (!ref_cloud_path.empty() && p2m::load_point_cloud_auto(ref_cloud_path, ref_cloud) && ref_cloud.pts.size() >= 4);
    if (has_ref_cloud && (opt.open_mode || opt.auto_open) && !mesh.tris.empty()) {
        std::vector<p2m::Vec3d> rpts_norm(ref_cloud.pts.size());
        for (size_t i = 0; i < ref_cloud.pts.size(); ++i) {
            rpts_norm[i] = (ref_cloud.pts[i] - tf.center) / tf.scale;
        }
        p2m::MortonTreecode rtree;
        rtree.build(rpts_norm, 16, 12);
        rtree.estimate_areas_and_eps(8, 1.05);
        double r_eps = 0.0;
        for (double e : rtree.eps) r_eps += e;
        r_eps /= static_cast<double>(std::max<size_t>(1, rtree.eps.size()));
        const double max_supp = std::max(opt.open_mult * r_eps, 1.8 * (2.0 * B / static_cast<double>(ext_N)));
        bool do_trim = opt.open_mode;
        if (!do_trim && opt.auto_open) {
            p2m::AutoOpenStats ao{};
            if (p2m::detect_open_surface_balloon(mesh, rtree, max_supp, &ao)) {
                do_trim = true;
                auto_open_trig = true;
            }
        }
        if (do_trim) {
            mesh = p2m::trim_open_surface_balloons(mesh, rtree, max_supp, &open_trimmed_tris);
        }
    }

    p2m::TopologyAuditResult aud{};
    if (!skip_audit) aud = p2m::audit_mesh_exact(mesh);
    else aud.num_tris = mesh.tris.size();

    p2m::unnormalize_mesh(mesh, tf);
    if (has_ref_cloud && ref_cloud.colors.size() == ref_cloud.pts.size() && !ref_cloud.colors.empty() && !mesh.verts.empty()) {
        p2m::transfer_vertex_colors(mesh, ref_cloud.pts, ref_cloud.colors, 3);
    }

    if (!out_obj.empty() && !mesh.write_obj(out_obj)) return 1;
    if (!out_ply.empty() && !mesh.write_ply(out_ply)) return 1;

    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(2)
              << "{\"method\":\"HyperManifold-SDF+Kuhn6" << (fst.applied ? "+FairOD" : "")
              << "\",\"res\":" << N
              << ",\"tris\":" << mesh.tris.size()
              << ",\"verts\":" << mesh.verts.size()
              << ",\"total_ms\":" << total_ms
              << ",\"si\":" << aud.self_intersections
              << ",\"bnd_e\":" << aud.boundary_edges
              << ",\"nme\":" << aud.non_manifold_edges
              << ",\"deg\":" << aud.degenerate_tris
              << ",\"chi\":" << aud.euler_chi
              << ",\"mean_min_ang\":" << fst.after_q.mean_min_angle_deg
              << ",\"sliver_pct\":" << fst.after_q.sliver_pct_15deg
              << ",\"crease_snapped\":" << fst.crease_snapped_edges
              << ",\"decimated_edges\":" << fst.decimated_edges
              << ",\"open_trimmed\":" << open_trimmed_tris
              << ",\"auto_open_trig\":" << (auto_open_trig ? "true" : "false")
              << "}\n";
    return 0;
}

static int run_one_cli(int argc, char** argv) {
    std::string in_path, sdf_grid_path, out_obj, out_ply;
    RunnerOptions opt;
    bool skip_audit = false;

    // Phase 18 Real-World General Point-Cloud CLI Options
    int sor_mode = 1;  // 0 = --no-sor, 1 = auto-sor (default, N<=200K fast probe), 2 = forced --sor
    double sor_sigma = 2.5;
    int lidar_override = 0;  // 0 = auto (.bin), 1 = forced --lidar, -1 = --no-lidar
    p2m::SensorLatticeMeshOptions lidar_opt{};
    p2m::SpatialTilingOptions tile_opt{};
    int tile_res = 64;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        try {
            if ((a == "--ply" || a == "--in") && i + 1 < argc) in_path = argv[++i];
            else if (a == "--sdf-grid" && i + 1 < argc) sdf_grid_path = argv[++i];
            else if (a == "--extract-res" && i + 1 < argc) opt.sdf_extract_res = std::stoi(argv[++i]);
            else if (a == "--out" && i + 1 < argc) out_obj = argv[++i];
            else if (a == "--out-ply" && i + 1 < argc) out_ply = argv[++i];
            else if (a == "--res" && i + 1 < argc) opt.grid_N = std::stoi(argv[++i]);
            else if (a == "--cad") opt.cad_mode = true;
            else if (a == "--mls") { opt.use_mls = true; opt.use_od = false; }
            else if (a == "--od-gwn") { opt.use_od = true; opt.use_mls = false; }
            else if (a == "--flat-od") { opt.use_od = true; opt.use_qod = false; opt.use_mls = false; }
            else if (a == "--qod") { opt.use_od = true; opt.use_qod = true; opt.use_mls = false; }
            else if (a == "--iso-gwn") { opt.use_od = false; opt.use_qod = false; opt.use_mls = false; }
            else if (a == "--disk-alpha" && i + 1 < argc) opt.disk_alpha = std::stod(argv[++i]);
            else if (a == "--no-patch") opt.use_patch = false;
            else if (a == "--no-adapt") opt.auto_noise_adapt = false;
            else if (a == "--no-cad-lock") opt.allow_cad_lock = false;
            else if (a == "--no-vho") opt.use_vho = false;
            else if (a == "--no-peel") opt.use_peel = false;
            else if (a == "--no-brep") opt.use_brep = false;
            else if (a == "--jet") opt.use_jet = true;
            else if (a == "--no-jet") opt.use_jet = false;
            else if (a == "--no-qbjp") opt.use_qbjp = false;
            else if (a == "--legacy-qbjp") opt.use_legacy_qbjp = true;
            else if (a == "--no-jet-subdiv") opt.use_jet_subdiv = false;
            else if (a == "--hybrid-crease") opt.use_hybrid_crease = true;
            else if (a == "--no-hybrid-crease") opt.use_hybrid_crease = false;
            else if (a == "--prev-normals" && i + 1 < argc) opt.prev_normals_path = argv[++i];
            else if (a == "--save-normals" && i + 1 < argc) opt.save_normals_path = argv[++i];
            else if (a == "--warm-iters" && i + 1 < argc) opt.warm_iters = std::clamp(std::stoi(argv[++i]), 0, 8);
            else if (a == "--hybrid") opt.use_hybrid = true;
            else if (a == "--no-hybrid") opt.use_hybrid = false;
            else if (a == "--analytic-csg") opt.use_analytic_csg = true;
            else if (a == "--no-analytic-csg") opt.use_analytic_csg = false;
            else if (a == "--gpu-sparse") opt.use_gpu_sparse = true;
            else if (a == "--no-gpu-sparse") opt.use_gpu_sparse = false;
            else if (a == "--no-gpu-pca") opt.use_gpu_pca = false;
            else if (a == "--sparse") opt.force_sparse = true;
            else if (a == "--skip-audit") skip_audit = true;
            else if (a == "--open") opt.open_mode = true;
            else if (a == "--auto-open") opt.auto_open = true;
            else if (a == "--no-auto-open") opt.auto_open = false;
            else if (a == "--open-mult" && i + 1 < argc) opt.open_mult = std::stod(argv[++i]);
            else if (a == "--no-prune") opt.prune_dust = false;
            else if (a == "--smooth" || a == "--fair") opt.use_fair = true;
            else if (a == "--no-fair" || a == "--no-smooth") opt.use_fair = false;
            else if (a == "--fair-iters" && i + 1 < argc) { opt.use_fair = true; opt.fair_iters = std::clamp(std::stoi(argv[++i]), 0, 5); }
            else if (a == "--fair-flips" && i + 1 < argc) { opt.use_fair = true; opt.fair_flips = std::clamp(std::stoi(argv[++i]), 0, 4); }
            else if (a == "--detail") { opt.use_fair = true; opt.subdiv_iters = std::max(opt.subdiv_iters, 1); }
            else if (a == "--crease-snap") { opt.use_fair = true; opt.use_crease_snap = true; opt.subdiv_iters = std::max(opt.subdiv_iters, 1); }
            else if (a == "--decimate") { opt.use_fair = true; opt.use_decimate = true; }
            else if (a == "--decimate-ang" && i + 1 < argc) { opt.use_fair = true; opt.use_decimate = true; opt.decimate_ang_deg = std::clamp(std::stod(argv[++i]), 0.5, 10.0); }
            else if (a == "--peel-pinholes") { opt.use_peel_pinholes = true; }
            else if (a == "--udf") { opt.use_udf = true; }
            else if (a == "--viscous") { opt.use_viscous = true; }
            else if (a == "--viscous-auto") { opt.use_viscous = true; opt.use_viscous_auto = true; }
            else if (a == "--sv-ver") { opt.use_sv_ver = true; }
            else if (a == "--sv-ver-no-adapt") { opt.use_sv_ver = true; opt.sv_ver_adapt = false; }
            else if (a == "--sv-ver-no-aniso") { opt.use_sv_ver = true; opt.sv_ver_aniso = false; }
            else if (a == "--sv-ver-no-zopen") { opt.use_sv_ver = true; opt.sv_ver_zopen = false; }
            else if (a == "--sv-ver-4x") { opt.use_sv_ver = true; opt.sv_ver_4x = true; }
            else if (a == "--sv-ver-no-4x") { opt.use_sv_ver = true; opt.sv_ver_4x = false; }
            else if (a == "--sv-ver-no-peel") { opt.use_sv_ver = true; opt.sv_ver_peel = false; }
            else if (a == "--sv-ver-no-groove") { opt.use_sv_ver = true; opt.sv_ver_groove = false; }
            else if (a == "--fast" || a == "--sv-ver-fast") { opt.sv_ver_fast = true; }
            else if (a == "--viscosity" && i + 1 < argc) { opt.use_viscous = true; opt.viscosity = std::clamp(std::stod(argv[++i]), 0.0, 1.0); }
            else if (a == "--viscous-blank") { opt.use_viscous = true; opt.viscous_blank = true; }
            else if (a == "--paste-recipe" && i + 1 < argc) { opt.use_viscous = true; opt.paste_recipe_path = argv[++i]; }
            else if (a == "--save-recipe" && i + 1 < argc) { opt.use_viscous = true; opt.save_recipe_path = argv[++i]; }
            else if (a == "--subdiv" && i + 1 < argc) { opt.use_fair = true; opt.subdiv_iters = std::clamp(std::stoi(argv[++i]), 0, 2); }
            else if (a == "--sor") sor_mode = 2;
            else if (a == "--auto-sor") sor_mode = 1;
            else if (a == "--no-sor") sor_mode = 0;
            else if (a == "--sor-sigma" && i + 1 < argc) sor_sigma = std::stod(argv[++i]);
            else if (a == "--lidar") lidar_override = 1;
            else if (a == "--no-lidar") lidar_override = -1;
            else if (a == "--lidar-azim" && i + 1 < argc) lidar_opt.azim_bins = std::stoi(argv[++i]);
            else if (a == "--lidar-max-edge" && i + 1 < argc) lidar_opt.max_edge_len_m = std::stod(argv[++i]);
            else if (a == "--lidar-max-ratio" && i + 1 < argc) lidar_opt.max_depth_ratio = std::stod(argv[++i]);
            else if (a == "--tile-size" && i + 1 < argc) tile_opt.tile_size = std::stod(argv[++i]);
            else if (a == "--tiles" && i + 1 < argc) {
                if (!parse_tiles_arg(argv[++i], tile_opt.tiles_x, tile_opt.tiles_y, tile_opt.tiles_z)) {
                    std::cerr << "Invalid --tiles format (expected Nx,Ny,Nz)\n";
                    return 1;
                }
            }
            else if (a == "--tile-res" && i + 1 < argc) tile_res = std::stoi(argv[++i]);
            else if (a == "--tile-halo" && i + 1 < argc) tile_opt.halo_frac = std::stod(argv[++i]);
            else {
                std::cerr << "Unknown or incomplete argument: " << a << "\n";
                return 1;
            }
        } catch (const std::exception& e) {
            std::cerr << "Invalid argument for " << a << ": " << e.what() << "\n";
            return 1;
        }
    }
    if (!sdf_grid_path.empty()) {
        if (out_obj.empty() && out_ply.empty()) {
            std::cerr << "Usage: p2m_sota_runner --sdf-grid <in.p2msdf> --out <out.obj> [--smooth]\n";
            return 1;
        }
        return run_sdf_grid_mode(sdf_grid_path, in_path, out_obj, out_ply, opt, skip_audit);
    }
    if (in_path.empty() || (out_obj.empty() && out_ply.empty())) {
        std::cerr << "Usage: p2m_sota_runner --in|--ply <in.{ply,las,xyz,bin}> --out <out.obj> [--out-ply <out.ply>] [--res N ...]\n";
        return 1;
    }
    if (opt.grid_N < 8 || opt.grid_N > 1024 || tile_res < 8 || tile_res > 512 || !(opt.disk_alpha > 0.0)) {
        std::cerr << "Invalid parameters: --res in [8,1024], --tile-res in [8,512], --disk-alpha > 0.\n";
        return 1;
    }

    auto t_wall0 = std::chrono::steady_clock::now();
#ifdef P2M_HAS_CUDA
    // Phase 19: Warm up CUDA driver context asynchronously during file I/O + Morton tree build!
    if (opt.use_gpu_pca && lidar_override != 1) {
        start_cuda_warmup_async();
    }
#endif

    p2m::PointCloudData cloud;
    if (!p2m::load_point_cloud_auto(in_path, cloud) || cloud.pts.size() < 4) {
#ifdef P2M_HAS_CUDA
        wait_cuda_warmup();
#endif
        std::cerr << "Failed to load valid point cloud (>= 4 finite points): " << in_path << "\n";
        return 1;
    }
    const bool has_rgb = (cloud.colors.size() == cloud.pts.size() && !cloud.colors.empty());
    const bool use_lidar = (lidar_override == 1) || (lidar_override == 0 && cloud.is_lidar_scan);
    const bool use_tiling = (!use_lidar) && (tile_opt.tile_size > 0.0 || (tile_opt.tiles_x * tile_opt.tiles_y * tile_opt.tiles_z > 1));

    auto t_total0 = std::chrono::steady_clock::now();
    p2m::TriMesh mesh;
    SingleRunStats st{};
    p2m::SorStats sor_st{};
    p2m::SpatialTilingStats tile_st{};
    p2m::SensorLatticeMeshStats lidar_st{};
    bool audit_in_normalized = false;

    if (use_lidar) {
        mesh = p2m::reconstruct_lidar_sensor_lattice(cloud.pts, lidar_opt, &lidar_st);
    } else {
        // Optional Statistical Outlier Removal (forced --sor on any size; auto-sor on N <= 200K with fast 4K probe)
        if (sor_mode == 2 || (sor_mode == 1 && cloud.pts.size() <= 200000)) {
            p2m::statistical_outlier_removal(cloud.pts, cloud.colors, sor_mode == 1, sor_sigma, 12, &sor_st);
        }

        if (use_tiling) {
            RunnerOptions topt = opt;
            topt.grid_N = tile_res;
            topt.open_mode = true;
            topt.auto_open = false;
            topt.allow_cad_lock = false;
            topt.use_brep = false;
            topt.use_analytic_csg = false;
            topt.use_hybrid = false;
            topt.use_hybrid_crease = false;
            topt.prune_dust = false;

            p2m::reconstruct_spatial_tiles(
                cloud.pts, tile_opt,
                [&](const std::vector<p2m::Vec3d>& tpts, p2m::TriMesh& tmesh) -> bool {
                    SingleRunStats tst{};
                    bool ok = reconstruct_single_cloud(tpts, topt, tmesh, tst, true);
                    st.tree_ms += tst.tree_ms;
                    st.gpu_pca_ms += tst.gpu_pca_ms;
                    st.patch_ms += tst.patch_ms;
                    st.gpu_diff_ms += tst.gpu_diff_ms;
                    st.contour_ms += tst.contour_ms;
                    st.gpu_grid_ms += tst.gpu_grid_ms;
                    st.gpu_edge_ms += tst.gpu_edge_ms;
                    st.open_trimmed_tris += tst.open_trimmed_tris;
                    return ok;
                },
                mesh, &tile_st);
            st.reported_N = tile_res;
        } else {
            reconstruct_single_cloud(cloud.pts, opt, mesh, st, false);
            audit_in_normalized = st.has_normalized_mesh;
        }
    }

    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
    double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();
#ifdef P2M_HAS_CUDA
    wait_cuda_warmup();
#endif

    p2m::TopologyAuditResult aud{};
    if (!skip_audit) {
        aud = p2m::audit_mesh_exact(mesh);
    } else {
        aud.num_tris = mesh.tris.size();
    }
    if (audit_in_normalized) {
        p2m::unnormalize_mesh(mesh, st.tf);
    }

    // Phase 18: Inverse-distance weighted RGB vertex color transfer in world space
    if (has_rgb && !mesh.verts.empty()) {
        p2m::transfer_vertex_colors(mesh, cloud.pts, cloud.colors, 3);
    }

    if (!out_obj.empty() && !mesh.write_obj(out_obj)) {
        std::cerr << "Failed to write output OBJ: " << out_obj << "\n";
        return 1;
    }
    if (!out_ply.empty() && !mesh.write_ply(out_ply)) {
        std::cerr << "Failed to write output PLY: " << out_ply << "\n";
        return 1;
    }

    std::string method_str;
    if (use_lidar) {
        method_str = "SensorLattice-LiDAR";
    } else if (st.used_sv_ver) {
        std::ostringstream ss;
        ss << "SV-VER++";
        if (st.sv_ver_stats.used_zero_thick_open) ss << "-Open0T";
        else {
            if (st.sv_ver_stats.used_anisotropic) ss << "-Aniso";
            if (st.sv_ver_stats.subdiv_4x_edges > 0) ss << "-Adapt4x";
            else if (st.sv_ver_stats.used_adaptive_2x) ss << "-Adapt2x";
        }
        ss << "+N" << st.sv_ver_stats.base_N << "to" << st.sv_ver_stats.local_eff_N;
        method_str = ss.str();
    } else if (st.used_viscous) {
        std::ostringstream vs;
        if (st.used_viscous_auto) {
            vs << "AutoViscousPainter+N" << st.reported_N << "+Strokes(" << st.viscous_strokes_applied << ")";
        } else {
            vs << "ViscousEnvelope(v=" << std::fixed << std::setprecision(2) << opt.viscosity << ")+N" << st.reported_N;
            if (st.viscous_strokes_applied > 0) vs << "+Edits(" << st.viscous_strokes_applied << ")";
        }
        method_str = vs.str();
    } else if (st.used_udf) {
        method_str = "EdgeCanonical-MeshUDF+N" + std::to_string(st.reported_N);
    } else if (use_tiling) {
        method_str = "Tiled-" + std::to_string(tile_st.tiles_x) + "x" +
                     std::to_string(tile_st.tiles_y) + "x" + std::to_string(tile_st.tiles_z) +
                     "+OD-GWN+N" + std::to_string(tile_res);
    } else {
        std::string mode_tag;
        if (st.used_polyfit_lite) mode_tag = "PolyFitLiteBRep+";
        else if (st.used_brep) mode_tag = "BRepCAD+";
        else if (st.use_direct_gpu_sparse) mode_tag = "GpuBrickKuhn+";
        else if (st.use_legacy_sparse) mode_tag = "LegacySparse+";
        else if (st.used_analytic_csg) mode_tag = "WeingartenCSG+";
        else if (st.used_cad_lock) mode_tag = opt.use_vho ? "VHO-LockCAD+" : "LockCAD+";
#ifdef P2M_HAS_CUDA
        else if (st.used_curv) mode_tag = "QOD-GWN+";
        else if (opt.use_od) mode_tag = "OD-GWN+";
        else if (opt.use_mls) mode_tag = "MLS+";
        else mode_tag = "IsoGWN+";
#else
        else if (opt.use_od) mode_tag = "OD-GWN-CPU+";
        else mode_tag = "IsoGWN-CPU+";
#endif
        method_str = std::string(opt.use_patch ? "PatchDWG+" : "DWG+") + mode_tag + "N" + std::to_string(st.reported_N);
    }

    std::cout << "{\"method\":\"" << method_str
              << "\",\"total_ms\":" << std::fixed << std::setprecision(1) << total_ms
              << ",\"wall_ms\":" << wall_ms
              << ",\"tree_ms\":" << st.tree_ms
              << ",\"gpu_pca_ms\":" << st.gpu_pca_ms
              << ",\"patch_ms\":" << st.patch_ms
              << ",\"gpu_diff_ms\":" << st.gpu_diff_ms
              << ",\"prim_ms\":" << st.prim_ms
              << ",\"contour_ms\":" << st.contour_ms
              << ",\"gpu_grid_ms\":" << st.gpu_grid_ms
              << ",\"gpu_edge_ms\":" << st.gpu_edge_ms
#ifdef P2M_HAS_CUDA
              << ",\"gk_coarse_ms\":" << st.gk_stats.coarse_ms
              << ",\"gk_fine_ms\":" << st.gk_stats.fine_eval_ms
              << ",\"gk_edge_ms\":" << st.gk_stats.edge_root_ms
              << ",\"gk_tri_ms\":" << st.gk_stats.tri_emit_ms
              << ",\"gk_d2h_ms\":" << st.gk_stats.d2h_ms
              << ",\"gk_bricks\":" << st.gk_stats.active_bricks
#endif
              << ",\"dom_planes\":" << st.dom_planes
              << ",\"plane_cov\":" << std::setprecision(3) << st.plane_cov
              << ",\"a_planes\":" << st.adet.num_planes
              << ",\"a_cyls\":" << st.adet.num_cylinders
              << ",\"a_sphs\":" << st.adet.num_spheres
              << ",\"a_cov\":" << st.adet.total_coverage
              << ",\"large_patches\":" << st.n_large_patches
              << ",\"med_plan\":" << st.med_planarity
              << ",\"w_iso\":" << st.w_iso
              << ",\"mean_eps\":" << st.mean_eps
              << ",\"noise_ratio\":" << st.noise_ratio
              << ",\"disk_alpha_eff\":" << st.disk_alpha_eff
              << ",\"used_qbjp\":" << (st.used_qbjp ? "true" : "false")
              << ",\"used_jet_subdiv\":" << (st.used_jet_subdiv ? "true" : "false")
              << ",\"used_warm_4d\":" << (st.used_warm_4d ? "true" : "false")
              << ",\"advect_ms\":" << st.t4d_stats.advect_ms
              << ",\"t4d_coh\":" << st.t4d_stats.coherence_frac
              << ",\"morton_fastpath\":" << (st.morton_fastpath ? "true" : "false")
              << ",\"hc_trig\":" << (st.hc_stats.triggered ? "true" : "false")
              << ",\"hc_ok\":" << (st.hc_stats.accepted ? "true" : "false")
              << ",\"hc_edges\":" << st.hc_stats.snapped_edge_verts
              << ",\"hc_corners\":" << st.hc_stats.snapped_corner_verts
              << ",\"hc_ms\":" << st.hc_stats.snap_ms
              << ",\"pruned_dust\":" << st.pruned_dust_tris
              << ",\"open_trimmed\":" << st.open_trimmed_tris
              << ",\"analytic_csg\":" << (st.used_analytic_csg ? "true" : "false")
              << ",\"cad_lock\":" << (st.used_cad_lock ? "true" : "false")
              << ",\"brep\":" << (st.used_brep ? "true" : "false")
              << ",\"polyfit_lite\":" << (st.used_polyfit_lite ? "true" : "false")
              << ",\"viscous\":" << (st.used_viscous ? "true" : "false")
              << ",\"viscous_auto\":" << (st.used_viscous_auto ? "true" : "false")
              << ",\"auto_holes\":" << st.viscous_auto_plan.detected_holes
              << ",\"auto_noisy\":" << st.viscous_auto_plan.detected_noisy_patches
              << ",\"auto_relief\":" << st.viscous_auto_plan.detected_relief_patches
              << ",\"auto_noise_score\":" << std::setprecision(3) << st.viscous_auto_plan.global_noise_score
              << ",\"viscosity\":" << std::setprecision(2) << opt.viscosity
              << ",\"viscous_open_sheet\":" << (st.viscous_init.detected_open_sheet ? "true" : "false")
              << ",\"viscous_bridge_r\":" << std::setprecision(4) << st.viscous_init.bridge_radius
              << ",\"viscous_strokes\":" << st.viscous_strokes_applied
              << ",\"sv_ver\":" << (st.used_sv_ver ? "true" : "false")
              << ",\"sv_eff_N\":" << st.sv_ver_stats.eff_N
              << ",\"sv_local_N\":" << st.sv_ver_stats.local_eff_N
              << ",\"sv_pde_ms\":" << std::setprecision(1) << st.sv_ver_stats.pde_ms
              << ",\"sv_refine_ms\":" << st.sv_ver_stats.refine_ms
              << ",\"sv_bricks\":" << st.sv_ver_stats.active_bricks
              << ",\"sv_total_bricks\":" << st.sv_ver_stats.total_bricks
              << ",\"sv_mean_nu\":" << std::setprecision(3) << st.sv_ver_stats.mean_viscosity
              << ",\"sv_hole_frac\":" << st.sv_ver_stats.hole_voxel_frac
              << ",\"sv_healed\":" << st.sv_ver_stats.healed_pinholes
              << ",\"sv_subdiv_4x\":" << st.sv_ver_stats.subdiv_4x_edges
              << ",\"sv_crease_snap\":" << st.sv_ver_stats.crease_snapped_edges
              << ",\"sv_grooves\":" << st.sv_ver_stats.groove_rescued_pts
              << ",\"sv_decimated\":" << st.sv_ver_stats.decimated_edges
              << ",\"sv_noise_tier\":" << st.sv_ver_stats.noise_tier
              << ",\"sv_noise_nr\":" << st.sv_ver_stats.noise_ratio
              << ",\"sv_noise_sig\":" << st.sv_ver_stats.noise_sigma
              << ",\"sv_zopen\":" << (st.sv_ver_stats.used_zero_thick_open ? "true" : "false")
              << ",\"sparse_corners\":" << st.sparse_corners
              << ",\"input_fmt\":\"" << cloud.format << "\""
              << ",\"has_rgb\":" << (has_rgb ? "true" : "false")
              << ",\"sor_trig\":" << (sor_st.triggered ? "true" : "false")
              << ",\"sor_removed\":" << sor_st.removed_pts
              << ",\"sor_ms\":" << std::setprecision(1) << sor_st.elapsed_ms
              << ",\"auto_open_trig\":" << (st.auto_open_trig ? "true" : "false")
              << ",\"lidar_mode\":" << (use_lidar ? "true" : "false")
              << ",\"lidar_rings\":" << lidar_st.detected_rings
              << ",\"tiles_run\":" << tile_st.tiles_run
              << ",\"tiles_total\":" << tile_st.tiles_total
              << ",\"fair_ms\":" << std::setprecision(1) << st.fair_stats.total_ms
              << ",\"fair_flips\":" << st.fair_stats.flipped_edges
              << ",\"fair_subdiv\":" << st.fair_stats.subdiv_added_tris
              << ",\"crease_snapped\":" << st.fair_stats.crease_snapped_edges
              << ",\"decimated_edges\":" << st.fair_stats.decimated_edges
              << ",\"peel_healed\":" << st.peel_stats.healed_voxels
              << ",\"min_ang\":" << std::setprecision(2) << st.fair_stats.after_q.min_angle_deg
              << ",\"mean_min_ang\":" << st.fair_stats.after_q.mean_min_angle_deg
              << ",\"sliver_pct\":" << st.fair_stats.after_q.sliver_pct_15deg
              << ",\"mean_dih\":" << st.fair_stats.after_q.mean_dihedral_deg
              << ",\"tris\":" << aud.num_tris
              << ",\"si\":" << aud.self_intersections
              << ",\"bnd_e\":" << aud.boundary_edges
              << ",\"nme\":" << aud.non_manifold_edges
              << ",\"nmv\":" << aud.non_manifold_verts
              << ",\"deg\":" << aud.degenerate_tris
              << ",\"chi\":" << aud.euler_chi
              << ",\"wt\":" << (aud.watertight ? "true" : "false")
              << "}\n" << std::flush;
    return 0;
}

static std::vector<std::string> split_cli_line(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') {
            in_q = !in_q;
        } else if (!in_q && (c == ' ' || c == '\t' || c == '\r' || c == '\n')) {
            if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

int main(int argc, char** argv) {
    // Phase 19: Persistent warm-context batch mode (--batch <manifest.txt>)
    // Keeps CUDA primary context warm across clouds/frames, eliminating ~160 ms per-process init floor!
    if (argc == 3 && std::string(argv[1]) == "--batch") {
        std::ifstream ifs(argv[2]);
        if (!ifs) {
            std::cerr << "Failed to open batch manifest: " << argv[2] << "\n";
            return 1;
        }
#ifdef P2M_HAS_CUDA
        p2m::warmup_cuda_context();
#endif
        std::string line;
        int rc_any = 0;
        while (std::getline(ifs, line)) {
            auto toks = split_cli_line(line);
            if (toks.empty() || toks[0][0] == '#') continue;
            std::vector<std::string> args;
            args.reserve(toks.size() + 1);
            args.push_back(argv[0]);
            for (auto& t : toks) args.push_back(std::move(t));
            std::vector<char*> cargv;
            cargv.reserve(args.size());
            for (auto& s : args) cargv.push_back(s.data());
            int rc = run_one_cli(static_cast<int>(cargv.size()), cargv.data());
            if (rc != 0) rc_any = rc;
        }
        return rc_any;
    }
    return run_one_cli(argc, argv);
}
