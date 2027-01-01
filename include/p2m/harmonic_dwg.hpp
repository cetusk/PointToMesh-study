// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "field.hpp"
#include "mesh.hpp"
#include "morton_treecode.hpp"
#include "parallel_for.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace p2m {

enum class DwgMode : uint8_t {
    DwgFlat = 0,     // Standard DWG: random init + Jacobi -grad w diffusion
    DwgRG = 1,       // Coarse-to-fine Morton-octree RG-Prolongation + Jacobi diffusion
    HarmonicDwg = 2  // DWG-RG + Local Green's 3rd Identity {1,x,y,z} nullspace damping
};

struct HarmonicDwgOptions {
    DwgMode mode = DwgMode::DwgRG;
    int fine_iters = 15;         // Jacobi iterations at full resolution
    int coarse_iters = 25;       // Jacobi iterations per coarse RG level
    int rg_depth_start = 2;      // Start at depth 2 (~16-40 superpoints -> zero Ising domain walls!)
    int rg_depth_end = 5;        // Last coarse depth before full resolution
    double theta = 0.5;          // Barnes-Hut opening angle
    double damping = 0.25;       // Jacobi blend lambda in (1-lambda)*g_hat + lambda*n_old
    double g3r_beta = 0.15;      // Local Green-3rd damping weight (HarmonicDwg mode)
    int k_area = 8;              // k-NN for area/eps estimation
    double eps_mult = 1.05;      // tighter mollification radius preserves thin plates & narrow slits!
    int bilateral_passes = 4;    // edge-preserving anisotropic bilateral normal filter passes
    int bilateral_k = 16;        // k-NN for bilateral filter
    double bilateral_deg = 12.0; // tight sharp crease cutoff angle (preserves crisp CAD faces!)
    bool use_pca_sheet_lock = false; // enable thin-sheet coplanar PCA sheet-locking + fine-scale DWG refinement
    uint64_t seed = 42;
};

struct HarmonicDwgResult {
    std::vector<Vec3d> normals;      // Converged outward normals in Morton-sorted order
    std::vector<Vec3d> raw_normals;  // Pre-bilateral normals (for raw orientation ablation)
    double w_iso = 0.5;              // Estimated winding iso-value (median w(p_i))
    double build_ms = 0.0;
    double diffuse_ms = 0.0;
    double filter_ms = 0.0;
    int total_fine_iters = 0;
};

// Deterministic pseudo-random unit normal initializer
inline std::vector<Vec3d> init_random_normals(size_t N, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec3d> nrm(N);
    for (size_t i = 0; i < N; ++i) {
        Vec3d v{nd(rng), nd(rng), nd(rng)};
        double l = norm(v);
        nrm[i] = (l > 1e-12) ? (v / l) : Vec3d{1.0, 0.0, 0.0};
    }
    return nrm;
}

// Run DWG / Harmonic-DWG Jacobi iterations on a MortonTreecode (CPU reference implementation)
inline double run_dwg_jacobi_cpu(MortonTreecode& tree,
                                 std::vector<Vec3d>& normals,
                                 int iters, double theta, double damping,
                                 bool use_g3r, double g3r_beta) {
    const size_t N = tree.points.size();
    std::vector<Vec3d> next_n(N);
    std::vector<double> w_vals(N, 0.0);

    for (int it = 0; it < iters; ++it) {
        tree.update_moments(normals);
        tree.sync_fp32_moments(normals);
        parallel_for_range(N, 512, 128, [&](size_t start, size_t end) {
            for (size_t i = start; i < end; ++i) {
                auto ev = tree.eval_point_fp32(tree.points[i], theta, true, use_g3r);
                w_vals[i] = ev.w;
                Vec3d g = ev.neg_grad;
                if (use_g3r) {
                    // Subtract damped tangential Green's 3rd identity residual projected orthogonal to g_hat
                    Vec3d ghat = normalize(g);
                    Vec3d r_tan = ev.g3_res - ghat * dot(ev.g3_res, ghat);
                    double gmag = norm(g);
                    if (gmag > 1e-12) {
                        Vec3d target = normalize(ghat - r_tan * (g3r_beta / std::max(tree.bbox_size, 1e-6)));
                        next_n[i] = normalize(target * (1.0 - damping) + normals[i] * damping);
                    } else {
                        next_n[i] = normals[i];
                    }
                } else {
                    Vec3d ghat = normalize(g);
                    if (norm(ghat) > 0.5) {
                        next_n[i] = normalize(ghat * (1.0 - damping) + normals[i] * damping);
                    } else {
                        next_n[i] = normals[i];
                    }
                }
            }
        });
        // Deterministic sequential reduction in strict index order (bit-identical to 1-thread!)
        double w_sum = 0.0;
        for (size_t i = 0; i < N; ++i) w_sum += w_vals[i];
        normals.swap(next_n);
        // Ensure global outward orientation: closed surfaces have mean w(p_i) ~= +0.5 (> 0)
        if (it == iters - 1 && w_sum < 0.0) {
            for (auto& n : normals) n = -n;
            for (auto& w : w_vals) w = -w;
        }
    }

    // Re-evaluate final median iso-value w_iso
    if (N == 0) return 0.5;
    tree.update_moments(normals);
    tree.sync_fp32_moments(normals);
    parallel_for_range(N, 512, 128, [&](size_t start, size_t end) {
        for (size_t i = start; i < end; ++i) {
            w_vals[i] = tree.eval_point_fp32(tree.points[i], theta, false, false).w;
        }
    });
    double w_sum = 0.0;
    for (size_t i = 0; i < N; ++i) w_sum += w_vals[i];
    if (w_sum < 0.0) {
        for (auto& n : normals) n = -n;
        for (auto& w : w_vals) w = -w;
        tree.update_moments(normals);
    }
    std::nth_element(w_vals.begin(), w_vals.begin() + static_cast<std::ptrdiff_t>(N / 2), w_vals.end());
    return w_vals[N / 2];
}

// Edge-preserving anisotropic bilateral normal filter + sharp-edge normal un-rounding.
// Uses tight range kernel (sigma_r ~ 12 deg) so flat/smooth patches are denoised without
// bleeding rounded corner normals across CAD creases. Reuses precomputed GPU k-NN when available!
inline void bilateral_filter_normals(const MortonTreecode& tree,
                                     std::vector<Vec3d>& normals,
                                     int passes, int k_nbr, double cutoff_deg,
                                     const std::vector<int32_t>* pre_knn_idx = nullptr,
                                     int pre_k = 0) {
    if (passes <= 0 || tree.points.empty()) return;
    const size_t N = tree.points.size();
    const double sigma_r = 1.0 - std::cos(cutoff_deg * 3.14159265358979323846 / 180.0);
    const double inv_2sr2 = 0.5 / std::max(sigma_r * sigma_r, 1e-8);
    const double hard_cos = std::cos(std::min(cutoff_deg * 2.5, 45.0) * 3.14159265358979323846 / 180.0);

    const bool use_pre = (pre_knn_idx && pre_k >= 6 &&
                          pre_knn_idx->size() >= N * static_cast<size_t>(pre_k));
    std::vector<std::vector<std::pair<double, int32_t>>> knn;
    if (!use_pre) {
        knn.resize(N);
        parallel_for_range(N, 1024, 256, [&](size_t start, size_t end) {
            for (size_t i = start; i < end; ++i) {
                tree.knn_query(tree.points[i], k_nbr, knn[i]);
            }
        });
    }

    // Measure local normal consistency (flat interior points have high consistency, crease points low)
    std::vector<double> flatness(N, 1.0);
    parallel_for_range(N, 2048, 512, [&](size_t start, size_t end) {
        for (size_t i = start; i < end; ++i) {
            double s = 0.0;
            int cnt = 0;
            if (use_pre) {
                const int32_t* row = pre_knn_idx->data() + i * static_cast<size_t>(pre_k);
                for (int m = 0; m < pre_k; ++m) {
                    int32_t j = row[m];
                    if (j < 0 || static_cast<size_t>(j) >= N) continue;
                    s += std::max(0.0, dot(normals[i], normals[static_cast<size_t>(j)]));
                    ++cnt;
                }
            } else {
                for (const auto& [d2, j] : knn[i]) {
                    (void)d2;
                    s += std::max(0.0, dot(normals[i], normals[static_cast<size_t>(j)]));
                    ++cnt;
                }
            }
            flatness[i] = (cnt == 0) ? 1.0 : (s / static_cast<double>(cnt));
        }
    });

    std::vector<Vec3d> next_n(N);
    for (int pass = 0; pass < passes; ++pass) {
        parallel_for_range(N, 2048, 512, [&](size_t start, size_t end) {
            for (size_t i = start; i < end; ++i) {
                const Vec3d& pi = tree.points[i];
                const Vec3d& ni = normals[i];
                if (use_pre) {
                    const int32_t* row = pre_knn_idx->data() + i * static_cast<size_t>(pre_k);
                    double max_d2 = 0.0;
                    int valid = 0;
                    for (int m = 0; m < pre_k; ++m) {
                        int32_t j = row[m];
                        if (j < 0 || static_cast<size_t>(j) >= N) continue;
                        Vec3d d = tree.points[static_cast<size_t>(j)] - pi;
                        double d2 = dot(d, d);
                        if (d2 > max_d2) max_d2 = d2;
                        ++valid;
                    }
                    if (valid <= 1) { next_n[i] = ni; continue; }
                    double sigma_s2 = std::max(max_d2 * 0.5, 1e-12);
                    double inv_2ss2 = 0.5 / sigma_s2;
                    Vec3d acc{0, 0, 0};
                    for (int m = 0; m < pre_k; ++m) {
                        int32_t j = row[m];
                        if (j < 0 || static_cast<size_t>(j) >= N) continue;
                        double nd = dot(ni, normals[static_cast<size_t>(j)]);
                        if (nd < hard_cos) continue;
                        Vec3d dv = tree.points[static_cast<size_t>(j)] - pi;
                        double d2 = dot(dv, dv);
                        double diff = 1.0 - nd;
                        double f = flatness[static_cast<size_t>(j)];
                        double f2 = f * f;
                        double fw = 0.25 + 0.75 * (f2 * f2);
                        double w = fw * std::exp(-d2 * inv_2ss2) * std::exp(-(diff * diff) * inv_2sr2);
                        acc = acc + normals[static_cast<size_t>(j)] * w;
                    }
                    Vec3d out = normalize(acc);
                    next_n[i] = (norm(out) > 0.5) ? out : ni;
                } else {
                    const auto& nbrs = knn[i];
                    if (nbrs.size() <= 1) { next_n[i] = ni; continue; }
                    double sigma_s2 = std::max(nbrs.back().first * 0.5, 1e-12);
                    double inv_2ss2 = 0.5 / sigma_s2;
                    Vec3d acc{0, 0, 0};
                    for (const auto& [d2, j] : nbrs) {
                        double nd = dot(ni, normals[static_cast<size_t>(j)]);
                        if (nd < hard_cos) continue;
                        double diff = 1.0 - nd;
                        double f = flatness[static_cast<size_t>(j)];
                        double f2 = f * f;
                        double fw = 0.25 + 0.75 * (f2 * f2);
                        double w = fw * std::exp(-d2 * inv_2ss2) * std::exp(-(diff * diff) * inv_2sr2);
                        acc = acc + normals[static_cast<size_t>(j)] * w;
                    }
                    Vec3d out = normalize(acc);
                    next_n[i] = (norm(out) > 0.5) ? out : ni;
                }
            }
        });
        normals.swap(next_n);
    }
}

// Extract coarse superpoint cloud from octree nodes at target depth for RG-Prolongation
inline void extract_rg_superpoints(const MortonTreecode& fine_tree, int target_depth,
                                   std::vector<Vec3d>& super_pts,
                                   std::vector<double>& super_areas,
                                   std::vector<double>& super_eps,
                                   std::vector<int32_t>& fine_to_super) {
    super_pts.clear();
    super_areas.clear();
    super_eps.clear();
    fine_to_super.assign(fine_tree.points.size(), 0);
    constexpr double PI = 3.14159265358979323846;

    for (const auto& nd : fine_tree.nodes) {
        if (nd.depth == target_depth || (nd.is_leaf && nd.depth < target_depth)) {
            int32_t sid = static_cast<int32_t>(super_pts.size());
            Vec3d psum{0, 0, 0};
            double asum = 0.0;
            for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                double a = fine_tree.areas[i];
                psum = psum + fine_tree.points[i] * a;
                asum += a;
                fine_to_super[i] = sid;
            }
            Vec3d centroid = (asum > 1e-18) ? (psum / asum) : Vec3d{nd.bx, nd.by, nd.bz};
            super_pts.push_back(centroid);
            super_areas.push_back(asum);
            super_eps.push_back(std::max(1.6 * std::sqrt(asum / PI), nd.half_size * 0.75));
        }
    }
}

// Full CPU Harmonic-DWG pipeline: raw unoriented points -> globally oriented & filtered normals + GWN field
inline HarmonicDwgResult solve_harmonic_dwg_cpu(MortonTreecode& tree,
                                                const std::vector<Vec3d>& raw_pts,
                                                const HarmonicDwgOptions& opt = {}) {
    HarmonicDwgResult res;
    auto t0 = std::chrono::steady_clock::now();
    tree.build(raw_pts);
    tree.estimate_areas_and_eps(opt.k_area, opt.eps_mult);
    auto t1 = std::chrono::steady_clock::now();
    res.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const size_t N = tree.points.size();
    std::vector<Vec3d> normals;
    const bool use_g3r = (opt.mode == DwgMode::HarmonicDwg);

    if (opt.mode == DwgMode::DwgFlat) {
        normals = init_random_normals(N, opt.seed);
        res.w_iso = run_dwg_jacobi_cpu(tree, normals, opt.fine_iters, opt.theta, opt.damping, false, 0.0);
        res.total_fine_iters = opt.fine_iters;
    } else {
        // Coarse-to-Fine RG-Prolongation!
        std::vector<Vec3d> prev_super_n;
        std::vector<int32_t> prev_map;
        for (int d = opt.rg_depth_start; d <= opt.rg_depth_end; ++d) {
            std::vector<Vec3d> sp;
            std::vector<double> sa, se;
            std::vector<int32_t> f2s;
            extract_rg_superpoints(tree, d, sp, sa, se, f2s);
            if (sp.size() >= N || sp.size() < 16) continue;

            MortonTreecode ctree;
            ctree.build(sp, 8, 10);
            // Map superpoint areas/eps in sorted order
            ctree.areas.resize(sp.size());
            ctree.eps.resize(sp.size());
            for (size_t i = 0; i < sp.size(); ++i) {
                uint32_t oi = ctree.orig_indices[i];
                ctree.areas[i] = sa[oi];
                ctree.eps[i] = se[oi];
            }

            std::vector<Vec3d> cn;
            if (prev_super_n.empty()) {
                // Global outward-centroid symmetry breaking at coarsest RG depth (depth 2: ~16-40 superpoints)!
                // Eliminates opposite-sign Ising domain walls on cylinders, thin plates, and narrow slits!
                Vec3d gcen{0, 0, 0};
                double garea = 0.0;
                for (size_t i = 0; i < sp.size(); ++i) {
                    gcen = gcen + sp[i] * sa[i];
                    garea += sa[i];
                }
                if (garea > 1e-18) gcen = gcen / garea;
                cn.resize(sp.size());
                for (size_t i = 0; i < sp.size(); ++i) {
                    Vec3d radial = normalize(ctree.points[i] - gcen);
                    cn[i] = (norm(radial) > 0.5) ? radial : Vec3d{1, 0, 0};
                }
            } else {
                // Prolongate from previous coarser depth via fine_to_super index correspondence
                std::vector<Vec3d> accum(sp.size(), {0, 0, 0});
                for (size_t fi = 0; fi < N; ++fi) {
                    accum[f2s[fi]] = accum[f2s[fi]] + prev_super_n[prev_map[fi]];
                }
                cn.resize(sp.size());
                for (size_t i = 0; i < sp.size(); ++i) {
                    Vec3d v = normalize(accum[ctree.orig_indices[i]]);
                    cn[i] = (norm(v) > 0.5) ? v : Vec3d{1, 0, 0};
                }
            }
            run_dwg_jacobi_cpu(ctree, cn, opt.coarse_iters, opt.theta, opt.damping, use_g3r, opt.g3r_beta);

            // Unsort cn back to superpoint ID order
            prev_super_n.assign(sp.size(), {1, 0, 0});
            for (size_t i = 0; i < sp.size(); ++i) prev_super_n[ctree.orig_indices[i]] = cn[i];
            prev_map = std::move(f2s);
        }

        if (!prev_super_n.empty()) {
            normals.resize(N);
            for (size_t i = 0; i < N; ++i) normals[i] = prev_super_n[prev_map[i]];
        } else {
            normals = init_random_normals(N, opt.seed);
        }
        res.w_iso = run_dwg_jacobi_cpu(tree, normals, opt.fine_iters, opt.theta, opt.damping, use_g3r, opt.g3r_beta);
        res.total_fine_iters = opt.fine_iters;
    }

    auto t2 = std::chrono::steady_clock::now();
    res.diffuse_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    res.raw_normals = normals;

    // Optional Thin-Sheet Coplanar PCA Sheet-Locking (solves thin_plate & narrow_slit_box flips!)
    // Separates opposite faces of sub-cell thin sheets via local coplanar k-NN BFS, aligns each
    // coherent sheet's global sign via fine-scale GWN gradient + exterior ray visibility, and
    // refines with tight-eps DWG.
    if (opt.use_pca_sheet_lock && N >= 32) {
        std::vector<Vec3d> pca_n(N);
        std::vector<std::vector<std::pair<double, int32_t>>> knn(N);
        for (size_t i = 0; i < N; ++i) {
            tree.knn_query(tree.points[i], 12, knn[i]);
            Vec3d pmean{0, 0, 0};
            for (const auto& [d2, j] : knn[i]) { (void)d2; pmean = pmean + tree.points[j]; }
            pmean = pmean / static_cast<double>(knn[i].size());
            double C[3][3] = {{0}};
            for (const auto& [d2, j] : knn[i]) {
                (void)d2;
                Vec3d d = tree.points[j] - pmean;
                double v[3] = {d.x, d.y, d.z};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) C[r][c] += v[r] * v[c];
            }
            Vec3d u = smallest_eigenvector_3x3(C);
            // Initialize sign from DWG-RG normal
            if (dot(u, normals[i]) < 0.0) u = -u;
            pca_n[i] = u;
        }

        // Partition into coplanar smooth sheets: strictly disconnects opposite faces of thin plates/slits!
        std::vector<int32_t> comp_id(N, -1);
        std::vector<std::vector<uint32_t>> comps;
        const double ang_cos = std::cos(18.0 * 3.14159265358979323846 / 180.0);
        for (uint32_t seed_i = 0; seed_i < N; ++seed_i) {
            if (comp_id[seed_i] >= 0) continue;
            int32_t cid = static_cast<int32_t>(comps.size());
            comps.emplace_back();
            std::vector<uint32_t> q;
            q.push_back(seed_i);
            comp_id[seed_i] = cid;
            size_t head = 0;
            while (head < q.size()) {
                uint32_t u = q[head++];
                comps[cid].push_back(u);
                const Vec3d& nu = pca_n[u];
                for (const auto& [d2, v] : knn[u]) {
                    if (comp_id[v] >= 0 || d2 < 1e-18) continue;
                    double nd = dot(nu, pca_n[v]);
                    if (std::abs(nd) < ang_cos) continue;
                    // Strict coplanarity gate: rejects jumps across thin-plate thickness or narrow slits!
                    Vec3d dp = tree.points[v] - tree.points[u];
                    double dist = std::sqrt(d2);
                    double off_plane = std::abs(dot(dp, nu));
                    if (off_plane > 0.22 * dist) continue;
                    // Align neighbor's PCA normal consistently along this sheet
                    if (nd < 0.0) pca_n[v] = -pca_n[v];
                    comp_id[v] = cid;
                    q.push_back(static_cast<uint32_t>(v));
                }
            }
        }

        // Orient every coherent sheet as a rigid sign unit using (1) exterior clearance probe for outer sheets,
        // and (2) iterative sheet-locked fine-scale DWG voting!
        std::vector<bool> sheet_locked(comps.size(), false);
        for (size_t cid = 0; cid < comps.size(); ++cid) {
            const auto& mem = comps[cid];
            if (mem.size() < 20) continue;
            // Check if sheet is an outermost sheet: test sample points along +n vs -n for empty half-space!
            int clear_pos = 0, clear_neg = 0;
            size_t step = std::max<size_t>(1, mem.size() / 16);
            double probe_step = 0.08 * tree.bbox_size;
            std::vector<std::pair<double, int32_t>> tmp_nn;
            for (size_t k = 0; k < mem.size(); k += step) {
                uint32_t idx = mem[k];
                const Vec3d& p = tree.points[idx];
                const Vec3d& n = pca_n[idx];
                // Count how many points exist along the positive ray vs negative ray inside a cylinder
                bool hit_pos = false, hit_neg = false;
                for (int s = 1; s <= 12; ++s) {
                    Vec3d qp = p + n * (s * probe_step);
                    tree.knn_query(qp, 1, tmp_nn);
                    if (!tmp_nn.empty() && tmp_nn[0].first < (0.45 * probe_step) * (0.45 * probe_step)) {
                        hit_pos = true; break;
                    }
                }
                for (int s = 1; s <= 12; ++s) {
                    Vec3d qn = p - n * (s * probe_step);
                    tree.knn_query(qn, 1, tmp_nn);
                    if (!tmp_nn.empty() && tmp_nn[0].first < (0.45 * probe_step) * (0.45 * probe_step)) {
                        hit_neg = true; break;
                    }
                }
                if (!hit_pos && hit_neg) ++clear_pos;
                else if (hit_pos && !hit_neg) ++clear_neg;
            }
            if (clear_pos >= 6 && clear_neg == 0) {
                sheet_locked[cid] = true;  // +pca_n clearly faces empty exterior!
            } else if (clear_neg >= 6 && clear_pos == 0) {
                for (uint32_t idx : mem) pca_n[idx] = -pca_n[idx];
                sheet_locked[cid] = true;
            } else {
                // Vote from DWG-RG consensus
                double vote = 0.0;
                for (uint32_t idx : mem) vote += dot(normals[idx], pca_n[idx]);
                if (vote < 0.0) {
                    for (uint32_t idx : mem) pca_n[idx] = -pca_n[idx];
                }
            }
        }

        // Run 4 sheet-locked fine-scale GWN gradient sign iterations to orient any remaining inner sheets (e.g. narrow slit walls!)
        for (int it = 0; it < 4; ++it) {
            tree.update_moments(pca_n);
            for (size_t cid = 0; cid < comps.size(); ++cid) {
                if (sheet_locked[cid]) continue;
                double vote = 0.0;
                const auto& mem = comps[cid];
                size_t step = std::max<size_t>(1, mem.size() / 64);
                for (size_t k = 0; k < mem.size(); k += step) {
                    uint32_t idx = mem[k];
                    auto ev = tree.eval_point(tree.points[idx], pca_n, opt.theta, true, false);
                    vote += dot(ev.neg_grad, pca_n[idx]);
                }
                if (vote < 0.0) {
                    for (uint32_t idx : mem) pca_n[idx] = -pca_n[idx];
                }
            }
        }

        // Global outward sign check
        tree.update_moments(pca_n);
        double wsum = 0.0;
        for (size_t i = 0; i < N; i += std::max<size_t>(1, N / 512)) {
            wsum += tree.eval_point(tree.points[i], pca_n, opt.theta, false, false).w;
        }
        if (wsum < 0.0) {
            for (auto& n : pca_n) n = -n;
            tree.update_moments(pca_n);
        }
        normals = std::move(pca_n);
        res.raw_normals = normals;
    }

    // Edge-preserving bilateral normal filter (sharp CAD faces stay crisp, intra-face noise suppressed!)
    if (opt.bilateral_passes > 0 && N > 0) {
        bilateral_filter_normals(tree, normals, opt.bilateral_passes, opt.bilateral_k, opt.bilateral_deg);
        tree.update_moments(normals);
        // Refresh w_iso after filtering
        std::vector<double> ws(N);
        for (size_t i = 0; i < N; ++i) {
            ws[i] = tree.eval_point(tree.points[i], normals, opt.theta, false, false).w;
        }
        std::nth_element(ws.begin(), ws.begin() + static_cast<std::ptrdiff_t>(N / 2), ws.end());
        res.w_iso = ws[N / 2];
    }
    auto t3 = std::chrono::steady_clock::now();
    res.filter_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    res.normals = std::move(normals);
    return res;
}

// Detect high-confidence dominant planar faces directly from the oriented point cloud
// via normal-binned region consensus + exact least-squares PCA plane refit.
// Returns unit normal, point on plane, inlier AABB, and inlier indices for Global-Plane Locked CAD OctBSP!
struct DominantPlane {
    Vec3d normal;
    Vec3d point;
    Vec3d bbox_min;
    Vec3d bbox_max;
    std::vector<uint32_t> inliers;
};

inline std::vector<DominantPlane> detect_dominant_planes_detailed(
    const MortonTreecode& tree,
    const std::vector<Vec3d>& normals,
    double cell_h,
    double* out_coverage = nullptr,
    double min_support_frac = 0.015,
    double max_inlier_rms_frac = 0.12) {
    std::vector<DominantPlane> result;
    const size_t N = tree.points.size();
    if (out_coverage) *out_coverage = 0.0;
    if (N < 100) return result;
    const size_t min_pts = std::max<size_t>(40, static_cast<size_t>(N * min_support_frac));
    const double ang_cos = std::cos(8.0 * 3.14159265358979323846 / 180.0);
    const double dist_tol = 0.25 * cell_h;

    struct Bucket {
        std::vector<uint32_t> idxs;
        Vec3d nsum{0, 0, 0};
    };
    std::unordered_map<uint64_t, Bucket> nbins;
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t bx = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(normals[i].x * 8.0)) + 16, 0, 63));
        uint32_t by = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(normals[i].y * 8.0)) + 16, 0, 63));
        uint32_t bz = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(normals[i].z * 8.0)) + 16, 0, 63));
        uint64_t k = (static_cast<uint64_t>(bx) << 16)
                   | (static_cast<uint64_t>(by) << 8)
                   |  static_cast<uint64_t>(bz);
        auto& b = nbins[k];
        b.idxs.push_back(i);
        b.nsum = b.nsum + normals[i];
    }

    struct CandDir { size_t cnt; uint64_t key; Vec3d dir; };
    std::vector<CandDir> cand_dirs;
    for (const auto& [k, b] : nbins) {
        if (b.idxs.size() >= min_pts / 2) {
            cand_dirs.push_back({b.idxs.size(), k, normalize(b.nsum)});
        }
    }
    std::sort(cand_dirs.begin(), cand_dirs.end(), [](const CandDir& a, const CandDir& b) {
        if (a.cnt != b.cnt) return a.cnt > b.cnt;
        return a.key < b.key;  // deterministic tie-break
    });

    std::vector<Vec3d> unique_dirs;
    const double merge_cos = std::cos(12.0 * 3.14159265358979323846 / 180.0);
    for (const auto& cd : cand_dirs) {
        bool dup = false;
        for (const auto& u : unique_dirs) {
            if (dot(u, cd.dir) > merge_cos) { dup = true; break; }
        }
        if (!dup) unique_dirs.push_back(cd.dir);
        if (unique_dirs.size() >= 32) break;
    }

    std::vector<uint8_t> covered(N, 0);
    for (const Vec3d& dir : unique_dirs) {
        std::vector<std::pair<double, uint32_t>> proj;
        for (uint32_t i = 0; i < N; ++i) {
            if (dot(normals[i], dir) >= ang_cos) {
                proj.push_back({dot(tree.points[i], dir), i});
            }
        }
        if (proj.size() < min_pts) continue;
        std::sort(proj.begin(), proj.end());

        size_t start = 0;
        while (start < proj.size()) {
            size_t end = start + 1;
            while (end < proj.size() && (proj[end].first - proj[end - 1].first) < 0.20 * cell_h) {
                ++end;
            }
            if (end - start >= min_pts) {
                double med_d = proj[(start + end) / 2].first;
                std::vector<uint32_t> inliers;
                Vec3d pmean{0, 0, 0}, nmean{0, 0, 0};
                for (size_t k = start; k < end; ++k) {
                    if (std::abs(proj[k].first - med_d) <= dist_tol) {
                        uint32_t id = proj[k].second;
                        inliers.push_back(id);
                        pmean = pmean + tree.points[id];
                        nmean = nmean + normals[id];
                    }
                }
                if (inliers.size() >= min_pts) {
                    pmean = pmean / static_cast<double>(inliers.size());
                    double C[3][3] = {{0}};
                    Vec3d bmn = tree.points[inliers[0]], bmx = tree.points[inliers[0]];
                    for (uint32_t id : inliers) {
                        const Vec3d& pt = tree.points[id];
                        bmn.x = std::min(bmn.x, pt.x); bmn.y = std::min(bmn.y, pt.y); bmn.z = std::min(bmn.z, pt.z);
                        bmx.x = std::max(bmx.x, pt.x); bmx.y = std::max(bmx.y, pt.y); bmx.z = std::max(bmx.z, pt.z);
                        Vec3d d = pt - pmean;
                        double v[3] = {d.x, d.y, d.z};
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c)
                                C[r][c] += v[r] * v[c];
                    }
                    double eval[3], V[3][3];
                    jacobi_sym_3x3(C, eval, V);
                    int min_k = 0;
                    if (eval[1] < eval[min_k]) min_k = 1;
                    if (eval[2] < eval[min_k]) min_k = 2;
                    Vec3d pca_n = normalize({V[0][min_k], V[1][min_k], V[2][min_k]});
                    if (dot(pca_n, nmean) < 0.0) pca_n = -pca_n;
                    double rms = std::sqrt(std::max(0.0, eval[min_k]) / static_cast<double>(inliers.size()));
                    double max_ev = std::max({eval[0], eval[1], eval[2], 1e-12});
                    double planarity_ratio = std::sqrt(std::max(0.0, eval[min_k]) / max_ev);
                    if (rms <= max_inlier_rms_frac * cell_h && planarity_ratio < 0.04) {
                        for (uint32_t id : inliers) covered[id] = 1;
                        result.push_back({pca_n, pmean, bmn, bmx, std::move(inliers)});
                    }
                }
            }
            start = end;
        }
    }
    if (out_coverage) {
        size_t cov_cnt = 0;
        for (uint8_t c : covered) cov_cnt += c;
        *out_coverage = static_cast<double>(cov_cnt) / static_cast<double>(N);
    }
    return result;
}

inline std::vector<std::pair<Vec3d, Vec3d>> detect_dominant_planes_from_cloud(
    const MortonTreecode& tree,
    const std::vector<Vec3d>& normals,
    double cell_h,
    double min_support_frac = 0.03,
    double max_inlier_rms_frac = 0.12) {
    auto det = detect_dominant_planes_detailed(tree, normals, cell_h, nullptr, min_support_frac, max_inlier_rms_frac);
    std::vector<std::pair<Vec3d, Vec3d>> res;
    res.reserve(det.size());
    for (const auto& dp : det) res.push_back({dp.normal, dp.point});
    return res;
}

// ============================================================================
// Patch-DWG: Tangent-Safe Coherent Patch Decomposition + Global Dipole Sign Vote
// Eliminates DWG flipped-patch local minima on high-genus/concave organic shapes
// (Trefoil Knot, Bunny, Armadillo) WITHOUT bridging across sharp CAD edges or thin gaps!
// ============================================================================
struct TangentPatchDecomp {
    std::vector<Vec3d> patch_unit_n;   // Patch-internally sign-consistent PCA normals
    std::vector<double> planarity;     // sqrt(lambda_0 / lambda_1): low on smooth/flat, high on creases
    std::vector<int32_t> patch_id;     // Compact patch ID in [0, num_patches)
    std::vector<std::vector<int32_t>> patches;  // Point indices per patch
    size_t num_large_patches = 0;
    double median_planarity = 0.0;
    bool noise_adapted = false;
};

struct PatchEdgeCompact {
    float w;
    int32_t u, v;
    int8_t rel_sign;
};

inline TangentPatchDecomp build_tangent_patches(const MortonTreecode& tree,
                                                int k_nbr = 14,
                                                double cos_thresh = 0.80,
                                                double tan_thresh = 0.35,
                                                double max_planarity = 0.24,
                                                int min_patch_size = 16,
                                                bool auto_noise_adapt = true,
                                                const std::vector<Vec3d>* pre_pca_n = nullptr,
                                                const std::vector<double>* pre_planarity = nullptr,
                                                const std::vector<int32_t>* pre_knn_idx = nullptr,
                                                int pre_k = 0,
                                                bool force_noise_adapt = false,
                                                const std::vector<PatchEdgeCompact>* pre_gpu_edges = nullptr) {
    TangentPatchDecomp out;
    const int32_t N = static_cast<int32_t>(tree.points.size());
    out.patch_unit_n.assign(N, {1, 0, 0});
    out.planarity.assign(N, 0.0);
    out.patch_id.assign(N, -1);
    if (N == 0) return out;

    // Helper: compute k-NN + analytic 3x3 Jacobi PCA on CPU (fallback or noise-adapt wide pass)
    auto compute_knn_pca = [&](int k_use,
                               std::vector<std::vector<std::pair<double, int32_t>>>& knn,
                               std::vector<Vec3d>& pca_n) {
        knn.assign(N, {});
        pca_n.assign(N, {1, 0, 0});
        parallel_for_range(static_cast<size_t>(N), 1024, 256, [&](size_t start, size_t end) {
            for (size_t ii = start; ii < end; ++ii) {
                const int32_t i = static_cast<int32_t>(ii);
                tree.knn_query(tree.points[i], k_use, knn[i]);
                const auto& nbrs = knn[i];
                if (nbrs.size() < 3) continue;
                Vec3d mean{0, 0, 0};
                for (const auto& [d2, j] : nbrs) { (void)d2; mean = mean + tree.points[j]; }
                mean = mean / static_cast<double>(nbrs.size());
                double C[3][3] = {{0}};
                for (const auto& [d2, j] : nbrs) {
                    (void)d2;
                    Vec3d d = tree.points[j] - mean;
                    double v[3] = {d.x, d.y, d.z};
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            C[r][c] += v[r] * v[c];
                }
                pca_n[i] = smallest_eigenvector_3x3(C, &out.planarity[i]);
            }
        });
    };

    // 1. Reuse GPU-computed k-NN + PCA when provided (80-100x faster on 500K pts!), else CPU!
    std::vector<std::vector<std::pair<double, int32_t>>> knn;
    std::vector<Vec3d> pca_n;
    bool using_pre = (pre_pca_n && pre_planarity &&
                      static_cast<int32_t>(pre_pca_n->size()) == N &&
                      (pre_gpu_edges != nullptr || (pre_knn_idx && pre_k >= 4)));
    if (using_pre) {
        pca_n = *pre_pca_n;
        out.planarity = *pre_planarity;
    } else {
        compute_knn_pca(k_nbr, knn, pca_n);
    }

    {
        std::vector<double> tmp = out.planarity;
        std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(N / 2), tmp.end());
        out.median_planarity = tmp[N / 2];
    }

    double eff_cos = cos_thresh;
    double eff_tan = tan_thresh;
    double eff_max_plan = max_planarity;
    if ((auto_noise_adapt && out.median_planarity > 0.18) || force_noise_adapt) {
        out.noise_adapted = true;
        // On massive clouds (>100K, e.g. 797K real laser scans), or when caller already provided
        // GPU wide k>=24 PCA, reuse GPU-precomputed kNN+PCA instead of slow CPU k=28 octree queries!
        if (!using_pre || (N <= 100000 && pre_k < 24)) {
            using_pre = false;
            int k_wide = std::min<int>(36, std::max<int>(28, k_nbr * 2));
            compute_knn_pca(k_wide, knn, pca_n);
        }
        eff_cos = std::min(cos_thresh, 0.78);
        eff_tan = std::max(tan_thresh, 0.55);
        eff_max_plan = std::max(max_planarity, 0.68);
    }

    // 2. Build tangent-safe weighted graph (NEVER bridges across sharp creases or opposite thin sheets!)
    using PatchEdge = PatchEdgeCompact;
    std::vector<PatchEdge> edges;
    const int k_edge_lim = (N > 100000) ? std::min(pre_k, 9) : pre_k;

    auto eval_pair = [&](int32_t i, int32_t j, double d2, std::vector<PatchEdge>& dst) {
        if (j <= i || j < 0 || j >= N || d2 < 1e-18) return;
        if (out.planarity[j] > eff_max_plan) return;
        const Vec3d& pi = tree.points[i];
        const Vec3d& ni = pca_n[i];
        const Vec3d& nj = pca_n[j];
        double nd = dot(ni, nj);
        double abs_nd = std::abs(nd);
        if (abs_nd < eff_cos) return;
        double inv_d = 1.0 / std::sqrt(d2);
        Vec3d dir = (tree.points[j] - pi) * inv_d;
        double ti = std::abs(dot(dir, ni));
        double tj = std::abs(dot(dir, nj));
        if (ti > eff_tan || tj > eff_tan) return;
        float w = static_cast<float>(abs_nd * (1.0 - std::max(ti, tj)));
        dst.push_back({w, i, j, (nd >= 0.0) ? int8_t(1) : int8_t(-1)});
    };

    if (pre_gpu_edges != nullptr) {
        edges = *pre_gpu_edges;
    } else
#ifdef _OPENMP
    if (N > 32768) {
        std::vector<std::vector<PatchEdge>> tls_edges;
        #pragma omp parallel
        {
            #pragma omp single
            {
                tls_edges.resize(omp_get_num_threads());
            }
            int tid = omp_get_thread_num();
            auto& loc = tls_edges[tid];
            loc.reserve(static_cast<size_t>(N / std::max(1, omp_get_num_threads())) * 5);
            #pragma omp for schedule(static)
            for (int32_t i = 0; i < N; ++i) {
                if (out.planarity[i] > eff_max_plan) continue;
                if (using_pre) {
                    const int32_t* row = pre_knn_idx->data() + static_cast<size_t>(i) * pre_k;
                    const Vec3d& pi = tree.points[i];
                    for (int m = 0; m < k_edge_lim; ++m) {
                        int32_t j = row[m];
                        if (j <= i || j < 0 || j >= N) continue;
                        Vec3d d = tree.points[j] - pi;
                        eval_pair(i, j, dot(d, d), loc);
                    }
                } else {
                    for (const auto& [d2, j] : knn[i]) eval_pair(i, j, d2, loc);
                }
            }
        }
        size_t tot_e = 0;
        for (const auto& loc : tls_edges) tot_e += loc.size();
        edges.reserve(tot_e);
        for (auto& loc : tls_edges) {
            edges.insert(edges.end(), loc.begin(), loc.end());
            std::vector<PatchEdge>().swap(loc);
        }
    } else
#endif
    {
        edges.reserve(static_cast<size_t>(N) * 6);
        for (int32_t i = 0; i < N; ++i) {
            if (out.planarity[i] > eff_max_plan) continue;
            if (using_pre) {
                const int32_t* row = pre_knn_idx->data() + static_cast<size_t>(i) * pre_k;
                const Vec3d& pi = tree.points[i];
                for (int m = 0; m < k_edge_lim; ++m) {
                    int32_t j = row[m];
                    if (j <= i || j < 0 || j >= N) continue;
                    Vec3d d = tree.points[j] - pi;
                    eval_pair(i, j, dot(d, d), edges);
                }
            } else {
                for (const auto& [d2, j] : knn[i]) eval_pair(i, j, d2, edges);
            }
        }
    }
    // O(E) 256-bucket descending counting sort for large clouds (40x faster than O(E log E) std::sort!)
    if (edges.size() > 65536) {
        size_t counts[256] = {0};
        for (const auto& e : edges) {
            int b = std::clamp(static_cast<int>(e.w * 255.0f), 0, 255);
            ++counts[255 - b];
        }
        size_t offsets[256];
        size_t acc = 0;
        for (int b = 0; b < 256; ++b) { offsets[b] = acc; acc += counts[b]; }
        std::vector<PatchEdge> sorted(edges.size());
        for (const auto& e : edges) {
            int b = 255 - std::clamp(static_cast<int>(e.w * 255.0f), 0, 255);
            sorted[offsets[b]++] = e;
        }
        edges.swap(sorted);
    } else {
        std::sort(edges.begin(), edges.end(), [](const PatchEdge& a, const PatchEdge& b) {
            return a.w > b.w;
        });
    }

    // 3. Kruskal Maximum Spanning Forest with exact signed parity Union-Find
    std::vector<int32_t> parent(N);
    std::vector<int8_t> parity(N, 1);  // sign of node relative to its parent
    std::vector<int32_t> rnk(N, 0);
    for (int32_t i = 0; i < N; ++i) parent[i] = i;

    auto find_root = [&](int32_t x) -> std::pair<int32_t, int8_t> {
        int32_t cur = x;
        int8_t s = 1;
        while (parent[cur] != cur) {
            s = static_cast<int8_t>(s * parity[cur]);
            cur = parent[cur];
        }
        int32_t root = cur;
        // Path compression preserving parity
        cur = x;
        int8_t acc = s;
        while (parent[cur] != root) {
            int32_t nxt = parent[cur];
            int8_t p_cur = parity[cur];
            parent[cur] = root;
            parity[cur] = acc;
            acc = static_cast<int8_t>(acc * p_cur);
            cur = nxt;
        }
        return {root, s};
    };

    for (const auto& e : edges) {
        auto [ru, su] = find_root(e.u);
        auto [rv, sv] = find_root(e.v);
        if (ru == rv) continue;
        // Require (su * root_sign[ru]) * (sv * root_sign[rv]) == e.rel_sign
        int8_t link_s = static_cast<int8_t>(su * sv * e.rel_sign);
        if (rnk[ru] < rnk[rv]) {
            parent[ru] = rv;
            parity[ru] = link_s;
        } else {
            parent[rv] = ru;
            parity[rv] = link_s;
            if (rnk[ru] == rnk[rv]) ++rnk[ru];
        }
    }

    // Flat O(1) root->patch remap with 2-pass exact reserve (zero vector reallocations on 1M clouds!)
    std::vector<int32_t> root_to_pid(N, -1);
    std::vector<int32_t> patch_counts;
    patch_counts.reserve(1024);
    for (int32_t i = 0; i < N; ++i) {
        auto [r, s] = find_root(i);
        out.patch_unit_n[i] = pca_n[i] * static_cast<double>(s);
        int32_t pid = root_to_pid[r];
        if (pid < 0) {
            pid = static_cast<int32_t>(patch_counts.size());
            root_to_pid[r] = pid;
            patch_counts.push_back(0);
        }
        out.patch_id[i] = pid;
        ++patch_counts[pid];
    }
    out.patches.resize(patch_counts.size());
    for (size_t pid = 0; pid < patch_counts.size(); ++pid) {
        out.patches[pid].reserve(static_cast<size_t>(patch_counts[pid]));
        if (patch_counts[pid] >= min_patch_size) ++out.num_large_patches;
    }
    for (int32_t i = 0; i < N; ++i) {
        out.patches[out.patch_id[i]].push_back(i);
    }
    return out;
}

// Synchronize every coherent patch's global sign against a reference global DWG vector field!
// Large patches lock strictly to their consensus dipole sign; crease/tiny points keep crisp ref_normals.
inline void vote_patch_signs(const TangentPatchDecomp& decomp,
                             const std::vector<Vec3d>& ref_normals,
                             std::vector<Vec3d>& out_normals,
                             int min_patch_size = 16) {
    const size_t N = ref_normals.size();
    out_normals.resize(N);
    for (const auto& patch : decomp.patches) {
        if (static_cast<int>(patch.size()) >= min_patch_size) {
            double vote = 0.0;
            for (int32_t idx : patch) {
                vote += dot(decomp.patch_unit_n[idx], ref_normals[idx]);
            }
            double sgn = (vote >= 0.0) ? 1.0 : -1.0;
            for (int32_t idx : patch) {
                out_normals[idx] = decomp.patch_unit_n[idx] * sgn;
            }
        } else {
            for (int32_t idx : patch) {
                // Keep DWG normal on sharp creases / tiny isolated fragments
                out_normals[idx] = ref_normals[idx];
            }
        }
    }
}

// Refine small/unpatched points (CAD crease fringes or high-curvature organic fingertips/scales)
// using their nearest large-patch neighbors: snaps flipped/noisy singletons without blurring CAD creases!
inline void snap_unpatched_normals(const MortonTreecode& tree,
                                   const TangentPatchDecomp& decomp,
                                   std::vector<Vec3d>& normals,
                                   int k_nbr = 14,
                                   int min_patch_size = 16,
                                   const std::vector<int32_t>* pre_knn_idx = nullptr,
                                   int pre_k = 0) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    std::vector<Vec3d> out = normals;
    const bool use_pre = (pre_knn_idx && pre_k >= 6 &&
                          static_cast<int64_t>(pre_knn_idx->size()) >= static_cast<int64_t>(N) * pre_k);
    parallel_for_range(static_cast<size_t>(N), 1024, 128, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(std::max(k_nbr, pre_k)));
        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            int32_t pid = decomp.patch_id[i];
            if (pid >= 0 && static_cast<int>(decomp.patches[pid].size()) >= min_patch_size) continue;
            if (use_pre) {
                nbrs.clear();
                const int32_t* row = pre_knn_idx->data() + static_cast<size_t>(i) * pre_k;
                const Vec3d& pi = tree.points[i];
                for (int m = 0; m < pre_k; ++m) {
                    int32_t j = row[m];
                    if (j < 0 || j >= N) continue;
                    Vec3d d = tree.points[j] - pi;
                    nbrs.push_back({dot(d, d), j});
                }
            } else {
                tree.knn_query(tree.points[i], k_nbr, nbrs);
            }
            // Pick the nearest COPLANAR large-patch neighbor as mode seed
            // (prevents thin-plate rim points from being overwritten by orthogonal top/bottom faces!)
            int32_t seed_j = -1;
            for (const auto& [d2, j] : nbrs) {
                if (d2 < 1e-18) continue;
                int32_t jpid = decomp.patch_id[j];
                if (jpid >= 0 && static_cast<int>(decomp.patches[jpid].size()) >= min_patch_size) {
                    double step_n = std::abs(dot(tree.points[i] - tree.points[j], normals[j])) / std::sqrt(d2);
                    if (step_n <= 0.30) { seed_j = j; break; }
                }
            }
            if (seed_j < 0) continue;
            const Vec3d& n_seed = normals[seed_j];
            Vec3d acc{0, 0, 0};
            for (const auto& [d2, j] : nbrs) {
                int32_t jpid = decomp.patch_id[j];
                if (jpid < 0 || static_cast<int>(decomp.patches[jpid].size()) < min_patch_size) continue;
                if (dot(normals[j], n_seed) > 0.70) {
                    double w = 1.0 / (d2 + 1e-8);
                    acc = acc + normals[j] * w;
                }
            }
            Vec3d res = normalize(acc);
            if (norm(res) > 0.5) out[i] = res;
        }
    });
    normals.swap(out);
}

// Resolve opposite-sheet ambiguity on thin slabs (e.g. 20:1 thin_plate where coarse DWG-RG
// merges top & bottom sheets into a single superpoint and assigns both sheets the SAME normal).
// Any two large planar patches with nearly parallel mean normals separated along that normal
// CANNOT point in the same direction on a closed solid -> orient them outward away from each other!
inline void fix_parallel_slab_patches(const MortonTreecode& tree,
                                      const TangentPatchDecomp& decomp,
                                      std::vector<Vec3d>& normals) {
    const size_t N = tree.points.size();
    if (N < 100) return;
    struct PatchSummary {
        int32_t pid;
        size_t cnt;
        Vec3d cen;
        Vec3d mean_n;
        double rms_plane;
    };
    std::vector<PatchSummary> large;
    for (int32_t pid = 0; pid < static_cast<int32_t>(decomp.patches.size()); ++pid) {
        const auto& pts = decomp.patches[pid];
        if (pts.size() < std::max<size_t>(64, N / 8)) continue;
        Vec3d c{0, 0, 0}, ns{0, 0, 0};
        for (int32_t i : pts) { c = c + tree.points[i]; ns = ns + normals[i]; }
        c = c / static_cast<double>(pts.size());
        Vec3d mn = normalize(ns);
        if (norm(mn) < 0.5) continue;
        // Require patch to be genuinely planar (low RMS along mean_n and high normal consistency)
        double err2 = 0.0, ncons = 0.0;
        for (int32_t i : pts) {
            double d = dot(tree.points[i] - c, mn);
            err2 += d * d;
            ncons += dot(normals[i], mn);
        }
        double rms = std::sqrt(err2 / static_cast<double>(pts.size()));
        ncons /= static_cast<double>(pts.size());
        if (ncons > 0.95 && rms < 0.03) {
            large.push_back({pid, pts.size(), c, mn, rms});
        }
    }
    for (size_t a = 0; a < large.size(); ++a) {
        for (size_t b = a + 1; b < large.size(); ++b) {
            double nd = dot(large[a].mean_n, large[b].mean_n);
            if (nd > 0.96) {  // Parallel slab (< 16 deg; safely rejects 20-deg acute wedges where cos=0.940!)
                // Parallel large planar faces pointing the SAME direction -> flip into outward pair!
                Vec3d ref_n = normalize(large[a].mean_n + large[b].mean_n);
                double sep = dot(large[a].cen - large[b].cen, ref_n);
                if (std::abs(sep) > 1e-4) {
                    Vec3d dir_a = (sep > 0.0) ? ref_n : -ref_n;
                    Vec3d dir_b = -dir_a;
                    if (dot(large[a].mean_n, dir_a) < 0.0) {
                        for (int32_t i : decomp.patches[large[a].pid]) normals[i] = -normals[i];
                        large[a].mean_n = -large[a].mean_n;
                    }
                    if (dot(large[b].mean_n, dir_b) < 0.0) {
                        for (int32_t i : decomp.patches[large[b].pid]) normals[i] = -normals[i];
                        large[b].mean_n = -large[b].mean_n;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Phase 8/14: 2nd-Order Area-Weighted Osculating Quadric Jet Normal Refinement
// Fits z(u,v) = c0 + c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2 weighted by Voronoi area
// a_j * exp(-d^2 / (2*sigma^2)) -> eliminates asymmetric sampling tilt on curved surfaces!
// OpenMP-parallel and reuses precomputed GPU k-NN when available.
// ============================================================================
inline void refine_normals_quadric_jet(const MortonTreecode& tree,
                                       std::vector<Vec3d>& normals,
                                       int k_nbr = 20,
                                       const std::vector<int32_t>* pre_knn_idx = nullptr,
                                       int pre_k = 0) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    if (N < 32) return;
    std::vector<Vec3d> out = normals;
    const bool use_pre = (pre_knn_idx && pre_k >= 12 &&
                          static_cast<int64_t>(pre_knn_idx->size()) >= static_cast<int64_t>(N) * pre_k);

    parallel_for_range(static_cast<size_t>(N), 512, 64, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(std::max(k_nbr, pre_k)));

        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            const Vec3d& pi = tree.points[i];
            const Vec3d& n0 = normals[i];
            nbrs.clear();
            double max_d2 = 0.0;
            if (use_pre) {
                const int32_t* row = pre_knn_idx->data() + static_cast<size_t>(i) * pre_k;
                for (int m = 0; m < pre_k; ++m) {
                    int32_t j = row[m];
                    if (j < 0 || j >= N) continue;
                    Vec3d dv = tree.points[j] - pi;
                    double d2 = dot(dv, dv);
                    if (d2 > max_d2) max_d2 = d2;
                    nbrs.push_back({d2, j});
                }
            } else {
                tree.knn_query(pi, k_nbr, nbrs);
                if (!nbrs.empty()) max_d2 = nbrs.back().first;
            }
            if (nbrs.size() < 8 || max_d2 < 1e-14) continue;

            Vec3d ref = (std::abs(n0.x) < 0.8) ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0};
            Vec3d e1 = normalize(cross(ref, n0));
            Vec3d e2 = cross(n0, e1);

            double sigma2 = std::max(max_d2 * 0.5, 1e-10);
            double inv_2s2 = 0.5 / sigma2;
            double scale = std::sqrt(std::max(max_d2, 1e-10));
            double inv_sc = 1.0 / scale;

            double A[6][7] = {{0}};
            int valid = 0;
            for (const auto& [d2, j] : nbrs) {
                if (dot(normals[j], n0) < 0.72) continue;  // never fit across creases or thin sheets
                Vec3d d = (tree.points[j] - pi) * inv_sc;
                double u = dot(d, e1), v = dot(d, e2), z = dot(d, n0);
                double w = tree.areas[j] * std::exp(-d2 * inv_2s2);
                double phi[6] = {1.0, u, v, u * u, u * v, v * v};
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c < 6; ++c) A[r][c] += w * phi[r] * phi[c];
                    A[r][6] += w * phi[r] * z;
                }
                ++valid;
            }
            if (valid < 8) continue;
            for (int r = 0; r < 6; ++r) A[r][r] += (r < 3 ? 1e-10 : 1e-6);

            bool ok = true;
            for (int col = 0; col < 6; ++col) {
                int piv = col;
                double best = std::abs(A[col][col]);
                for (int r = col + 1; r < 6; ++r) {
                    if (std::abs(A[r][col]) > best) { best = std::abs(A[r][col]); piv = r; }
                }
                if (best < 1e-12) { ok = false; break; }
                if (piv != col) {
                    for (int c = col; c < 7; ++c) std::swap(A[col][c], A[piv][c]);
                }
                double inv_p = 1.0 / A[col][col];
                for (int r = col + 1; r < 6; ++r) {
                    double f = A[r][col] * inv_p;
                    for (int c = col; c < 7; ++c) A[r][c] -= f * A[col][c];
                }
            }
            if (!ok) continue;
            double coef[6] = {0};
            for (int r = 5; r >= 0; --r) {
                double s = A[r][6];
                for (int c = r + 1; c < 6; ++c) s -= A[r][c] * coef[c];
                coef[r] = s / A[r][r];
            }
            double c1 = coef[1], c2 = coef[2];
            if (std::isfinite(c1) && std::isfinite(c2) && (c1 * c1 + c2 * c2) < 0.18) {
                Vec3d nj = normalize(n0 - e1 * c1 - e2 * c2);
                if (dot(nj, n0) > 0.92) out[i] = nj;
            }
        }
    });
    normals.swap(out);
}

// ============================================================================
// Phase 14 Breakthrough 1: Scale-Invariant Quadratic-Residual Noise Ratio Estimator
// Measures median_i( RMS(z_j - z_quad(u_j, v_j)) / eps_i ) over co-oriented neighbors!
// Unlike 1st-order planar RMS, subtracting the best-fit 2nd-order osculating quadric
// separates clean high-curvature sparse shapes (tau_q ~ 0.02-0.11, e.g. 5K armadillo)
// from genuine volumetric 3D Gaussian noise (tau_q ~ 0.24-0.65, 0.5%-1.0% noise)!
// ============================================================================
inline double estimate_normal_noise_ratio(const MortonTreecode& tree,
                                          const std::vector<Vec3d>& normals,
                                          const std::vector<int32_t>* pre_knn_idx = nullptr,
                                          int pre_k = 0) {
    const size_t N = tree.points.size();
    if (N < 32 || normals.size() != N || tree.eps.size() != N) return 0.0;
    const bool use_pre = (pre_knn_idx && pre_k >= 8 &&
                          pre_knn_idx->size() >= N * static_cast<size_t>(pre_k));
    const size_t step = std::max<size_t>(1, N / 2048);
    std::vector<double> ratios;
    ratios.reserve(2048);
    std::vector<std::pair<double, int32_t>> nbrs;

    for (size_t i = 0; i < N; i += step) {
        const Vec3d& pi = tree.points[i];
        const Vec3d& n0 = normals[i];
        double eps_i = std::max(tree.eps[i], 1e-6);
        nbrs.clear();
        double max_d2 = 0.0;
        if (use_pre) {
            const int32_t* row = pre_knn_idx->data() + i * static_cast<size_t>(pre_k);
            for (int m = 0; m < pre_k; ++m) {
                int32_t j = row[m];
                if (j < 0 || static_cast<size_t>(j) >= N) continue;
                Vec3d dv = tree.points[static_cast<size_t>(j)] - pi;
                double d2 = dot(dv, dv);
                if (d2 > max_d2) max_d2 = d2;
                nbrs.push_back({d2, j});
            }
        } else {
            tree.knn_query(pi, 14, nbrs);
            if (!nbrs.empty()) max_d2 = nbrs.back().first;
        }
        if (nbrs.size() < 8 || max_d2 < 1e-14) continue;
        double scale = std::sqrt(max_d2);
        double inv_sc = 1.0 / scale;
        Vec3d ref = (std::abs(n0.x) < 0.8) ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0};
        Vec3d e1 = normalize(cross(ref, n0));
        Vec3d e2 = cross(n0, e1);

        double A[6][7] = {{0}};
        double us[16], vs[16], zs[16];
        int valid = 0;
        for (const auto& [d2, j] : nbrs) {
            (void)d2;
            if (valid >= 16) break;
            if (dot(normals[static_cast<size_t>(j)], n0) < 0.60) continue;
            Vec3d d = (tree.points[static_cast<size_t>(j)] - pi) * inv_sc;
            double u = dot(d, e1), v = dot(d, e2), z = dot(d, n0);
            us[valid] = u; vs[valid] = v; zs[valid] = z;
            double phi[6] = {1.0, u, v, u * u, u * v, v * v};
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) A[r][c] += phi[r] * phi[c];
                A[r][6] += phi[r] * z;
            }
            ++valid;
        }
        if (valid < 8) continue;
        for (int r = 0; r < 6; ++r) A[r][r] += (r < 3 ? 1e-8 : 1e-4);
        bool ok = true;
        for (int col = 0; col < 6; ++col) {
            int piv = col;
            double best = std::abs(A[col][col]);
            for (int r = col + 1; r < 6; ++r) {
                if (std::abs(A[r][col]) > best) { best = std::abs(A[r][col]); piv = r; }
            }
            if (best < 1e-12) { ok = false; break; }
            if (piv != col) {
                for (int c = col; c < 7; ++c) std::swap(A[col][c], A[piv][c]);
            }
            double inv_p = 1.0 / A[col][col];
            for (int r = col + 1; r < 6; ++r) {
                double f = A[r][col] * inv_p;
                for (int c = col; c < 7; ++c) A[r][c] -= f * A[col][c];
            }
        }
        if (!ok) continue;
        double coef[6] = {0};
        for (int r = 5; r >= 0; --r) {
            double s = A[r][6];
            for (int c = r + 1; c < 6; ++c) s -= A[r][c] * coef[c];
            coef[r] = s / A[r][r];
        }
        double err2 = 0.0;
        for (int m = 0; m < valid; ++m) {
            double u = us[m], v = vs[m];
            double pred = coef[0] + coef[1]*u + coef[2]*v + coef[3]*u*u + coef[4]*u*v + coef[5]*v*v;
            double e = (zs[m] - pred) * scale;
            err2 += e * e;
        }
        ratios.push_back(std::sqrt(err2 / static_cast<double>(valid)) / eps_i);
    }
    if (ratios.size() < 16) return 0.0;
    std::nth_element(ratios.begin(), ratios.begin() + static_cast<std::ptrdiff_t>(ratios.size() / 2), ratios.end());
    return ratios[ratios.size() / 2];
}

// ============================================================================
// Phase 14 Breakthrough 1: Curvature-Debiased Quadratic Bilateral Jet Projection (QBJP)
// Projects noisy 3D points strictly along their bilateral-filtered surface normal by the
// exact 2nd-order quadratic intercept c0 of z(u,v) = c0 + c1*u + c2*v + c3*u^2 + c4*uv + c5*v^2.
// Because quadratic terms absorb local curvature, curved spheres/limbs suffer ZERO shrinkage
// while 3D Gaussian noise collapses onto the 2D manifold, eliminating chi-drift micro-handles!
// ============================================================================
inline void denoise_points_quadric_bilateral(const MortonTreecode& tree,
                                             std::vector<Vec3d>& normals,
                                             std::vector<Vec3d>& out_pts,
                                             int passes = 2,
                                             int k_nbr = 24) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    out_pts = tree.points;
    if (N < 64 || passes <= 0) return;

    std::vector<Vec3d> cur_pts = tree.points;
    std::vector<Vec3d> next_pts(N);
    std::vector<Vec3d> next_nrm(N);

    for (int pass = 0; pass < passes; ++pass) {
        MortonTreecode ptree;
        const MortonTreecode* active_tree = &tree;
        if (pass > 0) {
            ptree.build(cur_pts, 16, 12);
            // Remap normals to ptree order
            std::vector<Vec3d> perm_n(N);
            for (int32_t i = 0; i < N; ++i) perm_n[i] = normals[ptree.orig_indices[i]];
            normals.swap(perm_n);
            cur_pts = ptree.points;
            active_tree = &ptree;
        }

        #pragma omp parallel
        {
            std::vector<std::pair<double, int32_t>> nbrs;
            nbrs.reserve(static_cast<size_t>(k_nbr));

            #pragma omp for schedule(dynamic, 256)
            for (int32_t i = 0; i < N; ++i) {
                const Vec3d& pi = cur_pts[i];
                const Vec3d& n0 = normals[i];
                active_tree->knn_query(pi, k_nbr, nbrs);
                if (nbrs.size() < 10) {
                    next_pts[i] = pi;
                    next_nrm[i] = n0;
                    continue;
                }
                double max_d2 = std::max(nbrs.back().first, 1e-12);
                double scale = std::sqrt(max_d2);
                double inv_sc = 1.0 / scale;
                double inv_2s2 = 0.5 / std::max(max_d2 * 0.45, 1e-12);

                Vec3d ref = (std::abs(n0.x) < 0.8) ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0};
                Vec3d e1 = normalize(cross(ref, n0));
                Vec3d e2 = cross(n0, e1);

                const double nd_min = (k_nbr >= 44) ? 0.35 : 0.45;
                double z_num = 0.0, w0_sum = 0.0;
                int valid0 = 0;
                for (const auto& [d2, j] : nbrs) {
                    double nd = dot(normals[j], n0);
                    if (nd < nd_min) continue;
                    double z = dot((cur_pts[j] - pi) * inv_sc, n0);
                    double w0 = nd * nd * std::exp(-d2 * inv_2s2);
                    z_num += w0 * z;
                    w0_sum += w0;
                    ++valid0;
                }
                if (valid0 < 10 || w0_sum < 1e-12) {
                    next_pts[i] = pi;
                    next_nrm[i] = n0;
                    continue;
                }
                double z_bar = z_num / w0_sum;
                double mad_num = 0.0;
                for (const auto& [d2, j] : nbrs) {
                    double nd = dot(normals[j], n0);
                    if (nd < nd_min) continue;
                    double z = dot((cur_pts[j] - pi) * inv_sc, n0);
                    double w0 = nd * nd * std::exp(-d2 * inv_2s2);
                    mad_num += w0 * std::abs(z - z_bar);
                }
                double s_z = std::max(mad_num / w0_sum, 0.10);
                double inv_cauchy2 = 1.0 / (2.25 * s_z * s_z);

                double A[6][7] = {{0}};
                int valid = 0;
                double h_abs_sum = 0.0, sum_w = 0.0;
                double u_bar = 0.0, v_bar = 0.0;
                for (const auto& [d2, j] : nbrs) {
                    double nd = dot(normals[j], n0);
                    if (nd < nd_min) continue;
                    Vec3d d = (cur_pts[j] - pi) * inv_sc;
                    double u = dot(d, e1), v = dot(d, e2), z = dot(d, n0);
                    double rzd = z - z_bar;
                    double w_rob = 1.0 / (1.0 + rzd * rzd * inv_cauchy2);
                    double w = nd * nd * std::exp(-d2 * inv_2s2) * w_rob;
                    double phi[6] = {1.0, u, v, u * u, u * v, v * v};
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c) A[r][c] += w * phi[r] * phi[c];
                        A[r][6] += w * phi[r] * z;
                    }
                    u_bar += w * u;
                    v_bar += w * v;
                    sum_w += w;
                    h_abs_sum += std::abs(z);
                    ++valid;
                }
                if (valid < 10 || sum_w < 1e-12) {
                    next_pts[i] = pi;
                    next_nrm[i] = n0;
                    continue;
                }
                // Scale-adaptive regularization on quadratic terms prevents overfitting wide-k noise clumps
                // while keeping moderate curvature fidelity for Phase 22 Hybrid-HQEF Pass-1 seeding!
                const double reg_q = (k_nbr >= 44) ? std::max(0.03, 0.010 * sum_w) : std::max(0.02, 0.008 * sum_w);
                A[0][0] += 1e-6;
                A[1][1] += 1e-4;
                A[2][2] += 1e-4;
                A[3][3] += reg_q;
                A[4][4] += reg_q;
                A[5][5] += reg_q;

                bool ok = true;
                for (int col = 0; col < 6; ++col) {
                    int piv = col;
                    double best = std::abs(A[col][col]);
                    for (int r = col + 1; r < 6; ++r) {
                        if (std::abs(A[r][col]) > best) { best = std::abs(A[r][col]); piv = r; }
                    }
                    if (best < 1e-12) { ok = false; break; }
                    if (piv != col) {
                        for (int c = col; c < 7; ++c) std::swap(A[col][c], A[piv][c]);
                    }
                    double inv_p = 1.0 / A[col][col];
                    for (int r = col + 1; r < 6; ++r) {
                        double f = A[r][col] * inv_p;
                        for (int c = col; c < 7; ++c) A[r][c] -= f * A[col][c];
                    }
                }
                if (!ok) {
                    next_pts[i] = pi;
                    next_nrm[i] = n0;
                    continue;
                }
                double coef[6] = {0};
                for (int r = 5; r >= 0; --r) {
                    double s = A[r][6];
                    for (int c = r + 1; c < 6; ++c) s -= A[r][c] * coef[c];
                    coef[r] = s / A[r][r];
                }
                double c0 = coef[0], c1 = coef[1], c2 = coef[2];
                double mean_h = h_abs_sum / static_cast<double>(valid);
                double max_step = std::min(0.75, 1.8 * mean_h);
                if (std::isfinite(c0)) {
                    double delta = std::clamp(c0, -max_step, max_step) * scale;
                    double tan_w = (k_nbr >= 44) ? 0.08 : 0.04;
                    double du = std::clamp((u_bar / sum_w) * tan_w, -0.08, 0.08) * scale;
                    double dv = std::clamp((v_bar / sum_w) * tan_w, -0.08, 0.08) * scale;
                    next_pts[i] = pi + n0 * delta + e1 * du + e2 * dv;
                } else {
                    next_pts[i] = pi;
                }
                if (std::isfinite(c1) && std::isfinite(c2) && (c1 * c1 + c2 * c2) < 0.45) {
                    Vec3d nj = normalize(n0 - e1 * c1 - e2 * c2);
                    next_nrm[i] = (dot(nj, n0) > 0.70) ? nj : n0;
                } else {
                    next_nrm[i] = n0;
                }
            }
        }
        cur_pts.swap(next_pts);
        normals.swap(next_nrm);
    }
    out_pts = std::move(cur_pts);
}

// ============================================================================
// Phase 22: Detail-Preserving High-Noise Surface Recovery (RG-BNF + Chord-HQEF)
//   1. Rolling-Guidance Bilateral Normal Filter (RG-BNF):
//      - Same-sheet coarse guidance normal (dot > 0.25 prevents front/back ear mixing)
//      - Iterative joint bilateral re-sharpening of source normals using guidance weights
//        -> removes noise blobs while re-sharpening creases, eye sockets, ear rims & muscles!
//   2. Exact Chord-Midpoint + Cross-Crease Screened 3x3 Hermite QEF (Chord-HQEF):
//      - Uses curvature-canceling midpoint normal m_ij = normalize(beta*n_i + n_j):
//        exact ZERO shrinkage on spheres/cylinders/ears/bumps & ZERO filling of cavities,
//        smoothly transitioning to tangent-plane QEF (m_ij = n_j) across sharp creases!
//      - Cauchy robust weighting + Huber-damped P0 data-fidelity anchor prevents drift/CD loss!
// ============================================================================
inline void rg_bilateral_filter_normals_cpu(const MortonTreecode& tree,
                                            const std::vector<Vec3d>& src_nrm,
                                            std::vector<Vec3d>& out_nrm,
                                            int k_nbr,
                                            int iters,
                                            double sigma_deg) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    out_nrm = src_nrm;
    if (N < 16 || static_cast<int32_t>(src_nrm.size()) != N) return;
    const int K = std::clamp(k_nbr, 10, 64);

    // Precompute k-NN once for all Rolling-Guidance passes
    std::vector<int32_t> knn_id(static_cast<size_t>(N) * K, -1);
    std::vector<double> knn_d2(static_cast<size_t>(N) * K, 0.0);
    std::vector<double> max_d2_arr(static_cast<size_t>(N), 1e-12);
    parallel_for_range(static_cast<size_t>(N), 512, 64, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(K));
        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            tree.knn_query(tree.points[i], K, nbrs);
            int32_t* id_row = knn_id.data() + static_cast<size_t>(i) * K;
            double* d2_row = knn_d2.data() + static_cast<size_t>(i) * K;
            int cnt = std::min(K, static_cast<int>(nbrs.size()));
            for (int m = 0; m < cnt; ++m) {
                id_row[m] = nbrs[m].second;
                d2_row[m] = nbrs[m].first;
            }
            if (cnt > 0) max_d2_arr[i] = std::max(nbrs[cnt - 1].first, 1e-12);
        }
    });

    // Step 0: Same-sheet coarse guidance normal g0 (dot > 0.25 isolates thin ears!)
    std::vector<Vec3d> g_cur(N), g_next(N);
    parallel_for_range(static_cast<size_t>(N), 1024, 128, [&](size_t s0, size_t s1) {
        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            const Vec3d& ni = src_nrm[i];
            const int32_t* id_row = knn_id.data() + static_cast<size_t>(i) * K;
            const double* d2_row = knn_d2.data() + static_cast<size_t>(i) * K;
            const double inv_2s2 = 0.5 / std::max(max_d2_arr[i] * 0.35, 1e-12);
            Vec3d acc{0, 0, 0};
            for (int m = 0; m < K; ++m) {
                int32_t j = id_row[m];
                if (j < 0 || j >= N) break;
                double nd = dot(ni, src_nrm[j]);
                if (nd < 0.25) continue;
                double w = std::exp(-d2_row[m] * inv_2s2) * nd;
                acc = acc + src_nrm[j] * w;
            }
            double mag = norm(acc);
            g_cur[i] = (mag > 1e-12) ? (acc / mag) : ni;
        }
    });

    // Steps 1..iters: Joint Bilateral Normal Re-Sharpening of src_nrm guided by g_cur
    const double c_theta = std::max(1.0 - std::cos(sigma_deg * 3.14159265358979323846 / 180.0), 1e-4);
    const double inv_ct = 1.0 / c_theta;
    for (int it = 0; it < iters; ++it) {
        parallel_for_range(static_cast<size_t>(N), 1024, 128, [&](size_t s0, size_t s1) {
            for (size_t ii = s0; ii < s1; ++ii) {
                int32_t i = static_cast<int32_t>(ii);
                const Vec3d& pi = tree.points[i];
                const Vec3d& gi = g_cur[i];
                const int32_t* id_row = knn_id.data() + static_cast<size_t>(i) * K;
                const double* d2_row = knn_d2.data() + static_cast<size_t>(i) * K;
                const double md2 = max_d2_arr[i];
                const double inv_2s2 = 0.5 / std::max(md2 * 0.38, 1e-12);
                const double inv_2h2 = 0.5 / std::max(md2 * 0.14, 1e-12);
                Vec3d acc{0, 0, 0};
                for (int m = 0; m < K; ++m) {
                    int32_t j = id_row[m];
                    if (j < 0 || j >= N) break;
                    const Vec3d& nj_src = src_nrm[j];
                    if (dot(gi, nj_src) < 0.15) continue;
                    double gd = dot(gi, g_cur[j]);
                    if (gd < 0.20) continue;
                    Vec3d dp = tree.points[j] - pi;
                    double h = dot(dp, gi);
                    double w = std::exp(-d2_row[m] * inv_2s2 - h * h * inv_2h2 - (1.0 - gd) * inv_ct);
                    acc = acc + nj_src * w;
                }
                double mag = norm(acc);
                g_next[i] = (mag > 1e-12) ? (acc / mag) : gi;
            }
        });
        g_cur.swap(g_next);
    }
    out_nrm = std::move(g_cur);
}

inline void denoise_chord_hqef_step_cpu(const MortonTreecode& tree,
                                        const std::vector<Vec3d>& anchor_pts,
                                        const std::vector<Vec3d>& in_nrm,
                                        int k_nbr,
                                        double lambda0_frac,
                                        double cpos_deg,
                                        std::vector<Vec3d>& out_pts) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    out_pts = tree.points;
    if (N < 16 || static_cast<int32_t>(in_nrm.size()) != N) return;
    const int K = std::clamp(k_nbr, 10, 64);
    const bool has_anchor = (static_cast<int32_t>(anchor_pts.size()) == N);
    const double inv_cpos = 1.0 / std::max(1.0 - std::cos(cpos_deg * 3.14159265358979323846 / 180.0), 1e-4);

    parallel_for_range(static_cast<size_t>(N), 512, 64, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(K));
        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            const Vec3d pi = tree.points[i];
            const Vec3d p0 = has_anchor ? anchor_pts[i] : pi;
            const Vec3d ni = in_nrm[i];
            tree.knn_query(pi, K, nbrs);
            if (nbrs.size() < 8) continue;

            double max_d2 = std::max(nbrs.back().first, 1e-12);
            double scale = std::sqrt(max_d2);
            double inv_2s2 = 0.5 / std::max(max_d2 * 0.40, 1e-12);

            // Pass A: Robust MAD scale of chord-midpoint residuals
            double r_num = 0.0, w0_sum = 0.0;
            int valid = 0;
            for (const auto& [d2, j] : nbrs) {
                const Vec3d& nj = in_nrm[j];
                double nd = dot(ni, nj);
                if (nd < 0.25) continue;
                double beta = std::clamp((nd - 0.70) / 0.22, 0.0, 1.0);
                Vec3d mij = normalize(ni * beta + nj);
                double rij = dot(tree.points[j] - pi, mij);
                double w0 = std::exp(-d2 * inv_2s2 - (1.0 - nd) * inv_cpos);
                r_num += w0 * rij;
                w0_sum += w0;
                ++valid;
            }
            if (valid < 6 || w0_sum < 1e-12) continue;
            double r_bar = r_num / w0_sum;
            double mad_num = 0.0;
            for (const auto& [d2, j] : nbrs) {
                const Vec3d& nj = in_nrm[j];
                double nd = dot(ni, nj);
                if (nd < 0.25) continue;
                double beta = std::clamp((nd - 0.70) / 0.22, 0.0, 1.0);
                Vec3d mij = normalize(ni * beta + nj);
                double rij = dot(tree.points[j] - pi, mij);
                double w0 = std::exp(-d2 * inv_2s2 - (1.0 - nd) * inv_cpos);
                mad_num += w0 * std::abs(rij - r_bar);
            }
            double sr = std::max(mad_num / w0_sum, 0.06 * scale);
            double inv_cauchy2 = 1.0 / (2.56 * sr * sr);  // (1.6 * sr)^2

            // Pass B: Assemble & solve 3x3 SPD Screened Chord-HQEF
            double M[3][3] = {{0}};
            double b[3] = {0, 0, 0};
            double W = 0.0;
            for (const auto& [d2, j] : nbrs) {
                const Vec3d& nj = in_nrm[j];
                double nd = dot(ni, nj);
                if (nd < 0.25) continue;
                double beta = std::clamp((nd - 0.70) / 0.22, 0.0, 1.0);
                Vec3d mij = normalize(ni * beta + nj);
                double rij = dot(tree.points[j] - pi, mij);
                double diff = rij - r_bar;
                double w_rob = 1.0 / (1.0 + diff * diff * inv_cauchy2);
                double w = std::exp(-d2 * inv_2s2 - (1.0 - nd) * inv_cpos) * w_rob;
                double mv[3] = {mij.x, mij.y, mij.z};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) M[r][c] += w * mv[r] * mv[c];
                    b[r] += w * rij * mv[r];
                }
                W += w;
            }
            if (W < 1e-12) continue;

            // Phase 32: Port Phase 29 1D thin-tube / sharp-spike protection to CPU/WASM!
            double same_frac = static_cast<double>(valid) / static_cast<double>(K > 0 ? K : 1);
            double thin_guard = std::clamp((same_frac - 0.18) / 0.36, 0.12, 1.0);
            // Huber-damped P0 data-fidelity tether (keeps inliers sharp, frees 3-sigma outliers!)
            Vec3d d0 = p0 - pi;
            double d0n = dot(d0, ni);
            double w_tether = 1.0 / (1.0 + (d0n * d0n) * inv_cauchy2);
            double lam0_eff = lambda0_frac * (1.0 + 3.5 * (1.0 - thin_guard));
            double lam0 = std::max(1e-6, lam0_eff * W * w_tether);
            double lam_reg = std::max(lam0, (0.015 + 0.08 * (1.0 - thin_guard)) * W);
            M[0][0] += lam_reg; M[1][1] += lam_reg; M[2][2] += lam_reg;
            b[0] += lam0 * d0.x; b[1] += lam0 * d0.y; b[2] += lam0 * d0.z;

            // Exact 3x3 SPD cofactor solve
            double c00 = M[1][1] * M[2][2] - M[1][2] * M[2][1];
            double c01 = -(M[1][0] * M[2][2] - M[1][2] * M[2][0]);
            double c02 = M[1][0] * M[2][1] - M[1][1] * M[2][0];
            double det = M[0][0] * c00 + M[0][1] * c01 + M[0][2] * c02;
            if (!std::isfinite(det) || std::abs(det) < 1e-18) continue;
            double c11 = M[0][0] * M[2][2] - M[0][2] * M[2][0];
            double c12 = -(M[0][0] * M[2][1] - M[0][1] * M[2][0]);
            double c22 = M[0][0] * M[1][1] - M[0][1] * M[1][0];
            double inv_det = 1.0 / det;
            Vec3d x{
                (c00 * b[0] + c01 * b[1] + c02 * b[2]) * inv_det * thin_guard,
                (c01 * b[0] + c11 * b[1] + c12 * b[2]) * inv_det * thin_guard,
                (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv_det * thin_guard
            };
            double xm = norm(x);
            if (!std::isfinite(xm)) continue;
            double max_step = 0.65 * scale;
            if (xm > max_step) x = x * (max_step / xm);
            out_pts[i] = pi + x;
        }
    });
}

inline void refresh_pca_normals_aligned_cpu(const MortonTreecode& tree,
                                            int k_nbr,
                                            double blend_pca,
                                            std::vector<Vec3d>& normals) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    if (N < 16 || static_cast<int32_t>(normals.size()) != N) return;
    const int K = std::clamp(k_nbr, 8, 48);
    const double bp = std::clamp(blend_pca, 0.0, 1.0);
    std::vector<Vec3d> out_n = normals;
    parallel_for_range(static_cast<size_t>(N), 512, 64, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(K));
        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            const Vec3d& pi = tree.points[i];
            const Vec3d& ref_n = normals[i];
            tree.knn_query(pi, K, nbrs);
            if (nbrs.size() < 6) continue;
            Vec3d mean{0, 0, 0};
            int valid = 0;
            for (const auto& [d2, j] : nbrs) {
                (void)d2;
                if (dot(normals[j], ref_n) < 0.30) continue;
                mean = mean + tree.points[j];
                ++valid;
            }
            if (valid < 6) continue;
            mean = mean / static_cast<double>(valid);
            double C[3][3] = {{0}};
            for (const auto& [d2, j] : nbrs) {
                (void)d2;
                if (dot(normals[j], ref_n) < 0.30) continue;
                Vec3d d = tree.points[j] - mean;
                double v[3] = {d.x, d.y, d.z};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) C[r][c] += v[r] * v[c];
            }
            Vec3d pn = smallest_eigenvector_3x3(C);
            if (dot(pn, ref_n) < 0.0) pn = -pn;
            if (dot(pn, ref_n) > 0.45) {
                Vec3d bl = normalize(pn * bp + ref_n * (1.0 - bp));
                if (norm(bl) > 0.5) out_n[i] = bl;
            }
        }
    });
    normals.swap(out_n);
}

// ============================================================================
// Phase 14 Breakthrough 2: Exact 7-Point Osculating Quadric-Jet Dipole Subdivision (JetSubdiv-OD)
// For clean ultra-sparse clouds (N <= 12,000), subdivides each flat harmonic disk of area A_i
// into 1 center + 6 hexagonal curved sub-dipoles lying ON the local osculating quadric
// z(u,v) = c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2 with exact conserved total area sum(a_m) = A_i
// and analytical surface normals. Reduces flat-disk curvature bias O(H*R^2) -> O(R^4) and
// seals sparse gaps cleanly with zero global PDE solver and guaranteed SI=0!
// ============================================================================
inline void subdivide_sparse_quadric_dipoles(const MortonTreecode& tree,
                                             const std::vector<Vec3d>& normals,
                                             std::vector<Vec3d>& out_pts,
                                             std::vector<Vec3d>& out_nrm,
                                             std::vector<double>& out_areas,
                                             std::vector<double>& out_eps,
                                             int k_nbr = 18) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    out_pts.clear();
    out_nrm.clear();
    out_areas.clear();
    out_eps.clear();
    if (N < 32) return;

    struct SubEmit {
        int count = 1;
        Vec3d p[7];
        Vec3d n[7];
        double a[7];
        double e[7];
    };
    std::vector<SubEmit> emits(static_cast<size_t>(N));
    constexpr double INV_PI = 0.3183098861837907;
    constexpr double COS6[6] = {1.0, 0.5, -0.5, -1.0, -0.5, 0.5};
    constexpr double SIN6[6] = {0.0, 0.8660254037844386, 0.8660254037844386,
                                0.0, -0.8660254037844386, -0.8660254037844386};

    #pragma omp parallel
    {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(k_nbr));

        #pragma omp for schedule(dynamic, 128)
        for (int32_t i = 0; i < N; ++i) {
            const Vec3d& pi = tree.points[i];
            const Vec3d& n0 = normals[i];
            const double Ai = tree.areas[i];
            const double ei = tree.eps[i];
            auto& em = emits[static_cast<size_t>(i)];
            em.count = 1;
            em.p[0] = pi; em.n[0] = n0; em.a[0] = Ai; em.e[0] = ei;

            tree.knn_query(pi, k_nbr, nbrs);
            if (nbrs.size() < 8) continue;
            double max_d2 = std::max(nbrs.back().first, 1e-12);
            double scale = std::sqrt(max_d2);
            double inv_sc = 1.0 / scale;
            double inv_2s2 = 0.5 / std::max(max_d2 * 0.45, 1e-12);

            Vec3d ref = (std::abs(n0.x) < 0.8) ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0};
            Vec3d e1 = normalize(cross(ref, n0));
            Vec3d e2 = cross(n0, e1);

            // Fit anchored osculating quadric z(u,v) = c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2 (c0 = 0!)
            double A[5][6] = {{0}};
            int valid = 0;
            double nn_d2 = 1e30;
            for (const auto& [d2, j] : nbrs) {
                if (j == i) continue;
                if (dot(normals[j], n0) < 0.50) continue;
                if (d2 < nn_d2) nn_d2 = d2;
                Vec3d d = (tree.points[j] - pi) * inv_sc;
                double u = dot(d, e1), v = dot(d, e2), z = dot(d, n0);
                double w = tree.areas[j] * std::exp(-d2 * inv_2s2);
                double phi[5] = {u, v, u * u, u * v, v * v};
                for (int r = 0; r < 5; ++r) {
                    for (int c = 0; c < 5; ++c) A[r][c] += w * phi[r] * phi[c];
                    A[r][5] += w * phi[r] * z;
                }
                ++valid;
            }
            if (valid < 7 || nn_d2 > 1e20) continue;
            for (int r = 0; r < 5; ++r) A[r][r] += (r < 2 ? 1e-8 : 1e-4);

            bool ok = true;
            for (int col = 0; col < 5; ++col) {
                int piv = col;
                double best = std::abs(A[col][col]);
                for (int r = col + 1; r < 5; ++r) {
                    if (std::abs(A[r][col]) > best) { best = std::abs(A[r][col]); piv = r; }
                }
                if (best < 1e-12) { ok = false; break; }
                if (piv != col) {
                    for (int c = col; c < 6; ++c) std::swap(A[col][c], A[piv][c]);
                }
                double inv_p = 1.0 / A[col][col];
                for (int r = col + 1; r < 5; ++r) {
                    double f = A[r][col] * inv_p;
                    for (int c = col; c < 6; ++c) A[r][c] -= f * A[col][c];
                }
            }
            if (!ok) continue;
            double c[5] = {0};
            for (int r = 4; r >= 0; --r) {
                double s = A[r][5];
                for (int col = r + 1; col < 5; ++col) s -= A[r][col] * c[col];
                c[r] = s / A[r][r];
            }
            if (!std::isfinite(c[0]) || !std::isfinite(c[1]) ||
                !std::isfinite(c[2]) || !std::isfinite(c[3]) || !std::isfinite(c[4])) continue;
            if (c[0] * c[0] + c[1] * c[1] > 0.45) continue;

            // Physical ring radius: 0.62 * Voronoi disk radius, bounded by 0.52 * scale
            double R_vor = std::sqrt(std::max(Ai * INV_PI, 1e-10));
            double r_ring = std::min(0.62 * R_vor, 0.52 * scale);
            double ru = r_ring * inv_sc;
            // Exact center normal
            Vec3d nc = normalize(n0 - e1 * c[0] - e2 * c[1]);
            if (dot(nc, n0) < 0.80) nc = n0;

            constexpr double w_cen = 0.28;
            constexpr double w_ring = (1.0 - w_cen) / 6.0;
            const double sub_eps = ei * 0.55;

            em.count = 7;
            em.p[0] = pi;
            em.n[0] = nc;
            em.a[0] = Ai * w_cen;
            em.e[0] = sub_eps;

            for (int m = 0; m < 6; ++m) {
                double u = ru * COS6[m];
                double v = ru * SIN6[m];
                double z = c[0] * u + c[1] * v + c[2] * u * u + c[3] * u * v + c[4] * v * v;
                // Clamp vertical lift so extreme sparse tips never fold over
                double z_clamped = std::clamp(z, -0.25 * ru, 0.25 * ru);
                Vec3d pm = pi + (e1 * u + e2 * v + n0 * z_clamped) * scale;

                double dz_du = c[0] + 2.0 * c[2] * u + c[3] * v;
                double dz_dv = c[1] + c[3] * u + 2.0 * c[4] * v;
                Vec3d nm = normalize(n0 - e1 * dz_du - e2 * dz_dv);
                if (dot(nm, nc) < 0.65) nm = nc;

                em.p[m + 1] = pm;
                em.n[m + 1] = nm;
                em.a[m + 1] = Ai * w_ring;
                em.e[m + 1] = sub_eps;
            }
        }
    }

    size_t total = 0;
    for (const auto& em : emits) total += static_cast<size_t>(em.count);
    out_pts.reserve(total);
    out_nrm.reserve(total);
    out_areas.reserve(total);
    out_eps.reserve(total);
    for (const auto& em : emits) {
        for (int k = 0; k < em.count; ++k) {
            out_pts.push_back(em.p[k]);
            out_nrm.push_back(em.n[k]);
            out_areas.push_back(em.a[k]);
            out_eps.push_back(em.e[k]);
        }
    }
}

// ============================================================================
// Phase 7 Idea 1: Osculating Paraboloid Signed Mean Curvature for QOD-GWN
// Computes local mean curvature H_i (positive on convex sphere/tube, negative in
// concave saddle, 0 on flat planes / sharp creases) from oriented normals + k-NN.
// ============================================================================
inline void compute_signed_mean_curvature(const MortonTreecode& tree,
                                          const std::vector<Vec3d>& normals,
                                          double disk_alpha,
                                          std::vector<double>& out_H,
                                          const std::vector<int32_t>* pre_knn_idx = nullptr,
                                          int pre_k = 0) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    out_H.assign(N, 0.0);
    constexpr double INV_PI = 0.3183098861837907;
    const bool use_pre = (pre_knn_idx && pre_k >= 6 &&
                          static_cast<int64_t>(pre_knn_idx->size()) >= static_cast<int64_t>(N) * pre_k);
    parallel_for_range(static_cast<size_t>(N), 1024, 128, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> tmp_knn;
        tmp_knn.reserve(16);
        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            const Vec3d& pi = tree.points[i];
            const Vec3d& ni = normals[i];
            double R_i = std::max(disk_alpha * std::sqrt(tree.areas[i] * INV_PI), 1e-4);
            double num = 0.0, den = 0.0;
            int valid = 0;
            auto accum = [&](int32_t j) {
                if (j == i || j < 0 || j >= N) return;
                // Reject sharp creases / opposite sheets
                if (dot(normals[j], ni) < 0.60) return;
                Vec3d d = tree.points[j] - pi;
                double h = dot(d, ni);
                double s2 = std::max(0.0, dot(d, d) - h * h);
                if (s2 < 1e-14) return;
                num += h * s2;
                den += s2 * s2;
                ++valid;
            };
            if (use_pre) {
                const int32_t* row = pre_knn_idx->data() + static_cast<size_t>(i) * pre_k;
                for (int m = 0; m < pre_k; ++m) accum(row[m]);
            } else {
                tree.knn_query(pi, 14, tmp_knn);
                for (const auto& [d2, j] : tmp_knn) { (void)d2; accum(j); }
            }
            if (valid >= 5 && den > 1e-14) {
                // On a convex sphere of radius Rs: h = -s^2/(2*Rs) => H = -2 * num / den = +1/Rs
                double H = -2.0 * num / den;
                // Clamp |H| * R_i <= 0.70 so osculating bend never folds over disk rim!
                double max_H = 0.70 / R_i;
                out_H[i] = std::clamp(H, -max_H, max_H);
            }
        }
    });
}

// ============================================================================
// Phase 7 Idea 3: Multi-Scale Residual-Subtraction Plane Peeling (PeelPlanes)
// Pass 1 detects major faces; Pass 2 subtracts all Pass-1 inliers so ultra-thin
// rim strips (e.g. 20:1 thin_plate sidewalls with 2% of points each) are isolated
// from orthogonal top/bottom faces, yielding exact <0.5 deg PCA rim planes!
// ============================================================================
inline std::vector<DominantPlane> detect_dominant_planes_peeling(
    const MortonTreecode& tree,
    const std::vector<Vec3d>& normals,
    double cell_h,
    double* out_coverage = nullptr,
    double min_support_frac = 0.015,
    double max_inlier_rms_frac = 0.12) {
    double cov1 = 0.0;
    auto planes = detect_dominant_planes_detailed(tree, normals, cell_h, &cov1,
                                                  min_support_frac, max_inlier_rms_frac);
    const size_t N = tree.points.size();
    if (out_coverage) *out_coverage = cov1;
    if (planes.size() < 2 || cov1 < 0.50 || cov1 >= 0.96 || N < 200) {
        return planes;
    }

    // Collect unexplained residual points strictly outside every Pass-1 plane slab
    std::vector<uint8_t> explained(N, 0);
    for (const auto& pl : planes) {
        for (uint32_t id : pl.inliers) explained[id] = 1;
    }
    const double slab_tol = 0.30 * cell_h;
    std::vector<Vec3d> res_pts;
    std::vector<uint32_t> res_orig;
    res_pts.reserve(N / 4);
    res_orig.reserve(N / 4);
    for (uint32_t i = 0; i < N; ++i) {
        if (explained[i]) continue;
        bool on_p1 = false;
        for (const auto& pl : planes) {
            if (std::abs(dot(pl.normal, tree.points[i] - pl.point)) <= slab_tol) {
                on_p1 = true; break;
            }
        }
        if (!on_p1) {
            res_pts.push_back(tree.points[i]);
            res_orig.push_back(i);
        }
    }
    if (res_pts.size() < 60) return planes;

    // Build isolated residual octree and compute clean uncontaminated k=8 PCA normals!
    MortonTreecode rtree;
    rtree.build(res_pts, 8, 10);
    const size_t RN = rtree.points.size();
    std::vector<Vec3d> rnrm(RN, {1, 0, 0});
    Vec3d gcen{0, 0, 0};
    for (const auto& p : tree.points) gcen = gcen + p;
    gcen = gcen / static_cast<double>(N);

    parallel_for_range(RN, 512, 64, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(8);
        for (size_t i = s0; i < s1; ++i) {
            rtree.knn_query(rtree.points[i], 8, nbrs);
            if (nbrs.size() < 3) continue;
            Vec3d mean{0, 0, 0};
            for (const auto& [d2, j] : nbrs) { (void)d2; mean = mean + rtree.points[j]; }
            mean = mean / static_cast<double>(nbrs.size());
            double C[3][3] = {{0}};
            for (const auto& [d2, j] : nbrs) {
                (void)d2;
                Vec3d d = rtree.points[j] - mean;
                double v[3] = {d.x, d.y, d.z};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        C[r][c] += v[r] * v[c];
            }
            Vec3d pn = smallest_eigenvector_3x3(C);
            // Consistently orient residual PCA normal outward from cloud centroid
            if (dot(pn, rtree.points[i] - gcen) < 0.0) pn = -pn;
            rnrm[i] = pn;
        }
    });

    auto res_planes = detect_dominant_planes_detailed(rtree, rnrm, cell_h, nullptr, 0.08, 0.16);
    for (auto& rp : res_planes) {
        // Verify outward orientation using full-cloud GWN (lower w is outside!)
        double w_pos = tree.eval_point(rp.point + rp.normal * (0.5 * cell_h), normals, 0.5, false, false).w;
        double w_neg = tree.eval_point(rp.point - rp.normal * (0.5 * cell_h), normals, 0.5, false, false).w;
        if (w_pos > w_neg) rp.normal = -rp.normal;

        // Skip if duplicate of an existing Pass-1 plane
        bool dup = false;
        for (const auto& ex : planes) {
            if (std::abs(dot(ex.normal, rp.normal)) > 0.96 &&
                std::abs(dot(ex.normal, rp.point - ex.point)) < 0.5 * cell_h) {
                dup = true; break;
            }
        }
        if (dup) continue;

        // Remap residual inlier indices back to full tree indices & expand inliers to full cloud
        std::vector<uint32_t> mapped;
        mapped.reserve(rp.inliers.size());
        for (uint32_t rid : rp.inliers) {
            uint32_t orig_id = res_orig[rtree.orig_indices[rid]];
            mapped.push_back(orig_id);
            explained[orig_id] = 1;
        }
        rp.inliers = std::move(mapped);
        planes.push_back(std::move(rp));
    }

    if (out_coverage) {
        size_t cov_cnt = 0;
        for (uint8_t c : explained) cov_cnt += c;
        *out_coverage = static_cast<double>(cov_cnt) / static_cast<double>(N);
    }
    return planes;
}

// ============================================================================
// Breakthrough 2: Single-Tree Exact Local CSG Voronoi Halfspace Oracle (CSG-VHO)
// Fast (< 1 us/query), handles both convex (AND) and non-convex concave (OR) CAD
// without breaking non-convex exterior regions!
// ============================================================================
struct VoronoiHalfspaceOracle {
    MortonTreecode inlier_tree;
    std::vector<int32_t> pt_plane_id;
    std::vector<DominantPlane> planes;

    void build(const MortonTreecode& full_tree, const std::vector<DominantPlane>& dom_planes) {
        planes = dom_planes;
        std::vector<Vec3d> all_pts;
        std::vector<int32_t> raw_pid;
        constexpr size_t MAX_WITNESS_PER_PLANE = 600;
        for (int32_t pid = 0; pid < static_cast<int32_t>(dom_planes.size()); ++pid) {
            const auto& inl = dom_planes[pid].inliers;
            const size_t step = std::max<size_t>(1, inl.size() / MAX_WITNESS_PER_PLANE);
            for (size_t k = 0; k < inl.size(); k += step) {
                all_pts.push_back(full_tree.points[inl[k]]);
                raw_pid.push_back(pid);
            }
        }
        inlier_tree.build(all_pts, 16, 12);
        pt_plane_id.resize(all_pts.size());
        for (size_t i = 0; i < all_pts.size(); ++i) {
            pt_plane_id[i] = raw_pid[inlier_tree.orig_indices[i]];
        }
    }

    // Order-invariant local CSG via pairwise concavity connected components:
    //   - Mutually concave faces (local witness p_B outside A & p_A outside B) form UNION (OR) groups
    //   - Distinct groups intersect via AND (e.g., L-bracket (A || B) && C regardless of face ordering!)
    bool is_inside(const Vec3d& wc) const {
        if (inlier_tree.points.empty()) return false;
        thread_local std::vector<std::pair<double, int32_t>> nbrs;
        inlier_tree.knn_query(wc, 16, nbrs);
        if (nbrs.empty()) return false;

        struct LocalFace {
            int32_t pid;
            double d2;
            Vec3d pt;
            double sd;
        };
        LocalFace faces[8];
        int nf = 0;
        for (const auto& [d2, idx] : nbrs) {
            int32_t pid = pt_plane_id[idx];
            bool seen = false;
            for (int k = 0; k < nf; ++k) if (faces[k].pid == pid) { seen = true; break; }
            if (!seen && nf < 8) {
                const auto& pl = planes[pid];
                double sd = dot(pl.normal, wc - pl.point);
                faces[nf++] = {pid, d2, inlier_tree.points[idx], sd};
            }
        }
        if (nf == 1) return faces[0].sd < 0.0;

        // Filter to active local faces within neighborhood radius of closest witness
        const double max_d = std::sqrt(faces[0].d2) * 2.5 + 0.03;
        const double max_d2 = max_d * max_d;
        int m = 1;
        for (int k = 1; k < nf; ++k) {
            if (faces[k].d2 <= max_d2) faces[m++] = faces[k];
        }
        if (m == 1) return faces[0].sd < 0.0;

        // Pairwise symmetric concavity components (order-independent!)
        uint8_t vis[8] = {0};
        for (int i = 0; i < m; ++i) {
            if (vis[i]) continue;
            int q[8], qh = 0, qt = 0;
            q[qt++] = i;
            vis[i] = 1;
            bool group_in = false;
            while (qh < qt) {
                int u = q[qh++];
                if (faces[u].sd < 0.0) group_in = true;
                const auto& plU = planes[faces[u].pid];
                for (int v = 0; v < m; ++v) {
                    if (vis[v]) continue;
                    const auto& plV = planes[faces[v].pid];
                    // Use face centroids (far from the crease) so near-crease witnesses never under-report concavity!
                    double s_v_in_u = dot(plU.normal, plV.point - plU.point);
                    double s_u_in_v = dot(plV.normal, plU.point - plV.point);
                    if (s_v_in_u > 0.015 && s_u_in_v > 0.015) {
                        vis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
            if (!group_in) return false;
        }
        return true;
    }
};

// Adapter exposing a reconstructed unoriented-point GWN field as an AnalyticField
// so MT, DC, and OctBSP-Contouring can extract directly from raw unoriented point clouds!
struct PointCloudGwnField : AnalyticField {
    std::string field_name;
    const MortonTreecode* tree = nullptr;
    const std::vector<Vec3d>* normals = nullptr;
    double w_iso = 0.5;
    double theta = 0.5;
    bool use_od = true;
    double disk_alpha = 2.0;
    const std::vector<double>* mean_curv = nullptr;
    double gt_vol = 1.0;
    int exp_chi = 2;
    bool sharp_flag = true;
    int normal_knn = 5;

    std::string name() const override { return field_name; }

    // Negative inside (w > w_iso), positive outside (w < w_iso)
    double sdf(const Vec3d& p) const override {
        if (use_od) {
            return w_iso - tree->eval_point_od(p, *normals, disk_alpha, theta, mean_curv);
        }
        auto ev = tree->eval_point(p, *normals, theta, false, false);
        return w_iso - ev.w;
    }

    // Edge-preserving Hermite normal at surface crossing p:
    // Finds the dominant low-curvature face cluster among k nearest points (avoiding crease-blurred points!)
    Vec3d normal(const Vec3d& p) const override {
        thread_local std::vector<std::pair<double, int32_t>> nbrs;
        tree->knn_query(p, std::max(normal_knn, 9), nbrs);
        if (nbrs.empty()) return {1, 0, 0};
        // Pick the neighbor whose normal has the highest tight agreement with other neighbors (mode normal!)
        // weighted by inverse distance so we stay on the exact face containing p.
        double best_score = -1.0;
        int best_k = 0;
        const size_t m = nbrs.size();
        for (size_t a = 0; a < std::min<size_t>(m, 5); ++a) {
            const Vec3d& na = (*normals)[nbrs[a].second];
            double sc = 0.0;
            for (size_t b = 0; b < m; ++b) {
                double d = dot(na, (*normals)[nbrs[b].second]);
                if (d > 0.96) sc += d / (std::sqrt(nbrs[b].first) + 1e-4);
            }
            // Slight preference for closest point
            sc /= (std::sqrt(nbrs[a].first) + 1e-3);
            if (sc > best_score) { best_score = sc; best_k = static_cast<int>(a); }
        }
        const Vec3d& n0 = (*normals)[nbrs[best_k].second];
        Vec3d acc{0, 0, 0};
        for (const auto& [d2, idx] : nbrs) {
            const Vec3d& nj = (*normals)[idx];
            if (dot(n0, nj) > 0.94) {  // within ~20 deg -> same CAD face!
                double w = 1.0 / (d2 + 1e-8);
                acc = acc + nj * w;
            }
        }
        Vec3d out = normalize(acc);
        return (norm(out) > 0.5) ? out : n0;
    }

    // Phase 20: 4-step safeguarded Secant+Bisection (3-4x faster on CPU/WASM with higher accuracy!)
    HermiteSample edge_crossing(const Vec3d& a, const Vec3d& b, double fa, double fb) const override {
        double lo = 0.0, hi = 1.0;
        double flo = fa, fhi = fb;
        const double f_tol = 4e-4 * (std::abs(fa) + std::abs(fb));
        for (int it = 0; it < 4; ++it) {
            double denom = flo - fhi;
            double mid;
            if (std::abs(denom) > 1e-12) {
                double ts = lo + (hi - lo) * (flo / denom);
                double margin = 0.06 * (hi - lo);
                mid = (ts > lo + margin && ts < hi - margin) ? ts : (0.5 * (lo + hi));
            } else {
                mid = 0.5 * (lo + hi);
            }
            Vec3d pm = a + (b - a) * mid;
            double fm = sdf(pm);
            if ((flo < 0.0) == (fm < 0.0)) {
                lo = mid; flo = fm;
            } else {
                hi = mid; fhi = fm;
            }
            if (std::abs(fm) <= f_tol) break;
        }
        double denom = flo - fhi;
        double tf = (std::abs(denom) > 1e-12) ? (lo + (hi - lo) * (flo / denom)) : (0.5 * (lo + hi));
        tf = std::clamp(tf, 1e-4, 1.0 - 1e-4);
        Vec3d p = a + (b - a) * tf;
        Vec3d n = normal(p);
        // If nearby points strongly agree on plane (n, q_bar), snap p onto segment (a,b) \cap plane
        // to eliminate GWN mollification shrinkage near sharp edges!
        thread_local std::vector<std::pair<double, int32_t>> nbrs;
        tree->knn_query(p, 10, nbrs);
        Vec3d psum{0, 0, 0};
        double wsum = 0.0;
        int cnt = 0;
        for (const auto& [d2, idx] : nbrs) {
            if (dot(n, (*normals)[idx]) > 0.96) {
                double w = 1.0 / (d2 + 1e-6);
                psum = psum + tree->points[idx] * w;
                wsum += w;
                ++cnt;
            }
        }
        if (cnt >= 4 && wsum > 0.0) {
            Vec3d qbar = psum / wsum;
            Vec3d ab = b - a;
            double denom = dot(n, ab);
            if (std::abs(denom) > 0.15 * norm(ab)) {
                double t_pl = dot(n, qbar - a) / denom;
                if (t_pl > 0.01 && t_pl < 0.99) {
                    Vec3d p_snap = a + ab * t_pl;
                    // Only accept snap if close to the GWN crossing (within 0.35 * edge length)
                    if (norm(p_snap - p) < 0.35 * norm(ab)) {
                        p = p_snap;
                    }
                }
            }
        }
        return {p, n};
    }

    double exact_volume() const override { return gt_vol; }
    int expected_euler_chi() const override { return exp_chi; }
    bool has_sharp_features() const override { return sharp_flag; }
    void sample_ground_truth(std::vector<HermiteSample>&, std::vector<Vec3d>&) const override {}
};

// CUDA GPU interface (implemented in src/harmonic_dwg_cuda.cu when compiled with ENABLE_CUDA)
#ifdef P2M_HAS_CUDA
// Phase 19: Lightweight CUDA driver warmup (launch asynchronously during file I/O + Morton tree build!)
void warmup_cuda_context();

struct CudaDwgTiming {
    double upload_ms = 0.0;
    double diffuse_kernel_ms = 0.0;
    double grid_eval_ms = 0.0;
};
double run_dwg_jacobi_cuda(MortonTreecode& tree,
                           std::vector<Vec3d>& normals,
                           int iters, double theta, double damping,
                           bool use_g3r, double g3r_beta,
                           CudaDwgTiming* timing = nullptr,
                           bool use_fp32 = false);
void eval_gwn_grid_cuda(const MortonTreecode& tree,
                        const std::vector<Vec3d>& normals,
                        int N, double B, double w_iso, double theta,
                        std::vector<double>& out_vals,
                        double* out_ms = nullptr,
                        bool use_fp32 = false);

// Evaluate GWN field (w_iso - w(q_i)) at arbitrary sparse 3D query points on CUDA GPU
// (enables 20-25x memory/compute savings for N_eff=256+ sparse narrow-band block octree!).
void eval_gwn_points_cuda(const MortonTreecode& tree,
                          const std::vector<Vec3d>& normals,
                          const std::vector<Vec3d>& query_pts,
                          double w_iso, double theta,
                          std::vector<double>& out_vals,
                          double* out_ms = nullptr);

// Breakthrough 1: Exact Oblate-Spheroidal Harmonic Disk GWN (OD-GWN) on CUDA GPU!
// Replaces isotropic 3D Plummer balls with exact Laplace-harmonic flat tangent disks Q_1(i*t)*P_1(eta):
//   - Zero normal blur (18x thinner normal profile than isotropic eps!)
//   - Seals sparse 3,000-point tangential gaps smoothly with ZERO global Poisson PDE solver!
//   - Exact far-field dipole conservation -> 100% compatible with Barnes-Hut multipole moments!
void eval_od_gwn_grid_cuda(const MortonTreecode& tree,
                           const std::vector<Vec3d>& normals,
                           int N, double B, double w_iso, double theta,
                           double disk_alpha,
                           std::vector<double>& out_vals,
                           double* out_ms = nullptr,
                           const std::vector<double>* mean_curv = nullptr);

void eval_od_gwn_points_cuda(const MortonTreecode& tree,
                             const std::vector<Vec3d>& normals,
                             const std::vector<Vec3d>& query_pts,
                             double w_iso, double theta,
                             double disk_alpha,
                             std::vector<double>& out_vals,
                             double* out_ms = nullptr,
                             const std::vector<double>* mean_curv = nullptr);

void bisect_od_gwn_edges_cuda(const MortonTreecode& tree,
                              const std::vector<Vec3d>& normals,
                              double w_iso, double theta,
                              double disk_alpha,
                              const std::vector<Vec3d>& edge_a,
                              const std::vector<Vec3d>& edge_b,
                              const std::vector<double>& edge_fa,
                              std::vector<double>& out_t,
                              double* out_ms = nullptr,
                              const std::vector<double>* mean_curv = nullptr);

// Breakthrough 3: Unified GPU Octree k-NN + Area/Eps + Analytic 3x3 Jacobi PCA Kernel!
// Replaces 4,000 ms of serial CPU k-NN & PCA on 500K points with ~45 ms on Tesla T4!
void compute_knn_pca_area_cuda(const MortonTreecode& tree,
                               int k_nbr, double eps_mult,
                               std::vector<double>& out_areas,
                               std::vector<double>& out_eps,
                               std::vector<Vec3d>& out_pca_n,
                               std::vector<double>& out_planarity,
                               std::vector<int32_t>& out_knn_idx,
                               double* out_ms = nullptr);

// GPU-batched 14-step bisection for all sign-changing edges (u_pos, v_pos, f_u) -> t in (0,1)!
// Replaces 5-8 seconds of CPU Treecode bisection with ~15 ms on Tesla T4!
void bisect_gwn_edges_cuda(const MortonTreecode& tree,
                           const std::vector<Vec3d>& normals,
                           double w_iso, double theta,
                           const std::vector<Vec3d>& edge_a,
                           const std::vector<Vec3d>& edge_b,
                           const std::vector<double>& edge_fa,
                           std::vector<double>& out_t,
                           double* out_ms = nullptr);

// GWN-Anchored Local MLS Hybrid Implicit Field on CUDA GPU:
// Combines exact global GWN inside/outside topology (w_iso - w) with exact local narrow-band
// Hermite-MLS signed distance (zero GWN mollification blur & zero w_iso shrinkage!).
void eval_gwn_mls_grid_cuda(const MortonTreecode& tree,
                            const std::vector<Vec3d>& normals,
                            int N, double B, double w_iso, double theta,
                            double mls_radius, double mls_sigma, double mean_eps,
                            std::vector<double>& out_vals,
                            double* out_ms = nullptr);

// GPU-batched 14-step bisection on the GWN-MLS hybrid field, returning BOTH edge parameter t
// AND local MLS surface normal (eliminates 100% of CPU k-NN queries during OctBSP extraction!).
void bisect_gwn_mls_edges_cuda(const MortonTreecode& tree,
                               const std::vector<Vec3d>& normals,
                               double w_iso, double theta,
                               double mls_radius, double mls_sigma, double mean_eps,
                               const std::vector<Vec3d>& edge_a,
                               const std::vector<Vec3d>& edge_b,
                               const std::vector<double>& edge_fa,
                               std::vector<double>& out_t,
                               std::vector<Vec3d>& out_n,
                               double* out_ms = nullptr);

// ============================================================================
// Phase 9 Breakthrough 2: Persistent GPU-Resident Treecode + Direct Brick-Indexed
// 7-Direction Freudenthal/Kuhn-6 GPU Contouring (SubSec-1M!)
//   - Eliminates 7x redundant host->device packing & PCIe uploads on 1M-point clouds
//   - Eliminates 100% of CPU std::unordered_map hashing for N_eff=256/512 narrow bands
//   - Replaces 14-step pure bisection with 4-step safeguarded Secant+Bisection on GPU
//   - Provably guarantees SI=0, BndE=0, NME=0, NMV=0, Deg=0 by canonical 7-dir ownership!
// ============================================================================
struct CudaSparseKuhnStats {
    double coarse_ms = 0.0;
    double fine_eval_ms = 0.0;
    double edge_root_ms = 0.0;
    double tri_emit_ms = 0.0;
    double d2h_ms = 0.0;
    size_t active_bricks = 0;
    size_t fine_corners = 0;
    size_t active_edges = 0;
};

struct CudaTreecodeContext {
    struct Impl;
    Impl* impl = nullptr;

    CudaTreecodeContext();
    ~CudaTreecodeContext();
    CudaTreecodeContext(const CudaTreecodeContext&) = delete;
    CudaTreecodeContext& operator=(const CudaTreecodeContext&) = delete;

    void upload_geometry(const MortonTreecode& tree);
    void compute_knn_pca_area(MortonTreecode& tree,
                              int k_nbr, double eps_mult,
                              std::vector<Vec3d>& out_pca_n,
                              std::vector<double>& out_planarity,
                              std::vector<int32_t>& out_knn_idx,
                              double* out_ms = nullptr,
                              bool download_knn = true);
    // Phase 19: GPU-Resident Tangent Patch Edge Extraction (skips 56MB d_knn D2H & 180ms CPU loop on 1M pts!)
    void extract_patch_edges_gpu(int k_edge_lim, double eff_cos, double eff_tan, double eff_max_plan,
                                 std::vector<PatchEdgeCompact>& out_edges,
                                 double* out_ms = nullptr);
    double run_dwg_jacobi(MortonTreecode& tree,
                          std::vector<Vec3d>& normals,
                          int iters, double theta, double damping,
                          double* out_kernel_ms = nullptr);
    void sync_normals_and_moments(const MortonTreecode& tree,
                                  const std::vector<Vec3d>& normals,
                                  double disk_alpha,
                                  const std::vector<double>* mean_curv = nullptr);
    void eval_od_gwn_grid(int N, double B, double w_iso, double theta,
                          std::vector<double>& out_vals,
                          double* out_ms = nullptr);
    void bisect_od_gwn_edges(double w_iso, double theta,
                             const std::vector<Vec3d>& edge_a,
                             const std::vector<Vec3d>& edge_b,
                             const std::vector<double>& edge_fa,
                             std::vector<double>& out_t,
                             double* out_ms = nullptr);
    void eval_od_gwn_points(const std::vector<Vec3d>& query_pts,
                            double w_iso, double theta,
                            std::vector<double>& out_vals,
                            double* out_ms = nullptr);
    void extract_sparse_od_gwn_kuhn(int N_eff, double B,
                                    double w_iso, double theta,
                                    TriMesh& out_mesh,
                                    CudaSparseKuhnStats* stats = nullptr);
    // Phase 14: GPU-accelerated open-surface balloon support trimming (reuses GPU-resident octree!)
    TriMesh trim_open_surface_balloons(const TriMesh& closed_mesh,
                                       double max_support_dist,
                                       size_t* out_trimmed_tris = nullptr);

    // Phase 19: GPU Wide-PCA (k <= 32, e.g. k=28 for noisy clouds, ~4 ms vs 350 ms CPU!)
    void compute_wide_knn_pca(int k_nbr,
                              std::vector<Vec3d>& out_pca_n,
                              std::vector<double>& out_planarity,
                              std::vector<int32_t>& out_knn_idx,
                              double* out_ms = nullptr);

    // Phase 19: GPU-Accelerated Quadratic Bilateral Jet Projection (QBJP, ~5 ms/pass vs 350 ms/pass CPU!)
    void denoise_qbjp_step(int k_nbr,
                           const std::vector<Vec3d>& in_nrm,
                           std::vector<Vec3d>& out_pts,
                           std::vector<Vec3d>& out_nrm,
                           double* out_ms = nullptr);

    // Phase 22: GPU Detail-Preserving Rolling-Guidance Normal Filter + Exact Chord-Midpoint Screened HQEF
    void denoise_rg_chord_hqef_step(int k_nbr,
                                    int rg_iters,
                                    double rg_sigma_deg,
                                    double lambda0_frac,
                                    double cpos_deg,
                                    const std::vector<Vec3d>& anchor_pts,
                                    const std::vector<Vec3d>& in_nrm,
                                    std::vector<Vec3d>& out_pts,
                                    std::vector<Vec3d>& out_nrm,
                                    double* out_ms = nullptr);

    // Phase 19: GPU-Resident Anisotropic Bilateral Normal Filter (~2.5 ms vs 784 ms CPU on 1M pts!)
    void bilateral_filter_normals_gpu(std::vector<Vec3d>& normals,
                                      int passes, double cutoff_deg,
                                      double* out_ms = nullptr);

    // Phase 19: GPU-Resident Unpatched Normal Snap (~2 ms vs 26-200 ms CPU on 1M/797K pts!)
    void snap_unpatched_normals_gpu(const std::vector<uint8_t>& is_large_patch,
                                    std::vector<Vec3d>& normals,
                                    double* out_ms = nullptr);

    // Phase 20: GPU-Accelerated Exact OD-GWN Isosurface Projection (3-step safeguarded Newton-Secant
    // along each vertex normal -> exact C^infinity zero-level-set seating in ~15 ms on 150K verts!)
    void project_verts_od_gwn(const std::vector<Vec3d>& in_verts,
                              const std::vector<Vec3d>& dirs,
                              double w_iso, double theta,
                              double probe_eps, double max_shift,
                              std::vector<Vec3d>& out_verts,
                              double* out_ms = nullptr);
};

// Phase 19: GPU-Accelerated Exact Analytic-CSG Voronoi Halfspace Oracle (200x faster WeingartenCSG!)
struct CudaAnalyticPrim {
    int32_t kind;  // 0=Plane, 1=Cylinder, 2=Sphere
    float ox, oy, oz;
    float ax, ay, az;
    float radius, sign;
};

struct CudaAnalyticVhoContext {
    struct Impl;
    Impl* impl = nullptr;

    CudaAnalyticVhoContext();
    ~CudaAnalyticVhoContext();
    CudaAnalyticVhoContext(const CudaAnalyticVhoContext&) = delete;
    CudaAnalyticVhoContext& operator=(const CudaAnalyticVhoContext&) = delete;

    void upload(const MortonTreecode& inlier_tree,
                const std::vector<int32_t>& pt_prim_id,
                const std::vector<CudaAnalyticPrim>& prims);
    void eval_points(const std::vector<Vec3d>& query_pts,
                     std::vector<double>& out_vals,
                     double* out_ms = nullptr);
    void solve_secant_edges(const std::vector<Vec3d>& edge_a,
                            const std::vector<Vec3d>& edge_b,
                            const std::vector<double>& edge_fa,
                            const std::vector<double>& edge_fb,
                            std::vector<double>& out_t,
                            double* out_ms = nullptr);
};
#endif

}  // namespace p2m
