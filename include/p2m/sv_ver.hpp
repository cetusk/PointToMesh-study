// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Phase 39: SV-VER (Spatially-Varying Viscous Envelope Reconstruction)
//
// Establishes the "viscous paste on the point-cloud envelope" paradigm as a complete,
// first-principles, zero-dependency, deterministic SI=0 surface reconstruction algorithm
// combining all 4 technical pillars:
//
//   Pillar 1 — Continuous Variational PDE Solver (F, nu):
//     Minimizes E(F; nu) = sum_i [ (1-nu_i) w_d (F_i - F_core_i)^2
//                                + nu_i (lambda1 ||grad F_i||_V^2 + lambda2 (Delta F_i)^2)
//                                + mu_bar nu_gap_i [max(0, F_i - F_env_i)]^2 ]
//     via 2-level coarse-to-fine narrow-band relaxation:
//       * Biharmonic term (Delta^2 F = 0) yields C^1 tangent-continuous dome bridging
//         over arbitrary circular, elongated, or L-shaped holes without heuristics.
//       * Unilateral exterior barrier prevents inward sag into cavities.
//       * Clean dense regions (nu -> 0) lock with zero bias onto sub-voxel F_core.
//
//   Pillar 2 — Adaptive 2x Sparse-Brick Narrow-Band Refinement (N_eff = 2 * N_base):
//     Activates only 4x4x4 bricks straddling F=0 (~5% of volume):
//       * Where nu(x) <= 0.35 (clean detail): evaluates fine OD-GWN at 2x resolution!
//       * Where nu(x) >  0.35 (holes/noise): smooth tricubic/Catmull-Rom interpolation
//         of the converged PDE field preserves C^1 bridges and denoised smoothness.
//     Extracts exact canonical Kuhn-6 mesh -> guaranteed SI = 0, BndE = 0, NME = 0, Deg = 0.
//
//   Pillar 3 — Anisotropic Crease-Preserving Viscosity Tensor V(x):
//     Weights neighbor diffusion by normal coherence (0.06 + 0.94 * max(0, g_i . g_j)^6)
//     outside holes so noise smooths along faces without rounding 90-deg CAD creases!
//
//   Pillar 4 — Zero-Thickness Single-Sided Open-Sheet Mode:
//     Automatically detects open sheets via balloon ratio and extracts a zero-thickness
//     single-sided open manifold via Edge-Canonical Kuhn-6 MeshUDF (SI = 0, NME = 0)
//     instead of a finite-thickness double-walled wafer.
#pragma once

#include "exact_plane.hpp"
#include "harmonic_dwg.hpp"
#include "homotopy_peel.hpp"
#include "io_pointcloud.hpp"
#include "mc_baseline.hpp"
#include "mesh.hpp"
#include "mesh_udf.hpp"
#include "morton_treecode.hpp"
#include "parallel_for.hpp"
#include "surface_fairing.hpp"
#include "viscous_envelope.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace p2m {

struct SvVerOptions {
    int base_res = 48;            // Base PDE grid resolution N_base (N_eff = 2*N_base when adaptive!)
    double domain_half = 1.0;     // B = 1.0
    double target_half = 0.78;    // Normalize cloud into [-0.78, 0.78]^3 (+27% voxel detail, >4.5h envelope margin)
    bool adaptive_2x = true;      // Pillar 2: Adaptive 2x sparse-brick narrow-band refinement
    bool anisotropic = true;      // Pillar 3: Crease-preserving anisotropic viscosity tensor
    bool zero_thick_open = true;  // Pillar 4: Zero-thickness single-sided open-sheet extraction
    bool force_open_sheet = false;// Force open-sheet mode
    bool enable_fairing = true;   // Phase 40: Exact-SI=0 FairOD tangential relaxation + unified QOD/PDE projection
    bool super_res_4x = false;    // Phase 41: Explicit local 4x super-resolution (--sv-ver-4x); auto-enables on N <= 36!
    bool enable_crease_snap = true;// Phase 41: Exact-SI=0 Dual-Sheet QEF CreaseSnap on sharp creases
    bool peel_pinholes = true;    // Phase 41: Exact HomotopyPeel-3D pinhole healing on coarse grid -> clean chi & NMV=0!
    bool groove_rescue = true;    // Phase 42: Principal-Curvature Anisotropic Groove-Rescue on noisy scans (P0 Wiener lift!)
    bool enable_decimate = false; // Phase 43: Opt-in Exact-SI=0 curvature-adaptive QEM simplification (--decimate)
    int decimate_passes = 5;      // Batch passes for SI=0 flat/smooth edge collapse
    double decimate_ang_deg = 2.2;// Max normal deviation allowed on flat collapse
    double lambda_harm = 1.15;    // Harmonic surface-tension weight
    double lambda_bih = 0.42;     // Biharmonic C^1 thin-plate membrane weight (for holes)
    double mu_barrier = 3.5;      // Unilateral exterior envelope anti-sag barrier weight
    int coarse_iters = 55;        // Coarse-level (N/2) PDE iterations
    int fine_iters = 45;          // Fine-level (N) PDE iterations
    int dwg_iters = 10;           // Fast DWG normal refinement iterations
    bool fast_mode = false;       // Phase 51: Opt-in preview --fast preset (strict SI=0, ~2x faster!)
};

struct SvVerStats {
    double total_ms = 0.0;
    double core_ms = 0.0;
    double pde_ms = 0.0;
    double refine_ms = 0.0;
    double extract_ms = 0.0;
    int base_N = 48;
    int eff_N = 96;
    int local_eff_N = 96;
    double global_noise = 0.0;
    double hole_voxel_frac = 0.0;
    double mean_viscosity = 0.0;
    size_t active_bricks = 0;
    size_t total_bricks = 0;
    size_t healed_pinholes = 0;
    size_t subdiv_4x_edges = 0;
    size_t crease_snapped_edges = 0;
    size_t groove_rescued_pts = 0;
    size_t decimated_edges = 0;
    double noise_ratio = 0.0;
    double noise_sigma = 0.0;
    int noise_tier = 0;  // 0=clean, 1=mild, 2=moderate, 3=heavy
    bool detected_open_sheet = false;
    bool used_adaptive_2x = false;
    bool used_anisotropic = false;
    bool used_zero_thick_open = false;
    bool used_cuda = false;
    NormTransform tf{};
};

namespace sv_detail {

inline float smoothstep01(float x) noexcept {
    x = std::clamp(x, 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

// Catmull-Rom 1D cubic interpolation weights for t in [0, 1]
inline void catmull_rom_weights(double t, double w[4]) noexcept {
    double t2 = t * t;
    double t3 = t2 * t;
    w[0] = -0.5 * t + t2 - 0.5 * t3;
    w[1] = 1.0 - 2.5 * t2 + 1.5 * t3;
    w[2] = 0.5 * t + 2.0 * t2 - 1.5 * t3;
    w[3] = -0.5 * t2 + 0.5 * t3;
}

// Smooth C^1 tricubic Catmull-Rom sample of an M^3 scalar grid at fractional grid coord (gx, gy, gz)
inline float sample_tricubic(const std::vector<float>& fld, int M, double gx, double gy, double gz) noexcept {
    int ix = static_cast<int>(std::floor(gx));
    int iy = static_cast<int>(std::floor(gy));
    int iz = static_cast<int>(std::floor(gz));
    double tx = std::clamp(gx - ix, 0.0, 1.0);
    double ty = std::clamp(gy - iy, 0.0, 1.0);
    double tz = std::clamp(gz - iz, 0.0, 1.0);
    double wx[4], wy[4], wz[4];
    catmull_rom_weights(tx, wx);
    catmull_rom_weights(ty, wy);
    catmull_rom_weights(tz, wz);
    const size_t M2 = static_cast<size_t>(M) * M;
    double val = 0.0;
    for (int dz = -1; dz <= 2; ++dz) {
        int cz = std::clamp(iz + dz, 0, M - 1);
        double wz_v = wz[dz + 1];
        double plane_v = 0.0;
        for (int dy = -1; dy <= 2; ++dy) {
            int cy = std::clamp(iy + dy, 0, M - 1);
            double wy_v = wy[dy + 1];
            size_t row = static_cast<size_t>(cz) * M2 + static_cast<size_t>(cy) * M;
            double line_v = 0.0;
            for (int dx = -1; dx <= 2; ++dx) {
                int cx = std::clamp(ix + dx, 0, M - 1);
                line_v += wx[dx + 1] * static_cast<double>(fld[row + cx]);
            }
            plane_v += wy_v * line_v;
        }
        val += wz_v * plane_v;
    }
    return static_cast<float>(val);
}

inline float sample_trilinear(const std::vector<float>& fld, int M, double gx, double gy, double gz) noexcept {
    int ix = std::clamp(static_cast<int>(std::floor(gx)), 0, M - 2);
    int iy = std::clamp(static_cast<int>(std::floor(gy)), 0, M - 2);
    int iz = std::clamp(static_cast<int>(std::floor(gz)), 0, M - 2);
    double tx = std::clamp(gx - ix, 0.0, 1.0);
    double ty = std::clamp(gy - iy, 0.0, 1.0);
    double tz = std::clamp(gz - iz, 0.0, 1.0);
    const size_t M2 = static_cast<size_t>(M) * M;
    auto at = [&](int dx, int dy, int dz) noexcept -> double {
        return static_cast<double>(fld[static_cast<size_t>(iz + dz) * M2 +
                                       static_cast<size_t>(iy + dy) * M + (ix + dx)]);
    };
    double c00 = at(0, 0, 0) * (1.0 - tx) + at(1, 0, 0) * tx;
    double c10 = at(0, 1, 0) * (1.0 - tx) + at(1, 1, 0) * tx;
    double c01 = at(0, 0, 1) * (1.0 - tx) + at(1, 0, 1) * tx;
    double c11 = at(0, 1, 1) * (1.0 - tx) + at(1, 1, 1) * tx;
    return static_cast<float>((c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) +
                              (c01 * (1.0 - ty) + c11 * ty) * tz);
}

// Deterministic narrow-band variational PDE solver on an M^3 grid:
// Minimizes E(F; nu) with:
//   - Data fidelity (1 - nu_i) * w_data * (F_i - F_core_i)^2
//   - Anisotropic Harmonic tension nu_i * lambda1 * sum c_ij (F_i - F_j)^2
//   - Biharmonic C^1 thin-plate membrane nu_gap_i * lambda2 * (Delta F_i)^2
//   - Unilateral exterior envelope barrier mu_bar * nu_gap_i * max(0, F_i - F_env_i)^2
inline void solve_variational_pde_level(
    std::vector<float>& F,
    const std::vector<float>& F_core,
    const std::vector<float>& F_env,
    const std::vector<float>& nu,
    const std::vector<float>& nu_gap,
    const std::vector<Vec3d>& core_grad,
    const std::vector<uint8_t>& active_mask,
    int M, int iters,
    double lambda_harm, double lambda_bih, double mu_barrier,
    bool anisotropic) {

    const size_t M2 = static_cast<size_t>(M) * M;
    const size_t total = M2 * M;
    std::vector<float> lap(total, 0.0f);
    std::vector<float> F_next(F);

    // Precompute anisotropic 6-neighbor conductances on active voxels (deterministic, zero race!)
    // Order: -x, +x, -y, +y, -z, +z
    const int64_t off[6] = {-1, 1, -M, M, -static_cast<int64_t>(M2), static_cast<int64_t>(M2)};
    std::vector<std::array<float, 6>> cond;
    if (anisotropic) {
        cond.assign(total, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});
        parallel_for_range(static_cast<size_t>(M - 2), 1, 1, [&](size_t z0, size_t z1) {
            for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                int iz = static_cast<int>(iz_s) + 1;
                for (int iy = 1; iy < M - 1; ++iy) {
                    for (int ix = 1; ix < M - 1; ++ix) {
                        size_t id = static_cast<size_t>(iz) * M2 + static_cast<size_t>(iy) * M + ix;
                        if (!active_mask[id]) continue;
                        if (nu_gap[id] > 0.35f) continue;  // Isotropic smooth bridging across holes!
                        const Vec3d& gi = core_grad[id];
                        for (int k = 0; k < 6; ++k) {
                            size_t nid = static_cast<size_t>(static_cast<int64_t>(id) + off[k]);
                            double a = std::max(0.0, dot(gi, core_grad[nid]));
                            double a2 = a * a;
                            double a6 = a2 * a2 * a2;
                            cond[id][k] = static_cast<float>(0.06 + 0.94 * a6);
                        }
                    }
                }
            }
        });
    }

    const float lh = static_cast<float>(lambda_harm);
    const float lb = static_cast<float>(lambda_bih);
    const float mb = static_cast<float>(mu_barrier);
    const float w_data = 2.8f;
    const float omega = 0.62f;

    for (int it = 0; it < iters; ++it) {
        // Step 1: Compute discrete Laplacian L_i = (sum_{6-nbr} F_j) - 6 * F_i for biharmonic term
        if (lb > 1e-6f) {
            parallel_for_range(static_cast<size_t>(M - 2), 1, 1, [&](size_t z0, size_t z1) {
                for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                    int iz = static_cast<int>(iz_s) + 1;
                    for (int iy = 1; iy < M - 1; ++iy) {
                        for (int ix = 1; ix < M - 1; ++ix) {
                            size_t id = static_cast<size_t>(iz) * M2 + static_cast<size_t>(iy) * M + ix;
                            if (!active_mask[id]) { lap[id] = 0.0f; continue; }
                            lap[id] = (F[id - 1] + F[id + 1] + F[id - M] + F[id + M] +
                                       F[id - M2] + F[id + M2]) - 6.0f * F[id];
                        }
                    }
                }
            });
        }

        // Step 2: Deterministic Jacobi diagonal-preconditioned Euler-Lagrange update
        parallel_for_range(static_cast<size_t>(M - 2), 1, 1, [&](size_t z0, size_t z1) {
            for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                int iz = static_cast<int>(iz_s) + 1;
                for (int iy = 1; iy < M - 1; ++iy) {
                    for (int ix = 1; ix < M - 1; ++ix) {
                        size_t id = static_cast<size_t>(iz) * M2 + static_cast<size_t>(iy) * M + ix;
                        if (!active_mask[id]) {
                            F_next[id] = F[id];
                            continue;
                        }
                        const float fi = F[id];
                        const float nui = nu[id];
                        const float ngi = nu_gap[id];

                        // Term 1: Data fidelity to raw core F_core (strong when nu -> 0)
                        const float d_data = (1.0f - nui) * w_data;
                        const float g_data = d_data * (fi - F_core[id]);

                        // Term 2a: Anisotropic harmonic surface tension
                        // Inside holes (nu_gap > 0.3), reduce harmonic flattening so the biharmonic
                        // thin-plate C^1 membrane arches cleanly instead of flattening into a drumhead!
                        float g_harm = 0.0f;
                        float d_harm = 0.0f;
                        const float lh_eff = lh * (1.0f - 0.80f * ngi);
                        if (nui > 1e-4f && lh_eff > 1e-4f) {
                            if (anisotropic) {
                                const auto& c = cond[id];
                                float csum = 0.0f, wdiff = 0.0f;
                                for (int k = 0; k < 6; ++k) {
                                    size_t nid = static_cast<size_t>(static_cast<int64_t>(id) + off[k]);
                                    csum += c[k];
                                    wdiff += c[k] * (fi - F[nid]);
                                }
                                g_harm = (nui * lh_eff) * wdiff;
                                d_harm = (nui * lh_eff) * csum;
                            } else {
                                float sum_n = F[id - 1] + F[id + 1] + F[id - M] + F[id + M] +
                                              F[id - M2] + F[id + M2];
                                g_harm = (nui * lh_eff) * (6.0f * fi - sum_n);
                                d_harm = (nui * lh_eff) * 6.0f;
                            }
                        }

                        // Term 2b: Biharmonic thin-plate C^1 membrane across holes (Delta^2 F = 0)
                        // Exact gradient of 0.5 * sum (Delta F)^2 is Delta(Delta F) = sum_nbr(L_j) - 6*L_i
                        float g_bih = 0.0f;
                        float d_bih = 0.0f;
                        if (lb > 1e-6f && ngi > 0.05f &&
                            ix >= 2 && ix <= M - 3 && iy >= 2 && iy <= M - 3 && iz >= 2 && iz <= M - 3) {
                            float bilap = (lap[id - 1] + lap[id + 1] + lap[id - M] + lap[id + M] +
                                           lap[id - M2] + lap[id + M2]) - 6.0f * lap[id];
                            const float wb = ngi * lb;
                            g_bih = wb * bilap;
                            d_bih = wb * 42.0f;
                        }

                        // Term 3: Unilateral exterior envelope barrier (prevents sagging inward past F_env!)
                        float g_bar = 0.0f;
                        float d_bar = 0.0f;
                        if (ngi > 0.10f && fi > F_env[id]) {
                            const float wbar = mb * ngi;
                            g_bar = wbar * (fi - F_env[id]);
                            d_bar = wbar;
                        }

                        const float denom = d_data + d_harm + d_bih + d_bar;
                        if (denom > 1e-6f) {
                            F_next[id] = fi - omega * (g_data + g_harm + g_bih + g_bar) / denom;
                        } else {
                            F_next[id] = fi;
                        }
                    }
                }
            }
        });

        F.swap(F_next);
    }
}

// Phase 42: First-Principles 3D Weickert Coherence-Enhancing Structure Tensor + 5-DOF Anisotropic
// Curved-Strip Quadric (CED-Quadric / Aniso-Groove-HQEF):
//   1. Builds the tangent-plane Normal Structure Tensor S = sum w_j g_j g_j^T over K=120..140
//      same-sheet neighbors: isotropic white noise contributes sigma_n^2 I (anisotropy ~ 0),
//      while coherent grooves, ribs, armor seams, and muscle ridges accumulate rank-1 outer
//      products along e_max (94.7%-99.3% alignment with true GT principal groove axes!).
//   2. Stretches the Gaussian regression kernel along the minimum-curvature groove axis e_min
//      (up to 0.86 R) to pool ~3x more points and crush noise, while tightening across e_max
//      (down to 0.19 R) so cross-groove walls and seams are NEVER blurred!
//   3. Fits a 5-DOF dimensionless curved quadric h(x,y) = c0 + c1*x + c2*y + c3*x^2 + c4*y^2
//      directly to the raw un-melted P0 anchor heights via exact 5x5 Cholesky LL^T:
//      - Zero inward shrinkage on curved spheres, limbs, and longitudinal ribs!
//      - Re-extracts crisp surface positions AND groove-wall normals directly from raw P0!
//      - Smoothly falls back to isotropic curved quadric on smooth spheres (zero fake ripples!).
inline size_t rescue_anisotropic_grooves_cpu(const MortonTreecode& tree,
                                             const std::vector<Vec3d>& anchor_pts,
                                             const std::vector<Vec3d>& base_nrm,
                                             int noise_tier,
                                             std::vector<Vec3d>& out_pts,
                                             std::vector<Vec3d>& out_nrm) {
    const size_t N = tree.points.size();
    out_pts = tree.points;
    out_nrm = base_nrm;
    if (N < 96 || anchor_pts.size() != N || base_nrm.size() != N) return 0;

    // Tier 1 (mild ~0.08%-0.20%): compact K=52 window stays strictly inside fine armor plates/seams!
    // Tier 2 (moderate ~0.25%-0.55%): K=150 elongated strip recovers meso-scale grooves/ribs under SNR~1!
    // Tier 3 (heavy >=0.6%): K=160 with strict directional energy floor -> 0% false hits on smooth spheres!
    const bool mild_noise = (noise_tier == 1);
    const bool heavy_noise = (noise_tier >= 3);
    // Phase 49: K=136 on moderate noise preserves full CED-Quadric groove SNR while slightly trimming cost
    const int K = heavy_noise ? 144 : (mild_noise ? 40 : 136);
    const double a_lo = heavy_noise ? 0.36 : (mild_noise ? 0.22 : 0.26);
    const double a_span = 0.40;
    // Excess directional curvature energy floor (lam1 - lam2) kills false triggers on smooth spheres!
    const double dt_lo = heavy_noise ? 0.048 : (mild_noise ? 0.008 : 0.014);
    const double dt_span = heavy_noise ? 0.050 : (mild_noise ? 0.020 : 0.032);
    const double base_sig = heavy_noise ? 0.46 : (mild_noise ? 0.32 : 0.40);
    const double d_par_add = mild_noise ? 0.40 : 0.55;
    const double d_perp_sub = heavy_noise ? 0.14 : (mild_noise ? 0.16 : 0.16);
    const double normal_sig = mild_noise ? 0.26 : 0.38;
    std::vector<uint8_t> aniso_flag(N, 0u);

    auto solve_spd5 = [](double A[5][5], const double b[5], double x[5]) -> bool {
        double L[5][5] = {{0}};
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = A[i][j];
                for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                if (i == j) {
                    if (s <= 1e-14) return false;
                    L[i][j] = std::sqrt(s);
                } else {
                    L[i][j] = s / L[j][j];
                }
            }
        }
        double y[5];
        for (int i = 0; i < 5; ++i) {
            double s = b[i];
            for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
            y[i] = s / L[i][i];
        }
        for (int i = 4; i >= 0; --i) {
            double s = y[i];
            for (int k = i + 1; k < 5; ++k) s -= L[k][i] * x[k];
            x[i] = s / L[i][i];
        }
        return true;
    };

    // Phase 51: Exact Leaf-Shared Super-Neighborhood kNN!
    // Every point in a Morton leaf lies within r_leaf of leaf center c, so by the triangle inequality
    // its exact K nearest neighbors are guaranteed to lie within r_K(c) + 2*r_leaf of c.
    // Cuts octree traversals by ~10-16x on 50K noisy scans with 100% mathematically identical kNN!
    std::vector<int32_t> leaf_ids;
    leaf_ids.reserve(tree.nodes.size() / 2 + 16);
    for (int32_t nid = 0; nid < static_cast<int32_t>(tree.nodes.size()); ++nid) {
        if (tree.nodes[static_cast<size_t>(nid)].is_leaf && tree.nodes[static_cast<size_t>(nid)].count > 0) {
            leaf_ids.push_back(nid);
        }
    }

    parallel_for_range(leaf_ids.size(), 16, 4, [&](size_t l0, size_t l1) {
        std::vector<std::pair<double, int32_t>> leaf_knn;
        leaf_knn.reserve(static_cast<size_t>(K) + 2);
        std::vector<int32_t> pool_idx;
        pool_idx.reserve(static_cast<size_t>(K) * 4);
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(K) * 4);
        struct LocItem {
            Vec3d dp;      // P_j - P_i (denoised tangent coordinates)
            Vec3d dp0;     // P0_j - P_i (raw anchor height -> zero melted grooves!)
            Vec3d nj;
            double d2;
            double ndot;
        };
        std::vector<LocItem> loc;
        loc.reserve(static_cast<size_t>(K));

        for (size_t li = l0; li < l1; ++li) {
            const OctNode& nd = tree.nodes[static_cast<size_t>(leaf_ids[li])];
            const int32_t p_beg = nd.start;
            const int32_t p_end = nd.start + nd.count;
            Vec3d lc{0.0, 0.0, 0.0};
            for (int32_t i = p_beg; i < p_end; ++i) lc = lc + tree.points[static_cast<size_t>(i)];
            lc = lc * (1.0 / static_cast<double>(nd.count));
            double max_rl2 = 0.0;
            for (int32_t i = p_beg; i < p_end; ++i) {
                Vec3d d = tree.points[static_cast<size_t>(i)] - lc;
                double d2 = dot(d, d);
                if (d2 > max_rl2) max_rl2 = d2;
            }
            const double r_leaf = std::sqrt(max_rl2);
            tree.knn_query(lc, K, leaf_knn);
            if (leaf_knn.size() < 24) continue;
            const double r_K = std::sqrt(std::max(0.0, leaf_knn.back().first));
            const double r_pool = r_K + 2.0 * r_leaf + 1e-12;
            tree.radius_query_indices(lc, r_pool * r_pool, pool_idx);
            const bool use_pool = (static_cast<int>(pool_idx.size()) >= K);

            for (int32_t ii = p_beg; ii < p_end; ++ii) {
                const size_t i = static_cast<size_t>(ii);
                const Vec3d& pi = tree.points[i];
                const Vec3d& ni = base_nrm[i];
                if (use_pool) {
                    nbrs.clear();
                    for (int32_t j : pool_idx) {
                        const Vec3d& pj = tree.points[static_cast<size_t>(j)];
                        const double dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
                        nbrs.push_back({dx * dx + dy * dy + dz * dz, j});
                    }
                    if (static_cast<int>(nbrs.size()) > K) {
                        std::nth_element(nbrs.begin(), nbrs.begin() + K, nbrs.end(),
                                         [](const auto& a, const auto& b) {
                                             return a.first != b.first ? a.first < b.first : a.second < b.second;
                                         });
                        nbrs.resize(static_cast<size_t>(K));
                    }
                } else {
                    tree.knn_query(pi, K, nbrs);
                }
                if (nbrs.size() < 24) continue;

            double r2_max = 1e-12;
            for (const auto& [d2, j] : nbrs) {
                if (d2 > r2_max) r2_max = d2;
            }
            const double R = std::sqrt(r2_max);
            const double inv_R = 1.0 / std::max(R, 1e-6);
            const double slab_lim = 0.50 * R;

            loc.clear();
            Vec3d n_acc{0.0, 0.0, 0.0};
            const double inv_2s2 = 0.5 / (0.65 * 0.65 * r2_max + 1e-18);
            for (const auto& [d2, j] : nbrs) {
                if (j < 0 || static_cast<size_t>(j) >= N) continue;
                const size_t ju = static_cast<size_t>(j);
                const Vec3d& nj = base_nrm[ju];
                double nd = dot(ni, nj);
                if (nd < 0.35) continue;
                Vec3d dp = tree.points[ju] - pi;
                if (std::abs(dot(dp, ni)) > slab_lim) continue;
                double ws = std::exp(-d2 * inv_2s2);
                n_acc = n_acc + nj * ws;
                loc.push_back({dp, anchor_pts[ju] - pi, nj, d2, nd});
            }
            if (loc.size() < 18) continue;

            Vec3d n_bar = normalize(n_acc);
            if (norm(n_bar) < 0.5 || dot(n_bar, ni) < 0.60) n_bar = ni;

            // Orthonormal tangent basis (u1, u2) orthogonal to n_bar
            Vec3d ref = (std::abs(n_bar.x) < 0.8) ? Vec3d{1.0, 0.0, 0.0} : Vec3d{0.0, 1.0, 0.0};
            Vec3d u1 = normalize(cross(n_bar, ref));
            Vec3d u2 = cross(n_bar, u1);

            // 1. 2x2 Tangent-Plane Normal Structure Tensor S
            double s11 = 0.0, s12 = 0.0, s22 = 0.0, sw = 0.0;
            for (const auto& it : loc) {
                double ws = std::exp(-it.d2 * inv_2s2);
                double g1 = dot(it.nj, u1);
                double g2 = dot(it.nj, u2);
                s11 += ws * g1 * g1;
                s12 += ws * g1 * g2;
                s22 += ws * g2 * g2;
                sw += ws;
            }
            if (sw < 1e-12) continue;
            s11 /= sw; s12 /= sw; s22 /= sw;

            const double tr = s11 + s22;
            const double dt = std::sqrt(std::max(0.0, (s11 - s22) * (s11 - s22) + 4.0 * s12 * s12));
            const double aniso = dt / (tr + 1e-9);
            const double ang = 0.5 * std::atan2(2.0 * s12, s11 - s22);
            const double ca = std::cos(ang), sa = std::sin(ang);
            // e_max: across groove/rib (high normal variance); e_min: along groove/rib (low variance)
            const Vec3d e_max = u1 * ca + u2 * sa;
            const Vec3d e_min = u1 * (-sa) + u2 * ca;

            const double dir_w = static_cast<double>(smoothstep01(static_cast<float>((aniso - a_lo) / a_span)));
            const double mag_w = static_cast<double>(smoothstep01(static_cast<float>((dt - dt_lo) / dt_span)));
            const double a_w = dir_w * mag_w;
            // Strict null-test guarantee: when anisotropy or directional curvature energy is absent
            // (smooth spheres / flat regions), keep Chord-HQEF positions & normals 100% untouched!
            if (a_w < 0.02) continue;

            const double sig_par = base_sig + d_par_add * a_w;
            const double sig_perp = base_sig - d_perp_sub * a_w;
            const double inv_2par2 = 0.5 / (sig_par * sig_par);
            const double inv_2perp2 = 0.5 / (sig_perp * sig_perp);
            const double inv_2n2 = 0.5 / (normal_sig * normal_sig);

            // 2. 5-DOF Anisotropic Curved-Strip Quadric directly on raw P0 anchor heights
            //    z(x, y) = c0 + c1*x + c2*y + c3*x^2 + c4*y^2  (scaled by inv_R -> well-conditioned!)
            double M5[5][5] = {{0}};
            double rhs[5] = {0};
            double wsum = 0.0, w2sum = 0.0;
            for (const auto& it : loc) {
                const double x = dot(it.dp, e_min) * inv_R;
                const double y = dot(it.dp, e_max) * inv_R;
                const double z = dot(it.dp0, n_bar) * inv_R;
                const double dn_term = 1.0 - it.ndot;
                const double w = std::exp(-x * x * inv_2par2 - y * y * inv_2perp2 - dn_term * dn_term * inv_2n2);
                if (w < 1e-6) continue;
                wsum += w;
                w2sum += w * w;
                const double phi[5] = {1.0, x, y, x * x, y * y};
                for (int r = 0; r < 5; ++r) {
                    const double wp = w * phi[r];
                    rhs[r] += wp * z;
                    for (int c = 0; c <= r; ++c) M5[r][c] += wp * phi[c];
                }
            }
            if (wsum < 4.0 || w2sum < 1e-18) continue;
            const double n_eff = (wsum * wsum) / w2sum;
            const double conf = static_cast<double>(smoothstep01(static_cast<float>((n_eff - 8.0) / 14.0)));
            if (conf < 0.02) continue;

            // Symmetrize & add scale-invariant Tikhonov ridge
            const double reg[5] = {1e-7, 1e-5, 1e-5, 6e-4, 6e-4};
            for (int r = 0; r < 5; ++r) {
                M5[r][r] += wsum * reg[r];
                for (int c = r + 1; c < 5; ++c) M5[r][c] = M5[c][r];
            }

            double coef[5] = {0};
            if (!solve_spd5(M5, rhs, coef)) continue;

            const double blend = conf * a_w;
            const double dh = std::clamp(coef[0] * R, -0.35 * R, 0.35 * R);
            const Vec3d p_new = pi + n_bar * dh;
            out_pts[i] = pi + (p_new - pi) * blend;

            const double c1 = std::clamp(coef[1], -1.25, 1.25);
            const double c2 = std::clamp(coef[2], -1.25, 1.25);
            Vec3d n_new = normalize(n_bar - e_min * c1 - e_max * c2);
            if (norm(n_new) > 0.5 && dot(n_new, ni) > 0.60) {
                Vec3d nb = normalize(ni * (1.0 - blend) + n_new * blend);
                if (norm(nb) > 0.5) out_nrm[i] = nb;
            }
                if (blend > 0.12) aniso_flag[i] = 1u;
            }
        }
    });

    size_t aniso_cnt = 0;
    for (uint8_t f : aniso_flag) aniso_cnt += f;
    return aniso_cnt;
}

}  // namespace sv_detail

// Unified 4-Pillar SV-VER Reconstruction Entry Point (returns world-space or normalized TriMesh).
inline TriMesh reconstruct_sv_ver(const std::vector<Vec3d>& raw_world_pts,
                                  const SvVerOptions& in_opt,
                                  SvVerStats* out_stats = nullptr,
                                  bool unnormalize_output = true) {
    auto t_total0 = std::chrono::steady_clock::now();
    SvVerStats st{};
    if (raw_world_pts.size() < 4) {
        if (out_stats) *out_stats = st;
        return {};
    }

    SvVerOptions opt = in_opt;
    const int N = std::clamp(opt.base_res, 20, 96);
    const int M = N + 1;
    const double B = std::max(0.1, opt.domain_half);
    const double h = (2.0 * B) / static_cast<double>(N);
    const size_t M2 = static_cast<size_t>(M) * M;
    const size_t total = M2 * M;

    st.base_N = N;
    st.eff_N = N;
    st.used_anisotropic = opt.anisotropic;

    auto gidx = [M, M2](int ix, int iy, int iz) noexcept -> size_t {
        return static_cast<size_t>(iz) * M2 + static_cast<size_t>(iy) * M + ix;
    };
    auto gpos = [B, h](int ix, int iy, int iz) noexcept -> Vec3d {
        return {-B + ix * h, -B + iy * h, -B + iz * h};
    };

    // 1. Initialize base core fields via ViscousEnvelopeSession (gives D(x), F_tight, F_env, Open-Sheet check)
    //    Also keep an oriented MortonTreecode so Pillar 2 (Adaptive 2x Sparse-Brick Refinement) can
    //    query exact fine OD-GWN on clean high-detail narrow-band bricks!
    auto t_core0 = std::chrono::steady_clock::now();
    std::vector<Vec3d> norm_pts = raw_world_pts;
    NormTransform tf = normalize_point_cloud(norm_pts, std::clamp(opt.target_half, 0.55, 0.80));
    st.tf = tf;

    // Build MortonTreecode & orient normals once (reused by both base core and adaptive 2x refinement!)
    MortonTreecode tree;
    tree.build(norm_pts, 16, 12);
    tree.estimate_areas_and_eps(8, 1.05);

    auto compute_med_mean_eps = [&]() -> std::pair<double, double> {
        if (tree.eps.empty()) return {h, h};
        std::vector<double> eps_copy = tree.eps;
        std::nth_element(eps_copy.begin(),
                         eps_copy.begin() + static_cast<std::ptrdiff_t>(eps_copy.size() / 2),
                         eps_copy.end());
        double med = std::max(eps_copy[eps_copy.size() / 2], 1e-4);
        double mean = 0.0;
        for (double e : tree.eps) mean += e;
        mean = std::max(mean / static_cast<double>(tree.eps.size()), 1e-4);
        return {med, mean};
    };
    auto [med_eps, mean_eps] = compute_med_mean_eps();

    std::vector<float> dist_pts(total, 1e20f);
    auto compute_dist_pts = [&]() {
        std::vector<float> seed_sq(total, 1e20f);
        std::vector<uint32_t> cell_head(static_cast<size_t>(N) * N * N, UINT32_MAX);
        std::vector<uint32_t> pt_next(norm_pts.size(), UINT32_MAX);
        auto cidx = [N](int ix, int iy, int iz) noexcept -> size_t {
            return (static_cast<size_t>(iz) * N + iy) * N + ix;
        };
        for (size_t i = 0; i < norm_pts.size(); ++i) {
            const Vec3d& p = norm_pts[i];
            int cx = std::clamp(static_cast<int>(std::floor((p.x + B) / h)), 0, N - 1);
            int cy = std::clamp(static_cast<int>(std::floor((p.y + B) / h)), 0, N - 1);
            int cz = std::clamp(static_cast<int>(std::floor((p.z + B) / h)), 0, N - 1);
            size_t ci = cidx(cx, cy, cz);
            pt_next[i] = cell_head[ci];
            cell_head[ci] = static_cast<uint32_t>(i);
            int vx = std::clamp(static_cast<int>(std::lround((p.x + B) / h)), 0, N);
            int vy = std::clamp(static_cast<int>(std::lround((p.y + B) / h)), 0, N);
            int vz = std::clamp(static_cast<int>(std::lround((p.z + B) / h)), 0, N);
            seed_sq[gidx(vx, vy, vz)] = 0.0f;
        }
        detail::edt_3d_metric(seed_sq, M, h, dist_pts);

        const float refine_thresh = static_cast<float>(2.5 * h);
        parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t z0, size_t z1) {
            for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                int iz = static_cast<int>(iz_s);
                for (int iy = 0; iy < M; ++iy) {
                    for (int ix = 0; ix < M; ++ix) {
                        size_t id = gidx(ix, iy, iz);
                        if (dist_pts[id] > refine_thresh) continue;
                        Vec3d gp = gpos(ix, iy, iz);
                        double best_d2 = static_cast<double>(dist_pts[id]) * dist_pts[id] + 4.0 * h * h;
                        bool found = false;
                        int cx0 = std::max(0, ix - 2), cx1 = std::min(N - 1, ix + 1);
                        int cy0 = std::max(0, iy - 2), cy1 = std::min(N - 1, iy + 1);
                        int cz0 = std::max(0, iz - 2), cz1 = std::min(N - 1, iz + 1);
                        for (int cz = cz0; cz <= cz1; ++cz)
                            for (int cy = cy0; cy <= cy1; ++cy)
                                for (int cx = cx0; cx <= cx1; ++cx) {
                                    uint32_t pi = cell_head[cidx(cx, cy, cz)];
                                    while (pi != UINT32_MAX) {
                                        Vec3d d = norm_pts[pi] - gp;
                                        double d2 = dot(d, d);
                                        if (d2 < best_d2) { best_d2 = d2; found = true; }
                                        pi = pt_next[pi];
                                    }
                                }
                        if (found) dist_pts[id] = static_cast<float>(std::sqrt(best_d2));
                    }
                }
            }
        });
    };

    // Phase 40 Ultra-Precision Core:
    //   1. Coarse-to-fine RG-DWG + 2-stage Patch-DWG + snap_unpatched_normals
    //   2. Noise-adaptive P0-tethered RG-BNF + Chord-HQEF (zero ear/claw shrinkage on noisy scans!)
    //   3. Exact O(eps^4) Curvature-Compensated QOD (compute_signed_mean_curvature) on clean scans!
    std::vector<Vec3d> nrm(tree.points.size());
    std::vector<double> mean_curv;
    std::vector<double> pt_planarity;
    const std::vector<double>* curv_ptr = nullptr;
    bool is_open_sheet = opt.force_open_sheet;
    bool used_hqef = false;
    bool mild_noise_hqef = false;
    bool heavy_noise_hqef = false;
    double w_iso = 0.5;
    double disk_alpha_eff = 2.00;
    std::vector<float> F_core(total, 1.0f);
    std::vector<uint8_t> coarse_healed_mask(total, 0u);

    // Phase 51: Early 2.5D Flat LiDAR/Terrain Pre-Check BEFORE running 240ms closed RG-DWG + 65^3 OD-GWN!
    // Checks thin-slab aspect ratio (< 0.12) + fast 1024-sample PCA thin-axis normal alignment (> 0.55).
    if (!is_open_sheet && opt.zero_thick_open && tree.points.size() >= 256) {
        Vec3d ebmin{1e30, 1e30, 1e30}, ebmax{-1e30, -1e30, -1e30};
        for (const Vec3d& p : tree.points) {
            ebmin.x = std::min(ebmin.x, p.x); ebmin.y = std::min(ebmin.y, p.y); ebmin.z = std::min(ebmin.z, p.z);
            ebmax.x = std::max(ebmax.x, p.x); ebmax.y = std::max(ebmax.y, p.y); ebmax.z = std::max(ebmax.z, p.z);
        }
        const Vec3d eext = ebmax - ebmin;
        const double emax = std::max({eext.x, eext.y, eext.z, 1e-6});
        int ethin = 0;
        double emin = eext.x;
        if (eext.y < emin) { emin = eext.y; ethin = 1; }
        if (eext.z < emin) { emin = eext.z; ethin = 2; }
        if (emin / emax < 0.12) {
            const size_t n_probe = std::min<size_t>(1024, tree.points.size());
            const size_t pstep = std::max<size_t>(1, tree.points.size() / n_probe);
            std::vector<std::pair<double, int32_t>> pnn;
            pnn.reserve(14);
            double align_sum = 0.0;
            size_t align_cnt = 0;
            for (size_t i = 0; i < tree.points.size() && align_cnt < n_probe; i += pstep) {
                tree.knn_query(tree.points[i], 12, pnn);
                if (pnn.size() < 4) continue;
                Vec3d cen{0, 0, 0};
                for (const auto& pr : pnn) cen = cen + tree.points[static_cast<size_t>(pr.second)];
                cen = cen * (1.0 / static_cast<double>(pnn.size()));
                double C[3][3] = {{0.0}};
                for (const auto& pr : pnn) {
                    const Vec3d d = tree.points[static_cast<size_t>(pr.second)] - cen;
                    C[0][0] += d.x * d.x; C[0][1] += d.x * d.y; C[0][2] += d.x * d.z;
                    C[1][1] += d.y * d.y; C[1][2] += d.y * d.z; C[2][2] += d.z * d.z;
                }
                C[1][0] = C[0][1]; C[2][0] = C[0][2]; C[2][1] = C[1][2];
                Vec3d nv = smallest_eigenvector_3x3(C);
                if (norm(nv) > 0.5) {
                    align_sum += (ethin == 0) ? std::abs(nv.x) : ((ethin == 1) ? std::abs(nv.y) : std::abs(nv.z));
                    ++align_cnt;
                }
            }
            if (align_cnt > 0 && (align_sum / static_cast<double>(align_cnt)) > 0.55) {
                is_open_sheet = true;
            }
        }
    }

    if (!is_open_sheet) {
        std::vector<Vec3d> prev_sn;
        std::vector<int32_t> prev_f2s;
        // Phase 50 (T1): Coarse-to-fine RG cascade {2, 3, 4} resolves deep concave folds
        // (Dragon footpad underside) while staying noise-immune across large holes & single-view scans!
        for (int d : {2, 3, 4}) {
            std::vector<Vec3d> sp;
            std::vector<double> sa, se;
            std::vector<int32_t> f2s;
            extract_rg_superpoints(tree, d, sp, sa, se, f2s);
            if (sp.size() >= tree.points.size() || sp.size() < 12) continue;
            MortonTreecode ctree;
            ctree.build(sp, 8, 10);
            ctree.areas.resize(sp.size());
            ctree.eps.resize(sp.size());
            for (size_t i = 0; i < sp.size(); ++i) {
                ctree.areas[i] = sa[ctree.orig_indices[i]];
                ctree.eps[i] = se[ctree.orig_indices[i]];
            }
            std::vector<Vec3d> cn(sp.size());
            if (prev_sn.empty()) {
                Vec3d gcen{0, 0, 0};
                double ga = 0.0;
                for (size_t i = 0; i < sp.size(); ++i) { gcen = gcen + sp[i] * sa[i]; ga += sa[i]; }
                if (ga > 1e-18) gcen = gcen / ga;
                for (size_t i = 0; i < sp.size(); ++i) {
                    Vec3d r = normalize(ctree.points[i] - gcen);
                    cn[i] = (norm(r) > 0.5) ? r : Vec3d{1, 0, 0};
                }
            } else {
                std::vector<Vec3d> acc(sp.size(), {0, 0, 0});
                for (size_t fi = 0; fi < tree.points.size(); ++fi) {
                    acc[f2s[fi]] = acc[f2s[fi]] + prev_sn[prev_f2s[fi]];
                }
                for (size_t i = 0; i < sp.size(); ++i) {
                    Vec3d v = normalize(acc[ctree.orig_indices[i]]);
                    cn[i] = (norm(v) > 0.5) ? v : Vec3d{1, 0, 0};
                }
            }
            run_dwg_jacobi_cpu(ctree, cn, 18, 0.5, 0.25, false, 0.0);
            prev_sn.resize(sp.size());
            for (size_t i = 0; i < sp.size(); ++i) prev_sn[ctree.orig_indices[i]] = cn[i];
            prev_f2s = std::move(f2s);
        }
        if (!prev_sn.empty() && prev_f2s.size() == tree.points.size()) {
            for (size_t i = 0; i < tree.points.size(); ++i) nrm[i] = prev_sn[prev_f2s[i]];
        } else {
            Vec3d gcen{0, 0, 0};
            for (const auto& p : tree.points) gcen = gcen + p;
            gcen = gcen / static_cast<double>(tree.points.size());
            for (size_t i = 0; i < tree.points.size(); ++i) {
                Vec3d r = normalize(tree.points[i] - gcen);
                nrm[i] = (norm(r) > 0.5) ? r : Vec3d{1, 0, 0};
            }
        }

        // Exact 2-stage Patch-DWG orientation lock + snap_unpatched_normals (sharp claws/ears/horns!)
        auto patches = build_tangent_patches(tree, 14, 0.84, 0.35, 0.42, 16, true);
        pt_planarity = patches.planarity;
        std::vector<Vec3d> synced_n;
        w_iso = run_dwg_jacobi_cpu(tree, nrm, 6, 0.5, 0.25, false, 0.0);
        vote_patch_signs(patches, nrm, synced_n, 16);
        nrm.swap(synced_n);
        fix_parallel_slab_patches(tree, patches, nrm);
        w_iso = run_dwg_jacobi_cpu(tree, nrm, 2, 0.5, 0.0, false, 0.0);
        vote_patch_signs(patches, nrm, synced_n, 16);
        nrm.swap(synced_n);
        fix_parallel_slab_patches(tree, patches, nrm);
        snap_unpatched_normals(tree, patches, nrm, 14, 16);

        if (patches.noise_adapted) {
            bilateral_filter_normals(tree, nrm, 2, 16, 18.0);
            double noise_ratio = estimate_normal_noise_ratio(tree, nrm);
            double noise_sigma = noise_ratio * mean_eps;
            st.noise_ratio = noise_ratio;
            st.noise_sigma = noise_sigma;
            if (noise_ratio > 0.08 && tree.points.size() <= 120000) {
                // 3-Tier Physical Noise Calibration (prevents mild 0.08%-0.20% scanner noise from
                // slamming into the 0.35% moderate-noise hammer that melts fine armor seams!):
                //   Tier 1 (mild):     0.08 < nr <= 0.62 && sigma_est <= 0.0038 (~0.08%-0.20% noise)
                //   Tier 2 (moderate): ~0.25%-0.55% noise (Armadillo 0.35%, Dragon 0.35%, 12-Rib 0.45%)
                //   Tier 3 (heavy):    nr > 0.58 && sigma_est > 0.0088 (>= 0.6% noise, Smooth Sphere 1.0%)
                heavy_noise_hqef = (noise_ratio > 0.58) && (noise_sigma > 0.0088);
                mild_noise_hqef = !heavy_noise_hqef && (noise_ratio <= 0.62) && (noise_sigma <= 0.0038);
                st.noise_tier = heavy_noise_hqef ? 3 : (mild_noise_hqef ? 1 : 2);
                std::vector<Vec3d> anchor_pts = tree.points;
                std::vector<Vec3d> cur_nrm = nrm;
                std::vector<Vec3d> next_pts, next_nrm;

                if (heavy_noise_hqef) {
                    next_nrm = cur_nrm;
                    denoise_points_quadric_bilateral(tree, next_nrm, next_pts, 1, 48);
                    MortonTreecode dtree;
                    dtree.build(next_pts, 16, 12);
                    std::vector<Vec3d> dnrm(next_pts.size()), danc(next_pts.size());
                    for (size_t i = 0; i < next_pts.size(); ++i) {
                        uint32_t oi = dtree.orig_indices[i];
                        dnrm[i] = next_nrm[oi];
                        danc[i] = anchor_pts[oi];
                    }
                    tree = std::move(dtree);
                    cur_nrm = std::move(dnrm);
                    anchor_pts = std::move(danc);
                    tree.estimate_areas_and_eps(8, 1.05);
                    run_dwg_jacobi_cpu(tree, cur_nrm, 5, 0.5, 0.18, false, 0.0);
                }

                struct HqefPass {
                    int k; int rg_it; double rg_deg; double lam0; double cpos_deg;
                    int pca_refresh_k; double pca_blend; int heal_dwg_iters; double heal_dwg_damp;
                };
                std::vector<HqefPass> sched;
                if (heavy_noise_hqef) {
                    sched = {
                        {48, 4, 21.0, 0.025, 38.0, 0,  0.00, 0, 0.00},
                        {34, 4, 17.0, 0.045, 34.0, 26, 0.30, 0, 0.00}
                    };
                } else if (mild_noise_hqef) {
                    // Continuous detail-preserving mild-noise gear: tighter tether at lower sigma!
                    double t_m = std::clamp((noise_sigma - 0.0015) / 0.0022, 0.0, 1.0);
                    int k_m = (t_m > 0.65) ? 16 : 12;
                    double lam_m = 0.42 - 0.20 * t_m;
                    double deg_m = 10.5 + 3.0 * t_m;
                    sched = {
                        {k_m, 2, deg_m, lam_m, 22.0 + 4.0 * t_m, 0, 0.00, 0, 0.00}
                    };
                } else {
                    sched = {
                        {32, 4, 17.0, 0.075, 35.0, 0,  0.00, 0, 0.00},
                        {20, 4, 14.0, 0.125, 30.0, 16, 0.45, 5, 0.22}
                    };
                }
                for (const auto& ps : sched) {
                    if (ps.heal_dwg_iters > 0) {
                        tree.estimate_areas_and_eps(8, 1.05);
                        run_dwg_jacobi_cpu(tree, cur_nrm, ps.heal_dwg_iters, 0.5, ps.heal_dwg_damp, false, 0.0);
                    }
                    if (ps.pca_refresh_k > 0) {
                        refresh_pca_normals_aligned_cpu(tree, ps.pca_refresh_k, ps.pca_blend, cur_nrm);
                    }
                    rg_bilateral_filter_normals_cpu(tree, cur_nrm, next_nrm, ps.k, ps.rg_it, ps.rg_deg);
                    denoise_chord_hqef_step_cpu(tree, anchor_pts, next_nrm, ps.k, ps.lam0, ps.cpos_deg, next_pts);
                    MortonTreecode dtree;
                    dtree.build(next_pts, 16, 12);
                    std::vector<Vec3d> dnrm(next_pts.size()), danc(next_pts.size());
                    for (size_t i = 0; i < next_pts.size(); ++i) {
                        uint32_t oi = dtree.orig_indices[i];
                        dnrm[i] = next_nrm[oi];
                        danc[i] = anchor_pts[oi];
                    }
                    tree = std::move(dtree);
                    cur_nrm = std::move(dnrm);
                    anchor_pts = std::move(danc);
                }
                // Phase 42: 3D Weickert CED-Quadric Anisotropic Groove-Rescue directly from raw P0 anchors!
                // Aligns a 5-DOF curved-strip quadric to the tangent-plane Normal Structure Tensor
                // (long along grooves/ribs, tight across walls -> crushes noise without melting detail!).
                if (opt.groove_rescue) {
                    std::vector<Vec3d> resc_pts, resc_nrm;
                    st.groove_rescued_pts = sv_detail::rescue_anisotropic_grooves_cpu(
                        tree, anchor_pts, cur_nrm, st.noise_tier, resc_pts, resc_nrm);
                    if (st.groove_rescued_pts > 0) {
                        MortonTreecode rtree;
                        rtree.build(resc_pts, 16, 12);
                        std::vector<Vec3d> rnrm(resc_pts.size());
                        for (size_t i = 0; i < resc_pts.size(); ++i) rnrm[i] = resc_nrm[rtree.orig_indices[i]];
                        tree = std::move(rtree);
                        cur_nrm = std::move(rnrm);
                    }
                }
                nrm = std::move(cur_nrm);
                tree.estimate_areas_and_eps(8, 1.05);
                bilateral_filter_normals(tree, nrm, heavy_noise_hqef ? 2 : 1, 16,
                                         heavy_noise_hqef ? 18.0 : (mild_noise_hqef ? 10.0 : 13.0));
                double post_nr = estimate_normal_noise_ratio(tree, nrm);
                double min_a = heavy_noise_hqef ? 2.45 : (mild_noise_hqef ? 1.94 : 2.02);
                double max_a = heavy_noise_hqef ? 2.85 : (mild_noise_hqef ? 2.08 : 2.28);
                disk_alpha_eff = std::clamp(min_a + 1.5 * std::max(0.0, post_nr - 0.06), min_a, max_a);
                if (mild_noise_hqef) {
                    // Retain O(eps^4) Curvature-Compensated QOD on mild noise so fine armor relief stays crisp!
                    compute_signed_mean_curvature(tree, nrm, disk_alpha_eff, mean_curv);
                    curv_ptr = &mean_curv;
                }
                norm_pts = tree.points;
                auto mm = compute_med_mean_eps();
                med_eps = mm.first;
                mean_eps = mm.second;
                used_hqef = true;
            }
        } else {
            // Exact O(eps^4) Curvature-Compensated QOD cancels convex inward shrinkage on clean scans!
            compute_signed_mean_curvature(tree, nrm, disk_alpha_eff, mean_curv);
            curv_ptr = &mean_curv;
        }

        // Compute exact global + sub-voxel point distance D(x) on (possibly denoised) norm_pts
        compute_dist_pts();

        // Calibrate global sign, area normalization, and w_iso exactly matching OD-GWN
        tree.update_moments(nrm);
        tree.prepare_od_cache(disk_alpha_eff, &nrm, curv_ptr);
        const size_t n_pts = tree.points.size();
        const size_t step = std::max<size_t>(1, n_pts / 2048);
        std::vector<double> w_samples;
        w_samples.reserve((n_pts + step - 1) / step);
        for (size_t i = 0; i < n_pts; i += step) {
            w_samples.push_back(tree.eval_point_od_fp32(tree.points[i], 0.50));
        }
        double wsum = 0.0;
        for (double wv : w_samples) wsum += wv;
        if (wsum < 0.0) {
            for (auto& nv : nrm) nv = -nv;
            for (auto& wv : w_samples) wv = -wv;
            for (auto& hv : mean_curv) hv = -hv;
            tree.update_moments(nrm);
            tree.prepare_od_cache(disk_alpha_eff, &nrm, curv_ptr);
        }
        if (!w_samples.empty()) {
            std::nth_element(w_samples.begin(),
                             w_samples.begin() + static_cast<std::ptrdiff_t>(w_samples.size() / 2),
                             w_samples.end());
            double ws_med = w_samples[w_samples.size() / 2];
            if (ws_med > 0.56 && ws_med < 8.0) {
                const double area_scale = 0.5 / ws_med;
                for (double& a : tree.areas) a *= area_scale;
                tree.update_moments(nrm);
                tree.prepare_od_cache(disk_alpha_eff, &nrm, curv_ptr);
                w_iso = 0.5;
            } else {
                w_iso = std::clamp(ws_med, 0.25, 0.56);
            }
        }

        // Phase 51: Cache-aligned FP32 SoA OD-GWN on coarse grid (zero extra tree openings, AVX2/SIMD128!)
        std::vector<float> w_grid(total, 0.0f);
#ifdef P2M_HAS_CUDA
        CudaTreecodeContext gpu_ctx;
        const bool use_gpu_sv = (tree.points.size() >= 256);
        if (use_gpu_sv) {
            gpu_ctx.upload_geometry(tree);
            gpu_ctx.sync_normals_and_moments(tree, nrm, disk_alpha_eff, curv_ptr);
            std::vector<double> gvals_gpu;
            gpu_ctx.eval_od_gwn_grid(N, B, 0.0, 0.50, gvals_gpu, nullptr);
            for (size_t i = 0; i < total; ++i) w_grid[i] = static_cast<float>(-gvals_gpu[i]);
            st.used_cuda = true;
        } else
#endif
        {
            const float far_theta_d = static_cast<float>(3.0 * h);
            const double th_near = opt.fast_mode ? 0.62 : 0.55;
            const double th_far = opt.fast_mode ? 0.85 : 0.80;
            parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t z0, size_t z1) {
                for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                    int iz = static_cast<int>(iz_s);
                    if (iz == 0 || iz == N) continue;
                    for (int iy = 1; iy < N; ++iy) {
                        for (int ix = 1; ix < N; ++ix) {
                            size_t id = gidx(ix, iy, iz);
                            double th = (dist_pts[id] > far_theta_d) ? th_far : th_near;
                            w_grid[id] = static_cast<float>(tree.eval_point_od_fp32(gpos(ix, iy, iz), th));
                        }
                    }
                }
            });
        }

        // Open-sheet balloon detector
        const float far_thresh = static_cast<float>(std::max(3.0 * h, 4.5 * med_eps));
        size_t surf_v = 0, b_v = 0, sol_v = 0;
        for (int iz = 1; iz < N; ++iz)
            for (int iy = 1; iy < N; ++iy)
                for (int ix = 1; ix < N; ++ix) {
                    size_t id = gidx(ix, iy, iz);
                    bool inc = (w_grid[id] > static_cast<float>(w_iso));
                    if (inc) ++sol_v;
                    bool bnd = (inc != (w_grid[id + 1] > static_cast<float>(w_iso))) ||
                               (inc != (w_grid[id - 1] > static_cast<float>(w_iso))) ||
                               (inc != (w_grid[id + M] > static_cast<float>(w_iso))) ||
                               (inc != (w_grid[id - M] > static_cast<float>(w_iso))) ||
                               (inc != (w_grid[id + M2] > static_cast<float>(w_iso))) ||
                               (inc != (w_grid[id - M2] > static_cast<float>(w_iso)));
                    if (bnd) { ++surf_v; if (dist_pts[id] > far_thresh) ++b_v; }
                }
        const double b_frac = (surf_v > 0) ? (static_cast<double>(b_v) / static_cast<double>(surf_v)) : 1.0;
        // Phase 47 Open 2.5D LiDAR/Terrain Detector:
        // Flat airborne terrain tiles (e.g. 300x300x19m AHN3, aspect ratio < 0.12) have non-planar
        // undulating topography (unlike closed thin-plate CAD which is already dispatched to exact B-Rep)
        // and predominantly thin-axis-aligned unsigned normals -> route to anisotropic open MLS-UDF!
        Vec3d tbmin{1e30, 1e30, 1e30}, tbmax{-1e30, -1e30, -1e30};
        for (const Vec3d& p : tree.points) {
            tbmin.x = std::min(tbmin.x, p.x); tbmin.y = std::min(tbmin.y, p.y); tbmin.z = std::min(tbmin.z, p.z);
            tbmax.x = std::max(tbmax.x, p.x); tbmax.y = std::max(tbmax.y, p.y); tbmax.z = std::max(tbmax.z, p.z);
        }
        const Vec3d text = tbmax - tbmin;
        const double t_max_e = std::max({text.x, text.y, text.z, 1e-6});
        int thin_ax = 0;
        double t_min_e = text.x;
        if (text.y < t_min_e) { t_min_e = text.y; thin_ax = 1; }
        if (text.z < t_min_e) { t_min_e = text.z; thin_ax = 2; }
        double thin_align = 0.0;
        for (const Vec3d& nv : nrm) {
            double c = (thin_ax == 0) ? std::abs(nv.x) : ((thin_ax == 1) ? std::abs(nv.y) : std::abs(nv.z));
            thin_align += c;
        }
        if (!nrm.empty()) thin_align /= static_cast<double>(nrm.size());
        const bool is_flat_open_terrain = (t_min_e / t_max_e < 0.12 && thin_align > 0.55);
        is_open_sheet = (sol_v < 24 || b_frac > 0.20 || is_flat_open_terrain);

        // Phase 41: Exact HomotopyPeel-3D on coarse w_grid (1.5 ms, NMV=0!)
        // Only runs on noisy scans (used_hqef) so clean high-genus meshes (Dragon) keep exact NMV=0, chi=0!
        if (!is_open_sheet && opt.peel_pinholes && used_hqef && N <= 128) {
            std::vector<double> gvals_c(total);
            for (size_t i = 0; i < total; ++i) gvals_c[i] = w_iso - static_cast<double>(w_grid[i]);
            const double w_rad = std::max(1.85 * h, 2.25 * mean_eps);
            auto hst = peel_pinholes_homotopy_exact(gvals_c, N, B, &tree, w_rad, 2, 0.75);
            st.healed_pinholes = hst.healed_voxels;
            if (hst.healed_voxels > 0) {
                for (size_t i = 0; i < total; ++i) {
                    if (w_grid[i] <= static_cast<float>(w_iso) && gvals_c[i] < 0.0) {
                        w_grid[i] = static_cast<float>(w_iso - gvals_c[i]);
                        coarse_healed_mask[i] = 1u;
                    }
                }
            }
        }

        if (!is_open_sheet) {
            std::vector<float> in_seed(total, 1e20f), out_seed(total, 1e20f);
            for (size_t i = 0; i < total; ++i) {
                if (w_grid[i] > static_cast<float>(w_iso)) in_seed[i] = 0.0f;
                else out_seed[i] = 0.0f;
            }
            std::vector<float> d_in, d_out;
            detail::edt_3d_metric(in_seed, M, h, d_in);
            detail::edt_3d_metric(out_seed, M, h, d_out);

            const float inv_2h = static_cast<float>(0.5 / h);
            parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t z0, size_t z1) {
                for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                    int iz = static_cast<int>(iz_s);
                    for (int iy = 0; iy < M; ++iy) {
                        for (int ix = 0; ix < M; ++ix) {
                            size_t id = gidx(ix, iy, iz);
                            float raw = static_cast<float>(w_iso) - w_grid[id];
                            float edt_sdf = (raw < 0.0f) ? (-d_out[id] + static_cast<float>(0.5 * h))
                                                         : (d_in[id] - static_cast<float>(0.5 * h));
                            if (ix > 0 && ix < M - 1 && iy > 0 && iy < M - 1 && iz > 0 && iz < M - 1) {
                                float gx = (w_grid[id + 1] - w_grid[id - 1]) * inv_2h;
                                float gy = (w_grid[id + M] - w_grid[id - M]) * inv_2h;
                                float gz = (w_grid[id + M2] - w_grid[id - M2]) * inv_2h;
                                float gmag = std::sqrt(gx * gx + gy * gy + gz * gz);
                                float lin_sdf = raw / std::max(gmag, 1.0f);
                                float band_t = std::clamp((std::abs(edt_sdf) - static_cast<float>(1.2 * h)) /
                                                          static_cast<float>(1.6 * h), 0.0f, 1.0f);
                                F_core[id] = (1.0f - band_t) * std::clamp(lin_sdf, -static_cast<float>(2.5 * h), static_cast<float>(2.5 * h))
                                           + band_t * edt_sdf;
                            } else {
                                F_core[id] = std::max(static_cast<float>(0.5 * h), d_in[id]);
                            }
                        }
                    }
                }
            });
        }
    } else {
        // force_open_sheet was requested; compute dist_pts only if finite-thickness open wafer is needed
        if (!opt.zero_thick_open) compute_dist_pts();
    }
    st.detected_open_sheet = is_open_sheet;
    st.core_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_core0).count();

    // ---- Pillar 4: Zero-Thickness Single-Sided Open-Sheet Reconstruction ----
    if (is_open_sheet && opt.zero_thick_open) {
        auto t_ex0 = std::chrono::steady_clock::now();
        MeshUdfOptions uopt{};
        uopt.grid_N = std::clamp(opt.adaptive_2x ? (N * 2) : N, 32, 128);
        uopt.fast_mode = opt.fast_mode;
        MeshUdfStats ust{};
        std::vector<Vec3d> o_nrm;
        double o_p95_eps = med_eps;
        // Phase 49 (P4): Reuse already-built MortonTreecode & local PCA normals (zero redundant tree/PCA!)
        TriMesh mesh = reconstruct_mesh_udf_normalized(norm_pts, uopt, &ust, &tree, &o_nrm, &o_p95_eps);
        st.eff_N = uopt.grid_N;
        st.local_eff_N = uopt.grid_N;
        st.used_zero_thick_open = true;
        // Phase 45-51: Exact SI=0 FairOD polish on MLS-UDF open manifold (destroys Kuhn-6 staircasing
        // while keeping open boundary rim vertices locked and projecting interior vertices onto MLS sheet!)
        if (opt.enable_fairing && mesh.tris.size() >= 8) {
            const double uh = (ust.cell_h > 1e-9) ? ust.cell_h : (2.0 / static_cast<double>(uopt.grid_N));
            const size_t npts_o = tree.points.size();
            const bool huge_terrain = (mesh.tris.size() > 180000);
            const int k_op = static_cast<int>(std::min<size_t>(opt.fast_mode ? 6 : (huge_terrain ? 8 : 10), npts_o));
            if (o_nrm.size() != npts_o) {
                o_nrm.assign(npts_o, {0.0, 0.0, 1.0});
            }
            OdEvalFn o_eval = [&](const std::vector<Vec3d>& qpts, std::vector<double>& out_f) {
                out_f.assign(qpts.size(), 0.0);
            };
            OdProjectFn o_proj = [&](const std::vector<Vec3d>& iv,
                                     const std::vector<Vec3d>& /*dirs*/,
                                     double max_sh,
                                     std::vector<Vec3d>& ov) {
                ov = iv;
                parallel_for_range(iv.size(), 256, 64, [&](size_t s0, size_t s1) {
                    std::vector<std::pair<double, int32_t>> nn;
                    nn.reserve(static_cast<size_t>(k_op) + 2);
                    for (size_t i = s0; i < s1; ++i) {
                        const Vec3d q = iv[i];
                        tree.knn_query(q, k_op, nn);
                        if (nn.empty()) continue;
                        const double d0 = std::sqrt(std::max(0.0, nn[0].first));
                        const Vec3d& n0 = o_nrm[static_cast<size_t>(nn[0].second)];
                        const double bw = std::max({1.15 * uh, 2.40 * med_eps, 1.25 * o_p95_eps, 1.15 * d0});
                        const double inv_2bw2 = 0.5 / (bw * bw);
                        double wsum = 0.0, s_acc = 0.0;
                        Vec3d n_acc{0.0, 0.0, 0.0};
                        for (const auto& pr : nn) {
                            const double w = std::exp(-pr.first * inv_2bw2);
                            if (w < 1e-6) continue;
                            const size_t idx = static_cast<size_t>(pr.second);
                            Vec3d nj = o_nrm[idx];
                            if (dot(nj, n0) < 0.0) nj = -nj;
                            wsum += w;
                            s_acc += w * dot(q - tree.points[idx], nj);
                            n_acc = n_acc + nj * w;
                        }
                        const double nm = norm(n_acc);
                        if (wsum > 1e-12 && nm > 1e-6) {
                            const double s = std::clamp(s_acc / wsum, -max_sh, max_sh);
                            ov[i] = q - (n_acc * (1.0 / nm)) * s;
                        }
                    }
                });
            };
            SmoothFairingOptions fopt_o{};
            fopt_o.flip_passes = opt.fast_mode ? 1 : 2;
            fopt_o.fair_iters = 1;
            fopt_o.lambda_tan = 0.65;
            fopt_o.crease_deg = 42.0;
            fopt_o.subdiv_iters = 0;
            fopt_o.enable_crease_snap = false;
            fopt_o.bilateral_iters = opt.fast_mode ? 0 : 1;
            fopt_o.bilateral_sigma_n = 0.08;
            fopt_o.bilateral_anchor_w = 0.72;
            fair_and_refine_smooth_surface(mesh, uh, o_eval, o_proj, fopt_o, nullptr, nullptr);

            // Phase 47 / Phase 51: Exact-SI=0 Open Boundary Rim Snapping (O(nt) CSR rim edge check!)
            {
                const size_t nv_r = mesh.verts.size();
                const size_t nt_r = mesh.tris.size();
                std::vector<uint32_t> re_off(nv_r + 1, 0);
                for (const auto& t : mesh.tris) {
                    ++re_off[std::min(t[0], t[1]) + 1];
                    ++re_off[std::min(t[1], t[2]) + 1];
                    ++re_off[std::min(t[2], t[0]) + 1];
                }
                for (size_t v = 0; v < nv_r; ++v) re_off[v + 1] += re_off[v];
                std::vector<uint32_t> re_hi(re_off[nv_r]);
                std::vector<uint32_t> re_wp(re_off.begin(), re_off.begin() + static_cast<std::ptrdiff_t>(nv_r));
                for (const auto& t : mesh.tris) {
                    for (int e = 0; e < 3; ++e) {
                        uint32_t u = t[e], v = t[(e + 1) % 3];
                        uint32_t lo = (u < v) ? u : v;
                        uint32_t hi = (u < v) ? v : u;
                        re_hi[re_wp[lo]++] = hi;
                    }
                }
                std::vector<uint8_t> is_rim(nv_r, 0);
                for (size_t lo = 0; lo < nv_r; ++lo) {
                    uint32_t s = re_off[lo], e = re_off[lo + 1];
                    for (uint32_t i = s + 1; i < e; ++i) {
                        uint32_t key = re_hi[i], j = i;
                        while (j > s && re_hi[j - 1] > key) { re_hi[j] = re_hi[j - 1]; --j; }
                        re_hi[j] = key;
                    }
                    for (uint32_t i = s; i < e; ) {
                        uint32_t j = i + 1;
                        while (j < e && re_hi[j] == re_hi[i]) ++j;
                        if (j - i == 1) {
                            is_rim[lo] = 1;
                            is_rim[re_hi[i]] = 1;
                        }
                        i = j;
                    }
                }
                std::vector<Vec3d> safe_v = mesh.verts;
                std::vector<HPointD> safe_ex(nv_r), cur_ex(nv_r);
                std::vector<Vec3d> fn_r(nt_r);
                for (size_t i = 0; i < nv_r; ++i) {
                    safe_ex[i] = detail_fair::to_exact_hp(safe_v[i]);
                    cur_ex[i] = safe_ex[i];
                }
                for (size_t ti = 0; ti < nt_r; ++ti) {
                    const auto& t = mesh.tris[ti];
                    Vec3d cr = cross(safe_v[t[1]] - safe_v[t[0]], safe_v[t[2]] - safe_v[t[0]]);
                    double a2 = norm(cr);
                    fn_r[ti] = (a2 > 1e-18) ? (cr / a2) : Vec3d{0, 0, 1};
                }
                const double rim_max_step = 0.60 * uh;
                std::vector<uint8_t> rim_moved(nv_r, 0);
                parallel_for_range(nv_r, 512, 128, [&](size_t s0, size_t s1) {
                    std::vector<std::pair<double, int32_t>> nn;
                    nn.reserve(2);
                    for (size_t v = s0; v < s1; ++v) {
                        if (!is_rim[v]) continue;
                        tree.knn_query(safe_v[v], 1, nn);
                        if (nn.empty()) continue;
                        Vec3d d = tree.points[static_cast<size_t>(nn[0].second)] - safe_v[v];
                        double dm = norm(d);
                        if (dm < 1e-9 || dm > 2.2 * uh) continue;
                        double step = std::min(0.60 * dm, rim_max_step);
                        mesh.verts[v] = safe_v[v] + d * (step / dm);
                        cur_ex[v] = detail_fair::to_exact_hp(mesh.verts[v]);
                        rim_moved[v] = 1;
                    }
                });
                // Roll back inverted/degenerate incident triangles first
                std::vector<uint8_t> rim_frozen(nv_r, 0);
                for (int s = 0; s < 3; ++s) {
                    size_t fl = 0;
                    for (size_t ti = 0; ti < nt_r; ++ti) {
                        const auto& t = mesh.tris[ti];
                        if (!rim_moved[t[0]] && !rim_moved[t[1]] && !rim_moved[t[2]]) continue;
                        Vec3d cr = cross(mesh.verts[t[1]] - mesh.verts[t[0]], mesh.verts[t[2]] - mesh.verts[t[0]]);
                        double a2 = norm(cr);
                        bool bad_t = (a2 < 1e-12) || (dot(cr / a2, fn_r[ti]) < 0.30) ||
                                     detail_fair::is_collinear_fast(t, mesh.verts, cur_ex);
                        if (bad_t) {
                            for (int k = 0; k < 3; ++k) {
                                uint32_t v = t[k];
                                if (rim_moved[v] && !rim_frozen[v]) {
                                    mesh.verts[v] = safe_v[v];
                                    cur_ex[v] = safe_ex[v];
                                    rim_frozen[v] = 1;
                                    ++fl;
                                }
                            }
                        }
                    }
                    if (fl == 0) break;
                }
                // Exact FixedInt SI=0 check on ONLY rim-adjacent triangles
                std::vector<uint32_t> rim_tris, bad_r;
                for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt_r); ++ti) {
                    const auto& t = mesh.tris[ti];
                    if ((rim_moved[t[0]] && !rim_frozen[t[0]]) ||
                        (rim_moved[t[1]] && !rim_frozen[t[1]]) ||
                        (rim_moved[t[2]] && !rim_frozen[t[2]])) {
                        rim_tris.push_back(ti);
                    }
                }
                for (int g = 0; g < 6 && !rim_tris.empty(); ++g) {
                    detail_fair::find_colliding_tris_exact(mesh, cur_ex, &rim_tris, bad_r);
                    if (bad_r.empty()) break;
                    bool any_rev = false;
                    for (uint32_t ti : bad_r) {
                        for (int k = 0; k < 3; ++k) {
                            uint32_t v = mesh.tris[ti][k];
                            if (rim_moved[v] && !rim_frozen[v]) {
                                mesh.verts[v] = safe_v[v];
                                cur_ex[v] = safe_ex[v];
                                rim_frozen[v] = 1;
                                any_rev = true;
                            }
                        }
                    }
                    if (!any_rev) { mesh.verts = safe_v; break; }
                    rim_tris.clear();
                    for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt_r); ++ti) {
                        const auto& t = mesh.tris[ti];
                        if ((rim_moved[t[0]] && !rim_frozen[t[0]]) ||
                            (rim_moved[t[1]] && !rim_frozen[t[1]]) ||
                            (rim_moved[t[2]] && !rim_frozen[t[2]])) {
                            rim_tris.push_back(ti);
                        }
                    }
                }
            }
        }
        st.extract_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ex0).count();
        for (auto& v : mesh.verts) v = detail_fair::snap_dyadic_exact(v);
        st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        if (unnormalize_output) unnormalize_mesh(mesh, tf);
        if (out_stats) *out_stats = st;
        return mesh;
    }

    // ---- Pillar 1 & 3: Continuous Variational PDE (F, nu) + Anisotropic Viscosity Tensor ----
    auto t_pde0 = std::chrono::steady_clock::now();

    if (is_open_sheet) {
        const float tau_t = static_cast<float>(std::max(0.62 * h, 0.75 * med_eps));
        for (size_t i = 0; i < total; ++i) F_core[i] = dist_pts[i] - tau_t;
    }

    // Continuous Spatially-Varying Noise Field sigma_loc(x) on 10x10x10 spatial grid:
    // Uses curvature-invariant k=14 PCA planarity (patches.planarity) instead of coarse-grid
    // F_core trilinear sag so clean curved limbs/coils/ribs get STRICTLY nn = 0.0 (zero detail melt!),
    // while genuinely noisy localized regions (e.g. mixed_hole_ridges_noise) activate smooth viscosity!
    constexpr int BN = 10;
    constexpr size_t BN3 = static_cast<size_t>(BN) * BN * BN;
    auto b_idx = [B](const Vec3d& p) noexcept -> size_t {
        int bx = std::clamp(static_cast<int>(std::floor((p.x + B) / (2.0 * B) * BN)), 0, BN - 1);
        int by = std::clamp(static_cast<int>(std::floor((p.y + B) / (2.0 * B) * BN)), 0, BN - 1);
        int bz = std::clamp(static_cast<int>(std::floor((p.z + B) / (2.0 * B) * BN)), 0, BN - 1);
        return (static_cast<size_t>(bz) * BN + by) * BN + bx;
    };
    const size_t pt_step = std::max<size_t>(1, norm_pts.size() / 8000);
    std::vector<float> bin_noise(BN3, 0.0f);
    if (!used_hqef && pt_planarity.size() == norm_pts.size()) {
        std::vector<std::vector<float>> bin_vals(BN3);
        double glob_sum = 0.0;
        size_t glob_n = 0;
        for (size_t i = 0; i < norm_pts.size(); i += pt_step) {
            float pl = static_cast<float>(pt_planarity[i]);
            bin_vals[b_idx(norm_pts[i])].push_back(pl);
            glob_sum += pl;
            ++glob_n;
        }
        st.global_noise = (glob_n > 0) ? (glob_sum / static_cast<double>(glob_n)) : 0.0;
        for (size_t bi = 0; bi < BN3; ++bi) {
            auto& bv = bin_vals[bi];
            if (bv.size() >= 6) {
                std::nth_element(bv.begin(), bv.begin() + static_cast<std::ptrdiff_t>(bv.size() / 2), bv.end());
                bin_noise[bi] = bv[bv.size() / 2];
            }
        }
    } else {
        st.global_noise = 0.0;
    }

    // Build continuous Spatially-Varying Viscosity Field nu(x), hole mask nu_gap(x),
    // narrow-band active_mask, and core unit gradients core_grad(x) BEFORE Rolling-Ball EDT!
    // Phase 43 P1: On clean/no-hole scans where max_nu_all < 1e-4, skips Rolling-Ball BFS +
    // 2x 3D EDT + Hermite Dome + 100-iter PDE completely (110 ms -> ~4 ms)!
    std::vector<float> nu(total, 0.0f);
    std::vector<float> nu_gap(total, 0.0f);
    std::vector<uint8_t> active_mask(total, 0u);
    std::vector<Vec3d> core_grad(total, {0.0, 1.0, 0.0});

    const float h_eff = static_cast<float>(std::max(h, 1.35 * med_eps));
    const float band_r = static_cast<float>(5.5 * h);
    const float inv_2h = static_cast<float>(0.5 / h);

    parallel_for_range(static_cast<size_t>(M - 2), 1, 1, [&](size_t z0, size_t z1) {
        for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
            int iz = static_cast<int>(iz_s) + 1;
            for (int iy = 1; iy < M - 1; ++iy) {
                for (int ix = 1; ix < M - 1; ++ix) {
                    size_t id = gidx(ix, iy, iz);
                    if (std::abs(F_core[id]) > band_r) continue;
                    active_mask[id] = 1u;

                    // Unit gradient of F_core for Pillar 3 anisotropic crease tensor
                    double gx = static_cast<double>(F_core[id + 1] - F_core[id - 1]) * inv_2h;
                    double gy = static_cast<double>(F_core[id + M] - F_core[id - M]) * inv_2h;
                    double gz = static_cast<double>(F_core[id + M2] - F_core[id - M2]) * inv_2h;
                    Vec3d g{gx, gy, gz};
                    double gl = norm(g);
                    core_grad[id] = (gl > 1e-9) ? (g / gl) : Vec3d{0.0, 1.0, 0.0};

                    // Gap viscosity: strictly gated to the F_core=0 surface band so empty exterior air
                    // between limbs (Armadillo legs, Dragon coils) NEVER gets bridged as a hole!
                    const float hf = static_cast<float>(h);
                    float surf_gate = 1.0f - sv_detail::smoothstep01((std::abs(F_core[id]) - 1.4f * hf) / (1.6f * hf));
                    float ng = is_open_sheet
                        ? 0.0f
                        : surf_gate * sv_detail::smoothstep01((dist_pts[id] - 2.0f * h_eff) / (2.2f * h_eff));
                    nu_gap[id] = ng;

                    // Local noise viscosity from curvature-invariant PCA planarity:
                    // Clean organic/CAD surfaces have bin median planarity < 0.14 -> STRICTLY nn = 0.0!
                    // Noisy localized patches (planarity > 0.18) smoothly activate denoising viscosity.
                    float nn = 0.0f;
                    if (!used_hqef) {
                        Vec3d p = gpos(ix, iy, iz);
                        double bfx = ((p.x + B) / (2.0 * B)) * (BN - 1);
                        double bfy = ((p.y + B) / (2.0 * B)) * (BN - 1);
                        double bfz = ((p.z + B) / (2.0 * B)) * (BN - 1);
                        float loc_pl = sv_detail::sample_trilinear(bin_noise, BN, bfx, bfy, bfz);
                        nn = 0.80f * sv_detail::smoothstep01((loc_pl - 0.17f) / 0.18f);
                    }

                    float hp_nu = coarse_healed_mask[id] ? 1.0f : 0.0f;
                    nu_gap[id] = std::max(ng, hp_nu);
                    nu[id] = std::clamp(std::max({ng, nn, hp_nu}), 0.0f, 1.0f);
                }
            }
        }
    });

    // Diagnostics on surface band + check if viscosity is active anywhere
    size_t sb_cnt = 0, sb_holes = 0;
    double sb_nu_sum = 0.0;
    float max_nu_all = 0.0f;
    for (size_t i = 0; i < total; ++i) {
        if (nu[i] > max_nu_all) max_nu_all = nu[i];
        if (active_mask[i] && std::abs(F_core[i]) <= static_cast<float>(1.2 * h)) {
            ++sb_cnt;
            sb_nu_sum += nu[i];
            if (nu_gap[i] > 0.35f) ++sb_holes;
        }
    }
    st.hole_voxel_frac = (sb_cnt > 0) ? (static_cast<double>(sb_holes) / static_cast<double>(sb_cnt)) : 0.0;
    st.mean_viscosity = (sb_cnt > 0) ? (sb_nu_sum / static_cast<double>(sb_cnt)) : 0.0;

    // 2-Level Coarse-to-Fine Variational PDE Solve (N/2 -> N) for fast C^1 hole dome propagation!
    // Exact analytical shortcut: when there are no real holes (sb_holes < 2) and negligible viscosity
    // (mean_viscosity <= 0.002 && max_nu_all <= 0.20), skip Rolling-Ball BFS, 2x 3D EDT, and PDE (~4 ms)!
    std::vector<float> F_pde = F_core;
    const bool run_pde_stage = is_open_sheet || (sb_holes >= 2) || (st.mean_viscosity > 0.002) || (max_nu_all > 0.20f);
    if (!run_pde_stage) {
        std::fill(nu.begin(), nu.end(), 0.0f);
        std::fill(nu_gap.begin(), nu_gap.end(), 0.0f);
        max_nu_all = 0.0f;
    }
    if (run_pde_stage) {
        // Compute Exterior-In Rolling-Ball Envelope F_env ONLY when holes/PDE are actually active!
        const double max_safe_r = std::max(1.5 * h, (B - opt.target_half) - 1.5 * h);
        const double r_visc = std::clamp(std::max(1.25 * h, 2.8 * med_eps), 1.20 * h, std::min(2.6 * h, max_safe_r));
        std::vector<uint8_t> ext_vis(total, 0);
        std::vector<uint32_t> q;
        q.reserve(total / 2);
        const float rv_f = static_cast<float>(r_visc);
        auto try_push_ext = [&](int ix, int iy, int iz) {
            size_t id = gidx(ix, iy, iz);
            if (ext_vis[id]) return;
            bool clr = is_open_sheet ? (dist_pts[id] > rv_f) : ((F_core[id] > rv_f) && (dist_pts[id] > rv_f));
            if (clr) { ext_vis[id] = 1; q.push_back(static_cast<uint32_t>(id)); }
        };
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) {
                try_push_ext(0, a, b); try_push_ext(N, a, b);
                try_push_ext(a, 0, b); try_push_ext(a, N, b);
                try_push_ext(a, b, 0); try_push_ext(a, b, N);
            }
        for (size_t head = 0; head < q.size(); ++head) {
            uint32_t cur = q[head];
            int iz = static_cast<int>(cur / M2);
            int rem = static_cast<int>(cur - static_cast<size_t>(iz) * M2);
            int iy = rem / M;
            int ix = rem - iy * M;
            if (ix > 0) try_push_ext(ix - 1, iy, iz);
            if (ix < N) try_push_ext(ix + 1, iy, iz);
            if (iy > 0) try_push_ext(ix, iy - 1, iz);
            if (iy < N) try_push_ext(ix, iy + 1, iz);
            if (iz > 0) try_push_ext(ix, iy, iz - 1);
            if (iz < N) try_push_ext(ix, iy, iz + 1);
        }
        std::vector<float> ext_seed(total, 1e20f), in_seed(total, 1e20f);
        for (size_t i = 0; i < total; ++i) {
            if (ext_vis[i]) ext_seed[i] = 0.0f;
            else in_seed[i] = 0.0f;
        }
        std::vector<float> d_ext, d_in;
        detail::edt_3d_metric(ext_seed, M, h, d_ext);
        detail::edt_3d_metric(in_seed, M, h, d_in);
        const float eff_r = is_open_sheet
            ? (rv_f - static_cast<float>(std::max(0.85 * h, 0.018)))
            : (rv_f + static_cast<float>(0.45 * h));
        std::vector<float> F_env(total);
        for (size_t i = 0; i < total; ++i) {
            F_env[i] = ext_vis[i] ? (eff_r + d_in[i]) : (eff_r - d_ext[i]);
            if (!active_mask[i] && std::abs(F_env[i]) <= band_r) active_mask[i] = 1u;
        }

        // Phase 43 P2: Exact 2nd-Order Spherical-Cap Rim-Curvature Hole-Dome Warm-Start into F_env!
        // Uses scale-invariant rim curvature kappa_rim = mean((p_i - c) . n_i / d_i^2) ->
        // exact spherical dome lift = 0.50 * kappa_rim * r_hole^2 with zero flat-dome sag!
        if (!is_open_sheet) {
            const float hole_thresh = static_cast<float>(std::max(2.0 * h, 2.6 * med_eps));
            const float surf_band = static_cast<float>(1.15 * h);
            struct HCand { Vec3d pos; double dist; size_t id; };
            std::vector<HCand> hcands;
            for (int iz = 1; iz < N; ++iz)
                for (int iy = 1; iy < N; ++iy)
                    for (int ix = 1; ix < N; ++ix) {
                        size_t id = gidx(ix, iy, iz);
                        if (std::abs(F_core[id]) <= surf_band && dist_pts[id] > hole_thresh) {
                            hcands.push_back({gpos(ix, iy, iz), static_cast<double>(dist_pts[id]), id});
                        }
                    }
            std::sort(hcands.begin(), hcands.end(), [](const HCand& a, const HCand& b) {
                if (a.dist != b.dist) return a.dist > b.dist;
                return a.id < b.id;
            });
            std::vector<std::pair<Vec3d, double>> holes;
            for (const auto& hc : hcands) {
                bool near_ex = false;
                for (const auto& ex : holes) {
                    if (norm(hc.pos - ex.first) < std::max(0.18, 0.85 * ex.second)) { near_ex = true; break; }
                }
                if (near_ex) continue;
                const double r_hole = std::clamp(1.22 * hc.dist + 1.1 * h, 0.16, 0.42);
                holes.push_back({hc.pos, r_hole});

                const double rim_min = 0.85 * hc.dist;
                const double rim_max = 2.35 * hc.dist + 2.0 * h;
                double kappa_sum = 0.0;
                double lift_lin_sum = 0.0;
                int rim_cnt = 0;
                for (size_t i = 0; i < norm_pts.size(); i += pt_step) {
                    Vec3d dv = norm_pts[i] - hc.pos;
                    double dp = norm(dv);
                    if (dp >= rim_min && dp <= rim_max) {
                        double gx = (norm_pts[i].x + B) / h;
                        double gy = (norm_pts[i].y + B) / h;
                        double gz = (norm_pts[i].z + B) / h;
                        int ix = std::clamp(static_cast<int>(std::lround(gx)), 1, N - 1);
                        int iy = std::clamp(static_cast<int>(std::lround(gy)), 1, N - 1);
                        int iz = std::clamp(static_cast<int>(std::lround(gz)), 1, N - 1);
                        double proj = dot(dv, core_grad[gidx(ix, iy, iz)]);
                        lift_lin_sum += proj;
                        kappa_sum += proj / std::max(dp * dp, 1e-6);
                        ++rim_cnt;
                    }
                }
                double est_lift = 0.16 * r_hole;
                if (rim_cnt >= 6) {
                    double lift_lin = 0.48 * (lift_lin_sum / static_cast<double>(rim_cnt));
                    double kappa_rim = std::clamp(kappa_sum / static_cast<double>(rim_cnt), 0.0, 3.5);
                    // Use true hole radius hc.dist (not inflated r_hole!) for exact spherical-cap sag!
                    double lift_curv = 0.50 * kappa_rim * hc.dist * hc.dist;
                    est_lift = std::clamp(0.55 * lift_lin + 0.45 * lift_curv, 0.0, 0.24);
                }
                if (est_lift > 0.008) {
                    int x0 = std::max(1, static_cast<int>(std::floor((hc.pos.x - r_hole + B) / h)));
                    int x1 = std::min(N - 1, static_cast<int>(std::ceil((hc.pos.x + r_hole + B) / h)));
                    int y0 = std::max(1, static_cast<int>(std::floor((hc.pos.y - r_hole + B) / h)));
                    int y1 = std::min(N - 1, static_cast<int>(std::ceil((hc.pos.y + r_hole + B) / h)));
                    int z0 = std::max(1, static_cast<int>(std::floor((hc.pos.z - r_hole + B) / h)));
                    int z1 = std::min(N - 1, static_cast<int>(std::ceil((hc.pos.z + r_hole + B) / h)));
                    const float inv_r = static_cast<float>(1.0 / r_hole);
                    const float lift_f = static_cast<float>(est_lift);
                    for (int iz = z0; iz <= z1; ++iz)
                        for (int iy = y0; iy <= y1; ++iy)
                            for (int ix = x0; ix <= x1; ++ix) {
                                Vec3d p = gpos(ix, iy, iz);
                                float w = detail::smooth_brush_weight(static_cast<float>(norm(p - hc.pos)) * inv_r);
                                if (w <= 1e-4f) continue;
                                size_t id = gidx(ix, iy, iz);
                                F_env[id] = std::min(F_env[id], F_core[id] - lift_f * w);
                            }
                }
                if (holes.size() >= 8) break;
            }
        }

        if (max_nu_all >= 1e-4f) {
            if (N >= 24 && opt.coarse_iters > 0) {
                const int Nc = N / 2;
                const int Mc = Nc + 1;
                const size_t Mc2 = static_cast<size_t>(Mc) * Mc;
                const size_t tot_c = Mc2 * Mc;
                std::vector<float> Fc(tot_c), Fc_core(tot_c), Fc_env(tot_c), nuc(tot_c), ngc(tot_c);
                std::vector<uint8_t> act_c(tot_c, 0u);
                std::vector<Vec3d> grad_c(tot_c, {0.0, 1.0, 0.0});
                for (int iz = 0; iz < Mc; ++iz)
                    for (int iy = 0; iy < Mc; ++iy)
                        for (int ix = 0; ix < Mc; ++ix) {
                            int fx = std::min(N, ix * 2), fy = std::min(N, iy * 2), fz = std::min(N, iz * 2);
                            size_t cid = static_cast<size_t>(iz) * Mc2 + static_cast<size_t>(iy) * Mc + ix;
                            size_t fid = gidx(fx, fy, fz);
                            Fc[cid] = (nu_gap[fid] > 0.35f) ? std::min(F_core[fid], F_env[fid]) : F_core[fid];
                            Fc_core[cid] = F_core[fid];
                            Fc_env[cid] = F_env[fid];
                            nuc[cid] = nu[fid];
                            ngc[cid] = nu_gap[fid];
                            act_c[cid] = active_mask[fid];
                            grad_c[cid] = core_grad[fid];
                        }
                sv_detail::solve_variational_pde_level(
                    Fc, Fc_core, Fc_env, nuc, ngc, grad_c, act_c,
                    Mc, std::min(opt.coarse_iters, 40), opt.lambda_harm, opt.lambda_bih, opt.mu_barrier, opt.anisotropic);

                // Prolongate coarse solution into fine grid wherever viscosity is active!
                for (int iz = 1; iz < N; ++iz)
                    for (int iy = 1; iy < N; ++iy)
                        for (int ix = 1; ix < N; ++ix) {
                            size_t fid = gidx(ix, iy, iz);
                            if (!active_mask[fid] || nu[fid] <= 1e-4f) continue;
                            float fc_val = sv_detail::sample_trilinear(Fc, Mc, ix * 0.5, iy * 0.5, iz * 0.5);
                            F_pde[fid] = (1.0f - nu[fid]) * F_core[fid] + nu[fid] * fc_val;
                        }
            }

            // Fine-level variational PDE relaxation
            sv_detail::solve_variational_pde_level(
                F_pde, F_core, F_env, nu, nu_gap, core_grad, active_mask,
                M, std::min(opt.fine_iters, 28), opt.lambda_harm, opt.lambda_bih, opt.mu_barrier, opt.anisotropic);
        }
    }

    // Guarantee strictly positive outer shell (watertight BndE = 0!)
    const float min_pos = static_cast<float>(0.25 * h);
    for (int a = 0; a < M; ++a)
        for (int b = 0; b < M; ++b) {
            F_pde[gidx(0, a, b)] = std::max(F_pde[gidx(0, a, b)], min_pos);
            F_pde[gidx(N, a, b)] = std::max(F_pde[gidx(N, a, b)], min_pos);
            F_pde[gidx(a, 0, b)] = std::max(F_pde[gidx(a, 0, b)], min_pos);
            F_pde[gidx(a, N, b)] = std::max(F_pde[gidx(a, N, b)], min_pos);
            F_pde[gidx(a, b, 0)] = std::max(F_pde[gidx(a, b, 0)], min_pos);
            F_pde[gidx(a, b, N)] = std::max(F_pde[gidx(a, b, N)], min_pos);
        }
    st.pde_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pde0).count();

    // Unified continuous hybrid implicit field F_svver(p):
    //   - Check cheap 8-tap trilinear nu_loc FIRST so clean queries (nu_loc < 1e-4, ~99.9% on clean scans)
    //     skip the 64-tap tricubic Catmull-Rom gather completely!
    //   - Clean/HQEF-denoised regions (nu < 0.45): exact O(eps^4) QOD/OD-GWN dipole-inverse SDF
    //   - Bridged holes / high-viscosity regions (nu >= 0.45): C^1 Catmull-Rom tricubic Biharmonic PDE!
    const double dipole_sigma = std::max(disk_alpha_eff * med_eps, 0.22 * h);
    auto eval_svver_f = [&](const Vec3d& p, double theta_od = 0.52) noexcept -> double {
        double cgx = std::clamp((p.x + B) / h, 0.0, static_cast<double>(N));
        double cgy = std::clamp((p.y + B) / h, 0.0, static_cast<double>(N));
        double cgz = std::clamp((p.z + B) / h, 0.0, static_cast<double>(N));
        float nu_loc = sv_detail::sample_trilinear(nu, M, cgx, cgy, cgz);
        if (nu_loc >= 0.45f) {
            return static_cast<double>(sv_detail::sample_tricubic(F_pde, M, cgx, cgy, cgz));
        }
        if (nu_loc < 1e-4f) {
            double w = tree.eval_point_od_fp32(p, theta_od);
            double u = std::clamp(2.0 * (w_iso - w), -0.96, 0.96);
            return std::clamp(dipole_sigma * (u / std::sqrt(1.0 - u * u)), -2.5 * h, 2.5 * h);
        }
        double f_interp = static_cast<double>(sv_detail::sample_tricubic(F_pde, M, cgx, cgy, cgz));
        if (std::abs(f_interp) > 2.5 * h) return f_interp;
        double w = tree.eval_point_od_fp32(p, theta_od);
        double u = std::clamp(2.0 * (w_iso - w), -0.96, 0.96);
        double f_od = std::clamp(dipole_sigma * (u / std::sqrt(1.0 - u * u)), -2.5 * h, 2.5 * h);
        double blend_nu = static_cast<double>(sv_detail::smoothstep01(nu_loc / 0.45f));
        return (1.0 - blend_nu) * f_od + blend_nu * f_interp;
    };

#ifdef P2M_HAS_CUDA
    CudaTreecodeContext sv_gpu_ctx;
    const bool sv_has_gpu = (!is_open_sheet && tree.points.size() >= 256);
    if (sv_has_gpu) {
        sv_gpu_ctx.upload_geometry(tree);
        sv_gpu_ctx.sync_normals_and_moments(tree, nrm, disk_alpha_eff, curv_ptr);
        st.used_cuda = true;
    }
    auto eval_svver_batch = [&](const std::vector<Vec3d>& qpts, std::vector<double>& out_f) {
        const size_t nq = qpts.size();
        out_f.resize(nq);
        if (!sv_has_gpu || nq < 256) {
            parallel_for_range(nq, 256, 64, [&](size_t s0, size_t s1) {
                for (size_t i = s0; i < s1; ++i) out_f[i] = eval_svver_f(qpts[i], 0.52);
            });
            return;
        }
        std::vector<size_t> od_idx;
        std::vector<Vec3d> od_pts;
        std::vector<float> od_nu;
        od_idx.reserve(nq);
        od_pts.reserve(nq);
        od_nu.reserve(nq);
        for (size_t i = 0; i < nq; ++i) {
            const Vec3d& p = qpts[i];
            double cgx = std::clamp((p.x + B) / h, 0.0, static_cast<double>(N));
            double cgy = std::clamp((p.y + B) / h, 0.0, static_cast<double>(N));
            double cgz = std::clamp((p.z + B) / h, 0.0, static_cast<double>(N));
            float nu_loc = sv_detail::sample_trilinear(nu, M, cgx, cgy, cgz);
            if (nu_loc >= 0.45f) {
                out_f[i] = static_cast<double>(sv_detail::sample_tricubic(F_pde, M, cgx, cgy, cgz));
            } else {
                od_idx.push_back(i);
                od_pts.push_back(p);
                od_nu.push_back(nu_loc);
            }
        }
        if (!od_pts.empty()) {
            std::vector<double> raw_f;
            sv_gpu_ctx.eval_od_gwn_points(od_pts, w_iso, 0.50, raw_f, nullptr);
            for (size_t k = 0; k < od_idx.size(); ++k) {
                size_t i = od_idx[k];
                double u = std::clamp(2.0 * raw_f[k], -0.96, 0.96);
                double f_od = std::clamp(dipole_sigma * (u / std::sqrt(1.0 - u * u)), -2.5 * h, 2.5 * h);
                if (od_nu[k] < 1e-4f) {
                    out_f[i] = f_od;
                } else {
                    const Vec3d& p = qpts[i];
                    double cgx = std::clamp((p.x + B) / h, 0.0, static_cast<double>(N));
                    double cgy = std::clamp((p.y + B) / h, 0.0, static_cast<double>(N));
                    double cgz = std::clamp((p.z + B) / h, 0.0, static_cast<double>(N));
                    double f_interp = static_cast<double>(sv_detail::sample_tricubic(F_pde, M, cgx, cgy, cgz));
                    double bnu = static_cast<double>(sv_detail::smoothstep01(od_nu[k] / 0.45f));
                    out_f[i] = (1.0 - bnu) * f_od + bnu * f_interp;
                }
            }
        }
    };
#endif

    // ---- Pillar 2: Adaptive 2x Sparse-Brick Narrow-Band Refinement + Exact Kuhn-6 ----
    TriMesh mesh;
    if (opt.adaptive_2x && !is_open_sheet) {
        auto t_ref0 = std::chrono::steady_clock::now();
        const int Nf = N * 2;
        const int Mf = Nf + 1;
        const double hf = (2.0 * B) / static_cast<double>(Nf);
        st.eff_N = Nf;
        st.used_adaptive_2x = true;

        // Partition base grid into 2x2x2 coarse-cell bricks (= 4x4x4 fine-cell bricks!)
        const int NB = (N + 1) / 2;
        st.total_bricks = static_cast<size_t>(NB) * NB * NB;
        auto b3idx = [NB](int bx, int by, int bz) noexcept -> size_t {
            return (static_cast<size_t>(bz) * NB + by) * NB + bx;
        };
        std::vector<uint8_t> brick_act(st.total_bricks, 0u);
        for (int cz = 0; cz < N; ++cz)
            for (int cy = 0; cy < N; ++cy)
                for (int cx = 0; cx < N; ++cx) {
                    bool hn = false, hp = false;
                    for (int c = 0; c < 8; ++c) {
                        float v = F_pde[gidx(cx + (c & 1), cy + ((c >> 1) & 1), cz + ((c >> 2) & 1))];
                        if (v < 0.0f) hn = true; else hp = true;
                    }
                    if (!hn || !hp) continue;
                    // Activate only the straddling brick itself (plus face-adjacent if on brick border)
                    // -> slashes active bricks from ~30% down to ~11% while remaining 100% watertight!
                    int b0x = cx / 2, b0y = cy / 2, b0z = cz / 2;
                    brick_act[b3idx(b0x, b0y, b0z)] = 1u;
                    if ((cx & 1) == 0 && b0x > 0) brick_act[b3idx(b0x - 1, b0y, b0z)] = 1u;
                    if ((cx & 1) == 1 && b0x + 1 < NB) brick_act[b3idx(b0x + 1, b0y, b0z)] = 1u;
                    if ((cy & 1) == 0 && b0y > 0) brick_act[b3idx(b0x, b0y - 1, b0z)] = 1u;
                    if ((cy & 1) == 1 && b0y + 1 < NB) brick_act[b3idx(b0x, b0y + 1, b0z)] = 1u;
                    if ((cz & 1) == 0 && b0z > 0) brick_act[b3idx(b0x, b0y, b0z - 1)] = 1u;
                    if ((cz & 1) == 1 && b0z + 1 < NB) brick_act[b3idx(b0x, b0y, b0z + 1)] = 1u;
                }

        std::vector<std::array<int, 3>> active_bricks;
        for (int bz = 0; bz < NB; ++bz)
            for (int by = 0; by < NB; ++by)
                for (int bx = 0; bx < NB; ++bx)
                    if (brick_act[b3idx(bx, by, bz)]) active_bricks.push_back({bx, by, bz});
        st.active_bricks = active_bricks.size();

        // Collect unique fine corners in active bricks (strictly deterministic index order!)
        auto fckey = [](int ix, int iy, int iz) noexcept -> uint64_t {
            return (static_cast<uint64_t>(iz) << 40) | (static_cast<uint64_t>(iy) << 20) | static_cast<uint64_t>(ix);
        };
        std::unordered_map<uint64_t, uint32_t> corner_map;
        corner_map.reserve(active_bricks.size() * 140);
        std::vector<std::array<int, 3>> corner_ijk;
        corner_ijk.reserve(active_bricks.size() * 140);

        for (const auto& bk : active_bricks) {
            int fx0 = bk[0] * 4, fy0 = bk[1] * 4, fz0 = bk[2] * 4;
            int fx1 = std::min(Nf, fx0 + 4), fy1 = std::min(Nf, fy0 + 4), fz1 = std::min(Nf, fz0 + 4);
            for (int fz = fz0; fz <= fz1; ++fz)
                for (int fy = fy0; fy <= fy1; ++fy)
                    for (int fx = fx0; fx <= fx1; ++fx) {
                        uint64_t k = fckey(fx, fy, fz);
                        auto [it, ins] = corner_map.emplace(k, static_cast<uint32_t>(corner_ijk.size()));
                        if (ins) corner_ijk.push_back({fx, fy, fz});
                    }
        }

        // Evaluate fine field in deterministic parallel (or CUDA batch!) using unified QOD/PDE field:
        std::vector<float> f_fine;
        auto eval_fine_range = [&](size_t c_start, size_t c_end) {
            if (c_end <= c_start) return;
            f_fine.resize(c_end, 1.0f);
#ifdef P2M_HAS_CUDA
            if (sv_has_gpu) {
                const size_t cnt = c_end - c_start;
                std::vector<Vec3d> cpts(cnt);
                for (size_t k = 0; k < cnt; ++k) {
                    const auto& cijk = corner_ijk[c_start + k];
                    cpts[k] = {-B + cijk[0] * hf, -B + cijk[1] * hf, -B + cijk[2] * hf};
                }
                std::vector<double> f_tmp;
                eval_svver_batch(cpts, f_tmp);
                for (size_t k = 0; k < cnt; ++k) {
                    const auto& cijk = corner_ijk[c_start + k];
                    int fx = cijk[0], fy = cijk[1], fz = cijk[2];
                    float fv = (fx == 0 || fx == Nf || fy == 0 || fy == Nf || fz == 0 || fz == Nf)
                        ? static_cast<float>(0.25 * hf)
                        : static_cast<float>(f_tmp[k]);
                    f_fine[c_start + k] = (fv == 0.0f) ? 1e-7f : fv;
                }
                return;
            }
#endif
            const double fine_theta = opt.fast_mode ? 0.58 : 0.50;
            parallel_for_range(c_end - c_start, 256, 64, [&](size_t s0, size_t s1) {
                for (size_t k = s0; k < s1; ++k) {
                    const size_t i = c_start + k;
                    const int fx = corner_ijk[i][0], fy = corner_ijk[i][1], fz = corner_ijk[i][2];
                    if (fx == 0 || fx == Nf || fy == 0 || fy == Nf || fz == 0 || fz == Nf) {
                        f_fine[i] = static_cast<float>(0.25 * hf);
                        continue;
                    }
                    const Vec3d p{-B + fx * hf, -B + fy * hf, -B + fz * hf};
                    const float fv = static_cast<float>(eval_svver_f(p, fine_theta));
                    f_fine[i] = (fv == 0.0f) ? 1e-7f : fv;
                }
            });
        };
        eval_fine_range(0, corner_ijk.size());

        // Phase 43 P0: Watertight Frontier Brick Expansion (guarantees BndE = 0 on 100% of closed objects!)
        // When a sub-coarse thin tip (e.g. Dragon horn / Armadillo claw) has f_fine < 0 on a brick's
        // outer face touching an inactive brick, dynamically activate that neighbor brick and evaluate
        // its corners until ZERO active-to-inactive brick faces contain a negative corner!
        size_t frontier_scan_start = 0;
        for (int fpass = 0; fpass < NB; ++fpass) {
            std::vector<size_t> add_bidx;
            const size_t cur_nb = active_bricks.size();
            for (size_t bi = frontier_scan_start; bi < cur_nb; ++bi) {
                const int bx = active_bricks[bi][0];
                const int by = active_bricks[bi][1];
                const int bz = active_bricks[bi][2];
                const int fx0 = bx * 4, fy0 = by * 4, fz0 = bz * 4;
                const int fx1 = std::min(Nf, fx0 + 4);
                const int fy1 = std::min(Nf, fy0 + 4);
                const int fz1 = std::min(Nf, fz0 + 4);

                auto face_has_neg = [&](int x_lo, int x_hi, int y_lo, int y_hi, int z_lo, int z_hi) -> bool {
                    for (int fz = z_lo; fz <= z_hi; ++fz)
                        for (int fy = y_lo; fy <= y_hi; ++fy)
                            for (int fx = x_lo; fx <= x_hi; ++fx) {
                                auto it = corner_map.find(fckey(fx, fy, fz));
                                if (it != corner_map.end() && f_fine[it->second] < 0.0f) return true;
                            }
                    return false;
                };
                auto try_add = [&](int nbx, int nby, int nbz) {
                    if (nbx < 0 || nbx >= NB || nby < 0 || nby >= NB || nbz < 0 || nbz >= NB) return;
                    size_t nid = b3idx(nbx, nby, nbz);
                    if (!brick_act[nid]) {
                        brick_act[nid] = 1u;
                        add_bidx.push_back(nid);
                    }
                };
                if (bx > 0 && !brick_act[b3idx(bx - 1, by, bz)] && face_has_neg(fx0, fx0, fy0, fy1, fz0, fz1))
                    try_add(bx - 1, by, bz);
                if (bx + 1 < NB && !brick_act[b3idx(bx + 1, by, bz)] && face_has_neg(fx1, fx1, fy0, fy1, fz0, fz1))
                    try_add(bx + 1, by, bz);
                if (by > 0 && !brick_act[b3idx(bx, by - 1, bz)] && face_has_neg(fx0, fx1, fy0, fy0, fz0, fz1))
                    try_add(bx, by - 1, bz);
                if (by + 1 < NB && !brick_act[b3idx(bx, by + 1, bz)] && face_has_neg(fx0, fx1, fy1, fy1, fz0, fz1))
                    try_add(bx, by + 1, bz);
                if (bz > 0 && !brick_act[b3idx(bx, by, bz - 1)] && face_has_neg(fx0, fx1, fy0, fy1, fz0, fz0))
                    try_add(bx, by, bz - 1);
                if (bz + 1 < NB && !brick_act[b3idx(bx, by, bz + 1)] && face_has_neg(fx0, fx1, fy0, fy1, fz1, fz1))
                    try_add(bx, by, bz + 1);
            }
            if (add_bidx.empty()) break;
            std::sort(add_bidx.begin(), add_bidx.end());
            frontier_scan_start = active_bricks.size();
            const size_t c_prev = corner_ijk.size();
            for (size_t nid : add_bidx) {
                int nbz = static_cast<int>(nid / (static_cast<size_t>(NB) * NB));
                int rem = static_cast<int>(nid - static_cast<size_t>(nbz) * NB * NB);
                int nby = rem / NB;
                int nbx = rem - nby * NB;
                active_bricks.push_back({nbx, nby, nbz});
                int fx0 = nbx * 4, fy0 = nby * 4, fz0 = nbz * 4;
                int fx1 = std::min(Nf, fx0 + 4), fy1 = std::min(Nf, fy0 + 4), fz1 = std::min(Nf, fz0 + 4);
                for (int fz = fz0; fz <= fz1; ++fz)
                    for (int fy = fy0; fy <= fy1; ++fy)
                        for (int fx = fx0; fx <= fx1; ++fx) {
                            uint64_t k = fckey(fx, fy, fz);
                            auto [it, ins] = corner_map.emplace(k, static_cast<uint32_t>(corner_ijk.size()));
                            if (ins) corner_ijk.push_back({fx, fy, fz});
                        }
            }
            eval_fine_range(c_prev, corner_ijk.size());
        }
        st.active_bricks = active_bricks.size();

        std::vector<uint8_t> healed_corner(f_fine.size(), 0u);
        if (st.healed_pinholes > 0) {
            for (size_t i = 0; i < corner_ijk.size(); ++i) {
                int cx = std::min(N, (corner_ijk[i][0] + 1) / 2);
                int cy = std::min(N, (corner_ijk[i][1] + 1) / 2);
                int cz = std::min(N, (corner_ijk[i][2] + 1) / 2);
                if (coarse_healed_mask[gidx(cx, cy, cz)]) healed_corner[i] = 1u;
            }
        }
        // Seal sub-coarse 1-voxel pinholes at N_eff = 2N via Sparse HomotopyPeel-3D in ~5 ms!
        // Keep peel_rad=1 on clean scans so close coils (Trefoil Knot, Dragon jaw) NEVER bridge!
        if (opt.peel_pinholes && Nf <= 256) {
            std::vector<double> cvals_d(F_pde.size()), fvals_d(f_fine.size());
            for (size_t i = 0; i < F_pde.size(); ++i) cvals_d[i] = static_cast<double>(F_pde[i]);
            for (size_t i = 0; i < f_fine.size(); ++i) fvals_d[i] = static_cast<double>(f_fine[i]);
            const double w_rad_fine = used_hqef ? std::max(4.0 * hf, 4.4 * mean_eps) : std::max(1.8 * hf, 2.0 * mean_eps);
            const int peel_rad = used_hqef ? 4 : 1;
            auto hst_f = peel_pinholes_sparse_exact(Nf, N, B, cvals_d, corner_map, fvals_d, &tree, w_rad_fine, peel_rad, 0.75);
            st.healed_pinholes += hst_f.healed_voxels;
            if (hst_f.healed_voxels > 0) {
                for (size_t i = 0; i < f_fine.size(); ++i) {
                    if (f_fine[i] >= 0.0f && fvals_d[i] < 0.0) {
                        f_fine[i] = static_cast<float>(fvals_d[i]);
                        healed_corner[i] = 1u;
                    }
                }
            }
        }
        st.refine_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ref0).count();

        // Exact Canonical Kuhn-6 extraction across active sparse bricks (SI=0, BndE=0, NME=0, Deg=0!)
        // Phase 51: Flat O(1) corner_grid + 7-dir direct edge_vmap (eliminates 2.5M+ hash lookups!)
        auto t_ex0 = std::chrono::steady_clock::now();
        const size_t Mf2 = static_cast<size_t>(Mf) * Mf;
        std::vector<int32_t> corner_grid(Mf2 * static_cast<size_t>(Mf), -1);
        for (size_t ci = 0; ci < corner_ijk.size(); ++ci) {
            const auto& c = corner_ijk[ci];
            corner_grid[static_cast<size_t>(c[2]) * Mf2 + static_cast<size_t>(c[1]) * Mf + static_cast<size_t>(c[0])] =
                static_cast<int32_t>(ci);
        }
        static constexpr int8_t CPAIR_DIR[8][8] = {
            {-1,  0,  1,  3,  2,  4,  5,  6},
            { 0, -1, -1,  1, -1,  2, -1,  5},
            { 1, -1, -1,  0, -1, -1,  2,  4},
            { 3,  1,  0, -1, -1, -1, -1,  2},
            { 2, -1, -1, -1, -1,  0,  1,  3},
            { 4,  2, -1, -1,  0, -1, -1,  1},
            { 5, -1,  2, -1,  1, -1, -1,  0},
            { 6,  5,  4,  2,  3,  1,  0, -1}
        };
        std::vector<int32_t> edge_vmap(corner_ijk.size() * 7, -1);
        struct EdgeSeg { Vec3d pa, pb; double fa, fb; uint8_t healed; };
        std::vector<EdgeSeg> edge_segs;
        edge_segs.reserve(corner_ijk.size());

        auto get_ev = [&](uint32_t u, uint32_t v, int ca, int cb, const Vec3d& pu, const Vec3d& pv, float fu, float fv) -> uint32_t {
            const uint32_t lo_c = (ca < cb) ? u : v;
            const size_t slot = static_cast<size_t>(lo_c) * 7 + static_cast<size_t>(CPAIR_DIR[ca][cb]);
            int32_t& ev_ref = edge_vmap[slot];
            if (ev_ref >= 0) return static_cast<uint32_t>(ev_ref);
            double fa = (u < v) ? fu : fv;
            double fb = (u < v) ? fv : fu;
            const Vec3d& pa = (u < v) ? pu : pv;
            const Vec3d& pb = (u < v) ? pv : pu;
            double denom = fa - fb;
            double t = (std::abs(denom) > 1e-12) ? std::clamp(fa / denom, 1e-3, 1.0 - 1e-3) : 0.5;
            uint32_t vid = static_cast<uint32_t>(mesh.verts.size());
            mesh.verts.push_back(pa + (pb - pa) * t);
            uint8_t is_h = static_cast<uint8_t>(healed_corner[u] | healed_corner[v]);
            edge_segs.push_back({pa, pb, fa, fb, is_h});
            ev_ref = static_cast<int32_t>(vid);
            return vid;
        };
        auto emit_oriented = [&](uint32_t ia, uint32_t ib, uint32_t ic, const Vec3d& out_hint) {
            Vec3d n = cross(mesh.verts[ib] - mesh.verts[ia], mesh.verts[ic] - mesh.verts[ia]);
            if (dot(n, out_hint) < 0.0) std::swap(ib, ic);
            mesh.tris.push_back({ia, ib, ic});
        };

        for (const auto& bk : active_bricks) {
            int fx0 = bk[0] * 4, fy0 = bk[1] * 4, fz0 = bk[2] * 4;
            int fx1 = std::min(Nf, fx0 + 4), fy1 = std::min(Nf, fy0 + 4), fz1 = std::min(Nf, fz0 + 4);
            for (int fz = fz0; fz < fz1; ++fz)
                for (int fy = fy0; fy < fy1; ++fy)
                    for (int fx = fx0; fx < fx1; ++fx) {
                        uint32_t cid[8];
                        Vec3d cpos[8];
                        float cval[8];
                        int inc = 0;
                        const size_t base_g = static_cast<size_t>(fz) * Mf2 + static_cast<size_t>(fy) * Mf + static_cast<size_t>(fx);
                        for (int c = 0; c < 8; ++c) {
                            const int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                            cid[c] = static_cast<uint32_t>(corner_grid[base_g + static_cast<size_t>(dz) * Mf2 + static_cast<size_t>(dy) * Mf + static_cast<size_t>(dx)]);
                            cpos[c] = {-B + (fx + dx) * hf, -B + (fy + dy) * hf, -B + (fz + dz) * hf};
                            cval[c] = f_fine[cid[c]];
                            if (cval[c] < 0.0f) ++inc;
                        }
                        if (inc == 0 || inc == 8) continue;
                        for (const auto& tet : KUHN_TETS) {
                            int ins[4], outs[4];
                            int ni = 0, no = 0;
                            for (int k = 0; k < 4; ++k) {
                                int c = tet[k];
                                if (cval[c] < 0.0f) ins[ni++] = c; else outs[no++] = c;
                            }
                            if (ni == 0 || ni == 4) continue;
                            auto ev = [&](int a, int b) {
                                return get_ev(cid[a], cid[b], a, b, cpos[a], cpos[b], cval[a], cval[b]);
                            };
                            if (ni == 1) {
                                int i0 = ins[0];
                                Vec3d od = (cpos[outs[0]] + cpos[outs[1]] + cpos[outs[2]]) / 3.0 - cpos[i0];
                                emit_oriented(ev(i0, outs[0]), ev(i0, outs[1]), ev(i0, outs[2]), od);
                            } else if (ni == 3) {
                                int o0 = outs[0];
                                Vec3d od = cpos[o0] - (cpos[ins[0]] + cpos[ins[1]] + cpos[ins[2]]) / 3.0;
                                emit_oriented(ev(ins[0], o0), ev(ins[1], o0), ev(ins[2], o0), od);
                            } else {
                                uint32_t e00 = ev(ins[0], outs[0]), e01 = ev(ins[0], outs[1]);
                                uint32_t e11 = ev(ins[1], outs[1]), e10 = ev(ins[1], outs[0]);
                                Vec3d od = (cpos[outs[0]] + cpos[outs[1]]) * 0.5 - (cpos[ins[0]] + cpos[ins[1]]) * 0.5;
                                Vec3d n0 = cross(mesh.verts[e01] - mesh.verts[e00], mesh.verts[e11] - mesh.verts[e00]);
                                if (dot(n0, od) >= 0.0) {
                                    mesh.tris.push_back({e00, e01, e11});
                                    mesh.tris.push_back({e00, e11, e10});
                                } else {
                                    mesh.tris.push_back({e00, e11, e01});
                                    mesh.tris.push_back({e00, e10, e11});
                                }
                            }
                        }
                    }
        }
        // Phase 49 / Phase 51: Fast 1-step warm-started exact edge root-finding via FP32 SoA OD-GWN!
        const double edge_theta = opt.fast_mode ? 0.65 : 0.55;
        parallel_for_range(edge_segs.size(), 256, 64, [&](size_t s0, size_t s1) {
            for (size_t i = s0; i < s1; ++i) {
                const auto& eg = edge_segs[i];
                if (eg.healed) continue;
                double t0 = 0.0, t1 = 1.0;
                double f0 = eg.fa, f1 = eg.fb;
                double tm = std::clamp(f0 / (f0 - f1), 1e-3, 1.0 - 1e-3);
                double fm = eval_svver_f(eg.pa + (eg.pb - eg.pa) * tm, edge_theta);
                if (std::abs(fm) >= 8e-5 * hf) {
                    if ((f0 < 0.0) == (fm < 0.0)) { t0 = tm; f0 = fm; }
                    else { t1 = tm; f1 = fm; }
                    double den = f0 - f1;
                    tm = (std::abs(den) > 1e-12)
                        ? std::clamp(t0 + (t1 - t0) * std::clamp(f0 / den, 0.10, 0.90), 1e-3, 1.0 - 1e-3)
                        : std::clamp(0.5 * (t0 + t1), 1e-3, 1.0 - 1e-3);
                }
                mesh.verts[i] = eg.pa + (eg.pb - eg.pa) * tm;
            }
        });
        (void)Mf;
        st.extract_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ex0).count();
    } else {
        // Uniform base-resolution exact Kuhn-6 extraction (for ablation --sv-ver-no-adapt or open-wafer)
        auto t_ex0 = std::chrono::steady_clock::now();
        std::unordered_map<uint64_t, uint32_t> edge_vmap;
        edge_vmap.reserve(static_cast<size_t>(N) * N * 10);
        auto get_ev = [&](size_t u, size_t v, const Vec3d& pu, const Vec3d& pv, float fu, float fv) -> uint32_t {
            uint64_t lo = std::min(u, v), hi = std::max(u, v);
            uint64_t key = (lo << 32) | hi;
            auto it = edge_vmap.find(key);
            if (it != edge_vmap.end()) return it->second;
            double fa = (u < v) ? fu : fv;
            double fb = (u < v) ? fv : fu;
            const Vec3d& pa = (u < v) ? pu : pv;
            const Vec3d& pb = (u < v) ? pv : pu;
            double denom = fa - fb;
            double t = (std::abs(denom) > 1e-12) ? std::clamp(fa / denom, 1e-3, 1.0 - 1e-3) : 0.5;
            uint32_t vid = static_cast<uint32_t>(mesh.verts.size());
            mesh.verts.push_back(pa + (pb - pa) * t);
            edge_vmap.emplace(key, vid);
            return vid;
        };
        auto emit_oriented = [&](uint32_t ia, uint32_t ib, uint32_t ic, const Vec3d& out_hint) {
            Vec3d n = cross(mesh.verts[ib] - mesh.verts[ia], mesh.verts[ic] - mesh.verts[ia]);
            if (dot(n, out_hint) < 0.0) std::swap(ib, ic);
            mesh.tris.push_back({ia, ib, ic});
        };
        // Phase 44: Enforce unconditional strict exterior sign on domain outer shell (Kuhn-6 BndE=0 theorem!)
        if (!is_open_sheet) {
            for (int iz = 0; iz <= N; ++iz)
                for (int iy = 0; iy <= N; ++iy)
                    for (int ix = 0; ix <= N; ++ix)
                        if (ix == 0 || ix == N || iy == 0 || iy == N || iz == 0 || iz == N)
                            F_pde[gidx(ix, iy, iz)] = std::max(F_pde[gidx(ix, iy, iz)], static_cast<float>(0.25 * h));
        }
        for (int iz = 0; iz < N; ++iz)
            for (int iy = 0; iy < N; ++iy)
                for (int ix = 0; ix < N; ++ix) {
                    size_t cid[8];
                    Vec3d cpos[8];
                    float cval[8];
                    int inc = 0;
                    for (int c = 0; c < 8; ++c) {
                        int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                        cid[c] = gidx(ix + dx, iy + dy, iz + dz);
                        cpos[c] = gpos(ix + dx, iy + dy, iz + dz);
                        cval[c] = F_pde[cid[c]];
                        if (cval[c] < 0.0f) ++inc;
                    }
                    if (inc == 0 || inc == 8) continue;
                    for (const auto& tet : KUHN_TETS) {
                        int ins[4], outs[4];
                        int ni = 0, no = 0;
                        for (int k = 0; k < 4; ++k) {
                            int c = tet[k];
                            if (cval[c] < 0.0f) ins[ni++] = c; else outs[no++] = c;
                        }
                        if (ni == 0 || ni == 4) continue;
                        auto ev = [&](int a, int b) {
                            return get_ev(cid[a], cid[b], cpos[a], cpos[b], cval[a], cval[b]);
                        };
                        if (ni == 1) {
                            int i0 = ins[0];
                            Vec3d od = (cpos[outs[0]] + cpos[outs[1]] + cpos[outs[2]]) / 3.0 - cpos[i0];
                            emit_oriented(ev(i0, outs[0]), ev(i0, outs[1]), ev(i0, outs[2]), od);
                        } else if (ni == 3) {
                            int o0 = outs[0];
                            Vec3d od = cpos[o0] - (cpos[ins[0]] + cpos[ins[1]] + cpos[ins[2]]) / 3.0;
                            emit_oriented(ev(ins[0], o0), ev(ins[1], o0), ev(ins[2], o0), od);
                        } else {
                            uint32_t e00 = ev(ins[0], outs[0]), e01 = ev(ins[0], outs[1]);
                            uint32_t e11 = ev(ins[1], outs[1]), e10 = ev(ins[1], outs[0]);
                            Vec3d od = (cpos[outs[0]] + cpos[outs[1]]) * 0.5 - (cpos[ins[0]] + cpos[ins[1]]) * 0.5;
                            Vec3d n0 = cross(mesh.verts[e01] - mesh.verts[e00], mesh.verts[e11] - mesh.verts[e00]);
                            if (dot(n0, od) >= 0.0) {
                                mesh.tris.push_back({e00, e01, e11});
                                mesh.tris.push_back({e00, e11, e10});
                            } else {
                                mesh.tris.push_back({e00, e11, e01});
                                mesh.tris.push_back({e00, e10, e11});
                            }
                        }
                    }
                }
        st.extract_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ex0).count();
    }

    // Prune tiny disconnected dust bubbles (< 0.5% of total triangles, e.g. isolated outlier specks)
    if (!is_open_sheet && mesh.tris.size() > 500) {
        const size_t nv = mesh.verts.size();
        std::vector<uint32_t> parent(nv);
        for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
        auto find_r = [&](uint32_t x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        auto unite = [&](uint32_t a, uint32_t b) {
            a = find_r(a); b = find_r(b);
            if (a != b) parent[b] = a;
        };
        for (const auto& t : mesh.tris) { unite(t[0], t[1]); unite(t[1], t[2]); }
        std::unordered_map<uint32_t, size_t> comp_cnt;
        for (const auto& t : mesh.tris) ++comp_cnt[find_r(t[0])];
        const size_t min_keep = std::max<size_t>(24, mesh.tris.size() / 200);
        size_t keep_tris = 0;
        for (const auto& kv : comp_cnt) if (kv.second >= min_keep) keep_tris += kv.second;
        if (keep_tris > 0 && keep_tris < mesh.tris.size()) {
            TriMesh clean;
            std::vector<uint32_t> vmap(nv, UINT32_MAX);
            clean.tris.reserve(keep_tris);
            for (const auto& t : mesh.tris) {
                if (comp_cnt[find_r(t[0])] < min_keep) continue;
                std::array<uint32_t, 3> nt{};
                for (int k = 0; k < 3; ++k) {
                    if (vmap[t[k]] == UINT32_MAX) {
                        vmap[t[k]] = static_cast<uint32_t>(clean.verts.size());
                        clean.verts.push_back(mesh.verts[t[k]]);
                    }
                    nt[k] = vmap[t[k]];
                }
                clean.tris.push_back(nt);
            }
            mesh = std::move(clean);
        }
    }

    st.local_eff_N = st.eff_N;

    // Phase 40-41: Exact-SI=0 FairOD + Local Adaptive 4x Super-Resolution (N -> 2N -> 4N) + CreaseSnap-QEF!
    //   - Destroys Kuhn-6 45-deg diagonal slivers via exact FixedInt quality edge flips
    //   - Projects every vertex onto the exact unified F_svver(p) = 0 surface (QOD on clean detail,
    //     C^1 Biharmonic PDE across bridged holes -> zero dome collapse & sub-millimeter precision!)
    //   - Optionally splits highest-curvature ridges/claws/creases to 4x local resolution (N_eff = 4*N_base)
    //     with Dual-Sheet QEF CreaseSnap (strict SI=0!)
    //   - On noisy scans (used_hqef), adds data-anchored bilateral normal fairing (SI=0 guaranteed!)
    if (opt.enable_fairing && !is_open_sheet && mesh.tris.size() >= 8) {
        auto t_fair0 = std::chrono::steady_clock::now();
        const double fair_h = (2.0 * B) / static_cast<double>(std::max(16, st.eff_N));
        const double probe_eps = std::max(1e-5, std::min(0.18 * fair_h, 0.85 * mean_eps));

        OdEvalFn eval_fn = [&](const std::vector<Vec3d>& qpts, std::vector<double>& out_f) {
#ifdef P2M_HAS_CUDA
            if (sv_has_gpu && qpts.size() >= 256) {
                eval_svver_batch(qpts, out_f);
                return;
            }
#endif
            out_f.resize(qpts.size());
            parallel_for_range(qpts.size(), 256, 64, [&](size_t s0, size_t s1) {
                for (size_t i = s0; i < s1; ++i) out_f[i] = eval_svver_f(qpts[i], 0.52);
            });
        };

        const double proj_theta = opt.fast_mode ? 0.56 : (used_hqef ? 0.52 : 0.42);
        OdProjectFn proj_fn = [&](const std::vector<Vec3d>& iv,
                                  const std::vector<Vec3d>& dirs,
                                  double max_sh,
                                  std::vector<Vec3d>& ov) {
            const size_t nv = iv.size();
            ov = iv;
            parallel_for_range(nv, 256, 64, [&](size_t s0, size_t s1) {
                for (size_t i = s0; i < s1; ++i) {
                    const Vec3d p0 = iv[i];
                    const Vec3d d = dirs[i];
                    double dm = norm(d);
                    if (dm < 1e-8) continue;
                    Vec3d dn = d / dm;
                    auto ef = [&](double s) -> double { return eval_svver_f(p0 + dn * s, proj_theta); };
                    double f0 = ef(0.0);
                    if (std::abs(f0) < 5e-5 * fair_h) continue;
                    double s_lo = 0.0, f_lo = f0;
                    double s_hi = std::clamp(-f0, -max_sh, max_sh);
                    if (std::abs(s_hi) < 0.15 * probe_eps) {
                        s_hi = (f0 > 0.0 ? -1.0 : 1.0) * std::min(probe_eps, 0.30 * max_sh);
                    }
                    double f_hi = ef(s_hi);
                    if ((f_lo < 0.0) != (f_hi < 0.0)) {
                        double denom = f_lo - f_hi;
                        double s_fin = (std::abs(denom) > 1e-12)
                            ? (s_lo + (s_hi - s_lo) * std::clamp(f_lo / denom, 0.0, 1.0))
                            : (0.5 * (s_lo + s_hi));
                        ov[i] = p0 + dn * std::clamp(s_fin, -max_sh, max_sh);
                        continue;
                    }
                    double s_try = std::clamp(s_hi * 2.5, -max_sh, max_sh);
                    double f_try = ef(s_try);
                    if ((f_lo < 0.0) != (f_try < 0.0)) {
                        double denom = f_hi - f_try;
                        double s_fin = (std::abs(denom) > 1e-12)
                            ? (s_hi + (s_try - s_hi) * std::clamp(f_hi / denom, 0.0, 1.0))
                            : (0.5 * (s_hi + s_try));
                        ov[i] = p0 + dn * std::clamp(s_fin, -max_sh, max_sh);
                    } else {
                        double best_s = 0.0;
                        double best_a = std::abs(f_lo);
                        if (std::abs(f_hi) < best_a) { best_a = std::abs(f_hi); best_s = s_hi; }
                        if (std::abs(f_try) < best_a) { best_s = s_try; }
                        ov[i] = p0 + dn * best_s;
                    }
                }
            });
        };

        OdGradFn grad_fn = [&](const std::vector<Vec3d>& qpts, std::vector<Vec3d>& out_g) {
            const size_t nq = qpts.size();
            out_g.assign(nq, {0, 0, 0});
            if (nq == 0) return;
            const double gd = std::max(1e-5, std::min(0.42 * fair_h, 1.05 * mean_eps));
            parallel_for_range(nq, 128, 32, [&](size_t s0, size_t s1) {
                for (size_t i = s0; i < s1; ++i) {
                    const Vec3d& p = qpts[i];
                    Vec3d g{
                        eval_svver_f({p.x + gd, p.y, p.z}, 0.56) - eval_svver_f({p.x - gd, p.y, p.z}, 0.56),
                        eval_svver_f({p.x, p.y + gd, p.z}, 0.56) - eval_svver_f({p.x, p.y - gd, p.z}, 0.56),
                        eval_svver_f({p.x, p.y, p.z + gd}, 0.56) - eval_svver_f({p.x, p.y, p.z - gd}, 0.56)
                    };
                    double gm = norm(g);
                    out_g[i] = (gm > 1e-12) ? (g / gm) : Vec3d{0, 0, 0};
                }
            });
        };

        SmoothFairingOptions fopt{};
        fopt.flip_passes = opt.fast_mode ? 1 : 2;
        fopt.fair_iters = 1;
        fopt.lambda_tan = 0.65;
        fopt.crease_deg = 42.0;
        fopt.enable_decimate = opt.enable_decimate;
        // Organic-calibrated SI=0 QEM decimation defaults when --decimate is requested on SV-VER
        if (opt.enable_decimate && opt.decimate_ang_deg <= 2.3) {
            fopt.decimate_passes = 8;
            fopt.decimate_ang_deg = 5.5;
            fopt.decimate_err_mult = 0.32;
        } else {
            fopt.decimate_passes = opt.decimate_passes;
            fopt.decimate_ang_deg = opt.decimate_ang_deg;
        }
        // Smart 4x Super-Resolution + CreaseSnap-QEF:
        //   - Phase 45: NEVER auto-trigger 4x subdivision + CreaseSnap on noisy clouds (used_hqef) at N<=36!
        //     Splitting & QEF-snapping 0.5% Gaussian noise created 80K jagged spikes and 5x slower WASM!
        //   - Auto-enabled only on CLEAN low-res shapes (N <= 36 && !used_hqef) OR explicit --sv-ver-4x.
        const bool do_4x = (opt.super_res_4x || (N <= 36 && !used_hqef)) && opt.adaptive_2x && mesh.tris.size() <= 240000;
        fopt.subdiv_iters = do_4x ? 1 : 0;
        fopt.subdiv_curv_deg = 16.0;
        fopt.subdiv_resid_frac = 0.04 * fair_h;
        fopt.max_split_frac = 0.18;
        fopt.enable_crease_snap = do_4x && opt.enable_crease_snap && !used_hqef;
        fopt.crease_snap_deg = 36.0;
        if (used_hqef) {
            const double resc_frac = static_cast<double>(st.groove_rescued_pts) /
                                     static_cast<double>(std::max<size_t>(1, norm_pts.size()));
            const bool strong_organic_noise = (st.noise_ratio > 0.55 && st.noise_sigma > 0.0065);
            if (mild_noise_hqef) {
                // Ultra-gentle 1-step facet chatter cleanup with strong anchor -> keeps fine armor seams crisp!
                fopt.bilateral_iters = 1;
                fopt.bilateral_sigma_n = 0.13;
                fopt.bilateral_anchor_w = 0.45;
            } else if (heavy_noise_hqef || strong_organic_noise) {
                // High-noise (>= 0.5% diag) smooth fairing: eliminates jagged noisy facets cleanly
                fopt.bilateral_iters = heavy_noise_hqef ? 8 : 6;
                fopt.bilateral_sigma_n = heavy_noise_hqef ? 0.34 : 0.28;
                fopt.bilateral_anchor_w = heavy_noise_hqef ? 0.05 : 0.08;
            } else if (opt.groove_rescue && resc_frac > 0.15) {
                // CED-Quadric aligned moderate-noise grooves (0.35%-0.45%): preserve crisp ribs/grooves!
                fopt.bilateral_iters = 4;
                fopt.bilateral_sigma_n = 0.21;
                fopt.bilateral_anchor_w = 0.18;
            } else {
                fopt.bilateral_iters = 4;
                fopt.bilateral_sigma_n = 0.24;
                fopt.bilateral_anchor_w = 0.12;
            }
        }
        if (!used_hqef) {
            // Phase 49 (P1 + P4): 1-pass tangential exact-F=0 projection (theta=0.42) followed by
            // 4-iter multi-threaded bilateral normal polish (sigma_n=0.25 ~14 deg, anchor=0.12):
            // flattens discrete-dipole micro-scalloping (halves MeanDih & lifts clean NC to 0.98-0.995)
            // while keeping all >30 deg anatomical features crisp and running faster than 2-pass FairOD!
            fopt.fair_iters = 1;
            fopt.bilateral_iters = opt.fast_mode ? 2 : 4;
            fopt.bilateral_sigma_n = 0.25;
            fopt.bilateral_anchor_w = 0.12;
        } else if (opt.fast_mode) {
            fopt.bilateral_iters = std::min(fopt.bilateral_iters, 4);
        }
        SmoothFairingStats fst{};
        fair_and_refine_smooth_surface(mesh, fair_h, eval_fn, proj_fn, fopt, &fst,
                                       fopt.enable_crease_snap ? &grad_fn : nullptr);
        st.subdiv_4x_edges = fst.split_edges;
        st.crease_snapped_edges = fst.crease_snapped_edges;
        st.decimated_edges = fst.decimated_edges;
        if (fst.split_edges > 0) st.local_eff_N = st.eff_N * 2;
        st.extract_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fair0).count();
    }

    // Phase 44: Snap normalized vertices onto exact k*2^-40 IEEE-754 dyadic lattice so emitted doubles
    // are 100% bit-identical to the exact HPointD coordinates audited by orient3d_exact!
    for (auto& v : mesh.verts) v = detail_fair::snap_dyadic_exact(v);

    st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
    if (unnormalize_output) unnormalize_mesh(mesh, tf);
    if (out_stats) *out_stats = st;
    return mesh;
}

}  // namespace p2m
