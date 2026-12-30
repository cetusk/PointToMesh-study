// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Phase 37: Viscous Envelope Reconstruction & Interactive SI=0 Paste-Sculpting Engine.
//
// Physical / Mathematical Model:
//   Treats point-cloud surface generation & editing as macroscopic manipulation of a
//   high-viscosity, deformable adhesive paste resting on the outer point-cloud envelope:
//     1. Exact 3D Euclidean Distance Transform (Felzenszwalb-Huttenlocher O(M^3)) +
//        sub-voxel point-cloud distance D(x) + Exterior-In Rolling-Ball Barrier:
//        High viscosity prevents the paste from falling into interior voids or gaps
//        narrower than 2 * R_visc while clinging cleanly to the outer envelope.
//     2. Dual-Field Core:
//          - F_tight(x): high-detail calibrated OD-GWN (or tight open-sheet film) anchored
//                        to the raw point cloud P_0.
//          - F_env(x):   exterior-in viscous rolling-ball + surface-tension envelope.
//          - F(x):       live deformable paste implicit field (auto-coated or blank canvas).
//     3. 5 Macro External Brushes (local bbox updates + exact Kuhn-6 SI=0 re-extraction):
//          - Coat  (0): Paint/adhere viscous paste onto the point-cloud envelope ("塗り絵").
//          - Add   (1): Deposit paste mass + harmonic surface-tension hole bridging ("穴埋め").
//          - Smooth(2): Volume-preserving Taubin curvature smoothing ("慣らす").
//          - Thin  (3): Lower local viscosity toward raw F_tight(x) to reveal crisp
//                       underlying point-cloud relief without carving holes ("薄くして凹凸を出す").
//          - Peel  (4): Retract/erase excess paste cleanly ("剥がす・削る").
//     4. Generation-stamped 7-direction Kuhn-6 extraction with strict positive outer shell
//        guarantees SI = 0, BndE = 0, NME = 0, Deg = 0 after every single stroke.
#pragma once

#include "exact_plane.hpp"
#include "harmonic_dwg.hpp"
#include "io_pointcloud.hpp"
#include "mc_baseline.hpp"
#include "mesh.hpp"
#include "morton_treecode.hpp"
#include "parallel_for.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

namespace p2m {

enum class PasteBrushOp : uint8_t {
    Coat = 0,    // Paint viscous paste adhering to the point-cloud envelope
    Add = 1,     // Deposit paste + harmonic tension bridging across holes
    Smooth = 2,  // Volume-preserving Taubin smoothing ("慣らす")
    Thin = 3,    // Thin excess paste back toward raw point-cloud relief ("薄くする")
    Peel = 4     // Retract / erase paste ("剥がす・削る")
};

inline const char* paste_brush_op_name(PasteBrushOp op) noexcept {
    switch (op) {
        case PasteBrushOp::Coat:   return "coat";
        case PasteBrushOp::Add:    return "add";
        case PasteBrushOp::Smooth: return "smooth";
        case PasteBrushOp::Thin:   return "thin";
        case PasteBrushOp::Peel:   return "peel";
    }
    return "coat";
}

inline bool parse_paste_brush_op(const std::string& name, PasteBrushOp& out) noexcept {
    if (name == "coat" || name == "paint") { out = PasteBrushOp::Coat; return true; }
    if (name == "add" || name == "fill" || name == "bridge") { out = PasteBrushOp::Add; return true; }
    if (name == "smooth" || name == "level") { out = PasteBrushOp::Smooth; return true; }
    if (name == "thin" || name == "reveal" || name == "relief") { out = PasteBrushOp::Thin; return true; }
    if (name == "peel" || name == "erase" || name == "carve") { out = PasteBrushOp::Peel; return true; }
    return false;
}

struct PasteStroke {
    PasteBrushOp op = PasteBrushOp::Coat;
    Vec3d center{0.0, 0.0, 0.0};  // Normalized coordinates in [-1, 1]^3
    double radius = 0.16;         // Normalized brush radius
    double strength = 0.65;       // [0.05, 1.0]
    double viscosity = 0.50;      // [0.0, 1.0] (used by Coat & Add)
};

struct ViscousEnvelopeOptions {
    int grid_res = 48;            // N: N^3 cells over [-1, 1]^3
    double domain_half = 1.0;     // B = 1.0
    double target_half = 0.72;    // Normalize cloud into [-0.72, 0.72]^3 (0.28 exterior margin!)
    double viscosity = 0.45;      // Global viscosity in [0.0, 1.0]
    bool blank_canvas = false;    // Start with empty paste canvas for painting from scratch
    bool force_open_sheet = false;// Force thin-sheet gel coat mode
    int dwg_iters = 10;           // Fast fine DWG iterations for F_tight
};

struct ViscousEnvelopeInitStats {
    double total_ms = 0.0;
    double tight_ms = 0.0;
    double envelope_ms = 0.0;
    double extract_ms = 0.0;
    double point_spacing = 0.0;
    double bridge_radius = 0.0;
    bool detected_open_sheet = false;
    size_t solid_voxels = 0;
};

struct ViscousStrokeStats {
    double edit_ms = 0.0;
    double extract_ms = 0.0;
    size_t modified_voxels = 0;
};

struct ViscousRaycastHit {
    bool hit = false;
    bool hit_paste = false;  // true if hit live paste surface, false if hit bare point-cloud envelope
    Vec3d pos{0.0, 0.0, 0.0};
    Vec3d normal{0.0, 1.0, 0.0};
    double t = 0.0;
};

struct AutoPaintStep {
    PasteStroke stroke{};
    uint8_t phase = 0;  // 1=Coat, 2=HoleBridge, 3=NoiseSmooth, 4=ReliefThin
    Vec3d normal{0.0, 1.0, 0.0};
};

struct AutoPaintPlan {
    std::vector<AutoPaintStep> steps;
    double plan_ms = 0.0;
    double global_noise_score = 0.0;
    int detected_holes = 0;
    int detected_noisy_patches = 0;
    int detected_relief_patches = 0;
    bool from_blank = false;
};

namespace detail {

// Exact 1D Felzenszwalb-Huttenlocher squared Euclidean distance transform.
// Computes out[q] = min_p (f[p] + (q - p)^2) in strict O(n) time.
inline void edt_1d_sq(const float* f, float* out, int n,
                      std::vector<int>& v, std::vector<float>& z) {
    constexpr float INF = 1e20f;
    v.resize(static_cast<size_t>(n));
    z.resize(static_cast<size_t>(n) + 1);
    int k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (int q = 1; q < n; ++q) {
        if (f[q] >= INF * 0.5f) continue;
        while (true) {
            int p = v[static_cast<size_t>(k)];
            if (f[p] >= INF * 0.5f) {
                v[static_cast<size_t>(k)] = q;
                break;
            }
            float s = ((f[q] + static_cast<float>(q * q)) - (f[p] + static_cast<float>(p * p)))
                      / static_cast<float>(2 * (q - p));
            if (s <= z[static_cast<size_t>(k)]) {
                --k;
                if (k < 0) {
                    k = 0;
                    v[0] = q;
                    z[0] = -INF;
                    z[1] = INF;
                    break;
                }
            } else {
                ++k;
                v[static_cast<size_t>(k)] = q;
                z[static_cast<size_t>(k)] = s;
                z[static_cast<size_t>(k + 1)] = INF;
                break;
            }
        }
    }
    int kk = 0;
    for (int q = 0; q < n; ++q) {
        while (z[static_cast<size_t>(kk + 1)] < static_cast<float>(q)) ++kk;
        int p = v[static_cast<size_t>(kk)];
        if (f[p] >= INF * 0.5f) {
            out[q] = INF;
        } else {
            float d = static_cast<float>(q - p);
            out[q] = d * d + f[p];
        }
    }
}

// Exact 3D Euclidean Distance Transform on an M x M x M grid with spacing h.
// Input: `dist_sq` initialized to 0.0 at seeds and >= 1e19 elsewhere (in grid-unit^2).
// Output: `out_dist` in metric world/normalized units (multiplied by h).
inline void edt_3d_metric(const std::vector<float>& init_sq, int M, double h,
                          std::vector<float>& out_dist) {
    const size_t M2 = static_cast<size_t>(M) * M;
    const size_t total = M2 * M;
    std::vector<float> tmp1(total, 1e20f);
    std::vector<float> tmp2(total, 1e20f);

    // Pass 1: X axis (parallelized deterministically across z-slices)
    parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t z0, size_t z1) {
        std::vector<int> v;
        std::vector<float> z;
        for (size_t iz = z0; iz < z1; ++iz) {
            for (int iy = 0; iy < M; ++iy) {
                size_t off = iz * M2 + static_cast<size_t>(iy) * M;
                edt_1d_sq(&init_sq[off], &tmp1[off], M, v, z);
            }
        }
    });

    // Pass 2: Y axis
    parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t z0, size_t z1) {
        std::vector<float> col_in(static_cast<size_t>(M));
        std::vector<float> col_out(static_cast<size_t>(M));
        std::vector<int> v;
        std::vector<float> z;
        for (size_t iz = z0; iz < z1; ++iz) {
            for (int ix = 0; ix < M; ++ix) {
                for (int iy = 0; iy < M; ++iy) {
                    col_in[static_cast<size_t>(iy)] = tmp1[iz * M2 + static_cast<size_t>(iy) * M + ix];
                }
                edt_1d_sq(col_in.data(), col_out.data(), M, v, z);
                for (int iy = 0; iy < M; ++iy) {
                    tmp2[iz * M2 + static_cast<size_t>(iy) * M + ix] = col_out[static_cast<size_t>(iy)];
                }
            }
        }
    });

    // Pass 3: Z axis + sqrt * h
    out_dist.resize(total);
    parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t y0, size_t y1) {
        std::vector<float> col_in(static_cast<size_t>(M));
        std::vector<float> col_out(static_cast<size_t>(M));
        std::vector<int> v;
        std::vector<float> z;
        const float hf = static_cast<float>(h);
        for (size_t iy = y0; iy < y1; ++iy) {
            for (int ix = 0; ix < M; ++ix) {
                for (int iz = 0; iz < M; ++iz) {
                    col_in[static_cast<size_t>(iz)] = tmp2[static_cast<size_t>(iz) * M2 + iy * M + ix];
                }
                edt_1d_sq(col_in.data(), col_out.data(), M, v, z);
                for (int iz = 0; iz < M; ++iz) {
                    float d2 = std::max(0.0f, col_out[static_cast<size_t>(iz)]);
                    out_dist[static_cast<size_t>(iz) * M2 + iy * M + ix] = std::sqrt(d2) * hf;
                }
            }
        }
    });
}

// Smooth polynomial minimum (C^1 smooth union of two signed fields)
inline float smooth_min_poly(float a, float b, float k) noexcept {
    if (k <= 1e-6f) return std::min(a, b);
    float h = std::max(k - std::abs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}

// Smooth cubic Wendland-like falloff on [0, 1]: 1 at 0, 0 at 1, zero derivative at both ends
inline float smooth_brush_weight(float r_norm) noexcept {
    if (r_norm >= 1.0f) return 0.0f;
    if (r_norm <= 0.0f) return 1.0f;
    float t = 1.0f - r_norm;
    return t * t * (1.0f + 2.0f * r_norm);
}

// Volume-preserving Taubin (lambda / mu) smoothing over a bounding box [x0..x1] x [y0..y1] x [z0..z1].
// Optional radial brush weight when brush_r > 0.
inline void taubin_smooth_field_box(std::vector<float>& f, int M, double B, double h,
                                    int x0, int x1, int y0, int y1, int z0, int z1,
                                    int iters, float lambda_w, float mu_w,
                                    bool use_brush, const Vec3d& bc, double br, float strength) {
    if (iters <= 0) return;
    x0 = std::max(1, x0); x1 = std::min(M - 2, x1);
    y0 = std::max(1, y0); y1 = std::min(M - 2, y1);
    z0 = std::max(1, z0); z1 = std::min(M - 2, z1);
    if (x0 > x1 || y0 > y1 || z0 > z1) return;

    const int sx = x1 - x0 + 1;
    const int sy = y1 - y0 + 1;
    const int sz = z1 - z0 + 1;
    const size_t M2 = static_cast<size_t>(M) * M;
    std::vector<float> buf(static_cast<size_t>(sx) * sy * sz);

    auto gidx = [M, M2](int ix, int iy, int iz) noexcept -> size_t {
        return static_cast<size_t>(iz) * M2 + static_cast<size_t>(iy) * M + ix;
    };
    auto bidx = [sx, sy](int lx, int ly, int lz) noexcept -> size_t {
        return (static_cast<size_t>(lz) * sy + ly) * sx + lx;
    };

    const float inv_br = (use_brush && br > 1e-9) ? static_cast<float>(1.0 / br) : 0.0f;

    auto pass = [&](float w_step) {
        for (int iz = z0; iz <= z1; ++iz) {
            double pz = -B + iz * h;
            for (int iy = y0; iy <= y1; ++iy) {
                double py = -B + iy * h;
                for (int ix = x0; ix <= x1; ++ix) {
                    size_t id = gidx(ix, iy, iz);
                    float c = f[id];
                    float w = strength;
                    if (use_brush) {
                        double px = -B + ix * h;
                        float r = static_cast<float>(std::sqrt(
                            (px - bc.x) * (px - bc.x) +
                            (py - bc.y) * (py - bc.y) +
                            (pz - bc.z) * (pz - bc.z))) * inv_br;
                        w *= smooth_brush_weight(r);
                    }
                    if (w <= 1e-5f) {
                        buf[bidx(ix - x0, iy - y0, iz - z0)] = c;
                        continue;
                    }
                    float avg = (f[id - 1] + f[id + 1] +
                                 f[id - M] + f[id + M] +
                                 f[id - M2] + f[id + M2]) * (1.0f / 6.0f);
                    buf[bidx(ix - x0, iy - y0, iz - z0)] = c + (w_step * w) * (avg - c);
                }
            }
        }
        for (int iz = z0; iz <= z1; ++iz) {
            for (int iy = y0; iy <= y1; ++iy) {
                for (int ix = x0; ix <= x1; ++ix) {
                    f[gidx(ix, iy, iz)] = buf[bidx(ix - x0, iy - y0, iz - z0)];
                }
            }
        }
    };

    for (int it = 0; it < iters; ++it) {
        pass(lambda_w);
        if (mu_w != 0.0f) pass(mu_w);
    }
}

}  // namespace detail

// Persistent Viscous Envelope & Interactive Paste-Sculpting Session.
// Holds immutable raw point-cloud reference fields (D, F_tight, F_env) alongside
// the live deformable paste field F(x), Undo/Redo delta patches, stroke recipe log,
// and generation-stamped zero-hash Kuhn-6 extraction buffers.
class ViscousEnvelopeSession {
public:
    struct UndoPatch {
        std::vector<uint32_t> indices;
        std::vector<float> old_vals;
        std::vector<float> new_vals;
        bool has_stroke = false;
        PasteStroke stroke{};
    };

    int N = 48;
    int M = 49;  // N + 1
    double B = 1.0;
    double h = 2.0 / 48.0;
    NormTransform tf{};
    ViscousEnvelopeOptions opts{};
    ViscousEnvelopeInitStats init_stats{};

    // Normalized point cloud + immutable reference fields
    std::vector<Vec3d> norm_pts;
    std::vector<float> dist_pts;   // Exact/sub-voxel unsigned distance D(x) to P_0
    std::vector<float> f_tight;    // High-detail tight signed field anchored to P_0
    std::vector<float> f_env;      // Exterior-in rolling-ball viscous envelope field

    // Live deformable viscous paste implicit field F(x) (negative = inside paste, positive = outside)
    std::vector<float> f_live;

    // Stroke history & Undo/Redo stacks
    std::vector<PasteStroke> recipe_strokes;
    std::vector<UndoPatch> undo_stack;
    std::vector<UndoPatch> redo_stack;

    bool initialized = false;

    size_t gidx(int ix, int iy, int iz) const noexcept {
        return (static_cast<size_t>(iz) * M + iy) * M + ix;
    }

    Vec3d gpos(int ix, int iy, int iz) const noexcept {
        return {-B + ix * h, -B + iy * h, -B + iz * h};
    }

    // Trilinear sample of any M^3 scalar field at normalized p in [-B, B]^3
    float sample_field(const std::vector<float>& fld, const Vec3d& p) const noexcept {
        double fx = (p.x + B) / h;
        double fy = (p.y + B) / h;
        double fz = (p.z + B) / h;
        int ix = std::clamp(static_cast<int>(std::floor(fx)), 0, N - 1);
        int iy = std::clamp(static_cast<int>(std::floor(fy)), 0, N - 1);
        int iz = std::clamp(static_cast<int>(std::floor(fz)), 0, N - 1);
        double tx = std::clamp(fx - ix, 0.0, 1.0);
        double ty = std::clamp(fy - iy, 0.0, 1.0);
        double tz = std::clamp(fz - iz, 0.0, 1.0);
        auto at = [&](int dx, int dy, int dz) -> double {
            return static_cast<double>(fld[gidx(ix + dx, iy + dy, iz + dz)]);
        };
        double c00 = at(0, 0, 0) * (1.0 - tx) + at(1, 0, 0) * tx;
        double c10 = at(0, 1, 0) * (1.0 - tx) + at(1, 1, 0) * tx;
        double c01 = at(0, 0, 1) * (1.0 - tx) + at(1, 0, 1) * tx;
        double c11 = at(0, 1, 1) * (1.0 - tx) + at(1, 1, 1) * tx;
        double c0 = c00 * (1.0 - ty) + c10 * ty;
        double c1 = c01 * (1.0 - ty) + c11 * ty;
        return static_cast<float>(c0 * (1.0 - tz) + c1 * tz);
    }

    Vec3d sample_grad(const std::vector<float>& fld, const Vec3d& p) const noexcept {
        const double d = 0.5 * h;
        double gx = sample_field(fld, {p.x + d, p.y, p.z}) - sample_field(fld, {p.x - d, p.y, p.z});
        double gy = sample_field(fld, {p.x, p.y + d, p.z}) - sample_field(fld, {p.x, p.y - d, p.z});
        double gz = sample_field(fld, {p.x, p.y, p.z + d}) - sample_field(fld, {p.x, p.y, p.z - d});
        Vec3d g{gx, gy, gz};
        double l = norm(g);
        return (l > 1e-12) ? (g / l) : Vec3d{0.0, 1.0, 0.0};
    }

    // Initialize session from raw world-space point cloud.
    // Precomputes D(x), F_tight(x), F_env(x), and initial F_live(x).
    bool initialize(const std::vector<Vec3d>& world_pts, const ViscousEnvelopeOptions& in_opts) {
        auto t0 = std::chrono::steady_clock::now();
        if (world_pts.size() < 4) return false;

        opts = in_opts;
        N = std::clamp(in_opts.grid_res, 16, 128);
        M = N + 1;
        B = std::max(0.1, in_opts.domain_half);
        h = (2.0 * B) / static_cast<double>(N);
        opts.viscosity = std::clamp(in_opts.viscosity, 0.0, 1.0);
        opts.target_half = std::clamp(in_opts.target_half, 0.50, 0.80);

        norm_pts = world_pts;
        tf = normalize_point_cloud(norm_pts, opts.target_half);

        const size_t total = static_cast<size_t>(M) * M * M;
        recipe_strokes.clear();
        undo_stack.clear();
        redo_stack.clear();
        init_stats = ViscousEnvelopeInitStats{};

        // 1. Build MortonTreecode & estimate local spacing + fast sub-voxel unsigned distance D(x)
        auto tt0 = std::chrono::steady_clock::now();
        MortonTreecode tree;
        tree.build(norm_pts, 16, 12);
        tree.estimate_areas_and_eps(8, 1.05);

        std::vector<double> eps_copy = tree.eps;
        double med_eps = h;
        if (!eps_copy.empty()) {
            std::nth_element(eps_copy.begin(),
                             eps_copy.begin() + static_cast<std::ptrdiff_t>(eps_copy.size() / 2),
                             eps_copy.end());
            med_eps = std::max(eps_copy[eps_copy.size() / 2], 1e-4);
        }
        init_stats.point_spacing = med_eps;

        // Seed exact voxel grid & bucket points per cell for sub-voxel near-field refinement
        std::vector<float> seed_sq(total, 1e20f);
        std::vector<uint32_t> cell_head(static_cast<size_t>(N) * N * N, UINT32_MAX);
        std::vector<uint32_t> pt_next(norm_pts.size(), UINT32_MAX);

        auto cidx = [&](int ix, int iy, int iz) noexcept -> size_t {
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

        // Exact global 3D EDT in O(M^3)
        detail::edt_3d_metric(seed_sq, M, h, dist_pts);

        // Sub-voxel exact refinement of D(x) within 2.5*h of any point!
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
                        for (int cz = cz0; cz <= cz1; ++cz) {
                            for (int cy = cy0; cy <= cy1; ++cy) {
                                for (int cx = cx0; cx <= cx1; ++cx) {
                                    uint32_t pi = cell_head[cidx(cx, cy, cz)];
                                    while (pi != UINT32_MAX) {
                                        Vec3d d = norm_pts[pi] - gp;
                                        double d2 = dot(d, d);
                                        if (d2 < best_d2) {
                                            best_d2 = d2;
                                            found = true;
                                        }
                                        pi = pt_next[pi];
                                    }
                                }
                            }
                        }
                        if (found) dist_pts[id] = static_cast<float>(std::sqrt(best_d2));
                    }
                }
            }
        });

        // 2. Compute High-Detail Raw Tight Field F_tight(x) via fast OD-GWN + Balloon Open-Sheet Check
        f_tight.assign(total, 1.0f);
        bool is_open_sheet = opts.force_open_sheet;
        if (!is_open_sheet) {
            std::vector<Vec3d> nrm(tree.points.size());
            std::vector<Vec3d> prev_sn;
            std::vector<int32_t> prev_f2s;
            for (int d : {2, 3}) {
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

            // Patch-DWG orientation sync (essential for multi-limb shapes like Armadillo & Dragon!)
            auto patches = build_tangent_patches(tree, 14, 0.84, 0.35, 0.42, 16, true);
            std::vector<Vec3d> synced_n;
            vote_patch_signs(patches, nrm, synced_n, 16);
            nrm.swap(synced_n);
            fix_parallel_slab_patches(tree, patches, nrm);
            double w_iso = run_dwg_jacobi_cpu(tree, nrm, std::clamp(opts.dwg_iters, 6, 16), 0.5, 0.25, false, 0.0);
            bilateral_filter_normals(tree, nrm, 3, 14, patches.noise_adapted ? 22.0 : 14.0);
            tree.update_moments(nrm);

            // Calibrate w_iso under tight OD-GWN (disk_alpha = 1.65 for crisp underlying micro-relief!)
            constexpr double tight_alpha = 1.65;
            const size_t n_pts = tree.points.size();
            const size_t step = std::max<size_t>(1, n_pts / 4096);
            std::vector<double> w_samples;
            w_samples.reserve((n_pts + step - 1) / step);
            for (size_t i = 0; i < n_pts; i += step) {
                w_samples.push_back(tree.eval_point_od(tree.points[i], nrm, tight_alpha, 0.55));
            }
            if (!w_samples.empty()) {
                std::nth_element(w_samples.begin(),
                                 w_samples.begin() + static_cast<std::ptrdiff_t>(w_samples.size() / 2),
                                 w_samples.end());
                w_iso = std::clamp(w_samples[w_samples.size() / 2], 0.25, 0.75);
            }

            // Evaluate OD-GWN on the M^3 grid in deterministic parallel
            std::vector<float> w_grid(total, 0.0f);
            parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t z0, size_t z1) {
                for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                    int iz = static_cast<int>(iz_s);
                    for (int iy = 0; iy < M; ++iy) {
                        for (int ix = 0; ix < M; ++ix) {
                            size_t id = gidx(ix, iy, iz);
                            // Keep outer boundary guaranteed outside
                            if (ix == 0 || ix == N || iy == 0 || iy == N || iz == 0 || iz == N) {
                                w_grid[id] = 0.0f;
                                continue;
                            }
                            double w = tree.eval_point_od(gpos(ix, iy, iz), nrm, tight_alpha, 0.55);
                            w_grid[id] = static_cast<float>(w);
                        }
                    }
                }
            });

            // Open-sheet balloon detector:
            // On a volumetric solid (even with a 35 deg hole!), the surface boundary of {w > w_iso}
            // mostly lies close to the observed point cloud. On a true open sheet (terrain / cloth),
            // OD-GWN inflates a large balloon cap far from points (balloon_frac > 0.34).
            const size_t M2 = static_cast<size_t>(M) * M;
            const float far_thresh = static_cast<float>(std::max(3.0 * h, 4.5 * med_eps));
            size_t surf_voxels = 0, balloon_voxels = 0, solid_voxels = 0;
            for (int iz = 1; iz < N; ++iz) {
                for (int iy = 1; iy < N; ++iy) {
                    for (int ix = 1; ix < N; ++ix) {
                        size_t id = gidx(ix, iy, iz);
                        bool in_c = (w_grid[id] > static_cast<float>(w_iso));
                        if (in_c) ++solid_voxels;
                        bool bnd = (in_c != (w_grid[id + 1] > static_cast<float>(w_iso))) ||
                                   (in_c != (w_grid[id - 1] > static_cast<float>(w_iso))) ||
                                   (in_c != (w_grid[id + M] > static_cast<float>(w_iso))) ||
                                   (in_c != (w_grid[id - M] > static_cast<float>(w_iso))) ||
                                   (in_c != (w_grid[id + M2] > static_cast<float>(w_iso))) ||
                                   (in_c != (w_grid[id - M2] > static_cast<float>(w_iso)));
                        if (bnd) {
                            ++surf_voxels;
                            if (dist_pts[id] > far_thresh) ++balloon_voxels;
                        }
                    }
                }
            }
            const double balloon_frac = (surf_voxels > 0)
                ? (static_cast<double>(balloon_voxels) / static_cast<double>(surf_voxels))
                : 1.0;
            init_stats.solid_voxels = solid_voxels;
            is_open_sheet = (solid_voxels < 24 || balloon_frac > 0.20);

            if (!is_open_sheet) {
                // Calibrated exact-zero-crossing metric signed distance F_tight(x) from OD-GWN!
                // Re-distance with 3D EDT from inside/outside, while preserving exact sub-voxel
                // linearized OD-GWN zero crossings right on the interface band!
                std::vector<float> in_seed(total, 1e20f), out_seed(total, 1e20f);
                for (size_t i = 0; i < total; ++i) {
                    if (w_grid[i] > static_cast<float>(w_iso)) in_seed[i] = 0.0f;
                    else out_seed[i] = 0.0f;
                }
                std::vector<float> d_to_in, d_to_out;
                detail::edt_3d_metric(in_seed, M, h, d_to_in);
                detail::edt_3d_metric(out_seed, M, h, d_to_out);

                const float inv_2h = static_cast<float>(0.5 / h);
                parallel_for_range(static_cast<size_t>(M), 1, 1, [&](size_t z0, size_t z1) {
                    for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
                        int iz = static_cast<int>(iz_s);
                        for (int iy = 0; iy < M; ++iy) {
                            for (int ix = 0; ix < M; ++ix) {
                                size_t id = gidx(ix, iy, iz);
                                float raw = static_cast<float>(w_iso) - w_grid[id];
                                float edt_sdf = (raw < 0.0f) ? (-d_to_out[id] + static_cast<float>(0.5 * h))
                                                             : (d_to_in[id] - static_cast<float>(0.5 * h));
                                if (ix > 0 && ix < M - 1 && iy > 0 && iy < M - 1 && iz > 0 && iz < M - 1) {
                                    float gx = (w_grid[id + 1] - w_grid[id - 1]) * inv_2h;
                                    float gy = (w_grid[id + M] - w_grid[id - M]) * inv_2h;
                                    float gz = (w_grid[id + M2] - w_grid[id - M2]) * inv_2h;
                                    float gmag = std::sqrt(gx * gx + gy * gy + gz * gz);
                                    float lin_sdf = raw / std::max(gmag, 1.0f);
                                    // Within 1.8*h of the interface, trust exact sub-voxel OD-GWN crossing!
                                    float band_t = std::clamp((std::abs(edt_sdf) - static_cast<float>(1.2 * h)) /
                                                              static_cast<float>(1.6 * h), 0.0f, 1.0f);
                                    f_tight[id] = (1.0f - band_t) * std::clamp(lin_sdf, -static_cast<float>(2.5 * h), static_cast<float>(2.5 * h))
                                                + band_t * edt_sdf;
                                } else {
                                    f_tight[id] = std::max(static_cast<float>(0.5 * h), d_to_in[id]);
                                }
                            }
                        }
                    }
                });
                enforce_outer_shell(f_tight);
            }
        }

        init_stats.detected_open_sheet = is_open_sheet;
        if (is_open_sheet) {
            // Open-sheet tight gel film: hugs raw points tightly with minimal half-thickness
            const float tau_tight = static_cast<float>(std::max(0.62 * h, 0.75 * med_eps));
            for (size_t i = 0; i < total; ++i) {
                f_tight[i] = dist_pts[i] - tau_tight;
            }
            detail::taubin_smooth_field_box(f_tight, M, B, h, 1, M - 2, 1, M - 2, 1, M - 2,
                                            2, 0.35f, -0.34f, false, {0, 0, 0}, 0.0, 1.0f);
            enforce_outer_shell(f_tight);
        }
        init_stats.tight_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tt0).count();

        // 3. Compute Exterior-In Rolling-Ball Viscous Envelope F_env(x) at current viscosity
        auto te0 = std::chrono::steady_clock::now();
        rebuild_envelope_field(opts.viscosity);
        init_stats.envelope_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - te0).count();

        // 4. Initialize live paste field F_live(x)
        if (opts.blank_canvas) {
            reset_blank_canvas();
        } else {
            reset_auto_coat(opts.viscosity);
        }

        // Pre-allocate generation-stamped 7-direction Kuhn-6 extraction table
        edge_vid_.assign(static_cast<size_t>(7) * total, 0u);
        edge_gen_.assign(static_cast<size_t>(7) * total, 0u);
        cur_gen_ = 1u;
        initialized = true;

        init_stats.total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Recompute exterior-in rolling-ball viscous envelope F_env(x) for a given viscosity in [0, 1].
    // Uses true Exterior-In Morphological Closing over (F_tight <= 0) U (D <= R_visc):
    //   - On volumetric solids (including heavily holed clouds): the rolling ball NEVER leaks
    //     inside the interior; it rolls right over holes/concavities and lifts sags taut!
    //   - On true open sheets: deposits a thin controllable viscous gel film clinging to D(x).
    void rebuild_envelope_field(double viscosity) {
        opts.viscosity = std::clamp(viscosity, 0.0, 1.0);
        const size_t total = static_cast<size_t>(M) * M * M;
        const size_t M2 = static_cast<size_t>(M) * M;

        // Physical viscous bridging radius R_visc:
        // Scales with local point spacing so medium viscosity never cocoons complex limbs/coils,
        // while high viscosity (v -> 1) still bridges large missing patches smoothly!
        const double max_safe_r = std::max(1.5 * h, (B - opts.target_half) - 1.5 * h);
        const double base_r = std::max(1.15 * h, 1.5 * init_stats.point_spacing);
        const double visc_span = std::min(0.14, std::max(2.2 * h, 5.5 * init_stats.point_spacing));
        const double r_visc = std::clamp(
            base_r + (opts.viscosity * opts.viscosity) * visc_span,
            1.15 * h, max_safe_r);
        init_stats.bridge_radius = r_visc;

        const bool is_open_sheet = init_stats.detected_open_sheet;

        // Exterior reachability BFS from the 6 faces of the grid:
        //   Barrier = { F_tight <= R_visc } for volumetric solids (exact morphological closing!)
        //   Barrier = { D <= R_visc }       for open sheets
        std::vector<uint8_t> ext_vis(total, 0);
        std::vector<uint32_t> q;
        q.reserve(total / 2);

        const float rv_f = static_cast<float>(r_visc);
        auto is_exterior_clear = [&](size_t id) noexcept -> bool {
            if (is_open_sheet) {
                return dist_pts[id] > rv_f;
            }
            return (f_tight[id] > rv_f) && (dist_pts[id] > rv_f);
        };

        auto try_push = [&](int ix, int iy, int iz) {
            size_t id = gidx(ix, iy, iz);
            if (ext_vis[id]) return;
            if (is_exterior_clear(id)) {
                ext_vis[id] = 1;
                q.push_back(static_cast<uint32_t>(id));
            }
        };

        for (int a = 0; a < M; ++a) {
            for (int b = 0; b < M; ++b) {
                try_push(0, a, b); try_push(N, a, b);
                try_push(a, 0, b); try_push(a, N, b);
                try_push(a, b, 0); try_push(a, b, N);
            }
        }

        size_t head = 0;
        while (head < q.size()) {
            uint32_t cur = q[head++];
            int iz = static_cast<int>(cur / M2);
            int rem = static_cast<int>(cur - static_cast<size_t>(iz) * M2);
            int iy = rem / M;
            int ix = rem - iy * M;
            if (ix > 0) try_push(ix - 1, iy, iz);
            if (ix < N) try_push(ix + 1, iy, iz);
            if (iy > 0) try_push(ix, iy - 1, iz);
            if (iy < N) try_push(ix, iy + 1, iz);
            if (iz > 0) try_push(ix, iy, iz - 1);
            if (iz < N) try_push(ix, iy, iz + 1);
        }

        // Exact 3D EDT from reachable exterior (d_ext) and from non-reachable barrier+interior (d_in)
        std::vector<float> ext_seed(total, 1e20f);
        std::vector<float> in_seed(total, 1e20f);
        for (size_t i = 0; i < total; ++i) {
            if (ext_vis[i]) ext_seed[i] = 0.0f;
            else in_seed[i] = 0.0f;
        }
        std::vector<float> d_ext, d_in;
        detail::edt_3d_metric(ext_seed, M, h, d_ext);
        detail::edt_3d_metric(in_seed, M, h, d_in);

        // For volumetric solids, discrete grid BFS stops ~0.45*h outside rv_f, so d_ext ≈ rv_f + 0.45*h
        // right on F_tight = 0 -> setting eff_r = rv_f + 0.45*h yields exact ZERO outward bloat!
        // For open sheets, d_ext peaks at ~rv_f on the sheet midline -> subtract tau_sheet so
        // F_env = (rv_f - tau_sheet) - d_ext < 0 forms a clean viscous gel coat on the sheet!
        const float eff_r = is_open_sheet
            ? (rv_f - static_cast<float>(std::max(0.85 * h, 0.014 + 0.024 * opts.viscosity)))
            : (rv_f + static_cast<float>(0.45 * h));

        f_env.resize(total);
        for (size_t i = 0; i < total; ++i) {
            if (ext_vis[i]) {
                f_env[i] = eff_r + d_in[i];
            } else {
                f_env[i] = eff_r - d_ext[i];
            }
        }

        // Viscous surface-tension Taubin smoothing eliminates morphological quantization
        // and yields a soft, silky viscous film!
        const int smooth_iters = 3 + static_cast<int>(std::lround(8.0 * opts.viscosity));
        detail::taubin_smooth_field_box(f_env, M, B, h, 1, M - 2, 1, M - 2, 1, M - 2,
                                        smooth_iters, 0.45f, -0.43f, false, {0, 0, 0}, 0.0, 1.0f);
        enforce_outer_shell(f_env);
    }

    // Reset live canvas to automatic viscous coat at given viscosity (rebuilds F_env if viscosity changed).
    void reset_auto_coat(double viscosity) {
        if (std::abs(viscosity - opts.viscosity) > 1e-4) {
            rebuild_envelope_field(viscosity);
        }
        const size_t total = static_cast<size_t>(M) * M * M;
        f_live.resize(total);
        const float v = static_cast<float>(opts.viscosity);
        const float gap_start = static_cast<float>(std::max(1.8 * h, 2.2 * init_stats.point_spacing));
        const float gap_span = static_cast<float>(std::max(2.0 * h, 2.5 * init_stats.point_spacing));

        if (init_stats.detected_open_sheet) {
            for (size_t i = 0; i < total; ++i) {
                f_live[i] = (1.0f - v) * f_tight[i] + v * f_env[i];
            }
        } else {
            // Unilateral viscous paste coating:
            //   - Wherever points are missing (gaps/holes: D(x) > gap_start), paste leans strongly
            //     on F_env(x) so it bridges smoothly without sagging into voids!
            //   - Where points are dense, viscosity v dials smoothly from crisp F_tight (v=0)
            //     to thick rounded outer gel F_env (v=1).
            const float base_w = std::clamp(0.10f + 0.90f * v * v, 0.0f, 1.0f);
            for (size_t i = 0; i < total; ++i) {
                float gap_w = std::clamp((dist_pts[i] - gap_start) / gap_span, 0.0f, 1.0f);
                // Only engage gap bridging where envelope says we're near/inside a bridged region
                // (never pull far exterior space inward!)
                float bridge_guard = (f_env[i] < static_cast<float>(2.5 * h)) ? 1.0f : 0.0f;
                float w = std::max(base_w, gap_w * bridge_guard * std::clamp(0.25f + 0.75f * v, 0.0f, 1.0f));
                // Unilateral anti-sag: when viscosity > 0.25 and F_env is more negative than F_tight
                // across a gap, prefer the non-sagging viscous film.
                float blended = (1.0f - w) * f_tight[i] + w * f_env[i];
                if (v > 0.20f && gap_w > 0.25f && f_env[i] < f_tight[i]) {
                    float anti_sag = gap_w * std::clamp((v - 0.15f) / 0.85f, 0.0f, 1.0f);
                    blended = std::min(blended, (1.0f - anti_sag) * f_tight[i] + anti_sag * f_env[i]);
                }
                f_live[i] = blended;
            }
            const int post_iters = static_cast<int>(std::lround(4.0 * v));
            if (post_iters > 0) {
                detail::taubin_smooth_field_box(f_live, M, B, h, 1, M - 2, 1, M - 2, 1, M - 2,
                                                post_iters, 0.40f, -0.38f, false, {0, 0, 0}, 0.0, 1.0f);
            }
        }
        enforce_outer_shell(f_live);
        recipe_strokes.clear();
        undo_stack.clear();
        redo_stack.clear();
    }

    // Reset live canvas to empty ("塗り絵モード": zero paste, user paints from scratch!)
    void reset_blank_canvas() {
        const size_t total = static_cast<size_t>(M) * M * M;
        f_live.assign(total, static_cast<float>(0.5 * B));
        recipe_strokes.clear();
        undo_stack.clear();
        redo_stack.clear();
    }

    // Guarantee strictly positive boundary so Kuhn-6 mesh is ALWAYS watertight (BndE = 0)!
    void enforce_outer_shell(std::vector<float>& fld) const {
        const float min_pos = static_cast<float>(0.25 * h);
        for (int a = 0; a < M; ++a) {
            for (int b = 0; b < M; ++b) {
                fld[gidx(0, a, b)] = std::max(fld[gidx(0, a, b)], min_pos);
                fld[gidx(N, a, b)] = std::max(fld[gidx(N, a, b)], min_pos);
                fld[gidx(a, 0, b)] = std::max(fld[gidx(a, 0, b)], min_pos);
                fld[gidx(a, N, b)] = std::max(fld[gidx(a, N, b)], min_pos);
                fld[gidx(a, b, 0)] = std::max(fld[gidx(a, b, 0)], min_pos);
                fld[gidx(a, b, N)] = std::max(fld[gidx(a, b, N)], min_pos);
            }
        }
    }

    // Seal any trapped hollow air pocket enclosed inside a closed painted viscous envelope!
    // Keeps partial/open painted patches untouched (interior still reachable from outside),
    // while seamlessly solidifying the interior the instant the outer coat closes all around!
    void fill_enclosed_cavities() {
        const size_t total = static_cast<size_t>(M) * M * M;
        const size_t M2 = static_cast<size_t>(M) * M;
        std::vector<uint8_t> ext(total, 0);
        std::vector<uint32_t> q;
        q.reserve(total / 2);
        auto try_push = [&](int ix, int iy, int iz) {
            size_t id = gidx(ix, iy, iz);
            if (ext[id] || f_live[id] < 0.0f) return;
            ext[id] = 1;
            q.push_back(static_cast<uint32_t>(id));
        };
        for (int a = 0; a < M; ++a) {
            for (int b = 0; b < M; ++b) {
                try_push(0, a, b); try_push(N, a, b);
                try_push(a, 0, b); try_push(a, N, b);
                try_push(a, b, 0); try_push(a, b, N);
            }
        }
        size_t head = 0;
        while (head < q.size()) {
            uint32_t cur = q[head++];
            int iz = static_cast<int>(cur / M2);
            int rem = static_cast<int>(cur - static_cast<size_t>(iz) * M2);
            int iy = rem / M;
            int ix = rem - iy * M;
            if (ix > 0) try_push(ix - 1, iy, iz);
            if (ix < N) try_push(ix + 1, iy, iz);
            if (iy > 0) try_push(ix, iy - 1, iz);
            if (iy < N) try_push(ix, iy + 1, iz);
            if (iz > 0) try_push(ix, iy, iz - 1);
            if (iz < N) try_push(ix, iy, iz + 1);
        }
        const float seal_val = static_cast<float>(-0.5 * h);
        for (size_t i = 0; i < total; ++i) {
            if (!ext[i] && f_live[i] >= 0.0f) {
                f_live[i] = std::min(f_tight[i], seal_val);
            }
        }
    }

    // Apply a single macro brush stroke on the local 3D bounding box of f_live.
    // Records a compact UndoPatch + deterministic PasteStroke log.
    ViscousStrokeStats apply_stroke(const PasteStroke& in_stroke, bool record_undo = true) {
        auto t0 = std::chrono::steady_clock::now();
        ViscousStrokeStats st{};
        if (!initialized) return st;

        PasteStroke s = in_stroke;
        s.radius = std::clamp(s.radius, 1.2 * h, 0.9 * B);
        s.strength = std::clamp(s.strength, 0.05, 1.0);
        s.viscosity = std::clamp(s.viscosity, 0.0, 1.0);

        // Local voxel bounding box padded by 2 voxels for smooth stencils
        const double pad_r = s.radius + 2.0 * h;
        int x0 = std::max(1, static_cast<int>(std::floor((s.center.x - pad_r + B) / h)));
        int x1 = std::min(N - 1, static_cast<int>(std::ceil((s.center.x + pad_r + B) / h)));
        int y0 = std::max(1, static_cast<int>(std::floor((s.center.y - pad_r + B) / h)));
        int y1 = std::min(N - 1, static_cast<int>(std::ceil((s.center.y + pad_r + B) / h)));
        int z0 = std::max(1, static_cast<int>(std::floor((s.center.z - pad_r + B) / h)));
        int z1 = std::min(N - 1, static_cast<int>(std::ceil((s.center.z + pad_r + B) / h)));
        if (x0 > x1 || y0 > y1 || z0 > z1) return st;

        // Snapshot pre-stroke local values for exact Undo
        const size_t box_cnt = static_cast<size_t>(x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1);
        std::vector<uint32_t> box_ids;
        std::vector<float> old_vals;
        if (record_undo) {
            box_ids.reserve(box_cnt);
            old_vals.reserve(box_cnt);
            for (int iz = z0; iz <= z1; ++iz)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int ix = x0; ix <= x1; ++ix) {
                        uint32_t id = static_cast<uint32_t>(gidx(ix, iy, iz));
                        box_ids.push_back(id);
                        old_vals.push_back(f_live[id]);
                    }
        }

        const float inv_r = static_cast<float>(1.0 / s.radius);
        const float str = static_cast<float>(s.strength);
        const float visc = static_cast<float>(s.viscosity);

        if (s.op == PasteBrushOp::Coat) {
            // Paint / Coat viscous paste onto the point-cloud envelope ("塗り絵"):
            // Smooth-min union of brush-clipped viscous coat onto live canvas!
            const float core_r = static_cast<float>(s.radius * (0.78 + 0.14 * str));
            const float smin_k = static_cast<float>(std::max(1.2 * h, 0.25 * s.radius * (0.4 + 0.6 * visc)));
            const float coat_thick = init_stats.detected_open_sheet
                ? static_cast<float>(0.25 * h * (0.4 + 0.8 * visc))
                : 0.0f;
            for (int iz = z0; iz <= z1; ++iz) {
                double pz = -B + iz * h;
                for (int iy = y0; iy <= y1; ++iy) {
                    double py = -B + iy * h;
                    for (int ix = x0; ix <= x1; ++ix) {
                        double px = -B + ix * h;
                        float d = static_cast<float>(std::sqrt(
                            (px - s.center.x) * (px - s.center.x) +
                            (py - s.center.y) * (py - s.center.y) +
                            (pz - s.center.z) * (pz - s.center.z)));
                        if (d >= static_cast<float>(s.radius + h)) continue;
                        size_t id = gidx(ix, iy, iz);
                        float f_tgt = (1.0f - visc) * f_tight[id] + visc * f_env[id] - coat_thick;
                        // Clip coat smoothly to brush sphere so paste only appears where painted!
                        float f_brush_coat = std::max(f_tgt, d - core_r);
                        float u = detail::smooth_min_poly(f_live[id], f_brush_coat, smin_k);
                        float w = detail::smooth_brush_weight(d * inv_r);
                        float blend = std::clamp(0.45f + 0.55f * str, 0.0f, 1.0f) * std::min(1.0f, w * 1.6f);
                        f_live[id] = (1.0f - blend) * f_live[id] + blend * std::min(f_live[id], u);
                    }
                }
            }
            detail::taubin_smooth_field_box(f_live, M, B, h, x0, x1, y0, y1, z0, z1,
                                            2, 0.38f, -0.35f, true, s.center, s.radius, 0.85f);
        } else if (s.op == PasteBrushOp::Add) {
            // Deposit paste mass + harmonic tension bridging across holes ("糊を足す・穴埋め")
            const float delta_amp = static_cast<float>(0.34 * s.radius * str);
            for (int iz = z0; iz <= z1; ++iz) {
                double pz = -B + iz * h;
                for (int iy = y0; iy <= y1; ++iy) {
                    double py = -B + iy * h;
                    for (int ix = x0; ix <= x1; ++ix) {
                        double px = -B + ix * h;
                        float d = static_cast<float>(std::sqrt(
                            (px - s.center.x) * (px - s.center.x) +
                            (py - s.center.y) * (py - s.center.y) +
                            (pz - s.center.z) * (pz - s.center.z)));
                        float w = detail::smooth_brush_weight(d * inv_r);
                        if (w <= 1e-5f) continue;
                        size_t id = gidx(ix, iy, iz);
                        f_live[id] -= delta_amp * w;
                    }
                }
            }
            // Harmonic surface-tension passes stretch added paste taut across holes
            const int tension_iters = 2 + static_cast<int>(std::lround(4.0 * visc));
            detail::taubin_smooth_field_box(f_live, M, B, h, x0, x1, y0, y1, z0, z1,
                                            tension_iters, 0.44f, -0.36f, true, s.center, s.radius, 0.90f);
        } else if (s.op == PasteBrushOp::Smooth) {
            // Spatula / Viscous Leveling ("慣らす"):
            // Separable 3D box-Gaussian blur (radius proportional to brush R) + narrow-band
            // mean-shift compensation so bumps, lumps, and sharp creases visibly melt flat
            // without deflating the overall paste surface!
            const int kx = std::clamp(static_cast<int>(std::lround(0.45 * s.radius / h)), 1, 6);
            const int pad_k = kx + 2;
            const int bx0 = std::max(1, x0 - pad_k), bx1 = std::min(N - 1, x1 + pad_k);
            const int by0 = std::max(1, y0 - pad_k), by1 = std::min(N - 1, y1 + pad_k);
            const int bz0 = std::max(1, z0 - pad_k), bz1 = std::min(N - 1, z1 + pad_k);
            const int sx = bx1 - bx0 + 1, sy = by1 - by0 + 1, sz = bz1 - bz0 + 1;
            auto bidx = [sx, sy](int lx, int ly, int lz) noexcept -> size_t {
                return (static_cast<size_t>(lz) * sy + ly) * sx + lx;
            };
            std::vector<float> cur(static_cast<size_t>(sx) * sy * sz);
            std::vector<float> tmp(cur.size());
            for (int iz = bz0; iz <= bz1; ++iz)
                for (int iy = by0; iy <= by1; ++iy)
                    for (int ix = bx0; ix <= bx1; ++ix)
                        cur[bidx(ix - bx0, iy - by0, iz - bz0)] = f_live[gidx(ix, iy, iz)];

            // 2-pass separable 3D box filter -> smooth triangular/Gaussian kernel of radius ~kx voxels!
            const int blur_passes = (str > 0.55f) ? 3 : 2;
            for (int p = 0; p < blur_passes; ++p) {
                // X pass
                for (int lz = 0; lz < sz; ++lz) {
                    for (int ly = 0; ly < sy; ++ly) {
                        for (int lx = 0; lx < sx; ++lx) {
                            int a = std::max(0, lx - kx), b = std::min(sx - 1, lx + kx);
                            float sum = 0.0f;
                            for (int q = a; q <= b; ++q) sum += cur[bidx(q, ly, lz)];
                            tmp[bidx(lx, ly, lz)] = sum / static_cast<float>(b - a + 1);
                        }
                    }
                }
                // Y pass
                for (int lz = 0; lz < sz; ++lz) {
                    for (int lx = 0; lx < sx; ++lx) {
                        for (int ly = 0; ly < sy; ++ly) {
                            int a = std::max(0, ly - kx), b = std::min(sy - 1, ly + kx);
                            float sum = 0.0f;
                            for (int q = a; q <= b; ++q) sum += tmp[bidx(lx, q, lz)];
                            cur[bidx(lx, ly, lz)] = sum / static_cast<float>(b - a + 1);
                        }
                    }
                }
                // Z pass
                for (int ly = 0; ly < sy; ++ly) {
                    for (int lx = 0; lx < sx; ++lx) {
                        for (int lz = 0; lz < sz; ++lz) {
                            int a = std::max(0, lz - kx), b = std::min(sz - 1, lz + kx);
                            float sum = 0.0f;
                            for (int q = a; q <= b; ++q) sum += cur[bidx(lx, ly, q)];
                            tmp[bidx(lx, ly, lz)] = sum / static_cast<float>(b - a + 1);
                        }
                    }
                }
                cur.swap(tmp);
            }

            // Narrow-band volume/height preservation: compute mean field shift on surface voxels
            const float band = static_cast<float>(2.0 * h);
            double w_sum = 0.0, diff_sum = 0.0;
            for (int iz = z0; iz <= z1; ++iz) {
                double pz = -B + iz * h;
                for (int iy = y0; iy <= y1; ++iy) {
                    double py = -B + iy * h;
                    for (int ix = x0; ix <= x1; ++ix) {
                        double px = -B + ix * h;
                        float d = static_cast<float>(std::sqrt(
                            (px - s.center.x) * (px - s.center.x) +
                            (py - s.center.y) * (py - s.center.y) +
                            (pz - s.center.z) * (pz - s.center.z)));
                        float w = detail::smooth_brush_weight(d * inv_r);
                        if (w <= 1e-4f) continue;
                        float orig_v = f_live[gidx(ix, iy, iz)];
                        if (std::abs(orig_v) <= band) {
                            float blur_v = cur[bidx(ix - bx0, iy - by0, iz - bz0)];
                            w_sum += w;
                            diff_sum += static_cast<double>(w) * static_cast<double>(orig_v - blur_v);
                        }
                    }
                }
            }
            const float mean_shift = (w_sum > 1e-6)
                ? static_cast<float>(std::clamp(diff_sum / w_sum, -0.45 * s.radius, 0.45 * s.radius))
                : 0.0f;

            // Blend leveled field smoothly into f_live inside the brush sphere
            const float alpha_s = std::clamp(0.35f + 0.65f * str, 0.0f, 1.0f);
            for (int iz = z0; iz <= z1; ++iz) {
                double pz = -B + iz * h;
                for (int iy = y0; iy <= y1; ++iy) {
                    double py = -B + iy * h;
                    for (int ix = x0; ix <= x1; ++ix) {
                        double px = -B + ix * h;
                        float d = static_cast<float>(std::sqrt(
                            (px - s.center.x) * (px - s.center.x) +
                            (py - s.center.y) * (py - s.center.y) +
                            (pz - s.center.z) * (pz - s.center.z)));
                        float w = detail::smooth_brush_weight(d * inv_r);
                        if (w <= 1e-5f) continue;
                        size_t id = gidx(ix, iy, iz);
                        float target_v = cur[bidx(ix - bx0, iy - by0, iz - bz0)] + mean_shift;
                        float t = std::clamp(alpha_s * w, 0.0f, 0.95f);
                        f_live[id] = (1.0f - t) * f_live[id] + t * target_v;
                    }
                }
            }
        } else if (s.op == PasteBrushOp::Thin) {
            // Thin excess paste back toward raw tight point-cloud relief F_tight(x) ("薄くして元の凹凸へ"):
            // Because F_tight acts as the underlying point-cloud core, thinning NEVER punches accidental holes!
            for (int iz = z0; iz <= z1; ++iz) {
                double pz = -B + iz * h;
                for (int iy = y0; iy <= y1; ++iy) {
                    double py = -B + iy * h;
                    for (int ix = x0; ix <= x1; ++ix) {
                        double px = -B + ix * h;
                        float d = static_cast<float>(std::sqrt(
                            (px - s.center.x) * (px - s.center.x) +
                            (py - s.center.y) * (py - s.center.y) +
                            (pz - s.center.z) * (pz - s.center.z)));
                        float w = detail::smooth_brush_weight(d * inv_r);
                        if (w <= 1e-5f) continue;
                        size_t id = gidx(ix, iy, iz);
                        float beta = std::clamp(str * w * 0.85f, 0.0f, 0.92f);
                        f_live[id] = (1.0f - beta) * f_live[id] + beta * f_tight[id];
                    }
                }
            }
        } else if (s.op == PasteBrushOp::Peel) {
            // Retract / erase excess paste cleanly ("剥がす・削る")
            const float delta_amp = static_cast<float>(0.34 * s.radius * str);
            for (int iz = z0; iz <= z1; ++iz) {
                double pz = -B + iz * h;
                for (int iy = y0; iy <= y1; ++iy) {
                    double py = -B + iy * h;
                    for (int ix = x0; ix <= x1; ++ix) {
                        double px = -B + ix * h;
                        float d = static_cast<float>(std::sqrt(
                            (px - s.center.x) * (px - s.center.x) +
                            (py - s.center.y) * (py - s.center.y) +
                            (pz - s.center.z) * (pz - s.center.z)));
                        float w = detail::smooth_brush_weight(d * inv_r);
                        if (w <= 1e-5f) continue;
                        size_t id = gidx(ix, iy, iz);
                        f_live[id] += delta_amp * w;
                    }
                }
            }
            detail::taubin_smooth_field_box(f_live, M, B, h, x0, x1, y0, y1, z0, z1,
                                            2, 0.35f, -0.34f, true, s.center, s.radius, 0.7f);
        }

        enforce_outer_shell(f_live);
        if (s.op == PasteBrushOp::Coat && !init_stats.detected_open_sheet) {
            fill_enclosed_cavities();
        }

        if (record_undo) {
            UndoPatch patch;
            patch.has_stroke = true;
            patch.stroke = s;
            for (size_t i = 0; i < box_ids.size(); ++i) {
                float nv = f_live[box_ids[i]];
                if (std::abs(nv - old_vals[i]) > 1e-7f) {
                    patch.indices.push_back(box_ids[i]);
                    patch.old_vals.push_back(old_vals[i]);
                    patch.new_vals.push_back(nv);
                }
            }
            st.modified_voxels = patch.indices.size();
            if (!patch.indices.empty()) {
                if (undo_stack.size() >= 64) undo_stack.erase(undo_stack.begin());
                undo_stack.push_back(std::move(patch));
                redo_stack.clear();
            }
            recipe_strokes.push_back(s);
        } else {
            st.modified_voxels = box_cnt;
        }

        st.edit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return st;
    }

    bool undo() {
        if (undo_stack.empty()) return false;
        UndoPatch p = std::move(undo_stack.back());
        undo_stack.pop_back();
        for (size_t i = 0; i < p.indices.size(); ++i) {
            f_live[p.indices[i]] = p.old_vals[i];
        }
        if (p.has_stroke && !recipe_strokes.empty()) recipe_strokes.pop_back();
        redo_stack.push_back(std::move(p));
        return true;
    }

    bool redo() {
        if (redo_stack.empty()) return false;
        UndoPatch p = std::move(redo_stack.back());
        redo_stack.pop_back();
        for (size_t i = 0; i < p.indices.size(); ++i) {
            f_live[p.indices[i]] = p.new_vals[i];
        }
        if (p.has_stroke) recipe_strokes.push_back(p.stroke);
        undo_stack.push_back(std::move(p));
        return true;
    }

    // Fast external raycast in normalized coordinates [-B, B]^3:
    //   1) First tests live paste surface F_live(x) = 0 (unless prefer_envelope is true).
    //   2) If no paste hit (e.g. Blank Canvas or aiming into a hole!), falls back to hitting
    //      the outer viscous point-cloud envelope F_env(x) = 0 (or tight D(x) <= 1.2*h)!
    ViscousRaycastHit raycast(const Vec3d& ray_o, const Vec3d& ray_d_in, bool prefer_envelope = false) const {
        ViscousRaycastHit res{};
        if (!initialized) return res;
        Vec3d rd = normalize(ray_d_in);
        if (norm(rd) < 0.5) return res;

        // Ray-AABB intersection against [-B, B]^3
        double tmin = 0.0, tmax = 1e9;
        for (int a = 0; a < 3; ++a) {
            double o = (a == 0) ? ray_o.x : (a == 1 ? ray_o.y : ray_o.z);
            double d = (a == 0) ? rd.x : (a == 1 ? rd.y : rd.z);
            if (std::abs(d) < 1e-12) {
                if (o < -B || o > B) return res;
            } else {
                double t0 = (-B - o) / d;
                double t1 = (B - o) / d;
                if (t0 > t1) std::swap(t0, t1);
                tmin = std::max(tmin, t0);
                tmax = std::min(tmax, t1);
                if (tmin > tmax) return res;
            }
        }

        auto march_field = [&](const std::vector<float>& fld, double iso_offset, ViscousRaycastHit& out_hit) -> bool {
            const double step = 0.45 * h;
            double t = std::max(0.0, tmin);
            Vec3d p = ray_o + rd * t;
            double prev_f = static_cast<double>(sample_field(fld, p)) - iso_offset;
            if (prev_f <= 0.0) {
                out_hit.hit = true;
                out_hit.pos = p;
                out_hit.normal = sample_grad(fld, p);
                out_hit.t = t;
                return true;
            }
            while (t < tmax) {
                double dt = std::max(step, std::min(0.6 * prev_f, 4.0 * step));
                double tn = std::min(tmax, t + dt);
                Vec3d pn = ray_o + rd * tn;
                double fn = static_cast<double>(sample_field(fld, pn)) - iso_offset;
                if (fn <= 0.0) {
                    // 6-step exact bisection for crisp hit point
                    double a = t, b = tn;
                    for (int k = 0; k < 6; ++k) {
                        double m = 0.5 * (a + b);
                        double fm = static_cast<double>(sample_field(fld, ray_o + rd * m)) - iso_offset;
                        if (fm <= 0.0) b = m;
                        else a = m;
                    }
                    double th = 0.5 * (a + b);
                    out_hit.hit = true;
                    out_hit.pos = ray_o + rd * th;
                    out_hit.normal = sample_grad(fld, out_hit.pos);
                    out_hit.t = th;
                    return true;
                }
                t = tn;
                prev_f = fn;
            }
            return false;
        };

        if (!prefer_envelope) {
            ViscousRaycastHit paste_hit{};
            if (march_field(f_live, 0.0, paste_hit)) {
                paste_hit.hit_paste = true;
                return paste_hit;
            }
        }
        ViscousRaycastHit env_hit{};
        if (march_field(f_env, 0.0, env_hit)) {
            env_hit.hit_paste = false;
            return env_hit;
        }
        // Final fallback: hit near raw point cloud D(x) <= 1.1 * h
        ViscousRaycastHit pt_hit{};
        if (march_field(dist_pts, 1.1 * h, pt_hit)) {
            pt_hit.hit_paste = false;
            return pt_hit;
        }
        return res;
    }

    // Ultra-fast zero-hash generation-stamped 7-direction Kuhn-6 extraction of f_live!
    // Guaranteed SI = 0, BndE = 0, NME = 0, Deg = 0 in normalized coordinates [-B, B]^3.
    TriMesh extract_mesh_normalized(double* out_ms = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        TriMesh mesh;
        if (!initialized) return mesh;

        // Bump generation stamp (wrap-safe)
        if (++cur_gen_ == 0u) {
            std::fill(edge_gen_.begin(), edge_gen_.end(), 0u);
            cur_gen_ = 1u;
        }
        const uint32_t gen = cur_gen_;

        mesh.verts.reserve(static_cast<size_t>(N) * N * 4);
        mesh.tris.reserve(static_cast<size_t>(N) * N * 8);

        // Map (corner_u, corner_v) inside a cube (0..7) to one of the 7 positive Kuhn edge slots
        // anchored at the lexicographically smaller grid vertex.
        // Slot mapping for (dx, dy, dz) in {0,1}^3 \ {(0,0,0)}:
        //   slot = (dx | (dy << 1) | (dz << 2)) - 1  in [0..6]!
        auto get_edge_vertex = [&](int ix, int iy, int iz, int ca, int cb,
                                   const Vec3d& pa, const Vec3d& pb,
                                   float fa, float fb) -> uint32_t {
            int ax = ix + (ca & 1), ay = iy + ((ca >> 1) & 1), az = iz + ((ca >> 2) & 1);
            int bx = ix + (cb & 1), by = iy + ((cb >> 1) & 1), bz = iz + ((cb >> 2) & 1);
            // Canonicalize endpoint order so (dx, dy, dz) >= 0 (guaranteed for all Kuhn-6 edges!)
            if (ax > bx || ay > by || az > bz) {
                std::swap(ax, bx); std::swap(ay, by); std::swap(az, bz);
                std::swap(fa, fb);
                // Recompute canonical pos interpolation below
                int slot = ((bx - ax) | ((by - ay) << 1) | ((bz - az) << 2)) - 1;
                size_t eidx = gidx(ax, ay, az) * 7u + static_cast<size_t>(slot);
                if (edge_gen_[eidx] == gen) return edge_vid_[eidx];
                double denom = static_cast<double>(fa) - static_cast<double>(fb);
                double t = (std::abs(denom) > 1e-12)
                    ? std::clamp(static_cast<double>(fa) / denom, 1e-3, 1.0 - 1e-3)
                    : 0.5;
                Vec3d p = pb + (pa - pb) * t;
                uint32_t vid = static_cast<uint32_t>(mesh.verts.size());
                mesh.verts.push_back(p);
                edge_gen_[eidx] = gen;
                edge_vid_[eidx] = vid;
                return vid;
            }
            int slot = ((bx - ax) | ((by - ay) << 1) | ((bz - az) << 2)) - 1;
            size_t eidx = gidx(ax, ay, az) * 7u + static_cast<size_t>(slot);
            if (edge_gen_[eidx] == gen) return edge_vid_[eidx];
            double denom = static_cast<double>(fa) - static_cast<double>(fb);
            double t = (std::abs(denom) > 1e-12)
                ? std::clamp(static_cast<double>(fa) / denom, 1e-3, 1.0 - 1e-3)
                : 0.5;
            Vec3d p = pa + (pb - pa) * t;
            uint32_t vid = static_cast<uint32_t>(mesh.verts.size());
            mesh.verts.push_back(p);
            edge_gen_[eidx] = gen;
            edge_vid_[eidx] = vid;
            return vid;
        };

        auto emit_oriented = [&](uint32_t ia, uint32_t ib, uint32_t ic, const Vec3d& out_hint) {
            Vec3d n = cross(mesh.verts[ib] - mesh.verts[ia], mesh.verts[ic] - mesh.verts[ia]);
            if (dot(n, out_hint) < 0.0) std::swap(ib, ic);
            mesh.tris.push_back({ia, ib, ic});
        };

        // 4x4x4 brick skip acceleration (huge speedup on sparse/partial blank-canvas painting!)
        const int BS = 4;
        for (int bz = 0; bz < N; bz += BS) {
            int ze = std::min(N, bz + BS);
            for (int by = 0; by < N; by += BS) {
                int ye = std::min(N, by + BS);
                for (int bx = 0; bx < N; bx += BS) {
                    int xe = std::min(N, bx + BS);
                    // Quick sign check over brick corners
                    bool has_neg = false, has_pos = false;
                    for (int iz = bz; iz <= ze && !(has_neg && has_pos); ++iz) {
                        for (int iy = by; iy <= ye && !(has_neg && has_pos); ++iy) {
                            size_t row = gidx(bx, iy, iz);
                            for (int ix = bx; ix <= xe; ++ix) {
                                float v = f_live[row + static_cast<size_t>(ix - bx)];
                                if (v < 0.0f) has_neg = true;
                                else has_pos = true;
                            }
                        }
                    }
                    if (!has_neg || !has_pos) continue;

                    for (int iz = bz; iz < ze; ++iz) {
                        for (int iy = by; iy < ye; ++iy) {
                            for (int ix = bx; ix < xe; ++ix) {
                                Vec3d cpos[8];
                                float cval[8];
                                int in_cnt = 0;
                                for (int c = 0; c < 8; ++c) {
                                    int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                                    cpos[c] = gpos(ix + dx, iy + dy, iz + dz);
                                    cval[c] = f_live[gidx(ix + dx, iy + dy, iz + dz)];
                                    if (cval[c] < 0.0f) ++in_cnt;
                                }
                                if (in_cnt == 0 || in_cnt == 8) continue;

                                for (const auto& tet : KUHN_TETS) {
                                    int ins[4], outs[4];
                                    int ni = 0, no = 0;
                                    for (int k = 0; k < 4; ++k) {
                                        int c = tet[k];
                                        if (cval[c] < 0.0f) ins[ni++] = c;
                                        else outs[no++] = c;
                                    }
                                    if (ni == 0 || ni == 4) continue;
                                    auto ev = [&](int a, int b) {
                                        return get_edge_vertex(ix, iy, iz, a, b, cpos[a], cpos[b], cval[a], cval[b]);
                                    };
                                    if (ni == 1) {
                                        int i0 = ins[0];
                                        uint32_t v0 = ev(i0, outs[0]);
                                        uint32_t v1 = ev(i0, outs[1]);
                                        uint32_t v2 = ev(i0, outs[2]);
                                        Vec3d out_dir = (cpos[outs[0]] + cpos[outs[1]] + cpos[outs[2]]) / 3.0 - cpos[i0];
                                        emit_oriented(v0, v1, v2, out_dir);
                                    } else if (ni == 3) {
                                        int o0 = outs[0];
                                        uint32_t v0 = ev(ins[0], o0);
                                        uint32_t v1 = ev(ins[1], o0);
                                        uint32_t v2 = ev(ins[2], o0);
                                        Vec3d out_dir = cpos[o0] - (cpos[ins[0]] + cpos[ins[1]] + cpos[ins[2]]) / 3.0;
                                        emit_oriented(v0, v1, v2, out_dir);
                                    } else {
                                        uint32_t e00 = ev(ins[0], outs[0]);
                                        uint32_t e01 = ev(ins[0], outs[1]);
                                        uint32_t e11 = ev(ins[1], outs[1]);
                                        uint32_t e10 = ev(ins[1], outs[0]);
                                        Vec3d out_dir = (cpos[outs[0]] + cpos[outs[1]]) * 0.5
                                                      - (cpos[ins[0]] + cpos[ins[1]]) * 0.5;
                                        Vec3d n0 = cross(mesh.verts[e01] - mesh.verts[e00],
                                                         mesh.verts[e11] - mesh.verts[e00]);
                                        if (dot(n0, out_dir) >= 0.0) {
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
                    }
                }
            }
        }

        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return mesh;
    }

    // Phase 38: Autonomous Viscous Painter Planner (100% deterministic, zero pretrained weights).
    // Inspects the point cloud from the outside via 3 geometric diagnostics:
    //   1. Hole/Gap Detector (high D(x) on surface band + Hermite tangent-cone sag estimator)
    //   2. Local Noise Detector (RMS |F_tight(p_i)| / h per spatial bin)
    //   3. Clean Relief Detector (dense clean regions where |F_env - F_tight| is large)
    // Synthesizes a 4-phase macro stroke sequence (Coat -> Hole Bridge -> Noise Level -> Relief Thin).
    AutoPaintPlan plan_auto_paint(bool from_blank_canvas = false) const {
        auto t0 = std::chrono::steady_clock::now();
        AutoPaintPlan plan{};
        plan.from_blank = from_blank_canvas;
        if (!initialized) return plan;

        const double h_d = h;
        const size_t n_pts = norm_pts.size();

        // 0. Coarse 8x8x8 spatial bin local noise diagnostic: RMS(|F_tight(p)|) / h
        constexpr int BN = 8;
        constexpr size_t BN3 = static_cast<size_t>(BN) * BN * BN;
        std::vector<double> bin_sq(BN3, 0.0);
        std::vector<uint32_t> bin_cnt(BN3, 0u);
        std::vector<Vec3d> bin_cen(BN3, {0.0, 0.0, 0.0});
        auto b_index = [&](const Vec3d& p) noexcept -> size_t {
            int bx = std::clamp(static_cast<int>(std::floor((p.x + B) / (2.0 * B) * BN)), 0, BN - 1);
            int by = std::clamp(static_cast<int>(std::floor((p.y + B) / (2.0 * B) * BN)), 0, BN - 1);
            int bz = std::clamp(static_cast<int>(std::floor((p.z + B) / (2.0 * B) * BN)), 0, BN - 1);
            return (static_cast<size_t>(bz) * BN + by) * BN + bx;
        };

        const size_t pt_step = std::max<size_t>(1, n_pts / 6000);
        double glob_sq = 0.0;
        size_t glob_n = 0;
        for (size_t i = 0; i < n_pts; i += pt_step) {
            const Vec3d& p = norm_pts[i];
            double fv = init_stats.detected_open_sheet
                ? static_cast<double>(sample_field(dist_pts, p))
                : static_cast<double>(sample_field(f_tight, p));
            double sq = fv * fv;
            glob_sq += sq;
            ++glob_n;
            size_t bi = b_index(p);
            bin_sq[bi] += sq;
            bin_cnt[bi] += 1u;
            bin_cen[bi] = bin_cen[bi] + p;
        }
        std::vector<double> bin_noise(BN3, 0.0);
        for (size_t bi = 0; bi < BN3; ++bi) {
            if (bin_cnt[bi] >= 4) {
                bin_noise[bi] = std::sqrt(bin_sq[bi] / static_cast<double>(bin_cnt[bi])) / h_d;
                bin_cen[bi] = bin_cen[bi] / static_cast<double>(bin_cnt[bi]);
            }
        }
        plan.global_noise_score = (glob_n > 0) ? (std::sqrt(glob_sq / static_cast<double>(glob_n)) / h_d) : 0.0;

        // Helper: collect surface-band voxels
        struct SurfCand {
            Vec3d pos;
            double score;
            size_t id;
        };

        // 1. Phase 1 (Optional Blank-Canvas Exterior Spiral Coat):
        //    When animating from blank canvas, greedily sweep Coat strokes top-to-bottom around the envelope!
        if (from_blank_canvas) {
            std::vector<Vec3d> surf_pts;
            surf_pts.reserve(static_cast<size_t>(N) * N * 2);
            const float band = static_cast<float>(0.85 * h_d);
            for (int iz = 1; iz < N; ++iz) {
                for (int iy = 1; iy < N; ++iy) {
                    for (int ix = 1; ix < N; ++ix) {
                        size_t id = gidx(ix, iy, iz);
                        float v = init_stats.detected_open_sheet ? dist_pts[id] : std::abs(f_env[id]);
                        if (v <= band) surf_pts.push_back(gpos(ix, iy, iz));
                    }
                }
            }
            // Sort top-to-bottom in graceful spiral bands for visually natural painting sweep!
            std::sort(surf_pts.begin(), surf_pts.end(), [](const Vec3d& a, const Vec3d& b) {
                int band_a = static_cast<int>(std::floor((1.0 - a.y) * 5.0));
                int band_b = static_cast<int>(std::floor((1.0 - b.y) * 5.0));
                if (band_a != band_b) return band_a < band_b;
                double aa = std::atan2(a.z, a.x);
                double ab = std::atan2(b.z, b.x);
                if (std::abs(aa - ab) > 1e-6) return aa < ab;
                return a.y > b.y;
            });

            const double r_coat = init_stats.detected_open_sheet ? 0.36 : 0.42;
            const double cov_r2 = (0.64 * r_coat) * (0.64 * r_coat);
            std::vector<Vec3d> chosen;
            for (const auto& p : surf_pts) {
                bool covered = false;
                for (const auto& c : chosen) {
                    Vec3d d = p - c;
                    if (dot(d, d) < cov_r2) { covered = true; break; }
                }
                if (!covered) {
                    chosen.push_back(p);
                    AutoPaintStep st{};
                    st.phase = 1;
                    st.stroke.op = PasteBrushOp::Coat;
                    st.stroke.center = p;
                    st.stroke.radius = r_coat;
                    st.stroke.strength = 0.95;
                    st.stroke.viscosity = 0.55;
                    st.normal = sample_grad(f_env, p);
                    plan.steps.push_back(st);
                    if (chosen.size() >= 96) break;
                }
            }
        }

        // 2. Phase 2 (Automatic Hole Detection & Hermite Tangent-Cone Bridging):
        //    Locates gaps on volumetric solids where D(x) >> h_pt, estimates dome lift from rim normals,
        //    and schedules Add + Smooth strokes right across each hole!
        if (!init_stats.detected_open_sheet) {
            const float hole_thresh = static_cast<float>(std::max(2.1 * h_d, 2.7 * init_stats.point_spacing));
            const float surf_band = static_cast<float>(1.15 * h_d);
            std::vector<SurfCand> hole_cands;
            for (int iz = 1; iz < N; ++iz) {
                for (int iy = 1; iy < N; ++iy) {
                    for (int ix = 1; ix < N; ++ix) {
                        size_t id = gidx(ix, iy, iz);
                        if (std::abs(f_tight[id]) <= surf_band && dist_pts[id] > hole_thresh) {
                            hole_cands.push_back({gpos(ix, iy, iz), static_cast<double>(dist_pts[id]), id});
                        }
                    }
                }
            }
            std::sort(hole_cands.begin(), hole_cands.end(), [](const SurfCand& a, const SurfCand& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.id < b.id;
            });

            std::vector<std::pair<Vec3d, double>> holes;
            for (const auto& hc : hole_cands) {
                bool near_existing = false;
                for (const auto& ex : holes) {
                    if (norm(hc.pos - ex.first) < std::max(0.20, 0.90 * ex.second)) {
                        near_existing = true;
                        break;
                    }
                }
                if (near_existing) continue;
                const double r_hole = std::clamp(1.22 * hc.score + 1.1 * h_d, 0.18, 0.42);
                holes.push_back({hc.pos, r_hole});

                // Estimate outward dome lift from surrounding observed rim points via Hermite tangent cone!
                const double rim_min = 0.85 * hc.score;
                const double rim_max = 2.35 * hc.score + 2.0 * h_d;
                double lift_sum = 0.0;
                int rim_cnt = 0;
                for (size_t i = 0; i < n_pts; i += pt_step) {
                    double dp = norm(norm_pts[i] - hc.pos);
                    if (dp >= rim_min && dp <= rim_max) {
                        Vec3d rn = sample_grad(f_tight, norm_pts[i]);
                        lift_sum += dot(norm_pts[i] - hc.pos, rn);
                        ++rim_cnt;
                    }
                }
                const double est_lift = (rim_cnt >= 6)
                    ? std::clamp(0.45 * (lift_sum / static_cast<double>(rim_cnt)), 0.0, 0.25)
                    : (0.18 * r_hole);
                const Vec3d hn = sample_grad(f_tight, hc.pos);

                if (est_lift > 0.012) {
                    // Add 1-2 viscous bridging strokes scaled to estimated dome sag
                    const double total_amp = est_lift / std::max(0.34 * r_hole, 1e-4);
                    const int n_adds = (total_amp > 0.90) ? 2 : 1;
                    const double per_str = std::clamp(total_amp / static_cast<double>(n_adds), 0.35, 0.92);
                    for (int k = 0; k < n_adds; ++k) {
                        AutoPaintStep st{};
                        st.phase = 2;
                        st.stroke.op = PasteBrushOp::Add;
                        st.stroke.center = hc.pos + hn * (0.25 * est_lift * static_cast<double>(k));
                        st.stroke.radius = r_hole;
                        st.stroke.strength = per_str;
                        st.stroke.viscosity = 0.72;
                        st.normal = hn;
                        plan.steps.push_back(st);
                    }
                }
                // Always finish each bridged hole with a smooth spatula pass to blend the rim!
                {
                    AutoPaintStep st{};
                    st.phase = 2;
                    st.stroke.op = PasteBrushOp::Smooth;
                    st.stroke.center = hc.pos;
                    st.stroke.radius = std::min(0.44, r_hole * 1.12);
                    st.stroke.strength = 0.78;
                    st.stroke.viscosity = 0.70;
                    st.normal = hn;
                    plan.steps.push_back(st);
                }
                ++plan.detected_holes;
                if (plan.detected_holes >= 6) break;
            }
        }

        // 3. Phase 3 (Automatic Noise / Roughness Spatula Leveling):
        //    Only fires on spatial bins whose local point scatter exceeds 0.25*h!
        {
            struct BinCand { size_t bi; double noise; };
            std::vector<BinCand> noisy_bins;
            for (size_t bi = 0; bi < BN3; ++bi) {
                if (bin_cnt[bi] >= 8 && bin_noise[bi] > 0.25) {
                    noisy_bins.push_back({bi, bin_noise[bi]});
                }
            }
            std::sort(noisy_bins.begin(), noisy_bins.end(), [](const BinCand& a, const BinCand& b) {
                if (a.noise != b.noise) return a.noise > b.noise;
                return a.bi < b.bi;
            });
            std::vector<Vec3d> sm_centers;
            for (const auto& nb : noisy_bins) {
                const Vec3d& c = bin_cen[nb.bi];
                bool near_ex = false;
                for (const auto& ex : sm_centers) {
                    if (norm(c - ex) < 0.22) { near_ex = true; break; }
                }
                if (near_ex) continue;
                sm_centers.push_back(c);
                AutoPaintStep st{};
                st.phase = 3;
                st.stroke.op = PasteBrushOp::Smooth;
                st.stroke.center = c;
                st.stroke.radius = 0.26;
                st.stroke.strength = std::clamp((nb.noise - 0.20) * 1.45, 0.35, 0.85);
                st.stroke.viscosity = 0.50;
                st.normal = sample_grad(f_tight, c);
                plan.steps.push_back(st);
                ++plan.detected_noisy_patches;
                if (plan.detected_noisy_patches >= 20) break;
            }
        }

        // 4. Phase 4 (Automatic Clean-Relief Thinning / Reveal):
        //    Wipes away excess paste thickness ONLY on dense, clean, high-discrepancy relief regions
        //    (|f_env - f_tight| large while D(x) small and local bin noise <= 0.26)!
        {
            const float dense_thresh = static_cast<float>(std::max(1.35 * h_d, 1.8 * init_stats.point_spacing));
            const float surf_band = static_cast<float>(1.1 * h_d);
            const float relief_thresh = static_cast<float>(0.20 * h_d);
            std::vector<SurfCand> rel_cands;
            for (int iz = 1; iz < N; ++iz) {
                for (int iy = 1; iy < N; ++iy) {
                    for (int ix = 1; ix < N; ++ix) {
                        size_t id = gidx(ix, iy, iz);
                        if (dist_pts[id] > dense_thresh) continue;
                        if (std::abs(f_tight[id]) > surf_band) continue;
                        float disc = std::abs(f_env[id] - f_tight[id]);
                        if (disc < relief_thresh) continue;
                        Vec3d p = gpos(ix, iy, iz);
                        size_t bi = b_index(p);
                        if (bin_noise[bi] > 0.26) continue;  // Never undo smoothing on noisy regions!
                        rel_cands.push_back({p, static_cast<double>(disc), id});
                    }
                }
            }
            std::sort(rel_cands.begin(), rel_cands.end(), [](const SurfCand& a, const SurfCand& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.id < b.id;
            });
            std::vector<Vec3d> rel_centers;
            for (const auto& rc : rel_cands) {
                bool near_ex = false;
                for (const auto& ex : rel_centers) {
                    if (norm(rc.pos - ex) < 0.20) { near_ex = true; break; }
                }
                if (near_ex) continue;
                rel_centers.push_back(rc.pos);
                AutoPaintStep st{};
                st.phase = 4;
                st.stroke.op = PasteBrushOp::Thin;
                st.stroke.center = rc.pos;
                st.stroke.radius = 0.26;
                st.stroke.strength = 0.90;
                st.stroke.viscosity = 0.15;
                st.normal = sample_grad(f_tight, rc.pos);
                plan.steps.push_back(st);
                ++plan.detected_relief_patches;
                if (plan.detected_relief_patches >= 32) break;
            }
        }

        plan.plan_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return plan;
    }

    // Execute the full autonomous viscous painting pipeline instantaneously (CLI & Instant mode).
    AutoPaintPlan run_auto_paint(bool from_blank_canvas = false) {
        if (!initialized) return AutoPaintPlan{};
        if (from_blank_canvas) {
            if (std::abs(opts.viscosity - 0.55) > 0.05) rebuild_envelope_field(0.55);
            reset_blank_canvas();
        } else {
            reset_auto_coat(0.55);
        }
        AutoPaintPlan plan = plan_auto_paint(from_blank_canvas);
        for (const auto& st : plan.steps) {
            apply_stroke(st.stroke, true);
        }
        return plan;
    }

    // Export an AutoPaintPlan as JSON (with world-space coordinates for live 3D brush animation in WASM!)
    std::string serialize_auto_plan_json(const AutoPaintPlan& plan) const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(5);
        os << "{\"ok\":true,\"plan_ms\":" << std::setprecision(1) << plan.plan_ms
           << ",\"noise_score\":" << std::setprecision(3) << plan.global_noise_score
           << ",\"holes\":" << plan.detected_holes
           << ",\"noisy_patches\":" << plan.detected_noisy_patches
           << ",\"relief_patches\":" << plan.detected_relief_patches
           << ",\"from_blank\":" << (plan.from_blank ? "true" : "false")
           << ",\"steps\":[";
        os << std::setprecision(5);
        for (size_t i = 0; i < plan.steps.size(); ++i) {
            const auto& st = plan.steps[i];
            Vec3d pw = tf.to_world(st.stroke.center);
            os << "{\"op\":" << static_cast<int>(st.stroke.op)
               << ",\"phase\":" << static_cast<int>(st.phase)
               << ",\"wx\":" << pw.x << ",\"wy\":" << pw.y << ",\"wz\":" << pw.z
               << ",\"nx\":" << st.normal.x << ",\"ny\":" << st.normal.y << ",\"nz\":" << st.normal.z
               << ",\"r\":" << st.stroke.radius
               << ",\"strength\":" << st.stroke.strength
               << ",\"viscosity\":" << st.stroke.viscosity << "}"
               << (i + 1 < plan.steps.size() ? "," : "");
        }
        os << "]}";
        return os.str();
    }

    // Export deterministic JSON recipe of all brush strokes (CLI <-> WebAssembly Studio)
    // Uses 17 significant digits for bit-exact IEEE-754 double roundtrip!
    std::string serialize_recipe_json() const {
        std::ostringstream os;
        os << std::setprecision(17);
        os << "{\n"
           << "  \"resolution\": " << N << ",\n"
           << "  \"viscosity\": " << opts.viscosity << ",\n"
           << "  \"blank_canvas\": " << (opts.blank_canvas ? "true" : "false") << ",\n"
           << "  \"strokes\": [\n";
        for (size_t i = 0; i < recipe_strokes.size(); ++i) {
            const auto& s = recipe_strokes[i];
            os << "    {\"op\":\"" << paste_brush_op_name(s.op)
               << "\",\"cx\":" << s.center.x
               << ",\"cy\":" << s.center.y
               << ",\"cz\":" << s.center.z
               << ",\"r\":" << s.radius
               << ",\"strength\":" << s.strength
               << ",\"viscosity\":" << s.viscosity << "}"
               << (i + 1 < recipe_strokes.size() ? ",\n" : "\n");
        }
        os << "  ]\n}\n";
        return os.str();
    }

    // Zero-dependency deterministic parser for stroke recipe JSON
    static bool parse_recipe_json(const std::string& json_text,
                                  std::vector<PasteStroke>& out_strokes,
                                  double* out_viscosity = nullptr,
                                  bool* out_blank = nullptr) {
        out_strokes.clear();
        auto find_num = [](const std::string& blk, const std::string& key, double& val) -> bool {
            std::string pat = "\"" + key + "\"";
            size_t p = blk.find(pat);
            if (p == std::string::npos) return false;
            p = blk.find(':', p + pat.size());
            if (p == std::string::npos) return false;
            ++p;
            while (p < blk.size() && (blk[p] == ' ' || blk[p] == '\t' || blk[p] == '\n' || blk[p] == '\r')) ++p;
            try {
                size_t used = 0;
                val = std::stod(blk.substr(p), &used);
                return used > 0;
            } catch (...) {
                return false;
            }
        };
        auto find_str = [](const std::string& blk, const std::string& key, std::string& val) -> bool {
            std::string pat = "\"" + key + "\"";
            size_t p = blk.find(pat);
            if (p == std::string::npos) return false;
            p = blk.find(':', p + pat.size());
            if (p == std::string::npos) return false;
            p = blk.find('"', p + 1);
            if (p == std::string::npos) return false;
            size_t q = blk.find('"', p + 1);
            if (q == std::string::npos) return false;
            val = blk.substr(p + 1, q - p - 1);
            return true;
        };

        // Parse top-level optional viscosity / blank_canvas before "strokes"
        size_t sp = json_text.find("\"strokes\"");
        std::string hdr = (sp == std::string::npos) ? json_text : json_text.substr(0, sp);
        if (out_viscosity) {
            double v = 0.0;
            if (find_num(hdr, "viscosity", v)) *out_viscosity = std::clamp(v, 0.0, 1.0);
        }
        if (out_blank) {
            size_t bp = hdr.find("\"blank_canvas\"");
            if (bp != std::string::npos) {
                size_t tp = hdr.find("true", bp);
                size_t fp = hdr.find("false", bp);
                if (tp != std::string::npos && (fp == std::string::npos || tp < fp)) *out_blank = true;
                else if (fp != std::string::npos) *out_blank = false;
            }
        }

        size_t pos = (sp == std::string::npos) ? 0 : sp;
        while (pos < json_text.size()) {
            size_t ob = json_text.find('{', pos);
            if (ob == std::string::npos) break;
            size_t cb = json_text.find('}', ob);
            if (cb == std::string::npos) break;
            std::string blk = json_text.substr(ob, cb - ob + 1);
            std::string op_s;
            PasteStroke s{};
            if (find_str(blk, "op", op_s) && parse_paste_brush_op(op_s, s.op)) {
                find_num(blk, "cx", s.center.x);
                find_num(blk, "cy", s.center.y);
                find_num(blk, "cz", s.center.z);
                find_num(blk, "r", s.radius);
                find_num(blk, "strength", s.strength);
                find_num(blk, "viscosity", s.viscosity);
                out_strokes.push_back(s);
            }
            pos = cb + 1;
        }
        return true;
    }

    size_t apply_recipe_file(const std::string& path) {
        std::ifstream is(path);
        if (!is) return 0;
        std::ostringstream ss;
        ss << is.rdbuf();
        std::vector<PasteStroke> strokes;
        parse_recipe_json(ss.str(), strokes);
        for (const auto& s : strokes) {
            apply_stroke(s, true);
        }
        return strokes.size();
    }

private:
    std::vector<uint32_t> edge_vid_;
    std::vector<uint32_t> edge_gen_;
    uint32_t cur_gen_ = 0u;
};

}  // namespace p2m
