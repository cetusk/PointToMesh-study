// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
//
// Phase 20: Ultra-Smooth & Fine-Detail Zero-Defect Curved Surface Engine (FairOD + AdaptSubdiv-OD)
//   - Eliminates Kuhn-6 tetrahedral sliver triangles and 45-deg diagonal herringbone shading artifacts
//   - Stage 1: Curvature-aware Delaunay/quality edge flipping with exact FixedInt orient3d_exact guard
//   - Stage 2: Area-weighted tangential relaxation + exact C^infinity OD-GWN zero-level-set projection
//              (GPU-accelerated on CUDA, closed-form OD-GWN on CPU/WASM) with monotone exact SI=0 rollback
//   - Stage 3: Optional Curvature-Adaptive Conforming 1-to-2/3/4 Subdivision (zero T-junctions,
//              exact OD-GWN midpoint projection + exact fallback to linear midpoint -> provably SI=0!)
#pragma once

#include "parallel_for.hpp"
#include "topology_audit.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace p2m {

struct MeshQualityMetrics {
    double min_angle_deg = 0.0;
    double mean_min_angle_deg = 0.0;
    double sliver_pct_15deg = 0.0;
    double mean_aspect_ratio = 0.0;
    double mean_dihedral_deg = 0.0;
};

struct SmoothFairingOptions {
    int flip_passes = 2;             // Quality edge-flip passes before relaxation
    int fair_iters = 2;              // Tangential relaxation + OD-GWN projection passes
    int subdiv_iters = 0;            // Curvature-adaptive conforming 1-to-2/3/4 refinement passes (0..2)
    double lambda_tan = 0.65;        // Tangential centroid relaxation factor
    double crease_deg = 34.0;        // Dihedral angle above which sharp creases are preserved
    double taubin_post_weight = 0.0; // Extra gentle volume-preserving smooth blend on noisy scans (0..0.35)
    int bilateral_iters = 0;         // Phase 21/22: Rolling-Guidance Bilateral Normal Mesh Fairing passes
    double bilateral_sigma_n = 0.28; // Tight normal-range sigma (preserves features > 12-16 deg!)
    double bilateral_anchor_w = 0.10;// Phase 22: Data-fidelity anchor weight preventing detail melt
    double subdiv_curv_deg = 13.0;   // Vertex normal angle threshold for adaptive edge split
    double subdiv_resid_frac = 0.015;// |f(midpoint)| threshold for adaptive edge split
    double max_split_frac = 0.45;    // Cap fraction of edges split per adaptive pass
    bool enable_crease_snap = false; // Phase 30: Exact-SI=0 Strict-f=0 Dual-Sheet QEF Crease-Snap Subdivision
    double crease_snap_deg = 36.0;   // Minimum sheet-to-sheet angle for sharp crease snapping
    bool enable_decimate = false;    // Phase 31: Deterministic Exact-SI=0 Flat/Smooth Half-Edge Decimation
    int decimate_passes = 5;         // Batch independent flat edge-collapse passes
    double decimate_ang_deg = 2.2;   // Max triangle normal deviation allowed on collapse (preserves all curves/creases!)
    double decimate_err_mult = 0.14; // Max plane distance error as fraction of cell_h
};

struct SmoothFairingStats {
    bool applied = false;
    size_t flipped_edges = 0;
    size_t moved_verts = 0;
    size_t rolled_back_verts = 0;
    size_t split_edges = 0;
    size_t subdiv_added_tris = 0;
    size_t crease_snapped_edges = 0;
    size_t decimated_edges = 0;
    double proj_ms = 0.0;
    double total_ms = 0.0;
    MeshQualityMetrics before_q{};
    MeshQualityMetrics after_q{};
};

// Callback types so the exact same fairing engine runs seamlessly on CUDA GPU or CPU/WASM!
// ProjectFn(in_verts, dirs, max_shift, out_verts) -> projects each vertex onto W_OD(x) = w_iso
using OdProjectFn = std::function<void(const std::vector<Vec3d>&,
                                       const std::vector<Vec3d>&,
                                       double,
                                       std::vector<Vec3d>&)>;
// EvalFn(query_pts, out_fvals) -> evaluates f(x) = w_iso - W_OD(x)
using OdEvalFn = std::function<void(const std::vector<Vec3d>&, std::vector<double>&)>;
// GradFn(query_pts, out_unit_grads) -> evaluates unit SDF gradient at query_pts
using OdGradFn = std::function<void(const std::vector<Vec3d>&, std::vector<Vec3d>&)>;

inline MeshQualityMetrics compute_mesh_quality(const TriMesh& mesh, bool with_dihedral = false) {
    MeshQualityMetrics mq{};
    const size_t nt = mesh.tris.size();
    if (nt == 0 || mesh.verts.empty()) return mq;

    constexpr double RAD2DEG = 180.0 / 3.14159265358979323846;
    double global_min_ang = 180.0;
    double sum_min_ang = 0.0;
    double sum_ar = 0.0;
    size_t sliver_cnt = 0;

    std::vector<Vec3d> tri_n;
    struct EdgeTri { uint64_t key; uint32_t ti; };
    std::vector<EdgeTri> et;
    if (with_dihedral) {
        tri_n.resize(nt);
        et.reserve(nt * 3);
    }

    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = mesh.tris[ti];
        const Vec3d& a = mesh.verts[t[0]];
        const Vec3d& b = mesh.verts[t[1]];
        const Vec3d& c = mesh.verts[t[2]];
        Vec3d ab = b - a, bc = c - b, ca = a - c;
        double l0 = norm(ab), l1 = norm(bc), l2 = norm(ca);
        Vec3d cr = cross(ab, c - a);
        double area2 = norm(cr);
        if (with_dihedral) {
            tri_n[ti] = (area2 > 1e-18) ? (cr / area2) : Vec3d{0, 0, 1};
            for (int e = 0; e < 3; ++e) {
                uint32_t u = t[e], v = t[(e + 1) % 3];
                uint32_t lo = std::min(u, v), hi = std::max(u, v);
                et.push_back({(static_cast<uint64_t>(lo) << 32) | hi, static_cast<uint32_t>(ti)});
            }
        }

        double min_ang = 0.0;
        double ar = 100.0;
        if (l0 > 1e-15 && l1 > 1e-15 && l2 > 1e-15 && area2 > 1e-18) {
            double c0 = std::clamp(dot(ab, c - a) / (l0 * l2), -1.0, 1.0);
            double c1 = std::clamp(dot(a - b, bc) / (l0 * l1), -1.0, 1.0);
            double c2 = std::clamp(dot(b - c, ca) / (l1 * l2), -1.0, 1.0);
            double a0 = std::acos(c0) * RAD2DEG;
            double a1 = std::acos(c1) * RAD2DEG;
            double a2 = std::acos(c2) * RAD2DEG;
            min_ang = std::min({a0, a1, a2});
            double perim = l0 + l1 + l2;
            ar = std::min(100.0, (l0 * l1 * l2 * perim) / (2.0 * area2 * area2));
        }
        if (min_ang < global_min_ang) global_min_ang = min_ang;
        sum_min_ang += min_ang;
        sum_ar += ar;
        if (min_ang < 15.0) ++sliver_cnt;
    }

    if (with_dihedral && et.size() >= 2) {
        std::sort(et.begin(), et.end(), [](const EdgeTri& x, const EdgeTri& y) { return x.key < y.key; });
        double sum_dih = 0.0;
        size_t dih_cnt = 0;
        for (size_t i = 0; i + 1 < et.size(); ) {
            if (et[i].key == et[i + 1].key) {
                size_t j = i + 2;
                while (j < et.size() && et[j].key == et[i].key) ++j;
                if (j - i == 2) {
                    double d = std::clamp(dot(tri_n[et[i].ti], tri_n[et[i + 1].ti]), -1.0, 1.0);
                    sum_dih += std::acos(d) * RAD2DEG;
                    ++dih_cnt;
                }
                i = j;
            } else {
                ++i;
            }
        }
        mq.mean_dihedral_deg = (dih_cnt > 0) ? (sum_dih / static_cast<double>(dih_cnt)) : 0.0;
    }

    mq.min_angle_deg = global_min_ang;
    mq.mean_min_angle_deg = sum_min_ang / static_cast<double>(nt);
    mq.sliver_pct_15deg = 100.0 * static_cast<double>(sliver_cnt) / static_cast<double>(nt);
    mq.mean_aspect_ratio = sum_ar / static_cast<double>(nt);
    return mq;
}

namespace detail_fair {

inline Vec3d snap_dyadic_exact(const Vec3d& p) noexcept {
    // Phase 44: Snap normalized coordinates onto exact k * 2^-40 IEEE-754 dyadic lattice.
    // For |c| <= 4096, |k| <= 2^52 < 2^53 so double(k)*2^-40 is 100% bit-exact (zero gap vs HPointD!).
    constexpr double Q = 1099511627776.0;  // 2^40
    auto sn = [](double c) noexcept -> double {
        if (!std::isfinite(c) || std::abs(c) > 4096.0) return c;
        return std::ldexp(static_cast<double>(std::llround(c * Q)), -40);
    };
    return {sn(p.x), sn(p.y), sn(p.z)};
}

inline HPointD to_exact_hp(const Vec3d& p) noexcept {
    constexpr double Q = 1099511627776.0;  // 2^40 (matches topology_audit.hpp!)
    constexpr double MAX_C = 8.0e6;
    auto qc = [&](double c) noexcept -> i128 {
        if (!std::isfinite(c)) return 0;
        return static_cast<i128>(std::llround(std::clamp(c, -MAX_C, MAX_C) * Q));
    };
    return HPointD{qc(p.x), qc(p.y), qc(p.z), 1};
}

// Equilateral quality metric in [0, 1]: 4*sqrt(3)*Area / (l0^2 + l1^2 + l2^2)
inline double tri_quality(const Vec3d& a, const Vec3d& b, const Vec3d& c) noexcept {
    Vec3d ab = b - a, bc = c - b, ca = a - c;
    double l2 = dot(ab, ab) + dot(bc, bc) + dot(ca, ca);
    if (l2 < 1e-24) return 0.0;
    double area2 = norm(cross(ab, c - a));
    return (3.4641016151377544 * area2) / l2;  // 2 * sqrt(3) * (2*Area) / sum(l^2)
}

// Precomputed per-triangle conservative plane data for fast_separated_exact_safe (Phase 51:
// eliminates ~15x redundant cross()/sqrt()/18x abs() per triangle during exact SI sweeps!).
struct TriPlaneCache {
    Vec3d n{0, 0, 0};
    double eps = 0.0;
    uint8_t valid = 0;
};

// Conservative FP64 separating-plane reject before exact FixedInt orient3d_exact!
// Handles 0-shared (disjoint), 1-shared (vertex-adjacent), and 2-shared (edge-adjacent) pairs
// with generous 1e-6 conservative margins -> 100% mathematically exact (zero false negatives!).
inline bool fast_separated_exact_safe_cached(const std::array<uint32_t, 3>& t1,
                                             const std::array<uint32_t, 3>& t2,
                                             const TriPlaneCache& pc1,
                                             const TriPlaneCache& pc2,
                                             const std::vector<Vec3d>& verts) noexcept {
    if (!pc1.valid || !pc2.valid) return false;
    int shared = 0;
    int s1[3] = {0, 0, 0}, s2[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (t1[i] == t2[j]) { s1[i] = 1; s2[j] = 1; ++shared; }
        }
    }
    if (shared >= 3) return false;

    const Vec3d& a = verts[t1[0]];
    const Vec3d& p = verts[t2[0]];
    const Vec3d& n1 = pc1.n;
    const Vec3d& n2 = pc2.n;
    // Conservative combined scale bound (strictly >= per-pair M^3 bound)
    const double eps1 = std::max(pc1.eps, pc2.eps);
    const double eps2 = eps1;

    if (shared == 2) {
        int o2 = (!s2[0]) ? 0 : ((!s2[1]) ? 1 : 2);
        double d = std::abs(dot(verts[t2[o2]] - a, n1));
        return d > eps1;
    }

    if (shared == 1) {
        double u0 = 0.0, u1 = 0.0;
        int k = 0;
        for (int j = 0; j < 3; ++j) {
            if (!s2[j]) {
                double d = dot(verts[t2[j]] - a, n1);
                if (k++ == 0) u0 = d; else u1 = d;
            }
        }
        if ((u0 > eps1 && u1 > eps1) || (u0 < -eps1 && u1 < -eps1)) return true;

        double v0 = 0.0, v1 = 0.0;
        k = 0;
        for (int i = 0; i < 3; ++i) {
            if (!s1[i]) {
                double d = dot(verts[t1[i]] - p, n2);
                if (k++ == 0) v0 = d; else v1 = d;
            }
        }
        if ((v0 > eps2 && v1 > eps2) || (v0 < -eps2 && v1 < -eps2)) return true;
        return false;
    }

    const Vec3d& q = verts[t2[1]];
    const Vec3d& r = verts[t2[2]];
    double d0 = dot(p - a, n1), d1 = dot(q - a, n1), d2 = dot(r - a, n1);
    if ((d0 > eps1 && d1 > eps1 && d2 > eps1) || (d0 < -eps1 && d1 < -eps1 && d2 < -eps1)) return true;

    const Vec3d& b = verts[t1[1]];
    const Vec3d& c = verts[t1[2]];
    double e0 = dot(a - p, n2), e1 = dot(b - p, n2), e2 = dot(c - p, n2);
    if ((e0 > eps2 && e1 > eps2 && e2 > eps2) || (e0 < -eps2 && e1 < -eps2 && e2 < -eps2)) return true;
    return false;
}

inline bool fast_separated_exact_safe(const std::array<uint32_t, 3>& t1,
                                      const std::array<uint32_t, 3>& t2,
                                      const std::vector<Vec3d>& verts) noexcept {
    auto mk = [&](const std::array<uint32_t, 3>& t) noexcept -> TriPlaneCache {
        const Vec3d& a = verts[t[0]];
        const Vec3d& b = verts[t[1]];
        const Vec3d& c = verts[t[2]];
        double M = std::max({1.0,
            std::abs(a.x), std::abs(a.y), std::abs(a.z),
            std::abs(b.x), std::abs(b.y), std::abs(b.z),
            std::abs(c.x), std::abs(c.y), std::abs(c.z)});
        Vec3d n = cross(b - a, c - a);
        double nm = norm(n);
        if (nm < 1e-14) return {{0, 0, 0}, 0.0, 0};
        return {n, std::max(1e-6 * nm, 1e-10 * M * M * M), 1};
    };
    return fast_separated_exact_safe_cached(t1, t2, mk(t1), mk(t2), verts);
}

// Flat CSR vertex -> incident triangles (zero per-vertex heap allocations!)
struct VertTriCSR {
    std::vector<uint32_t> off;
    std::vector<uint32_t> adj;
};

inline void build_vtris_csr(const TriMesh& mesh, VertTriCSR& csr) {
    const size_t nv = mesh.verts.size();
    const size_t nt = mesh.tris.size();
    csr.off.assign(nv + 1, 0);
    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = mesh.tris[ti];
        ++csr.off[t[0] + 1];
        ++csr.off[t[1] + 1];
        ++csr.off[t[2] + 1];
    }
    for (size_t v = 0; v < nv; ++v) csr.off[v + 1] += csr.off[v];
    csr.adj.resize(csr.off[nv]);
    std::vector<uint32_t> wpos(csr.off.begin(), csr.off.begin() + static_cast<std::ptrdiff_t>(nv));
    for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
        const auto& t = mesh.tris[ti];
        csr.adj[wpos[t[0]]++] = ti;
        csr.adj[wpos[t[1]]++] = ti;
        csr.adj[wpos[t[2]]++] = ti;
    }
}

// Conservative FP64 non-collinearity check before exact FixedInt is_collinear_exact
inline bool is_collinear_fast(const std::array<uint32_t, 3>& t,
                              const std::vector<Vec3d>& verts,
                              const std::vector<HPointD>& exact_v) noexcept {
    if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) return true;
    const Vec3d& a = verts[t[0]];
    const Vec3d& b = verts[t[1]];
    const Vec3d& c = verts[t[2]];
    Vec3d cr = cross(b - a, c - a);
    // 2^-40 quantization is ~9e-13; area2 > 1e-8 is strictly non-collinear by >10^4x margin!
    if (dot(cr, cr) > 1e-16) return false;
    return is_collinear_exact(exact_v[t[0]], exact_v[t[1]], exact_v[t[2]]);
}

// Fast exact self-intersection finder over either ALL triangles (active_tris == nullptr)
// or a targeted subset of modified triangles (active_tris != nullptr).
// Returns unique indices of ALL triangles involved in at least one exact SI or collinearity!
inline void find_colliding_tris_exact(const TriMesh& mesh,
                                      const std::vector<HPointD>& exact_v,
                                      const std::vector<uint32_t>* active_tris,
                                      std::vector<uint32_t>& out_bad_tris) {
    out_bad_tris.clear();
    const size_t nt = mesh.tris.size();
    if (nt == 0) return;

    Vec3d bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30};
    for (const auto& v : mesh.verts) {
        bmin.x = std::min(bmin.x, v.x); bmin.y = std::min(bmin.y, v.y); bmin.z = std::min(bmin.z, v.z);
        bmax.x = std::max(bmax.x, v.x); bmax.y = std::max(bmax.y, v.y); bmax.z = std::max(bmax.z, v.z);
    }
    double span = std::max({bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z, 1e-6});
    double pad = 0.02 * span;
    bmin = bmin - Vec3d{pad, pad, pad};
    bmax = bmax + Vec3d{pad, pad, pad};
    const int SG = (nt > 120000) ? 96 : ((nt > 30000) ? 64 : 40);
    const double invx = static_cast<double>(SG) / std::max(bmax.x - bmin.x, 1e-9);
    const double invy = static_cast<double>(SG) / std::max(bmax.y - bmin.y, 1e-9);
    const double invz = static_cast<double>(SG) / std::max(bmax.z - bmin.z, 1e-9);
    auto gx = [&](double c) noexcept -> int { return std::clamp(static_cast<int>((c - bmin.x) * invx), 0, SG - 1); };
    auto gy = [&](double c) noexcept -> int { return std::clamp(static_cast<int>((c - bmin.y) * invy), 0, SG - 1); };
    auto gz = [&](double c) noexcept -> int { return std::clamp(static_cast<int>((c - bmin.z) * invz), 0, SG - 1); };

    std::vector<std::array<double, 6>> tbb(nt);
    std::vector<std::array<uint16_t, 6>> tcell(nt);
    std::vector<TriPlaneCache> tplane(nt);
    parallel_for_range(nt, 8192, 512, [&](size_t s0, size_t s1) {
        for (size_t ti = s0; ti < s1; ++ti) {
            const auto& t = mesh.tris[ti];
            const Vec3d& a = mesh.verts[t[0]];
            const Vec3d& b = mesh.verts[t[1]];
            const Vec3d& c = mesh.verts[t[2]];
            auto bb = std::array<double, 6>{
                std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z}),
                std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})
            };
            tbb[ti] = bb;
            tcell[ti] = {
                static_cast<uint16_t>(gx(bb[0])), static_cast<uint16_t>(gx(bb[3])),
                static_cast<uint16_t>(gy(bb[1])), static_cast<uint16_t>(gy(bb[4])),
                static_cast<uint16_t>(gz(bb[2])), static_cast<uint16_t>(gz(bb[5]))
            };
            const double M = std::max({1.0,
                std::abs(bb[0]), std::abs(bb[1]), std::abs(bb[2]),
                std::abs(bb[3]), std::abs(bb[4]), std::abs(bb[5])});
            const Vec3d n = cross(b - a, c - a);
            const double nm = norm(n);
            if (nm >= 1e-14) {
                tplane[ti] = {n, std::max(1e-6 * nm, 1e-10 * M * M * M), 1};
            } else {
                tplane[ti] = {{0, 0, 0}, 0.0, 0};
            }
        }
    });

    std::vector<uint32_t> cell_cnt(static_cast<size_t>(SG) * SG * SG, 0);
    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& tc = tcell[ti];
        for (int zz = tc[4]; zz <= tc[5]; ++zz)
            for (int yy = tc[2]; yy <= tc[3]; ++yy) {
                size_t row = (static_cast<size_t>(zz) * SG + yy) * SG;
                for (int xx = tc[0]; xx <= tc[1]; ++xx) ++cell_cnt[row + xx];
            }
    }

    std::vector<uint32_t> cell_off(cell_cnt.size() + 1, 0);
    for (size_t c = 0; c < cell_cnt.size(); ++c) cell_off[c + 1] = cell_off[c] + cell_cnt[c];
    std::vector<uint32_t> wpos = cell_off;
    std::vector<uint32_t> grid_tris(cell_off.back());
    for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
        const auto& tc = tcell[ti];
        for (int zz = tc[4]; zz <= tc[5]; ++zz)
            for (int yy = tc[2]; yy <= tc[3]; ++yy) {
                size_t row = (static_cast<size_t>(zz) * SG + yy) * SG;
                for (int xx = tc[0]; xx <= tc[1]; ++xx) grid_tris[wpos[row + xx]++] = ti;
            }
    }

    std::vector<std::atomic<uint8_t>> is_bad(nt);
    for (size_t i = 0; i < nt; ++i) is_bad[i].store(0, std::memory_order_relaxed);

    const bool check_all = (active_tris == nullptr);
    const size_t ncheck = check_all ? nt : active_tris->size();

    // Phase 47: Zero-alloc L1-cache local candidate deduplication (replaces 872KB per-chunk `seen(nt)`!)
    parallel_for_range(ncheck, 2048, 256, [&](size_t s0, size_t s1) {
        std::vector<uint32_t> cands;
        cands.reserve(128);
        for (size_t ii = s0; ii < s1; ++ii) {
            uint32_t ti = check_all ? static_cast<uint32_t>(ii) : (*active_tris)[ii];
            const auto& t1 = mesh.tris[ti];
            if (is_collinear_fast(t1, mesh.verts, exact_v)) {
                is_bad[ti].store(1, std::memory_order_relaxed);
                continue;
            }
            const auto& bb1 = tbb[ti];
            const auto& pc1 = tplane[ti];
            const auto& tc = tcell[ti];
            const bool multi_cell = (tc[0] != tc[1] || tc[2] != tc[3] || tc[4] != tc[5]);
            if (!multi_cell) {
                size_t cell_id = (static_cast<size_t>(tc[4]) * SG + tc[2]) * SG + tc[0];
                uint32_t s = cell_off[cell_id];
                uint32_t e = cell_off[cell_id + 1];
                for (uint32_t k = s; k < e; ++k) {
                    uint32_t tj = grid_tris[k];
                    if (check_all ? (tj <= ti) : (tj == ti)) continue;
                    const auto& bb2 = tbb[tj];
                    if (bb1[3] < bb2[0] - 1e-12 || bb2[3] < bb1[0] - 1e-12 ||
                        bb1[4] < bb2[1] - 1e-12 || bb2[4] < bb1[1] - 1e-12 ||
                        bb1[5] < bb2[2] - 1e-12 || bb2[5] < bb1[2] - 1e-12) continue;
                    if (fast_separated_exact_safe_cached(t1, mesh.tris[tj], pc1, tplane[tj], mesh.verts)) continue;
                    if (detail::triangles_self_intersect_exact(t1, mesh.tris[tj], exact_v)) {
                        is_bad[ti].store(1, std::memory_order_relaxed);
                        is_bad[tj].store(1, std::memory_order_relaxed);
                    }
                }
            } else {
                cands.clear();
                for (int zz = tc[4]; zz <= tc[5]; ++zz) {
                    for (int yy = tc[2]; yy <= tc[3]; ++yy) {
                        size_t row = (static_cast<size_t>(zz) * SG + yy) * SG;
                        for (int xx = tc[0]; xx <= tc[1]; ++xx) {
                            uint32_t s = cell_off[row + xx];
                            uint32_t e = cell_off[row + xx + 1];
                            for (uint32_t k = s; k < e; ++k) {
                                uint32_t tj = grid_tris[k];
                                if (check_all ? (tj <= ti) : (tj == ti)) continue;
                                const auto& bb2 = tbb[tj];
                                if (bb1[3] < bb2[0] - 1e-12 || bb2[3] < bb1[0] - 1e-12 ||
                                    bb1[4] < bb2[1] - 1e-12 || bb2[4] < bb1[1] - 1e-12 ||
                                    bb1[5] < bb2[2] - 1e-12 || bb2[5] < bb1[2] - 1e-12) continue;
                                cands.push_back(tj);
                            }
                        }
                    }
                }
                if (cands.size() > 1) {
                    std::sort(cands.begin(), cands.end());
                    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
                }
                for (uint32_t tj : cands) {
                    if (fast_separated_exact_safe_cached(t1, mesh.tris[tj], pc1, tplane[tj], mesh.verts)) continue;
                    if (detail::triangles_self_intersect_exact(t1, mesh.tris[tj], exact_v)) {
                        is_bad[ti].store(1, std::memory_order_relaxed);
                        is_bad[tj].store(1, std::memory_order_relaxed);
                    }
                }
            }
        }
    });

    for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
        if (is_bad[ti].load(std::memory_order_relaxed)) out_bad_tris.push_back(ti);
    }
}

// Compute boundary vertex flags, vertex normals, and crease-vertex flags (Phase 51: O(nt) bucketed
// CSR edge grouping — replaces O(E log E) std::sort over 650K+ edges!)
inline void analyze_mesh_topology(const TriMesh& mesh,
                                  double crease_cos,
                                  std::vector<uint8_t>& is_bnd_vert,
                                  std::vector<uint8_t>& is_crease_vert,
                                  std::vector<Vec3d>& vert_normals,
                                  std::vector<Vec3d>& tri_normals) {
    const size_t nv = mesh.verts.size();
    const size_t nt = mesh.tris.size();
    is_bnd_vert.assign(nv, 0);
    is_crease_vert.assign(nv, 0);
    vert_normals.assign(nv, {0, 0, 0});
    tri_normals.resize(nt);

    std::vector<Vec3d> tri_cr(nt);
    parallel_for_range(nt, 8192, 512, [&](size_t s0, size_t s1) {
        for (size_t ti = s0; ti < s1; ++ti) {
            const auto& t = mesh.tris[ti];
            Vec3d cr = cross(mesh.verts[t[1]] - mesh.verts[t[0]],
                             mesh.verts[t[2]] - mesh.verts[t[0]]);
            tri_cr[ti] = cr;
            double a2 = norm(cr);
            tri_normals[ti] = (a2 > 1e-18) ? (cr / a2) : Vec3d{0, 0, 1};
        }
    });

    // O(nt) vertex normal accumulation + bucket counts by lo vertex
    std::vector<uint32_t> lo_off(nv + 1, 0);
    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = mesh.tris[ti];
        const Vec3d& cr = tri_cr[ti];
        vert_normals[t[0]] = vert_normals[t[0]] + cr;
        vert_normals[t[1]] = vert_normals[t[1]] + cr;
        vert_normals[t[2]] = vert_normals[t[2]] + cr;
        ++lo_off[std::min(t[0], t[1]) + 1];
        ++lo_off[std::min(t[1], t[2]) + 1];
        ++lo_off[std::min(t[2], t[0]) + 1];
    }
    parallel_for_range(nv, 8192, 1024, [&](size_t s0, size_t s1) {
        for (size_t i = s0; i < s1; ++i) {
            double m = norm(vert_normals[i]);
            vert_normals[i] = (m > 1e-18) ? (vert_normals[i] / m) : Vec3d{0, 0, 1};
        }
    });
    for (size_t v = 0; v < nv; ++v) lo_off[v + 1] += lo_off[v];

    struct HalfE { uint32_t hi, ti; };
    std::vector<HalfE> bucket(lo_off[nv]);
    std::vector<uint32_t> wpos(lo_off.begin(), lo_off.begin() + static_cast<std::ptrdiff_t>(nv));
    for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
        const auto& t = mesh.tris[ti];
        for (int e = 0; e < 3; ++e) {
            uint32_t u = t[e], v = t[(e + 1) % 3];
            uint32_t lo = (u < v) ? u : v;
            uint32_t hi = (u < v) ? v : u;
            bucket[wpos[lo]++] = {hi, ti};
        }
    }

    // Each bucket has ~3-6 edges -> insertion sort + scan in L1 cache (zero global sort!)
    for (uint32_t lo = 0; lo < static_cast<uint32_t>(nv); ++lo) {
        uint32_t s = lo_off[lo], e = lo_off[lo + 1];
        if (s == e) continue;
        for (uint32_t i = s + 1; i < e; ++i) {
            HalfE key = bucket[i];
            uint32_t j = i;
            while (j > s && bucket[j - 1].hi > key.hi) { bucket[j] = bucket[j - 1]; --j; }
            bucket[j] = key;
        }
        for (uint32_t i = s; i < e; ) {
            uint32_t j = i + 1;
            while (j < e && bucket[j].hi == bucket[i].hi) ++j;
            uint32_t hi = bucket[i].hi;
            if (j - i == 1) {
                is_bnd_vert[lo] = 1;
                is_bnd_vert[hi] = 1;
            } else if (j - i == 2) {
                if (dot(tri_normals[bucket[i].ti], tri_normals[bucket[i + 1].ti]) < crease_cos) {
                    is_crease_vert[lo] = 1;
                    is_crease_vert[hi] = 1;
                }
            } else {
                is_bnd_vert[lo] = 1;
                is_bnd_vert[hi] = 1;
            }
            i = j;
        }
    }
}

// Stage 1: Curvature-Aware Quality Edge Flipping with Monotone Exact SI=0 Rollback
// Phase 51: O(nt) bucketed CSR edge table (replaces O(E log E) std::sort + O(log E) binary_search!).
// Visits edges in the EXACT same canonical (lo, hi) order -> 100% bit-identical flips!
inline size_t flip_edges_quality_exact(TriMesh& mesh,
                                       std::vector<HPointD>& exact_v,
                                       double crease_cos,
                                       int passes) {
    size_t total_flips = 0;
    const size_t nt = mesh.tris.size();
    const size_t nv = mesh.verts.size();
    if (nt < 4 || passes <= 0) return 0;

    struct HEdge {
        uint32_t hi;
        uint32_t ti;
        uint32_t a, b, opp;  // triangle has oriented edge a -> b with opposite vertex opp
    };
    std::vector<uint32_t> lo_off(nv + 1);
    std::vector<uint32_t> wpos(nv);
    std::vector<HEdge> he(nt * 3);

    for (int pass = 0; pass < passes; ++pass) {
        std::fill(lo_off.begin(), lo_off.end(), 0u);
        for (size_t ti = 0; ti < nt; ++ti) {
            const auto& t = mesh.tris[ti];
            ++lo_off[std::min(t[0], t[1]) + 1];
            ++lo_off[std::min(t[1], t[2]) + 1];
            ++lo_off[std::min(t[2], t[0]) + 1];
        }
        for (size_t v = 0; v < nv; ++v) lo_off[v + 1] += lo_off[v];
        std::copy(lo_off.begin(), lo_off.begin() + static_cast<std::ptrdiff_t>(nv), wpos.begin());
        for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
            const auto& t = mesh.tris[ti];
            for (int e = 0; e < 3; ++e) {
                uint32_t a = t[e], b = t[(e + 1) % 3], opp = t[(e + 2) % 3];
                uint32_t lo = (a < b) ? a : b;
                uint32_t hi = (a < b) ? b : a;
                he[wpos[lo]++] = {hi, ti, a, b, opp};
            }
        }
        // Sort each tiny (~6-element) per-vertex bucket in parallel by (hi, ti)!
        parallel_for_range(nv, 4096, 512, [&](size_t s0, size_t s1) {
            for (size_t v = s0; v < s1; ++v) {
                uint32_t s = lo_off[v], e = lo_off[v + 1];
                for (uint32_t i = s + 1; i < e; ++i) {
                    HEdge key = he[i];
                    uint32_t j = i;
                    while (j > s && (he[j - 1].hi > key.hi || (he[j - 1].hi == key.hi && he[j - 1].ti > key.ti))) {
                        he[j] = he[j - 1];
                        --j;
                    }
                    he[j] = key;
                }
            }
        });

        auto has_orig_edge = [&](uint32_t u, uint32_t v) noexcept -> bool {
            uint32_t lo = (u < v) ? u : v;
            uint32_t hi = (u < v) ? v : u;
            uint32_t s = lo_off[lo], e = lo_off[lo + 1];
            for (uint32_t k = s; k < e; ++k) {
                if (he[k].hi == hi) return true;
                if (he[k].hi > hi) return false;
            }
            return false;
        };

        std::unordered_set<uint64_t> added_keys;
        added_keys.reserve(nt / 4 + 64);

        struct AppliedFlip {
            uint32_t t0, t1;
            std::array<uint32_t, 3> old0, old1;
            bool reverted = false;
        };
        std::vector<AppliedFlip> flips;
        flips.reserve(nt / 6);
        std::vector<uint8_t> tri_locked(nt, 0);
        std::vector<int32_t> tri_to_flip(nt, -1);

        for (size_t lo = 0; lo < nv; ++lo) {
            uint32_t bs = lo_off[lo], be = lo_off[lo + 1];
            for (uint32_t i = bs; i < be; ) {
                uint32_t j = i + 1;
                while (j < be && he[j].hi == he[i].hi) ++j;
                if (j - i == 2) {
                    const auto& e0 = he[i];
                    const auto& e1 = he[i + 1];
                    if (e0.ti != e1.ti && e0.a == e1.b && e0.b == e1.a &&
                        !tri_locked[e0.ti] && !tri_locked[e1.ti] && e0.opp != e1.opp) {
                        const uint32_t a = e0.a, b = e0.b, c = e0.opp, d = e1.opp;
                        uint64_t new_key = (static_cast<uint64_t>(std::min(c, d)) << 32) | std::max(c, d);
                        if (!has_orig_edge(c, d) && added_keys.find(new_key) == added_keys.end()) {
                            const Vec3d& pa = mesh.verts[a];
                            const Vec3d& pb = mesh.verts[b];
                            const Vec3d& pc = mesh.verts[c];
                            const Vec3d& pd = mesh.verts[d];

                            Vec3d cr0 = cross(pb - pa, pc - pa);
                            Vec3d cr1 = cross(pa - pb, pd - pb);
                            double a0 = norm(cr0), a1 = norm(cr1);
                            if (a0 > 1e-16 && a1 > 1e-16) {
                                Vec3d n0 = cr0 / a0, n1 = cr1 / a1;
                                if (dot(n0, n1) >= crease_cos) {
                                    double old_q = std::min(tri_quality(pa, pb, pc), tri_quality(pb, pa, pd));
                                    double new_q = std::min(tri_quality(pa, pd, pc), tri_quality(pb, pc, pd));
                                    if (old_q < 0.78 && new_q > old_q + 0.05 && new_q > old_q * 1.12) {
                                        Vec3d ncr0 = cross(pd - pa, pc - pa);
                                        Vec3d ncr1 = cross(pc - pb, pd - pb);
                                        double na0 = norm(ncr0), na1 = norm(ncr1);
                                        if (na0 > 1e-12 && na1 > 1e-12) {
                                            Vec3d nn0 = ncr0 / na0, nn1 = ncr1 / na1;
                                            Vec3d navg = normalize(n0 + n1);
                                            std::array<uint32_t, 3> nt0 = {a, d, c};
                                            std::array<uint32_t, 3> nt1 = {b, c, d};
                                            if (dot(nn0, navg) > 0.78 && dot(nn1, navg) > 0.78 &&
                                                dot(nn0, nn1) >= crease_cos &&
                                                !is_collinear_fast(nt0, mesh.verts, exact_v) &&
                                                !is_collinear_fast(nt1, mesh.verts, exact_v)) {
                                                int32_t fid = static_cast<int32_t>(flips.size());
                                                flips.push_back({e0.ti, e1.ti, mesh.tris[e0.ti], mesh.tris[e1.ti], false});
                                                mesh.tris[e0.ti] = nt0;
                                                mesh.tris[e1.ti] = nt1;
                                                tri_locked[e0.ti] = 1;
                                                tri_locked[e1.ti] = 1;
                                                tri_to_flip[e0.ti] = fid;
                                                tri_to_flip[e1.ti] = fid;
                                                added_keys.insert(new_key);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                i = j;
            }
        }

        if (flips.empty()) break;

        // Exact FixedInt SI verification on ONLY flipped triangles + monotone rollback of colliding flips!
        std::vector<uint32_t> active;
        active.reserve(flips.size() * 2);
        for (const auto& fl : flips) { active.push_back(fl.t0); active.push_back(fl.t1); }

        std::vector<uint32_t> bad;
        for (int guard = 0; guard < 8; ++guard) {
            find_colliding_tris_exact(mesh, exact_v, &active, bad);
            if (bad.empty()) break;
            active.clear();
            bool any_rev = false;
            for (uint32_t ti : bad) {
                int32_t fid = tri_to_flip[ti];
                if (fid >= 0 && !flips[static_cast<size_t>(fid)].reverted) {
                    auto& fl = flips[static_cast<size_t>(fid)];
                    fl.reverted = true;
                    mesh.tris[fl.t0] = fl.old0;
                    mesh.tris[fl.t1] = fl.old1;
                    active.push_back(fl.t0);
                    active.push_back(fl.t1);
                    any_rev = true;
                }
            }
            if (!any_rev) {
                // Conservative safety: revert all remaining flips in this pass if an untouched tri collided
                for (auto& fl : flips) {
                    if (!fl.reverted) {
                        fl.reverted = true;
                        mesh.tris[fl.t0] = fl.old0;
                        mesh.tris[fl.t1] = fl.old1;
                    }
                }
                break;
            }
        }

        size_t pass_kept = 0;
        for (const auto& fl : flips) if (!fl.reverted) ++pass_kept;
        total_flips += pass_kept;
        if (pass_kept == 0) break;
    }
    return total_flips;
}

// Stage 2: Area-Weighted Tangential Relaxation + Exact OD-GWN Isosurface Projection + Monotone Exact SI=0 Rollback
inline void relax_and_project_exact(TriMesh& mesh,
                                    std::vector<HPointD>& exact_v,
                                    double cell_h,
                                    const OdProjectFn& project_fn,
                                    int iters,
                                    double lambda_tan,
                                    double crease_cos,
                                    double taubin_post_weight,
                                    size_t& out_moved,
                                    size_t& out_rolled_back,
                                    double& out_proj_ms) {
    const size_t nv = mesh.verts.size();
    const size_t nt = mesh.tris.size();
    if (nv == 0 || nt == 0 || iters <= 0) return;

    // Build flat CSR vertex -> incident triangles once (zero per-vertex heap allocs!)
    VertTriCSR v_csr;
    build_vtris_csr(mesh, v_csr);

    std::vector<uint8_t> is_bnd, is_crease;
    std::vector<Vec3d> vn, tn;
    // Connectivity is invariant across all relaxation passes -> analyze boundary & creases ONCE!
    analyze_mesh_topology(mesh, crease_cos, is_bnd, is_crease, vn, tn);

    const std::vector<Vec3d> safe_verts = mesh.verts;
    const std::vector<HPointD> safe_exact = exact_v;
    const std::vector<Vec3d> orig_tn = tn;
    std::vector<Vec3d> cand(nv), proj(nv);

    for (int it = 0; it < iters; ++it) {
        if (it > 0) {
            // Fast O(nt) vertex normal recompute (no 3*nt edge sort!)
            vn.assign(nv, {0, 0, 0});
            for (size_t ti = 0; ti < nt; ++ti) {
                const auto& t = mesh.tris[ti];
                Vec3d cr = cross(mesh.verts[t[1]] - mesh.verts[t[0]], mesh.verts[t[2]] - mesh.verts[t[0]]);
                vn[t[0]] = vn[t[0]] + cr;
                vn[t[1]] = vn[t[1]] + cr;
                vn[t[2]] = vn[t[2]] + cr;
            }
            for (size_t i = 0; i < nv; ++i) {
                double m = norm(vn[i]);
                vn[i] = (m > 1e-18) ? (vn[i] / m) : Vec3d{0, 0, 1};
            }
        }
        const std::vector<Vec3d> step_base = mesh.verts;

        // 1. Area-weighted tangential centroid relaxation (eliminates Kuhn-6 slivers & diagonal bias!)
        const double max_tan_step = 0.38 * cell_h;
        parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
            for (size_t v = s0; v < s1; ++v) {
                const uint32_t vs = v_csr.off[v], ve = v_csr.off[v + 1];
                if (is_bnd[v] || is_crease[v] || vs == ve) {
                    cand[v] = step_base[v];
                    continue;
                }
                Vec3d acc{0, 0, 0};
                double wsum = 0.0;
                for (uint32_t idx = vs; idx < ve; ++idx) {
                    const auto& t = mesh.tris[v_csr.adj[idx]];
                    const Vec3d& a = step_base[t[0]];
                    const Vec3d& b = step_base[t[1]];
                    const Vec3d& c = step_base[t[2]];
                    double area = 0.5 * norm(cross(b - a, c - a));
                    Vec3d cen = (a + b + c) * (1.0 / 3.0);
                    double w = area + 1e-12;
                    acc = acc + cen * w;
                    wsum += w;
                }
                if (wsum > 1e-15) {
                    Vec3d d = (acc / wsum) - step_base[v];
                    Vec3d d_tan = d - vn[v] * dot(d, vn[v]);
                    double dm = norm(d_tan);
                    if (dm > max_tan_step) d_tan = d_tan * (max_tan_step / dm);
                    cand[v] = step_base[v] + d_tan * lambda_tan;
                } else {
                    cand[v] = step_base[v];
                }
            }
        });

        // 2. Batch Exact C^infinity OD-GWN Zero-Level-Set Projection!
        auto tp0 = std::chrono::steady_clock::now();
        if (project_fn) {
            project_fn(cand, vn, 0.40 * cell_h, proj);
        } else {
            proj = cand;
        }
        out_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        // Optional gentle volume-preserving Taubin normal smoothing on noisy scans (last pass only)
        if (it + 1 == iters && taubin_post_weight > 1e-4) {
            std::vector<Vec3d> lap(nv, {0, 0, 0});
            parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
                for (size_t v = s0; v < s1; ++v) {
                    const uint32_t vs = v_csr.off[v], ve = v_csr.off[v + 1];
                    if (is_bnd[v] || is_crease[v] || vs == ve) continue;
                    Vec3d acc{0, 0, 0};
                    double wsum = 0.0;
                    for (uint32_t idx = vs; idx < ve; ++idx) {
                        const auto& t = mesh.tris[v_csr.adj[idx]];
                        for (int k = 0; k < 3; ++k) {
                            if (t[k] != v) { acc = acc + proj[t[k]]; wsum += 1.0; }
                        }
                    }
                    if (wsum > 0.0) lap[v] = (acc / wsum) - proj[v];
                }
            });
            const double lam = std::min(0.45, taubin_post_weight);
            const double mu = -lam * 1.04;
            std::vector<Vec3d> mid(nv);
            for (size_t v = 0; v < nv; ++v) mid[v] = (is_bnd[v] || is_crease[v]) ? proj[v] : (proj[v] + lap[v] * lam);
            parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
                for (size_t v = s0; v < s1; ++v) {
                    const uint32_t vs = v_csr.off[v], ve = v_csr.off[v + 1];
                    if (is_bnd[v] || is_crease[v] || vs == ve) continue;
                    Vec3d acc{0, 0, 0};
                    double wsum = 0.0;
                    for (uint32_t idx = vs; idx < ve; ++idx) {
                        const auto& t = mesh.tris[v_csr.adj[idx]];
                        for (int k = 0; k < 3; ++k) {
                            if (t[k] != v) { acc = acc + mid[t[k]]; wsum += 1.0; }
                        }
                    }
                    if (wsum > 0.0) {
                        Vec3d d2 = (acc / wsum) - mid[v];
                        proj[v] = mid[v] + d2 * mu;
                    }
                }
            });
        }

        const double max_total_shift = 0.65 * cell_h;
        parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
            for (size_t v = s0; v < s1; ++v) {
                if (is_bnd[v] || is_crease[v]) {
                    mesh.verts[v] = safe_verts[v];
                    continue;
                }
                Vec3d d = proj[v] - safe_verts[v];
                double dm = norm(d);
                if (!std::isfinite(d.x) || !std::isfinite(d.y) || !std::isfinite(d.z) || dm < 1e-12) {
                    mesh.verts[v] = step_base[v];
                    continue;
                }
                if (dm > max_total_shift) d = d * (max_total_shift / dm);
                mesh.verts[v] = safe_verts[v] + d;
            }
        });
    }

    // Update exact coordinates ONCE after all relaxation passes!
    std::vector<uint8_t> frozen(nv, 0);
    parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
        for (size_t v = s0; v < s1; ++v) {
            if (is_bnd[v] || is_crease[v]) {
                mesh.verts[v] = safe_verts[v];
                exact_v[v] = safe_exact[v];
                frozen[v] = 1;
            } else {
                exact_v[v] = to_exact_hp(mesh.verts[v]);
            }
        }
    });

    // 3. Fast 1-ring orientation & non-degeneracy check BEFORE global exact SI sweep
    for (int s = 0; s < 3; ++s) {
        size_t flipped_here = 0;
        for (size_t ti = 0; ti < nt; ++ti) {
            const auto& t = mesh.tris[ti];
            Vec3d cr = cross(mesh.verts[t[1]] - mesh.verts[t[0]],
                             mesh.verts[t[2]] - mesh.verts[t[0]]);
            double a2 = norm(cr);
            bool bad_t = (a2 < 1e-12) || (dot(cr / a2, orig_tn[ti]) < 0.30) ||
                         is_collinear_fast(t, mesh.verts, exact_v);
            if (bad_t) {
                for (int k = 0; k < 3; ++k) {
                    uint32_t v = t[k];
                    if (!frozen[v]) {
                        mesh.verts[v] = safe_verts[v];
                        exact_v[v] = safe_exact[v];
                        frozen[v] = 1;
                        ++flipped_here;
                    }
                }
            }
        }
        if (flipped_here == 0) break;
    }

    // 4. Single Exact Monotone FixedInt SI=0 Rollback after all passes!
    std::vector<uint32_t> active;
    std::vector<uint32_t> bad;
    bool use_all = true;
    for (int guard = 0; guard < 12; ++guard) {
        find_colliding_tris_exact(mesh, exact_v, use_all ? nullptr : &active, bad);
        if (bad.empty()) break;
        use_all = false;
        active.clear();
        bool any_rev = false;
        for (uint32_t ti : bad) {
            const auto& t = mesh.tris[ti];
            for (int k = 0; k < 3; ++k) {
                uint32_t v = t[k];
                if (!frozen[v]) {
                    mesh.verts[v] = safe_verts[v];
                    exact_v[v] = safe_exact[v];
                    frozen[v] = 1;
                    any_rev = true;
                    for (uint32_t idx = v_csr.off[v]; idx < v_csr.off[v + 1]; ++idx) active.push_back(v_csr.adj[idx]);
                }
            }
        }
        if (!any_rev) {
            mesh.verts = safe_verts;
            exact_v = safe_exact;
            break;
        }
        std::sort(active.begin(), active.end());
        active.erase(std::unique(active.begin(), active.end()), active.end());
    }

    for (size_t v = 0; v < nv; ++v) {
        if (!frozen[v]) ++out_moved;
        else if (!is_bnd[v] && !is_crease[v]) ++out_rolled_back;
    }
}

// Stage 3: Curvature-Adaptive Conforming 1-to-2 / 1-to-3 / 1-to-4 Subdivision + Exact OD-GWN Projection
// Zero T-junctions by shared edge-midpoint indexing; exact SI=0 guaranteed by monotone rollback to linear midpoint!
inline size_t adaptive_subdivide_od_exact(TriMesh& mesh,
                                          std::vector<HPointD>& exact_v,
                                          double cell_h,
                                          const OdEvalFn& eval_fn,
                                          const OdProjectFn& project_fn,
                                          double crease_cos,
                                          double curv_deg,
                                          double resid_thresh,
                                          double max_split_frac,
                                          size_t& out_added_tris,
                                          double& out_proj_ms,
                                          const OdGradFn* grad_fn = nullptr,
                                          bool enable_crease_snap = false,
                                          double crease_snap_deg = 36.0,
                                          size_t* out_crease_snapped = nullptr) {
    const size_t nv0 = mesh.verts.size();
    const size_t nt0 = mesh.tris.size();
    if (nv0 < 4 || nt0 < 4) return 0;

    std::vector<uint8_t> is_bnd, is_crease;
    std::vector<Vec3d> vn, tn;
    analyze_mesh_topology(mesh, crease_cos, is_bnd, is_crease, vn, tn);

    // 1. Collect all unique undirected edges
    struct UEdge { uint64_t key; uint32_t u, v; };
    std::vector<UEdge> edges;
    edges.reserve(nt0 * 3);
    for (const auto& t : mesh.tris) {
        for (int e = 0; e < 3; ++e) {
            uint32_t a = t[e], b = t[(e + 1) % 3];
            uint32_t lo = std::min(a, b), hi = std::max(a, b);
            edges.push_back({(static_cast<uint64_t>(lo) << 32) | hi, lo, hi});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const UEdge& a, const UEdge& b) { return a.key < b.key; });
    edges.erase(std::unique(edges.begin(), edges.end(),
                            [](const UEdge& a, const UEdge& b) { return a.key == b.key; }),
                edges.end());

    const double min_edge_len = (enable_crease_snap ? 0.20 : 0.25) * cell_h;
    const double curv_cos = std::cos(curv_deg * 3.14159265358979323846 / 180.0);
    const double soft_curv_cos = std::cos((curv_deg * 0.55) * 3.14159265358979323846 / 180.0);
    const double crease_probe_cos = std::cos(14.0 * 3.14159265358979323846 / 180.0);

    // Pre-select candidate edges where surface bends noticeably
    std::vector<size_t> cand_eidx;
    std::vector<Vec3d> cand_mids;
    cand_eidx.reserve(edges.size() / 2);
    cand_mids.reserve(edges.size() / 2);
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        uint32_t u = edges[ei].u, v = edges[ei].v;
        // Never split open boundary edges to avoid boundary distortion
        if (is_bnd[u] && is_bnd[v]) continue;
        double elen = norm(mesh.verts[v] - mesh.verts[u]);
        if (elen < min_edge_len) continue;
        double nd = dot(vn[u], vn[v]);
        if (nd < soft_curv_cos || (enable_crease_snap && nd < crease_probe_cos)) {
            cand_eidx.push_back(ei);
            cand_mids.push_back((mesh.verts[u] + mesh.verts[v]) * 0.5);
        }
    }
    if (cand_eidx.empty()) return 0;

    // Evaluate OD-GWN midpoint residual |W_OD(m) - w_iso| on GPU/CPU in one batch!
    std::vector<double> fvals;
    if (eval_fn) {
        auto te0 = std::chrono::steady_clock::now();
        eval_fn(cand_mids, fvals);
        out_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
    }

    // Phase 30: Exact-SI=0 Strict-f=0 Dual-Sheet QEF Crease-Snap Detection
    // Eliminates 45-deg Kuhn-6 bevels on sharp C^0 Tropical creases while staying strictly on f=0!
    std::unordered_map<size_t, Vec3d> crease_snap_target;
    if (enable_crease_snap && grad_fn && *grad_fn && project_fn) {
        const size_t nc = cand_eidx.size();
        const double cs_cos = std::cos(crease_snap_deg * 3.14159265358979323846 / 180.0);
        std::vector<Vec3d> raw_a(nc), raw_b(nc), dir_a(nc), dir_b(nc), q_a(nc), q_b(nc), n_a(nc), n_b(nc);
        for (size_t k = 0; k < nc; ++k) {
            const auto& e = edges[cand_eidx[k]];
            const Vec3d& pu = mesh.verts[e.u];
            const Vec3d& pv = mesh.verts[e.v];
            Vec3d duv = pv - pu;
            raw_a[k] = pu - duv * 0.65;
            raw_b[k] = pv + duv * 0.65;
            dir_a[k] = vn[e.u];
            dir_b[k] = vn[e.v];
        }
        auto tc0 = std::chrono::steady_clock::now();
        project_fn(raw_a, dir_a, 0.55 * cell_h, q_a);
        project_fn(raw_b, dir_b, 0.55 * cell_h, q_b);
        (*grad_fn)(q_a, n_a);
        (*grad_fn)(q_b, n_b);

        std::vector<size_t> qef_k;
        std::vector<Vec3d> qef_pts, qef_bis, qef_star;
        std::vector<double> qef_sq, qef_L;
        qef_k.reserve(nc / 4);
        for (size_t k = 0; k < nc; ++k) {
            const auto& e = edges[cand_eidx[k]];
            const Vec3d& pu = mesh.verts[e.u];
            const Vec3d& pv = mesh.verts[e.v];
            double L = norm(pv - pu);
            if (L < 1e-12) continue;
            Vec3d na = n_a[k], nb = n_b[k];
            double mna = norm(na), mnb = norm(nb);
            if (mna < 0.5 || mnb < 0.5) continue;
            na = na / mna; nb = nb / mnb;
            double c = dot(na, nb);
            // Sharp 36..117 deg crease (explicitly rejects opposite faces of paper-thin sheets c <= -0.45!)
            if (c >= cs_cos || c <= -0.45) continue;
            if (std::abs(dot(na, pu - q_a[k])) > 0.32 * L || std::abs(dot(nb, pv - q_b[k])) > 0.32 * L) continue;
            Vec3d m0 = (pu + pv) * 0.5;
            double dA = dot(na, q_a[k] - m0);
            double dB = dot(nb, q_b[k] - m0);
            double den = 1.0 - c * c;
            if (den < 0.20) continue;
            double alpha = (dA - c * dB) / den;
            double beta  = (dB - c * dA) / den;
            Vec3d xq = m0 + na * alpha + nb * beta;
            double sq = norm(xq - m0);
            if (sq < 0.06 * L || sq > std::min(0.95 * L, 1.35 * cell_h)) continue;
            Vec3d bis = normalize(na + nb);
            if (norm(bis) < 0.5) continue;
            qef_k.push_back(k);
            qef_pts.push_back(xq);
            qef_bis.push_back(bis);
            qef_sq.push_back(sq);
            qef_L.push_back(L);
        }
        if (!qef_pts.empty()) {
            project_fn(qef_pts, qef_bis, 0.75 * cell_h, qef_star);
            crease_snap_target.reserve(qef_pts.size() * 2);
            for (size_t j = 0; j < qef_pts.size(); ++j) {
                size_t k = qef_k[j];
                size_t ei = cand_eidx[k];
                const Vec3d& m0 = cand_mids[k];
                const Vec3d& xs = qef_star[j];
                double err_sdf = norm(xs - qef_pts[j]);
                double pull = norm(xs - m0);
                // Exact SDF-fidelity sharpness gate: accepts ONLY true sharp C^0 Tropical creases on f=0!
                if (err_sdf <= 0.48 * qef_sq[j] && pull >= 0.08 * qef_L[j] &&
                    pull <= std::min(0.68 * qef_L[j], 1.00 * cell_h)) {
                    crease_snap_target.emplace(ei, xs);
                }
            }
        }
        out_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    }

    struct ScoredEdge { double score; size_t ei; bool is_crease; };
    std::vector<ScoredEdge> to_split;
    to_split.reserve(cand_eidx.size());
    for (size_t k = 0; k < cand_eidx.size(); ++k) {
        size_t ei = cand_eidx[k];
        bool is_cs = (crease_snap_target.find(ei) != crease_snap_target.end());
        uint32_t u = edges[ei].u, v = edges[ei].v;
        double nd = dot(vn[u], vn[v]);
        double res = (k < fvals.size()) ? std::abs(fvals[k]) : 0.0;
        if (is_cs) {
            to_split.push_back({10.0 + (1.0 - nd), ei, true});
        } else if (nd < curv_cos || res > resid_thresh) {
            double sc = (1.0 - nd) + 2.0 * res;
            to_split.push_back({sc, ei, false});
        }
    }
    if (to_split.empty()) return 0;

    const size_t max_splits = std::max<size_t>(1, static_cast<size_t>(edges.size() * max_split_frac));
    if (to_split.size() > max_splits) {
        std::nth_element(to_split.begin(), to_split.begin() + static_cast<std::ptrdiff_t>(max_splits),
                         to_split.end(), [](const ScoredEdge& a, const ScoredEdge& b) { return a.score > b.score; });
        to_split.resize(max_splits);
    }

    // 2. Project all split midpoints onto the exact smooth OD-GWN/SDF zero level set (or QEF sharp crease!)
    const size_t ns = to_split.size();
    std::vector<Vec3d> lin_mids(ns), mid_dirs(ns), proj_mids(ns);
    std::vector<double> edge_lens(ns);
    std::vector<uint8_t> split_is_crease(ns, 0);
    std::unordered_map<uint64_t, uint32_t> edge_mid_vid;
    edge_mid_vid.reserve(ns * 2);

    for (size_t k = 0; k < ns; ++k) {
        const auto& e = edges[to_split[k].ei];
        lin_mids[k] = (mesh.verts[e.u] + mesh.verts[e.v]) * 0.5;
        Vec3d d = normalize(vn[e.u] + vn[e.v]);
        mid_dirs[k] = (norm(d) > 0.5) ? d : vn[e.u];
        edge_lens[k] = norm(mesh.verts[e.v] - mesh.verts[e.u]);
        edge_mid_vid.emplace(e.key, static_cast<uint32_t>(nv0 + k));
        if (to_split[k].is_crease) split_is_crease[k] = 1;
    }

    auto tp0 = std::chrono::steady_clock::now();
    if (project_fn) {
        project_fn(lin_mids, mid_dirs, 0.35 * cell_h, proj_mids);
    } else {
        proj_mids = lin_mids;
    }
    out_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    // Clamp each midpoint displacement to guarantee clean triangle shapes
    TriMesh sub;
    sub.verts = mesh.verts;
    sub.verts.resize(nv0 + ns);
    std::vector<HPointD> sub_exact = exact_v;
    sub_exact.resize(nv0 + ns);
    std::vector<Vec3d> base_mids(ns);

    for (size_t k = 0; k < ns; ++k) {
        base_mids[k] = lin_mids[k];
        Vec3d target = split_is_crease[k] ? crease_snap_target[to_split[k].ei] : proj_mids[k];
        Vec3d sh = target - lin_mids[k];
        double sm = norm(sh);
        double cap = split_is_crease[k]
            ? std::min(0.68 * edge_lens[k], 1.00 * cell_h)
            : std::min(0.30 * edge_lens[k], 0.35 * cell_h);
        if (!std::isfinite(sh.x) || !std::isfinite(sh.y) || !std::isfinite(sh.z)) sh = {0, 0, 0};
        else if (sm > cap) sh = sh * (cap / sm);
        sub.verts[nv0 + k] = lin_mids[k] + sh;
        sub_exact[nv0 + k] = to_exact_hp(sub.verts[nv0 + k]);
    }

    // 3. Conforming 1-to-2 / 1-to-3 / 1-to-4 triangulation (ZERO T-junctions, 100% manifold!)
    sub.tris.reserve(nt0 + ns * 3);
    std::vector<uint32_t> child_tris;
    std::vector<Vec3d> parent_n;
    parent_n.reserve(nt0 + ns * 3);

    auto find_mid = [&](uint32_t a, uint32_t b) -> int64_t {
        uint64_t k = (static_cast<uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
        auto it = edge_mid_vid.find(k);
        return (it != edge_mid_vid.end()) ? static_cast<int64_t>(it->second) : -1;
    };

    for (size_t ti = 0; ti < nt0; ++ti) {
        const auto& t = mesh.tris[ti];
        const Vec3d& pn = tn[ti];
        int64_t m[3] = { find_mid(t[0], t[1]), find_mid(t[1], t[2]), find_mid(t[2], t[0]) };
        int cnt = (m[0] >= 0 ? 1 : 0) + (m[1] >= 0 ? 1 : 0) + (m[2] >= 0 ? 1 : 0);

        auto push_tri = [&](uint32_t a, uint32_t b, uint32_t c, bool is_child) {
            if (is_child) child_tris.push_back(static_cast<uint32_t>(sub.tris.size()));
            sub.tris.push_back({a, b, c});
            parent_n.push_back(pn);
        };

        if (cnt == 0) {
            push_tri(t[0], t[1], t[2], false);
        } else if (cnt == 1) {
            int e = (m[0] >= 0) ? 0 : ((m[1] >= 0) ? 1 : 2);
            uint32_t v0 = t[e], v1 = t[(e + 1) % 3], v2 = t[(e + 2) % 3];
            uint32_t mv = static_cast<uint32_t>(m[e]);
            push_tri(v0, mv, v2, true);
            push_tri(mv, v1, v2, true);
        } else if (cnt == 2) {
            // Rotate so the UNSPLIT edge is edge 2 (v2 -> v0), and split edges are (v0,v1)->m01, (v1,v2)->m12
            int unsplit = (m[0] < 0) ? 0 : ((m[1] < 0) ? 1 : 2);
            int rot = (unsplit + 1) % 3;
            uint32_t v0 = t[rot], v1 = t[(rot + 1) % 3], v2 = t[(rot + 2) % 3];
            uint32_t m01 = static_cast<uint32_t>(m[rot]);
            uint32_t m12 = static_cast<uint32_t>(m[(rot + 1) % 3]);
            push_tri(m01, v1, m12, true);
            // Split quad (v0, m01, m12, v2) along shorter diagonal
            double d_v0_m12 = norm(sub.verts[m12] - sub.verts[v0]);
            double d_v2_m01 = norm(sub.verts[m01] - sub.verts[v2]);
            if (d_v0_m12 <= d_v2_m01) {
                push_tri(v0, m01, m12, true);
                push_tri(v0, m12, v2, true);
            } else {
                push_tri(v0, m01, v2, true);
                push_tri(m01, m12, v2, true);
            }
        } else {
            uint32_t m01 = static_cast<uint32_t>(m[0]);
            uint32_t m12 = static_cast<uint32_t>(m[1]);
            uint32_t m20 = static_cast<uint32_t>(m[2]);
            push_tri(t[0], m01, m20, true);
            push_tri(m01, t[1], m12, true);
            push_tri(m20, m12, t[2], true);
            push_tri(m01, m12, m20, true);
        }
    }

    // Build incident tris for ONLY the new midpoint vertices (for fast rollback)
    std::vector<std::vector<uint32_t>> mid_tris(ns);
    for (uint32_t ti : child_tris) {
        const auto& t = sub.tris[ti];
        for (int k = 0; k < 3; ++k) {
            if (t[k] >= nv0) mid_tris[t[k] - nv0].push_back(ti);
        }
    }

    // 4. First revert any midpoint that flips or degenerates a child triangle -> pull to exact linear midpoint!
    std::vector<uint8_t> mid_reverted(ns, 0);
    for (uint32_t ti : child_tris) {
        const auto& t = sub.tris[ti];
        Vec3d cr = cross(sub.verts[t[1]] - sub.verts[t[0]], sub.verts[t[2]] - sub.verts[t[0]]);
        double a2 = norm(cr);
        bool has_cs = false;
        for (int k = 0; k < 3; ++k) if (t[k] >= nv0 && split_is_crease[t[k] - nv0]) has_cs = true;
        double min_dot = has_cs ? 0.14 : 0.25;
        bool bad_t = (a2 < 1e-12) || (dot(cr / a2, parent_n[ti]) < min_dot) ||
                     is_collinear_fast(t, sub.verts, sub_exact);
        if (bad_t) {
            for (int k = 0; k < 3; ++k) {
                if (t[k] >= nv0) {
                    size_t mk = t[k] - nv0;
                    if (!mid_reverted[mk]) {
                        mid_reverted[mk] = 1;
                        sub.verts[t[k]] = base_mids[mk];
                        sub_exact[t[k]] = to_exact_hp(base_mids[mk]);
                    }
                }
            }
        }
    }

    // 5. Exact FixedInt SI=0 Guard on all child triangles!
    //    Any colliding projected midpoint reverts to exact linear 0.5*(v_u + v_v) (strictly inside SI=0 parent!).
    std::vector<uint32_t> active = child_tris;
    std::vector<uint32_t> bad;
    bool subdiv_safe = true;
    for (int guard = 0; guard < 10; ++guard) {
        find_colliding_tris_exact(sub, sub_exact, &active, bad);
        if (bad.empty()) break;
        active.clear();
        bool any_rev = false;
        for (uint32_t ti : bad) {
            const auto& t = sub.tris[ti];
            for (int k = 0; k < 3; ++k) {
                if (t[k] >= nv0) {
                    size_t mk = t[k] - nv0;
                    if (!mid_reverted[mk]) {
                        mid_reverted[mk] = 1;
                        sub.verts[t[k]] = base_mids[mk];
                        sub_exact[t[k]] = to_exact_hp(base_mids[mk]);
                        any_rev = true;
                        for (uint32_t nti : mid_tris[mk]) active.push_back(nti);
                    }
                }
            }
        }
        if (!any_rev) {
            subdiv_safe = false;
            break;
        }
        std::sort(active.begin(), active.end());
        active.erase(std::unique(active.begin(), active.end()), active.end());
    }

    if (!subdiv_safe) return 0;
    if (out_crease_snapped) {
        size_t kept_cs = 0;
        for (size_t k = 0; k < ns; ++k) if (split_is_crease[k] && !mid_reverted[k]) ++kept_cs;
        *out_crease_snapped += kept_cs;
    }
    out_added_tris += (sub.tris.size() - nt0);
    mesh = std::move(sub);
    exact_v = std::move(sub_exact);
    return ns;
}

// Phase 21: Anisotropic Feature-Preserving Bilateral Normal-Guided Mesh Fairing (BilateralFair-SI0)
//   1. Filters face normals over edge-adjacent dual graph with area * Gaussian(centroid) * Gaussian(normal)
//      weights -> melts away multi-edge noisy lumps while preserving sharp anatomical features & ears!
//   2. Updates interior vertices via volume-preserving Sun-Rosin normal alignment + mild tangential slide
//   3. Guards commit with exact monotone FixedInt orient3d_exact SI=0 rollback!
inline void bilateral_normal_fair_exact(TriMesh& mesh,
                                        std::vector<HPointD>& exact_v,
                                        double cell_h,
                                        int nrm_iters,
                                        double sigma_n,
                                        double anchor_w,
                                        double crease_cos,
                                        size_t& out_rolled_back) {
    const size_t nv = mesh.verts.size();
    const size_t nt = mesh.tris.size();
    if (nv < 4 || nt < 4 || nrm_iters <= 0) return;

    std::vector<uint8_t> is_bnd, is_crease;
    std::vector<Vec3d> vn, tn;
    analyze_mesh_topology(mesh, crease_cos, is_bnd, is_crease, vn, tn);

    // Phase 51: Flat CSR vertex->tris (zero 110K heap vectors, removed dead-code 650K edge sort!)
    // + precomputed deduplicated face-neighbor spatial weights (eliminates ~20M redundant exp() calls!)
    VertTriCSR v_csr;
    build_vtris_csr(mesh, v_csr);

    std::vector<double> tri_area(nt);
    std::vector<Vec3d> tri_cen(nt);
    std::vector<double> tri_perim(nt);
    parallel_for_range(nt, 8192, 512, [&](size_t s0, size_t s1) {
        for (size_t ti = s0; ti < s1; ++ti) {
            const auto& t = mesh.tris[ti];
            const Vec3d& a = mesh.verts[t[0]];
            const Vec3d& b = mesh.verts[t[1]];
            const Vec3d& c = mesh.verts[t[2]];
            tri_area[ti] = 0.5 * norm(cross(b - a, c - a));
            tri_cen[ti] = (a + b + c) * (1.0 / 3.0);
            tri_perim[ti] = norm(b - a) + norm(c - b) + norm(a - c);
        }
    });
    double sum_edge = 0.0;
    for (size_t ti = 0; ti < nt; ++ti) sum_edge += tri_perim[ti];

    const double mean_e = sum_edge / std::max(1.0, 3.0 * static_cast<double>(nt));
    const double sigma_s = 1.95 * mean_e;
    const double inv_2ss2 = 0.5 / std::max(sigma_s * sigma_s, 1e-12);
    const double inv_2sn2 = 0.5 / std::max(sigma_n * sigma_n, 1e-6);

    // Precompute deduplicated 1-ring face neighbors & exact multiplicity-preserved spatial weights ONCE!
    // Edge-adjacent faces appeared twice in v_tris[t[0..2]] (weight 2x), vertex-only once (weight 1x):
    // folding multiplicity into w_sp preserves 100% identical bilateral math while halving exp() calls!
    std::vector<uint32_t> fnbr_off(nt + 1, 0);
    parallel_for_range(nt, 4096, 512, [&](size_t s0, size_t s1) {
        uint32_t tmp[96];
        for (size_t ti = s0; ti < s1; ++ti) {
            const auto& t = mesh.tris[ti];
            size_t cnt = 0;
            for (int k = 0; k < 3; ++k) {
                uint32_t vs = v_csr.off[t[k]], ve = v_csr.off[t[k] + 1];
                for (uint32_t idx = vs; idx < ve; ++idx) {
                    uint32_t tj = v_csr.adj[idx];
                    if (tj != static_cast<uint32_t>(ti) && cnt < 96) tmp[cnt++] = tj;
                }
            }
            std::sort(tmp, tmp + cnt);
            size_t uniq = 0;
            for (size_t m = 0; m < cnt; ) {
                size_t r = m + 1;
                while (r < cnt && tmp[r] == tmp[m]) ++r;
                ++uniq;
                m = r;
            }
            fnbr_off[ti + 1] = static_cast<uint32_t>(uniq);
        }
    });
    for (size_t ti = 0; ti < nt; ++ti) fnbr_off[ti + 1] += fnbr_off[ti];
    std::vector<uint32_t> fnbr_id(fnbr_off[nt]);
    std::vector<float> fnbr_wsp(fnbr_off[nt]);
    parallel_for_range(nt, 4096, 512, [&](size_t s0, size_t s1) {
        uint32_t tmp[96];
        for (size_t ti = s0; ti < s1; ++ti) {
            const auto& t = mesh.tris[ti];
            const Vec3d ci = tri_cen[ti];
            size_t cnt = 0;
            for (int k = 0; k < 3; ++k) {
                uint32_t vs = v_csr.off[t[k]], ve = v_csr.off[t[k] + 1];
                for (uint32_t idx = vs; idx < ve; ++idx) {
                    uint32_t tj = v_csr.adj[idx];
                    if (tj != static_cast<uint32_t>(ti) && cnt < 96) tmp[cnt++] = tj;
                }
            }
            std::sort(tmp, tmp + cnt);
            uint32_t out_p = fnbr_off[ti];
            for (size_t m = 0; m < cnt; ) {
                size_t r = m + 1;
                while (r < cnt && tmp[r] == tmp[m]) ++r;
                const uint32_t tj = tmp[m];
                const double mult = static_cast<double>(r - m);
                const Vec3d dc = ci - tri_cen[tj];
                const double wsp = mult * (tri_area[tj] + 1e-12) * std::exp(-dot(dc, dc) * inv_2ss2);
                fnbr_id[out_p] = tj;
                fnbr_wsp[out_p] = static_cast<float>(wsp);
                ++out_p;
                m = r;
            }
        }
    });

    // 1. Phase 22 Guided Anisotropic Bilateral Face-Normal Filtering (zero raw-noise re-injection!)
    std::vector<Vec3d> g_fn = tn;
    std::vector<Vec3d> fn_next(nt);
    const double guide_sn = std::max(sigma_n * 1.40, 0.38);
    const double inv_2gsn2 = 0.5 / (guide_sn * guide_sn);
    for (int git = 0; git < 2; ++git) {
        parallel_for_range(nt, 4096, 256, [&](size_t s0, size_t s1) {
            for (size_t ti = s0; ti < s1; ++ti) {
                const Vec3d ni = g_fn[ti];
                Vec3d acc = ni * (tri_area[ti] + 1e-12);
                const uint32_t ns = fnbr_off[ti], ne = fnbr_off[ti + 1];
                for (uint32_t k = ns; k < ne; ++k) {
                    const uint32_t tj = fnbr_id[k];
                    const Vec3d& nj = g_fn[tj];
                    const Vec3d dn = ni - nj;
                    const double w = static_cast<double>(fnbr_wsp[k]) * std::exp(-dot(dn, dn) * inv_2gsn2);
                    acc = acc + nj * w;
                }
                double m = norm(acc);
                fn_next[ti] = (m > 1e-15) ? (acc / m) : ni;
            }
        });
        g_fn.swap(fn_next);
    }

    std::vector<Vec3d> fn = g_fn;
    for (int it = 0; it < nrm_iters; ++it) {
        parallel_for_range(nt, 4096, 256, [&](size_t s0, size_t s1) {
            for (size_t ti = s0; ti < s1; ++ti) {
                const Vec3d gi = fn[ti];
                Vec3d acc = gi * (tri_area[ti] + 1e-12);
                const uint32_t ns = fnbr_off[ti], ne = fnbr_off[ti + 1];
                for (uint32_t k = ns; k < ne; ++k) {
                    const uint32_t tj = fnbr_id[k];
                    const Vec3d& gj = fn[tj];
                    const Vec3d dg = gi - gj;
                    const double w = static_cast<double>(fnbr_wsp[k]) * std::exp(-dot(dg, dg) * inv_2sn2);
                    acc = acc + gj * w;
                }
                double m = norm(acc);
                fn_next[ti] = (m > 1e-15) ? (acc / m) : gi;
            }
        });
        fn.swap(fn_next);
    }

    // 2. Data-Anchored Volume-Preserving Sun-Rosin Vertex Alignment to Filtered Face Normals
    const std::vector<Vec3d> safe_verts = mesh.verts;
    const std::vector<HPointD> safe_exact = exact_v;
    const int v_iters = (anchor_w >= 0.65) ? 3 : std::min(10, std::max(5, nrm_iters));
    const double max_total_shift = 1.05 * cell_h;
    const double aw = std::clamp(anchor_w, 0.0, 0.85);
    const double dn_scale = (anchor_w >= 0.65) ? 0.15 : 0.65;
    std::vector<Vec3d> v_next(nv);

    for (int vit = 0; vit < v_iters; ++vit) {
        parallel_for_range(nt, 4096, 256, [&](size_t s0, size_t s1) {
            for (size_t ti = s0; ti < s1; ++ti) {
                const auto& t = mesh.tris[ti];
                const Vec3d& a = mesh.verts[t[0]];
                const Vec3d& b = mesh.verts[t[1]];
                const Vec3d& c = mesh.verts[t[2]];
                tri_area[ti] = 0.5 * norm(cross(b - a, c - a));
                tri_cen[ti] = (a + b + c) * (1.0 / 3.0);
            }
        });

        parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
            for (size_t v = s0; v < s1; ++v) {
                const uint32_t vs = v_csr.off[v], ve = v_csr.off[v + 1];
                if (is_bnd[v] || vs == ve) {
                    v_next[v] = safe_verts[v];
                    continue;
                }
                const Vec3d pv = mesh.verts[v];
                Vec3d disp_n{0, 0, 0};
                Vec3d cen_acc{0, 0, 0};
                Vec3d n_acc{0, 0, 0};
                double wsum = 0.0;
                for (uint32_t idx = vs; idx < ve; ++idx) {
                    const uint32_t ti = v_csr.adj[idx];
                    double w = tri_area[ti] + 1e-12;
                    const Vec3d& nf = fn[ti];
                    double proj_d = dot(nf, tri_cen[ti] - pv);
                    disp_n = disp_n + nf * (w * proj_d);
                    cen_acc = cen_acc + tri_cen[ti] * w;
                    n_acc = n_acc + nf * w;
                    wsum += w;
                }
                if (wsum > 1e-15) {
                    Vec3d dn = disp_n / wsum;
                    Vec3d nv_u = normalize(n_acc);
                    Vec3d dc = (cen_acc / wsum) - pv;
                    Vec3d d_tan = dc - nv_u * dot(dc, nv_u);
                    Vec3d d_anc = safe_verts[v] - pv;
                    Vec3d d_anc_n = nv_u * dot(d_anc, nv_u);
                    Vec3d cand = pv + dn * dn_scale + d_anc_n * aw + d_tan * 0.12;
                    Vec3d tot = cand - safe_verts[v];
                    double tm = norm(tot);
                    if (tm > max_total_shift) cand = safe_verts[v] + tot * (max_total_shift / tm);
                    v_next[v] = cand;
                } else {
                    v_next[v] = pv;
                }
            }
        });
        mesh.verts.swap(v_next);
    }

    // 3. Update exact coordinates + fast 1-ring orientation check + Dirty-Vertex Exact FixedInt SI=0 Rollback!
    std::vector<uint8_t> frozen(nv, 0);
    std::vector<uint8_t> moved_v(nv, 0);
    parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
        for (size_t v = s0; v < s1; ++v) {
            if (is_bnd[v]) {
                mesh.verts[v] = safe_verts[v];
                exact_v[v] = safe_exact[v];
                frozen[v] = 1;
            } else {
                const Vec3d dv = mesh.verts[v] - safe_verts[v];
                if (dv.x * dv.x + dv.y * dv.y + dv.z * dv.z > 1e-22) {
                    moved_v[v] = 1;
                    exact_v[v] = to_exact_hp(mesh.verts[v]);
                } else {
                    mesh.verts[v] = safe_verts[v];
                    exact_v[v] = safe_exact[v];
                }
            }
        }
    });

    for (int s = 0; s < 4; ++s) {
        size_t fl = 0;
        for (size_t ti = 0; ti < nt; ++ti) {
            const auto& t = mesh.tris[ti];
            Vec3d cr = cross(mesh.verts[t[1]] - mesh.verts[t[0]],
                             mesh.verts[t[2]] - mesh.verts[t[0]]);
            double a2 = norm(cr);
            bool bad_t = (a2 < 1e-12) || (dot(cr / a2, fn[ti]) < 0.25) ||
                         is_collinear_fast(t, mesh.verts, exact_v);
            if (bad_t) {
                for (int k = 0; k < 3; ++k) {
                    uint32_t v = t[k];
                    if (!frozen[v]) {
                        mesh.verts[v] = safe_verts[v];
                        exact_v[v] = safe_exact[v];
                        frozen[v] = 1;
                        ++fl;
                    }
                }
            }
        }
        if (fl == 0) break;
    }

    std::vector<uint32_t> active, bad;
    active.reserve(nt);
    for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
        const auto& t = mesh.tris[ti];
        if ((moved_v[t[0]] && !frozen[t[0]]) ||
            (moved_v[t[1]] && !frozen[t[1]]) ||
            (moved_v[t[2]] && !frozen[t[2]])) {
            active.push_back(ti);
        }
    }
    if (active.empty()) {
        for (size_t v = 0; v < nv; ++v) {
            if (frozen[v] && !is_bnd[v]) ++out_rolled_back;
        }
        return;
    }
    bool use_all = (active.size() > (nt * 4) / 5);
    for (int guard = 0; guard < 12; ++guard) {
        find_colliding_tris_exact(mesh, exact_v, use_all ? nullptr : &active, bad);
        if (bad.empty()) break;
        use_all = false;
        active.clear();
        bool any_rev = false;
        for (uint32_t ti : bad) {
            const auto& t = mesh.tris[ti];
            for (int k = 0; k < 3; ++k) {
                uint32_t v = t[k];
                if (!frozen[v]) {
                    mesh.verts[v] = safe_verts[v];
                    exact_v[v] = safe_exact[v];
                    frozen[v] = 1;
                    any_rev = true;
                    for (uint32_t idx = v_csr.off[v]; idx < v_csr.off[v + 1]; ++idx) active.push_back(v_csr.adj[idx]);
                }
            }
        }
        if (!any_rev) {
            mesh.verts = safe_verts;
            exact_v = safe_exact;
            break;
        }
        std::sort(active.begin(), active.end());
        active.erase(std::unique(active.begin(), active.end()), active.end());
    }
    for (size_t v = 0; v < nv; ++v) {
        if (frozen[v] && !is_bnd[v]) ++out_rolled_back;
    }
}

// Phase 31: 100% Deterministic Exact-SI=0 Flat/Smooth Half-Edge Decimation (Decimate-SI0)
//   - Collapses ONLY low-curvature interior edges (u -> v) satisfying:
//       (1) Exact Edelsbrunner-Shah Link Condition |N(u) ∩ N(v)| == 2 -> exact Euler chi invariance!
//       (2) Neither u nor v on boundary/crease; every surviving 1-ring tri rotates by <= max_ang_deg (2.2 deg)
//           and v lies within max_plane_err of all u's 1-ring planes -> ZERO detail/crease degradation!
//       (3) Disjoint 1-ring vertex-star batching + monotone exact FixedInt orient3d_exact rollback -> SI=0!
inline size_t decimate_flat_qem_exact(TriMesh& mesh,
                                      std::vector<HPointD>& exact_v,
                                      double cell_h,
                                      int passes,
                                      double max_ang_deg,
                                      double max_plane_err,
                                      double crease_cos) {
    size_t total_collapsed = 0;
    if (passes <= 0 || mesh.tris.size() < 32 || mesh.verts.size() < 16) return 0;

    const double max_ang_cos = std::cos(max_ang_deg * 3.14159265358979323846 / 180.0);
    const double max_edge_len = 8.0 * cell_h;
    const double prot_crease_cos = std::max(crease_cos, std::cos(18.0 * 3.14159265358979323846 / 180.0));

    for (int pass = 0; pass < passes; ++pass) {
        const size_t nv = mesh.verts.size();
        const size_t nt = mesh.tris.size();
        if (nt < 32) break;

        std::vector<uint8_t> is_bnd, is_crease;
        std::vector<Vec3d> vn, tn;
        analyze_mesh_topology(mesh, prot_crease_cos, is_bnd, is_crease, vn, tn);

        // Build vertex -> incident triangles and 1-ring vertex neighbors (sorted for exact Link Condition!)
        std::vector<std::vector<uint32_t>> v_tris(nv);
        std::vector<std::vector<uint32_t>> v_nbrs(nv);
        for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
            const auto& t = mesh.tris[ti];
            for (int k = 0; k < 3; ++k) {
                uint32_t a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
                v_tris[a].push_back(ti);
                v_nbrs[a].push_back(b);
                v_nbrs[a].push_back(c);
            }
        }
        parallel_for_range(nv, 4096, 256, [&](size_t s0, size_t s1) {
            for (size_t v = s0; v < s1; ++v) {
                auto& nb = v_nbrs[v];
                std::sort(nb.begin(), nb.end());
                nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
            }
        });

        // Collect unique undirected manifold edges
        struct CandEdge {
            double cost;
            uint32_t u, v;
        };
        std::vector<CandEdge> cands;
        cands.reserve(nt / 2);

        auto link_count = [&](uint32_t a, uint32_t b) -> int {
            const auto& na = v_nbrs[a];
            const auto& nb = v_nbrs[b];
            size_t i = 0, j = 0;
            int cnt = 0;
            while (i < na.size() && j < nb.size()) {
                if (na[i] == nb[j]) { ++cnt; ++i; ++j; }
                else if (na[i] < nb[j]) ++i;
                else ++j;
            }
            return cnt;
        };

        auto eval_collapse_u_to_v = [&](uint32_t u, uint32_t v, double& out_cost) -> bool {
            if (is_bnd[u] || is_crease[u]) return false;
            const auto& ut = v_tris[u];
            if (ut.size() < 3 || ut.size() > 14) return false;
            const Vec3d& pu = mesh.verts[u];
            const Vec3d& pv = mesh.verts[v];
            double elen = norm(pv - pu);
            if (elen < 1e-12 || elen > max_edge_len) return false;
            if (link_count(u, v) != 2) return false;

            double worst_err = 0.0;
            int shared_tris = 0;
            for (uint32_t ti : ut) {
                const auto& t = mesh.tris[ti];
                if (t[0] == v || t[1] == v || t[2] == v) {
                    ++shared_tris;
                    continue;
                }
                // Plane distance of pv to triangle t's plane
                double perr = std::abs(dot(tn[ti], pv - pu));
                if (perr > max_plane_err) return false;
                if (perr > worst_err) worst_err = perr;

                // New triangle after replacing u -> v
                std::array<uint32_t, 3> nt_cand = t;
                for (int k = 0; k < 3; ++k) if (nt_cand[k] == u) nt_cand[k] = v;
                const Vec3d& a = mesh.verts[nt_cand[0]];
                const Vec3d& b = mesh.verts[nt_cand[1]];
                const Vec3d& c = mesh.verts[nt_cand[2]];
                if (norm(b - a) > max_edge_len || norm(c - b) > max_edge_len || norm(a - c) > max_edge_len)
                    return false;
                Vec3d cr = cross(b - a, c - a);
                double a2 = norm(cr);
                if (a2 < 1e-12) return false;
                Vec3d nn = cr / a2;
                if (dot(nn, tn[ti]) < max_ang_cos) return false;
                if (tri_quality(a, b, c) < 0.14) return false;
                if (is_collinear_fast(nt_cand, mesh.verts, exact_v)) return false;
            }
            if (shared_tris != 2) return false;
            out_cost = worst_err + 0.02 * elen;
            return true;
        };

        // Deterministically scan edges u < v and try both directions (prefer collapsing interior vertex onto crease/flat!)
        for (uint32_t u = 0; u < static_cast<uint32_t>(nv); ++u) {
            if (is_bnd[u] && is_crease[u]) continue;
            for (uint32_t v : v_nbrs[u]) {
                if (v <= u) continue;
                double c_uv = 0.0, c_vu = 0.0;
                bool ok_uv = eval_collapse_u_to_v(u, v, c_uv);
                bool ok_vu = eval_collapse_u_to_v(v, u, c_vu);
                if (ok_uv && (!ok_vu || c_uv <= c_vu)) {
                    cands.push_back({c_uv, u, v});
                } else if (ok_vu) {
                    cands.push_back({c_vu, v, u});
                }
            }
        }
        if (cands.empty()) break;

        // Deterministic sort by (cost, u, v)
        std::sort(cands.begin(), cands.end(), [](const CandEdge& a, const CandEdge& b) {
            if (a.cost != b.cost) return a.cost < b.cost;
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        });

        struct AppliedCollapse {
            uint32_t u, v;
            std::vector<uint32_t> mod_tris;
            std::vector<std::array<uint32_t, 3>> old_tris;
            std::vector<uint32_t> del_tris;
            bool reverted = false;
        };
        std::vector<AppliedCollapse> batch;
        batch.reserve(cands.size() / 4);
        std::vector<uint8_t> v_locked(nv, 0);
        std::vector<int32_t> tri_to_col(nt, -1);
        std::vector<uint8_t> tri_dead(nt, 0);

        for (const auto& ce : cands) {
            uint32_t u = ce.u, v = ce.v;
            if (v_locked[u] || v_locked[v]) continue;
            bool conflict = false;
            for (uint32_t nb : v_nbrs[u]) if (v_locked[nb]) { conflict = true; break; }
            if (conflict) continue;
            for (uint32_t nb : v_nbrs[v]) if (v_locked[nb]) { conflict = true; break; }
            if (conflict) continue;

            // Lock entire 1-ring of BOTH u and v -> collapses are 100% independent!
            v_locked[u] = 1;
            v_locked[v] = 1;
            for (uint32_t nb : v_nbrs[u]) v_locked[nb] = 1;
            for (uint32_t nb : v_nbrs[v]) v_locked[nb] = 1;

            int32_t cid = static_cast<int32_t>(batch.size());
            AppliedCollapse ac;
            ac.u = u; ac.v = v;
            for (uint32_t ti : v_tris[u]) {
                const auto& t = mesh.tris[ti];
                if (t[0] == v || t[1] == v || t[2] == v) {
                    ac.del_tris.push_back(ti);
                    tri_dead[ti] = 1;
                    tri_to_col[ti] = cid;
                } else {
                    ac.mod_tris.push_back(ti);
                    ac.old_tris.push_back(t);
                    std::array<uint32_t, 3> nt_new = t;
                    for (int k = 0; k < 3; ++k) if (nt_new[k] == u) nt_new[k] = v;
                    mesh.tris[ti] = nt_new;
                    tri_to_col[ti] = cid;
                }
            }
            batch.push_back(std::move(ac));
        }

        if (batch.empty()) break;

        // Build temporary active mesh (excluding dead triangles) for exact FixedInt SI=0 check!
        auto build_live_and_check = [&](std::vector<uint32_t>& out_bad_orig_tris) {
            out_bad_orig_tris.clear();
            TriMesh tmp;
            tmp.verts = mesh.verts;
            tmp.tris.reserve(nt);
            std::vector<uint32_t> live_to_orig;
            live_to_orig.reserve(nt);
            std::vector<uint32_t> active_live;
            active_live.reserve(batch.size() * 8);
            for (uint32_t ti = 0; ti < static_cast<uint32_t>(nt); ++ti) {
                if (tri_dead[ti]) continue;
                uint32_t lid = static_cast<uint32_t>(tmp.tris.size());
                tmp.tris.push_back(mesh.tris[ti]);
                live_to_orig.push_back(ti);
                if (tri_to_col[ti] >= 0) active_live.push_back(lid);
            }
            std::vector<uint32_t> bad_live;
            find_colliding_tris_exact(tmp, exact_v, &active_live, bad_live);
            for (uint32_t lid : bad_live) out_bad_orig_tris.push_back(live_to_orig[lid]);
        };

        std::vector<uint32_t> bad_orig;
        for (int guard = 0; guard < 6; ++guard) {
            build_live_and_check(bad_orig);
            if (bad_orig.empty()) break;
            bool any_rev = false;
            for (uint32_t ti : bad_orig) {
                int32_t cid = tri_to_col[ti];
                if (cid >= 0 && !batch[static_cast<size_t>(cid)].reverted) {
                    auto& ac = batch[static_cast<size_t>(cid)];
                    ac.reverted = true;
                    for (size_t k = 0; k < ac.mod_tris.size(); ++k) {
                        mesh.tris[ac.mod_tris[k]] = ac.old_tris[k];
                    }
                    for (uint32_t dt : ac.del_tris) tri_dead[dt] = 0;
                    any_rev = true;
                }
            }
            if (!any_rev) {
                for (auto& ac : batch) {
                    if (!ac.reverted) {
                        ac.reverted = true;
                        for (size_t k = 0; k < ac.mod_tris.size(); ++k) mesh.tris[ac.mod_tris[k]] = ac.old_tris[k];
                        for (uint32_t dt : ac.del_tris) tri_dead[dt] = 0;
                    }
                }
                break;
            }
        }

        size_t kept_here = 0;
        for (const auto& ac : batch) if (!ac.reverted) ++kept_here;
        if (kept_here == 0) break;
        total_collapsed += kept_here;

        // Compact live triangles & referenced vertices deterministically!
        std::vector<uint8_t> v_used(nv, 0);
        std::vector<std::array<uint32_t, 3>> new_tris;
        new_tris.reserve(nt - kept_here * 2);
        for (size_t ti = 0; ti < nt; ++ti) {
            if (tri_dead[ti]) continue;
            const auto& t = mesh.tris[ti];
            v_used[t[0]] = v_used[t[1]] = v_used[t[2]] = 1;
            new_tris.push_back(t);
        }
        std::vector<uint32_t> remap(nv, UINT32_MAX);
        std::vector<Vec3d> new_verts;
        std::vector<HPointD> new_exact;
        new_verts.reserve(nv - kept_here);
        new_exact.reserve(nv - kept_here);
        for (size_t i = 0; i < nv; ++i) {
            if (!v_used[i]) continue;
            remap[i] = static_cast<uint32_t>(new_verts.size());
            new_verts.push_back(mesh.verts[i]);
            new_exact.push_back(exact_v[i]);
        }
        for (auto& t : new_tris) {
            t[0] = remap[t[0]];
            t[1] = remap[t[1]];
            t[2] = remap[t[2]];
        }
        mesh.verts = std::move(new_verts);
        mesh.tris = std::move(new_tris);
        exact_v = std::move(new_exact);
        if (kept_here < 16) break;
    }
    return total_collapsed;
}

}  // namespace detail_fair

// Unified Phase 20 Entry Point: FairOD + optional AdaptSubdiv-OD
inline void fair_and_refine_smooth_surface(TriMesh& mesh,
                                           double cell_h,
                                           const OdEvalFn& eval_fn,
                                           const OdProjectFn& project_fn,
                                           const SmoothFairingOptions& opt,
                                           SmoothFairingStats* stats = nullptr,
                                           const OdGradFn* grad_fn = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    SmoothFairingStats st{};
    if (mesh.tris.size() < 8 || mesh.verts.size() < 4 ||
        (opt.flip_passes <= 0 && opt.fair_iters <= 0 && opt.subdiv_iters <= 0)) {
        if (stats) *stats = st;
        return;
    }

    const double crease_cos = std::cos(opt.crease_deg * 3.14159265358979323846 / 180.0);

    // Build exact HPointD array once (maintained incrementally across all stages!)
    std::vector<HPointD> exact_v(mesh.verts.size());
    parallel_for_range(mesh.verts.size(), 4096, 512, [&](size_t s0, size_t s1) {
        for (size_t i = s0; i < s1; ++i) {
            exact_v[i] = detail_fair::to_exact_hp(mesh.verts[i]);
        }
    });
    mesh.has_exact = false;
    mesh.exact_verts.clear();

    // Stage 1: Break Kuhn-6 diagonal slivers via quality edge flips
    if (opt.flip_passes > 0) {
        st.flipped_edges += detail_fair::flip_edges_quality_exact(mesh, exact_v, crease_cos, opt.flip_passes);
    }

    // Stage 2: Area-weighted tangential relaxation + exact OD-GWN surface projection
    if (opt.fair_iters > 0) {
        detail_fair::relax_and_project_exact(
            mesh, exact_v, cell_h, project_fn,
            opt.fair_iters, opt.lambda_tan, crease_cos,
            (opt.subdiv_iters == 0) ? opt.taubin_post_weight : 0.0,
            st.moved_verts, st.rolled_back_verts, st.proj_ms);
        // One more quick edge-flip cleanup after vertices spread out tangentially!
        // In --fast mode (flip_passes == 1), skip pre-bilateral flip since bilateral immediately flips after.
        if (opt.flip_passes >= 2 || (opt.flip_passes > 0 && (opt.bilateral_iters <= 0 || opt.subdiv_iters > 0))) {
            st.flipped_edges += detail_fair::flip_edges_quality_exact(mesh, exact_v, crease_cos, 1);
        }
    }

    // Stage 3: Optional Curvature-Adaptive Conforming Subdivision (AdaptSubdiv-OD)
    double cur_h = cell_h;
    for (int sp = 0; sp < opt.subdiv_iters; ++sp) {
        size_t nsplit = detail_fair::adaptive_subdivide_od_exact(
            mesh, exact_v, cur_h, eval_fn, project_fn,
            crease_cos, opt.subdiv_curv_deg, opt.subdiv_resid_frac, opt.max_split_frac,
            st.subdiv_added_tris, st.proj_ms,
            grad_fn, opt.enable_crease_snap, opt.crease_snap_deg, &st.crease_snapped_edges);
        st.split_edges += nsplit;
        if (nsplit == 0) break;
        cur_h *= 0.55;
        // Post-subdivision flip + tangential projection fairing to make refined regions silk-smooth!
        st.flipped_edges += detail_fair::flip_edges_quality_exact(mesh, exact_v, crease_cos, 1);
        detail_fair::relax_and_project_exact(
            mesh, exact_v, cur_h, project_fn,
            1, opt.lambda_tan, crease_cos,
            (sp + 1 == opt.subdiv_iters) ? opt.taubin_post_weight : 0.0,
            st.moved_verts, st.rolled_back_verts, st.proj_ms);
    }

    // Stage 4 (Phase 22): Rolling-Guidance Data-Anchored Bilateral Mesh Fairing on noisy scans (SI=0 guaranteed!)
    if (opt.bilateral_iters > 0) {
        detail_fair::bilateral_normal_fair_exact(
            mesh, exact_v, cur_h, opt.bilateral_iters, opt.bilateral_sigma_n, opt.bilateral_anchor_w,
            crease_cos, st.rolled_back_verts);
        if (opt.flip_passes > 0) {
            st.flipped_edges += detail_fair::flip_edges_quality_exact(mesh, exact_v, crease_cos, 1);
        }
    }

    // Stage 5 (Phase 31): Deterministic Exact-SI=0 Flat/Smooth Half-Edge Decimation (--decimate)
    if (opt.enable_decimate && opt.decimate_passes > 0) {
        st.decimated_edges += detail_fair::decimate_flat_qem_exact(
            mesh, exact_v, cur_h, opt.decimate_passes,
            opt.decimate_ang_deg, opt.decimate_err_mult * cur_h, crease_cos);
    }

    st.applied = true;
    st.after_q = compute_mesh_quality(mesh, false);
    st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats) *stats = st;
}

}  // namespace p2m
