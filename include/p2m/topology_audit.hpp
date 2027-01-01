// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_plane.hpp"
#include "mesh.hpp"
#include "parallel_for.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace p2m {

struct TopologyAuditResult {
    size_t num_verts = 0;
    size_t num_tris = 0;
    size_t degenerate_tris = 0;
    size_t boundary_edges = 0;
    size_t non_manifold_edges = 0;
    size_t non_manifold_verts = 0;
    size_t self_intersections = 0;
    size_t connected_components = 0;
    int64_t euler_chi = 0;
    double signed_volume = 0.0;
    bool watertight = false;
    bool manifold_2 = false;
};

namespace detail {

// Fast double-based bounding box for spatial broadphase
struct BBox3 {
    double minx, miny, minz, maxx, maxy, maxz;
    bool overlaps(const BBox3& o) const noexcept {
        return minx <= o.maxx && maxx >= o.minx
            && miny <= o.maxy && maxy >= o.miny
            && minz <= o.maxz && maxz >= o.minz;
    }
};

// Exact 2D orientation on projected HPointD coordinates (drop_axis in {0,1,2})
inline int orient2d_proj_exact(const HPointD& a, const HPointD& b,
                               const HPointD& c, int drop_axis) noexcept {
    auto get = [](const HPointD& p, int ax) noexcept -> i128 {
        return ax == 0 ? p.x : (ax == 1 ? p.y : p.z);
    };
    const int ax0 = (drop_axis == 0) ? 1 : 0;
    const int ax1 = (drop_axis == 2) ? 1 : 2;
    const FixedInt<4> ux = mul128_exact(get(b, ax0), a.w) - mul128_exact(get(a, ax0), b.w);
    const FixedInt<4> uy = mul128_exact(get(b, ax1), a.w) - mul128_exact(get(a, ax1), b.w);
    const FixedInt<4> vx = mul128_exact(get(c, ax0), a.w) - mul128_exact(get(a, ax0), c.w);
    const FixedInt<4> vy = mul128_exact(get(c, ax1), a.w) - mul128_exact(get(a, ax1), c.w);
    const FixedInt<8> det = mul_exact(ux, vy) - mul_exact(uy, vx);
    int s = det.sign();
    // Canonical w > 0, so sign is unchanged
    return s;
}

inline int dominant_normal_axis(const HPointD& a, const HPointD& b, const HPointD& c) noexcept {
    // Phase 44: 100% exact FixedInt<8> cross-product axis selection (zero FP64 underflow risk!)
    auto diff = [](const HPointD& p, const HPointD& q) noexcept -> std::array<FixedInt<4>, 3> {
        return {
            mul128_exact(p.x, q.w) - mul128_exact(q.x, p.w),
            mul128_exact(p.y, q.w) - mul128_exact(q.y, p.w),
            mul128_exact(p.z, q.w) - mul128_exact(q.z, p.w)
        };
    };
    const auto u = diff(b, a);
    const auto v = diff(c, a);
    const FixedInt<8> cx = mul_exact(u[1], v[2]) - mul_exact(u[2], v[1]);
    const FixedInt<8> cy = mul_exact(u[2], v[0]) - mul_exact(u[0], v[2]);
    const FixedInt<8> cz = mul_exact(u[0], v[1]) - mul_exact(u[1], v[0]);
    const FixedInt<8> ax = cx.is_neg() ? -cx : cx;
    const FixedInt<8> ay = cy.is_neg() ? -cy : cy;
    const FixedInt<8> az = cz.is_neg() ? -cz : cz;
    if (!(ax < ay) && !(ax < az)) return 0;
    if (!(ay < az)) return 1;
    return 2;
}

// Check if 2D point p is strictly inside or on boundary of CCW/CW triangle (a,b,c)
inline bool point_in_tri_2d_exact(const HPointD& p, const HPointD& a,
                                  const HPointD& b, const HPointD& c,
                                  int drop_axis, bool strict) noexcept {
    int o = orient2d_proj_exact(a, b, c, drop_axis);
    if (o == 0) return false;
    int s0 = orient2d_proj_exact(a, b, p, drop_axis) * o;
    int s1 = orient2d_proj_exact(b, c, p, drop_axis) * o;
    int s2 = orient2d_proj_exact(c, a, p, drop_axis) * o;
    if (strict) return s0 > 0 && s1 > 0 && s2 > 0;
    return s0 >= 0 && s1 >= 0 && s2 >= 0;
}

// Check if open 2D segments (a,b) and (c,d) properly cross
inline bool seg_proper_cross_2d_exact(const HPointD& a, const HPointD& b,
                                      const HPointD& c, const HPointD& d,
                                      int drop_axis) noexcept {
    int o1 = orient2d_proj_exact(a, b, c, drop_axis);
    int o2 = orient2d_proj_exact(a, b, d, drop_axis);
    if (o1 == 0 || o2 == 0 || o1 == o2) return false;
    int o3 = orient2d_proj_exact(c, d, a, drop_axis);
    int o4 = orient2d_proj_exact(c, d, b, drop_axis);
    if (o3 == 0 || o4 == 0 || o3 == o4) return false;
    return true;
}

// Coplanar 2D triangle-triangle overlap (disjoint vertex sets: closed overlap; shared vertices: interior overlap)
inline bool coplanar_tri_overlap_exact(const std::array<HPointD, 3>& T1,
                                       const std::array<HPointD, 3>& T2,
                                       int drop_axis, bool interior_only) noexcept {
    // Test edge-edge proper crossings
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (seg_proper_cross_2d_exact(T1[i], T1[(i + 1) % 3],
                                          T2[j], T2[(j + 1) % 3], drop_axis)) {
                return true;
            }
        }
    }
    // Test vertex containment
    for (int i = 0; i < 3; ++i) {
        if (point_in_tri_2d_exact(T1[i], T2[0], T2[1], T2[2], drop_axis, interior_only)) return true;
        if (point_in_tri_2d_exact(T2[i], T1[0], T1[1], T1[2], drop_axis, interior_only)) return true;
    }
    // Check edge midpoints symmetrically (handles inscribed/identical coplanar triangles!)
    if (interior_only) {
        auto check_mids = [&](const std::array<HPointD, 3>& A, const std::array<HPointD, 3>& B) -> bool {
            for (int i = 0; i < 3; ++i) {
                const HPointD& p = A[i];
                const HPointD& q = A[(i + 1) % 3];
                HPointD mid{
                    p.x * q.w + q.x * p.w,
                    p.y * q.w + q.y * p.w,
                    p.z * q.w + q.z * p.w,
                    2 * p.w * q.w
                };
                mid.canonicalize();
                if (point_in_tri_2d_exact(mid, B[0], B[1], B[2], drop_axis, true)) return true;
            }
            return false;
        };
        if (check_mids(T1, T2) || check_mids(T2, T1)) return true;
    }
    return false;
}

// Exact check whether closed segment (p, q) intersects closed triangle (a, b, c)
// (when p, q are not coplanar with a,b,c)
inline bool seg_intersects_tri_exact(const HPointD& p, const HPointD& q,
                                     const HPointD& a, const HPointD& b,
                                     const HPointD& c, bool exclude_endpoints) noexcept {
    int sp = orient3d_exact(a, b, c, p);
    int sq = orient3d_exact(a, b, c, q);
    if (sp == 0 && sq == 0) {
        // Coplanar segment-triangle test
        int ax = dominant_normal_axis(a, b, c);
        if (!exclude_endpoints) {
            if (point_in_tri_2d_exact(p, a, b, c, ax, false) ||
                point_in_tri_2d_exact(q, a, b, c, ax, false)) return true;
        } else {
            if (point_in_tri_2d_exact(p, a, b, c, ax, true) ||
                point_in_tri_2d_exact(q, a, b, c, ax, true)) return true;
        }
        const HPointD tri[3] = {a, b, c};
        for (int i = 0; i < 3; ++i) {
            if (seg_proper_cross_2d_exact(p, q, tri[i], tri[(i + 1) % 3], ax)) return true;
        }
        return false;
    }
    if (exclude_endpoints && (sp == 0 || sq == 0)) return false;
    if ((sp > 0 && sq > 0) || (sp < 0 && sq < 0)) return false;

    // Orient segment so p is on negative side (or 0) and q is on positive side (or 0)
    const HPointD& P = (sp <= sq) ? p : q;
    const HPointD& Q = (sp <= sq) ? q : p;
    // Ray P -> Q pierces CCW triangle (a,b,c) from - to + iff
    // orient3d(P, Q, a, b), orient3d(P, Q, b, c), orient3d(P, Q, c, a) all have the same sign (>=0 or <=0)
    int o0 = orient3d_exact(P, Q, a, b);
    int o1 = orient3d_exact(P, Q, b, c);
    int o2 = orient3d_exact(P, Q, c, a);
    if (exclude_endpoints) {
        return (o0 > 0 && o1 > 0 && o2 > 0) || (o0 < 0 && o1 < 0 && o2 < 0);
    }
    bool all_nonneg = (o0 >= 0 && o1 >= 0 && o2 >= 0);
    bool all_nonpos = (o0 <= 0 && o1 <= 0 && o2 <= 0);
    return all_nonneg || all_nonpos;
}

// Exact triangle-triangle intersection test (handles 0, 1, 2, or 3 shared vertices).
inline bool triangles_self_intersect_exact(
    const std::array<uint32_t, 3>& i1,
    const std::array<uint32_t, 3>& i2,
    const std::vector<HPointD>& V) noexcept
{
    int shared = 0;
    int s1[3] = {-1, -1, -1};
    int s2[3] = {-1, -1, -1};
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            if (i1[a] == i2[b]) {
                s1[shared] = a;
                s2[shared] = b;
                ++shared;
            }
        }
    }
    const std::array<HPointD, 3> T1 = {V[i1[0]], V[i1[1]], V[i1[2]]};
    const std::array<HPointD, 3> T2 = {V[i2[0]], V[i2[1]], V[i2[2]]};

    if (shared == 3) return true;  // duplicate triangle

    if (shared == 2) {
        // Shared edge (u, v); remaining vertices are w1, w2.
        // Improper intersection iff coplanar AND w1, w2 on same side of edge (u,v).
        int r1 = 3 - s1[0] - s1[1];
        int r2 = 3 - s2[0] - s2[1];
        const HPointD& u = T1[s1[0]];
        const HPointD& v = T1[s1[1]];
        const HPointD& w1 = T1[r1];
        const HPointD& w2 = T2[r2];
        if (orient3d_exact(u, v, w1, w2) != 0) return false;
        int ax = dominant_normal_axis(u, v, w1);
        int o1 = orient2d_proj_exact(u, v, w1, ax);
        int o2 = orient2d_proj_exact(u, v, w2, ax);
        return (o1 * o2) > 0;
    }

    if (shared == 1) {
        // Shared vertex v; opposite edges (b1,c1) in T1 and (b2,c2) in T2.
        int a1 = s1[0], b1 = (a1 + 1) % 3, c1 = (a1 + 2) % 3;
        int a2 = s2[0], b2 = (a2 + 1) % 3, c2 = (a2 + 2) % 3;
        int d1_b = orient3d_exact(T1[0], T1[1], T1[2], T2[b2]);
        int d1_c = orient3d_exact(T1[0], T1[1], T1[2], T2[c2]);
        if (d1_b == 0 && d1_c == 0) {
            int ax = dominant_normal_axis(T1[0], T1[1], T1[2]);
            return coplanar_tri_overlap_exact(T1, T2, ax, true);
        }
        if (seg_intersects_tri_exact(T2[b2], T2[c2], T1[0], T1[1], T1[2], false)) return true;
        if (seg_intersects_tri_exact(T1[b1], T1[c1], T2[0], T2[1], T2[2], false)) return true;
        return false;
    }

    // shared == 0: disjoint vertex sets
    int d2[3] = {
        orient3d_exact(T1[0], T1[1], T1[2], T2[0]),
        orient3d_exact(T1[0], T1[1], T1[2], T2[1]),
        orient3d_exact(T1[0], T1[1], T1[2], T2[2])
    };
    if ((d2[0] > 0 && d2[1] > 0 && d2[2] > 0) ||
        (d2[0] < 0 && d2[1] < 0 && d2[2] < 0)) return false;

    if (d2[0] == 0 && d2[1] == 0 && d2[2] == 0) {
        int ax = dominant_normal_axis(T1[0], T1[1], T1[2]);
        return coplanar_tri_overlap_exact(T1, T2, ax, false);
    }

    int d1[3] = {
        orient3d_exact(T2[0], T2[1], T2[2], T1[0]),
        orient3d_exact(T2[0], T2[1], T2[2], T1[1]),
        orient3d_exact(T2[0], T2[1], T2[2], T1[2])
    };
    if ((d1[0] > 0 && d1[1] > 0 && d1[2] > 0) ||
        (d1[0] < 0 && d1[1] < 0 && d1[2] < 0)) return false;

    // At least one edge of T1 pierces T2 or one edge of T2 pierces T1
    for (int e = 0; e < 3; ++e) {
        if (seg_intersects_tri_exact(T1[e], T1[(e + 1) % 3], T2[0], T2[1], T2[2], false)) return true;
        if (seg_intersects_tri_exact(T2[e], T2[(e + 1) % 3], T1[0], T1[1], T1[2], false)) return true;
    }
    return false;
}

struct AuditPlaneCache {
    Vec3d n{0, 0, 0};
    double eps = 0.0;
    uint8_t valid = 0;
};

// Phase 50 / Phase 51: Conservative FP64 strict-separation filter (10^6x IEEE-754 + 2^-40 margin)
// using precomputed per-triangle planes (eliminates ~15x redundant cross()/sqrt() per triangle).
// Returns true ONLY when two triangles are mathematically guaranteed disjoint/non-overlapping;
// otherwise returns false so the exact FixedInt<13> predicate decides with zero false negatives.
inline bool audit_fast_separated_safe_cached(const std::array<uint32_t, 3>& t1,
                                             const std::array<uint32_t, 3>& t2,
                                             const AuditPlaneCache& pc1,
                                             const AuditPlaneCache& pc2,
                                             const std::vector<Vec3d>& verts) noexcept {
    if (!pc1.valid || !pc2.valid) return false;
    int shared = 0;
    bool s1[3] = {false, false, false};
    bool s2[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (t1[i] == t2[j]) { s1[i] = true; s2[j] = true; ++shared; }
        }
    }
    if (shared == 3) return false;
    const Vec3d& a = verts[t1[0]];
    const Vec3d& p = verts[t2[0]];
    const Vec3d& n1 = pc1.n;
    const Vec3d& n2 = pc2.n;
    const double eps1 = pc1.eps;
    const double eps2 = pc2.eps;

    if (shared == 2) {
        int o2 = (!s2[0]) ? 0 : ((!s2[1]) ? 1 : 2);
        return std::abs(dot(verts[t2[o2]] - a, n1)) > eps1;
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

}  // namespace detail

// Independent exact topology & self-intersection audit for any TriMesh.
inline TopologyAuditResult audit_mesh_exact(const TriMesh& mesh) {
    TopologyAuditResult res;
    res.num_verts = mesh.verts.size();
    res.num_tris = mesh.tris.size();
    if (res.num_tris == 0) return res;

    // Build exact HPointD array (native exact vertices OR scale-adaptive overflow-free dyadic integers!)
    // Phase 44: Eliminates hard 8e6 clamping & preserves bit-exact 2^40 dyadic grid for |coord| <= 4096.
    double max_abs_coord = 0.0;
    for (const auto& v : mesh.verts) {
        if (std::isfinite(v.x)) max_abs_coord = std::max(max_abs_coord, std::abs(v.x));
        if (std::isfinite(v.y)) max_abs_coord = std::max(max_abs_coord, std::abs(v.y));
        if (std::isfinite(v.z)) max_abs_coord = std::max(max_abs_coord, std::abs(v.z));
    }
    std::vector<HPointD> exact_v(mesh.verts.size());
    if (mesh.has_exact && mesh.exact_verts.size() == mesh.verts.size()) {
        exact_v = mesh.exact_verts;
    } else {
        int q_exp = 40;
        if (max_abs_coord > 4096.0) {
            int e_hi = 0;
            std::frexp(max_abs_coord, &e_hi);
            q_exp = std::max(0, 52 - e_hi);
        }
        const double Q = std::ldexp(1.0, q_exp);
        auto qcoord = [&](double c) noexcept -> i128 {
            if (!std::isfinite(c)) return 0;
            return static_cast<i128>(std::llround(c * Q));
        };
        parallel_for_range(mesh.verts.size(), 8192, 512, [&](size_t s0, size_t s1) {
            for (size_t i = s0; i < s1; ++i) {
                exact_v[i] = HPointD{qcoord(mesh.verts[i].x), qcoord(mesh.verts[i].y), qcoord(mesh.verts[i].z), 1};
            }
        });
    }
    const bool use_fp64_filter = (!mesh.has_exact && max_abs_coord <= 4096.0);
    const double M_coord = std::max(1.0, max_abs_coord);
    const double audit_scale_err = 1e-10 * M_coord * M_coord * M_coord;

    // 1. Phase 51: Degenerate triangles, signed volume, flat CSR vertex->tris & O(nt) bucketed half-edges
    //    (zero 150K per-vertex heap vectors, zero 900K global edge sort, zero per-vertex fan mallocs!)
    const size_t n_verts = mesh.verts.size();
    const size_t n_tris = mesh.tris.size();
    std::vector<uint32_t> vt_off(n_verts + 1, 0);
    std::vector<uint32_t> he_off(n_verts + 1, 0);
    double vol6 = 0.0;

    for (uint32_t ti = 0; ti < static_cast<uint32_t>(n_tris); ++ti) {
        const auto& t = mesh.tris[ti];
        if (t[0] >= n_verts || t[1] >= n_verts || t[2] >= n_verts) {
            ++res.degenerate_tris;
            continue;
        }
        const Vec3d& a = mesh.verts[t[0]];
        const Vec3d& b = mesh.verts[t[1]];
        const Vec3d& c = mesh.verts[t[2]];
        if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) {
            ++res.degenerate_tris;
        } else {
            Vec3d cr = cross(b - a, c - a);
            if (!use_fp64_filter || dot(cr, cr) <= 1e-16) {
                if (is_collinear_exact(exact_v[t[0]], exact_v[t[1]], exact_v[t[2]])) {
                    ++res.degenerate_tris;
                }
            }
        }
        vol6 += dot(a, cross(b, c));
        ++vt_off[t[0] + 1];
        ++vt_off[t[1] + 1];
        ++vt_off[t[2] + 1];
        ++he_off[std::min(t[0], t[1]) + 1];
        ++he_off[std::min(t[1], t[2]) + 1];
        ++he_off[std::min(t[2], t[0]) + 1];
    }
    res.signed_volume = vol6 / 6.0;

    for (size_t v = 0; v < n_verts; ++v) {
        vt_off[v + 1] += vt_off[v];
        he_off[v + 1] += he_off[v];
    }
    struct BucketHE { uint32_t hi; uint8_t fwd; };
    std::vector<uint32_t> vt_adj(vt_off[n_verts]);
    std::vector<BucketHE> he_adj(he_off[n_verts]);
    std::vector<uint32_t> vt_wp(vt_off.begin(), vt_off.begin() + static_cast<std::ptrdiff_t>(n_verts));
    std::vector<uint32_t> he_wp(he_off.begin(), he_off.begin() + static_cast<std::ptrdiff_t>(n_verts));

    for (uint32_t ti = 0; ti < static_cast<uint32_t>(n_tris); ++ti) {
        const auto& t = mesh.tris[ti];
        if (t[0] >= n_verts || t[1] >= n_verts || t[2] >= n_verts) continue;
        vt_adj[vt_wp[t[0]]++] = ti;
        vt_adj[vt_wp[t[1]]++] = ti;
        vt_adj[vt_wp[t[2]]++] = ti;
        for (int e = 0; e < 3; ++e) {
            uint32_t u = t[e], v = t[(e + 1) % 3];
            uint32_t lo = (u < v) ? u : v;
            uint32_t hi = (u < v) ? v : u;
            he_adj[he_wp[lo]++] = {hi, static_cast<uint8_t>(u < v ? 1 : 0)};
        }
    }

    std::atomic<size_t> uniq_e_a{0}, bnd_e_a{0}, nme_a{0}, nmv_a{0};
    parallel_for_range(n_verts, 4096, 512, [&](size_t s0, size_t s1) {
        size_t l_uniq = 0, l_bnd = 0, l_nme = 0, l_nmv = 0;
        std::vector<uint8_t> vis;
        std::vector<size_t> q;
        vis.reserve(32);
        q.reserve(32);
        for (size_t v = s0; v < s1; ++v) {
            // Edge incidence in tiny (~3-6 elem) bucket for lo == v
            uint32_t hs = he_off[v], he = he_off[v + 1];
            for (uint32_t i = hs + 1; i < he; ++i) {
                BucketHE key = he_adj[i];
                uint32_t j = i;
                while (j > hs && he_adj[j - 1].hi > key.hi) { he_adj[j] = he_adj[j - 1]; --j; }
                he_adj[j] = key;
            }
            for (uint32_t i = hs; i < he; ) {
                uint32_t j = i + 1;
                uint32_t nfwd = he_adj[i].fwd;
                while (j < he && he_adj[j].hi == he_adj[i].hi) { nfwd += he_adj[j].fwd; ++j; }
                const uint32_t cnt = j - i;
                ++l_uniq;
                if (cnt == 1) ++l_bnd;
                else if (cnt > 2 || nfwd != 1) ++l_nme;
                i = j;
            }
            // Non-manifold vertex fan connectivity check (zero per-vertex allocs!)
            const uint32_t vs = vt_off[v], ve = vt_off[v + 1];
            const size_t deg = ve - vs;
            if (deg == 0) continue;
            vis.assign(deg, 0);
            q.clear();
            q.push_back(0);
            vis[0] = 1;
            size_t reached = 0;
            while (!q.empty()) {
                size_t cur = q.back(); q.pop_back();
                ++reached;
                const auto& tc = mesh.tris[vt_adj[vs + cur]];
                uint32_t c0 = (tc[0] == v) ? tc[1] : tc[0];
                uint32_t c1 = (tc[2] == v) ? tc[1] : tc[2];
                if (tc[1] == v) { c0 = tc[0]; c1 = tc[2]; }
                for (size_t nxt = 0; nxt < deg; ++nxt) {
                    if (vis[nxt]) continue;
                    const auto& tn = mesh.tris[vt_adj[vs + nxt]];
                    if (tn[0] == c0 || tn[1] == c0 || tn[2] == c0 ||
                        tn[0] == c1 || tn[1] == c1 || tn[2] == c1) {
                        vis[nxt] = 1;
                        q.push_back(nxt);
                    }
                }
            }
            if (reached != deg) ++l_nmv;
        }
        uniq_e_a.fetch_add(l_uniq, std::memory_order_relaxed);
        bnd_e_a.fetch_add(l_bnd, std::memory_order_relaxed);
        nme_a.fetch_add(l_nme, std::memory_order_relaxed);
        nmv_a.fetch_add(l_nmv, std::memory_order_relaxed);
    });
    const size_t unique_undir_edges = uniq_e_a.load(std::memory_order_relaxed);
    res.boundary_edges = bnd_e_a.load(std::memory_order_relaxed);
    res.non_manifold_edges = nme_a.load(std::memory_order_relaxed);
    res.non_manifold_verts = nmv_a.load(std::memory_order_relaxed);

    // Connected components (vertex graph) and Euler characteristic V - E + F
    size_t used_verts = 0;
    std::vector<uint8_t> vvis(n_verts, 0);
    for (size_t v = 0; v < n_verts; ++v) {
        if (vt_off[v] != vt_off[v + 1]) ++used_verts;
    }
    std::vector<uint32_t> st;
    st.reserve(n_verts / 8 + 64);
    for (uint32_t v = 0; v < static_cast<uint32_t>(n_verts); ++v) {
        if (vt_off[v] == vt_off[v + 1] || vvis[v]) continue;
        ++res.connected_components;
        st.clear();
        st.push_back(v);
        vvis[v] = 1;
        while (!st.empty()) {
            uint32_t u = st.back(); st.pop_back();
            for (uint32_t idx = vt_off[u]; idx < vt_off[u + 1]; ++idx) {
                for (uint32_t w : mesh.tris[vt_adj[idx]]) {
                    if (w < n_verts && !vvis[w]) {
                        vvis[w] = 1;
                        st.push_back(w);
                    }
                }
            }
        }
    }
    res.euler_chi = static_cast<int64_t>(used_verts)
                  - static_cast<int64_t>(unique_undir_edges)
                  + static_cast<int64_t>(n_tris);

    // 2. Phase 50/51: Exact self-intersection audit via flat CSR uniform grid + precomputed planes
    double gx0 = 1e30, gy0 = 1e30, gz0 = 1e30;
    double gx1 = -1e30, gy1 = -1e30, gz1 = -1e30;
    std::vector<detail::BBox3> tbox(n_tris);
    std::vector<detail::AuditPlaneCache> tplane(use_fp64_filter ? n_tris : 0);
    const double box_eps = std::max(1e-9, max_abs_coord * 1e-11);
    parallel_for_range(n_tris, 8192, 512, [&](size_t s0, size_t s1) {
        for (size_t i = s0; i < s1; ++i) {
            const auto& t = mesh.tris[i];
            if (t[0] >= n_verts || t[1] >= n_verts || t[2] >= n_verts) {
                tbox[i] = {0, 0, 0, -1, -1, -1};
                continue;
            }
            const Vec3d& a = mesh.verts[t[0]];
            const Vec3d& b = mesh.verts[t[1]];
            const Vec3d& c = mesh.verts[t[2]];
            tbox[i] = {
                std::min({a.x, b.x, c.x}) - box_eps, std::min({a.y, b.y, c.y}) - box_eps, std::min({a.z, b.z, c.z}) - box_eps,
                std::max({a.x, b.x, c.x}) + box_eps, std::max({a.y, b.y, c.y}) + box_eps, std::max({a.z, b.z, c.z}) + box_eps
            };
            if (use_fp64_filter) {
                const Vec3d n = cross(b - a, c - a);
                const double nm = norm(n);
                if (nm >= 1e-14) {
                    tplane[i] = {n, std::max(1e-6 * nm, audit_scale_err), 1};
                } else {
                    tplane[i] = {{0, 0, 0}, 0.0, 0};
                }
            }
        }
    });
    for (size_t i = 0; i < n_tris; ++i) {
        if (tbox[i].minx > tbox[i].maxx) continue;
        gx0 = std::min(gx0, tbox[i].minx); gy0 = std::min(gy0, tbox[i].miny); gz0 = std::min(gz0, tbox[i].minz);
        gx1 = std::max(gx1, tbox[i].maxx); gy1 = std::max(gy1, tbox[i].maxy); gz1 = std::max(gz1, tbox[i].maxz);
    }

    const int G = std::clamp(static_cast<int>(std::cbrt(static_cast<double>(n_tris) * 2.0)), 8, 96);
    const double inv_sx = static_cast<double>(G) / std::max(gx1 - gx0, 1e-9);
    const double inv_sy = static_cast<double>(G) / std::max(gy1 - gy0, 1e-9);
    const double inv_sz = static_cast<double>(G) / std::max(gz1 - gz0, 1e-9);

    struct TriCells { int16_t ix0, iy0, iz0, ix1, iy1, iz1; };
    std::vector<TriCells> tcells(n_tris);
    parallel_for_range(n_tris, 8192, 512, [&](size_t s0, size_t s1) {
        for (size_t ti = s0; ti < s1; ++ti) {
            if (tbox[ti].minx > tbox[ti].maxx) {
                tcells[ti] = {0, 0, 0, -1, -1, -1};
                continue;
            }
            int ix0 = std::clamp(static_cast<int>((tbox[ti].minx - gx0) * inv_sx), 0, G - 1);
            int iy0 = std::clamp(static_cast<int>((tbox[ti].miny - gy0) * inv_sy), 0, G - 1);
            int iz0 = std::clamp(static_cast<int>((tbox[ti].minz - gz0) * inv_sz), 0, G - 1);
            int ix1 = std::clamp(static_cast<int>((tbox[ti].maxx - gx0) * inv_sx), 0, G - 1);
            int iy1 = std::clamp(static_cast<int>((tbox[ti].maxy - gy0) * inv_sy), 0, G - 1);
            int iz1 = std::clamp(static_cast<int>((tbox[ti].maxz - gz0) * inv_sz), 0, G - 1);
            tcells[ti] = {static_cast<int16_t>(ix0), static_cast<int16_t>(iy0), static_cast<int16_t>(iz0),
                          static_cast<int16_t>(ix1), static_cast<int16_t>(iy1), static_cast<int16_t>(iz1)};
        }
    });

    const size_t n_cells = static_cast<size_t>(G) * G * G;
    std::vector<uint32_t> cell_cnt(n_cells, 0);
    for (size_t ti = 0; ti < n_tris; ++ti) {
        const auto& c = tcells[ti];
        if (c.ix1 < c.ix0) continue;
        for (int iz = c.iz0; iz <= c.iz1; ++iz)
            for (int iy = c.iy0; iy <= c.iy1; ++iy) {
                const size_t row = (static_cast<size_t>(iz) * G + iy) * G;
                for (int ix = c.ix0; ix <= c.ix1; ++ix) ++cell_cnt[row + ix];
            }
    }
    std::vector<uint32_t> cell_off(n_cells + 1, 0);
    for (size_t c = 0; c < n_cells; ++c) cell_off[c + 1] = cell_off[c] + cell_cnt[c];
    std::vector<uint32_t> wpos = cell_off;
    std::vector<uint32_t> grid_tris(cell_off.back());
    for (uint32_t ti = 0; ti < static_cast<uint32_t>(n_tris); ++ti) {
        const auto& c = tcells[ti];
        if (c.ix1 < c.ix0) continue;
        for (int iz = c.iz0; iz <= c.iz1; ++iz)
            for (int iy = c.iy0; iy <= c.iy1; ++iy) {
                const size_t row = (static_cast<size_t>(iz) * G + iy) * G;
                for (int ix = c.ix0; ix <= c.ix1; ++ix) grid_tris[wpos[row + ix]++] = ti;
            }
    }

    // Collect only non-empty cells (m >= 2) so parallel chunks are load-balanced across the thin surface!
    std::vector<uint32_t> active_cells;
    active_cells.reserve(n_cells / 8 + 64);
    for (uint32_t ci = 0; ci < static_cast<uint32_t>(n_cells); ++ci) {
        if (cell_off[ci + 1] - cell_off[ci] >= 2) active_cells.push_back(ci);
    }

    std::atomic<size_t> si_cnt_atomic{0};
    parallel_for_range(active_cells.size(), 256, 32, [&](size_t s0, size_t s1) {
        size_t local_si = 0;
        for (size_t idx = s0; idx < s1; ++idx) {
            const uint32_t ci = active_cells[idx];
            const uint32_t beg = cell_off[ci];
            const uint32_t end = cell_off[ci + 1];
            const int16_t cx = static_cast<int16_t>(ci % G);
            const int16_t cy = static_cast<int16_t>((ci / G) % G);
            const int16_t cz = static_cast<int16_t>(ci / (static_cast<uint32_t>(G) * G));
            for (uint32_t a = beg; a < end; ++a) {
                const uint32_t t1 = grid_tris[a];
                const auto& c1 = tcells[t1];
                const auto& b1 = tbox[t1];
                for (uint32_t b = a + 1; b < end; ++b) {
                    const uint32_t t2 = grid_tris[b];
                    const auto& c2 = tcells[t2];
                    if (cx != std::max(c1.ix0, c2.ix0) ||
                        cy != std::max(c1.iy0, c2.iy0) ||
                        cz != std::max(c1.iz0, c2.iz0)) continue;
                    if (!b1.overlaps(tbox[t2])) continue;
                    if (use_fp64_filter &&
                        detail::audit_fast_separated_safe_cached(mesh.tris[t1], mesh.tris[t2], tplane[t1], tplane[t2], mesh.verts)) {
                        continue;
                    }
                    if (detail::triangles_self_intersect_exact(mesh.tris[t1], mesh.tris[t2], exact_v)) {
                        ++local_si;
                    }
                }
            }
        }
        if (local_si > 0) si_cnt_atomic.fetch_add(local_si, std::memory_order_relaxed);
    });
    res.self_intersections = si_cnt_atomic.load(std::memory_order_relaxed);

    res.watertight = (res.boundary_edges == 0 && res.num_tris > 0);
    res.manifold_2 = (res.watertight && res.non_manifold_edges == 0 && res.non_manifold_verts == 0);
    return res;
}

}  // namespace p2m
