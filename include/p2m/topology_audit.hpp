// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_plane.hpp"
#include "mesh.hpp"

#include <algorithm>
#include <array>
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
    Vec3d u = b.to_double() - a.to_double();
    Vec3d v = c.to_double() - a.to_double();
    Vec3d n = cross(u, v);
    double ax = std::abs(n.x), ay = std::abs(n.y), az = std::abs(n.z);
    if (ax >= ay && ax >= az) return 0;
    if (ay >= az) return 1;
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
    // Check centroid of T1 inside T2 (handles identical or inscribed polygons sharing all vertices)
    if (interior_only) {
        // Test midpoints of non-shared edges
        for (int i = 0; i < 3; ++i) {
            const HPointD& p = T1[i];
            const HPointD& q = T1[(i + 1) % 3];
            HPointD mid{
                p.x * q.w + q.x * p.w,
                p.y * q.w + q.y * p.w,
                p.z * q.w + q.z * p.w,
                2 * p.w * q.w
            };
            mid.canonicalize();
            if (point_in_tri_2d_exact(mid, T2[0], T2[1], T2[2], drop_axis, true)) return true;
        }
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

}  // namespace detail

// Independent exact topology & self-intersection audit for any TriMesh.
inline TopologyAuditResult audit_mesh_exact(const TriMesh& mesh) {
    TopologyAuditResult res;
    res.num_verts = mesh.verts.size();
    res.num_tris = mesh.tris.size();
    if (res.num_tris == 0) return res;

    // Build exact HPointD array (either native exact vertices or 40-bit quantized doubles)
    std::vector<HPointD> exact_v(mesh.verts.size());
    if (mesh.has_exact && mesh.exact_verts.size() == mesh.verts.size()) {
        exact_v = mesh.exact_verts;
    } else {
        constexpr double Q = 1099511627776.0;  // 2^40
        for (size_t i = 0; i < mesh.verts.size(); ++i) {
            exact_v[i] = HPointD{
                static_cast<i128>(std::llround(mesh.verts[i].x * Q)),
                static_cast<i128>(std::llround(mesh.verts[i].y * Q)),
                static_cast<i128>(std::llround(mesh.verts[i].z * Q)),
                1
            };
        }
    }

    // 1. Degenerate triangles, signed volume, edge & half-edge incidence
    auto edge_key = [](uint32_t u, uint32_t v) noexcept -> uint64_t {
        uint32_t a = std::min(u, v), b = std::max(u, v);
        return (static_cast<uint64_t>(a) << 32) | b;
    };
    auto he_key = [](uint32_t u, uint32_t v) noexcept -> uint64_t {
        return (static_cast<uint64_t>(u) << 32) | v;
    };

    std::unordered_map<uint64_t, uint32_t> undir_edge_cnt;
    std::unordered_map<uint64_t, uint32_t> dir_he_cnt;
    undir_edge_cnt.reserve(mesh.tris.size() * 2);
    dir_he_cnt.reserve(mesh.tris.size() * 3);

    std::vector<std::vector<uint32_t>> vert_tris(mesh.verts.size());
    double vol6 = 0.0;

    for (uint32_t ti = 0; ti < mesh.tris.size(); ++ti) {
        const auto& t = mesh.tris[ti];
        if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0] ||
            is_collinear_exact(exact_v[t[0]], exact_v[t[1]], exact_v[t[2]])) {
            ++res.degenerate_tris;
        }
        const Vec3d& a = mesh.verts[t[0]];
        const Vec3d& b = mesh.verts[t[1]];
        const Vec3d& c = mesh.verts[t[2]];
        vol6 += dot(a, cross(b, c));

        for (int e = 0; e < 3; ++e) {
            uint32_t u = t[e], v = t[(e + 1) % 3];
            undir_edge_cnt[edge_key(u, v)]++;
            dir_he_cnt[he_key(u, v)]++;
            vert_tris[u].push_back(ti);
        }
    }
    res.signed_volume = vol6 / 6.0;

    for (const auto& [ek, cnt] : undir_edge_cnt) {
        if (cnt == 1) {
            ++res.boundary_edges;
        } else if (cnt > 2) {
            ++res.non_manifold_edges;
        } else {
            // cnt == 2: check opposite orientations (no duplicate directed half-edge)
            uint32_t u = static_cast<uint32_t>(ek >> 32);
            uint32_t v = static_cast<uint32_t>(ek & 0xffffffffu);
            auto it_uv = dir_he_cnt.find(he_key(u, v));
            auto it_vu = dir_he_cnt.find(he_key(v, u));
            if (it_uv == dir_he_cnt.end() || it_vu == dir_he_cnt.end() ||
                it_uv->second != 1 || it_vu->second != 1) {
                ++res.non_manifold_edges;
            }
        }
    }

    // Count non-manifold vertices (incident triangles around v must form 1 edge-connected fan)
    for (uint32_t v = 0; v < mesh.verts.size(); ++v) {
        const auto& vt = vert_tris[v];
        if (vt.empty()) continue;
        // Build local adjacency among incident triangles via shared edges incident to v
        std::unordered_map<uint32_t, std::vector<size_t>> nb_to_local;
        for (size_t li = 0; li < vt.size(); ++li) {
            const auto& t = mesh.tris[vt[li]];
            for (int k = 0; k < 3; ++k) {
                if (t[k] != v) nb_to_local[t[k]].push_back(li);
            }
        }
        std::vector<bool> vis(vt.size(), false);
        std::vector<size_t> q;
        q.push_back(0);
        vis[0] = true;
        size_t reached = 0;
        while (!q.empty()) {
            size_t cur = q.back(); q.pop_back();
            ++reached;
            const auto& t = mesh.tris[vt[cur]];
            for (int k = 0; k < 3; ++k) {
                if (t[k] == v) continue;
                for (size_t nxt : nb_to_local[t[k]]) {
                    if (!vis[nxt]) {
                        vis[nxt] = true;
                        q.push_back(nxt);
                    }
                }
            }
        }
        if (reached != vt.size()) {
            ++res.non_manifold_verts;
        }
    }

    // Connected components (vertex graph) and Euler characteristic V - E + F
    size_t used_verts = 0;
    std::vector<bool> vvis(mesh.verts.size(), false);
    for (uint32_t v = 0; v < mesh.verts.size(); ++v) {
        if (vert_tris[v].empty()) continue;
        ++used_verts;
    }
    for (uint32_t v = 0; v < mesh.verts.size(); ++v) {
        if (vert_tris[v].empty() || vvis[v]) continue;
        ++res.connected_components;
        std::vector<uint32_t> st = {v};
        vvis[v] = true;
        while (!st.empty()) {
            uint32_t u = st.back(); st.pop_back();
            for (uint32_t ti : vert_tris[u]) {
                for (uint32_t w : mesh.tris[ti]) {
                    if (!vvis[w]) {
                        vvis[w] = true;
                        st.push_back(w);
                    }
                }
            }
        }
    }
    res.euler_chi = static_cast<int64_t>(used_verts)
                  - static_cast<int64_t>(undir_edge_cnt.size())
                  + static_cast<int64_t>(mesh.tris.size());

    // 2. Exact self-intersection audit via uniform grid broadphase + exact orient3d narrowphase
    double gx0 = 1e30, gy0 = 1e30, gz0 = 1e30;
    double gx1 = -1e30, gy1 = -1e30, gz1 = -1e30;
    std::vector<detail::BBox3> tbox(mesh.tris.size());
    for (size_t i = 0; i < mesh.tris.size(); ++i) {
        const auto& t = mesh.tris[i];
        const Vec3d& a = mesh.verts[t[0]];
        const Vec3d& b = mesh.verts[t[1]];
        const Vec3d& c = mesh.verts[t[2]];
        // Slight padding on double bbox to guarantee conservative broadphase for rational coords
        constexpr double eps = 1e-9;
        tbox[i] = {
            std::min({a.x, b.x, c.x}) - eps, std::min({a.y, b.y, c.y}) - eps, std::min({a.z, b.z, c.z}) - eps,
            std::max({a.x, b.x, c.x}) + eps, std::max({a.y, b.y, c.y}) + eps, std::max({a.z, b.z, c.z}) + eps
        };
        gx0 = std::min(gx0, tbox[i].minx); gy0 = std::min(gy0, tbox[i].miny); gz0 = std::min(gz0, tbox[i].minz);
        gx1 = std::max(gx1, tbox[i].maxx); gy1 = std::max(gy1, tbox[i].maxy); gz1 = std::max(gz1, tbox[i].maxz);
    }

    const int G = std::clamp(static_cast<int>(std::cbrt(static_cast<double>(mesh.tris.size()) * 2.0)), 8, 64);
    const double sx = std::max(gx1 - gx0, 1e-9);
    const double sy = std::max(gy1 - gy0, 1e-9);
    const double sz = std::max(gz1 - gz0, 1e-9);

    std::vector<std::vector<uint32_t>> grid(static_cast<size_t>(G) * G * G);
    for (uint32_t ti = 0; ti < mesh.tris.size(); ++ti) {
        int ix0 = std::clamp(static_cast<int>((tbox[ti].minx - gx0) / sx * G), 0, G - 1);
        int iy0 = std::clamp(static_cast<int>((tbox[ti].miny - gy0) / sy * G), 0, G - 1);
        int iz0 = std::clamp(static_cast<int>((tbox[ti].minz - gz0) / sz * G), 0, G - 1);
        int ix1 = std::clamp(static_cast<int>((tbox[ti].maxx - gx0) / sx * G), 0, G - 1);
        int iy1 = std::clamp(static_cast<int>((tbox[ti].maxy - gy0) / sy * G), 0, G - 1);
        int iz1 = std::clamp(static_cast<int>((tbox[ti].maxz - gz0) / sz * G), 0, G - 1);
        for (int iz = iz0; iz <= iz1; ++iz)
            for (int iy = iy0; iy <= iy1; ++iy)
                for (int ix = ix0; ix <= ix1; ++ix)
                    grid[(static_cast<size_t>(iz) * G + iy) * G + ix].push_back(ti);
    }

    std::unordered_set<uint64_t> tested;
    tested.reserve(mesh.tris.size() * 8);
    for (const auto& cell : grid) {
        const size_t m = cell.size();
        for (size_t a = 0; a < m; ++a) {
            uint32_t t1 = cell[a];
            for (size_t b = a + 1; b < m; ++b) {
                uint32_t t2 = cell[b];
                uint32_t lo = std::min(t1, t2), hi = std::max(t1, t2);
                uint64_t pk = (static_cast<uint64_t>(lo) << 32) | hi;
                if (!tested.insert(pk).second) continue;
                if (!tbox[lo].overlaps(tbox[hi])) continue;
                if (detail::triangles_self_intersect_exact(mesh.tris[lo], mesh.tris[hi], exact_v)) {
                    ++res.self_intersections;
                }
            }
        }
    }

    res.watertight = (res.boundary_edges == 0 && res.num_tris > 0);
    res.manifold_2 = (res.watertight && res.non_manifold_edges == 0 && res.non_manifold_verts == 0);
    return res;
}

}  // namespace p2m
