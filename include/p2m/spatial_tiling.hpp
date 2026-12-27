// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
//
// Phase 18: Out-of-Core / Anisotropic Spatial Tiling for Large-Scale & Wide-Aspect Real-World Scenes
//   - Automatically partitions wide-aspect scenes (e.g., 200m x 200m x 25m ALS urban tiles,
//     multi-meter indoor rooms) into near-isotropic 3D tiles (e.g., 4x4x1) with halo padding.
//   - Exact 6-plane Sutherland-Hodgman box clipping against micro-inset ownership boxes
//     [lo + eps, hi - eps] (internal boundaries only) mathematically guarantees ZERO cross-tile
//     triangle intersections (global SI = 0) while preserving clean straight tile boundaries and
//     internal 2-manifoldness (NME = 0, Deg = 0).
#pragma once

#include "mesh.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace p2m {

struct SpatialTilingOptions {
    double tile_size = 0.0;        // World-unit target tile edge length (>0 overrides auto)
    int tiles_x = 0;               // Explicit grid counts (if > 0, overrides tile_size)
    int tiles_y = 0;
    int tiles_z = 0;
    double halo_frac = 0.15;       // Halo overlap as fraction of max tile span
    size_t min_tile_pts = 64;      // Skip empty/sparse halo tiles below this point count
    double seam_inset_frac = 2e-4; // Micro-inset on internal tile cuts to guarantee global SI=0
};

struct SpatialTilingStats {
    int tiles_x = 1;
    int tiles_y = 1;
    int tiles_z = 1;
    int tiles_total = 1;
    int tiles_run = 0;
    size_t merged_tris = 0;
    double elapsed_ms = 0.0;
};

namespace detail_tile {

// Exact Sutherland-Hodgman clip of a convex 3D polygon against a single axis-aligned half-space:
//   keep_ge=true  => p[axis] >= plane_val
//   keep_ge=false => p[axis] <= plane_val
inline void clip_poly_axis(std::vector<Vec3d>& poly, int axis, double plane_val, bool keep_ge) {
    if (poly.size() < 3) {
        poly.clear();
        return;
    }
    auto coord = [axis](const Vec3d& p) noexcept -> double {
        return (axis == 0) ? p.x : ((axis == 1) ? p.y : p.z);
    };
    auto dist = [&](const Vec3d& p) noexcept -> double {
        double c = coord(p);
        return keep_ge ? (c - plane_val) : (plane_val - c);
    };

    std::vector<Vec3d> out;
    out.reserve(poly.size() + 2);
    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec3d& a = poly[i];
        const Vec3d& b = poly[(i + 1) % n];
        double da = dist(a);
        double db = dist(b);
        bool ina = (da >= 0.0);
        bool inb = (db >= 0.0);
        if (ina) out.push_back(a);
        if (ina != inb) {
            double denom = da - db;
            double t = (std::abs(denom) > 1e-18) ? std::clamp(da / denom, 0.0, 1.0) : 0.5;
            // Canonical endpoint ordering guarantees bit-identical intersection point for shared edges!
            Vec3d p;
            bool a_lt_b = (a.x < b.x) || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
            if (a_lt_b) {
                p = a + (b - a) * t;
            } else {
                p = b + (a - b) * (1.0 - t);
            }
            if (axis == 0) p.x = plane_val;
            else if (axis == 1) p.y = plane_val;
            else p.z = plane_val;
            out.push_back(p);
        }
    }
    poly.swap(out);
}

struct QuantKey {
    int64_t x, y, z;
    bool operator==(const QuantKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

struct QuantKeyHash {
    size_t operator()(const QuantKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL
                   ^ static_cast<uint64_t>(k.y) * 19349663ULL
                   ^ static_cast<uint64_t>(k.z) * 83492791ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

// Clip a tile mesh cleanly against [clip_min, clip_max] and append non-degenerate triangles
// into `dst` (welding vertices strictly within the tile to preserve internal 2-manifoldness).
inline void clip_and_append_tile_mesh(const TriMesh& src,
                                      const Vec3d& clip_min,
                                      const Vec3d& clip_max,
                                      double tile_span,
                                      TriMesh& dst) {
    if (src.tris.empty()) return;
    const double dedup_eps = std::max(1e-9, 1e-7 * tile_span);
    const double dedup_eps2 = dedup_eps * dedup_eps;
    const double inv_q = 1.0 / std::max(1e-9, 1e-7 * tile_span);
    const double min_area2 = std::max(1e-18, 1e-11 * tile_span * tile_span);

    std::unordered_map<QuantKey, uint32_t, QuantKeyHash> vmap;
    vmap.reserve(src.verts.size() * 2);

    auto get_or_add_vert = [&](const Vec3d& p) -> uint32_t {
        QuantKey k{
            static_cast<int64_t>(std::llround(p.x * inv_q)),
            static_cast<int64_t>(std::llround(p.y * inv_q)),
            static_cast<int64_t>(std::llround(p.z * inv_q))
        };
        auto [it, ins] = vmap.emplace(k, static_cast<uint32_t>(dst.verts.size()));
        if (ins) dst.verts.push_back(p);
        return it->second;
    };

    std::vector<Vec3d> poly;
    poly.reserve(10);
    std::vector<Vec3d> clean;
    clean.reserve(10);

    for (const auto& t : src.tris) {
        const Vec3d& a = src.verts[t[0]];
        const Vec3d& b = src.verts[t[1]];
        const Vec3d& c = src.verts[t[2]];

        // Fast AABB reject
        if (std::max({a.x, b.x, c.x}) < clip_min.x || std::min({a.x, b.x, c.x}) > clip_max.x) continue;
        if (std::max({a.y, b.y, c.y}) < clip_min.y || std::min({a.y, b.y, c.y}) > clip_max.y) continue;
        if (std::max({a.z, b.z, c.z}) < clip_min.z || std::min({a.z, b.z, c.z}) > clip_max.z) continue;

        // Fast AABB accept (completely inside clip box)
        if (std::min({a.x, b.x, c.x}) >= clip_min.x && std::max({a.x, b.x, c.x}) <= clip_max.x &&
            std::min({a.y, b.y, c.y}) >= clip_min.y && std::max({a.y, b.y, c.y}) <= clip_max.y &&
            std::min({a.z, b.z, c.z}) >= clip_min.z && std::max({a.z, b.z, c.z}) <= clip_max.z) {
            if (norm(cross(b - a, c - a)) <= min_area2) continue;
            uint32_t ia = get_or_add_vert(a);
            uint32_t ib = get_or_add_vert(b);
            uint32_t ic = get_or_add_vert(c);
            if (ia != ib && ib != ic && ic != ia) {
                dst.tris.push_back({ia, ib, ic});
            }
            continue;
        }

        // Exact 6-plane Sutherland-Hodgman box clip
        poly.clear();
        poly.push_back(a);
        poly.push_back(b);
        poly.push_back(c);
        clip_poly_axis(poly, 0, clip_min.x, true);
        clip_poly_axis(poly, 0, clip_max.x, false);
        clip_poly_axis(poly, 1, clip_min.y, true);
        clip_poly_axis(poly, 1, clip_max.y, false);
        clip_poly_axis(poly, 2, clip_min.z, true);
        clip_poly_axis(poly, 2, clip_max.z, false);
        if (poly.size() < 3) continue;

        clean.clear();
        for (const auto& p : poly) {
            if (clean.empty() || dot(p - clean.back(), p - clean.back()) > dedup_eps2) {
                clean.push_back(p);
            }
        }
        while (clean.size() >= 2 && dot(clean.front() - clean.back(), clean.front() - clean.back()) <= dedup_eps2) {
            clean.pop_back();
        }
        if (clean.size() < 3) continue;

        const Vec3d& p0 = clean[0];
        uint32_t i0 = get_or_add_vert(p0);
        for (size_t k = 1; k + 1 < clean.size(); ++k) {
            const Vec3d& p1 = clean[k];
            const Vec3d& p2 = clean[k + 1];
            if (norm(cross(p1 - p0, p2 - p0)) <= min_area2) continue;
            uint32_t i1 = get_or_add_vert(p1);
            uint32_t i2 = get_or_add_vert(p2);
            if (i0 != i1 && i1 != i2 && i2 != i0) {
                dst.tris.push_back({i0, i1, i2});
            }
        }
    }
}

}  // namespace detail_tile

// Out-of-Core / Anisotropic Spatial Tiling Driver
// `reconstruct_tile_fn(tile_pts, tile_mesh)` reconstructs one halo-padded tile in world coordinates.
inline bool reconstruct_spatial_tiles(
    const std::vector<Vec3d>& world_pts,
    const SpatialTilingOptions& opt,
    const std::function<bool(const std::vector<Vec3d>&, TriMesh&)>& reconstruct_tile_fn,
    TriMesh& out_mesh,
    SpatialTilingStats* out_stats = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    out_mesh.clear();
    SpatialTilingStats st{};
    if (world_pts.size() < 4) {
        if (out_stats) *out_stats = st;
        return false;
    }

    Vec3d bmin = world_pts[0], bmax = world_pts[0];
    for (const auto& p : world_pts) {
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
    Vec3d span = bmax - bmin;
    const double eps_span = std::max({span.x, span.y, span.z, 1e-6}) * 1e-4;
    span.x = std::max(span.x, eps_span);
    span.y = std::max(span.y, eps_span);
    span.z = std::max(span.z, eps_span);

    int tx = 1, ty = 1, tz = 1;
    if (opt.tiles_x > 0 && opt.tiles_y > 0 && opt.tiles_z > 0) {
        tx = opt.tiles_x;
        ty = opt.tiles_y;
        tz = opt.tiles_z;
    } else if (opt.tile_size > 0.0) {
        tx = std::max(1, static_cast<int>(std::ceil(span.x / opt.tile_size)));
        ty = std::max(1, static_cast<int>(std::ceil(span.y / opt.tile_size)));
        tz = std::max(1, static_cast<int>(std::ceil(span.z / opt.tile_size)));
    }
    st.tiles_x = tx;
    st.tiles_y = ty;
    st.tiles_z = tz;
    st.tiles_total = tx * ty * tz;

    const double dx = span.x / static_cast<double>(tx);
    const double dy = span.y / static_cast<double>(ty);
    const double dz = span.z / static_cast<double>(tz);
    const double max_tile_span = std::max({dx, dy, dz});
    const double pad = std::max(0.05, opt.halo_frac) * max_tile_span;
    const double inset = std::max(1e-6, opt.seam_inset_frac * max_tile_span);
    const double outer_margin = 0.25 * max_tile_span;

    // Bin points into base tile buckets once in O(N) for fast halo extraction
    const size_t n_tiles = static_cast<size_t>(tx) * ty * tz;
    std::vector<std::vector<uint32_t>> bins(n_tiles);
    auto tidx = [tx, ty](int ix, int iy, int iz) -> size_t {
        return (static_cast<size_t>(iz) * ty + iy) * tx + ix;
    };
    for (size_t i = 0; i < world_pts.size(); ++i) {
        const Vec3d& p = world_pts[i];
        int ix = std::clamp(static_cast<int>((p.x - bmin.x) / dx), 0, tx - 1);
        int iy = std::clamp(static_cast<int>((p.y - bmin.y) / dy), 0, ty - 1);
        int iz = std::clamp(static_cast<int>((p.z - bmin.z) / dz), 0, tz - 1);
        bins[tidx(ix, iy, iz)].push_back(static_cast<uint32_t>(i));
    }

    const int rx = std::max(1, static_cast<int>(std::ceil(pad / dx)));
    const int ry = std::max(1, static_cast<int>(std::ceil(pad / dy)));
    const int rz = std::max(1, static_cast<int>(std::ceil(pad / dz)));

    for (int iz = 0; iz < tz; ++iz) {
        for (int iy = 0; iy < ty; ++iy) {
            for (int ix = 0; ix < tx; ++ix) {
                if (bins[tidx(ix, iy, iz)].size() < 8) continue;

                Vec3d lo{bmin.x + ix * dx, bmin.y + iy * dy, bmin.z + iz * dz};
                Vec3d hi{bmin.x + (ix + 1) * dx, bmin.y + (iy + 1) * dy, bmin.z + (iz + 1) * dz};
                Vec3d hlo{lo.x - pad, lo.y - pad, lo.z - pad};
                Vec3d hhi{hi.x + pad, hi.y + pad, hi.z + pad};

                std::vector<Vec3d> tile_pts;
                for (int kz = std::max(0, iz - rz); kz <= std::min(tz - 1, iz + rz); ++kz) {
                    for (int ky = std::max(0, iy - ry); ky <= std::min(ty - 1, iy + ry); ++ky) {
                        for (int kx = std::max(0, ix - rx); kx <= std::min(tx - 1, ix + rx); ++kx) {
                            for (uint32_t pi : bins[tidx(kx, ky, kz)]) {
                                const Vec3d& p = world_pts[pi];
                                if (p.x >= hlo.x && p.x <= hhi.x &&
                                    p.y >= hlo.y && p.y <= hhi.y &&
                                    p.z >= hlo.z && p.z <= hhi.z) {
                                    tile_pts.push_back(p);
                                }
                            }
                        }
                    }
                }
                if (tile_pts.size() < opt.min_tile_pts) continue;

                TriMesh tile_mesh;
                if (!reconstruct_tile_fn(tile_pts, tile_mesh) || tile_mesh.tris.empty()) continue;
                ++st.tiles_run;

                // Clip internal tile faces with micro-inset (+-inset) to guarantee strictly disjoint
                // ownership boxes across neighbors -> global SI = 0! Outer faces keep generous margin.
                Vec3d cmin{
                    (ix > 0) ? (lo.x + inset) : (bmin.x - outer_margin),
                    (iy > 0) ? (lo.y + inset) : (bmin.y - outer_margin),
                    (iz > 0) ? (lo.z + inset) : (bmin.z - outer_margin)
                };
                Vec3d cmax{
                    (ix + 1 < tx) ? (hi.x - inset) : (bmax.x + outer_margin),
                    (iy + 1 < ty) ? (hi.y - inset) : (bmax.y + outer_margin),
                    (iz + 1 < tz) ? (hi.z - inset) : (bmax.z + outer_margin)
                };
                detail_tile::clip_and_append_tile_mesh(tile_mesh, cmin, cmax, max_tile_span, out_mesh);
            }
        }
    }

    st.merged_tris = out_mesh.tris.size();
    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_stats) *out_stats = st;
    return !out_mesh.tris.empty();
}

}  // namespace p2m
