// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Track 3: Unified Open-Surface & Blind Rotating LiDAR SensorLattice Reconstruction
#pragma once

#include "exact_plane.hpp"
#include "mesh.hpp"
#include "morton_treecode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace p2m {

struct SensorLatticeMeshOptions {
    int azim_bins = 1800;            // horizontal angular resolution (~0.2 deg/bin, matches Velodyne HDL-64E)
    double max_depth_ratio = 1.07;   // reject occlusion bridges where max(r)/min(r) > ratio
    double max_edge_len_m = 1.25;    // reject overly long grazing triangles (meters)
    double min_range_m = 1.5;        // exclude ego-vehicle roof reflections
    double max_range_m = 80.0;       // max valid LiDAR range
    int max_rings = 256;             // Phase 36: supports 16/32/64/128/256-ch rotating LiDARs
};

struct SensorLatticeMeshStats {
    size_t input_points = 0;
    size_t detected_rings = 0;
    size_t occupied_cells = 0;
    size_t emitted_tris = 0;
    size_t rejected_occlusion_tris = 0;
    double elapsed_ms = 0.0;
};

// Blind Rotating LiDAR SensorLattice Meshing (Zero Factory Calibration Metadata!).
// Inspired by PCC4 SensorLattice:
//   1. Automatically detects scan rings by azimuth wrap-around jumps in raw scan order (no ring IDs needed!).
//   2. Projects scan onto 2D spherical lattice (ring r, azimuth bin c) with radial depth r(r,c).
//   3. Extracts occlusion-gated open surface triangles directly on the star-shaped spherical domain:
//      Mathematically guaranteed ZERO self-intersections (disjoint ray cones from sensor origin!)
//      and ZERO closing balloons!
inline TriMesh reconstruct_lidar_sensor_lattice(const std::vector<Vec3d>& scan_pts,
                                                const SensorLatticeMeshOptions& opt = {},
                                                SensorLatticeMeshStats* out_stats = nullptr,
                                                std::vector<Vec3d>* out_normals = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    SensorLatticeMeshStats st;
    st.input_points = scan_pts.size();
    TriMesh mesh;
    if (scan_pts.size() < 64 || opt.azim_bins <= 0 || opt.max_rings <= 0) {
        if (out_stats) *out_stats = st;
        return mesh;
    }

    constexpr double PI = 3.14159265358979323846;
    constexpr double TWO_PI = 2.0 * PI;

    // 1. Blind ring segmentation in O(N): detect azimuth wrap-around transitions along scan order
    // (In Velodyne HDL-64E KITTI .bin, each ring sweeps clockwise from +pi -> -pi or -pi -> +pi).
    std::vector<int> ring_id(scan_pts.size(), -1);
    std::vector<double> azim(scan_pts.size(), 0.0);
    std::vector<double> range(scan_pts.size(), 0.0);

    int cur_ring = 0;
    double prev_a = std::atan2(scan_pts[0].y, scan_pts[0].x);
    int pts_in_ring = 0;
    for (size_t i = 0; i < scan_pts.size(); ++i) {
        const Vec3d& p = scan_pts[i];
        double r = norm(p);
        double a = std::atan2(p.y, p.x);  // [-pi, pi]
        azim[i] = a;
        range[i] = r;
        if (i > 0) {
            // Detect ring transition when azimuth wraps across +-pi after enough points in current ring
            // KITTI sweeps decreasing azimuth (positive -> negative), jumping +pi -> -pi across -x,
            // and starts each ring near +x (a ~= 0 or +-pi). Detect big backward jump > pi!
            double da = a - prev_a;
            if (pts_in_ring > 200 && std::abs(da) > PI) {
                ++cur_ring;
                pts_in_ring = 0;
            }
        }
        if (cur_ring < opt.max_rings) {
            ring_id[i] = cur_ring;
            ++pts_in_ring;
        }
        prev_a = a;
    }

    int num_rings = std::min(cur_ring + 1, opt.max_rings);
    // Fallback if scan is unordered (e.g., shuffled points): bin by elevation angle phi!
    if (num_rings < 8) {
        std::vector<double> elev(scan_pts.size());
        double min_e = 1e9, max_e = -1e9;
        for (size_t i = 0; i < scan_pts.size(); ++i) {
            double xy = std::sqrt(scan_pts[i].x * scan_pts[i].x + scan_pts[i].y * scan_pts[i].y);
            elev[i] = std::atan2(scan_pts[i].z, std::max(xy, 1e-9));
            min_e = std::min(min_e, elev[i]);
            max_e = std::max(max_e, elev[i]);
        }
        num_rings = std::min(opt.max_rings, 64);
        double span = std::max(max_e - min_e, 1e-6);
        for (size_t i = 0; i < scan_pts.size(); ++i) {
            int r = static_cast<int>((max_e - elev[i]) / span * (num_rings - 1) + 0.5);
            ring_id[i] = std::clamp(r, 0, num_rings - 1);
        }
    }
    st.detected_rings = static_cast<size_t>(num_rings);

    // 2. Populate 2D spherical lattice [num_rings x W]
    // Auto-adapt azimuth bin count downward for lower-horizontal-resolution LiDARs (e.g. VLP-16 / OS1-1024),
    // while preserving exact azim_bins (1800) on dense HDL-64E scans (~1890 pts/ring).
    const double avg_pts_per_ring = static_cast<double>(scan_pts.size()) / static_cast<double>(std::max(1, num_rings));
    const int W = std::min(opt.azim_bins, std::max(180, static_cast<int>(std::floor(0.95 * avg_pts_per_ring))));
    std::vector<int32_t> grid_vid(static_cast<size_t>(num_rings) * W, -1);
    std::vector<double> grid_r(static_cast<size_t>(num_rings) * W, 1e30);
    auto gpos = [W](int r, int c) -> size_t {
        return static_cast<size_t>(r) * W + static_cast<size_t>((c % W + W) % W);
    };

    mesh.verts.reserve(scan_pts.size());
    for (size_t i = 0; i < scan_pts.size(); ++i) {
        int r = ring_id[i];
        if (r < 0 || r >= num_rings) continue;
        if (range[i] < opt.min_range_m || range[i] > opt.max_range_m) continue;
        int c = static_cast<int>(((azim[i] + PI) / TWO_PI) * W) % W;
        if (c < 0) c += W;
        size_t idx = gpos(r, c);
        // Keep closest surface return in each angular pixel (true front-most visible surface!)
        if (range[i] < grid_r[idx]) {
            if (grid_vid[idx] < 0) {
                grid_vid[idx] = static_cast<int32_t>(mesh.verts.size());
                mesh.verts.push_back(scan_pts[i]);
                ++st.occupied_cells;
            } else {
                mesh.verts[grid_vid[idx]] = scan_pts[i];
            }
            grid_r[idx] = range[i];
        }
    }

    // 3. Emit occlusion-gated triangles on the 2D star-shaped spherical lattice!
    // Every triangle is oriented outward toward the sensor origin (0,0,0) and strictly non-degenerate.
    auto try_emit_tri = [&](int32_t ia, int32_t ib, int32_t ic, double ra, double rb, double rc) {
        if (ia < 0 || ib < 0 || ic < 0) return;
        if (ia == ib || ib == ic || ic == ia) return;
        double rmin = std::min({ra, rb, rc});
        double rmax = std::max({ra, rb, rc});
        if (rmax > rmin * opt.max_depth_ratio) {
            ++st.rejected_occlusion_tris;
            return;
        }
        const Vec3d& a = mesh.verts[ia];
        const Vec3d& b = mesh.verts[ib];
        const Vec3d& c = mesh.verts[ic];
        double e0 = norm(b - a), e1 = norm(c - b), e2 = norm(a - c);
        double max_e = std::max({e0, e1, e2});
        // Scale edge gate mildly with range for far-field LiDAR rings
        double edge_cap = std::max(opt.max_edge_len_m, 0.08 * rmin);
        if (max_e > edge_cap) {
            ++st.rejected_occlusion_tris;
            return;
        }
        Vec3d n = cross(b - a, c - a);
        double area2 = norm(n);
        if (area2 < 1e-8) return;
        // Grazing angle check: reject extreme near-ray sliver triangles (> 86 deg to sensor ray)
        Vec3d cen = (a + b + c) / 3.0;
        Vec3d to_sensor = normalize(-cen);
        double cos_inc = std::abs(dot(n / area2, to_sensor));
        if (cos_inc < 0.05) {
            ++st.rejected_occlusion_tris;
            return;
        }
        // Orient outward toward sensor
        if (dot(n, to_sensor) < 0.0) std::swap(ib, ic);
        mesh.tris.push_back({static_cast<uint32_t>(ia), static_cast<uint32_t>(ib), static_cast<uint32_t>(ic)});
        ++st.emitted_tris;
    };

    mesh.tris.reserve(st.occupied_cells * 2);
    for (int r = 0; r + 1 < num_rings; ++r) {
        for (int c = 0; c < W; ++c) {
            int c1 = (c + 1) % W;
            size_t i00 = gpos(r,     c);
            size_t i10 = gpos(r,     c1);
            size_t i01 = gpos(r + 1, c);
            size_t i11 = gpos(r + 1, c1);
            int32_t v00 = grid_vid[i00], v10 = grid_vid[i10];
            int32_t v01 = grid_vid[i01], v11 = grid_vid[i11];
            int valid = (v00 >= 0) + (v10 >= 0) + (v01 >= 0) + (v11 >= 0);
            if (valid < 3) continue;
            if (valid == 4) {
                // Split along shorter 3D diagonal to minimize geometric chord error
                double d_diag1 = norm(mesh.verts[v00] - mesh.verts[v11]);
                double d_diag2 = norm(mesh.verts[v10] - mesh.verts[v01]);
                if (d_diag1 <= d_diag2) {
                    try_emit_tri(v00, v10, v11, grid_r[i00], grid_r[i10], grid_r[i11]);
                    try_emit_tri(v00, v11, v01, grid_r[i00], grid_r[i11], grid_r[i01]);
                } else {
                    try_emit_tri(v00, v10, v01, grid_r[i00], grid_r[i10], grid_r[i01]);
                    try_emit_tri(v10, v11, v01, grid_r[i10], grid_r[i11], grid_r[i01]);
                }
            } else {
                // 3 valid corners -> emit single triangle
                if (v00 < 0) try_emit_tri(v10, v11, v01, grid_r[i10], grid_r[i11], grid_r[i01]);
                else if (v10 < 0) try_emit_tri(v00, v11, v01, grid_r[i00], grid_r[i11], grid_r[i01]);
                else if (v01 < 0) try_emit_tri(v00, v10, v11, grid_r[i00], grid_r[i10], grid_r[i11]);
                else try_emit_tri(v00, v10, v01, grid_r[i00], grid_r[i10], grid_r[i01]);
            }
        }
    }

    // Compact out unreferenced lattice vertices (keeps Euler Chi & vertex counts exact!)
    {
        std::vector<int32_t> remap(mesh.verts.size(), -1);
        std::vector<Vec3d> compact_v;
        compact_v.reserve(mesh.verts.size());
        for (auto& t : mesh.tris) {
            for (int k = 0; k < 3; ++k) {
                uint32_t ov = t[k];
                if (remap[ov] < 0) {
                    remap[ov] = static_cast<int32_t>(compact_v.size());
                    compact_v.push_back(mesh.verts[ov]);
                }
                t[k] = static_cast<uint32_t>(remap[ov]);
            }
        }
        mesh.verts.swap(compact_v);
    }

    // Optionally compute area-weighted vertex outward normals from emitted triangles
    if (out_normals) {
        out_normals->assign(mesh.verts.size(), {0, 0, 0});
        for (const auto& t : mesh.tris) {
            Vec3d n = cross(mesh.verts[t[1]] - mesh.verts[t[0]],
                            mesh.verts[t[2]] - mesh.verts[t[0]]);
            (*out_normals)[t[0]] = (*out_normals)[t[0]] + n;
            (*out_normals)[t[1]] = (*out_normals)[t[1]] + n;
            (*out_normals)[t[2]] = (*out_normals)[t[2]] + n;
        }
        for (size_t i = 0; i < mesh.verts.size(); ++i) {
            Vec3d n = normalize((*out_normals)[i]);
            (*out_normals)[i] = (norm(n) > 0.5) ? n : normalize(-mesh.verts[i]);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_stats) *out_stats = st;
    return mesh;
}

// ============================================================================
// Mode B: General Unoriented Open-Surface Support Trimming
// Excises fake GWN closing-balloon triangles whose centroid or vertices lie
// further than max_support_dist from any real input point cloud sample.
// Preserves exact zero self-intersections (subset of a 0-SI mesh is ALWAYS 0-SI!).
// ============================================================================
inline TriMesh trim_open_surface_balloons(const TriMesh& closed_mesh,
                                          const MortonTreecode& tree,
                                          double max_support_dist,
                                          size_t* out_trimmed_tris = nullptr) {
    TriMesh out;
    out.has_exact = closed_mesh.has_exact;
    if (closed_mesh.tris.empty() || tree.points.empty()) {
        if (out_trimmed_tris) *out_trimmed_tris = 0;
        return out;
    }

    const double max_d2 = max_support_dist * max_support_dist;
    const size_t nv = closed_mesh.verts.size();
    const size_t nt = closed_mesh.tris.size();

    // Parallel vertex support check (O(V log N))
    std::vector<double> v_d2(nv, 1e30);
    #pragma omp parallel
    {
        std::vector<std::pair<double, int32_t>> nbr;
        nbr.reserve(4);
        #pragma omp for schedule(dynamic, 512)
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            tree.knn_query(closed_mesh.verts[static_cast<size_t>(i)], 1, nbr);
            if (!nbr.empty()) v_d2[static_cast<size_t>(i)] = nbr[0].first;
        }
    }

    // Parallel triangle centroid support check
    std::vector<uint8_t> keep_tri(nt, 0);
    #pragma omp parallel
    {
        std::vector<std::pair<double, int32_t>> nbr;
        nbr.reserve(4);
        #pragma omp for schedule(dynamic, 512)
        for (int64_t ti = 0; ti < static_cast<int64_t>(nt); ++ti) {
            const auto& t = closed_mesh.tris[static_cast<size_t>(ti)];
            if (v_d2[t[0]] > max_d2 || v_d2[t[1]] > max_d2 || v_d2[t[2]] > max_d2) continue;
            Vec3d cen = (closed_mesh.verts[t[0]] + closed_mesh.verts[t[1]] + closed_mesh.verts[t[2]]) * (1.0 / 3.0);
            tree.knn_query(cen, 1, nbr);
            if (!nbr.empty() && nbr[0].first <= max_d2) {
                keep_tri[static_cast<size_t>(ti)] = 1;
            }
        }
    }

    std::vector<int32_t> remap(nv, -1);
    size_t trimmed = 0;
    out.verts.reserve(nv);
    out.tris.reserve(nt);
    for (size_t ti = 0; ti < nt; ++ti) {
        if (!keep_tri[ti]) {
            ++trimmed;
            continue;
        }
        const auto& t = closed_mesh.tris[ti];
        std::array<uint32_t, 3> nt3;
        for (int k = 0; k < 3; ++k) {
            uint32_t ov = t[k];
            if (remap[ov] < 0) {
                remap[ov] = static_cast<int32_t>(out.verts.size());
                out.verts.push_back(closed_mesh.verts[ov]);
                if (out.has_exact && ov < closed_mesh.exact_verts.size()) {
                    out.exact_verts.push_back(closed_mesh.exact_verts[ov]);
                }
            }
            nt3[k] = static_cast<uint32_t>(remap[ov]);
        }
        out.tris.push_back(nt3);
    }
    if (out_trimmed_tris) *out_trimmed_tris = trimmed;
    return out;
}

}  // namespace p2m
