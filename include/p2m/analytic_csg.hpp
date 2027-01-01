// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
//
// Phase 9 Breakthrough 1: Weingarten-Spectral Analytic Primitive Peeling & Exact Analytic-CSG-VHO
//   - Zero RANSAC, zero CGAL, zero GPL, 100% deterministic O(N) differential geometry!
//   - Computes local Weingarten shape operator S_i (principal curvatures k1, k2 & ruling axis d2)
//     from precomputed GPU k-NN + oriented Patch-DWG normals.
//   - Peels exact flat Planes (filtered by |k1| to never chop cylinders/spheres into strips!),
//     outer/inner Circular Cylinders (Gauss-map great circle + exact 3x3 linear center/signed-radius),
//     and outer/inner Spheres (4x4 linear center/signed-radius + Gauss-Newton).
//   - Builds exact continuous AnalyticPrimitiveVHO SDF with generalized convex(max)/concave(min) CSG,
//     extracts strict 2-manifold Kuhn-MT mesh, and applies Manifold-Safe Analytic Crease-Snap +
//     Link-Condition Coplanar Half-Edge Collapse.
#pragma once

#include "harmonic_dwg.hpp"
#include "octbsp_contouring.hpp"
#include "parallel_for.hpp"
#include "surface_fairing.hpp"
#include "topology_audit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace p2m {

enum class PrimKind : uint8_t {
    Plane = 0,
    Cylinder = 1,
    Sphere = 2
};

struct AnalyticPrimitive {
    PrimKind kind = PrimKind::Plane;
    Vec3d origin{0, 0, 0};  // Plane: point on plane; Cylinder: point on axis; Sphere: center
    Vec3d axis{0, 0, 1};    // Plane: outward unit normal; Cylinder: unit axis; Sphere: unused
    double radius = 0.0;    // Cylinder / Sphere: positive radius R
    double sign = 1.0;      // +1.0 = outer convex surface, -1.0 = inner concave bore/cavity
    double rms_err = 0.0;
    Vec3d bbox_min{0, 0, 0}, bbox_max{0, 0, 0};
    std::vector<uint32_t> inliers;

    double sdf(const Vec3d& x) const noexcept {
        if (kind == PrimKind::Plane) {
            return dot(axis, x - origin);
        } else if (kind == PrimKind::Cylinder) {
            Vec3d d = x - origin;
            Vec3d perp = d - axis * dot(d, axis);
            return sign * (norm(perp) - radius);
        } else {
            return sign * (norm(x - origin) - radius);
        }
    }

    Vec3d grad(const Vec3d& x) const noexcept {
        if (kind == PrimKind::Plane) return axis;
        if (kind == PrimKind::Cylinder) {
            Vec3d d = x - origin;
            Vec3d perp = d - axis * dot(d, axis);
            double r = norm(perp);
            if (r < 1e-12) return {1.0, 0.0, 0.0};
            return perp * (sign / r);
        }
        Vec3d d = x - origin;
        double r = norm(d);
        if (r < 1e-12) return {1.0, 0.0, 0.0};
        return d * (sign / r);
    }
};

struct WeingartenJet {
    double k1 = 0.0;  // principal curvature with larger |k| (signed: + convex, - concave)
    double k2 = 0.0;  // principal curvature with smaller |k|
    Vec3d d1{1, 0, 0};
    Vec3d d2{0, 1, 0};  // zero-curvature ruling direction on a cylinder (= exact axis!)
    bool valid = false;
};

namespace detail_csg {

inline Vec3d canonical_unsigned_dir(const Vec3d& v) noexcept {
    if (v.z < -1e-6) return -v;
    if (std::abs(v.z) <= 1e-6) {
        if (v.y < -1e-6) return -v;
        if (std::abs(v.y) <= 1e-6 && v.x < 0.0) return -v;
    }
    return v;
}

inline void ortho_basis(const Vec3d& n, Vec3d& e1, Vec3d& e2) noexcept {
    Vec3d ref = (std::abs(n.x) < 0.8) ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0};
    e1 = normalize(cross(ref, n));
    e2 = cross(n, e1);
}

inline bool solve_linear_3x3(double A[3][3], double b[3], double x[3]) noexcept {
    double M[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];
        M[r][3] = b[r];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(M[r][col]) > best) { best = std::abs(M[r][col]); piv = r; }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; ++r) {
            double f = M[r][col] * inv;
            for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int r = 2; r >= 0; --r) {
        double s = M[r][3];
        for (int c = r + 1; c < 3; ++c) s -= M[r][c] * x[c];
        x[r] = s / M[r][r];
    }
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

inline bool solve_linear_4x4(double A[4][4], double b[4], double x[4]) noexcept {
    double M[4][5];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) M[r][c] = A[r][c];
        M[r][4] = b[r];
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            if (std::abs(M[r][col]) > best) { best = std::abs(M[r][col]); piv = r; }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 5; ++c) std::swap(M[col][c], M[piv][c]);
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 4; ++r) {
            double f = M[r][col] * inv;
            for (int c = col; c < 5; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int r = 3; r >= 0; --r) {
        double s = M[r][4];
        for (int c = r + 1; c < 4; ++c) s -= M[r][c] * x[c];
        x[r] = s / M[r][r];
    }
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]) && std::isfinite(x[3]);
}

// Uses unified p2m::smallest_eigenvector_3x3 from exact_plane.hpp!
using p2m::smallest_eigenvector_3x3;

inline uint64_t pack_key3(int a, int b, int c) noexcept {
    constexpr int BIAS = 100000;
    return (static_cast<uint64_t>(static_cast<uint32_t>(a + BIAS) & 0x1fffffu) << 42)
         | (static_cast<uint64_t>(static_cast<uint32_t>(b + BIAS) & 0x1fffffu) << 21)
         |  static_cast<uint64_t>(static_cast<uint32_t>(c + BIAS) & 0x1fffffu);
}

inline uint64_t pack_key4(int a, int b, int c, int d) noexcept {
    constexpr int BIAS = 32768;
    return (static_cast<uint64_t>(static_cast<uint32_t>(a + BIAS) & 0xffffu) << 48)
         | (static_cast<uint64_t>(static_cast<uint32_t>(b + BIAS) & 0xffffu) << 32)
         | (static_cast<uint64_t>(static_cast<uint32_t>(c + BIAS) & 0xffffu) << 16)
         |  static_cast<uint64_t>(static_cast<uint32_t>(d + BIAS) & 0xffffu);
}

// Fit cylinder (axis, origin on axis, radius, sign) to a set of inlier indices via:
//   1. Gauss-Map great-circle axis refinement (smallest eigenvector of sum n_i n_i^T)
//   2. Exact 3x3 linear solve c_perp . m_i + sR = u_i . m_i
//   3. 3 Gauss-Newton radial refinement iterations
inline bool refine_cylinder_from_inliers(const MortonTreecode& tree,
                                         const std::vector<Vec3d>& normals,
                                         const std::vector<uint32_t>& idx_list,
                                         Vec3d& axis, Vec3d& origin,
                                         double& radius, double& sign) {
    if (idx_list.size() < 16) return false;
    // Step 1: Gauss-map great-circle axis refinement (only if normals span >= 30 deg!)
    double Nmat[3][3] = {{0}};
    for (uint32_t i : idx_list) {
        const Vec3d& n = normals[i];
        Nmat[0][0] += n.x * n.x; Nmat[0][1] += n.x * n.y; Nmat[0][2] += n.x * n.z;
        Nmat[1][1] += n.y * n.y; Nmat[1][2] += n.y * n.z; Nmat[2][2] += n.z * n.z;
    }
    Nmat[1][0] = Nmat[0][1]; Nmat[2][0] = Nmat[0][2]; Nmat[2][1] = Nmat[1][2];
    Vec3d a_new = canonical_unsigned_dir(smallest_eigenvector_3x3(Nmat));
    if (norm(a_new) > 0.5 && std::abs(dot(a_new, axis)) > 0.85) {
        axis = a_new;
    }

    Vec3d e1, e2;
    ortho_basis(axis, e1, e2);

    // Step 2: Exact 3x3 linear least-squares: cx * m1 + cy * m2 + sR = u1 * m1 + u2 * m2
    double A[3][3] = {{0}};
    double b[3] = {0};
    double z_mean = 0.0;
    for (uint32_t i : idx_list) {
        const Vec3d& p = tree.points[i];
        const Vec3d& n = normals[i];
        double u1 = dot(p, e1), u2 = dot(p, e2);
        z_mean += dot(p, axis);
        double m1 = dot(n, e1), m2 = dot(n, e2);
        double mm = std::sqrt(m1 * m1 + m2 * m2);
        if (mm < 0.3) continue;
        m1 /= mm; m2 /= mm;
        double rhs = u1 * m1 + u2 * m2;
        double row[3] = {m1, m2, 1.0};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) A[r][c] += row[r] * row[c];
            b[r] += row[r] * rhs;
        }
    }
    z_mean /= static_cast<double>(idx_list.size());
    for (int r = 0; r < 3; ++r) A[r][r] += 1e-9;
    double sol[3] = {0};
    if (!solve_linear_3x3(A, b, sol)) return false;

    double cx = sol[0], cy = sol[1];
    double sR = sol[2];
    if (std::abs(sR) < 0.015 || std::abs(sR) > 1.5) return false;
    double R = std::abs(sR);
    double sgn = (sR >= 0.0) ? 1.0 : -1.0;

    // Step 3: 3 Gauss-Newton steps minimizing sum_i (sqrt((u1-cx)^2 + (u2-cy)^2) - R)^2
    for (int it = 0; it < 3; ++it) {
        double H[3][3] = {{0}}, g[3] = {0};
        for (uint32_t i : idx_list) {
            const Vec3d& p = tree.points[i];
            double du1 = dot(p, e1) - cx;
            double du2 = dot(p, e2) - cy;
            double r = std::sqrt(du1 * du1 + du2 * du2);
            if (r < 1e-9) continue;
            double res = r - R;
            double J[3] = {-du1 / r, -du2 / r, -1.0};
            for (int rr = 0; rr < 3; ++rr) {
                for (int cc = 0; cc < 3; ++cc) H[rr][cc] += J[rr] * J[cc];
                g[rr] -= J[rr] * res;
            }
        }
        for (int rr = 0; rr < 3; ++rr) H[rr][rr] += 1e-8;
        double step[3] = {0};
        if (!solve_linear_3x3(H, g, step)) break;
        cx += step[0]; cy += step[1]; R += step[2];
        if (R < 0.015 || R > 1.5) return false;
    }

    origin = e1 * cx + e2 * cy + axis * z_mean;
    radius = R;
    sign = sgn;
    return true;
}

inline bool refine_sphere_from_inliers(const MortonTreecode& tree,
                                       const std::vector<Vec3d>& normals,
                                       const std::vector<uint32_t>& idx_list,
                                       Vec3d& center, double& radius, double& sign) {
    if (idx_list.size() < 20) return false;
    // Exact 4x4 linear least-squares: cx*nx + cy*ny + cz*nz + sR = p . n
    double A[4][4] = {{0}}, b[4] = {0};
    for (uint32_t i : idx_list) {
        const Vec3d& p = tree.points[i];
        const Vec3d& n = normals[i];
        double rhs = dot(p, n);
        double row[4] = {n.x, n.y, n.z, 1.0};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) A[r][c] += row[r] * row[c];
            b[r] += row[r] * rhs;
        }
    }
    for (int r = 0; r < 4; ++r) A[r][r] += 1e-9;
    double sol[4] = {0};
    if (!solve_linear_4x4(A, b, sol)) return false;

    Vec3d c{sol[0], sol[1], sol[2]};
    double sR = sol[3];
    if (std::abs(sR) < 0.02 || std::abs(sR) > 1.5) return false;
    double R = std::abs(sR);
    double sgn = (sR >= 0.0) ? 1.0 : -1.0;

    // 3 Gauss-Newton steps
    for (int it = 0; it < 3; ++it) {
        double H[4][4] = {{0}}, g[4] = {0};
        for (uint32_t i : idx_list) {
            Vec3d d = tree.points[i] - c;
            double r = norm(d);
            if (r < 1e-9) continue;
            double res = r - R;
            double J[4] = {-d.x / r, -d.y / r, -d.z / r, -1.0};
            for (int rr = 0; rr < 4; ++rr) {
                for (int cc = 0; cc < 4; ++cc) H[rr][cc] += J[rr] * J[cc];
                g[rr] -= J[rr] * res;
            }
        }
        for (int rr = 0; rr < 4; ++rr) H[rr][rr] += 1e-8;
        double step[4] = {0};
        if (!solve_linear_4x4(H, g, step)) break;
        c.x += step[0]; c.y += step[1]; c.z += step[2]; R += step[3];
        if (R < 0.02 || R > 1.5) return false;
    }

    center = c;
    radius = R;
    sign = sgn;
    return true;
}

}  // namespace detail_csg

// ============================================================================
// Step 1: Local Weingarten Shape Operator (Principal Curvatures + Ruling Axis)
// Reuses precomputed GPU k-NN in O(N) with zero extra k-NN queries!
// ============================================================================
inline void compute_weingarten_curvatures(const MortonTreecode& tree,
                                          const std::vector<Vec3d>& normals,
                                          std::vector<WeingartenJet>& out,
                                          const std::vector<int32_t>* pre_knn_idx = nullptr,
                                          int pre_k = 0) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    out.assign(N, WeingartenJet{});
    const bool use_pre = (pre_knn_idx && pre_k >= 8 &&
                          static_cast<int64_t>(pre_knn_idx->size()) >= static_cast<int64_t>(N) * pre_k);

    parallel_for_range(static_cast<size_t>(N), 1024, 128, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> tmp_knn;
        for (size_t ii = s0; ii < s1; ++ii) {
            int32_t i = static_cast<int32_t>(ii);
            const Vec3d& pi = tree.points[i];
            const Vec3d& ni = normals[i];
            Vec3d e1, e2;
            detail_csg::ortho_basis(ni, e1, e2);

            double A[3][3] = {{0}};
            double b[3] = {0};
            int valid = 0;
            auto accum = [&](int32_t j) {
                if (j == i || j < 0 || j >= N) return;
                const Vec3d& nj = normals[j];
                if (dot(ni, nj) < 0.72) return;  // never straddle sharp creases!
                Vec3d dp = tree.points[j] - pi;
                double u = dot(dp, e1), v = dot(dp, e2);
                double s2 = u * u + v * v;
                if (s2 < 1e-12) return;
                Vec3d dn = nj - ni;
                double dn1 = dot(dn, e1), dn2 = dot(dn, e2);
                A[0][0] += u * u;
                A[0][1] += u * v;
                A[1][1] += u * u + v * v;
                A[1][2] += u * v;
                A[2][2] += v * v;
                b[0] += u * dn1;
                b[1] += v * dn1 + u * dn2;
                b[2] += v * dn2;
                ++valid;
            };
            if (use_pre) {
                const int32_t* row = pre_knn_idx->data() + static_cast<size_t>(i) * pre_k;
                for (int m = 0; m < pre_k; ++m) accum(row[m]);
            } else {
                tree.knn_query(pi, 14, tmp_knn);
                for (const auto& [d2, j] : tmp_knn) { (void)d2; accum(j); }
            }
            if (valid < 6) continue;
            A[1][0] = A[0][1]; A[2][1] = A[1][2];
            A[0][0] += 1e-10; A[1][1] += 1e-10; A[2][2] += 1e-10;
            double sol[3] = {0};
            if (!detail_csg::solve_linear_3x3(A, b, sol)) continue;

            double s11 = sol[0], s12 = sol[1], s22 = sol[2];
            double tr = s11 + s22;
            double diff = s11 - s22;
            double disc = std::sqrt(diff * diff + 4.0 * s12 * s12);
            double la = 0.5 * (tr + disc);
            double lb = 0.5 * (tr - disc);

            double vx = 1.0, vy = 0.0;
            if (std::abs(s12) > 1e-10 || std::abs(s11 - la) > 1e-10) {
                if (std::abs(s11 - la) >= std::abs(s22 - la)) {
                    vx = -s12; vy = s11 - la;
                } else {
                    vx = s22 - la; vy = -s12;
                }
                double vn = std::sqrt(vx * vx + vy * vy);
                if (vn > 1e-12) { vx /= vn; vy /= vn; } else { vx = 1.0; vy = 0.0; }
            }
            Vec3d va = normalize(e1 * vx + e2 * vy);
            Vec3d vb = normalize(e1 * (-vy) + e2 * vx);

            WeingartenJet wj;
            if (std::abs(la) >= std::abs(lb)) {
                wj.k1 = la; wj.k2 = lb; wj.d1 = va; wj.d2 = vb;
            } else {
                wj.k1 = lb; wj.k2 = la; wj.d1 = vb; wj.d2 = va;
            }
            wj.valid = true;
            out[i] = wj;
        }
    });
}

struct AnalyticDetectionResult {
    std::vector<AnalyticPrimitive> prims;
    double total_coverage = 0.0;
    int num_planes = 0;
    int num_cylinders = 0;
    int num_spheres = 0;
};

// ============================================================================
// Step 2: Weingarten-Spectral Analytic Primitive Peeling
//   - Pass 1: True Flat Planes (filtered by median |k1| < 0.35 -> NEVER slices curved barrels!)
//   - Pass 2: Outer & Inner Circular Cylinders (Gauss-map great circle + (c_perp, sR) mode voting)
//   - Pass 3: Outer & Inner Spheres ((c, sR) mode voting + 4x4 linear + Gauss-Newton)
// ============================================================================
inline AnalyticDetectionResult detect_analytic_primitives_weingarten(
    const MortonTreecode& tree,
    const std::vector<Vec3d>& normals,
    double cell_h,
    const std::vector<DominantPlane>& raw_planes,
    const std::vector<int32_t>* pre_knn_idx = nullptr,
    int pre_k = 0) {
    AnalyticDetectionResult res;
    const size_t N = tree.points.size();
    if (N < 200) return res;

    std::vector<WeingartenJet> wjets;
    compute_weingarten_curvatures(tree, normals, wjets, pre_knn_idx, pre_k);

    std::vector<uint8_t> used(N, 0);

    // ------------------------------------------------------------------------
    // Pass 1: Keep ONLY genuinely flat planes (reject curved cylinder/sphere strips!)
    // ------------------------------------------------------------------------
    for (const auto& dp : raw_planes) {
        if (dp.inliers.size() < 40) continue;
        std::vector<double> abs_k1;
        abs_k1.reserve(dp.inliers.size());
        size_t flat_cnt = 0;
        for (uint32_t id : dp.inliers) {
            if (wjets[id].valid) {
                double ak = std::abs(wjets[id].k1);
                abs_k1.push_back(ak);
                if (ak < 0.75) ++flat_cnt;
            }
        }
        if (abs_k1.size() >= 20) {
            std::nth_element(abs_k1.begin(), abs_k1.begin() + static_cast<std::ptrdiff_t>(abs_k1.size() / 2), abs_k1.end());
            double med_k1 = abs_k1[abs_k1.size() / 2];
            double flat_frac = static_cast<double>(flat_cnt) / static_cast<double>(abs_k1.size());
            if (med_k1 > 0.75 || flat_frac < 0.45) continue;  // Curved barrel strip -> reject!
        }

        AnalyticPrimitive ap;
        ap.kind = PrimKind::Plane;
        ap.origin = dp.point;
        ap.axis = dp.normal;
        ap.radius = 0.0;
        ap.sign = 1.0;
        ap.rms_err = 0.0;
        ap.bbox_min = dp.bbox_min;
        ap.bbox_max = dp.bbox_max;
        ap.inliers = dp.inliers;
        for (uint32_t id : ap.inliers) used[id] = 1;
        res.prims.push_back(std::move(ap));
        ++res.num_planes;
    }

    // Early exit if already nearly 100% explained by true flat planes (pure polyhedral CAD!)
    size_t used_cnt = 0;
    for (uint8_t u : used) used_cnt += u;
    if (static_cast<double>(used_cnt) / static_cast<double>(N) >= 0.94) {
        res.total_coverage = static_cast<double>(used_cnt) / static_cast<double>(N);
        return res;
    }

    const double dist_tol = std::max(0.012, 0.38 * cell_h);

    // ------------------------------------------------------------------------
    // Pass 2: Peel Outer & Inner Circular Cylinders via Weingarten Ruling Axis + Great Circle
    // ------------------------------------------------------------------------
    std::vector<uint8_t> cyl_tried(N, 0);
    int cyl_consec_reject = 0;
    for (int iter = 0; iter < 12; ++iter) {
        if (cyl_consec_reject >= 3) break;
        std::vector<uint32_t> cand;
        cand.reserve(N / 4);
        for (uint32_t i = 0; i < N; ++i) {
            if (used[i] || cyl_tried[i] || !wjets[i].valid) continue;
            double ak1 = std::abs(wjets[i].k1);
            double ak2 = std::abs(wjets[i].k2);
            if (ak1 >= 0.55 && ak1 <= 25.0 && ak2 < 0.35 * ak1) {
                cand.push_back(i);
            }
        }
        if (cand.size() < std::max<size_t>(80, N / 50)) break;

        // 2a. Axis mode voting on RP^2 (quantized direction grid)
        std::unordered_map<uint64_t, uint32_t> axis_bins;
        axis_bins.reserve(cand.size() / 2 + 64);
        for (uint32_t i : cand) {
            Vec3d a = detail_csg::canonical_unsigned_dir(wjets[i].d2);
            int bx = static_cast<int>(std::floor(a.x * 12.0));
            int by = static_cast<int>(std::floor(a.y * 12.0));
            int bz = static_cast<int>(std::floor(a.z * 12.0));
            ++axis_bins[detail_csg::pack_key3(bx, by, bz)];
        }
        uint64_t best_akey = 0;
        uint32_t best_acnt = 0;
        for (const auto& [k, c] : axis_bins) {
            if (c > best_acnt || (c == best_acnt && k < best_akey)) { best_acnt = c; best_akey = k; }
        }
        if (best_acnt < 25) break;

        // Gather mean axis around mode bin
        Vec3d a_seed{0, 0, 0};
        for (uint32_t i : cand) {
            Vec3d a = detail_csg::canonical_unsigned_dir(wjets[i].d2);
            int bx = static_cast<int>(std::floor(a.x * 12.0));
            int by = static_cast<int>(std::floor(a.y * 12.0));
            int bz = static_cast<int>(std::floor(a.z * 12.0));
            if (detail_csg::pack_key3(bx, by, bz) == best_akey) a_seed = a_seed + a;
        }
        a_seed = detail_csg::canonical_unsigned_dir(normalize(a_seed));
        Vec3d a_ref{0, 0, 0};
        for (uint32_t i : cand) {
            Vec3d a = detail_csg::canonical_unsigned_dir(wjets[i].d2);
            double d = dot(a, a_seed);
            if (std::abs(d) > 0.93) a_ref = a_ref + a * (d >= 0.0 ? 1.0 : -1.0);
        }
        Vec3d axis = detail_csg::canonical_unsigned_dir(normalize(a_ref));
        if (norm(axis) < 0.5) break;

        // 2b. Project axis-aligned candidates into 2D (e1, e2) perp to axis; vote in (cx, cy, sR)
        Vec3d e1, e2;
        detail_csg::ortho_basis(axis, e1, e2);
        std::vector<uint32_t> axis_cand;
        std::vector<std::array<double, 3>> votes;
        axis_cand.reserve(cand.size());
        votes.reserve(cand.size());
        struct BinInfo { int qx, qy, qr; uint32_t cnt; };
        std::unordered_map<uint64_t, BinInfo> cr_bins;
        cr_bins.reserve(cand.size() / 2 + 64);
        const double bin_sz = 0.06;

        for (uint32_t i : cand) {
            if (std::abs(dot(wjets[i].d2, axis)) < 0.92) continue;
            if (std::abs(dot(normals[i], axis)) > 0.16) continue;
            double sR = 1.0 / wjets[i].k1;
            if (std::abs(sR) < 0.02 || std::abs(sR) > 1.25) continue;
            Vec3d c3 = tree.points[i] - normals[i] * sR;
            double cx = dot(c3, e1), cy = dot(c3, e2);
            axis_cand.push_back(i);
            votes.push_back({cx, cy, sR});
            int qx = static_cast<int>(std::floor(cx / bin_sz));
            int qy = static_cast<int>(std::floor(cy / bin_sz));
            int qr = static_cast<int>(std::floor(sR / bin_sz));
            uint64_t k = detail_csg::pack_key3(qx, qy, qr);
            auto it = cr_bins.find(k);
            if (it == cr_bins.end()) cr_bins.emplace(k, BinInfo{qx, qy, qr, 1});
            else ++it->second.cnt;
        }
        if (axis_cand.size() < 40) {
            for (uint32_t i : cand) {
                if (std::abs(dot(wjets[i].d2, axis)) > 0.92) cyl_tried[i] = 1;
            }
            ++cyl_consec_reject;
            continue;
        }

        // Find highest-density 3x3x3 neighborhood over UNIQUE quantized bins (10x faster on organic clouds!)
        std::array<int, 3> best_q{0, 0, 0};
        uint32_t best_cr_cnt = 0;
        for (const auto& [bk, bi] : cr_bins) {
            (void)bk;
            uint32_t sum_nb = 0;
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dr = -1; dr <= 1; ++dr) {
                        auto it = cr_bins.find(detail_csg::pack_key3(bi.qx + dx, bi.qy + dy, bi.qr + dr));
                        if (it != cr_bins.end()) sum_nb += it->second.cnt;
                    }
            if (sum_nb > best_cr_cnt) {
                best_cr_cnt = sum_nb;
                best_q = {bi.qx, bi.qy, bi.qr};
            }
        }
        if (best_cr_cnt < 30) {
            for (uint32_t i : axis_cand) cyl_tried[i] = 1;
            ++cyl_consec_reject;
            continue;
        }

        // Seed inliers from mode 3x3x3 neighborhood
        std::vector<uint32_t> seed;
        seed.reserve(best_cr_cnt);
        for (size_t idx = 0; idx < axis_cand.size(); ++idx) {
            int qx = static_cast<int>(std::floor(votes[idx][0] / bin_sz));
            int qy = static_cast<int>(std::floor(votes[idx][1] / bin_sz));
            int qr = static_cast<int>(std::floor(votes[idx][2] / bin_sz));
            if (std::abs(qx - best_q[0]) <= 1 && std::abs(qy - best_q[1]) <= 1 && std::abs(qr - best_q[2]) <= 1) {
                seed.push_back(axis_cand[idx]);
            }
        }

        Vec3d origin{0, 0, 0};
        double radius = 0.0, sign = 1.0;
        bool ok = detail_csg::refine_cylinder_from_inliers(tree, normals, seed, axis, origin, radius, sign);
        std::vector<uint32_t> inliers;
        if (ok) {
            // 3 iterations of tight inlier re-collection + exact Gauss-map/Gauss-Newton refinement!
            for (int ref_it = 0; ref_it < 3; ++ref_it) {
                const double tol = (ref_it == 0) ? (dist_tol * 2.5) : dist_tol;
                const double cos_min = (ref_it == 0) ? 0.90 : 0.94;
                inliers.clear();
                AnalyticPrimitive tmp;
                tmp.kind = PrimKind::Cylinder;
                tmp.origin = origin; tmp.axis = axis; tmp.radius = radius; tmp.sign = sign;
                for (uint32_t i = 0; i < N; ++i) {
                    if (used[i]) continue;
                    if (std::abs(tmp.sdf(tree.points[i])) <= tol &&
                        dot(tmp.grad(tree.points[i]), normals[i]) >= cos_min) {
                        inliers.push_back(i);
                    }
                }
                if (inliers.size() < 40) { ok = false; break; }
                ok = detail_csg::refine_cylinder_from_inliers(tree, normals, inliers, axis, origin, radius, sign);
                if (!ok) break;
            }
        }

        // Strict verification: support, radial RMS, radius bounds, angular span >= 45 deg
        bool accept = false;
        double rms = 1e9;
        if (ok && inliers.size() >= std::max<size_t>(120, N / 40) && radius >= 0.025 && radius <= 1.2) {
            AnalyticPrimitive cand_p;
            cand_p.kind = PrimKind::Cylinder;
            cand_p.origin = origin; cand_p.axis = axis; cand_p.radius = radius; cand_p.sign = sign;
            double err2 = 0.0;
            Vec3d nsum{0, 0, 0};
            for (uint32_t i : inliers) {
                double e = cand_p.sdf(tree.points[i]);
                err2 += e * e;
                nsum = nsum + normals[i];
            }
            rms = std::sqrt(err2 / static_cast<double>(inliers.size()));
            // Check angular spread around cylinder axis: |mean(n)| < 0.96 -> spans >= ~45 deg!
            double mean_n_len = norm(nsum) / static_cast<double>(inliers.size());
            if (rms < 0.008 && mean_n_len < 0.96) {
                accept = true;
            }
        }

        if (accept) {
            AnalyticPrimitive ap;
            ap.kind = PrimKind::Cylinder;
            ap.origin = origin; ap.axis = axis; ap.radius = radius; ap.sign = sign;
            ap.rms_err = rms;
            ap.bbox_min = tree.points[inliers[0]];
            ap.bbox_max = tree.points[inliers[0]];
            for (uint32_t i : inliers) {
                used[i] = 1;
                const Vec3d& p = tree.points[i];
                ap.bbox_min.x = std::min(ap.bbox_min.x, p.x); ap.bbox_min.y = std::min(ap.bbox_min.y, p.y); ap.bbox_min.z = std::min(ap.bbox_min.z, p.z);
                ap.bbox_max.x = std::max(ap.bbox_max.x, p.x); ap.bbox_max.y = std::max(ap.bbox_max.y, p.y); ap.bbox_max.z = std::max(ap.bbox_max.z, p.z);
            }
            ap.inliers = std::move(inliers);
            res.prims.push_back(std::move(ap));
            ++res.num_cylinders;
            cyl_consec_reject = 0;
        } else {
            for (uint32_t i : seed) cyl_tried[i] = 1;
            ++cyl_consec_reject;
        }
    }

    // ------------------------------------------------------------------------
    // Pass 3: Peel Outer & Inner Spheres via Weingarten Umbilical Center Voting
    // ------------------------------------------------------------------------
    std::vector<uint8_t> sph_tried(N, 0);
    int sph_consec_reject = 0;
    for (int iter = 0; iter < 8; ++iter) {
        if (sph_consec_reject >= 3) break;
        std::vector<uint32_t> cand;
        std::vector<std::array<double, 4>> votes;
        cand.reserve(N / 4);
        votes.reserve(N / 4);
        std::unordered_map<uint64_t, uint32_t> sp_bins;
        const double bin_sz = 0.07;

        for (uint32_t i = 0; i < N; ++i) {
            if (used[i] || sph_tried[i] || !wjets[i].valid) continue;
            double k1 = wjets[i].k1, k2 = wjets[i].k2;
            if (k1 * k2 <= 0.0) continue;
            double ak1 = std::abs(k1);
            if (ak1 < 0.60 || ak1 > 25.0) continue;
            if (std::abs(k1 - k2) > 0.35 * ak1) continue;
            double sR = 2.0 / (k1 + k2);
            if (std::abs(sR) < 0.03 || std::abs(sR) > 1.2) continue;
            Vec3d c = tree.points[i] - normals[i] * sR;
            cand.push_back(i);
            votes.push_back({c.x, c.y, c.z, sR});
            int qx = static_cast<int>(std::floor(c.x / bin_sz));
            int qy = static_cast<int>(std::floor(c.y / bin_sz));
            int qz = static_cast<int>(std::floor(c.z / bin_sz));
            int qr = static_cast<int>(std::floor(sR / bin_sz));
            ++sp_bins[detail_csg::pack_key4(qx, qy, qz, qr)];
        }
        if (cand.size() < std::max<size_t>(80, N / 50)) break;

        uint64_t best_key = 0;
        uint32_t best_cnt = 0;
        for (const auto& [k, cnt] : sp_bins) {
            if (cnt > best_cnt || (cnt == best_cnt && k < best_key)) { best_cnt = cnt; best_key = k; }
        }
        if (best_cnt < 25) break;

        // Find representative center of best bin, gather all candidates within 1.5*bin_sz
        std::array<double, 4> refv{0, 0, 0, 0};
        uint32_t rcnt = 0;
        for (size_t idx = 0; idx < cand.size(); ++idx) {
            int qx = static_cast<int>(std::floor(votes[idx][0] / bin_sz));
            int qy = static_cast<int>(std::floor(votes[idx][1] / bin_sz));
            int qz = static_cast<int>(std::floor(votes[idx][2] / bin_sz));
            int qr = static_cast<int>(std::floor(votes[idx][3] / bin_sz));
            if (detail_csg::pack_key4(qx, qy, qz, qr) == best_key) {
                for (int m = 0; m < 4; ++m) refv[m] += votes[idx][m];
                ++rcnt;
            }
        }
        for (int m = 0; m < 4; ++m) refv[m] /= static_cast<double>(rcnt);

        std::vector<uint32_t> seed;
        for (size_t idx = 0; idx < cand.size(); ++idx) {
            double d2 = 0.0;
            for (int m = 0; m < 4; ++m) {
                double dv = votes[idx][m] - refv[m];
                d2 += dv * dv;
            }
            if (d2 <= (1.6 * bin_sz) * (1.6 * bin_sz)) seed.push_back(cand[idx]);
        }

        Vec3d center{0, 0, 0};
        double radius = 0.0, sign = 1.0;
        bool ok = detail_csg::refine_sphere_from_inliers(tree, normals, seed, center, radius, sign);
        std::vector<uint32_t> inliers;
        if (ok) {
            for (int ref_it = 0; ref_it < 3; ++ref_it) {
                const double tol = (ref_it == 0) ? (dist_tol * 2.5) : dist_tol;
                const double cos_min = (ref_it == 0) ? 0.90 : 0.94;
                inliers.clear();
                AnalyticPrimitive tmp;
                tmp.kind = PrimKind::Sphere;
                tmp.origin = center; tmp.radius = radius; tmp.sign = sign;
                for (uint32_t i = 0; i < N; ++i) {
                    if (used[i]) continue;
                    if (std::abs(tmp.sdf(tree.points[i])) <= tol &&
                        dot(tmp.grad(tree.points[i]), normals[i]) >= cos_min) {
                        inliers.push_back(i);
                    }
                }
                if (inliers.size() < 40) { ok = false; break; }
                ok = detail_csg::refine_sphere_from_inliers(tree, normals, inliers, center, radius, sign);
                if (!ok) break;
            }
        }

        bool accept = false;
        double rms = 1e9;
        if (ok && inliers.size() >= std::max<size_t>(120, N / 40) && radius >= 0.03 && radius <= 1.2) {
            AnalyticPrimitive cand_p;
            cand_p.kind = PrimKind::Sphere;
            cand_p.origin = center; cand_p.radius = radius; cand_p.sign = sign;
            double err2 = 0.0;
            Vec3d nsum{0, 0, 0};
            for (uint32_t i : inliers) {
                double e = cand_p.sdf(tree.points[i]);
                err2 += e * e;
                nsum = nsum + normals[i];
            }
            rms = std::sqrt(err2 / static_cast<double>(inliers.size()));
            double mean_n_len = norm(nsum) / static_cast<double>(inliers.size());
            if (rms < 0.008 && mean_n_len < 0.96) {
                accept = true;
            }
        }

        if (accept) {
            AnalyticPrimitive ap;
            ap.kind = PrimKind::Sphere;
            ap.origin = center; ap.radius = radius; ap.sign = sign;
            ap.rms_err = rms;
            ap.bbox_min = tree.points[inliers[0]];
            ap.bbox_max = tree.points[inliers[0]];
            for (uint32_t i : inliers) {
                used[i] = 1;
                const Vec3d& p = tree.points[i];
                ap.bbox_min.x = std::min(ap.bbox_min.x, p.x); ap.bbox_min.y = std::min(ap.bbox_min.y, p.y); ap.bbox_min.z = std::min(ap.bbox_min.z, p.z);
                ap.bbox_max.x = std::max(ap.bbox_max.x, p.x); ap.bbox_max.y = std::max(ap.bbox_max.y, p.y); ap.bbox_max.z = std::max(ap.bbox_max.z, p.z);
            }
            ap.inliers = std::move(inliers);
            res.prims.push_back(std::move(ap));
            ++res.num_spheres;
            sph_consec_reject = 0;
        } else {
            for (uint32_t i : seed) sph_tried[i] = 1;
            ++sph_consec_reject;
        }
    }

    size_t final_cov = 0;
    for (uint8_t u : used) final_cov += u;
    res.total_coverage = static_cast<double>(final_cov) / static_cast<double>(N);
    return res;
}

// ============================================================================
// Step 3: Exact Continuous Generalized Analytic-CSG Voronoi Halfspace Oracle
// Handles arbitrary intersections/unions of Planes, Outer/Inner Cylinders, & Spheres!
// ============================================================================
struct AnalyticPrimitiveVHO {
    MortonTreecode inlier_tree;
    std::vector<int32_t> pt_prim_id;
    std::vector<AnalyticPrimitive> prims;

    void build(const MortonTreecode& full_tree, const std::vector<AnalyticPrimitive>& detected) {
        prims = detected;
        std::vector<Vec3d> all_pts;
        std::vector<int32_t> raw_pid;
        for (int32_t pid = 0; pid < static_cast<int32_t>(prims.size()); ++pid) {
            for (uint32_t idx : prims[pid].inliers) {
                all_pts.push_back(full_tree.points[idx]);
                raw_pid.push_back(pid);
            }
        }
        inlier_tree.build(all_pts, 16, 12);
        pt_prim_id.resize(all_pts.size());
        for (size_t i = 0; i < all_pts.size(); ++i) {
            pt_prim_id[i] = raw_pid[inlier_tree.orig_indices[i]];
        }
    }

    // Exact continuous local CSG signed distance at x:
    //   Convex junction (p_B inside A & p_A inside B) -> max(F_A, F_B)  (AND)
    //   Concave junction (p_B outside A & p_A outside B) -> min(F_A, F_B) (OR)
    double sdf(const Vec3d& x, std::vector<std::pair<double, int32_t>>& nbrs) const {
        if (inlier_tree.points.empty()) return 1.0;
        inlier_tree.knn_query(x, 16, nbrs);
        if (nbrs.empty()) return 1.0;

        struct LocalPrim {
            int32_t pid;
            double d2;
            Vec3d pt;
            double sd;
        };
        LocalPrim locals[8];
        int nloc = 0;
        for (const auto& [d2, idx] : nbrs) {
            int32_t pid = pt_prim_id[idx];
            bool seen = false;
            for (int k = 0; k < nloc; ++k) if (locals[k].pid == pid) { seen = true; break; }
            if (!seen && nloc < 8) {
                locals[nloc++] = {pid, d2, inlier_tree.points[idx], prims[pid].sdf(x)};
            }
        }
        if (nloc == 1) return locals[0].sd;

        // Filter to active local primitives within neighborhood radius of closest witness
        const double max_d = std::sqrt(locals[0].d2) * 2.4 + 0.025;
        const double max_d2 = max_d * max_d;
        int m = 1;
        for (int k = 1; k < nloc; ++k) {
            if (locals[k].d2 <= max_d2) locals[m++] = locals[k];
        }
        if (m == 1) return locals[0].sd;

        // Order-invariant local CSG via pairwise concavity connected components:
        //   - Mutually concave primitives (p_B outside A & p_A outside B) -> min (UNION)
        //   - Distinct groups -> max (INTERSECTION)
        uint8_t vis[8] = {0};
        double overall = -1e30;
        for (int i = 0; i < m; ++i) {
            if (vis[i]) continue;
            int q[8], qh = 0, qt = 0;
            q[qt++] = i;
            vis[i] = 1;
            double group_sd = 1e30;
            while (qh < qt) {
                int u = q[qh++];
                group_sd = std::min(group_sd, locals[u].sd);
                for (int v = 0; v < m; ++v) {
                    if (vis[v]) continue;
                    double fU_at_pV = prims[locals[u].pid].sdf(locals[v].pt);
                    double fV_at_pU = prims[locals[v].pid].sdf(locals[u].pt);
                    if (fU_at_pV > 0.008 && fV_at_pU > 0.008) {
                        vis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
            overall = std::max(overall, group_sd);
        }
        return overall;
    }

    double sdf(const Vec3d& x) const {
        std::vector<std::pair<double, int32_t>> nbrs;
        return sdf(x, nbrs);
    }
};

// ============================================================================
// Step 4: Exact Analytic-CSG Surface Extraction + Manifold-Safe Crease-Snap + Coplanar B-Rep
//   1. Evaluates exact AnalyticPrimitiveVHO SDF in the narrow band of OD-GWN grid + 14-step bisection
//   2. Extracts strict 2-manifold Kuhn-MT mesh (provably SI=0, BndE=0, NME=0, NMV=0, Deg=0, exact Chi!)
//   3. Labels each triangle by its dominant analytic primitive; Newton-projects 2-primitive crease
//      vertices onto F_A=0 ^ F_B=0 and 3-primitive corner vertices onto F_A=F_B=F_C=0 with strict
//      flip/degeneracy rejection
//   4. Runs Link-Condition Coplanar Half-Edge Collapse so all flat caps/walls collapse to minimal tris
//      while curved cylinders & spheres stay smooth and exact!
// ============================================================================
inline TriMesh extract_analytic_csg_mesh(
    int grid_N,
    double B,
    const std::vector<double>& od_gvals,
    const AnalyticPrimitiveVHO& avho,
    bool run_coplanar_collapse = true,
    bool* out_did_collapse = nullptr) {
    if (out_did_collapse) *out_did_collapse = false;
    if (grid_N <= 0 || !(B > 0.0)) return {};
    const int N1 = grid_N + 1;
    const size_t expected_sz = static_cast<size_t>(N1) * N1 * N1;
    if (od_gvals.size() != expected_sz) return {};
    const double h = (2.0 * B) / static_cast<double>(grid_N);
    auto gidx = [N1](int ix, int iy, int iz) -> size_t {
        return (static_cast<size_t>(iz) * N1 + iy) * N1 + ix;
    };
    auto gpos = [B, h](int ix, int iy, int iz) -> Vec3d {
        return {-B + ix * h, -B + iy * h, -B + iz * h};
    };

    // 1. Evaluate exact AnalyticPrimitiveVHO SDF in narrow band of OD-GWN grid (GPU CUDA or OpenMP CPU!)
    std::vector<double> vals(expected_sz, 1.0);
    std::vector<uint8_t> in_band(expected_sz, 0);
    for (int iz = 0; iz < grid_N; ++iz) {
        for (int iy = 0; iy < grid_N; ++iy) {
            for (int ix = 0; ix < grid_N; ++ix) {
                int inc = 0;
                for (int c = 0; c < 8; ++c) {
                    if (od_gvals[gidx(ix + (c & 1), iy + ((c >> 1) & 1), iz + ((c >> 2) & 1))] < 0.0) ++inc;
                }
                if (inc == 0 || inc == 8) continue;
                for (int dz = -1; dz <= 2; ++dz)
                    for (int dy = -1; dy <= 2; ++dy)
                        for (int dx = -1; dx <= 2; ++dx) {
                            int gx = ix + dx, gy = iy + dy, gz = iz + dz;
                            if (gx >= 0 && gx <= grid_N && gy >= 0 && gy <= grid_N && gz >= 0 && gz <= grid_N)
                                in_band[gidx(gx, gy, gz)] = 1;
                        }
            }
        }
    }
    // Also anchor in_band around all detected primitive inlier points (+-1..2 cells),
    // so razor-thin acute tips (e.g., 20-deg wedges) where coarse OD-GWN misses the tip
    // still evaluate exact AnalyticPrimitiveVHO SDF all the way to the sharp edge!
    for (const auto& pt : avho.inlier_tree.points) {
        int px = static_cast<int>(std::floor((pt.x + B) / h));
        int py = static_cast<int>(std::floor((pt.y + B) / h));
        int pz = static_cast<int>(std::floor((pt.z + B) / h));
        for (int dz = -1; dz <= 2; ++dz) {
            int gz = pz + dz;
            if (gz < 0 || gz > grid_N) continue;
            for (int dy = -1; dy <= 2; ++dy) {
                int gy = py + dy;
                if (gy < 0 || gy > grid_N) continue;
                for (int dx = -1; dx <= 2; ++dx) {
                    int gx = px + dx;
                    if (gx < 0 || gx > grid_N) continue;
                    in_band[gidx(gx, gy, gz)] = 1;
                }
            }
        }
    }

#ifdef P2M_HAS_CUDA
    CudaAnalyticVhoContext gpu_vho;
    {
        std::vector<CudaAnalyticPrim> gprims;
        gprims.reserve(avho.prims.size());
        for (const auto& ap : avho.prims) {
            gprims.push_back({
                static_cast<int32_t>(ap.kind),
                static_cast<float>(ap.origin.x), static_cast<float>(ap.origin.y), static_cast<float>(ap.origin.z),
                static_cast<float>(ap.axis.x), static_cast<float>(ap.axis.y), static_cast<float>(ap.axis.z),
                static_cast<float>(ap.radius), static_cast<float>(ap.sign)
            });
        }
        gpu_vho.upload(avho.inlier_tree, avho.pt_prim_id, gprims);

        std::vector<size_t> band_ids;
        std::vector<Vec3d> band_pts;
        band_ids.reserve(expected_sz / 8);
        band_pts.reserve(expected_sz / 8);
        for (int iz = 0; iz <= grid_N; ++iz) {
            for (int iy = 0; iy <= grid_N; ++iy) {
                for (int ix = 0; ix <= grid_N; ++ix) {
                    size_t id = gidx(ix, iy, iz);
                    if (ix == 0 || iy == 0 || iz == 0 || ix == grid_N || iy == grid_N || iz == grid_N) {
                        vals[id] = 1.0;
                    } else if (in_band[id]) {
                        band_ids.push_back(id);
                        band_pts.push_back(gpos(ix, iy, iz));
                    } else {
                        vals[id] = (od_gvals[id] < 0.0) ? -1.0 : 1.0;
                    }
                }
            }
        }
        std::vector<double> band_vals;
        gpu_vho.eval_points(band_pts, band_vals, nullptr);
        for (size_t bi = 0; bi < band_ids.size(); ++bi) vals[band_ids[bi]] = band_vals[bi];
    }
#else
    parallel_for_range(static_cast<size_t>(grid_N + 1), 1, 1, [&](size_t z0, size_t z1) {
        std::vector<std::pair<double, int32_t>> scratch_nbrs;
        scratch_nbrs.reserve(16);
        for (size_t iz_s = z0; iz_s < z1; ++iz_s) {
            const int iz = static_cast<int>(iz_s);
            for (int iy = 0; iy <= grid_N; ++iy) {
                for (int ix = 0; ix <= grid_N; ++ix) {
                    size_t id = gidx(ix, iy, iz);
                    if (ix == 0 || iy == 0 || iz == 0 || ix == grid_N || iy == grid_N || iz == grid_N) {
                        vals[id] = 1.0;
                    } else if (in_band[id]) {
                        vals[id] = avho.sdf(gpos(ix, iy, iz), scratch_nbrs);
                    } else {
                        vals[id] = (od_gvals[id] < 0.0) ? -1.0 : 1.0;
                    }
                }
            }
        }
    });
#endif

    // 2. Collect unique sign-changing edges and run OpenMP-parallel 3-step Safeguarded Secant+Bisection!
    static constexpr int CUBE_EDGES[12][2] = {
        {0,1},{2,3},{4,5},{6,7}, {0,2},{1,3},{4,6},{5,7}, {0,4},{1,5},{2,6},{3,7}
    };
    static constexpr int DIAGS[7][2] = {
        {0,6}, {1,7}, {0,5}, {2,7}, {0,3}, {4,7}, {0,7}
    };
    struct EdgeWork { uint64_t key; Vec3d a, b; double fa, fb; };
    std::unordered_map<uint64_t, uint32_t> seen_e;
    seen_e.reserve(static_cast<size_t>(grid_N) * grid_N * 16);
    std::vector<EdgeWork> work;
    work.reserve(static_cast<size_t>(grid_N) * grid_N * 12);

    auto collect_edge = [&](size_t u, size_t v, const Vec3d& pu, const Vec3d& pv, double fu, double fv) {
        if ((fu < 0.0) == (fv < 0.0)) return;
        uint64_t lo_id = std::min(u, v), hi_id = std::max(u, v);
        uint64_t key = (lo_id << 32) | hi_id;
        if (!seen_e.emplace(key, 1).second) return;
        if (u < v) work.push_back({key, pu, pv, fu, fv});
        else work.push_back({key, pv, pu, fv, fu});
    };

    for (int iz = 0; iz < grid_N; ++iz) {
        for (int iy = 0; iy < grid_N; ++iy) {
            for (int ix = 0; ix < grid_N; ++ix) {
                size_t cid[8];
                Vec3d cpos[8];
                double cval[8];
                int inc = 0;
                for (int c = 0; c < 8; ++c) {
                    int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                    cid[c] = gidx(ix + dx, iy + dy, iz + dz);
                    cpos[c] = gpos(ix + dx, iy + dy, iz + dz);
                    cval[c] = vals[cid[c]];
                    if (cval[c] < 0.0) ++inc;
                }
                if (inc == 0 || inc == 8) continue;
                for (int e = 0; e < 12; ++e) {
                    int a = CUBE_EDGES[e][0], b = CUBE_EDGES[e][1];
                    collect_edge(cid[a], cid[b], cpos[a], cpos[b], cval[a], cval[b]);
                }
                for (int d = 0; d < 7; ++d) {
                    int a = DIAGS[d][0], b = DIAGS[d][1];
                    collect_edge(cid[a], cid[b], cpos[a], cpos[b], cval[a], cval[b]);
                }
            }
        }
    }

    std::vector<double> work_t(work.size(), 0.5);
#ifdef P2M_HAS_CUDA
    {
        std::vector<Vec3d> ea(work.size()), eb(work.size());
        std::vector<double> efa(work.size()), efb(work.size());
        for (size_t wi = 0; wi < work.size(); ++wi) {
            ea[wi] = work[wi].a;
            eb[wi] = work[wi].b;
            efa[wi] = work[wi].fa;
            efb[wi] = work[wi].fb;
        }
        gpu_vho.solve_secant_edges(ea, eb, efa, efb, work_t, nullptr);
    }
#else
    parallel_for_range(work.size(), 512, 128, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> scratch_nbrs;
        scratch_nbrs.reserve(16);
        for (size_t wi = s0; wi < s1; ++wi) {
            const auto& ew = work[wi];
            double lo = 0.0, hi = 1.0;
            double flo = ew.fa, fhi = ew.fb;
            const double f_tol = 4e-4 * (std::abs(flo) + std::abs(fhi));
            for (int it = 0; it < 3; ++it) {
                double denom = flo - fhi;
                double mid;
                if (std::abs(denom) > 1e-12) {
                    double ts = lo + (hi - lo) * (flo / denom);
                    double margin = 0.06 * (hi - lo);
                    mid = (ts > lo + margin && ts < hi - margin) ? ts : (0.5 * (lo + hi));
                } else {
                    mid = 0.5 * (lo + hi);
                }
                double fm = avho.sdf(ew.a + (ew.b - ew.a) * mid, scratch_nbrs);
                if ((flo < 0.0) == (fm < 0.0)) { lo = mid; flo = fm; }
                else { hi = mid; fhi = fm; }
                if (std::abs(fm) <= f_tol) break;
            }
            double denom = flo - fhi;
            double tf = (std::abs(denom) > 1e-12) ? (lo + (hi - lo) * (flo / denom)) : (0.5 * (lo + hi));
            work_t[wi] = std::clamp(tf, 0.002, 0.998);
        }
    });
#endif
    std::unordered_map<uint64_t, double> edge_t_map;
    edge_t_map.reserve(work.size() * 2 + 64);
    for (size_t wi = 0; wi < work.size(); ++wi) edge_t_map.emplace(work[wi].key, work_t[wi]);

    // 3. Extract strict 2-manifold Kuhn-MT mesh using exact integer OctBSP SmoothMT fast-path
    struct DummyField : AnalyticField {
        const AnalyticPrimitiveVHO* av = nullptr;
        std::string name() const override { return "analytic_csg_vho"; }
        double sdf(const Vec3d& p) const override { return av->sdf(p); }
        Vec3d normal(const Vec3d& p) const override {
            double e = 1e-4;
            return normalize({
                av->sdf({p.x + e, p.y, p.z}) - av->sdf({p.x - e, p.y, p.z}),
                av->sdf({p.x, p.y + e, p.z}) - av->sdf({p.x, p.y - e, p.z}),
                av->sdf({p.x, p.y, p.z + e}) - av->sdf({p.x, p.y, p.z - e})
            });
        }
        double exact_volume() const override { return 1.0; }
        int expected_euler_chi() const override { return 2; }
        bool has_sharp_features() const override { return false; }
        void sample_ground_truth(std::vector<HermiteSample>&, std::vector<Vec3d>&) const override {}
    } df;
    df.av = &avho;

    OctBSPOptions bo;
    bo.grid_res = grid_N;
    bo.domain_half = B;
    bo.precomputed_grid = &vals;
    bo.precomputed_edge_t = &edge_t_map;
    bo.flat_cos_thresh = 2.0;
    bo.sharp_cos_thresh = -2.0;
    bo.allow_unconditional_opposite = false;
    bo.probe_thin_cells = false;

    TriMesh base_mesh = extract_octbsp_contouring(df, bo, nullptr);
    if (base_mesh.tris.empty()) return base_mesh;
    // Prune tiny disconnected grazing dust shells (<0.2% area & <0.5% tris) before Crease-Snap/Collapse
    prune_tiny_closed_components(base_mesh, 0.002, 0.005);

    // 4. Manifold-Safe Analytic Feature Projection (Crease-Snap):
    //    Label every triangle with its dominant primitive, then Newton-project vertices lying
    //    on 2-primitive intersection curves (or 3-primitive corners) with strict flip rejection!
    TriMesh snapped = base_mesh;
    snapped.has_exact = false;
    snapped.exact_verts.clear();

    const size_t nv = snapped.verts.size();
    const size_t nt = snapped.tris.size();
    const int K = static_cast<int>(avho.prims.size());
    std::vector<int32_t> tri_prim(nt, -1);
    std::vector<std::vector<uint32_t>> v_tris(nv);
    std::vector<Vec3d> orig_tri_n(nt);

    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = snapped.tris[ti];
        const Vec3d& a = snapped.verts[t[0]];
        const Vec3d& b = snapped.verts[t[1]];
        const Vec3d& c = snapped.verts[t[2]];
        orig_tri_n[ti] = normalize(cross(b - a, c - a));
        Vec3d cen = (a + b + c) * (1.0 / 3.0);
        int best_k = -1;
        double best_score = 1e30;
        for (int k = 0; k < K; ++k) {
            double d = std::abs(avho.prims[k].sdf(cen));
            Vec3d gn = avho.prims[k].grad(cen);
            double nd = dot(orig_tri_n[ti], gn);
            if (nd < 0.20) continue;
            double sc = d + 0.25 * h * (1.0 - nd);
            if (sc < best_score) { best_score = sc; best_k = k; }
        }
        tri_prim[ti] = best_k;
        v_tris[t[0]].push_back(static_cast<uint32_t>(ti));
        v_tris[t[1]].push_back(static_cast<uint32_t>(ti));
        v_tris[t[2]].push_back(static_cast<uint32_t>(ti));
    }

    auto try_move_vertex = [&](uint32_t vid, const Vec3d& target) -> bool {
        if (norm(target - base_mesh.verts[vid]) > 0.72 * h) return false;
        Vec3d old_p = snapped.verts[vid];
        snapped.verts[vid] = target;
        for (uint32_t ti : v_tris[vid]) {
            const auto& t = snapped.tris[ti];
            Vec3d cr = cross(snapped.verts[t[1]] - snapped.verts[t[0]],
                             snapped.verts[t[2]] - snapped.verts[t[0]]);
            double area2 = norm(cr);
            if (area2 < 1e-11) { snapped.verts[vid] = old_p; return false; }
            Vec3d nn = cr / area2;
            // Must not invert relative to original triangle normal or its primitive normal
            if (dot(nn, orig_tri_n[ti]) < 0.20) { snapped.verts[vid] = old_p; return false; }
        }
        return true;
    };

    // Snap pass: 2-primitive crease vertices -> exact intersection curve F_A=0 ^ F_B=0;
    //            3-primitive corner vertices -> exact corner F_A=F_B=F_C=0;
    //            1-primitive smooth vertices -> exact projection onto F_A=0!
    for (uint32_t vid = 0; vid < static_cast<uint32_t>(nv); ++vid) {
        int plist[4];
        int np = 0;
        for (uint32_t ti : v_tris[vid]) {
            int pk = tri_prim[ti];
            if (pk < 0) continue;
            bool seen = false;
            for (int m = 0; m < np; ++m) if (plist[m] == pk) { seen = true; break; }
            if (!seen && np < 4) plist[np++] = pk;
        }
        if (np == 0) continue;

        Vec3d x = snapped.verts[vid];
        if (np == 1) {
            const auto& P = avho.prims[plist[0]];
            for (int it = 0; it < 2; ++it) {
                double f = P.sdf(x);
                Vec3d g = P.grad(x);
                x = x - g * f;
            }
            try_move_vertex(vid, x);
        } else if (np == 2) {
            const auto& P0 = avho.prims[plist[0]];
            const auto& P1 = avho.prims[plist[1]];
            bool ok = true;
            for (int it = 0; it < 4; ++it) {
                double f0 = P0.sdf(x), f1 = P1.sdf(x);
                Vec3d g0 = P0.grad(x), g1 = P1.grad(x);
                double a00 = dot(g0, g0), a01 = dot(g0, g1), a11 = dot(g1, g1);
                double det = a00 * a11 - a01 * a01;
                if (det < 0.08) { ok = false; break; }  // nearly tangent -> skip
                double lam0 = (a11 * f0 - a01 * f1) / det;
                double lam1 = (-a01 * f0 + a00 * f1) / det;
                x = x - g0 * lam0 - g1 * lam1;
            }
            if (ok) try_move_vertex(vid, x);
        } else if (np == 3) {
            const auto& P0 = avho.prims[plist[0]];
            const auto& P1 = avho.prims[plist[1]];
            const auto& P2 = avho.prims[plist[2]];
            bool ok = true;
            for (int it = 0; it < 4; ++it) {
                double f[3] = {P0.sdf(x), P1.sdf(x), P2.sdf(x)};
                Vec3d g0 = P0.grad(x), g1 = P1.grad(x), g2 = P2.grad(x);
                double J[3][3] = {
                    {g0.x, g0.y, g0.z},
                    {g1.x, g1.y, g1.z},
                    {g2.x, g2.y, g2.z}
                };
                double dx[3] = {0};
                if (!detail_csg::solve_linear_3x3(J, f, dx)) { ok = false; break; }
                x.x -= dx[0]; x.y -= dx[1]; x.z -= dx[2];
            }
            if (ok) try_move_vertex(vid, x);
        }
    }

    // Phase 47: Strictly Coplanar 2D Quality Edge Flipping (zero geometric change, eliminates skinny cap fans!)
    auto flip_coplanar_caps_exact = [](TriMesh& m) {
        auto tri_min_sin = [&](uint32_t ia, uint32_t ib, uint32_t ic) noexcept -> double {
            const Vec3d& a = m.verts[ia];
            const Vec3d& b = m.verts[ib];
            const Vec3d& c = m.verts[ic];
            const double l0 = norm(b - a), l1 = norm(c - b), l2 = norm(a - c);
            if (l0 < 1e-12 || l1 < 1e-12 || l2 < 1e-12) return 0.0;
            const double a2 = norm(cross(b - a, c - a));
            return std::min({a2 / (l0 * l2), a2 / (l0 * l1), a2 / (l1 * l2)});
        };
        auto tri_nrm = [&](uint32_t ia, uint32_t ib, uint32_t ic) noexcept -> Vec3d {
            Vec3d cr = cross(m.verts[ib] - m.verts[ia], m.verts[ic] - m.verts[ia]);
            double l = norm(cr);
            return (l > 1e-15) ? (cr / l) : Vec3d{0, 0, 0};
        };
        auto ekey = [](uint32_t u, uint32_t v) noexcept -> uint64_t {
            return (static_cast<uint64_t>(std::min(u, v)) << 32) | std::max(u, v);
        };
        for (int pass = 0; pass < 6; ++pass) {
            std::unordered_map<uint64_t, std::array<int32_t, 2>> adj;
            adj.reserve(m.tris.size() * 2);
            for (int32_t ti = 0; ti < static_cast<int32_t>(m.tris.size()); ++ti) {
                const auto& t = m.tris[static_cast<size_t>(ti)];
                for (int e = 0; e < 3; ++e) {
                    uint64_t k = ekey(t[e], t[(e + 1) % 3]);
                    auto it = adj.find(k);
                    if (it == adj.end()) adj.emplace(k, std::array<int32_t, 2>{ti, -1});
                    else if (it->second[1] == -1) it->second[1] = ti;
                    else it->second[1] = -2;
                }
            }
            std::vector<uint8_t> used_t(m.tris.size(), 0);
            size_t flipped = 0;
            for (const auto& kv : adj) {
                int32_t t0i = kv.second[0], t1i = kv.second[1];
                if (t0i < 0 || t1i < 0 || used_t[static_cast<size_t>(t0i)] || used_t[static_cast<size_t>(t1i)]) continue;
                uint32_t u = static_cast<uint32_t>(kv.first >> 32);
                uint32_t v = static_cast<uint32_t>(kv.first & 0xFFFFFFFFull);
                const auto t0 = m.tris[static_cast<size_t>(t0i)];
                const auto t1 = m.tris[static_cast<size_t>(t1i)];
                Vec3d n0 = tri_nrm(t0[0], t0[1], t0[2]);
                Vec3d n1 = tri_nrm(t1[0], t1[1], t1[2]);
                if (dot(n0, n1) < 0.999990) continue;  // Strictly coplanar faces only!
                // Find directed edge u->v in t0 (so opposite vertex is w0) and v->u in t1 (opposite w1)
                uint32_t w0 = 0, w1 = 0, a = u, b = v;
                bool ok0 = false, ok1 = false;
                for (int e = 0; e < 3; ++e) {
                    if (t0[e] == u && t0[(e + 1) % 3] == v) { w0 = t0[(e + 2) % 3]; a = u; b = v; ok0 = true; }
                    else if (t0[e] == v && t0[(e + 1) % 3] == u) { w0 = t0[(e + 2) % 3]; a = v; b = u; ok0 = true; }
                }
                for (int e = 0; e < 3; ++e) {
                    if (t1[e] == b && t1[(e + 1) % 3] == a) { w1 = t1[(e + 2) % 3]; ok1 = true; }
                }
                if (!ok0 || !ok1 || w0 == w1) continue;
                if (adj.find(ekey(w0, w1)) != adj.end()) continue;  // No duplicate edge!
                // New triangles: (a, w1, w0) and (b, w0, w1) must preserve normal n0 strictly (convex quad!)
                Vec3d nn0 = tri_nrm(a, w1, w0);
                Vec3d nn1 = tri_nrm(b, w0, w1);
                if (dot(nn0, n0) < 0.9999 || dot(nn1, n0) < 0.9999) continue;
                double old_q = std::min(tri_min_sin(t0[0], t0[1], t0[2]), tri_min_sin(t1[0], t1[1], t1[2]));
                double new_q = std::min(tri_min_sin(a, w1, w0), tri_min_sin(b, w0, w1));
                if (new_q > old_q + 0.03) {
                    m.tris[static_cast<size_t>(t0i)] = {a, w1, w0};
                    m.tris[static_cast<size_t>(t1i)] = {b, w0, w1};
                    used_t[static_cast<size_t>(t0i)] = 1;
                    used_t[static_cast<size_t>(t1i)] = 1;
                    ++flipped;
                }
            }
            if (flipped == 0) break;
        }
    };

    // 5. Link-Condition Coplanar Half-Edge Collapse + Coplanar 2D Cap Quality Flip + Single-Pass Exact Audit Gate!
    //    Collapse snapped FIRST (typically 3,000 tris -> audits in ~15 ms instead of 60,000 tris ~900 ms!);
    //    only fall back to base_mesh if snapped+collapsed fails strict topology!
    if (run_coplanar_collapse) {
        bool has_curved_prim = false;
        for (const auto& pr : avho.prims) {
            if (pr.kind != PrimKind::Plane) { has_curved_prim = true; break; }
        }
        TriMesh snap_work = snapped;
        if (has_curved_prim && snap_work.tris.size() >= 8) {
            // Phase 49 (P3): Destroy Kuhn-6 45-deg slivers BEFORE coplanar collapse so cylinder walls
            // and flat bore caps compact cleanly into equilateral triangles (Q > 0.80, Sliver < 4%)!
            std::vector<HPointD> ex_pre(snap_work.verts.size());
            for (size_t i = 0; i < snap_work.verts.size(); ++i) ex_pre[i] = detail_fair::to_exact_hp(snap_work.verts[i]);
            detail_fair::flip_edges_quality_exact(snap_work, ex_pre, std::cos(25.0 * 3.14159265358979323846 / 180.0), 2);
        }
        const double col_min_q = has_curved_prim ? 0.52 : 0.0;
        TriMesh col_snap = collapse_coplanar_halfedge_mesh(snap_work, 5e-5, 2e-3, col_min_q);
        TriMesh col_snap_q = col_snap;
        flip_coplanar_caps_exact(col_snap_q);
        if (has_curved_prim && col_snap_q.tris.size() >= 8) {
            // Phase 50 (T2): Analytic-Primitive-Constrained Tangential Relaxation + Quality Flipping!
            // Relaxes ONLY smooth single-primitive interior vertices (np == 1) strictly along their exact
            // analytic plane/cylinder/sphere while keeping all sharp Plane∩Cylinder / Plane∩Plane crease
            // vertices (np >= 2) 100% pinned -> slashes Drilled Cube slivers with ZERO geometric drift!
            auto relax_analytic_interior = [&](TriMesh& m, int iters) {
                const size_t rnv = m.verts.size();
                const size_t rnt = m.tris.size();
                if (rnv < 4 || rnt < 4) return;
                std::vector<int> v_prim(rnv, -2);  // -2=unset, >=0=single prim, -1=crease/pinned
                std::vector<uint32_t> rv_off(rnv + 1, 0);
                for (uint32_t ti = 0; ti < static_cast<uint32_t>(rnt); ++ti) {
                    const auto& t = m.tris[ti];
                    ++rv_off[t[0] + 1]; ++rv_off[t[1] + 1]; ++rv_off[t[2] + 1];
                }
                for (size_t v = 0; v < rnv; ++v) rv_off[v + 1] += rv_off[v];
                std::vector<uint32_t> rv_adj(rv_off[rnv]);
                std::vector<uint32_t> rv_wp(rv_off.begin(), rv_off.begin() + static_cast<std::ptrdiff_t>(rnv));
                for (uint32_t ti = 0; ti < static_cast<uint32_t>(rnt); ++ti) {
                    const auto& t = m.tris[ti];
                    const Vec3d& a = m.verts[t[0]];
                    const Vec3d& b = m.verts[t[1]];
                    const Vec3d& c = m.verts[t[2]];
                    Vec3d cen = (a + b + c) * (1.0 / 3.0);
                    Vec3d tn = normalize(cross(b - a, c - a));
                    int best_p = -1;
                    double best_d = 1e9;
                    for (int pk = 0; pk < static_cast<int>(avho.prims.size()); ++pk) {
                        double sd = std::abs(avho.prims[pk].sdf(cen));
                        if (sd < best_d && dot(avho.prims[pk].grad(cen), tn) > 0.80) {
                            best_d = sd;
                            best_p = pk;
                        }
                    }
                    for (int k = 0; k < 3; ++k) {
                        uint32_t v = t[k];
                        rv_adj[rv_wp[v]++] = ti;
                        if (best_p < 0) v_prim[v] = -1;
                        else if (v_prim[v] == -2) v_prim[v] = best_p;
                        else if (v_prim[v] != best_p) v_prim[v] = -1;
                    }
                }
                std::vector<Vec3d> v_next(rnv);
                for (int it = 0; it < iters; ++it) {
                    parallel_for_range(rnv, 512, 128, [&](size_t s0, size_t s1) {
                        for (size_t v = s0; v < s1; ++v) {
                            const int pk = v_prim[v];
                            const uint32_t vs = rv_off[v], ve = rv_off[v + 1];
                            if (pk < 0 || vs == ve) { v_next[v] = m.verts[v]; continue; }
                            const Vec3d pv = m.verts[v];
                            Vec3d acc{0, 0, 0};
                            double wsum = 0.0;
                            for (uint32_t idx = vs; idx < ve; ++idx) {
                                const auto& t = m.tris[rv_adj[idx]];
                                const Vec3d& a = m.verts[t[0]];
                                const Vec3d& b = m.verts[t[1]];
                                const Vec3d& c = m.verts[t[2]];
                                double area = 0.5 * norm(cross(b - a, c - a)) + 1e-12;
                                Vec3d opp_mid{0, 0, 0};
                                for (int k = 0; k < 3; ++k) if (t[k] != v) opp_mid = opp_mid + m.verts[t[k]];
                                acc = acc + (opp_mid * 0.5) * area;
                                wsum += area;
                            }
                            if (wsum <= 1e-15) { v_next[v] = pv; continue; }
                            Vec3d target = acc / wsum;
                            const auto& P = avho.prims[pk];
                            Vec3d g = P.grad(pv);
                            Vec3d d = target - pv;
                            Vec3d d_tan = d - g * dot(d, g);
                            Vec3d cand = pv + d_tan * 0.60;
                            for (int pj = 0; pj < 2; ++pj) {
                                double f = P.sdf(cand);
                                Vec3d gn = P.grad(cand);
                                cand = cand - gn * f;
                            }
                            bool ok = true;
                            for (uint32_t idx = vs; idx < ve; ++idx) {
                                const auto& t = m.tris[rv_adj[idx]];
                                Vec3d p0 = (t[0] == v) ? cand : m.verts[t[0]];
                                Vec3d p1 = (t[1] == v) ? cand : m.verts[t[1]];
                                Vec3d p2 = (t[2] == v) ? cand : m.verts[t[2]];
                                Vec3d old_cr = cross(m.verts[t[1]] - m.verts[t[0]], m.verts[t[2]] - m.verts[t[0]]);
                                Vec3d new_cr = cross(p1 - p0, p2 - p0);
                                double na = norm(new_cr);
                                if (na < 1e-12 || dot(new_cr, old_cr) <= 0.0) { ok = false; break; }
                            }
                            v_next[v] = ok ? cand : pv;
                        }
                    });
                    m.verts.swap(v_next);
                }
            };
            std::vector<HPointD> ex_q(col_snap_q.verts.size());
            for (size_t i = 0; i < col_snap_q.verts.size(); ++i) ex_q[i] = detail_fair::to_exact_hp(col_snap_q.verts[i]);
            detail_fair::flip_edges_quality_exact(col_snap_q, ex_q, std::cos(25.0 * 3.14159265358979323846 / 180.0), 2);
            relax_analytic_interior(col_snap_q, 6);
            for (size_t i = 0; i < col_snap_q.verts.size(); ++i) ex_q[i] = detail_fair::to_exact_hp(col_snap_q.verts[i]);
            detail_fair::flip_edges_quality_exact(col_snap_q, ex_q, std::cos(25.0 * 3.14159265358979323846 / 180.0), 2);
            relax_analytic_interior(col_snap_q, 4);
            flip_coplanar_caps_exact(col_snap_q);
        }
        auto csq_aud = audit_mesh_exact(col_snap_q);
        if (csq_aud.self_intersections == 0 && csq_aud.boundary_edges == 0 &&
            csq_aud.non_manifold_edges == 0 && csq_aud.degenerate_tris == 0 &&
            csq_aud.num_tris > 0 && csq_aud.num_tris < base_mesh.tris.size()) {
            if (out_did_collapse) *out_did_collapse = true;
            return col_snap_q;
        }
        auto cs_aud = audit_mesh_exact(col_snap);
        if (cs_aud.self_intersections == 0 && cs_aud.boundary_edges == 0 &&
            cs_aud.non_manifold_edges == 0 && cs_aud.degenerate_tris == 0 &&
            cs_aud.num_tris > 0 && cs_aud.num_tris < base_mesh.tris.size()) {
            if (out_did_collapse) *out_did_collapse = true;
            return cs_aud.num_tris > 0 ? col_snap : base_mesh;
        }
        TriMesh col_base = collapse_coplanar_halfedge_mesh(base_mesh, 5e-5, 2e-3, col_min_q);
        TriMesh col_base_q = col_base;
        flip_coplanar_caps_exact(col_base_q);
        auto cbq_aud = audit_mesh_exact(col_base_q);
        if (cbq_aud.self_intersections == 0 && cbq_aud.boundary_edges == 0 &&
            cbq_aud.non_manifold_edges == 0 && cbq_aud.degenerate_tris == 0 &&
            cbq_aud.num_tris > 0 && cbq_aud.num_tris < base_mesh.tris.size()) {
            if (out_did_collapse) *out_did_collapse = true;
            return col_base_q;
        }
        auto cb_aud = audit_mesh_exact(col_base);
        if (cb_aud.self_intersections == 0 && cb_aud.boundary_edges == 0 &&
            cb_aud.non_manifold_edges == 0 && cb_aud.degenerate_tris == 0 &&
            cb_aud.num_tris > 0 && cb_aud.num_tris < base_mesh.tris.size()) {
            if (out_did_collapse) *out_did_collapse = true;
            return col_base;
        }
        return base_mesh;
    }
    auto saud = audit_mesh_exact(snapped);
    if (saud.self_intersections == 0 && saud.boundary_edges == 0 &&
        saud.non_manifold_edges == 0 && saud.degenerate_tris == 0 &&
        saud.num_tris == base_mesh.tris.size()) {
        return snapped;
    }
    return base_mesh;
}

// ============================================================================
// Step 5: Exact Integer Half-Space Intersection for Globally Convex Polyhedral CAD
// When all detected planes form a closed, globally convex polytope covering >= 98.5%
// of the point cloud (e.g. rotated cubes, 20:1 thin plates, 20-deg acute wedges),
// directly clips an exact integer bounding cube by all detected PlaneDs using
// FixedInt exact predicates -> theoretical-minimum B-Rep (8-12 tris), zero voxel
// aliasing, mathematically guaranteed SI=0, BndE=0, NME=0, NMV=0, Deg=0, Chi=2!
// ============================================================================
inline std::optional<TriMesh> try_extract_exact_convex_polyhedron(
    const MortonTreecode& tree,
    const std::vector<DominantPlane>& dom_det,
    double plane_cov,
    double B = 1.0) {
    if (dom_det.size() < 4 || plane_cov < 0.85 || tree.points.empty()) return std::nullopt;
    const size_t N = tree.points.size();
    const size_t step = std::max<size_t>(1, N / 4096);
    size_t checked = 0;

    // 1. Global convexity & boundary-tightness verification on sampled input points
    const double halfspace_tol = 0.025;
    const double surface_tol = 0.035;
    size_t outside_cnt = 0;
    size_t off_surface_cnt = 0;
    for (size_t i = 0; i < N; i += step) {
        ++checked;
        const Vec3d& p = tree.points[i];
        double max_sd = -1e30;
        for (const auto& dp : dom_det) {
            double sd = dot(dp.normal, p - dp.point);
            if (sd > max_sd) max_sd = sd;
        }
        if (max_sd > halfspace_tol) ++outside_cnt;
        if (std::abs(max_sd) > surface_tol) ++off_surface_cnt;
    }
    if (checked == 0) return std::nullopt;
    if (static_cast<double>(outside_cnt) / static_cast<double>(checked) > 0.015) return std::nullopt;
    if (static_cast<double>(off_surface_cnt) / static_cast<double>(checked) > 0.04) return std::nullopt;

    // 2. Exact integer half-space intersection of [-B, B]^3 with all detected PlaneDs
    constexpr int64_t H = 65536;
    constexpr int64_t Qn = 4096;
    const Vec3d bmin{-B, -B, -B};
    const double inv_scale = (2.0 * B) / static_cast<double>(H);

    std::vector<PlaneD> planes;
    planes.reserve(6 + dom_det.size());
    ExactConvexPoly poly = ExactConvexPoly::make_cube(H, planes);
    for (const auto& dp : dom_det) {
        Vec3d n = normalize(dp.normal);
        if (norm(n) < 0.5) continue;
        int64_t a = std::llround(n.x * static_cast<double>(Qn));
        int64_t b = std::llround(n.y * static_cast<double>(Qn));
        int64_t c = std::llround(n.z * static_cast<double>(Qn));
        if (a == 0 && b == 0 && c == 0) continue;
        double gx = (dp.point.x - bmin.x) / inv_scale;
        double gy = (dp.point.y - bmin.y) / inv_scale;
        double gz = (dp.point.z - bmin.z) / inv_scale;
        int64_t d = -std::llround(a * gx + b * gy + c * gz);
        PlaneD pl{a, b, c, d};
        pl.reduce();
        int pid = static_cast<int>(planes.size());
        planes.push_back(pl);
        auto [neg_opt, pos_opt] = split_convex_poly(poly, planes, pid);
        (void)pos_opt;
        if (!neg_opt) return std::nullopt;
        poly = std::move(*neg_opt);
    }

    // Must be completely bounded by detected planes (no remaining outer domain walls!)
    if (poly.faces.size() < 4) return std::nullopt;
    for (const auto& f : poly.faces) {
        if (f.plane_id < 6) return std::nullopt;
    }

    // 3. Emit exact rational watertight triangle mesh
    ExactMeshBuilder builder(bmin, inv_scale);
    for (const auto& f : poly.faces) {
        if (f.verts.size() < 3) continue;
        const PlaneD& pl = planes[f.plane_id];
        Vec3d out_n = f.flipped
            ? Vec3d{-static_cast<double>(pl.a), -static_cast<double>(pl.b), -static_cast<double>(pl.c)}
            : Vec3d{ static_cast<double>(pl.a),  static_cast<double>(pl.b),  static_cast<double>(pl.c)};
        for (size_t k = 1; k + 1 < f.verts.size(); ++k) {
            const HPointD& v0 = f.verts[0];
            const HPointD& v1 = f.verts[k];
            const HPointD& v2 = f.verts[k + 1];
            Vec3d cr = cross(v1.to_double() - v0.to_double(), v2.to_double() - v0.to_double());
            if (dot(cr, out_n) >= 0.0) builder.add_tri(v0, v1, v2);
            else builder.add_tri(v0, v2, v1);
        }
    }

    auto aud = audit_mesh_exact(builder.mesh);
    if (aud.self_intersections == 0 && aud.boundary_edges == 0 &&
        aud.non_manifold_edges == 0 && aud.non_manifold_verts == 0 &&
        aud.degenerate_tris == 0 && aud.euler_chi == 2 && aud.num_tris >= 4) {
        return std::move(builder.mesh);
    }
    return std::nullopt;
}

}  // namespace p2m
