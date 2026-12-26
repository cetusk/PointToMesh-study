// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "field.hpp"
#include "mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace p2m {

namespace detail {

// Solve 3x3 symmetric eigendecomposition via cyclic Jacobi rotations: A = V * diag(eval) * V^T
inline void jacobi_sym_3x3(double A[3][3], double eval[3], double V[3][3]) noexcept {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            V[i][j] = (i == j) ? 1.0 : 0.0;

    for (int iter = 0; iter < 32; ++iter) {
        int p = 0, q = 1;
        double max_off = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > max_off) { p = 0; q = 2; max_off = std::abs(A[0][2]); }
        if (std::abs(A[1][2]) > max_off) { p = 1; q = 2; max_off = std::abs(A[1][2]); }
        if (max_off < 1e-14) break;

        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        int r = 3 - p - q;
        double arp = A[r][p], arq = A[r][q];
        A[r][p] = A[p][r] = c * arp - s * arq;
        A[r][q] = A[q][r] = s * arp + c * arq;

        for (int i = 0; i < 3; ++i) {
            double vip = V[i][p], viq = V[i][q];
            V[i][p] = c * vip - s * viq;
            V[i][q] = s * vip + c * viq;
        }
    }
    eval[0] = A[0][0]; eval[1] = A[1][1]; eval[2] = A[2][2];
}

// Classic Dual Contouring QEF minimizer (Ju et al. 2002) using truncated SVD pseudo-inverse
// centered at mass point to minimize ||A(x - mp) - b||^2.
inline Vec3d solve_qef(const std::vector<HermiteSample>& samples,
                       const Vec3d& cell_min, const Vec3d& cell_max,
                       bool clamp_to_cell, double svd_tol = 0.05) noexcept {
    Vec3d mp{0, 0, 0};
    for (const auto& s : samples) mp = mp + s.pos;
    mp = mp / static_cast<double>(samples.size());

    double ATA[3][3] = {{0}};
    double ATb[3] = {0, 0, 0};
    for (const auto& s : samples) {
        double n[3] = {s.normal.x, s.normal.y, s.normal.z};
        double rhs = dot(s.normal, s.pos - mp);
        for (int i = 0; i < 3; ++i) {
            ATb[i] += n[i] * rhs;
            for (int j = 0; j < 3; ++j) ATA[i][j] += n[i] * n[j];
        }
    }

    double eval[3], V[3][3];
    jacobi_sym_3x3(ATA, eval, V);
    double max_ev = std::max({eval[0], eval[1], eval[2], 1e-12});

    double dx[3] = {0, 0, 0};
    for (int k = 0; k < 3; ++k) {
        if (eval[k] > svd_tol * svd_tol * max_ev) {
            double vt_b = V[0][k] * ATb[0] + V[1][k] * ATb[1] + V[2][k] * ATb[2];
            double coeff = vt_b / eval[k];
            for (int i = 0; i < 3; ++i) dx[i] += coeff * V[i][k];
        }
    }
    Vec3d x{mp.x + dx[0], mp.y + dx[1], mp.z + dx[2]};
    if (clamp_to_cell) {
        // Classic cell clamping (if QEF leaves cell, clamp or blend to cell box)
        x.x = std::clamp(x.x, cell_min.x, cell_max.x);
        x.y = std::clamp(x.y, cell_min.y, cell_max.y);
        x.z = std::clamp(x.z, cell_min.z, cell_max.z);
    }
    return x;
}

}  // namespace detail

// Baseline 2: Classic Dual Contouring with QEF (Ju et al., SIGGRAPH 2002).
// Preserves sharp CAD creases/corners via QEF, but suffers from self-intersections
// and non-manifold topology on acute angles, thin shells, and multi-sheet cells.
inline TriMesh extract_dual_contouring(const AnalyticField& field, int N,
                                       bool clamp_to_cell = true, double B = 1.0) {
    const int N1 = N + 1;
    const double h = (2.0 * B) / N;
    auto gidx = [N1](int ix, int iy, int iz) -> size_t {
        return (static_cast<size_t>(iz) * N1 + iy) * N1 + ix;
    };
    auto cidx = [N](int ix, int iy, int iz) -> size_t {
        return (static_cast<size_t>(iz) * N + iy) * N + ix;
    };
    auto gpos = [B, h](int ix, int iy, int iz) -> Vec3d {
        return {-B + ix * h, -B + iy * h, -B + iz * h};
    };

    std::vector<double> vals(static_cast<size_t>(N1) * N1 * N1);
    for (int iz = 0; iz <= N; ++iz)
        for (int iy = 0; iy <= N; ++iy)
            for (int ix = 0; ix <= N; ++ix)
                vals[gidx(ix, iy, iz)] = field.sdf(gpos(ix, iy, iz));

    static constexpr int CUBE_EDGES[12][2] = {
        {0,1},{2,3},{4,5},{6,7},
        {0,2},{1,3},{4,6},{5,7},
        {0,4},{1,5},{2,6},{3,7}
    };

    TriMesh mesh;
    std::vector<int32_t> cell_vid(static_cast<size_t>(N) * N * N, -1);

    // 1. Place one QEF dual vertex per sign-changing cell
    for (int iz = 0; iz < N; ++iz) {
        for (int iy = 0; iy < N; ++iy) {
            for (int ix = 0; ix < N; ++ix) {
                Vec3d cpos[8];
                double cval[8];
                int in_cnt = 0;
                for (int c = 0; c < 8; ++c) {
                    int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                    cpos[c] = gpos(ix + dx, iy + dy, iz + dz);
                    cval[c] = vals[gidx(ix + dx, iy + dy, iz + dz)];
                    if (cval[c] < 0.0) ++in_cnt;
                }
                if (in_cnt == 0 || in_cnt == 8) continue;

                std::vector<HermiteSample> hs;
                for (int e = 0; e < 12; ++e) {
                    int a = CUBE_EDGES[e][0], b = CUBE_EDGES[e][1];
                    if ((cval[a] < 0.0) != (cval[b] < 0.0)) {
                        hs.push_back(field.edge_crossing(cpos[a], cpos[b], cval[a], cval[b]));
                    }
                }
                Vec3d p = detail::solve_qef(hs, cpos[0], cpos[7], clamp_to_cell);
                cell_vid[cidx(ix, iy, iz)] = static_cast<int32_t>(mesh.verts.size());
                mesh.verts.push_back(p);
            }
        }
    }

    auto emit_quad = [&](int32_t v0, int32_t v1, int32_t v2, int32_t v3, bool flip) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
        uint32_t a = static_cast<uint32_t>(v0), b = static_cast<uint32_t>(v1);
        uint32_t c = static_cast<uint32_t>(v2), d = static_cast<uint32_t>(v3);
        if (flip) {
            mesh.tris.push_back({a, d, c});
            mesh.tris.push_back({a, c, b});
        } else {
            mesh.tris.push_back({a, b, c});
            mesh.tris.push_back({a, c, d});
        }
    };

    // 2. Connect 4 cells around each interior sign-change grid edge
    // X-edges: (ix, iy, iz) -> (ix+1, iy, iz), shared by (iy-1..iy) x (iz-1..iz)
    for (int iz = 1; iz < N; ++iz) {
        for (int iy = 1; iy < N; ++iy) {
            for (int ix = 0; ix < N; ++ix) {
                bool s0 = vals[gidx(ix, iy, iz)] < 0.0;
                bool s1 = vals[gidx(ix + 1, iy, iz)] < 0.0;
                if (s0 == s1) continue;
                emit_quad(cell_vid[cidx(ix, iy - 1, iz - 1)],
                          cell_vid[cidx(ix, iy,     iz - 1)],
                          cell_vid[cidx(ix, iy,     iz    )],
                          cell_vid[cidx(ix, iy - 1, iz    )],
                          /*flip=*/!s0);
            }
        }
    }
    // Y-edges: (ix, iy, iz) -> (ix, iy+1, iz), shared by (ix-1..ix) x (iz-1..iz)
    for (int iz = 1; iz < N; ++iz) {
        for (int iy = 0; iy < N; ++iy) {
            for (int ix = 1; ix < N; ++ix) {
                bool s0 = vals[gidx(ix, iy, iz)] < 0.0;
                bool s1 = vals[gidx(ix, iy + 1, iz)] < 0.0;
                if (s0 == s1) continue;
                emit_quad(cell_vid[cidx(ix - 1, iy, iz - 1)],
                          cell_vid[cidx(ix - 1, iy, iz    )],
                          cell_vid[cidx(ix,     iy, iz    )],
                          cell_vid[cidx(ix,     iy, iz - 1)],
                          /*flip=*/!s0);
            }
        }
    }
    // Z-edges: (ix, iy, iz) -> (ix, iy, iz+1), shared by (ix-1..ix) x (iy-1..iy)
    for (int iz = 0; iz < N; ++iz) {
        for (int iy = 1; iy < N; ++iy) {
            for (int ix = 1; ix < N; ++ix) {
                bool s0 = vals[gidx(ix, iy, iz)] < 0.0;
                bool s1 = vals[gidx(ix, iy, iz + 1)] < 0.0;
                if (s0 == s1) continue;
                emit_quad(cell_vid[cidx(ix - 1, iy - 1, iz)],
                          cell_vid[cidx(ix,     iy - 1, iz)],
                          cell_vid[cidx(ix,     iy,     iz)],
                          cell_vid[cidx(ix - 1, iy,     iz)],
                          /*flip=*/!s0);
            }
        }
    }

    return mesh;
}

}  // namespace p2m
