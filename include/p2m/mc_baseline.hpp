// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "field.hpp"
#include "mesh.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace p2m {

// Kuhn 6-tetrahedra decomposition of a unit cube [0,1]^3.
// Corners indexed bitmask (ix | (iy<<1) | (iz<<2)):
// 0:(0,0,0) 1:(1,0,0) 2:(0,1,0) 3:(1,1,0) 4:(0,0,1) 5:(1,0,1) 6:(0,1,1) 7:(1,1,1)
// All 6 tetrahedra share main diagonal (0 -> 7) and have POSITIVE orientation det([v1-v0,v2-v0,v3-v0]) > 0.
inline constexpr std::array<std::array<int, 4>, 6> KUHN_TETS = {{
    {0, 1, 3, 7},
    {0, 3, 2, 7},
    {0, 2, 6, 7},
    {0, 6, 4, 7},
    {0, 4, 5, 7},
    {0, 5, 1, 7}
}};

// Baseline 1: Watertight Marching Tetrahedra (MT) on uniform N^3 grid over [-B, B]^3.
// Guaranteed watertight & self-intersection-free (with exact quantized edge crossings),
// but rounds off sharp edges/corners.
inline TriMesh extract_marching_tetrahedra(const AnalyticField& field, int N, double B = 1.0) {
    if (N <= 0 || !(B > 0.0)) return {};
    const int N1 = N + 1;
    const double h = (2.0 * B) / N;
    auto gidx = [N1](int ix, int iy, int iz) -> size_t {
        return (static_cast<size_t>(iz) * N1 + iy) * N1 + ix;
    };
    auto gpos = [B, h](int ix, int iy, int iz) -> Vec3d {
        return {-B + ix * h, -B + iy * h, -B + iz * h};
    };

    std::vector<double> vals(static_cast<size_t>(N1) * N1 * N1);
    for (int iz = 0; iz <= N; ++iz)
        for (int iy = 0; iy <= N; ++iy)
            for (int ix = 0; ix <= N; ++ix)
                vals[gidx(ix, iy, iz)] = field.sdf(gpos(ix, iy, iz));

    TriMesh mesh;
    std::unordered_map<uint64_t, uint32_t> edge_vmap;
    edge_vmap.reserve(static_cast<size_t>(N) * N * 12);

    auto get_edge_vertex = [&](size_t u, size_t v, const Vec3d& pu, const Vec3d& pv,
                               double fu, double fv) -> uint32_t {
        uint64_t lo = std::min(u, v), hi = std::max(u, v);
        uint64_t key = (lo << 32) | hi;
        auto it = edge_vmap.find(key);
        if (it != edge_vmap.end()) return it->second;
        HermiteSample hs = (u < v)
            ? field.edge_crossing(pu, pv, fu, fv)
            : field.edge_crossing(pv, pu, fv, fu);
        // Clamp strictly away from endpoints to avoid degenerate zero-area triangles
        Vec3d d = pv - pu;
        double dd = dot(d, d);
        double t = (dd > 1e-18) ? std::clamp(dot(hs.pos - pu, d) / dd, 1e-4, 1.0 - 1e-4) : 0.5;
        Vec3d p = pu + d * t;
        uint32_t id = static_cast<uint32_t>(mesh.verts.size());
        mesh.verts.push_back(p);
        edge_vmap.emplace(key, id);
        return id;
    };

    auto emit_oriented = [&](uint32_t ia, uint32_t ib, uint32_t ic, const Vec3d& out_hint) {
        Vec3d n = cross(mesh.verts[ib] - mesh.verts[ia], mesh.verts[ic] - mesh.verts[ia]);
        if (dot(n, out_hint) < 0.0) std::swap(ib, ic);
        mesh.tris.push_back({ia, ib, ic});
    };

    for (int iz = 0; iz < N; ++iz) {
        for (int iy = 0; iy < N; ++iy) {
            for (int ix = 0; ix < N; ++ix) {
                size_t cid[8];
                Vec3d cpos[8];
                double cval[8];
                int in_cnt = 0;
                for (int c = 0; c < 8; ++c) {
                    int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
                    cid[c] = gidx(ix + dx, iy + dy, iz + dz);
                    cpos[c] = gpos(ix + dx, iy + dy, iz + dz);
                    cval[c] = vals[cid[c]];
                    if (cval[c] < 0.0) ++in_cnt;
                }
                if (in_cnt == 0 || in_cnt == 8) continue;

                for (const auto& tet : KUHN_TETS) {
                    int ins[4], outs[4];
                    int ni = 0, no = 0;
                    for (int k = 0; k < 4; ++k) {
                        int c = tet[k];
                        if (cval[c] < 0.0) ins[ni++] = c;
                        else outs[no++] = c;
                    }
                    if (ni == 0 || ni == 4) continue;
                    auto ev = [&](int a, int b) {
                        return get_edge_vertex(cid[a], cid[b], cpos[a], cpos[b], cval[a], cval[b]);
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
                        // ni == 2, no == 2: quad (i0-o0, i0-o1, i1-o1, i1-o0); tie t1 winding to t0!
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
    return mesh;
}

}  // namespace p2m
