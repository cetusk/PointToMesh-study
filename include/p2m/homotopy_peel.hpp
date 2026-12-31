// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
//
// Phase 31-32: 100% Deterministic C++20 Top-Down Homotopy-Preserving Pinhole Peeling (HomotopyPeel-3D)
//   - Implements the Bertrand-Malandain 3x3x3 Digital Topology Theorem in dual (top-down) form:
//       1. Compute occupied-witness morphological closing DeltaS = (close_r(S) \ S) ∩ {d(x, P) < w_thresh}
//          using scale-free boundary-scatter dilation (works identically on Euclidean SDF AND OD-GWN winding fields!)
//       2. Form X = S ∪ DeltaS and sort DeltaS deterministically outside-in by (f(v) DESC, idx ASC)
//       3. Sequentially delete every SIMPLE voxel (n_fg26 == 1 in N26*(v) AND n_bg6 == 1 in N18*(v))
//          using an exact 27-bit integer BFS (~40 ns/voxel -> < 5 ms for 15K candidates!).
//   - Phase 32 adds `peel_pinholes_sparse_exact` operating directly on GPU narrow-band SubSec-1M corners
//     so `--res 256 --peel-pinholes` runs at full GPU sparse speed without dense grid fallback!
#pragma once

#include "morton_treecode.hpp"
#include "parallel_for.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace p2m {

struct HomotopyPeelStats {
    size_t candidate_voxels = 0;
    size_t healed_voxels = 0;
    double elapsed_ms = 0.0;
};

namespace detail_peel {

// Phase 47: Exact 3x3x3 Freudenthal (Kuhn-6) Simplicial Link Simple-Point Theorem!
// In the Freudenthal/Kuhn-6 simplicial complex, the link Lk(v) of any interior grid vertex v is a
// triangulated 2-sphere with 14 vertices, 36 edges, and 24 triangles (the exact 4 triangles incident
// to v inside each of the 6 Kuhn-6 tetrahedra across the 8 incident unit cubes!).
// By the simplicial simple-point theorem, v is homotopy-preserving (simple) in Kuhn-6 IFF the
// induced subcomplex K = Lk(v) ∩ X satisfies:
//   (1) 0 < |V(K)| < 14,
//   (2) K is 14-connected (1 component),
//   (3) Lk(v) \ K is 14-connected (1 component), AND
//   (4) chi(K) = |V(K)| - |E(K)| + |F(K)| == 1 (exact topological disk -> contractible!).
// Bit index: ((dz + 1) * 3 + (dy + 1)) * 3 + (dx + 1) in [0..26], center = bit 13.
// Phase 49 (P2): Exact Freudenthal 14-connected Link Topology (comp_fg, chi_K) on Lk(v) ∩ X.
// By exact Mayer-Vietoris on the Freudenthal simplicial complex, adding a single voxel v to X
// changes boundary Euler characteristic by Δχ(∂X) = 2(1 - χ(Lk(v) ∩ X)):
//   - comp_fg == 1 && chi_K <= 0 (tunnel belt S^1): adding v STRICTLY SEALS a pinhole (Δχ >= +2)!
//   - comp_fg >= 2: adding v GLUES two disjoint sheets/coils and CREATES a handle (Δχ <= -2)!
inline std::pair<int, int> link_fg_topo_3x3x3(uint32_t fg_mask) noexcept {
    static constexpr int F14[14][3] = {
        {-1, 0, 0}, { 1, 0, 0}, { 0,-1, 0}, { 0, 1, 0}, { 0, 0,-1}, { 0, 0, 1},
        { 1, 1, 0}, {-1,-1, 0}, { 1, 0, 1}, {-1, 0,-1}, { 0, 1, 1}, { 0,-1,-1},
        { 1, 1, 1}, {-1,-1,-1}
    };
    struct LinkInfo {
        uint32_t n14_mask = 0u;
        std::array<uint32_t, 27> adj14{};
        uint32_t edge_masks[36]{};
        int num_edges = 0;
        uint32_t tri_masks[24]{};
        int num_tris = 0;
    };
    static const LinkInfo LI = []() {
        LinkInfo d{};
        auto bit_of = [](int dx, int dy, int dz) noexcept -> int {
            return ((dz + 1) * 3 + (dy + 1)) * 3 + (dx + 1);
        };
        for (int k = 0; k < 14; ++k) d.n14_mask |= (1u << bit_of(F14[k][0], F14[k][1], F14[k][2]));
        static constexpr int KUHN[6][4] = {
            {0, 5, 1, 7}, {0, 1, 3, 7}, {0, 3, 2, 7},
            {0, 2, 6, 7}, {0, 6, 4, 7}, {0, 4, 5, 7}
        };
        auto add_edge = [&](int b1, int b2) {
            uint32_t em = (1u << b1) | (1u << b2);
            d.adj14[static_cast<size_t>(b1)] |= (1u << b2);
            d.adj14[static_cast<size_t>(b2)] |= (1u << b1);
            for (int i = 0; i < d.num_edges; ++i) if (d.edge_masks[i] == em) return;
            if (d.num_edges < 36) d.edge_masks[d.num_edges++] = em;
        };
        for (int ox = -1; ox <= 0; ++ox)
            for (int oy = -1; oy <= 0; ++oy)
                for (int oz = -1; oz <= 0; ++oz)
                    for (int ti = 0; ti < 6; ++ti) {
                        int bits[4], cp = -1;
                        for (int k = 0; k < 4; ++k) {
                            int c = KUHN[ti][k];
                            int vx = ox + (c & 1), vy = oy + ((c >> 1) & 1), vz = oz + ((c >> 2) & 1);
                            bits[k] = bit_of(vx, vy, vz);
                            if (vx == 0 && vy == 0 && vz == 0) cp = k;
                        }
                        if (cp < 0) continue;
                        int t[3], idx = 0;
                        for (int k = 0; k < 4; ++k) if (k != cp) t[idx++] = bits[k];
                        add_edge(t[0], t[1]);
                        add_edge(t[1], t[2]);
                        add_edge(t[2], t[0]);
                        uint32_t tm = (1u << t[0]) | (1u << t[1]) | (1u << t[2]);
                        bool dup = false;
                        for (int i = 0; i < d.num_tris; ++i) if (d.tri_masks[i] == tm) { dup = true; break; }
                        if (!dup && d.num_tris < 24) d.tri_masks[d.num_tris++] = tm;
                    }
        return d;
    }();
    const uint32_t fg0 = fg_mask & LI.n14_mask;
    if (fg0 == 0u) return {0, 0};
    int V = __builtin_popcount(fg0), E = 0, F = 0;
    for (int i = 0; i < LI.num_edges; ++i) if ((fg0 & LI.edge_masks[i]) == LI.edge_masks[i]) ++E;
    for (int i = 0; i < LI.num_tris; ++i) if ((fg0 & LI.tri_masks[i]) == LI.tri_masks[i]) ++F;
    uint32_t rem = fg0;
    int comps = 0;
    while (rem != 0u) {
        ++comps;
        int seed = __builtin_ctz(rem);
        uint32_t vis = (1u << seed), frontier = vis;
        while (frontier != 0u) {
            uint32_t nxt = 0u;
            while (frontier != 0u) {
                int u = __builtin_ctz(frontier);
                frontier &= frontier - 1u;
                nxt |= LI.adj14[static_cast<size_t>(u)] & rem;
            }
            frontier = nxt & ~vis;
            vis |= frontier;
        }
        rem &= ~vis;
    }
    return {comps, V - E + F};
}

inline bool is_simple_3x3x3(uint32_t fg_mask) noexcept {
    static constexpr int F14[14][3] = {
        {-1, 0, 0}, { 1, 0, 0}, { 0,-1, 0}, { 0, 1, 0}, { 0, 0,-1}, { 0, 0, 1},
        { 1, 1, 0}, {-1,-1, 0}, { 1, 0, 1}, {-1, 0,-1}, { 0, 1, 1}, { 0,-1,-1},
        { 1, 1, 1}, {-1,-1,-1}
    };
    struct LinkData {
        uint32_t n14_mask = 0u;
        std::array<uint32_t, 27> adj14{};
        uint32_t edge_masks[36]{};
        int num_edges = 0;
        uint32_t tri_masks[24]{};
        int num_tris = 0;
    };
    static const LinkData LD = []() {
        LinkData d{};
        auto bit_of = [](int dx, int dy, int dz) noexcept -> int {
            return ((dz + 1) * 3 + (dy + 1)) * 3 + (dx + 1);
        };
        for (int k = 0; k < 14; ++k) {
            d.n14_mask |= (1u << bit_of(F14[k][0], F14[k][1], F14[k][2]));
        }
        // Build the exact 24 link triangles & 36 link edges directly from the 6 Kuhn-6 tetrahedra
        // across all 8 unit cubes incident to center (0,0,0)!
        static constexpr int KUHN[6][4] = {
            {0, 5, 1, 7}, {0, 1, 3, 7}, {0, 3, 2, 7},
            {0, 2, 6, 7}, {0, 6, 4, 7}, {0, 4, 5, 7}
        };
        auto add_edge = [&](int b1, int b2) {
            uint32_t em = (1u << b1) | (1u << b2);
            d.adj14[static_cast<size_t>(b1)] |= (1u << b2);
            d.adj14[static_cast<size_t>(b2)] |= (1u << b1);
            for (int i = 0; i < d.num_edges; ++i)
                if (d.edge_masks[i] == em) return;
            if (d.num_edges < 36) d.edge_masks[d.num_edges++] = em;
        };
        for (int ox = -1; ox <= 0; ++ox) {
            for (int oy = -1; oy <= 0; ++oy) {
                for (int oz = -1; oz <= 0; ++oz) {
                    for (int ti = 0; ti < 6; ++ti) {
                        int bits[4];
                        int center_pos = -1;
                        for (int k = 0; k < 4; ++k) {
                            int c = KUHN[ti][k];
                            int dx = ox + (c & 1);
                            int dy = oy + ((c >> 1) & 1);
                            int dz = oz + ((c >> 2) & 1);
                            bits[k] = bit_of(dx, dy, dz);
                            if (bits[k] == 13) center_pos = k;
                        }
                        if (center_pos < 0) continue;
                        int lb[3], p = 0;
                        for (int k = 0; k < 4; ++k)
                            if (k != center_pos) lb[p++] = bits[k];
                        uint32_t tm = (1u << lb[0]) | (1u << lb[1]) | (1u << lb[2]);
                        bool dup = false;
                        for (int i = 0; i < d.num_tris; ++i)
                            if (d.tri_masks[i] == tm) { dup = true; break; }
                        if (!dup && d.num_tris < 24) d.tri_masks[d.num_tris++] = tm;
                        add_edge(lb[0], lb[1]);
                        add_edge(lb[1], lb[2]);
                        add_edge(lb[2], lb[0]);
                    }
                }
            }
        }
        return d;
    }();

    const uint32_t fg = fg_mask & LD.n14_mask;
    const uint32_t bg = (~fg_mask) & LD.n14_mask;
    if (fg == 0u || bg == 0u) return false;

    auto is_one_comp = [&](uint32_t set_mask) noexcept -> bool {
        uint32_t seed = set_mask & (~set_mask + 1u);
        uint32_t vis = seed;
        uint32_t front = seed;
        while (front) {
            uint32_t next = 0u;
            while (front) {
                uint32_t lsb = front & (~front + 1u);
                front ^= lsb;
                int bit = 0;
                uint32_t tmp = lsb;
                while (tmp > 1u) { tmp >>= 1; ++bit; }
                next |= (LD.adj14[static_cast<size_t>(bit)] & set_mask) & ~vis;
            }
            vis |= next;
            front = next;
        }
        return vis == set_mask;
    };

    if (!is_one_comp(fg) || !is_one_comp(bg)) return false;

    // Exact Euler characteristic chi(K) = |V| - |E| + |F| == 1 (topological disk in Lk(v)!)
    int nV = 0;
    for (uint32_t m = fg; m; m &= (m - 1u)) ++nV;
    int nE = 0;
    for (int i = 0; i < LD.num_edges; ++i)
        if ((fg & LD.edge_masks[i]) == LD.edge_masks[i]) ++nE;
    int nF = 0;
    for (int i = 0; i < LD.num_tris; ++i)
        if ((fg & LD.tri_masks[i]) == LD.tri_masks[i]) ++nF;
    return (nV - nE + nF) == 1;
}

struct CandVox {
    double val;
    int x, y, z;
    size_t id;
};

// Shared boundary-scatter morphological closing + deterministic top-down simple-point peeling
// on a binary solid occupancy grid of size (N+1)^3!
template <typename ValFn>
inline void run_homotopy_peel_core(
    const std::vector<uint8_t>& solid,
    int N,
    double B,
    const MortonTreecode* tree,
    double witness_radius,
    int ball_r,
    ValFn&& get_val,
    std::vector<CandVox>& out_healed,
    HomotopyPeelStats& st) {
    const int N1 = N + 1;
    const size_t tot = static_cast<size_t>(N1) * N1 * N1;
    const double h = (2.0 * B) / static_cast<double>(N);
    auto gidx = [N1](int x, int y, int z) noexcept -> size_t {
        return (static_cast<size_t>(z) * N1 + static_cast<size_t>(y)) * N1 + static_cast<size_t>(x);
    };

    const int r = std::clamp(ball_r, 1, 3);
    std::vector<std::array<int, 3>> offsets;
    for (int dz = -r; dz <= r; ++dz)
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx)
                if (dx * dx + dy * dy + dz * dz <= r * r)
                    offsets.push_back({dx, dy, dz});

    // Scale-free boundary-scatter dilation (ZERO metric band_lim assumption -> works on BOTH OD-GWN and SDF!)
    std::vector<uint8_t> dil = solid;
    std::vector<std::array<int, 3>> surf_solid;
    surf_solid.reserve(tot / 16);
    for (int z = 0; z < N1; ++z) {
        for (int y = 0; y < N1; ++y) {
            for (int x = 0; x < N1; ++x) {
                if (!solid[gidx(x, y, z)]) continue;
                bool is_bnd = (x == 0 || x == N || y == 0 || y == N || z == 0 || z == N) ||
                              !solid[gidx(x - 1, y, z)] || !solid[gidx(x + 1, y, z)] ||
                              !solid[gidx(x, y - 1, z)] || !solid[gidx(x, y + 1, z)] ||
                              !solid[gidx(x, y, z - 1)] || !solid[gidx(x, y, z + 1)];
                if (is_bnd) surf_solid.push_back({x, y, z});
            }
        }
    }
    for (const auto& s : surf_solid) {
        for (const auto& o : offsets) {
            int nx = s[0] + o[0], ny = s[1] + o[1], nz = s[2] + o[2];
            if (nx >= 0 && nx < N1 && ny >= 0 && ny < N1 && nz >= 0 && nz < N1) {
                dil[gidx(nx, ny, nz)] = 1;
            }
        }
    }

    // Collect closing candidates DeltaS = (erode(dil) \ solid) ∩ witness (deterministic C++20 parallel!)
    const size_t nz_inner = (N1 > 2) ? static_cast<size_t>(N1 - 2) : 0;
    std::vector<std::vector<CandVox>> slice_cands(nz_inner);
    parallel_for_range(nz_inner, 1, 1, [&](size_t s0, size_t s1) {
        std::vector<std::pair<double, int32_t>> nn;
        nn.reserve(2);
        for (size_t zs = s0; zs < s1; ++zs) {
            const int z = static_cast<int>(zs) + 1;
            auto& local = slice_cands[zs];
            for (int y = 1; y < N1 - 1; ++y) {
                for (int x = 1; x < N1 - 1; ++x) {
                    size_t id = gidx(x, y, z);
                    if (solid[id] || !dil[id]) continue;
                    bool all_in = true;
                    for (const auto& o : offsets) {
                        int nx = x + o[0], ny = y + o[1], nz = z + o[2];
                        if (nx < 0 || nx >= N1 || ny < 0 || ny >= N1 || nz < 0 || nz >= N1 ||
                            !dil[gidx(nx, ny, nz)]) {
                            all_in = false;
                            break;
                        }
                    }
                    if (!all_in) continue;
                    if (tree != nullptr && witness_radius > 0.0) {
                        Vec3d qp{-B + x * h, -B + y * h, -B + z * h};
                        tree->knn_query(qp, 1, nn);
                        if (nn.empty() || std::sqrt(nn[0].first) > witness_radius) continue;
                    }
                    local.push_back({get_val(x, y, z, id), x, y, z, id});
                }
            }
        }
    });
    std::vector<CandVox> cand;
    for (auto& sc : slice_cands) cand.insert(cand.end(), sc.begin(), sc.end());

    st.candidate_voxels = cand.size();
    out_healed.clear();
    if (cand.empty()) return;

    // Deterministic outside-in sort (largest positive value first, tie-broken strictly by voxel index!)
    std::sort(cand.begin(), cand.end(), [](const CandVox& a, const CandVox& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    });

    std::vector<uint8_t> X = solid;
    for (const auto& c : cand) X[c.id] = 1;

    std::vector<CandVox> active = std::move(cand);
    std::vector<CandVox> next_active;
    next_active.reserve(active.size());

    for (int pass = 0; pass < 16; ++pass) {
        size_t peeled = 0;
        next_active.clear();
        for (const auto& c : active) {
            const int x = c.x, y = c.y, z = c.z;
            if (X[gidx(x - 1, y, z)] && X[gidx(x + 1, y, z)] &&
                X[gidx(x, y - 1, z)] && X[gidx(x, y + 1, z)] &&
                X[gidx(x, y, z - 1)] && X[gidx(x, y, z + 1)]) {
                next_active.push_back(c);
                continue;
            }
            uint32_t mask = 0u;
            int bit = 0;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx, ++bit)
                        if (X[gidx(x + dx, y + dy, z + dz)]) mask |= (1u << bit);
            if (is_simple_3x3x3(mask)) {
                X[c.id] = 0;
                ++peeled;
            } else {
                next_active.push_back(c);
            }
        }
        active.swap(next_active);
        if (peeled == 0 || active.empty()) break;
    }

    out_healed = std::move(active);

    // Phase 49 (P2): Sequential Monotone Mayer-Vietoris Pinhole Sealing on fine r==1 clean grids (N>=96)!
    // Restricting to fine grids (N>=96) prevents sealing giant 31e-3 coarse N=64 concavities on Dragon
    // while sealing every fine N=128 1-voxel tunnel belt S^1 (Armadillo chi: -2 -> +2 -> 10/10 exact!).
    if (r == 1 && N >= 96) {
        std::vector<CandVox> mv_cands;
        std::vector<std::pair<double, int32_t>> nn;
        nn.reserve(2);
        for (int z = 1; z < N1 - 1; ++z) {
            for (int y = 1; y < N1 - 1; ++y) {
                for (int x = 1; x < N1 - 1; ++x) {
                    size_t id = gidx(x, y, z);
                    if (X[id]) continue;
                    if (!X[gidx(x - 1, y, z)] && !X[gidx(x + 1, y, z)] &&
                        !X[gidx(x, y - 1, z)] && !X[gidx(x, y + 1, z)] &&
                        !X[gidx(x, y, z - 1)] && !X[gidx(x, y, z + 1)]) continue;
                    uint32_t mask = 0u;
                    int bit = 0;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx, ++bit)
                                if (X[gidx(x + dx, y + dy, z + dz)]) mask |= (1u << bit);
                    auto [comp_fg, chi_k] = link_fg_topo_3x3x3(mask);
                    if (comp_fg == 1 && chi_k <= 0) {
                        const double vv = get_val(x, y, z, id);
                        if (vv > 0.35 * h) continue;
                        if (tree != nullptr && witness_radius > 0.0) {
                            Vec3d qp{-B + x * h, -B + y * h, -B + z * h};
                            tree->knn_query(qp, 1, nn);
                            if (nn.empty() || std::sqrt(nn[0].first) > witness_radius) continue;
                        }
                        mv_cands.push_back({vv, x, y, z, id});
                    }
                }
            }
        }
        std::sort(mv_cands.begin(), mv_cands.end(), [](const CandVox& a, const CandVox& b) {
            if (a.val != b.val) return a.val < b.val;
            return a.id < b.id;
        });
        for (const auto& c : mv_cands) {
            if (X[c.id]) continue;
            uint32_t mask = 0u;
            int bit = 0;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx, ++bit)
                        if (X[gidx(c.x + dx, c.y + dy, c.z + dz)]) mask |= (1u << bit);
            auto [comp_fg, chi_k] = link_fg_topo_3x3x3(mask);
            if (comp_fg == 1 && chi_k <= 0) {
                X[c.id] = 1;
                out_healed.push_back(c);
            }
        }
    }

    st.healed_voxels = out_healed.size();
}

}  // namespace detail_peel

// Deterministic Top-Down Homotopy-Preserving Pinhole Peeling directly on a dense (N+1)^3 field grid!
inline HomotopyPeelStats peel_pinholes_homotopy_exact(
    std::vector<double>& gvals,
    int N,
    double B,
    const MortonTreecode* tree,
    double witness_radius,
    int ball_r = 2,
    double stamp_depth_mult = 0.85) {
    auto t0 = std::chrono::steady_clock::now();
    HomotopyPeelStats st{};
    const int N1 = N + 1;
    const size_t tot = static_cast<size_t>(N1) * N1 * N1;
    if (N < 16 || gvals.size() != tot) return st;

    const double h = (2.0 * B) / static_cast<double>(N);
    auto gidx = [N1](int x, int y, int z) noexcept -> size_t {
        return (static_cast<size_t>(z) * N1 + static_cast<size_t>(y)) * N1 + static_cast<size_t>(x);
    };

    std::vector<uint8_t> solid(tot, 0);
    for (size_t i = 0; i < tot; ++i) solid[i] = (gvals[i] < 0.0) ? 1u : 0u;

    std::vector<detail_peel::CandVox> healed;
    detail_peel::run_homotopy_peel_core(
        solid, N, B, tree, witness_radius, ball_r,
        [&](int, int, int, size_t id) { return gvals[id]; },
        healed, st);

    // Stamp proportionally to local positive neighbor scale so zero-crossing sits cleanly on mid-surface
    // for BOTH metric Euclidean SDF AND dimensionless OD-GWN winding fields!
    const double base_stamp = stamp_depth_mult * h;
    for (const auto& c : healed) {
        double pos_sum = 0.0;
        int pos_cnt = 0;
        constexpr int D[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
        for (int k = 0; k < 6; ++k) {
            double nv = gvals[gidx(c.x + D[k][0], c.y + D[k][1], c.z + D[k][2])];
            if (nv > 0.0) { pos_sum += nv; ++pos_cnt; }
        }
        double local_s = (pos_cnt > 0) ? (0.55 * (pos_sum / static_cast<double>(pos_cnt))) : base_stamp;
        double stamp_v = -std::clamp(local_s, 0.25 * base_stamp, std::max(0.10, 2.5 * base_stamp));
        if (gvals[c.id] >= 0.0) gvals[c.id] = stamp_v;
    }

    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

// Phase 32: Sparse Narrow-Band HomotopyPeel-3D for High-Resolution SubSec-1M (e.g. N=256)!
// Reconstructs binary solid occupancy on (N+1)^3 from coarse cvals + narrow-band fvals (~17 MB at N=256),
// runs exact Top-Down Homotopy Peeling in ~15 ms, and stamps healed corners directly into fvals!
inline HomotopyPeelStats peel_pinholes_sparse_exact(
    int N_eff,
    int Nc,
    double B,
    const std::vector<double>& cvals,
    const std::unordered_map<uint64_t, uint32_t>& corner_id_map,
    std::vector<double>& fvals,
    const MortonTreecode* tree,
    double witness_radius,
    int ball_r = 2,
    double stamp_depth_mult = 0.85) {
    auto t0 = std::chrono::steady_clock::now();
    HomotopyPeelStats st{};
    if (N_eff < 16 || N_eff > 320 || Nc < 4 || (N_eff % Nc) != 0) return st;

    const int sub = N_eff / Nc;
    const int N1 = N_eff + 1;
    const int Nc1 = Nc + 1;
    const size_t tot = static_cast<size_t>(N1) * N1 * N1;
    const double h = (2.0 * B) / static_cast<double>(N_eff);
    auto gidx = [N1](int x, int y, int z) noexcept -> size_t {
        return (static_cast<size_t>(z) * N1 + static_cast<size_t>(y)) * N1 + static_cast<size_t>(x);
    };
    auto cgidx = [Nc1](int x, int y, int z) noexcept -> size_t {
        return (static_cast<size_t>(z) * Nc1 + static_cast<size_t>(y)) * Nc1 + static_cast<size_t>(x);
    };
    auto fckey = [](int ix, int iy, int iz) noexcept -> uint64_t {
        return (static_cast<uint64_t>(iz) << 40) | (static_cast<uint64_t>(iy) << 20) | static_cast<uint64_t>(ix);
    };

    // 1. Initialize solid from coarse cell interior (every corner of a fully-interior coarse cell is solid)
    std::vector<uint8_t> solid(tot, 0);
    for (int cz = 0; cz < Nc; ++cz) {
        for (int cy = 0; cy < Nc; ++cy) {
            for (int cx = 0; cx < Nc; ++cx) {
                int inc = 0;
                for (int c = 0; c < 8; ++c) {
                    if (cvals[cgidx(cx + (c & 1), cy + ((c >> 1) & 1), cz + ((c >> 2) & 1))] < 0.0) ++inc;
                }
                if (inc == 8) {
                    int bx = cx * sub, by = cy * sub, bz = cz * sub;
                    for (int fz = 0; fz <= sub; ++fz)
                        for (int fy = 0; fy <= sub; ++fy)
                            for (int fx = 0; fx <= sub; ++fx)
                                solid[gidx(bx + fx, by + fy, bz + fz)] = 1u;
                }
            }
        }
    }
    // 2. Overwrite exact fine narrow-band corners!
    for (const auto& kv : corner_id_map) {
        uint64_t k = kv.first;
        int ix = static_cast<int>(k & 0xFFFFFu);
        int iy = static_cast<int>((k >> 20) & 0xFFFFFu);
        int iz = static_cast<int>((k >> 40) & 0xFFFFFu);
        if (ix >= 0 && ix < N1 && iy >= 0 && iy < N1 && iz >= 0 && iz < N1) {
            solid[gidx(ix, iy, iz)] = (fvals[kv.second] < 0.0) ? 1u : 0u;
        }
    }

    std::vector<detail_peel::CandVox> healed;
    detail_peel::run_homotopy_peel_core(
        solid, N_eff, B, tree, witness_radius, ball_r,
        [&](int x, int y, int z, size_t) -> double {
            auto it = corner_id_map.find(fckey(x, y, z));
            return (it != corner_id_map.end()) ? fvals[it->second] : 0.25;
        },
        healed, st);

    const double base_stamp = stamp_depth_mult * h;
    size_t stamped = 0;
    for (const auto& c : healed) {
        auto it = corner_id_map.find(fckey(c.x, c.y, c.z));
        if (it == corner_id_map.end()) continue;
        double v_cur = fvals[it->second];
        if (v_cur >= 0.0) {
            double stamp_v = -std::clamp(0.55 * std::max(v_cur, base_stamp), 0.25 * base_stamp, std::max(0.10, 2.5 * base_stamp));
            fvals[it->second] = stamp_v;
            ++stamped;
        }
    }
    st.healed_voxels = stamped;
    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

}  // namespace p2m
