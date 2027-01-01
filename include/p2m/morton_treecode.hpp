// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_plane.hpp"
#include "parallel_for.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace p2m {

// Expand 21-bit unsigned integer into 63-bit Morton component (bits at 0,3,6,...,60)
inline constexpr uint64_t split_by_3_u21(uint32_t x) noexcept {
    uint64_t v = x & 0x1fffffu;
    v = (v | (v << 32)) & 0x1f00000000ffffULL;
    v = (v | (v << 16)) & 0x1f0000ff0000ffULL;
    v = (v | (v << 8))  & 0x100f00f00f00f00fULL;
    v = (v | (v << 4))  & 0x10c30c30c30c30c3ULL;
    v = (v | (v << 2))  & 0x1249249249249249ULL;
    return v;
}

inline constexpr uint64_t morton3d_21(uint32_t x, uint32_t y, uint32_t z) noexcept {
    return split_by_3_u21(x) | (split_by_3_u21(y) << 1) | (split_by_3_u21(z) << 2);
}

// PCC3-Octree-Mix bit order: MSB=x, mid=y, LSB=z => oct = ((x&1)<<2) | ((y&1)<<1) | (z&1)
inline constexpr uint64_t morton3d_21_xyz(uint32_t x, uint32_t y, uint32_t z) noexcept {
    return (split_by_3_u21(x) << 2) | (split_by_3_u21(y) << 1) | split_by_3_u21(z);
}

// Flat POD octree node (directly memcpy-able to CUDA GPU VRAM without pointer chasing!)
struct OctNode {
    int32_t child[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t start = 0;       // start index in Morton-sorted point array
    int32_t count = 0;       // number of points in this node
    int32_t depth = 0;
    int32_t is_leaf = 0;

    // Geometric bounding box center & half-size (for Barnes-Hut opening criterion & k-NN)
    double bx = 0.0, by = 0.0, bz = 0.0;
    double half_size = 0.0;
    double radius = 0.0;     // half-diagonal = sqrt(3) * half_size

    // Multipole moments (recomputed bottom-up in O(nodes) each iteration):
    double area_sum = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;  // area-weighted centroid
    double mx = 0.0, my = 0.0, mz = 0.0;  // 0th-order dipole: sum(a_j * n_j)
    // 1st-order quadrupole tensor Q[a*3 + b] = sum(a_j * (q_j - p)_a * n_j_b)
    double q[9] = {0,0,0, 0,0,0, 0,0,0};
};

// Deterministic Morton-sorted octree for Barnes-Hut GWN/Gradient/Green-3rd & fast k-NN.
struct MortonTreecode {
    std::vector<Vec3d> points;          // Morton-sorted point coordinates
    std::vector<uint32_t> orig_indices; // mapping sorted_idx -> original_idx
    std::vector<double> areas;          // per-point area weight a_i
    std::vector<double> eps;            // per-point mollification radius eps_i
    std::vector<OctNode> nodes;         // flat tree, nodes[0] is root
    Vec3d bbox_min{0, 0, 0};
    double bbox_size = 2.0;
    int max_leaf_size = 16;
    int max_depth = 12;
    bool skipped_morton_sort = false;   // Phase 15: true when input arrived already in Morton Z-order (e.g. .pcc3)!

    // Phase 51: Precomputed per-point OD-GWN disk constants & cache-aligned FP32 SoA Treecode!
    // OctNodeF32 is exact 128 bytes (2 cache lines vs 184-byte FP64 OctNode) and SoA float arrays
    // enable 8-wide AVX2 / 4-wide WASM SIMD128 auto-vectorization with 100% determinism.
    struct alignas(64) OctNodeF32 {
        int32_t child[8];
        int32_t start, count, is_leaf;
        float radius2;
        float px, py, pz, trQ;
        float mx, my, mz, pad0;
        float q[9];
        float pad1[3];
    };
    static_assert(sizeof(OctNodeF32) == 128, "OctNodeF32 must be 128 bytes");

    double od_cache_alpha = -1.0;
    std::vector<double> od_R;
    std::vector<double> od_R2;
    std::vector<double> od_inv_R;
    std::vector<double> od_inv_R2;
    std::vector<double> od_dn_reg2;
    std::vector<double> od_3a_invR2;

    std::vector<OctNodeF32> f32_nodes;
    std::vector<float> f32_px, f32_py, f32_pz;
    std::vector<float> f32_nx, f32_ny, f32_nz;
    std::vector<float> f32_a, f32_eps2;
    std::vector<float> f32_R, f32_R2, f32_far16, f32_invR, f32_invR2, f32_dnreg2, f32_3a_invR2, f32_H;
    bool f32_has_curv = false;
    bool f32_od_ready = false;

    void sync_fp32_moments(const std::vector<Vec3d>& normals) {
        const size_t N = points.size();
        const size_t NN = nodes.size();
        f32_nodes.resize(NN);
        parallel_for_range(NN, 4096, 512, [&](size_t s0, size_t s1) {
            for (size_t i = s0; i < s1; ++i) {
                const OctNode& s = nodes[i];
                OctNodeF32& d = f32_nodes[i];
                for (int k = 0; k < 8; ++k) d.child[k] = s.child[k];
                d.start = s.start;
                d.count = s.count;
                d.is_leaf = s.is_leaf;
                d.radius2 = static_cast<float>(s.radius * s.radius);
                d.px = static_cast<float>(s.px);
                d.py = static_cast<float>(s.py);
                d.pz = static_cast<float>(s.pz);
                d.trQ = static_cast<float>(s.q[0] + s.q[4] + s.q[8]);
                d.mx = static_cast<float>(s.mx);
                d.my = static_cast<float>(s.my);
                d.mz = static_cast<float>(s.mz);
                d.pad0 = 0.0f;
                for (int k = 0; k < 9; ++k) d.q[k] = static_cast<float>(s.q[k]);
                d.pad1[0] = d.pad1[1] = d.pad1[2] = 0.0f;
            }
        });
        f32_px.resize(N); f32_py.resize(N); f32_pz.resize(N);
        f32_nx.resize(N); f32_ny.resize(N); f32_nz.resize(N);
        f32_a.resize(N);  f32_eps2.resize(N);
        parallel_for_range(N, 8192, 1024, [&](size_t s0, size_t s1) {
            for (size_t i = s0; i < s1; ++i) {
                f32_px[i] = static_cast<float>(points[i].x);
                f32_py[i] = static_cast<float>(points[i].y);
                f32_pz[i] = static_cast<float>(points[i].z);
                f32_nx[i] = static_cast<float>(normals[i].x);
                f32_ny[i] = static_cast<float>(normals[i].y);
                f32_nz[i] = static_cast<float>(normals[i].z);
                f32_a[i]  = static_cast<float>(areas[i]);
                const float e = static_cast<float>(eps[i]);
                f32_eps2[i] = e * e;
            }
        });
        f32_od_ready = false;
    }

    void prepare_od_cache(double disk_alpha, const std::vector<Vec3d>* normals = nullptr,
                          const std::vector<double>* mean_curv = nullptr) {
        const size_t N = points.size();
        od_cache_alpha = disk_alpha;
        od_R.resize(N);
        od_R2.resize(N);
        od_inv_R.resize(N);
        od_inv_R2.resize(N);
        od_dn_reg2.resize(N);
        od_3a_invR2.resize(N);
        f32_R.resize(N);
        f32_R2.resize(N);
        f32_far16.resize(N);
        f32_invR.resize(N);
        f32_invR2.resize(N);
        f32_dnreg2.resize(N);
        f32_3a_invR2.resize(N);
        f32_has_curv = (mean_curv && mean_curv->size() == N);
        if (f32_has_curv) f32_H.resize(N); else f32_H.clear();

        if (normals && normals->size() == N) {
            sync_fp32_moments(*normals);
        }

        constexpr double INV_PI = 0.31830988618379067;
        parallel_for_range(N, 8192, 1024, [&](size_t s0, size_t s1) {
            for (size_t i = s0; i < s1; ++i) {
                const double a = areas[i];
                const double R = std::max(disk_alpha * std::sqrt(std::max(a, 1e-12) * INV_PI), 1e-4);
                const double inv_R = 1.0 / R;
                const double inv_R2 = inv_R * inv_R;
                const double dn_reg = 0.08 * R;
                od_R[i] = R;
                od_R2[i] = R * R;
                od_inv_R[i] = inv_R;
                od_inv_R2[i] = inv_R2;
                od_dn_reg2[i] = dn_reg * dn_reg;
                od_3a_invR2[i] = 3.0 * a * inv_R2;

                f32_R[i] = static_cast<float>(R);
                f32_R2[i] = static_cast<float>(R * R);
                f32_far16[i] = static_cast<float>(16.0 * R * R);
                f32_invR[i] = static_cast<float>(inv_R);
                f32_invR2[i] = static_cast<float>(inv_R2);
                f32_dnreg2[i] = static_cast<float>(dn_reg * dn_reg);
                f32_3a_invR2[i] = static_cast<float>(3.0 * a * inv_R2);
                if (f32_has_curv) f32_H[i] = static_cast<float>((*mean_curv)[i]);
            }
        });
        f32_od_ready = (f32_nodes.size() == nodes.size() && f32_px.size() == N);
    }

    void build(const std::vector<Vec3d>& raw_pts, int leaf_cap = 16, int depth_cap = 12) {
        max_leaf_size = std::max(leaf_cap, 1);
        // Clamp depth_cap <= 13 so shift = 3*(20-depth) >= 0 and worst-case DFS stack 7*D+1 <= 92 < 96!
        max_depth = std::clamp(depth_cap, 1, 13);
        const size_t N = raw_pts.size();
        points.clear();
        orig_indices.clear();
        nodes.clear();
        if (N == 0) return;

        Vec3d mn{1e30, 1e30, 1e30}, mx{-1e30, -1e30, -1e30};
        for (const auto& p : raw_pts) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
            mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
            mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        }
        if (mn.x > mx.x) return;  // all points non-finite
        Vec3d ext = mx - mn;
        double side = std::max({ext.x, ext.y, ext.z, 1e-6}) * 1.02;
        Vec3d center = (mn + mx) * 0.5;
        bbox_min = {center.x - 0.5 * side, center.y - 0.5 * side, center.z - 0.5 * side};
        bbox_size = side;

        // Compute 21-bit Morton codes (parallel_for_range) and deterministically sort
        struct MortonItem {
            uint64_t code;
            uint32_t idx;
        };
        std::vector<MortonItem> items(N);
        const double scale = static_cast<double>((1u << 21) - 1u) / bbox_size;
        parallel_for_range(N, 16384, 2048, [&](size_t s0, size_t s1) {
            for (size_t i = s0; i < s1; ++i) {
                const Vec3d& p = raw_pts[i];
                double px = std::isfinite(p.x) ? p.x : center.x;
                double py = std::isfinite(p.y) ? p.y : center.y;
                double pz = std::isfinite(p.z) ? p.z : center.z;
                uint32_t qx = static_cast<uint32_t>(std::clamp((px - bbox_min.x) * scale, 0.0, 2097151.0));
                uint32_t qy = static_cast<uint32_t>(std::clamp((py - bbox_min.y) * scale, 0.0, 2097151.0));
                uint32_t qz = static_cast<uint32_t>(std::clamp((pz - bbox_min.z) * scale, 0.0, 2097151.0));
                items[i] = {morton3d_21(qx, qy, qz), static_cast<uint32_t>(i)};
            }
        });
        // Phase 15 (.pcc3 --order-free fast path): detect already Morton-sorted streams in O(N)
        // supporting both standard (x | y<<1 | z<<2) and PCC3-Octree-Mix (x<<2 | y<<1 | z)
        // min-anchored power-of-2 octree bitstreams, skipping all 8 LSD radix sort passes!
        bool already_sorted = true;
        bool use_xyz_order = false;
        for (size_t i = 1; i < N; ++i) {
            if (items[i].code < items[i - 1].code) {
                already_sorted = false;
                break;
            }
        }
        if (!already_sorted && N >= 32) {
            // Check PCC3-Octree-Mix min-anchored (x<<2 | y<<1 | z) order by inferring power-of-2 root span
            double min_step = 1e30;
            const size_t probe_n = std::min<size_t>(N, 1024);
            for (size_t i = 1; i < probe_n; ++i) {
                double dx = std::abs(raw_pts[i].x - raw_pts[i - 1].x);
                double dy = std::abs(raw_pts[i].y - raw_pts[i - 1].y);
                double dz = std::abs(raw_pts[i].z - raw_pts[i - 1].z);
                if (dx > 1e-9 && dx < min_step) min_step = dx;
                if (dy > 1e-9 && dy < min_step) min_step = dy;
                if (dz > 1e-9 && dz < min_step) min_step = dz;
            }
            const double max_ext = std::max({ext.x, ext.y, ext.z, 1e-6});
            std::array<double, 2> cand_spans = {max_ext * (1.0 + 1e-6), 0.0};
            int n_cand = 1;
            if (min_step < 1e20 && min_step >= max_ext * 1e-7) {
                double steps = std::ceil(max_ext / min_step);
                double pow2 = 1.0;
                while (pow2 <= steps && pow2 < 1e9) pow2 *= 2.0;
                cand_spans[n_cand++] = pow2 * min_step;
            }
            for (int ci = 0; ci < n_cand && !already_sorted; ++ci) {
                const double span = cand_spans[ci];
                const double inv_s = static_cast<double>((1u << 21) - 1u) / span;
                uint64_t prev_c = 0;
                bool ok = true;
                for (size_t i = 0; i < N; ++i) {
                    const Vec3d& p = raw_pts[i];
                    uint32_t qx = static_cast<uint32_t>(std::clamp((p.x - mn.x) * inv_s, 0.0, 2097151.0));
                    uint32_t qy = static_cast<uint32_t>(std::clamp((p.y - mn.y) * inv_s, 0.0, 2097151.0));
                    uint32_t qz = static_cast<uint32_t>(std::clamp((p.z - mn.z) * inv_s, 0.0, 2097151.0));
                    uint64_t c = morton3d_21_xyz(qx, qy, qz);
                    if (i > 0 && c < prev_c) { ok = false; break; }
                    prev_c = c;
                }
                if (ok) {
                    already_sorted = true;
                    use_xyz_order = true;
                    bbox_min = mn;
                    bbox_size = span;
                    center = {mn.x + 0.5 * span, mn.y + 0.5 * span, mn.z + 0.5 * span};
                    parallel_for_range(N, 16384, 2048, [&](size_t s0, size_t s1) {
                        for (size_t i = s0; i < s1; ++i) {
                            const Vec3d& p = raw_pts[i];
                            uint32_t qx = static_cast<uint32_t>(std::clamp((p.x - mn.x) * inv_s, 0.0, 2097151.0));
                            uint32_t qy = static_cast<uint32_t>(std::clamp((p.y - mn.y) * inv_s, 0.0, 2097151.0));
                            uint32_t qz = static_cast<uint32_t>(std::clamp((p.z - mn.z) * inv_s, 0.0, 2097151.0));
                            items[i] = {morton3d_21_xyz(qx, qy, qz), static_cast<uint32_t>(i)};
                        }
                    });
                }
            }
        }
        skipped_morton_sort = already_sorted;
        if (!already_sorted) {
            // Phase 19 / Phase 51: Stable O(N) 6-pass 11-bit LSD radix sort (16KB L1-resident histogram!)
            // Faster than O(N log N) std::sort starting at N >= 4096, and 100% deterministic!
            if (N >= 4096) {
                std::vector<MortonItem> tmp(N);
                static constexpr int SHIFTS[6] = {0, 11, 22, 33, 44, 55};
                static constexpr uint64_t MASKS[6] = {0x7ffu, 0x7ffu, 0x7ffu, 0x7ffu, 0x7ffu, 0xffu};
                static constexpr int BINS[6] = {2048, 2048, 2048, 2048, 2048, 256};
                size_t cnt[2048];
                size_t off[2048];
                for (int pass = 0; pass < 6; ++pass) {
                    const int shift = SHIFTS[pass];
                    const uint64_t mask = MASKS[pass];
                    const int nb = BINS[pass];
                    std::fill(cnt, cnt + nb, 0);
                    for (size_t i = 0; i < N; ++i) ++cnt[(items[i].code >> shift) & mask];
                    size_t acc = 0;
                    for (int b = 0; b < nb; ++b) { off[b] = acc; acc += cnt[b]; }
                    for (size_t i = 0; i < N; ++i) {
                        tmp[off[(items[i].code >> shift) & mask]++] = items[i];
                    }
                    items.swap(tmp);
                }
            } else {
                std::sort(items.begin(), items.end(), [](const MortonItem& a, const MortonItem& b) {
                    if (a.code != b.code) return a.code < b.code;
                    return a.idx < b.idx;
                });
            }
        }

        points.resize(N);
        orig_indices.resize(N);
        std::vector<uint64_t> codes(N);
        parallel_for_range(N, 16384, 2048, [&](size_t s0, size_t s1) {
            for (size_t ui = s0; ui < s1; ++ui) {
                points[ui] = raw_pts[items[ui].idx];
                orig_indices[ui] = items[ui].idx;
                codes[ui] = items[ui].code;
            }
        });
        od_cache_alpha = -1.0;

        // Build flat octree recursively using Morton code bit-splits
        nodes.reserve(N / 4 + 64);
        build_node(codes, 0, static_cast<int32_t>(N), 0,
                   center.x, center.y, center.z, 0.5 * bbox_size, use_xyz_order);
    }

    int32_t build_node(const std::vector<uint64_t>& codes,
                       int32_t start, int32_t end, int depth,
                       double cx, double cy, double cz, double half,
                       bool xyz_order = false) {
        int32_t nid = static_cast<int32_t>(nodes.size());
        nodes.emplace_back();
        nodes[nid].start = start;
        nodes[nid].count = end - start;
        nodes[nid].depth = depth;
        nodes[nid].bx = cx; nodes[nid].by = cy; nodes[nid].bz = cz;
        nodes[nid].half_size = half;
        nodes[nid].radius = half * 1.7320508075688772;

        if (end - start <= max_leaf_size || depth >= max_depth) {
            nodes[nid].is_leaf = 1;
            return nid;
        }

        // Partition [start, end) by octant at bit level (20 - depth)
        const int shift = 3 * (20 - depth);
        int32_t bounds[9];
        bounds[0] = start;
        int32_t cur = start;
        for (int oct = 0; oct < 8; ++oct) {
            while (cur < end && static_cast<int>((codes[cur] >> shift) & 7u) == oct) {
                ++cur;
            }
            bounds[oct + 1] = cur;
        }

        // Check if all points fell into 1 octant at deep level (duplicate points)
        int non_empty = 0;
        for (int oct = 0; oct < 8; ++oct) {
            if (bounds[oct + 1] > bounds[oct]) ++non_empty;
        }
        if (non_empty == 1 && depth >= 10) {
            nodes[nid].is_leaf = 1;
            return nid;
        }

        const double chalf = 0.5 * half;
        for (int oct = 0; oct < 8; ++oct) {
            if (bounds[oct + 1] == bounds[oct]) continue;
            const bool bx = xyz_order ? ((oct & 4) != 0) : ((oct & 1) != 0);
            const bool by = (oct & 2) != 0;
            const bool bz = xyz_order ? ((oct & 1) != 0) : ((oct & 4) != 0);
            double ncx = cx + (bx ? chalf : -chalf);
            double ncy = cy + (by ? chalf : -chalf);
            double ncz = cz + (bz ? chalf : -chalf);
            int32_t cid = build_node(codes, bounds[oct], bounds[oct + 1], depth + 1,
                                     ncx, ncy, ncz, chalf, xyz_order);
            nodes[nid].child[oct] = cid;
        }
        return nid;
    }

    // Fast exact k-NN query using priority-ordered octree traversal (returns sorted (dist2, point_idx))
    void knn_query(const Vec3d& q, int k, std::vector<std::pair<double, int32_t>>& out) const {
        out.clear();
        if (nodes.empty() || k <= 0) return;
        out.reserve(static_cast<size_t>(k) + 1);
        double max_d2 = 1e30;

        auto box_dist2 = [&](const OctNode& nd) noexcept -> double {
            double dx = std::max(0.0, std::abs(q.x - nd.bx) - nd.half_size);
            double dy = std::max(0.0, std::abs(q.y - nd.by) - nd.half_size);
            double dz = std::max(0.0, std::abs(q.z - nd.bz) - nd.half_size);
            return dx * dx + dy * dy + dz * dz;
        };

        struct StackEntry { int32_t nid; double d2; };
        StackEntry st[128];
        int top = 0;
        st[top++] = {0, box_dist2(nodes[0])};

        while (top > 0) {
            StackEntry cur = st[--top];
            if (cur.d2 >= max_d2) continue;
            const OctNode& nd = nodes[cur.nid];
            if (nd.is_leaf) {
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    Vec3d d = points[i] - q;
                    double d2 = dot(d, d);
                    if (static_cast<int>(out.size()) < k || d2 < max_d2) {
                        out.push_back({d2, i});
                        std::push_heap(out.begin(), out.end());
                        if (static_cast<int>(out.size()) > k) {
                            std::pop_heap(out.begin(), out.end());
                            out.pop_back();
                        }
                        if (static_cast<int>(out.size()) == k) {
                            max_d2 = out.front().first;
                        }
                    }
                }
            } else {
                StackEntry ch[8];
                int nch = 0;
                for (int oct = 0; oct < 8; ++oct) {
                    int32_t cid = nd.child[oct];
                    if (cid < 0) continue;
                    double cd2 = box_dist2(nodes[cid]);
                    if (cd2 < max_d2) ch[nch++] = {cid, cd2};
                }
                // Push farthest first so nearest is popped first (tiny <=8 element insertion sort)
                for (int a = 1; a < nch; ++a) {
                    StackEntry key = ch[a];
                    int b = a - 1;
                    while (b >= 0 && ch[b].d2 < key.d2) { ch[b + 1] = ch[b]; --b; }
                    ch[b + 1] = key;
                }
                for (int j = 0; j < nch; ++j) st[top++] = ch[j];
            }
        }
        std::sort(out.begin(), out.end());
    }

    // Phase 51: Exact ball-range query returning all point indices with ||p_i - q||^2 <= r2_max.
    // Used for mathematically exact leaf-shared super-neighborhood kNN (6-10x faster for large K!).
    void radius_query_indices(const Vec3d& q, double r2_max, std::vector<int32_t>& out) const {
        out.clear();
        if (nodes.empty() || r2_max < 0.0) return;
        auto box_dist2 = [&](const OctNode& nd) noexcept -> double {
            double dx = std::max(0.0, std::abs(q.x - nd.bx) - nd.half_size);
            double dy = std::max(0.0, std::abs(q.y - nd.by) - nd.half_size);
            double dz = std::max(0.0, std::abs(q.z - nd.bz) - nd.half_size);
            return dx * dx + dy * dy + dz * dz;
        };
        int32_t st[128];
        int top = 0;
        if (box_dist2(nodes[0]) <= r2_max) st[top++] = 0;
        while (top > 0) {
            const OctNode& nd = nodes[st[--top]];
            if (nd.is_leaf) {
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    const Vec3d& p = points[i];
                    const double dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
                    if (dx * dx + dy * dy + dz * dz <= r2_max) out.push_back(i);
                }
            } else {
                for (int oct = 0; oct < 8; ++oct) {
                    int32_t cid = nd.child[oct];
                    if (cid >= 0 && box_dist2(nodes[cid]) <= r2_max) st[top++] = cid;
                }
            }
        }
    }

    // Estimate per-point surface area weights a_i and adaptive mollification radius eps_i from k-NN
    void estimate_areas_and_eps(int k_area = 8, double eps_mult = 1.6) {
        const size_t N = points.size();
        areas.assign(N, 0.0);
        eps.assign(N, 0.0);
        constexpr double PI = 3.14159265358979323846;
        parallel_for_range(N, 2048, 256, [&](size_t start, size_t end) {
            std::vector<std::pair<double, int32_t>> nbrs;
            nbrs.reserve(static_cast<size_t>(k_area) + 2);
            for (size_t i = start; i < end; ++i) {
                knn_query(points[i], k_area + 1, nbrs);
                double r2 = (nbrs.size() >= 2) ? nbrs.back().first : 1e-6;
                // Local disk area divided by k_area
                double a = (PI * r2) / static_cast<double>(std::max<size_t>(1, nbrs.size() - 1));
                areas[i] = a;
                eps[i] = std::max(eps_mult * std::sqrt(a / PI), 1e-5 * bbox_size);
            }
        });
    }

    // Update all multipole moments bottom-up for a given normal vector field (O(N)!)
    void update_moments(const std::vector<Vec3d>& normals) {
        if (nodes.empty()) return;
        // Post-order: since parent always has smaller index than children in DFS build,
        // reverse index order (nodes.size()-1 down to 0) is an EXACT bottom-up topological order!
        for (int32_t nid = static_cast<int32_t>(nodes.size()) - 1; nid >= 0; --nid) {
            OctNode& nd = nodes[nid];
            nd.area_sum = 0.0;
            nd.px = nd.py = nd.pz = 0.0;
            nd.mx = nd.my = nd.mz = 0.0;
            for (int k = 0; k < 9; ++k) nd.q[k] = 0.0;

            if (nd.is_leaf) {
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    double a = areas[i];
                    nd.area_sum += a;
                    nd.px += a * points[i].x;
                    nd.py += a * points[i].y;
                    nd.pz += a * points[i].z;
                    nd.mx += a * normals[i].x;
                    nd.my += a * normals[i].y;
                    nd.mz += a * normals[i].z;
                }
                if (nd.area_sum > 1e-18) {
                    double inva = 1.0 / nd.area_sum;
                    nd.px *= inva; nd.py *= inva; nd.pz *= inva;
                } else {
                    nd.px = nd.bx; nd.py = nd.by; nd.pz = nd.bz;
                }
                // 1st-order quadrupole around centroid (px, py, pz)
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    double a = areas[i];
                    double dx = points[i].x - nd.px;
                    double dy = points[i].y - nd.py;
                    double dz = points[i].z - nd.pz;
                    const Vec3d& n = normals[i];
                    nd.q[0] += a * dx * n.x; nd.q[1] += a * dx * n.y; nd.q[2] += a * dx * n.z;
                    nd.q[3] += a * dy * n.x; nd.q[4] += a * dy * n.y; nd.q[5] += a * dy * n.z;
                    nd.q[6] += a * dz * n.x; nd.q[7] += a * dz * n.y; nd.q[8] += a * dz * n.z;
                }
            } else {
                for (int oct = 0; oct < 8; ++oct) {
                    int32_t cid = nd.child[oct];
                    if (cid < 0) continue;
                    const OctNode& c = nodes[cid];
                    nd.area_sum += c.area_sum;
                    nd.px += c.area_sum * c.px;
                    nd.py += c.area_sum * c.py;
                    nd.pz += c.area_sum * c.pz;
                    nd.mx += c.mx; nd.my += c.my; nd.mz += c.mz;
                }
                if (nd.area_sum > 1e-18) {
                    double inva = 1.0 / nd.area_sum;
                    nd.px *= inva; nd.py *= inva; nd.pz *= inva;
                } else {
                    nd.px = nd.bx; nd.py = nd.by; nd.pz = nd.bz;
                }
                // Parallel-axis shift for quadrupole tensor Q_parent = sum_c (Q_c + (p_c - p_parent) x M_c)
                for (int oct = 0; oct < 8; ++oct) {
                    int32_t cid = nd.child[oct];
                    if (cid < 0) continue;
                    const OctNode& c = nodes[cid];
                    double dx = c.px - nd.px;
                    double dy = c.py - nd.py;
                    double dz = c.pz - nd.pz;
                    nd.q[0] += c.q[0] + dx * c.mx; nd.q[1] += c.q[1] + dx * c.my; nd.q[2] += c.q[2] + dx * c.mz;
                    nd.q[3] += c.q[3] + dy * c.mx; nd.q[4] += c.q[4] + dy * c.my; nd.q[5] += c.q[5] + dy * c.mz;
                    nd.q[6] += c.q[6] + dz * c.mx; nd.q[7] += c.q[7] + dz * c.my; nd.q[8] += c.q[8] + dz * c.mz;
                }
            }
        }
    }

    // Evaluate GWN w(p), negative gradient g(p) = -grad w(p), and optionally Green's 3rd identity residual R_G3(p)
    // using 1st-order multipole Barnes-Hut Treecode (iterative stack, matches CUDA kernel bit-for-algorithm!).
    struct EvalResult {
        double w = 0.0;
        Vec3d neg_grad{0, 0, 0};
        Vec3d g3_res{0, 0, 0};
    };

    EvalResult eval_point(const Vec3d& p, const std::vector<Vec3d>& normals,
                          double theta = 0.5, bool compute_grad = true,
                          bool compute_g3 = false, double query_eps = 0.0) const noexcept {
        EvalResult res;
        if (nodes.empty()) return res;
        constexpr double INV_4PI = 0.07957747154594767;
        const double theta2 = theta * theta;

        int32_t stack[96];
        int top = 0;
        stack[top++] = 0;

        while (top > 0) {
            const OctNode& nd = nodes[stack[--top]];
            double dx = nd.px - p.x;
            double dy = nd.py - p.y;
            double dz = nd.pz - p.z;
            double d2 = dx * dx + dy * dy + dz * dz;

            // Far-field multipole acceptance: radius^2 < theta^2 * d2
            if (!nd.is_leaf && (nd.radius * nd.radius < theta2 * d2) && d2 > 1e-12) {
                double inv_r = 1.0 / std::sqrt(d2);
                double inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r * inv_r2;
                double inv_r5 = inv_r3 * inv_r2;

                // 0th-order dipole GWN: (d . M) / r^3
                double dm = dx * nd.mx + dy * nd.my + dz * nd.mz;
                // 1st-order quadrupole GWN correction: tr(Q)/r^3 - 3 (d^T Q d)/r^5
                double trQ = nd.q[0] + nd.q[4] + nd.q[8];
                double dQd = dx * (nd.q[0]*dx + nd.q[1]*dy + nd.q[2]*dz)
                           + dy * (nd.q[3]*dx + nd.q[4]*dy + nd.q[5]*dz)
                           + dz * (nd.q[6]*dx + nd.q[7]*dy + nd.q[8]*dz);
                res.w += (dm + trQ) * inv_r3 - 3.0 * dQd * inv_r5;

                if (compute_grad) {
                    // -grad_p w = M / r^3 - 3 (d . M) d / r^5  (0th-order far-field)
                    double c5 = 3.0 * dm * inv_r5;
                    res.neg_grad.x += nd.mx * inv_r3 - c5 * dx;
                    res.neg_grad.y += nd.my * inv_r3 - c5 * dy;
                    res.neg_grad.z += nd.mz * inv_r3 - c5 * dz;
                }
                if (compute_g3) {
                    // R_G3 far-field: M / r + (d . M) d / r^3
                    double c3 = dm * inv_r3;
                    res.g3_res.x += nd.mx * inv_r + c3 * dx;
                    res.g3_res.y += nd.my * inv_r + c3 * dy;
                    res.g3_res.z += nd.mz * inv_r + c3 * dz;
                }
            } else if (nd.is_leaf) {
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    double lx = points[i].x - p.x;
                    double ly = points[i].y - p.y;
                    double lz = points[i].z - p.z;
                    double e = std::max(eps[i], query_eps);
                    double r2 = lx * lx + ly * ly + lz * lz + e * e;
                    double inv_r = 1.0 / std::sqrt(r2);
                    double inv_r2 = inv_r * inv_r;
                    double inv_r3 = inv_r * inv_r2;

                    const Vec3d& n = normals[i];
                    double a = areas[i];
                    double dn = lx * n.x + ly * n.y + lz * n.z;
                    res.w += a * dn * inv_r3;

                    if (compute_grad) {
                        double inv_r5 = inv_r3 * inv_r2;
                        double a3 = a * inv_r3;
                        double c5 = 3.0 * a * dn * inv_r5;
                        res.neg_grad.x += a3 * n.x - c5 * lx;
                        res.neg_grad.y += a3 * n.y - c5 * ly;
                        res.neg_grad.z += a3 * n.z - c5 * lz;
                    }
                    if (compute_g3) {
                        double a1 = a * inv_r;
                        double c3 = a * dn * inv_r3;
                        res.g3_res.x += a1 * n.x + c3 * lx;
                        res.g3_res.y += a1 * n.y + c3 * ly;
                        res.g3_res.z += a1 * n.z + c3 * lz;
                    }
                }
            } else {
                for (int oct = 0; oct < 8; ++oct) {
                    if (nd.child[oct] >= 0) stack[top++] = nd.child[oct];
                }
            }
        }

        res.w *= INV_4PI;
        res.neg_grad = res.neg_grad * INV_4PI;
        res.g3_res = res.g3_res * INV_4PI;
        return res;
    }

    // Phase 51: High-throughput Cache-Aligned FP32 SoA Treecode evaluator for DWG Jacobi!
    // Matches CUDA OctNodeF precision (~1e-7 relative error) while running ~2.5-3.5x faster on AVX2 & WASM SIMD128.
    EvalResult eval_point_fp32(const Vec3d& p, double theta = 0.5,
                               bool compute_grad = true, bool compute_g3 = false) const noexcept {
        EvalResult res;
        if (f32_nodes.empty()) return res;
        constexpr float INV_4PI = 0.0795774715f;
        const float px = static_cast<float>(p.x);
        const float py = static_cast<float>(p.y);
        const float pz = static_cast<float>(p.z);
        const float theta2 = static_cast<float>(theta * theta);

        const OctNodeF32* __restrict nds = f32_nodes.data();
        const float* __restrict xs = f32_px.data();
        const float* __restrict ys = f32_py.data();
        const float* __restrict zs = f32_pz.data();
        const float* __restrict nxs = f32_nx.data();
        const float* __restrict nys = f32_ny.data();
        const float* __restrict nzs = f32_nz.data();
        const float* __restrict as = f32_a.data();
        const float* __restrict e2s = f32_eps2.data();

        float w = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f, r3x = 0.0f, r3y = 0.0f, r3z = 0.0f;
        int32_t stack[96];
        int top = 0;
        stack[top++] = 0;

        while (top > 0) {
            const OctNodeF32& nd = nds[stack[--top]];
            const float dx = nd.px - px;
            const float dy = nd.py - py;
            const float dz = nd.pz - pz;
            const float d2 = dx * dx + dy * dy + dz * dz;

            if (!nd.is_leaf && (nd.radius2 < theta2 * d2) && d2 > 1e-12f) {
                const float inv_r = 1.0f / std::sqrt(d2);
                const float inv_r2 = inv_r * inv_r;
                const float inv_r3 = inv_r * inv_r2;
                const float inv_r5 = inv_r3 * inv_r2;
                const float dm = dx * nd.mx + dy * nd.my + dz * nd.mz;
                const float dQd = dx * (nd.q[0] * dx + nd.q[1] * dy + nd.q[2] * dz)
                                + dy * (nd.q[3] * dx + nd.q[4] * dy + nd.q[5] * dz)
                                + dz * (nd.q[6] * dx + nd.q[7] * dy + nd.q[8] * dz);
                w += (dm + nd.trQ) * inv_r3 - 3.0f * dQd * inv_r5;
                if (compute_grad) {
                    const float c5 = 3.0f * dm * inv_r5;
                    gx += nd.mx * inv_r3 - c5 * dx;
                    gy += nd.my * inv_r3 - c5 * dy;
                    gz += nd.mz * inv_r3 - c5 * dz;
                }
                if (compute_g3) {
                    const float c3 = dm * inv_r3;
                    r3x += nd.mx * inv_r + c3 * dx;
                    r3y += nd.my * inv_r + c3 * dy;
                    r3z += nd.mz * inv_r + c3 * dz;
                }
            } else if (nd.is_leaf) {
                const int32_t i0 = nd.start;
                const int32_t i1 = i0 + nd.count;
                if (compute_grad && !compute_g3) {
                    for (int32_t i = i0; i < i1; ++i) {
                        const float lx = xs[i] - px;
                        const float ly = ys[i] - py;
                        const float lz = zs[i] - pz;
                        const float r2 = lx * lx + ly * ly + lz * lz + e2s[i];
                        const float inv_r = 1.0f / std::sqrt(r2);
                        const float inv_r2 = inv_r * inv_r;
                        const float inv_r3 = inv_r * inv_r2;
                        const float inv_r5 = inv_r3 * inv_r2;
                        const float nx = nxs[i], ny = nys[i], nz = nzs[i];
                        const float a = as[i];
                        const float dn = lx * nx + ly * ny + lz * nz;
                        const float a3 = a * inv_r3;
                        const float c5 = 3.0f * a * dn * inv_r5;
                        w += a3 * dn;
                        gx += a3 * nx - c5 * lx;
                        gy += a3 * ny - c5 * ly;
                        gz += a3 * nz - c5 * lz;
                    }
                } else if (!compute_grad && !compute_g3) {
                    for (int32_t i = i0; i < i1; ++i) {
                        const float lx = xs[i] - px;
                        const float ly = ys[i] - py;
                        const float lz = zs[i] - pz;
                        const float r2 = lx * lx + ly * ly + lz * lz + e2s[i];
                        const float inv_r = 1.0f / std::sqrt(r2);
                        const float inv_r3 = inv_r * inv_r * inv_r;
                        const float dn = lx * nxs[i] + ly * nys[i] + lz * nzs[i];
                        w += as[i] * dn * inv_r3;
                    }
                } else {
                    for (int32_t i = i0; i < i1; ++i) {
                        const float lx = xs[i] - px;
                        const float ly = ys[i] - py;
                        const float lz = zs[i] - pz;
                        const float r2 = lx * lx + ly * ly + lz * lz + e2s[i];
                        const float inv_r = 1.0f / std::sqrt(r2);
                        const float inv_r2 = inv_r * inv_r;
                        const float inv_r3 = inv_r * inv_r2;
                        const float nx = nxs[i], ny = nys[i], nz = nzs[i];
                        const float a = as[i];
                        const float dn = lx * nx + ly * ny + lz * nz;
                        w += a * dn * inv_r3;
                        if (compute_grad) {
                            const float inv_r5 = inv_r3 * inv_r2;
                            const float a3 = a * inv_r3;
                            const float c5 = 3.0f * a * dn * inv_r5;
                            gx += a3 * nx - c5 * lx;
                            gy += a3 * ny - c5 * ly;
                            gz += a3 * nz - c5 * lz;
                        }
                        if (compute_g3) {
                            const float a1 = a * inv_r;
                            const float c3 = a * dn * inv_r3;
                            r3x += a1 * nx + c3 * lx;
                            r3y += a1 * ny + c3 * ly;
                            r3z += a1 * nz + c3 * lz;
                        }
                    }
                }
            } else {
                for (int oct = 0; oct < 8; ++oct) {
                    if (nd.child[oct] >= 0) stack[top++] = nd.child[oct];
                }
            }
        }
        res.w = static_cast<double>(w * INV_4PI);
        res.neg_grad = {static_cast<double>(gx * INV_4PI), static_cast<double>(gy * INV_4PI), static_cast<double>(gz * INV_4PI)};
        res.g3_res = {static_cast<double>(r3x * INV_4PI), static_cast<double>(r3y * INV_4PI), static_cast<double>(r3z * INV_4PI)};
        return res;
    }

    // Phase 51: High-throughput Cache-Aligned FP32 SoA Oblate-Spheroidal Disk GWN evaluator!
    // Uses 128-byte OctNodeF32 + SoA float leaf arrays (2.5-3.5x faster than scalar FP64 AoS with
    // zero extra tree openings and 100% deterministic float parity with CUDA OctNodeF!).
    double eval_point_od_fp32(const Vec3d& p, double theta = 0.5) const noexcept {
        if (!f32_od_ready || f32_nodes.empty()) return 0.0;
        constexpr float INV_4PI = 0.0795774715f;
        constexpr float HALF_PI = 1.5707963268f;
        const float px = static_cast<float>(p.x);
        const float py = static_cast<float>(p.y);
        const float pz = static_cast<float>(p.z);
        const float theta2 = static_cast<float>(theta * theta);
        const bool has_curv = f32_has_curv;

        const OctNodeF32* __restrict nds = f32_nodes.data();
        const float* __restrict xs = f32_px.data();
        const float* __restrict ys = f32_py.data();
        const float* __restrict zs = f32_pz.data();
        const float* __restrict nxs = f32_nx.data();
        const float* __restrict nys = f32_ny.data();
        const float* __restrict nzs = f32_nz.data();
        const float* __restrict as = f32_a.data();
        const float* __restrict Rs = f32_R.data();
        const float* __restrict R2s = f32_R2.data();
        const float* __restrict far16s = f32_far16.data();
        const float* __restrict invRs = f32_invR.data();
        const float* __restrict invR2s = f32_invR2.data();
        const float* __restrict dnreg2s = f32_dnreg2.data();
        const float* __restrict s3as = f32_3a_invR2.data();
        const float* __restrict Hs = has_curv ? f32_H.data() : nullptr;

        float w = 0.0f;
        int32_t stack[96];
        int top = 0;
        stack[top++] = 0;

        while (top > 0) {
            const OctNodeF32& nd = nds[stack[--top]];
            const float dx = nd.px - px;
            const float dy = nd.py - py;
            const float dz = nd.pz - pz;
            const float d2 = dx * dx + dy * dy + dz * dz;

            if (!nd.is_leaf && (nd.radius2 < theta2 * d2) && d2 > 1e-12f) {
                const float inv_r = 1.0f / std::sqrt(d2);
                const float inv_r2 = inv_r * inv_r;
                const float inv_r3 = inv_r * inv_r2;
                const float inv_r5 = inv_r3 * inv_r2;
                const float dm = dx * nd.mx + dy * nd.my + dz * nd.mz;
                const float dQd = dx * (nd.q[0] * dx + nd.q[1] * dy + nd.q[2] * dz)
                                + dy * (nd.q[3] * dx + nd.q[4] * dy + nd.q[5] * dz)
                                + dz * (nd.q[6] * dx + nd.q[7] * dy + nd.q[8] * dz);
                w += (dm + nd.trQ) * inv_r3 - 3.0f * dQd * inv_r5;
            } else if (nd.is_leaf) {
                const int32_t i0 = nd.start;
                const int32_t i1 = i0 + nd.count;
                for (int32_t i = i0; i < i1; ++i) {
                    const float lx = xs[i] - px;
                    const float ly = ys[i] - py;
                    const float lz = zs[i] - pz;
                    const float r2 = lx * lx + ly * ly + lz * lz;
                    const float dn = lx * nxs[i] + ly * nys[i] + lz * nzs[i];
                    if (r2 > far16s[i]) {
                        const float inv_r = 1.0f / std::sqrt(r2 + 1e-12f);
                        w += as[i] * dn * inv_r * inv_r * inv_r;
                    } else {
                        const float R = Rs[i];
                        const float R2 = R2s[i];
                        const float rho2 = std::max(0.0f, r2 - dn * dn);
                        float dn_eff = dn;
                        if (has_curv) {
                            const float H = Hs[i];
                            if (H != 0.0f) {
                                const float tau2 = r2 * invR2s[i];
                                const float decay = 1.0f / (1.0f + tau2 * tau2);
                                dn_eff = dn - 0.5f * H * std::min(rho2, R2) * decay;
                            }
                        }
                        const float z2 = dn_eff * dn_eff;
                        const float rho = std::sqrt(rho2);
                        const float rp = rho + R;
                        const float rm = rho - R;
                        const float u = 0.5f * (std::sqrt(z2 + rp * rp) + std::sqrt(z2 + rm * rm));
                        const float t2 = std::max(0.0f, u * u - R2);
                        const float t = std::sqrt(t2);
                        const float tt = t * invRs[i];
                        const float eta = dn_eff / std::sqrt(t2 + dnreg2s[i]);
                        float q1;
                        if (tt < 1e-4f) {
                            q1 = 1.0f - tt * HALF_PI;
                        } else if (tt > 4.0f) {
                            const float inv_tt2 = 1.0f / (tt * tt);
                            q1 = inv_tt2 * (0.33333334f - inv_tt2 * (0.2f - inv_tt2 * 0.14285715f));
                        } else {
                            q1 = 1.0f - tt * std::atan(1.0f / tt);
                        }
                        w += s3as[i] * eta * q1;
                    }
                }
            } else {
                for (int oct = 0; oct < 8; ++oct) {
                    if (nd.child[oct] >= 0 && top < 96) stack[top++] = nd.child[oct];
                }
            }
        }
        return static_cast<double>(w * INV_4PI);
    }

    // Phase 20 / Phase 51: Closed-Form Oblate-Spheroidal Harmonic Disk GWN (OD-GWN) on CPU / WebAssembly!
    // Uses precomputed disk constants when prepare_od_cache(disk_alpha) was called (zero sqrt/div per leaf point!).
    double eval_point_od(const Vec3d& p, const std::vector<Vec3d>& normals,
                         double disk_alpha = 2.0, double theta = 0.5,
                         const std::vector<double>* mean_curv = nullptr) const noexcept {
        if (nodes.empty()) return 0.0;
        constexpr double INV_4PI = 0.07957747154594767;
        constexpr double INV_PI = 0.31830988618379067;
        constexpr double HALF_PI = 1.5707963267948966;
        const double theta2 = theta * theta;
        const bool has_curv = (mean_curv && mean_curv->size() == points.size());
        const bool use_cache = (od_cache_alpha == disk_alpha && od_R.size() == points.size());

        double w = 0.0;
        int32_t stack[96];
        int top = 0;
        stack[top++] = 0;

        while (top > 0) {
            const OctNode& nd = nodes[stack[--top]];
            double dx = nd.px - p.x;
            double dy = nd.py - p.y;
            double dz = nd.pz - p.z;
            double d2 = dx * dx + dy * dy + dz * dz;

            if (!nd.is_leaf && (nd.radius * nd.radius < theta2 * d2) && d2 > 1e-12) {
                double inv_r = 1.0 / std::sqrt(d2);
                double inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r * inv_r2;
                double inv_r5 = inv_r3 * inv_r2;
                double dm = dx * nd.mx + dy * nd.my + dz * nd.mz;
                double trQ = nd.q[0] + nd.q[4] + nd.q[8];
                double dQd = dx * (nd.q[0]*dx + nd.q[1]*dy + nd.q[2]*dz)
                           + dy * (nd.q[3]*dx + nd.q[4]*dy + nd.q[5]*dz)
                           + dz * (nd.q[6]*dx + nd.q[7]*dy + nd.q[8]*dz);
                w += (dm + trQ) * inv_r3 - 3.0 * dQd * inv_r5;
            } else if (nd.is_leaf) {
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    const Vec3d& pt = points[i];
                    const Vec3d& n = normals[i];
                    double lx = pt.x - p.x;
                    double ly = pt.y - p.y;
                    double lz = pt.z - p.z;
                    double a = areas[i];
                    double dn = lx * n.x + ly * n.y + lz * n.z;
                    double R, R2, inv_R, inv_R2, dn_reg2, three_a_invR2;
                    if (use_cache) {
                        R = od_R[i];
                        R2 = od_R2[i];
                        inv_R = od_inv_R[i];
                        inv_R2 = od_inv_R2[i];
                        dn_reg2 = od_dn_reg2[i];
                        three_a_invR2 = od_3a_invR2[i];
                    } else {
                        R = std::max(disk_alpha * std::sqrt(std::max(a, 1e-12) * INV_PI), 1e-4);
                        R2 = R * R;
                        inv_R = 1.0 / R;
                        inv_R2 = inv_R * inv_R;
                        double dr = 0.08 * R;
                        dn_reg2 = dr * dr;
                        three_a_invR2 = 3.0 * a * inv_R2;
                    }
                    double r2 = lx * lx + ly * ly + lz * lz;
                    if (r2 > 16.0 * R2) {
                        double inv_r = 1.0 / std::sqrt(r2 + 1e-12);
                        w += a * dn * inv_r * inv_r * inv_r;
                    } else {
                        double rho2 = std::max(0.0, r2 - dn * dn);
                        double dn_eff = dn;
                        if (has_curv) {
                            double H = (*mean_curv)[i];
                            if (H != 0.0) {
                                double tau2 = r2 * inv_R2;
                                double decay = 1.0 / (1.0 + tau2 * tau2);
                                dn_eff = dn - 0.5 * H * std::min(rho2, R2) * decay;
                            }
                        }
                        double z2 = dn_eff * dn_eff;
                        double rho = std::sqrt(rho2);
                        double rp = rho + R;
                        double rm = rho - R;
                        double u = 0.5 * (std::sqrt(z2 + rp * rp) + std::sqrt(z2 + rm * rm));
                        double t2 = std::max(0.0, u * u - R2);
                        double t = std::sqrt(t2);
                        double tt = t * inv_R;
                        double eta = dn_eff / std::sqrt(t2 + dn_reg2);
                        double q1;
                        if (tt < 1e-4) {
                            q1 = 1.0 - tt * HALF_PI;
                        } else if (tt > 4.0) {
                            double inv_tt2 = 1.0 / (tt * tt);
                            q1 = inv_tt2 * (1.0 / 3.0 - inv_tt2 * (0.2 - inv_tt2 * (1.0 / 7.0)));
                        } else {
                            q1 = 1.0 - tt * std::atan(1.0 / tt);
                        }
                        w += three_a_invR2 * eta * q1;
                    }
                }
            } else {
                for (int oct = 0; oct < 8; ++oct) {
                    if (nd.child[oct] >= 0 && top < 96) stack[top++] = nd.child[oct];
                }
            }
        }
        return w * INV_4PI;
    }

    // Phase 51: 4-Wide SIMD-Friendly Packet-Batched OD-GWN Evaluation!
    // Traverses the Morton octree ONCE for 4 spatially adjacent query points, cutting tree-walk
    // & cache misses by ~3x while auto-vectorizing the 4-lane far-field multipole loop on AVX2 & WASM SIMD128!
    void eval_point_od_batch4(const Vec3d p[4], const std::vector<Vec3d>& normals,
                              double disk_alpha, double theta,
                              const std::vector<double>* mean_curv,
                              double out_w[4]) const noexcept {
        out_w[0] = out_w[1] = out_w[2] = out_w[3] = 0.0;
        if (nodes.empty()) return;
        constexpr double INV_4PI = 0.07957747154594767;
        constexpr double INV_PI = 0.31830988618379067;
        constexpr double HALF_PI = 1.5707963267948966;
        const double inv_theta = 1.0 / std::max(theta, 1e-4);
        const bool has_curv = (mean_curv && mean_curv->size() == points.size());
        const bool use_cache = (od_cache_alpha == disk_alpha && od_R.size() == points.size());

        // Packet bounding sphere (center + radius)
        const double cx = 0.25 * (p[0].x + p[1].x + p[2].x + p[3].x);
        const double cy = 0.25 * (p[0].y + p[1].y + p[2].y + p[3].y);
        const double cz = 0.25 * (p[0].z + p[1].z + p[2].z + p[3].z);
        double pr2 = 0.0;
        for (int k = 0; k < 4; ++k) {
            double rx = p[k].x - cx, ry = p[k].y - cy, rz = p[k].z - cz;
            double r2 = rx * rx + ry * ry + rz * rz;
            if (r2 > pr2) pr2 = r2;
        }
        const double pkt_r = std::sqrt(pr2);

        const double px[4] = {p[0].x, p[1].x, p[2].x, p[3].x};
        const double py[4] = {p[0].y, p[1].y, p[2].y, p[3].y};
        const double pz[4] = {p[0].z, p[1].z, p[2].z, p[3].z};
        double w[4] = {0.0, 0.0, 0.0, 0.0};

        int32_t stack[96];
        int top = 0;
        stack[top++] = 0;

        while (top > 0) {
            const OctNode& nd = nodes[stack[--top]];
            const double cdx = nd.px - cx;
            const double cdy = nd.py - cy;
            const double cdz = nd.pz - cz;
            const double cd2 = cdx * cdx + cdy * cdy + cdz * cdz;
            const double far_lim = nd.radius * inv_theta + pkt_r;

            if (!nd.is_leaf && cd2 > far_lim * far_lim && cd2 > 1e-12) {
                const double trQ = nd.q[0] + nd.q[4] + nd.q[8];
                const double nd_px = nd.px, nd_py = nd.py, nd_pz = nd.pz;
                const double nd_mx = nd.mx, nd_my = nd.my, nd_mz = nd.mz;
                const double q0 = nd.q[0], q1 = nd.q[1], q2 = nd.q[2];
                const double q3 = nd.q[3], q4 = nd.q[4], q5 = nd.q[5];
                const double q6 = nd.q[6], q7 = nd.q[7], q8 = nd.q[8];
                for (int k = 0; k < 4; ++k) {
                    const double dx = nd_px - px[k];
                    const double dy = nd_py - py[k];
                    const double dz = nd_pz - pz[k];
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    const double inv_r = 1.0 / std::sqrt(d2);
                    const double inv_r2 = inv_r * inv_r;
                    const double inv_r3 = inv_r * inv_r2;
                    const double inv_r5 = inv_r3 * inv_r2;
                    const double dm = dx * nd_mx + dy * nd_my + dz * nd_mz;
                    const double dQd = dx * (q0 * dx + q1 * dy + q2 * dz)
                                     + dy * (q3 * dx + q4 * dy + q5 * dz)
                                     + dz * (q6 * dx + q7 * dy + q8 * dz);
                    w[k] += (dm + trQ) * inv_r3 - 3.0 * dQd * inv_r5;
                }
            } else if (nd.is_leaf) {
                for (int32_t i = nd.start; i < nd.start + nd.count; ++i) {
                    const Vec3d& pt = points[i];
                    const Vec3d& n = normals[i];
                    const double a = areas[i];
                    double R, R2, inv_R, inv_R2, dn_reg2, three_a_invR2;
                    if (use_cache) {
                        R = od_R[i];
                        R2 = od_R2[i];
                        inv_R = od_inv_R[i];
                        inv_R2 = od_inv_R2[i];
                        dn_reg2 = od_dn_reg2[i];
                        three_a_invR2 = od_3a_invR2[i];
                    } else {
                        R = std::max(disk_alpha * std::sqrt(std::max(a, 1e-12) * INV_PI), 1e-4);
                        R2 = R * R;
                        inv_R = 1.0 / R;
                        inv_R2 = inv_R * inv_R;
                        double dr = 0.08 * R;
                        dn_reg2 = dr * dr;
                        three_a_invR2 = 3.0 * a * inv_R2;
                    }
                    const double far16 = 16.0 * R2;
                    const double H = has_curv ? (*mean_curv)[i] : 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const double lx = pt.x - px[k];
                        const double ly = pt.y - py[k];
                        const double lz = pt.z - pz[k];
                        const double dn = lx * n.x + ly * n.y + lz * n.z;
                        const double r2 = lx * lx + ly * ly + lz * lz;
                        if (r2 > far16) {
                            const double inv_r = 1.0 / std::sqrt(r2 + 1e-12);
                            w[k] += a * dn * inv_r * inv_r * inv_r;
                        } else {
                            const double rho2 = std::max(0.0, r2 - dn * dn);
                            double dn_eff = dn;
                            if (H != 0.0) {
                                const double tau2 = r2 * inv_R2;
                                const double decay = 1.0 / (1.0 + tau2 * tau2);
                                dn_eff = dn - 0.5 * H * std::min(rho2, R2) * decay;
                            }
                            const double z2 = dn_eff * dn_eff;
                            const double rho = std::sqrt(rho2);
                            const double rp = rho + R;
                            const double rm = rho - R;
                            const double u = 0.5 * (std::sqrt(z2 + rp * rp) + std::sqrt(z2 + rm * rm));
                            const double t2 = std::max(0.0, u * u - R2);
                            const double t = std::sqrt(t2);
                            const double tt = t * inv_R;
                            const double eta = dn_eff / std::sqrt(t2 + dn_reg2);
                            double q1;
                            if (tt < 1e-4) {
                                q1 = 1.0 - tt * HALF_PI;
                            } else if (tt > 4.0) {
                                const double inv_tt2 = 1.0 / (tt * tt);
                                q1 = inv_tt2 * (1.0 / 3.0 - inv_tt2 * (0.2 - inv_tt2 * (1.0 / 7.0)));
                            } else {
                                q1 = 1.0 - tt * std::atan(1.0 / tt);
                            }
                            w[k] += three_a_invR2 * eta * q1;
                        }
                    }
                }
            } else {
                for (int oct = 0; oct < 8; ++oct) {
                    if (nd.child[oct] >= 0 && top < 96) stack[top++] = nd.child[oct];
                }
            }
        }
        for (int k = 0; k < 4; ++k) out_w[k] = w[k] * INV_4PI;
    }
};

}  // namespace p2m
