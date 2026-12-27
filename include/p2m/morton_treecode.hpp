// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_plane.hpp"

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

        // Compute 21-bit Morton codes (OpenMP-parallel) and deterministically sort
        struct MortonItem {
            uint64_t code;
            uint32_t idx;
        };
        std::vector<MortonItem> items(N);
        const double scale = static_cast<double>((1u << 21) - 1u) / bbox_size;
        #pragma omp parallel for schedule(static) if(N > 32768)
        for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
            const Vec3d& p = raw_pts[static_cast<size_t>(i)];
            double px = std::isfinite(p.x) ? p.x : center.x;
            double py = std::isfinite(p.y) ? p.y : center.y;
            double pz = std::isfinite(p.z) ? p.z : center.z;
            uint32_t qx = static_cast<uint32_t>(std::clamp((px - bbox_min.x) * scale, 0.0, 2097151.0));
            uint32_t qy = static_cast<uint32_t>(std::clamp((py - bbox_min.y) * scale, 0.0, 2097151.0));
            uint32_t qz = static_cast<uint32_t>(std::clamp((pz - bbox_min.z) * scale, 0.0, 2097151.0));
            items[static_cast<size_t>(i)] = {morton3d_21(qx, qy, qz), static_cast<uint32_t>(i)};
        }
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
                    #pragma omp parallel for schedule(static) if(N > 32768)
                    for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
                        const Vec3d& p = raw_pts[static_cast<size_t>(i)];
                        uint32_t qx = static_cast<uint32_t>(std::clamp((p.x - mn.x) * inv_s, 0.0, 2097151.0));
                        uint32_t qy = static_cast<uint32_t>(std::clamp((p.y - mn.y) * inv_s, 0.0, 2097151.0));
                        uint32_t qz = static_cast<uint32_t>(std::clamp((p.z - mn.z) * inv_s, 0.0, 2097151.0));
                        items[static_cast<size_t>(i)] = {morton3d_21_xyz(qx, qy, qz), static_cast<uint32_t>(i)};
                    }
                }
            }
        }
        skipped_morton_sort = already_sorted;
        if (!already_sorted) {
            // Phase 19: Stable O(N) 6-pass 11-bit LSD radix sort (11*5+8=63 bits, 16KB L1-resident histogram!)
            // 25% less memory traffic than 8-bit; OpenMP-parallel only when >= 4 cores to avoid 2-core barrier overhead.
            if (N > 65536) {
                std::vector<MortonItem> tmp(N);
                static constexpr int SHIFTS[6] = {0, 11, 22, 33, 44, 55};
                static constexpr uint64_t MASKS[6] = {0x7ffu, 0x7ffu, 0x7ffu, 0x7ffu, 0x7ffu, 0xffu};
                static constexpr int BINS[6] = {2048, 2048, 2048, 2048, 2048, 256};
#ifdef _OPENMP
                const int nthreads = omp_get_max_threads();
                if (nthreads >= 4 && N >= 262144) {
                    std::vector<size_t> tcnt(static_cast<size_t>(nthreads) * 2048, 0);
                    std::vector<size_t> toff(static_cast<size_t>(nthreads) * 2048, 0);
                    for (int pass = 0; pass < 6; ++pass) {
                        const int shift = SHIFTS[pass];
                        const uint64_t mask = MASKS[pass];
                        const int nb = BINS[pass];
                        #pragma omp parallel num_threads(nthreads)
                        {
                            int tid = omp_get_thread_num();
                            size_t* lc = tcnt.data() + static_cast<size_t>(tid) * 2048;
                            std::fill(lc, lc + nb, 0);
                            size_t s = (N * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
                            size_t e = (N * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
                            for (size_t i = s; i < e; ++i) ++lc[(items[i].code >> shift) & mask];
                        }
                        size_t acc = 0;
                        for (int b = 0; b < nb; ++b) {
                            for (int t = 0; t < nthreads; ++t) {
                                toff[static_cast<size_t>(t) * 2048 + b] = acc;
                                acc += tcnt[static_cast<size_t>(t) * 2048 + b];
                            }
                        }
                        #pragma omp parallel num_threads(nthreads)
                        {
                            int tid = omp_get_thread_num();
                            size_t* lo = toff.data() + static_cast<size_t>(tid) * 2048;
                            size_t s = (N * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
                            size_t e = (N * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
                            for (size_t i = s; i < e; ++i) {
                                tmp[lo[(items[i].code >> shift) & mask]++] = items[i];
                            }
                        }
                        items.swap(tmp);
                    }
                } else
#endif
                {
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
        #pragma omp parallel for schedule(static) if(N > 32768)
        for (int64_t i = 0; i < static_cast<int64_t>(N); ++i) {
            size_t ui = static_cast<size_t>(i);
            points[ui] = raw_pts[items[ui].idx];
            orig_indices[ui] = items[ui].idx;
            codes[ui] = items[ui].code;
        }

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

    // Estimate per-point surface area weights a_i and adaptive mollification radius eps_i from k-NN
    void estimate_areas_and_eps(int k_area = 8, double eps_mult = 1.6) {
        const size_t N = points.size();
        areas.assign(N, 0.0);
        eps.assign(N, 0.0);
        constexpr double PI = 3.14159265358979323846;
        #pragma omp parallel if(N > 4096)
        {
            std::vector<std::pair<double, int32_t>> nbrs;
            nbrs.reserve(static_cast<size_t>(k_area) + 2);
            #pragma omp for schedule(dynamic, 256)
            for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
                size_t i = static_cast<size_t>(ii);
                knn_query(points[i], k_area + 1, nbrs);
                double r2 = (nbrs.size() >= 2) ? nbrs.back().first : 1e-6;
                // Local disk area divided by k_area
                double a = (PI * r2) / static_cast<double>(std::max<size_t>(1, nbrs.size() - 1));
                areas[i] = a;
                eps[i] = std::max(eps_mult * std::sqrt(a / PI), 1e-5 * bbox_size);
            }
        }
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

    // Phase 20: Closed-Form Oblate-Spheroidal Harmonic Disk GWN (OD-GWN) on CPU / WebAssembly!
    // Matches CUDA eval_treecode_od_fp32_t mathematically: smooth C^infinity tangent disk kernel
    // in the near field + exact 1st-order multipole Barnes-Hut expansion in the far field.
    double eval_point_od(const Vec3d& p, const std::vector<Vec3d>& normals,
                         double disk_alpha = 2.0, double theta = 0.5,
                         const std::vector<double>* mean_curv = nullptr) const noexcept {
        if (nodes.empty()) return 0.0;
        constexpr double INV_4PI = 0.07957747154594767;
        constexpr double INV_PI = 0.31830988618379067;
        constexpr double HALF_PI = 1.5707963267948966;
        const double theta2 = theta * theta;
        const bool has_curv = (mean_curv && mean_curv->size() == points.size());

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
                    double R = std::max(disk_alpha * std::sqrt(std::max(a, 1e-12) * INV_PI), 1e-4);
                    double R2 = R * R;
                    double r2 = lx * lx + ly * ly + lz * lz;
                    if (r2 > 16.0 * R2) {
                        double inv_r = 1.0 / std::sqrt(r2 + 1e-12);
                        w += a * dn * inv_r * inv_r * inv_r;
                    } else {
                        double rho2 = std::max(0.0, r2 - dn * dn);
                        double inv_R = 1.0 / R;
                        double inv_R2 = inv_R * inv_R;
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
                        double dn_reg = 0.08 * R;
                        double eta = dn_eff / std::sqrt(t2 + dn_reg * dn_reg);
                        double q1;
                        if (tt < 1e-4) {
                            q1 = 1.0 - tt * HALF_PI;
                        } else if (tt > 4.0) {
                            double inv_tt2 = 1.0 / (tt * tt);
                            q1 = inv_tt2 * (1.0 / 3.0 - inv_tt2 * (0.2 - inv_tt2 * (1.0 / 7.0)));
                        } else {
                            q1 = 1.0 - tt * std::atan(1.0 / tt);
                        }
                        w += 3.0 * a * inv_R2 * eta * q1;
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
};

}  // namespace p2m
