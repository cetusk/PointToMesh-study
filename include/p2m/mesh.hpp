// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_plane.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <string>
#include <unordered_map>
#include <vector>

namespace p2m {

struct TriMesh {
    std::vector<Vec3d> verts;
    std::vector<std::array<uint32_t, 3>> tris;
    std::vector<std::array<uint8_t, 3>> vert_colors;  // Optional per-vertex RGB (Phase 18)

    // Optional exact rational coordinates (populated by exact extractors)
    std::vector<HPointD> exact_verts;
    bool has_exact = false;

    void clear() {
        verts.clear();
        tris.clear();
        vert_colors.clear();
        exact_verts.clear();
        has_exact = false;
    }

    // Deterministic FNV-1a 64-bit fingerprint of topology + quantized/exact vertices
    uint64_t hash_fnv1a() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto feed = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        feed(verts.size());
        feed(tris.size());
        if (has_exact && exact_verts.size() == verts.size()) {
            for (const auto& p : exact_verts) {
                for (i128 c : {p.x, p.y, p.z, p.w}) {
                    u128 uc = static_cast<u128>(c);
                    feed(static_cast<uint64_t>(uc));
                    feed(static_cast<uint64_t>(uc >> 64));
                }
            }
        } else {
            auto quant = [](double v) noexcept -> uint64_t {
                if (!std::isfinite(v)) return 0ULL;
                double clamped = std::clamp(v * 1e9, -9e18, 9e18);
                return static_cast<uint64_t>(std::llround(clamped));
            };
            for (const auto& v : verts) {
                feed(quant(v.x));
                feed(quant(v.y));
                feed(quant(v.z));
            }
        }
        for (const auto& t : tris) {
            feed(t[0]); feed(t[1]); feed(t[2]);
        }
        return h;
    }

    bool write_obj(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) return false;
        const bool has_col = (vert_colors.size() == verts.size() && !vert_colors.empty());
        // Phase 50: Fast buffered std::to_chars OBJ writer (10-20x faster than iostream << on 200K+ tris)
        std::string buf;
        buf.reserve(1 << 20);
        char num[64];
        auto flush_if_full = [&]() {
            if (buf.size() >= (1 << 20) - 256) {
                os.write(buf.data(), static_cast<std::streamsize>(buf.size()));
                buf.clear();
            }
        };
        auto append_d = [&](double x, int prec) {
            auto r = std::to_chars(num, num + sizeof(num), x, std::chars_format::general, prec);
            if (r.ec == std::errc()) buf.append(num, static_cast<size_t>(r.ptr - num));
            else buf.push_back('0');
        };
        auto append_f4 = [&](double x) {
            auto r = std::to_chars(num, num + sizeof(num), x, std::chars_format::fixed, 4);
            if (r.ec == std::errc()) buf.append(num, static_cast<size_t>(r.ptr - num));
            else buf.append("0.0000");
        };
        auto append_u = [&](uint32_t u) {
            auto r = std::to_chars(num, num + sizeof(num), u);
            buf.append(num, static_cast<size_t>(r.ptr - num));
        };
        for (size_t i = 0; i < verts.size(); ++i) {
            const auto& v = verts[i];
            buf.append("v ");
            append_d(v.x, 12); buf.push_back(' ');
            append_d(v.y, 12); buf.push_back(' ');
            append_d(v.z, 12);
            if (has_col) {
                const auto& c = vert_colors[i];
                buf.push_back(' '); append_f4(static_cast<double>(c[0]) / 255.0);
                buf.push_back(' '); append_f4(static_cast<double>(c[1]) / 255.0);
                buf.push_back(' '); append_f4(static_cast<double>(c[2]) / 255.0);
            }
            buf.push_back('\n');
            flush_if_full();
        }
        for (const auto& t : tris) {
            buf.append("f ");
            append_u(t[0] + 1); buf.push_back(' ');
            append_u(t[1] + 1); buf.push_back(' ');
            append_u(t[2] + 1); buf.push_back('\n');
            flush_if_full();
        }
        if (!buf.empty()) os.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        return os.good();
    }

    bool write_ply(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) return false;
        const bool has_col = (vert_colors.size() == verts.size() && !vert_colors.empty());
        os << "ply\nformat binary_little_endian 1.0\n"
           << "element vertex " << verts.size() << "\n"
           << "property float x\nproperty float y\nproperty float z\n";
        if (has_col) {
            os << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
        }
        os << "element face " << tris.size() << "\n"
           << "property list uchar int vertex_indices\nend_header\n";
        for (size_t i = 0; i < verts.size(); ++i) {
            float xyz[3] = {
                static_cast<float>(verts[i].x),
                static_cast<float>(verts[i].y),
                static_cast<float>(verts[i].z)
            };
            os.write(reinterpret_cast<const char*>(xyz), 12);
            if (has_col) {
                os.write(reinterpret_cast<const char*>(vert_colors[i].data()), 3);
            }
        }
        const uint8_t three = 3;
        for (const auto& t : tris) {
            int32_t idx[3] = {
                static_cast<int32_t>(t[0]),
                static_cast<int32_t>(t[1]),
                static_cast<int32_t>(t[2])
            };
            os.write(reinterpret_cast<const char*>(&three), 1);
            os.write(reinterpret_cast<const char*>(idx), 12);
        }
        return os.good();
    }
};

// Builder for exact rational meshes with canonical HPointD deduplication
struct ExactMeshBuilder {
    TriMesh mesh;
    std::unordered_map<HPointD, uint32_t, HPointHash> vmap;
    Vec3d bbox_min{0, 0, 0};
    double inv_scale = 1.0;

    ExactMeshBuilder(const Vec3d& bmin, double inv_s)
        : bbox_min(bmin), inv_scale(inv_s) {
        mesh.has_exact = true;
    }

    uint32_t add_vertex(HPointD p) {
        p.canonicalize();
        auto it = vmap.find(p);
        if (it != vmap.end()) return it->second;
        uint32_t id = static_cast<uint32_t>(mesh.exact_verts.size());
        vmap.emplace(p, id);
        mesh.exact_verts.push_back(p);
        Vec3d d = p.to_double();
        mesh.verts.push_back({
            bbox_min.x + d.x * inv_scale,
            bbox_min.y + d.y * inv_scale,
            bbox_min.z + d.z * inv_scale
        });
        return id;
    }

    void add_tri(const HPointD& a, const HPointD& b, const HPointD& c) {
        if (is_collinear_exact(a, b, c)) return;
        uint32_t ia = add_vertex(a);
        uint32_t ib = add_vertex(b);
        uint32_t ic = add_vertex(c);
        if (ia == ib || ib == ic || ic == ia) return;
        mesh.tris.push_back({ia, ib, ic});
    }
};

// Topology-preserving connected-component micro-shell pruner:
// Removes tiny isolated dust/grazing shells (< min_area_frac of total surface area AND
// < min_tri_frac of total triangle count), while ALWAYS keeping the largest component
// and all significant components. Because connected components share zero vertices/edges,
// pruning closed components strictly preserves SI=0, BndE=0, NME=0, and Deg=0!
inline size_t prune_tiny_closed_components(TriMesh& mesh,
                                           double min_area_frac = 0.002,
                                           double min_tri_frac = 0.005) {
    const size_t nv = mesh.verts.size();
    const size_t nt = mesh.tris.size();
    if (nv == 0 || nt < 16) return 0;

    std::vector<uint32_t> parent(nv);
    std::vector<uint8_t> rnk(nv, 0);
    for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);

    auto find_root = [&](uint32_t x) -> uint32_t {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        a = find_root(a);
        b = find_root(b);
        if (a == b) return;
        if (rnk[a] < rnk[b]) std::swap(a, b);
        parent[b] = a;
        if (rnk[a] == rnk[b]) ++rnk[a];
    };

    for (const auto& t : mesh.tris) {
        unite(t[0], t[1]);
        unite(t[1], t[2]);
    }

    std::vector<size_t> comp_tris(nv, 0);
    std::vector<double> comp_area(nv, 0.0);
    double total_area = 0.0;
    for (const auto& t : mesh.tris) {
        uint32_t r = find_root(t[0]);
        ++comp_tris[r];
        double a = 0.5 * norm(cross(mesh.verts[t[1]] - mesh.verts[t[0]],
                                    mesh.verts[t[2]] - mesh.verts[t[0]]));
        comp_area[r] += a;
        total_area += a;
    }

    uint32_t best_root = 0;
    double best_area = -1.0;
    size_t num_comps = 0;
    for (size_t i = 0; i < nv; ++i) {
        if (comp_tris[i] > 0) {
            ++num_comps;
            if (comp_area[i] > best_area) {
                best_area = comp_area[i];
                best_root = static_cast<uint32_t>(i);
            }
        }
    }
    if (num_comps <= 1) return 0;

    const double area_cut = min_area_frac * total_area;
    const size_t tri_cut = std::max<size_t>(1, static_cast<size_t>(min_tri_frac * static_cast<double>(nt)));

    std::vector<uint8_t> keep_root(nv, 0);
    size_t kept_tris = 0;
    for (size_t i = 0; i < nv; ++i) {
        if (comp_tris[i] == 0) continue;
        if (static_cast<uint32_t>(i) == best_root ||
            comp_area[i] >= area_cut || comp_tris[i] >= tri_cut) {
            keep_root[i] = 1;
            kept_tris += comp_tris[i];
        }
    }
    if (kept_tris == nt || kept_tris == 0) return 0;

    std::vector<int32_t> remap(nv, -1);
    std::vector<Vec3d> new_verts;
    std::vector<HPointD> new_exact;
    std::vector<std::array<uint32_t, 3>> new_tris;
    new_verts.reserve(nv);
    if (mesh.has_exact) new_exact.reserve(nv);
    new_tris.reserve(kept_tris);

    for (const auto& t : mesh.tris) {
        if (!keep_root[find_root(t[0])]) continue;
        std::array<uint32_t, 3> nt3;
        for (int k = 0; k < 3; ++k) {
            uint32_t ov = t[k];
            if (remap[ov] < 0) {
                remap[ov] = static_cast<int32_t>(new_verts.size());
                new_verts.push_back(mesh.verts[ov]);
                if (mesh.has_exact && ov < mesh.exact_verts.size()) {
                    new_exact.push_back(mesh.exact_verts[ov]);
                }
            }
            nt3[k] = static_cast<uint32_t>(remap[ov]);
        }
        new_tris.push_back(nt3);
    }

    const size_t pruned = nt - new_tris.size();
    mesh.verts.swap(new_verts);
    mesh.tris.swap(new_tris);
    if (mesh.has_exact) mesh.exact_verts.swap(new_exact);
    return pruned;
}

}  // namespace p2m
