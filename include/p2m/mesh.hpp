// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_plane.hpp"

#include <array>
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

    // Optional exact rational coordinates (populated by exact extractors)
    std::vector<HPointD> exact_verts;
    bool has_exact = false;

    void clear() {
        verts.clear();
        tris.clear();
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
        if (has_exact) {
            for (const auto& p : exact_verts) {
                for (i128 c : {p.x, p.y, p.z, p.w}) {
                    u128 uc = static_cast<u128>(c);
                    feed(static_cast<uint64_t>(uc));
                    feed(static_cast<uint64_t>(uc >> 64));
                }
            }
        } else {
            for (const auto& v : verts) {
                feed(static_cast<uint64_t>(std::llround(v.x * 1e9)));
                feed(static_cast<uint64_t>(std::llround(v.y * 1e9)));
                feed(static_cast<uint64_t>(std::llround(v.z * 1e9)));
            }
        }
        for (const auto& t : tris) {
            feed(t[0]); feed(t[1]); feed(t[2]);
        }
        return h;
    }

    bool write_obj(const std::string& path) const {
        std::ofstream os(path);
        if (!os) return false;
        os << std::setprecision(12);
        for (const auto& v : verts) {
            os << "v " << v.x << " " << v.y << " " << v.z << "\n";
        }
        for (const auto& t : tris) {
            os << "f " << (t[0] + 1) << " " << (t[1] + 1) << " " << (t[2] + 1) << "\n";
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

    // Fan-triangulate a convex polygon (with optional collinear-vertex removal)
    void add_convex_polygon(const std::vector<HPointD>& poly) {
        if (poly.size() < 3) return;
        // Remove consecutive duplicate vertices
        std::vector<HPointD> clean;
        clean.reserve(poly.size());
        for (std::size_t i = 0; i < poly.size(); ++i) {
            if (!(poly[i] == poly[(i + 1) % poly.size()])) {
                clean.push_back(poly[i]);
            }
        }
        if (clean.size() < 3) return;
        // Find a non-collinear fan origin
        std::size_t origin = 0;
        for (std::size_t k = 0; k < clean.size(); ++k) {
            const HPointD& prev = clean[(k + clean.size() - 1) % clean.size()];
            const HPointD& curr = clean[k];
            const HPointD& next = clean[(k + 1) % clean.size()];
            if (!is_collinear_exact(prev, curr, next)) {
                origin = k;
                break;
            }
        }
        for (std::size_t step = 1; step + 1 < clean.size(); ++step) {
            const HPointD& v0 = clean[origin];
            const HPointD& v1 = clean[(origin + step) % clean.size()];
            const HPointD& v2 = clean[(origin + step + 1) % clean.size()];
            add_tri(v0, v1, v2);
        }
    }
};

}  // namespace p2m
