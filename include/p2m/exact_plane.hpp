// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_int.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace p2m {

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
    constexpr Vec3d operator+(const Vec3d& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3d operator-(const Vec3d& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3d operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3d operator/(double s) const noexcept { return {x / s, y / s, z / s}; }
    constexpr Vec3d operator-() const noexcept { return {-x, -y, -z}; }
};

inline constexpr double dot(const Vec3d& a, const Vec3d& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr Vec3d cross(const Vec3d& a, const Vec3d& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline double norm(const Vec3d& a) noexcept {
    return std::sqrt(dot(a, a));
}

inline Vec3d normalize(const Vec3d& a) noexcept {
    double n = norm(a);
    return (n > 1e-15) ? (a / n) : Vec3d{0.0, 0.0, 0.0};
}

// Exact integer 3D grid point
struct IPoint {
    int64_t x = 0, y = 0, z = 0;
    constexpr bool operator==(const IPoint& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
};

// Exact plane: a*x + b*y + c*z + d = 0, outward normal (a, b, c)
// Negative side (a*x+b*y+c*z+d < 0) is INSIDE.
struct PlaneD {
    int64_t a = 0, b = 0, c = 0, d = 0;

    constexpr PlaneD flipped() const noexcept { return {-a, -b, -c, -d}; }

    constexpr bool is_degenerate() const noexcept {
        return a == 0 && b == 0 && c == 0;
    }

    void reduce() noexcept {
        int64_t g = gcd_i64(gcd_i64(a, b), gcd_i64(c, d));
        if (g > 1) {
            a /= g; b /= g; c /= g; d /= g;
        }
    }

    // Shift plane from global coordinates to cell-local coordinates p_loc = p - origin
    // a*(x_loc + ox) + b*(y_loc + oy) + c*(z_loc + oz) + d = 0
    // => d_loc = d + a*ox + b*oy + c*oz
    PlaneD shifted_to_local(const IPoint& origin) const noexcept {
        i128 dl = static_cast<i128>(d)
                + static_cast<i128>(a) * origin.x
                + static_cast<i128>(b) * origin.y
                + static_cast<i128>(c) * origin.z;
        return PlaneD{a, b, c, static_cast<int64_t>(dl)};
    }

    PlaneD shifted_to_global(const IPoint& origin) const noexcept {
        i128 dg = static_cast<i128>(d)
                - static_cast<i128>(a) * origin.x
                - static_cast<i128>(b) * origin.y
                - static_cast<i128>(c) * origin.z;
        return PlaneD{a, b, c, static_cast<int64_t>(dg)};
    }
};

// Unified 3x3 symmetric eigendecomposition via cyclic Jacobi rotations: A = V * diag(eval) * V^T
// Note: operates on a local copy of A so caller's matrix is never clobbered.
inline void jacobi_sym_3x3(const double A_in[3][3], double eval[3], double V[3][3]) noexcept {
    double A[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            A[i][j] = A_in[i][j];
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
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

// Convenience helper: returns unit eigenvector for smallest eigenvalue of symmetric 3x3 matrix,
// plus optional planarity sqrt(ev0 / max(ev1, 1e-18)).
inline Vec3d smallest_eigenvector_3x3(const double C[3][3], double* out_planarity = nullptr) noexcept {
    double eval[3], V[3][3];
    jacobi_sym_3x3(C, eval, V);
    int ord[3] = {0, 1, 2};
    if (eval[ord[1]] < eval[ord[0]]) std::swap(ord[0], ord[1]);
    if (eval[ord[2]] < eval[ord[1]]) std::swap(ord[1], ord[2]);
    if (eval[ord[1]] < eval[ord[0]]) std::swap(ord[0], ord[1]);
    int k0 = ord[0], k1 = ord[1];
    if (out_planarity) {
        double ev0 = std::max(0.0, eval[k0]);
        double ev1 = std::max(1e-18, eval[k1]);
        *out_planarity = std::sqrt(ev0 / ev1);
    }
    return normalize({V[0][k0], V[1][k0], V[2][k0]});
}

// Exact homogeneous constructed point (x/w, y/w, z/w) with canonical w > 0 and gcd(x,y,z,w) = 1.
struct HPointD {
    i128 x = 0, y = 0, z = 0, w = 1;

    static HPointD from_ipoint(const IPoint& p) noexcept {
        return {static_cast<i128>(p.x), static_cast<i128>(p.y), static_cast<i128>(p.z), 1};
    }

    void canonicalize() noexcept {
        if (w < 0) {
            x = -x; y = -y; z = -z; w = -w;
        }
        u128 g = gcd_u128(gcd_u128(abs_i128(x), abs_i128(y)),
                          gcd_u128(abs_i128(z), abs_i128(w)));
        if (g > 1) {
            const i128 gi = static_cast<i128>(g);
            x /= gi; y /= gi; z /= gi; w /= gi;
        }
    }

    HPointD shifted_to_global(const IPoint& origin) const noexcept {
        HPointD r{
            x + w * static_cast<i128>(origin.x),
            y + w * static_cast<i128>(origin.y),
            z + w * static_cast<i128>(origin.z),
            w
        };
        r.canonicalize();
        return r;
    }

    Vec3d to_double() const noexcept {
        const double invw = 1.0 / static_cast<double>(w);
        return {static_cast<double>(x) * invw,
                static_cast<double>(y) * invw,
                static_cast<double>(z) * invw};
    }

    bool operator==(const HPointD& o) const noexcept {
        // Canonicalized points have unique representation.
        return x == o.x && y == o.y && z == o.z && w == o.w;
    }

    bool operator<(const HPointD& o) const noexcept {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        if (z != o.z) return z < o.z;
        return w < o.w;
    }
};

struct HPointHash {
    std::size_t operator()(const HPointD& p) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        };
        uint64_t h = 0x517cc1b727220a95ULL;
        for (i128 c : {p.x, p.y, p.z, p.w}) {
            u128 uc = static_cast<u128>(c);
            h = mix(h, static_cast<uint64_t>(uc));
            h = mix(h, static_cast<uint64_t>(uc >> 64));
        }
        return static_cast<std::size_t>(h);
    }
};

// Exact 3-plane intersection using Cramer's rule in overflow-free 320-bit FixedInt<5> arithmetic.
// Returns std::nullopt iff the 3 plane normals are linearly dependent (det == 0) or unrepresentable in i128.
inline std::optional<HPointD> intersect3(const PlaneD& p1, const PlaneD& p2, const PlaneD& p3) noexcept {
    auto mul64 = [](int64_t a, int64_t b) noexcept -> FixedInt<3> {
        return FixedInt<3>(static_cast<i128>(a) * static_cast<i128>(b));
    };
    auto det2 = [&](int64_t a, int64_t b, int64_t c, int64_t d) noexcept -> FixedInt<3> {
        return mul64(a, d) - mul64(b, c);
    };
    auto mul_c = [](int64_t a, const FixedInt<3>& m) noexcept -> FixedInt<5> {
        return mul_exact(FixedInt<2>(static_cast<i128>(a)), m);
    };
    auto mul_c128 = [](i128 a, const FixedInt<3>& m) noexcept -> FixedInt<5> {
        return mul_exact(FixedInt<2>(a), m);
    };
    auto det2_d = [&](int64_t a, i128 b, int64_t c, i128 d) noexcept -> FixedInt<3> {
        const FixedInt<4> p = mul128_exact(static_cast<i128>(a), d)
                            - mul128_exact(b, static_cast<i128>(c));
        FixedInt<3> r;
        r.limbs[0] = p.limbs[0];
        r.limbs[1] = p.limbs[1];
        r.limbs[2] = p.limbs[2];
        return r;
    };

    // 2x2 minors of rows 2 & 3 (normals), exact in 192-bit FixedInt<3> (max <= 2^127)
    const FixedInt<3> m_yz = det2(p2.b, p2.c, p3.b, p3.c);
    const FixedInt<3> m_zx = det2(p2.c, p2.a, p3.c, p3.a);
    const FixedInt<3> m_xy = det2(p2.a, p2.b, p3.a, p3.b);

    // 3x3 determinant in 320-bit FixedInt<5> (max <= 6 * 2^189 < 2^192 << 2^319: provably overflow-free!)
    const FixedInt<5> w5 = mul_c(p1.a, m_yz) + mul_c(p1.b, m_zx) + mul_c(p1.c, m_xy);
    if (w5.is_zero()) return std::nullopt;

    const i128 d1 = -static_cast<i128>(p1.d);
    const i128 d2 = -static_cast<i128>(p2.d);
    const i128 d3 = -static_cast<i128>(p3.d);

    const FixedInt<5> x5 = mul_c128(d1, m_yz)
                         + mul_c(p1.b, det2_d(p2.c, d2, p3.c, d3))
                         + mul_c(p1.c, det2_d(p3.b, d3, p2.b, d2));
    const FixedInt<5> y5 = mul_c(p1.a, det2_d(p3.c, d3, p2.c, d2))
                         + mul_c128(d1, m_zx)
                         + mul_c(p1.c, det2_d(p2.a, d2, p3.a, d3));
    const FixedInt<5> z5 = mul_c(p1.a, det2_d(p2.b, d2, p3.b, d3))
                         + mul_c(p1.b, det2_d(p3.a, d3, p2.a, d2))
                         + mul_c128(d1, m_xy);

    auto fits_i128 = [](const FixedInt<5>& v) noexcept -> bool {
        const uint64_t sign_ext = ((v.limbs[1] >> 63) != 0) ? ~uint64_t{0} : uint64_t{0};
        return v.limbs[2] == sign_ext && v.limbs[3] == sign_ext && v.limbs[4] == sign_ext;
    };
    if (!fits_i128(x5) || !fits_i128(y5) || !fits_i128(z5) || !fits_i128(w5)) {
        return std::nullopt;
    }
    auto to_i128 = [](const FixedInt<5>& v) noexcept -> i128 {
        return static_cast<i128>((static_cast<u128>(v.limbs[1]) << 64) | static_cast<u128>(v.limbs[0]));
    };

    HPointD hp{to_i128(x5), to_i128(y5), to_i128(z5), to_i128(w5)};
    hp.canonicalize();
    return hp;
}

// Exact side predicate: sign(w) * sign(a*x + b*y + c*z + d*w) in exact 256-bit arithmetic!
// Returns -1 (inside), 0 (on plane), +1 (outside). Guaranteed zero overflow.
inline int side_exact(const PlaneD& pl, const HPointD& p) noexcept {
    const FixedInt<4> s = mul128_exact(pl.a, p.x)
                        + mul128_exact(pl.b, p.y)
                        + mul128_exact(pl.c, p.z)
                        + mul128_exact(pl.d, p.w);
    const int sv = s.sign();
    return (p.w < 0) ? -sv : sv;
}

// Exact side predicate for IPoint
inline int side_exact(const PlaneD& pl, const IPoint& p) noexcept {
    const i128 v = static_cast<i128>(pl.a) * p.x
                 + static_cast<i128>(pl.b) * p.y
                 + static_cast<i128>(pl.c) * p.z
                 + static_cast<i128>(pl.d);
    return sign_i128(v);
}

// Exact 3D orientation test on 4 HPointD points: sign(det([b-a, c-a, d-a])).
// Uses exact FixedInt<4> / FixedInt<8> arithmetic — zero overflow, zero epsilon!
inline int orient3d_exact(const HPointD& a, const HPointD& b,
                          const HPointD& c, const HPointD& d) noexcept {
    // Homogenized differences:
    // (b/wb - a/wa) * (wa*wb) = b*wa - a*wb  (exact FixedInt<4>)
    auto diff = [](const HPointD& p, const HPointD& q) noexcept -> std::array<FixedInt<4>, 3> {
        return {
            mul128_exact(p.x, q.w) - mul128_exact(q.x, p.w),
            mul128_exact(p.y, q.w) - mul128_exact(q.y, p.w),
            mul128_exact(p.z, q.w) - mul128_exact(q.z, p.w)
        };
    };
    const auto u = diff(b, a);
    const auto v = diff(c, a);
    const auto t = diff(d, a);

    // Cross product u x v in FixedInt<8> (512-bit exact)
    const FixedInt<8> cx = mul_exact(u[1], v[2]) - mul_exact(u[2], v[1]);
    const FixedInt<8> cy = mul_exact(u[2], v[0]) - mul_exact(u[0], v[2]);
    const FixedInt<8> cz = mul_exact(u[0], v[1]) - mul_exact(u[1], v[0]);

    // Dot (u x v) . t in FixedInt<13> (832-bit exact: max 3 * 2^766 < 2^768 << 2^831, provably overflow-free!)
    const FixedInt<13> det = mul_exact(cx, t[0]).widen<13>()
                           + mul_exact(cy, t[1]).widen<13>()
                           + mul_exact(cz, t[2]).widen<13>();
    int s = det.sign();
    // Positive scale factor wa^3 * wb * wc * wd: since canonical w > 0, sign is preserved!
    int wsign = 1;
    if (a.w < 0) wsign = -wsign;
    if (b.w < 0) wsign = -wsign;
    if (c.w < 0) wsign = -wsign;
    if (d.w < 0) wsign = -wsign;
    return s * wsign;
}

// Exact check whether 3 HPointD points are collinear (degenerate triangle)
inline bool is_collinear_exact(const HPointD& a, const HPointD& b, const HPointD& c) noexcept {
    auto diff = [](const HPointD& p, const HPointD& q) noexcept -> std::array<FixedInt<4>, 3> {
        return {
            mul128_exact(p.x, q.w) - mul128_exact(q.x, p.w),
            mul128_exact(p.y, q.w) - mul128_exact(q.y, p.w),
            mul128_exact(p.z, q.w) - mul128_exact(q.z, p.w)
        };
    };
    const auto u = diff(b, a);
    const auto v = diff(c, a);
    const FixedInt<8> cx = mul_exact(u[1], v[2]) - mul_exact(u[2], v[1]);
    const FixedInt<8> cy = mul_exact(u[2], v[0]) - mul_exact(u[0], v[2]);
    const FixedInt<8> cz = mul_exact(u[0], v[1]) - mul_exact(u[1], v[0]);
    return cx.is_zero() && cy.is_zero() && cz.is_zero();
}

// ============================================================================
// Exact 3D Convex Polyhedron represented by faces with supporting planes
// Every vertex is an exact canonical HPointD (intersection of 3 original planes).
// Every edge carries the neighbor face's plane index -> ZERO bit-width growth!
// ============================================================================
struct ExactPolyFace {
    int plane_id = -1;            // index into local plane pool (outward normal)
    bool flipped = false;         // true if outward normal is -planes[plane_id]
    std::vector<HPointD> verts;   // CCW order viewed from outside
    std::vector<int> edge_nb_pl;  // supporting plane_id of adjacent face across edge (i -> i+1)
    std::vector<bool> edge_nb_fl; // flipped flag of adjacent face plane (only plane equation matters)
};

struct ExactConvexPoly {
    std::vector<ExactPolyFace> faces;

    // Build exact axis-aligned box [0, H]^3 using plane pool indices 0..5:
    // 0: x=0 (-x), 1: x=H (+x), 2: y=0 (-y), 3: y=H (+y), 4: z=0 (-z), 5: z=H (+z)
    static ExactConvexPoly make_cube(int64_t H, std::vector<PlaneD>& planes) {
        planes.clear();
        planes.push_back(PlaneD{-1, 0, 0, 0});   // 0: -x <= 0  (x >= 0)
        planes.push_back(PlaneD{ 1, 0, 0, -H});  // 1:  x - H <= 0 (x <= H)
        planes.push_back(PlaneD{ 0,-1, 0, 0});   // 2: -y <= 0  (y >= 0)
        planes.push_back(PlaneD{ 0, 1, 0, -H});  // 3:  y - H <= 0 (y <= H)
        planes.push_back(PlaneD{ 0, 0,-1, 0});   // 4: -z <= 0  (z >= 0)
        planes.push_back(PlaneD{ 0, 0, 1, -H});  // 5:  z - H <= 0 (z <= H)

        auto V = [&](int ix, int iy, int iz) {
            return HPointD::from_ipoint(IPoint{ix ? H : 0, iy ? H : 0, iz ? H : 0});
        };
        ExactConvexPoly poly;
        poly.faces.resize(6);
        // Face 0: x=0, normal (-1,0,0), CCW from -x
        poly.faces[0] = {0, false, {V(0,0,0), V(0,0,1), V(0,1,1), V(0,1,0)}, {2, 5, 3, 4}, {false,false,false,false}};
        // Face 1: x=H, normal (+1,0,0), CCW from +x
        poly.faces[1] = {1, false, {V(1,0,0), V(1,1,0), V(1,1,1), V(1,0,1)}, {4, 3, 5, 2}, {false,false,false,false}};
        // Face 2: y=0, normal (0,-1,0), CCW from -y
        poly.faces[2] = {2, false, {V(0,0,0), V(1,0,0), V(1,0,1), V(0,0,1)}, {4, 1, 5, 0}, {false,false,false,false}};
        // Face 3: y=H, normal (0,+1,0), CCW from +y
        poly.faces[3] = {3, false, {V(0,1,0), V(0,1,1), V(1,1,1), V(1,1,0)}, {0, 5, 1, 4}, {false,false,false,false}};
        // Face 4: z=0, normal (0,0,-1), CCW from -z
        poly.faces[4] = {4, false, {V(0,0,0), V(0,1,0), V(1,1,0), V(1,0,0)}, {0, 3, 1, 2}, {false,false,false,false}};
        // Face 5: z=H, normal (0,0,+1), CCW from +z
        poly.faces[5] = {5, false, {V(0,0,1), V(1,0,1), V(1,1,1), V(0,1,1)}, {2, 1, 3, 0}, {false,false,false,false}};
        return poly;
    }

    // Approximate centroid in double (exact polyhedra are convex, so vertex average is strictly inside!)
    Vec3d centroid() const noexcept {
        Vec3d sum{0, 0, 0};
        int cnt = 0;
        for (const auto& f : faces) {
            for (const auto& v : f.verts) {
                sum = sum + v.to_double();
                ++cnt;
            }
        }
        return (cnt > 0) ? (sum / static_cast<double>(cnt)) : Vec3d{0, 0, 0};
    }
};

// Exact split of an ExactConvexPoly by planes[cut_pid] into (neg_side, pos_side).
// neg_side satisfies planes[cut_pid] <= 0; pos_side satisfies planes[cut_pid] >= 0.
inline std::pair<std::optional<ExactConvexPoly>, std::optional<ExactConvexPoly>>
split_convex_poly(const ExactConvexPoly& poly, const std::vector<PlaneD>& planes, int cut_pid) {
    const PlaneD& P = planes[cut_pid];
    bool has_neg = false, has_pos = false;
    for (const auto& f : poly.faces) {
        for (const auto& v : f.verts) {
            int s = side_exact(P, v);
            if (s < 0) has_neg = true;
            else if (s > 0) has_pos = true;
        }
    }
    if (!has_pos) return {poly, std::nullopt};
    if (!has_neg) return {std::nullopt, poly};

    ExactConvexPoly neg_poly, pos_poly;
    struct CapSeg {
        HPointD a, b;
        int nb_pl;
        bool nb_fl;
    };
    std::vector<CapSeg> neg_cap_segs;  // outward normal = +P
    std::vector<CapSeg> pos_cap_segs;  // outward normal = -P

    for (const auto& f : poly.faces) {
        const std::size_t n = f.verts.size();
        if (n < 3) continue;
        std::vector<int> sv(n);
        bool f_neg = false, f_pos = false;
        for (std::size_t i = 0; i < n; ++i) {
            sv[i] = side_exact(P, f.verts[i]);
            if (sv[i] < 0) f_neg = true;
            else if (sv[i] > 0) f_pos = true;
        }
        if (!f_pos) {
            neg_poly.faces.push_back(f);
            // Check if an edge of f lies directly on P (sv[i]==0 && sv[j]==0)
            for (std::size_t i = 0; i < n; ++i) {
                std::size_t j = (i + 1) % n;
                if (sv[i] == 0 && sv[j] == 0) {
                    // On neg_poly, f has edge verts[i] -> verts[j] on P;
                    // cap face sees opposite direction verts[j] -> verts[i]
                    neg_cap_segs.push_back({f.verts[j], f.verts[i], f.plane_id, f.flipped});
                }
            }
            continue;
        }
        if (!f_neg) {
            pos_poly.faces.push_back(f);
            for (std::size_t i = 0; i < n; ++i) {
                std::size_t j = (i + 1) % n;
                if (sv[i] == 0 && sv[j] == 0) {
                    pos_cap_segs.push_back({f.verts[j], f.verts[i], f.plane_id, f.flipped});
                }
            }
            continue;
        }

        // Face f is strictly split by P!
        const PlaneD& Qf = planes[f.plane_id];
        ExactPolyFace nf, pf;
        nf.plane_id = f.plane_id; nf.flipped = f.flipped;
        pf.plane_id = f.plane_id; pf.flipped = f.flipped;

        HPointD cut_enter{}, cut_exit{};
        bool have_enter = false, have_exit = false;

        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j = (i + 1) % n;
            const HPointD& A = f.verts[i];
            const HPointD& B = f.verts[j];
            const int sa = sv[i];
            const int sb = sv[j];
            const int nb_pl = f.edge_nb_pl[i];
            const bool nb_fl = f.edge_nb_fl[i];

            if (sa <= 0) {
                nf.verts.push_back(A);
                if (sb <= 0) {
                    nf.edge_nb_pl.push_back(nb_pl);
                    nf.edge_nb_fl.push_back(nb_fl);
                } else {
                    // Exiting neg -> pos along edge (A, B)
                    if (sa < 0) {
                        auto ipt = intersect3(P, Qf, planes[nb_pl]);
                        if (!ipt) continue;
                        HPointD X = *ipt;
                        nf.edge_nb_pl.push_back(nb_pl);
                        nf.edge_nb_fl.push_back(nb_fl);
                        nf.verts.push_back(X);
                        nf.edge_nb_pl.push_back(cut_pid);
                        nf.edge_nb_fl.push_back(false);
                        pf.verts.push_back(X);
                        pf.edge_nb_pl.push_back(nb_pl);
                        pf.edge_nb_fl.push_back(nb_fl);
                        cut_exit = X;
                        have_exit = true;
                    } else {
                        // sa == 0, sb > 0: A is already on P!
                        nf.edge_nb_pl.push_back(cut_pid);
                        nf.edge_nb_fl.push_back(false);
                        pf.verts.push_back(A);
                        pf.edge_nb_pl.push_back(nb_pl);
                        pf.edge_nb_fl.push_back(nb_fl);
                        cut_exit = A;
                        have_exit = true;
                    }
                }
            } else {
                // sa > 0
                pf.verts.push_back(A);
                if (sb >= 0) {
                    pf.edge_nb_pl.push_back(nb_pl);
                    pf.edge_nb_fl.push_back(nb_fl);
                    if (sb == 0) {
                        // A > 0, B == 0: B will be emitted when i advances; mark enter = B
                        cut_enter = B;
                        have_enter = true;
                    }
                } else {
                    // Exiting pos -> neg along edge (A, B)
                    auto ipt = intersect3(P, Qf, planes[nb_pl]);
                    if (!ipt) continue;
                    HPointD X = *ipt;
                    pf.edge_nb_pl.push_back(nb_pl);
                    pf.edge_nb_fl.push_back(nb_fl);
                    pf.verts.push_back(X);
                    pf.edge_nb_pl.push_back(cut_pid);
                    pf.edge_nb_fl.push_back(true);
                    nf.verts.push_back(X);
                    nf.edge_nb_pl.push_back(nb_pl);
                    nf.edge_nb_fl.push_back(nb_fl);
                    cut_enter = X;
                    have_enter = true;
                }
            }
            if (sa == 0 && sb < 0) {
                // Entering neg from A on P: pf needs closing edge on cut_pid starting at A
                pf.verts.push_back(A);
                pf.edge_nb_pl.push_back(cut_pid);
                pf.edge_nb_fl.push_back(true);
                cut_enter = A;
                have_enter = true;
            }
        }

        // Remove any duplicate consecutive vertices caused by edge lying on P
        auto cleanup_face = [](ExactPolyFace& face) {
            if (face.verts.size() < 3) { face.verts.clear(); return; }
            std::vector<HPointD> nv;
            std::vector<int> np;
            std::vector<bool> nf_fl;
            const std::size_t m = face.verts.size();
            for (std::size_t i = 0; i < m; ++i) {
                if (!(face.verts[i] == face.verts[(i + 1) % m])) {
                    nv.push_back(face.verts[i]);
                    np.push_back(face.edge_nb_pl[i]);
                    nf_fl.push_back(face.edge_nb_fl[i]);
                }
            }
            face.verts = std::move(nv);
            face.edge_nb_pl = std::move(np);
            face.edge_nb_fl = std::move(nf_fl);
        };
        cleanup_face(nf);
        cleanup_face(pf);
        if (nf.verts.size() >= 3) neg_poly.faces.push_back(std::move(nf));
        if (pf.verts.size() >= 3) pos_poly.faces.push_back(std::move(pf));

        if (have_enter && have_exit && !(cut_enter == cut_exit)) {
            // In nf, the new edge runs cut_exit -> cut_enter; cap face runs cut_enter -> cut_exit
            neg_cap_segs.push_back({cut_enter, cut_exit, f.plane_id, f.flipped});
            // In pf, the new edge runs cut_enter -> cut_exit; cap face runs cut_exit -> cut_enter
            pos_cap_segs.push_back({cut_exit, cut_enter, f.plane_id, f.flipped});
        }
    }

    auto assemble_cap = [&](const std::vector<CapSeg>& segs, int pid, bool fl) -> std::optional<ExactPolyFace> {
        if (segs.size() < 3) return std::nullopt;
        ExactPolyFace cap;
        cap.plane_id = pid;
        cap.flipped = fl;
        std::vector<bool> used(segs.size(), false);
        used[0] = true;
        cap.verts.push_back(segs[0].a);
        cap.edge_nb_pl.push_back(segs[0].nb_pl);
        cap.edge_nb_fl.push_back(segs[0].nb_fl);
        HPointD cur = segs[0].b;
        for (std::size_t step = 1; step < segs.size(); ++step) {
            bool found = false;
            for (std::size_t k = 0; k < segs.size(); ++k) {
                if (!used[k] && segs[k].a == cur) {
                    used[k] = true;
                    cap.verts.push_back(segs[k].a);
                    cap.edge_nb_pl.push_back(segs[k].nb_pl);
                    cap.edge_nb_fl.push_back(segs[k].nb_fl);
                    cur = segs[k].b;
                    found = true;
                    break;
                }
            }
            if (!found) return std::nullopt;
        }
        if (cap.verts.size() < 3 || !(cur == segs[0].a)) return std::nullopt;
        return cap;
    };

    if (auto cap = assemble_cap(neg_cap_segs, cut_pid, false)) {
        neg_poly.faces.push_back(std::move(*cap));
    }
    if (auto cap = assemble_cap(pos_cap_segs, cut_pid, true)) {
        pos_poly.faces.push_back(std::move(*cap));
    }

    return {
        neg_poly.faces.size() >= 4 ? std::optional<ExactConvexPoly>(std::move(neg_poly)) : std::nullopt,
        pos_poly.faces.size() >= 4 ? std::optional<ExactConvexPoly>(std::move(pos_poly)) : std::nullopt
    };
}

}  // namespace p2m
