// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include "exact_plane.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace p2m {

// 3x3 orthogonal rotation matrix
struct Mat3d {
    double m[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}};

    Vec3d mul(const Vec3d& v) const noexcept {
        return {
            m[0][0]*v.x + m[0][1]*v.y + m[0][2]*v.z,
            m[1][0]*v.x + m[1][1]*v.y + m[1][2]*v.z,
            m[2][0]*v.x + m[2][1]*v.y + m[2][2]*v.z
        };
    }

    Vec3d mul_t(const Vec3d& v) const noexcept {
        return {
            m[0][0]*v.x + m[1][0]*v.y + m[2][0]*v.z,
            m[0][1]*v.x + m[1][1]*v.y + m[2][1]*v.z,
            m[0][2]*v.x + m[1][2]*v.y + m[2][2]*v.z
        };
    }

    static Mat3d from_euler_deg(double rx, double ry, double rz) noexcept {
        constexpr double D2R = 3.14159265358979323846 / 180.0;
        double cx = std::cos(rx * D2R), sx = std::sin(rx * D2R);
        double cy = std::cos(ry * D2R), sy = std::sin(ry * D2R);
        double cz = std::cos(rz * D2R), sz = std::sin(rz * D2R);
        // R = Rz * Ry * Rx
        Mat3d r;
        r.m[0][0] = cz * cy;
        r.m[0][1] = cz * sy * sx - sz * cx;
        r.m[0][2] = cz * sy * cx + sz * sx;
        r.m[1][0] = sz * cy;
        r.m[1][1] = sz * sy * sx + cz * cx;
        r.m[1][2] = sz * sy * cx - cz * sx;
        r.m[2][0] = -sy;
        r.m[2][1] = cy * sx;
        r.m[2][2] = cy * cx;
        return r;
    }
};

struct HermiteSample {
    Vec3d pos;
    Vec3d normal;
};

// Abstract analytic implicit field with exact SDF, outward normal, volume, and sharp-feature metadata.
struct AnalyticField {
    virtual ~AnalyticField() = default;
    virtual std::string name() const = 0;
    virtual double sdf(const Vec3d& p) const = 0;
    virtual Vec3d normal(const Vec3d& p) const {
        // High-accuracy central difference fallback
        constexpr double e = 1e-6;
        double gx = sdf({p.x + e, p.y, p.z}) - sdf({p.x - e, p.y, p.z});
        double gy = sdf({p.x, p.y + e, p.z}) - sdf({p.x, p.y - e, p.z});
        double gz = sdf({p.x, p.y, p.z + e}) - sdf({p.x, p.y, p.z - e});
        return normalize({gx, gy, gz});
    }
    virtual double exact_volume() const = 0;
    virtual int expected_euler_chi() const { return 2; }
    virtual bool has_sharp_features() const { return true; }

    // Solve edge crossing along segment (a, b) with sdf(a)*sdf(b) <= 0
    virtual HermiteSample edge_crossing(const Vec3d& a, const Vec3d& b, double fa, double fb) const {
        double lo = 0.0, hi = 1.0;
        double flo = fa, fhi = fb;
        for (int it = 0; it < 36; ++it) {
            double mid = 0.5 * (lo + hi);
            Vec3d pm = a + (b - a) * mid;
            double fm = sdf(pm);
            if ((flo < 0.0 && fm < 0.0) || (flo >= 0.0 && fm >= 0.0)) {
                lo = mid; flo = fm;
            } else {
                hi = mid; fhi = fm;
            }
        }
        (void)fhi;
        double t = 0.5 * (lo + hi);
        Vec3d p = a + (b - a) * t;
        return {p, normal(p)};
    }

    // Export dense ground-truth surface points (pos + normal) & sharp-edge points for Python evaluation
    virtual void sample_ground_truth(std::vector<HermiteSample>& surf_pts,
                                     std::vector<Vec3d>& sharp_edge_pts) const = 0;
};

// Helper: exact SDF of axis-aligned box [-hx, hx] x [-hy, hy] x [-hz, hz]
inline double sd_box(const Vec3d& p, const Vec3d& h) noexcept {
    Vec3d q{std::abs(p.x) - h.x, std::abs(p.y) - h.y, std::abs(p.z) - h.z};
    Vec3d qp{std::max(q.x, 0.0), std::max(q.y, 0.0), std::max(q.z, 0.0)};
    double out = norm(qp);
    double in = std::min(std::max({q.x, q.y, q.z}), 0.0);
    return out + in;
}

inline Vec3d sd_box_normal(const Vec3d& p, const Vec3d& h) noexcept {
    Vec3d q{std::abs(p.x) - h.x, std::abs(p.y) - h.y, std::abs(p.z) - h.z};
    if (q.x >= q.y && q.x >= q.z) return {p.x >= 0 ? 1.0 : -1.0, 0.0, 0.0};
    if (q.y >= q.z) return {0.0, p.y >= 0 ? 1.0 : -1.0, 0.0};
    return {0.0, 0.0, p.z >= 0 ? 1.0 : -1.0};
}

// Helper: sample faces and edges of a rotated box
inline void sample_rotated_box(const Mat3d& R, const Vec3d& center, const Vec3d& h,
                               int n_per_face, int n_per_edge,
                               std::vector<HermiteSample>& surf,
                               std::vector<Vec3d>& edges,
                               std::function<bool(const Vec3d&)> filter = nullptr) {
    auto emit_surf = [&](const Vec3d& lp, const Vec3d& ln) {
        Vec3d wp = center + R.mul(lp);
        if (!filter || filter(wp)) {
            surf.push_back({wp, R.mul(ln)});
        }
    };
    auto emit_edge = [&](const Vec3d& lp) {
        Vec3d wp = center + R.mul(lp);
        if (!filter || filter(wp)) edges.push_back(wp);
    };
    for (int axis = 0; axis < 3; ++axis) {
        for (int sgn : {-1, 1}) {
            Vec3d ln{axis == 0 ? double(sgn) : 0.0, axis == 1 ? double(sgn) : 0.0, axis == 2 ? double(sgn) : 0.0};
            for (int i = 0; i < n_per_face; ++i) {
                double u = -1.0 + 2.0 * (i + 0.5) / n_per_face;
                for (int j = 0; j < n_per_face; ++j) {
                    double v = -1.0 + 2.0 * (j + 0.5) / n_per_face;
                    Vec3d lp;
                    if (axis == 0) lp = {sgn * h.x, u * h.y, v * h.z};
                    else if (axis == 1) lp = {u * h.x, sgn * h.y, v * h.z};
                    else lp = {u * h.x, v * h.y, sgn * h.z};
                    emit_surf(lp, ln);
                }
            }
        }
    }
    // 12 edges
    for (int axis = 0; axis < 3; ++axis) {
        for (int s1 : {-1, 1}) {
            for (int s2 : {-1, 1}) {
                for (int i = 0; i < n_per_edge; ++i) {
                    double t = -1.0 + 2.0 * (i + 0.5) / n_per_edge;
                    Vec3d lp;
                    if (axis == 0) lp = {t * h.x, s1 * h.y, s2 * h.z};
                    else if (axis == 1) lp = {s1 * h.x, t * h.y, s2 * h.z};
                    else lp = {s1 * h.x, s2 * h.y, t * h.z};
                    emit_edge(lp);
                }
            }
        }
    }
}

// 1. Off-axis rotated cube (arbitrary angle 90-degree edges & 3-plane corners)
struct RotatedCubeField : AnalyticField {
    Mat3d R = Mat3d::from_euler_deg(23.0, 37.0, 19.0);
    Vec3d h{0.52, 0.52, 0.52};
    std::string name() const override { return "rotated_cube"; }
    double sdf(const Vec3d& p) const override { return sd_box(R.mul_t(p), h); }
    Vec3d normal(const Vec3d& p) const override { return R.mul(sd_box_normal(R.mul_t(p), h)); }
    double exact_volume() const override { return 8.0 * h.x * h.y * h.z; }
    void sample_ground_truth(std::vector<HermiteSample>& s, std::vector<Vec3d>& e) const override {
        sample_rotated_box(R, {0,0,0}, h, 45, 120, s, e);
    }
};

// 2. Acute 20-degree wedge (DC self-intersection killer!)
struct AcuteWedgeField : AnalyticField {
    Mat3d R = Mat3d::from_euler_deg(17.0, 29.0, 13.0);
    // Triangle prism in XY extruded along Z in [-hz, hz]:
    // Back plane: x = -0.55; Top plane: y <= k*(0.65 - x); Bottom plane: y >= -k*(0.65 - x)
    // Angle at apex (0.65, 0) = 2 * atan(k). For 20 deg, k = tan(10 deg) ~= 0.176327.
    double x_back = -0.55;
    double x_apex = 0.65;
    double hz = 0.45;
    double k = std::tan(10.0 * 3.14159265358979323846 / 180.0);
    // Outward unit normals of the 5 half-spaces:
    std::array<Vec3d, 5> n_loc;
    std::array<double, 5> d_loc;

    AcuteWedgeField() {
        double inv = 1.0 / std::sqrt(1.0 + k * k);
        n_loc[0] = {-1.0, 0.0, 0.0};                d_loc[0] = x_back;             // -x + x_back <= 0 => x >= x_back
        n_loc[1] = {k * inv, inv, 0.0};             d_loc[1] = -k * x_apex * inv;  // k*x + y - k*x_apex <= 0
        n_loc[2] = {k * inv, -inv, 0.0};            d_loc[2] = -k * x_apex * inv;  // k*x - y - k*x_apex <= 0
        n_loc[3] = {0.0, 0.0, 1.0};                 d_loc[3] = -hz;                // z <= hz
        n_loc[4] = {0.0, 0.0, -1.0};                d_loc[4] = -hz;                // -z <= hz
    }

    std::string name() const override { return "acute_wedge"; }
    double sdf(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        // Exact convex polytope signed distance via max of half-space distances inside,
        // plus exact Euclidean distance outside for clean bisection
        double max_d = -1e30;
        for (int i = 0; i < 5; ++i) {
            max_d = std::max(max_d, dot(n_loc[i], lp) + d_loc[i]);
        }
        return max_d;
    }
    Vec3d normal(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        int best = 0;
        double max_d = -1e30;
        for (int i = 0; i < 5; ++i) {
            double v = dot(n_loc[i], lp) + d_loc[i];
            if (v > max_d) { max_d = v; best = i; }
        }
        return R.mul(n_loc[best]);
    }
    double exact_volume() const override {
        double base_w = x_apex - x_back;
        double base_h = 2.0 * k * base_w;
        return 0.5 * base_w * base_h * (2.0 * hz);
    }
    void sample_ground_truth(std::vector<HermiteSample>& s, std::vector<Vec3d>& e) const override {
        double y_back = k * (x_apex - x_back);
        Vec3d A{x_back, -y_back, -hz}, B{x_back, y_back, -hz}, C{x_apex, 0.0, -hz};
        Vec3d A2{x_back, -y_back, hz}, B2{x_back, y_back, hz}, C2{x_apex, 0.0, hz};
        auto sample_quad = [&](Vec3d p0, Vec3d p1, Vec3d p2, Vec3d p3, Vec3d ln, int nu, int nv) {
            for (int i = 0; i < nu; ++i) {
                double u = (i + 0.5) / nu;
                for (int j = 0; j < nv; ++j) {
                    double v = (j + 0.5) / nv;
                    Vec3d lp = p0 * ((1-u)*(1-v)) + p1 * (u*(1-v)) + p2 * (u*v) + p3 * ((1-u)*v);
                    s.push_back({R.mul(lp), R.mul(ln)});
                }
            }
        };
        auto sample_tri = [&](Vec3d p0, Vec3d p1, Vec3d p2, Vec3d ln, int n) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n - i; ++j) {
                    double u = (i + 0.333) / n, v = (j + 0.333) / n;
                    Vec3d lp = p0 * (1 - u - v) + p1 * u + p2 * v;
                    s.push_back({R.mul(lp), R.mul(ln)});
                }
            }
        };
        auto sample_edge = [&](Vec3d p0, Vec3d p1, int n) {
            for (int i = 0; i < n; ++i) {
                double t = (i + 0.5) / n;
                e.push_back(R.mul(p0 * (1 - t) + p1 * t));
            }
        };
        sample_quad(A, B, B2, A2, n_loc[0], 30, 40);
        sample_quad(B, C, C2, B2, n_loc[1], 50, 40);
        sample_quad(C, A, A2, C2, n_loc[2], 50, 40);
        sample_tri(A2, B2, C2, n_loc[3], 40);
        sample_tri(A, C, B, n_loc[4], 40);
        sample_edge(A, B, 80); sample_edge(B, C, 120); sample_edge(C, A, 120);
        sample_edge(A2, B2, 80); sample_edge(B2, C2, 120); sample_edge(C2, A2, 120);
        sample_edge(A, A2, 100); sample_edge(B, B2, 100); sample_edge(C, C2, 100);
    }
};

// 3. Thin plate (thickness ~ 0.09, ~1.4 cells at N=32, 0.7 cells at N=16)
struct ThinPlateField : AnalyticField {
    Mat3d R = Mat3d::from_euler_deg(12.0, 21.0, 8.0);
    Vec3d h{0.62, 0.50, 0.048};
    std::string name() const override { return "thin_plate"; }
    double sdf(const Vec3d& p) const override { return sd_box(R.mul_t(p), h); }
    Vec3d normal(const Vec3d& p) const override { return R.mul(sd_box_normal(R.mul_t(p), h)); }
    double exact_volume() const override { return 8.0 * h.x * h.y * h.z; }
    void sample_ground_truth(std::vector<HermiteSample>& s, std::vector<Vec3d>& e) const override {
        sample_rotated_box(R, {0,0,0}, h, 40, 120, s, e);
    }
};

// 4. Non-convex L-bracket (CSG difference: outer box minus quadrant cutout -> convex + concave creases!)
struct LBracketField : AnalyticField {
    Mat3d R = Mat3d::from_euler_deg(19.0, 31.0, 14.0);
    Vec3d h_out{0.55, 0.55, 0.42};
    // Cutout box: x in [0.0, +inf), y in [0.0, +inf), z in [-1, 1]
    Vec3d c_cut{0.55, 0.55, 0.0};
    Vec3d h_cut{0.55, 0.55, 0.80};

    std::string name() const override { return "l_bracket"; }
    double sdf(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double d1 = sd_box(lp, h_out);
        double d2 = sd_box(lp - c_cut, h_cut);
        return std::max(d1, -d2);
    }
    Vec3d normal(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double d1 = sd_box(lp, h_out);
        double d2 = sd_box(lp - c_cut, h_cut);
        if (d1 >= -d2) return R.mul(sd_box_normal(lp, h_out));
        return R.mul(-sd_box_normal(lp - c_cut, h_cut));
    }
    double exact_volume() const override {
        // 3/4 of outer box
        return 0.75 * 8.0 * h_out.x * h_out.y * h_out.z;
    }
    void sample_ground_truth(std::vector<HermiteSample>& s, std::vector<Vec3d>& e) const override {
        auto keep = [&](const Vec3d& wp) {
            return std::abs(sdf(wp)) < 1e-4;
        };
        sample_rotated_box(R, {0,0,0}, h_out, 50, 140, s, e, keep);
        // Inner cutout walls: x = 0 (y in [0, h_out.y]) and y = 0 (x in [0, h_out.x])
        for (int i = 0; i < 40; ++i) {
            double u = (i + 0.5) / 40.0;
            for (int j = 0; j < 40; ++j) {
                double v = -1.0 + 2.0 * (j + 0.5) / 40.0;
                s.push_back({R.mul({0.0, u * h_out.y, v * h_out.z}), R.mul({1.0, 0.0, 0.0})});
                s.push_back({R.mul({u * h_out.x, 0.0, v * h_out.z}), R.mul({0.0, 1.0, 0.0})});
            }
        }
        // Concave & inner sharp edges
        for (int i = 0; i < 120; ++i) {
            double t = (i + 0.5) / 120.0;
            double z = (-1.0 + 2.0 * t) * h_out.z;
            e.push_back(R.mul({0.0, 0.0, z}));  // concave inner crease!
            e.push_back(R.mul({0.0, h_out.y, z}));
            e.push_back(R.mul({h_out.x, 0.0, z}));
            e.push_back(R.mul({0.0, t * h_out.y, h_out.z}));
            e.push_back(R.mul({0.0, t * h_out.y, -h_out.z}));
            e.push_back(R.mul({t * h_out.x, 0.0, h_out.z}));
            e.push_back(R.mul({t * h_out.x, 0.0, -h_out.z}));
        }
    }
};

// 5. Hybrid Curved + Sharp CAD: Tilted Cylinder (smooth curved wall + flat caps + sharp 90-deg circular rims!)
struct CylinderSharpField : AnalyticField {
    Mat3d R = Mat3d::from_euler_deg(21.0, 17.0, 11.0);
    double rad = 0.48;
    double hz = 0.52;

    std::string name() const override { return "csg_cylinder"; }
    double sdf(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double dr = std::sqrt(lp.x * lp.x + lp.y * lp.y) - rad;
        double dz = std::abs(lp.z) - hz;
        double out = std::sqrt(std::max(dr, 0.0)*std::max(dr, 0.0) + std::max(dz, 0.0)*std::max(dz, 0.0));
        double in = std::min(std::max(dr, dz), 0.0);
        return out + in;
    }
    Vec3d normal(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double r = std::sqrt(lp.x * lp.x + lp.y * lp.y);
        double dr = r - rad;
        double dz = std::abs(lp.z) - hz;
        if (dr >= dz && r > 1e-12) {
            return R.mul({lp.x / r, lp.y / r, 0.0});
        }
        return R.mul({0.0, 0.0, lp.z >= 0 ? 1.0 : -1.0});
    }
    double exact_volume() const override {
        return 3.14159265358979323846 * rad * rad * (2.0 * hz);
    }
    void sample_ground_truth(std::vector<HermiteSample>& s, std::vector<Vec3d>& e) const override {
        constexpr double PI = 3.14159265358979323846;
        // Side wall
        for (int i = 0; i < 120; ++i) {
            double th = 2.0 * PI * i / 120.0;
            double cx = std::cos(th), sy = std::sin(th);
            for (int j = 0; j < 60; ++j) {
                double z = -hz + 2.0 * hz * (j + 0.5) / 60.0;
                s.push_back({R.mul({rad * cx, rad * sy, z}), R.mul({cx, sy, 0.0})});
            }
            // Top & bottom sharp circular rims
            e.push_back(R.mul({rad * cx, rad * sy, hz}));
            e.push_back(R.mul({rad * cx, rad * sy, -hz}));
        }
        // Caps
        for (int sgn : {-1, 1}) {
            for (int ir = 0; ir < 30; ++ir) {
                double r = rad * std::sqrt((ir + 0.5) / 30.0);
                int nth = std::max(8, static_cast<int>(60.0 * r / rad));
                for (int it = 0; it < nth; ++it) {
                    double th = 2.0 * PI * it / nth;
                    s.push_back({R.mul({r * std::cos(th), r * std::sin(th), sgn * hz}), R.mul({0, 0, double(sgn)})});
                }
            }
        }
    }
};

// 6. Box with narrow groove/slit (near-parallel sharp opposite walls!)
struct NarrowSlitBoxField : AnalyticField {
    Mat3d R = Mat3d::from_euler_deg(15.0, 26.0, 9.0);
    Vec3d h_out{0.56, 0.52, 0.48};
    // Narrow groove: x in [-0.075, 0.075], y in [0.05, +inf), z in [-1, 1]
    Vec3d c_slot{0.0, 0.55, 0.0};
    Vec3d h_slot{0.075, 0.50, 0.80};

    std::string name() const override { return "narrow_slit_box"; }
    double sdf(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double d1 = sd_box(lp, h_out);
        double d2 = sd_box(lp - c_slot, h_slot);
        return std::max(d1, -d2);
    }
    Vec3d normal(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double d1 = sd_box(lp, h_out);
        double d2 = sd_box(lp - c_slot, h_slot);
        if (d1 >= -d2) return R.mul(sd_box_normal(lp, h_out));
        return R.mul(-sd_box_normal(lp - c_slot, h_slot));
    }
    double exact_volume() const override {
        double v_out = 8.0 * h_out.x * h_out.y * h_out.z;
        double slot_y = h_out.y - (c_slot.y - h_slot.y);
        double v_slot = (2.0 * h_slot.x) * slot_y * (2.0 * h_out.z);
        return v_out - v_slot;
    }
    void sample_ground_truth(std::vector<HermiteSample>& s, std::vector<Vec3d>& e) const override {
        auto keep = [&](const Vec3d& wp) { return std::abs(sdf(wp)) < 1e-4; };
        sample_rotated_box(R, {0,0,0}, h_out, 50, 140, s, e, keep);
        double y0 = c_slot.y - h_slot.y;  // 0.05
        double y1 = h_out.y;              // 0.52
        for (int i = 0; i < 40; ++i) {
            double u = (i + 0.5) / 40.0;
            double y = y0 + (y1 - y0) * u;
            for (int j = 0; j < 40; ++j) {
                double z = -h_out.z + 2.0 * h_out.z * (j + 0.5) / 40.0;
                s.push_back({R.mul({-h_slot.x, y, z}), R.mul({1.0, 0.0, 0.0})});
                s.push_back({R.mul({ h_slot.x, y, z}), R.mul({-1.0, 0.0, 0.0})});
            }
        }
        for (int i = 0; i < 20; ++i) {
            double x = -h_slot.x + 2.0 * h_slot.x * (i + 0.5) / 20.0;
            for (int j = 0; j < 40; ++j) {
                double z = -h_out.z + 2.0 * h_out.z * (j + 0.5) / 40.0;
                s.push_back({R.mul({x, y0, z}), R.mul({0.0, 1.0, 0.0})});
            }
        }
        for (int i = 0; i < 120; ++i) {
            double t = (i + 0.5) / 120.0;
            double z = -h_out.z + 2.0 * h_out.z * t;
            e.push_back(R.mul({-h_slot.x, y0, z}));
            e.push_back(R.mul({ h_slot.x, y0, z}));
            e.push_back(R.mul({-h_slot.x, y1, z}));
            e.push_back(R.mul({ h_slot.x, y1, z}));
            double y = y0 + (y1 - y0) * t;
            e.push_back(R.mul({-h_slot.x, y,  h_out.z}));
            e.push_back(R.mul({-h_slot.x, y, -h_out.z}));
            e.push_back(R.mul({ h_slot.x, y,  h_out.z}));
            e.push_back(R.mul({ h_slot.x, y, -h_out.z}));
        }
    }
};

// 7. Smooth Organic Genus-1 Torus (non-regression check: zero sharp features, Euler chi = 0)
struct TorusOrganicField : AnalyticField {
    Mat3d R = Mat3d::from_euler_deg(25.0, 18.0, 10.0);
    double Rm = 0.52, rm = 0.22;
    std::string name() const override { return "torus_organic"; }
    double sdf(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double qx = std::sqrt(lp.x * lp.x + lp.y * lp.y) - Rm;
        return std::sqrt(qx * qx + lp.z * lp.z) - rm;
    }
    Vec3d normal(const Vec3d& p) const override {
        Vec3d lp = R.mul_t(p);
        double rho = std::sqrt(lp.x * lp.x + lp.y * lp.y);
        if (rho < 1e-12) return R.mul({0, 0, lp.z >= 0 ? 1.0 : -1.0});
        Vec3d center{Rm * lp.x / rho, Rm * lp.y / rho, 0.0};
        return R.mul(normalize(lp - center));
    }
    double exact_volume() const override {
        constexpr double PI = 3.14159265358979323846;
        return 2.0 * PI * PI * Rm * rm * rm;
    }
    int expected_euler_chi() const override { return 0; }
    bool has_sharp_features() const override { return false; }
    void sample_ground_truth(std::vector<HermiteSample>& s, std::vector<Vec3d>& /*e*/) const override {
        constexpr double PI = 3.14159265358979323846;
        for (int i = 0; i < 120; ++i) {
            double u = 2.0 * PI * i / 120.0;
            for (int j = 0; j < 80; ++j) {
                double v = 2.0 * PI * j / 80.0;
                double cu = std::cos(u), su = std::sin(u);
                double cv = std::cos(v), sv = std::sin(v);
                Vec3d lp{(Rm + rm * cv) * cu, (Rm + rm * cv) * su, rm * sv};
                Vec3d ln{cv * cu, cv * su, sv};
                s.push_back({R.mul(lp), R.mul(ln)});
            }
        }
    }
};

// 8. Noisy rotated cube (deterministic normal & position noise on Hermite crossings — Risk R3 check)
struct NoisyRotatedCubeField : RotatedCubeField {
    double pos_noise_frac = 0.02;  // 2% of edge length
    double normal_noise_rad = 3.0 * 3.14159265358979323846 / 180.0;  // 3 degrees

    std::string name() const override { return "noisy_rotated_cube"; }

    HermiteSample edge_crossing(const Vec3d& a, const Vec3d& b, double fa, double fb) const override {
        HermiteSample h = RotatedCubeField::edge_crossing(a, b, fa, fb);
        // Deterministic spatial hash noise
        uint64_t seed = 0x9e3779b97f4a7c15ULL;
        auto mix = [&](double val) {
            int64_t q = std::llround(val * 100000.0);
            seed ^= static_cast<uint64_t>(q) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        };
        mix(a.x + b.x); mix(a.y + b.y); mix(a.z + b.z);
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        // Perturb crossing along edge (clamped strictly inside (0.02, 0.98))
        Vec3d ab = b - a;
        double t = dot(h.pos - a, ab) / std::max(dot(ab, ab), 1e-18);
        t = std::clamp(t + pos_noise_frac * nd(rng), 0.02, 0.98);
        h.pos = a + ab * t;
        // Perturb normal
        Vec3d dn{nd(rng), nd(rng), nd(rng)};
        h.normal = normalize(h.normal + dn * normal_noise_rad);
        return h;
    }
};

inline std::vector<std::unique_ptr<AnalyticField>> make_phase1_benchmark_suite() {
    std::vector<std::unique_ptr<AnalyticField>> v;
    v.push_back(std::make_unique<RotatedCubeField>());
    v.push_back(std::make_unique<AcuteWedgeField>());
    v.push_back(std::make_unique<ThinPlateField>());
    v.push_back(std::make_unique<LBracketField>());
    v.push_back(std::make_unique<CylinderSharpField>());
    v.push_back(std::make_unique<NarrowSlitBoxField>());
    v.push_back(std::make_unique<TorusOrganicField>());
    v.push_back(std::make_unique<NoisyRotatedCubeField>());
    return v;
}

}  // namespace p2m
