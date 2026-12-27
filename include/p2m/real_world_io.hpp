// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
//
// Phase 18: Universal Real-World Point Cloud I/O, Statistical Outlier Removal (SOR),
//           Automatic Open-Surface Balloon Detection, and Vertex RGB Color Transfer.
//   - Zero external dependencies (strict Apache-2.0 clean-room C++20):
//       * .ply (ASCII & binary_little_endian, float/double/int XYZ + optional RGB)
//       * .las (ASPRS LAS 1.0 - 1.4 uncompressed, Formats 0-10, optional 16-bit RGB)
//       * .xyz / .txt / .pts (ASCII XYZ or XYZRGB, auto 0..1 vs 0..255 color scaling)
//       * .bin (KITTI Velodyne float32 XYZI binary rotating LiDAR scan)
//   - Robust median/MAD Statistical Outlier Removal (--auto-sor / --sor)
//   - Connected-component balloon-cap detector (--auto-open)
//   - Inverse-distance weighted k-NN RGB vertex color transfer
#pragma once

#include "mesh.hpp"
#include "morton_treecode.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace p2m {

struct PointCloudData {
    std::vector<Vec3d> pts;
    std::vector<std::array<uint8_t, 3>> colors;  // empty if uncolored
    bool is_lidar_scan = false;
    std::string format = "unknown";
};

struct SorStats {
    bool triggered = false;
    size_t input_pts = 0;
    size_t removed_pts = 0;
    double median_d = 0.0;
    double mad_d = 0.0;
    double tail_ratio = 0.0;
    double elapsed_ms = 0.0;
};

struct AutoOpenStats {
    bool detected_open = false;
    double unsupported_area_frac = 0.0;
    double largest_comp_area_frac = 0.0;
    size_t largest_comp_tris = 0;
    double elapsed_ms = 0.0;
};

namespace detail_rw {

inline std::string lower_ext(const std::string& path) {
    size_t dot = path.rfind('.');
    if (dot == std::string::npos) return "";
    std::string e = path.substr(dot);
    for (char& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return e;
}

inline uint8_t clamp_u8(double v) noexcept {
    if (!std::isfinite(v)) return 0;
    return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
}

template <typename T>
inline T read_le(const char* p) noexcept {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

inline int ply_type_bytes(const std::string& t) noexcept {
    if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
    if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
    if (t == "int" || t == "uint" || t == "int32" || t == "uint32" || t == "float" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    return 4;
}

inline double read_ply_scalar_bin(const char* p, const std::string& t) noexcept {
    if (t == "float" || t == "float32") return static_cast<double>(read_le<float>(p));
    if (t == "double" || t == "float64") return read_le<double>(p);
    if (t == "uchar" || t == "uint8") return static_cast<double>(read_le<uint8_t>(p));
    if (t == "char" || t == "int8") return static_cast<double>(read_le<int8_t>(p));
    if (t == "ushort" || t == "uint16") return static_cast<double>(read_le<uint16_t>(p));
    if (t == "short" || t == "int16") return static_cast<double>(read_le<int16_t>(p));
    if (t == "uint" || t == "uint32") return static_cast<double>(read_le<uint32_t>(p));
    if (t == "int" || t == "int32") return static_cast<double>(read_le<int32_t>(p));
    return static_cast<double>(read_le<float>(p));
}

inline bool load_ply_universal(const std::string& path, PointCloudData& out) {
    out.pts.clear();
    out.colors.clear();
    out.format = "ply";
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;

    std::string line;
    bool is_ascii = true;
    size_t n_verts = 0;
    bool in_vertex = false;
    struct Prop { std::string type, name; int offset; int bytes; };
    std::vector<Prop> props;
    int stride = 0;

    while (std::getline(is, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("format binary_little_endian", 0) == 0) is_ascii = false;
        else if (line.rfind("format ascii", 0) == 0) is_ascii = true;
        else if (line.rfind("element ", 0) == 0) {
            in_vertex = (line.rfind("element vertex ", 0) == 0);
            if (in_vertex) n_verts = std::stoull(line.substr(15));
        } else if (in_vertex && line.rfind("property ", 0) == 0) {
            std::istringstream ss(line);
            std::string kw, ptype, pname;
            ss >> kw >> ptype >> pname;
            if (ptype == "list") continue;
            int b = ply_type_bytes(ptype);
            props.push_back({ptype, pname, stride, b});
            stride += b;
        } else if (line == "end_header") {
            break;
        }
    }
    if (n_verts == 0 || props.size() < 3) return false;

    int ix = -1, iy = -1, iz = -1, ir = -1, ig = -1, ib = -1;
    for (int i = 0; i < static_cast<int>(props.size()); ++i) {
        const auto& nm = props[i].name;
        if (nm == "x") ix = i;
        else if (nm == "y") iy = i;
        else if (nm == "z") iz = i;
        else if (nm == "red" || nm == "r" || nm == "diffuse_red") ir = i;
        else if (nm == "green" || nm == "g" || nm == "diffuse_green") ig = i;
        else if (nm == "blue" || nm == "b" || nm == "diffuse_blue") ib = i;
    }
    if (ix < 0 || iy < 0 || iz < 0) { ix = 0; iy = 1; iz = 2; }
    const bool has_rgb = (ir >= 0 && ig >= 0 && ib >= 0);
    const bool rgb_is_float = has_rgb && (props[ir].type == "float" || props[ir].type == "float32" ||
                                          props[ir].type == "double" || props[ir].type == "float64");

    out.pts.reserve(n_verts);
    if (has_rgb) out.colors.reserve(n_verts);

    if (is_ascii) {
        std::vector<double> vals(props.size(), 0.0);
        for (size_t i = 0; i < n_verts && std::getline(is, line); ++i) {
            std::istringstream ss(line);
            bool ok = true;
            for (size_t k = 0; k < props.size(); ++k) {
                if (!(ss >> vals[k])) { ok = false; break; }
            }
            if (!ok) continue;
            double x = vals[ix], y = vals[iy], z = vals[iz];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            out.pts.push_back({x, y, z});
            if (has_rgb) {
                double sc = rgb_is_float ? 255.0 : 1.0;
                out.colors.push_back({clamp_u8(vals[ir] * sc), clamp_u8(vals[ig] * sc), clamp_u8(vals[ib] * sc)});
            }
        }
    } else {
        std::vector<char> rec(static_cast<size_t>(stride));
        for (size_t i = 0; i < n_verts; ++i) {
            if (!is.read(rec.data(), stride)) break;
            double x = read_ply_scalar_bin(rec.data() + props[ix].offset, props[ix].type);
            double y = read_ply_scalar_bin(rec.data() + props[iy].offset, props[iy].type);
            double z = read_ply_scalar_bin(rec.data() + props[iz].offset, props[iz].type);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            out.pts.push_back({x, y, z});
            if (has_rgb) {
                double r = read_ply_scalar_bin(rec.data() + props[ir].offset, props[ir].type);
                double g = read_ply_scalar_bin(rec.data() + props[ig].offset, props[ig].type);
                double b = read_ply_scalar_bin(rec.data() + props[ib].offset, props[ib].type);
                double sc = rgb_is_float ? 255.0 : 1.0;
                out.colors.push_back({clamp_u8(r * sc), clamp_u8(g * sc), clamp_u8(b * sc)});
            }
        }
    }
    return out.pts.size() >= 4;
}

// Clean-room ASPRS LAS 1.0 - 1.4 uncompressed reader (Formats 0-10 + optional RGB)
inline bool load_las_universal(const std::string& path, PointCloudData& out) {
    out.pts.clear();
    out.colors.clear();
    out.format = "las";
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;

    char hdr[375] = {0};
    is.read(hdr, 227);
    if (!is || std::memcmp(hdr, "LASF", 4) != 0) return false;

    const uint8_t ver_major = static_cast<uint8_t>(hdr[24]);
    const uint8_t ver_minor = static_cast<uint8_t>(hdr[25]);
    const uint16_t header_size = read_le<uint16_t>(hdr + 94);
    const uint32_t offset_to_pts = read_le<uint32_t>(hdr + 96);
    const uint8_t raw_fmt = static_cast<uint8_t>(hdr[104]);
    // Reject LAZ compressed bit (bits 6-7 set) cleanly
    if ((raw_fmt & 0xC0u) != 0) return false;
    const uint8_t fmt = raw_fmt & 0x3Fu;
    const uint16_t rec_len = read_le<uint16_t>(hdr + 105);
    uint64_t num_pts = static_cast<uint64_t>(read_le<uint32_t>(hdr + 107));

    const double sx = read_le<double>(hdr + 131);
    const double sy = read_le<double>(hdr + 139);
    const double sz = read_le<double>(hdr + 147);
    const double ox = read_le<double>(hdr + 155);
    const double oy = read_le<double>(hdr + 163);
    const double oz = read_le<double>(hdr + 171);

    if (ver_major == 1 && ver_minor >= 4 && header_size >= 375) {
        is.read(hdr + 227, 375 - 227);
        if (is) {
            uint64_t ext_n = read_le<uint64_t>(hdr + 247);
            if (ext_n > 0) num_pts = ext_n;
        }
    }
    if (num_pts < 4 || rec_len < 12) return false;

    // RGB offset inside ASPRS LAS Point Data Record Formats
    int rgb_off = -1;
    if (fmt == 2) rgb_off = 20;
    else if (fmt == 3 || fmt == 5) rgb_off = 28;
    else if (fmt == 7 || fmt == 8 || fmt == 10) rgb_off = 30;
    const bool has_rgb = (rgb_off >= 0 && rgb_off + 6 <= static_cast<int>(rec_len));

    is.seekg(static_cast<std::streamoff>(offset_to_pts), std::ios::beg);
    if (!is) return false;

    out.pts.reserve(static_cast<size_t>(num_pts));
    if (has_rgb) out.colors.reserve(static_cast<size_t>(num_pts));

    constexpr size_t CHUNK = 65536;
    std::vector<char> buf(CHUNK * rec_len);
    bool rgb_is_16bit = false;
    std::vector<std::array<uint16_t, 3>> raw_rgb;
    if (has_rgb) raw_rgb.reserve(static_cast<size_t>(num_pts));

    uint64_t remaining = num_pts;
    while (remaining > 0) {
        size_t take = static_cast<size_t>(std::min<uint64_t>(remaining, CHUNK));
        is.read(buf.data(), static_cast<std::streamsize>(take * rec_len));
        size_t got = static_cast<size_t>(is.gcount()) / rec_len;
        if (got == 0) break;
        for (size_t i = 0; i < got; ++i) {
            const char* r = buf.data() + i * rec_len;
            int32_t ix = read_le<int32_t>(r + 0);
            int32_t iy = read_le<int32_t>(r + 4);
            int32_t iz = read_le<int32_t>(r + 8);
            double x = static_cast<double>(ix) * sx + ox;
            double y = static_cast<double>(iy) * sy + oy;
            double z = static_cast<double>(iz) * sz + oz;
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            out.pts.push_back({x, y, z});
            if (has_rgb) {
                uint16_t rr = read_le<uint16_t>(r + rgb_off + 0);
                uint16_t gg = read_le<uint16_t>(r + rgb_off + 2);
                uint16_t bb = read_le<uint16_t>(r + rgb_off + 4);
                if (rr > 255 || gg > 255 || bb > 255) rgb_is_16bit = true;
                raw_rgb.push_back({rr, gg, bb});
            }
        }
        remaining -= got;
    }
    if (has_rgb && raw_rgb.size() == out.pts.size()) {
        out.colors.resize(raw_rgb.size());
        for (size_t i = 0; i < raw_rgb.size(); ++i) {
            if (rgb_is_16bit) {
                out.colors[i] = {
                    static_cast<uint8_t>(raw_rgb[i][0] >> 8),
                    static_cast<uint8_t>(raw_rgb[i][1] >> 8),
                    static_cast<uint8_t>(raw_rgb[i][2] >> 8)
                };
            } else {
                out.colors[i] = {
                    static_cast<uint8_t>(raw_rgb[i][0]),
                    static_cast<uint8_t>(raw_rgb[i][1]),
                    static_cast<uint8_t>(raw_rgb[i][2])
                };
            }
        }
    }
    return out.pts.size() >= 4;
}

inline bool load_xyz_universal(const std::string& path, PointCloudData& out) {
    out.pts.clear();
    out.colors.clear();
    out.format = "xyz";
    std::ifstream is(path);
    if (!is) return false;
    std::string line;
    std::vector<std::array<double, 3>> raw_col;
    bool col_gt1 = false;
    while (std::getline(is, line)) {
        if (line.empty() || line[0] == '#' || line[0] == '/') continue;
        std::istringstream ss(line);
        double x, y, z;
        if (!(ss >> x >> y >> z)) continue;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        out.pts.push_back({x, y, z});
        double r, g, b;
        if (ss >> r >> g >> b) {
            if (r > 1.001 || g > 1.001 || b > 1.001) col_gt1 = true;
            raw_col.push_back({r, g, b});
        }
    }
    if (raw_col.size() == out.pts.size() && !raw_col.empty()) {
        out.colors.resize(raw_col.size());
        const double sc = col_gt1 ? 1.0 : 255.0;
        for (size_t i = 0; i < raw_col.size(); ++i) {
            out.colors[i] = {clamp_u8(raw_col[i][0] * sc), clamp_u8(raw_col[i][1] * sc), clamp_u8(raw_col[i][2] * sc)};
        }
    }
    return out.pts.size() >= 4;
}

inline bool load_kitti_bin_universal(const std::string& path, PointCloudData& out) {
    out.pts.clear();
    out.colors.clear();
    out.format = "kitti_bin";
    out.is_lidar_scan = true;
    std::ifstream is(path, std::ios::binary | std::ios::ate);
    if (!is) return false;
    auto sz = is.tellg();
    if (sz < 64) return false;
    is.seekg(0, std::ios::beg);
    size_t n = static_cast<size_t>(sz) / (4 * sizeof(float));
    std::vector<float> buf(n * 4);
    if (!is.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * 4 * sizeof(float)))) return false;
    out.pts.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        double x = buf[i * 4 + 0], y = buf[i * 4 + 1], z = buf[i * 4 + 2];
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            out.pts.push_back({x, y, z});
        }
    }
    return out.pts.size() >= 4;
}

}  // namespace detail_rw

inline bool load_point_cloud_auto(const std::string& path, PointCloudData& out) {
    std::string ext = detail_rw::lower_ext(path);
    if (ext == ".las") return detail_rw::load_las_universal(path, out);
    if (ext == ".bin") return detail_rw::load_kitti_bin_universal(path, out);
    if (ext == ".xyz" || ext == ".txt" || ext == ".pts") return detail_rw::load_xyz_universal(path, out);
    return detail_rw::load_ply_universal(path, out);
}

// Robust Median / MAD Statistical Outlier Removal (SOR)
// - auto_mode=true: only activates when the cloud exhibits a genuine floating-outlier tail
//   (max_d / median_d > 8.0 and >= 0.15% of points exceed median + 4.5*MAD), leaving clean
//   synthetic/CAD/organic clouds 100% untouched (0 points removed)!
// - auto_mode=false (--sor): always removes points with mean_knn_d > median + sigma_mult*MAD.
inline void statistical_outlier_removal(std::vector<Vec3d>& pts,
                                        std::vector<std::array<uint8_t, 3>>& colors,
                                        bool auto_mode = true,
                                        double sigma_mult = 2.5,
                                        int k = 12,
                                        SorStats* stats = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    SorStats st{};
    st.input_pts = pts.size();
    const size_t N = pts.size();
    if (N < 64) {
        if (stats) *stats = st;
        return;
    }

    MortonTreecode tree;
    tree.build(pts, 16, 12);

    // Fast strided 4096-point probe in auto_mode so clean clouds exit in ~3 ms!
    if (auto_mode && N > 8192) {
        const size_t step = std::max<size_t>(1, N / 4096);
        std::vector<double> pd;
        pd.reserve(4100);
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(k) + 2);
        for (size_t i = 0; i < N; i += step) {
            tree.knn_query(tree.points[i], k + 1, nbrs);
            double s = 0.0;
            int cnt = 0;
            for (const auto& [d2, j] : nbrs) {
                if (static_cast<size_t>(j) == i) continue;
                s += std::sqrt(std::max(0.0, d2));
                ++cnt;
                if (cnt >= k) break;
            }
            pd.push_back((cnt > 0) ? (s / cnt) : 0.0);
        }
        std::vector<double> ptmp = pd;
        std::nth_element(ptmp.begin(), ptmp.begin() + static_cast<std::ptrdiff_t>(ptmp.size() / 2), ptmp.end());
        double pmed = ptmp[ptmp.size() / 2];
        double pmax = 0.0;
        for (size_t i = 0; i < pd.size(); ++i) {
            ptmp[i] = std::abs(pd[i] - pmed);
            if (pd[i] > pmax) pmax = pd[i];
        }
        std::nth_element(ptmp.begin(), ptmp.begin() + static_cast<std::ptrdiff_t>(ptmp.size() / 2), ptmp.end());
        double pmad = std::max(1.4826 * ptmp[ptmp.size() / 2], pmed * 0.05 + 1e-12);
        double pratio = (pmed > 1e-12) ? (pmax / pmed) : 0.0;
        double pth = pmed + 4.5 * pmad;
        size_t pext = 0;
        for (double d : pd) if (d > pth) ++pext;
        double pefrac = static_cast<double>(pext) / static_cast<double>(pd.size());
        if (!(pratio > 7.5 && pefrac >= 0.0015 && pefrac <= 0.28)) {
            st.median_d = pmed;
            st.mad_d = pmad;
            st.tail_ratio = pratio;
            st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (stats) *stats = st;
            return;
        }
    }

    std::vector<double> mean_d(N, 0.0);
    #pragma omp parallel
    {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(k) + 2);
        #pragma omp for schedule(dynamic, 256)
        for (int64_t ii = 0; ii < static_cast<int64_t>(N); ++ii) {
            size_t i = static_cast<size_t>(ii);
            tree.knn_query(tree.points[i], k + 1, nbrs);
            double s = 0.0;
            int cnt = 0;
            for (const auto& [d2, j] : nbrs) {
                if (static_cast<size_t>(j) == i) continue;
                s += std::sqrt(std::max(0.0, d2));
                ++cnt;
                if (cnt >= k) break;
            }
            mean_d[i] = (cnt > 0) ? (s / cnt) : 0.0;
        }
    }

    std::vector<double> tmp = mean_d;
    std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(N / 2), tmp.end());
    const double med = tmp[N / 2];
    double max_d = 0.0;
    for (size_t i = 0; i < N; ++i) {
        tmp[i] = std::abs(mean_d[i] - med);
        if (mean_d[i] > max_d) max_d = mean_d[i];
    }
    std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(N / 2), tmp.end());
    const double mad = std::max(1.4826 * tmp[N / 2], med * 0.05 + 1e-12);
    st.median_d = med;
    st.mad_d = mad;
    st.tail_ratio = (med > 1e-12) ? (max_d / med) : 0.0;

    bool do_filter = !auto_mode;
    double thresh = med + sigma_mult * mad;
    if (auto_mode) {
        // Auto-detect floating MVS / RGB-D / LiDAR outlier tails without touching clean/sparse clouds
        const double probe_th = med + 4.5 * mad;
        size_t extreme_cnt = 0;
        for (double d : mean_d) {
            if (d > probe_th) ++extreme_cnt;
        }
        double ext_frac = static_cast<double>(extreme_cnt) / static_cast<double>(N);
        if (st.tail_ratio > 8.0 && ext_frac >= 0.0015 && ext_frac <= 0.25) {
            do_filter = true;
            thresh = med + std::max(3.5, sigma_mult) * mad;
        }
    }

    if (do_filter) {
        const bool has_col = (colors.size() == N);
        std::vector<Vec3d> kept_pts;
        std::vector<std::array<uint8_t, 3>> kept_col;
        kept_pts.reserve(N);
        if (has_col) kept_col.reserve(N);
        for (size_t i = 0; i < N; ++i) {
            if (mean_d[i] <= thresh) {
                uint32_t oi = tree.orig_indices[i];
                kept_pts.push_back(pts[oi]);
                if (has_col) kept_col.push_back(colors[oi]);
            }
        }
        if (kept_pts.size() >= N / 2 && kept_pts.size() < N) {
            st.triggered = true;
            st.removed_pts = N - kept_pts.size();
            pts.swap(kept_pts);
            if (has_col) colors.swap(kept_col);
        }
    }
    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats) *stats = st;
}

// Fast IDW k-NN vertex RGB color transfer (in world space, zero overhead on uncolored clouds)
inline void transfer_vertex_colors(TriMesh& mesh,
                                   const std::vector<Vec3d>& raw_pts,
                                   const std::vector<std::array<uint8_t, 3>>& raw_colors,
                                   int k = 3) {
    if (mesh.verts.empty() || raw_pts.empty() || raw_colors.size() != raw_pts.size()) return;
    MortonTreecode ctree;
    ctree.build(raw_pts, 16, 12);
    const size_t nv = mesh.verts.size();
    mesh.vert_colors.resize(nv);

    #pragma omp parallel
    {
        std::vector<std::pair<double, int32_t>> nbrs;
        nbrs.reserve(static_cast<size_t>(k) + 1);
        #pragma omp for schedule(dynamic, 256)
        for (int64_t vi = 0; vi < static_cast<int64_t>(nv); ++vi) {
            size_t i = static_cast<size_t>(vi);
            ctree.knn_query(mesh.verts[i], k, nbrs);
            if (nbrs.empty()) {
                mesh.vert_colors[i] = {180, 180, 180};
                continue;
            }
            double wr = 0.0, wg = 0.0, wb = 0.0, ws = 0.0;
            for (const auto& [d2, idx] : nbrs) {
                double w = 1.0 / (d2 + 1e-12);
                const auto& c = raw_colors[ctree.orig_indices[static_cast<size_t>(idx)]];
                wr += w * c[0];
                wg += w * c[1];
                wb += w * c[2];
                ws += w;
            }
            mesh.vert_colors[i] = {
                detail_rw::clamp_u8(wr / ws),
                detail_rw::clamp_u8(wg / ws),
                detail_rw::clamp_u8(wb / ws)
            };
        }
    }
}

// Automatic Open-Surface Balloon Cap Detector (--auto-open):
// Detects whether a closed GWN reconstruction contains a large contiguous unsupported
// balloon cap (>= 4% total area AND largest unsupported component >= 3% area & >= 64 tris).
// Distinguishes genuine open scans (partial laser scans, indoor rooms, RGB-D views)
// from closed sparse/noisy objects!
inline bool detect_open_surface_balloon(const TriMesh& closed_mesh,
                                        const MortonTreecode& tree,
                                        double max_support_dist,
                                        AutoOpenStats* stats = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    AutoOpenStats st{};
    const size_t nv = closed_mesh.verts.size();
    const size_t nt = closed_mesh.tris.size();
    if (nv == 0 || nt < 128 || tree.points.empty()) {
        if (stats) *stats = st;
        return false;
    }

    const double max_d2 = max_support_dist * max_support_dist;
    // Fast vertex-first support check (2x fewer k-NN queries than checking every triangle centroid!)
    std::vector<uint8_t> v_unsupp(nv, 0);
    #pragma omp parallel
    {
        std::vector<std::pair<double, int32_t>> nbr;
        nbr.reserve(2);
        #pragma omp for schedule(dynamic, 512)
        for (int64_t vi = 0; vi < static_cast<int64_t>(nv); ++vi) {
            tree.knn_query(closed_mesh.verts[static_cast<size_t>(vi)], 1, nbr);
            if (!nbr.empty() && nbr[0].first > max_d2) {
                v_unsupp[static_cast<size_t>(vi)] = 1;
            }
        }
    }

    std::vector<uint8_t> unsupp(nt, 0);
    std::vector<double> tri_area(nt, 0.0);
    double total_area = 0.0;
    double unsupp_area = 0.0;

    #pragma omp parallel for reduction(+:total_area, unsupp_area) schedule(static)
    for (int64_t ti = 0; ti < static_cast<int64_t>(nt); ++ti) {
        const auto& t = closed_mesh.tris[static_cast<size_t>(ti)];
        const Vec3d& a = closed_mesh.verts[t[0]];
        const Vec3d& b = closed_mesh.verts[t[1]];
        const Vec3d& c = closed_mesh.verts[t[2]];
        double ar = 0.5 * norm(cross(b - a, c - a));
        tri_area[static_cast<size_t>(ti)] = ar;
        total_area += ar;
        if (v_unsupp[t[0]] && v_unsupp[t[1]] && v_unsupp[t[2]]) {
            unsupp[static_cast<size_t>(ti)] = 1;
            unsupp_area += ar;
        }
    }

    st.unsupported_area_frac = (total_area > 1e-12) ? (unsupp_area / total_area) : 0.0;
    if (st.unsupported_area_frac >= 0.04) {
        // Connected components over unsupported triangles via vertex Union-Find
        std::vector<uint32_t> parent(nv);
        for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
        auto find_r = [&](uint32_t x) -> uint32_t {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        auto unite = [&](uint32_t a, uint32_t b) {
            a = find_r(a); b = find_r(b);
            if (a != b) parent[b] = a;
        };
        for (size_t ti = 0; ti < nt; ++ti) {
            if (!unsupp[ti]) continue;
            const auto& t = closed_mesh.tris[ti];
            unite(t[0], t[1]);
            unite(t[1], t[2]);
        }
        std::vector<double> comp_a(nv, 0.0);
        std::vector<size_t> comp_c(nv, 0);
        double best_a = 0.0;
        size_t best_c = 0;
        for (size_t ti = 0; ti < nt; ++ti) {
            if (!unsupp[ti]) continue;
            uint32_t r = find_r(closed_mesh.tris[ti][0]);
            comp_a[r] += tri_area[ti];
            ++comp_c[r];
            if (comp_a[r] > best_a) { best_a = comp_a[r]; best_c = comp_c[r]; }
        }
        st.largest_comp_area_frac = (total_area > 1e-12) ? (best_a / total_area) : 0.0;
        st.largest_comp_tris = best_c;
        st.detected_open = (st.largest_comp_area_frac >= 0.03 && best_c >= 64);
    }

    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats) *stats = st;
    return st.detected_open;
}

}  // namespace p2m
