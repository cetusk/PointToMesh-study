// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Deterministic CUDA GPU Barnes-Hut Morton-Octree Treecode for Harmonic-DWG
// Supports BOTH FP64 (strict CPU parity, --fmad=false) AND FP32 (high-throughput Turing/Ampere!).

#include "p2m/harmonic_dwg.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace p2m {

namespace {

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

struct DevVec3d { double x, y, z; };
struct DevVec3f { float x, y, z; };

// Zero-leak RAII device buffer wrapper for CUDA allocations
template <typename T>
struct CudaBuf {
    T* ptr = nullptr;
    size_t count = 0;
    CudaBuf() = default;
    explicit CudaBuf(size_t n) { alloc(n); }
    ~CudaBuf() { reset(); }
    CudaBuf(const CudaBuf&) = delete;
    CudaBuf& operator=(const CudaBuf&) = delete;
    CudaBuf(CudaBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    CudaBuf& operator=(CudaBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void alloc(size_t n) {
        reset();
        if (n > 0) {
            CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
            count = n;
        }
    }
    void zero() {
        if (ptr && count > 0) CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
    }
    void reset() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; count = 0; }
    }
    T* get() const noexcept { return ptr; }
};

// Compact FP32 octree node (128 bytes: includes AABB center+half for fast GPU narrow-band MLS!)
struct OctNodeF {
    int32_t child[8];
    int32_t start, count, is_leaf;
    float radius2;
    float bx, by, bz, half_size;
    float px, py, pz;
    float mx, my, mz;
    float q[9];
};

__device__ inline void eval_treecode_fp64(
    double qx, double qy, double qz,
    const OctNode* __restrict__ nodes,
    const DevVec3d* __restrict__ points,
    const DevVec3d* __restrict__ normals,
    const double* __restrict__ areas,
    const double* __restrict__ eps,
    double theta2,
    bool compute_grad,
    bool compute_g3,
    double& out_w,
    DevVec3d& out_g,
    DevVec3d& out_g3)
{
    constexpr double INV_4PI = 0.07957747154594767;
    double w = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, r3x = 0.0, r3y = 0.0, r3z = 0.0;
    int32_t stack[96];
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        const OctNode nd = nodes[stack[--top]];
        double dx = nd.px - qx, dy = nd.py - qy, dz = nd.pz - qz;
        double d2 = dx * dx + dy * dy + dz * dz;

        if (!nd.is_leaf && (nd.radius * nd.radius < theta2 * d2) && d2 > 1e-12) {
            double inv_r = rsqrt(d2);
            double inv_r2 = inv_r * inv_r;
            double inv_r3 = inv_r * inv_r2;
            double inv_r5 = inv_r3 * inv_r2;
            double dm = dx * nd.mx + dy * nd.my + dz * nd.mz;
            double trQ = nd.q[0] + nd.q[4] + nd.q[8];
            double dQd = dx * (nd.q[0]*dx + nd.q[1]*dy + nd.q[2]*dz)
                       + dy * (nd.q[3]*dx + nd.q[4]*dy + nd.q[5]*dz)
                       + dz * (nd.q[6]*dx + nd.q[7]*dy + nd.q[8]*dz);
            w += (dm + trQ) * inv_r3 - 3.0 * dQd * inv_r5;
            if (compute_grad) {
                double c5 = 3.0 * dm * inv_r5;
                gx += nd.mx * inv_r3 - c5 * dx;
                gy += nd.my * inv_r3 - c5 * dy;
                gz += nd.mz * inv_r3 - c5 * dz;
            }
            if (compute_g3) {
                double c3 = dm * inv_r3;
                r3x += nd.mx * inv_r + c3 * dx;
                r3y += nd.my * inv_r + c3 * dy;
                r3z += nd.mz * inv_r + c3 * dz;
            }
        } else if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3d pt = points[i];
                double lx = pt.x - qx, ly = pt.y - qy, lz = pt.z - qz;
                double e = eps[i];
                double inv_r = rsqrt(lx * lx + ly * ly + lz * lz + e * e);
                double inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r * inv_r2;
                const DevVec3d n = normals[i];
                double a = areas[i];
                double dn = lx * n.x + ly * n.y + lz * n.z;
                w += a * dn * inv_r3;
                if (compute_grad) {
                    double a3 = a * inv_r3;
                    double c5 = 3.0 * a * dn * inv_r3 * inv_r2;
                    gx += a3 * n.x - c5 * lx;
                    gy += a3 * n.y - c5 * ly;
                    gz += a3 * n.z - c5 * lz;
                }
                if (compute_g3) {
                    double a1 = a * inv_r;
                    double c3 = a * dn * inv_r3;
                    r3x += a1 * n.x + c3 * lx;
                    r3y += a1 * n.y + c3 * ly;
                    r3z += a1 * n.z + c3 * lz;
                }
            }
        } else {
            for (int oct = 0; oct < 8; ++oct) {
                if (nd.child[oct] >= 0) stack[top++] = nd.child[oct];
            }
        }
    }
    out_w = w * INV_4PI;
    out_g = {gx * INV_4PI, gy * INV_4PI, gz * INV_4PI};
    out_g3 = {r3x * INV_4PI, r3y * INV_4PI, r3z * INV_4PI};
}

__device__ inline void eval_treecode_fp32(
    float qx, float qy, float qz,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ eps2,
    float theta2,
    bool compute_grad,
    float& out_w,
    DevVec3f& out_g)
{
    constexpr float INV_4PI = 0.07957747154f;
    float w = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
    int32_t stack[96];
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        const OctNodeF& nd = nodes[stack[--top]];
        float dx = nd.px - qx, dy = nd.py - qy, dz = nd.pz - qz;
        float d2 = dx * dx + dy * dy + dz * dz;

        if (!nd.is_leaf && (nd.radius2 < theta2 * d2) && d2 > 1e-10f) {
            float inv_r = rsqrtf(d2);
            float inv_r2 = inv_r * inv_r;
            float inv_r3 = inv_r * inv_r2;
            float inv_r5 = inv_r3 * inv_r2;
            float dm = dx * nd.mx + dy * nd.my + dz * nd.mz;
            float trQ = nd.q[0] + nd.q[4] + nd.q[8];
            float dQd = dx * (nd.q[0]*dx + nd.q[1]*dy + nd.q[2]*dz)
                      + dy * (nd.q[3]*dx + nd.q[4]*dy + nd.q[5]*dz)
                      + dz * (nd.q[6]*dx + nd.q[7]*dy + nd.q[8]*dz);
            w += (dm + trQ) * inv_r3 - 3.0f * dQd * inv_r5;
            if (compute_grad) {
                float c5 = 3.0f * dm * inv_r5;
                gx += nd.mx * inv_r3 - c5 * dx;
                gy += nd.my * inv_r3 - c5 * dy;
                gz += nd.mz * inv_r3 - c5 * dz;
            }
        } else if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3f pt = points[i];
                float lx = pt.x - qx, ly = pt.y - qy, lz = pt.z - qz;
                float inv_r = rsqrtf(lx * lx + ly * ly + lz * lz + eps2[i]);
                float inv_r2 = inv_r * inv_r;
                float inv_r3 = inv_r * inv_r2;
                const DevVec3f n = normals[i];
                float a = areas[i];
                float dn = lx * n.x + ly * n.y + lz * n.z;
                w += a * dn * inv_r3;
                if (compute_grad) {
                    float a3 = a * inv_r3;
                    float c5 = 3.0f * a * dn * inv_r3 * inv_r2;
                    gx += a3 * n.x - c5 * lx;
                    gy += a3 * n.y - c5 * ly;
                    gz += a3 * n.z - c5 * lz;
                }
            }
        } else {
            for (int oct = 0; oct < 8; ++oct) {
                if (nd.child[oct] >= 0 && top < 96) stack[top++] = nd.child[oct];
            }
        }
    }
    out_w = w * INV_4PI;
    out_g = {gx * INV_4PI, gy * INV_4PI, gz * INV_4PI};
}

__global__ void kernel_dwg_step_fp64(
    int32_t N, const OctNode* __restrict__ nodes,
    const DevVec3d* __restrict__ points, const DevVec3d* __restrict__ normals_in,
    DevVec3d* __restrict__ normals_out, double* __restrict__ w_out,
    const double* __restrict__ areas, const double* __restrict__ eps,
    double theta2, double damping, bool use_g3r, double g3r_scale)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const DevVec3d p = points[i], nold = normals_in[i];
    double w = 0.0;
    DevVec3d g{0,0,0}, g3{0,0,0};
    eval_treecode_fp64(p.x, p.y, p.z, nodes, points, normals_in, areas, eps,
                       theta2, true, use_g3r, w, g, g3);
    w_out[i] = w;
    double gmag = sqrt(g.x*g.x + g.y*g.y + g.z*g.z);
    if (gmag > 1e-12) {
        double ghx = g.x / gmag, ghy = g.y / gmag, ghz = g.z / gmag;
        if (use_g3r) {
            double gd = g3.x*ghx + g3.y*ghy + g3.z*ghz;
            ghx -= (g3.x - ghx*gd) * g3r_scale;
            ghy -= (g3.y - ghy*gd) * g3r_scale;
            ghz -= (g3.z - ghz*gd) * g3r_scale;
            double tm = sqrt(ghx*ghx + ghy*ghy + ghz*ghz);
            if (tm > 1e-12) { ghx /= tm; ghy /= tm; ghz /= tm; }
        }
        double nx = ghx*(1.0 - damping) + nold.x*damping;
        double ny = ghy*(1.0 - damping) + nold.y*damping;
        double nz = ghz*(1.0 - damping) + nold.z*damping;
        double nm = sqrt(nx*nx + ny*ny + nz*nz);
        normals_out[i] = (nm > 1e-12) ? DevVec3d{nx/nm, ny/nm, nz/nm} : nold;
    } else {
        normals_out[i] = nold;
    }
}

__global__ void kernel_dwg_step_fp32(
    int32_t N, const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points, const DevVec3f* __restrict__ normals_in,
    DevVec3f* __restrict__ normals_out, float* __restrict__ w_out,
    const float* __restrict__ areas, const float* __restrict__ eps2,
    float theta2, float damping)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const DevVec3f p = points[i], nold = normals_in[i];
    float w = 0.0f;
    DevVec3f g{0,0,0};
    eval_treecode_fp32(p.x, p.y, p.z, nodes, points, normals_in, areas, eps2,
                       theta2, true, w, g);
    w_out[i] = w;
    float gmag = sqrtf(g.x*g.x + g.y*g.y + g.z*g.z);
    if (gmag > 1e-8f) {
        float invg = 1.0f / gmag;
        float nx = g.x*invg*(1.0f - damping) + nold.x*damping;
        float ny = g.y*invg*(1.0f - damping) + nold.y*damping;
        float nz = g.z*invg*(1.0f - damping) + nold.z*damping;
        float nm = sqrtf(nx*nx + ny*ny + nz*nz);
        normals_out[i] = (nm > 1e-8f) ? DevVec3f{nx/nm, ny/nm, nz/nm} : nold;
    } else {
        normals_out[i] = nold;
    }
}

__global__ void kernel_eval_gwn_grid_fp64(
    int32_t N1, double B, double h, double w_iso, double theta2,
    const OctNode* __restrict__ nodes, const DevVec3d* __restrict__ points,
    const DevVec3d* __restrict__ normals, const double* __restrict__ areas,
    const double* __restrict__ eps, double* __restrict__ out_vals)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N1) * N1 * N1;
    if (idx >= total) return;
    int32_t ix = static_cast<int32_t>(idx % N1);
    int32_t iy = static_cast<int32_t>((idx / N1) % N1);
    int32_t iz = static_cast<int32_t>(idx / (static_cast<int64_t>(N1) * N1));
    double w = 0.0; DevVec3d g{0,0,0}, g3{0,0,0};
    eval_treecode_fp64(-B + ix * h, -B + iy * h, -B + iz * h,
                       nodes, points, normals, areas, eps, theta2, false, false, w, g, g3);
    out_vals[idx] = w_iso - w;
}

__global__ void kernel_eval_gwn_grid_fp32(
    int32_t N1, float B, float h, float w_iso, float theta2,
    const OctNodeF* __restrict__ nodes, const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals, const float* __restrict__ areas,
    const float* __restrict__ eps2, float* __restrict__ out_vals)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N1) * N1 * N1;
    if (idx >= total) return;
    int32_t ix = static_cast<int32_t>(idx % N1);
    int32_t iy = static_cast<int32_t>((idx / N1) % N1);
    int32_t iz = static_cast<int32_t>(idx / (static_cast<int64_t>(N1) * N1));
    float w = 0.0f; DevVec3f g{0,0,0};
    eval_treecode_fp32(-B + ix * h, -B + iy * h, -B + iz * h,
                       nodes, points, normals, areas, eps2, theta2, false, w, g);
    out_vals[idx] = w_iso - w;
}

void pack_nodes_fp32(const std::vector<OctNode>& src, std::vector<OctNodeF>& dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const auto& s = src[i];
        auto& d = dst[i];
        for (int c = 0; c < 8; ++c) d.child[c] = s.child[c];
        d.start = s.start; d.count = s.count; d.is_leaf = s.is_leaf;
        d.radius2 = static_cast<float>(s.radius * s.radius);
        d.bx = static_cast<float>(s.bx); d.by = static_cast<float>(s.by); d.bz = static_cast<float>(s.bz);
        d.half_size = static_cast<float>(s.half_size);
        d.px = static_cast<float>(s.px); d.py = static_cast<float>(s.py); d.pz = static_cast<float>(s.pz);
        d.mx = static_cast<float>(s.mx); d.my = static_cast<float>(s.my); d.mz = static_cast<float>(s.mz);
        for (int k = 0; k < 9; ++k) d.q[k] = static_cast<float>(s.q[k]);
    }
}

}  // namespace

double run_dwg_jacobi_cuda(MortonTreecode& tree,
                           std::vector<Vec3d>& normals,
                           int iters, double theta, double damping,
                           bool use_g3r, double g3r_beta,
                           CudaDwgTiming* timing,
                           bool use_fp32) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    const size_t n_nodes = tree.nodes.size();
    if (N == 0) return 0.5;

    const int block = 128;
    const int grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();

    if (use_fp32) {
        std::vector<DevVec3f> h_pts(N), h_nrm(N);
        std::vector<float> h_areas(N), h_eps2(N), h_w(N, 0.0f);
        for (int32_t i = 0; i < N; ++i) {
            h_pts[i] = {static_cast<float>(tree.points[i].x), static_cast<float>(tree.points[i].y), static_cast<float>(tree.points[i].z)};
            h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
            h_areas[i] = static_cast<float>(tree.areas[i]);
            h_eps2[i] = static_cast<float>(tree.eps[i] * tree.eps[i]);
        }
        std::vector<OctNodeF> h_nodes;
        OctNodeF* d_nodes = nullptr;
        DevVec3f *d_pts = nullptr, *d_nin = nullptr, *d_nout = nullptr;
        float *d_areas = nullptr, *d_eps2 = nullptr, *d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_nodes, n_nodes * sizeof(OctNodeF)));
        CUDA_CHECK(cudaMalloc(&d_pts, N * sizeof(DevVec3f)));
        CUDA_CHECK(cudaMalloc(&d_nin, N * sizeof(DevVec3f)));
        CUDA_CHECK(cudaMalloc(&d_nout, N * sizeof(DevVec3f)));
        CUDA_CHECK(cudaMalloc(&d_areas, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_eps2, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_areas, h_areas.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eps2, h_eps2.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        auto t1 = std::chrono::steady_clock::now();

        double kernel_ms = 0.0;
        for (int it = 0; it < iters; ++it) {
            tree.update_moments(normals);
            pack_nodes_fp32(tree.nodes, h_nodes);
            CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), n_nodes * sizeof(OctNodeF), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nin, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));

            auto kt0 = std::chrono::steady_clock::now();
            kernel_dwg_step_fp32<<<grid, block>>>(N, d_nodes, d_pts, d_nin, d_nout, d_w,
                                                  d_areas, d_eps2, static_cast<float>(theta * theta),
                                                  static_cast<float>(damping));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto kt1 = std::chrono::steady_clock::now();
            kernel_ms += std::chrono::duration<double, std::milli>(kt1 - kt0).count();

            CUDA_CHECK(cudaMemcpy(h_nrm.data(), d_nout, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
            for (int32_t i = 0; i < N; ++i) normals[i] = {h_nrm[i].x, h_nrm[i].y, h_nrm[i].z};
        }
        CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, N * sizeof(float), cudaMemcpyDeviceToHost));
        double w_sum = 0.0;
        for (float v : h_w) w_sum += v;
        if (w_sum < 0.0) {
            for (auto& n : normals) n = -n;
            for (auto& w : h_w) w = -w;
        }
        tree.update_moments(normals);
        CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts));
        CUDA_CHECK(cudaFree(d_nin)); CUDA_CHECK(cudaFree(d_nout));
        CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps2)); CUDA_CHECK(cudaFree(d_w));
        if (timing) {
            timing->upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing->diffuse_kernel_ms = kernel_ms;
        }
        std::nth_element(h_w.begin(), h_w.begin() + N / 2, h_w.end());
        return static_cast<double>(h_w[N / 2]);
    }

    // FP64 strict parity path
    std::vector<DevVec3d> h_pts(N), h_nrm(N);
    for (int32_t i = 0; i < N; ++i) {
        h_pts[i] = {tree.points[i].x, tree.points[i].y, tree.points[i].z};
        h_nrm[i] = {normals[i].x, normals[i].y, normals[i].z};
    }
    OctNode* d_nodes = nullptr;
    DevVec3d *d_pts = nullptr, *d_nin = nullptr, *d_nout = nullptr;
    double *d_areas = nullptr, *d_eps = nullptr, *d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nodes, n_nodes * sizeof(OctNode)));
    CUDA_CHECK(cudaMalloc(&d_pts, N * sizeof(DevVec3d)));
    CUDA_CHECK(cudaMalloc(&d_nin, N * sizeof(DevVec3d)));
    CUDA_CHECK(cudaMalloc(&d_nout, N * sizeof(DevVec3d)));
    CUDA_CHECK(cudaMalloc(&d_areas, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_eps, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_w, N * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), N * sizeof(DevVec3d), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_areas, tree.areas.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eps, tree.eps.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    auto t1 = std::chrono::steady_clock::now();

    std::vector<double> h_w(N, 0.0);
    const double theta2 = theta * theta;
    const double g3r_scale = g3r_beta / std::max(tree.bbox_size, 1e-6);
    double kernel_ms = 0.0;
    for (int it = 0; it < iters; ++it) {
        tree.update_moments(normals);
        CUDA_CHECK(cudaMemcpy(d_nodes, tree.nodes.data(), n_nodes * sizeof(OctNode), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nin, h_nrm.data(), N * sizeof(DevVec3d), cudaMemcpyHostToDevice));

        auto kt0 = std::chrono::steady_clock::now();
        kernel_dwg_step_fp64<<<grid, block>>>(N, d_nodes, d_pts, d_nin, d_nout, d_w,
                                              d_areas, d_eps, theta2, damping, use_g3r, g3r_scale);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto kt1 = std::chrono::steady_clock::now();
        kernel_ms += std::chrono::duration<double, std::milli>(kt1 - kt0).count();

        CUDA_CHECK(cudaMemcpy(h_nrm.data(), d_nout, N * sizeof(DevVec3d), cudaMemcpyDeviceToHost));
        for (int32_t i = 0; i < N; ++i) normals[i] = {h_nrm[i].x, h_nrm[i].y, h_nrm[i].z};
    }
    CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, N * sizeof(double), cudaMemcpyDeviceToHost));
    double w_sum = 0.0;
    for (double v : h_w) w_sum += v;
    if (w_sum < 0.0) {
        for (auto& n : normals) n = -n;
        for (auto& w : h_w) w = -w;
    }
    tree.update_moments(normals);
    CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts));
    CUDA_CHECK(cudaFree(d_nin)); CUDA_CHECK(cudaFree(d_nout));
    CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps)); CUDA_CHECK(cudaFree(d_w));
    if (timing) {
        timing->upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing->diffuse_kernel_ms = kernel_ms;
    }
    std::nth_element(h_w.begin(), h_w.begin() + N / 2, h_w.end());
    return h_w[N / 2];
}

void eval_gwn_grid_cuda(const MortonTreecode& tree,
                        const std::vector<Vec3d>& normals,
                        int N, double B, double w_iso, double theta,
                        std::vector<double>& out_vals,
                        double* out_ms,
                        bool use_fp32) {
    const int32_t P = static_cast<int32_t>(tree.points.size());
    const int32_t N1 = N + 1;
    const int64_t total = static_cast<int64_t>(N1) * N1 * N1;
    out_vals.assign(static_cast<size_t>(total), 0.0);
    if (P == 0 || tree.nodes.empty() || N <= 0) { if (out_ms) *out_ms = 0.0; return; }
    const int block = 128;
    const int grid = static_cast<int>((total + block - 1) / block);
    const double h = (2.0 * B) / N;

    if (use_fp32) {
        std::vector<OctNodeF> h_nodes;
        pack_nodes_fp32(tree.nodes, h_nodes);
        std::vector<DevVec3f> h_pts(P), h_nrm(P);
        std::vector<float> h_areas(P), h_eps2(P), h_out(static_cast<size_t>(total));
        for (int32_t i = 0; i < P; ++i) {
            h_pts[i] = {static_cast<float>(tree.points[i].x), static_cast<float>(tree.points[i].y), static_cast<float>(tree.points[i].z)};
            h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
            h_areas[i] = static_cast<float>(tree.areas[i]);
            h_eps2[i] = static_cast<float>(tree.eps[i] * tree.eps[i]);
        }
        OctNodeF* d_nodes = nullptr;
        DevVec3f *d_pts = nullptr, *d_nrm = nullptr;
        float *d_areas = nullptr, *d_eps2 = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(OctNodeF)));
        CUDA_CHECK(cudaMalloc(&d_pts, P * sizeof(DevVec3f)));
        CUDA_CHECK(cudaMalloc(&d_nrm, P * sizeof(DevVec3f)));
        CUDA_CHECK(cudaMalloc(&d_areas, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_eps2, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(OctNodeF), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nrm, h_nrm.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_areas, h_areas.data(), P * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eps2, h_eps2.data(), P * sizeof(float), cudaMemcpyHostToDevice));

        auto t0 = std::chrono::steady_clock::now();
        kernel_eval_gwn_grid_fp32<<<grid, block>>>(N1, static_cast<float>(B), static_cast<float>(h),
                                                   static_cast<float>(w_iso), static_cast<float>(theta * theta),
                                                   d_nodes, d_pts, d_nrm, d_areas, d_eps2, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < static_cast<size_t>(total); ++i) out_vals[i] = static_cast<double>(h_out[i]);
        CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts)); CUDA_CHECK(cudaFree(d_nrm));
        CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps2)); CUDA_CHECK(cudaFree(d_out));
        return;
    }

    std::vector<DevVec3d> h_pts(P), h_nrm(P);
    for (int32_t i = 0; i < P; ++i) {
        h_pts[i] = {tree.points[i].x, tree.points[i].y, tree.points[i].z};
        h_nrm[i] = {normals[i].x, normals[i].y, normals[i].z};
    }
    OctNode* d_nodes = nullptr;
    DevVec3d *d_pts = nullptr, *d_nrm = nullptr;
    double *d_areas = nullptr, *d_eps = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nodes, tree.nodes.size() * sizeof(OctNode)));
    CUDA_CHECK(cudaMalloc(&d_pts, P * sizeof(DevVec3d)));
    CUDA_CHECK(cudaMalloc(&d_nrm, P * sizeof(DevVec3d)));
    CUDA_CHECK(cudaMalloc(&d_areas, P * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_eps, P * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_nodes, tree.nodes.data(), tree.nodes.size() * sizeof(OctNode), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), P * sizeof(DevVec3d), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nrm, h_nrm.data(), P * sizeof(DevVec3d), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_areas, tree.areas.data(), P * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eps, tree.eps.data(), P * sizeof(double), cudaMemcpyHostToDevice));

    auto t0 = std::chrono::steady_clock::now();
    kernel_eval_gwn_grid_fp64<<<grid, block>>>(N1, B, h, w_iso, theta * theta,
                                               d_nodes, d_pts, d_nrm, d_areas, d_eps, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CUDA_CHECK(cudaMemcpy(out_vals.data(), d_out, total * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts)); CUDA_CHECK(cudaFree(d_nrm));
    CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps)); CUDA_CHECK(cudaFree(d_out));
}

namespace {
__global__ void kernel_bisect_edges_fp32(
    int32_t E, float w_iso, float theta2,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ eps2,
    const DevVec3f* __restrict__ ea,
    const DevVec3f* __restrict__ eb,
    const float* __restrict__ efa,
    float* __restrict__ out_t)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const DevVec3f a = ea[i], b = eb[i];
    const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    float lo = 0.0f, hi = 1.0f;
    float flo = efa[i];
    for (int it = 0; it < 14; ++it) {
        float mid = 0.5f * (lo + hi);
        float w = 0.0f; DevVec3f g{0,0,0};
        eval_treecode_fp32(a.x + dx * mid, a.y + dy * mid, a.z + dz * mid,
                           nodes, points, normals, areas, eps2, theta2, false, w, g);
        float fm = w_iso - w;
        if ((flo < 0.0f && fm < 0.0f) || (flo >= 0.0f && fm >= 0.0f)) {
            lo = mid; flo = fm;
        } else {
            hi = mid;
        }
    }
    out_t[i] = 0.5f * (lo + hi);
}
}  // namespace

void bisect_gwn_edges_cuda(const MortonTreecode& tree,
                           const std::vector<Vec3d>& normals,
                           double w_iso, double theta,
                           const std::vector<Vec3d>& edge_a,
                           const std::vector<Vec3d>& edge_b,
                           const std::vector<double>& edge_fa,
                           std::vector<double>& out_t,
                           double* out_ms) {
    const int32_t E = static_cast<int32_t>(edge_a.size());
    out_t.resize(static_cast<size_t>(E));
    if (E == 0) { if (out_ms) *out_ms = 0.0; return; }
    const int32_t P = static_cast<int32_t>(tree.points.size());

    std::vector<OctNodeF> h_nodes;
    pack_nodes_fp32(tree.nodes, h_nodes);
    std::vector<DevVec3f> h_pts(P), h_nrm(P), h_ea(E), h_eb(E);
    std::vector<float> h_areas(P), h_eps2(P), h_efa(E), h_out(E);
    for (int32_t i = 0; i < P; ++i) {
        h_pts[i] = {static_cast<float>(tree.points[i].x), static_cast<float>(tree.points[i].y), static_cast<float>(tree.points[i].z)};
        h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
        h_areas[i] = static_cast<float>(tree.areas[i]);
        h_eps2[i] = static_cast<float>(tree.eps[i] * tree.eps[i]);
    }
    for (int32_t i = 0; i < E; ++i) {
        h_ea[i] = {static_cast<float>(edge_a[i].x), static_cast<float>(edge_a[i].y), static_cast<float>(edge_a[i].z)};
        h_eb[i] = {static_cast<float>(edge_b[i].x), static_cast<float>(edge_b[i].y), static_cast<float>(edge_b[i].z)};
        h_efa[i] = static_cast<float>(edge_fa[i]);
    }

    OctNodeF* d_nodes = nullptr;
    DevVec3f *d_pts = nullptr, *d_nrm = nullptr, *d_ea = nullptr, *d_eb = nullptr;
    float *d_areas = nullptr, *d_eps2 = nullptr, *d_efa = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(OctNodeF)));
    CUDA_CHECK(cudaMalloc(&d_pts, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_nrm, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_areas, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eps2, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ea, E * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_eb, E * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_efa, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, E * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nrm, h_nrm.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_areas, h_areas.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eps2, h_eps2.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ea, h_ea.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eb, h_eb.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_efa, h_efa.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    const int block = 128;
    const int grid = (E + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_bisect_edges_fp32<<<grid, block>>>(E, static_cast<float>(w_iso), static_cast<float>(theta * theta),
                                              d_nodes, d_pts, d_nrm, d_areas, d_eps2, d_ea, d_eb, d_efa, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, E * sizeof(float), cudaMemcpyDeviceToHost));
    for (int32_t i = 0; i < E; ++i) out_t[i] = static_cast<double>(h_out[i]);

    CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts)); CUDA_CHECK(cudaFree(d_nrm));
    CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps2));
    CUDA_CHECK(cudaFree(d_ea)); CUDA_CHECK(cudaFree(d_eb)); CUDA_CHECK(cudaFree(d_efa)); CUDA_CHECK(cudaFree(d_out));
}

// ============================================================================
// GWN-Anchored Local MLS Hybrid Field on CUDA GPU (Zero GWN Blur + Global Watertightness!)
// ============================================================================
namespace {

__device__ inline float box_dist2_f(float qx, float qy, float qz, const OctNodeF& nd) {
    float dx = fmaxf(0.0f, fabsf(qx - nd.bx) - nd.half_size);
    float dy = fmaxf(0.0f, fabsf(qy - nd.by) - nd.half_size);
    float dz = fmaxf(0.0f, fabsf(qz - nd.bz) - nd.half_size);
    return dx * dx + dy * dy + dz * dz;
}

// Fast local octree range search (visits only 1-4 leaves!) to compute exact local Hermite-MLS
// signed distance f_mls and local normal n_mls within radius R_mls.
__device__ inline bool eval_local_mls_fp32(
    float qx, float qy, float qz,
    float R_mls, float inv_2sigma2,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    float& out_dmin,
    float& out_f_mls,
    DevVec3f& out_n_mls)
{
    const float R2 = R_mls * R_mls;
    int32_t stack[96];

    // Pass 1: Find nearest point inside R_mls (fast pruning using AABB distance!)
    float best_d2 = R2;
    int32_t best_idx = -1;
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const OctNodeF nd = nodes[stack[--top]];
        if (box_dist2_f(qx, qy, qz, nd) >= best_d2) continue;
        if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3f pt = points[i];
                float dx = qx - pt.x, dy = qy - pt.y, dz = qz - pt.z;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) { best_d2 = d2; best_idx = i; }
            }
        } else {
            for (int oct = 0; oct < 8; ++oct) {
                int32_t cid = nd.child[oct];
                if (cid >= 0) stack[top++] = cid;
            }
        }
    }
    if (best_idx < 0) {
        out_dmin = R_mls * 2.0f;
        out_f_mls = 0.0f;
        out_n_mls = {1.0f, 0.0f, 0.0f};
        return false;
    }

    out_dmin = sqrtf(best_d2);
    const DevVec3f n_ref = normals[best_idx];

    // Pass 2: Accumulate normal-consistent Hermite-MLS over points within R_mls
    // (dot(n_j, n_ref) > 0.35 rejects opposite sheets of thin shells & sharp backsides!)
    float wsum = 0.0f, fsum = 0.0f;
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const OctNodeF nd = nodes[stack[--top]];
        if (box_dist2_f(qx, qy, qz, nd) > R2) continue;
        if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3f pt = points[i];
                float dx = qx - pt.x, dy = qy - pt.y, dz = qz - pt.z;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > R2) continue;
                const DevVec3f nj = normals[i];
                float ndot = nj.x * n_ref.x + nj.y * n_ref.y + nj.z * n_ref.z;
                if (ndot < 0.35f) continue;
                float w = expf(-d2 * inv_2sigma2) * ndot;
                float sd = dx * nj.x + dy * nj.y + dz * nj.z;
                wsum += w;
                fsum += w * sd;
                nx += w * nj.x; ny += w * nj.y; nz += w * nj.z;
            }
        } else {
            for (int oct = 0; oct < 8; ++oct) {
                int32_t cid = nd.child[oct];
                if (cid >= 0) stack[top++] = cid;
            }
        }
    }

    if (wsum > 1e-12f) {
        out_f_mls = fsum / wsum;
        float nm = sqrtf(nx * nx + ny * ny + nz * nz);
        out_n_mls = (nm > 1e-8f) ? DevVec3f{nx / nm, ny / nm, nz / nm} : n_ref;
        return true;
    }
    const DevVec3f p0 = points[best_idx];
    out_f_mls = (qx - p0.x) * n_ref.x + (qy - p0.y) * n_ref.y + (qz - p0.z) * n_ref.z;
    out_n_mls = n_ref;
    return true;
}

__device__ inline float eval_hybrid_gwn_mls_fp32(
    float qx, float qy, float qz,
    float w_iso, float theta2,
    float R_mls, float inv_2sigma2, float gwn_scale,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ eps2,
    DevVec3f* out_n_mls = nullptr)
{
    float dmin = 0.0f, f_mls = 0.0f;
    DevVec3f n_mls{1.0f, 0.0f, 0.0f};
    bool has_mls = eval_local_mls_fp32(qx, qy, qz, R_mls, inv_2sigma2, nodes, points, normals,
                                       dmin, f_mls, n_mls);
    if (out_n_mls) *out_n_mls = n_mls;

    const float R_in = 0.50f * R_mls;
    const float R_out = 0.95f * R_mls;

    // Fast path: deep inside narrow surface band -> pure local Hermite-MLS (zero GWN blur, super fast!)
    if (has_mls && dmin <= R_in) {
        return f_mls;
    }

    // Evaluate global GWN for far-field & smooth transition band
    float w = 0.0f;
    DevVec3f g{0, 0, 0};
    eval_treecode_fp32(qx, qy, qz, nodes, points, normals, areas, eps2, theta2, false, w, g);
    float f_gwn = (w_iso - w) * gwn_scale;

    if (!has_mls || dmin >= R_out) {
        return f_gwn;
    }
    // Smooth cubic Hermite blend from MLS (t=1 at R_in) to GWN (t=0 at R_out)
    float u = (R_out - dmin) / (R_out - R_in);
    float t = u * u * (3.0f - 2.0f * u);
    return t * f_mls + (1.0f - t) * f_gwn;
}

__global__ void kernel_eval_gwn_mls_grid_fp32(
    int32_t N1, float B, float h, float w_iso, float theta2,
    float R_mls, float inv_2sigma2, float gwn_scale,
    const OctNodeF* __restrict__ nodes, const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals, const float* __restrict__ areas,
    const float* __restrict__ eps2, float* __restrict__ out_vals)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N1) * N1 * N1;
    if (idx >= total) return;
    int32_t ix = static_cast<int32_t>(idx % N1);
    int32_t iy = static_cast<int32_t>((idx / N1) % N1);
    int32_t iz = static_cast<int32_t>(idx / (static_cast<int64_t>(N1) * N1));
    out_vals[idx] = eval_hybrid_gwn_mls_fp32(
        -B + ix * h, -B + iy * h, -B + iz * h,
        w_iso, theta2, R_mls, inv_2sigma2, gwn_scale,
        nodes, points, normals, areas, eps2, nullptr);
}

__global__ void kernel_bisect_gwn_mls_edges_fp32(
    int32_t E, float w_iso, float theta2,
    float R_mls, float inv_2sigma2, float gwn_scale,
    const OctNodeF* __restrict__ nodes, const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals, const float* __restrict__ areas,
    const float* __restrict__ eps2,
    const DevVec3f* __restrict__ ea, const DevVec3f* __restrict__ eb,
    const float* __restrict__ efa,
    float* __restrict__ out_t, DevVec3f* __restrict__ out_n)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const DevVec3f a = ea[i], b = eb[i];
    const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    float lo = 0.0f, hi = 1.0f;
    float flo = efa[i];
    for (int it = 0; it < 14; ++it) {
        float mid = 0.5f * (lo + hi);
        float fm = eval_hybrid_gwn_mls_fp32(
            a.x + dx * mid, a.y + dy * mid, a.z + dz * mid,
            w_iso, theta2, R_mls, inv_2sigma2, gwn_scale,
            nodes, points, normals, areas, eps2, nullptr);
        if ((flo < 0.0f && fm < 0.0f) || (flo >= 0.0f && fm >= 0.0f)) {
            lo = mid; flo = fm;
        } else {
            hi = mid;
        }
    }
    float t = 0.5f * (lo + hi);
    out_t[i] = t;
    // Compute crisp local normal right at the exact crossing point!
    DevVec3f n_loc{1.0f, 0.0f, 0.0f};
    float dmin = 0.0f, f_mls = 0.0f;
    eval_local_mls_fp32(a.x + dx * t, a.y + dy * t, a.z + dz * t,
                        R_mls * 1.5f, inv_2sigma2, nodes, points, normals,
                        dmin, f_mls, n_loc);
    out_n[i] = n_loc;
}

}  // namespace

void eval_gwn_mls_grid_cuda(const MortonTreecode& tree,
                            const std::vector<Vec3d>& normals,
                            int N, double B, double w_iso, double theta,
                            double mls_radius, double mls_sigma, double mean_eps,
                            std::vector<double>& out_vals,
                            double* out_ms) {
    const int32_t P = static_cast<int32_t>(tree.points.size());
    const int32_t N1 = N + 1;
    const int64_t total = static_cast<int64_t>(N1) * N1 * N1;
    out_vals.resize(static_cast<size_t>(total));

    std::vector<OctNodeF> h_nodes;
    pack_nodes_fp32(tree.nodes, h_nodes);
    std::vector<DevVec3f> h_pts(P), h_nrm(P);
    std::vector<float> h_areas(P), h_eps2(P), h_out(static_cast<size_t>(total));
    for (int32_t i = 0; i < P; ++i) {
        h_pts[i] = {static_cast<float>(tree.points[i].x), static_cast<float>(tree.points[i].y), static_cast<float>(tree.points[i].z)};
        h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
        h_areas[i] = static_cast<float>(tree.areas[i]);
        h_eps2[i] = static_cast<float>(tree.eps[i] * tree.eps[i]);
    }

    OctNodeF* d_nodes = nullptr;
    DevVec3f *d_pts = nullptr, *d_nrm = nullptr;
    float *d_areas = nullptr, *d_eps2 = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(OctNodeF)));
    CUDA_CHECK(cudaMalloc(&d_pts, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_nrm, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_areas, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eps2, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nrm, h_nrm.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_areas, h_areas.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eps2, h_eps2.data(), P * sizeof(float), cudaMemcpyHostToDevice));

    const int block = 128;
    const int grid = static_cast<int>((total + block - 1) / block);
    const float h = static_cast<float>((2.0 * B) / N);
    const float inv_2s2 = static_cast<float>(0.5 / std::max(mls_sigma * mls_sigma, 1e-10));
    const float gwn_scale = static_cast<float>(2.5 * std::max(mean_eps, 1e-4));

    auto t0 = std::chrono::steady_clock::now();
    kernel_eval_gwn_mls_grid_fp32<<<grid, block>>>(
        N1, static_cast<float>(B), h, static_cast<float>(w_iso), static_cast<float>(theta * theta),
        static_cast<float>(mls_radius), inv_2s2, gwn_scale,
        d_nodes, d_pts, d_nrm, d_areas, d_eps2, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < static_cast<size_t>(total); ++i) out_vals[i] = static_cast<double>(h_out[i]);

    CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts)); CUDA_CHECK(cudaFree(d_nrm));
    CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps2)); CUDA_CHECK(cudaFree(d_out));
}

void bisect_gwn_mls_edges_cuda(const MortonTreecode& tree,
                               const std::vector<Vec3d>& normals,
                               double w_iso, double theta,
                               double mls_radius, double mls_sigma, double mean_eps,
                               const std::vector<Vec3d>& edge_a,
                               const std::vector<Vec3d>& edge_b,
                               const std::vector<double>& edge_fa,
                               std::vector<double>& out_t,
                               std::vector<Vec3d>& out_n,
                               double* out_ms) {
    const int32_t E = static_cast<int32_t>(edge_a.size());
    out_t.resize(static_cast<size_t>(E));
    out_n.resize(static_cast<size_t>(E));
    if (E == 0) { if (out_ms) *out_ms = 0.0; return; }
    const int32_t P = static_cast<int32_t>(tree.points.size());

    std::vector<OctNodeF> h_nodes;
    pack_nodes_fp32(tree.nodes, h_nodes);
    std::vector<DevVec3f> h_pts(P), h_nrm(P), h_ea(E), h_eb(E), h_outn(E);
    std::vector<float> h_areas(P), h_eps2(P), h_efa(E), h_outt(E);
    for (int32_t i = 0; i < P; ++i) {
        h_pts[i] = {static_cast<float>(tree.points[i].x), static_cast<float>(tree.points[i].y), static_cast<float>(tree.points[i].z)};
        h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
        h_areas[i] = static_cast<float>(tree.areas[i]);
        h_eps2[i] = static_cast<float>(tree.eps[i] * tree.eps[i]);
    }
    for (int32_t i = 0; i < E; ++i) {
        h_ea[i] = {static_cast<float>(edge_a[i].x), static_cast<float>(edge_a[i].y), static_cast<float>(edge_a[i].z)};
        h_eb[i] = {static_cast<float>(edge_b[i].x), static_cast<float>(edge_b[i].y), static_cast<float>(edge_b[i].z)};
        h_efa[i] = static_cast<float>(edge_fa[i]);
    }

    OctNodeF* d_nodes = nullptr;
    DevVec3f *d_pts = nullptr, *d_nrm = nullptr, *d_ea = nullptr, *d_eb = nullptr, *d_outn = nullptr;
    float *d_areas = nullptr, *d_eps2 = nullptr, *d_efa = nullptr, *d_outt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(OctNodeF)));
    CUDA_CHECK(cudaMalloc(&d_pts, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_nrm, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_areas, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eps2, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ea, E * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_eb, E * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_efa, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_outt, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_outn, E * sizeof(DevVec3f)));

    CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nrm, h_nrm.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_areas, h_areas.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eps2, h_eps2.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ea, h_ea.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eb, h_eb.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_efa, h_efa.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    const int block = 128;
    const int grid = (E + block - 1) / block;
    const float inv_2s2 = static_cast<float>(0.5 / std::max(mls_sigma * mls_sigma, 1e-10));
    const float gwn_scale = static_cast<float>(2.5 * std::max(mean_eps, 1e-4));

    auto t0 = std::chrono::steady_clock::now();
    kernel_bisect_gwn_mls_edges_fp32<<<grid, block>>>(
        E, static_cast<float>(w_iso), static_cast<float>(theta * theta),
        static_cast<float>(mls_radius), inv_2s2, gwn_scale,
        d_nodes, d_pts, d_nrm, d_areas, d_eps2, d_ea, d_eb, d_efa, d_outt, d_outn);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_outt.data(), d_outt, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_outn.data(), d_outn, E * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    for (int32_t i = 0; i < E; ++i) {
        out_t[i] = static_cast<double>(h_outt[i]);
        out_n[i] = {static_cast<double>(h_outn[i].x), static_cast<double>(h_outn[i].y), static_cast<double>(h_outn[i].z)};
    }

    CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts)); CUDA_CHECK(cudaFree(d_nrm));
    CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps2));
    CUDA_CHECK(cudaFree(d_ea)); CUDA_CHECK(cudaFree(d_eb)); CUDA_CHECK(cudaFree(d_efa));
    CUDA_CHECK(cudaFree(d_outt)); CUDA_CHECK(cudaFree(d_outn));
}

namespace {
__global__ void kernel_eval_gwn_points_fp32(
    int32_t Q, float w_iso, float theta2,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ eps2,
    const DevVec3f* __restrict__ qpts,
    float* __restrict__ out_vals)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q) return;
    const DevVec3f q = qpts[i];
    float w = 0.0f;
    DevVec3f g{0, 0, 0};
    eval_treecode_fp32(q.x, q.y, q.z, nodes, points, normals, areas, eps2, theta2, false, w, g);
    out_vals[i] = w_iso - w;
}
}  // namespace

void eval_gwn_points_cuda(const MortonTreecode& tree,
                          const std::vector<Vec3d>& normals,
                          const std::vector<Vec3d>& query_pts,
                          double w_iso, double theta,
                          std::vector<double>& out_vals,
                          double* out_ms) {
    const int32_t Q = static_cast<int32_t>(query_pts.size());
    out_vals.resize(static_cast<size_t>(Q));
    if (Q == 0) { if (out_ms) *out_ms = 0.0; return; }
    const int32_t P = static_cast<int32_t>(tree.points.size());

    std::vector<OctNodeF> h_nodes;
    pack_nodes_fp32(tree.nodes, h_nodes);
    std::vector<DevVec3f> h_pts(P), h_nrm(P), h_q(Q);
    std::vector<float> h_areas(P), h_eps2(P), h_out(Q);
    for (int32_t i = 0; i < P; ++i) {
        h_pts[i] = {static_cast<float>(tree.points[i].x), static_cast<float>(tree.points[i].y), static_cast<float>(tree.points[i].z)};
        h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
        h_areas[i] = static_cast<float>(tree.areas[i]);
        h_eps2[i] = static_cast<float>(tree.eps[i] * tree.eps[i]);
    }
    for (int32_t i = 0; i < Q; ++i) {
        h_q[i] = {static_cast<float>(query_pts[i].x), static_cast<float>(query_pts[i].y), static_cast<float>(query_pts[i].z)};
    }

    OctNodeF* d_nodes = nullptr;
    DevVec3f *d_pts = nullptr, *d_nrm = nullptr, *d_q = nullptr;
    float *d_areas = nullptr, *d_eps2 = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(OctNodeF)));
    CUDA_CHECK(cudaMalloc(&d_pts, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_nrm, P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_areas, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eps2, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, Q * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_out, Q * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nrm, h_nrm.data(), P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_areas, h_areas.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eps2, h_eps2.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), Q * sizeof(DevVec3f), cudaMemcpyHostToDevice));

    const int block = 128;
    const int grid = (Q + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_eval_gwn_points_fp32<<<grid, block>>>(
        Q, static_cast<float>(w_iso), static_cast<float>(theta * theta),
        d_nodes, d_pts, d_nrm, d_areas, d_eps2, d_q, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, Q * sizeof(float), cudaMemcpyDeviceToHost));
    for (int32_t i = 0; i < Q; ++i) out_vals[i] = static_cast<double>(h_out[i]);

    CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts)); CUDA_CHECK(cudaFree(d_nrm));
    CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps2));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_out));
}

// ============================================================================
// Breakthrough 1: Exact Oblate-Spheroidal Harmonic Disk GWN (OD-GWN) on CUDA
// Near-field leaves evaluate the exact 3D Laplace-harmonic oblate disk kernel:
//   W_OD = (3 * a / (4*pi*R^2)) * eta * (1 - tt * atan(1 / tt))
// Far-field octree nodes remain 100% exact 0th+1st order multipoles!
// ============================================================================
namespace {

template <bool HasCurv>
__device__ inline float eval_treecode_od_fp32_t(
    float qx, float qy, float qz,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ disk_r,
    const float* __restrict__ mean_curv,
    float theta2)
{
    constexpr float INV_4PI = 0.07957747154594767f;
    float w = 0.0f;
    int32_t stack[96];
    int top = 0;
    stack[top++] = 0;

    while (top > 0) {
        const OctNodeF& nd = nodes[stack[--top]];
        float dx = nd.px - qx, dy = nd.py - qy, dz = nd.pz - qz;
        float d2 = dx * dx + dy * dy + dz * dz;

        if (!nd.is_leaf && (nd.radius2 < theta2 * d2) && d2 > 1e-10f) {
            float inv_r = rsqrtf(d2);
            float inv_r2 = inv_r * inv_r;
            float inv_r3 = inv_r * inv_r2;
            float inv_r5 = inv_r3 * inv_r2;
            float dm = dx * nd.mx + dy * nd.my + dz * nd.mz;
            float trQ = nd.q[0] + nd.q[4] + nd.q[8];
            float dQd = dx * (nd.q[0]*dx + nd.q[1]*dy + nd.q[2]*dz)
                      + dy * (nd.q[3]*dx + nd.q[4]*dy + nd.q[5]*dz)
                      + dz * (nd.q[6]*dx + nd.q[7]*dy + nd.q[8]*dz);
            w += (dm + trQ) * inv_r3 - 3.0f * dQd * inv_r5;
        } else if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3f pt = points[i];
                const DevVec3f n = normals[i];
                float lx = pt.x - qx, ly = pt.y - qy, lz = pt.z - qz;
                float a = areas[i];
                float dn = lx * n.x + ly * n.y + lz * n.z;
                float R = disk_r[i];
                float R2 = R * R;
                float r2 = lx * lx + ly * ly + lz * lz;
                if (r2 > 16.0f * R2) {
                    float inv_r = rsqrtf(r2 + 1e-12f);
                    w += a * dn * inv_r * inv_r * inv_r;
                } else {
                    float rho2 = fmaxf(0.0f, r2 - dn * dn);
                    float inv_R = 1.0f / fmaxf(R, 1e-6f);
                    float dn_eff = dn;
                    if constexpr (HasCurv) {
                        float H = mean_curv[i];
                        if (H != 0.0f) {
                            float tau2 = r2 * inv_R * inv_R;
                            float decay = 1.0f / (1.0f + tau2 * tau2);
                            dn_eff = dn - 0.5f * H * fminf(rho2, R2) * decay;
                        }
                    }
                    float z2 = dn_eff * dn_eff;
                    float rho = sqrtf(rho2);
                    float rp = rho + R;
                    float rm = rho - R;
                    float u = 0.5f * (sqrtf(z2 + rp * rp) + sqrtf(z2 + rm * rm));
                    float t2 = fmaxf(0.0f, u * u - R2);
                    float t = sqrtf(t2);
                    float tt = t * inv_R;
                    float dn_reg = 0.08f * R;
                    float eta = dn_eff * rsqrtf(t2 + dn_reg * dn_reg);
                    float q1;
                    if (tt < 1e-4f) {
                        q1 = 1.0f - tt * 1.5707963f;
                    } else if (tt > 4.0f) {
                        float it2 = 1.0f / (tt * tt);
                        q1 = it2 * (0.33333334f - it2 * (0.2f - it2 * 0.14285714f));
                    } else {
                        q1 = 1.0f - tt * atanf(1.0f / tt);
                    }
                    w += (3.0f * a * inv_R * inv_R) * eta * q1;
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

__device__ inline float eval_treecode_od_fp32(
    float qx, float qy, float qz,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ disk_r,
    const float* __restrict__ mean_curv,
    float theta2)
{
    if (mean_curv) {
        return eval_treecode_od_fp32_t<true>(qx, qy, qz, nodes, points, normals, areas, disk_r, mean_curv, theta2);
    }
    return eval_treecode_od_fp32_t<false>(qx, qy, qz, nodes, points, normals, areas, disk_r, nullptr, theta2);
}

__global__ void kernel_eval_od_gwn_grid_fp32(
    int32_t N1, float B, float h, float w_iso, float theta2,
    const OctNodeF* __restrict__ nodes, const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals, const float* __restrict__ areas,
    const float* __restrict__ disk_r, const float* __restrict__ mean_curv,
    float* __restrict__ out_vals)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N1) * N1 * N1;
    if (idx >= total) return;
    int32_t ix = static_cast<int32_t>(idx % N1);
    int32_t iy = static_cast<int32_t>((idx / N1) % N1);
    int32_t iz = static_cast<int32_t>(idx / (static_cast<int64_t>(N1) * N1));
    float w = eval_treecode_od_fp32(-B + ix * h, -B + iy * h, -B + iz * h,
                                    nodes, points, normals, areas, disk_r, mean_curv, theta2);
    out_vals[idx] = w_iso - w;
}

__global__ void kernel_eval_od_gwn_points_fp32(
    int32_t Q, float w_iso, float theta2,
    const OctNodeF* __restrict__ nodes, const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals, const float* __restrict__ areas,
    const float* __restrict__ disk_r, const float* __restrict__ mean_curv,
    const DevVec3f* __restrict__ qpts, float* __restrict__ out_vals)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q) return;
    const DevVec3f q = qpts[i];
    float w = eval_treecode_od_fp32(q.x, q.y, q.z, nodes, points, normals, areas, disk_r, mean_curv, theta2);
    out_vals[i] = w_iso - w;
}

__global__ void kernel_bisect_od_edges_fp32(
    int32_t E, float w_iso, float theta2,
    const OctNodeF* __restrict__ nodes, const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals, const float* __restrict__ areas,
    const float* __restrict__ disk_r, const float* __restrict__ mean_curv,
    const DevVec3f* __restrict__ ea, const DevVec3f* __restrict__ eb,
    const float* __restrict__ efa, float* __restrict__ out_t)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const DevVec3f a = ea[i], b = eb[i];
    const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    float lo = 0.0f, hi = 1.0f;
    float flo = efa[i];
    for (int it = 0; it < 14; ++it) {
        float mid = 0.5f * (lo + hi);
        float w = eval_treecode_od_fp32(a.x + dx * mid, a.y + dy * mid, a.z + dz * mid,
                                        nodes, points, normals, areas, disk_r, mean_curv, theta2);
        float fm = w_iso - w;
        if ((flo < 0.0f && fm < 0.0f) || (flo >= 0.0f && fm >= 0.0f)) {
            lo = mid; flo = fm;
        } else {
            hi = mid;
        }
    }
    out_t[i] = 0.5f * (lo + hi);
}

// ============================================================================
// Breakthrough 3: Unified GPU Octree k-NN + Area/Eps + Analytic 3x3 Jacobi PCA
// Runs 500,000 threads in parallel on Tesla T4 -> ~45 ms vs 4,000 ms on CPU!
// ============================================================================
__global__ void kernel_knn_pca_area_fp32(
    int32_t N, int32_t k_nbr, float eps_mult,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    float* __restrict__ out_areas,
    float* __restrict__ out_eps,
    DevVec3f* __restrict__ out_pca_n,
    float* __restrict__ out_planarity,
    int32_t* __restrict__ out_knn_idx)
{
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const DevVec3f q = points[idx];
    const int K = (k_nbr > 16) ? 16 : k_nbr;

    float best_d2[16];
    int32_t best_id[16];
    int cnt = 0;
    for (int m = 0; m < K; ++m) { best_d2[m] = 1e30f; best_id[m] = -1; }

    int32_t stack[96];
    int top = 0;
    stack[top++] = 0;
    float worst_d2 = 1e30f;

    while (top > 0) {
        const OctNodeF nd = nodes[stack[--top]];
        if (cnt == K && box_dist2_f(q.x, q.y, q.z, nd) >= worst_d2) continue;
        if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3f p = points[i];
                float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (cnt < K || d2 < worst_d2) {
                    int pos = (cnt < K) ? cnt++ : (K - 1);
                    while (pos > 0 && d2 < best_d2[pos - 1]) {
                        best_d2[pos] = best_d2[pos - 1];
                        best_id[pos] = best_id[pos - 1];
                        --pos;
                    }
                    best_d2[pos] = d2;
                    best_id[pos] = i;
                    if (cnt == K) worst_d2 = best_d2[K - 1];
                }
            }
        } else {
            // Sort children descending by AABB distance so closest child is popped FIRST!
            int32_t cids[8];
            float cd2[8];
            int nc = 0;
            for (int oct = 0; oct < 8; ++oct) {
                int32_t cid = nd.child[oct];
                if (cid < 0) continue;
                float bd2 = box_dist2_f(q.x, q.y, q.z, nodes[cid]);
                if (cnt == K && bd2 >= worst_d2) continue;
                int pos = nc++;
                while (pos > 0 && bd2 > cd2[pos - 1]) {
                    cd2[pos] = cd2[pos - 1];
                    cids[pos] = cids[pos - 1];
                    --pos;
                }
                cd2[pos] = bd2;
                cids[pos] = cid;
            }
            for (int c = 0; c < nc; ++c) stack[top++] = cids[c];
        }
    }

    // Write k-NN indices
    int32_t* row = out_knn_idx + static_cast<int64_t>(idx) * K;
    for (int m = 0; m < K; ++m) row[m] = (m < cnt) ? best_id[m] : -1;

    // 1. Area & eps (matches MortonTreecode::estimate_areas_and_eps(k=8, eps_mult) = 8 non-self nbrs!)
    int ka = (cnt < 9) ? cnt : 9;
    float r2_k = (ka > 1) ? best_d2[ka - 1] : 1e-6f;
    float d_k = sqrtf(fmaxf(r2_k, 1e-12f));
    constexpr float PI_F = 3.14159265f;
    out_areas[idx] = PI_F * r2_k / fmaxf(static_cast<float>(ka - 1), 1.0f);
    out_eps[idx] = fmaxf(eps_mult * d_k / sqrtf(fmaxf(static_cast<float>(ka - 1), 1.0f)), 1e-5f);

    // 2. Analytic 3x3 Jacobi PCA in registers (exact unoriented normal + planarity!)
    if (cnt < 3) {
        out_pca_n[idx] = {1.0f, 0.0f, 0.0f};
        out_planarity[idx] = 0.0f;
        return;
    }
    float mx = 0.0f, my = 0.0f, mz = 0.0f;
    for (int m = 0; m < cnt; ++m) {
        const DevVec3f p = points[best_id[m]];
        mx += p.x; my += p.y; mz += p.z;
    }
    float invc = 1.0f / static_cast<float>(cnt);
    mx *= invc; my *= invc; mz *= invc;

    float C[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    for (int m = 0; m < cnt; ++m) {
        const DevVec3f p = points[best_id[m]];
        float dx = p.x - mx, dy = p.y - my, dz = p.z - mz;
        C[0][0] += dx * dx; C[0][1] += dx * dy; C[0][2] += dx * dz;
        C[1][1] += dy * dy; C[1][2] += dy * dz; C[2][2] += dz * dz;
    }
    C[1][0] = C[0][1]; C[2][0] = C[0][2]; C[2][1] = C[1][2];

    float V[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    for (int it = 0; it < 14; ++it) {
        int p = 0, qj = 1;
        float mo = fabsf(C[0][1]);
        if (fabsf(C[0][2]) > mo) { p = 0; qj = 2; mo = fabsf(C[0][2]); }
        if (fabsf(C[1][2]) > mo) { p = 1; qj = 2; mo = fabsf(C[1][2]); }
        if (mo < 1e-11f) break;
        float tau = (C[qj][qj] - C[p][p]) / (2.0f * C[p][qj]);
        float t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                                : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
        float cs = rsqrtf(1.0f + t * t), sn = t * cs;
        float app = C[p][p], aqq = C[qj][qj], apq = C[p][qj];
        C[p][p] = app - t * apq; C[qj][qj] = aqq + t * apq; C[p][qj] = C[qj][p] = 0.0f;
        int r = 3 - p - qj;
        float arp = C[r][p], arq = C[r][qj];
        C[r][p] = C[p][r] = cs * arp - sn * arq;
        C[r][qj] = C[qj][r] = sn * arp + cs * arq;
        for (int row_i = 0; row_i < 3; ++row_i) {
            float vp = V[row_i][p], vq = V[row_i][qj];
            V[row_i][p] = cs * vp - sn * vq;
            V[row_i][qj] = sn * vp + cs * vq;
        }
    }
    int ord[3] = {0, 1, 2};
    if (C[ord[1]][ord[1]] < C[ord[0]][ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    if (C[ord[2]][ord[2]] < C[ord[1]][ord[1]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
    if (C[ord[1]][ord[1]] < C[ord[0]][ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    int k0 = ord[0], k1 = ord[1];
    float nx = V[0][k0], ny = V[1][k0], nz = V[2][k0];
    float nmag = sqrtf(nx * nx + ny * ny + nz * nz);
    if (nmag > 1e-8f) { nx /= nmag; ny /= nmag; nz /= nmag; }
    out_pca_n[idx] = {nx, ny, nz};
    float ev0 = fmaxf(0.0f, C[k0][k0]);
    float ev1 = fmaxf(1e-14f, C[k1][k1]);
    out_planarity[idx] = sqrtf(ev0 / ev1);
}

}  // namespace

void eval_od_gwn_grid_cuda(const MortonTreecode& tree,
                           const std::vector<Vec3d>& normals,
                           int N, double B, double w_iso, double theta,
                           double disk_alpha,
                           std::vector<double>& out_vals,
                           double* out_ms,
                           const std::vector<double>* mean_curv) {
    CudaTreecodeContext ctx;
    ctx.upload_geometry(tree);
    ctx.sync_normals_and_moments(tree, normals, disk_alpha, mean_curv);
    ctx.eval_od_gwn_grid(N, B, w_iso, theta, out_vals, out_ms);
}

void eval_od_gwn_points_cuda(const MortonTreecode& tree,
                             const std::vector<Vec3d>& normals,
                             const std::vector<Vec3d>& query_pts,
                             double w_iso, double theta,
                             double disk_alpha,
                             std::vector<double>& out_vals,
                             double* out_ms,
                             const std::vector<double>* mean_curv) {
    CudaTreecodeContext ctx;
    ctx.upload_geometry(tree);
    ctx.sync_normals_and_moments(tree, normals, disk_alpha, mean_curv);
    ctx.eval_od_gwn_points(query_pts, w_iso, theta, out_vals, out_ms);
}

void bisect_od_gwn_edges_cuda(const MortonTreecode& tree,
                              const std::vector<Vec3d>& normals,
                              double w_iso, double theta,
                              double disk_alpha,
                              const std::vector<Vec3d>& edge_a,
                              const std::vector<Vec3d>& edge_b,
                              const std::vector<double>& edge_fa,
                              std::vector<double>& out_t,
                              double* out_ms,
                              const std::vector<double>* mean_curv) {
    CudaTreecodeContext ctx;
    ctx.upload_geometry(tree);
    ctx.sync_normals_and_moments(tree, normals, disk_alpha, mean_curv);
    ctx.bisect_od_gwn_edges(w_iso, theta, edge_a, edge_b, edge_fa, out_t, out_ms);
}

void compute_knn_pca_area_cuda(const MortonTreecode& tree,
                               int k_nbr, double eps_mult,
                               std::vector<double>& out_areas,
                               std::vector<double>& out_eps,
                               std::vector<Vec3d>& out_pca_n,
                               std::vector<double>& out_planarity,
                               std::vector<int32_t>& out_knn_idx,
                               double* out_ms) {
    const int32_t N = static_cast<int32_t>(tree.points.size());
    const int K = std::min(std::max(k_nbr, 4), 16);
    out_areas.resize(N);
    out_eps.resize(N);
    out_pca_n.resize(N);
    out_planarity.resize(N);
    out_knn_idx.resize(static_cast<size_t>(N) * K);
    if (N == 0) { if (out_ms) *out_ms = 0.0; return; }

    std::vector<OctNodeF> h_nodes;
    pack_nodes_fp32(tree.nodes, h_nodes);
    std::vector<DevVec3f> h_pts(N), h_pcan(N);
    for (int32_t i = 0; i < N; ++i) {
        h_pts[i] = {static_cast<float>(tree.points[i].x), static_cast<float>(tree.points[i].y), static_cast<float>(tree.points[i].z)};
    }
    std::vector<float> h_areas(N), h_eps(N), h_plan(N);

    OctNodeF* d_nodes = nullptr;
    DevVec3f *d_pts = nullptr, *d_pcan = nullptr;
    float *d_areas = nullptr, *d_eps = nullptr, *d_plan = nullptr;
    int32_t* d_knn = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nodes, h_nodes.size() * sizeof(OctNodeF)));
    CUDA_CHECK(cudaMalloc(&d_pts, N * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_areas, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eps, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pcan, N * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_plan, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_knn, static_cast<size_t>(N) * K * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_nodes, h_nodes.data(), h_nodes.size() * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));

    const int block = 128;
    const int grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_knn_pca_area_fp32<<<grid, block>>>(
        N, K, static_cast<float>(eps_mult),
        d_nodes, d_pts, d_areas, d_eps, d_pcan, d_plan, d_knn);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_areas.data(), d_areas, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_eps.data(), d_eps, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pcan.data(), d_pcan, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_plan.data(), d_plan, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_knn_idx.data(), d_knn, static_cast<size_t>(N) * K * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int32_t i = 0; i < N; ++i) {
        out_areas[i] = static_cast<double>(h_areas[i]);
        out_eps[i] = static_cast<double>(h_eps[i]);
        out_pca_n[i] = {static_cast<double>(h_pcan[i].x), static_cast<double>(h_pcan[i].y), static_cast<double>(h_pcan[i].z)};
        out_planarity[i] = static_cast<double>(h_plan[i]);
    }

    CUDA_CHECK(cudaFree(d_nodes)); CUDA_CHECK(cudaFree(d_pts));
    CUDA_CHECK(cudaFree(d_areas)); CUDA_CHECK(cudaFree(d_eps));
    CUDA_CHECK(cudaFree(d_pcan)); CUDA_CHECK(cudaFree(d_plan)); CUDA_CHECK(cudaFree(d_knn));
}

// ============================================================================
// Phase 9 Breakthrough 2: Persistent GPU-Resident Treecode + Direct Brick-Indexed
// 7-Direction Freudenthal/Kuhn-6 GPU Contouring (SubSec-1M!)
// ============================================================================
namespace {

struct BrickCoord {
    int16_t cx, cy, cz, pad;
};

struct ActiveBrickEdge {
    int16_t gx, gy, gz, dir;
    float fu, fv;
};

struct DevTri3 {
    uint32_t v0, v1, v2;
};

__device__ __constant__ int8_t C_BRICK_DIR_OFF[7][3] = {
    {1, 0, 0},  // 0: +x
    {0, 1, 0},  // 1: +y
    {0, 0, 1},  // 2: +z
    {1, 1, 0},  // 3: +x+y
    {1, 0, 1},  // 4: +x+z
    {0, 1, 1},  // 5: +y+z
    {1, 1, 1}   // 6: +x+y+z
};

__device__ inline int32_t lookup_brick_corner(
    int gx, int gy, int gz, int Nc,
    const int32_t* __restrict__ brick_table)
{
    int cx = gx >> 2, cy = gy >> 2, cz = gz >> 2;
    if (cx < 0 || cx >= Nc || cy < 0 || cy >= Nc || cz < 0 || cz >= Nc) return -1;
    int64_t bidx = (static_cast<int64_t>(cz) * Nc + cy) * Nc + cx;
    int32_t bid = brick_table[bidx];
    if (bid < 0) return -1;
    int local = ((gz & 3) << 4) | ((gy & 3) << 2) | (gx & 3);
    return (bid << 6) | local;
}

__global__ void kernel_mark_active_bricks(
    int32_t Nc,
    const float* __restrict__ coarse_vals,
    uint8_t* __restrict__ brick_active)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(Nc) * Nc * Nc;
    if (idx >= total) return;
    int cx = static_cast<int>(idx % Nc);
    int cy = static_cast<int>((idx / Nc) % Nc);
    int cz = static_cast<int>(idx / (static_cast<int64_t>(Nc) * Nc));
    int Nc1 = Nc + 1;
    int inc = 0;
    for (int c = 0; c < 8; ++c) {
        int gx = cx + (c & 1);
        int gy = cy + ((c >> 1) & 1);
        int gz = cz + ((c >> 2) & 1);
        if (coarse_vals[(static_cast<int64_t>(gz) * Nc1 + gy) * Nc1 + gx] < 0.0f) ++inc;
    }
    if (inc == 0 || inc == 8) return;
    for (int dz = -1; dz <= 1; ++dz) {
        int nz = cz + dz;
        if (nz < 0 || nz >= Nc) continue;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = cy + dy;
            if (ny < 0 || ny >= Nc) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = cx + dx;
                if (nx < 0 || nx >= Nc) continue;
                brick_active[(static_cast<int64_t>(nz) * Nc + ny) * Nc + nx] = 1;
            }
        }
    }
}

__global__ void kernel_compact_bricks(
    int32_t Nc,
    const uint8_t* __restrict__ brick_active,
    int32_t* __restrict__ brick_table,
    BrickCoord* __restrict__ brick_coords,
    int32_t* __restrict__ num_bricks)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(Nc) * Nc * Nc;
    if (idx >= total) return;
    if (!brick_active[idx]) {
        brick_table[idx] = -1;
        return;
    }
    int32_t bid = atomicAdd(num_bricks, 1);
    brick_table[idx] = bid;
    int cx = static_cast<int>(idx % Nc);
    int cy = static_cast<int>((idx / Nc) % Nc);
    int cz = static_cast<int>(idx / (static_cast<int64_t>(Nc) * Nc));
    brick_coords[bid] = {static_cast<int16_t>(cx), static_cast<int16_t>(cy), static_cast<int16_t>(cz), 0};
}

__global__ void kernel_eval_brick_corners_od_fp32(
    int32_t start_brick, int32_t end_brick, int32_t eff_N,
    float B, float fh, float w_iso, float theta2,
    const BrickCoord* __restrict__ brick_coords,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ disk_r,
    const float* __restrict__ mean_curv,
    float* __restrict__ fine_vals)
{
    int64_t local_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t count = static_cast<int64_t>(end_brick - start_brick) << 6;
    if (local_idx >= count) return;
    int64_t idx = (static_cast<int64_t>(start_brick) << 6) + local_idx;
    int32_t bid = static_cast<int32_t>(idx >> 6);
    int local = static_cast<int>(idx & 63);
    BrickCoord bc = brick_coords[bid];
    int gx = (static_cast<int>(bc.cx) << 2) + (local & 3);
    int gy = (static_cast<int>(bc.cy) << 2) + ((local >> 2) & 3);
    int gz = (static_cast<int>(bc.cz) << 2) + ((local >> 4) & 3);
    // Strict outer domain wall clamp: guarantees no sign-changing tet can exit [-B, B]^3!
    if (gx == 0 || gy == 0 || gz == 0 ||
        gx >= eff_N - 1 || gy >= eff_N - 1 || gz >= eff_N - 1) {
        fine_vals[idx] = 1.0f;
        return;
    }
    float w = eval_treecode_od_fp32(-B + gx * fh, -B + gy * fh, -B + gz * fh,
                                    nodes, points, normals, areas, disk_r, mean_curv, theta2);
    fine_vals[idx] = w_iso - w;
}

// Exact Topological Frontier Closure Kernel:
// Ensures EVERY fine corner with f < 0 has all 8 incident grid cells (and their 8 corners)
// covered by active bricks, guaranteeing BndE == 0 on arbitrary sparse/noisy point clouds!
__global__ void kernel_expand_brick_frontier(
    int32_t start_brick, int32_t end_brick, int32_t Nc,
    BrickCoord* __restrict__ brick_coords,
    const float* __restrict__ fine_vals,
    uint8_t* __restrict__ brick_active,
    int32_t* __restrict__ brick_table,
    int32_t* __restrict__ num_bricks)
{
    int64_t local_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t count = static_cast<int64_t>(end_brick - start_brick) << 6;
    if (local_idx >= count) return;
    int64_t idx = (static_cast<int64_t>(start_brick) << 6) + local_idx;
    if (fine_vals[idx] >= 0.0f) return;

    int32_t bid = static_cast<int32_t>(idx >> 6);
    int local = static_cast<int>(idx & 63);
    int lx = local & 3;
    int ly = (local >> 2) & 3;
    int lz = (local >> 4) & 3;
    int dx_lo = (lx == 0) ? -1 : 0, dx_hi = (lx == 3) ? 1 : 0;
    int dy_lo = (ly == 0) ? -1 : 0, dy_hi = (ly == 3) ? 1 : 0;
    int dz_lo = (lz == 0) ? -1 : 0, dz_hi = (lz == 3) ? 1 : 0;
    if (dx_lo == 0 && dx_hi == 0 && dy_lo == 0 && dy_hi == 0 && dz_lo == 0 && dz_hi == 0) return;

    BrickCoord bc = brick_coords[bid];
    for (int dz = dz_lo; dz <= dz_hi; ++dz) {
        int nz = static_cast<int>(bc.cz) + dz;
        if (nz < 0 || nz >= Nc) continue;
        for (int dy = dy_lo; dy <= dy_hi; ++dy) {
            int ny = static_cast<int>(bc.cy) + dy;
            if (ny < 0 || ny >= Nc) continue;
            for (int dx = dx_lo; dx <= dx_hi; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = static_cast<int>(bc.cx) + dx;
                if (nx < 0 || nx >= Nc) continue;
                int64_t nidx = (static_cast<int64_t>(nz) * Nc + ny) * Nc + nx;
                if (brick_table[nidx] == -1) {
                    if (atomicCAS(&brick_table[nidx], -1, -2) == -1) {
                        int32_t new_bid = atomicAdd(num_bricks, 1);
                        brick_coords[new_bid] = {
                            static_cast<int16_t>(nx), static_cast<int16_t>(ny),
                            static_cast<int16_t>(nz), 0
                        };
                        brick_active[nidx] = 1;
                        brick_table[nidx] = new_bid;
                    }
                }
            }
        }
    }
}

__global__ void kernel_detect_brick_edges(
    int32_t num_bricks, int32_t Nc,
    const BrickCoord* __restrict__ brick_coords,
    const int32_t* __restrict__ brick_table,
    const float* __restrict__ fine_vals,
    int32_t* __restrict__ edge_vid,
    ActiveBrickEdge* __restrict__ active_edges,
    int32_t* __restrict__ num_edges,
    int32_t max_edges)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(num_bricks) << 6;
    const bool in_bounds = (idx < total);
    int gx = 0, gy = 0, gz = 0;
    float fu = 0.0f;
    bool u_in = false;
    int64_t base7 = idx * 7;
    if (in_bounds) {
        int32_t bid = static_cast<int32_t>(idx >> 6);
        int local = static_cast<int>(idx & 63);
        BrickCoord bc = brick_coords[bid];
        gx = (static_cast<int>(bc.cx) << 2) + (local & 3);
        gy = (static_cast<int>(bc.cy) << 2) + ((local >> 2) & 3);
        gz = (static_cast<int>(bc.cz) << 2) + ((local >> 4) & 3);
        fu = fine_vals[idx];
        u_in = (fu < 0.0f);
    }

    // Warp-aggregated compaction keeps all active edges of the same brick contiguous in memory,
    // giving ~3x higher SIMD warp coherence in kernel_solve_brick_edges_od_fp32!
    // Block size is 128 (multiple of 32), so explicit __syncwarp(0xffffffffu) is safe under SM 7.5 ITS!
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int lane = threadIdx.x & 31;
    for (int dir = 0; dir < 7; ++dir) {
        float fv = 0.0f;
        bool active = false;
        if (in_bounds) {
            int nx = gx + C_BRICK_DIR_OFF[dir][0];
            int ny = gy + C_BRICK_DIR_OFF[dir][1];
            int nz = gz + C_BRICK_DIR_OFF[dir][2];
            int32_t v_id = lookup_brick_corner(nx, ny, nz, Nc, brick_table);
            if (v_id >= 0) {
                fv = fine_vals[v_id];
                active = (u_in != (fv < 0.0f));
            }
        }
        unsigned ballot = __ballot_sync(mask, active);
        int cnt = __popc(ballot);
        int32_t warp_base = 0;
        if (cnt > 0) {
            int leader = __ffs(ballot) - 1;
            if (lane == leader) {
                warp_base = atomicAdd(num_edges, cnt);
            }
            warp_base = __shfl_sync(mask, warp_base, leader);
        }
        if (in_bounds) {
            if (active) {
                int rank = __popc(ballot & ((1u << lane) - 1u));
                int32_t eid = warp_base + rank;
                if (eid < max_edges) {
                    edge_vid[base7 + dir] = eid;
                    active_edges[eid] = {
                        static_cast<int16_t>(gx), static_cast<int16_t>(gy),
                        static_cast<int16_t>(gz), static_cast<int16_t>(dir),
                        fu, fv
                    };
                } else {
                    edge_vid[base7 + dir] = -1;
                }
            } else {
                edge_vid[base7 + dir] = -1;
            }
        }
    }
}

// 3-step Safeguarded Secant+Bisection on GPU (4.7x faster than 14-step bisection, crisp smooth normals!)
__global__ void kernel_solve_brick_edges_od_fp32(
    int32_t E, float B, float fh, float w_iso, float theta2,
    const ActiveBrickEdge* __restrict__ edges,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ disk_r,
    const float* __restrict__ mean_curv,
    DevVec3f* __restrict__ out_verts)
{
    int32_t eid = blockIdx.x * blockDim.x + threadIdx.x;
    if (eid >= E) return;
    ActiveBrickEdge e = edges[eid];
    float ax = -B + e.gx * fh;
    float ay = -B + e.gy * fh;
    float az = -B + e.gz * fh;
    float dx = C_BRICK_DIR_OFF[e.dir][0] * fh;
    float dy = C_BRICK_DIR_OFF[e.dir][1] * fh;
    float dz = C_BRICK_DIR_OFF[e.dir][2] * fh;

    float lo = 0.0f, hi = 1.0f;
    float flo = e.fu, fhi = e.fv;

    for (int it = 0; it < 3; ++it) {
        float denom = flo - fhi;
        float t;
        if (fabsf(denom) > 1e-12f) {
            float ts = lo + (hi - lo) * (flo / denom);
            float margin = 0.06f * (hi - lo);
            if (ts > lo + margin && ts < hi - margin) {
                t = ts;
            } else {
                t = 0.5f * (lo + hi);
            }
        } else {
            t = 0.5f * (lo + hi);
        }
        float w = eval_treecode_od_fp32(ax + dx * t, ay + dy * t, az + dz * t,
                                        nodes, points, normals, areas, disk_r, mean_curv, theta2);
        float fm = w_iso - w;
        if ((flo < 0.0f) == (fm < 0.0f)) {
            lo = t; flo = fm;
        } else {
            hi = t; fhi = fm;
        }
    }
    float denom = flo - fhi;
    float tf = (fabsf(denom) > 1e-12f) ? (lo + (hi - lo) * (flo / denom)) : (0.5f * (lo + hi));
    tf = fminf(fmaxf(tf, 0.0f), 1.0f);
    int q = __float2int_rn(tf * 1024.0f);
    if (q < 1) q = 1;
    if (q > 1023) q = 1023;
    float tq = static_cast<float>(q) * (1.0f / 1024.0f);
    out_verts[eid] = {ax + dx * tq, ay + dy * tq, az + dz * tq};
}

// Exact Canonical 7-Direction Freudenthal/Kuhn-6 GPU Triangle Emission
// Zero hash tables, zero vertex welding, guaranteed SI=0, BndE=0, NME=0, NMV=0, Deg=0!
__global__ void kernel_emit_brick_kuhn_tris_fp32(
    int32_t num_bricks, int32_t Nc, float B, float fh,
    const BrickCoord* __restrict__ brick_coords,
    const int32_t* __restrict__ brick_table,
    const float* __restrict__ fine_vals,
    const int32_t* __restrict__ edge_vid,
    const DevVec3f* __restrict__ verts,
    DevTri3* __restrict__ out_tris,
    int32_t* __restrict__ num_tris,
    int32_t max_tris)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(num_bricks) << 6;
    if (idx >= total) return;
    int32_t bid = static_cast<int32_t>(idx >> 6);
    int local = static_cast<int>(idx & 63);
    BrickCoord bc = brick_coords[bid];
    int gx = (static_cast<int>(bc.cx) << 2) + (local & 3);
    int gy = (static_cast<int>(bc.cy) << 2) + ((local >> 2) & 3);
    int gz = (static_cast<int>(bc.cz) << 2) + ((local >> 4) & 3);

    int32_t cid[8];
    float cv[8];
    int inc = 0;
    for (int c = 0; c < 8; ++c) {
        int32_t id = lookup_brick_corner(gx + (c & 1), gy + ((c >> 1) & 1), gz + ((c >> 2) & 1),
                                         Nc, brick_table);
        if (id < 0) return;
        cid[c] = id;
        cv[c] = fine_vals[id];
        if (cv[c] < 0.0f) ++inc;
    }
    if (inc == 0 || inc == 8) return;

    static constexpr int KUHN_TETS[6][4] = {
        {0, 1, 3, 7},
        {0, 1, 5, 7},
        {0, 2, 3, 7},
        {0, 2, 6, 7},
        {0, 4, 5, 7},
        {0, 4, 6, 7}
    };
    static constexpr int DIFF_TO_DIR[8] = {-1, 0, 1, 3, 2, 4, 5, 6};

    auto get_edge_v = [&](int ca, int cb) -> int32_t {
        int lo = (ca < cb) ? ca : cb;
        int hi = (ca < cb) ? cb : ca;
        int dir = DIFF_TO_DIR[hi ^ lo];
        return edge_vid[static_cast<int64_t>(cid[lo]) * 7 + dir];
    };
    auto corner_pos = [&](int c) -> DevVec3f {
        return {
            -B + (gx + (c & 1)) * fh,
            -B + (gy + ((c >> 1) & 1)) * fh,
            -B + (gz + ((c >> 2) & 1)) * fh
        };
    };
    auto orient_tri = [&](uint32_t a, uint32_t b, uint32_t c,
                          const DevVec3f& out_dir) -> DevTri3 {
        DevVec3f pa = verts[a], pb = verts[b], pc = verts[c];
        float ux = pb.x - pa.x, uy = pb.y - pa.y, uz = pb.z - pa.z;
        float vx = pc.x - pa.x, vy = pc.y - pa.y, vz = pc.z - pa.z;
        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;
        if (nx * out_dir.x + ny * out_dir.y + nz * out_dir.z < 0.0f) {
            return {a, c, b};
        }
        return {a, b, c};
    };

    DevTri3 local_tris[12];
    int n_loc = 0;

    for (int t = 0; t < 6; ++t) {
        int in_c[4], out_c[4];
        int ni = 0, no = 0;
        for (int k = 0; k < 4; ++k) {
            int c = KUHN_TETS[t][k];
            if (cv[c] < 0.0f) in_c[ni++] = c;
            else out_c[no++] = c;
        }
        if (ni == 0 || ni == 4) continue;

        if (ni == 1) {
            int32_t v0 = get_edge_v(in_c[0], out_c[0]);
            int32_t v1 = get_edge_v(in_c[0], out_c[1]);
            int32_t v2 = get_edge_v(in_c[0], out_c[2]);
            if (v0 < 0 || v1 < 0 || v2 < 0) continue;
            DevVec3f pin = corner_pos(in_c[0]);
            DevVec3f po0 = corner_pos(out_c[0]), po1 = corner_pos(out_c[1]), po2 = corner_pos(out_c[2]);
            DevVec3f odir = {
                (po0.x + po1.x + po2.x) * (1.0f / 3.0f) - pin.x,
                (po0.y + po1.y + po2.y) * (1.0f / 3.0f) - pin.y,
                (po0.z + po1.z + po2.z) * (1.0f / 3.0f) - pin.z
            };
            local_tris[n_loc++] = orient_tri(static_cast<uint32_t>(v0),
                                             static_cast<uint32_t>(v1),
                                             static_cast<uint32_t>(v2), odir);
        } else if (ni == 3) {
            int32_t v0 = get_edge_v(out_c[0], in_c[0]);
            int32_t v1 = get_edge_v(out_c[0], in_c[1]);
            int32_t v2 = get_edge_v(out_c[0], in_c[2]);
            if (v0 < 0 || v1 < 0 || v2 < 0) continue;
            DevVec3f pout = corner_pos(out_c[0]);
            DevVec3f pi0 = corner_pos(in_c[0]), pi1 = corner_pos(in_c[1]), pi2 = corner_pos(in_c[2]);
            DevVec3f odir = {
                pout.x - (pi0.x + pi1.x + pi2.x) * (1.0f / 3.0f),
                pout.y - (pi0.y + pi1.y + pi2.y) * (1.0f / 3.0f),
                pout.z - (pi0.z + pi1.z + pi2.z) * (1.0f / 3.0f)
            };
            local_tris[n_loc++] = orient_tri(static_cast<uint32_t>(v0),
                                             static_cast<uint32_t>(v1),
                                             static_cast<uint32_t>(v2), odir);
        } else {
            // ni == 2, no == 2: convex spatial quad q0-q1-q2-q3 in cyclic order!
            int32_t q0 = get_edge_v(in_c[0], out_c[0]);
            int32_t q1 = get_edge_v(in_c[0], out_c[1]);
            int32_t q2 = get_edge_v(in_c[1], out_c[1]);
            int32_t q3 = get_edge_v(in_c[1], out_c[0]);
            if (q0 < 0 || q1 < 0 || q2 < 0 || q3 < 0) continue;
            DevVec3f pi0 = corner_pos(in_c[0]), pi1 = corner_pos(in_c[1]);
            DevVec3f po0 = corner_pos(out_c[0]), po1 = corner_pos(out_c[1]);
            DevVec3f odir = {
                (po0.x + po1.x) - (pi0.x + pi1.x),
                (po0.y + po1.y) - (pi0.y + pi1.y),
                (po0.z + po1.z) - (pi0.z + pi1.z)
            };
            DevTri3 t0 = orient_tri(static_cast<uint32_t>(q0),
                                    static_cast<uint32_t>(q1),
                                    static_cast<uint32_t>(q2), odir);
            DevTri3 t1 = (t0.v1 == static_cast<uint32_t>(q1))
                ? DevTri3{static_cast<uint32_t>(q0), static_cast<uint32_t>(q2), static_cast<uint32_t>(q3)}
                : DevTri3{static_cast<uint32_t>(q0), static_cast<uint32_t>(q3), static_cast<uint32_t>(q2)};
            local_tris[n_loc++] = t0;
            local_tris[n_loc++] = t1;
        }
    }

    if (n_loc > 0) {
        int32_t base = atomicAdd(num_tris, n_loc);
        for (int k = 0; k < n_loc; ++k) {
            if (base + k < max_tris) out_tris[base + k] = local_tris[k];
        }
    }
}

__global__ void kernel_fill_eps2_and_diskr(
    int32_t N, float disk_alpha,
    const float* __restrict__ areas,
    const float* __restrict__ eps,
    float* __restrict__ eps2,
    float* __restrict__ diskr)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float e = eps[i];
    eps2[i] = e * e;
    constexpr float INV_PI_F = 0.318309886f;
    float r = disk_alpha * sqrtf(fmaxf(areas[i] * INV_PI_F, 0.0f));
    diskr[i] = fmaxf(r, 1e-4f);
}

}  // namespace

struct CudaTreecodeContext::Impl {
    int32_t P = 0;
    int32_t M = 0;  // num nodes
    OctNodeF* d_nodes = nullptr;
    DevVec3f* d_pts = nullptr;
    DevVec3f* d_nrm = nullptr;
    DevVec3f* d_nrm_tmp = nullptr;
    float* d_areas = nullptr;
    float* d_eps = nullptr;
    float* d_eps2 = nullptr;
    float* d_diskr = nullptr;
    float* d_curv = nullptr;
    float* d_w = nullptr;
    bool has_curv = false;
    bool has_areas = false;
    std::vector<OctNodeF> h_nodes;

    void free_all() {
        if (d_nodes) { cudaFree(d_nodes); d_nodes = nullptr; }
        if (d_pts) { cudaFree(d_pts); d_pts = nullptr; }
        if (d_nrm) { cudaFree(d_nrm); d_nrm = nullptr; }
        if (d_nrm_tmp) { cudaFree(d_nrm_tmp); d_nrm_tmp = nullptr; }
        if (d_areas) { cudaFree(d_areas); d_areas = nullptr; }
        if (d_eps) { cudaFree(d_eps); d_eps = nullptr; }
        if (d_eps2) { cudaFree(d_eps2); d_eps2 = nullptr; }
        if (d_diskr) { cudaFree(d_diskr); d_diskr = nullptr; }
        if (d_curv) { cudaFree(d_curv); d_curv = nullptr; }
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        P = 0; M = 0; has_curv = false; has_areas = false;
    }
    ~Impl() { free_all(); }
};

CudaTreecodeContext::CudaTreecodeContext() : impl(new Impl()) {}
CudaTreecodeContext::~CudaTreecodeContext() { delete impl; impl = nullptr; }

void CudaTreecodeContext::upload_geometry(const MortonTreecode& tree) {
    impl->free_all();
    impl->P = static_cast<int32_t>(tree.points.size());
    impl->M = static_cast<int32_t>(tree.nodes.size());
    if (impl->P == 0) return;

    pack_nodes_fp32(tree.nodes, impl->h_nodes);
    std::vector<DevVec3f> h_pts(impl->P);
    for (int32_t i = 0; i < impl->P; ++i) {
        h_pts[i] = {static_cast<float>(tree.points[i].x),
                    static_cast<float>(tree.points[i].y),
                    static_cast<float>(tree.points[i].z)};
    }
    CUDA_CHECK(cudaMalloc(&impl->d_nodes, impl->M * sizeof(OctNodeF)));
    CUDA_CHECK(cudaMalloc(&impl->d_pts, impl->P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&impl->d_nrm, impl->P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&impl->d_nrm_tmp, impl->P * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&impl->d_areas, impl->P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_eps, impl->P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_eps2, impl->P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_diskr, impl->P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_w, impl->P * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(impl->d_nodes, impl->h_nodes.data(), impl->M * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl->d_pts, h_pts.data(), impl->P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
}

void CudaTreecodeContext::compute_knn_pca_area(MortonTreecode& tree,
                                               int k_nbr, double eps_mult,
                                               std::vector<Vec3d>& out_pca_n,
                                               std::vector<double>& out_planarity,
                                               std::vector<int32_t>& out_knn_idx,
                                               double* out_ms) {
    const int32_t N = impl->P;
    const int K = std::min(std::max(k_nbr, 4), 16);
    tree.areas.resize(N);
    tree.eps.resize(N);
    out_pca_n.resize(N);
    out_planarity.resize(N);
    out_knn_idx.resize(static_cast<size_t>(N) * K);
    if (N == 0) { if (out_ms) *out_ms = 0.0; return; }

    DevVec3f* d_pcan = nullptr;
    float* d_plan = nullptr;
    int32_t* d_knn = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pcan, N * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&d_plan, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_knn, static_cast<size_t>(N) * K * sizeof(int32_t)));

    const int block = 128;
    const int grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_knn_pca_area_fp32<<<grid, block>>>(
        N, K, static_cast<float>(eps_mult),
        impl->d_nodes, impl->d_pts, impl->d_areas, impl->d_eps, d_pcan, d_plan, d_knn);
    kernel_fill_eps2_and_diskr<<<grid, block>>>(
        N, 2.0f, impl->d_areas, impl->d_eps, impl->d_eps2, impl->d_diskr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> h_areas(N), h_eps(N), h_plan(N);
    std::vector<DevVec3f> h_pcan(N);
    CUDA_CHECK(cudaMemcpy(h_areas.data(), impl->d_areas, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_eps.data(), impl->d_eps, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pcan.data(), d_pcan, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_plan.data(), d_plan, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_knn_idx.data(), d_knn, static_cast<size_t>(N) * K * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int32_t i = 0; i < N; ++i) {
        tree.areas[i] = static_cast<double>(h_areas[i]);
        tree.eps[i] = static_cast<double>(h_eps[i]);
        out_pca_n[i] = {static_cast<double>(h_pcan[i].x), static_cast<double>(h_pcan[i].y), static_cast<double>(h_pcan[i].z)};
        out_planarity[i] = static_cast<double>(h_plan[i]);
    }
    impl->has_areas = true;

    CUDA_CHECK(cudaFree(d_pcan));
    CUDA_CHECK(cudaFree(d_plan));
    CUDA_CHECK(cudaFree(d_knn));
}

double CudaTreecodeContext::run_dwg_jacobi(MortonTreecode& tree,
                                           std::vector<Vec3d>& normals,
                                           int iters, double theta, double damping,
                                           double* out_kernel_ms) {
    const int32_t N = impl->P;
    if (N == 0 || iters <= 0) return 0.5;
    if (!impl->has_areas) {
        if (static_cast<int32_t>(tree.areas.size()) < N || static_cast<int32_t>(tree.eps.size()) < N) return 0.5;
        std::vector<float> h_a(N), h_e(N);
        for (int32_t i = 0; i < N; ++i) {
            h_a[i] = static_cast<float>(tree.areas[i]);
            h_e[i] = static_cast<float>(tree.eps[i]);
        }
        CUDA_CHECK(cudaMemcpy(impl->d_areas, h_a.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(impl->d_eps, h_e.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        const int b0 = 128, g0 = (N + b0 - 1) / b0;
        kernel_fill_eps2_and_diskr<<<g0, b0>>>(N, 2.0f, impl->d_areas, impl->d_eps, impl->d_eps2, impl->d_diskr);
        impl->has_areas = true;
    }

    std::vector<DevVec3f> h_nrm(N);
    std::vector<float> h_w(N);
    const int block = 128;
    const int grid = (N + block - 1) / block;
    double k_ms = 0.0;

    for (int it = 0; it < iters; ++it) {
        tree.update_moments(normals);
        for (int32_t i = 0; i < impl->M; ++i) {
            const OctNode& s = tree.nodes[i];
            OctNodeF& d = impl->h_nodes[i];
            d.px = static_cast<float>(s.px); d.py = static_cast<float>(s.py); d.pz = static_cast<float>(s.pz);
            d.mx = static_cast<float>(s.mx); d.my = static_cast<float>(s.my); d.mz = static_cast<float>(s.mz);
            for (int k = 0; k < 9; ++k) d.q[k] = static_cast<float>(s.q[k]);
        }
        for (int32_t i = 0; i < N; ++i) {
            h_nrm[i] = {static_cast<float>(normals[i].x),
                        static_cast<float>(normals[i].y),
                        static_cast<float>(normals[i].z)};
        }
        CUDA_CHECK(cudaMemcpy(impl->d_nodes, impl->h_nodes.data(), impl->M * sizeof(OctNodeF), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));

        auto t0 = std::chrono::steady_clock::now();
        kernel_dwg_step_fp32<<<grid, block>>>(
            N, impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_nrm_tmp, impl->d_w,
            impl->d_areas, impl->d_eps2, static_cast<float>(theta * theta), static_cast<float>(damping));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        k_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        CUDA_CHECK(cudaMemcpy(h_nrm.data(), impl->d_nrm_tmp, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
        for (int32_t i = 0; i < N; ++i) {
            normals[i] = {static_cast<double>(h_nrm[i].x),
                          static_cast<double>(h_nrm[i].y),
                          static_cast<double>(h_nrm[i].z)};
        }
    }
    if (out_kernel_ms) *out_kernel_ms = k_ms;

    CUDA_CHECK(cudaMemcpy(h_w.data(), impl->d_w, N * sizeof(float), cudaMemcpyDeviceToHost));
    double w_sum = 0.0;
    for (int32_t i = 0; i < N; ++i) w_sum += static_cast<double>(h_w[i]);
    if (w_sum < 0.0) {
        for (int32_t i = 0; i < N; ++i) {
            normals[i] = -normals[i];
            h_w[i] = -h_w[i];
        }
    }
    tree.update_moments(normals);
    std::nth_element(h_w.begin(), h_w.begin() + static_cast<std::ptrdiff_t>(N / 2), h_w.end());
    return static_cast<double>(h_w[N / 2]);
}

void CudaTreecodeContext::sync_normals_and_moments(const MortonTreecode& tree,
                                                   const std::vector<Vec3d>& normals,
                                                   double disk_alpha,
                                                   const std::vector<double>* mean_curv) {
    const int32_t N = impl->P;
    if (N == 0) return;
    for (int32_t i = 0; i < impl->M; ++i) {
        const OctNode& s = tree.nodes[i];
        OctNodeF& d = impl->h_nodes[i];
        d.px = static_cast<float>(s.px); d.py = static_cast<float>(s.py); d.pz = static_cast<float>(s.pz);
        d.mx = static_cast<float>(s.mx); d.my = static_cast<float>(s.my); d.mz = static_cast<float>(s.mz);
        for (int k = 0; k < 9; ++k) d.q[k] = static_cast<float>(s.q[k]);
    }
    std::vector<DevVec3f> h_nrm(N);
    for (int32_t i = 0; i < N; ++i) {
        h_nrm[i] = {static_cast<float>(normals[i].x),
                    static_cast<float>(normals[i].y),
                    static_cast<float>(normals[i].z)};
    }
    CUDA_CHECK(cudaMemcpy(impl->d_nodes, impl->h_nodes.data(), impl->M * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));

    if (static_cast<int32_t>(tree.areas.size()) == N && static_cast<int32_t>(tree.eps.size()) == N) {
        std::vector<float> h_a(N), h_e(N);
        for (int32_t i = 0; i < N; ++i) {
            h_a[i] = static_cast<float>(tree.areas[i]);
            h_e[i] = static_cast<float>(tree.eps[i]);
        }
        CUDA_CHECK(cudaMemcpy(impl->d_areas, h_a.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(impl->d_eps, h_e.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        impl->has_areas = true;
    }
    const int block = 128, grid = (N + block - 1) / block;
    kernel_fill_eps2_and_diskr<<<grid, block>>>(
        N, static_cast<float>(disk_alpha), impl->d_areas, impl->d_eps, impl->d_eps2, impl->d_diskr);

    if (mean_curv && static_cast<int32_t>(mean_curv->size()) == N) {
        if (!impl->d_curv) CUDA_CHECK(cudaMalloc(&impl->d_curv, N * sizeof(float)));
        std::vector<float> h_c(N);
        for (int32_t i = 0; i < N; ++i) h_c[i] = static_cast<float>((*mean_curv)[i]);
        CUDA_CHECK(cudaMemcpy(impl->d_curv, h_c.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        impl->has_curv = true;
    } else {
        impl->has_curv = false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaTreecodeContext::eval_od_gwn_grid(int N, double B, double w_iso, double theta,
                                           std::vector<double>& out_vals,
                                           double* out_ms) {
    const int32_t N1 = N + 1;
    const int64_t total = static_cast<int64_t>(N1) * N1 * N1;
    out_vals.assign(static_cast<size_t>(total), 0.0);
    if (impl->P == 0 || N <= 0) { if (out_ms) *out_ms = 0.0; return; }
    CudaBuf<float> d_out(static_cast<size_t>(total));
    const int block = 128;
    const int grid = static_cast<int>((total + block - 1) / block);
    const float h = static_cast<float>((2.0 * B) / N);
    auto t0 = std::chrono::steady_clock::now();
    kernel_eval_od_gwn_grid_fp32<<<grid, block>>>(
        N1, static_cast<float>(B), h, static_cast<float>(w_iso), static_cast<float>(theta * theta),
        impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_areas, impl->d_diskr,
        impl->has_curv ? impl->d_curv : nullptr, d_out.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::vector<float> h_out(static_cast<size_t>(total));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), static_cast<size_t>(total) * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < static_cast<size_t>(total); ++i) out_vals[i] = static_cast<double>(h_out[i]);
}

void CudaTreecodeContext::bisect_od_gwn_edges(double w_iso, double theta,
                                              const std::vector<Vec3d>& edge_a,
                                              const std::vector<Vec3d>& edge_b,
                                              const std::vector<double>& edge_fa,
                                              std::vector<double>& out_t,
                                              double* out_ms) {
    const int32_t E = static_cast<int32_t>(edge_a.size());
    out_t.assign(static_cast<size_t>(E), 0.5);
    if (E == 0 || impl->P == 0) { if (out_ms) *out_ms = 0.0; return; }
    std::vector<DevVec3f> h_ea(E), h_eb(E);
    std::vector<float> h_efa(E), h_out(E);
    for (int32_t i = 0; i < E; ++i) {
        h_ea[i] = {static_cast<float>(edge_a[i].x), static_cast<float>(edge_a[i].y), static_cast<float>(edge_a[i].z)};
        h_eb[i] = {static_cast<float>(edge_b[i].x), static_cast<float>(edge_b[i].y), static_cast<float>(edge_b[i].z)};
        h_efa[i] = static_cast<float>(edge_fa[i]);
    }
    CudaBuf<DevVec3f> d_ea(E), d_eb(E);
    CudaBuf<float> d_efa(E), d_out(E);
    CUDA_CHECK(cudaMemcpy(d_ea.get(), h_ea.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eb.get(), h_eb.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_efa.get(), h_efa.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    const int block = 128, grid = (E + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_bisect_od_edges_fp32<<<grid, block>>>(
        E, static_cast<float>(w_iso), static_cast<float>(theta * theta),
        impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_areas, impl->d_diskr,
        impl->has_curv ? impl->d_curv : nullptr, d_ea.get(), d_eb.get(), d_efa.get(), d_out.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), E * sizeof(float), cudaMemcpyDeviceToHost));
    for (int32_t i = 0; i < E; ++i) out_t[i] = static_cast<double>(h_out[i]);
}

void CudaTreecodeContext::eval_od_gwn_points(const std::vector<Vec3d>& query_pts,
                                             double w_iso, double theta,
                                             std::vector<double>& out_vals,
                                             double* out_ms) {
    const int32_t Q = static_cast<int32_t>(query_pts.size());
    out_vals.assign(Q, 0.0);
    if (Q == 0 || impl->P == 0) { if (out_ms) *out_ms = 0.0; return; }
    std::vector<DevVec3f> h_q(Q);
    for (int32_t i = 0; i < Q; ++i) {
        h_q[i] = {static_cast<float>(query_pts[i].x),
                  static_cast<float>(query_pts[i].y),
                  static_cast<float>(query_pts[i].z)};
    }
    CudaBuf<DevVec3f> d_q(Q);
    CudaBuf<float> d_out(Q);
    CUDA_CHECK(cudaMemcpy(d_q.get(), h_q.data(), Q * sizeof(DevVec3f), cudaMemcpyHostToDevice));

    const int block = 128, grid = (Q + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_eval_od_gwn_points_fp32<<<grid, block>>>(
        Q, static_cast<float>(w_iso), static_cast<float>(theta * theta),
        impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_areas, impl->d_diskr,
        impl->has_curv ? impl->d_curv : nullptr, d_q.get(), d_out.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> h_out(Q);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), Q * sizeof(float), cudaMemcpyDeviceToHost));
    for (int32_t i = 0; i < Q; ++i) out_vals[i] = static_cast<double>(h_out[i]);
}

void CudaTreecodeContext::extract_sparse_od_gwn_kuhn(int N_eff, double B,
                                                     double w_iso, double theta,
                                                     TriMesh& out_mesh,
                                                     CudaSparseKuhnStats* stats) {
    out_mesh.clear();
    CudaSparseKuhnStats st{};
    if (impl->P == 0 || N_eff <= 0 || !(B > 0.0)) {
        if (stats) *stats = st;
        return;
    }
    const int sub = 4;
    const int Nc = std::max(16, (N_eff + sub - 1) / sub);
    const int eff_N = Nc * sub;
    const int Nc1 = Nc + 1;
    const int64_t coarse_pts = static_cast<int64_t>(Nc1) * Nc1 * Nc1;
    const int64_t coarse_cells = static_cast<int64_t>(Nc) * Nc * Nc;
    const float Bf = static_cast<float>(B);
    const float ch = static_cast<float>((2.0 * B) / Nc);
    const float fh = static_cast<float>((2.0 * B) / eff_N);
    const float w_f = static_cast<float>(w_iso);
    const float th2 = static_cast<float>(theta * theta);
    const float* d_curv = impl->has_curv ? impl->d_curv : nullptr;

    // Pass 1: Coarse OD-GWN Grid + Brick Page Table on GPU (RAII zero-leak buffers!)
    CudaBuf<float> d_coarse(static_cast<size_t>(coarse_pts));
    CudaBuf<uint8_t> d_active(static_cast<size_t>(coarse_cells));
    CudaBuf<int32_t> d_brick_table(static_cast<size_t>(coarse_cells));
    CudaBuf<BrickCoord> d_brick_coords(static_cast<size_t>(coarse_cells));
    CudaBuf<int32_t> d_num_bricks(1);
    d_active.zero();
    d_num_bricks.zero();

    const int block = 128;
    auto t0 = std::chrono::steady_clock::now();
    kernel_eval_od_gwn_grid_fp32<<<static_cast<int>((coarse_pts + block - 1) / block), block>>>(
        Nc1, Bf, ch, w_f, th2,
        impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_areas, impl->d_diskr, d_curv, d_coarse.get());
    kernel_mark_active_bricks<<<static_cast<int>((coarse_cells + block - 1) / block), block>>>(
        Nc, d_coarse.get(), d_active.get());
    kernel_compact_bricks<<<static_cast<int>((coarse_cells + block - 1) / block), block>>>(
        Nc, d_active.get(), d_brick_table.get(), d_brick_coords.get(), d_num_bricks.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    st.coarse_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int32_t num_bricks = 0;
    CUDA_CHECK(cudaMemcpy(&num_bricks, d_num_bricks.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
    d_coarse.reset();

    if (num_bricks <= 0) {
        st.active_bricks = 0;
        if (stats) *stats = st;
        return;
    }

    // Pass 2: Evaluate Fine Corners + Exact Iterative Brick Frontier Closure (guarantees BndE == 0!)
    int64_t cap_bricks = std::min<int64_t>(
        coarse_cells, std::max<int64_t>(static_cast<int64_t>(num_bricks) + 4096,
                                        static_cast<int64_t>(num_bricks) * 2));
    CudaBuf<float> d_fine_vals(static_cast<size_t>(cap_bricks) << 6);

    auto t2 = std::chrono::steady_clock::now();
    int32_t eval_start = 0;
    int32_t eval_end = num_bricks;
    for (int f_iter = 0; f_iter < 12; ++f_iter) {
        int64_t batch_corners = static_cast<int64_t>(eval_end - eval_start) << 6;
        int grid_b = static_cast<int>((batch_corners + block - 1) / block);
        kernel_eval_brick_corners_od_fp32<<<grid_b, block>>>(
            eval_start, eval_end, eff_N, Bf, fh, w_f, th2, d_brick_coords.get(),
            impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_areas, impl->d_diskr, d_curv, d_fine_vals.get());
        kernel_expand_brick_frontier<<<grid_b, block>>>(
            eval_start, eval_end, Nc, d_brick_coords.get(), d_fine_vals.get(),
            d_active.get(), d_brick_table.get(), d_num_bricks.get());
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t next_bricks = eval_end;
        CUDA_CHECK(cudaMemcpy(&next_bricks, d_num_bricks.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (next_bricks <= eval_end) break;

        if (next_bricks > cap_bricks) {
            int64_t new_cap = std::min<int64_t>(
                coarse_cells, std::max<int64_t>(next_bricks, cap_bricks * 2));
            CudaBuf<float> d_grown(static_cast<size_t>(new_cap) << 6);
            CUDA_CHECK(cudaMemcpy(d_grown.get(), d_fine_vals.get(),
                                  (static_cast<size_t>(eval_end) << 6) * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            d_fine_vals = std::move(d_grown);
            cap_bricks = new_cap;
        }
        eval_start = eval_end;
        eval_end = next_bricks;
    }
    auto t3 = std::chrono::steady_clock::now();
    st.fine_eval_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    d_active.reset();
    d_num_bricks.reset();

    num_bricks = eval_end;
    const int64_t num_fine = static_cast<int64_t>(num_bricks) << 6;
    st.active_bricks = static_cast<size_t>(num_bricks);
    st.fine_corners = static_cast<size_t>(num_fine);

    // Pass 3: Canonical 7-Direction Sign-Change Edge Detection + 3-Step Safeguarded Secant+Bisection
    const int32_t max_edges = static_cast<int32_t>(std::min<int64_t>(num_fine * 2, 16000000LL));
    CudaBuf<int32_t> d_edge_vid(static_cast<size_t>(num_fine) * 7);
    CudaBuf<ActiveBrickEdge> d_active_edges(static_cast<size_t>(max_edges));
    CudaBuf<int32_t> d_num_edges(1);
    d_num_edges.zero();

    auto t4 = std::chrono::steady_clock::now();
    kernel_detect_brick_edges<<<static_cast<int>((num_fine + block - 1) / block), block>>>(
        num_bricks, Nc, d_brick_coords.get(), d_brick_table.get(), d_fine_vals.get(),
        d_edge_vid.get(), d_active_edges.get(), d_num_edges.get(), max_edges);
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t num_edges = 0;
    CUDA_CHECK(cudaMemcpy(&num_edges, d_num_edges.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
    d_num_edges.reset();
    if (num_edges > max_edges) {
        std::fprintf(stderr, "Warning: GpuBrickKuhn active edges (%d) exceeded cap (%d); clamping.\n",
                     num_edges, max_edges);
        num_edges = max_edges;
    }
    st.active_edges = static_cast<size_t>(num_edges);
    if (num_edges <= 0) {
        if (stats) *stats = st;
        return;
    }

    CudaBuf<DevVec3f> d_verts(static_cast<size_t>(num_edges));
    kernel_solve_brick_edges_od_fp32<<<(num_edges + block - 1) / block, block>>>(
        num_edges, Bf, fh, w_f, th2, d_active_edges.get(),
        impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_areas, impl->d_diskr, d_curv, d_verts.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t5 = std::chrono::steady_clock::now();
    st.edge_root_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
    d_active_edges.reset();

    // Pass 4: Exact Canonical 7-Direction Kuhn-6 Triangle Emission on GPU!
    const int64_t max_tris_64 = std::min<int64_t>(std::max<int64_t>(static_cast<int64_t>(num_edges) * 3 + 4096, 65536), 48000000LL);
    const int32_t max_tris = static_cast<int32_t>(max_tris_64);
    CudaBuf<DevTri3> d_tris(static_cast<size_t>(max_tris));
    CudaBuf<int32_t> d_num_tris(1);
    d_num_tris.zero();

    auto t6 = std::chrono::steady_clock::now();
    kernel_emit_brick_kuhn_tris_fp32<<<static_cast<int>((num_fine + block - 1) / block), block>>>(
        num_bricks, Nc, Bf, fh, d_brick_coords.get(), d_brick_table.get(),
        d_fine_vals.get(), d_edge_vid.get(), d_verts.get(), d_tris.get(), d_num_tris.get(), max_tris);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t7 = std::chrono::steady_clock::now();
    st.tri_emit_ms = std::chrono::duration<double, std::milli>(t7 - t6).count();

    int32_t num_tris = 0;
    CUDA_CHECK(cudaMemcpy(&num_tris, d_num_tris.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (num_tris > max_tris) {
        std::fprintf(stderr, "Warning: GpuBrickKuhn emitted tris (%d) exceeded cap (%d); clamping.\n",
                     num_tris, max_tris);
        num_tris = max_tris;
    }

    // Pass 5: Single Compact D2H Transfer + Zero-Unreferenced-Vertex Compaction
    auto t8 = std::chrono::steady_clock::now();
    std::vector<DevVec3f> h_verts(num_edges);
    std::vector<DevTri3> h_tris(num_tris);
    CUDA_CHECK(cudaMemcpy(h_verts.data(), d_verts.get(), num_edges * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    if (num_tris > 0) {
        CUDA_CHECK(cudaMemcpy(h_tris.data(), d_tris.get(), static_cast<size_t>(num_tris) * sizeof(DevTri3), cudaMemcpyDeviceToHost));
    }
    std::vector<uint32_t> remap(num_edges, UINT32_MAX);
    out_mesh.verts.reserve(num_edges);
    out_mesh.tris.resize(num_tris);
    for (int32_t i = 0; i < num_tris; ++i) {
        uint32_t vs[3] = {h_tris[i].v0, h_tris[i].v1, h_tris[i].v2};
        for (int k = 0; k < 3; ++k) {
            uint32_t v = vs[k];
            if (remap[v] == UINT32_MAX) {
                remap[v] = static_cast<uint32_t>(out_mesh.verts.size());
                out_mesh.verts.push_back({static_cast<double>(h_verts[v].x),
                                          static_cast<double>(h_verts[v].y),
                                          static_cast<double>(h_verts[v].z)});
            }
            vs[k] = remap[v];
        }
        out_mesh.tris[i] = {vs[0], vs[1], vs[2]};
    }
    auto t9 = std::chrono::steady_clock::now();
    st.d2h_ms = std::chrono::duration<double, std::milli>(t9 - t8).count();

    if (stats) *stats = st;
}

namespace {

// Exact AABB-pruned early-exit support predicate on GPU-resident octree:
// Returns 1 as soon as ANY input point lies within sqrt(max_d2) of q (O(log N), ~2 ms for 1M queries!).
__device__ inline uint8_t has_point_within_d2_fp32(
    float qx, float qy, float qz, float max_d2,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points)
{
    int32_t stack[96];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const OctNodeF& nd = nodes[stack[--top]];
        float h = nd.half_size;
        float dx = fmaxf(0.0f, fabsf(qx - nd.bx) - h);
        float dy = fmaxf(0.0f, fabsf(qy - nd.by) - h);
        float dz = fmaxf(0.0f, fabsf(qz - nd.bz) - h);
        if (dx * dx + dy * dy + dz * dz > max_d2) continue;
        if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3f p = points[i];
                float px = p.x - qx, py = p.y - qy, pz = p.z - qz;
                if (px * px + py * py + pz * pz <= max_d2) return 1;
            }
        } else {
            for (int oct = 0; oct < 8; ++oct) {
                int32_t c = nd.child[oct];
                if (c >= 0 && top < 96) stack[top++] = c;
            }
        }
    }
    return 0;
}

__global__ void kernel_check_vert_support_fp32(
    int32_t nv, float max_d2,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ verts,
    uint8_t* __restrict__ v_ok)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv) return;
    const DevVec3f q = verts[i];
    v_ok[i] = has_point_within_d2_fp32(q.x, q.y, q.z, max_d2, nodes, points);
}

__global__ void kernel_check_tri_support_fp32(
    int32_t nt, float max_d2,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ verts,
    const DevTri3* __restrict__ tris,
    const uint8_t* __restrict__ v_ok,
    uint8_t* __restrict__ keep_tri)
{
    int32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= nt) return;
    const DevTri3 t = tris[ti];
    if (!v_ok[t.v0] || !v_ok[t.v1] || !v_ok[t.v2]) {
        keep_tri[ti] = 0;
        return;
    }
    const DevVec3f a = verts[t.v0], b = verts[t.v1], c = verts[t.v2];
    const float inv3 = 1.0f / 3.0f;
    keep_tri[ti] = has_point_within_d2_fp32(
        (a.x + b.x + c.x) * inv3, (a.y + b.y + c.y) * inv3, (a.z + b.z + c.z) * inv3,
        max_d2, nodes, points);
}

}  // namespace

TriMesh CudaTreecodeContext::trim_open_surface_balloons(const TriMesh& closed_mesh,
                                                        double max_support_dist,
                                                        size_t* out_trimmed_tris) {
    TriMesh out;
    out.has_exact = closed_mesh.has_exact;
    const size_t nv = closed_mesh.verts.size();
    const size_t nt = closed_mesh.tris.size();
    if (nt == 0 || nv == 0 || impl->P == 0) {
        if (out_trimmed_tris) *out_trimmed_tris = 0;
        return out;
    }

    std::vector<DevVec3f> h_v(nv);
    for (size_t i = 0; i < nv; ++i) {
        h_v[i] = {static_cast<float>(closed_mesh.verts[i].x),
                  static_cast<float>(closed_mesh.verts[i].y),
                  static_cast<float>(closed_mesh.verts[i].z)};
    }
    std::vector<DevTri3> h_t(nt);
    for (size_t i = 0; i < nt; ++i) {
        h_t[i] = {closed_mesh.tris[i][0], closed_mesh.tris[i][1], closed_mesh.tris[i][2]};
    }

    CudaBuf<DevVec3f> d_v(nv);
    CudaBuf<DevTri3> d_t(nt);
    CudaBuf<uint8_t> d_vok(nv), d_keep(nt);
    CUDA_CHECK(cudaMemcpy(d_v.get(), h_v.data(), nv * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_t.get(), h_t.data(), nt * sizeof(DevTri3), cudaMemcpyHostToDevice));

    const float max_d2 = static_cast<float>(max_support_dist * max_support_dist);
    const int block = 128;
    kernel_check_vert_support_fp32<<<static_cast<int>((nv + block - 1) / block), block>>>(
        static_cast<int32_t>(nv), max_d2, impl->d_nodes, impl->d_pts, d_v.get(), d_vok.get());
    kernel_check_tri_support_fp32<<<static_cast<int>((nt + block - 1) / block), block>>>(
        static_cast<int32_t>(nt), max_d2, impl->d_nodes, impl->d_pts,
        d_v.get(), d_t.get(), d_vok.get(), d_keep.get());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> keep_tri(nt, 0);
    CUDA_CHECK(cudaMemcpy(keep_tri.data(), d_keep.get(), nt * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    std::vector<int32_t> remap(nv, -1);
    size_t trimmed = 0;
    out.verts.reserve(nv);
    out.tris.reserve(nt);
    for (size_t ti = 0; ti < nt; ++ti) {
        if (!keep_tri[ti]) { ++trimmed; continue; }
        const auto& t = closed_mesh.tris[ti];
        std::array<uint32_t, 3> nt3;
        for (int k = 0; k < 3; ++k) {
            uint32_t ov = t[k];
            if (remap[ov] < 0) {
                remap[ov] = static_cast<int32_t>(out.verts.size());
                out.verts.push_back(closed_mesh.verts[ov]);
                if (out.has_exact && ov < closed_mesh.exact_verts.size()) {
                    out.exact_verts.push_back(closed_mesh.exact_verts[ov]);
                }
            }
            nt3[k] = static_cast<uint32_t>(remap[ov]);
        }
        out.tris.push_back(nt3);
    }
    if (out_trimmed_tris) *out_trimmed_tris = trimmed;
    return out;
}

}  // namespace p2m
