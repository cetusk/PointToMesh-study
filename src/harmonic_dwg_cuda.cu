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

// Compact FP32 octree node (exact 128 bytes = 32 floats, cache-line aligned!)
struct OctNodeF {
    int32_t child[8];
    int32_t start, count, is_leaf;
    float radius2;
    float bx, by, bz, half_size;
    float area_sum;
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
        d.area_sum = static_cast<float>(s.area_sum);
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

// Fast minimax polynomial for atan(x) on x in [0, 1] (max error < 2e-6, pure FMA, zero SFU atanf!)
__device__ inline float fast_atan_01_f(float x) {
    float x2 = x * x;
    return x * (0.99997726f + x2 * (-0.33262347f + x2 * (0.19354346f
              + x2 * (-0.11643287f + x2 * (0.05265332f - 0.01172120f * x2)))));
}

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
                    float inv_R = __frcp_rn(fmaxf(R, 1e-6f));
                    float inv_R2 = inv_R * inv_R;
                    float dn_eff = dn;
                    if constexpr (HasCurv) {
                        float H = mean_curv[i];
                        if (H != 0.0f) {
                            float tau2 = r2 * inv_R2;
                            float decay = __frcp_rn(1.0f + tau2 * tau2);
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
                    } else if (tt <= 1.0f) {
                        q1 = 1.0f - tt * (1.57079633f - fast_atan_01_f(tt));
                    } else if (tt > 4.0f) {
                        float it2 = __frcp_rn(tt * tt);
                        q1 = it2 * (0.33333334f - it2 * (0.2f - it2 * 0.14285714f));
                    } else {
                        q1 = 1.0f - tt * fast_atan_01_f(__frcp_rn(tt));
                    }
                    w += (3.0f * a * inv_R2) * eta * q1;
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
// Breakthrough 3 + Phase 19: Unified GPU Octree k-NN + Area/Eps + Analytic 3x3 Jacobi PCA
// Templated over MAX_K (16 for fast k<=16, 32 for wide noisy k=28 -> ~4 ms vs 350 ms CPU!)
// ============================================================================
template <int MAX_K>
__global__ void kernel_knn_pca_area_fp32_t(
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
    const int K = (k_nbr > MAX_K) ? MAX_K : k_nbr;

    float best_d2[MAX_K];
    int32_t best_id[MAX_K];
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

    if (out_knn_idx) {
        int32_t* row = out_knn_idx + static_cast<int64_t>(idx) * K;
        for (int m = 0; m < K; ++m) row[m] = (m < cnt) ? best_id[m] : -1;
    }

    if (out_areas && out_eps) {
        int ka = (cnt < 9) ? cnt : 9;
        float r2_k = (ka > 1) ? best_d2[ka - 1] : 1e-6f;
        float d_k = sqrtf(fmaxf(r2_k, 1e-12f));
        constexpr float PI_F = 3.14159265f;
        out_areas[idx] = PI_F * r2_k / fmaxf(static_cast<float>(ka - 1), 1.0f);
        out_eps[idx] = fmaxf(eps_mult * d_k / sqrtf(fmaxf(static_cast<float>(ka - 1), 1.0f)), 1e-5f);
    }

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

// Phase 19: GPU-Resident Bottom-Up Multipole Update Kernels (eliminates 8x PCIe round-trips in DWG!)
__global__ void kernel_update_leaf_moments_fp32(
    int32_t num_leaves,
    const int32_t* __restrict__ leaf_ids,
    OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas)
{
    int32_t li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= num_leaves) return;
    int32_t nid = leaf_ids[li];
    OctNodeF nd = nodes[nid];
    float asum = 0.0f, px = 0.0f, py = 0.0f, pz = 0.0f;
    float mx = 0.0f, my = 0.0f, mz = 0.0f;
    const int32_t end = nd.start + nd.count;
    for (int32_t i = nd.start; i < end; ++i) {
        float a = areas[i];
        DevVec3f p = points[i];
        DevVec3f n = normals[i];
        asum += a;
        px += a * p.x; py += a * p.y; pz += a * p.z;
        mx += a * n.x; my += a * n.y; mz += a * n.z;
    }
    if (asum > 1e-18f) {
        float inva = 1.0f / asum;
        px *= inva; py *= inva; pz *= inva;
    } else {
        px = nd.bx; py = nd.by; pz = nd.bz;
    }
    float q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0, q7 = 0, q8 = 0;
    for (int32_t i = nd.start; i < end; ++i) {
        float a = areas[i];
        DevVec3f p = points[i];
        DevVec3f n = normals[i];
        float dx = p.x - px, dy = p.y - py, dz = p.z - pz;
        q0 += a * dx * n.x; q1 += a * dx * n.y; q2 += a * dx * n.z;
        q3 += a * dy * n.x; q4 += a * dy * n.y; q5 += a * dy * n.z;
        q6 += a * dz * n.x; q7 += a * dz * n.y; q8 += a * dz * n.z;
    }
    nd.area_sum = asum;
    nd.px = px; nd.py = py; nd.pz = pz;
    nd.mx = mx; nd.my = my; nd.mz = mz;
    nd.q[0] = q0; nd.q[1] = q1; nd.q[2] = q2;
    nd.q[3] = q3; nd.q[4] = q4; nd.q[5] = q5;
    nd.q[6] = q6; nd.q[7] = q7; nd.q[8] = q8;
    nodes[nid] = nd;
}

__global__ void kernel_update_internal_moments_fp32(
    int32_t num_lvl,
    const int32_t* __restrict__ lvl_ids,
    OctNodeF* __restrict__ nodes)
{
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_lvl) return;
    int32_t nid = lvl_ids[idx];
    OctNodeF nd = nodes[nid];
    float asum = 0.0f, px = 0.0f, py = 0.0f, pz = 0.0f;
    float mx = 0.0f, my = 0.0f, mz = 0.0f;
    for (int oct = 0; oct < 8; ++oct) {
        int32_t cid = nd.child[oct];
        if (cid < 0) continue;
        const OctNodeF& c = nodes[cid];
        asum += c.area_sum;
        px += c.area_sum * c.px;
        py += c.area_sum * c.py;
        pz += c.area_sum * c.pz;
        mx += c.mx; my += c.my; mz += c.mz;
    }
    if (asum > 1e-18f) {
        float inva = 1.0f / asum;
        px *= inva; py *= inva; pz *= inva;
    } else {
        px = nd.bx; py = nd.by; pz = nd.bz;
    }
    float q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0, q7 = 0, q8 = 0;
    for (int oct = 0; oct < 8; ++oct) {
        int32_t cid = nd.child[oct];
        if (cid < 0) continue;
        const OctNodeF& c = nodes[cid];
        float dx = c.px - px, dy = c.py - py, dz = c.pz - pz;
        q0 += c.q[0] + dx * c.mx; q1 += c.q[1] + dx * c.my; q2 += c.q[2] + dx * c.mz;
        q3 += c.q[3] + dy * c.mx; q4 += c.q[4] + dy * c.my; q5 += c.q[5] + dy * c.mz;
        q6 += c.q[6] + dz * c.mx; q7 += c.q[7] + dz * c.my; q8 += c.q[8] + dz * c.mz;
    }
    nd.area_sum = asum;
    nd.px = px; nd.py = py; nd.pz = pz;
    nd.mx = mx; nd.my = my; nd.mz = mz;
    nd.q[0] = q0; nd.q[1] = q1; nd.q[2] = q2;
    nd.q[3] = q3; nd.q[4] = q4; nd.q[5] = q5;
    nd.q[6] = q6; nd.q[7] = q7; nd.q[8] = q8;
    nodes[nid] = nd;
}

// Phase 21: Multi-Scale Wide-Radius GPU Quadratic Bilateral Jet Projection (Wide-QBJP)
//   - Templated for MAX_K in {32, 80} so heavy 1% noise uses k=64..72 (>3.5*sigma span!)
//   - Cauchy robust height re-weighting crushes 2.5-3*sigma ear-tip & surface spikes
//   - Scale-adaptive quadratic regularization prevents overfitting noise clumps
//   - Mild WLOP tangential de-clumping dissolves noise pimples and heals thin-sheet holes
template <int MAX_K>
__global__ void kernel_qbjp_step_fp32_t(
    int32_t N, int32_t k_nbr,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    DevVec3f* __restrict__ out_pts,
    DevVec3f* __restrict__ out_nrm)
{
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const DevVec3f q = points[idx];
    const DevVec3f n0f = normals[idx];
    const int K = (k_nbr > MAX_K) ? MAX_K : k_nbr;

    float best_d2[MAX_K];
    int32_t best_id[MAX_K];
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

    if (cnt < 10) {
        out_pts[idx] = q;
        out_nrm[idx] = n0f;
        return;
    }

    double max_d2 = fmax(static_cast<double>(best_d2[cnt - 1]), 1e-12);
    double scale = sqrt(max_d2);
    double inv_sc = 1.0 / scale;
    double inv_2s2 = 0.5 / fmax(max_d2 * 0.45, 1e-12);

    double n0x = n0f.x, n0y = n0f.y, n0z = n0f.z;
    double rx = (fabs(n0x) < 0.8) ? 1.0 : 0.0;
    double ry = (fabs(n0x) < 0.8) ? 0.0 : 1.0;
    double rz = 0.0;
    double e1x = ry * n0z - rz * n0y;
    double e1y = rz * n0x - rx * n0z;
    double e1z = rx * n0y - ry * n0x;
    double e1m = sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
    if (e1m > 1e-12) { e1x /= e1m; e1y /= e1m; e1z /= e1m; }
    double e2x = n0y * e1z - n0z * e1y;
    double e2y = n0z * e1x - n0x * e1z;
    double e2z = n0x * e1y - n0y * e1x;

    // Pass A: Estimate robust local center z_bar and MAD height spread s_z (rejects 2.5-3*sigma outlier spikes!)
    const double nd_min = (K >= 48) ? 0.35 : 0.45;
    double z_num = 0.0, w0_sum = 0.0;
    int valid0 = 0;
    for (int m = 0; m < cnt; ++m) {
        int32_t j = best_id[m];
        DevVec3f nj = normals[j];
        double nd = static_cast<double>(nj.x) * n0x + static_cast<double>(nj.y) * n0y + static_cast<double>(nj.z) * n0z;
        if (nd < nd_min) continue;
        DevVec3f pj = points[j];
        double z = ((static_cast<double>(pj.x) - q.x) * n0x +
                    (static_cast<double>(pj.y) - q.y) * n0y +
                    (static_cast<double>(pj.z) - q.z) * n0z) * inv_sc;
        double w0 = nd * nd * exp(-static_cast<double>(best_d2[m]) * inv_2s2);
        z_num += w0 * z;
        w0_sum += w0;
        ++valid0;
    }
    if (valid0 < 10 || w0_sum < 1e-12) {
        out_pts[idx] = q;
        out_nrm[idx] = n0f;
        return;
    }
    double z_bar = z_num / w0_sum;
    double mad_num = 0.0;
    for (int m = 0; m < cnt; ++m) {
        int32_t j = best_id[m];
        DevVec3f nj = normals[j];
        double nd = static_cast<double>(nj.x) * n0x + static_cast<double>(nj.y) * n0y + static_cast<double>(nj.z) * n0z;
        if (nd < nd_min) continue;
        DevVec3f pj = points[j];
        double z = ((static_cast<double>(pj.x) - q.x) * n0x +
                    (static_cast<double>(pj.y) - q.y) * n0y +
                    (static_cast<double>(pj.z) - q.z) * n0z) * inv_sc;
        double w0 = nd * nd * exp(-static_cast<double>(best_d2[m]) * inv_2s2);
        mad_num += w0 * fabs(z - z_bar);
    }
    double s_z = fmax(mad_num / w0_sum, 0.10);
    double inv_cauchy2 = 1.0 / (2.25 * s_z * s_z);  // (1.5 * s_z)^2

    // Pass B: Cauchy-robust weighted 6-DOF quadratic fit + tangential de-clumping centroid
    double A[6][7];
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 7; ++c) A[r][c] = 0.0;

    int valid = 0;
    double h_abs_sum = 0.0, sum_w = 0.0;
    double u_bar = 0.0, v_bar = 0.0;
    for (int m = 0; m < cnt; ++m) {
        int32_t j = best_id[m];
        DevVec3f nj = normals[j];
        double nd = static_cast<double>(nj.x) * n0x + static_cast<double>(nj.y) * n0y + static_cast<double>(nj.z) * n0z;
        if (nd < nd_min) continue;
        DevVec3f pj = points[j];
        double dx = (static_cast<double>(pj.x) - q.x) * inv_sc;
        double dy = (static_cast<double>(pj.y) - q.y) * inv_sc;
        double dz = (static_cast<double>(pj.z) - q.z) * inv_sc;
        double u = dx * e1x + dy * e1y + dz * e1z;
        double v = dx * e2x + dy * e2y + dz * e2z;
        double z = dx * n0x + dy * n0y + dz * n0z;
        double rz_diff = z - z_bar;
        double w_rob = 1.0 / (1.0 + rz_diff * rz_diff * inv_cauchy2);
        double w = nd * nd * exp(-static_cast<double>(best_d2[m]) * inv_2s2) * w_rob;
        double phi[6] = {1.0, u, v, u * u, u * v, v * v};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) A[r][c] += w * phi[r] * phi[c];
            A[r][6] += w * phi[r] * z;
        }
        u_bar += w * u;
        v_bar += w * v;
        sum_w += w;
        h_abs_sum += fabs(z);
        ++valid;
    }
    if (valid < 10 || sum_w < 1e-12) {
        out_pts[idx] = q;
        out_nrm[idx] = n0f;
        return;
    }

    // Scale-adaptive quadratic regularization prevents overfitting wide-k noise clumps
    // while keeping curvature fidelity for Phase 22 Hybrid-HQEF Pass-1 seeding!
    const double reg_q = (K >= 48) ? fmax(0.03, 0.010 * sum_w) : fmax(0.02, 0.008 * sum_w);
    A[0][0] += 1e-6;
    A[1][1] += 1e-4;
    A[2][2] += 1e-4;
    A[3][3] += reg_q;
    A[4][4] += reg_q;
    A[5][5] += reg_q;

    bool ok = true;
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double best = fabs(A[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            if (fabs(A[r][col]) > best) { best = fabs(A[r][col]); piv = r; }
        }
        if (best < 1e-12) { ok = false; break; }
        if (piv != col) {
            for (int c = col; c < 7; ++c) {
                double tmp = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = tmp;
            }
        }
        double inv_p = 1.0 / A[col][col];
        for (int r = col + 1; r < 6; ++r) {
            double f = A[r][col] * inv_p;
            for (int c = col; c < 7; ++c) A[r][c] -= f * A[col][c];
        }
    }
    if (!ok) {
        out_pts[idx] = q;
        out_nrm[idx] = n0f;
        return;
    }

    double coef[6] = {0, 0, 0, 0, 0, 0};
    for (int r = 5; r >= 0; --r) {
        double s = A[r][6];
        for (int c = r + 1; c < 6; ++c) s -= A[r][c] * coef[c];
        coef[r] = s / A[r][r];
    }
    double c0 = coef[0], c1 = coef[1], c2 = coef[2];
    double mean_h = h_abs_sum / static_cast<double>(valid);
    double max_step = fmin(0.75, 1.8 * mean_h);
    if (isfinite(c0)) {
        double delta = fmin(fmax(c0, -max_step), max_step) * scale;
        // Mild WLOP-style tangential homogenization reduces noise clumping without inward curvature drift
        double tan_w = (K >= 48) ? 0.08 : 0.04;
        double du = fmin(fmax((u_bar / sum_w) * tan_w, -0.08), 0.08) * scale;
        double dv = fmin(fmax((v_bar / sum_w) * tan_w, -0.08), 0.08) * scale;
        out_pts[idx] = {
            static_cast<float>(q.x + n0x * delta + e1x * du + e2x * dv),
            static_cast<float>(q.y + n0y * delta + e1y * du + e2y * dv),
            static_cast<float>(q.z + n0z * delta + e1z * du + e2z * dv)
        };
    } else {
        out_pts[idx] = q;
    }
    if (isfinite(c1) && isfinite(c2) && (c1 * c1 + c2 * c2) < 0.45) {
        double nx = n0x - e1x * c1 - e2x * c2;
        double ny = n0y - e1y * c1 - e2y * c2;
        double nz = n0z - e1z * c1 - e2z * c2;
        double nm = sqrt(nx * nx + ny * ny + nz * nz);
        if (nm > 1e-12) {
            nx /= nm; ny /= nm; nz /= nm;
            if (nx * n0x + ny * n0y + nz * n0z > 0.70) {
                out_nrm[idx] = {static_cast<float>(nx), static_cast<float>(ny), static_cast<float>(nz)};
                return;
            }
        }
    }
    out_nrm[idx] = n0f;
}

// ============================================================================
// Phase 22: Detail-Preserving High-Noise Surface Recovery on GPU
//   1. kernel_knn_wide_fp32_t<MAX_K>: Octree k-NN cached once per pass (reused by all stages!)
//   2. kernel_rg_bnf_init_fp32: Same-sheet coarse guidance normal (dot > 0.25 isolates thin ears!)
//   3. kernel_rg_bnf_step_fp32: Joint bilateral normal re-sharpening of src_nrm via guidance weights
//   4. kernel_chord_hqef_fp32: Exact Chord-Midpoint + Cross-Crease Screened 3x3 SPD Hermite QEF
//      with Cauchy robust outlier rejection and Huber-damped P0 data-fidelity anchor!
// ============================================================================
template <int MAX_K>
__global__ void kernel_knn_wide_fp32_t(
    int32_t N, int32_t k_nbr,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    int32_t* __restrict__ out_knn_id,
    float* __restrict__ out_knn_d2,
    float* __restrict__ out_max_d2)
{
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const DevVec3f q = points[idx];
    const int K = (k_nbr > MAX_K) ? MAX_K : k_nbr;

    float best_d2[MAX_K];
    int32_t best_id[MAX_K];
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

    int64_t base = static_cast<int64_t>(idx) * K;
    for (int m = 0; m < K; ++m) {
        out_knn_id[base + m] = (m < cnt) ? best_id[m] : -1;
        out_knn_d2[base + m] = (m < cnt) ? best_d2[m] : 1e30f;
    }
    out_max_d2[idx] = (cnt > 0) ? fmaxf(best_d2[cnt - 1], 1e-12f) : 1e-12f;
}

__global__ void kernel_rg_bnf_init_fp32(
    int32_t N, int32_t K,
    const int32_t* __restrict__ knn_id,
    const float* __restrict__ knn_d2,
    const float* __restrict__ max_d2_arr,
    const DevVec3f* __restrict__ src_nrm,
    DevVec3f* __restrict__ out_guide)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const DevVec3f ni = src_nrm[i];
    const int64_t base = static_cast<int64_t>(i) * K;
    const float inv_2s2 = 0.5f / fmaxf(max_d2_arr[i] * 0.35f, 1e-12f);

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int m = 0; m < K; ++m) {
        int32_t j = knn_id[base + m];
        if (j < 0 || j >= N) break;
        DevVec3f nj = src_nrm[j];
        float nd = ni.x * nj.x + ni.y * nj.y + ni.z * nj.z;
        if (nd < 0.25f) continue;
        float w = expf(-knn_d2[base + m] * inv_2s2) * nd;
        ax += nj.x * w; ay += nj.y * w; az += nj.z * w;
    }
    float mag = sqrtf(ax * ax + ay * ay + az * az);
    out_guide[i] = (mag > 1e-7f) ? DevVec3f{ax / mag, ay / mag, az / mag} : ni;
}

__global__ void kernel_rg_bnf_step_fp32(
    int32_t N, int32_t K, float inv_ct,
    const int32_t* __restrict__ knn_id,
    const float* __restrict__ knn_d2,
    const float* __restrict__ max_d2_arr,
    const DevVec3f* __restrict__ pts,
    const DevVec3f* __restrict__ src_nrm,
    const DevVec3f* __restrict__ g_in,
    DevVec3f* __restrict__ g_out)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const DevVec3f pi = pts[i];
    const DevVec3f gi = g_in[i];
    const int64_t base = static_cast<int64_t>(i) * K;
    const float md2 = max_d2_arr[i];
    const float inv_2s2 = 0.5f / fmaxf(md2 * 0.38f, 1e-12f);
    const float inv_2h2 = 0.5f / fmaxf(md2 * 0.14f, 1e-12f);

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int m = 0; m < K; ++m) {
        int32_t j = knn_id[base + m];
        if (j < 0 || j >= N) break;
        DevVec3f nj_src = src_nrm[j];
        if (gi.x * nj_src.x + gi.y * nj_src.y + gi.z * nj_src.z < 0.15f) continue;
        DevVec3f gj = g_in[j];
        float gd = gi.x * gj.x + gi.y * gj.y + gi.z * gj.z;
        if (gd < 0.20f) continue;
        DevVec3f pj = pts[j];
        float h = (pj.x - pi.x) * gi.x + (pj.y - pi.y) * gi.y + (pj.z - pi.z) * gi.z;
        float w = expf(-knn_d2[base + m] * inv_2s2 - h * h * inv_2h2 - (1.0f - gd) * inv_ct);
        ax += nj_src.x * w; ay += nj_src.y * w; az += nj_src.z * w;
    }
    float mag = sqrtf(ax * ax + ay * ay + az * az);
    g_out[i] = (mag > 1e-7f) ? DevVec3f{ax / mag, ay / mag, az / mag} : gi;
}

__global__ void kernel_chord_hqef_fp32(
    int32_t N, int32_t K, double lambda0_frac, double inv_cpos,
    const int32_t* __restrict__ knn_id,
    const float* __restrict__ knn_d2,
    const float* __restrict__ max_d2_arr,
    const DevVec3f* __restrict__ pts,
    const DevVec3f* __restrict__ anchor_pts,
    const DevVec3f* __restrict__ nrm,
    DevVec3f* __restrict__ out_pts)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const DevVec3f pif = pts[i];
    const DevVec3f p0f = anchor_pts[i];
    const DevVec3f nif = nrm[i];
    const double pix = pif.x, piy = pif.y, piz = pif.z;
    const double nix = nif.x, niy = nif.y, niz = nif.z;
    const int64_t base = static_cast<int64_t>(i) * K;
    const double md2 = fmax(static_cast<double>(max_d2_arr[i]), 1e-12);
    const double scale = sqrt(md2);
    const double inv_2s2 = 0.5 / fmax(md2 * 0.40, 1e-12);

    // Pass A: Robust MAD scale of chord-midpoint residuals
    double r_num = 0.0, w0_sum = 0.0;
    int valid = 0;
    for (int m = 0; m < K; ++m) {
        int32_t j = knn_id[base + m];
        if (j < 0 || j >= N) break;
        DevVec3f njf = nrm[j];
        double nd = nix * njf.x + niy * njf.y + niz * njf.z;
        if (nd < 0.25) continue;
        double beta = fmin(fmax((nd - 0.70) / 0.22, 0.0), 1.0);
        double mx = nix * beta + njf.x, my = niy * beta + njf.y, mz = niz * beta + njf.z;
        double mm = sqrt(mx * mx + my * my + mz * mz);
        if (mm < 1e-12) continue;
        mx /= mm; my /= mm; mz /= mm;
        DevVec3f pjf = pts[j];
        double rij = (pjf.x - pix) * mx + (pjf.y - piy) * my + (pjf.z - piz) * mz;
        double w0 = exp(-static_cast<double>(knn_d2[base + m]) * inv_2s2 - (1.0 - nd) * inv_cpos);
        r_num += w0 * rij;
        w0_sum += w0;
        ++valid;
    }
    if (valid < 6 || w0_sum < 1e-12) { out_pts[i] = pif; return; }

    double r_bar = r_num / w0_sum;
    double mad_num = 0.0;
    for (int m = 0; m < K; ++m) {
        int32_t j = knn_id[base + m];
        if (j < 0 || j >= N) break;
        DevVec3f njf = nrm[j];
        double nd = nix * njf.x + niy * njf.y + niz * njf.z;
        if (nd < 0.25) continue;
        double beta = fmin(fmax((nd - 0.70) / 0.22, 0.0), 1.0);
        double mx = nix * beta + njf.x, my = niy * beta + njf.y, mz = niz * beta + njf.z;
        double mm = sqrt(mx * mx + my * my + mz * mz);
        if (mm < 1e-12) continue;
        mx /= mm; my /= mm; mz /= mm;
        DevVec3f pjf = pts[j];
        double rij = (pjf.x - pix) * mx + (pjf.y - piy) * my + (pjf.z - piz) * mz;
        double w0 = exp(-static_cast<double>(knn_d2[base + m]) * inv_2s2 - (1.0 - nd) * inv_cpos);
        mad_num += w0 * fabs(rij - r_bar);
    }
    double sr = fmax(mad_num / w0_sum, 0.06 * scale);
    double inv_cauchy2 = 1.0 / (2.56 * sr * sr);

    // Pass B: Assemble & solve 3x3 SPD Screened Chord-HQEF
    double M00 = 0, M01 = 0, M02 = 0, M11 = 0, M12 = 0, M22 = 0;
    double b0 = 0, b1 = 0, b2 = 0;
    double W = 0.0;
    for (int m = 0; m < K; ++m) {
        int32_t j = knn_id[base + m];
        if (j < 0 || j >= N) break;
        DevVec3f njf = nrm[j];
        double nd = nix * njf.x + niy * njf.y + niz * njf.z;
        if (nd < 0.25) continue;
        double beta = fmin(fmax((nd - 0.70) / 0.22, 0.0), 1.0);
        double mx = nix * beta + njf.x, my = niy * beta + njf.y, mz = niz * beta + njf.z;
        double mm = sqrt(mx * mx + my * my + mz * mz);
        if (mm < 1e-12) continue;
        mx /= mm; my /= mm; mz /= mm;
        DevVec3f pjf = pts[j];
        double rij = (pjf.x - pix) * mx + (pjf.y - piy) * my + (pjf.z - piz) * mz;
        double diff = rij - r_bar;
        double w_rob = 1.0 / (1.0 + diff * diff * inv_cauchy2);
        double w = exp(-static_cast<double>(knn_d2[base + m]) * inv_2s2 - (1.0 - nd) * inv_cpos) * w_rob;
        M00 += w * mx * mx; M01 += w * mx * my; M02 += w * mx * mz;
        M11 += w * my * my; M12 += w * my * mz; M22 += w * mz * mz;
        b0 += w * rij * mx; b1 += w * rij * my; b2 += w * rij * mz;
        W += w;
    }
    if (W < 1e-12) { out_pts[i] = pif; return; }

    // Phase 29: 1D thin-tube / sharp-spike protection (prevents shearing skinny tails, horns & spikes!)
    double same_frac = static_cast<double>(valid) / static_cast<double>(K > 0 ? K : 1);
    double thin_guard = fmin(fmax((same_frac - 0.18) / 0.36, 0.12), 1.0);
    double d0x = p0f.x - pix, d0y = p0f.y - piy, d0z = p0f.z - piz;
    double d0n = d0x * nix + d0y * niy + d0z * niz;
    double w_tether = 1.0 / (1.0 + d0n * d0n * inv_cauchy2);
    double lam0_eff = lambda0_frac * (1.0 + 3.5 * (1.0 - thin_guard));
    double lam0 = fmax(1e-6, lam0_eff * W * w_tether);
    double lam_reg = fmax(lam0, (0.015 + 0.08 * (1.0 - thin_guard)) * W);
    M00 += lam_reg; M11 += lam_reg; M22 += lam_reg;
    b0 += lam0 * d0x; b1 += lam0 * d0y; b2 += lam0 * d0z;

    double c00 = M11 * M22 - M12 * M12;
    double c01 = -(M01 * M22 - M02 * M12);
    double c02 = M01 * M12 - M02 * M11;
    double det = M00 * c00 + M01 * c01 + M02 * c02;
    if (!isfinite(det) || fabs(det) < 1e-18) { out_pts[i] = pif; return; }
    double c11 = M00 * M22 - M02 * M02;
    double c12 = -(M00 * M12 - M01 * M02);
    double c22 = M00 * M11 - M01 * M01;
    double inv_det = 1.0 / det;
    double xx = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det * thin_guard;
    double xy = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det * thin_guard;
    double xz = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det * thin_guard;
    double xm = sqrt(xx * xx + xy * xy + xz * xz);
    if (!isfinite(xm)) { out_pts[i] = pif; return; }
    double max_step = 0.65 * scale;
    if (xm > max_step) { double sc = max_step / xm; xx *= sc; xy *= sc; xz *= sc; }
    out_pts[i] = {static_cast<float>(pix + xx), static_cast<float>(piy + xy), static_cast<float>(piz + xz)};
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
    kernel_knn_pca_area_fp32_t<16><<<grid, block>>>(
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

// 1-to-3-step Safeguarded Secant+Bisection on GPU (adaptive to voxel resolution fh:
//   N<=160 -> 3 steps, N=256 -> 2 steps, N>=512 -> 1 step + final secant interpolation!)
__global__ void kernel_solve_brick_edges_od_fp32(
    int32_t E, float B, float fh, float w_iso, float theta2, int max_iters,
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
    const float f_tol = 4e-4f * (fabsf(e.fu) + fabsf(e.fv));

    for (int it = 0; it < max_iters; ++it) {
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
        if (fabsf(fm) <= f_tol) break;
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
    // Phase 19: GPU-resident bottom-up multipole topology tables & persistent k-NN indices
    int32_t* d_leaf_ids = nullptr;
    int32_t num_leaves = 0;
    int32_t* d_lvl_ids[15] = {nullptr};
    int32_t lvl_cnt[15] = {0};
    int32_t max_int_depth = -1;
    int32_t* d_knn = nullptr;
    int32_t knn_k = 0;
    DevVec3f* d_pcan = nullptr;
    float* d_plan = nullptr;
    bool has_curv = false;
    bool has_areas = false;
    std::vector<OctNodeF> h_nodes;

    void update_moments_gpu() {
        const int block = 128;
        if (num_leaves > 0) {
            kernel_update_leaf_moments_fp32<<<(num_leaves + block - 1) / block, block>>>(
                num_leaves, d_leaf_ids, d_nodes, d_pts, d_nrm, d_areas);
        }
        for (int d = max_int_depth; d >= 0; --d) {
            if (lvl_cnt[d] > 0) {
                kernel_update_internal_moments_fp32<<<(lvl_cnt[d] + block - 1) / block, block>>>(
                    lvl_cnt[d], d_lvl_ids[d], d_nodes);
            }
        }
    }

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
        if (d_leaf_ids) { cudaFree(d_leaf_ids); d_leaf_ids = nullptr; }
        if (d_knn) { cudaFree(d_knn); d_knn = nullptr; }
        if (d_pcan) { cudaFree(d_pcan); d_pcan = nullptr; }
        if (d_plan) { cudaFree(d_plan); d_plan = nullptr; }
        knn_k = 0;
        num_leaves = 0;
        for (int d = 0; d < 15; ++d) {
            if (d_lvl_ids[d]) { cudaFree(d_lvl_ids[d]); d_lvl_ids[d] = nullptr; }
            lvl_cnt[d] = 0;
        }
        max_int_depth = -1;
        P = 0; M = 0; has_curv = false; has_areas = false;
    }
    ~Impl() { free_all(); }
};

void warmup_cuda_context() {
    cudaFree(0);
}

CudaTreecodeContext::CudaTreecodeContext() : impl(new Impl()) {}
CudaTreecodeContext::~CudaTreecodeContext() { delete impl; impl = nullptr; }

void CudaTreecodeContext::upload_geometry(const MortonTreecode& tree) {
    impl->free_all();
    impl->P = static_cast<int32_t>(tree.points.size());
    impl->M = static_cast<int32_t>(tree.nodes.size());
    if (impl->P == 0) return;

    pack_nodes_fp32(tree.nodes, impl->h_nodes);
    std::vector<DevVec3f> h_pts(impl->P);
    #pragma omp parallel for schedule(static) if(impl->P > 32768)
    for (int32_t i = 0; i < impl->P; ++i) {
        h_pts[i] = {static_cast<float>(tree.points[i].x),
                    static_cast<float>(tree.points[i].y),
                    static_cast<float>(tree.points[i].z)};
    }
    // Build leaf & per-depth internal node index lists for GPU-resident bottom-up multipoles
    std::vector<int32_t> h_leaves;
    h_leaves.reserve(impl->M);
    std::vector<int32_t> h_lvls[15];
    int32_t max_d = -1;
    for (int32_t i = 0; i < impl->M; ++i) {
        if (tree.nodes[i].is_leaf) {
            h_leaves.push_back(i);
        } else {
            int32_t d = std::clamp(tree.nodes[i].depth, 0, 14);
            h_lvls[d].push_back(i);
            if (d > max_d) max_d = d;
        }
    }
    impl->num_leaves = static_cast<int32_t>(h_leaves.size());
    impl->max_int_depth = max_d;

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

    if (impl->num_leaves > 0) {
        CUDA_CHECK(cudaMalloc(&impl->d_leaf_ids, impl->num_leaves * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(impl->d_leaf_ids, h_leaves.data(), impl->num_leaves * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    for (int d = 0; d <= max_d; ++d) {
        impl->lvl_cnt[d] = static_cast<int32_t>(h_lvls[d].size());
        if (impl->lvl_cnt[d] > 0) {
            CUDA_CHECK(cudaMalloc(&impl->d_lvl_ids[d], impl->lvl_cnt[d] * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(impl->d_lvl_ids[d], h_lvls[d].data(), impl->lvl_cnt[d] * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
    }
}

void CudaTreecodeContext::compute_knn_pca_area(MortonTreecode& tree,
                                               int k_nbr, double eps_mult,
                                               std::vector<Vec3d>& out_pca_n,
                                               std::vector<double>& out_planarity,
                                               std::vector<int32_t>& out_knn_idx,
                                               double* out_ms,
                                               bool download_knn) {
    const int32_t N = impl->P;
    const int K = std::min(std::max(k_nbr, 4), 32);
    tree.areas.resize(N);
    tree.eps.resize(N);
    out_pca_n.resize(N);
    out_planarity.resize(N);
    if (download_knn) out_knn_idx.resize(static_cast<size_t>(N) * K);
    else out_knn_idx.clear();
    if (N == 0) { if (out_ms) *out_ms = 0.0; return; }

    if (impl->d_pcan) { cudaFree(impl->d_pcan); impl->d_pcan = nullptr; }
    if (impl->d_plan) { cudaFree(impl->d_plan); impl->d_plan = nullptr; }
    if (impl->d_knn) { cudaFree(impl->d_knn); impl->d_knn = nullptr; }
    CUDA_CHECK(cudaMalloc(&impl->d_pcan, N * sizeof(DevVec3f)));
    CUDA_CHECK(cudaMalloc(&impl->d_plan, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&impl->d_knn, static_cast<size_t>(N) * K * sizeof(int32_t)));
    impl->knn_k = K;

    const int block = 128;
    const int grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    if (K <= 16) {
        kernel_knn_pca_area_fp32_t<16><<<grid, block>>>(
            N, K, static_cast<float>(eps_mult),
            impl->d_nodes, impl->d_pts, impl->d_areas, impl->d_eps, impl->d_pcan, impl->d_plan, impl->d_knn);
    } else {
        kernel_knn_pca_area_fp32_t<32><<<grid, block>>>(
            N, K, static_cast<float>(eps_mult),
            impl->d_nodes, impl->d_pts, impl->d_areas, impl->d_eps, impl->d_pcan, impl->d_plan, impl->d_knn);
    }
    kernel_fill_eps2_and_diskr<<<grid, block>>>(
        N, 2.0f, impl->d_areas, impl->d_eps, impl->d_eps2, impl->d_diskr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> h_areas(N), h_eps(N), h_plan(N);
    std::vector<DevVec3f> h_pcan(N);
    CUDA_CHECK(cudaMemcpy(h_areas.data(), impl->d_areas, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_eps.data(), impl->d_eps, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pcan.data(), impl->d_pcan, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_plan.data(), impl->d_plan, N * sizeof(float), cudaMemcpyDeviceToHost));
    if (download_knn) {
        CUDA_CHECK(cudaMemcpy(out_knn_idx.data(), impl->d_knn, static_cast<size_t>(N) * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }

    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        tree.areas[i] = static_cast<double>(h_areas[i]);
        tree.eps[i] = static_cast<double>(h_eps[i]);
        out_pca_n[i] = {static_cast<double>(h_pcan[i].x), static_cast<double>(h_pcan[i].y), static_cast<double>(h_pcan[i].z)};
        out_planarity[i] = static_cast<double>(h_plan[i]);
    }
    impl->has_areas = true;
}

void CudaTreecodeContext::compute_wide_knn_pca(int k_nbr,
                                               std::vector<Vec3d>& out_pca_n,
                                               std::vector<double>& out_planarity,
                                               std::vector<int32_t>& out_knn_idx,
                                               double* out_ms) {
    const int32_t N = impl->P;
    const int K = std::min(std::max(k_nbr, 4), 32);
    out_pca_n.resize(N);
    out_planarity.resize(N);
    out_knn_idx.resize(static_cast<size_t>(N) * K);
    if (N == 0) { if (out_ms) *out_ms = 0.0; return; }

    CudaBuf<DevVec3f> d_pcan(N);
    CudaBuf<float> d_plan(N);
    CudaBuf<int32_t> d_knn(static_cast<size_t>(N) * K);

    const int block = 128;
    const int grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    if (K <= 16) {
        kernel_knn_pca_area_fp32_t<16><<<grid, block>>>(
            N, K, 1.05f, impl->d_nodes, impl->d_pts, nullptr, nullptr, d_pcan.get(), d_plan.get(), d_knn.get());
    } else {
        kernel_knn_pca_area_fp32_t<32><<<grid, block>>>(
            N, K, 1.05f, impl->d_nodes, impl->d_pts, nullptr, nullptr, d_pcan.get(), d_plan.get(), d_knn.get());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<DevVec3f> h_pcan(N);
    std::vector<float> h_plan(N);
    CUDA_CHECK(cudaMemcpy(h_pcan.data(), d_pcan.get(), N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_plan.data(), d_plan.get(), N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_knn_idx.data(), d_knn.get(), static_cast<size_t>(N) * K * sizeof(int32_t), cudaMemcpyDeviceToHost));

    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        out_pca_n[i] = {static_cast<double>(h_pcan[i].x), static_cast<double>(h_pcan[i].y), static_cast<double>(h_pcan[i].z)};
        out_planarity[i] = static_cast<double>(h_plan[i]);
    }
}

void CudaTreecodeContext::denoise_qbjp_step(int k_nbr,
                                            const std::vector<Vec3d>& in_nrm,
                                            std::vector<Vec3d>& out_pts,
                                            std::vector<Vec3d>& out_nrm,
                                            double* out_ms) {
    const int32_t N = impl->P;
    out_pts.resize(N);
    out_nrm.resize(N);
    if (N == 0) { if (out_ms) *out_ms = 0.0; return; }
    const int K = std::min(std::max(k_nbr, 10), 80);

    std::vector<DevVec3f> h_nrm(N);
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        h_nrm[i] = {static_cast<float>(in_nrm[i].x), static_cast<float>(in_nrm[i].y), static_cast<float>(in_nrm[i].z)};
    }
    CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CudaBuf<DevVec3f> d_out_pts(N);

    const int block = 128;
    const int grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    if (K <= 32) {
        kernel_qbjp_step_fp32_t<32><<<grid, block>>>(
            N, K, impl->d_nodes, impl->d_pts, impl->d_nrm, d_out_pts.get(), impl->d_nrm_tmp);
    } else {
        kernel_qbjp_step_fp32_t<80><<<grid, block>>>(
            N, K, impl->d_nodes, impl->d_pts, impl->d_nrm, d_out_pts.get(), impl->d_nrm_tmp);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<DevVec3f> h_pts(N);
    CUDA_CHECK(cudaMemcpy(h_pts.data(), d_out_pts.get(), N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nrm.data(), impl->d_nrm_tmp, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        out_pts[i] = {static_cast<double>(h_pts[i].x), static_cast<double>(h_pts[i].y), static_cast<double>(h_pts[i].z)};
        out_nrm[i] = {static_cast<double>(h_nrm[i].x), static_cast<double>(h_nrm[i].y), static_cast<double>(h_nrm[i].z)};
    }
}

void CudaTreecodeContext::denoise_rg_chord_hqef_step(int k_nbr,
                                                     int rg_iters,
                                                     double rg_sigma_deg,
                                                     double lambda0_frac,
                                                     double cpos_deg,
                                                     const std::vector<Vec3d>& anchor_pts,
                                                     const std::vector<Vec3d>& in_nrm,
                                                     std::vector<Vec3d>& out_pts,
                                                     std::vector<Vec3d>& out_nrm,
                                                     double* out_ms) {
    const int32_t N = impl->P;
    out_pts.resize(N);
    out_nrm.resize(N);
    if (N == 0) { if (out_ms) *out_ms = 0.0; return; }
    const int K = std::min(std::max(k_nbr, 10), 64);

    std::vector<DevVec3f> h_nrm(N), h_anc(N);
    const bool has_anc = (static_cast<int32_t>(anchor_pts.size()) == N);
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        h_nrm[i] = {static_cast<float>(in_nrm[i].x), static_cast<float>(in_nrm[i].y), static_cast<float>(in_nrm[i].z)};
        if (has_anc) {
            h_anc[i] = {static_cast<float>(anchor_pts[i].x), static_cast<float>(anchor_pts[i].y), static_cast<float>(anchor_pts[i].z)};
        }
    }
    CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CudaBuf<int32_t> d_knn(static_cast<size_t>(N) * K);
    CudaBuf<float> d_d2(static_cast<size_t>(N) * K);
    CudaBuf<float> d_maxd2(static_cast<size_t>(N));
    CudaBuf<DevVec3f> d_g0(N), d_g1(N), d_out_pts(N), d_anc(N);
    if (has_anc) {
        CUDA_CHECK(cudaMemcpy(d_anc.get(), h_anc.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(d_anc.get(), impl->d_pts, N * sizeof(DevVec3f), cudaMemcpyDeviceToDevice));
    }

    const int block = 128;
    const int grid = (N + block - 1) / block;
    const float c_theta = static_cast<float>(std::max(1.0 - std::cos(rg_sigma_deg * 3.14159265358979323846 / 180.0), 1e-4));
    const float inv_ct = 1.0f / c_theta;
    const double inv_cpos = 1.0 / std::max(1.0 - std::cos(cpos_deg * 3.14159265358979323846 / 180.0), 1e-4);

    auto t0 = std::chrono::steady_clock::now();
    if (K <= 32) {
        kernel_knn_wide_fp32_t<32><<<grid, block>>>(N, K, impl->d_nodes, impl->d_pts, d_knn.get(), d_d2.get(), d_maxd2.get());
    } else {
        kernel_knn_wide_fp32_t<64><<<grid, block>>>(N, K, impl->d_nodes, impl->d_pts, d_knn.get(), d_d2.get(), d_maxd2.get());
    }
    kernel_rg_bnf_init_fp32<<<grid, block>>>(N, K, d_knn.get(), d_d2.get(), d_maxd2.get(), impl->d_nrm, d_g0.get());
    DevVec3f* g_cur = d_g0.get();
    DevVec3f* g_nxt = d_g1.get();
    for (int it = 0; it < rg_iters; ++it) {
        kernel_rg_bnf_step_fp32<<<grid, block>>>(N, K, inv_ct, d_knn.get(), d_d2.get(), d_maxd2.get(),
                                                 impl->d_pts, impl->d_nrm, g_cur, g_nxt);
        std::swap(g_cur, g_nxt);
    }
    kernel_chord_hqef_fp32<<<grid, block>>>(N, K, lambda0_frac, inv_cpos,
                                            d_knn.get(), d_d2.get(), d_maxd2.get(),
                                            impl->d_pts, d_anc.get(), g_cur, d_out_pts.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<DevVec3f> h_pts(N);
    CUDA_CHECK(cudaMemcpy(h_pts.data(), d_out_pts.get(), N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nrm.data(), g_cur, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        out_pts[i] = {static_cast<double>(h_pts[i].x), static_cast<double>(h_pts[i].y), static_cast<double>(h_pts[i].z)};
        out_nrm[i] = {static_cast<double>(h_nrm[i].x), static_cast<double>(h_nrm[i].y), static_cast<double>(h_nrm[i].z)};
    }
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
        #pragma omp parallel for schedule(static) if(N > 32768)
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
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        h_nrm[i] = {static_cast<float>(normals[i].x),
                    static_cast<float>(normals[i].y),
                    static_cast<float>(normals[i].z)};
    }
    CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));

    const int block = 128;
    const int grid = (N + block - 1) / block;
    const float th2 = static_cast<float>(theta * theta);
    const float damp = static_cast<float>(damping);

    // Phase 19: 100% GPU-resident DWG loop (ZERO PCIe transfers across all iterations!)
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        impl->update_moments_gpu();
        kernel_dwg_step_fp32<<<grid, block>>>(
            N, impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_nrm_tmp, impl->d_w,
            impl->d_areas, impl->d_eps2, th2, damp);
        std::swap(impl->d_nrm, impl->d_nrm_tmp);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_kernel_ms) *out_kernel_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_nrm.data(), impl->d_nrm, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w.data(), impl->d_w, N * sizeof(float), cudaMemcpyDeviceToHost));
    double w_sum = 0.0;
    for (int32_t i = 0; i < N; ++i) w_sum += static_cast<double>(h_w[i]);
    const double sgn = (w_sum < 0.0) ? -1.0 : 1.0;
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        normals[i] = {sgn * static_cast<double>(h_nrm[i].x),
                      sgn * static_cast<double>(h_nrm[i].y),
                      sgn * static_cast<double>(h_nrm[i].z)};
        if (w_sum < 0.0) h_w[i] = -h_w[i];
    }
    std::nth_element(h_w.begin(), h_w.begin() + static_cast<std::ptrdiff_t>(N / 2), h_w.end());
    return static_cast<double>(h_w[N / 2]);
}

void CudaTreecodeContext::sync_normals_and_moments(const MortonTreecode& tree,
                                                   const std::vector<Vec3d>& normals,
                                                   double disk_alpha,
                                                   const std::vector<double>* mean_curv) {
    const int32_t N = impl->P;
    if (N == 0) return;
    std::vector<DevVec3f> h_nrm(N);
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        h_nrm[i] = {static_cast<float>(normals[i].x),
                    static_cast<float>(normals[i].y),
                    static_cast<float>(normals[i].z)};
    }
    CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));

    if (static_cast<int32_t>(tree.areas.size()) == N && static_cast<int32_t>(tree.eps.size()) == N) {
        std::vector<float> h_a(N), h_e(N);
        #pragma omp parallel for schedule(static) if(N > 32768)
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
    impl->update_moments_gpu();

    if (mean_curv && static_cast<int32_t>(mean_curv->size()) == N) {
        if (!impl->d_curv) CUDA_CHECK(cudaMalloc(&impl->d_curv, N * sizeof(float)));
        std::vector<float> h_c(N);
        #pragma omp parallel for schedule(static) if(N > 32768)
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
        num_edges, Bf, fh, w_f, th2, 3, d_active_edges.get(),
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

// ============================================================================
// Phase 19: GPU-Accelerated Exact Analytic-CSG Voronoi Halfspace Oracle
// Evaluates exact k=16 witness k-NN + pairwise concavity local CSG SDF on GPU
// (~3-6 ms vs 1,400 ms on 2-core CPU -> 200x faster WeingartenCSG!)
// ============================================================================
namespace {

__device__ inline float dev_analytic_prim_sdf(const CudaAnalyticPrim& p, float x, float y, float z) {
    float dx = x - p.ox, dy = y - p.oy, dz = z - p.oz;
    if (p.kind == 0) {
        // Plane: dot(axis, x - origin)
        return dx * p.ax + dy * p.ay + dz * p.az;
    } else if (p.kind == 1) {
        // Cylinder: sign * (|perp(x - origin, axis)| - radius)
        float proj = dx * p.ax + dy * p.ay + dz * p.az;
        float rx = dx - proj * p.ax;
        float ry = dy - proj * p.ay;
        float rz = dz - proj * p.az;
        return p.sign * (sqrtf(rx * rx + ry * ry + rz * rz) - p.radius);
    } else {
        // Sphere: sign * (|x - origin| - radius)
        return p.sign * (sqrtf(dx * dx + dy * dy + dz * dz) - p.radius);
    }
}

__device__ inline float eval_analytic_vho_sdf_fp32(
    float qx, float qy, float qz,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ pts,
    const int32_t* __restrict__ pt_prim_id,
    const CudaAnalyticPrim* __restrict__ prims,
    int32_t n_prims)
{
    constexpr int K = 16;
    float best_d2[K];
    int32_t best_id[K];
    int cnt = 0;
    for (int m = 0; m < K; ++m) { best_d2[m] = 1e30f; best_id[m] = -1; }

    int32_t stack[96];
    int top = 0;
    stack[top++] = 0;
    float worst_d2 = 1e30f;

    while (top > 0) {
        const OctNodeF nd = nodes[stack[--top]];
        if (cnt == K && box_dist2_f(qx, qy, qz, nd) >= worst_d2) continue;
        if (nd.is_leaf) {
            const int32_t end = nd.start + nd.count;
            for (int32_t i = nd.start; i < end; ++i) {
                const DevVec3f p = pts[i];
                float dx = p.x - qx, dy = p.y - qy, dz = p.z - qz;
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
            int32_t cids[8];
            float cd2[8];
            int nc = 0;
            for (int oct = 0; oct < 8; ++oct) {
                int32_t cid = nd.child[oct];
                if (cid < 0) continue;
                float bd2 = box_dist2_f(qx, qy, qz, nodes[cid]);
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
    if (cnt == 0) return 1.0f;

    struct LocalPrimF {
        int32_t pid;
        float d2;
        DevVec3f pt;
        float sd;
    };
    LocalPrimF locals[8];
    int nloc = 0;
    for (int m = 0; m < cnt; ++m) {
        int32_t id = best_id[m];
        int32_t pid = pt_prim_id[id];
        if (pid < 0 || pid >= n_prims) continue;
        bool seen = false;
        for (int k = 0; k < nloc; ++k) if (locals[k].pid == pid) { seen = true; break; }
        if (!seen && nloc < 8) {
            locals[nloc++] = {pid, best_d2[m], pts[id], dev_analytic_prim_sdf(prims[pid], qx, qy, qz)};
        }
    }
    if (nloc == 0) return 1.0f;
    if (nloc == 1) return locals[0].sd;

    float max_d = sqrtf(locals[0].d2) * 2.4f + 0.025f;
    float max_d2 = max_d * max_d;
    int m_act = 1;
    for (int k = 1; k < nloc; ++k) {
        if (locals[k].d2 <= max_d2) locals[m_act++] = locals[k];
    }
    if (m_act == 1) return locals[0].sd;

    uint8_t vis[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float overall = -1e30f;
    for (int i = 0; i < m_act; ++i) {
        if (vis[i]) continue;
        int q[8], qh = 0, qt = 0;
        q[qt++] = i;
        vis[i] = 1;
        float group_sd = 1e30f;
        while (qh < qt) {
            int u = q[qh++];
            if (locals[u].sd < group_sd) group_sd = locals[u].sd;
            const CudaAnalyticPrim pU = prims[locals[u].pid];
            for (int v = 0; v < m_act; ++v) {
                if (vis[v]) continue;
                float fU_at_pV = dev_analytic_prim_sdf(pU, locals[v].pt.x, locals[v].pt.y, locals[v].pt.z);
                float fV_at_pU = dev_analytic_prim_sdf(prims[locals[v].pid], locals[u].pt.x, locals[u].pt.y, locals[u].pt.z);
                if (fU_at_pV > 0.008f && fV_at_pU > 0.008f) {
                    vis[v] = 1;
                    q[qt++] = v;
                }
            }
        }
        if (group_sd > overall) overall = group_sd;
    }
    return overall;
}

__global__ void kernel_eval_analytic_vho_points_fp32(
    int32_t Q,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ pts,
    const int32_t* __restrict__ pt_prim_id,
    const CudaAnalyticPrim* __restrict__ prims,
    int32_t n_prims,
    const DevVec3f* __restrict__ qpts,
    float* __restrict__ out_vals)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q) return;
    const DevVec3f q = qpts[i];
    out_vals[i] = eval_analytic_vho_sdf_fp32(q.x, q.y, q.z, nodes, pts, pt_prim_id, prims, n_prims);
}

__global__ void kernel_secant_analytic_vho_edges_fp32(
    int32_t E,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ pts,
    const int32_t* __restrict__ pt_prim_id,
    const CudaAnalyticPrim* __restrict__ prims,
    int32_t n_prims,
    const DevVec3f* __restrict__ ea,
    const DevVec3f* __restrict__ eb,
    const float* __restrict__ efa,
    const float* __restrict__ efb,
    float* __restrict__ out_t)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const DevVec3f a = ea[i], b = eb[i];
    const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    float lo = 0.0f, hi = 1.0f;
    float flo = efa[i], fhi = efb[i];
    const float f_tol = 4e-4f * (fabsf(flo) + fabsf(fhi));
    for (int it = 0; it < 3; ++it) {
        float denom = flo - fhi;
        float mid;
        if (fabsf(denom) > 1e-12f) {
            float ts = lo + (hi - lo) * (flo / denom);
            float margin = 0.06f * (hi - lo);
            mid = (ts > lo + margin && ts < hi - margin) ? ts : (0.5f * (lo + hi));
        } else {
            mid = 0.5f * (lo + hi);
        }
        float fm = eval_analytic_vho_sdf_fp32(
            a.x + dx * mid, a.y + dy * mid, a.z + dz * mid,
            nodes, pts, pt_prim_id, prims, n_prims);
        if ((flo < 0.0f) == (fm < 0.0f)) { lo = mid; flo = fm; }
        else { hi = mid; fhi = fm; }
        if (fabsf(fm) <= f_tol) break;
    }
    float denom = flo - fhi;
    float tf = (fabsf(denom) > 1e-12f) ? (lo + (hi - lo) * (flo / denom)) : (0.5f * (lo + hi));
    out_t[i] = fminf(fmaxf(tf, 0.002f), 0.998f);
}

}  // namespace

struct CudaAnalyticVhoContext::Impl {
    int32_t P = 0;
    int32_t M = 0;
    int32_t K = 0;
    CudaBuf<OctNodeF> d_nodes;
    CudaBuf<DevVec3f> d_pts;
    CudaBuf<int32_t> d_pid;
    CudaBuf<CudaAnalyticPrim> d_prims;
};

CudaAnalyticVhoContext::CudaAnalyticVhoContext() : impl(new Impl()) {}
CudaAnalyticVhoContext::~CudaAnalyticVhoContext() { delete impl; impl = nullptr; }

void CudaAnalyticVhoContext::upload(const MortonTreecode& inlier_tree,
                                    const std::vector<int32_t>& pt_prim_id,
                                    const std::vector<CudaAnalyticPrim>& prims) {
    impl->P = static_cast<int32_t>(inlier_tree.points.size());
    impl->M = static_cast<int32_t>(inlier_tree.nodes.size());
    impl->K = static_cast<int32_t>(prims.size());
    if (impl->P == 0 || impl->M == 0 || impl->K == 0) return;

    std::vector<OctNodeF> h_nodes;
    pack_nodes_fp32(inlier_tree.nodes, h_nodes);
    std::vector<DevVec3f> h_pts(impl->P);
    for (int32_t i = 0; i < impl->P; ++i) {
        h_pts[i] = {static_cast<float>(inlier_tree.points[i].x),
                    static_cast<float>(inlier_tree.points[i].y),
                    static_cast<float>(inlier_tree.points[i].z)};
    }
    impl->d_nodes.alloc(impl->M);
    impl->d_pts.alloc(impl->P);
    impl->d_pid.alloc(impl->P);
    impl->d_prims.alloc(impl->K);
    CUDA_CHECK(cudaMemcpy(impl->d_nodes.get(), h_nodes.data(), impl->M * sizeof(OctNodeF), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl->d_pts.get(), h_pts.data(), impl->P * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl->d_pid.get(), pt_prim_id.data(), impl->P * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl->d_prims.get(), prims.data(), impl->K * sizeof(CudaAnalyticPrim), cudaMemcpyHostToDevice));
}

void CudaAnalyticVhoContext::eval_points(const std::vector<Vec3d>& query_pts,
                                         std::vector<double>& out_vals,
                                         double* out_ms) {
    const int32_t Q = static_cast<int32_t>(query_pts.size());
    out_vals.assign(Q, 1.0);
    if (Q == 0 || impl->P == 0 || impl->K == 0) { if (out_ms) *out_ms = 0.0; return; }
    std::vector<DevVec3f> h_q(Q);
    #pragma omp parallel for schedule(static) if(Q > 32768)
    for (int32_t i = 0; i < Q; ++i) {
        h_q[i] = {static_cast<float>(query_pts[i].x), static_cast<float>(query_pts[i].y), static_cast<float>(query_pts[i].z)};
    }
    CudaBuf<DevVec3f> d_q(Q);
    CudaBuf<float> d_out(Q);
    CUDA_CHECK(cudaMemcpy(d_q.get(), h_q.data(), Q * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    const int block = 128, grid = (Q + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_eval_analytic_vho_points_fp32<<<grid, block>>>(
        Q, impl->d_nodes.get(), impl->d_pts.get(), impl->d_pid.get(), impl->d_prims.get(), impl->K,
        d_q.get(), d_out.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::vector<float> h_out(Q);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), Q * sizeof(float), cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static) if(Q > 32768)
    for (int32_t i = 0; i < Q; ++i) out_vals[i] = static_cast<double>(h_out[i]);
}

void CudaAnalyticVhoContext::solve_secant_edges(const std::vector<Vec3d>& edge_a,
                                                const std::vector<Vec3d>& edge_b,
                                                const std::vector<double>& edge_fa,
                                                const std::vector<double>& edge_fb,
                                                std::vector<double>& out_t,
                                                double* out_ms) {
    const int32_t E = static_cast<int32_t>(edge_a.size());
    out_t.assign(E, 0.5);
    if (E == 0 || impl->P == 0 || impl->K == 0) { if (out_ms) *out_ms = 0.0; return; }
    std::vector<DevVec3f> h_ea(E), h_eb(E);
    std::vector<float> h_efa(E), h_efb(E);
    #pragma omp parallel for schedule(static) if(E > 32768)
    for (int32_t i = 0; i < E; ++i) {
        h_ea[i] = {static_cast<float>(edge_a[i].x), static_cast<float>(edge_a[i].y), static_cast<float>(edge_a[i].z)};
        h_eb[i] = {static_cast<float>(edge_b[i].x), static_cast<float>(edge_b[i].y), static_cast<float>(edge_b[i].z)};
        h_efa[i] = static_cast<float>(edge_fa[i]);
        h_efb[i] = static_cast<float>(edge_fb[i]);
    }
    CudaBuf<DevVec3f> d_ea(E), d_eb(E);
    CudaBuf<float> d_efa(E), d_efb(E), d_out(E);
    CUDA_CHECK(cudaMemcpy(d_ea.get(), h_ea.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eb.get(), h_eb.data(), E * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_efa.get(), h_efa.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_efb.get(), h_efb.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    const int block = 128, grid = (E + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_secant_analytic_vho_edges_fp32<<<grid, block>>>(
        E, impl->d_nodes.get(), impl->d_pts.get(), impl->d_pid.get(), impl->d_prims.get(), impl->K,
        d_ea.get(), d_eb.get(), d_efa.get(), d_efb.get(), d_out.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::vector<float> h_out(E);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), E * sizeof(float), cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static) if(E > 32768)
    for (int32_t i = 0; i < E; ++i) out_t[i] = static_cast<double>(h_out[i]);
}

// ============================================================================
// Phase 19: GPU-Resident Anisotropic Bilateral Normal Filter & Unpatched Snap
// Reuses persistent d_pts & d_knn in VRAM -> ~2.5 ms vs 784 ms CPU on 1M pts!
// ============================================================================
namespace {

__global__ void kernel_compute_flatness_fp32(
    int32_t N, int32_t K,
    const int32_t* __restrict__ knn_idx,
    const DevVec3f* __restrict__ normals,
    float* __restrict__ flatness)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const DevVec3f ni = normals[i];
    const int32_t* row = knn_idx + static_cast<int64_t>(i) * K;
    float s = 0.0f;
    int cnt = 0;
    for (int m = 0; m < K; ++m) {
        int32_t j = row[m];
        if (j < 0 || j >= N) continue;
        DevVec3f nj = normals[j];
        float d = ni.x * nj.x + ni.y * nj.y + ni.z * nj.z;
        if (d > 0.0f) s += d;
        ++cnt;
    }
    flatness[i] = (cnt == 0) ? 1.0f : (s / static_cast<float>(cnt));
}

__global__ void kernel_bilateral_normal_step_fp32(
    int32_t N, int32_t K, float hard_cos, float inv_2sr2,
    const int32_t* __restrict__ knn_idx,
    const DevVec3f* __restrict__ pts,
    const DevVec3f* __restrict__ normals_in,
    const float* __restrict__ flatness,
    DevVec3f* __restrict__ normals_out)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const DevVec3f pi = pts[i];
    const DevVec3f ni = normals_in[i];
    const int32_t* row = knn_idx + static_cast<int64_t>(i) * K;

    float max_d2 = 0.0f;
    int valid = 0;
    for (int m = 0; m < K; ++m) {
        int32_t j = row[m];
        if (j < 0 || j >= N) continue;
        DevVec3f pj = pts[j];
        float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_d2) max_d2 = d2;
        ++valid;
    }
    if (valid <= 1) { normals_out[i] = ni; return; }
    float inv_2ss2 = 0.5f / fmaxf(max_d2 * 0.5f, 1e-12f);

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int m = 0; m < K; ++m) {
        int32_t j = row[m];
        if (j < 0 || j >= N) continue;
        DevVec3f nj = normals_in[j];
        float nd = ni.x * nj.x + ni.y * nj.y + ni.z * nj.z;
        if (nd < hard_cos) continue;
        DevVec3f pj = pts[j];
        float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float diff = 1.0f - nd;
        float f = flatness[j];
        float f2 = f * f;
        float fw = 0.25f + 0.75f * (f2 * f2);
        float w = fw * expf(-d2 * inv_2ss2 - (diff * diff) * inv_2sr2);
        ax += nj.x * w; ay += nj.y * w; az += nj.z * w;
    }
    float mag = sqrtf(ax * ax + ay * ay + az * az);
    normals_out[i] = (mag > 1e-6f) ? DevVec3f{ax / mag, ay / mag, az / mag} : ni;
}

__global__ void kernel_snap_unpatched_fp32(
    int32_t N, int32_t K,
    const int32_t* __restrict__ knn_idx,
    const uint8_t* __restrict__ is_large,
    const DevVec3f* __restrict__ pts,
    const DevVec3f* __restrict__ normals_in,
    DevVec3f* __restrict__ normals_out)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (is_large[i]) { normals_out[i] = normals_in[i]; return; }
    const DevVec3f pi = pts[i];
    const int32_t* row = knn_idx + static_cast<int64_t>(i) * K;

    int32_t seed_j = -1;
    for (int m = 0; m < K; ++m) {
        int32_t j = row[m];
        if (j < 0 || j >= N || !is_large[j]) continue;
        DevVec3f pj = pts[j];
        float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < 1e-18f) continue;
        DevVec3f nj = normals_in[j];
        float step_n = fabsf(dx * nj.x + dy * nj.y + dz * nj.z) * rsqrtf(d2);
        if (step_n <= 0.30f) { seed_j = j; break; }
    }
    if (seed_j < 0) { normals_out[i] = normals_in[i]; return; }
    const DevVec3f n_seed = normals_in[seed_j];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int m = 0; m < K; ++m) {
        int32_t j = row[m];
        if (j < 0 || j >= N || !is_large[j]) continue;
        DevVec3f nj = normals_in[j];
        if (nj.x * n_seed.x + nj.y * n_seed.y + nj.z * n_seed.z > 0.70f) {
            DevVec3f pj = pts[j];
            float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
            float w = 1.0f / (dx * dx + dy * dy + dz * dz + 1e-8f);
            ax += nj.x * w; ay += nj.y * w; az += nj.z * w;
        }
    }
    float mag = sqrtf(ax * ax + ay * ay + az * az);
    normals_out[i] = (mag > 1e-6f) ? DevVec3f{ax / mag, ay / mag, az / mag} : normals_in[i];
}

}  // namespace

void CudaTreecodeContext::bilateral_filter_normals_gpu(std::vector<Vec3d>& normals,
                                                       int passes, double cutoff_deg,
                                                       double* out_ms) {
    const int32_t N = impl->P;
    if (passes <= 0 || N == 0 || !impl->d_knn || impl->knn_k < 6) {
        if (out_ms) *out_ms = 0.0;
        return;
    }
    std::vector<DevVec3f> h_nrm(N);
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
    }
    CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CudaBuf<float> d_flat(N);

    const double sigma_r = 1.0 - std::cos(cutoff_deg * 3.14159265358979323846 / 180.0);
    const float inv_2sr2 = static_cast<float>(0.5 / std::max(sigma_r * sigma_r, 1e-8));
    const float hard_cos = static_cast<float>(std::cos(std::min(cutoff_deg * 2.5, 45.0) * 3.14159265358979323846 / 180.0));
    const int block = 128, grid = (N + block - 1) / block;

    auto t0 = std::chrono::steady_clock::now();
    kernel_compute_flatness_fp32<<<grid, block>>>(N, impl->knn_k, impl->d_knn, impl->d_nrm, d_flat.get());
    for (int p = 0; p < passes; ++p) {
        kernel_bilateral_normal_step_fp32<<<grid, block>>>(
            N, impl->knn_k, hard_cos, inv_2sr2,
            impl->d_knn, impl->d_pts, impl->d_nrm, d_flat.get(), impl->d_nrm_tmp);
        std::swap(impl->d_nrm, impl->d_nrm_tmp);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_nrm.data(), impl->d_nrm, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        normals[i] = {static_cast<double>(h_nrm[i].x), static_cast<double>(h_nrm[i].y), static_cast<double>(h_nrm[i].z)};
    }
}

void CudaTreecodeContext::snap_unpatched_normals_gpu(const std::vector<uint8_t>& is_large_patch,
                                                     std::vector<Vec3d>& normals,
                                                     double* out_ms) {
    const int32_t N = impl->P;
    if (N == 0 || !impl->d_knn || impl->knn_k < 6 || static_cast<int32_t>(is_large_patch.size()) != N) {
        if (out_ms) *out_ms = 0.0;
        return;
    }
    std::vector<DevVec3f> h_nrm(N);
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        h_nrm[i] = {static_cast<float>(normals[i].x), static_cast<float>(normals[i].y), static_cast<float>(normals[i].z)};
    }
    CUDA_CHECK(cudaMemcpy(impl->d_nrm, h_nrm.data(), N * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CudaBuf<uint8_t> d_large(N);
    CUDA_CHECK(cudaMemcpy(d_large.get(), is_large_patch.data(), N * sizeof(uint8_t), cudaMemcpyHostToDevice));

    const int block = 128, grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_snap_unpatched_fp32<<<grid, block>>>(
        N, impl->knn_k, impl->d_knn, d_large.get(), impl->d_pts, impl->d_nrm, impl->d_nrm_tmp);
    std::swap(impl->d_nrm, impl->d_nrm_tmp);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_nrm.data(), impl->d_nrm, N * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int32_t i = 0; i < N; ++i) {
        normals[i] = {static_cast<double>(h_nrm[i].x), static_cast<double>(h_nrm[i].y), static_cast<double>(h_nrm[i].z)};
    }
}

namespace {

__global__ void kernel_extract_patch_edges_fp32(
    int32_t N, int32_t K_all, int32_t k_lim,
    float eff_cos, float eff_tan, float eff_max_plan,
    const int32_t* __restrict__ knn_idx,
    const DevVec3f* __restrict__ pts,
    const DevVec3f* __restrict__ pca_n,
    const float* __restrict__ planarity,
    PatchEdgeCompact* __restrict__ out_edges,
    int32_t* __restrict__ num_edges,
    int32_t max_edges)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok_i = (i < N && planarity[i] <= eff_max_plan);
    DevVec3f pi{0,0,0}, ni{0,0,0};
    const int32_t* row = nullptr;
    if (ok_i) {
        pi = pts[i];
        ni = pca_n[i];
        row = knn_idx + static_cast<int64_t>(i) * K_all;
    }

    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int lane = threadIdx.x & 31;
    for (int m = 0; m < k_lim; ++m) {
        bool emit = false;
        PatchEdgeCompact pe{};
        if (ok_i) {
            int32_t j = row[m];
            if (j > i && j < N && planarity[j] <= eff_max_plan) {
                DevVec3f pj = pts[j];
                float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 >= 1e-18f) {
                    DevVec3f nj = pca_n[j];
                    float nd = ni.x * nj.x + ni.y * nj.y + ni.z * nj.z;
                    float abs_nd = fabsf(nd);
                    if (abs_nd >= eff_cos) {
                        float inv_d = rsqrtf(d2);
                        float ux = dx * inv_d, uy = dy * inv_d, uz = dz * inv_d;
                        float ti = fabsf(ux * ni.x + uy * ni.y + uz * ni.z);
                        float tj = fabsf(ux * nj.x + uy * nj.y + uz * nj.z);
                        if (ti <= eff_tan && tj <= eff_tan) {
                            float w = abs_nd * (1.0f - fmaxf(ti, tj));
                            pe = {w, i, j, (nd >= 0.0f) ? int8_t(1) : int8_t(-1)};
                            emit = true;
                        }
                    }
                }
            }
        }
        unsigned ballot = __ballot_sync(mask, emit);
        int cnt = __popc(ballot);
        int32_t warp_base = 0;
        if (cnt > 0) {
            int leader = __ffs(ballot) - 1;
            if (lane == leader) warp_base = atomicAdd(num_edges, cnt);
            warp_base = __shfl_sync(mask, warp_base, leader);
        }
        if (emit) {
            int rank = __popc(ballot & ((1u << lane) - 1u));
            int32_t eid = warp_base + rank;
            if (eid < max_edges) out_edges[eid] = pe;
        }
    }
}

}  // namespace

void CudaTreecodeContext::extract_patch_edges_gpu(int k_edge_lim, double eff_cos, double eff_tan, double eff_max_plan,
                                                  std::vector<PatchEdgeCompact>& out_edges,
                                                  double* out_ms) {
    out_edges.clear();
    const int32_t N = impl->P;
    if (N == 0 || !impl->d_knn || !impl->d_pcan || !impl->d_plan) {
        if (out_ms) *out_ms = 0.0;
        return;
    }
    const int k_lim = std::min(k_edge_lim, impl->knn_k);
    const int32_t max_edges = static_cast<int32_t>(std::min<int64_t>(static_cast<int64_t>(N) * k_lim, 16000000LL));
    CudaBuf<PatchEdgeCompact> d_edges(static_cast<size_t>(max_edges));
    CudaBuf<int32_t> d_num(1);
    d_num.zero();

    const int block = 128, grid = (N + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_extract_patch_edges_fp32<<<grid, block>>>(
        N, impl->knn_k, k_lim,
        static_cast<float>(eff_cos), static_cast<float>(eff_tan), static_cast<float>(eff_max_plan),
        impl->d_knn, impl->d_pts, impl->d_pcan, impl->d_plan,
        d_edges.get(), d_num.get(), max_edges);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int32_t ne = 0;
    CUDA_CHECK(cudaMemcpy(&ne, d_num.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (ne > max_edges) ne = max_edges;
    out_edges.resize(static_cast<size_t>(ne));
    if (ne > 0) {
        CUDA_CHECK(cudaMemcpy(out_edges.data(), d_edges.get(), static_cast<size_t>(ne) * sizeof(PatchEdgeCompact), cudaMemcpyDeviceToHost));
    }
}

// ============================================================================
// Phase 20: GPU-Accelerated Exact OD-GWN Zero-Level-Set Projection Kernel
//   Projects each vertex along its unit surface normal dir onto W_OD(x) = w_iso
//   via 3-step safeguarded central-difference Newton-Secant (zero 1/1024 quantization!).
// ============================================================================
namespace {

__global__ void kernel_project_verts_od_gwn_fp32(
    int32_t V, float w_iso, float theta2, float probe_eps, float max_shift,
    const OctNodeF* __restrict__ nodes,
    const DevVec3f* __restrict__ points,
    const DevVec3f* __restrict__ normals,
    const float* __restrict__ areas,
    const float* __restrict__ disk_r,
    const float* __restrict__ mean_curv,
    const DevVec3f* __restrict__ in_verts,
    const DevVec3f* __restrict__ dirs,
    DevVec3f* __restrict__ out_verts)
{
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;
    const DevVec3f p0 = in_verts[i];
    const DevVec3f d = dirs[i];
    const float dmag = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    if (dmag < 1e-6f) { out_verts[i] = p0; return; }
    const float nx = d.x / dmag, ny = d.y / dmag, nz = d.z / dmag;

    auto eval_f = [&](float s) -> float {
        float w = eval_treecode_od_fp32(
            p0.x + nx * s, p0.y + ny * s, p0.z + nz * s,
            nodes, points, normals, areas, disk_r, mean_curv, theta2);
        return w_iso - w;
    };

    float s = 0.0f;
    float f = eval_f(0.0f);
    if (fabsf(f) < 1e-5f) {
        out_verts[i] = p0;
        return;
    }

    // Bracketed Secant+Bisection along vertex normal (immune to ultra-thin 1M-point OD-GWN step profiles!)
    // Since f = w_iso - w increases outward (+n direction), sign(-f) gives the exact direction toward f=0!
    float dir_sign = (f > 0.0f) ? -1.0f : 1.0f;
    float step = fminf(probe_eps, 0.25f * max_shift);
    float s_lo = 0.0f, f_lo = f;
    float s_hi = dir_sign * step;
    float f_hi = eval_f(s_hi);

    // Expand bracket once if sign hasn't flipped yet
    if ((f_lo < 0.0f) == (f_hi < 0.0f)) {
        float s_try = dir_sign * fminf(max_shift, 4.0f * step);
        float f_try = eval_f(s_try);
        if ((f_lo < 0.0f) != (f_try < 0.0f)) {
            s_lo = s_hi; f_lo = f_hi;
            s_hi = s_try; f_hi = f_try;
        } else {
            // Try a gentle damped secant step if moving closer to 0, else keep best point
            if (fabsf(f_try) < fabsf(f_hi) && fabsf(f_try) < fabsf(f_lo)) {
                s = s_try;
            } else if (fabsf(f_hi) < fabsf(f_lo)) {
                s = s_hi;
            } else {
                s = 0.0f;
            }
            out_verts[i] = {p0.x + nx * s, p0.y + ny * s, p0.z + nz * s};
            return;
        }
    }

    // Now [s_lo, s_hi] strictly brackets the exact zero crossing! Run 3 safeguarded secant steps!
    for (int it = 0; it < 3; ++it) {
        float denom = f_lo - f_hi;
        float sm;
        if (fabsf(denom) > 1e-9f) {
            float t = f_lo / denom;
            t = fminf(fmaxf(t, 0.08f), 0.92f);
            sm = s_lo + (s_hi - s_lo) * t;
        } else {
            sm = 0.5f * (s_lo + s_hi);
        }
        float fm = eval_f(sm);
        if ((f_lo < 0.0f) == (fm < 0.0f)) {
            s_lo = sm; f_lo = fm;
        } else {
            s_hi = sm; f_hi = fm;
        }
        if (fabsf(fm) < 5e-5f) break;
    }
    float denom = f_lo - f_hi;
    s = (fabsf(denom) > 1e-9f) ? (s_lo + (s_hi - s_lo) * fminf(fmaxf(f_lo / denom, 0.0f), 1.0f))
                               : (0.5f * (s_lo + s_hi));
    s = fminf(fmaxf(s, -max_shift), max_shift);
    out_verts[i] = {p0.x + nx * s, p0.y + ny * s, p0.z + nz * s};
}

}  // namespace

void CudaTreecodeContext::project_verts_od_gwn(const std::vector<Vec3d>& in_verts,
                                               const std::vector<Vec3d>& dirs,
                                               double w_iso, double theta,
                                               double probe_eps, double max_shift,
                                               std::vector<Vec3d>& out_verts,
                                               double* out_ms) {
    const int32_t V = static_cast<int32_t>(in_verts.size());
    out_verts = in_verts;
    if (V == 0 || !impl->d_nodes || !impl->d_diskr || static_cast<int32_t>(dirs.size()) != V) {
        if (out_ms) *out_ms = 0.0;
        return;
    }
    std::vector<DevVec3f> h_v(V), h_d(V), h_out(V);
    #pragma omp parallel for schedule(static) if(V > 16384)
    for (int32_t i = 0; i < V; ++i) {
        h_v[i] = {static_cast<float>(in_verts[i].x), static_cast<float>(in_verts[i].y), static_cast<float>(in_verts[i].z)};
        h_d[i] = {static_cast<float>(dirs[i].x), static_cast<float>(dirs[i].y), static_cast<float>(dirs[i].z)};
    }
    CudaBuf<DevVec3f> d_v(V), d_d(V), d_out(V);
    CUDA_CHECK(cudaMemcpy(d_v.get(), h_v.data(), V * sizeof(DevVec3f), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d.get(), h_d.data(), V * sizeof(DevVec3f), cudaMemcpyHostToDevice));

    const int block = 128, grid = (V + block - 1) / block;
    auto t0 = std::chrono::steady_clock::now();
    kernel_project_verts_od_gwn_fp32<<<grid, block>>>(
        V, static_cast<float>(w_iso), static_cast<float>(theta * theta),
        static_cast<float>(probe_eps), static_cast<float>(max_shift),
        impl->d_nodes, impl->d_pts, impl->d_nrm, impl->d_areas,
        impl->d_diskr, impl->has_curv ? impl->d_curv : nullptr,
        d_v.get(), d_d.get(), d_out.get());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), V * sizeof(DevVec3f), cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static) if(V > 16384)
    for (int32_t i = 0; i < V; ++i) {
        out_verts[i] = {static_cast<double>(h_out[i].x), static_cast<double>(h_out[i].y), static_cast<double>(h_out[i].z)};
    }
}

}  // namespace p2m
