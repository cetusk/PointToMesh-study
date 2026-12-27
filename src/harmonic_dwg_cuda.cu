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
        const OctNodeF nd = nodes[stack[--top]];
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
                if (nd.child[oct] >= 0) stack[top++] = nd.child[oct];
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
    out_vals.resize(static_cast<size_t>(total));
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

}  // namespace p2m
