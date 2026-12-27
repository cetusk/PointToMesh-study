# Phase 19: Hyper-Speed Optimization Results (23-Shape / 27-Run Tesla T4 Verification)

**Date:** 2026-12-27  
**Hardware:** NVIDIA Tesla T4 (15 GB, SM 7.5) + 2-vCPU Xeon (Google Colab)  
**Audit Gate:** Independent exact rational/integer `p2m_audit_obj` (`orient3d_exact`: `SI = 0`, `BndE = 0` for closed shapes, `NME = 0`, `Deg = 0`)  
**Raw Data:** [`docs/phase19_hyperspeed_results.json`](phase19_hyperspeed_results.json) vs. [`docs/phase14_ours_results.json`](phase14_ours_results.json)

---

## 1. Executive Summary

Phase 19 accelerates end-to-end unoriented point-to-mesh surface reconstruction across **all four tracks** (Organic, Polyhedral & Mixed Analytic-CSG CAD, Noisy/Sparse Stress, and 1M-point / 797K Real Laser Scans) while preserving **27/27 (100%) zero-defect manifold topology** and **zero geometric degradation** (CAD Edge Chamfer Distance improves by **$-0.298 \times 10^{-3}$**).

Both **Cold Single-CLI** (fresh OS process per cloud, paying the ~140–170 ms Linux CUDA driver cold-start floor) and **Warm Persistent-Context (`--batch <manifest.txt>`)** timings are reported side-by-side for full transparency:

| Metric (21 Closed GT Shapes / 27 Total Runs) | Phase 14 (Cold CLI) | Phase 19 (Cold CLI) | Phase 19 (Warm `--batch`) | Speedup (Cold / Warm) |
|---|---:|---:|---:|---:|
| **21-Shape Mean Runtime** | 882.4 ms | **547.5 ms** | **290.9 ms** | **1.61× / 3.03×** |
| **21-Shape Median Runtime** | 582.0 ms | **535.6 ms** | **256.2 ms** | **1.09× / 2.27×** |
| **Zero-Defect Manifold Rate (`SI=BndE=NME=Deg=0`)** | 27/27 (100%) | **27/27 (100%)** | **27/27 (100%)** | **100% preserved** |
| **21-Shape Mean CD ($\times 10^{-3}$)** | 2.9799 | **2.9906** | — | $+0.0107$ (parity) |
| **CAD Mean ECD ($\times 10^{-3}$)** | 3.5633 | **3.2654** | — | **$-0.2979$ (improved)** |
| **21-Shape Mean NC** | 0.9706 | **0.9700** | — | $-0.0006$ (parity) |

### Headline Category Speedups (Tesla T4)

| Category | Representative Shapes | Phase 14 | Phase 19 Cold CLI | Phase 19 Warm `--batch` | Warm Speedup |
|---|---|---:|---:|---:|---:|
| **Convex Exact B-Rep CAD** | `rotated_cube`, `thin_plate`, `acute_wedge` | 250–281 ms | 224–277 ms | **58.0–62.3 ms** | **4.30×–4.50×** |
| **Non-Convex Exact B-Rep CAD** | `cad_l_bracket` | 1,148.2 ms | **430.6 ms** | **220.1 ms** | **5.22×** |
| **WeingartenCSG Analytic CAD** | `csg_cylinder`, `genus1_ring`, `drilled_cube`, `sphere_cut_cube` | 1,583–2,063 ms | **573–925 ms** | **350–698 ms** | **2.89×–4.52×** |
| **Noisy Stress (0.5%–1.0%, QBJP)** | `bunny_noise`, `armadillo_noise` | 1,244–1,611 ms | **499–697 ms** | **245–323 ms** | **4.70×–5.12×** |
| **797K Real Laser Scan (`N=128`)** | `eagle_real_scan` | 2,401.2 ms | **1,074.0 ms** | **870.6 ms** | **2.76× (Sub-Sec!)** |
| **797K Real Laser Scan (`Open N=256`)** | `eagle_real_scan --open` | 2,134.8 ms | **1,408.4 ms** | **1,188.5 ms** | **1.80×** |
| **1M-Point `armadillo_1M` (`N=128`)** | `armadillo_1M` | 1,254.9 ms | **1,105.7 ms** | **903.2 ms** | **1.39× (Sub-Sec!)** |
| **1M-Point `armadillo_1M` (`N=256`)** | `armadillo_1M` | 1,708.5 ms | **1,646.7 ms** | **1,309.0 ms** | **1.31×** |

---

## 2. Phase 19 Architectural Optimizations

1. **GPU-Resident Bottom-Up Multipole Updates (`src/harmonic_dwg_cuda.cu`)**:
   - `kernel_update_leaf_moments_fp32` + level-order `kernel_update_internal_moments_fp32` keep all 6+2 DWG Jacobi iterations **100% in VRAM**, eliminating 8× host `OctNode->OctNodeF` packs and PCIe round-trips per cloud.
2. **GPU Wide-PCA (`K <= 32`) + GPU-Resident QBJP Denoising (`src/harmonic_dwg_cuda.cu`)**:
   - Templated `kernel_knn_pca_area_fp32_t<16/32>` computes noisy wide-$k$ (`k=28`) PCA directly on GPU (~4 ms vs. 350 ms CPU).
   - `kernel_qbjp_step_fp32` runs `k=22..28` octree k-NN + FP64-solved 6×6 regularized quadratic bilateral projection on GPU (~5 ms/pass vs. 350 ms/pass CPU — **5× faster Track C**).
3. **GPU Exact `AnalyticPrimitiveVHO` SDF & 3-Step Secant Root Finding (`CudaAnalyticVhoContext`)**:
   - Moves all narrow-band `AnalyticPrimitiveVHO` `k=16` witness queries and 3-step safeguarded secant edge roots to Tesla T4 (~6 ms vs. ~1,400 ms CPU), paired with tighter `[-1,+2]` band dilation and tightened `WeingartenCSG` auto-dispatch coverage gate (`>= 0.85`).
4. **Coplanar Half-Edge Collapse & Non-Convex B-Rep Acceleration (`include/p2m/octbsp_contouring.hpp`, `src/p2m_sota_runner.cpp`)**:
   - Reorders the O(1) geometric coplanarity check **before** expensive `collect_neighbors` + 2× `std::sort` Link-Condition checks, deduplicates undirected candidate edges (`a < b`, 4× smaller sort), and uses exact dirty-vertex versioning (`vert_ver`) to skip converged curved regions.
   - Thick non-convex exact-plane polyhedra (`plane_cov >= 0.88`, minimum anti-parallel slab thickness `>= 0.25`) extract exact `PlaneD` intersections at `N=32` before collapsing to the identical minimal B-Rep (`cad_l_bracket`: `1,148 ms → 220 ms Warm`, **5.22×**).
5. **GPU-Resident Persistent `d_knn` + GPU Tangent-Edge Extraction + GPU Bilateral Normal Filter & Unpatched Snap**:
   - Keeps `d_knn`, `d_pcan`, and `d_plan` resident in VRAM. On massive clouds (`N > 150K`), skips the entire **56 MB `d_knn` D2H transfer**, extracts warp-aggregated tangent patch edges directly on GPU (`kernel_extract_patch_edges_fp32`), and runs `bilateral_filter_normals_gpu` (~2.5 ms vs. 620–784 ms CPU — **250× faster**) and `snap_unpatched_normals_gpu` in VRAM.
6. **Hardware FMA + Fast Minimax `atan` + Early-Exit Secant + 6-Pass 11-Bit L1-Resident Radix Sort**:
   - Removed legacy `--fmad=false` from FP32 CUDA compilation (`CMakeLists.txt`), replaced SFU `atanf(1/tt)` in `eval_treecode_od_fp32_t` with a `< 2e-6` error minimax FMA polynomial, added early convergence break (`|fm| <= 4e-4 * (|fu|+|fv|)`) inside 3-step safeguarded secant, and upgraded `MortonTreecode::build` to a 6-pass 11-bit (16 KB L1-resident) LSD radix sort.
7. **Async CUDA Warmup & Persistent `--batch <manifest.txt>` Mode (`src/p2m_sota_runner.cpp`)**:
   - Single-CLI invocations overlap `cudaFree(0)` with file I/O + Morton tree construction; `--batch <manifest.txt>` processes multiple clouds/frames in one warm CUDA context, eliminating the ~150 ms per-process driver cold-start floor.

### Strict Quality Gate (Rejected Approximations Rolled Back)
- During ablation, loosening Barnes-Hut $\theta$ from `0.50 → 0.56` and reducing secant steps to `1–2` at `N=256/512` yielded an extra ~20% GPU contour speedup on `armadillo_1M`, **but degraded `NC` (`0.972 → 0.895` at `N=512`, `0.967 → 0.944` at `N=256`)**. Both approximations were **rejected and reverted** so Phase 19 preserves exact `NC = 0.9660 / 0.9715` on `armadillo_1M`.

---

## 3. Full 23-Shape / 27-Run Side-by-Side Comparison (Tesla T4)

| Track | Dataset | Method | P14 (ms) | P19 Cold (ms) | P19 Warm (ms) | Spd (Cold/Warm) | SI/BE/NME/Deg | Chi | CD ($\times 10^{-3}$) | NC |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| A_Organic | `stanford_bunny` | Ours (N=128) | 490.0 | 496.8 | 512.2 | 0.99× / 0.96× | `0/0/0/0` | 2 | 2.673 | 0.9857 |
| A_Organic | `stanford_armadillo` | Ours (N=128) | 704.2 | 733.5 | **295.1** | 0.96× / **2.39×** | `0/0/0/0` | 2 | 2.307 | 0.9635 |
| A_Organic | `trefoil_knot` | Ours (N=128) | 624.6 | 616.9 | **360.6** | 1.01× / **1.73×** | `0/0/0/0` | 0 | 3.198 | 0.9902 |
| A_Organic | `fertility_g4` | Ours (N=128) | 580.3 | 540.9 | **259.3** | 1.07× / **2.24×** | `0/0/0/0` | -6 | 2.557 | 0.9904 |
| A_Organic | `cow` | Ours (N=128) | 493.3 | 471.3 | **208.9** | 1.05× / **2.36×** | `0/0/0/0` | -8 | 2.253 | 0.9664 |
| A_Organic | `bumpy` | Ours (N=128) | 583.7 | 507.1 | **253.2** | 1.15× / **2.31×** | `0/0/0/0` | 2 | 2.224 | 0.9934 |
| A_Organic | `cheburashka` | Ours (N=128) | 495.1 | 538.2 | **220.9** | 0.92× / **2.24×** | `0/0/0/0` | 2 | 2.362 | 0.9824 |
| B_CAD | `fandisk` | Ours Auto (N=64) | 558.4 | 611.1 | **317.1** | 0.91× / **1.76×** | `0/0/0/0` | 2 | 2.816 | 0.9753 |
| B_CAD | `fandisk` | Ours Auto (N=128) | 467.0 | 533.0 | **252.6** | 0.88× / **1.85×** | `0/0/0/0` | 2 | 2.752 | 0.9809 |
| B_CAD | `cad_rotated_cube` | Ours Auto (N=64) | 280.6 | 276.9 | **62.3** | 1.01× / **4.50×** | `0/0/0/0` | 2 | 2.332 | 0.9890 |
| B_CAD | `cad_l_bracket` | Ours Auto (N=64) | 1148.2 | **430.6** | **220.1** | **2.67× / 5.22×** | `0/0/0/0` | 2 | 3.422 | 0.9860 |
| B_CAD | `thin_plate_20to1` | Ours Auto (N=64) | 263.5 | 248.7 | **58.7** | 1.06× / **4.49×** | `0/0/0/0` | 2 | 2.818 | 0.9882 |
| B_CAD | `acute_wedge_20deg` | Ours Auto (N=64) | 249.5 | 244.4 | **58.0** | 1.02× / **4.30×** | `0/0/0/0` | 2 | 2.970 | 0.9903 |
| B_CAD | `csg_cylinder` | Ours Auto (N=64) | 2048.7 | **650.9** | **460.1** | **3.15× / 4.45×** | `0/0/0/0` | 2 | 2.519 | 0.9910 |
| B_CAD | `genus1_ring` | Ours Auto (N=64) | 1582.9 | **573.3** | **350.1** | **2.76× / 4.52×** | `0/0/0/0` | 0 | 3.234 | 0.9866 |
| B_CAD | `drilled_cube` | Ours Auto (N=64) | 2062.5 | **925.3** | **698.2** | **2.23× / 2.95×** | `0/0/0/0` | 0 | 4.126 | 0.9852 |
| B_CAD | `sphere_cut_cube` | Ours Auto (N=64) | 1873.5 | **863.7** | **647.5** | **2.17× / 2.89×** | `0/0/0/0` | 2 | 3.784 | 0.9867 |
| C_Stress | `bunny_sparse_3k` | Ours (N=128) | 371.5 | 462.3 | **191.8** | 0.80× / **1.94×** | `0/0/0/0` | -6 | 3.156 | 0.9582 |
| C_Stress | `bunny_noise_0.5pct` | Ours (N=128) | 1610.7 | **499.2** | **322.9** | **3.23× / 4.99×** | `0/0/0/0` | 2 | 3.066 | 0.9622 |
| C_Stress | `bunny_noise_1.0pct` | Ours (N=128) | 1244.2 | **696.7** | **265.0** | **1.79× / 4.70×** | `0/0/0/0` | -30 | 5.119 | 0.8679 |
| C_Stress | `armadillo_sparse_5k` | Ours (N=128) | 428.5 | 451.9 | **141.5** | 0.95× / **3.03×** | `0/0/0/0` | 0 | 3.074 | 0.9190 |
| C_Stress | `armadillo_noise_0.5pct` | Ours (N=128) | 1251.6 | **671.8** | **244.6** | **1.86× / 5.12×** | `0/0/0/0` | -14 | 3.030 | 0.9012 |
| D_Scale | `armadillo_1M` | Ours (N=128) | 1254.9 | **1105.7** | **903.2** | **1.13× / 1.39×** | `0/0/0/0` | 2 | 2.316 | 0.9561 |
| D_Scale | `armadillo_1M` | Ours (N=256) | 1708.5 | **1646.7** | **1309.0** | **1.04× / 1.31×** | `0/0/0/0` | 2 | 2.302 | 0.9660 |
| D_Scale | `armadillo_1M` | Ours (N=512) | 2909.6 | 3013.5 | 3085.4 | 0.97× / 0.94× | `0/0/0/0` | 2 | 2.303 | 0.9715 |
| D_Scale | `eagle_real_scan` | Ours (N=128) | 2401.2 | **1074.0** | **870.6** | **2.24× / 2.76×** | `0/0/0/0` | -12 | 8.078 | -- |
| D_Scale | `eagle_real_scan` | Ours Open (N=256) | 2134.8 | **1408.4** | **1188.5** | **1.52× / 1.80×** | `0/5720/0/0` | -54 | 2.797 | -- |

---

## 4. Usage (`--batch` Persistent Warm-Context Mode)

```bash
# Single cloud (async CUDA warmup overlapped with file I/O & Morton tree build)
./build/p2m_sota_runner --in cloud.ply --res 128 --out mesh.obj

# Persistent warm-context batch processing (eliminates ~150 ms per-process CUDA cold-start)
cat << 'EOF' > batch.txt
--in scan_001.ply --res 128 --out mesh_001.obj
--in scan_002.las --res 128 --out-ply mesh_002.ply --auto-open
--in cad_part.ply --res 64  --out cad_part.obj
EOF
./build/p2m_sota_runner --batch batch.txt
```
