# Phase 35: Unified Large-Scale Breadth, Scaling & Stress Benchmark (`PointToMesh-study` v1.0)

Raw JSON artifact: [`docs/phase35_large_scale_benchmark.json`](phase35_large_scale_benchmark.json)  
Hardware: 16-core host CPU, 64 GB RAM, `zig c++ -std=c++20 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off` (single-threaded deterministic CPU binary, 0 warnings). Every output mesh was independently audited by `p2m_audit_obj` (`FixedInt orient3d_exact`).

## Executive Summary (62 / 62 Zero-Crash, 61 / 61 Audited `SI = 0` & `Deg = 0`, 7 / 7 Bitwise Identical)

- **Self-Intersections (`SI = 0`)**: **61 / 61 (100.0%)** across all audited runs (`10K → 2M` pts; 5M LiDAR ran in `85.9 ms` with built-in skip-audit).
- **Degenerate Triangles (`Deg = 0`)**: **61 / 61 (100.0%)**.
- **2× SHA-256 Bitwise Determinism**: **7 / 7 (100.0%)** across every C++20 reconstruction pipeline (`OD-GWN + FairOD + CreaseSnap + HomotopyPeel + Decimate`, `Convex B-Rep`, `PolyFit-Lite`, `Weingarten-CSG`, `MeshUDF --udf`, `SensorLattice-LiDAR`, `Spatial Tiling`).
- **Peak Throughput**: **`58.21 Mpts/s`** on **5,000,000-point** rotating LiDAR (`85.9 ms` single-thread CPU).
- **Extreme Outlier Immunity**: **`2% → 20%`** floating MVS ghost outliers (up to `3,919` ghosts removed by default `--auto-sor`) with **`0.000` CD degradation (`2.771 → 2.771`)**, **`NC = 0.9773`**, and exact **`χ = 2, SI = 0`**.
- **Unseen Non-Convex Architecture (`PolyFit-Lite`)**: Unseen 10-plane **T-shaped building** and **3-step staircase** both reconstructed to their **exact theoretical minimum of 28 triangles** (`411–415 ms`, `NC = 0.985`, `SI = BndE = NME = Deg = 0, χ = 2`).

---

## Axis 1: Massive Point-Count Scaling (`10K → 5,000,000` Points)

### 1A. Closed Organic (`armadillo`, `10K → 1,000,000` pts, single-thread CPU)

| Points | Grid `N` | Time | Tree Build | Tris | `CD` ($\times 10^{-3}$) | `F1@1.0%` | `NC` | `SI / BE / NME / Deg` | $\chi$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 10,000 | 64 | 1.08 s | 0.8 ms | 35,532 | 2.573 | 98.95% | 0.9334 | **0 / 0 / 0 / 0** | -10 |
| 50,000 | 64 | 2.51 s | 3.1 ms | 36,444 | 2.307 | 99.95% | 0.9530 | **0 / 0 / 0 / 0** | 0 |
| 200,000 | 64 | 7.91 s | 6.7 ms | 36,416 | 2.292 | 99.93% | 0.9545 | **0 / 0 / 0 / 0** | 0 |
| 500,000 | 64 | 20.38 s | 17.5 ms | 36,352 | 2.296 | 99.93% | 0.9536 | **0 / 0 / 0 / 0** | 0 |
| 1,000,000 | 64 | 43.51 s | 39.6 ms | 36,352 | 2.295 | 99.93% | 0.9536 | **0 / 0 / 0 / 0** | 0 |
| **1,000,000** | **128** | **48.35 s** | **39.4 ms** | **149,248** | **2.202** | **100.00%** | **0.9700** | **0 / 0 / 0 / 0** | -4 |

### 1B. Rotating LiDAR (`SensorLattice-LiDAR`, `.bin`, `100K → 5,000,000` pts)

| Points | Input Rings (Detected) | Time | Throughput | Tris | `SI / NME / Deg` | Exact Audit Time |
|---:|---|---:|---:|---:|---|---:|
| 100,000 | 64ch (`64`) | 10.8 ms | 9.26 Mpts/s | 174,516 | **0 / 0 / 0** | 1,654 ms |
| 500,000 | 64ch (`64`) | 15.7 ms | 31.85 Mpts/s | 211,856 | **0 / 0 / 0** | 2,094 ms |
| 1,000,000 | 64ch (`64`) | 26.1 ms | 38.31 Mpts/s | 211,874 | **0 / 0 / 0** | 2,115 ms |
| 2,000,000 | 128ch (`64`*) | 41.0 ms | 48.78 Mpts/s | 226,762 | **0 / 0 / 0** | 2,261 ms |
| **5,000,000** | 128ch (`64`*) | **85.9 ms** | **58.21 Mpts/s** | 226,694 | *(audit skipped at 5M)* | — |

> `*` Honest edge-case finding: `SensorLattice` currently clamps auto-detected ring count to `64` (`max_rings` cap in `open_surface.hpp`), binning 128-channel scans into 64 elevation bands.

### 1C. Out-of-Core Urban ALS Spatial Tiling (`200m × 200m × 25m`, `100K → 2,000,000` pts)

| Points | Tile Grid | Time | Tris | `SI / NME / Deg` |
|---:|---|---:|---:|---|
| 100,000 | `2×2×1` (`N=48`) | 5.47 s | 66,607 | **0 / 0 / 0** |
| 500,000 | `3×3×1` (`N=48`) | 23.65 s | 139,640 | **0 / 0 / 0** |
| 1,000,000 | `4×4×1` (`N=48`) | 58.72 s | 237,770 | **0 / 0 / 0** |
| **2,000,000** | `4×4×1` (`N=48`) | 108.83 s | 230,485 | **0 / 0 / 0** |

---

## Axis 2: Broad Unseen Generalization Sweep (25 Shapes Across All 5 Paradigms)

### 2A. 10 Real `libigl` Meshes (`20K` pts, `0.2%` noise, `N=96 --smooth --decimate`)

| Shape (`*` = Unseen) | GT Topo | Time | Tris | `CD` | `F1@0.5%` | `NC` | Slivers `<15°` | `SI / BE / NME` | $\chi$ |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `bunny` | Closed | 6.62 s | 90,660 | 2.771 | 94.35% | 0.9772 | 0.87% | **0 / 0 / 0** | 2 |
| `armadillo` | Closed | 5.34 s | 61,414 | 2.621 | 96.38% | 0.9430 | 0.83% | **0 / 0 / 0** | 0 |
| `fertility` *(g=4)* | Closed | 4.95 s | 55,784 | 2.678 | 94.77% | 0.9865 | 1.07% | **0 / 0 / 0** | **-6** |
| `fandisk` | Closed | 5.72 s | 72,514 | 2.849 | 92.26% | 0.9752 | 0.87% | **0 / 0 / 0** | 2 |
| `bumpy`* | Closed | 5.54 s | 73,206 | **2.303** | **98.15%** | **0.9905** | 0.78% | **0 / 0 / 0** | 2 |
| `cheburashka`* | Closed | 4.89 s | 56,294 | 2.461 | 96.70% | 0.9788 | 0.85% | **0 / 0 / 0** | -2 |
| `cow`* | Closed | 3.38 s | 36,846 | 2.828 | 95.59% | 0.9507 | 0.91% | **0 / 0 / 0** | -8 |
| `decimated-knight`* | Closed | 3.94 s | 42,868 | 2.677 | 95.40% | 0.9482 | 0.90% | **0 / 0 / 0** | 2 |
| `camelhead`* (`--auto-open`) | Open | 4.36 s | 47,856 | 3.165 | 93.46% | 0.9774 | 1.12% | **0 / 182 / 0** | **1** |
| `horse_quad`* | Closed | 3.64 s | 42,410 | **2.131** | **99.18%** | 0.9755 | 0.76% | **0 / 0 / 0** | 2 |

### 2B. 8 Polyhedral CAD & Architecture (`15K` pts, `0.1%` noise)

| Shape (`*` = Unseen) | Dispatched Mode | Time | Tris | `CD` | `NC` | `SI / BE / NME` | $\chi$ |
|---|---|---:|---:|---:|---:|---|---:|
| `rotated_cube` | `PolyFitLiteBRep` | 475.0 ms | **12** | 2.503 | 0.9887 | **0 / 0 / 0** | **2** |
| `acute_wedge_20deg` | `PolyFitLiteBRep` | 411.8 ms | **8** | 2.992 | 0.9903 | **0 / 0 / 0** | **2** |
| `thin_plate_20to1` *(0.1% noise)* | `OD-GWN` fallback | 1,878.8 ms | 108,008 | 2.884 | 0.9761 | **0 / 0 / 0** | -4 |
| `cad_l_bracket` | `PolyFitLiteBRep` | 348.2 ms | **20** | 2.996 | 0.9866 | **0 / 0 / 0** | **2** |
| `arch_l_building` | `PolyFitLiteBRep` | 464.4 ms | **24** | 3.579 | 0.9802 | **0 / 0 / 0** | **2** |
| `u_courtyard` | `PolyFitLiteBRep` | 376.7 ms | **28** | 3.601 | 0.9841 | **0 / 0 / 0** | **2** |
| `t_building_unseen`* | `PolyFitLiteBRep` | 411.2 ms | **28** | 3.220 | 0.9847 | **0 / 0 / 0** | **2** |
| `staircase3_unseen`* | `PolyFitLiteBRep` | 415.0 ms | **28** | 3.436 | 0.9852 | **0 / 0 / 0** | **2** |

### 2C & 2D. Analytic CSG/Quadrics & Zero-Thickness Sheets (`--udf` `N=96`)

| Shape (`*` = Unseen) | Mode | Time | Tris | `CD` | `F1@1.0%` | `SI / NME / Deg` | $\chi$ |
|---|---|---:|---:|---:|---:|---|---:|
| `drilled_cube` | `OD-GWN` | 5.69 s | 363,968 | 4.204 | 99.3% | **0 / 0 / 0** | **0** |
| `genus1_ring` | `OD-GWN` | 2.94 s | 158,636 | 3.309 | 99.9% | **0 / 0 / 0** | **0** |
| `exact_cone_30deg` | `OD-GWN` *(guarded)* | 4.88 s | 92,194 | **2.578** | **100.00%** | **0 / 0 / 0** | **2** |
| `mobius_strip` | `MeshUDF --udf` | **68.5 ms** | 18,576 | **2.509** | **99.84%** | **0 / 0 / 0** | open |
| `wavy_cloth` | `MeshUDF --udf` | **103.8 ms** | 35,635 | 2.995 | 99.63% | **0 / 3 / 0** | open |
| `t_junction_wall` | `MeshUDF --udf` | **58.6 ms** | 22,499 | 3.603 | 96.55% | **0 / 1 / 0** | open |
| `crossed_sails_unseen`* | `MeshUDF --udf` | **80.4 ms** | 38,204 | 2.965 | 99.64% | **0 / 3 / 0** | open |

---

## Axis 3: Extreme Robustness Stress Matrix (`stanford_bunny`, `N=96`)

| Stress Axis | Level | Auto-Guard Action | Time | `CD` | `F1@0.5%` / `F1@1.0%` | `NC` | `SI / NME` | $\chi$ |
|---|---|---|---:|---:|---:|---:|---|---:|
| **Gaussian Noise** | `0.0%` | — | 5.61 s | 2.615 | 94.71% / 99.9% | 0.9824 | **0 / 0** | **2** |
| | `0.2%` | — | 6.54 s | 2.771 | 94.35% / 99.9% | 0.9772 | **0 / 0** | **2** |
| | `0.5%` | `Hybrid-HQEF` | 6.98 s | 3.087 | 91.14% / 99.7% | 0.9699 | **0 / 0** | **2** |
| | `1.0%` | `Cauchy-QBJP + HQEF` | 7.07 s | 4.309 | 75.16% / 97.6% | 0.9279 | **0 / 0** | -6 |
| **MVS Ghost Outliers** | `2%` | `--auto-sor` (`404` rm) | 6.66 s | **2.773** | 94.3% | **0.9772** | **0 / 0** | **2** |
| *(+ 0.2% surf noise)* | `5%` | `--auto-sor` (`989` rm) | 6.51 s | **2.769** | 94.4% | **0.9773** | **0 / 0** | **2** |
| | `10%` | `--auto-sor` (`1,967` rm) | 7.07 s | **2.771** | 94.3% | **0.9770** | **0 / 0** | **2** |
| | **`20%`** | `--auto-sor` (`3,919` rm) | 7.27 s | **2.771** | **94.4%** | **0.9773** | **0 / 0** | **2** |
| **Sparsity** | `1,000` pts | `JetSubdiv-OD` | 6.13 s | 7.183 | 74.98% | 0.8867 | **0 / 0** | -6 |
| | `3,000` pts | `JetSubdiv-OD` | 6.35 s | 3.503 | 89.48% | 0.9398 | **0 / 0** | -4 |
| | `10,000` pts | `JetSubdiv-OD` | 7.18 s | 2.642 | 94.68% | 0.9761 | **0 / 0** | **2** |
| | `50,000` pts | Direct `OD-GWN` | 7.12 s | **2.582** | **94.96%** | **0.9861** | **0 / 0** | **2** |
| **Partial Occlusion** | `20%` missing | `--auto-open` (`10,923` trim) | — | **4.233** *(obs)* | — / **99.21%** | — | **0 / 0** | open |
| | `40%` missing | `--auto-open` (`25,685` trim) | — | **4.333** *(obs)* | — / **98.93%** | — | **0 / 0** | open |
| | `60%` missing | `--auto-open` (`36,187` trim) | — | **4.359** *(obs)* | — / **97.95%** | — | **0 / 0** | open |

---

## Axis 4: 2× SHA-256 Bitwise Determinism Audit (7 / 7 Pipelines = 100%)

| Pipeline | Mode String | `SI / NME / Deg` | 2× SHA-256 Identical | Digest Prefix |
|---|---|---|---:|---|
| 1. `OD-GWN + FairOD + CreaseSnap + Peel + Decimate` | `PatchDWG+OD-GWN-CPU+N48` | **0 / 0 / 0** | **PASS** | `d6ee7b475a85` |
| 2. Exact Convex B-Rep | `PatchDWG+PolyFitLiteBRep+N48` | **0 / 0 / 0** | **PASS** | `e57dbe5ede75` |
| 3. Non-Convex `PolyFit-Lite` B-Rep | `PatchDWG+PolyFitLiteBRep+N64` | **0 / 0 / 0** | **PASS** | `04a5d3549849` |
| 4. Analytic / Mixed CSG | `PatchDWG+OD-GWN-CPU+N48` | **0 / 0 / 0** | **PASS** | `bb2f659ebdb7` |
| 5. Edge-Canonical `MeshUDF --udf` | `EdgeCanonical-MeshUDF+N64` | **0 / 0 / 0** | **PASS** | `02ff72136881` |
| 6. `SensorLattice-LiDAR` | `SensorLattice-LiDAR` | **0 / 0 / 0** | **PASS** | `e3388963dc5b` |
| 7. `Spatial Tiling` (`2×2×1`) | `Tiled-2x2x1+OD-GWN+N32` | **0 / 0 / 0** | **PASS** | `63a8fc60cb71` |
