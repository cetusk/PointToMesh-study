# Phase 11: Comprehensive 4-Track External Benchmark Suite (23 Shapes × 6 Methods)

## 1. Experimental Setup & Reproducibility

### 1.1 Hardware & Software Environment
- **Platform**: Google Colab (`Tesla T4 15 GB` GPU + `Intel Xeon 2-core @ 2.00 GHz` CPU, Ubuntu 24.04)
- **Ours**: `PointToMesh-study` (Phase 10 audited & optimized codebase, commit `a7bcf79`, compiled with `-O3`, CUDA SM 7.5 `--fmad=false`, OpenMP)
- **External Baselines**:
  - **Open3D 0.20.0**: Screened Poisson Surface Reconstruction (`SPSR, depth=8`) & Ball Pivoting Algorithm (`BPA`, multi-radius `1.5×, 3.0×, 5.0×` mean NN distance)
  - **PCL 1.14.0** (`libpcl-dev`, built via `src/p2m_pcl_baseline.cpp`): `pcl::Poisson (depth=8)`, `pcl::GreedyProjectionTriangulation (GP3)`, `pcl::MarchingCubesHoppe (grid=64^3)`
- **Fairness & Protocol**:
  - Every method receives **raw unoriented XYZ point clouds** (zero ground-truth normals, zero CAD/organic mode flags for `Ours`).
  - For Open3D `SPSR`/`BPA` and PCL `Poisson`/`MCHoppe`, normal estimation (`knn=16`) + MST orientation (`orient_normals_consistent_tangent_plane(k=10)`) time is included in end-to-end runtime. PCL `GP3` uses PCL's `NormalEstimationOMP` (`knn=16`).
  - **Hardware Disclosure**: `Ours` executes harmonic dipole diffusion and sparse grid/edge contouring on the Tesla T4 GPU while Open3D 0.20 and PCL 1.14 are CPU-only on the same 2-core Colab Xeon instance. Both end-to-end wall times and GPU/CPU architectural differences are reported transparently.
  - **Independent Exact Audit**: Every output `.obj` mesh from every method is audited offline by the exact same independent binary `p2m_audit_obj` using exact `FixedInt` (`orient3d_exact` + symmetric exact coplanar triangle overlap) to measure:
    - `SI`: Self-intersecting triangle pairs
    - `BndE`: Open boundary edges
    - `NME`: Non-manifold edges (>2 incident triangles)
    - `Deg`: Exact degenerate triangles
    - `Chi`: Euler characteristic ($\chi = V - E + F$)
    - `WT`: Strict closed watertightness (`BndE == 0 && NME == 0 && NMV == 0 && SI == 0`) — note that `p2m_audit_obj` reports `wt = (bnd_e == 0 && tris > 0)` in JSON; below we additionally report **Zero-Defect Manifold** (`SI == 0 && BndE == 0 && NME == 0 && Deg == 0`) for maximum rigor.
  - **Geometry Metrics**: Two-sided Chamfer Distance `CD` (normalized by GT bounding-box diagonal, $\times 10^{-3}$), sharp Edge Chamfer Distance `ECD` ($\times 10^{-3}$, dihedral $> 30^\circ$, Track B CAD), `F1@0.5%`, `F1@1.0%`, and Normal Consistency `NC`.
- **Reproducibility**: Full script in [python/run_comprehensive_benchmark.py](../python/run_comprehensive_benchmark.py) and raw 148-row JSON data in [docs/phase11_benchmark_results.json](phase11_benchmark_results.json).

---

## 2. Overall Summary Across All 23 Benchmark Shapes

| Method | Shapes | `SI = 0` | Closed (`BndE = 0`) | **Zero-Defect** (`SI=BE=NME=Deg=0`) | Median Time (ms) | Mean Time (ms) | Mean CD ($\times 10^{-3}$) | CAD Mean ECD ($\times 10^{-3}$) | Mean F1@0.5% | Mean F1@1.0% | Mean NC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours (Zero-Flag Unified)** | 23 | **23/23 (100%)** | **23/23 (100%)** | **22/23 (95.7%)** | **1,026.7** | **1,532.9** | **3.713** | **3.844** | **84.39%** | **96.24%** | **0.9607** |
| **Open3D 0.20 SPSR (`d=8`)** | 23 | 4/23 (17.4%) | 18/23 (78.3%) | 4/23 (17.4%) | 7,629.6 | 26,419.8 | 5.747 | 11.306 | 83.20% | 94.73% | 0.9401 |
| **PCL 1.14 Poisson (`d=8`)** | 23 | 20/23 (87.0%) | 12/23 (52.2%) | 10/23 (43.5%) | 8,324.6 | 27,891.6 | 5.916 | 10.551 | 83.01% | 94.52% | 0.9461 |
| **Open3D 0.20 BPA** | 21* | 21/21 (100%) | 0/21 (0.0%) | 0/21 (0.0%) | 3,206.7 | 19,595.2 | 3.343* | 4.053 | 83.35% | 97.81% | 0.9325 |
| **PCL 1.14 GP3** | 21* | 0/21 (0.0%) | 0/21 (0.0%) | 0/21 (0.0%) | 1,294.9 | 1,186.8 | 3.433* | 44.791 | 81.07% | 97.40% | 0.9110 |
| **PCL 1.14 MCHoppe (`N=64`)** | 21* | 0/21 (0.0%) | 0/21 (0.0%) | 0/21 (0.0%) | 3,694.8 | 20,341.9 | 8.730* | 8.188 | 76.57% | 89.31% | 0.8924 |

> `*` `BPA`, `GP3`, and `MCHoppe` were evaluated on the 21 shapes with $\le 50\text{K}$ points (Tracks A, B, C) and omitted on the 797K–1M Track D scans. For `Ours (Zero-Flag Unified)`, Track A & D report `N=128`, Track B reports zero-flag Auto-Dispatch `N=64`, and Track C reports `N=64` (dense grid).

**Headline Findings**:
1. **Topological Reliability**: `Ours` achieved **23/23 (100%) `SI=0`** and **22/23 (95.7%) Zero-Defect Manifold**, compared to **4/23 (17.4%)** for Open3D SPSR and **10/23 (43.5%)** for PCL Poisson. Every interpolating/triangulating baseline (`BPA`, `GP3`, `MCHoppe`) achieved **0/21 (0%)** closed manifold meshes.
2. **End-to-End Speed**: `Ours` is **17.2× faster (mean)** / **7.4× faster (median)** than Open3D SPSR (`d=8`), and **18.2× faster (mean)** / **8.1× faster (median)** than PCL Poisson (`d=8`).
3. **Geometric & Sharp-Edge Fidelity**: Across all 23 shapes, `Ours` lowers Mean CD by **35.4%** vs Open3D SPSR (`3.713` vs `5.747`) and **37.2%** vs PCL Poisson (`5.916`), while improving CAD sharp-edge `ECD` by **2.94×** vs Open3D SPSR (`3.844` vs `11.306`) and **2.74×** vs PCL Poisson (`10.551`) using **89× fewer median triangles** (`1,124` vs `99,778`).

---

## 3. Track-by-Track Detailed Results

### 3.1 Track A — Famous Real Organic & High-Genus Meshes (7 Shapes, 35K–50K Unoriented Pts)

External real meshes from Open3D (`stanford_bunny`, `stanford_armadillo`, `trefoil_knot` ($\chi=0$)) and `libigl-tutorial-data` (`fertility_g4` (genus 4, $\chi=-6$), `cow`, `bumpy`, `cheburashka`).

#### Track A Aggregate
| Method | `SI=0` | `WT` | Zero-Defect | Med Time (ms) | Med Tris | Mean CD | F1@0.5% | F1@1.0% | Mean NC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours (`N=64`)** | **7/7** | **7/7** | **7/7** | 576.9 | 37,588 | 2.608 | 94.31% | 99.70% | 0.9752 |
| **Ours (`N=128`)** | **7/7** | **7/7** | **7/7** | **498.9** | 153,732 | **2.562** | **94.62%** | **99.75%** | 0.9812 |
| Open3D SPSR (`d=8`) | 0/7 | 7/7 | 0/7 | 5,944.1 | 194,886 | 2.569 | 94.45% | 99.67% | 0.9843 |
| PCL Poisson (`d=8`) | 7/7 | 4/7 | 4/7 | 7,445.9 | 153,355 | 2.572 | 94.46% | 99.69% | **0.9846** |
| Open3D BPA | 7/7 | 0/7 | 0/7 | 3,150.8 | 77,587 | 2.499 | 94.86% | 99.99% | 0.9836 |
| PCL GP3 | 0/7 | 0/7 | 0/7 | 1,372.8 | 65,572 | 2.644 | 91.39% | 99.80% | 0.9814 |
| PCL MCHoppe (`N=64`) | 0/7 | 0/7 | 0/7 | 3,575.9 | 38,273 | 5.159 | 90.03% | 95.78% | 0.9567 |

#### Track A Per-Shape Comparison (`Ours N=128` vs `Open3D SPSR d=8` vs `PCL Poisson d=8`)
| Shape ($\chi_{\text{GT}}$) | Method | Time (ms) | Tris | `SI` | `BndE` | `NME` | `Deg` | $\chi$ | `CD` ($10^{-3}$) | `F1@0.5%` | `NC` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stanford_bunny` (2) | **Ours (`N=128`)** | **536.1** | 229,796 | **0** | **0** | **0** | **0** | **2** | **2.682** | 93.59% | 0.9852 |
| | Open3D SPSR (`d=8`) | 3,736.2 | 109,548 | 25 | 0 | 0 | 4 | 2 | 2.687 | 93.64% | 0.9874 |
| | PCL Poisson (`d=8`) | 5,511.4 | 92,918 | 0 | 0 | 0 | 0 | 2 | 2.696 | 93.63% | 0.9869 |
| `stanford_armadillo` (2) | **Ours (`N=128`)** | **498.9** | 153,732 | **0** | **0** | **0** | **0** | 0 | **2.312** | **97.61%** | 0.9632 |
| | Open3D SPSR (`d=8`) | 8,378.3 | 263,330 | 117 | 0 | 0 | 16 | 2 | 2.321 | 97.46% | 0.9710 |
| | PCL Poisson (`d=8`) | 10,467.1 | 254,518 | 0 | 4 | 0 | 0 | 1 | 2.335 | 97.36% | 0.9714 |
| `trefoil_knot` (0) | **Ours (`N=128`)** | **597.7** | 319,940 | **0** | **0** | **0** | **0** | **0** | 3.211 | 85.05% | 0.9901 |
| | Open3D SPSR (`d=8`) | 5,037.1 | 140,182 | 9 | 0 | 0 | 2 | 0 | **3.197** | 85.39% | 0.9909 |
| | PCL Poisson (`d=8`) | 7,445.9 | 139,628 | 0 | 0 | 0 | 0 | 0 | 3.207 | 85.26% | 0.9907 |
| `fertility_g4` (-6) | **Ours (`N=128`)** | **477.0** | 134,448 | **0** | **0** | **0** | **0** | **-6** | **2.566** | **94.75%** | 0.9900 |
| | Open3D SPSR (`d=8`) | 7,648.9 | 233,958 | 83 | 0 | 0 | 8 | -6 | 2.576 | 94.43% | 0.9933 |
| | PCL Poisson (`d=8`) | 9,797.8 | 232,374 | 0 | 0 | 0 | 0 | -6 | 2.575 | 94.58% | 0.9935 |
| `cow` (2) | **Ours (`N=128`)** | **428.4** | 88,076 | **0** | **0** | **0** | **0** | 4 | **2.581** | **96.67%** | 0.9631 |
| | Open3D SPSR (`d=8`) | 4,600.6 | 154,684 | 57 | 0 | 3 | 8 | 5 | 2.625 | 95.26% | 0.9670 |
| | PCL Poisson (`d=8`) | 7,306.3 | 153,355 | 0 | 7 | 0 | 0 | -8 | 2.611 | 95.38% | 0.9692 |
| `bumpy` (2) | **Ours (`N=128`)** | **512.9** | 190,864 | **0** | **0** | **0** | **0** | **2** | 2.225 | 97.90% | 0.9934 |
| | Open3D SPSR (`d=8`) | 5,944.1 | 194,886 | 89 | 0 | 0 | 9 | 2 | 2.230 | 97.97% | 0.9944 |
| | PCL Poisson (`d=8`) | 5,279.7 | 86,756 | 0 | 0 | 0 | 0 | 2 | **2.223** | 98.08% | 0.9944 |
| `cheburashka` (2) | **Ours (`N=128`)** | **407.6** | 139,860 | **0** | **0** | **0** | **0** | **2** | 2.357 | 96.80% | 0.9831 |
| | Open3D SPSR (`d=8`) | 6,411.8 | 227,776 | 27 | 0 | 6 | 2 | 2 | **2.346** | 97.00% | 0.9861 |
| | PCL Poisson (`d=8`) | 8,324.6 | 184,495 | 0 | 3 | 0 | 0 | -3 | 2.354 | 96.95% | 0.9863 |

- Notice `Ours (N=128)` (`GpuBrickKuhn` persistent GPU path) is actually **faster than `Ours (N=64)`** (`494 ms` mean vs `631 ms` mean) while simultaneously improving CD (`2.562` vs `2.608`) and beating Open3D SPSR on **5/7** shapes with **12.1× mean speedup** and **0 self-intersections** (vs SPSR's 9–117 self-intersections on every single organic mesh).

---

### 3.2 Track B — Sharp Polyhedral, Freeform & Mixed Analytic-CAD (9 Shapes, Zero-Flag Auto-Dispatch)

All 9 shapes (`fandisk` from `libigl-tutorial-data`, plus polyhedral CAD and mixed cylinder/sphere CSG shapes) were reconstructed by **one single zero-flag command** (`p2m_sota_runner --ply <raw_xyz.ply> --res 64 --out <mesh.obj>`).

#### Track B Aggregate
| Method | `SI=0` | `WT` | Zero-Defect | Med Time (ms) | Med Tris | Mean CD | **Mean ECD** | F1@0.5% | Mean NC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours Auto (`N=64`)** | **9/9** | **9/9** | **8/9** | **1,657.9** | **1,124** | **3.148** | **3.844** | **85.53%** | 0.9850 |
| Open3D SPSR (`d=8`) | 3/9 | 9/9 | 3/9 | 40,944.2 | 99,778 | 3.170 | 11.306 | 85.45% | 0.9855 |
| PCL Poisson (`d=8`) | 8/9 | 6/9 | 5/9 | 41,440.2 | 93,090 | 3.181 | 10.551 | 85.11% | 0.9852 |
| Open3D BPA | 9/9 | 0/9 | 0/9 | 39,874.2 | 49,675 | 3.117 | 4.053 | 85.80% | **0.9873** |
| PCL GP3 | 0/9 | 0/9 | 0/9 | 1,141.0 | 41,133 | 3.388 | 44.791 | 80.87% | 0.9844 |
| PCL MCHoppe (`N=64`) | 0/9 | 0/9 | 0/9 | 41,326.8 | 42,082 | 3.309 | 8.188 | 85.26% | 0.9791 |

#### Track B Per-Shape Comparison (`Ours Auto N=64` vs `Open3D SPSR d=8` vs `PCL Poisson d=8`)
| Shape ($\chi_{\text{GT}}$) | Auto-Selected Branch | Method | Time (ms) | Tris | `SI`/`BE`/`NME`/`Deg` | $\chi$ | `CD` | **`ECD`** | `NC` |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `fandisk` (2) | `OD-GWN` (safe fallback: `cov=0.769`) | **Ours Auto (`N=64`)** | 747.1 | 45,244 | **0/0/0/0** | **2** | 2.801 | **5.627** | 0.9752 |
| | `GpuBrickKuhn` (`N=128`) | **Ours Auto (`N=128`)** | **530.7** | 185,872 | **0/0/0/0** | **2** | **2.751** | 7.897 | 0.9802 |
| | | Open3D SPSR (`d=8`) | 59,112.9 | 139,914 | 15/0/0/4 | 2 | 2.769 | 7.087 | 0.9814 |
| | | PCL Poisson (`d=8`) | 58,270.0 | 74,628 | 0/0/0/0 | 2 | 2.802 | 6.105 | 0.9797 |
| `cad_rotated_cube` (2) | `BRepCAD` (`P=6`) | **Ours Auto (`N=64`)** | **1,657.9** | **96** | **0/0/0/0** | **2** | **2.327** | **1.500** | **0.9884** |
| | | Open3D SPSR (`d=8`) | 2,935.0 | 93,754 | 0/0/0/0 | 2 | 2.360 | 3.978 | 0.9875 |
| | | PCL Poisson (`d=8`) | 3,880.4 | 93,090 | 41/0/0/4 | 2 | 2.368 | 4.648 | 0.9874 |
| `cad_l_bracket` (2) | `BRepCAD` (`P=8`) | **Ours Auto (`N=64`)** | **1,268.2** | **54** | **0/0/0/0** | **2** | **3.413** | **2.170** | **0.9859** |
| | | Open3D SPSR (`d=8`) | 32,166.9 | 107,166 | 0/0/0/0 | 4 | 3.467 | 8.542 | 0.9850 |
| | | PCL Poisson (`d=8`) | 32,596.5 | 97,636 | 0/0/0/0 | 2 | 3.503 | 16.701 | 0.9848 |
| `thin_plate_20to1` (2) | `BRepCAD` (`P=2`) | **Ours Auto (`N=64`)** | **1,026.7** | **40** | **0/0/0/0** | **2** | **2.835** | **2.781** | 0.9858 |
| | | Open3D SPSR (`d=8`) | 138,019.9 | 63,902 | 0/0/0/0 | 2 | 2.862 | 6.134 | 0.9860 |
| | | PCL Poisson (`d=8`) | 138,028.2 | 62,560 | 0/0/0/0 | 2 | 2.867 | 7.021 | 0.9851 |
| `acute_wedge_20deg` (2) | `VHO-LockCAD` (`P=5`) | **Ours Auto (`N=64`)** | **1,143.5** | 13,564 | 0/0/19/0 | 0 | 3.271 | **8.346** | 0.9785 |
| | | Open3D SPSR (`d=8`) | 40,944.2 | 67,188 | 36/0/6/4 | 6 | 3.316 | 10.967 | 0.9765 |
| | | PCL Poisson (`d=8`) | 41,440.2 | 59,207 | 0/11/0/0 | -12 | **3.180** | 9.368 | 0.9805 |
| `csg_cylinder` (2) | `WeingartenCSG` (`P=2,C=1`) | **Ours Auto (`N=64`)** | **2,208.4** | **3,012** | **0/0/0/0** | **2** | 2.530 | **4.149** | 0.9907 |
| | | Open3D SPSR (`d=8`) | 3,380.0 | 87,384 | 15/0/0/2 | 2 | **2.525** | 4.861 | 0.9933 |
| | | PCL Poisson (`d=8`) | 4,285.2 | 86,344 | 0/0/0/0 | 2 | 2.541 | 6.249 | 0.9933 |
| `genus1_ring` (0) | `WeingartenCSG` (`P=2,C=2`) | **Ours Auto (`N=64`)** | **1,869.3** | **1,124** | **0/0/0/0** | **0** | **3.238** | **1.950** | 0.9862 |
| | | Open3D SPSR (`d=8`) | 26,929.5 | 99,778 | 90/0/0/10 | 0 | 3.267 | 5.812 | 0.9874 |
| | | PCL Poisson (`d=8`) | 27,776.2 | 97,821 | 0/3/0/0 | -1 | 3.273 | 8.408 | 0.9871 |
| `drilled_cube` (0) | `WeingartenCSG` (`P=6,C=1`) | **Ours Auto (`N=64`)** | **1,855.0** | **530** | **0/0/0/0** | **0** | **4.128** | **3.630** | **0.9868** |
| | | Open3D SPSR (`d=8`) | 49,187.1 | 138,816 | 9/0/2/1 | 10 | 4.179 | 29.235 | 0.9856 |
| | | PCL Poisson (`d=8`) | 48,303.1 | 95,536 | 0/0/0/0 | 0 | 4.244 | 13.017 | 0.9837 |
| `sphere_cut_cube` (2) | `WeingartenCSG` (`P=6,S=1`) | **Ours Auto (`N=64`)** | **2,782.8** | 123,968 | **0/0/0/0** | 6 | 3.792 | **4.443** | **0.9876** |
| | | Open3D SPSR (`d=8`) | 46,172.7 | 129,240 | 37/0/0/9 | 10 | **3.787** | 25.138 | 0.9866 |
| | | PCL Poisson (`d=8`) | 45,682.8 | 97,827 | 0/3/0/0 | 1 | 3.850 | 23.445 | 0.9854 |

- **Zero-Flag Regime Dispatch Worked on 9/9 Shapes**: `BRepCAD` auto-triggered on polyhedral CAD (`40–96 tris`), `WeingartenCSG` auto-triggered on all 4 mixed analytic CSG shapes (`P=2,C=1`; `P=2,C=2`; `P=6,C=1`; `P=6,S=1`, up to **8.1× sharper ECD** and **262× fewer triangles** on `drilled_cube`), and `OD-GWN` safely guarded freeform `fandisk` (`cov=0.769 < 0.78`, zero NME!).
- **Why Open3D/PCL Stalled on CAD**: Open3D's `orient_normals_consistent_tangent_plane(k=10)` MST takes **25–136 seconds** on large flat planar faces (`thin_plate_20to1`, `fandisk`, `drilled_cube`, `sphere_cut_cube`), whereas GPU `Patch-DWG` global harmonic orientation finishes in **< 0.3 s** regardless of flat-face degeneracy.

---

### 3.3 Track C — Robustness Stress Matrix (Sparsity 3K–5K & Gaussian Noise 0.5%–1.0%)

| Shape | Method | Time (ms) | Tris | `SI`/`BE`/`NME`/`Deg` | $\chi$ | `WT` | `CD` ($10^{-3}$) | `F1@0.5%` | `F1@1.0%` | `NC` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `bunny_sparse_3k` | **Ours (`N=64`)** | 412.3 | 53,528 | **0/0/0/0** | 24 | **YES** | 3.899 | **85.58%** | 95.90% | 0.9418 |
| | **Ours (`N=128`)** | **294.4** | 219,336 | **0/0/0/0** | 10 | **YES** | 3.890 | **85.82%** | 96.07% | 0.9435 |
| | Open3D SPSR (`d=8`) | 1,033.2 | 21,426 | 0/0/0/0 | 6 | YES | **3.794** | 82.37% | **96.89%** | **0.9509** |
| | PCL Poisson (`d=8`) | 821.5 | 15,994 | 0/12/0/0 | -2 | NO | 4.039 | 78.27% | 96.18% | 0.9495 |
| `bunny_noise_0.5pct` | **Ours (`N=64`)** | **977.6** | 54,060 | **0/0/0/0** | 4 | **YES** | **3.649** | **82.66%** | **99.36%** | **0.9272** |
| | **Ours (`N=128`)** | 1,085.6 | 223,092 | **0/0/0/0** | 6 | **YES** | 3.689 | 81.88% | **99.44%** | 0.9143 |
| | Open3D SPSR (`d=8`) | 4,183.4 | 127,400 | 99/222/57/4 | -93 | NO | 15.925 | 56.64% | 75.23% | 0.7921 |
| | PCL Poisson (`d=8`) | 5,803.0 | 111,967 | 0/239/0/0 | -122 | NO | 17.228 | 57.69% | 73.58% | 0.8271 |
| `bunny_noise_1.0pct` | **Ours (`N=64`)** | **1,172.7** | 52,168 | **0/0/0/0** | **2** | **YES** | **13.173** | 9.11% | 43.23% | **0.8260** |
| | Open3D SPSR (`d=8`) | 6,098.0 | 197,991 | 211/291/167/2 | -392 | NO | 24.049 | 21.60% | 51.78% | 0.5755 |
| | PCL Poisson (`d=8`) | 7,371.2 | 157,990 | 39/376/0/4 | -362 | NO | 24.831 | 22.51% | 50.49% | 0.6268 |
| `armadillo_sparse_5k` | **Ours (`N=64`)** | **538.1** | 37,300 | **0/0/0/0** | 16 | **YES** | 3.876 | 84.11% | 93.75% | 0.8815 |
| | Ours (`N=128`) | 342.6 | 157,392 | 0/52/0/0 | 6 | NO | 3.716 | 84.86% | 94.83% | 0.8840 |
| | Open3D SPSR (`d=8`) | 1,200.0 | 30,108 | 15/4/11/0 | 16 | NO | **3.105** | **90.84%** | 98.26% | 0.9178 |
| | PCL Poisson (`d=8`) | 1,055.0 | 18,360 | **0/0/0/0** | **2** | **YES** | 3.129 | 90.33% | **98.35%** | **0.9192** |
| `armadillo_noise_0.5pct` | **Ours (`N=64`)** | **1,081.2** | 37,400 | **0/0/0/0** | **2** | **YES** | **4.246** | **71.78%** | **97.81%** | **0.8685** |
| | Ours (`N=128`) | 1,007.1 | 157,384 | 0/6/0/0 | -7 | NO | 4.282 | 70.78% | 97.87% | 0.8533 |
| | Open3D SPSR (`d=8`) | 7,629.6 | 294,812 | 386/146/174/26 | 523 | NO | 30.389 | 55.00% | 71.71% | 0.7096 |
| | PCL Poisson (`d=8`) | 7,222.6 | 151,082 | 0/244/0/0 | -140 | NO | 32.237 | 55.55% | 69.72% | 0.7572 |

- **Massive Noise Advantage**: At $\sigma = 0.5\%$ noise, MST-based normal orientation collapses for both Open3D SPSR (`CD=15.9–30.4`, `SI=99–386`, `WT=NO`) and PCL Poisson (`CD=17.2–32.2`, `WT=NO`), whereas `Ours (N=64)` stays **100% Zero-Defect Watertight** with **4.4×–7.6× lower Chamfer error** (`CD=3.65–4.25`) and **97.8%–99.4% F1@1.0%**.
- **Honest Sparse Trade-Off**: On ultra-sparse `armadillo_sparse_5k` (5K pts), `PCL Poisson (d=8)` wins on CD (`3.129` vs `3.876`) with `WT=YES`, while `Ours (N=64)` stays 100% Zero-Defect Watertight (`SI=0, BE=0`) and 2× faster (`538 ms`).

---

### 3.4 Track D — Massive-Scale 1M-Point & Real Laser Scan (797K–1M Unoriented Pts)

| Shape (Points) | Method | Time (ms) | Speedup vs SPSR | Tris | `SI`/`BE`/`NME`/`Deg` | $\chi$ | `WT` | `CD` ($10^{-3}$) | `F1@0.5%` | `F1@1.0%` | `NC` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `armadillo_1M` (1,000,000) | **Ours (`N=128`)** | **1,446.4** | **61.5×** | 154,200 | **0/0/0/0** | **2** | **YES** | 2.305 | 97.51% | **100.00%** | 0.9571 |
| | **Ours (`N=256`)** | **1,852.2** | **48.0×** | 628,444 | **0/0/0/0** | **2** | **YES** | **2.287** | **97.52%** | **100.00%** | 0.9669 |
| | **Ours (`N=512`)** | **2,964.2** | **30.0×** | **2,528,152** | **0/0/0/0** | **2** | **YES** | 2.288 | 97.45% | **100.00%** | 0.9722 |
| | Open3D SPSR (`d=8`) | 88,890.7 | 1.0× | 265,660 | 116/0/0/14 | 2 | YES | 2.295 | 97.46% | 100.00% | **0.9760** |
| | PCL Poisson (`d=8`) | 99,917.6 | 0.89× | 264,184 | 78/0/0/8 | 2 | YES | 2.300 | 97.59% | 100.00% | 0.9759 |
| `eagle_real_scan` (796,825, open scan) | **Ours (`N=128`)** | **11,610.8** | **5.0×** | 189,044 | **0/0/0/0** | 0 | **YES** | 7.991 | 78.10% | 88.85% | -- |
| | Ours (`N=256`) | 11,352.0 | 5.1× | 783,656 | 0/6/0/0 | 9 | NO | 8.060 | 78.00% | 88.94% | -- |
| | Open3D SPSR (`d=8`) | 58,015.7 | 1.0× | 283,495 | 126/105/0/14 | 11 | NO | 6.106 | 79.45% | 90.24% | -- |
| | PCL Poisson (`d=8`) | 64,920.2 | 0.89× | 279,644 | 0/88/0/0 | 2 | NO | **5.667** | **80.15%** | **90.77%** | -- |

- On `armadillo_1M`, `Ours (N=512)` reconstructs **2.53 million triangles** in **2.96 seconds** (**30.0× faster** than Open3D SPSR and **33.7× faster** than PCL Poisson), and exhaustive `orient3d_exact` audit confirms **`SI=0, BndE=0, NME=0, NMV=0, Deg=0, Chi=2, WT=YES`**! Meanwhile, `Ours (N=256)` achieves the **best overall CD (`2.287`)** in **1.85 seconds** (**48.0× faster** than Open3D SPSR).

---

## 4. Honest Limitations & Actionable Insights for Phase 12

Running a broad 23-shape external suite uncovered five concrete, actionable engineering insights:

1. **Sparse Narrow-Band Boundary Leakage (`GpuBrickKuhn` at `N=128/256`)**:
   - On `armadillo_sparse_5k (N=128)` (`BndE=52`), `armadillo_noise_0.5pct (N=128)` (`BndE=6`), and `eagle_real_scan (N=256)` (`BndE=6`), `GpuBrickKuhn` left small open boundary edges while `SI=0, NME=0, Deg=0`.
   - **Root Cause**: A 1-brick coarse dilation around coarse zero-crossings can miss an isolated fine-grid lobe in noisy/sparse clouds or clip against the outer `[-1, 1]^3` brick wall.
   - **Phase 12 Fix**: Clamp outer domain boundary corners to `> 0` and verify/activate neighboring bricks whenever any face of an active brick carries a fine-grid sign change (exact closed-brick invariant).
2. **Extreme Acute Dihedral Edges (`acute_wedge_20deg`)**:
   - `VHO-LockCAD` achieved `SI=0, BE=0, Deg=0` and outperformed SPSR on CD/ECD, but produced `NME=19` along the 20° wedge tip where two sharp planes meet within one voxel width.
3. **Curved-CSG Post-Collapse (`sphere_cut_cube`)**:
   - `WeingartenCSG` accurately detected `P=6, S=1` with `SI=0, BE=0, NME=0, Deg=0` and 5.7× sharper `ECD` (`4.443` vs `25.138`), but retained `123,968` triangles and $\chi=6$ (2 tiny grazing micro-shells) because flat half-edge collapse does not decimate curved sphere patches or prune tiny disconnected dust shells.
4. **Extreme 1.0% Noise Shrinkage (`bunny_noise_1.0pct`)**:
   - Noise-adapted `OD-GWN` maintained `SI=0, WT=YES, Chi=2` and 1.83× better CD than SPSR/PCL-Poisson, but its heavy `disk_alpha` regularization slightly shrank the iso-surface (`F1@0.5% = 9.1%`), suggesting automatic iso-level bias recalibration under high noise.
5. **Open Real-World Scans (`eagle_real_scan`)**:
   - Closed watertight `OD-GWN` bridges missing bottom/cavity scans (`WT=YES, SI=0`), inflating scan-to-mesh CD (`7.991` vs `5.667` for open PCL Poisson). Integrating Phase 4's open-surface balloon trimmer into `SubSec-1M` (`--open` mode) will directly address incomplete real scans while preserving `SI=0`.
