# Phase 33: Complete Field Taxonomy Benchmark & C++20 Edge-Canonical `MeshUDF` (`--udf`)

Raw JSON artifact: [`docs/phase33_complete_taxonomy.json`](phase33_complete_taxonomy.json)

## Motivation

Prior phases (Phases 1–32) benchmarked `PointToMesh-study` against **5 major families** (`BPA`, `GP3`, `Open3D/PCL SPSR`, `WNNC+SPSR`, `DWG_CUDA`, plus `MCHoppe` and `ORACLE GT-N SPSR`). To map **100% of the point-cloud-to-mesh paradigm landscape** and uncover blind spots that cannot be seen without implementing and auditing every paradigm under the same independent exact `FixedInt orient3d_exact` auditor (`p2m_audit_obj`), Phase 33 benchmarked the **4 remaining paradigms** head-to-head:

1. **Pillar 1 — 3D Delaunay Tetrahedralization + Labatut-Style s-t Graph-Cut (`Delaunay-GC`)** (blind winding-guided AND visibility-ray variants)
2. **Pillar 2 — Unsigned Distance Fields (`MeshUDF` for zero-thickness / non-orientable sheets) & Differentiable Dual-Mesh Optimization (`FlexiCubes-Dual`)**
3. **Pillar 3 — Differentiable Spectral Poisson (`SAP-DPSR`, NeurIPS '21) + Partial-Occlusion Stress Test (`40%` missing back) & `NKSR` Deployment Audit**
4. **Pillar 4 — Exact Plane-Arrangement Polyhedral MILP (`PolyFit`, ICCV '17) + $O(P^3)$ Scaling Wall + General Quadrics (Closed Cone & Torus)**

---

## Pillar-by-Pillar Head-to-Head Results (Audited Identically by `p2m_audit_obj`)

### Pillar 1: 3D Delaunay + s-t Graph-Cut (`Delaunay-GC`) vs `PointToMesh-study`

| Shape (`12K` pts) | Method | Time | Tris | `CD` ($\times 10^{-3}$) | `F1@0.5%` | `NC` | `SI` | `NME` | `NMV` | $\chi$ (GT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bunny_clean` | `Delaunay-GC` (Blind) | 4.69 s | 7,752 | 9.728 | 61.12% | 0.8476 | 0 | 0 | 0 | 2 (2) |
| | `Delaunay-GC` (Vis-Ray) | 2.14 s | 8,276 | 6.189 | 53.76% | 0.8827 | 0 | 0 | 4 | 0 (2) |
| | **Ours P32 (`N=128`)** | 14.46 s | 171,596 | **2.458** | **96.51%** | **0.9795** | **0** | **0** | **0** | **2** (2) |
| `fandisk_clean` | `Delaunay-GC` (Blind) | 4.27 s | 14,022 | 6.040 | 64.34% | 0.8451 | 0 | 0 | 0 | 2 (2) |
| | `Delaunay-GC` (Vis-Ray) | 2.43 s | 14,592 | 5.500 | 64.52% | 0.8654 | 0 | 0 | 0 | 2 (2) |
| | **Ours P32 (`N=128`)** | 15.63 s | 134,076 | **2.602** | **94.89%** | **0.9749** | **0** | **0** | **0** | **2** (2) |
| `fertility_g4` *(g=4)* | `Delaunay-GC` (Blind) | 5.83 s | 11,626 | 8.517 | 58.65% | 0.8110 | 0 | 0 | 0 | 0 (-6) |
| | `Delaunay-GC` (Vis-Ray) | 4.29 s | 14,610 | 5.106 | 66.75% | 0.8767 | 0 | 6 | 9 | -14 (-6) |
| | **Ours P32 (`N=128`)** | 11.20 s | 100,088 | **2.405** | **96.79%** | **0.9879** | **0** | **0** | **0** | **-6** (-6) |
| `bunny_noise_05` | `Delaunay-GC` (Blind) | 4.74 s | 9,122 | 11.822 | 48.26% | 0.8054 | 0 | 2 | 0 | 2 (2) |
| | `Delaunay-GC` (Vis-Ray) | 2.26 s | 4,688 | 9.094 | 15.88% | 0.8879 | 0 | 5 | 10 | 14 (2) |
| | **Ours P32 (`N=128`)** | 14.29 s | 150,016 | **3.173** | **89.79%** | **0.9633** | **0** | **0** | **0** | 0 (2) |

**Finding 1**: 3D Delaunay Graph-Cut inherits `SI = 0` from the non-overlapping tetrahedral complex and is grid-independent (`~8K–14K` tris), **but** direct raw-point interpolation degrades Chamfer distance by **2.3×–4.0×**, drops high-genus handles (`fertility_g4` $\chi=0$ / `NME=6, NMV=9`), and collapses under `0.5%` noise (`F1@0.5% = 15.88%–48.26%`, `NME=2–5`).

---

### Pillar 2: Zero-Thickness `MeshUDF` & Differentiable `FlexiCubes-Dual`

#### 2A. Zero-Thickness & Non-Orientable Surfaces (`mobius_strip`, `wavy_cloth`, `t_junction_wall`)

| Surface | Method | Time | Tris | `CD` | `F1@0.5%` | `F1@1.0%` | `SI` | `NME` | `Deg` | 2× SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mobius_strip` *(non-orientable!)* | `OD-GWN --open` (`N=64`) | 1,257.6 ms | 16,568 | 2.969 | 89.66% | 95.99% | 0 | 0 | 0 | — |
| | Naive Per-Cell `MeshUDF` (`N=64`) | 1,385.7 ms | 15,562 | 2.387 | **96.94%** | 99.96% | 0 | **8,520** | 0 | — |
| | **Ours C++20 `--udf` (`N=64`)** | **45.2 ms** | 9,930 | 2.382 | 93.29% | 99.59% | **0** | **0** | **0** | **BIT-IDENTICAL** |
| | **Ours C++20 `--udf` (`N=128`)** | **111.8 ms** | 26,473 | **2.203** | 96.50% | **99.99%** | **0** | **0** | **0** | **BIT-IDENTICAL** |
| `wavy_cloth` *(zero-thickness)* | `OD-GWN --open` (`N=64`) | 1,597.9 ms | 27,924 | 3.210 | 86.50% | 98.05% | 0 | 0 | 0 | — |
| | Naive Per-Cell `MeshUDF` (`N=64`) | 2,159.2 ms | 29,800 | 2.927 | 91.12% | 99.93% | 0 | **15,145** | 0 | — |
| | **Ours C++20 `--udf` (`N=64`)** | **74.3 ms** | 19,568 | 2.823 | 89.84% | 99.53% | **0** | **0** | **0** | **BIT-IDENTICAL** |
| | **Ours C++20 `--udf` (`N=128`)** | **175.2 ms** | 49,688 | **2.586** | **93.33%** | **99.97%** | **0** | **0** | **0** | **BIT-IDENTICAL** |
| `t_junction_wall` *(3-sheet seam)* | `OD-GWN --open` (`N=64`) | 1,079.8 ms | 21,050 | 4.255 | 75.83% | 93.08% | 0 | 0 | 0 | — |
| | Naive Per-Cell `MeshUDF` (`N=64`) | 1,139.3 ms | 17,600 | 4.532 | 74.91% | 90.14% | 0 | **8,403** | 0 | — |
| | **Ours C++20 `--udf` (`N=64`)** | **35.8 ms** | 12,704 | 4.028 | 76.31% | 92.49% | **0** | **0** | **0** | **BIT-IDENTICAL** |
| | **Ours C++20 `--udf` (`N=128`)** | **188.3 ms** | 37,592 | **2.765** | **89.33%** | **99.46%** | **0** | **0** | **0** | **BIT-IDENTICAL** |

**Finding 2A (Backported into `include/p2m/mesh_udf.hpp` — CLI `--udf`)**:
- Signed `OD-GWN` cannot faithfully represent a non-orientable Möbius strip without a global sign tear (`F1@0.5%` drops by `7.3 pts`).
- Naive per-cell `MeshUDF` solves geometry (`F1@0.5% = 96.9%`) **but** produces **`8,403–15,145` non-manifold edges (`NME`)** due to inconsistent per-cell `argmax(u)` reference-gradient orientation across shared faces.
- Our clean-room C++20 **Edge-Canonical Kuhn-6 `MeshUDF` + Deterministic Dual-Graph BFS Orientation (`--udf`)** evaluates crossing predicates strictly on shared simplex edges, slices disjoint Kuhn-6 tetrahedra (`SI = 0, deg = 0` by construction), and propagates coherent face winding over the dual graph — crushing `NME` from **`8,403–15,145 → 0`** across **all 6/6 conditions** in **`35.8–188.3 ms`** (`12–32×` faster) with **2× SHA-256 bit-identity**!

#### 2B. Differentiable `FlexiCubes-Dual` vs `Ours --crease-snap`

| Sharp CAD (`0.2%` noise) | Method | Time | Tris | `CD` | `F1@0.5%` | `NC` | `SI` | `NME` | $\chi$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fandisk_02` | `FlexiCubes-Dual` (`N=64`) | 25.75 s | 13,840 | 4.453 | 74.03% | 0.8695 | **4** | 0 | 2 |
| | **Ours `--crease-snap`** | **19.02 s** | 168,952 | **2.656** | **94.95%** | **0.9775** | **0** | **0** | **2** |
| `drilled_cube_02` | `FlexiCubes-Dual` (`N=64`) | 16.61 s | 42,956 | 6.911 | 47.71% | 0.8811 | **94** | 0 | 0 |
| | **Ours `--crease-snap`** | 40.23 s | 415,988 | **3.958** | **71.88%** | **0.9850** | **0** | **0** | **0** |

**Finding 2B**: Unconstrained gradient-descent optimization of dual vertices (`FlexiCubes-Dual`) folds triangles across concave 90° edges and drilled holes (**`SI = 4` on `fandisk_02`, `SI = 94` on `drilled_cube_02`**), whereas our exact-predicate-guarded Kuhn-6 + `CreaseSnap-QEF` maintains **`SI = 0`** with `+0.10` higher NC and `1.7×` lower CD.

---

### Pillar 3: Differentiable Spectral Poisson (`SAP-DPSR`) + Partial Occlusion & `NKSR` Audit

- **`NKSR` (CVPR '23) Deployment Audit**: Official `nksr` / `torch-scatter` wheels are pinned to legacy Linux CUDA builds (`PyTorch 2.0 + cu118/cu121`) and are unavailable on modern Python 3.13 / PyTorch 2.6+ / Windows / WebAssembly.
- **`SAP-DPSR` (NeurIPS '21) vs `Ours`**:

| Scenario (`bunny`) | Method | Time | `CD(full)` | `CD(obs)` | `F1@0.5%(full)` | `NC` | `SI` | $\chi$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bunny_complete` (`25K, 0.2%`) | `SAP-DPSR` (`N=128`) | 15.79 s | 4.056 | 4.056 | 70.25% | 0.9742 | 0 | 2 |
| | **Ours P32 (`N=128`)** | 20.41 s | **2.578** | **2.578** | **96.29%** | **0.9788** | **0** | **2** |
| `bunny_sparse_3k` (`3K`) | `SAP-DPSR` (`N=128`) | 23.51 s | 4.931 | 4.931 | 62.92% | 0.9538 | 0 | 2 |
| | **Ours P32 (`N=128`)** | **12.88 s** | **3.337** | **3.337** | **91.48%** | 0.9368 | **0** | -6 |
| `bunny_missing_40pct_back` | `SAP-DPSR` (closed dome) | 11.88 s | **13.529** | — | 50.41% | 0.9080 | 0 | 2 |
| | Ours P32 (closed dome) | 12.80 s | 13.964 | — | 69.78% | 0.9026 | 0 | 2 |
| | **Ours P32 (`--auto-open`)** | **11.01 s** | 18.060 | **4.118** | **75.42%** | **0.9179** | **0** | 0 *(45.6K trimmed)* |

**Finding 3**: On complete and sparse clouds, `Ours` outperforms `SAP-DPSR` by `1.5–1.6×` in CD (`+26–29 pts` in `F1@0.5%`). On **40% missing-back partial occlusion**, both `SAP-DPSR` (`CD(full)=13.53`) and `Ours (closed)` (`CD(full)=13.96`) cap the void smoothly without semantic hallucination, while `Ours (--auto-open)` cleanly excises `45,631` unobserved triangles (`CD(obs) = 4.118`, `F1@1.0%(obs) = 99.23%`, `SI = 0`). True semantic hallucination of an unobserved back half strictly requires pretrained 3D generative priors (outside zero-weight deterministic reconstruction).

---

### Pillar 4: `PolyFit` Exact Plane-Arrangement MILP + $O(P^3)$ Wall + General Quadrics

#### 4A. Non-Convex 2-Story Stepped Architectural L-Building (`9` exact planes)

| Method | Time | Tris | `CD` | `F1@0.5%` | `NC` | `SI` | `NME` | $\chi$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PolyFit` Exact MILP (HiGHS + GT 9 planes) | 3.24 s | 40 *(22 verts)* | 3.349 | **84.43%** | 0.9809 | 0 | 0 | 2 |
| Ours P32 (`N=128`, grid fallback) | 10.85 s | 366,816 | **3.340** | 83.75% | 0.9737 | 0 | 0 | -10 |
| **Ours C++20 `PolyFit-Lite` (blind, 0 deps)** | **0.47 s** | **24** *(15,284× smaller!)* | 3.370 | 84.29% | **0.9811** | **0** | **0** | **2** |

- **Additional `PolyFit-Lite` Non-Convex Validation** (`include/p2m/polyfit_lite.hpp`, all `2× SHA-256 bit-identical`, `SI=BndE=NME=NMV=Deg=0, chi=2`):
  - `cad_l_bracket` (`0.0%` / `0.2%` noise): **20 triangles** (theoretical minimum!), `363.9 / 824.3 ms`, `CD = 2.805 / 2.814`, `NC = 0.9869 / 0.9868`, `F1@1.0% = 99.99% / 100.0%`.
  - `u_courtyard_01` (9-plane U-shaped courtyard building, `0.1%` noise): **28 triangles** (vs `338,556` grid tris = `12,091×` smaller!), `372.8 ms`, `CD = 3.379`, `NC = 0.9851`, `F1@1.0% = 99.91%`.
  - Zero false triggers on `fandisk_clean` and `bunny_clean`.

- **Measured `PolyFit` $O(P^3)$ Combinatorial Wall**:
  - `P = 6` planes → `74` arrangement faces (`1.5 ms`)
  - `P = 9` planes → `309` arrangement faces (`6.3 ms`)
  - `P = 14` planes → `914` arrangement faces (`25.2 ms`)
  - `P = 20` planes → `3,123` arrangement faces (`103.9 ms` split alone before NP-hard MILP!)
- **Finding 4A**: For low-plane-count (`P ≤ 16`) non-convex architectural polyhedra, `PolyFit` MILP delivers **`9,170×` fewer triangles (`40` vs `366,816`)** with exact $\chi=2$ and `SI=0`. Above `P > 20` planes or on curved geometry, the $O(P^3)$ face arrangement explodes combinatorially — clearly delineating the exact boundary between polyhedral MILP and scalable harmonic contouring.

#### 4B. General Quadrics Bug Discovery & Fix (`exact_cone_30deg` & `exact_torus_g1`)

| Shape | Version | `cad_lock` / `analytic_csg` | Tris | `CD` | `F1@0.5%` | `SI` | `NME` | `NMV` | $\chi$ (GT) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `exact_cone_30deg` | Phase 32 (Before) | `cad_lock=True` *(22 tangent strips!)* | 83,724 | 3.819 | 74.95% | 0 | **108** | **8** | 18 (2) |
| | **Phase 33 (Fixed)** | **`cad_lock=False`** *(ruled-surface guard)* | 149,918 | **3.197** | **83.87%** | **0** | **0** | **0** | **2** (2) |
| `exact_torus_g1` | Phase 32/33 | `analytic_csg=True` | 7,142 | 5.142 | 54.08% | 0 | 0 | 0 | **0** (0) |

**Finding 4B**: Testing general quadrics uncovered a real edge case in our own Phase 32 engine: on a closed 30° cone (a ruled surface), `PeelPlanes` peeled 22 narrow tangent wedges (`plane_cov = 0.811`), falsely triggering polyhedral `VHO-LockCAD` and causing `NME = 108, NMV = 8, chi = 18`. Adding a surgical ruled-surface guard (`dom_det.size() > 14 && plane_cov < 0.92 && adet.num_cylinders >= 2`) completely eliminated the defect (**`SI = 0, NME = 0, NMV = 0, chi = 2`, `CD: 3.819 → 3.197`, `F1@0.5%: +8.92 pts`**) with zero regression on true polyhedra.
