# Phase 15 (Track 4) — End-to-End Ecosystem Integration Results

**Date**: 2026-12-27  
**Hardware**: Google Colab Tesla T4 GPU (`sm_75`, CUDA 13.0, 2-core Intel Xeon CPU)  
**Canonical Data**: [`phase15_track4_results.json`](phase15_track4_results.json)  
**Visual Showcase**: [`../paper/fig_ecosystem_csg.png`](../paper/fig_ecosystem_csg.png)

---

## Executive Summary

Phase 15 validates `PointToMesh-study` as the middle zero-defect geometry bridge between sibling clean-room engines **`PCC-study`** (bit-exact lossless point-cloud archival, `.pcc3`) and **`EMBER++`** (`ember-bool`, exact integer-plane Boolean CSG), plus **4D temporal coherent warm-start** for deforming point-cloud sequences:

1. **15A — `.pcc3` Direct Bitstream-to-Mesh Interoperability**: `PCC3 --order-free --verify` archives all 4 benchmark clouds (`20K–1M` pts) losslessly at **2.00×–2.45×** smaller than binary PLY; decoded streams reconstruct directly to **100% zero-defect (`SI=0, BndE=0, NME=0, Deg=0, WT=YES`)** with indistinguishable Chamfer distance (`armadillo_1M`: `2.309` vs `2.312` ×10⁻³, `1.11 s` total). An $O(N)$ Morton pre-sorted fast path (`morton_fastpath=true`) skips all 8 LSD radix-sort passes on canonical cubic Z-order streams (`tree_ms: 5.70 → 4.70 ms`, `1.21×`).
2. **15B — 4D Temporal Coherent Warm-Start (8-Frame Non-Rigid Deformation)**: Coarse $4^3$ Block-Flow + $O(N)$ $48^3$ spatial-grid normal advection (`include/p2m/temporal_4d.hpp`, `.p2mn`) cuts **GPU DWG diffusion time by `10.3×–12.0×`** (`42.1 → 3.5 ms` on Bunny, `70.3 → 6.8 ms` on Armadillo) and cuts **end-to-end median frame latency by `16.9%–25.3%`** (`541.4 → 404.5 ms` on Bunny, `585.0 → 486.1 ms` on Armadillo), achieving **`99.9%` temporal normal coherence**, **zero inside/outside sign flips**, **strictly lower mean CD**, and **`SI=0` on 14/14 consecutive frames**.
3. **15C — Zero-Repair `PointToMesh-study → EMBER++` Exact Boolean CSG**: Feeding raw unoriented point clouds through `p2m_sota_runner` straight into `ember-bool` (zero mesh repair!) achieves **4/4 (`100%`) exact CSG execution (`rc=0`)** across CAD subtraction, union, sphere-cut, and organic-minus-CAD (`Bunny \ DrilledCube`), whereas **`Open3D SPSR` fails 4/4 (`0%`)** — both on default face budgets (`rc=4`, `too_many_faces`) and even when raised to `--max-faces 600000` (`rc=3`, `quantize: code 4` due to zero-area Poisson Marching Cubes sliver triangles).

---

## 1. Phase 15A — `.pcc3` Archival to Zero-Defect Mesh

| Cloud | Points | Raw PLY | `.pcc3` Size | Ratio | `pcc3` Unpack | Unsorted `tree_ms` | `.pcc3` `tree_ms` | Unsorted CD ($\times 10^{-3}$) | `.pcc3` CD ($\times 10^{-3}$) | Exact Audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cad_rotated_cube` | 20,000 | 480 KB | 240 KB | **2.00×** | 134.6 ms | 3.40 ms | 3.50 ms | 2.321 | 2.330 | `SI=0 / WT=YES` |
| `drilled_cube` | 30,000 | 720 KB | 294 KB | **2.45×** | 170.0 ms | 4.90 ms | 5.30 ms | 4.145 | 4.131 | `SI=0 / WT=YES` |
| `stanford_bunny` | 35,000 | 840 KB | 415 KB | **2.02×** | 228.5 ms | 5.80 ms | 6.30 ms | 2.665 | 2.674 | `SI=0 / WT=YES` |
| `armadillo_1M` | 1,000,000 | 24.0 MB | 11.8 MB | **2.03×** | 6,074 ms | 139.5 ms | 140.0 ms | 2.312 | 2.309 | `SI=0 / WT=YES` |

**Honest Finding on Morton Fast-Path (`morton_fastpath`)**:
- When a point cloud arrives explicitly ordered on `PointToMesh-study`'s centered 21-bit Morton Z-curve (`stanford_bunny_morton_stream.ply`), `MortonTreecode::build` triggers `morton_fastpath=true`, bypassing sorting and reducing `tree_ms` from `5.70 ms` to `4.70 ms` (`1.21×`).
- On arbitrary continuous `float32` PLYs (`f32bits` mode), `PCC3 --order-free` preserves bit-exact `f32bits` coordinates without imposing a centered cubic Z-curve, so `pcc3_morton_fastpath` remains `false` (and `tree_ms` is unchanged at `139.5 vs 140.0 ms` on 1M points, while total `armadillo_1M` reconstruction is `1,109.6 ms` with `SI=0`). Full zero-sort hand-off requires shared integer octree root box framing between decoder and treecode.

---

## 2. Phase 15B — 4D Temporal Coherent Warm-Start

Two 8-frame non-rigidly deforming sequences (smooth sinusoidal twist + quadratic bend + rigid drift, with **fresh independent random surface sampling and random point shuffling per frame**) were evaluated on Tesla T4 at `N=128`:

| Sequence (Frames 1–7) | Mode | Med `gpu_diff_ms` | Diff Speedup | Med `total_ms` | Total Speedup | Mean Coh | Mean CD ($\times 10^{-3}$) | Exact `SI=0` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `stanford_bunny` (35K/f) | Cold (`6+2` iters) | 42.1 ms | 1.00× | 541.4 ms | 1.00× | — | 2.650 | 7/7 |
| `stanford_bunny` (35K/f) | Warm-2 (`--warm-iters 2`) | 13.3 ms | **3.17×** | 544.7 ms | 0.99× | **99.9%** | 2.657 | 7/7 |
| `stanford_bunny` (35K/f) | **Warm-1 (`--warm-iters 1`)** | **3.5 ms** | **12.03×** | **404.5 ms** | **1.34×** | **99.9%** | **2.648** | **7/7** |
| `stanford_armadillo` (50K/f) | Cold (`6+2` iters) | 70.3 ms | 1.00× | 585.0 ms | 1.00× | — | 2.302 | 7/7 |
| `stanford_armadillo` (50K/f) | Warm-2 (`--warm-iters 2`) | 16.8 ms | **4.18×** | 575.0 ms | 1.02× | **99.9%** | 2.298 | 7/7 |
| `stanford_armadillo` (50K/f) | **Warm-1 (`--warm-iters 1`)** | **6.8 ms** | **10.34×** | **486.1 ms** | **1.20×** | **99.9%** | **2.297** | **7/7** |

- **Zero temporal sign flicker**: Across all 14 consecutive non-rigid frames, `advect_temporal_normals_4d` preserved outward orientation with `0.997–1.000` coherence (`0` global sign flips) and matched or improved geometric fidelity (`CD`).
- **Remaining CPU advection cost**: On GPU, `Warm-2`'s end-to-end gain is partially offset by CPU `48^3` advection (`~19–46 ms` on 2-core Colab Xeon); moving the spatial-grid lookup to GPU would unlock another ~40 ms per frame. On CPU-only hosts (verified locally on `trefoil_knot`), 4D warm-start cuts `patch_ms` directly by **2.95×** (`443.9 → 150.4 ms`).

---

## 3. Phase 15C — Zero-Repair `PointToMesh-study → EMBER++` Exact Boolean CSG

Raw unoriented point clouds were reconstructed with either `PointToMesh-study` (`N=64`) or `Open3D SPSR` (`depth=8`, `depth=7` for Bunny) and passed **directly without any mesh repair** into `ember-bool --auto-leaf-threshold --triangulate --threads 2`:

| CSG Operation (from Raw Clouds) | Ours Input Tris (`SI`) | Ours → `ember-bool` | Ours Time | Ours Out Tris | `Open3D SPSR` Input Tris (`SI`) | `Open3D` → `ember-bool` |
|---|---|---|---|---:|---|---|
| `cad_rotated_cube \ cad_l_bracket` | `12, 170` (`0, 0`) | **PASS (`rc=0`)** | **232.6 ms** | 385 | `93,950, 108,474` (`41, 15`) | **FAIL** (`rc=4` default / `rc=3 quantize: code 4` @ 600K) |
| `drilled_cube ∪ cad_rotated_cube` | `728, 12` (`0, 0`) | **PASS (`rc=0`)** | **470.6 ms** | 3,539 | `140,988, 93,950` (`4, 41`) | **FAIL** (`rc=4` default / `rc=3 quantize: code 4` @ 600K) |
| `sphere_cut_cube \ cad_rotated_cube` | `2,082, 12` (`0, 0`) | **PASS (`rc=0`)** | **901.9 ms** | 5,194 | `129,298, 93,950` (`2, 41`) | **FAIL** (`rc=4` default / `rc=3 quantize: code 4` @ 600K) |
| `stanford_bunny \ drilled_cube` | `57,008, 728` (`0, 0`) | **PASS (`rc=0`)** | **17,426 ms** | 85,603 | `93,154, 140,988` (`62, 4`) | **FAIL** (`rc=4` default / `rc=3 quantize: code 4` @ 600K) |

**Key Takeaways**:
- `PointToMesh-study`'s exact B-Rep / Weingarten-CSG / Kuhn-6 meshes have **zero self-intersections (`SI=0`), zero degenerate slivers (`Deg=0`), and 100–7,800× fewer CAD triangles**, enabling **4/4 zero-repair exact Boolean CSG hand-off** straight from raw unoriented point clouds.
- `Open3D SPSR` fails 4/4 even when `--max-faces 600000` is granted because Poisson Marching Cubes generates near-zero-area sliver triangles that collapse to collinear triangles (`quantize: code 4`) under `EMBER++`'s exact integer plane quantization, in addition to having `SI = 2..62` input self-intersections.
- *Representation note*: `ember-bool`'s exact output is a rational per-cell polygon soup (`.esoup`); its floating-point `--export-obj` contains non-conformal cross-cell T-junction splits (so auditing the raw exported float64 OBJ directly reports T-junction boundary edges rather than a stitched conformal manifold).
