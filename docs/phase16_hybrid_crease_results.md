# Phase 16 — Hybrid CAD + Freeform Sharp Crease Locking (`HybridCrease-Snap`) Evaluation

**Date**: 2026-12-27  
**Hardware**: Google Colab Tesla T4 GPU (`sm_75`, CUDA 13.0)  
**Canonical Data**: [`phase16_hybrid_crease_results.json`](phase16_hybrid_crease_results.json)

---

## Hypothesis & Design

Mixed mechanical + sculpted CAD models such as **`fandisk`** (`plane_cov = 0.47–0.57`) sit in the middle regime between pure polyhedral/analytic CAD (`plane_cov >= 0.78`) and pure smooth organic shapes (`plane_cov < 0.08`). We implemented and tested **`HybridCrease-Snap`** ([`include/p2m/hybrid_crease.hpp`](../include/p2m/hybrid_crease.hpp)):

1. **Strict Hybrid Gate**: Triggers only when `plane_cov >= 0.15` and bimodal dihedral crease fraction `sharp_pt_frac >= 0.025` (zero overhead on smooth organic, sparse, noisy, and pure B-Rep/CSG clouds).
2. **Ridge-Straddling Vertex Projection**: Identifies mesh vertices within `0.95 h` of detected sharp crease points whose 1-ring triangles straddle a dihedral angle `>= 26°`, clusters local `k=28` raw input points into 1–3 tangent planes, and projects onto the exact 2-sheet intersection line $P_A \cap P_B$ or 3-sheet corner $P_A \cap P_B \cap P_C$.
3. **Inductive Exact Self-Intersection Gate**: Validates every candidate vertex move locally against all AABB-overlapping triangles via exact `FixedInt` `triangles_self_intersect_exact` before committing, guaranteeing `SI=0, BndE=0, NME=0, Deg=0` by induction.

---

## Controlled A/B Results on `fandisk` & 21-Shape Zero-Regression Audit

| Case | Mode | Total Time | `hc_ms` | Snapped (Edge / Corner) | `CD` ($\times 10^{-3}$) | **`ECD`** ($\times 10^{-3}$) | `F1@0.5%` | `NC` | Exact Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fandisk` ($N=64$) | **OFF (Default `OctBSP`)** | **557.8 ms** | 0.0 ms | `0 / 0` | **2.790** | **5.532** | **91.66%** | **0.9758** | `SI=0, BE=0, NME=0, χ=2` |
| `fandisk` ($N=64$) | ON (`--hybrid-crease`) | 5,586.6 ms | 4,960.8 ms | `877 / 15` | 2.843 | 9.082 (+3.55) | 91.32% | 0.9728 | `SI=0, BE=0, NME=0, χ=2` |
| `fandisk` ($N=128$) | **OFF (Default `GpuBrickKuhn`)** | **530.5 ms** | 0.0 ms | `0 / 0` | **2.750** | **8.382** | **92.50%** | **0.9814** | `SI=0, BE=0, NME=0, χ=2` |
| `fandisk` ($N=128$) | ON (`--hybrid-crease`) | 13,767.4 ms | 13,146.9 ms | `1,545 / 14` | 2.768 | 11.027 (+2.65) | 92.08% | 0.9804 | `SI=0, BE=0, NME=0, χ=2` |

- **Gate Precision**: Across the remaining **20/20** main benchmark shapes (Tracks A, B, and C — including `fertility_g4` with `plane_cov = 0.149`), `HybridCrease-Snap` recorded **0 false triggers** (`hc_trig = false`, `hc_ms = 0.0 ms`) and **21/21 `SI=0, BndE=0, NME=0, Deg=0`**.
- **Exact Guarantee Verified**: Even with `877–1,545` snapped ridge vertices, the inductive local `triangles_self_intersect_exact` gate preserved **zero self-intersections and exact Euler characteristic $\chi = 2$** on `fandisk`.

---

## Negative Result Analysis & Architectural Decision

Although `HybridCrease-Snap` succeeded in maintaining `SI = 0` and `0/20` false triggers, **fixed-connectivity vertex snapping strictly degraded bidirectional Edge Chamfer Distance (`ECD`) on `fandisk`** (`5.532 → 9.082` at $N=64$, `8.382 → 11.027` at $N=128$) and slightly degraded `CD` and `NC`, while adding `5.0–13.1 s` of exact predicate verification:

- **Root Cause**: When a curved dihedral ridge crosses a fixed Kuhn-6 tetrahedralization or OctBSP grid obliquely, the mesh edges do **not** run parallel to the curved crease. Pulling ridge-straddling vertices onto $P_A \cap P_B$ without **topology-modifying edge flips / edge splits** folds adjacent diagonal edges into a sawtooth band of spurious $>28^\circ$ dihedral creases, which directly penalizes bidirectional `ECD`.
- **Decision**: In accordance with strict empirical validation, **`HybridCrease-Snap` is disabled by default** in `p2m_sota_runner` (retained behind the opt-in `--hybrid-crease` flag for full reproducibility) and documented in `paper/p2m.tex` §*Negative results and limits*. Genuine hybrid curved-crease locking without sawtooth inflation remains an open frontier requiring topology-adaptive edge alignment (e.g., exact-guarded edge-flip / feature-aligned remeshing) rather than fixed-connectivity snapping.
