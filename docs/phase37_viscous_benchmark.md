# Phase 37: Viscous Envelope Reconstruction & Macro Paste-Sculpting Benchmark

| Case | Mode | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `holed_sphere_32deg` | Baseline OD-GWN (N=48) | 6,086 | 391.5 | 0 | 0 | 0 | 0 | 2 | 0.01765 | 0.02141 | 0.03989 | cap_r=0.976, max_sag=0.121 |
| `holed_sphere_32deg` | ViscousEnvelope v=0.00 | 33,436 | 104.9 | 0 | 0 | 0 | 0 | 2 | 0.02101 | 0.02604 | 0.04983 | bridge_r=0.048, cap_r=0.934, max_sag=0.114 |
| `holed_sphere_32deg` | ViscousEnvelope v=0.45 | 33,444 | 112.4 | 0 | 0 | 0 | 0 | 2 | 0.02089 | 0.02705 | 0.05102 | bridge_r=0.142, cap_r=0.926, max_sag=0.128 |
| `holed_sphere_32deg` | ViscousEnvelope v=0.85 | 33,572 | 117.0 | 0 | 0 | 0 | 0 | 2 | 0.02092 | 0.02692 | 0.04985 | bridge_r=0.217, cap_r=0.928, max_sag=0.128 |
| `holed_sphere_32deg` | Macro Brush: Add+Smooth (3 strokes) | 33,708 | 120.9 | 0 | 0 | 0 | 0 | 2 | 0.01884 | 0.02078 | 0.04057 | cap_r=0.982, max_sag=0.037 |
| `bumpy_ribbed_sphere` | Thick Paste Auto-Coat (v=0.90) | 44,792 | 180.5 | 0 | 0 | 0 | 0 | 2 | 0.02568 | 0.03374 | 0.08913 | Thick rounded coat over ridges |
| `bumpy_ribbed_sphere` | Macro Brush: Thin/Reveal Relief | 45,228 | 162.6 | 0 | 0 | 0 | 0 | 2 | 0.02337 | 0.03131 | 0.07863 | CD improved -9.0% back to crisp ridges! |
| `torus_blank_canvas` | Blank-Canvas Coat Paint (16 strokes) | 15,396 | 126.2 | 0 | 0 | 0 | 0 | 0 | 0.07930 | 0.07967 | 0.09130 | Painted from 0 tris -> watertight torus (chi=0)! |
| `open_wavy_sheet` | Auto Open-Sheet Viscous Coat (v=0.35) | 25,200 | 77.4 | 0 | 0 | 0 | 0 | 0 | 0.04577 | 0.04643 | 0.05577 | open_sheet=True, bridge_r=0.118 |

## 2x SHA-256 Bit-Identical Determinism
- `holed_visc_085`: **MATCH** (`e3487ad8b3f87460...`)
- `bumpy_thin_recipe`: **MATCH** (`934c07e44efe7469...`)
- `torus_blank_paint`: **MATCH** (`b5c19689972ed190...`)
- `open_sheet_coat`: **MATCH** (`f0d2f6c42107f228...`)
