# Phase 38: Autonomous Viscous Painter (`--viscous-auto`) Benchmark

| Case | Mode | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Diagnostics |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `holed_sphere_32deg` | Uniform Viscous v=0.55 | 33,448 | 101.3 | 0 | 0 | 0 | 0 | 2 | 0.02025 | 0.02493 | 0.04752 | max_sag=0.111, holes=0, strokes=0 |
| `holed_sphere_32deg` | Autonomous Painter (--viscous-auto) | 33,980 | 116.9 | 0 | 0 | 0 | 0 | 2 | 0.01922 | 0.02285 | 0.04278 | max_sag=0.012, holes=1, strokes=55 |
| `holed_sphere_32deg` | Autonomous From Blank (--viscous-auto --viscous-blank) | 34,672 | 257.0 | 0 | 0 | 0 | 0 | 2 | 0.02333 | 0.02649 | 0.04558 | max_sag=0.010, holes=1, strokes=136 |
| `mixed_hole_ridges_noise` | Uniform Thick Paste (v=0.85) | 40,580 | 121.6 | 0 | 0 | 0 | 0 | 2 | 0.02705 | 0.03529 | 0.08743 | holes=0, noisy=0, relief=0, strokes=0 |
| `mixed_hole_ridges_noise` | Autonomous Painter (--viscous-auto) | 40,956 | 145.7 | 0 | 0 | 0 | 0 | 2 | 0.02329 | 0.02884 | 0.07092 | holes=1, noisy=20, relief=32, strokes=54 |
| `noisy_sphere_1.2pct` | Uniform Low Viscous (v=0.10) | 30,716 | 112.8 | 0 | 0 | 0 | 0 | 2 | 0.01847 | 0.02029 | 0.03938 | noise=0.00, noisy=0, strokes=0 |
| `noisy_sphere_1.2pct` | Autonomous Painter (--viscous-auto) | 30,320 | 133.7 | 0 | 0 | 0 | 0 | 2 | 0.01859 | 0.02038 | 0.03968 | noise=0.71, noisy=20, strokes=21 |
| `open_wavy_sheet` | Autonomous Painter (--viscous-auto) | 24,876 | 77.8 | 0 | 0 | 0 | 0 | 2 | 0.05538 | 0.05678 | 0.07180 | open_sheet=True, strokes=35 |

## 2x SHA-256 Bit-Identical Determinism & Recipe Roundtrip
- `auto_holed_sphere`: **MATCH** (`630151aca8edbb7e...`)
- `auto_holed_from_blank`: **MATCH** (`3dd086e181766741...`)
- `auto_mixed_defect`: **MATCH** (`cfcc4853a70278d5...`)
- `auto_noisy_sphere`: **MATCH** (`bfd18abea8b55f11...`)
- `auto_recipe_save_replay_roundtrip`: **MATCH** (`dbe81627e47b6627...`)
