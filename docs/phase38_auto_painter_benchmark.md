# Phase 38: Autonomous Viscous Painter (`--viscous-auto`) Benchmark

| Case | Mode | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Diagnostics |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `holed_sphere_32deg` | Uniform Viscous v=0.55 | 33,432 | 109.2 | 0 | 0 | 0 | 0 | 2 | 0.02040 | 0.02486 | 0.04967 | max_sag=0.106, holes=0, strokes=0 |
| `holed_sphere_32deg` | Autonomous Painter (--viscous-auto) | 33,960 | 138.0 | 0 | 0 | 0 | 0 | 2 | 0.01890 | 0.02189 | 0.04191 | max_sag=0.017, holes=1, strokes=55 |
| `holed_sphere_32deg` | Autonomous From Blank (--viscous-auto --viscous-blank) | 34,288 | 271.3 | 0 | 0 | 0 | 0 | 2 | 0.02080 | 0.02369 | 0.04364 | max_sag=0.011, holes=1, strokes=132 |
| `mixed_hole_ridges_noise` | Uniform Thick Paste (v=0.85) | 40,928 | 141.3 | 0 | 0 | 0 | 0 | 2 | 0.02339 | 0.03019 | 0.06796 | holes=0, noisy=0, relief=0, strokes=0 |
| `mixed_hole_ridges_noise` | Autonomous Painter (--viscous-auto) | 40,740 | 170.4 | 0 | 0 | 0 | 0 | 2 | 0.02294 | 0.02813 | 0.06771 | holes=1, noisy=20, relief=32, strokes=54 |
| `noisy_sphere_1.2pct` | Uniform Low Viscous (v=0.10) | 30,472 | 137.6 | 0 | 0 | 0 | 0 | 2 | 0.01827 | 0.02007 | 0.03915 | noise=0.00, noisy=0, strokes=0 |
| `noisy_sphere_1.2pct` | Autonomous Painter (--viscous-auto) | 30,092 | 148.6 | 0 | 0 | 0 | 0 | 2 | 0.01795 | 0.01982 | 0.03935 | noise=0.71, noisy=20, strokes=21 |
| `open_wavy_sheet` | Autonomous Painter (--viscous-auto) | 25,628 | 100.8 | 0 | 0 | 0 | 0 | -12 | 0.04524 | 0.04631 | 0.05885 | open_sheet=True, strokes=36 |

## 2x SHA-256 Bit-Identical Determinism & Recipe Roundtrip
- `auto_holed_sphere`: **MATCH** (`c9c7356d78693c1d...`)
- `auto_holed_from_blank`: **MATCH** (`c0309d50aebebab3...`)
- `auto_mixed_defect`: **MATCH** (`2113936ac0cd003e...`)
- `auto_noisy_sphere`: **MATCH** (`7bca15abed8585c2...`)
- `auto_recipe_save_replay_roundtrip`: **MATCH** (`56cb7f9b469daa8c...`)
