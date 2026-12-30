# Phase 39: SV-VER (Spatially-Varying Viscous Envelope Reconstruction) Head-to-Head Benchmark

## 1. 4-Method Comparison across 7 Benchmark Shapes
| Case | Method | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `holed_sphere_32deg` | OD-GWN (N=48) | 40,992 | 639.8 | 0 | 0 | 0 | 0 | 2 | 0.01957 | 0.02892 | 0.05345 | max_sag=0.150 |
| `holed_sphere_32deg` | Uniform Viscous (v=0.55) | 33,436 | 110.2 | 0 | 0 | 0 | 0 | 2 | 0.01965 | 0.02501 | 0.05133 | max_sag=0.111 |
| `holed_sphere_32deg` | Auto-Brush (Phase 38) | 33,924 | 130.0 | 0 | 0 | 0 | 0 | 2 | 0.01752 | 0.02013 | 0.03776 | max_sag=0.027 |
| `holed_sphere_32deg` | SV-VER (4-Pillar, N=48->96) | 134,800 | 273.9 | 0 | 0 | 0 | 0 | 2 | 0.02024 | 0.02348 | 0.04924 | max_sag=0.086 |
| `l_shaped_hole_sphere` | OD-GWN (N=48) | 41,620 | 625.8 | 0 | 0 | 0 | 0 | 2 | 0.01610 | 0.01903 | 0.03753 |  |
| `l_shaped_hole_sphere` | Uniform Viscous (v=0.55) | 33,792 | 111.1 | 0 | 0 | 0 | 0 | 2 | 0.01706 | 0.01921 | 0.03759 |  |
| `l_shaped_hole_sphere` | Auto-Brush (Phase 38) | 33,812 | 131.0 | 0 | 0 | 0 | 0 | 2 | 0.01624 | 0.01781 | 0.03493 |  |
| `l_shaped_hole_sphere` | SV-VER (4-Pillar, N=48->96) | 135,012 | 283.7 | 0 | 0 | 0 | 0 | 2 | 0.01897 | 0.02133 | 0.03994 | N_eff=96, bricks=15.9%, pde=107ms |
| `mixed_hole_ridges_noise` | OD-GWN (N=48) | 43,604 | 495.6 | 0 | 0 | 0 | 0 | 2 | 0.02013 | 0.02799 | 0.04716 |  |
| `mixed_hole_ridges_noise` | Uniform Viscous (v=0.55) | 34,552 | 123.3 | 0 | 0 | 0 | 0 | 2 | 0.02161 | 0.02887 | 0.05529 |  |
| `mixed_hole_ridges_noise` | Auto-Brush (Phase 38) | 34,228 | 144.3 | 0 | 0 | 0 | 0 | 2 | 0.02255 | 0.02789 | 0.06852 |  |
| `mixed_hole_ridges_noise` | SV-VER (4-Pillar, N=48->96) | 136,776 | 282.7 | 0 | 0 | 0 | 0 | 2 | 0.02133 | 0.02724 | 0.06572 | N_eff=96, bricks=15.8%, pde=102ms |
| `bumpy_ribbed_sphere` | OD-GWN (N=48) | 43,376 | 517.6 | 0 | 0 | 0 | 0 | 2 | 0.01655 | 0.01876 | 0.03846 |  |
| `bumpy_ribbed_sphere` | Uniform Viscous (v=0.55) | 34,512 | 131.5 | 0 | 0 | 0 | 0 | 2 | 0.01881 | 0.02097 | 0.04154 |  |
| `bumpy_ribbed_sphere` | Auto-Brush (Phase 38) | 33,536 | 141.1 | 0 | 0 | 0 | 0 | 2 | 0.02012 | 0.02310 | 0.04781 |  |
| `bumpy_ribbed_sphere` | SV-VER (4-Pillar, N=48->96) | 138,400 | 296.6 | 0 | 0 | 0 | 0 | 2 | 0.01825 | 0.02043 | 0.04128 | N_eff=96, bricks=15.9%, pde=99ms |
| `noisy_cube_90deg` | OD-GWN (N=48) | 63,608 | 722.9 | 0 | 0 | 0 | 0 | 2 | 0.02393 | 0.02679 | 0.04792 |  |
| `noisy_cube_90deg` | Uniform Viscous (v=0.55) | 51,400 | 109.2 | 0 | 0 | 0 | 0 | 2 | 0.02510 | 0.02759 | 0.04818 |  |
| `noisy_cube_90deg` | Auto-Brush (Phase 38) | 50,920 | 126.0 | 0 | 0 | 0 | 0 | 2 | 0.02575 | 0.02851 | 0.05051 |  |
| `noisy_cube_90deg` | SV-VER (4-Pillar, N=48->96) | 218,780 | 330.8 | 0 | 0 | 0 | 0 | 2 | 0.02442 | 0.02715 | 0.04825 | N_eff=96, bricks=22.3%, pde=107ms |
| `noisy_sphere_1.2pct` | OD-GWN (N=48) | 37,136 | 780.3 | 0 | 0 | 0 | 0 | 2 | 0.01561 | 0.01731 | 0.03471 |  |
| `noisy_sphere_1.2pct` | Uniform Viscous (v=0.55) | 30,720 | 141.8 | 0 | 0 | 0 | 0 | 2 | 0.01672 | 0.01831 | 0.03555 |  |
| `noisy_sphere_1.2pct` | Auto-Brush (Phase 38) | 30,636 | 158.6 | 0 | 0 | 0 | 0 | 2 | 0.01629 | 0.01792 | 0.03496 |  |
| `noisy_sphere_1.2pct` | SV-VER (4-Pillar, N=48->96) | 121,828 | 270.4 | 0 | 0 | 0 | 0 | 2 | 0.01701 | 0.01860 | 0.03576 | N_eff=96, bricks=14.3%, pde=98ms |
| `open_wavy_sheet` | OD-GWN (N=48) | 33,016 | 360.8 | 0 | 0 | 0 | 0 | 2 | 0.08510 | 0.16456 | 0.50484 |  |
| `open_wavy_sheet` | Uniform Viscous (v=0.55) | 27,528 | 74.1 | 0 | 0 | 0 | 0 | 2 | 0.05331 | 0.05358 | 0.06116 |  |
| `open_wavy_sheet` | Auto-Brush (Phase 38) | 25,652 | 90.8 | 0 | 0 | 0 | 0 | -12 | 0.04397 | 0.04508 | 0.05800 |  |
| `open_wavy_sheet` | SV-VER (4-Pillar, N=48->96) | 25,393 | 106.8 | 0 | 11971 | 0 | 0 | -138 | 0.01174 | 0.01356 | 0.02972 | ZeroThickOpen (N=96) |

## 2. Targeted 4-Pillar Ablation Study
| Pillar | Case | Off (CD / P95) | On (CD / P95) | CD Gain | P95 Gain | Audit |
|---|---|---:|---:|---:|---:|---|
| Pillar 2 (Adaptive 2x Bricks) | `bumpy_ribbed_sphere` | 0.01941 / 0.04214 | 0.01825 / 0.04128 | **+6.0%** | **+2.0%** | SI=0, NME=0, Deg=0 |
| Pillar 3 (Anisotropic Crease) | `noisy_cube_90deg` | 0.02435 / 0.04807 | 0.02442 / 0.04825 | **-0.3%** | **-0.4%** | SI=0, NME=0, Deg=0 |
| Pillar 4 (Zero-Thick Open) | `open_wavy_sheet` | 0.02561 / 0.03546 | 0.01174 / 0.02972 | **+54.2%** | **+16.2%** | SI=0, NME=0, Deg=0 |

## 3. 2x SHA-256 Bit-Identical Determinism
- `sv_ver_l_hole`: **MATCH** (`441ea5943d8c2247...`)
- `sv_ver_mixed`: **MATCH** (`f243b0fb767df8d2...`)
- `sv_ver_noisy_cube`: **MATCH** (`4e987449b66072d5...`)
- `sv_ver_open_sheet`: **MATCH** (`dd5cb49d5d1d0bc5...`)
