# Phase 39: SV-VER (Spatially-Varying Viscous Envelope Reconstruction) Head-to-Head Benchmark

## 1. 4-Method Comparison across 7 Benchmark Shapes
| Case | Method | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `holed_sphere_32deg` | OD-GWN (N=48) | 40,992 | 663.6 | 0 | 0 | 0 | 0 | 2 | 0.01957 | 0.02892 | 0.05345 | max_sag=0.150 |
| `holed_sphere_32deg` | Uniform Viscous (v=0.55) | 33,436 | 110.2 | 0 | 0 | 0 | 0 | 2 | 0.01965 | 0.02501 | 0.05133 | max_sag=0.111 |
| `holed_sphere_32deg` | Auto-Brush (Phase 38) | 33,924 | 133.3 | 0 | 0 | 0 | 0 | 2 | 0.01752 | 0.02013 | 0.03776 | max_sag=0.027 |
| `holed_sphere_32deg` | SV-VER (4-Pillar, N=48->96) | 158,216 | 891.2 | 0 | 0 | 0 | 0 | 2 | 0.01614 | 0.01850 | 0.03704 | max_sag=0.055 |
| `l_shaped_hole_sphere` | OD-GWN (N=48) | 41,620 | 703.8 | 0 | 0 | 0 | 0 | 2 | 0.01610 | 0.01903 | 0.03753 |  |
| `l_shaped_hole_sphere` | Uniform Viscous (v=0.55) | 33,792 | 126.6 | 0 | 0 | 0 | 0 | 2 | 0.01706 | 0.01921 | 0.03759 |  |
| `l_shaped_hole_sphere` | Auto-Brush (Phase 38) | 33,812 | 131.5 | 0 | 0 | 0 | 0 | 2 | 0.01624 | 0.01781 | 0.03493 |  |
| `l_shaped_hole_sphere` | SV-VER (4-Pillar, N=48->96) | 158,260 | 889.5 | 0 | 0 | 0 | 0 | 2 | 0.01583 | 0.01812 | 0.03719 | N_eff=96, bricks=18.3%, pde=99ms |
| `mixed_hole_ridges_noise` | OD-GWN (N=48) | 43,604 | 496.1 | 0 | 0 | 0 | 0 | 2 | 0.02013 | 0.02799 | 0.04716 |  |
| `mixed_hole_ridges_noise` | Uniform Viscous (v=0.55) | 34,552 | 124.3 | 0 | 0 | 0 | 0 | 2 | 0.02161 | 0.02887 | 0.05529 |  |
| `mixed_hole_ridges_noise` | Auto-Brush (Phase 38) | 34,228 | 155.9 | 0 | 0 | 0 | 0 | 2 | 0.02255 | 0.02789 | 0.06852 |  |
| `mixed_hole_ridges_noise` | SV-VER (4-Pillar, N=48->96) | 167,284 | 1002.2 | 0 | 0 | 0 | 0 | 2 | 0.01997 | 0.02482 | 0.04875 | N_eff=96, bricks=19.1%, pde=102ms |
| `bumpy_ribbed_sphere` | OD-GWN (N=48) | 43,376 | 505.9 | 0 | 0 | 0 | 0 | 2 | 0.01655 | 0.01876 | 0.03846 |  |
| `bumpy_ribbed_sphere` | Uniform Viscous (v=0.55) | 34,512 | 151.3 | 0 | 0 | 0 | 0 | 2 | 0.01881 | 0.02097 | 0.04154 |  |
| `bumpy_ribbed_sphere` | Auto-Brush (Phase 38) | 33,536 | 163.7 | 0 | 0 | 0 | 0 | 2 | 0.02012 | 0.02310 | 0.04781 |  |
| `bumpy_ribbed_sphere` | SV-VER (4-Pillar, N=48->96) | 166,696 | 1078.6 | 0 | 0 | 0 | 0 | 2 | 0.01638 | 0.01854 | 0.03788 | N_eff=96, bricks=19.2%, pde=108ms |
| `noisy_cube_90deg` | OD-GWN (N=48) | 63,608 | 726.4 | 0 | 0 | 0 | 0 | 2 | 0.02393 | 0.02679 | 0.04792 |  |
| `noisy_cube_90deg` | Uniform Viscous (v=0.55) | 51,400 | 109.8 | 0 | 0 | 0 | 0 | 2 | 0.02510 | 0.02759 | 0.04818 |  |
| `noisy_cube_90deg` | Auto-Brush (Phase 38) | 50,920 | 126.7 | 0 | 0 | 0 | 0 | 2 | 0.02575 | 0.02851 | 0.05051 |  |
| `noisy_cube_90deg` | SV-VER (4-Pillar, N=48->96) | 240,372 | 2129.6 | 0 | 0 | 0 | 0 | 2 | 0.02394 | 0.02674 | 0.04796 | N_eff=96, bricks=27.0%, pde=106ms |
| `noisy_sphere_1.2pct` | OD-GWN (N=48) | 37,136 | 824.4 | 0 | 0 | 0 | 0 | 2 | 0.01561 | 0.01731 | 0.03471 |  |
| `noisy_sphere_1.2pct` | Uniform Viscous (v=0.55) | 30,720 | 145.2 | 0 | 0 | 0 | 0 | 2 | 0.01672 | 0.01831 | 0.03555 |  |
| `noisy_sphere_1.2pct` | Auto-Brush (Phase 38) | 30,636 | 159.0 | 0 | 0 | 0 | 0 | 2 | 0.01629 | 0.01792 | 0.03496 |  |
| `noisy_sphere_1.2pct` | SV-VER (4-Pillar, N=48->96) | 141,268 | 1522.3 | 0 | 0 | 0 | 0 | 2 | 0.01561 | 0.01731 | 0.03483 | N_eff=96, bricks=16.7%, pde=100ms |
| `open_wavy_sheet` | OD-GWN (N=48) | 33,016 | 370.1 | 0 | 0 | 0 | 0 | 2 | 0.08510 | 0.16456 | 0.50484 |  |
| `open_wavy_sheet` | Uniform Viscous (v=0.55) | 27,528 | 76.5 | 0 | 0 | 0 | 0 | 2 | 0.05331 | 0.05358 | 0.06116 |  |
| `open_wavy_sheet` | Auto-Brush (Phase 38) | 25,652 | 95.6 | 0 | 0 | 0 | 0 | -12 | 0.04397 | 0.04508 | 0.05800 |  |
| `open_wavy_sheet` | SV-VER (4-Pillar, N=48->96) | 29,905 | 108.6 | 0 | 12971 | 0 | 0 | -206 | 0.01204 | 0.01419 | 0.03207 | ZeroThickOpen (N=96) |

## 2. Targeted 4-Pillar Ablation Study
| Pillar | Case | Off (CD / P95) | On (CD / P95) | CD Gain | P95 Gain | Audit |
|---|---|---:|---:|---:|---:|---|
| Pillar 2 (Adaptive 2x Bricks) | `bumpy_ribbed_sphere` | 0.01691 / 0.03919 | 0.01638 / 0.03788 | **+3.2%** | **+3.3%** | SI=0, NME=0, Deg=0 |
| Pillar 3 (Anisotropic Crease) | `noisy_cube_90deg` | 0.02394 / 0.04796 | 0.02394 / 0.04796 | **+0.0%** | **+0.0%** | SI=0, NME=0, Deg=0 |
| Pillar 4 (Zero-Thick Open) | `open_wavy_sheet` | 0.02783 / 0.03634 | 0.01204 / 0.03207 | **+56.7%** | **+11.8%** | SI=0, NME=0, Deg=0 |

## 3. 2x SHA-256 Bit-Identical Determinism
- `sv_ver_l_hole`: **MATCH** (`40c6987a20a80bcc...`)
- `sv_ver_mixed`: **MATCH** (`2f665709e108d1c9...`)
- `sv_ver_noisy_cube`: **MATCH** (`0ae22bd0e3ca0c88...`)
- `sv_ver_open_sheet`: **MATCH** (`abbf90c5edb59da3...`)
