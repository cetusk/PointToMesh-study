# Phase 39: SV-VER (Spatially-Varying Viscous Envelope Reconstruction) Head-to-Head Benchmark

## 1. 4-Method Comparison across 7 Benchmark Shapes
| Case | Method | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `holed_sphere_32deg` | OD-GWN (N=48) | 40,992 | 619.6 | 0 | 0 | 0 | 0 | 2 | 0.01957 | 0.02892 | 0.05345 | max_sag=0.150 |
| `holed_sphere_32deg` | Uniform Viscous (v=0.55) | 33,436 | 118.5 | 0 | 0 | 0 | 0 | 2 | 0.01965 | 0.02501 | 0.05133 | max_sag=0.111 |
| `holed_sphere_32deg` | Auto-Brush (Phase 38) | 33,924 | 132.4 | 0 | 0 | 0 | 0 | 2 | 0.01752 | 0.02013 | 0.03776 | max_sag=0.027 |
| `holed_sphere_32deg` | SV-VER (4-Pillar, N=48->96) | 157,844 | 757.4 | 0 | 0 | 0 | 0 | 2 | 0.01727 | 0.02027 | 0.04376 | max_sag=0.063 |
| `l_shaped_hole_sphere` | OD-GWN (N=48) | 41,620 | 643.0 | 0 | 0 | 0 | 0 | 2 | 0.01610 | 0.01903 | 0.03753 |  |
| `l_shaped_hole_sphere` | Uniform Viscous (v=0.55) | 33,792 | 112.3 | 0 | 0 | 0 | 0 | 2 | 0.01706 | 0.01921 | 0.03759 |  |
| `l_shaped_hole_sphere` | Auto-Brush (Phase 38) | 33,812 | 128.6 | 0 | 0 | 0 | 0 | 2 | 0.01624 | 0.01781 | 0.03493 |  |
| `l_shaped_hole_sphere` | SV-VER (4-Pillar, N=48->96) | 158,168 | 768.9 | 0 | 0 | 0 | 0 | 2 | 0.01605 | 0.01842 | 0.03761 | N_eff=96, bricks=34.4%, pde=103ms |
| `mixed_hole_ridges_noise` | OD-GWN (N=48) | 43,604 | 498.4 | 0 | 0 | 0 | 0 | 2 | 0.02013 | 0.02799 | 0.04716 |  |
| `mixed_hole_ridges_noise` | Uniform Viscous (v=0.55) | 34,552 | 136.7 | 0 | 0 | 0 | 0 | 2 | 0.02161 | 0.02887 | 0.05529 |  |
| `mixed_hole_ridges_noise` | Auto-Brush (Phase 38) | 34,228 | 150.4 | 0 | 0 | 0 | 0 | 2 | 0.02255 | 0.02789 | 0.06852 |  |
| `mixed_hole_ridges_noise` | SV-VER (4-Pillar, N=48->96) | 166,916 | 809.4 | 0 | 0 | 0 | 0 | 2 | 0.01993 | 0.02508 | 0.04784 | N_eff=96, bricks=31.4%, pde=102ms |
| `bumpy_ribbed_sphere` | OD-GWN (N=48) | 43,376 | 508.5 | 0 | 0 | 0 | 0 | 2 | 0.01655 | 0.01876 | 0.03846 |  |
| `bumpy_ribbed_sphere` | Uniform Viscous (v=0.55) | 34,512 | 134.9 | 0 | 0 | 0 | 0 | 2 | 0.01881 | 0.02097 | 0.04154 |  |
| `bumpy_ribbed_sphere` | Auto-Brush (Phase 38) | 33,536 | 153.9 | 0 | 0 | 0 | 0 | 2 | 0.02012 | 0.02310 | 0.04781 |  |
| `bumpy_ribbed_sphere` | SV-VER (4-Pillar, N=48->96) | 166,696 | 721.0 | 0 | 0 | 0 | 0 | 2 | 0.01661 | 0.01881 | 0.03846 | N_eff=96, bricks=30.7%, pde=2ms |
| `noisy_cube_90deg` | OD-GWN (N=48) | 63,608 | 762.4 | 0 | 0 | 0 | 0 | 2 | 0.02393 | 0.02679 | 0.04792 |  |
| `noisy_cube_90deg` | Uniform Viscous (v=0.55) | 51,400 | 113.2 | 0 | 0 | 0 | 0 | 2 | 0.02510 | 0.02759 | 0.04818 |  |
| `noisy_cube_90deg` | Auto-Brush (Phase 38) | 50,920 | 129.0 | 0 | 0 | 0 | 0 | 2 | 0.02575 | 0.02851 | 0.05051 |  |
| `noisy_cube_90deg` | SV-VER (4-Pillar, N=48->96) | 237,716 | 1271.2 | 0 | 0 | 0 | 0 | 2 | 0.02378 | 0.02667 | 0.04728 | N_eff=96, bricks=55.8%, pde=1ms |
| `noisy_sphere_1.2pct` | OD-GWN (N=48) | 37,136 | 790.3 | 0 | 0 | 0 | 0 | 2 | 0.01561 | 0.01731 | 0.03471 |  |
| `noisy_sphere_1.2pct` | Uniform Viscous (v=0.55) | 30,720 | 145.3 | 0 | 0 | 0 | 0 | 2 | 0.01672 | 0.01831 | 0.03555 |  |
| `noisy_sphere_1.2pct` | Auto-Brush (Phase 38) | 30,636 | 166.0 | 0 | 0 | 0 | 0 | 2 | 0.01629 | 0.01792 | 0.03496 |  |
| `noisy_sphere_1.2pct` | SV-VER (4-Pillar, N=48->96) | 141,268 | 1014.5 | 0 | 0 | 0 | 0 | 2 | 0.01567 | 0.01739 | 0.03455 | N_eff=96, bricks=30.0%, pde=1ms |
| `open_wavy_sheet` | OD-GWN (N=48) | 33,016 | 377.2 | 0 | 0 | 0 | 0 | 2 | 0.08510 | 0.16456 | 0.50484 |  |
| `open_wavy_sheet` | Uniform Viscous (v=0.55) | 27,528 | 70.0 | 0 | 0 | 0 | 0 | 2 | 0.05331 | 0.05358 | 0.06116 |  |
| `open_wavy_sheet` | Auto-Brush (Phase 38) | 25,652 | 88.6 | 0 | 0 | 0 | 0 | -12 | 0.04397 | 0.04508 | 0.05800 |  |
| `open_wavy_sheet` | SV-VER (4-Pillar, N=48->96) | 29,905 | 110.9 | 0 | 12971 | 0 | 0 | -206 | 0.01204 | 0.01419 | 0.03207 | ZeroThickOpen (N=96) |

## 2. Targeted 4-Pillar Ablation Study
| Pillar | Case | Off (CD / P95) | On (CD / P95) | CD Gain | P95 Gain | Audit |
|---|---|---:|---:|---:|---:|---|
| Pillar 2 (Adaptive 2x Bricks) | `bumpy_ribbed_sphere` | 0.01717 / 0.03890 | 0.01661 / 0.03846 | **+3.2%** | **+1.1%** | SI=0, NME=0, Deg=0 |
| Pillar 3 (Anisotropic Crease) | `noisy_cube_90deg` | 0.02378 / 0.04728 | 0.02378 / 0.04728 | **+0.0%** | **+0.0%** | SI=0, NME=0, Deg=0 |
| Pillar 4 (Zero-Thick Open) | `open_wavy_sheet` | 0.02783 / 0.03634 | 0.01204 / 0.03207 | **+56.7%** | **+11.8%** | SI=0, NME=0, Deg=0 |

## 3. 2x SHA-256 Bit-Identical Determinism
- `sv_ver_l_hole`: **MATCH** (`74019fb7383b28b9...`)
- `sv_ver_mixed`: **MATCH** (`7bd7abba9f9d4bfb...`)
- `sv_ver_noisy_cube`: **MATCH** (`9c1799a14a02e94b...`)
- `sv_ver_open_sheet`: **MATCH** (`abbf90c5edb59da3...`)
