# Phase 39: SV-VER (Spatially-Varying Viscous Envelope Reconstruction) Head-to-Head Benchmark

## 1. 4-Method Comparison across 7 Benchmark Shapes
| Case | Method | Tris | Time (ms) | SI | BndE | NME | Deg | χ | CD | RMS | P95 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `holed_sphere_32deg` | OD-GWN (N=48) | 40,992 | 741.6 | 0 | 0 | 0 | 0 | 2 | 0.01957 | 0.02892 | 0.05345 | max_sag=0.150 |
| `holed_sphere_32deg` | Uniform Viscous (v=0.55) | 33,444 | 116.5 | 0 | 0 | 0 | 0 | 2 | 0.01899 | 0.02416 | 0.04463 | max_sag=0.114 |
| `holed_sphere_32deg` | Auto-Brush (Phase 38) | 33,984 | 136.4 | 0 | 0 | 0 | 0 | 2 | 0.01758 | 0.02079 | 0.03781 | max_sag=0.017 |
| `holed_sphere_32deg` | SV-VER (4-Pillar, N=48->96) | 135,580 | 294.9 | 0 | 0 | 0 | 0 | 2 | 0.01766 | 0.02051 | 0.03875 | max_sag=0.038 |
| `l_shaped_hole_sphere` | OD-GWN (N=48) | 41,620 | 780.8 | 0 | 0 | 0 | 0 | 2 | 0.01610 | 0.01903 | 0.03753 |  |
| `l_shaped_hole_sphere` | Uniform Viscous (v=0.55) | 33,800 | 118.0 | 0 | 0 | 0 | 0 | 2 | 0.01680 | 0.01869 | 0.03693 |  |
| `l_shaped_hole_sphere` | Auto-Brush (Phase 38) | 33,856 | 153.0 | 0 | 0 | 0 | 0 | 2 | 0.01626 | 0.01790 | 0.03501 |  |
| `l_shaped_hole_sphere` | SV-VER (4-Pillar, N=48->96) | 134,972 | 312.6 | 0 | 0 | 0 | 0 | 2 | 0.01636 | 0.01807 | 0.03566 | N_eff=96, bricks=16.0%, pde=116ms |
| `mixed_hole_ridges_noise` | OD-GWN (N=48) | 43,604 | 590.2 | 0 | 0 | 0 | 0 | 2 | 0.02013 | 0.02799 | 0.04716 |  |
| `mixed_hole_ridges_noise` | Uniform Viscous (v=0.55) | 34,432 | 131.8 | 0 | 0 | 0 | 0 | 2 | 0.02227 | 0.02962 | 0.06197 |  |
| `mixed_hole_ridges_noise` | Auto-Brush (Phase 38) | 34,340 | 174.3 | 0 | 0 | 0 | 0 | 2 | 0.02248 | 0.02810 | 0.06909 |  |
| `mixed_hole_ridges_noise` | SV-VER (4-Pillar, N=48->96) | 137,356 | 303.6 | 0 | 0 | 0 | 0 | 2 | 0.02127 | 0.02658 | 0.06518 | N_eff=96, bricks=15.9%, pde=119ms |
| `bumpy_ribbed_sphere` | OD-GWN (N=48) | 43,376 | 607.6 | 0 | 0 | 0 | 0 | 2 | 0.01655 | 0.01876 | 0.03846 |  |
| `bumpy_ribbed_sphere` | Uniform Viscous (v=0.55) | 34,036 | 157.5 | 0 | 0 | 0 | 0 | 2 | 0.01943 | 0.02233 | 0.04497 |  |
| `bumpy_ribbed_sphere` | Auto-Brush (Phase 38) | 33,512 | 160.0 | 0 | 0 | 0 | 0 | 2 | 0.02017 | 0.02357 | 0.04824 |  |
| `bumpy_ribbed_sphere` | SV-VER (4-Pillar, N=48->96) | 137,756 | 319.3 | 0 | 0 | 0 | 0 | 2 | 0.01821 | 0.02055 | 0.04211 | N_eff=96, bricks=15.8%, pde=122ms |
| `noisy_cube_90deg` | OD-GWN (N=48) | 63,608 | 831.4 | 0 | 0 | 0 | 0 | 2 | 0.02393 | 0.02679 | 0.04792 |  |
| `noisy_cube_90deg` | Uniform Viscous (v=0.55) | 51,340 | 112.1 | 0 | 0 | 0 | 0 | 2 | 0.02495 | 0.02753 | 0.04867 |  |
| `noisy_cube_90deg` | Auto-Brush (Phase 38) | 50,712 | 136.9 | 0 | 0 | 0 | 0 | 2 | 0.02560 | 0.02852 | 0.05159 |  |
| `noisy_cube_90deg` | SV-VER (4-Pillar, N=48->96) | 223,200 | 313.3 | 0 | 0 | 0 | 0 | 2 | 0.02502 | 0.02770 | 0.04885 | N_eff=96, bricks=22.3%, pde=113ms |
| `noisy_sphere_1.2pct` | OD-GWN (N=48) | 37,136 | 951.5 | 0 | 0 | 0 | 0 | 2 | 0.01561 | 0.01731 | 0.03471 |  |
| `noisy_sphere_1.2pct` | Uniform Viscous (v=0.55) | 30,972 | 150.2 | 0 | 0 | 0 | 0 | 2 | 0.01738 | 0.01892 | 0.03586 |  |
| `noisy_sphere_1.2pct` | Auto-Brush (Phase 38) | 30,852 | 169.4 | 0 | 0 | 0 | 0 | 2 | 0.01694 | 0.01850 | 0.03546 |  |
| `noisy_sphere_1.2pct` | SV-VER (4-Pillar, N=48->96) | 122,084 | 304.2 | 0 | 0 | 0 | 0 | 2 | 0.01702 | 0.01860 | 0.03545 | N_eff=96, bricks=14.4%, pde=117ms |
| `open_wavy_sheet` | OD-GWN (N=48) | 33,016 | 392.1 | 0 | 0 | 0 | 0 | 2 | 0.08510 | 0.16456 | 0.50484 |  |
| `open_wavy_sheet` | Uniform Viscous (v=0.55) | 26,068 | 68.9 | 0 | 0 | 0 | 0 | 2 | 0.06297 | 0.06366 | 0.07324 |  |
| `open_wavy_sheet` | Auto-Brush (Phase 38) | 25,080 | 90.3 | 0 | 0 | 0 | 0 | 2 | 0.05389 | 0.05530 | 0.07110 |  |
| `open_wavy_sheet` | SV-VER (4-Pillar, N=48->96) | 25,393 | 102.0 | 0 | 11971 | 0 | 0 | -138 | 0.01174 | 0.01356 | 0.02972 | ZeroThickOpen (N=96) |

## 2. Targeted 4-Pillar Ablation Study
| Pillar | Case | Off (CD / P95) | On (CD / P95) | CD Gain | P95 Gain | Audit |
|---|---|---:|---:|---:|---:|---|
| Pillar 2 (Adaptive 2x Bricks) | `bumpy_ribbed_sphere` | 0.01935 / 0.04211 | 0.01821 / 0.04211 | **+5.9%** | **+0.0%** | SI=0, NME=0, Deg=0 |
| Pillar 3 (Anisotropic Crease) | `noisy_cube_90deg` | 0.02490 / 0.04852 | 0.02502 / 0.04885 | **-0.5%** | **-0.7%** | SI=0, NME=0, Deg=0 |
| Pillar 4 (Zero-Thick Open) | `open_wavy_sheet` | 0.02561 / 0.03546 | 0.01174 / 0.02972 | **+54.2%** | **+16.2%** | SI=0, NME=0, Deg=0 |

## 3. 2x SHA-256 Bit-Identical Determinism
- `sv_ver_l_hole`: **MATCH** (`8a6f8c00eb9916b5...`)
- `sv_ver_mixed`: **MATCH** (`e7deb7e6485a66ea...`)
- `sv_ver_noisy_cube`: **MATCH** (`b428a1153f89ac27...`)
- `sv_ver_open_sheet`: **MATCH** (`dd5cb49d5d1d0bc5...`)
