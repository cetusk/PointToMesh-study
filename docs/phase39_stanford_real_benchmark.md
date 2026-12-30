# Phase 39 Real Stanford 3D Scan Benchmark (Armadillo, Bunny, Dragon & Partial Range Scan)

Metrics `CD`, `RMS`, `P95` are in **permille (‰ = 10⁻³ of bounding-box diagonal)** — lower is better.

| Dataset | Method | N_eff | Tris | Time (ms) | CD (‰) | RMS (‰) | P95 (‰) | SI | BndE | NME | Deg | χ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `armadillo` | OD-GWN | 64 | 37,552 | 735.3 | 2.159 | 2.720 | 6.257 | 0 | 0 | 0 | 0 | 2 |
| `armadillo` | Uniform Viscous | 64 | 29,384 | 305.4 | 3.149 | 3.758 | 7.653 | 0 | 0 | 0 | 0 | 8 |
| `armadillo` | Auto-Brush (Ph38) | 64 | 27,384 | 337.4 | 4.268 | 7.061 | 17.918 | 0 | 0 | 0 | 0 | 12 |
| `armadillo` | SV-VER (4-Pillar) | 128 | 116,992 | 430.6 | 2.994 | 4.286 | 9.171 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | OD-GWN | 64 | 35,408 | 1879.0 | 2.520 | 3.272 | 6.666 | 0 | 0 | 0 | 0 | -2 |
| `armadillo_damaged` | Uniform Viscous | 64 | 28,116 | 418.1 | 3.067 | 3.872 | 7.827 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | Auto-Brush (Ph38) | 64 | 25,920 | 433.3 | 4.437 | 7.532 | 21.540 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_damaged` | SV-VER (4-Pillar) | 128 | 100,848 | 540.8 | 4.279 | 7.580 | 17.956 | 0 | 0 | 0 | 0 | 2 |
| `bunny` | OD-GWN | 64 | 57,144 | 956.5 | 2.926 | 3.483 | 7.000 | 0 | 0 | 0 | 0 | -2 |
| `bunny` | Uniform Viscous | 64 | 46,084 | 286.7 | 3.462 | 3.922 | 7.410 | 0 | 0 | 0 | 0 | 0 |
| `bunny` | Auto-Brush (Ph38) | 64 | 45,156 | 322.7 | 3.894 | 4.601 | 8.808 | 0 | 0 | 0 | 0 | 2 |
| `bunny` | SV-VER (4-Pillar) | 128 | 186,500 | 500.1 | 3.309 | 3.750 | 7.273 | 0 | 0 | 0 | 0 | 2 |
| `dragon` | OD-GWN | 64 | 37,852 | 1087.0 | 2.772 | 3.517 | 7.702 | 0 | 0 | 0 | 0 | -2 |
| `dragon` | Uniform Viscous | 64 | 30,216 | 330.6 | 3.964 | 4.764 | 9.821 | 0 | 0 | 0 | 0 | 6 |
| `dragon` | Auto-Brush (Ph38) | 64 | 28,100 | 380.5 | 5.375 | 7.468 | 17.950 | 0 | 0 | 0 | 0 | 10 |
| `dragon` | SV-VER (4-Pillar) | 128 | 117,536 | 478.9 | 3.875 | 6.035 | 12.096 | 0 | 0 | 0 | 0 | 0 |
| `armadillo_partial_scan` | OD-GWN | 64 | 67,716 | 627.8 | 28.144 | 52.964 | 152.934 | 0 | 0 | 0 | 0 | 0 |
| `armadillo_partial_scan` | Uniform Viscous | 64 | 42,388 | 234.6 | 12.382 | 12.584 | 15.895 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | Auto-Brush (Ph38) | 64 | 40,656 | 267.3 | 11.643 | 12.055 | 16.530 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | SV-VER (4-Pillar) | 128 | 51,552 | 294.7 | 1.722 | 2.312 | 5.702 | 0 | 11972 | 2 | 0 | -105 |
