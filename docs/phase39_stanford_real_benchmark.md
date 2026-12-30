# Phase 39 Real Stanford 3D Scan Benchmark (Armadillo, Bunny, Dragon & Partial Range Scan)

Metrics `CD`, `RMS`, `P95` are in **permille (‰ = 10⁻³ of bounding-box diagonal)** — lower is better.

| Dataset | Method | N_eff | Tris | Time (ms) | CD (‰) | RMS (‰) | P95 (‰) | SI | BndE | NME | Deg | χ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `armadillo` | OD-GWN | 64 | 37,552 | 741.9 | 2.159 | 2.720 | 6.257 | 0 | 0 | 0 | 0 | 2 |
| `armadillo` | Uniform Viscous | 64 | 29,384 | 308.6 | 3.149 | 3.758 | 7.653 | 0 | 0 | 0 | 0 | 8 |
| `armadillo` | Auto-Brush (Ph38) | 64 | 27,384 | 338.3 | 4.268 | 7.061 | 17.918 | 0 | 0 | 0 | 0 | 12 |
| `armadillo` | SV-VER (4-Pillar) | 128 | 145,636 | 1065.1 | 2.040 | 2.629 | 6.225 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | OD-GWN | 64 | 35,408 | 1652.8 | 2.520 | 3.272 | 6.666 | 0 | 0 | 0 | 0 | -2 |
| `armadillo_damaged` | Uniform Viscous | 64 | 28,116 | 379.8 | 3.067 | 3.872 | 7.827 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | Auto-Brush (Ph38) | 64 | 25,920 | 400.3 | 4.437 | 7.532 | 21.540 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_damaged` | SV-VER (4-Pillar) | 128 | 140,200 | 2441.0 | 2.444 | 3.047 | 6.434 | 0 | 0 | 0 | 0 | -14 |
| `bunny` | OD-GWN | 64 | 57,144 | 875.8 | 2.926 | 3.483 | 7.000 | 0 | 0 | 0 | 0 | -2 |
| `bunny` | Uniform Viscous | 64 | 46,084 | 249.4 | 3.462 | 3.922 | 7.410 | 0 | 0 | 0 | 0 | 0 |
| `bunny` | Auto-Brush (Ph38) | 64 | 45,156 | 294.2 | 3.894 | 4.601 | 8.808 | 0 | 0 | 0 | 0 | 2 |
| `bunny` | SV-VER (4-Pillar) | 128 | 218,788 | 1319.3 | 2.898 | 3.438 | 7.028 | 0 | 0 | 0 | 0 | 2 |
| `dragon` | OD-GWN | 64 | 37,852 | 788.5 | 2.772 | 3.517 | 7.702 | 0 | 0 | 0 | 0 | -2 |
| `dragon` | Uniform Viscous | 64 | 30,216 | 331.6 | 3.964 | 4.764 | 9.821 | 0 | 0 | 0 | 0 | 6 |
| `dragon` | Auto-Brush (Ph38) | 64 | 28,100 | 377.7 | 5.375 | 7.468 | 17.950 | 0 | 0 | 0 | 0 | 10 |
| `dragon` | SV-VER (4-Pillar) | 128 | 149,460 | 1119.5 | 2.614 | 3.341 | 7.401 | 0 | 10 | 0 | 0 | -1 |
| `armadillo_partial_scan` | OD-GWN | 64 | 67,716 | 683.3 | 28.144 | 52.964 | 152.934 | 0 | 0 | 0 | 0 | 0 |
| `armadillo_partial_scan` | Uniform Viscous | 64 | 42,388 | 262.0 | 12.382 | 12.584 | 15.895 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | Auto-Brush (Ph38) | 64 | 40,656 | 295.3 | 11.643 | 12.055 | 16.530 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | SV-VER (4-Pillar) | 128 | 58,557 | 364.7 | 1.716 | 2.305 | 5.775 | 0 | 14565 | 2 | 0 | -77 |
