# Phase 39 Real Stanford 3D Scan Benchmark (Armadillo, Bunny, Dragon & Partial Range Scan)

Metrics `CD`, `RMS`, `P95` are in **permille (‰ = 10⁻³ of bounding-box diagonal)** — lower is better.

| Dataset | Method | N_eff | Tris | Time (ms) | CD (‰) | RMS (‰) | P95 (‰) | SI | BndE | NME | Deg | χ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `armadillo` | OD-GWN | 64 | 37,552 | 768.7 | 2.159 | 2.720 | 6.257 | 0 | 0 | 0 | 0 | 2 |
| `armadillo` | Uniform Viscous | 64 | 29,384 | 357.4 | 3.149 | 3.758 | 7.653 | 0 | 0 | 0 | 0 | 8 |
| `armadillo` | Auto-Brush (Ph38) | 64 | 27,384 | 342.8 | 4.268 | 7.061 | 17.918 | 0 | 0 | 0 | 0 | 12 |
| `armadillo` | SV-VER (4-Pillar) | 128 | 145,624 | 1234.8 | 2.025 | 2.604 | 6.125 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | OD-GWN | 64 | 35,408 | 1683.6 | 2.520 | 3.272 | 6.666 | 0 | 0 | 0 | 0 | -2 |
| `armadillo_damaged` | Uniform Viscous | 64 | 28,116 | 372.9 | 3.067 | 3.872 | 7.827 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | Auto-Brush (Ph38) | 64 | 25,920 | 388.2 | 4.437 | 7.532 | 21.540 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_damaged` | SV-VER (4-Pillar) | 128 | 140,212 | 2413.5 | 2.440 | 3.042 | 6.457 | 0 | 0 | 0 | 0 | -10 |
| `bunny` | OD-GWN | 64 | 57,144 | 1060.7 | 2.926 | 3.483 | 7.000 | 0 | 0 | 0 | 0 | -2 |
| `bunny` | Uniform Viscous | 64 | 46,084 | 261.4 | 3.462 | 3.922 | 7.410 | 0 | 0 | 0 | 0 | 0 |
| `bunny` | Auto-Brush (Ph38) | 64 | 45,156 | 334.7 | 3.894 | 4.601 | 8.808 | 0 | 0 | 0 | 0 | 2 |
| `bunny` | SV-VER (4-Pillar) | 128 | 218,788 | 1677.1 | 2.889 | 3.423 | 7.025 | 0 | 0 | 0 | 0 | 2 |
| `dragon` | OD-GWN | 64 | 37,852 | 902.6 | 2.772 | 3.517 | 7.702 | 0 | 0 | 0 | 0 | -2 |
| `dragon` | Uniform Viscous | 64 | 30,216 | 375.9 | 3.964 | 4.764 | 9.821 | 0 | 0 | 0 | 0 | 6 |
| `dragon` | Auto-Brush (Ph38) | 64 | 28,100 | 430.1 | 5.375 | 7.468 | 17.950 | 0 | 0 | 0 | 0 | 10 |
| `dragon` | SV-VER (4-Pillar) | 128 | 149,432 | 1473.5 | 2.597 | 3.309 | 7.396 | 0 | 0 | 0 | 0 | 0 |
| `armadillo_partial_scan` | OD-GWN | 64 | 67,716 | 677.3 | 28.144 | 52.964 | 152.934 | 0 | 0 | 0 | 0 | 0 |
| `armadillo_partial_scan` | Uniform Viscous | 64 | 42,388 | 244.7 | 12.382 | 12.584 | 15.895 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | Auto-Brush (Ph38) | 64 | 40,656 | 281.0 | 11.643 | 12.055 | 16.530 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | SV-VER (4-Pillar) | 128 | 58,557 | 360.2 | 1.716 | 2.305 | 5.775 | 0 | 14565 | 2 | 0 | -77 |
