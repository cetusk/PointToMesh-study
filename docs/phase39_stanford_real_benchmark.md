# Phase 39 Real Stanford 3D Scan Benchmark (Armadillo, Bunny, Dragon & Partial Range Scan)

Metrics `CD`, `RMS`, `P95` are in **permille (‰ = 10⁻³ of bounding-box diagonal)** — lower is better.

| Dataset | Method | N_eff | Tris | Time (ms) | CD (‰) | RMS (‰) | P95 (‰) | SI | BndE | NME | Deg | χ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `armadillo` | OD-GWN | 64 | 37,552 | 726.6 | 2.159 | 2.720 | 6.257 | 0 | 0 | 0 | 0 | 2 |
| `armadillo` | Uniform Viscous | 64 | 29,384 | 303.6 | 3.149 | 3.758 | 7.653 | 0 | 0 | 0 | 0 | 8 |
| `armadillo` | Auto-Brush (Ph38) | 64 | 27,384 | 344.3 | 4.268 | 7.061 | 17.918 | 0 | 0 | 0 | 0 | 12 |
| `armadillo` | SV-VER (4-Pillar) | 128 | 145,636 | 942.6 | 2.092 | 2.654 | 6.202 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | OD-GWN | 64 | 35,408 | 1726.5 | 2.520 | 3.272 | 6.666 | 0 | 0 | 0 | 0 | -2 |
| `armadillo_damaged` | Uniform Viscous | 64 | 28,116 | 381.9 | 3.067 | 3.872 | 7.827 | 0 | 0 | 0 | 0 | 2 |
| `armadillo_damaged` | Auto-Brush (Ph38) | 64 | 25,920 | 407.4 | 4.437 | 7.532 | 21.540 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_damaged` | SV-VER (4-Pillar) | 128 | 139,832 | 1868.5 | 2.445 | 3.042 | 6.446 | 0 | 0 | 0 | 0 | -18 |
| `bunny` | OD-GWN | 64 | 57,144 | 813.5 | 2.926 | 3.483 | 7.000 | 0 | 0 | 0 | 0 | -2 |
| `bunny` | Uniform Viscous | 64 | 46,084 | 241.0 | 3.462 | 3.922 | 7.410 | 0 | 0 | 0 | 0 | 0 |
| `bunny` | Auto-Brush (Ph38) | 64 | 45,156 | 285.1 | 3.894 | 4.601 | 8.808 | 0 | 0 | 0 | 0 | 2 |
| `bunny` | SV-VER (4-Pillar) | 128 | 218,792 | 1145.8 | 2.918 | 3.437 | 7.070 | 0 | 0 | 0 | 0 | 2 |
| `dragon` | OD-GWN | 64 | 37,852 | 860.4 | 2.772 | 3.517 | 7.702 | 0 | 0 | 0 | 0 | -2 |
| `dragon` | Uniform Viscous | 64 | 30,216 | 350.6 | 3.964 | 4.764 | 9.821 | 0 | 0 | 0 | 0 | 6 |
| `dragon` | Auto-Brush (Ph38) | 64 | 28,100 | 380.1 | 5.375 | 7.468 | 17.950 | 0 | 0 | 0 | 0 | 10 |
| `dragon` | SV-VER (4-Pillar) | 128 | 149,380 | 936.0 | 2.680 | 3.432 | 7.457 | 0 | 0 | 0 | 0 | 0 |
| `armadillo_partial_scan` | OD-GWN | 64 | 67,716 | 659.5 | 28.144 | 52.964 | 152.934 | 0 | 0 | 0 | 0 | 0 |
| `armadillo_partial_scan` | Uniform Viscous | 64 | 42,388 | 235.8 | 12.382 | 12.584 | 15.895 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | Auto-Brush (Ph38) | 64 | 40,656 | 265.5 | 11.643 | 12.055 | 16.530 | 0 | 0 | 0 | 0 | 6 |
| `armadillo_partial_scan` | SV-VER (4-Pillar) | 128 | 58,555 | 322.5 | 1.725 | 2.342 | 5.839 | 0 | 14567 | 0 | 0 | -77 |
