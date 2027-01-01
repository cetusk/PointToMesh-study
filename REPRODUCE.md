# Reproducing SV-VER++ (v0.1.0)

This guide reproduces the paper **SV-VER++: Fast, Deterministic, Formally Certified Zero-Defect Surface Reconstruction from Unoriented Point Clouds** (`paper/svver_full_paper.pdf`), its C++20 engine, its independent exact-integer verifier, its Lean 4.37.1 formal proof kernel, and its multi-method benchmark.

---

## 1. Build the C++20 Engine & Exact-Integer Auditor

Requirements: CMake >= 3.20 and a C++20 compiler (`g++` >= 11, `clang++` >= 14, or MSVC 2022). Zero external geometry libraries are required.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target p2m_sota_runner p2m_audit_obj -j
```

> Both binaries compile with `-ffp-contract=off` (or `/fp:precise` on MSVC) to guarantee bit-exact determinism across runs. On ARM64 or non-AVX2 hosts, AVX2 is skipped automatically (or pass `-DENABLE_AVX2=OFF`).

---

## 2. One-Command Verification (Zero External Data)

Run the self-contained verification script (Python 3 standard library only):

```bash
python3 scripts/verify_repro.py
```

This tests all core regimes (`Closed Noisy`, `Hole + Noise`, `CAD L-Bracket`, `Drilled Cube g=1`, `Trefoil Knot g=1`, `Open Hemisphere`, `Non-Orientable Mobius Strip --udf`, and `--sv-ver --fast`), independently audits every output mesh via `p2m_audit_obj` (`SI = NME = NMV = Flip = Deg = 0` and exact Euler characteristic $\chi$), and verifies `2x SHA-256` bit-identical determinism.

### Single-File CLI Usage

```bash
# Default SV-VER++ (N_eff = 128)
./build/p2m_sota_runner --in input.ply --out output.obj --res 64 --sv-ver

# Opt-in --fast preview preset (retains strict 2-manifold & SI=0 guarantees)
./build/p2m_sota_runner --in input.ply --out output_fast.obj --res 64 --sv-ver --fast

# Independent exact FixedInt<13> audit
./build/p2m_audit_obj output.obj
```

---

## 3. Machine-Check the Lean 4.37.1 Safety Kernel (17 Theorems, 0 `sorry`)

Requirements: Lean `v4.37.1` (pinned in `formal/lean-toolchain`, e.g., via `elan`). Zero external Lean dependencies (no Mathlib).

```bash
cd formal
lake build
```

Verify zero `sorry`, zero `axiom`, and zero `native_decide`:

```bash
grep -rnE '\b(sorry|axiom|native_decide)\b' P2M.lean P2M/
```

---

## 4. Full 13-Dataset x 7-Method Benchmark (Tables 2–4 & Figure 3)

The exact recorded numbers reported in `paper/svver_full_paper.pdf` are stored in `docs/phase45_svver_famous_benchmark.json`.

To re-run the live 91-run benchmark (`SV-VER++`, `OD-GWN`, `MeshLab SPSR`, `Open3D SPSR`, `Open3D BPA`, `MeshLab RIMLS`, `MeshLab APSS`):

1. Install Python benchmark baselines:
   ```bash
   pip install numpy scipy pillow open3d pymeshlab
   ```
2. Generate the 5 synthetic/CAD/open presets in `demo/presets/`:
   ```bash
   python3 demo/generate_presets.py
   ```
3. Place the public third-party scans under `../PCC-study/data/` (or adjust `PCC_DATA` in `scripts/bench_svver_comprehensive.py`):
   - Stanford 3D Scanning Repository (`Armadillo.ply`, `bunny/reconstruction/bun_zipper.ply`, `bunny/data/bun000.ply`, `dragon_recon/dragon_vrip.ply`, `dragon_stand/dragonStandRight_0.ply`)
   - Airborne LiDAR tile (`work/ahn3_d16.ply`, Netherlands PDOK AHN3 public open data)
4. Run:
   ```bash
   python3 scripts/bench_svver_comprehensive.py
   ```

---

## 5. Optional: WebAssembly SIMD128 & Paper PDF Compilation

- **WebAssembly SIMD128** (requires Emscripten `emsdk`):
  ```bash
  bash wasm/build_wasm.sh
  ```
- **Paper PDF** (requires `pdflatex` with TeX Live + TikZ + `booktabs`):
  ```bash
  cd paper
  pdflatex -interaction=nonstopmode -halt-on-error svver_full_paper.tex
  pdflatex -interaction=nonstopmode -halt-on-error svver_full_paper.tex
  pdflatex -interaction=nonstopmode -halt-on-error svver_full_paper.tex
  ```
