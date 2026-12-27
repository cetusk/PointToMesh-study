# PointToMesh-study — 高速・高精度・厳密位相保証の点群→メッシュ再構成研究

本リポジトリは、既存プロジェクト群である点群可逆圧縮（`PCC-study`: PCC3–PCC7）および固定幅整数による厳密平面幾何・ブール演算（`Krisite` / `EMBER++`）の間を繋ぐ **高速・高精度・自己交差ゼロの点群→メッシュ曲面再構成（Point-to-Mesh Surface Reconstruction）** の調査・設計・実装・検証を行う研究リポジトリである。

---

## 研究動機とエコシステム上の位置づけ

```text
  [点群データ: CAD / 3Dスキャン / 車載・航空 LiDAR / 4D動的]
                         │
                         ▼
   PCC-study (PCC3–PCC7): 純整数・決定論的・完全可逆点群圧縮
     - Morton 八分木 (OctRG / OctGPU, 214M pts/s @ T4)
     - ブラインド 2D 走査格子 (SensorLattice, 145 Hz @ T4)
     - 4D 非剛体ブロック最適輸送 (BlockOT-4D)
                         │
                         ▼
 ★ PointToMesh-study (本リポジトリ): 高速・高精度・厳密位相メッシュ再構成 ★
     - 無向点群からの高速・大域整合陰関数場 (並列 GPU 拡散 + 局所 Green 第 3 公式補正)
     - 鋭利特徴保存かつ自己交差ゼロの局所厳密 BSP 等値面抽出
     - 閉曲面（水密 CAD/スキャン）と開曲面（LiDAR/室内）の統一処理
                         │
                         ▼
   Krisite / EMBER++: 固定幅整数・厳密平面幾何による CSG・ブール演算・圧縮
     - 同次平面 [a,b,c,d] / 構成点 intersect3(p1,p2,p3)
     - 八分木埋め込み局所 BSP・厳密 WNV 分類・接触分裂・非退化三角形化
     - CPU スレッド非依存ビット一致 ＆ CUDA GPU 99.78% 葉ヒット
```

---

## 2026 年時点の SOTA 調査と未解決の 5 つの壁

詳細は [`docs/sota_survey_2026.md`](docs/sota_survey_2026.md) を参照。2022–2026 年の主要トップ会議（SIGGRAPH 2024–2026, SIGGRAPH Asia 2024, CVPR 2023–2025, ICCV 2023, ECCV 2024）を網羅調査した結果、現行最高峰手法であっても以下の 5 要件を同時に満たす方式は存在しない。

| 未解決の壁 | 現行 SOTA の代表例と限界 |
|---|---|
| **1. 鋭利特徴 vs. 自己交差のジレンマ** | `SPSR`/`WNNC`/`DWG`/`G3R`（Marching Cubes 系）は水密・自己交差ゼロだが鋭利な稜線・角を丸める。`DC`/`MDC`/`NDC`/`UNDC`/`OffsetOPT` は鋭利特徴を再現できるが、鋭角や薄板で自己交差や非多様体を起こす。`PolyFit`/`KSR` は区分平面に限定され、有機曲面で破綻し CGAL（GPL/LGPL）依存かつ大規模化が困難。 |
| **2. 無向点群における速度 vs. 接線零空間** | `DWG`（SIGGRAPH 2025）は線形方程式ソルバ不要の GPU 並列拡散で iPSR 比 30–120× 高速だが、薄板・疎領域・鋭角で巻き数場の接線零空間による劣化が残る。`G3R`（SIGGRAPH 2026）は Green 第 3 公式で接線零空間を解消したが大域線形求解コストを伴う。 |
| **3. 閉曲面 vs. 開曲面の分断** | 巻き数（GWN）系（`iPSR`/`PGR`/`GCNO`/`WNNC`/`DWG`/`G3R`）は閉曲面前提であり、開曲面（LiDAR・室内スキャン・衣服）で偽の閉鎖膜（バルーン）を生成する。一方 UDF 系（`MeshUDF`/`DCUDF2`）は最適化が遅く、閉曲面の厳密水密性を保証しにくい。 |
| **4. 外部学習重み・浮動小数点非決定性** | ニューラル系（`NKSR`/`NDC`/`PoNQ`/`OffsetOPT`/`Points as Tori`）はドメインシフト・大量 VRAM・GPU 浮動小数点非決定性を避けられず、厳密幾何パイプラインと接続できない。 |
| **5. 圧縮・CSG との断絶** | 既存再構成器はすべて浮動小数点座標メッシュを出力するため、下流の厳密ブール演算や圧縮の前段で再量子化・空間木再構築・自己交差修復が毎回必要になる。 |

---

## ブレイクスルー研究ロードマップ（4 トラック）

詳細は [`docs/breakthrough_architecture.md`](docs/breakthrough_architecture.md) を参照。

1. **Track 1 — `OctBSP-Contouring`（自己交差ゼロ・鋭利特徴保存の局所厳密 BSP 抽出）**
   - `Krisite`/`EMBER++` の固定幅整数平面幾何（`PlaneD` / `HPointD = intersect3`）を用い、平滑葉は高速線形切断、鋭利稜線・角葉は局所接平面群（$k \le 6$）の **八分木葉内厳密 BSP アレンジメント** で抽出する。25 年来の Dual Contouring 自己交差問題を数学的に解消し、そのまま厳密 CSG に入力可能な水密 2-多様体メッシュを直接生成する。
2. **Track 2 — `Harmonic-DWG`（線形ソルバ不要・接線零空間抑制の並列 GPU 陰関数場）**
   - `PCC-study` の Morton 八分木（`OctGPU` / `OctRG`）上で `DWG`（SIGGRAPH 2025）の並列 Jacobi 巻き数勾配拡散を粗→密（RG-Prolongation）実行し、高曲率・薄板葉のみに `G3R`（SIGGRAPH 2026）の局所 Green 第 3 公式モーメント整合（$u \in \{1,x,y,z\}$）を適用して大域行列求解なしに接線零空間を抑制する。
3. **Track 3 — `Open/Closed Unified Reconstruction`（開曲面 LiDAR と閉曲面の統一再構成）**
   - 回転 LiDAR では `PCC4` のブラインド `SensorLattice` から工場校正ゼロで可視性光線と外向き法線を直接復元。一般無向点群では GWN 信頼度・局所点密度・境界固有値による適応境界クリッピングを導入し、閉曲面の水密性と開曲面の非バルーン性を両立する。
4. **Track 4 — `Bitstream-Native & 4D Coherent Pipeline`（圧縮・CSG・4D 統合）**
   - `.pcc3` 復号済み Morton 八分木の直接再利用、`BlockOT-4D` による動的 4D 法線拡散のウォームスタート（収束反復数 3–5× 削減）、および `PCC-study` 準拠の Apache-2.0 ヘッダオンリー／CUDA 決定論的実装（GPL/LGPL 汚染ゼロ）。

---

## ドキュメント構成

| ファイル | 内容 |
|---|---|
| [`docs/sota_survey_2026.md`](docs/sota_survey_2026.md) | 2022–2026 年の点群→メッシュ SOTA 全 6 パラダイム網羅調査・比較表・ベンチマーク仕様 |
| [`docs/breakthrough_architecture.md`](docs/breakthrough_architecture.md) | `PCC-study` × `EMBER++` × `Krisite` 融合による 4 トラック設計・数学的定式化・棄却基準・実験計画 |
| [`docs/phase1_octbsp_results.md`](docs/phase1_octbsp_results.md) | **Phase 0–1 実験報告**：`OctBSP-Contouring` の純 C++20 厳密実装と MT / DC 対決の全実測（16/16 自己交差 0・水密、CAD 10/10 完全 2-多様体） |
| [`docs/phase2_harmonic_dwg_results.md`](docs/phase2_harmonic_dwg_results.md) | **Phase 2 実験報告**：無向点群からの `DWG-RG`（Tesla T4 50 万点 566 ms・誤差 0.57°・CPU≡CUDA 9 桁一致）＋`OctBSP` 直結（全 8/8 自己交差 0・体積誤差 15–37× 改善）＆局所 G3R 棄却解析 |
| [`docs/phase3_open_and_real_results.md`](docs/phase3_open_and_real_results.md) | **Phase 3 実験報告**：実 KITTI 64ch 回転 LiDAR `SensorLattice`（121K 点・**54.9 Hz・SI=0**）、無向開曲面バルーン自動切除（**CD 12× 改善・SI=0**）、薄板 170× 改善、および実データ（Bunny / Armadillo / Knot）での `Open3D SPSR`・`BPA` 直接対決（3/3 水密＆SI=0 達成） |
| [`docs/sota_7way_pcl_open3d_comparison.md`](docs/sota_7way_pcl_open3d_comparison.md) | **外部 SOTA 7 手法直接対決**：**PCL 1.14**（`GP3` / `Poisson d=8` / `MarchingCubesHoppe`）＋**Open3D 0.20**（`SPSR d=8` / `BPA`）＋提案 `DWG-RG+OctBSP (N=64/128)` の統一厳密自己交差監査比較（全 7 手法中、提案法のみ 4/4 で厳密 SI=0・完全水密・Deg=0 を同時達成） |
| [`docs/phase4_patch_dwg_results.md`](docs/phase4_patch_dwg_results.md) | **Phase 4 実験報告**：`Patch-DWG`（接平面安全パッチ分解＋2 段 GPU 大域ダイポール同期）により有機曲面の法線反転率を `5.5–9.4% → 0.00–0.33%` へ激減。全 5 データセットで `Open3D SPSR (d=8)`・`PCL Poisson (d=8)` と同等の精度（CD 差 $\le 0.03 \times 10^{-3}$）を **3–20× 高速（`N=64` 0.69–0.78 s）・厳密 `SI=0`・有機 100% 厳密 2-多様体（`NME=0, NMV=0`）** で同時達成＋`GWN-MLS` アブレーション検証 |
| [`docs/phase5_unified_stress_cad_sparse256.md`](docs/phase5_unified_stress_cad_sparse256.md) | **Phase 5 実験報告**：全 3 トラック一括検証 — (A) 1.0% 極端ノイズ（`SPSR` 破綻 `CD=21.2/SI=203` に対し **`CD=7.18/SI=0/Chi=2`**）・20° 鋭角くさび（**CD 6.8×・ECD 3.1× 優位**）・20:1 薄板（スラブ補正で **CD 36.9× 改善**）・極疎 3K 点、(B) 大域平面ロック `LockCAD`（**ECD 2.05–2.22**：`SPSR` 比 **1.9× 鋭利・18× 高速・4.6× 省ポリゴン・SI=0**）、(C) 疎狭帯域 $N_{\text{eff}}=256$・50 万点スケーリング（**7.17 s・62.5 万 tris・SI=0/NME=0/Chi=2**：`SPSR d=9` 比 **9× 高速**、SPSR は `SI=597`） |
| [`docs/phase6_first_principles_results.md`](docs/phase6_first_principles_results.md) | **Phase 6 実験報告**：第一原理からの 3 大ブレイクスルー — (1) 扁平回転楕円体調和ディスク巻き数場 **`OD-GWN`**（$Q_1(i\tilde{t})P_1(\eta)$：大域 PDE なしで極疎 3K `Bunny` の CD を **`3.634`** へ改善し **`Open3D SPSR 4.153` を 14.3% 凌駕・2.35× 高速**）、(2) 厳密局所 CSG オラクル **`CSG-VHO`**（無向 CAD で **`SI=0/NME=0/NMV=0/Chi=2`・`ECD=1.067`：SPSR 比 4.0× 鋭利・47.8× 高速**）、(3) 統合 **GPU-PCA**（100 万点を `62.4 ms`、**100 万点→$N_{\text{eff}}=256$ 厳密 2-多様体 62.8 万 tris を `7.15 s`**、50 万点 `N=128` を **`3.02 s`：SPSR d=9 比 21.4× 高速**） |
| [`docs/phase7_radical_ideas_results.md`](docs/phase7_radical_ideas_results.md) | **Phase 7 実験報告**：革新的 3 構想の統制検証 — **`PeelPlanes`（残差減算平面ピーリング）** が 20:1 薄板の極薄 4 側面を `< 1 ms` で全 6 面復元し **`CD=2.701 / ECD=2.029`（`SPSR 16.51` 比 8.1× 鋭利・14× 高速・厳密 `SI=0/NME=0/Chi=2`）** を達成。`cad_l_bracket` も **`ECD=1.133 / NME=0 / Chi=2`（54× 高速）**、`armadillo_sparse_5k` も `OD-GWN` が `SPSR` を撃破。`QOD-GWN`・`ExactBRepCollapse`・`acute_wedge` の正直な失敗分析も記録 |
| [`docs/phase8_brep_hybrid_jet_results.md`](docs/phase8_brep_hybrid_jet_results.md) | **Phase 8 実験報告**：Link Condition 位相保存厳密共面 Half-Edge 縮約により、20K 無向点群から **理論最小 12 三角形立方体（`SI=0/NME=0/Chi=2`, `ECD=1.064`, `591 ms`: `SPSR` 比 7,834× 省ポリゴン・41.5× 高速）**・**36 三角形非凸 L-bracket（`ECD=1.092`, `618 ms`）**・**160 三角形回転円柱（`ECD=1.407`, 575× 省ポリゴン）** を初達成。種数 1 中空リング（`Chi=0, 645 ms`, 29× 高速）、`acute_wedge` 回復、2 次 `Jet-PCA`（`bunny_sparse_3k CD=3.516`: `SPSR 4.076` 比 15.9% 優位）を実証 |
| [`docs/phase9_weingarten_csg_subsec1m.md`](docs/phase9_weingarten_csg_subsec1m.md) | **Phase 9 実験報告**：2 大第一原理ブレイクスルー — (1) **`Weingarten-CSG`**（RANSAC 不使用の Weingarten 形状作用素＋ガウス球大円ピーリング＋連続 `AnalyticPrimitiveVHO`）が平面＋円柱＋球混在 CAD 4 種（`csg_cylinder`, `genus1_ring`, `drilled_cube`, `sphere_cut_cube`）全 4/4 で **`SI=0/NME=0/Deg=0`・厳密 Euler $\chi$・`Open3D SPSR (d=8)` 比 28–44× 省ポリゴン・4.3–16.5× 高速・CD/ECD 全面勝利** を達成；(2) **`SubSec-1M`**（GPU 常駐 Treecode＋7 方向カノニカル Brick 索引 Kuhn-6＋深さ 6 RG スーパーポイント双極子投票）により **100 万無向点（`Armadillo_1M`）を `N=128: 1.40 s`（70.2× 高速）、`N=256 (62.8 万 tris): 1.79 s`（54.8× 高速・`SI=0/Chi=2`）、`N=512 (252.7 万 tris): 3.21 s`（30.6× 高速・`WT=YES/Chi=2`）** で再構成（`Open3D SPSR d=8` は `98.16 s, SI=57`） |
| [`docs/phase10_codebase_audit_optimization.md`](docs/phase10_codebase_audit_optimization.md) | **Phase 10 全体監査・最適化報告**：全 21 ファイルの網羅的静的監査により潜在クラッシュ・重複コードを一掃し全 5 ターゲット **警告ゼロ** 達成。さらに `audit_mesh_exact` ハッシュレス OpenMP 化・LSD Radix Morton・CUDA 参照渡し最適化により **100 万点を `N=128: 1.28 s` / `N=256: 1.66 s`（`CD=1.348`）/ `N=512: 2.84 s` へ高速化し、252 万 7,092 三角形の厳密 `orient3d_exact` 全数監査で `SI=0/BE=0/NME=0/NMV=0/Deg=0/Chi=2` を初証明** |
| [`docs/phase11_comprehensive_benchmark.md`](docs/phase11_comprehensive_benchmark.md) | **Phase 11 包括的外部ベンチマーク報告**：全 4 トラック・23 形状で **Open3D 0.20（`SPSR d=8` / `BPA`）＋ PCL 1.14（`Poisson d=8` / `GP3` / `MCHoppe`）** と厳密 `p2m_audit_obj` 下で 6 手法直接対決（生データ: [`docs/phase11_benchmark_results.json`](docs/phase11_benchmark_results.json)） |
| [`docs/phase12_gap_closure_results.md`](docs/phase12_gap_closure_results.md) | **Phase 12 第一原理 4 大ギャップ根治・完全無欠陥達成報告**：`GpuBrickKuhn` 反復 Brick フロンティア閉包・面積自己正規化・厳密整数凸多面体半空間クリッピング・`--open` 並列バルーン切除により **全 23 形状 100% 無欠陥多様体** を達成（生データ: [`docs/phase12_ours_results.json`](docs/phase12_ours_results.json)） |
| [`docs/phase13_same_gpu_sota_paper_benchmark.md`](docs/phase13_same_gpu_sota_paper_benchmark.md) | **Phase 13 論文投稿水準・同一 Tesla T4 GPU SIGGRAPH SOTA 8 手法直接対決（最新）**：公式 **`WNNC` (SIGGRAPH Asia 2024 / TOG, CUDA)** ＋ **`DWG_CUDA` (SIGGRAPH 2025, CUDA)** ＋ Open3D 0.20 / PCL 1.14 を **同一 T4 GPU・全 23 形状・同一厳密監査器 (`orient3d_exact`)** で完全統制比較。21 形状中央値で **`WNNC+SPSR` 比 11.16× 高速**（`WNNC` GPU 配向単体比 6.64×・法線既知 `SPSR` 単体比 4.42×）・**`DWG_CUDA` 比 5.98× 高速**、100 万点では **`DWG_CUDA` 比 23.4×–55.0× 高速**（`WNNC` は >240s タイムアウト）。全 8 手法中 **無欠陥多様体 21/21 (100%)・平均 CD (`3.135`)・CAD ECD (`2.928`, 127× 省ポリゴン)・F1@0.5% (`87.80%`)・NC (`0.9562`) すべて単独 1 位**（LaTeX 表: [`docs/paper_tables.tex`](docs/paper_tables.tex) / 統合生データ: [`docs/phase13_unified_paper_benchmark.json`](docs/phase13_unified_paper_benchmark.json)） |
| [`paper/p2m.tex`](paper/p2m.tex) / [`paper/p2m.pdf`](paper/p2m.pdf) | **論文初稿・ビルド済み PDF（9 ページ・`PCC-study` 統一スタイル: 2 段組 `article` / `booktabs` / `tikz` / `pgfplots` / [`paper/Makefile`](paper/Makefile)）**：定式化・命題 4 件（Gauss 面積較正・Brick フロンティア閉包・7 方向 Kuhn-6・厳密整数凸 B-Rep）・同一 GPU 8 手法 23 形状評価・アブレーション・負の結果・限界を収録（`latexmk` 警告 0・Overfull 0 確認済み） |

---

## ビルドと実行（Phase 0–4）

```bash
# CPU ビルド（Phase 1–3）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/p2m_phase1_bench --out bench_out --res 16,32
python3 python/eval_metrics.py --dir bench_out

# CUDA GPU ビルド（Phase 2–4: Tesla T4 SM 7.5 等）
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build_cuda -j --target p2m_phase2_bench p2m_phase3_bench p2m_sota_runner p2m_audit_obj
./build_cuda/p2m_phase2_bench --out bench_phase2 --res 24
python3 python/eval_metrics.py --dir bench_phase2

# Phase 4–5 Patch-DWG + LockCAD / Sparse N=256 OctBSP 実行
./build_cuda/p2m_sota_runner --ply data/stanford_bunny_unoriented.ply --res 64 --out bunny_n64.obj
./build_cuda/p2m_sota_runner --ply data/cad_l_bracket_unoriented.ply --res 64 --cad --out l_bracket_n64.obj
./build_cuda/p2m_sota_runner --ply data/armadillo_500k.ply --res 256 --out armadillo_s256.obj
```

---

## ローカル 3D インタラクティブデモ（WebGL2 Live Studio）

ブラウザ上で無向点群と再構成メッシュを並べて比較し、リアルタイムで再構成時間・検出プリミティブ・厳密 `FixedInt` 位相監査（`SI / BndE / NME / Deg / χ / Watertight`）・鋭利稜線ハイライト・ノイズ注入耐性・開曲面トリミング（`--open`）・任意 `.ply/.xyz/.obj` ドラッグ＆ドロップを確認できるゼロ依存 WebGL2 デモを同梱しています（外部 JS CDN・Web フレームワーク不要、Python 3 標準ライブラリ + NumPy のみ）。

```bash
# 1. ネイティブバイナリをビルド（Linux/WSL は cmake、Windows は zig c++ でも可）
cmake -S . -B build_local -DCMAKE_BUILD_TYPE=Release
cmake --build build_local -j --target p2m_sota_runner p2m_audit_obj

# Windows (zig c++ 使用時):
zig c++ -std=c++20 -O3 -ffp-contract=off -Iinclude src/p2m_sota_runner.cpp -o build_local/p2m_sota_runner.exe
zig c++ -std=c++20 -O3 -ffp-contract=off -Iinclude src/p2m_audit_obj.cpp -o build_local/p2m_audit_obj.exe

# 2. ローカルデモサーバーを起動してブラウザで http://127.0.0.1:8765 を開く
python demo/server.py
```

---

## ライセンス・実装原則

- 本リポジトリのライセンスは `PCC-study` と同じく **Apache License 2.0** とし、外部依存ゼロの純粋な研究・実装基盤を維持する。
- **GPL / LGPL コード（CGAL, VCGlib, Indirect_Predicates, OpenMeshCraft 等）は参照・引用・移植しない**（外部ブラックボックスの比較ベースライン実行のみ）。
- すべての評価は標準ベンチマーク（`Thingi10K`, `ABC`, `Famous`/`Stanford`, `ScanNet`, `KITTI`）上で幾何精度（CD, F-score, NC, ECD）・位相厳密性（自己交差数, 非多様体辺, 水密性, 境界辺）・速度・メモリを定量記録し、仮説が外れた場合は棄却理由ごと正直に公開する。
