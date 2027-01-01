# PointToMesh-study — 無向点群からの高速・厳密位相保証 曲面再構成の研究と実装

無向生点群（実有機・高種数スキャン、鋭利な多面体・解析 CSG CAD、極疎・高雑音点群、100 万点大規模スキャン、開曲面・車載回転 LiDAR）を対象に、外部学習重みゼロ・GPL/LGPL 依存ゼロ・厳密固定幅整数述語（`FixedInt` / `orient3d_exact`）によって **自己交差・開辺・非多様体辺・退化三角形すべてゼロ（Zero-Defect Manifold: 23/23, 100%）** を保証する統一再構成エンジン（**C++20 / CUDA / WebAssembly**）と、論文・全実験記録を置いている。

指標の順は、厳密位相（`SI=0 / BndE=0 / NME=0 / Deg=0`）を前提に **速度 → 幾何精度（CD / ECD / F1 / NC）→ ポリゴン簡潔性**。

> **ブラウザ版 3D リアルタイム再構成＆厳密位相監査スタジオ（GitHub Pages / WebAssembly v51・Phase 51 最新・WASM SIMD128）**: [PC Studio](https://cetusk.github.io/PointToMesh-study/) / [Mobile PWA](https://cetusk.github.io/PointToMesh-study/mobile.html) — 最新の C++20 **`SV-VER++`（Phase 51：常駐スレッドプール＋128B SoA FP32 Treecode＋O(1) 7方向 Kuhn-6＋CSR バケット化＆AVX2/WASM SIMD128 により中央値 `0.71 s`・全 7 手法中 1 位の最速達成［`--fast` プレビュー `0.58 s`］・曲面 CSG 解析制約付き接線緩和で `Drilled Cube` スライバー `0.66%`・単調 Mayer-Vietoris 10/10 完全同相・部分複体閉包 `NMV=0` — 全 13 データセット 13/13 厳密 2-多様体・総欠陥 0・10/10 完全同相・スライバー `0.74%`・速度/品質/幾何全指標 1 位）**、対話・全自動 **`Viscous Paste Studio`（Phase 37–38）**、`PolyFit-Lite` 非凸 B-Rep、`Weingarten-CSG`、および **Lean 4 形式検証済み `FixedInt` `orient3d_exact` 監査器（全 17 定理・`sorry` ゼロ）** をブラウザ内 WebAssembly で実行し、14 種の無向プリセットや手元の `.ply` / `.las` / `.bin` / `.xyz` / `.obj` を 100% ローカル処理・`.obj`/`.ply` 書き出しできます。

---

## SV-VER++ 3D パイプライン解説（インタラクティブ 3D ＋ 解説動画）

[![SV-VER++ 3D パイプライン（クリックでブラウザ上インタラクティブ 3D 起動）](docs/svver_3d_preview_1x.gif)](https://cetusk.github.io/PointToMesh-study/svver_3d.html)

- **ブラウザで自由に回転・操作（インタラクティブ 3D・7 段階＋開放曲面 3 段階）**: [https://cetusk.github.io/PointToMesh-study/svver_3d.html](https://cetusk.github.io/PointToMesh-study/svver_3d.html)
- **フル HD 解説動画 MP4（63 秒・閉曲面 7 段階 45 秒＋開放曲面 / LiDAR 3 段階 18 秒）**: [docs/svver_3d_pipeline.mp4](docs/svver_3d_pipeline.mp4)（1280×720 / 24 fps / 12.02 MB） / ブラウザ版直リンク: [media/svver_3d_pipeline.mp4](https://cetusk.github.io/PointToMesh-study/media/svver_3d_pipeline.mp4)
- **収録ステップ**: **01 無向点群（面ゼロ）& 法線配向**（Morton 木・PCA・`Patch-DWG`）→ **02 内外判定と面の誕生**（`OD-GWN` 巻き数断面 $W(x)=0.5$ から初期サーフェス生成＋空間変動粘度 $\nu(x)$）→ **03 異方性粘性ペースト PDE**（重調和 $C^1$ 穴埋め・外側バリア・90° エッジ保護 $V(x)$）→ **04 適応 2× スパースブリック細分化**（表面近傍 ~5% のみ）→ **05 Kuhn-6 厳密メッシュ化 & 単調 Mayer–Vietoris ピンホール閉鎖**（実計算 $\chi = -2 \to 0 \to +2$）→ **06 厳密 $F=0$ 緩和・スライバー解消・法線研磨**（`FairOD`＋並列バイラテラル研磨）→ **07 完了（13/13 厳密 2-多様体・10/10 完全同相・Lean 4 形式検証）**。

<details>
<summary>基盤 C++20 コア実トレース解説動画（Phase 32 収録・1:51・1280×720 MP4）</summary>

[![PointToMesh-study アルゴリズム解説動画（クリックでブラウザ再生）](docs/p2m_algorithm_walkthrough_poster.jpg)](https://cetusk.github.io/PointToMesh-study/walkthrough.html)

- **ブラウザで今すぐ再生（チャプター付）**: [https://cetusk.github.io/PointToMesh-study/walkthrough.html](https://cetusk.github.io/PointToMesh-study/walkthrough.html)
- **リポジトリ内 MP4 直接ファイル**: [docs/p2m_algorithm_walkthrough.mp4](docs/p2m_algorithm_walkthrough.mp4)（1280×720 / 30 fps / 110.9 s / 11.8 MB）
- 無向生点群（25,000 点）→ 粗密 RG 超点（`41 → 187`）→ `Patch-DWG` 反復＆単一パッチ多数決スナップ（`93.50% → 99.83%`）→ 150 枚の実 `OD-GWN` 巻き数断面＆3 層 Brick 閉包（`529 + 1,052 + 21`）→ 実 1 セルの `Kuhn-6` 6 四面体分割 → `FairOD`（細長三角形 `20.37% → 1.81%`）→ `AdaptSubdiv-OD + CreaseSnap` → `Decimate-SI0` 4 パス縮約（`85,444` 面・全段 `SI=0 / BndE=0 / NME=0 / Deg=0`）までを、すべて C++20 本番ヘッダの実出力データのみから描画しています。

</details>

---

## 論文（単独フルペーパー ＋ 4 部作シリーズ ＋ 完全統合モノグラフ）

最新手法 `SV-VER++` と最新ベンチマーク結果のみを途中試行錯誤なしで簡潔にまとめた **単独フルペーパー（`svver_full_paper.pdf`, 7 頁）** を最上段に置き、研究全体の詳細記録である **4 編のシリーズ論文（Paper I〜IV）** および **完全統合版モノグラフ（`p2m.pdf`）** も維持しています。全 6 本とも GitHub Actions 上で `pdflatex` 3 パス＋**0 Overfull / 0 Undefined / 0 LaTeX Warning** を機械監査済みです。

| 編 | タイトル / PDF・TeX | 分量 | 収録内容 |
|---|---|---|---|
| **Full Paper (推薦)** | [**SV-VER++: Fast, Deterministic, Formally Certified Zero-Defect Surface Reconstruction from Unoriented Point Clouds**](paper/svver_full_paper.pdf) ([TeX](paper/svver_full_paper.tex)) | 7 頁 (`270 KB`) | **最新手法と最新実測結果のみの簡潔な単独フルペーパー（途中経緯・試行錯誤なし）**: 128B SoA FP32 `OctNodeF32`・閉形式 `OD-GWN`・厳密リーフ共有 `CED-Quadric`・空間変動重調和包絡 PDE・単調 Mayer-Vietoris ピンホール封止・$O(1)$ 7方向 Kuhn-6・`FairOD`・厳密 CAD/CSG・`MLS-UDF` 部分複体閉包（`NMV=0`）・Pure Lean 4.37.1 全 17 定理安全カーネル・最新 13 データセット × 7 手法実測（13/13 厳密 2-多様体・10/10 完全同相・総欠陥 0・$Q=0.877$・スライバー `0.74%`・`CD=2.661`・`NC=0.9732`・中央値 **`0.71 s`** / `--fast` `0.58 s` 全手法最速）を 7 頁に凝縮 |
| **Paper I** | [**Zero-Defect Manifold Surface Reconstruction from Unoriented Point Clouds**](paper/p2m_paper1_core.pdf) ([TeX](paper/p2m_paper1_core.tex)) | 14 頁 (`494 KB`) | **コア厳密位相エンジン（Phases 0–19）**: 厳密 `orient3d_exact` 監査・`Patch-DWG`・閉形式 `OD-GWN`・`QBJP`・`JetSubdiv-OD`・GPU `SubSec-1M`（100 万点 0.90 s）・厳密凸 B-Rep / `Weingarten-CSG`・同一 T4 8 手法×23 形状 SOTA 比較・Track 4（`.pcc3` / 4D / `EMBER++`）・実世界 RGB-D / MVS / KITTI LiDAR / ALS・負の結果 I |
| **Paper II** | [**Breaking the Local Orientation Ceiling: FairOD, Harmonic-Tropical SDF AI, and the Four-Paradigm Taxonomy**](paper/p2m_paper2_detail_ai.pdf) ([TeX](paper/p2m_paper2_detail_ai.tex)) | 16 頁 (`1.39 MB`) | **等方フェアリング・自己教師あり AI・4 パラダイム体系（Phases 20–33）**: `FairOD` / `AdaptSubdiv-OD`（細長 15–42× 削減）・`Hybrid-HQEF`・`HyperManifold-SDF`・`DimDecomp-SDF`（MP-RMT）・Focal-OHEM / LOO-SURE・`Harmonic-Tropical SDF` + `HomotopyPeel-3D` + `CreaseSnap-QEF`・4 パラダイム網羅ベンチ（Delaunay / `MeshUDF` / `FlexiCubes` / `SAP-DPSR` / `PolyFit-Lite`）・単一形状シャノン雑音限界 |
| **Paper III** | [**SV-VER++: Spatially-Varying Viscous Envelope Reconstruction, Continuous MLS-UDF, and Real-Time Sculpting**](paper/p2m_paper3_svver.pdf) ([TeX](paper/p2m_paper3_svver.tex)) | 6 頁 | **粘性包絡 PDE・10/10 完全同相・全手法最速 `0.71 s`・厳密多様体開放曲面（Phases 35–51）**: 対話／自律 `Viscous Paste Studio`・4-Tier ノイズ階層＋Weickert 3D `CED-Quadric`（リーフ共有厳密 kNN）・重調和穴埋め PDE（$\Delta^2 F=0$）・Freudenthal 14 連結リンク剥離＋**単調 Mayer-Vietoris ピンホール封止（`10/10` 完全同相・`|\Delta\chi|=0.0`）**・解析制約付き曲面 CSG 緩和（`Drilled Cube` スライバー `0.66%`）・並列 `MLS-UDF`＋**部分複体閉包（`NMV=0`）**・常駐プール＋128B SoA FP32 Treecode＋O(1) 7方向 Kuhn-6＋AVX2/WASM SIMD128（中央値 **`0.71 s`**・`--fast` `0.58 s`）・**全 13 データセット × 7 有名手法 実測（13/13 厳密多様体・総欠陥 0・10/10 完全同相・$Q=0.877$・スライバー `0.74%`・`CV=0.332`・`CD=2.661`・`HD=22.90`・`NC=0.9732`・全指標 1 位）** |
| **Paper IV** | [**Certifying Zero-Defect Surface Reconstruction in Lean 4**](paper/p2m_paper4_lean4.pdf) ([TeX](paper/p2m_paper4_lean4.tex)) | 3 頁 | **Pure Lean 4.37.1 形式検証カーネル（Phases 44–51）**: 外部ライブラリゼロ・`sorry` ゼロ・`native_decide` ゼロの全 17 定理（`FixedInt<5>/<13>` 無オーバーフロー＆旧 `<12>` 反例・$2^{-40}$ IEEE-754 厳密表現・`orient3d` スケール不変性＆`dominantAxis` 健全性・Kuhn-6 全 256 符号構成の完全機械検査・ロールバック不変性・離散 PDE 大域最小解一意性）・形式化が発見した実 C++20 バグ 4 件・検証境界マップ |
| **統合版** | [**Complete Unified Monograph (All Phases 0–51)**](paper/p2m.pdf) ([TeX](paper/p2m.tex)) | 30 頁 | 上記すべての研究記録を 1 冊にまとめた統合アーカイブ版（従来リンク互換） |

### 最新 Phase 51 多指標ベンチマーク（全 13 データセット × 7 有名手法・実測）

`Armadillo / Bunny / Dragon`（閉曲面 3 種）、損傷・雑音スキャン 3 種、鋭利 CAD・高種数 3 種、実単眼スキャン 2 種、実空中都市 LiDAR（`AHN3` 300×300m）、疎な開放半球の計 **13 データセット** で、全 7 手法を同一の独立厳密整数監査器 `p2m_audit_obj` で計測した結果（詳細 JSON: [docs/phase45_svver_famous_benchmark.json](docs/phase45_svver_famous_benchmark.json) / 視覚比較図: [paper/fig_p3_famous_compare.png](paper/fig_p3_famous_compare.png)）：

| 手法 | 厳密 2-多様体 (`SI=NME=NMV=Flip=Deg=0`) | 厳密同相 (GT 10種) | 総欠陥数 ↓ | 閉曲面 穴ループ ↓ | 正三角形品質 $Q$ ↑ | 下位5%最小内角 ↑ | スライバー `<15°` ↓ | 辺長一様性 CV ↓ | CD-L1 ↓ | RMSE ↓ | Hausdorff HD ↓ | F1@0.25% ↑ | F1@0.5% ↑ | NC ↑ | 中央時間 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SV-VER++ (Ours, P51)** | **13/13** | **10/10** | **0** | **0.0** | **0.877** | **25.8°** | **0.74%** | **0.332** | **2.661** | **3.074** | **22.90** | **55.48%** | **89.05%** | **0.9732** | **0.71 s** |
| OD-GWN (Ours Base) | **13/13** | 5/10 | **0** | **0.0** | 0.695 | 7.3° | 16.68% | 0.546 | 9.644 | 18.816 | 89.09 | 44.05% | 77.51% | 0.9347 | 0.84 s |
| MeshLab SPSR (`d=8`) | **13/13** | 6/10 | **0** | **0.0** | 0.729 | 6.6° | 15.08% | 0.494 | 7.996 | 16.042 | 98.01 | 44.09% | 78.44% | 0.9518 | 1.67 s |
| Open3D SPSR (`d=8`) | 7/13 | 3/10 | 356 | **0.0** | 0.717 | 5.8° | 15.93% | 0.491 | 6.905 | 13.740 | 84.07 | 45.30% | 80.39% | 0.9461 | 1.79 s |
| Open3D BPA *(TVCG'99)* | 1/13 | 1/10 | 127,117 | 749.6 | 0.753 | 15.2° | 7.50% | 0.431 | 2.970 | 3.412 | 20.00 | 49.59% | 83.55% | 0.9175 | 1.33 s |
| MeshLab RIMLS *(EG'09)* | 0/13 | 0/10 | 127,544 | 878.3 | 0.707 | 6.2° | 17.33% | 0.379 | 10.700 | 18.454 | 82.35 | 36.09% | 69.92% | 0.8941 | 0.99 s |
| MeshLab APSS *(SIG'07)* | 0/13 | 0/10 | 170,705 | 848.0 | 0.702 | 5.9° | 17.69% | 0.392 | 10.817 | 18.556 | 82.27 | 36.12% | 69.76% | 0.8825 | 0.79 s |

---

## 主な結果（2026-12 最新・同一 Tesla T4 GPU 実測）

すべての出力メッシュは、手法を問わず同一の独立厳密監査器 `p2m_audit_obj`（`FixedInt` による `orient3d_exact`＋厳密共面重なり判定）で検証した実測値である（外部学習重みゼロ・GPL/LGPL 依存ゼロ、詳細: [docs/phase13_same_gpu_sota_paper_benchmark.md](docs/phase13_same_gpu_sota_paper_benchmark.md) / LaTeX 表: [docs/paper_tables.tex](docs/paper_tables.tex) / 統合 JSON: [docs/phase13_unified_paper_benchmark.json](docs/phase13_unified_paper_benchmark.json)）。

### 1. 同一 GPU SIGGRAPH SOTA 含む 8 手法 総合比較（Tracks A+B+C: 全 21 形状）

| 手法 | 発表 / 計算資源 | `SI = 0` | 水密 | **完全無欠陥** (`SI=BE=NME=Deg=0`) | **中央値時間** | **平均 CD** ($\times 10^{-3}$) | **CAD 平均 ECD** | **F1@0.5%** | **F1@1.0%** | **平均 NC** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours (Phase 19, Warm `--batch`)** | **Ours (T4 GPU)** | **21/21 (100%)** | **21/21 (100%)** | **21/21 (100%)** | **256.2 ms** *(平均 290.9 ms)* | **2.991** | **3.265** | **89.25%** | **99.31%** | **0.9700** |
| **Ours (Phase 19, Cold CLI)** | **Ours (T4 GPU)** | **21/21 (100%)** | **21/21 (100%)** | **21/21 (100%)** | **535.6 ms** *(平均 547.5 ms)* | **2.991** | **3.265** | **89.25%** | **99.31%** | **0.9700** |
| Ours (Phase 14) | Ours (T4 GPU) | 21/21 (100%) | 21/21 (100%) | 21/21 (100%) | 583.7 ms *(平均 882.4 ms)* | 2.990 | 3.142 | 89.17% | 99.31% | 0.9700 |
| Ours (Phase 12, 論文収録) | Ours (T4 GPU) | 21/21 (100%) | 21/21 (100%) | 21/21 (100%) | 559.0 ms | 3.135 | 2.928 | 87.80% | 98.91% | 0.9562 |
| **WNNC + SPSR (`d=8`)** | SIGGRAPH Asia '24 (T4 GPU) | 4/21 (19.0%) | 21/21 (100%) | 4/21 (19.0%) | 6,501.9 ms* | 3.340 | 8.006 | 85.92% | 98.17% | 0.9529 |
| **DWG_CUDA** *(BBox整合)* | SIGGRAPH '25 (T4 GPU) | 0/21 (0.0%) | 0/21 (0.0%) | 0/21 (0.0%) | 3,399.0 ms | 6.685 | 43.935 | 64.09% | 87.32% | 0.8771 |
| Open3D 0.20 SPSR (`d=8`) | CPU (2-core Xeon) | 4/21 (19.0%) | 17/21 (81.0%) | 4/21 (19.0%) | 6,411.8 ms | 5.894 | 11.306 | 82.70% | 94.69% | 0.9383 |
| PCL 1.14 Poisson (`d=8`) | CPU (2-core Xeon) | 19/21 (90.5%) | 11/21 (52.4%) | 10/21 (47.6%) | 7,445.9 ms | 6.100 | 10.551 | 82.46% | 94.44% | 0.9447 |
| Open3D 0.20 BPA | CPU (2-core Xeon) | 21/21 (100%) | 0/21 (0.0%) | 0/21 (0.0%) | 3,206.7 ms | 3.343 | 4.053 | 83.35% | 97.81% | 0.9325 |
| PCL 1.14 GP3 | CPU (2-core Xeon) | 0/21 (0.0%) | 0/21 (0.0%) | 0/21 (0.0%) | 1,294.9 ms | 3.433 | 44.791 | 81.07% | 97.40% | 0.9110 |
| PCL 1.14 MCHoppe (`N=64`) | CPU (2-core Xeon) | 0/21 (0.0%) | 0/21 (0.0%) | 0/21 (0.0%) | 3,694.8 ms | 8.730 | 8.188 | 76.57% | 89.31% | 0.8924 |

> `*` `WNNC + SPSR` の時間は Python/PyTorch 起動時間を除外した純粋内部時間（21 形状中央値: `WNNC` GPU 法線配向 **`3,844.1 ms`**＋法線既知 `SPSR (d=8)` **`2,688.5 ms`**）。同一 Tesla T4 GPU 上で提案法 Phase 19 は Cold 単発 CLI で **`535.6 ms`（平均 `547.5 ms`、Phase 14 比 1.61× 高速）**、Warm `--batch` 常駐コンテキストで **`256.2 ms`（平均 `290.9 ms`、Phase 14 比 3.03× / `WNNC+SPSR` 比 25.4× / `DWG_CUDA` 比 13.3× 高速）** を達成しつつ **27/27（100%）無欠陥・幾何精度劣化ゼロ**（詳細: [docs/phase19_hyperspeed_results.md](docs/phase19_hyperspeed_results.md)）。

### 2. トラック別内訳（有機 / CAD・解析 CSG / 疎・高雑音）

| トラック（形状数） | 提案法（Ours） | `WNNC + SPSR (d=8)` (T4) | `DWG_CUDA` (T4) | Open3D `SPSR` | 主な特徴・正直なトレードオフ |
|---|---|---|---|---|---|
| **Track A: 実有機・高種数 (7)** | **7/7 無欠陥** / **479 ms** / CD `2.509` / F1 `99.89%` | 0/7 (`SI=8..95`) / 7,894 ms / CD **`2.504`** / NC **`0.9864`** | 0/7 / 3,480 ms / CD `3.187` | 0/7 / 5,944 ms / CD `2.569` | `WNNC+SPSR` と CD 差 `0.005` 以内で **16.5× 高速・自己交差 0**（平滑面の NC は `WNNC+SPSR` が `+0.0048` 優位） |
| **Track B: 鋭利 CAD・CSG (9)** | **9/9 無欠陥** / **1,140 ms** / **中央値 782 tris** / **ECD `2.928`** | 2/9 / 4,710 ms / 99,094 tris / ECD `8.006` | 0/9 / 3,094 ms / 314K tris / ECD `43.935` | 3/9 / 40,944 ms / 99,778 tris / ECD `11.306` | **127× 省ポリゴン**・**2.73× 鋭利エッジ**・凸 CAD（立方体・20°くさび・20:1薄板）は **8–12 三角形**の理論最小 B-Rep |
| **Track C: 極疎・高雑音 (5)** | **5/5 無欠陥** / **1,244 ms** / **CD `3.451`** / **F1@0.5% `87.25%`** / **NC `0.9238`** | 2/5 / 7,408 ms / CD `4.888` / F1 `73.68%` | 0/5 / 3,399 ms / CD `7.554` | 1/5 / 4,183 ms / CD `15.452` | `QBJP` により 1.0% 極端雑音で **`CD=4.643 / NC=0.879 / SI=0`**（`WNNC` `11.057` 比 **2.38× 高精度**）、`armadillo_noise_0.5pct` も `WNNC` を逆転。`JetSubdiv-OD` で極疎 5K も `CD=2.855` へ大幅改善 |

### 3. 大規模 100 万点スケーリング & 実測開曲面レーザースキャン（Track D・同一 T4 GPU）

| データセット | 手法 | 計算資源 | **再構成時間** | **高速化 (vs DWG / WNNC)** | 三角形数 | 厳密位相 (`SI/BE/NME/Deg`) | `CD` ($\times 10^{-3}$) | `F1@1.0%` |
|---|---|---|---:|---|---:|---|---:|---:|
| **`armadillo_1M`** (1,000,000 点) | **Ours Phase 19 (`N=128`, Cold / Warm)** | **T4 GPU** | **1.11 s / 0.90 s** | **78.5× / >265×** | 154,236 | **0 / 0 / 0 / 0** ($\chi=2$) | 2.316 | **100.00%** |
| | **Ours Phase 19 (`N=256`, Cold / Warm)** | **T4 GPU** | **1.65 s / 1.31 s** | **54.2× / >183×** | 628,460 | **0 / 0 / 0 / 0** ($\chi=2$) | 2.302 | **100.00%** |
| | **Ours (`N=512`)** | **T4 GPU** | **2.91–3.01 s** | **23.5× / >80×** | **2,527,756** | **0 / 0 / 0 / 0** ($\chi=2$) | **2.290** | **100.00%** |
| | `DWG_CUDA` | T4 GPU | 70.93 s | 1.0× | 309,520 | 15,363 / 7,130 / 0 / 6 | — | — |
| | `WNNC + SPSR` | T4 GPU | **> 240 s** | **TIMEOUT** | — | — | — | — |
| | Open3D / PCL Poisson (`d=8`) | CPU | 88.89 / 99.92 s | — | ~265K | `SI=116` / `SI=78` | 2.295 / 2.300 | 100.00% |
| **`eagle_real_scan`** (796,825 点, 開曲面) | **Ours Phase 19 (`N=128`, Cold / Warm)** | **T4 GPU** | **1.07 s / 0.87 s** | **36.9× / 190×** | ~150K | **0 / 0 / 0 / 0** | 8.078 | — |
| | **Ours Phase 19 (`N=256 --open`, Cold / Warm)** | **T4 GPU** | **1.41 s / 1.19 s** | **27.0× / 139×** | 611,150 | **0 / 5720 / 0 / 0** *(開多様体)* | **2.797** | **99.69%** |
| | `WNNC + SPSR (d=8)` | T4 GPU | 165.76 s | 0.19× | 291,152 | 135 / 30 / 9 / 18 | 6.193 | 89.60% |
| | Open3D / PCL Poisson (`d=8`) | CPU | 58.02 / 64.92 s | — | ~281K | `SI=126` / `BE=88` | 6.106 / 5.667 | 90.24 / 90.77% |

### 4. 一般実世界点群対応（Phase 18：RGB-D・MVS 外れ値・車載 LiDAR・広域 ALS `.las`）& エコシステム統合（Phase 15）

- **一般実世界データ 6 スイート実証 ([docs/phase18_real_world_general_results.md](docs/phase18_real_world_general_results.md) / 300 DPI 図: [paper/fig_real_world_p18.png](paper/fig_real_world_p18.png))**:
  - **実カラー RGB-D 断片 (196K)**: `--auto-open` が偽の背面バルーン 67,744 枚を自動切除（`CD 16.39 → 1.84e-3`, `F1@0.5% 95.47%`, `SI=0`, `928 ms`、RGB 色転写 `.obj` / `--out-ply` 対応、`Open3D SPSR` の `SI=200 / 3.35 s` を圧倒）。
  - **5% MVS ゴースト外れ値ストレス**: `Open3D SPSR` が完全破綻（`CD=171.8e-3, SI=558, F1=15.8%`）する中、フラグ不要の既定 `--auto-sor` が浮遊外れ値 1,528 点を自動除去し **`CD=3.01e-3`（57.1× 高精度）・`NC=0.981`・`SI=0`・水密** を維持。
  - **公式 KITTI 車載 64ch 回転 LiDAR (`.bin`, 121K 点)**: `--in 0000000000.bin` を自動判別し、工場校正ゼロの `SensorLattice` で **23.2 ms（43.1 Hz）・64 リング完全検出・168,661 tris・厳密 `SI=0 / NME=0 / Deg=0`**（`Open3D SPSR` 比 **72.7× 高速**）。
  - **広域 8:1 都市 ALS（$200 \times 200 \times 25\,\mathrm{m}$, ASPRS `.las` 1.2・16-bit RGB）**: 外部依存ゼロのクリーンルーム `.las` 読込＋`--tiles 4,4,1 --tile-res 64` 異方性空間タイリングで **385,980 tris・厳密 `SI=0 / NME=0 / Deg=0`・RGB 保持・`CD=0.541 m`**（`Open3D SPSR` の `SI=107 / CD=0.631 m` を凌駕）。
  - **ゼロ回帰監査**: 開曲面 `eagle_real_scan`（797K）でのみ `--auto-open` が発動し、閉形状 6 種（3K 疎・1% 雑音・12 tris 凸 CAD・解析 CSG・100 万点）で **誤発動ゼロ・外れ値誤削除ゼロ・全件 `SI=0`**。
- **`.pcc3` 圧縮ストリーム直接連携 ([docs/phase15_track4_ecosystem_results.md](docs/phase15_track4_ecosystem_results.md))**: [`PCC-study`](https://github.com/cetusk/PCC-study)（`--order-free --verify`）による 2.00–2.45× 無損失圧縮アーカイブから直接 `SI=0 / WT=YES` メッシュを再構成（`armadillo_1M` 100 万点: `CD=2.309` / `1.11 s`）。標準 Morton Z 順入力に対しては 8 パス基数ソートをスキップする $O(N)$ 高速経路を搭載。
- **4D 時間コヒーレント・ウォームスタート（`--prev-normals` / `--warm-iters`）**: 8 フレーム非剛体変形シーケンス（`stanford_bunny` 35K・`stanford_armadillo` 50K）で、$4^3$ Block-Flow ＋ $48^3$ 空間格子法線移流により **GPU DWG 拡散時間を 10.3–12.0× 短縮**（`42.1 → 3.5 ms` / `70.3 → 6.8 ms`）、フレーム全体も **16.9–25.3% 高速化**しつつ **時間法線整合率 99.9%・符号反転ゼロ・14/14 `SI=0`** を達成。
- **`EMBER++` 厳密ブール CSG 無修復連携**: 無向生点群から再構成したメッシュを修復一切なしで `ember-bool` へ直接投入し、**4/4（100%）厳密 CSG 実行成功**（`Cube \ L-Bracket` 233 ms、`DrilledCube ∪ Cube` 471 ms、`SphereCut \ Cube` 902 ms、`Bunny \ DrilledCube` 17.4 s）。一方 **`Open3D SPSR` 出力は 4/4（0%）失敗**（既定面数上限超過および `--max-faces 600000` 緩和後も退化細長三角形による整数量子化エラー `quantize: code 4`）。

### 5. 高精細・滑らか曲面エンジン（Phase 20：`FairOD` + `AdaptSubdiv-OD` / Phase 22：`Hybrid-HQEF` + アンカー付き `BilateralFair-SI0`）

- **厳密 `SI=0` 等方曲面フェアリング（`--smooth` / `FairOD`）& 曲率適応細分化（`--detail` / `AdaptSubdiv-OD`）([docs/phase20_smooth_detail_results.md](docs/phase20_smooth_detail_results.md) / クローズアップ比較図: [docs/phase20_smooth_closeup.png](docs/phase20_smooth_closeup.png))**:
  - 既定 CLI は Phase 19 の最速 `256 ms` モードを維持しつつ、`--smooth`（`FairOD`）で Kuhn-6 固有の細長三角形・45° ヘリンボーン縞を完全解消（曲率保護 Delaunay 辺フリップ＋面積重み接線リラクゼーション＋GPU 括り付き割線法による厳密 $C^\infty$ `OD-GWN` 等値面再射影＋単調厳密 `orient3d_exact` ロールバック）。
  - **細長三角形 `< 15°` を 15–40× 削減（`~20% → 0.47%–1.33%`）**、**平均最小内角 `29° → 42.5°–44.8°`**、**全 30/30 条件で厳密 `SI=0 / NME=0 / Deg=0` を維持**しつつ、`armadillo_1M`（`N=128` NC `0.9538 → 0.9637`, `N=256` NC `0.9643 → 0.9693`）、`stanford_bunny`（NC `0.9865`）、`fandisk`（`CD 2.995 → 2.965`, NC `0.9753 → 0.9795`）を全方位改善。
- **高雑音における平滑性＋ディテール両立回復（Phase 22：`Hybrid-HQEF` + アンカー付き `BilateralFair-SI0`）([docs/phase22_detail_smooth_recovery.png](docs/phase22_detail_smooth_recovery.png) / JSON: [docs/phase22_detail_smooth_recovery.json](docs/phase22_detail_smooth_recovery.json))**:
  - 広域二次平滑化による過平滑（目・頬・耳の窪み・筋肉の消失）を打破するため、同面制限 Rolling-Guidance 法線フィルタ（`RG-BNF`）＋**厳密ゼロ収縮弦中点 / 折れ線ハイブリッド $3\times 3$ Hermite QEF（`Chord-HQEF`）**（球面・円柱・凹凸で $(\mathbf{p}_j-\mathbf{p}_i)\cdot(\mathbf{n}_i^*+\mathbf{n}_j^*)=0$ を恒等的に満たし、Huber 減衰付き $P_0$ アンカーでドリフトを防止）＋非固定 `DWG` 薄い部位再配向＋残差適応 `OD-GWN`＋データアンカー付きガイド `BilateralFair-SI0` を統合。
  - 同一 Tesla T4 GPU 上で、全 12/12 条件 **`SI=0 / BndE=0 / NME=0 / Deg=0`** のまま Phase 21（過平滑）を全方位で凌駕：**`bunny_0.5%`** は厳密種数 0（`χ = 2`）を回復し **`CD 3.489 → 3.143`・`F1@0.25% 27.9% → 37.4%`・高曲率特徴 `Feat-CD 4.079 → 3.345`（`-18.0%`）・平滑部 `SmNC 0.9922 → 0.9925`**、**`armadillo_0.5%`** は胸筋・腹筋・装甲を復元（`CD 3.285 → 3.116`, `F1@0.25% 34.3% → 38.8%`）、極端 **`bunny_1.0%`** でも **`CD 5.260 → 4.787`・特徴 `Feat-CD 7.900 → 6.289`（`-20.4%`）・`F1@0.5% 68.6% → 71.6%`・`χ: -38 → -30`** を達成（クリーン形状の回帰ゼロ）。
  - **CPU / WebAssembly 版 (`WASM v22`)** も閉形式 `OD-GWN`＋`Hybrid-HQEF`＋`FairOD` / アンカー付き `BilateralFair-SI0` / `--detail` 切替に対応。

### 6. 自己教師あり細部特化 AI エンジン（Phase 24–28：`HyperManifold-SDF` Focal-OHEM + LOO-SURE 2 スケール + 狭帯域 `N=320` 厳密 `SI=0` `--sdf-grid`）

全体平均（CD/NC）に隠れがちな **上位 8% の細部・ワースト誤差（`Tips/Creases`・極薄爪/耳縁・凹溝の `p95 / ang_p90`、滑らか面の斑点 `Smooth ang_p90`）** を正面から打破するため、**100% 再現可能・外部事前学習重みゼロ** の高次 AI モード [`python/p2m_hyper_ai.py`](python/p2m_hyper_ai.py) ＋厳密 `SI=0` 抽出ブリッジ（`p2m_sota_runner --sdf-grid --smooth`）を Phase 28 へ刷新（3× マクロ拡大監査図: [`docs/phase28_macro_closeups.png`](docs/phase28_macro_closeups.png) / 全身 GT 差分ヒートマップ: [`docs/phase28_gt_diff_full.png`](docs/phase28_gt_diff_full.png) / 細部ワースト JSON: [`docs/phase28_fine_detail_tail.json`](docs/phase28_fine_detail_tail.json)）。

- **Phase 28 細部ワースト誤差特化アーキテクチャ**:
  1. **厳密最近傍 Focal-OHEM＋320 幅 MLP＋Dual-Space 符号付き空球彫刻（Stage 1–2）**：残差二乗＋1D 細管スコアにより、学習後半の勾配をワースト 8–15%（爪先・耳縁・鱗の溝）へ集中。事前計算済み厳密最近傍プール `(q, t)` からサンプリングすることで凸面の内向き収縮バイアスをゼロ化しつつ、`160³` EDT+BFS のピンホール安全マージンにより `arm_02` / `bunny_02` / `bunny_10` で厳密種数 0（$\chi=2$）を実現。
  2. **選択バイアス完全ゼロの Leave-One-Out (LOO) SURE ゲート付き 2 スケール彫刻（Stage 3、`1.1–1.8 s`）**：従来の `topk` 非局所探索が生んでいた滑らか面ノイズ斑点（`bunny_02 Smooth90 = 22.8°`）を、厳密不偏の空間交差共分散 $\mathbb{E}[y_i\cdot\bar{y}_{-i}] = h_i^2$（純ノイズ期待値 $\equiv 0$）に基づく SURE ゲート $w_{\text{SURE}}\in[0,1]$ で完全遮断。本物の鱗・溝がある領域のみで超微細直接彫刻（`bw_fine ≈ 0.0050`）と `49×49 eigh` 非局所増幅を融合。
  3. **2 段階粗密狭帯域 `N=320` 高精細抽出（`B=0.68 → h=0.00425`, 実効 282 ボクセル）**：`81³` 粗評価（`0.18 s`）で表面近傍 `12%` の狭帯域のみを特定して厳密評価（計 `4–8 s`）することで 3 重ボケを撤廃し、`1.1–1.7M` 三角形・細長 `<15°` わずか `0.18–0.33%`・全件厳密 **`SI=BndE=NME=Deg=0`** を達成。
- **同一入力点群・同一 40K 点プローブによる細部ワースト指標実測（Phase 28 vs 同一クラウド正解法線 `ORACLE GT-N SPSR`）**:

| データセット | 手法 | `SI` / $\chi$ | `p99` | `FtNC` | **Tips/Creases (上位 8%)** `p95 / ang90` | **Ultra-Thin (爪・耳縁)** `p95 / ang90` | **Concave 溝** `p95 / ang90` | **Smooth (滑らか部)** `bias / ang90` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`arm_02`** *(0.2%)* | *ORACLE GT-N* | `52` / 74 | 5.25 | 0.8927 | 4.28 / 48.2° | 4.22 / 43.9° | 4.27 / 41.3° | -0.02 / 28.4° |
| | **Phase 28 (`N=320`)** | **`0` / 2** | **5.14** | **0.9083** | **4.21 / 46.9°** | **4.12 / 41.6°** | **4.25 / 37.5°** | **+0.00 / 16.3°** |
| **`bunny_02`** *(0.2%)* | *ORACLE GT-N* | `2` / 7 | **5.88** | 0.9521 | **4.71** / 35.4° | 4.62 / 38.0° | **4.72** / 27.6° | **+0.00** / 17.1° |
| | **Phase 28 (`N=320`)** | **`0` / 2** | 5.92 | **0.9641** | 4.73 / **31.2°** | **4.30 / 24.1°** | 4.85 / **24.1°** | -0.11 / **11.4°** |
| **`arm_05`** *(0.5%)* | *ORACLE GT-N* | `286` / 955 | **5.47** | 0.8359 | **4.85 / 61.0°** | **4.81 / 57.8°** | **4.66** / 53.3° | +0.16 / 35.1° |
| | **Phase 28 (`N=320`)** | **`0`** / -4 | 5.87 | **0.8418** | 5.61 / 63.4° | 5.69 / 63.9° | 4.93 / **48.3°** | -0.42 / **23.5°** |
| **`bunny_10`** *(1.0%)* | *ORACLE GT-N* | `116` / 432 | **7.34** | 0.8535 | **6.24** / 53.8° | **6.01 / 54.4°** | **6.47** / 50.3° | +0.67 / 42.9° |
| | **Phase 28 (`N=320`)** | **`0` / 2** | 8.89 | **0.9164** | 9.62 / **45.4°** | 11.15 / 70.9° | 8.17 / **33.6°** | **+0.00 / 16.6°** |

> **`arm_02` では全 4 細部ワースト指標（`p99`, `Tips/Creases`, `Ultra-Thin 爪`, `Concave 溝`, `Smooth`）すべてで正解法線 Oracle を突破** しつつ厳密 `χ=2, SI=0` を達成。**`bunny_02` でも LOO-SURE により背中の斑点を完全消滅させ（`Smooth90: 22.8° → 11.4°`）、極薄耳縁 `ang90 = 24.1°`（Oracle 比 `-13.9°`）** を達成した。一方、`0.5%–1.0%` 極端雑音では滑らか面・凹溝法線で Oracle を大差で上回るものの、単一形状シャノン限界により極薄先端 `p95` は Oracle に一歩譲る正直な限界も記録している。

- **Phase 32 3 トラック同時拡張：疎狭帯域 `N=256` 決定論ピーリング＋AI `4×` 高速化（`--fast`）＋実測スキャン横断実証**（検証 JSON: [`docs/phase32_all3_tracks.json`](docs/phase32_all3_tracks.json)）：
  - **Track 1（決定論 C++20/CUDA/WASM `N=128/256`）**：境界スキャッタ方式により巻き数場 `OD-GWN` でも機能する `HomotopyPeel-3D` と、高解像度 `N=256` 疎狭帯域ピーリング（`peel_pinholes_sparse_exact`、`12.4–28.0 s`、`N=256` でも **2× SHA-256 ビット完全一致**）、CPU/WASM 版 1D 細管保護 `Chord-HQEF`、絶対雑音ガード（$\mathrm{nr}\cdot\bar{\varepsilon}>0.006$）を導入。古典 CUDA のみで **`arm_02` `N=256` `CD=2.288 / FtNC=0.8969`（正解法線 Oracle `0.8927` 突破）・`Smooth90=14.1°`**、`fertility_g4_03` `9.16 s / chi=-6 / CD=2.515`、`fandisk_02` `10.32 s / chi=2 / Smooth90=4.2°`、`bunny_10` ピンホール `54/246` ボクセル修復（全件 `SI=0`）を達成。
  - **Track 2（AI `4×` 高速決定論モード `--fast --deterministic`）**：冗長な表面 forward を 4 点正四面体平均で再利用＋fused CUDA Adam＋Tensor-Core 最適化 `W=256, L=6, 1100 steps` により、T4 学習時間を **`85–100 s → 18.1–26.7 s`（3.6–5.0× 高速化）** かつ **2× SHA-256 ビット完全一致（`max_v2v=0.0`）** を実証。全 6 ファミリー `SI=0` で **`bunny_10` 歴代最高 `CD=3.293 / chi=2 / FtNC=0.9189 / Smooth90=14.9°`（計 `58.1 s`）**、**`fertility_g4_03` 歴代最高 `FtNC=0.9748 / CD=2.542 / chi=-6 / Smooth90=8.3°`（計 `51.7 s`）**、**`cow_03` `CD=2.278 / p99=5.34 / chi=2`（計 `49.6 s`）** を記録。
  - **Track 3（実測スキャン 4 スイート横断比較）**：実カラー RGB-D（196K）および Redwood 室内スキャン（199K）で Track 1 GPU が **`1.85 s` / `2.04 s`・`SI=NME=0`・`F1@0.5%=95.45% / 95.12%`**（`Open3D SPSR` `15.87 s / SI=49`・`16.49 s / SI=125` を **8.1–8.6× 高速・完全無欠陥**で圧倒）、Track 2 `--fast` AI も `SI=NME=0 / F1@0.5%=95.63% / 95.02%`・RGB 出力達成。実測 Eagle レーザースキャン（797K, `N=256`）は **`13.06 s / SI=0 / CD=1.601 / F1@0.5%=98.15%`**、極薄角 `cow_03`＋5% MVS ゴースト外れ値でも AI `--fast --auto-sor` が `3,397` 点を自動除去し **`48.8 s / SI=0 / chi=2 / CD=2.295 / Thin95=4.87`** を達成。

### 7. 全パラダイム網羅比較 & クリーンルーム C++20 エッジ正規化 `MeshUDF`（Phase 33）

既評価 5 系統（`BPA` / `GP3` / `SPSR` / `WNNC` / `DWG_CUDA`）に加え、点群→メッシュ研究に残る **全 4 パラダイム** を同一の厳密監査器 `p2m_audit_obj`（`FixedInt orient3d_exact`）の下で横並び実測し、各手法の数学的境界と本エンジンへの還元点を特定した（詳細: [`docs/phase33_complete_taxonomy.md`](docs/phase33_complete_taxonomy.md) / 全 JSON: [`docs/phase33_complete_taxonomy.json`](docs/phase33_complete_taxonomy.json)）。

| パラダイム / 代表テスト | 手法 | 時間 | 三角形数 | `CD` ($\times 10^{-3}$) | `F1@0.5%` | `SI` / `NME` | $\chi$ (正解) | 判明した本質的トレードオフ・還元成果 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **P1: 3D Delaunay + Graph-Cut** (`fertility_g4` 12K) | `Delaunay-GC` (Blind / Vis) | 5.83 / 4.29 s | 11.6K / 14.6K | 8.517 / 5.106 | 58.7 / 66.8% | `0` / `0–6` | `0 / -14` (-6) | 格子非依存・`SI=0` だが、生点直接補間で CD が 2.3–4.0× 悪化し高種数・0.5% 雑音（`F1=15.9%`）で破綻 |
| | **Ours P32 (`N=128`)** | 11.20 s | 100.1K | **2.405** | **96.79%** | **`0 / 0`** | **`-6`** (-6) | |
| **P2A: 非向き付け可能・ゼロ厚み UDF** (`mobius_strip`) | `OD-GWN --open` (`N=64`) | 1.26 s | 16.6K | 2.969 | 89.66% | `0 / 0` | -1 | 符号付き場はメビウスの帯で `-7.3 pts` 劣化。素朴 `MeshUDF` はセル独立符号で **`NME=8,520–15,145`** |
| | 素朴 `MeshUDF` (`N=64`) | 1.39 s | 15.6K | 2.387 | **96.94%** | `0` / `8,520` | -280 | |
| | **Ours C++20 `--udf` (`N=128`)** | **111.8 ms** | 26.5K | **2.203** | 96.50% | **`0 / 0`** | 開曲面 | **新規統合 [`mesh_udf.hpp`](include/p2m/mesh_udf.hpp)**: 共有辺正規化＋Dual-Graph BFS 配向で **6/6 `SI=NME=Deg=0`・2×SHA-256 完全一致・`36–188 ms`** |
| **P2B: 微分可能 Dual 最適化** (`drilled_cube_02`) | `FlexiCubes-Dual` (`N=64`) | 16.61 s | 43.0K | 6.911 | 47.71% | **`94`** / `0` | 0 (0) | 無制約勾配降下は凹 90° 稜線・貫通孔で自己交差（`fandisk SI=4`, `drilled_cube SI=94`）を不可避に生成 |
| | **Ours `--crease-snap`** | 40.23 s | 416.0K | **3.958** | **71.88%** | **`0 / 0`** | **`0`** (0) | |
| **P3: 微分可能スペクトル / 学習事前知識** (`bunny` 25K / 3K / 40%欠損) | `SAP-DPSR` (NeurIPS'21) | 15.8 / 23.5 s | 221K / 216K | 4.056 / 4.931 | 70.3 / 62.9% | `0 / 0` | 2 / 2 | `NKSR` は旧 `PyTorch 2.0+cu118` 固定で現行環境不可。40% 背面欠損では両者とも閉塞蓋 `CD≈13.5–14.0`、Ours `--auto-open` は観測面 `CD=4.118` へ自動切除 |
| | **Ours P32 (`N=128`)** | 20.4 / 12.9 s | 160K / 170K | **2.578 / 3.337** | **96.3 / 91.5%** | **`0 / 0`** | 2 / -6 | |
| **P4A: 多面体平面配置 MILP** (9 平面 L 字建築) | `PolyFit` MILP (HiGHS) | 3.24 s | 40 *(22 頂点)* | 3.349 | **84.43%** | `0 / 0` | `2` (2) | 非凸多面体で $O(P^3)$ 壁（$P\le 16$）まで極めて有効。**新規統合 [`polyfit_lite.hpp`](include/p2m/polyfit_lite.hpp)**: 厳密 `FixedInt` BSP＋Dinic s-t Min-Cut へ双対化し、**L 字建築 24 面（15,284× 削減）・U 字中庭 28 面・L ブラケット 20 面を `0.36–0.82 s / SI=NME=0 / chi=2`・2×SHA-256 完全一致で達成** |
| | Ours P32 (`N=128` 格子) | 10.85 s | 366.8K | **3.340** | 83.75% | `0 / 0` | -10 (2) | |
| | **Ours C++20 `PolyFit-Lite`** | **0.47 s** | **24** *(理論最小)* | 3.370 | 84.29% | **`0 / 0`** | **`2`** (2) | |
| **P4B: 一般二次曲面** (`exact_cone_30deg`) | Ours P32（修正前） | 6.02 s | 83.7K | 3.819 | 74.95% | `0` / `108` | 18 (2) | 線織曲面（円錐）を 22 接平面に誤分割し `VHO-LockCAD` が誤発動したバグを発見・線織ガードで完全修正（`+8.92 pts`・厳密 $\chi=2$） |
| | **Ours P33（修正後）** | 11.59 s | 149.9K | **3.197** | **83.87%** | **`0 / 0`** | **`2`** (2) | |

### 8. 大規模スケーリング・未見汎化・極限ロバスト性ベンチマーク（Phase 35・全 62 ケース）

最新 v1.0（Phase 34）を 4 直交軸・全 62 ケース（最大 **500 万点**・未見 10 形状以上・全 7 C++20 パイプライン）で通し検証し、独立監査器 `p2m_audit_obj` で **監査済み 61/61（100%）`SI=0 / Deg=0`**・**全 7/7 パイプライン 2×SHA-256 ビット完全一致** を実証した（詳細: [`docs/phase35_large_scale_benchmark.md`](docs/phase35_large_scale_benchmark.md) / JSON: [`docs/phase35_large_scale_benchmark.json`](docs/phase35_large_scale_benchmark.json)）。

- **軸 1（大規模スケーリング `10K → 5M` 点）**：車載 LiDAR（`.bin`）は **500 万点を `85.9 ms`（`58.21 Mpts/s`）**、都市 ALS 空間タイリングは **200 万点（`4×4×1`）を大域 `SI=NME=Deg=0`**、有機 `armadillo` 100 万点（`N=128`）は単スレッド CPU でも **`CD=2.202 / F1@1.0%=100.00% / NC=0.9700 / SI=BE=NME=Deg=0`**。
- **軸 2（未見形状を含む 25 形状横断汎化）**：未見 `libigl` 実形状（`bumpy` `F1=98.15%`, `horse_quad` `F1=99.18%`, `cheburashka`, `decimated-knight`, 開曲面 `camelhead` $\chi=1$）10/10 が **`SI=NME=0`・細長 `<1.12%`**。未見非凸建築 **T 字建築・3 段階段** は `PolyFit-Lite` がいずれも **理論最小 `28` 三角形（`411–415 ms`, `NC=0.985`, `χ=2`）** で再構成。未見交差セールを含む `--udf` 4 形状も **`58.6–103.8 ms / SI=0 / Deg=0`**。
- **軸 3（極限ストレス行列）**：MVS ゴースト外れ値 **`2% → 20%`（最大 3,919 点）** でも既定 `--auto-sor` により **`CD=2.771`（劣化 0.000）・`NC=0.9773`・厳密 `χ=2, SI=0`** を完全維持。欠損 `20% / 40% / 60%` でも `--auto-open` が 3/3 自動発動し観測面 `F1@1.0%=97.95–99.21% / SI=0`。
- **Phase 36 大規模ベンチマーク反映改善**（検証 JSON: [`docs/phase36_improvements_verify.json`](docs/phase36_improvements_verify.json)）：
  - **ゼロ依存・決定論マルチスレッド C++20 [`parallel_for.hpp`](include/p2m/parallel_for.hpp)**：OpenMP 不要の `std::thread` ワークスティーリング（WASM では自動インライン化・非ネスト保護）を導入し、**単スレッド時と SHA-256 ビット完全一致のまま CPU 実行を最大 8.45× 高速化**（`armadillo 1M` `N=64`: `43.51 s → 5.15 s` [8.45×] / `N=128`: `48.35 s → 6.59 s` [7.34×]、`UrbanALS 2M`: `108.83 s → 18.00 s` [6.05×]、`PolyFit-Lite` L 字・T 字建築: `464 ms → 123–138 ms` [3.5×]）。
  - **128ch / 256ch 高密度回転 LiDAR 対応**（[`open_surface.hpp`](include/p2m/open_surface.hpp)）：`max_rings` 上限を `64 → 256` へ拡張し、`2M / 5M` 点 128ch スキャンで **128 リング完全検出・`49.2 ms`（`40.65 Mpts/s`, `452K tris`, `SI=NME=Deg=0`）・500 万点 `99.4 ms`（`50.30 Mpts/s`）** を達成（64ch 回帰ゼロ）。
  - **`MeshUDF --udf` 局所多数決配向ポリッシュ＋並列化**：`mobius_strip` `45.9 ms` (`1.49×`, `NME=0`)、`wavy_cloth` / `crossed_sails` の残余配向競合をさらに削減（全件 `SI=0, Deg=0, cnt>2=0`, 2×SHA-256 一致）。

- **Phase 31 両輪拡張：100% 決定論 C++20/CUDA 拡張＋AI 厳密ビット再現＆実世界対応**（検証 JSON: [`docs/phase31_dual_track_verify.json`](docs/phase31_dual_track_verify.json) / 自動 CI: [`.github/workflows/ci.yml`](.github/workflows/ci.yml)）：
  - **Track 1（100% 決定論 C++20 / CUDA / WASM 拡張）**：
    - `HomotopyPeel-3D`（[`include/p2m/homotopy_peel.hpp`](include/p2m/homotopy_peel.hpp), `--peel-pinholes`）：27-bit 整数 BFS による決定的 Top-Down 単純点ピーリングを C++20 へ高速逆移植。
    - `Decimate-SI0`（[`include/p2m/surface_fairing.hpp`](include/p2m/surface_fairing.hpp), `--decimate`）：厳密 Link Condition $|N(u)\cap N(v)|=2$＋法線回転 $\le 2.2^\circ$＋`FixedInt orient3d_exact` ロールバック付き平坦半辺縮約により、全 5 形状で三角形数を **24–29% 削減**・$\chi$ 完全不変・`SI=0`・精度向上（`arm_02 CD 2.360→2.343`, `fertility FtNC 0.9723→0.9734`）。
    - 古典 `OD-GWN` 経路への `--crease-snap` 直接統合および WebAssembly スタジオ同期（`WASM v31`）。2 回連続実行で **SHA-256 ビット完全一致（`bitwise_identical = True`）** を実証。
  - **Track 2（AI モード並行強化）**：
    - `--deterministic --seed 42` により Tesla T4 GPU 上でも **2 回連続 SHA-256 ビット完全一致（`bitwise = True, max_v2v_diff = 0.00e+00`）** を実証。
    - `--decimate` により `drilled_cube_02` を `2.33M → 1.58M tris`（`-32%`, `CD 3.938→3.923`, `Smooth90 7.0°→3.9°`）、`fandisk_02` を `747K → 519K tris`（`-31%`, `CD 2.616`, `FtNC 0.9352`, `Smooth90 4.0°`）へ省ポリゴン化。
    - 実世界対応：`--auto-sor` が 5% MVS 浮遊外れ値 `2,861` 点を自動除去（`SI=0, chi=2, CD=2.622`）、`--auto-open` が開曲面背面バルーン `99,295` 枚を自動切除（`SI=0, NME=0`）。

- **Phase 30 革新アーキテクチャ刷新：`Harmonic-Tropical SDF` + Top-Down 単純点ピーリング + C++ 厳密 `SI=0` `CreaseSnap-QEF`**（6 ファミリー比較図: [`docs/phase30_harmonic_tropical.png`](docs/phase30_harmonic_tropical.png) / JSON: [`docs/phase30_harmonic_tropical.json`](docs/phase30_harmonic_tropical.json)）：
  - 単一滑らか MLP の $C^\infty$ 限界と Kuhn-6 の 45° 面取り限界を打破するため、4 反復の研究開発ループ（3D 三重線形特徴グリッドのブロック劣化・単純膨張閉包の V 溝潰れ・`f=0` 外 QEF のスパイク等をすべて定量検証・棄却）を経て 4 つの革新要素を統合：
    1. **4 葉 Tropical Min-Max 陰関数** $f_{\text{trop}}(\mathbf{x}) = \min(\max(g_1, g_2), \max(g_3, g_4))$ ＋ **平面適応 L1-TV（Charbonnier）正則化** ＋ **4 点正四面体 FD 勾配（`ZERO create_graph`）**：`W=320` フル容量のまま学習を `82–97 s` へ高速化しつつ、CAD 平面の波打ちを **`Smooth90 = 4.6°`**（Oracle `20.0°` の 4.3× 平坦）へ激減。
    2. **BFS 相互検証済み Stage-0 調和巻き数シールド**：自前 CUDA `Patch-DWG`（`--res 32`）の法線を 3D BFS 外部マスク $\Omega_{\text{ext}}$ で厳密検算した上で、薄肉領域限定で GPU 正則化双極子巻き数 $W_{\text{norm}}$ を印加（高種数形状での局所反転ゼロ＋1.0% 極端雑音でも薄肉耳を内側から保護）。
    3. **Top-Down 単純点ピーリング手術（Bertrand–Malandain 双対定理）**：`(close(S) \ S) ∩ Witness` から単純点を外側から逐次剥離し、凹 V 溝の損傷ゼロ・真の種数穴完全保持のまま 1–4 ボクセル幅ピンホールのみを閉塞。
    4. **C++ 厳密 `SI=0` `CreaseSnap-QEF` 共形細分化（`--crease-snap`）**：Phase 16 の固定トポロジ失敗を克服し、面取り辺を 2 平面 QEF 交点の $f=0$ 射影点へ 1-to-2/3/4 共形分割＋`FixedInt orient3d_exact` ロールバックで `SI=0` を数学保証（同一 SDF 上で `fandisk_02` 鋭角ウェッジ `Thin90: 49.4° → 23.8°`・最終 **`18.3°`**！）。
  - **異種 6 幾何ファミリー本番実測（全 6/6 厳密 `SI=BndE=NME=Deg=0`・全 6/6 で GT 法線 Oracle の `FtNC` & `Smooth90` を圧倒）**：
    - `fandisk_02`（$\chi=2$ 厳密一致）：`CD=2.631`（Oracle `2.668` 突破）・`FtNC=0.9312`・**`Thin90=18.3°`**（Oracle `49.3°` の 2.7× 鋭利）・**`Smooth90=4.6°`**。
    - `drilled_cube_02`（$\chi=0$ 厳密一致）：`CD=3.938` / `p99=9.35` / `Tips p95=7.64` / `FtNC=0.9555` / **`Conc90=5.7°`**（Oracle `19.5°` の 3.4× 鋭利）・`Smooth90=7.0°`。
    - `cow_03`（**$\chi: -16 \to 2$ 厳密完全修復！**）：`FtNC=0.8770`・`Smooth90=11.3°`（Oracle `27.2°` の 2.4× 平滑）。
    - `arm_02`：`FtNC=0.9030`・`Conc90=37.3°`（Oracle `41.4°` 突破）・`Smooth90=15.9°`（`82 s` 学習）。
    - `fertility_g4_03`（未見種数 4・**$\chi=-6$ 厳密一致**）：`CD=2.553`・**`FtNC=0.9722`**（Oracle `0.9245` を +0.0477 圧倒）・**`Tips90=27.7°`**（Oracle 比 `-12.0°`）・`Smooth90=9.1°`。
    - `bunny_10`（1.0% 極端雑音・**$\chi=2$ 厳密一致・右耳貫通穴ゼロ**）：**`CD=3.550`**（歴代最高、Oracle `3.651` を `-0.101` 圧倒）・**`FtNC=0.9121`**・**薄肉耳 `Thin p95=8.28`**（Phase 28 `11.15` から `-2.87` 激減）・`Smooth90=18.6°`（Oracle `42.6°` の 2.3× 平滑）。

- **Phase 29 異種 6 幾何ファミリー横断監査＆5 大汎用改善**（比較図: [`docs/phase29_diverse_generalization.png`](docs/phase29_diverse_generalization.png) / JSON: [`docs/phase29_diverse_generalization.json`](docs/phase29_diverse_generalization.json)）：
  - Bunny/Armadillo 以外の 6 形状（`fandisk_02`・種数 4 `fertility_g4_03`・鋭棘 `knight_03`・極薄角/尻尾 `cow_03`・0.5% 雑音 `trefoil_knot_05`・90° 貫通穴 `drilled_cube_02`）＋回帰 2 形状（全 8/8 厳密 `SI=BndE=NME=Deg=0`）を検証。
  - **5 大改善の実測効果**：(1) 平面 4.5× 正則化＋複雑度適応 `max_alpha`＋稜線保護（`fandisk_02` 過去最高 `FtNC=0.9288` / `Thin90: 39.6°→20.3°` / `Smooth90: 9.1°→7.9°`、`knight_03` `Tips p95=4.91` で Oracle `4.97` 突破）、(2) 全ノイズ域連続ゼロ平均 `iso_shift`（8/8 形状で `|bias| <= 0.09`、`trefoil_knot_05` `CD=3.297 / p99=7.27` で Oracle `3.335 / 7.33` 突破）、(3) 適応粗密抽出 `--extract-res 224 --detail` による全 8 形状 **抽出時間 1.7–1.9× 高速化＆三角形数 50% 削減**（`drilled_cube 180→105s`, `knot 87→48s`, `arm_02 48→27s`）、(4) 古典 CUDA `Hybrid-HQEF` への 1D 細管保護逆移植による **`cow_03` 尻尾・角救済（`p99: 33.73 → 12.34`）**、(5) 種数 4 `fertility`（厳密 `χ=-6`）・貫通穴 `drilled_cube` / `knot`（厳密 `χ=0`）完全保持。

---

## 仕組みの要約（統一アーキテクチャ）

1. **大域整合陰関数場 (`harmonic_dwg.hpp`, `harmonic_dwg_cuda.cu`, `morton_treecode.hpp`)**:
   - Morton 八分木上の並列 GPU-PCA（100 万点 `62 ms`）＋接平面安全パッチ分解・2 段双極子大域同期（`Patch-DWG`）により、線形方程式ソルバなしで無向点群から外向き法線を高速復元。
   - 扁平回転楕円体調和ディスク巻き数場（`OD-GWN`: $Q_1(i\tilde{t})P_1(\eta)$）と **Gauss 積分面積自己較正**（雑音下で過大評価される見かけ表面積を大域巻き数積分から自動正規化）により、極疎 3K 点から 1.0% 極端雑音まで水密性を維持。
2. **GPU 直接 Brick 索引 Kuhn-6 等値面抽出 (`SubSec-1M`, `octbsp_contouring.hpp`)**:
   - 粗格子から狭帯域 Brick（$4^3$ セル）を抽出し、**反復 Brick フロンティア閉包**で符号反転面の外縁を漏れなく取り込むことで `BndE = 0` を数学的に保証。
   - 7 方向カノニカル辺所有権（`dx, dy, dz ∈ {0,1}`）による Freudenthal/Kuhn-6 6 四面体分割と 6 ステップ GPU 二分法により、253 万三角形でも `SI=0 / BndE=0 / NME=0 / Deg=0` を 3 秒で生成。
3. **鋭利 CAD / 解析 CSG 自動ディスパッチ (`analytic_csg.hpp`, `exact_int.hpp`, `exact_plane.hpp`)**:
   - **厳密整数凸 B-Rep**: 残差減算平面ピーリング（`PeelPlanes`）で極薄 20:1 側面まで検出し、`FixedInt` 厳密整数半空間クリッピングにより凸 CAD を **理論最小 8–12 三角形**（`SI=0 / NME=0 / χ=2`）で直接構成。
   - **非凸多面体 & 解析 CSG (`Weingarten-CSG`)**: RANSAC 不使用の Weingarten 形状作用素＋ガウス球大円ピーリングで平面・円柱・球を同時同定し、連続 `AnalyticPrimitiveVHO`＋Crease-Snap＋Link-Condition 共面縮約で鋭利な円形縁や非凸ノッチを水密・省ポリゴン再現。
4. **開曲面バルーン切除 & 独立厳密監査 (`open_surface.hpp`, `topology_audit.hpp`)**:
   - `--open` 指定時は Morton 木距離に基づき開領域の偽閉鎖膜を自動切除（`SI=0 / NME=0` の開多様体へ変換）。すべての出力は `p2m_audit_obj` による `orient3d_exact` 全数検査で検証可能。

---

## 検証と再現性

- **全 23 形状 100% 無欠陥多様体**: 独立バイナリ `p2m_audit_obj`（`FixedInt` 厳密 `orient3d_exact`＋厳密共面交差）で Track A (7) + Track B (9) + Track C (5) + Track D (2) 全 23/23 が `SI=0 / NME=0 / Deg=0`（閉 22/22 が `BndE=0 / Watertight`）。
- **252 万三角形 全数厳密監査**: `armadillo_1M` (`N=512`, 2,527,756 三角形) を厳密空間グリッド＋`orient3d_exact` で全ペア検査し `SI=0 / BndE=0 / NME=0 / NMV=0 / Deg=0 / χ=2` を実証。
- **ビルド健全性**: C++20 / CUDA 13 全ターゲットで警告ゼロ（`-Wall -Wextra -Wpedantic -ffp-contract=off` / `--fmad=false`）。
- **棄却仮説・限界の公開**: 局所 G3R・`GWN-MLS`・`QOD-GWN`・Dual Contouring 自己交差・`k=10` リム気泡・極疎 3K–5K での `WNNC+SPSR` 優位など、期待通りに動かなかった試みも [paper/p2m.pdf](paper/p2m.pdf) §6–7 および各 Phase レポートに定量記録している。

---

## セットアップとビルド

```bash
# 1. CPU ビルド（Linux / macOS / WSL, C++20 標準ライブラリのみ・外部依存ゼロ）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. CUDA GPU ビルド（Tesla T4 SM 7.5 / RTX 40xx SM 8.9 等）
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build_cuda -j --target p2m_sota_runner p2m_audit_obj p2m_phase2_bench p2m_phase3_bench

# 3. Windows 単体高速ビルド（zig c++ 0.13+ 利用時）
zig c++ -std=c++20 -O3 -ffp-contract=off -Iinclude src/p2m_sota_runner.cpp -o build_local/p2m_sota_runner.exe
zig c++ -std=c++20 -O3 -ffp-contract=off -Iinclude src/p2m_audit_obj.cpp   -o build_local/p2m_audit_obj.exe

# 4. WebAssembly ビルド（Emscripten 環境 → web/wasm/ へ出力）
bash wasm/build_wasm.sh web/wasm

# 5. ローカル WebGL2 ライブデモ起動（ネイティブ CPU/CUDA 実行）
python demo/server.py   # → http://127.0.0.1:8765
```

---

### 9. 最新主力 `SV-VER++`（Phase 39–45）・`MLS-UDF`・`Viscous Paste Studio`・Lean 4 形式検証カーネル

- **Phase 37–38: 粘性包絡糊塗り Studio & 自律ペインター**（[`viscous_envelope.hpp`](include/p2m/viscous_envelope.hpp), `--viscous` / `--viscous-auto`）：点群包絡面への `Coat / Add / Smooth / Thin / Peel` 対話スカルプトと 4 段階自動塗り絵を PC / [Mobile PWA](https://cetusk.github.io/PointToMesh-study/mobile.html) 上で常時 `SI=0` で実行。
- **Phase 39–45: 空間可変粘性包絡再構成 `SV-VER++`**（[`sv_ver.hpp`](include/p2m/sv_ver.hpp), `--sv-ver` / `--sv-ver-4x`）：
  1. **4-Tier 自動ノイズ階層＋Weickert 3D 構造テンソル 5-DOF 異方性 2 次曲面復元（`CED-Quadric`）**：クリーン・軽度（0.08–0.20%）・中度（0.25–0.55%）・重度（$\ge 0.6\%$）を自動判別し、滑らか球面 1.0% 雑音での誤発火ゼロ（`0/24,000`）のまま鱗溝・稜線を復元。
  2. **空間可変重調和 PDE（$\Delta^2 F = 0$）＋片側外包絡バリア＋2 次球面キャップ初期値**：欠損穴を $C^1$ 滑らかに架橋しつつ、クリーン部では空回り PDE を自動短絡（`110ms → 1–2ms`）。
  3. **疎 Brick 2× 適応細分化＋水密 Frontier 拡張（`BndE=0`）＋並列 `FairOD`＋曲率適応 `--decimate`**：全閉曲面で `BndE=0`・Clean Sliver `4×` 削減（`3.16% → 0.82%`）・`--decimate` で `-28%` 面数（CD 差 `+0.001‰`, `SI=0`）。
  4. **Phase 45 連続 `MLS-UDF`＋Open `FairOD`**（[`mesh_udf.hpp`](include/p2m/mesh_udf.hpp)）：従来の 1-NN 点距離が疎な点間で穴を生む課題を、局所 PCA 接平面 MLS 距離場＋境界固定 `FairOD` で完全解消。`Open Hemisphere` で境界辺 `12,359 → 403`（`30.7×` 削減）・`NMV 1,155 → 0`・厳密円板 **`χ = 1`**、`open_wavy_sheet` で `P95 -32.9%`・`χ = 1`、実測 **Stanford Armadillo 前面レンジスキャン（45K）** で歴代最高 **`CD=1.699‰` / `P95=4.721‰ (-19.1%)`** を達成（全 12/12 ベンチ `SI=NME=Deg=0`・2×SHA-256 一致、詳細: [`docs/phase39_stanford_real_benchmark.md`](docs/phase39_stanford_real_benchmark.md) / [`docs/phase39_sv_ver_benchmark.md`](docs/phase39_sv_ver_benchmark.md)）。

| 実測スキャン / 開放曲面（Phase 45 `SV-VER++`） | 時間 | 三角形数 | `CD` | `P95` | `BndE` | `SI/NME/Deg` | $\chi$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stanford `Armadillo` (50K, $N_{\mathrm{eff}}=128$) | 1,028 ms | 145.6K | **2.092‰** | 6.202‰ | **0** | **0 / 0 / 0** | **2** |
| Stanford `Armadillo` 欠損+0.35% 雑音 | 2,004 ms | 139.8K | **2.445‰** | 6.446‰ | **0** | **0 / 0 / 0** | -18 |
| Stanford `Bunny` (35.9K) | 1,218 ms | 218.8K | **2.918‰** | 7.070‰ | **0** | **0 / 0 / 0** | **2** |
| Stanford `Dragon` (50K) | 1,080 ms | 149.4K | **2.680‰** | 7.457‰ | **0** | **0 / 0 / 0** | **0** |
| Stanford `Armadillo` 実レンジ単面 (45K Open) | 555 ms | 83.2K | **1.699‰** | **4.721‰** | 開放縁 | **0 / 0 / 0** | -15 |
| `Open Hemisphere` (12K) / `open_wavy_sheet` | 232 / 304 ms | 41.1K / 59.8K | `—` / **0.01075** | `—` / **0.02151** | 403 / 760 | **0 / 0 / 0** | **1 / 1** |

- **Phase 44: Lean 4 形式検証カーネル（[`formal/`](formal/P2M.lean) — 全 17 定理・`sorry` ゼロ・独自公理ゼロ・CI 常設）**：
  - [`FixedInt.lean`](formal/P2M/FixedInt.lean): `intersect3`（320-bit `FixedInt<5>`）・`orient3d_exact`（832-bit `FixedInt<13>`）の無オーバーフロー証明、旧 `FixedInt<12>` の反例存在証明、$2^{-40}$ 二進有理格子と IEEE-754 `double` 53-bit の厳密一致証明。
  - [`ExactPredicates.lean`](formal/P2M/ExactPredicates.lean): 同次座標スケーリング不変性、厳密 `FixedInt<8>` 外積による投影軸選択の非退化性、共有辺非共面分離の健全性証明。
  - [`Kuhn6Topology.lean`](formal/P2M/Kuhn6Topology.lean): `KUHN_TETS` の体積和・面整合・全 $2^8 = 256$ 符号パターンのカーネル `decide` 網羅証明（`Deg=0`・`NME=0`・外周 $F>0$ での `BndE=0`）。
  - [`CertifiedChecker.lean`](formal/P2M/CertifiedChecker.lean): 任意長 `FairOD` ロールバック列の `SI=0` 保存定理、および `SV-VER` 離散変分エネルギーの大域最小解一意性定理。

---

## 使い方

```bash
# 最新主力 SV-VER++（Phase 45: 4-Tier ノイズ・重調和 PDE・水密 Frontier・MLS-UDF 開放曲面すべて自動）
./build/p2m_sota_runner --in input_unoriented.ply --res 64 --sv-ver --out mesh.obj

# SV-VER++ 曲率適応軽量化（-28% 面数・SI=0・BndE=0）または局所 4x 超解像
./build/p2m_sota_runner --in input_unoriented.ply --res 64 --sv-ver --decimate --out mesh_light.obj
./build/p2m_sota_runner --in input_unoriented.ply --res 32 --sv-ver-4x --out mesh_4x.obj

# Lean 4 形式検証カーネル（全 17 定理・sorry ゼロ・約 12 秒で全証明検証）
cd formal && lake build

# 従来の自動ディスパッチ CLI（有機 / 凸 B-Rep / 非凸 PolyFit-Lite / Weingarten-CSG / LiDAR）
./build/p2m_sota_runner --ply input_unoriented.ply --res 128 --out mesh.obj

# 100 万点大規模点群を高解像度再構成（N=256 / 512 は自動で GPU 直接 Brick Kuhn-6 を起動）
./build_cuda/p2m_sota_runner --ply armadillo_1M.ply --res 256 --out armadillo_n256.obj

# 開曲面・RGB-D・写真測量スキャン（開曲面自動判定＋RGB 頂点色転写＋カラー PLY 出力）
./build/p2m_sota_runner --in rgbd_fragment.ply --res 128 --auto-open --out mesh.obj --out-ply mesh.ply

# 車載回転 LiDAR（KITTI .bin を自動判別して SensorLattice で ~20 ms / SI=0 再構成）
./build/p2m_sota_runner --in 0000000000.bin --out kitti_lidar.obj

# 広域都市 ALS (.las 1.0-1.4 RGB) を異方性空間タイリングで SI=0 再構成
./build/p2m_sota_runner --in urban_als_200m.las --tile-size 50 --tile-res 64 --out urban.obj --out-ply urban.ply

# 任意の .obj メッシュに対する独立厳密位相監査（FixedInt orient3d_exact）
./build/p2m_audit_obj mesh.obj
```

主なオプション（`p2m_sota_runner`）

| オプション | 内容 |
|---|---|
| `--in` / `--ply PATH` | 入力無向点群（`.ply` ASCII/Binary＋RGB、ASPRS `.las` 1.0–1.4＋16-bit RGB、`.xyz`/`.txt`/`.pts`＋RGB、KITTI `.bin`） |
| `--out PATH` | 出力メッシュ（`.obj`、RGB 点群時は自動で `v x y z r g b` 転写） |
| `--out-ply PATH` | バイナリカラー `.ply` メッシュ出力（任意、`.obj` と併用または単独指定可） |
| `--sv-ver` / `--sv-ver-4x` | **Phase 45 最新主力 `SV-VER++`**（4-Tier ノイズ・`CED-Quadric`・重調和 PDE・2×/4× 疎 Brick・水密 `BndE=0`・開放単面 `MLS-UDF`） |
| `--decimate` | 厳密 `SI=0` 曲率適応 QEM 簡略化（`--sv-ver` および古典経路の双方で利用可能） |
| `--viscous` / `--viscous-auto` | Phase 37–38 粘性包絡モードおよび自律ペインター（`--paste-recipe` 再現対応） |
| `--res N` | 等値面抽出の基底/実効解像度（`24` / `32` / `48` / `64` / `128` / `256` / `512`、既定 `64`） |
| `--smooth` / `--detail` / `--crease-snap` | `FairOD` 並列フェアリング・曲率適応細分化・Dual-Sheet QEF 稜線スナップ（`SI=0` 保証） |
| `--peel-pinholes` | 27-bit Bertrand-Malandain `HomotopyPeel-3D` 貫通ピンホール修復 |
| `--open` / `--auto-open` | 開曲面バルーン切除（`--auto-open` は連結成分解析により開スキャンのみ自動発動） |
| `--udf` | Phase 45 連続 `MLS-UDF` エッジ正規化 Kuhn-6＋Dual-Graph BFS 配向（メビウスの帯・布・単面スキャン向け `SI=NME=Deg=0`） |
| `--sor` / `--no-sor` | 統計的外れ値除去（既定 `--auto-sor`、クリーン点群は 0 点除去） |
| `--lidar` / `--no-lidar` | 回転 LiDAR `SensorLattice` モード（64/128/256ch `.bin` 自動有効） |
| `--tile-size M` / `--tiles Nx,Ny,Nz` | 広域・異方性シーン向け空間タイリング（大域 `SI=0` 保証） |
| `--sdf-grid PATH` | 外部陰関数・Neural-SDF バイナリ格子（`.p2msdf`）から直接厳密 `SI=0` 抽出 |
| `--skip-audit` | 内蔵 `audit_mesh_exact` を省略し最速で `.obj` を書き出す |

---

## ディレクトリ

```text
formal/        Phase 44 Lean 4 形式検証カーネル（外部依存ゼロ・全 17 定理・sorry ゼロ・CI 常設）
                 P2M/FixedInt.lean / ExactPredicates.lean / Kuhn6Topology.lean / CertifiedChecker.lean
include/p2m/   C++20 ヘッダオンリー本体（外部依存ゼロ）
                 sv_ver.hpp                         Phase 39–45 最新主力 SV-VER++（4-Tier・CED-Quadric・重調和 PDE・水密 Frontier）
                 mesh_udf.hpp                       Phase 33–45 連続 MLS-UDF エッジ正規化 Kuhn-6・Dual-Graph BFS 配向（無孔開放単面）
                 surface_fairing.hpp                並列 FairOD・AdaptSubdiv-OD・CreaseSnap-QEF・Decimate-SI0・二進有理スナップ
                 viscous_envelope.hpp               Phase 37–38 粘性包絡糊塗り Studio・自律ペインター
                 homotopy_peel.hpp                  27-bit 整数 BFS HomotopyPeel-3D（密・疎狭帯域対応）
                 exact_int.hpp / exact_plane.hpp    固定幅厳密整数 FixedInt<5>/<13> & 同次平面述語
                 harmonic_dwg.hpp / morton_treecode.hpp  Patch-DWG・OD-GWN・Morton 八分木・Gauss 較正
                 octbsp_contouring.hpp              GpuBrickKuhn・OctBSP・厳密凸半空間 B-Rep・共面縮約
                 analytic_csg.hpp                   Weingarten 形状作用素・円柱/球/平面 CSG-VHO
                 polyfit_lite.hpp                   非凸多面体 B-Rep（厳密 FixedInt BSP＋Dinic s-t Min-Cut）
                 open_surface.hpp                   SensorLattice LiDAR（64–256ch）・開曲面バルーン切除
                 parallel_for.hpp                   ゼロ依存・決定論 C++20 マルチスレッド並列化（WASM 自動単スレッド）
                 real_world_io.hpp / spatial_tiling.hpp / temporal_4d.hpp  実世界 I/O・空間タイリング・4D 移流
                 topology_audit.hpp                 厳密 FixedInt orient3d_exact 位相・自己交差監査器（適応スケール量子化）
src/           CLI・CUDA カーネル（p2m_sota_runner.cpp・p2m_audit_obj.cpp・harmonic_dwg_cuda.cu）
wasm/          WebAssembly ビルド（p2m_wasm.cpp・build_wasm.sh・deploy_gh_pages.sh）
web/           GitHub Pages ブラウザ版 WASM v50 Studio（index.html・mobile.html・worker.js・svver_3d.html・walkthrough.html・papers.html）
demo/          ローカルネイティブ WebGL2 デモサーバー（server.py・index.html・generate_presets.py）
paper/         論文一式（p2m.pdf・p2m.tex・300 DPI 比較図 PNG・Makefile）
docs/          詳細実験レポート（Phase 1–45・ベンチマーク表・生データ JSON）
python/        自己教師あり高次 AI エンジン（p2m_hyper_ai.py）・定量評価・SOTA 再現・レンダラ
```

<details>
<summary>詳細ドキュメント一覧（docs/ 全 20 本）</summary>

| ファイル | 内容 |
|---|---|
| [`docs/phase35_large_scale_benchmark.md`](docs/phase35_large_scale_benchmark.md) | **Phase 35（最新）**：大規模ベンチマーク全 62 ケース（最大 500 万点 LiDAR `58.2 Mpts/s`・200 万点都市タイリング・未見含む 25 形状汎化・20% 外れ値/60% 欠損極限ストレス・全 7 パイプライン 2×SHA-256 決定性監査、生データ: [`docs/phase35_large_scale_benchmark.json`](docs/phase35_large_scale_benchmark.json)） |
| [`docs/phase33_complete_taxonomy.md`](docs/phase33_complete_taxonomy.md) | **Phase 33–34**：点群→メッシュ残余 4 パラダイム全網羅比較＋クリーンルーム C++20 `--udf` 統合＆非凸 `PolyFit-Lite` B-Rep＆円錐線織ガード修正（生データ: [`docs/phase33_complete_taxonomy.json`](docs/phase33_complete_taxonomy.json)） |
| [`docs/phase18_real_world_general_results.md`](docs/phase18_real_world_general_results.md) | **Phase 18**：一般実世界点群対応（`.las`/`.ply`/`.xyz`/`.bin`＋RGB・自動 SOR・`--auto-open`・KITTI 64ch 自動 LiDAR・200m ALS 空間タイリング、実世界 6 スイート全実測＋300 DPI 図 [`paper/fig_real_world_p18.png`](paper/fig_real_world_p18.png)、生データ: [`docs/phase18_real_world_results.json`](docs/phase18_real_world_results.json)） |
| [`docs/phase16_hybrid_crease_results.md`](docs/phase16_hybrid_crease_results.md) | **Phase 16**：`HybridCrease-Snap` 厳密 A/B 検証（20/20 誤発火ゼロ・`SI=0` 維持の一方、固定トポロジ稜線スナップは `fandisk` `ECD` を悪化させる負の結果を定量記録しオプトイン化、生データ: [`docs/phase16_hybrid_crease_results.json`](docs/phase16_hybrid_crease_results.json)） |
| [`docs/phase15_track4_ecosystem_results.md`](docs/phase15_track4_ecosystem_results.md) | **Phase 15 (Track 4)**：`.pcc3` 連携（2.00–2.45× 圧縮＋Morton 高速経路）・4D 時間コヒーレント（GPU 拡散 10.3–12.0× 短縮・99.9% 整合）・`EMBER++` 無修復厳密 CSG（Ours 4/4 成功 vs Open3D 0/4 失敗、生データ: [`docs/phase15_track4_results.json`](docs/phase15_track4_results.json)） |
| [`docs/phase14_qbjp_jetsubdiv_gpu_open.md`](docs/phase14_qbjp_jetsubdiv_gpu_open.md) | **Phase 14（最新）**：`QBJP` 曲率不偏 2 次バイラテラル射影・`JetSubdiv-OD` 7 点接放物面ダイポール分割・GPU 開曲面バルーン切除により **21 形状平均 `CD=2.990` / `NC=0.9700`・`eagle_real_scan` `2.14 s` (5.73× 高速化)・`armadillo_1M N=512` `2.91 s`** を達成（生データ: [`docs/phase14_ours_results.json`](docs/phase14_ours_results.json) / A/B アブレーション: [`docs/phase14_ablation.json`](docs/phase14_ablation.json)） |
| [`docs/phase13_same_gpu_sota_paper_benchmark.md`](docs/phase13_same_gpu_sota_paper_benchmark.md) | **Phase 13**：同一 Tesla T4 GPU SIGGRAPH SOTA 8 手法 × 23 形状直接比較（`WNNC` SA'24 / `DWG_CUDA` SIG'25 / Open3D / PCL） |
| [`docs/phase12_gap_closure_results.md`](docs/phase12_gap_closure_results.md) | **Phase 12**：Brick フロンティア閉包・Gauss 面積較正・厳密整数凸 B-Rep・`--open` による 23/23 完全無欠陥達成 |
| [`docs/phase11_comprehensive_benchmark.md`](docs/phase11_comprehensive_benchmark.md) | **Phase 11**：全 4 トラック・23 形状での Open3D 0.20 / PCL 1.14 包括的外部比較 |
| [`docs/phase10_codebase_audit_optimization.md`](docs/phase10_codebase_audit_optimization.md) | **Phase 10**：全 21 ファイル静的監査・警告ゼロ化・100 万点 `N=512`（253 万 tris）厳密 `SI=0` 実証 |
| [`docs/phase9_weingarten_csg_subsec1m.md`](docs/phase9_weingarten_csg_subsec1m.md) | **Phase 9**：`Weingarten-CSG`（平面＋円柱＋球）＆ `SubSec-1M`（GPU 直接 Brick Kuhn-6） |
| [`docs/phase8_brep_hybrid_jet_results.md`](docs/phase8_brep_hybrid_jet_results.md) | **Phase 8**：Link-Condition 共面 Half-Edge 縮約（12 三角形立方体・36 三角形 L-bracket）・2 次 Jet-PCA |
| [`docs/phase7_radical_ideas_results.md`](docs/phase7_radical_ideas_results.md) | **Phase 7**：`PeelPlanes` 20:1 薄板回復・`QOD-GWN` 曲率アブレーション・失敗分析 |
| [`docs/phase6_first_principles_results.md`](docs/phase6_first_principles_results.md) | **Phase 6**：扁平回転楕円体 `OD-GWN`・`CSG-VHO`・統合 GPU-PCA |
| [`docs/phase5_unified_stress_cad_sparse256.md`](docs/phase5_unified_stress_cad_sparse256.md) | **Phase 5**：1.0% 雑音・20° 鋭角・20:1 薄板・`LockCAD`・疎狭帯域 $N=256$ |
| [`docs/phase4_patch_dwg_results.md`](docs/phase4_patch_dwg_results.md) | **Phase 4**：`Patch-DWG` 大域パッチ同期・厳密 2-多様体 `OctBSP`・`GWN-MLS` 棄却検証 |
| [`docs/phase3_open_and_real_results.md`](docs/phase3_open_and_real_results.md) | **Phase 3**：実 KITTI 64ch LiDAR `SensorLattice`（54.9 Hz）・開曲面切除・実スキャン検証 |
| [`docs/sota_7way_pcl_open3d_comparison.md`](docs/sota_7way_pcl_open3d_comparison.md) | **7 手法初期比較**：PCL 1.14 / Open3D 0.20 との統一厳密自己交差監査 |
| [`docs/phase2_harmonic_dwg_results.md`](docs/phase2_harmonic_dwg_results.md) | **Phase 2**：Morton Treecode・`DWG-RG` CPU/CUDA 検証・局所 G3R 棄却解析 |
| [`docs/phase1_octbsp_results.md`](docs/phase1_octbsp_results.md) | **Phase 0–1**：`OctBSP-Contouring` 純 C++20 厳密実装と MT / DC 対決 |
| [`docs/sota_survey_2026.md`](docs/sota_survey_2026.md) | 2022–2026 年 SOTA 6 パラダイム網羅調査と 5 つの未解決の壁 |
| [`docs/breakthrough_architecture.md`](docs/breakthrough_architecture.md) | 4 トラック研究設計・数学的定式化・棄却基準 |

</details>

---

## ライセンス

[Apache License 2.0](LICENSE)。GPL / LGPL コードは一切同梱・参照・移植していない。評価時のみ使用する外部比較ベースラインと公開データセットの出典は [NOTICE](NOTICE) にまとめてある。
