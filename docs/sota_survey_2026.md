# 点群→メッシュ曲面再構成（Point-to-Mesh）現状最高峰技術 網羅調査レポート（2026 年版）

本稿は、2022–2026 年のコンピュータグラフィックス・コンピュータビジョン・計算幾何学の主要国際会議（SIGGRAPH / SIGGRAPH Asia / TOG / CVPR / ICCV / ECCV / AAAI / 3DV）および実用ライブラリを対象に、点群からの曲面メッシュ再構成（Surface Reconstruction from Point Clouds）の最高峰技術（SOTA）を 6 つの数学パラダイムに分類して整理し、構造的な失敗モードと標準評価プロトコルをまとめたものである。

---

## 1. 全 6 パラダイムの俯瞰分類

点群 $P = \{p_i\}_{i=1}^N \subset \mathbb{R}^3$（法線付き、無向、あるいはセンサ位置付き）から曲面メッシュ $M = (V, E, F)$ を生成する手法は、以下の 6 系統に大別される。

| パラダイム | 代表手法（年・会議） | 入力前提 | 計算核 | 主な強み | 主な弱点 |
|---|---|---|---|---|---|
| **P1. 変分・偏微分方程式（PDE）** | **SPSR** (TOG'13), **iPSR** (SIGGRAPH'22) | 法線付き / 無向（反復） | 八分木上の Poisson 方程式（大域疎線形求解） | 雑音耐性・滑らかさ・水密性 | 鋭利特徴の丸まり、無向反復の逐次計算コスト、開曲面でのバルーン |
| **P2. 境界積分・一般化巻き数（GWN）** | **PGR** (SIGGRAPH'22), **GCNO** (SIGGRAPH'23), **WNNC** (SIGGRAPH Asia'24), **DWG** (SIGGRAPH'25), **DiWR** (2025), **G3R** (SIGGRAPH'26), **Points as Tori** (SIGGRAPH'26) | **無向点群** | Gauss 積分 / 巻き数勾配拡散 / Green 第 3 公式 / Treecode・FMM | 大域的に整合した法線復元、高種数・薄板への適応、DWG は超高速 GPU 並列 | 閉曲面前提（開曲面で破綻）、MC 抽出依存による鋭利特徴劣化、PGR/G3R は線形求解コスト |
| **P3. 組合せ幾何（Delaunay / Voronoi / Wrapping）** | **Alpha Wrapping** (SIGGRAPH'22 / CGAL 6.0), **Delaunay Graph-Cut**, **Advancing Front**, **VoroMesh** (ICCV'23), **PoNQ** (CVPR'24) | 無向 / センサ可視性 | 3D Delaunay 彫刻・Voronoi 双対・最小カット | 厳密な非自己交差・水密性（Alpha Wrapping は Thingi10K 100% 完走） | 厳密補間でなく包絡（オフセット膨張）、大規模点群での CPU メモリ・速度限界、CGAL は GPL/LGPL |
| **P4. 区分平面・空間分割（BSP / Polygonal）** | **PolyFit** (ICCV'17), **KSR** (TOG'20 / CGAL 6.0), **WindPoly** (ECCV'24), **PaCo** (2025/26) | 平面抽出＋点群 | 平面交差アレンジメント / 動的空間分割（Kinetic BSP）＋MIP/Graph-Cut | CAD・建築での超コンパクトかつ厳密な鋭利稜線・水密ポリゴン | 曲線・有機形状に不向き、全平面アレンジメントは $O(n^3)$ 爆発、逐次 CPU 実装中心 |
| **P5. 双対格子・直接明示メッシュ化** | **DC** (SIGGRAPH'02), **MDC** (TOG'07), **NDC / UNDC** (SIGGRAPH'22), **FlexiCubes** (SIGGRAPH'23), **Reach for the Arcs** (SIGGRAPH'24), **OffsetOPT** (CVPR'25) | Hermite 場 / SDF / 無向点群 | セル内 QEF 最適化 / 接点弧（Arcs）/ 局所三角形予測＋オフセット最適化 | 鋭利な CAD 稜線・角の高精度復元、グリッド解像度あたりの高表現力 | 鋭角・薄板での**自己交差**（DC/MDC/NDC の宿命）、ニューラル系のドメインシフトと非決定性 |
| **P6. 大規模開曲面・UDF・ニューラルカーネル** | **VDBFusion** (2022), **NKSR** (CVPR'23), **MeshUDF** (ECCV'22), **DCUDF / DCUDF2** (SIGGRAPH'23–25), **VoroUDF / NoKSR** (2024–26) | センサ姿勢付き / 法線付き / 無向開曲面 | 疎ボクセル TSDF / 学習カーネル疎線形系 / 符号なし距離場（UDF）＋二重被覆最小カット | 屋外 LiDAR・大規模室内・開曲面（衣服・道路・壁）への対応 | TSDF は姿勢必須、NKSR は法線/姿勢と大容量 VRAM 必須、UDF は抽出が遅く薄板肥厚・位相穴リスク |

---

## 2. パラダイム別の詳細技術分析（2022–2026 SOTA）

### 2.1 P2: 境界積分・一般化巻き数（無向点群の革命的進展）

2022 年以降、無向点群（法線なし）からの再構成において最も急速なブレークスルーが起きているのが **一般化巻き数（Generalized Winding Number: GWN）** および **境界積分方程式** の系統である。

1. **PGR（Parametric Gauss Reconstruction, Lin et al., SIGGRAPH 2022）**
   - Gauss の発散定理に基づく境界積分方程式の線形化により、無向点群から未知の面素ベクトル（面積重み付き法線）を直接求解する。
   - **限界**: 密な $N \times N$ カーネル行列を要し、わずか 4 万点で約 8 GB のメモリを消費する $O(N^2)$ 壁が存在。また、解空間に接線方向の零空間（tangential nullspace）が残るため強めの正則化パラメータ調整が不可欠であった。

2. **GCNO（Globally Consistent Normal Orientation, Xu et al., SIGGRAPH 2023）**
   - Voronoi 頂点上の巻き数分布が $\{0, 1\}$ に集中するよう大域的な非線形最適化（L-BFGS）で法線向きを決定する。高い位相精度を持つが、Voronoi 構築と非線形最適化のため 10 万点規模でも数分〜数十分を要し大規模データにスケールしない。

3. **WNNC（Winding Number Normal Consistency, Lin, Shi, Liu, SIGGRAPH Asia 2024）**
   - 「点群上の巻き数場の負勾配は、その場の生成に用いた法線と一致するべきである（$-\nabla w(p_i) \parallel n_i$）」という **WNNC 整合条件** を定式化。
   - 巻き数勾配の更新と PGR ステップを交互反復し、**CUDA Treecode（Barnes-Hut 型階層近似）** により PGR の $O(N^2)$ メモリ壁を $O(N \log N)$ に打破した。高種数・薄板構造で GCNO に匹敵・凌駕する精度を大幅に短い時間で達成。

4. **DWG（Diffusing Winding Gradients, Liu et al. / Hou & He, SIGGRAPH 2025）**
   - **2025 年最大の高速化ブレークスルー**。大域線形方程式の求解（SPSR / iPSR / PGR）も非線形最適化（GCNO）も完全に排除し、ランダム法線初期化からスクリーニング済み GWN 場の勾配を単純な **Jacobi 反復で拡散（Diffusion）** するだけで大域整合法線と等値面を同時復元する。
   - **性能**: RTX 4090 上の CUDA 実装で CPU 版 **iPSR 比 30×〜120× 高速** を達成し、**1,000 万〜2,000 万点** 規模の無向点群を実用時間で水密再構成できる。
   - **限界**: (a) 閉曲面（水密立体）を仮定しており、開曲面スキャンで破綻する。(b) 最終メッシュ抽出はグリッド上の Marching Cubes 系に依存するため極端な鋭利稜線が丸まる。(c) 接線零空間および疎サンプリング薄板での局所的な向き反転リスクが残る。

5. **DiWR（Dirichlet Winding Reconstruction, 2025）**
   - Dirichlet エネルギー正則化付きの巻き数場において、法線向き・面積重み・信頼度係数を同時最適化する。3D Gaussian Splatting（3DGS）由来点群のような高雑音・外れ値を含むデータへのロバスト性を向上させた。

6. **G3R（Surface Reconstruction from Unoriented Points via Green's 3rd Identity, Wu, Xiao, Chen, SIGGRAPH 2026）**
   - PGR/AGR/GWN 系が抱えていた **接線零空間（tangential nullspace）の数学的欠陥** を、調和基底 $u \in \{1, x, y, z\}$ に対する **Green の第 3 公式（Green's 3rd Identity）** の適用によって構造的に解消した。
   - 近傍特異点の Gaussian mollification と行列フリー階層高速化を組み合わせ、ヒューリスティックな正則化なしに良条件な線形系を構成する。
   - **限界**: 階層高速化しても大域線形求解（反復 Krylov 解法）が必要であり、DWG のような完全ソルバ不要並列実行と比べると速度・実装複雑性でトレードオフがある。また閉曲面前提・MC 系抽出の制約は残る。

7. **Points as Tori（Feng, Gkioulekas, Crane, SIGGRAPH 2026）**
   - SDF・GWN・Poisson 再構成を統一する新理論を提示し、局所点群を解析的 SDF を持つトーラスで近似するフィードフォワード学習器により、大域線形求解なしで高速な点ごとの SDF クエリを実現した。
   - **限界**: 事前学習済みニューラルネットワークに依存し、外部重みゼロ・厳密決定論的パイプラインには組み込めない。

---

### 2.2 P5: 鋭利特徴復元と自己交差のトリレンマ（Dual Contouring 系・明示メッシュ化）

CAD モデル（`ABC`, `Thingi10K`）や建築・人工物において、**鋭利な稜線・角の保存（Sharp Feature Preservation）** と **自己交差ゼロ（Self-Intersection Free）** と **水密 2-多様体（Watertight 2-Manifold）** を同時に満たすことは、2002 年の Dual Contouring 提案以来 25 年近く完全解決されていない中核課題である。

1. **Dual Contouring（Ju et al., 2002）＆ Manifold Dual Contouring（Schaefer et al., 2007）**
   - 各グリッドセル内に Hermite データ（交点位置＋法線）から二次誤差関数（**QEF**）を最小化する双対頂点を配置することで、粗い格子でも鋭利な稜線と角を精密に再現する。
   - MDC はセル内連結成分ごとに複数頂点を割り当てることで非多様体辺を解消した。
   - **宿命的欠陥**: 鋭角コーナや薄板において QEF 解がセル境界付近に押し出されると、隣接セルのクワッド同士が交差し **自己交差（self-intersection）** を起こす。セル内クランプだけでは極端な鋭角の交差や幾何歪みを完全には防げない。

2. **NDC / UNDC（Neural Dual Contouring, Chen et al., SIGGRAPH 2022）＆ FlexiCubes（Shen et al., SIGGRAPH 2023）**
   - NDC/UNDC は符号変化と双対頂点配置をニューラル網で予測し、無向点群からも鋭利な CAD 形状を高精度復元する。FlexiCubes は微分可能な双対メッシュ抽出により最適化ベース再構成の品質を高めた。
   - **限界**: 学習データ外形状での位相崩れ・自己交差が残存し、大規模シーンや厳密幾何保証（CSG 入力）には耐えられない。

3. **Reach for the Arcs（Sellán et al., SIGGRAPH 2024）**
   - 離散 SDF サンプルを「接点・円弧（tangent points / arcs）」として幾何解釈することで、従来のセル単位 MC より低解像度グリッドでも高い鋭利詳細を抽出し、偽のハンドル（spurious handles）を抑える。

4. **OffsetOPT（Huan Lei, CVPR 2025）**
   - 法線なしの生点群から 2 段階（合成形状で学習した局所三角形予測＋未知点群上の教師なし頂点オフセット最適化）で明示三角形メッシュを直接生成。CAD の鋭利特徴保持と大シーンへのスケーリングで顕著な成果を示した。
   - **限界**: 学習済みネットワーク＋逐次最適化を要し、厳密な水密性・自己交差ゼロ・決定論的再現性の保証はない。

5. **VoroMesh（ICCV 2023）＆ PoNQ（CVPR 2024, Maruani et al.）**
   - VoroMesh は Voronoi セルの内外ラベル境界として水密ポリゴンを抽出し、非多様体アーチファクトを回避する。PoNQ は点ごとの QEM（Quadric Error Metrics）をニューラル表現と結び付け鋭利特徴を学習する。いずれも反復最適化・学習コストが大きい。

---

### 2.3 P3 & P4: 組合せ幾何・空間分割・区分平面アプローチ

1. **Alpha Wrapping with an Offset（Portaneri et al., SIGGRAPH 2022 / CGAL 6.0）**
   - 欠陥だらけの点群・三角形スープに対し、外側から半径 $\alpha$ の空球で 3D Delaunay 四面体分割を彫刻し、オフセット包絡面として **100% 保証付きの水密・非自己交差・向き付き 2-多様体** を出力する（Thingi10K 全 10,000 モデルで完走率 100%）。
   - **限界**: (a) 入力を厳密に補間するのではなく外側に膨張した包絡面を作るため、鋭利な凹角や精密寸法が丸まる。(b) 高精度（小 $\alpha$）にするほど四面体数と実行時間・メモリが急増する。(c) CGAL（GPL/LGPL）実装であり、パーミッシブライセンス（Apache-2.0 / MIT）への組み込みや GPU 超並列化が困難。

2. **PolyFit（Nan & Wonka, ICCV 2017）＆ Kinetic Shape Reconstruction（KSR, Bauchet & Lafarge, TOG 2020 / CGAL 6.0）**
   - 抽出平面群の交差で空間を凸多面体セルに分割し、MIP（PolyFit）または動的空間分割＋Graph-Cut（KSR）で水密ポリゴンメッシュを選ぶ。
   - **重要示唆**: 平面ベースの凸セル分割（BSP / 空間アレンジメント）は、**鋭利稜線の厳密性と自己交差ゼロを同時に数学保証できる唯一の枠組み** である。
   - **限界**: 従来法は大域的な空間分割を行うため、平面数に対して計算量が急増し、さらに有機曲面（数千〜数万の微小接平面）には全く適用できなかった。**ここを「八分木葉内の局所厳密 BSP（`Krisite`/`EMBER++` 方式）」へ転換することこそ、本研究最大の構造的突破口となる。**

---

### 2.4 P6: 大規模開曲面・LiDAR・UDF（Unsigned Distance Fields）

1. **NKSR（Neural Kernel Surface Reconstruction, Huang et al., CVPR 2023）＆ NoKSR（2024–25）**
   - 疎ボクセル階層上の学習カーネル基底と疎線形求解＋Dual Marching Cubes により、数百万点規模の室内外シーンをアウトオブコア処理できる。NoKSR は Hilbert 曲線シリアライズによりカーネル行列構築を回避した。
   - **限界**: NKSR は法線またはセンサ位置を要求し、VRAM 消費が大きく、事前学習重みに依存する。

2. **MeshUDF（ECCV 2022）＆ DCUDF / DCUDF2（SIGGRAPH 2023–2025）＆ VoroUDF**
   - 符号なし距離場（UDF）により開曲面や非水密構造を表現し、DCUDF/DCUDF2 は $\epsilon$ 膨張した二重被覆（Double Cover）に最小カットを適用して単層の開曲面メッシュを切り出す。
   - **限界**: ゼロ等値面近傍の勾配消失・最小カット最適化コスト・極薄構造での肥厚や穴あきが依然として課題。

3. **VDBFusion / NanoVDB / PUMA（LiDAR ストリーミング再構成）**
   - OpenVDB/NanoVDB の疎グリッド TSDF 融合は車載 LiDAR（`KITTI`, `MaiCity`, `Newer College`）でリアルタイム動作するが、**外部の精密なセンサ姿勢（Odometry / LiDAR 中心位置）が必須** であり、視線方向のない生点群には適用できない。

---

## 3. 総合比較マトリクス（2026 年時点）

| 手法 | 年 | 無向点群 | 開曲面対応 | 鋭利特徴 | 自己交差ゼロ保証 | 外部重みゼロ | 決定性 (Bit-Exact) | 大規模 GPU 速度 ($10^6$–$10^7$ 点) | ライセンス障壁 |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|---|---|
| **SPSR** | 2013 | × (法線要) | △ (密度切抜) | × (丸まり) | ○ | ○ | △ (float) | △ (CPU 中心) | MIT |
| **iPSR** | 2022 | ○ | × | × | ○ | ○ | △ | × (逐次反復) | MIT |
| **Alpha Wrapping** | 2022 | ○ | × (閉包絡) | × (膨張) | **◎ (厳密)** | ○ | △ | × (CPU) | GPL/LGPL (CGAL) |
| **KSR / PolyFit** | 2020 | ○ (平面要) | × (閉立体) | **◎ (平面限定)** | **◎ (厳密)** | ○ | △ | × (CPU 区分平面) | GPL/LGPL (CGAL) |
| **NDC / UNDC** | 2022 | ○ (UNDC) | △ | ◎ | × | × (学習要) | × | ○ (GPU 推論) | MIT |
| **NKSR** | 2023 | × (法線/姿勢) | ○ | △ | △ | × (学習要) | × | ○ (要大 VRAM) | Custom/NVIDIA |
| **WNNC** | 2024 | ○ | × | × (MC系) | ○ | ○ | × (float CUDA) | ○ (Treecode CUDA) | MIT |
| **DWG** | 2025 | ○ | × | × (MC系) | ○ | ○ | × (float CUDA) | **◎ (iPSR 比 30–120×)** | Research |
| **OffsetOPT** | 2025 | ○ | ○ | ◎ | × | × (学習要) | × | △ (最適化) | Research |
| **G3R** | 2026 | ○ | × | × (MC系) | ○ | ○ | △ | ○ (行列フリー階層) | Research |
| **Points as Tori** | 2026 | ○ | △ | △ | △ | × (学習要) | × | ○ (GPU 推論) | Research |
| **目標: 本研究提案** | **2026+** | **◎** | **◎ (統一)** | **◎ (CAD+有機)** | **◎ (整数厳密 BSP)** | **◎** | **◎ (CPU≡CUDA)** | **◎ (OctGPU+拡散+GPU葉)** | **Apache-2.0 (依存ゼロ)** |

---

## 4. 標準ベンチマークデータセットと定量評価プロトコル

研究の再現性と客観的優位性を担保するため、以下の 5 カテゴリを標準評価スイートとして採用する。

### 4.1 評価データセット群

| カテゴリ | データセット | 規模・特性 | 検証すべき能力 |
|---|---|---|---|
| **1. CAD・鋭利特徴** | **ABC** (Koch et al.) / **Thingi10K** (Zhou & Jacobson) | 鋭利稜線・多面体・薄板・高種数・非多様体欠陥モデル | 鋭利特徴精度（ECD）、自己交差数 = 0、水密 2-多様体性、CSG 接続性 |
| **2. 有機曲面・複雑位相** | **Famous** / **Stanford 3D** (`Bunny`, `Armadillo`, `Dragon`, `Lucy`) / **8iVFB v2** | 滑らかな高周波曲面・複雑トポロジ・$10^5$–$10^7$ 点 | Chamfer 精度、非退化性、有機曲面で鋭利処理が劣化しないこと（非回帰） |
| **3. 室内開曲面スキャン** | **ScanNet** / **Matterport3D** | 欠損・ノイズ・開境界・平面＋曲面の混在 | 開曲面での非バルーン性、境界保存、大規模シーンメモリ効率 |
| **4. 車載・航空 LiDAR** | **KITTI** (`drive_0001` 等) / **MaiCity** / **AHN4** | 疎密差・ローリングシャッター・無校正回転走査・数千万点 | `SensorLattice` ブラインド可視性再構成、超大規模ストリーミング速度 |
| **5. ストレス耐性試験** | 合成ノイズ（$\sigma = 0, 0.25\%, 0.5\%, 1.0\%$）・疎点群・薄板（間隔 $1\text{–}2$ セル）・4D 動的系列 | 異常系・敵対的ケース | 接線零空間への耐性、位相崩壊・自己交差の完全検出 |

### 4.2 必須評価指標（精度 × 位相厳密性 × 性能 × 決定性）

1. **幾何精度**:
   - **Chamfer Distance ($L_1$ / $L_2$ CD)**: 予測メッシュ表面と正解メッシュ表面の双方向最近傍距離。
   - **F-score ($\tau = 0.5\%, 1.0\%$)** および **Hausdorff / 95% Hausdorff 距離**。
   - **Normal Consistency (NC)**: 最近傍点ペア間の法線内積絶対値平均。
   - **Edge Chamfer Distance (ECD) / Edge F-score (EF1)**: CAD 鋭利稜線（二面角 $> 30^\circ$ の辺）に限定した精度指標（DC/NDC/OffsetOPT/提案法の差を最も明瞭に可視化）。
2. **位相・厳密性監査（妥協禁止指標）**:
   - **自己交差三角形対数（Self-Intersections: SI）**: 厳密述語検査で **0** であること（`Krisite` 検査器で独立監査）。
   - **非多様体辺・非多様体頂点数**: **0** であること。
   - **水密性（Watertightness / 境界辺数）**: 閉曲面カテゴリで境界辺数 = **0**。
   - **退化三角形数（面積 0）**: 厳密整数判定で **0**。
   - **下流 CSG 直結試験**: 出力メッシュをそのまま `Krisite` / `EMBER++` の厳密ブール演算（$A \cup B$, $A \setminus B$）に投入し、修復処理ゼロで完走すること。
3. **計算効率・決定性**:
   - **Wall-clock 実行時間（s）** および **スループット（M pts/s）**（CPU 1T / マルチスレッド / CUDA GPU）。
   - **ピークメモリ（Host RSS / GPU VRAM）**。
   - **出力コンパクト性（三角形数・`Krisite`/メッシュ圧縮後のバイト数）**。
   - **決定性（SHA-256 ハッシュ一致）**: スレッド数変更（1T ≡ 8T）・CPU ≡ CUDA の再現性監査。

---

## 5. 主要参考文献一覧

- Kazhdan & Hoppe, *Screened Poisson Surface Reconstruction*, ACM TOG 2013.
- Ju et al., *Dual Contouring of Hermite Data*, SIGGRAPH 2002; Schaefer et al., *Manifold Dual Contouring*, ACM TOG 2007.
- Nan & Wonka, *PolyFit: Polygonal Surface Reconstruction from Point Clouds*, ICCV 2017.
- Bauchet & Lafarge, *Kinetic Shape Reconstruction*, ACM TOG 2020.
- Lin et al., *Surface Reconstruction from Point Clouds without Normals by Parametrizing the Gauss Formula (PGR)*, SIGGRAPH 2022.
- Hou et al., *Iterative Poisson Surface Reconstruction (iPSR) for Unoriented Points*, SIGGRAPH 2022.
- Portaneri et al., *Alpha Wrapping with an Offset*, SIGGRAPH 2022.
- Chen et al., *Neural Dual Contouring (NDC/UNDC)*, SIGGRAPH 2022.
- Xu et al., *Globally Consistent Normal Orientation for Point Clouds by Regularizing the Winding-Number Field (GCNO)*, SIGGRAPH 2023.
- Huang et al., *Neural Kernel Surface Reconstruction (NKSR)*, CVPR 2023.
- Maruani et al., *VoroMesh: Learning Watertight Surface Meshes with Voronoi Diagrams*, ICCV 2023; *PoNQ: A Neural QEM-Based Mesh Representation*, CVPR 2024.
- Lin, Shi, Liu, *Fast and Globally Consistent Normal Orientation based on the Winding Number Normal Consistency (WNNC)*, SIGGRAPH Asia 2024.
- Sellán et al., *Reach for the Arcs: Reconstructing Surfaces from SDFs via Tangent Points*, SIGGRAPH 2024.
- Liu et al., *Diffusing Winding Gradients (DWG): A Parallel and Scalable Method for 3D Reconstruction from Unoriented Point Clouds*, SIGGRAPH 2025.
- Lei, *OffsetOPT: Explicit Surface Reconstruction without Normals*, CVPR 2025.
- Wu, Xiao, Chen, *G3R: Surface Reconstruction from Unoriented Points via Green's 3rd Identity*, SIGGRAPH 2026.
- Feng, Gkioulekas, Crane, *Points as Tori: Fast Pointwise Signed Distance for Point Clouds*, SIGGRAPH 2026.
- Trettner, Nehring-Wirxel, Kobbelt, *EMBER: Exact Mesh Booleans via Efficient & Robust Local Arrangements*, SIGGRAPH 2022.
