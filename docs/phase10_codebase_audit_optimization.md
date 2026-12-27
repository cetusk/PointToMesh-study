# Phase 10 全体監査・バグ修正・重複削減・高速化レポート

Phase 1〜9 で急速に拡張した全 13 ヘッダ・全 7 ソース・`CMakeLists.txt` を対象に、静的コード監査・潜在バグ修正・重複コード削除・CPU/GPU 全体最適化を実施し、Google Colab Tesla T4 上で全 5 ターゲットの警告ゼロビルドと統合リグレッション検証を完了した。

---

## 1. 発見・修正した不具合・潜在バグ・不足箇所

### 1.1 クラッシュ・未定義動作（Critical）
1. **極小点群（`< 12` 点）での OOB セグフォ**（[`src/p2m_sota_runner.cpp`](../src/p2m_sota_runner.cpp), [`src/p2m_phase2_bench.cpp`](../src/p2m_phase2_bench.cpp), [`src/p2m_phase3_bench.cpp`](../src/p2m_phase3_bench.cpp)）：
   - 粗 RG ループが全階層スキップされると `prev_sn` / `prev_f2s` が空のまま参照されていた → 空チェック＋重心放射法線フォールバックを追加。
2. **空点群（`N == 0`）・`iters <= 0` での OOB / NULL 参照**（[`include/p2m/harmonic_dwg.hpp`](../include/p2m/harmonic_dwg.hpp), [`src/harmonic_dwg_cuda.cu`](../src/harmonic_dwg_cuda.cu)）：
   - `run_dwg_jacobi_cpu` / `solve_harmonic_dwg_cpu` / `CudaTreecodeContext` / 全 CUDA エントリポイントに `N == 0 || tree.nodes.empty() || iters <= 0` ガードを追加。
3. **`p2m_phase3_bench.cpp` の `use_pca_lock && N > 25000` 空法線バグ**：
   - どちらの分岐も通らず `res.normals` が空のまま CUDA へ渡されていた不具合を修正。
4. **八分木 `max_depth` 上限未制限による負ビットシフト UB ＆ 固定スタック `[96]` 溢れ**（[`include/p2m/morton_treecode.hpp`](../include/p2m/morton_treecode.hpp), [`src/harmonic_dwg_cuda.cu`](../src/harmonic_dwg_cuda.cu)）：
   - `max_depth = std::clamp(depth_cap, 1, 13)` に固定（最悪スタック深さ $7D+1 \le 92 < 96$ を構造保証）し、CUDA スタック push にも `top < 96` ガードを追加。
5. **SM 7.5（Tesla T4）ITS 下での `__activemask()` 潜在ハザード ＆ `tf` 未クランプ変換**（[`src/harmonic_dwg_cuda.cu`](../src/harmonic_dwg_cuda.cu)）：
   - `kernel_detect_brick_edges` の `__activemask()` を明示的 `__syncwarp(0xffffffffu)` へ置換、`tf` を `[0, 1]` クランプ、`lookup_brick_corner` と `max_tris` を `int64_t` 演算化。
6. **順序依存の非結合 CSG 畳み込み**（[`include/p2m/harmonic_dwg.hpp`](../include/p2m/harmonic_dwg.hpp), [`include/p2m/analytic_csg.hpp`](../include/p2m/analytic_csg.hpp)）：
   - `VoronoiHalfspaceOracle::is_inside` と `AnalyticPrimitiveVHO::sdf` が最近接面 `faces[0]` のみとの凹凸比較で左結合していた問題を、**対称な凹連結成分グルーピング（凹群内は OR/`min`、群間は AND/`max`）** へ刷新し、3 面交差の順序依存性を解消。
7. **不正 OBJ インデックス・`NaN`/`Inf`・`binary_big_endian` PLY・`int64_t` 量子化溢れ**（[`src/p2m_audit_obj.cpp`](../src/p2m_audit_obj.cpp), [`include/p2m/topology_audit.hpp`](../include/p2m/topology_audit.hpp), [`include/p2m/io_pointcloud.hpp`](../include/p2m/io_pointcloud.hpp), [`include/p2m/mesh.hpp`](../include/p2m/mesh.hpp)）：
   - 不正頂点番号の境界検査、`NaN`/`Inf` の読込時フィルタリング、`binary_big_endian` / `property list` の明示的拒否、量子化座標の安全クランプを追加。
8. **`std::optional` 未検証逆参照・未閉鎖キャップポリゴン・四面体鞍点 2 三角形向き不一致**（[`include/p2m/exact_plane.hpp`](../include/p2m/exact_plane.hpp), [`include/p2m/octbsp_contouring.hpp`](../include/p2m/octbsp_contouring.hpp), [`include/p2m/mc_baseline.hpp`](../include/p2m/mc_baseline.hpp)）：
   - `*intersect3` / `*intersect2d` に存在確認を追加、`assemble_cap` で閉ループ未達時は `std::nullopt` を返却、`ni == 2` 四角形の 2 枚目三角形の巻き方向を 1 枚目に完全連動。
9. **その他修正**：
   - `coplanar_tri_overlap_exact`（[`include/p2m/topology_audit.hpp`](../include/p2m/topology_audit.hpp)）の片側のみ辺中点検査による偽陰性を対称検査へ修正。
   - `extract_analytic_csg_mesh`（[`include/p2m/analytic_csg.hpp`](../include/p2m/analytic_csg.hpp)）で欠落していた `bo.domain_half = B` 設定と `od_gvals` サイズ検証を追加。
   - `CudaTreecodeContext` 全体に RAII デバイスバッファ `CudaBuf<T>` を導入し例外・早期リターン時の GPU メモリリークをゼロ化、`run_dwg_jacobi` に外向き反転チェックと最終モーメント更新を統一、`kernel_knn_pca_area_fp32` の面積近傍数を CPU と同じ 8 非自己近傍（`ka = min(cnt, 9)`）に統一。
   - `open_surface.hpp` の LiDAR リング検出を両回転方向対応（`std::abs(da) > PI`）化し、未参照頂点のコンパクションを追加。
   - `p2m_sota_runner.cpp` に CLI 引数検証（`--ply`/`--out`/`--res`/`--disk-alpha`/未知フラグ・出力ファイル書込確認）と未使用変数警告の解消を実施。

---

## 2. 重複コード・死コード削減

- **3×3 対称 Jacobi 固有値ソルバの 6 重重複を 1 箇所へ統合**：[`include/p2m/exact_plane.hpp`](../include/p2m/exact_plane.hpp) に `p2m::jacobi_sym_3x3` / `p2m::smallest_eigenvector_3x3` を集約し、`dc_baseline.hpp`・`harmonic_dwg.hpp`（4 箇所）・`analytic_csg.hpp` の重複実装を削除。
- **旧 `collapse_coplanar_brep_mesh`（221 行）および未使用関数を削除**：`octbsp_contouring.hpp` から旧ループ縮約・死ループ `(void)n_s;`・未使用 `InternalFaceKey` / `param_along_segment` を削除、`exact_plane.hpp` の `plane_from_triangle`、`mesh.hpp` の `add_convex_polygon` を削除。
- **CUDA ボイラープレート ~180 行を削減**：`eval_od_gwn_grid_cuda` / `eval_od_gwn_points_cuda` / `bisect_od_gwn_edges_cuda` を `CudaTreecodeContext` の薄ラッパへ統合。
- **`CMakeLists.txt` の CUDA 3 重コンパイルを解消**：共有静的ライブラリ `p2m_cuda` として 1 回のみビルドする構成へ変更。

---

## 3. 実施した CPU / GPU 全体最適化

1. **`audit_mesh_exact` のハッシュレス＋OpenMP 並列化**（[`include/p2m/topology_audit.hpp`](../include/p2m/topology_audit.hpp)）：
   - 2 つの巨大 `std::unordered_map` を平坦ソート半辺配列へ置換、160 MB 級 `std::unordered_set<uint64_t> tested` を **カノニカル最小共有セル判定＋OpenMP 並列** へ置換 → **252 万 7,092 三角形の厳密 `orient3d_exact` 全数監査を実現**。
2. **`eval_treecode_od_fp32` のレジスタ負荷削減＆テンプレート特殊化**（[`src/harmonic_dwg_cuda.cu`](../src/harmonic_dwg_cuda.cu)）：
   - 128B `OctNodeF` の値コピーを参照参照（`const OctNodeF&`）へ変更＋`template<bool HasCurv>` 特殊化。`Armadillo_1M` の `fine` 評価が **`248.9 ms → 180.8 ms`（1.38× 高速化）**、`N=512` では **`644.8 ms → 559.3 ms`**。
3. **`MortonTreecode::build` の OpenMP＋8-bit LSD Radix Sort**（[`include/p2m/morton_treecode.hpp`](../include/p2m/morton_treecode.hpp)）：
   - 100 万点の八分木構築を **`189 ms → 150–167 ms`** へ短縮。
4. **`build_tangent_patches` の平坦配列リマップ**（[`include/p2m/harmonic_dwg.hpp`](../include/p2m/harmonic_dwg.hpp)）：
   - `root_to_pid` ハッシュを `std::vector<int32_t>` へ置換（`patch`: `473 ms → 433 ms`）。
5. **`collapse_coplanar_halfedge_mesh` の高速化＆共面対角辺フリップ追加**（[`include/p2m/octbsp_contouring.hpp`](../include/p2m/octbsp_contouring.hpp)）：
   - スクラッチ `nu_buf`/`nv_buf` ホイスト＋死三角形プルーニング＋決定論タイブレーク＋`flip_coplanar_diagonals`。
6. **`gpu_ctx` の密格子・辺二分探索共有＋バイナリ PLY 一括読込＋`analytic_csg.hpp` OpenMP 並列化**。

---

## 4. 統合検証結果（Google Colab Tesla T4 / `-Wall -Wextra -Wpedantic` 警告ゼロ）

- **ビルド**：全 5 実行ファイル＋`libp2m_cuda.a` が **エラー 0・警告 0**。
- **Test 1（境界条件・クラッシュ耐性）**：全 7/7 PASS（不正 CLI 4 種、8 点極小 PLY、`NaN`/`Inf` 混入 PLY、不正インデックス OBJ）。
- **Test 2（Phase 1 厳密 `OctBSP` 回帰 `res=16`）**：全 8/8 形状で `SI=0, BndE=0, Deg=0` 維持。
- **Test 3（CAD・`Weingarten-CSG` 回帰）**：
  - 混在 4 形状（`csg_cylinder`, `genus1_ring`, `drilled_cube`, `sphere_cut_cube`）すべて **`SI=0, BE=0, NME=0, NMV=0, Deg=0, WT=True`**、厳密 Euler 標数（`Chi=2 / 0 / 0 / 2`）を維持。
  - `cad_rotated_cube`: `544.4 ms, 34 tris, SI=0, NME=0, Chi=2, CD=2.463`。
  - *正直な残存課題*：`cad_l_bracket`（0.5 幅ノッチ）では `552.5 ms, CD=2.083, F1@0.5%=99.18%, SI=0, BE=0, Deg=0` へ大幅改善したものの、ロック／非ロックセル境界パディング由来の `NME=1` が 1 辺残る（安全監査ゲートが自動保護）。
- **Test 4（100 万点 `Armadillo_1M`・最適化前後比較＋253 万三角形厳密監査）**：

| 解像度（1,000,000 無向点） | Phase 9 総時間 | **Phase 10 総時間** | 三角形数 | **厳密 `audit_mesh_exact`（`SI/BE/NME/NMV/Deg/Chi/WT`）** | CD ($\times 10^{-3}$) | F1@0.5% | NC |
|---|---:|---:|---:|:---:|---:|---:|---:|
| **`N = 128`** | 1,399.1 ms | **1,281.6 ms (1.28 s)** | 154,168 | **`0 / 0 / 0 / 0 / 0 / Chi=2 / YES`** | 1.380 | **100.00%** | 0.9651 |
| **`N = 256`** | 1,790.3 ms | **1,657.6 ms (1.66 s)** | 628,140 | **`0 / 0 / 0 / 0 / 0 / Chi=2 / YES`** | **1.348** | **100.00%** | 0.9782 |
| **`N = 512`** | 3,206.4 ms | **2,841.3 ms (2.84 s)** | **2,527,092** | **`0 / 0 / 0 / 0 / 0 / Chi=2 / YES`（初全数監査達成！）** | **1.349** | **100.00%** | **0.9842** |
