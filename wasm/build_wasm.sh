#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT/web/wasm}"
mkdir -p "$OUT_DIR"

em++ -O3 -std=c++20 -msimd128 -ffp-contract=off \
  -I"$ROOT/include" \
  "$ROOT/wasm/p2m_wasm.cpp" \
  -s MODULARIZE=1 \
  -s EXPORT_NAME="createP2mWasm" \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s INITIAL_MEMORY=67108864 \
  -s MAXIMUM_MEMORY=1073741824 \
  -s TOTAL_STACK=16777216 \
  -s FORCE_FILESYSTEM=1 \
  -s EXPORTED_FUNCTIONS='["_p2m_wasm_reconstruct","_p2m_wasm_reconstruct_ex","_p2m_wasm_reconstruct_v20","_p2m_viscous_init","_p2m_viscous_raycast","_p2m_viscous_stroke","_p2m_viscous_reset","_p2m_viscous_undo","_p2m_viscous_redo","_p2m_viscous_audit_export","_p2m_viscous_auto_plan","_p2m_viscous_auto_run","_p2m_get_json_ptr","_p2m_get_in_pts_ptr","_p2m_get_in_pts_cnt","_p2m_get_in_cols_ptr","_p2m_get_in_cols_cnt","_p2m_get_verts_ptr","_p2m_get_verts_cnt","_p2m_get_vcols_ptr","_p2m_get_vcols_cnt","_p2m_get_tris_ptr","_p2m_get_tris_cnt","_p2m_get_creases_ptr","_p2m_get_creases_cnt","_p2m_get_obj_ptr","_p2m_get_obj_len","_p2m_get_ply_ptr","_p2m_get_ply_len","_p2m_get_recipe_ptr","_p2m_get_recipe_len"]' \
  -s EXPORTED_RUNTIME_METHODS='["FS","UTF8ToString","HEAPU8","HEAPF32","HEAPU32"]' \
  -s ENVIRONMENT='web,worker,node' \
  -o "$OUT_DIR/p2m_wasm.js"

ls -lh "$OUT_DIR/p2m_wasm.js" "$OUT_DIR/p2m_wasm.wasm"
