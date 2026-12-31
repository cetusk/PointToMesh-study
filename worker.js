// PointToMesh-study Phase 50 WebAssembly Worker (WASM v50)
// Runs 100% locally off main thread (zero COOP/COEP required).
// Includes Phase 50 SV-VER++ (0.93s Sub-Second Parallel Pipeline, Analytic CSG 0.66% Sliv, Mayer-Vietoris 10/10 Exact Topo, NMV=0 Pinch Resolve, Lean 4 Kernel) +
// Interactive Viscous Envelope & Macro Paste-Sculpting Studio (Coat / Add / Smooth / Thin / Peel).
const WASM_VER = 'p50';
importScripts('./wasm/p2m_wasm.js?v=' + WASM_VER);

let wasmReady = null;
const presetCache = new Map();

function getWasm() {
  if (!wasmReady) {
    wasmReady = createP2mWasm({
      locateFile: (path) => './wasm/' + path + '?v=' + WASM_VER,
    });
  }
  return wasmReady;
}

function detectFormat(filename) {
  const lower = (filename || '').toLowerCase();
  if (lower.endsWith('.las')) return { code: 1, path: '/in.las' };
  if (lower.endsWith('.bin')) return { code: 3, path: '/in.bin' };
  if (lower.endsWith('.xyz') || lower.endsWith('.txt') || lower.endsWith('.pts')) return { code: 2, path: '/in.xyz' };
  if (lower.endsWith('.obj')) return { code: 4, path: '/in.obj' };
  return { code: 0, path: '/in.ply' };
}

async function loadInputToFS(M, msg) {
  let rawBytes;
  let sourceName;
  let fmt;
  if (msg.customBuffer && msg.customName) {
    rawBytes = new Uint8Array(msg.customBuffer);
    sourceName = msg.customName;
    fmt = detectFormat(msg.customName);
  } else if (msg.presetId) {
    const ext = msg.presetExt || 'ply';
    const fname = `${msg.presetId}.${ext}`;
    sourceName = fname;
    fmt = detectFormat(fname);
    if (!presetCache.has(fname)) {
      const resp = await fetch(`./presets/${fname}?v=${WASM_VER}`);
      if (!resp.ok) throw new Error(`Failed to fetch preset ${fname} (${resp.status})`);
      const ab = await resp.arrayBuffer();
      presetCache.set(fname, new Uint8Array(ab));
    }
    rawBytes = presetCache.get(fname);
  } else {
    throw new Error('No preset or custom file provided.');
  }
  M.FS.writeFile(fmt.path, rawBytes);
  return { sourceName, fmt };
}

function postMeshPayload(M, res, typeName, sourceName, includePoints) {
  const vCnt = M._p2m_get_verts_cnt();
  const vcCnt = M._p2m_get_vcols_cnt();
  const tCnt = M._p2m_get_tris_cnt();
  const cCnt = M._p2m_get_creases_cnt();
  const objLen = M._p2m_get_obj_len();
  const plyLen = M._p2m_get_ply_len();
  const recLen = M._p2m_get_recipe_len ? M._p2m_get_recipe_len() : 0;

  const verts = new Float32Array(vCnt);
  if (vCnt > 0) verts.set(M.HEAPF32.subarray(M._p2m_get_verts_ptr() >> 2, (M._p2m_get_verts_ptr() >> 2) + vCnt));

  const vcols = new Float32Array(vcCnt);
  if (vcCnt > 0) vcols.set(M.HEAPF32.subarray(M._p2m_get_vcols_ptr() >> 2, (M._p2m_get_vcols_ptr() >> 2) + vcCnt));

  const tris = new Uint32Array(tCnt);
  if (tCnt > 0) tris.set(M.HEAPU32.subarray(M._p2m_get_tris_ptr() >> 2, (M._p2m_get_tris_ptr() >> 2) + tCnt));

  const creases = new Float32Array(cCnt);
  if (cCnt > 0) creases.set(M.HEAPF32.subarray(M._p2m_get_creases_ptr() >> 2, (M._p2m_get_creases_ptr() >> 2) + cCnt));

  const objBytes = new Uint8Array(objLen);
  if (objLen > 0) objBytes.set(M.HEAPU8.subarray(M._p2m_get_obj_ptr(), M._p2m_get_obj_ptr() + objLen));

  const plyBytes = new Uint8Array(plyLen);
  if (plyLen > 0) plyBytes.set(M.HEAPU8.subarray(M._p2m_get_ply_ptr(), M._p2m_get_ply_ptr() + plyLen));

  const recipeBytes = new Uint8Array(recLen);
  if (recLen > 0) recipeBytes.set(M.HEAPU8.subarray(M._p2m_get_recipe_ptr(), M._p2m_get_recipe_ptr() + recLen));

  const transfers = [verts.buffer, vcols.buffer, tris.buffer, creases.buffer, objBytes.buffer, plyBytes.buffer, recipeBytes.buffer];
  const payload = {
    type: typeName,
    source: sourceName,
    viscous: !!res.viscous,
    audited: res.audited !== false,
    num_pts: res.num_pts || 0,
    has_rgb: !!res.has_rgb,
    strokes: res.strokes || 0,
    can_undo: !!res.can_undo,
    can_redo: !!res.can_redo,
    tf: res.tf || null,
    verts,
    vcols,
    tris,
    creases,
    objBytes,
    plyBytes,
    recipeBytes,
    run: res.run,
    audit: res.audit,
    wall_ms: res.wall_ms,
    edit_ms: res.edit_ms || 0,
    extract_ms: res.extract_ms || 0,
    audit_ms: res.audit_ms || 0,
  };

  if (includePoints) {
    const inCnt = M._p2m_get_in_pts_cnt();
    const inColCnt = M._p2m_get_in_cols_cnt();
    const pts = new Float32Array(inCnt);
    if (inCnt > 0) pts.set(M.HEAPF32.subarray(M._p2m_get_in_pts_ptr() >> 2, (M._p2m_get_in_pts_ptr() >> 2) + inCnt));
    const ptCols = new Float32Array(inColCnt);
    if (inColCnt > 0) ptCols.set(M.HEAPF32.subarray(M._p2m_get_in_cols_ptr() >> 2, (M._p2m_get_in_cols_ptr() >> 2) + inColCnt));
    payload.pts = pts;
    payload.ptCols = ptCols;
    payload.num_pts = res.num_pts || Math.floor(inCnt / 3);
    transfers.push(pts.buffer, ptCols.buffer);
  }

  self.postMessage(payload, transfers);
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    const M = await getWasm();
    if (msg.type === 'init') {
      self.postMessage({ type: 'ready' });
      return;
    }

    if (msg.type === 'reconstruct') {
      const { sourceName, fmt } = await loadInputToFS(M, msg);
      const ok = M._p2m_wasm_reconstruct_v20(
        msg.resolution | 0,
        msg.openMode | 0,
        msg.openMult || 3.0,
        msg.smoothOnly ? 1 : 0,
        (msg.sorMode !== undefined ? msg.sorMode : 1) | 0,
        fmt.code | 0,
        (msg.tileGrid || 0) | 0,
        msg.noisePct || 0.0,
        (msg.fairMode !== undefined ? msg.fairMode : 1) | 0
      );
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (!ok || !res.ok) throw new Error(res.error || 'WASM reconstruction failed');
      postMeshPayload(M, res, 'done', sourceName, true);
      return;
    }

    // ---- Phase 37: Interactive Viscous Envelope & Paste-Sculpting Commands ----
    if (msg.type === 'viscous_init') {
      const { sourceName, fmt } = await loadInputToFS(M, msg);
      const ok = M._p2m_viscous_init(
        (msg.resolution || 44) | 0,
        msg.viscosity !== undefined ? msg.viscosity : 0.45,
        msg.blankCanvas ? 1 : 0,
        msg.openSheet ? 1 : 0,
        fmt.code | 0,
        msg.noisePct || 0.0
      );
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (!ok || !res.ok) throw new Error(res.error || 'Viscous initialization failed');
      postMeshPayload(M, res, 'viscous_ready', sourceName, true);
      return;
    }

    if (msg.type === 'viscous_raycast') {
      M._p2m_viscous_raycast(
        msg.ox, msg.oy, msg.oz,
        msg.dx, msg.dy, msg.dz,
        msg.preferEnv ? 1 : 0
      );
      const hit = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      self.postMessage({ type: 'viscous_hit', seq: msg.seq | 0, hit });
      return;
    }

    if (msg.type === 'viscous_stroke') {
      const ok = M._p2m_viscous_stroke(
        msg.op | 0,
        msg.wx, msg.wy, msg.wz,
        msg.radius || 0.16,
        msg.strength || 0.65,
        msg.viscosity !== undefined ? msg.viscosity : 0.50,
        msg.runAudit ? 1 : 0
      );
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (!ok || !res.ok) throw new Error(res.error || 'Viscous brush stroke failed');
      postMeshPayload(M, res, 'viscous_frame', msg.source || 'viscous', false);
      return;
    }

    if (msg.type === 'viscous_reset') {
      const ok = M._p2m_viscous_reset(
        msg.viscosity !== undefined ? msg.viscosity : 0.45,
        msg.blankCanvas ? 1 : 0
      );
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (!ok || !res.ok) throw new Error(res.error || 'Viscous reset failed');
      postMeshPayload(M, res, 'viscous_frame', msg.source || 'viscous', false);
      return;
    }

    if (msg.type === 'viscous_undo') {
      const ok = M._p2m_viscous_undo();
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (ok && res.ok) postMeshPayload(M, res, 'viscous_frame', msg.source || 'viscous', false);
      return;
    }

    if (msg.type === 'viscous_redo') {
      const ok = M._p2m_viscous_redo();
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (ok && res.ok) postMeshPayload(M, res, 'viscous_frame', msg.source || 'viscous', false);
      return;
    }

    if (msg.type === 'viscous_audit') {
      const ok = M._p2m_viscous_audit_export();
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (ok && res.ok) postMeshPayload(M, res, 'viscous_frame', msg.source || 'viscous', false);
      return;
    }

    if (msg.type === 'viscous_auto_plan') {
      const ok = M._p2m_viscous_auto_plan(msg.fromBlank ? 1 : 0);
      const plan = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (!ok || !plan.ok) throw new Error(plan.error || 'Auto-paint planning failed');
      self.postMessage({ type: 'viscous_plan', plan });
      return;
    }

    if (msg.type === 'viscous_auto_run') {
      const ok = M._p2m_viscous_auto_run(msg.fromBlank ? 1 : 0);
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (!ok || !res.ok) throw new Error(res.error || 'Auto-paint execution failed');
      postMeshPayload(M, res, 'viscous_frame', msg.source || 'viscous', false);
      return;
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err && err.message ? err.message : String(err) });
  }
};
