// PointToMesh-study Phase 33/34 WebAssembly Worker
// Runs 100% locally off main thread (zero COOP/COEP required).
// Includes Phase 20-34 Deterministic Exact-SI=0 Surface Engine
// (Closed-form OD-GWN, 1D-ThinGuard Hybrid-HQEF, FairOD, BilateralFair-SI0, AdaptSubdiv-OD,
//  Winding-Safe HomotopyPeel-3D, CreaseSnap-QEF, Decimate-SI0, Edge-Canonical MeshUDF --udf,
//  Exact FixedInt PolyFit-Lite Non-Convex B-Rep)
// plus native .ply / .las (1.0-1.4 RGB) / .bin (KITTI LiDAR) / .xyz / .obj ingestion,
// Auto-SOR, Auto-Open, SensorLattice LiDAR, SI=0 spatial tiling, RGB transfer & binary .ply export.
const WASM_VER = 'p33';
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

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    const M = await getWasm();
    if (msg.type === 'init') {
      self.postMessage({ type: 'ready' });
      return;
    }

    if (msg.type === 'reconstruct') {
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

      // openMode: 0=off, 1=--open, 2=--auto-open
      // sorMode:  0=--no-sor, 1=--auto-sor, 2=--sor
      // fairMode: 0=fast, 1=Smooth FairOD, 2=Ultra Fine + CreaseSnap, 3=+ HomotopyPeel + Decimate-SI0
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

      const inCnt = M._p2m_get_in_pts_cnt();
      const inColCnt = M._p2m_get_in_cols_cnt();
      const vCnt = M._p2m_get_verts_cnt();
      const vcCnt = M._p2m_get_vcols_cnt();
      const tCnt = M._p2m_get_tris_cnt();
      const cCnt = M._p2m_get_creases_cnt();
      const objLen = M._p2m_get_obj_len();
      const plyLen = M._p2m_get_ply_len();

      const pts = new Float32Array(inCnt);
      if (inCnt > 0) pts.set(M.HEAPF32.subarray(M._p2m_get_in_pts_ptr() >> 2, (M._p2m_get_in_pts_ptr() >> 2) + inCnt));

      const ptCols = new Float32Array(inColCnt);
      if (inColCnt > 0) ptCols.set(M.HEAPF32.subarray(M._p2m_get_in_cols_ptr() >> 2, (M._p2m_get_in_cols_ptr() >> 2) + inColCnt));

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

      self.postMessage(
        {
          type: 'done',
          source: sourceName,
          num_pts: res.num_pts || Math.floor(inCnt / 3),
          has_rgb: !!res.has_rgb,
          pts,
          ptCols,
          verts,
          vcols,
          tris,
          creases,
          objBytes,
          plyBytes,
          run: res.run,
          audit: res.audit,
          wall_ms: res.wall_ms,
          audit_ms: res.audit_ms,
        },
        [pts.buffer, ptCols.buffer, verts.buffer, vcols.buffer, tris.buffer, creases.buffer, objBytes.buffer, plyBytes.buffer]
      );
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err && err.message ? err.message : String(err) });
  }
};
