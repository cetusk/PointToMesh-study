// PointToMesh-study WebAssembly Worker (runs 100% locally off main thread; zero COOP/COEP required)
const WASM_VER = 'p16';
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

// Deterministic xorshift32 + Box-Muller Gaussian noise (reproducible seed=42)
function makeRng(seed) {
  let s = seed >>> 0;
  return function nextU01() {
    s ^= s << 13; s >>>= 0;
    s ^= s >>> 17; s >>>= 0;
    s ^= s << 5; s >>>= 0;
    return (s + 1) / 4294967297;
  };
}

function addGaussianNoise(pts, noisePct) {
  if (!(noisePct > 0)) return pts;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < pts.length; i += 3) {
    const x = pts[i], y = pts[i + 1], z = pts[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
  const sigma = (noisePct / 100.0) * diag;
  const out = new Float32Array(pts.length);
  const rng = makeRng(42);
  let hasSpare = false, spare = 0;
  function gauss() {
    if (hasSpare) { hasSpare = false; return spare; }
    let u = rng(), v = rng();
    if (u < 1e-12) u = 1e-12;
    const r = Math.sqrt(-2.0 * Math.log(u));
    const th = 2.0 * Math.PI * v;
    spare = r * Math.sin(th);
    hasSpare = true;
    return r * Math.cos(th);
  }
  for (let i = 0; i < pts.length; i++) {
    out[i] = pts[i] + sigma * gauss();
  }
  return out;
}

function parsePlyBuffer(buf) {
  const u8 = new Uint8Array(buf);
  const marker = 'end_header';
  let headerEnd = -1;
  // Scan ASCII header safely
  const limit = Math.min(u8.length, 65536);
  let headerStr = '';
  for (let i = 0; i < limit; i++) {
    headerStr += String.fromCharCode(u8[i]);
    if (headerStr.endsWith(marker + '\n')) {
      headerEnd = i + 1;
      break;
    }
    if (headerStr.endsWith(marker + '\r\n')) {
      headerEnd = i + 1;
      break;
    }
  }
  if (headerEnd < 0) throw new Error('Invalid PLY header');

  let fmt = 'ascii';
  let nVerts = 0;
  let inVertex = false;
  const props = [];
  for (const rawLine of headerStr.split(/\r?\n/)) {
    const s = rawLine.trim();
    if (s.startsWith('format ')) fmt = s.split(/\s+/)[1];
    else if (s.startsWith('element vertex ')) { nVerts = parseInt(s.split(/\s+/)[2], 10); inVertex = true; }
    else if (s.startsWith('element ')) inVertex = false;
    else if (s.startsWith('property ') && inVertex) {
      const p = s.split(/\s+/);
      if (p[1] !== 'list') props.push({ type: p[1], name: p[2] });
    }
  }
  if (nVerts <= 0) return new Float32Array(0);

  if (fmt === 'ascii') {
    const xi = Math.max(0, props.findIndex(p => p.name === 'x'));
    const yi = Math.max(1, props.findIndex(p => p.name === 'y'));
    const zi = Math.max(2, props.findIndex(p => p.name === 'z'));
    const body = new TextDecoder('utf-8').decode(u8.subarray(headerEnd));
    const lines = body.split(/\r?\n/);
    const pts = new Float32Array(nVerts * 3);
    let k = 0;
    for (let i = 0; i < lines.length && k < nVerts; i++) {
      const s = lines[i].trim();
      if (!s) continue;
      const tok = s.split(/\s+/);
      if (tok.length >= 3) {
        pts[k * 3 + 0] = parseFloat(tok[xi]);
        pts[k * 3 + 1] = parseFloat(tok[yi]);
        pts[k * 3 + 2] = parseFloat(tok[zi]);
        k++;
      }
    }
    return k === nVerts ? pts : pts.subarray(0, k * 3);
  }

  const little = fmt.includes('little');
  const sizeMap = {
    char: 1, int8: 1, uchar: 1, uint8: 1,
    short: 2, int16: 2, ushort: 2, uint16: 2,
    int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4,
    double: 8, float64: 8,
  };
  let stride = 0, xOff = 0, yOff = 4, zOff = 8;
  let xType = 'float', yType = 'float', zType = 'float';
  for (const p of props) {
    const sz = sizeMap[p.type] || 4;
    if (p.name === 'x') { xOff = stride; xType = p.type; }
    else if (p.name === 'y') { yOff = stride; yType = p.type; }
    else if (p.name === 'z') { zOff = stride; zType = p.type; }
    stride += sz;
  }
  const dv = new DataView(buf, headerEnd);
  const pts = new Float32Array(nVerts * 3);
  const readVal = (off, t) => (t === 'double' || t === 'float64')
    ? dv.getFloat64(off, little)
    : dv.getFloat32(off, little);
  for (let i = 0; i < nVerts; i++) {
    const base = i * stride;
    pts[i * 3 + 0] = readVal(base + xOff, xType);
    pts[i * 3 + 1] = readVal(base + yOff, yType);
    pts[i * 3 + 2] = readVal(base + zOff, zType);
  }
  return pts;
}

function parsePointCloud(filename, buf) {
  const lower = (filename || '').toLowerCase();
  if (lower.endsWith('.ply')) return parsePlyBuffer(buf);
  const text = new TextDecoder('utf-8').decode(new Uint8Array(buf));
  const out = [];
  for (const raw of text.split(/\r?\n/)) {
    const s = raw.trim();
    if (!s || s.startsWith('#')) continue;
    let tok;
    if (s.startsWith('v ')) tok = s.split(/\s+/).slice(1, 4);
    else if (s.startsWith('vn ') || s.startsWith('vt ') || s.startsWith('f ')) continue;
    else tok = s.replace(/,/g, ' ').split(/\s+/).slice(0, 3);
    if (tok.length === 3) {
      const x = parseFloat(tok[0]), y = parseFloat(tok[1]), z = parseFloat(tok[2]);
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        out.push(x, y, z);
      }
    }
  }
  return new Float32Array(out);
}

function encodeBinaryPly(pts) {
  const n = Math.floor(pts.length / 3);
  const headerStr =
    'ply\n' +
    'format binary_little_endian 1.0\n' +
    `element vertex ${n}\n` +
    'property float x\n' +
    'property float y\n' +
    'property float z\n' +
    'end_header\n';
  const headerBytes = new TextEncoder().encode(headerStr);
  const payload = new Uint8Array(pts.buffer, pts.byteOffset, n * 12);
  const out = new Uint8Array(headerBytes.length + payload.length);
  out.set(headerBytes, 0);
  out.set(payload, headerBytes.length);
  return out;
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
      let basePts;
      let sourceName;
      if (msg.customBuffer && msg.customName) {
        basePts = parsePointCloud(msg.customName, msg.customBuffer);
        sourceName = msg.customName;
      } else if (msg.presetId) {
        sourceName = msg.presetId;
        if (!presetCache.has(msg.presetId)) {
          const resp = await fetch(`./presets/${msg.presetId}.ply`);
          if (!resp.ok) throw new Error(`Failed to fetch preset ${msg.presetId} (${resp.status})`);
          const ab = await resp.arrayBuffer();
          presetCache.set(msg.presetId, parsePlyBuffer(ab));
        }
        basePts = presetCache.get(msg.presetId);
      } else {
        throw new Error('No preset or custom file provided.');
      }

      const numPts = Math.floor(basePts.length / 3);
      if (numPts < 16) throw new Error('Point cloud must contain at least 16 valid XYZ points.');

      const pts = addGaussianNoise(basePts, msg.noisePct || 0.0);
      const plyBytes = encodeBinaryPly(pts);
      M.FS.writeFile('/in.ply', plyBytes);

      const ok = M._p2m_wasm_reconstruct(
        msg.resolution | 0,
        msg.openMode ? 1 : 0,
        msg.openMult || 3.0,
        msg.smoothOnly ? 1 : 0
      );
      const res = JSON.parse(M.UTF8ToString(M._p2m_get_json_ptr()));
      if (!ok || !res.ok) throw new Error(res.error || 'WASM reconstruction failed');

      const vCnt = M._p2m_get_verts_cnt();
      const tCnt = M._p2m_get_tris_cnt();
      const cCnt = M._p2m_get_creases_cnt();
      const objLen = M._p2m_get_obj_len();

      const verts = new Float32Array(vCnt);
      if (vCnt > 0) {
        const vp = M._p2m_get_verts_ptr() >> 2;
        verts.set(M.HEAPF32.subarray(vp, vp + vCnt));
      }
      const tris = new Uint32Array(tCnt);
      if (tCnt > 0) {
        const tp = M._p2m_get_tris_ptr() >> 2;
        tris.set(M.HEAPU32.subarray(tp, tp + tCnt));
      }
      const creases = new Float32Array(cCnt);
      if (cCnt > 0) {
        const cp = M._p2m_get_creases_ptr() >> 2;
        creases.set(M.HEAPF32.subarray(cp, cp + cCnt));
      }
      const objBytes = new Uint8Array(objLen);
      if (objLen > 0) {
        const op = M._p2m_get_obj_ptr();
        objBytes.set(M.HEAPU8.subarray(op, op + objLen));
      }

      // Copy pts before transfer so cached preset buffer stays intact
      const ptsCopy = new Float32Array(pts);

      self.postMessage(
        {
          type: 'done',
          source: sourceName,
          num_pts: numPts,
          pts: ptsCopy,
          verts,
          tris,
          creases,
          objBytes,
          run: res.run,
          audit: res.audit,
          wall_ms: res.wall_ms,
          audit_ms: res.audit_ms,
        },
        [ptsCopy.buffer, verts.buffer, tris.buffer, creases.buffer, objBytes.buffer]
      );
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err && err.message ? err.message : String(err) });
  }
};
