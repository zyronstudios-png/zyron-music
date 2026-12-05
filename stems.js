/* Zyron Music: on-device stem separation worker (HTDemucs 6-stem, ONNX Runtime Web).
   Input: stereo 44.1 kHz mix. Output: mono 32 kHz Int16 stems for vocals, drums, bass, piano, guitar.
   The model graph takes "mix" (1, 2, 343980) and returns "stems" (1, 6, 2, 343980). */
import * as ort from './vendor/ort/ort.webgpu.min.mjs';

const SR = 44100, N = 343980, OVER = N >> 2, STRIDE = N - OVER, OUT_SR = 32000;
const SOURCES = ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano'];
const KEEP = ['vocals', 'drums', 'bass', 'piano', 'guitar', 'other']; // 'other' is saved as the 'rest' layer
const MODEL_CACHE = 'zyron-models-v1';

ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;

const post = (type, data = {}) => self.postMessage({ type, ...data });

async function getModel(url) {
  let cache = null;
  try { cache = await caches.open(MODEL_CACHE); const hit = await cache.match(url); if (hit) { post('status', { text: 'Loading the stem model…' }); return new Uint8Array(await hit.arrayBuffer()); } } catch (e) { cache = null; }
  post('status', { text: 'Downloading the stem model (one time)…' });
  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error('Model download failed (' + res.status + ')');
  const total = +res.headers.get('content-length') || 0, reader = res.body.getReader(); let parts = [], got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; post('download', { got, total }); }
  // a Blob can live on disk, so the download is not held in memory twice
  const blob = new Blob(parts, { type: 'application/octet-stream' }); parts = null;
  if (cache) { try { await cache.put(url, new Response(blob)); } catch (e) { /* storage full: keep going without caching */ } }
  return new Uint8Array(await blob.arrayBuffer());
}

async function makeSession(bytes, gpu, low) {
  const tries = [];
  if (gpu && !low && self.navigator && navigator.gpu) tries.push('webgpu');
  tries.push('wasm');
  let lastErr = null;
  for (const ep of tries) {
    try {
      post('status', { text: ep === 'webgpu' ? 'Starting the graphics chip…' : low ? 'Starting the processor (low-memory mode)…' : 'Starting the processor…' });
      // low-memory mode: no memory arena or pre-planned buffers, lighter graph rewrites, one step at a time
      const opts = low ? { executionProviders: [ep], graphOptimizationLevel: 'basic', enableCpuMemArena: false, enableMemPattern: false, executionMode: 'sequential' }
                       : { executionProviders: [ep], graphOptimizationLevel: 'all' };
      const s = await ort.InferenceSession.create(bytes, opts);
      if (ep === 'webgpu') { // one warm-up run proves the graphics chip can actually run this model
        const z = new ort.Tensor('float32', new Float32Array(2 * N), [1, 2, N]);
        const r = await s.run({ mix: z }); r.stems.dispose && r.stems.dispose();
      }
      return { s, ep };
    } catch (e) { lastErr = e; }
  }
  throw lastErr || new Error('No backend could run the model');
}

self.onmessage = async e => {
  const { L, url, gpu, low } = e.data, R = e.data.R || L; // mono input: same samples on both channels
  // one thread keeps WebAssembly memory unshared, so it can grow gradually instead of reserving a huge block
  ort.env.wasm.numThreads = low ? 1 : (self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1);
  try {
    let bytes = await getModel(url);
    const { s, ep } = await makeSession(bytes, gpu, low);
    bytes = null; // the session keeps its own copy
    post('backend', { ep });
    const total = L.length, nChunks = Math.max(1, Math.ceil(total / STRIDE));
    const win = new Float32Array(N); for (let i = 0; i < OVER; i++) { win[i] = i / OVER; win[N - 1 - i] = i / OVER; } for (let i = OVER; i < N - OVER; i++) win[i] = 1;
    // rolling overlap-add buffers (mono) per kept stem, length N
    const acc = {}, wsum = new Float32Array(N); KEEP.forEach(k => acc[k] = new Float32Array(N));
    const outLen = Math.ceil(total * OUT_SR / SR), out = {}; KEEP.forEach(k => out[k] = new Int16Array(outLen));
    let outPos = 0; // next output sample index to write
    const ratio = SR / OUT_SR;
    const input = new Float32Array(2 * N);
    const t0 = performance.now();
    let base = 0; // absolute sample index of acc[0]
    const flush = upto => { // finalise samples [base, upto) and resample into out
      for (; outPos < outLen; outPos++) {
        const src = outPos * ratio, i0 = Math.floor(src);
        if (i0 + 1 >= upto && upto < total) break;
        const f = src - i0, a = i0 - base, b = Math.min(a + 1, N - 1);
        for (const k of KEEP) {
          const w0 = wsum[a] || 1, w1 = wsum[b] || 1;
          const v = (acc[k][a] / w0) * (1 - f) + (acc[k][b] / w1) * f;
          out[k][outPos] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
        }
      }
    };
    for (let c = 0; c < nChunks; c++) {
      const start = c * STRIDE, end = Math.min(start + N, total), len = end - start;
      // shift rolling buffers so acc[0] === start
      const shift = start - base;
      if (shift > 0) {
        flush(start);
        for (const k of KEEP) { acc[k].copyWithin(0, shift); acc[k].fill(0, N - shift); }
        wsum.copyWithin(0, shift); wsum.fill(0, N - shift); base = start;
      }
      input.fill(0); input.set(L.subarray(start, end), 0); input.set(R.subarray(start, end), N);
      const res = await s.run({ mix: new ort.Tensor('float32', input, [1, 2, N]) });
      const st = res.stems.data; // (1, 6, 2, N)
      for (const k of KEEP) {
        const si = SOURCES.indexOf(k), oL = (si * 2) * N, oR = (si * 2 + 1) * N, a = acc[k];
        for (let i = 0; i < len; i++) a[i] += 0.5 * (st[oL + i] + st[oR + i]) * win[i];
      }
      for (let i = 0; i < len; i++) wsum[i] += win[i];
      res.stems.dispose && res.stems.dispose();
      const el = (performance.now() - t0) / 1000, per = el / (c + 1);
      post('progress', { done: c + 1, total: nChunks, eta: Math.round(per * (nChunks - c - 1)), ep });
    }
    flush(total);
    out.rest = out.other; delete out.other;
    self.postMessage({ type: 'done', sr: OUT_SR, len: outLen, stems: out, secs: Math.round((performance.now() - t0) / 1000), ep }, Object.values(out).map(a => a.buffer));
  } catch (err) {
    post('error', { text: String((err && err.message) || err) });
  }
};
