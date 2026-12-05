/* Zyron Music: light two-layer splitter worker (vocals + music). Small enough for 4 GB phones. */
import * as ort from './vendor/ort/ort.webgpu.min.mjs';
import { separate, SR } from './spleeter-core.js';
ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1;
const OUT_SR = 32000, post = (type, d = {}) => self.postMessage({ type, ...d });
async function load(name) { const r = await fetch(new URL('./vendor/spleeter/' + name + '.onnx', import.meta.url)); if (!r.ok) throw new Error('Could not load the ' + name + ' model (' + r.status + ')'); return new Uint8Array(await r.arrayBuffer()); }
self.onmessage = async e => {
  try {
    const x = e.data.L;
    post('status', { text: 'Loading the light splitter…' });
    const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'basic', enableCpuMemArena: false, enableMemPattern: false, executionMode: 'sequential' };
    const sv = await ort.InferenceSession.create(await load('vocals'), opts), sm = await ort.InferenceSession.create(await load('music'), opts);
    post('backend', { ep: 'light' });
    const t0 = performance.now();
    const r = await separate(x, ort, sv, sm, (d, n) => { const el = (performance.now() - t0) / 1000; post('progress', { done: d, total: n, eta: Math.round(el / d * (n - d)), ep: 'light' }); });
    const outLen = Math.ceil(x.length * OUT_SR / SR), ratio = SR / OUT_SR, out = {};
    for (const k of ['vocals', 'music']) { const src = r[k], o = new Int16Array(outLen);
      for (let j = 0; j < outLen; j++) { const s = j * ratio, i = Math.floor(s), f = s - i, a = src[i] || 0, b = src[i + 1] || 0; o[j] = Math.max(-32768, Math.min(32767, Math.round((a + (b - a) * f) * 32767))); }
      out[k] = o; r[k] = null; }
    self.postMessage({ type: 'done', sr: OUT_SR, len: outLen, stems: out, kind: 'light', secs: Math.round((performance.now() - t0) / 1000), ep: 'light' }, [out.vocals.buffer, out.music.buffer]);
  } catch (err) { post('error', { text: String((err && err.message) || err) }); }
};
