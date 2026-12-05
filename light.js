/* Zyron Music: light splitter worker. 'duo' = vocals + music (bundled, ~40 MB). 'quad' = vocals, drums, bass, the rest
   (Spleeter 4-stem, ~80 MB, downloaded once and cached). Both fit 4 GB phones. */
import * as ort from './vendor/ort/ort.webgpu.min.mjs';
import { separate } from './spleeter-core.js';
ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1;
const CACHE = 'zyron-models-v1', post = (type, d = {}) => self.postMessage({ type, ...d });
async function fetchModel(url, label, part, parts) {
  let cache = null;
  try { cache = await caches.open(CACHE); const hit = await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer()); } catch (e) { cache = null; }
  const res = await fetch(url, { mode: 'cors' }); if (!res.ok) throw new Error(`Could not download the ${label} model (${res.status})`);
  const total = +res.headers.get('content-length') || 0, reader = res.body.getReader(); let chunks = [], got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; post('download', { got, total, part, parts, label }); }
  const blob = new Blob(chunks); chunks = null;
  if (cache) { try { await cache.put(url, new Response(blob)); } catch (e) { /* storage full: keep going */ } }
  return new Uint8Array(await blob.arrayBuffer());
}
self.onmessage = async e => {
  const { L: x, kind, quadBase } = e.data;
  try {
    const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'basic', enableCpuMemArena: false, enableMemPattern: false, executionMode: 'sequential' };
    const plan = kind === 'quad'
      ? [['vocals', quadBase + 'vocals.fp16.onnx'], ['drums', quadBase + 'drums.fp16.onnx'], ['bass', quadBase + 'bass.fp16.onnx'], ['rest', quadBase + 'other.fp16.onnx']]
      : [['vocals', new URL('./vendor/spleeter/vocals.onnx', import.meta.url).href], ['music', new URL('./vendor/spleeter/music.onnx', import.meta.url).href]];
    const sessions = {};
    for (let i = 0; i < plan.length; i++) {
      const [name, url] = plan[i];
      post('status', { text: `Loading the ${name === 'rest' ? 'other' : name} model…` });
      sessions[name] = await ort.InferenceSession.create(await fetchModel(url, name, i + 1, plan.length), opts);
    }
    post('backend', { ep: 'light' });
    const t0 = performance.now();
    const r = await separate(x, ort, sessions, { outSr: 32000, highFill: kind === 'quad' ? 'average' : 'music' },
      (d, n) => { const el = (performance.now() - t0) / 1000; post('progress', { done: d, total: n, eta: Math.round(el / d * (n - d)), ep: 'light' }); });
    self.postMessage({ type: 'done', sr: 32000, len: r.len, stems: r.data, kind, secs: Math.round((performance.now() - t0) / 1000), ep: 'light' }, Object.values(r.data).map(a => a.buffer));
  } catch (err) { post('error', { text: String((err && err.message) || err) }); }
};
