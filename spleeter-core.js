/* Zyron Music: light two-layer splitter (Deezer Spleeter 2-stem U-Nets, ONNX export from sherpa-onnx).
   Works in 512-frame blocks so memory stays small enough for 4 GB phones.
   STFT: 4096-point periodic Hann window, hop 1024, no centring. The model sees magnitudes of the first 1024 bins
   and returns its magnitude estimate; we turn the two estimates into soft masks (Wiener-style, power 2). */
export const SR = 44100;
const N = 4096, H = 1024, F = 1024, T = 512, NB = N / 2 + 1, EPS = 1e-10;

const win = new Float32Array(N); for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);
const syn = new Float32Array(N); for (let i = 0; i < N; i++) syn[i] = win[i] / 1.5; // hann^2 summed at 75 % overlap = 1.5
const rev = new Uint32Array(N); { const bits = Math.log2(N); for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; } }
const cosT = new Float64Array(N / 2), sinT = new Float64Array(N / 2); for (let i = 0; i < N / 2; i++) { cosT[i] = Math.cos(-2 * Math.PI * i / N); sinT[i] = Math.sin(-2 * Math.PI * i / N); }
function fft(re, im) { // in place, size N
  for (let i = 0; i < N; i++) { const j = rev[i]; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= N; len <<= 1) { const h = len >> 1, step = N / len;
    for (let i = 0; i < N; i += len) for (let k = 0; k < h; k++) { const a = i + k, b = a + h, wr = cosT[k * step], wi = sinT[k * step];
      const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr; re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti; } }
}

/* x: mono Float32Array at 44.1 kHz. vocals/music: ONNX sessions. Returns { vocals, music } Float32Arrays, same length as x. */
export async function separate(x, ort, vocals, music, onProgress) {
  const len = x.length, P = N - H; // lead-in so every real sample gets full window overlap
  const nF = Math.ceil((len + P) / H) + 1, nBlocks = Math.ceil(nF / T);
  const outV = new Float32Array(len), outM = new Float32Array(len);
  const XR = new Float32Array(T * NB), XI = new Float32Array(T * NB), mag = new Float32Array(2 * T * F);
  const re = new Float32Array(N), im = new Float32Array(N);
  const sample = i => { const j = i - P; return j >= 0 && j < len ? x[j] : 0; };
  for (let b = 0; b < nBlocks; b++) {
    const f0 = b * T, nf = Math.min(T, nF - f0);
    mag.fill(0);
    for (let t = 0; t < nf; t++) {
      const o = (f0 + t) * H;
      for (let i = 0; i < N; i++) { re[i] = sample(o + i) * win[i]; im[i] = 0; }
      fft(re, im);
      const base = t * NB; for (let k = 0; k < NB; k++) { XR[base + k] = re[k]; XI[base + k] = im[k]; }
      for (let k = 0; k < F; k++) { const m = Math.hypot(re[k], im[k]); mag[t * F + k] = m; mag[T * F + t * F + k] = m; }
    }
    const inp = new ort.Tensor('float32', mag, [2, 1, T, F]);
    const yv = (await vocals.run({ x: inp })).y, ya = (await music.run({ x: inp })).y;
    const v = yv.data, a = ya.data;
    for (let t = 0; t < nf; t++) {
      const base = t * NB, o = (f0 + t) * H - P;
      for (const [isV, out] of [[true, outV], [false, outM]]) {
        for (let k = 0; k < NB; k++) {
          let m;
          if (k < F) { const vv = 0.5 * (v[t * F + k] + v[T * F + t * F + k]), aa = 0.5 * (a[t * F + k] + a[T * F + t * F + k]), v2 = vv * vv, a2 = aa * aa;
            m = isV ? (v2 + EPS / 2) / (v2 + a2 + EPS) : (a2 + EPS / 2) / (v2 + a2 + EPS); }
          else m = isV ? 0 : 1; // above 11 kHz: give everything to the music layer
          re[k] = XR[base + k] * m; im[k] = -XI[base + k] * m; // conjugate for inverse
          if (k > 0 && k < N / 2) { re[N - k] = XR[base + k] * m; im[N - k] = XI[base + k] * m; }
        }
        fft(re, im); // conj(fft(conj X)) / N = ifft X ; imaginary part is ~0 for a real signal
        for (let i = 0; i < N; i++) { const j = o + i; if (j >= 0 && j < len) out[j] += (re[i] / N) * syn[i]; }
      }
    }
    if (yv.dispose) yv.dispose(); if (ya.dispose) ya.dispose();
    if (onProgress) await onProgress(b + 1, nBlocks);
  }
  return { vocals: outV, music: outM };
}
