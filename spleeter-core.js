/* Zyron Music: light splitter core (Deezer Spleeter U-Nets, ONNX).
   2 layers (vocals + music) or 4 layers (vocals, drums, bass, other). Works in 512-frame blocks with a rolling
   output buffer, writing 16-bit mono at outSr as it goes, so memory stays small enough for 4 GB phones.
   STFT: 4096-point periodic Hann, hop 1024, no centring. Each model sees magnitudes of the first 1024 bins and
   returns its magnitude estimate; the estimates become soft masks (power 2) applied to the mixture's spectrum. */
export const SR = 44100;
const N = 4096, H = 1024, F = 1024, T = 512, NB = N / 2 + 1, EPS = 1e-10;

const win = new Float32Array(N); for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);
const syn = new Float32Array(N); for (let i = 0; i < N; i++) syn[i] = win[i] / 1.5; // hann^2 summed at 75 % overlap = 1.5
const rev = new Uint32Array(N); { const bits = Math.log2(N); for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; } }
const cosT = new Float64Array(N / 2), sinT = new Float64Array(N / 2); for (let i = 0; i < N / 2; i++) { cosT[i] = Math.cos(-2 * Math.PI * i / N); sinT[i] = Math.sin(-2 * Math.PI * i / N); }
function fft(re, im) {
  for (let i = 0; i < N; i++) { const j = rev[i]; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= N; len <<= 1) { const h = len >> 1, step = N / len;
    for (let i = 0; i < N; i += len) for (let k = 0; k < h; k++) { const a = i + k, b = a + h, wr = cosT[k * step], wi = sinT[k * step];
      const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr; re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti; } }
}

/* x: mono Float32Array at 44.1 kHz. sessions: { name: InferenceSession } in output order.
   highFill: 'top' (bins above 11 kHz follow each layer's share of the 9.6-11 kHz band), 'average' (Spleeter's default)
             or a layer name that takes everything above 11 kHz.
   Returns { len, data: { name: Int16Array } } at outSr. */
export async function separate(x, ort, sessions, { outSr = 32000, highFill = 'average' } = {}, onProgress) {
  const names = Object.keys(sessions), S = names.length, len = x.length, P = N - H;
  const nF = Math.ceil((len + P) / H) + 1, nBlocks = Math.ceil(nF / T);
  const ratio = SR / outSr, outLen = Math.ceil(len / ratio), out = {}; names.forEach(n => out[n] = new Int16Array(outLen));
  const span = T * H + N, acc = names.map(() => new Float32Array(span)); let base = -P, outPos = 0;
  const XR = new Float32Array(T * NB), XI = new Float32Array(T * NB), mag = new Float32Array(2 * T * F);
  const est = names.map(() => null), re = new Float32Array(N), im = new Float32Array(N), m = new Float32Array(S * NB), e2 = new Float32Array(S);
  const sample = i => { const j = i - P; return j >= 0 && j < len ? x[j] : 0; };
  const flush = upto => { // finalise samples before `upto` (absolute index) into the 16-bit outputs
    for (; outPos < outLen; outPos++) {
      const s = outPos * ratio, i = Math.floor(s); if (i + 1 >= upto && upto < len) break;
      const f = s - i, a = i - base, b = Math.min(a + 1, span - 1);
      for (let n = 0; n < S; n++) { const A = acc[n]; out[names[n]][outPos] = Math.max(-32768, Math.min(32767, Math.round((A[a] + (A[b] - A[a]) * f) * 32767))); }
    }
  };
  for (let blk = 0; blk < nBlocks; blk++) {
    const f0 = blk * T, nf = Math.min(T, nF - f0);
    const nb = f0 * H - P; if (nb - 1 > base) { flush(nb); const keep = nb - 1, sh = keep - base; for (const A of acc) { A.copyWithin(0, sh); A.fill(0, span - sh); } base = keep; } // keep one sample before nb for interpolation
    mag.fill(0);
    for (let t = 0; t < nf; t++) {
      const o = (f0 + t) * H;
      for (let i = 0; i < N; i++) { re[i] = sample(o + i) * win[i]; im[i] = 0; }
      fft(re, im);
      const bb = t * NB; for (let k = 0; k < NB; k++) { XR[bb + k] = re[k]; XI[bb + k] = im[k]; }
      for (let k = 0; k < F; k++) { const v = Math.hypot(re[k], im[k]); mag[t * F + k] = v; mag[T * F + t * F + k] = v; }
    }
    const inp = new ort.Tensor('float32', mag, [2, 1, T, F]);
    for (let n = 0; n < S; n++) { const ss = sessions[names[n]], r = await ss.run({ [ss.inputNames[0]]: inp }); est[n] = r[ss.outputNames[0]]; }
    for (let t = 0; t < nf; t++) {
      const bb = t * NB, o = (f0 + t) * H - P - base;
      // soft masks for this frame
      for (let k = 0; k < F; k++) {
        let tot = EPS;
        for (let n = 0; n < S; n++) { const d = est[n].data, v = 0.5 * (d[t * F + k] + d[T * F + t * F + k]); e2[n] = v * v; tot += v * v; }
        for (let n = 0; n < S; n++) m[n * NB + k] = (e2[n] + EPS / S) / tot;
      }
      for (let n = 0; n < S; n++) {
        let fill;
        if (highFill === 'top') { let s = 0; for (let k = F - 128; k < F; k++) s += m[n * NB + k]; fill = s / 128; } // above 11 kHz, follow each layer's share of 9.6-11 kHz (cymbals, hats, sibilance)
        else if (highFill === 'average') { let s = 0; for (let k = 0; k < F; k++) s += m[n * NB + k]; fill = s / F; } else fill = names[n] === highFill ? 1 : 0;
        for (let k = F; k < NB; k++) m[n * NB + k] = fill;
      }
      for (let n = 0; n < S; n++) {
        for (let k = 0; k < NB; k++) { const g = m[n * NB + k]; re[k] = XR[bb + k] * g; im[k] = -XI[bb + k] * g; if (k > 0 && k < N / 2) { re[N - k] = XR[bb + k] * g; im[N - k] = XI[bb + k] * g; } }
        fft(re, im); // conj(fft(conj X)) / N = inverse transform
        const A = acc[n]; for (let i = 0; i < N; i++) A[o + i] += (re[i] / N) * syn[i];
      }
    }
    for (const e of est) if (e && e.dispose) e.dispose();
    if (onProgress) await onProgress(blk + 1, nBlocks);
  }
  flush(len);
  return { len: outLen, data: out };
}
