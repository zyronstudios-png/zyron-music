/* Zyron Music: song analysis worker.
   Input: mono samples at a low sample rate. Output: tempo, beat times, sections (with a chorus guess), waveform peaks. */
self.onmessage = e => {
  const { id, sr, x } = e.data;
  try { self.postMessage({ id, ok: true, r: analyze(x, sr) }); }
  catch (err) { self.postMessage({ id, ok: false, error: String((err && err.message) || err) }); }
};

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), h = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < h; k++) {
        const a = i + k, b = a + h;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nc = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nc;
      }
    }
  }
}

function norm(v) { let s = 0; for (const a of v) s += a * a; s = Math.sqrt(s) || 1; for (let i = 0; i < v.length; i++) v[i] /= s; return v; }
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function analyze(x, sr) {
  const dur = x.length / sr;
  const peaks = new Float32Array(800);
  { const per = Math.max(1, Math.floor(x.length / 800)); let gmax = 1e-9;
    for (let p = 0; p < 800; p++) { let m = 0; const a = p * per, b = Math.min(x.length, a + per);
      for (let i = a; i < b; i++) { const v = Math.abs(x[i]); if (v > m) m = v; } peaks[p] = m; if (m > gmax) gmax = m; }
    for (let p = 0; p < 800; p++) peaks[p] /= gmax; }
  const N = 1024, H = 256, fps = sr / H;
  const nF = Math.max(1, Math.floor((x.length - N) / H) + 1);
  if (dur < 12 || nF < 64) return fallback(dur, peaks);

  const win = new Float32Array(N); for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1));
  const nb = N / 2, binHz = sr / N;
  const pc = new Int8Array(nb).fill(-1);
  for (let b = 1; b < nb; b++) { const f = b * binHz; if (f >= 55 && f <= 4200) pc[b] = ((Math.round(69 + 12 * Math.log2(f / 440)) % 12) + 12) % 12; }
  const NB = 8, edges = []; for (let k = 0; k <= NB; k++) edges.push(40 * Math.pow(5000 / 40, k / NB));
  const band = new Int8Array(nb).fill(-1);
  for (let b = 1; b < nb; b++) { const f = b * binHz; for (let k = 0; k < NB; k++) if (f >= edges[k] && f < edges[k + 1]) { band[b] = k; break; } }

  const onset = new Float32Array(nF), rms = new Float32Array(nF);
  const chroma = new Float32Array(nF * 12), bands = new Float32Array(nF * NB);
  const re = new Float32Array(N), im = new Float32Array(N), prev = new Float32Array(nb);
  for (let t = 0; t < nF; t++) {
    const o = t * H; let e = 0;
    for (let i = 0; i < N; i++) { const v = x[o + i]; e += v * v; re[i] = v * win[i]; im[i] = 0; }
    rms[t] = Math.sqrt(e / N);
    fft(re, im);
    let flux = 0;
    for (let b = 1; b < nb; b++) {
      const m = Math.sqrt(re[b] * re[b] + im[b] * im[b]), lm = Math.log(1 + 100 * m);
      const d = lm - prev[b]; if (d > 0) flux += d; prev[b] = lm;
      if (pc[b] >= 0) chroma[t * 12 + pc[b]] += m;
      if (band[b] >= 0) bands[t * NB + band[b]] += m;
    }
    onset[t] = flux;
  }
  { // detrend + normalise onset envelope
    const w = Math.round(fps * 0.5), c = new Float32Array(nF); let acc = 0;
    for (let t = 0; t < nF; t++) { acc += onset[t]; if (t >= w) acc -= onset[t - w]; c[t] = acc / Math.min(t + 1, w); }
    let s = 0, s2 = 0;
    for (let t = 0; t < nF; t++) { const v = Math.max(0, onset[t] - c[t]); onset[t] = v; s += v; s2 += v * v; }
    const sd = Math.sqrt(Math.max(1e-12, s2 / nF - (s / nF) ** 2));
    for (let t = 0; t < nF; t++) onset[t] /= sd;
  }

  // tempo by weighted autocorrelation
  const lo = Math.floor(fps * 60 / 200), hi = Math.ceil(fps * 60 / 60);
  const ac = new Float32Array(hi + 2);
  for (let L = lo - 1; L <= hi + 1; L++) { let s = 0; for (let t = 0; t + L < nF; t++) s += onset[t] * onset[t + L]; ac[L] = s / (nF - L); }
  let best = lo, bv = -1;
  for (let L = lo; L <= hi; L++) { const bpm = 60 * fps / L, w = Math.exp(-0.5 * (Math.log2(bpm / 120) / 0.8) ** 2), v = ac[L] * w; if (v > bv) { bv = v; best = L; } }
  let P = best; { const a = ac[best - 1], b = ac[best], c = ac[best + 1], den = a - 2 * b + c; if (den < 0) P = best + 0.5 * (a - c) / den; }
  const bpm = Math.round(600 * fps / P) / 10;

  // beat tracking (dynamic programming)
  const score = new Float32Array(nF), back = new Int32Array(nF).fill(-1);
  const pMin = Math.round(P / 2), pMax = Math.round(2 * P);
  for (let t = 0; t < nF; t++) {
    let bs = 0, bp = -1;
    for (let p = t - pMax; p <= t - pMin; p++) { if (p < 0) continue; const r = Math.log((t - p) / P), v = score[p] - 100 * r * r; if (bp < 0 || v > bs) { bs = v; bp = p; } }
    score[t] = onset[t] + (bp >= 0 ? bs : 0); back[t] = bp;
  }
  let end = nF - 1; { let m = -Infinity; for (let t = Math.max(0, nF - Math.round(P)); t < nF; t++) if (score[t] > m) { m = score[t]; end = t; } }
  const bf = []; for (let t = end; t >= 0; t = back[t]) bf.push(t); bf.reverse();
  const toS = t => (t * H + N / 2) / sr;
  let beats = bf.map(toS);
  if (beats.length < 16) return fallback(dur, peaks, bpm);
  { const step = 60 / bpm; while (beats[0] - step > 0.05) beats.unshift(beats[0] - step); }
  const B = beats.length;

  // beat-synchronous features
  const fr = s => Math.min(nF - 1, Math.max(0, Math.round((s * sr - N / 2) / H)));
  const cb = [], tb = [], eb = new Float32Array(B), ob = new Float32Array(B);
  for (let i = 0; i < B; i++) {
    const a = fr(beats[i]), b = Math.max(a + 1, i + 1 < B ? fr(beats[i + 1]) : Math.min(nF, a + Math.round(P)));
    const c = new Float32Array(12), d = new Float32Array(NB); let e = 0;
    for (let t = a; t < b; t++) { for (let k = 0; k < 12; k++) c[k] += chroma[t * 12 + k]; for (let k = 0; k < NB; k++) d[k] += bands[t * NB + k]; e += rms[t]; }
    let mn = Infinity; for (const v of c) mn = Math.min(mn, v); for (let k = 0; k < 12; k++) c[k] -= mn * 0.9;
    for (let k = 0; k < NB; k++) d[k] = Math.log(1 + d[k] / (b - a));
    cb.push(norm(c)); tb.push(norm(d)); eb[i] = e / (b - a); ob[i] = onset[a];
  }
  const feat = cb.map((c, i) => { const f = new Float32Array(12 + NB); f.set(c); for (let k = 0; k < NB; k++) f[12 + k] = tb[i][k] * 0.8; return norm(f); });

  // structure features (Serra et al.): delay-embed, mutual nearest neighbours, lag matrix, smoothed novelty
  const m = 8, D = 12 + NB, emb = [];
  for (let i = 0; i < B; i++) { const v = new Float32Array(m * D); for (let k = 0; k < m; k++) v.set(feat[Math.min(B - 1, Math.max(0, i - m / 2 + k))], k * D); emb.push(norm(v)); }
  const kNN = Math.max(3, Math.round(0.04 * B)), nbr = [];
  for (let i = 0; i < B; i++) { const d = []; for (let j = 0; j < B; j++) if (j !== i) d.push([dot(emb[i], emb[j]), j]); d.sort((p, q) => q[0] - p[0]); nbr.push(new Set(d.slice(0, kNN).map(z => z[1]))); }
  const Lg = []; for (let i = 0; i < B; i++) { const row = new Float32Array(B); for (const j of nbr[i]) if (nbr[j].has(i)) row[((j - i) % B + B) % B] = 1; Lg.push(row); }
  const sig = 4, gw = []; for (let k = -2 * sig; k <= 2 * sig; k++) gw.push(Math.exp(-0.5 * (k / sig) ** 2));
  const Ls = []; for (let i = 0; i < B; i++) { const row = new Float32Array(B); let ws = 0; for (let k = -2 * sig; k <= 2 * sig; k++) { const ii = i + k; if (ii < 0 || ii >= B) continue; const w = gw[k + 2 * sig]; ws += w; const src = Lg[ii]; for (let l = 0; l < B; l++) row[l] += w * src[l]; } for (let l = 0; l < B; l++) row[l] /= ws; Ls.push(row); }
  const nov = new Float32Array(B); for (let i = 1; i < B; i++) { let s = 0; const p = Ls[i], q = Ls[i - 1]; for (let l = 0; l < B; l++) { const d = p[l] - q[l]; s += d * d; } nov[i] = Math.sqrt(s); }
  const K = 8;
  let mu = 0, sd = 0; for (const v of nov) mu += v; mu /= B; for (const v of nov) sd += (v - mu) ** 2; sd = Math.sqrt(sd / B);
  const cand = [];
  for (let i = K; i < B - K; i++) { let isMax = true; for (let j = i - 6; j <= i + 6; j++) if (j !== i && nov[j] > nov[i]) { isMax = false; break; } if (isMax && nov[i] > mu + 0.5 * sd) cand.push(i); }
  cand.sort((a, b) => nov[b] - nov[a]);
  // bar phase: chords change on the downbeat
  let phase = 0; { const v = [0, 0, 0, 0]; for (let j = 1; j < B; j++) v[j % 4] += 1 - dot(cb[j], cb[j - 1]); for (let ph = 1; ph < 4; ph++) if (v[ph] > v[phase]) phase = ph; }
  const meanF = (a, b) => { const f = new Float32Array(D); let n = 0; for (let k = Math.max(0, a); k < Math.min(B, b); k++) { for (let d = 0; d < D; d++) f[d] += feat[k][d]; n++; } return n ? norm(f) : f; };
  const meanE2 = (a, b) => { let e = 0, n = 0; for (let k = Math.max(0, a); k < Math.min(B, b); k++) { e += eb[k]; n++; } return n ? e / n : 0; };
  const localCh = j => 1 - dot(meanF(j - 4, j), meanF(j, j + 4)) + 0.5 * Math.abs(Math.log((meanE2(j, j + 4) + 1e-6) / (meanE2(j - 4, j) + 1e-6)));
  const snap = i => { let bi = i, bv = -1; for (let j = i - 5; j <= i + 5; j++) if (j > 0 && j < B && ((j - phase) % 4 + 4) % 4 === 0) { const v = localCh(j); if (v > bv) { bv = v; bi = j; } } return bi; };
  const bounds = [];
  for (const c of cand) { const s = snap(c); if (s < 16 || B - s < 16) continue; if (bounds.every(b => Math.abs(b - s) >= 16)) bounds.push(s); }
  bounds.sort((a, b) => a - b);
  const edgesB = [0, ...bounds, B];
  let segs = []; for (let k = 0; k + 1 < edgesB.length; k++) segs.push({ a: edgesB[k], b: edgesB[k + 1] });

  // repetition clustering on harmony
  const segSim = (p, q) => { const L = Math.min(p.b - p.a, q.b - q.a); let best = 0;
    for (let sh = -8; sh <= 8; sh++) { let s = 0, c = 0; for (let k = 0; k < L; k++) { const j = q.a + k + sh; if (j < 0 || j >= B) continue; s += dot(cb[p.a + k], cb[j]) * 0.75 + dot(tb[p.a + k], tb[j]) * 0.25; c++; } if (c > L * 0.7) best = Math.max(best, s / c); }
    const r = Math.max(p.b - p.a, q.b - q.a) / L; return r > 2 ? best * 0.85 : best; };
  const gE = eb.reduce((a, b) => a + b, 0) / B || 1;
  segs.forEach(s => { let e = 0; for (let k = s.a; k < s.b; k++) e += eb[k]; s.en = e / (s.b - s.a) / gE; });
  const n0 = segs.length, par = [...Array(n0).keys()], find = i => par[i] === i ? i : (par[i] = find(par[i]));
  const sims = []; for (let i = 0; i < n0; i++) for (let j = i + 1; j < n0; j++) sims.push([segSim(segs[i], segs[j]) * (1 - Math.min(0.5, 0.3 * Math.abs(Math.log(segs[i].en / segs[j].en)))), i, j]);
  const sv = sims.map(s => s[0]).sort((a, b) => a - b);
  let theta = 0.9;
  if (sv.length > 2) { let lo = sv[0], hi = sv[sv.length - 1]; for (let it = 0; it < 20; it++) { const mid = (lo + hi) / 2, A = sv.filter(v => v < mid), Bv = sv.filter(v => v >= mid); if (!A.length || !Bv.length) break; lo = A.reduce((a, b) => a + b, 0) / A.length; hi = Bv.reduce((a, b) => a + b, 0) / Bv.length; } theta = Math.min(0.97, Math.max(0.86, (lo + hi) / 2)); }
  for (const [s, i, j] of sims) if (s >= theta) par[find(i)] = find(j);
  segs.forEach((s, i) => { s.cl = find(i); });
  for (let i = segs.length - 1; i > 0; i--) if (segs[i].cl === segs[i - 1].cl) { const p = segs[i - 1], q = segs[i]; p.en = (p.en * (p.b - p.a) + q.en * (q.b - q.a)) / (q.b - p.a); p.b = q.b; segs.splice(i, 1); }
  const n = segs.length, clusters = {}; segs.forEach(s => (clusters[s.cl] = clusters[s.cl] || []).push(s));
  const rep = Object.values(clusters).filter(c => c.length >= 2);
  const meanE = c => c.reduce((a, s) => a + s.en, 0) / c.length;
  let chorusCl;
  if (rep.length) chorusCl = rep.slice().sort((p, q) => (meanE(q) + 0.12 * q.length) - (meanE(p) + 0.12 * p.length))[0][0].cl;
  else { const mid = segs.filter(s => s.a > B * 0.1 && s.b < B * 0.95), pick = (mid.length ? mid : segs).slice().sort((p, q) => q.en - p.en)[0]; pick.cl = -1; chorusCl = -1; }
  segs.forEach(s => s.kind = null);
  const lastCh = segs.map(s => s.cl === chorusCl).lastIndexOf(true);
  if (n > 1 && segs[0].cl !== chorusCl && segs[0].en < 0.85 && clusters[segs[0].cl].every(z => z === segs[0] || (lastCh >= 0 && z.a > segs[lastCh].a))) segs[0].kind = 'intro';
  for (let i = n - 1; i > Math.max(0, lastCh); i--) { if (segs[i].en < 0.85 && segs[i].cl !== chorusCl) segs[i].kind = 'outro'; else break; }
  const free = segs.filter(s => !s.kind && s.cl !== chorusCl), cnt = {}; free.forEach(s => cnt[s.cl] = (cnt[s.cl] || 0) + 1);
  const verseCl = Object.keys(cnt).filter(k => cnt[k] >= 2).sort((p, q) => cnt[q] - cnt[p] || free.find(s => s.cl == p).a - free.find(s => s.cl == q).a)[0];
  const letters = {}; let li = 0;
  segs.forEach((s, i) => {
    if (s.kind) return;
    if (s.cl === chorusCl) s.kind = 'chorus';
    else if (verseCl !== undefined && String(s.cl) === String(verseCl)) s.kind = 'verse';
    else if (i + 1 < n && segs[i + 1].cl === chorusCl && s.b - s.a <= 20) s.kind = 'pre';
    else if (clusters[s.cl] && clusters[s.cl].length < 2) s.kind = 'bridge';
    else { s.kind = 'part'; if (!(s.cl in letters)) letters[s.cl] = String.fromCharCode(65 + (li++ % 26)); s.letter = letters[s.cl]; }
  });
  for (let i = n - 1; i > 0; i--) if (segs[i].kind === 'outro' && segs[i - 1].kind === 'outro') { segs[i - 1].b = segs[i].b; segs.splice(i, 1); }
  const names = { chorus: 'Chorus', verse: 'Verse', intro: 'Intro', outro: 'Outro', pre: 'Pre-chorus', bridge: 'Bridge', part: 'Part' };
  const count = {};
  const nn = segs.length;
  const sections = segs.map((s, i) => {
    const base = s.kind === 'part' ? 'Part ' + s.letter : names[s.kind];
    count[base] = (count[base] || 0) + 1;
    const total = segs.filter(z => (z.kind === 'part' ? 'Part ' + z.letter : names[z.kind]) === base).length;
    return { s: i === 0 ? 0 : beats[s.a], e: i === nn - 1 ? dur : beats[s.b], kind: s.kind, label: total > 1 ? `${base} ${count[base]}` : base, beats: s.b - s.a, energy: +s.en.toFixed(3) };
  });
  return { dur, bpm, beats: Float32Array.from(beats), phase, sections, peaks };
}

function fallback(dur, peaks, bpm = 0) {
  const step = bpm ? 60 / bpm : 0.5, beats = []; for (let t = 0; t < dur; t += step) beats.push(t);
  return { dur, bpm, beats: Float32Array.from(beats), phase: 0, sections: [{ s: 0, e: dur, kind: 'part', label: 'Whole song', beats: beats.length, energy: 1 }], peaks };
}
