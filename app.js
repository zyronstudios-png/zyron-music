/* Zyron Music: app logic. Library (rack, tracklist, singles), player, song map, chops, layers (stems). */
(() => {
'use strict';
const $ = s => document.querySelector(s), $$ = s => document.querySelectorAll(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = s => { s = Math.max(0, Math.floor(s || 0)); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const mb = n => (n / 1048576).toFixed(0) + ' MB';
const MODEL_URL = new URLSearchParams(location.search).get('model') || 'https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/htdemucs_6s_fp16weights.onnx';
const STEMS = ['vocals', 'drums', 'bass', 'piano', 'guitar'];
const LKEYS = [...STEMS, 'rest'], ALLK = [...LKEYS, 'music'];
const LNAME = { vocals: 'VOCALS', drums: 'DRUMS', bass: 'BASS', piano: 'KEYS', guitar: 'GUITAR', rest: 'THE REST', music: 'MUSIC' };
const LSUB = { vocals: 'voices', drums: 'beat', bass: 'low end', piano: 'piano', guitar: 'strings', rest: 'synths & more', music: 'everything else' };
const allOnL = () => ({ vocals: 1, drums: 1, bass: 1, piano: 1, guitar: 1, rest: 1, music: 1 });
const allOn = L => ALLK.every(k => (L[k] ?? 1) === 1);
const isLow = () => !!((navigator.userAgentData && navigator.userAgentData.mobile) || /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || (navigator.deviceMemory && navigator.deviceMemory <= 4));
const stemKind = new Map(); // track id -> 'duo' (vocals + music) | 'quad' (4 layers) | 'full' (6 layers)
const kindOf = rec => rec.data.music ? 'duo' : rec.data.guitar ? 'full' : 'quad';
const visKeys = () => { const k = cur && stemKind.get(cur.id); return k === 'duo' ? ['vocals', 'music'] : k === 'quad' ? ['vocals', 'drums', 'bass', 'rest'] : LKEYS; };
const subFor = k => k === 'rest' && cur && stemKind.get(cur.id) === 'quad' ? 'keys, guitar & more' : LSUB[k];
const QUAD_BASE = new URLSearchParams(location.search).get('quad') || 'https://huggingface.co/Best-Practice/spleeter-4stems-onnx/resolve/main/';
let toastT = null;
function toast(msg) { const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), 2600); }

/* ---------- storage ---------- */
let db = null;
function openDB() { return new Promise(res => { try { const r = indexedDB.open('zyron', 1); r.onupgradeneeded = () => { const d = r.result; d.createObjectStore('t', { keyPath: 'id', autoIncrement: true }); d.createObjectStore('d', { keyPath: 'name' }); d.createObjectStore('a', { keyPath: 'id' }); d.createObjectStore('s', { keyPath: 'id' }); d.createObjectStore('c', { keyPath: 'id', autoIncrement: true }); }; r.onsuccess = () => res(r.result); r.onerror = () => res(null); } catch (e) { res(null); } }); }
function rq(st, m, fn) { return new Promise(res => { if (!db) return res(null); try { const r = fn(db.transaction(st, m).objectStore(st)); r.onsuccess = () => res(r.result); r.onerror = () => res(null); } catch (e) { res(null); } }); }
async function addR(st, o) { const id = await rq(st, 'readwrite', s => s.add(o)); o.id = id ?? ('m' + Math.random()); return o; }
const putR = (st, o) => rq(st, 'readwrite', s => s.put(o));
const delR = (st, k) => rq(st, 'readwrite', s => s.delete(k));
const getR = (st, k) => rq(st, 'readonly', s => s.get(k));
const allR = st => rq(st, 'readonly', s => s.getAll());

/* ---------- state ---------- */
let tracks = [], covers = new Map(), clips = [], sel = null, idx = 0, pos = 0, rackSig = '';
let cur = null, q = [], qi = -1, mode = 'audio', ana = null, layers = allOnL();
let selClip = null, chainOn = false, chain = [], layerErr = '', splitJob = null, coverT = null;
const anaCache = new Map(), urls = new Map();
const lru = (n) => { const m = new Map(); return { get(k) { if (!m.has(k)) return undefined; const v = m.get(k); m.delete(k); m.set(k, v); return v; }, set(k, v) { m.delete(k); m.set(k, v); while (m.size > n) m.delete(m.keys().next().value); }, has: k => m.has(k), delete: k => m.delete(k), clear: () => m.clear() }; };
const stemMem = lru(2), mixCache = lru(3), stemBufCache = lru(2);

/* ---------- helpers ---------- */
function curl(key, blob) { if (!blob) return ''; let u = urls.get(key); if (u && u.b === blob) return u.u; if (u) URL.revokeObjectURL(u.u); u = { b: blob, u: URL.createObjectURL(blob) }; urls.set(key, u); return u.u; }
const hue = s => { let h = 7; for (const c of String(s)) h = (h * 31 + c.codePointAt(0)) % 360; return h; };
const albumCover = n => curl('d:' + n, covers.get(n));
const trackCover = t => t.single ? curl('t:' + t.id, t.cover) : albumCover(t.disc);
const trackHue = t => hue(t.single ? t.title : t.disc);
const albums = () => { const m = new Map(); for (const t of tracks) if (!t.single) m.set(t.disc, Math.min(m.get(t.disc) ?? Infinity, t.added)); return [...m.keys()].sort((a, b) => m.get(a) - m.get(b)); };
const albumTracks = n => tracks.filter(t => !t.single && t.disc === n).sort((a, b) => (a.ord ?? 1e9) - (b.ord ?? 1e9) || a.added - b.added);
const singles = () => tracks.filter(t => t.single).sort((a, b) => b.added - a.added);
const same = (a, b) => a != null && b != null && String(a) === String(b);
const trackById = id => tracks.find(t => same(t.id, id));
const printHTML = (u, h) => `<i class="pr${u ? '' : ' gen'}" style="${u ? `background-image:url(${u})` : `--h:${h}`}"></i><i class="hb"></i>`;
const artHTML = n => { const u = albumCover(n); return u ? `<div class="art" style="background-image:url(${u})"></div>` : `<div class="art gen" style="--h:${hue(n)}"><svg viewBox="0 0 100 100"><use href="#star"/></svg><b>${esc(n)}</b></div>`; };
function setPr(el, u, h) { el.className = 'pr' + (u ? '' : ' gen'); el.style.backgroundImage = u ? `url(${u})` : ''; el.style.setProperty('--h', h); }
function parse(fn) {
  let s = fn.replace(/\.[^.]+$/, ''), ord = null;
  const m = s.match(/^(\d{1,4})\s*[-._)]\s*/); if (m) { ord = +m[1]; s = s.slice(m[0].length); }
  s = s.replace(/\s*[\(\[][^\)\]]*(official|video|audio|lyric|visuali[sz]er|hd|4k|mv)[^\)\]]*[\)\]]/gi, '').trim();
  let artist = '', title = s; const i = s.indexOf(' - '); if (i > 0) { artist = s.slice(0, i).trim(); title = s.slice(i + 3).trim(); }
  return { title: title || fn, artist, ord };
}
async function shrink(file) { try { const bm = await createImageBitmap(file); const k = Math.min(1, 700 / Math.max(bm.width, bm.height)); const c = document.createElement('canvas'); c.width = Math.round(bm.width * k); c.height = Math.round(bm.height * k); c.getContext('2d').drawImage(bm, 0, 0, c.width, c.height); return await new Promise(r => c.toBlob(b => r(b || file), 'image/jpeg', .86)); } catch (e) { return file; } }
function armedOnce(btn, label, fn) { let t = null; btn.onclick = () => { if (!t) { btn.textContent = 'SURE? TAP AGAIN'; t = setTimeout(() => { t = null; btn.textContent = label; }, 3000); return; } clearTimeout(t); t = null; fn(); }; }
function armed(btn, label, fn) { let t = null; btn.addEventListener('click', () => { if (btn.disabled) return; const lab = btn.querySelector('.t') || btn;
  if (!t) { lab.textContent = 'SURE?'; btn.classList.add('arm'); t = setTimeout(() => { t = null; lab.textContent = label; btn.classList.remove('arm'); }, 3000); return; }
  clearTimeout(t); t = null; lab.textContent = label; btn.classList.remove('arm'); fn(); }); }

/* ---------- audio engines ---------- */
const E = {
  ctx: null, master: null, mix: null, mixId: null, st: null, stId: null, nodes: [], playing: false, t0: 0, off: 0, L: null, onEnd: null,
  ac() { if (!this.ctx) { this.ctx = new (window.AudioContext || window.webkitAudioContext)(); this.master = this.ctx.createGain(); this.master.connect(this.ctx.destination); } if (this.ctx.state === 'suspended') this.ctx.resume(); return this.ctx; },
  async prep(t) { if (this.mixId !== t.id) { this.stop(); this.mix = await bufFor(t); this.mixId = t.id; } this.st = await stemsFor(t.id); this.stId = this.st ? t.id : null; },
  start(off, L) {
    this.kill(); const ctx = this.ac(); this.L = L; const g = gainsFor(this.st, L), when = ctx.currentTime + 0.04;
    const add = (buf, k) => { if (!buf) return; const s = ctx.createBufferSource(); s.buffer = buf; const gn = ctx.createGain(); gn.gain.value = g[k]; s.connect(gn); gn.connect(this.master); s.start(when, clamp(off, 0, buf.duration - 0.01)); this.nodes.push({ s, gn, k }); };
    add(this.mix, 'mix'); if (this.st) Object.keys(this.st).forEach(k => add(this.st[k], k));
    this.t0 = when; this.off = off; this.playing = true;
    const first = this.nodes[0]; if (first) first.s.onended = () => { if (this.playing && this.nodes[0] === first) { this.playing = false; this.off = 0; this.onEnd && this.onEnd(); } };
  },
  kill() { for (const n of this.nodes) { try { n.s.onended = null; n.s.stop(); } catch (e) {} try { n.s.disconnect(); n.gn.disconnect(); } catch (e) {} } this.nodes = []; },
  time() { return this.playing ? this.off + Math.max(0, this.ctx.currentTime - this.t0) : this.off; },
  pause() { if (!this.playing) return; this.off = this.time(); this.kill(); this.playing = false; },
  resume() { if (!this.playing) this.start(this.off, this.L || layers); },
  stop() { this.kill(); this.playing = false; this.off = 0; },
  seek(t) { if (this.playing) this.start(t, this.L || layers); else this.off = t; },
  setGains(L) { this.L = L; const g = gainsFor(this.st, L), now = this.ac().currentTime; for (const n of this.nodes) n.gn.gain.setTargetAtTime(g[n.k], now, 0.015); }
};
// layer trick: out = rest*mix + sum((stem_k - rest) * stem_k). All on = the original mix, untouched.
// With everything on, play the untouched original. With anything muted, play only the layers that are on:
// subtracting mono layers from the stereo original would leave stereo leftovers (reverb, panned parts) behind.
function gainsFor(st, L) {
  const g = { mix: 1 }; if (!st) return g;
  const keys = Object.keys(st), complete = !st.guitar || !!st.rest; // older 6-layer splits had no 'rest' layer
  if (complete) { const on = allOn(L); g.mix = on ? 1 : 0; keys.forEach(k => g[k] = on ? 0 : (L[k] ?? 1)); return g; }
  const r = L.rest ?? 1; g.mix = r; keys.forEach(k => g[k] = (L[k] ?? 1) - r); return g;
}
async function bufFor(t) { let b = mixCache.get(t.id); if (b) return b; b = await E.ac().decodeAudioData(await t.blob.arrayBuffer()); mixCache.set(t.id, b); return b; }
async function stemRec(tid) { let r = stemMem.get(tid); if (r) return r; r = await getR('s', tid); if (r) { stemMem.set(tid, r); stemKind.set(tid, kindOf(r)); } return r || null; }
async function stemsFor(tid) {
  let o = stemBufCache.get(tid); if (o) return o; const rec = await stemRec(tid); if (!rec) return null;
  const ctx = E.ac(); o = {};
  for (const k of Object.keys(rec.data)) { const d = rec.data[k], b = ctx.createBuffer(1, rec.len, rec.sr), ch = b.getChannelData(0); for (let i = 0; i < rec.len; i++) ch[i] = d[i] / 32768; o[k] = b; }
  stemBufCache.set(tid, o); return o;
}
// looper: plays one chop on repeat, or a chain of chops, with tiny fades at every cut
const LP = {
  on: false, items: [], nodes: [], segs: [], when: 0, timer: null,
  async play(list) {
    this.stop(); const ctx = E.ac(), items = [];
    for (const c of list) { const t = trackById(c.tid); if (!t) continue; items.push({ c, mix: await bufFor(t), st: await stemsFor(t.id) }); }
    if (!items.length) return; this.items = items; this.on = true; this.when = ctx.currentTime + 0.06; this.pass();
    this.timer = setInterval(() => { if (!this.on) return; const now = ctx.currentTime; if (now > this.when - 0.8) this.pass(); this.nodes = this.nodes.filter(n => { if (n.end < now - 0.2) { try { n.s.disconnect(); n.env.disconnect(); n.lg.disconnect(); } catch (e) {} return false; } return true; }); this.segs = this.segs.filter(s => s.t0 + s.d > now - 0.2); }, 150);
  },
  pass() {
    const ctx = E.ac();
    for (const it of this.items) {
      const a = it.c.a, d = Math.max(0.05, it.c.b - it.c.a), g = gainsFor(it.st, it.c.L), w = this.when;
      const add = (buf, k) => { if (!buf) return; const s = ctx.createBufferSource(); s.buffer = buf; const env = ctx.createGain(), lg = ctx.createGain();
        env.gain.setValueAtTime(0, w); env.gain.linearRampToValueAtTime(1, w + 0.006); env.gain.setValueAtTime(1, w + d - 0.008); env.gain.linearRampToValueAtTime(0, w + d);
        lg.gain.value = g[k]; s.connect(env); env.connect(lg); lg.connect(E.master); s.start(w, a, d + 0.01); this.nodes.push({ s, env, lg, k, it, end: w + d }); };
      add(it.mix, 'mix'); if (it.st) Object.keys(it.st).forEach(k => add(it.st[k], k));
      this.segs.push({ it, t0: w, d }); this.when += d;
    }
  },
  stop() { clearInterval(this.timer); this.timer = null; for (const n of this.nodes) { try { n.s.stop(); } catch (e) {} try { n.s.disconnect(); n.env.disconnect(); n.lg.disconnect(); } catch (e) {} } this.nodes = []; this.segs = []; this.items = []; this.on = false; },
  setL(c) { const now = E.ac().currentTime; for (const n of this.nodes) if (n.it.c === c) n.lg.gain.setTargetAtTime(gainsFor(n.it.st, c.L)[n.k], now, 0.015); },
  where() { if (!this.on || !E.ctx) return null; const now = E.ctx.currentTime; const s = this.segs.find(z => now >= z.t0 && now < z.t0 + z.d); return s ? { c: s.it.c, t: s.it.c.a + (now - s.t0) } : null; },
  has(c) { return this.on && this.items.some(it => it.c === c); }
};

/* ---------- player ---------- */
const au = new Audio(); au.preload = 'auto'; let aurl = null;
const dur = () => (ana && ana.dur) || (isFinite(au.duration) ? au.duration : 0) || (E.mix && E.mixId === (cur && cur.id) ? E.mix.duration : 0);
const curT = () => mode === 'engine' ? E.time() : (au.currentTime || 0);
const isPlaying = () => LP.on || (mode === 'engine' ? E.playing : !au.paused);
const stemsReady = () => !!(cur && (stemMem.has(cur.id) || stemBufCache.has(cur.id)));
let hasStemsFor = new Set();

function playIdx(i) { if (!q.length || i < 0) return; qi = (i + q.length) % q.length; loadTrack(q[qi], true); }
function loadTrack(t, autoplay) {
  LP.stop(); E.stop(); mode = 'audio'; selClip = null;
  cur = t; if (!t.single) sel = t.disc;
  if (aurl) URL.revokeObjectURL(aurl); aurl = URL.createObjectURL(t.blob); au.src = aurl;
  if (autoplay) au.play().catch(() => {});
  layers = allOnL(); ana = anaCache.get(t.id) || null;
  document.title = t.title + ' · Zyron Music';
  try { const art = trackCover(t); navigator.mediaSession.metadata = new MediaMetadata({ title: t.title, artist: t.artist || '', album: t.single ? 'Single' : t.disc, artwork: art ? [{ src: art, sizes: '512x512', type: 'image/jpeg' }] : [] }); } catch (e) {}
  render(); renderDeck(); ensureAnalysis(t); loadStems(t);
}
async function toEngine(t, play) { au.pause(); mode = 'engine'; $('#mStat').textContent = 'loading layers…'; try { await E.prep(cur); } catch (e) { mode = 'audio'; toast('Could not load layers for this song'); return; } $('#mStat').textContent = ''; E.L = layers; if (play) E.start(t, layers); else E.off = t; spin(); }
function toAudio(t, play) { E.stop(); mode = 'audio'; au.currentTime = t; if (play) au.play().catch(() => {}); spin(); }
async function applyLayers() {
  if (selClip) { LP.setL(selClip); putR('c', selClip); renderLayers(); return; }
  renderLayers(); if (!stemsReady()) return;
  const need = !allOn(layers);
  if (need && mode === 'audio') await toEngine(au.currentTime || 0, !au.paused);
  else if (!need && mode === 'engine') toAudio(E.time(), E.playing);
  else if (mode === 'engine') E.setGains(layers);
}
function toggle() {
  if (!cur) { activate(); return; }
  if (LP.on) { LP.stop(); spin(); renderPocket(); syncChopBtns(); return; }
  if (mode === 'engine') { E.playing ? E.pause() : E.resume(); } else { au.paused ? au.play().catch(() => {}) : au.pause(); }
  spin();
}
function seek(t) { if (LP.on) { LP.stop(); renderPocket(); syncChopBtns(); } t = clamp(t, 0, dur() || 0); if (mode === 'engine') E.seek(t); else au.currentTime = t; }
function playFrom(t) { seek(t); if (mode === 'engine') { if (!E.playing) E.resume(); } else au.play().catch(() => {}); spin(); }
function next() { if (!q.length) return; playIdx(qi + 1); }
function prev() { if (curT() > 3) { seek(0); return; } if (q.length) playIdx(qi - 1); }
au.onended = () => { if (qi < q.length - 1) next(); else spin(); };
E.onEnd = () => { if (qi < q.length - 1) next(); else spin(); };
au.onplay = au.onpause = () => spin();
try { const ms = navigator.mediaSession; ms.setActionHandler('play', () => toggle()); ms.setActionHandler('pause', () => toggle()); ms.setActionHandler('nexttrack', next); ms.setActionHandler('previoustrack', prev); } catch (e) {}

/* ---------- rack (cover flow) ---------- */
const rack = $('#rack');
function renderRack() {
  const A = albums();
  if (sel != null && A.includes(sel)) idx = A.indexOf(sel);
  idx = clamp(idx, 0, A.length); pos = idx;
  const sig = A.map(n => n + '|' + albumCover(n)).join('/');
  if (sig !== rackSig) {
    rackSig = sig;
    rack.innerHTML = A.map((n, i) => `<div class="cs" data-i="${i}"><div class="lid"><div class="face fr">${artHTML(n)}<i class="hinge"></i><i class="gloss"></i></div><div class="face in"></div></div><div class="face tray"><span class="dsk tdisc">${printHTML(albumCover(n), hue(n))}</span></div><div class="face bk"></div><div class="face sp"><span>${esc(n)}</span></div><div class="face sp r"><span>ZYRON MUSIC</span></div></div>`).join('')
      + `<div class="cs" data-i="${A.length}"><div class="lid"><div class="face fr"><div class="art empty"><svg viewBox="0 0 100 100"><use href="#star"/></svg><b>+ New Disc</b><small>add your songs</small></div><i class="hinge"></i><i class="gloss"></i></div></div><div class="face tray"></div><div class="face bk"></div><div class="face sp"><span>EMPTY</span></div><div class="face sp r"></div></div>`;
    layout(); requestAnimationFrame(() => requestAnimationFrame(openState));
  } else { layout(); openState(); }
  rackInfo();
}
function openState() { const pa = cur && !cur.single ? cur.disc : null, A = albums(); $$('#rack .cs').forEach((el, i) => el.classList.toggle('open', pa != null && A[i] === pa)); spin(); }
const cw = () => { const c = rack.querySelector('.cs'); return c ? c.offsetWidth : 200; };
function layout() { const w = cw(), sp = w * .34, ex = w * .5; $$('#rack .cs').forEach((el, i) => { const d = i - pos, a = clamp(d, -1, 1); el.style.transform = `translate(-50%,-50%) translateX(${d * sp + a * ex}px) translateZ(${-Math.abs(a) * 160 - Math.abs(d) * 30}px) rotateY(${-a * 62}deg)`; el.style.zIndex = 1000 - Math.round(Math.abs(d) * 10); el.style.opacity = Math.abs(d) > 4.5 ? 0 : 1; }); }
function go(i) { const A = albums(); idx = clamp(i, 0, A.length); pos = idx; sel = A[idx] ?? null; layout(); rackInfo(); }
function rackInfo() {
  const n = albums()[idx];
  $('#rName').textContent = n ?? 'New Disc';
  const c = n ? albumTracks(n).length : 0;
  $('#rCount').textContent = n ? `${c} TRACK${c === 1 ? '' : 'S'}` : 'ADD YOUR MUSIC';
  $('#rCover').disabled = !n; $('#rDel').disabled = !n;
  $('#rPlay .t').textContent = !n ? 'ADD' : (cur && !cur.single && cur.disc === n && isPlaying() ? 'PAUSE' : 'PLAY');
  renderInsert();
}
function activate() { const n = albums()[idx]; if (n == null) { openLoad('album'); return; }
  if (cur && !cur.single && cur.disc === n) { toggle(); return; }
  q = albumTracks(n); playIdx(0); }
let rg = null;
rack.addEventListener('pointerdown', e => { rg = { x: e.clientX, p: pos, moved: false, t: e.target, id: e.pointerId }; });
rack.addEventListener('pointermove', e => { if (!rg) return; const dx = e.clientX - rg.x; if (!rg.moved && Math.abs(dx) > 8) { rg.moved = true; rack.classList.add('drag'); try { rack.setPointerCapture(rg.id); } catch (_) {} }
  if (rg.moved) { pos = clamp(rg.p - dx / (cw() * .42), -.4, albums().length + .4); layout(); } });
function endRack(cancel) { if (!rg) return; rack.classList.remove('drag');
  if (rg.moved || cancel) go(Math.round(pos)); else { const c = rg.t.closest && rg.t.closest('.cs'); if (c) { const i = +c.dataset.i; i === idx ? activate() : go(i); } }
  rg = null; }
rack.addEventListener('pointerup', () => endRack(false));
rack.addEventListener('pointercancel', () => endRack(true));
rack.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') { go(idx - 1); e.preventDefault(); } else if (e.key === 'ArrowRight') { go(idx + 1); e.preventDefault(); } else if (e.key === 'Enter' || e.key === ' ') { activate(); e.preventDefault(); } });
$('#rPrev').onclick = () => go(idx - 1); $('#rNext').onclick = () => go(idx + 1);
$('#rPlay').onclick = activate;
$('#rCover').onclick = () => { const n = albums()[idx]; if (n == null) return; coverT = { k: 'd', name: n }; $('#coverIn').click(); };
addEventListener('resize', () => { layout(); sizeMap(); });
armed($('#rDel'), 'DELETE', async () => { const n = albums()[idx]; if (n == null) return;
  const gone = tracks.filter(t => !t.single && t.disc === n); if (cur && gone.includes(cur)) unload();
  for (const t of gone) await removeTrackData(t);
  tracks = tracks.filter(t => !gone.includes(t)); covers.delete(n); delR('d', n); sel = null; render(); });
async function removeTrackData(t) { delR('t', t.id); delR('a', t.id); delR('s', t.id); stemMem.delete(t.id); stemBufCache.delete(t.id); mixCache.delete(t.id); anaCache.delete(t.id); hasStemsFor.delete(t.id);
  for (const c of clips.filter(c => same(c.tid, t.id))) delR('c', c.id); clips = clips.filter(c => !same(c.tid, t.id)); chain = chain.filter(c => !same(c.tid, t.id)); }
function unload() { LP.stop(); E.stop(); au.pause(); au.removeAttribute('src'); au.load(); cur = null; q = []; qi = -1; ana = null; selClip = null; mode = 'audio'; document.title = 'Zyron Music'; closeDeck(); }

/* ---------- tracklist + singles ---------- */
function renderInsert() {
  const n = albums()[idx];
  if (n == null) { $('#insT').textContent = 'Empty case'; $('#insSub').textContent = 'NO TRACKS YET'; $('#insS1').textContent = $('#insS2').textContent = 'ZYRON MUSIC ✦ ZYRON MUSIC';
    $('#tList').innerHTML = `<li class="nil">Tap the empty case to add songs as a new disc. Songs you add are stored on this device.</li>`; return; }
  const L = albumTracks(n);
  $('#insT').textContent = n; $('#insSub').textContent = `TRACKLIST · ${L.length} SONG${L.length === 1 ? '' : 'S'}`;
  $('#insS1').textContent = $('#insS2').textContent = `${n} ✦ ZYRON MUSIC`;
  $('#tList').innerHTML = L.map((t, i) => { const on = cur === t, nc = clips.filter(c => same(c.tid, t.id)).length;
    return `<li><button class="tr${on ? ' on' : ''}" data-id="${esc(t.id)}"><span class="no">${on ? '✦' : String(i + 1).padStart(2, '0')}</span><span><b>${esc(t.title)}</b><small>${esc(t.artist || n)}</small></span>${nc ? `<span class="tag">${nc} CHOP${nc === 1 ? '' : 'S'}</span>` : hasStemsFor.has(t.id) ? '<span class="tag">LAYERS</span>' : '<span></span>'}</button></li>`; }).join('');
}
$('#tList').onclick = e => { const b = e.target.closest('.tr'); if (!b) return; const L = albumTracks(albums()[idx]), i = L.findIndex(t => same(t.id, b.dataset.id));
  if (cur && same(cur.id, b.dataset.id)) { openDeck(); return; } q = L; playIdx(i); };
function renderSingles() {
  const S = singles(); $('#sCount').textContent = `${S.length} CD SINGLE${S.length === 1 ? '' : 'S'}`;
  $('#shelf').innerHTML = S.map(t => `<div class="sg${cur === t ? ' on' : ''}"><button class="sgd" data-id="${esc(t.id)}" aria-label="Play ${esc(t.title)}"><span class="dk"><span class="dsk">${printHTML(trackCover(t), trackHue(t))}</span></span></button><b>${esc(t.title)}</b><small>${esc(t.artist || 'single')}</small><button class="mini" data-c="${esc(t.id)}">COVER</button></div>`).join('')
    + `<div class="sg"><button class="sgd" data-add="1" aria-label="Add singles"><span class="dk"><span class="dsk ghost"><svg viewBox="0 0 100 100"><use href="#star"/></svg></span></span></button><b>+ Add Single</b><small>one song at a time</small></div>`;
}
$('#shelf').onclick = e => { const c = e.target.closest('[data-c]'); if (c) { coverT = { k: 't', id: c.dataset.c }; $('#coverIn').click(); return; }
  const b = e.target.closest('.sgd'); if (!b) return; if (b.dataset.add) { openLoad('single'); return; }
  if (cur && same(cur.id, b.dataset.id)) { openDeck(); return; }
  const S = singles(); q = S; playIdx(S.findIndex(t => same(t.id, b.dataset.id))); };
$('#coverIn').onchange = async e => { const f = e.target.files[0]; e.target.value = ''; if (!f || !coverT) return; const b = await shrink(f);
  if (coverT.k === 'd') { covers.set(coverT.name, b); await putR('d', { name: coverT.name, cover: b }); }
  else { const t = trackById(coverT.id); if (t) { t.cover = b; if (typeof t.id === 'number') await putR('t', t); } }
  coverT = null; render(); renderDeck(); };

/* ---------- home render ---------- */
function render() {
  renderRack(); renderSingles();
  const n = $('#npb');
  if (cur) { n.hidden = false; document.body.classList.add('np'); $('#npT').textContent = cur.title; $('#npA').textContent = cur.artist || (cur.single ? 'single' : cur.disc); setPr($('#npPr'), trackCover(cur), trackHue(cur)); }
  else { n.hidden = true; document.body.classList.remove('np'); }
  spin();
}
function spin() {
  const on = isPlaying();
  $$('.dsk.spin').forEach(e => e.classList.remove('spin'));
  if (on) { $('#npD').classList.add('spin'); $$('#rack .cs.open .tdisc, .sg.on .dk .dsk').forEach(e => e.classList.add('spin')); }
  $$('.ip').forEach(s => s.innerHTML = on ? '<path d="M1 0h3.8v12H1zM7.2 0H11v12H7.2z"/>' : '<path d="M1 0v12l11-6z"/>');
  $('#nPlay').setAttribute('aria-label', on ? 'Pause' : 'Play');
  const n = albums()[idx]; if (n != null) $('#rPlay .t').textContent = cur && !cur.single && cur.disc === n && on ? 'PAUSE' : 'PLAY';
  $$('#pocket .cl').forEach(el => { const c = clips.find(z => same(z.id, el.dataset.id)); const d = el.querySelector('.dsk'); if (d) d.classList.toggle('spin', !!(c && LP.has(c))); });
}
$('#nPlay').onclick = toggle; $('#nNext').onclick = next; $('#npGo').onclick = () => openDeck();

/* ---------- player screen ---------- */
const deck = $('#deck');
function openDeck() { if (!cur) return; deck.classList.add('open'); deck.setAttribute('aria-hidden', 'false'); document.body.classList.add('lock'); if (location.hash !== '#player') location.hash = 'player'; renderDeck(); requestAnimationFrame(sizeMap); }
function closeDeck() { deck.classList.remove('open'); deck.setAttribute('aria-hidden', 'true'); document.body.classList.remove('lock'); if (location.hash === '#player') history.back(); }
addEventListener('hashchange', () => { if (location.hash === '#player') { if (cur && !deck.classList.contains('open')) openDeck(); } else if (deck.classList.contains('open')) { deck.classList.remove('open'); deck.setAttribute('aria-hidden', 'true'); document.body.classList.remove('lock'); } });
$('#dClose').onclick = closeDeck;
$('#dPrev').onclick = prev; $('#dNext').onclick = next;
armed($('#dDel'), 'REMOVE THIS SONG', async () => { if (!cur) return; const t = cur; unload(); await removeTrackData(t); tracks = tracks.filter(x => x !== t); render(); toast('Song removed'); });
function renderDeck() {
  if (!cur) return;
  $('#fTrack').textContent = cur.title; $('#fArtist').textContent = (cur.artist || 'unknown artist') + ' · ' + (cur.single ? 'single' : cur.disc);
  const r = `${cur.title} ✦ ${cur.artist || 'ZYRON MUSIC'} ✦ `, rt = $('#ringT'); rt.textContent = r.repeat(Math.max(1, Math.floor(108 / r.length))); rt.setAttribute('textLength', '274'); rt.setAttribute('lengthAdjust', 'spacing');
  setPr($('#discPr'), trackCover(cur), trackHue(cur));
  $('#bpm').textContent = ana && ana.bpm ? Math.round(ana.bpm) : '—';
  $('#dDel').disabled = false;
  renderLayers(); renderPocket(); renderChop(); renderChain(); sizeMap();
}

/* disc controller: tap = play/pause, spin = scrub, flick = skip */
const disc = $('#disc'); let dg = null, tipSeen = false;
try { tipSeen = localStorage.getItem('zy_tip') === '1'; } catch (e) {}
if (tipSeen) $('#discTip').hidden = true;
const angOf = e => { const r = disc.getBoundingClientRect(); return Math.atan2(e.clientY - (r.top + r.height / 2), e.clientX - (r.left + r.width / 2)) * 180 / Math.PI; };
disc.addEventListener('pointerdown', e => { if (!cur) return; try { disc.setPointerCapture(e.pointerId); } catch (_) {} const a = angOf(e), now = performance.now(); dg = { x0: e.clientX, y0: e.clientY, t0: now, last: a, lastT: now, moved: 0, scrub: false, t: curT() }; disc.classList.add('grab'); });
disc.addEventListener('pointermove', e => { if (!dg) return; const a = angOf(e), now = performance.now(); let d = a - dg.last; if (d > 180) d -= 360; if (d < -180) d += 360; dg.last = a;
  const w = Math.abs(d) / Math.max(1, now - dg.lastT) * 1000; dg.lastT = now; dg.moved += Math.abs(d); if (dg.moved > 14) dg.scrub = true;
  if (dg.scrub) dg.t = clamp(dg.t + d / 90 * Math.max(1, w / 360), 0, dur() || 0); });
function discUp(e, cancel) { if (!dg) return; disc.classList.remove('grab'); const now = performance.now(), dt = now - dg.t0, dx = e.clientX - dg.x0, dy = e.clientY - dg.y0, g = dg; dg = null; if (cancel) return;
  if (dt < 320 && Math.abs(dx) > 60 && Math.abs(dx) > 2 * Math.abs(dy)) { dx < 0 ? next() : prev(); flash(dx < 0 ? 'next' : 'prev'); seenTip(); return; }
  if (g.scrub) { playIfWas(g.t); seenTip(); return; }
  if (dt < 400 && Math.hypot(dx, dy) < 14) { toggle(); flash(isPlaying() ? 'play' : 'pause'); seenTip(); } }
function playIfWas(t) { const was = isPlaying(); seek(t); if (was) { if (mode === 'engine') E.resume(); else au.play().catch(() => {}); } }
disc.addEventListener('pointerup', e => discUp(e, false));
disc.addEventListener('pointercancel', e => discUp(e, true));
disc.addEventListener('keydown', e => { if (e.key === ' ' || e.key === 'Enter') { toggle(); e.preventDefault(); } else if (e.key === 'ArrowRight') { seek(curT() + 5); e.preventDefault(); } else if (e.key === 'ArrowLeft') { seek(curT() - 5); e.preventDefault(); } });
function seenTip() { if (tipSeen) return; tipSeen = true; try { localStorage.setItem('zy_tip', '1'); } catch (e) {} setTimeout(() => $('#discTip').hidden = true, 1500); }
let flashT = null;
function flash(kind) { const s = $('#dState'); const p = { play: '<path d="M1 0v12l11-6z"/>', pause: '<path d="M1 0h3.8v12H1zM7.2 0H11v12H7.2z"/>', next: '<path d="M0 0v12l6-6zM6 0v12l6-6z"/>', prev: '<path d="M12 0v12L6 6zM6 0v12L0 6z"/>' }[kind]; s.innerHTML = `<svg viewBox="0 0 12 12">${p}</svg>`; s.classList.add('show'); clearTimeout(flashT); flashT = setTimeout(() => s.classList.remove('show'), 650); }

/* song map */
const cv = $('#map'), g2 = cv.getContext('2d'); let mapW = 0, mapH = 0, mapMsg = '';
function sizeMap() { const r = cv.getBoundingClientRect(); if (!r.width) return; const d = devicePixelRatio || 1; mapW = r.width; mapH = r.height; cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d); g2.setTransform(d, 0, 0, d, 0, 0); }
const COL = { chorus: ['#f2fcff', '#8fd3f7'], verse: ['#eef2f9', '#8d99b4'], pre: ['#cdd7ea', '#6f7d9c'], intro: ['#4a556e', '#232a39'], outro: ['#4a556e', '#232a39'], bridge: ['#c3d3b6', '#6f8564'], part: ['#b4bfd3', '#5b6780'] };
const TOP = 24;
function rr(x, y, w, h, r) { g2.beginPath(); g2.moveTo(x + r, y); g2.lineTo(x + w - r, y); g2.quadraticCurveTo(x + w, y, x + w, y + r); g2.lineTo(x + w, y + h - r); g2.quadraticCurveTo(x + w, y + h, x + w - r, y + h); g2.lineTo(x + r, y + h); g2.quadraticCurveTo(x, y + h, x, y + h - r); g2.lineTo(x, y + r); g2.quadraticCurveTo(x, y, x + r, y); g2.closePath(); }
let liftFx = null;
function playheadT() { const w = LP.where(); if (w && cur && same(w.c.tid, cur.id)) return w.t; if (dg && dg.scrub) return dg.t; return curT(); }
function drawMap() {
  if (!mapW) sizeMap(); if (!mapW) return;
  const g = g2, D = dur(); g.clearRect(0, 0, mapW, mapH);
  const bot = mapH - 6, h = bot - TOP;
  if (!ana || !D) { g.fillStyle = 'rgba(191,234,255,.07)'; rr(0, TOP, mapW, h, 6); g.fill(); g.fillStyle = '#8f9bb3'; g.font = '12px "Share Tech Mono", monospace'; g.textAlign = 'center'; g.fillText(mapMsg || (cur ? 'Reading the song…' : ''), mapW / 2, TOP + h / 2 + 4); g.textAlign = 'left'; return; }
  const X = t => t / D * mapW, pk = ana.peaks;
  g.font = '600 10px "Chakra Petch", sans-serif';
  for (const s of ana.sections) {
    const x0 = X(s.s) + 1, x1 = X(s.e) - 1, w = x1 - x0; if (w < 1) continue;
    const [c1, c2] = COL[s.kind] || COL.part, gr = g.createLinearGradient(0, TOP, 0, bot); gr.addColorStop(0, c1); gr.addColorStop(1, c2);
    g.fillStyle = gr; rr(x0, TOP, w, h, Math.min(6, w / 2)); g.fill();
    const dark = s.kind === 'intro' || s.kind === 'outro';
    g.fillStyle = dark ? 'rgba(191,234,255,.45)' : 'rgba(13,17,24,.42)';
    for (let x = x0 + 2; x < x1 - 2; x += 3) { const a = pk[Math.min(pk.length - 1, Math.floor(x / mapW * pk.length))] * h * 0.4; g.fillRect(x, TOP + h / 2 - a, 2, Math.max(1, a * 2)); }
    if (liftFx && liftFx.s === s) { const k = 1 - (performance.now() - liftFx.t) / 600; if (k > 0) { g.fillStyle = `rgba(255,255,255,${k * .7})`; rr(x0, TOP, w, h, 6); g.fill(); } else liftFx = null; }
    const star = s.kind === 'chorus' ? '✦ ' : '', base = s.label.toUpperCase();
    const opts = [star + base, star + base.replace(/ \d+$/, ''), star + base.replace(/-?CHORUS/, 'CH').replace(/ \d+$/, ''), star ? '✦' : base.slice(0, 1)];
    const lab = opts.find(o => g.measureText(o).width + 4 < w);
    if (lab) { g.fillStyle = s.kind === 'chorus' ? '#bfeaff' : '#8f9bb3'; g.fillText(lab, x0 + 2, TOP - 8); }
  }
  if (selClip && cur && same(selClip.tid, cur.id)) {
    const a = X(selClip.a), b = X(selClip.b);
    g.fillStyle = 'rgba(191,234,255,.2)'; g.fillRect(a, TOP - 3, b - a, h + 6); g.strokeStyle = '#bfeaff'; g.lineWidth = 2; g.strokeRect(a, TOP - 3, b - a, h + 6);
    g.shadowColor = '#bfeaff'; g.shadowBlur = 10; g.fillStyle = '#fff'; for (const x of [a, b]) { g.fillRect(x - 3, TOP + h / 2 - 16, 6, 32); } g.shadowBlur = 0;
  }
  const x = X(clamp(playheadT(), 0, D));
  g.shadowColor = '#bfeaff'; g.shadowBlur = 8; g.fillStyle = '#fff'; g.fillRect(x - 1, TOP - 6, 2, h + 10);
  g.beginPath(); g.moveTo(x, TOP - 2); g.lineTo(x - 5, TOP - 8); g.lineTo(x, TOP - 14); g.lineTo(x + 5, TOP - 8); g.closePath(); g.fill(); g.shadowBlur = 0;
}
const tAt = x => clamp(x / mapW, 0, 1) * dur();
const secAt = t => ana && ana.sections.find(s => t >= s.s && t < s.e) || (ana && ana.sections[ana.sections.length - 1]);
function snapBeat(t) { if (!ana || !ana.beats || !ana.beats.length) return t; let best = t, bd = Infinity; for (const b of ana.beats) { const d = Math.abs(b - t); if (d < bd) { bd = d; best = b; } } return bd < 0.6 ? best : t; }
let mg = null;
cv.addEventListener('pointerdown', e => {
  if (!cur || !ana) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left; try { cv.setPointerCapture(e.pointerId); } catch (_) {}
  mg = { x0: x, x, held: false, edge: null, id: e.pointerId };
  if (selClip && same(selClip.tid, cur.id)) { const D = dur(), a = selClip.a / D * mapW, b = selClip.b / D * mapW; if (Math.abs(x - a) < 20) mg.edge = 'a'; else if (Math.abs(x - b) < 20) mg.edge = 'b'; }
  if (!mg.edge) mg.timer = setTimeout(() => { if (!mg) return; mg.held = true; lift(secAt(tAt(mg.x0))); }, 450);
});
cv.addEventListener('pointermove', e => { if (!mg) return; const r = cv.getBoundingClientRect(); mg.x = e.clientX - r.left;
  if (mg.edge) { const t = snapBeat(tAt(mg.x)), beat = ana.bpm ? 60 / ana.bpm : 0.5; if (mg.edge === 'a') selClip.a = clamp(t, 0, selClip.b - beat); else selClip.b = clamp(t, selClip.a + beat, dur()); renderChop(); }
  else if (Math.abs(mg.x - mg.x0) > 10) clearTimeout(mg.timer); });
function mapUp(cancel) { if (!mg) return; clearTimeout(mg.timer); const m = mg; mg = null; if (cancel) return;
  if (m.edge) { putR('c', selClip); renderPocket(); if (LP.on) LP.play([selClip]); return; }
  if (!m.held && Math.abs(m.x - m.x0) < 10) { const s = secAt(tAt(m.x)); if (s) { playFrom(s.s); seenMapTip(); } } }
cv.addEventListener('pointerup', () => mapUp(false));
cv.addEventListener('pointercancel', () => mapUp(true));
cv.addEventListener('contextmenu', e => e.preventDefault());
function seenMapTip() { try { localStorage.setItem('zy_mtip', '1'); } catch (e) {} }
async function lift(s) {
  if (!s || !cur) return; try { navigator.vibrate && navigator.vibrate(18); } catch (e) {}
  liftFx = { s, t: performance.now() };
  const c = await addR('c', { tid: cur.id, name: s.label, song: cur.title, a: s.s, b: s.e, L: { ...layers }, added: Date.now() });
  clips.push(c); seenMapTip(); toast(`${s.label} lifted into your Pocket`); selectClip(c, true); renderInsert();
}
function clipLen(c) { const a = anaCache.get(c.tid), d = c.b - c.a; if (a && a.bpm) { const bars = Math.round(d * a.bpm / 60 / 4); if (bars >= 1) return `${bars} BAR${bars === 1 ? '' : 'S'}`; } return Math.round(d) + 's'; }

/* chops */
async function selectClip(c, play) {
  const t = trackById(c.tid); if (!t) return;
  if (cur !== t) { q = t.single ? singles() : albumTracks(t.disc); qi = q.indexOf(t); loadTrack(t, false); }
  au.pause(); if (mode === 'engine') E.pause();
  selClip = c; renderChop(); renderLayers(); renderPocket();
  if (play) { await LP.play([c]); spin(); renderPocket(); syncChopBtns(); }
}
function renderChop() { const box = $('#chop'); if (!selClip) { box.hidden = true; return; } box.hidden = false;
  $('#chopName').textContent = `${selClip.name} · ${selClip.song || ''} · ${clipLen(selClip)} · ${fmt(selClip.a)}–${fmt(selClip.b)}`; syncChopBtns(); }
function syncChopBtns() { const on = !!(selClip && LP.has(selClip)); $('#cLoop').setAttribute('aria-pressed', on); $('#cLoop .t').textContent = on ? 'STOP' : 'PLAY'; }
$('#cLoop').onclick = async () => { if (!selClip) return; if (LP.has(selClip)) LP.stop(); else await LP.play([selClip]); spin(); renderPocket(); syncChopBtns(); };
$('#cExp').onclick = () => selClip && exportList([selClip], `${selClip.name} - ${selClip.song || 'chop'}`);
armed($('#cDel'), 'DELETE', () => { if (!selClip) return; const c = selClip; if (LP.has(c)) LP.stop(); delR('c', c.id); clips = clips.filter(z => z !== c); chain = chain.filter(z => z !== c); selClip = null; renderChop(); renderPocket(); renderChain(); renderLayers(); renderInsert(); spin(); });
$('#cDone').onclick = () => { if (LP.on) LP.stop(); selClip = null; renderChop(); renderLayers(); renderPocket(); spin(); };
function renderPocket() {
  const el = $('#pocket');
  if (!clips.length) { el.innerHTML = '<p class="empty-p">Hold any part of the song map to lift it in here. Chorus, verse, a drum break, anything.</p>'; return; }
  el.innerHTML = clips.slice().sort((a, b) => b.added - a.added).map(c => { const t = trackById(c.tid), u = t ? trackCover(t) : '';
    return `<div class="cl${c === selClip ? ' on' : ''}" data-id="${esc(c.id)}"><button data-id="${esc(c.id)}" aria-label="${esc(c.name)} from ${esc(c.song || '')}"><span class="dsk${LP.has(c) ? ' spin' : ''}">${printHTML(u, t ? trackHue(t) : 200)}</span><b>${esc(c.name)}</b><small>${esc((c.song || '').slice(0, 18))} · ${clipLen(c)}</small></button></div>`; }).join('');
}
$('#pocket').onclick = e => { const b = e.target.closest('button[data-id]'); if (!b) return; const c = clips.find(z => same(z.id, b.dataset.id)); if (!c) return;
  if (chainOn) { chain.push(c); renderChain(); toast(`Added ${c.name} to the chain`); return; }
  if (selClip === c) { if (LP.has(c)) LP.stop(); else LP.play([c]).then(() => { spin(); renderPocket(); syncChopBtns(); }); spin(); renderPocket(); syncChopBtns(); return; }
  selectClip(c, true); };
$('#chainBtn').onclick = () => { chainOn = !chainOn; $('#chainBtn').setAttribute('aria-pressed', chainOn); renderChain(); if (chainOn) toast('Tap chops to line them up'); };
function renderChain() { const box = $('#chain'); box.hidden = !chainOn; if (!chainOn) return;
  const playingChain = LP.on && LP.items.length > 1;
  $('#chainList').innerHTML = chain.length ? chain.map((c, i) => `<span>${esc(c.name)}<button data-i="${i}" aria-label="Remove">×</button></span>`).join('') : '<em>Tap chops in your pocket to line them up.</em>';
  $('#chPlay .t').textContent = playingChain ? 'STOP' : 'PLAY CHAIN'; $('#chPlay').setAttribute('aria-pressed', playingChain); }
$('#chainList').onclick = e => { const b = e.target.closest('button[data-i]'); if (!b) return; chain.splice(+b.dataset.i, 1); renderChain(); };
$('#chPlay').onclick = async () => { if (LP.on && LP.items.length > 1) { LP.stop(); } else if (chain.length) { au.pause(); if (mode === 'engine') E.pause(); await LP.play(chain); } else toast('Add some chops first'); spin(); renderChain(); renderPocket(); syncChopBtns(); };
$('#chExp').onclick = () => chain.length ? exportList(chain, 'Zyron chain') : toast('Add some chops first');
$('#chClr').onclick = () => { if (LP.on && LP.items.length > 1) LP.stop(); chain = []; renderChain(); spin(); };

/* export a chop or chain as a WAV file */
async function exportList(list, name) {
  try {
    toast('Rendering…');
    const items = []; for (const c of list) { const t = trackById(c.tid); if (!t) continue; items.push({ c, mix: await bufFor(t), st: await stemsFor(t.id) }); }
    const SR = 44100, total = items.reduce((s, it) => s + (it.c.b - it.c.a), 0); if (!total) return;
    const oc = new OfflineAudioContext(2, Math.ceil(total * SR) + 64, SR); let w = 0;
    for (const it of items) { const a = it.c.a, d = it.c.b - it.c.a, g = gainsFor(it.st, it.c.L);
      const add = (buf, k) => { if (!buf || Math.abs(g[k]) < 1e-4) return; const s = oc.createBufferSource(); s.buffer = buf; const env = oc.createGain();
        env.gain.setValueAtTime(0, w); env.gain.linearRampToValueAtTime(g[k], w + 0.006); env.gain.setValueAtTime(g[k], w + d - 0.008); env.gain.linearRampToValueAtTime(0, w + d);
        s.connect(env); env.connect(oc.destination); s.start(w, a, d + 0.01); };
      add(it.mix, 'mix'); if (it.st) Object.keys(it.st).forEach(k => add(it.st[k], k)); w += d; }
    const buf = await oc.startRendering(), wav = toWav(buf);
    const fname = name.replace(/[^\p{L}\p{N} _.-]/gu, '').trim().slice(0, 60) || 'Zyron chop';
    const file = new File([wav], fname + '.wav', { type: 'audio/wav' });
    if (navigator.canShare && navigator.canShare({ files: [file] })) { try { await navigator.share({ files: [file], title: fname }); return; } catch (e) { if (e.name === 'AbortError') return; } }
    const a = document.createElement('a'); a.href = URL.createObjectURL(file); a.download = file.name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 5000); toast('Saved ' + file.name);
  } catch (e) { toast('Export failed: ' + (e.message || e)); }
}
function toWav(b) { const ch = b.numberOfChannels, n = b.length, data = new DataView(new ArrayBuffer(44 + n * ch * 2)); const W = (o, s) => { for (let i = 0; i < s.length; i++) data.setUint8(o + i, s.charCodeAt(i)); };
  W(0, 'RIFF'); data.setUint32(4, 36 + n * ch * 2, true); W(8, 'WAVE'); W(12, 'fmt '); data.setUint32(16, 16, true); data.setUint16(20, 1, true); data.setUint16(22, ch, true); data.setUint32(24, b.sampleRate, true); data.setUint32(28, b.sampleRate * ch * 2, true); data.setUint16(32, ch * 2, true); data.setUint16(34, 16, true); W(36, 'data'); data.setUint32(40, n * ch * 2, true);
  const chans = [...Array(ch)].map((_, i) => b.getChannelData(i)); let o = 44; for (let i = 0; i < n; i++) for (let c = 0; c < ch; c++) { data.setInt16(o, clamp(chans[c][i], -1, 1) * 32767, true); o += 2; } return data.buffer; }

/* layers */
function curL() { return selClip ? selClip.L : layers; }
function renderLayers() {
  const el = $('#layers'), st = $('#lStat');
  if (!cur) { el.innerHTML = '<p class="empty-p">Play a song to see its layers.</p>'; st.textContent = ''; return; }
  if (splitJob && same(splitJob.tid, cur.id)) { st.textContent = splitJob.kind === 'quad' ? '4-LAYER SPLITTER' : splitJob.kind === 'duo' ? 'VOCALS + MUSIC' : splitJob.ep ? (splitJob.ep === 'webgpu' ? 'USING GRAPHICS CHIP' : splitJob.low ? 'LOW-MEMORY MODE' : 'USING PROCESSOR') : ''; el.innerHTML = `<div class="split"><p id="spText"></p><div class="pbar"><i id="spBar"></i></div><small id="spEta"></small><div class="pills"><button class="pill" id="spCancel"><span class="f"><i></i><span class="t">CANCEL</span></span></button></div></div>`; $('#spCancel').onclick = cancelSplit; updateSplit(); return; }
  if (!stemsReady()) {
    st.textContent = '';
    let lastCrash = false; try { lastCrash = localStorage.getItem('zy_split') === 'running'; } catch (e) {}
    const crashNote = lastCrash && !splitJob ? '<small style="color:#ffd27a">The last split stopped before it finished: the app closed or the phone ran out of memory.</small>' : '';
    const low = isLow(), dis = splitJob ? ' disabled' : '', busy = splitJob ? '<small>Another song is splitting right now.</small>' : '', err = layerErr ? `<small style="color:#ff8a96">${esc(layerErr)}</small>` : '';
    const btn = (k, label) => `<button class="pill" data-split="${k}"${dis}><span class="f"><i></i><span class="t">${label}</span></span></button>`, mini = (k, label) => `<button class="mini" data-split="${k}"${dis}>${label}</button>`;
    el.innerHTML = low
      ? `<div class="split"><p>Split this song into vocals, drums, bass and the rest (keys, guitar, synths).</p><small>Made for phones: a few minutes per song, runs on this device, nothing is uploaded. The first time downloads about 80 MB.</small>${crashNote}${busy}${err}<div class="pills">${btn('quad', 'SPLIT INTO 4 LAYERS')}</div><div class="pills">${mini('duo', 'QUICK: VOCALS + MUSIC')}${mini('full', 'TRY 6 LAYERS (NEEDS MORE THAN 4 GB)')}</div></div>`
      : `<div class="split"><p>Split this song into vocals, drums, bass, keys, guitar and the rest.</p><small>Runs on this device, nothing is uploaded. The first split downloads a ~140 MB model, then each song takes a few minutes. Keep Zyron open while it works.</small>${crashNote}${busy}${err}<div class="pills">${btn('full', 'SPLIT INTO 6 LAYERS')}</div><div class="pills">${mini('quad', 'LIGHTER: 4 LAYERS')}${mini('duo', 'QUICK: VOCALS + MUSIC')}</div></div>`;
    el.querySelectorAll('[data-split]').forEach(b => b.onclick = () => startSplit(b.dataset.split)); return;
  }
  const L = curL(), keys = visKeys(), solo = keys.filter(k => L[k] === 1).length === 1;
  st.textContent = selClip ? 'EDITING THIS CHOP' : 'SPLIT ON THIS DEVICE';
  el.innerHTML = `<div class="lys">${keys.map(k => `<button class="ly${L[k] ? (solo ? ' solo' : '') : ' off'}" data-k="${k}" aria-pressed="${L[k] === 1}"><i></i><b>${LNAME[k]}</b><small>${subFor(k)}</small></button>`).join('')}<p class="lhint">Tap to mute · hold to hear it alone · hold again for everything</p></div><button class="mini" id="reSplit">SPLIT AGAIN</button>`;
  const rb = $('#reSplit'); if (rb) armedOnce(rb, 'SPLIT AGAIN', async () => { const t = cur; if (!t) return; if (selClip) { LP.stop(); selClip = null; renderChop(); } if (mode === 'engine') toAudio(E.time(), E.playing); await delR('s', t.id); stemMem.delete(t.id); stemBufCache.delete(t.id); stemKind.delete(t.id); hasStemsFor.delete(t.id); layers = allOnL(); renderLayers(); renderInsert(); });
}
let lg = null;
$('#layers').addEventListener('pointerdown', e => { const b = e.target.closest('.ly'); if (!b) return; lg = { k: b.dataset.k, held: false, t: setTimeout(() => { lg.held = true; solo(lg.k); try { navigator.vibrate && navigator.vibrate(12); } catch (_) {} }, 420) }; });
$('#layers').addEventListener('pointerup', e => { if (!lg) return; clearTimeout(lg.t); const g = lg; lg = null; if (!g.held) { const L = curL(); L[g.k] = L[g.k] ? 0 : 1; applyLayers(); } });
$('#layers').addEventListener('pointercancel', () => { if (lg) clearTimeout(lg.t); lg = null; });
$('#layers').addEventListener('contextmenu', e => e.preventDefault());
function solo(k) { const L = curL(), keys = visKeys(); const isSolo = L[k] === 1 && keys.every(z => z === k || L[z] === 0); keys.forEach(z => L[z] = isSolo ? 1 : (z === k ? 1 : 0)); applyLayers(); }
async function loadStems(t) { const r = await stemRec(t.id); if (r) hasStemsFor.add(t.id); if (t === cur) renderLayers(); renderInsert(); }
function updateSplit() { if (!splitJob) return; const tx = $('#spText'), bar = $('#spBar'), eta = $('#spEta'); if (!tx) return; tx.textContent = splitJob.text; bar.style.width = Math.round(splitJob.pct * 100) + '%'; eta.textContent = splitJob.eta != null ? `About ${splitJob.eta > 90 ? Math.round(splitJob.eta / 60) + ' min' : splitJob.eta + ' s'} left · keep Zyron open` : 'Keep Zyron open while it works'; }
async function startSplit(kind) {
  if (!cur || splitJob) return; const t = cur; layerErr = ''; kind = ['full', 'quad', 'duo'].includes(kind) ? kind : 'quad';
  splitJob = { tid: t.id, pct: 0.01, text: 'Preparing the song…', eta: null }; renderLayers();
  let wake = null; try { wake = await navigator.wakeLock.request('screen'); } catch (e) {}
  const mobile = (navigator.userAgentData && navigator.userAgentData.mobile) || /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
  const low = kind !== 'full' || mobile || (navigator.deviceMemory && navigator.deviceMemory <= 4);
  splitJob.low = !!low; splitJob.kind = kind;
  if (low) { // free the player's memory first: the splitter needs every megabyte on a phone
    LP.stop(); if (mode === 'engine') { const tt = E.time(); E.stop(); mode = 'audio'; au.currentTime = tt; } au.pause(); spin();
    E.mix = null; E.mixId = null; E.st = null; E.stId = null; mixCache.clear(); stemBufCache.clear(); stemMem.clear();
  }
  try {
    const oc = new OfflineAudioContext(2, 1, 44100); let b = await oc.decodeAudioData(await t.blob.arrayBuffer());
    let L, R = null;
    if (low && b.numberOfChannels > 1) { const a = b.getChannelData(0), c = b.getChannelData(1); L = new Float32Array(b.length); for (let i = 0; i < L.length; i++) L[i] = 0.5 * (a[i] + c[i]); }
    else { L = b.getChannelData(0).slice(); if (!low) R = (b.numberOfChannels > 1 ? b.getChannelData(1) : b.getChannelData(0)).slice(); }
    b = null;
    // Phones use the processor: the graphics chip can need more memory than a phone allows and take the whole app down.
    // If a graphics-chip attempt ever crashed (flag never cleared), never try it again on this device.
    let gpuFlag = null; try { gpuFlag = localStorage.getItem('zy_gpu'); } catch (e) {}
    const gpu = !low && gpuFlag !== 'trying' && gpuFlag !== 'crashed';
    if (gpuFlag === 'trying') { try { localStorage.setItem('zy_gpu', 'crashed'); } catch (e) {} }
    if (gpu) { try { localStorage.setItem('zy_gpu', 'trying'); } catch (e) {} }
    try { localStorage.setItem('zy_split', 'running'); } catch (e) {}
    const w = new Worker(kind === 'full' ? 'stems.js' : 'light.js', { type: 'module' }); splitJob.worker = w;
    await new Promise((resolve, reject) => {
      splitJob.reject = reject;
      w.onmessage = async e => { const m = e.data;
        if (m.type === 'status') splitJob.text = m.text;
        else if (m.type === 'download') { const pp = m.parts ? ` ${m.part} of ${m.parts}` : ''; splitJob.text = `Downloading the model${pp} (one time) · ${mb(m.got)}${m.total ? ' of ' + mb(m.total) : ''}`; const fr = m.total ? m.got / m.total : 0.5; splitJob.pct = 0.02 + 0.13 * (m.parts ? ((m.part - 1) + fr) / m.parts : fr); }
        else if (m.type === 'backend') { splitJob.ep = m.ep; if (m.ep === 'webgpu') { try { localStorage.setItem('zy_gpu', 'ok'); } catch (e) {} } else if (gpu) { try { localStorage.setItem('zy_gpu', 'crashed'); } catch (e) {} } if (same(t.id, cur && cur.id)) renderLayers(); }
        else if (m.type === 'progress') { splitJob.pct = 0.15 + 0.85 * m.done / m.total; splitJob.text = `Splitting · part ${m.done} of ${m.total}`; splitJob.eta = m.eta; }
        else if (m.type === 'done') { const rec = { id: t.id, sr: m.sr, len: m.len, data: m.stems, secs: m.secs, ep: m.ep, kind: m.kind || 'full' }; await putR('s', rec); stemMem.set(t.id, rec); stemKind.set(t.id, kindOf(rec)); hasStemsFor.add(t.id); resolve(); }
        else if (m.type === 'error') reject(new Error(m.text));
        updateSplit(); };
      w.onerror = e => reject(new Error(e.message || 'The splitter stopped'));
      w.postMessage({ L, R, url: MODEL_URL, gpu, low, kind, quadBase: QUAD_BASE }, R ? [L.buffer, R.buffer] : [L.buffer]);
    });
    toast(kind === 'duo' ? 'Vocals and music ready ✦ tap one to mute it' : 'Layers ready ✦ tap one to mute it');
  } catch (e) { if (!(splitJob && splitJob.cancelled)) layerErr = 'Split failed: ' + (e.message || e); }
  finally { try { localStorage.removeItem('zy_split'); } catch (e) {} try { splitJob && splitJob.worker && splitJob.worker.terminate(); } catch (e) {} try { wake && wake.release(); } catch (e) {} splitJob = null; renderLayers(); renderInsert(); }
}
function cancelSplit() { if (!splitJob) return; splitJob.cancelled = true; try { splitJob.worker && splitJob.worker.terminate(); } catch (e) {} splitJob.reject && splitJob.reject(new Error('cancelled')); }

/* ---------- song analysis ---------- */
let anaWorker = null, anaSeq = 0; const anaWait = new Map(), anaBusy = new Set();
function anaW() { if (!anaWorker) { anaWorker = new Worker('analyze.js'); anaWorker.onmessage = e => { const cb = anaWait.get(e.data.id); anaWait.delete(e.data.id); cb && cb(e.data); }; } return anaWorker; }
async function ensureAnalysis(t) {
  if (anaCache.has(t.id)) { if (t === cur) { ana = anaCache.get(t.id); renderDeck(); } return; }
  const rec = await getR('a', t.id); if (rec) { anaCache.set(t.id, rec); if (t === cur) { ana = rec; renderDeck(); } return; }
  if (anaBusy.has(t.id)) return; anaBusy.add(t.id); if (t === cur) mapMsg = 'Reading the song…';
  try {
    const oc = new OfflineAudioContext(1, 1, 11025), b = await oc.decodeAudioData(await t.blob.arrayBuffer());
    const n = b.length, x = new Float32Array(n); for (let c = 0; c < b.numberOfChannels; c++) { const d = b.getChannelData(c); for (let i = 0; i < n; i++) x[i] += d[i] / b.numberOfChannels; }
    const id = ++anaSeq, res = await new Promise(r => { anaWait.set(id, r); anaW().postMessage({ id, sr: 11025, x }, [x.buffer]); });
    if (!res.ok) throw new Error(res.error);
    const r = { id: t.id, ...res.r }; anaCache.set(t.id, r); putR('a', r); if (t === cur) { ana = r; renderDeck(); }
  } catch (e) { if (t === cur) mapMsg = 'Could not read this song'; }
  finally { anaBusy.delete(t.id); }
}

/* ---------- add music ---------- */
const modal = $('#modal'); let mode2 = 'album';
function openLoad(m) { setMode(m); modal.hidden = false; }
const closeLoad = () => { modal.hidden = true; };
$('#mClose').onclick = closeLoad; modal.onclick = e => { if (e.target === modal) closeLoad(); };
document.addEventListener('keydown', e => { if (e.key === 'Escape') { if (!modal.hidden) closeLoad(); else if (deck.classList.contains('open')) closeDeck(); } });
function setMode(m) { mode2 = m; $('#mAlb').setAttribute('aria-pressed', m === 'album'); $('#mSing').setAttribute('aria-pressed', m === 'single'); $('#dnWrap').hidden = m !== 'album';
  $('#imp').textContent = m === 'album' ? 'Pick the songs for this disc. MP3, M4A, FLAC, WAV or OGG files you own.' : 'Pick songs. Each one becomes its own CD single.'; }
$('#mAlb').onclick = () => setMode('album'); $('#mSing').onclick = () => setMode('single');
const discName = () => ($('#dn').value.trim().replace(/[^\p{L}\p{N} _'&-]/gu, '').trim()) || 'My Disc';
$('#files').onchange = async e => {
  const fs = [...e.target.files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  if (!fs.length) return; const single = mode2 === 'single', d = single ? '' : discName(); let n = 0; const t0 = Date.now();
  for (const f of fs) { const p = parse(f.name); const o = await addR('t', { disc: d, single, title: p.title, artist: p.artist, ord: p.ord, blob: f, added: t0 + n }); tracks.push(o); n++; $('#imp').textContent = `Saving ${n} of ${fs.length}…`; }
  if (!single) sel = d; render(); e.target.value = '';
  $('#imp').textContent = single ? `Added ${n} single${n === 1 ? '' : 's'} to the shelf.` : `Added ${n} song${n === 1 ? '' : 's'} to "${d}".`;
  setTimeout(closeLoad, 900);
};

/* ---------- frame loop ---------- */
function frame() {
  if (deck.classList.contains('open') && cur) {
    const t = playheadT(); $('#tCur').textContent = fmt(t); $('#tDur').textContent = fmt(dur());
    disc.style.transform = `rotate(${(t * 90) % 360}deg)`;
    drawMap();
  }
  requestAnimationFrame(frame);
}

/* ---------- clock, battery ---------- */
function tick() { const d = new Date(); let h = d.getHours(); const ap = h < 12 ? 'AM' : 'PM'; h = h % 12 || 12; $('#hr').textContent = h + ' ' + ap; }
tick(); setInterval(tick, 30000);
let first = Date.now(); try { first = +localStorage.getItem('zy_first') || first; localStorage.setItem('zy_first', first); } catch (e) {}
$('#night').textContent = 'NIGHT ' + (Math.floor((Date.now() - first) / 864e5) + 1);
try { navigator.getBattery().then(b => { const f = () => { const k = Math.max(1, Math.ceil(b.level * 4)); [...$('#cell').children].forEach((c, i) => c.classList.toggle('off', i >= k)); }; f(); b.onlevelchange = f; }).catch(() => {}); } catch (e) {}

/* ---------- offline install ---------- */
if ('serviceWorker' in navigator && location.protocol !== 'file:') { const had = !!navigator.serviceWorker.controller; navigator.serviceWorker.register('sw.js').catch(() => {}); navigator.serviceWorker.addEventListener('controllerchange', () => { if (had) location.reload(); }); }

(async () => {
  db = await openDB();
  try { navigator.storage && navigator.storage.persist && navigator.storage.persist(); } catch (e) {}
  tracks = (await allR('t')) || [];
  ((await allR('d')) || []).forEach(r => covers.set(r.name, r.cover));
  clips = (await allR('c')) || [];
  const sk = await rq('s', 'readonly', s => s.getAllKeys()); (sk || []).forEach(k => hasStemsFor.add(k));
  for (const c of clips) if (!anaCache.has(c.tid)) { const a = await getR('a', c.tid); if (a) anaCache.set(c.tid, a); }
  if (location.hash === '#player') history.replaceState(null, '', location.pathname + location.search);
  render(); requestAnimationFrame(frame);
})();
})();
