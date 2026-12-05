/* Zyron Music service worker: offline app shell, newest version when online,
   and cross-origin isolation headers so the on-device stem splitter can use several CPU threads. */
const CACHE = 'zyron-v5';
const SHELL = ['./', './index.html', './styles.css', './fonts.css', './app.js', './analyze.js', './stems.js', './light.js', './spleeter-core.js', './manifest.webmanifest', './icon-192.png', './icon-512.png'];
self.addEventListener('install', e => { e.waitUntil(caches.open(CACHE).then(c => Promise.all(SHELL.map(f => fetch(f, { cache: 'reload' }).then(r => { if (r.ok) return c.put(f, r); }).catch(() => {})))).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('zyron-v') && k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
const isolate = r => { if (!r || r.type === 'opaque' || r.status === 0) return r; const h = new Headers(r.headers); h.set('Cross-Origin-Opener-Policy', 'same-origin'); h.set('Cross-Origin-Embedder-Policy', 'credentialless'); return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h }); };
const save = (key, res) => { if (res && res.ok) { const cp = res.clone(); caches.open(CACHE).then(c => c.put(key, cp)); } return res; };
self.addEventListener('fetch', e => {
  const req = e.request; const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== location.origin) return;
  if (url.pathname.includes('/vendor/')) { // big runtime files: cache first
    e.respondWith(caches.match(req).then(hit => hit || fetch(req).then(r => save(req, r))).then(isolate));
    return;
  }
  // app files: newest when online (3 s limit), saved copy when offline
  const key = req.mode === 'navigate' ? './index.html' : req;
  const net = fetch(req, { cache: 'no-cache' }).then(r => save(key, r));
  const late = new Promise(r => setTimeout(r, 3000)).then(() => caches.match(key, { ignoreSearch: true }));
  e.respondWith(Promise.race([net, late]).then(r => r || net).catch(() => caches.match(key, { ignoreSearch: true })).then(isolate));
});
