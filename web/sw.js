/* Almaty Air AI — service worker: установка на телефон и работа без сети с последним прогнозом.

   Стратегии:
   • страница — сеть, без сети — сохранённая копия (обновление сайта доходит сразу);
   • свои код и стили (?v=N) — кэш: у новой версии новое имя файла, старая не «залипнет»;
   • библиотеки cdnjs (закреплённые версии с SRI) — кэш;
   • данные (forecast.json, model.json, границы, sensor_history.json, verification.json) — сеть, без сети — последняя сохранённая копия;
   • плитки карты — кэш, не больше MAX_TILES (без сети видна уже просмотренная карта города);
   • шрифты — копия из кэша, обновление в фоне;
   • /api/* (локальный FastAPI) — только сеть.
   VERSION и SHELL должны совпадать с index.html — это проверяет тест test_service_worker_precaches_current_assets. */
"use strict";

const VERSION = "31";
const SHELL_CACHE = `shell-v${VERSION}`;
const DATA_CACHE = "data";
const RUNTIME_CACHE = "runtime";
const TILE_CACHE = "tiles";
const MAX_TILES = 400;

const SHELL = [
  "./", "index.html", "manifest.webmanifest",
  `styles.css?v=${VERSION}`, `motion.css?v=${VERSION}`,
  `i18n.js?v=${VERSION}`, `motion.js?v=${VERSION}`, `geo.js?v=${VERSION}`, `app.js?v=${VERSION}`,
  "icons/icon-192.png", "icons/icon-512.png", "icons/maskable-512.png", "icons/apple-touch-icon.png",
];
const CDN = [
  "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css",
  "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js",
];
const DATA = ["data/forecast.json", "data/model.json", "data/districts.geojson"];

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const shell = await caches.open(SHELL_CACHE);
    await shell.addAll(SHELL);
    // CDN — с CORS: ответ не «непрозрачный», браузер сможет проверить SRI и для копии из кэша
    await shell.addAll(CDN.map((u) => new Request(u, { mode: "cors", credentials: "omit" })));
    // данные — по возможности: если сеть моргнула, они попадут в кэш при первом же открытии
    const data = await caches.open(DATA_CACHE);
    await Promise.allSettled(DATA.map((u) => data.add(u)));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k.startsWith("shell-") && k !== SHELL_CACHE).map((k) => caches.delete(k)));
    await self.clients.claim();
  })());
});

async function networkFirst(request, cacheName, fallbackUrl) {
  const cache = await caches.open(cacheName);
  try {
    const res = await fetch(request);
    if (res.ok) cache.put(request, res.clone());
    return res;
  } catch (err) {
    const hit = await cache.match(request, { ignoreSearch: true })
      || (fallbackUrl && await caches.match(fallbackUrl, { ignoreSearch: true }));
    if (hit) return hit;
    throw err;
  }
}

async function cacheFirst(request, cacheName, limit) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(request);
  if (hit) return hit;
  const res = await fetch(request);
  if (res.ok && res.type !== "opaque") {
    await cache.put(request, res.clone());
    if (limit) {
      const keys = await cache.keys();
      for (let i = 0; i < keys.length - limit; i++) await cache.delete(keys[i]);   // самые старые — вон
    }
  }
  return res;
}

async function staleWhileRevalidate(request, cacheName) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(request);
  const fresh = fetch(request).then((res) => {
    if (res.ok && res.type !== "opaque") cache.put(request, res.clone());
    return res;
  }).catch(() => hit);
  return hit || fresh;
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  const sameOrigin = url.origin === self.location.origin;

  if (sameOrigin && url.pathname.includes("/api/")) return;                       // живой API — только сеть
  if (req.mode === "navigate") {
    event.respondWith(networkFirst(req, SHELL_CACHE, "index.html"));
  } else if (sameOrigin && url.pathname.includes("/data/")) {
    event.respondWith(networkFirst(req, DATA_CACHE));
  } else if (sameOrigin) {
    event.respondWith(cacheFirst(req, SHELL_CACHE));
  } else if (url.hostname === "cdnjs.cloudflare.com") {
    event.respondWith(cacheFirst(req, SHELL_CACHE));
  } else if (url.hostname === "server.arcgisonline.com") {
    event.respondWith(cacheFirst(req, TILE_CACHE, MAX_TILES));
  } else if (url.hostname === "fonts.googleapis.com" || url.hostname === "fonts.gstatic.com") {
    event.respondWith(staleWhileRevalidate(req, RUNTIME_CACHE));
  }
});
