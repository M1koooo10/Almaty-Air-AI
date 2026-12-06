/* Almaty Air AI — фронтенд: карта, ползунок времени, панель района, метрики модели.
   Все числа на странице берутся из data/forecast.json и data/model.json (или из FastAPI). */
(() => {
  "use strict";

  // Категории US EPA (2024) для PM2.5: верхние границы, мкг/м³, и границы индекса AQI.
  const CATS = ["good", "moderate", "usg", "unhealthy", "very_unhealthy", "hazardous"];
  const LIMITS = [9.0, 35.4, 55.4, 125.4, 225.4, Infinity];
  const AQI_RANGES = ["0–50", "51–100", "101–150", "151–200", "201–300", "301+"];
  const DARK_TEXT = new Set(["moderate", "usg"]);
  const css = getComputedStyle(document.documentElement);
  const COLOR = Object.fromEntries(CATS.map((c) => [c, css.getPropertyValue(`--q-${c}`).trim()]));
  // Цвета интерфейса для графиков и карты — из CSS-переменных (палитра задана в styles.css).
  const cssVar = (name) => css.getPropertyValue(name).trim();
  const PAL = {
    ink: cssVar("--ink"), muted: cssVar("--chart-muted"), grid: cssVar("--line"),
    accent: cssVar("--accent"), persist: cssVar("--chart-persist"), accentRgb: cssVar("--accent-rgb"), inkRgb: cssVar("--ink-rgb"),
  };
  const STALE_HOURS = 6;

  const state = { lang: "ru", fc: null, model: null, geo: null, hour: 0, sel: "almaly", timer: null, apiMode: false, snapshot: false };
  const charts = {};
  let map = null, geoLayer = null, sensorLayer = null, youMarker = null;

  const $ = (id) => document.getElementById(id);
  // Анимации (web/motion.js). Если файл не загрузился, сайт работает без них.
  const M = window.Motion || null;
  const animated = () => Boolean(M && !M.reduced && !M.quiet);
  const countHTML = (v, dec, text, from) => (M ? M.num(v, dec, text, from) : text);
  const T = () => window.I18N[state.lang];
  const hasMap = () => typeof window.L !== "undefined";
  const hasCharts = () => typeof window.Chart !== "undefined";
  const catOf = (pm) => CATS[LIMITS.findIndex((l) => Math.floor(Math.max(0, pm) * 10) / 10 <= l)];
  const colorOf = (pm) => COLOR[catOf(pm)];
  const round = (v) => (v == null || Number.isNaN(v) ? "–" : Math.round(v));
  const num = (v, digits) => Number(v).toLocaleString(T().locale === "kk-KZ" ? "ru-RU" : T().locale, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const pmAt = (d, h) => (h === 0 ? d.now.pm25 : d.pm25[h - 1]);
  const districtName = (d) => d.name[state.lang] || d.name.ru;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Время в данных — местное время Алматы без пояса. Форматируем его как UTC, чтобы браузер не сдвигал часы.
  const asDate = (iso) => {
    const [d, t = "00:00"] = iso.split("T");
    const [y, m, dd] = d.split("-").map(Number);
    const [hh, mm] = t.split(":").map(Number);
    return new Date(Date.UTC(y, m - 1, dd, hh, mm));
  };
  // Не во всех браузерах Intl знает казахский — для него форматируем вручную.
  const KK = {
    wdShort: ["Жс", "Дс", "Сс", "Ср", "Бс", "Жм", "Сб"],
    wdLong: ["жексенбі", "дүйсенбі", "сейсенбі", "сәрсенбі", "бейсенбі", "жұма", "сенбі"],
    mon: ["қаң.", "ақп.", "нау.", "сәу.", "мам.", "мау.", "шіл.", "там.", "қыр.", "қаз.", "қар.", "жел."],
  };
  const pad = (n) => String(n).padStart(2, "0");
  const fmtKK = (dt, o) => {
    const p = [];
    if (o.weekday) p.push((o.weekday === "long" ? KK.wdLong : KK.wdShort)[dt.getUTCDay()]);
    if (o.day) p.push(`${dt.getUTCDate()} ${KK.mon[dt.getUTCMonth()]}`);
    if (o.hour) p.push(`${pad(dt.getUTCHours())}:${pad(o.minute ? dt.getUTCMinutes() : 0)}`);
    return p.join(", ");
  };
  const fmt = (iso, opts) => (state.lang === "kk"
    ? fmtKK(asDate(iso), opts)
    : new Intl.DateTimeFormat(T().locale, { timeZone: "UTC", hourCycle: "h23", ...opts }).format(asDate(iso)));
  const fmtFull = (iso) => fmt(iso, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const hhmm = (iso) => iso.slice(11, 16);
  const plusHour = (iso, n = 1) => `${pad((Number(iso.slice(11, 13)) + n) % 24)}:00`;
  const timeAt = (h) => (h === 0 ? state.fc.issue_time : state.fc.times[h - 1]);
  const dayIdx = (iso) => Math.round((asDate(iso.slice(0, 10)) - asDate(state.fc.issue_time.slice(0, 10))) / 864e5);
  const dayWord = (iso) => {
    const w = T().days[dayIdx(iso)];
    return w ? w.toLowerCase() : fmt(iso, { weekday: "long" });
  };

  // ---------- загрузка данных ----------
  async function getJSON(url, timeoutMs = 25000) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch(url, { signal: ctl.signal, cache: "no-cache" });
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
      return await r.json();
    } finally { clearTimeout(t); }
  }

  // FastAPI (локальный запуск) → живой прогноз; GitHub Pages или `python -m http.server` → сохранённый JSON.
  async function loadForecast() {
    if (!location.hostname.endsWith("github.io") && location.protocol !== "file:") {
      let healthy = false;
      try { healthy = (await getJSON("api/health", 4000)).status === "ok"; } catch (_) { /* статический режим */ }
      if (healthy) {
        try {
          const fc = await getJSON("api/forecast", 25000);
          state.apiMode = true;
          // API отвечает сразу, даже если живой пересчёт ещё идёт или источники недоступны: тогда это снимок
          if (fc.service && fc.service.source === "snapshot") {
            state.snapshot = true;
            state.computing = Boolean(fc.service.refreshing);  // свежий прогноз ещё считается на сервере
          }
          return fc;
        } catch (e) {
          console.warn("API недоступен, берём сохранённый прогноз", e);
          state.snapshot = true;
        }
      }
    }
    return getJSON("data/forecast.json");
  }

  // ---------- язык ----------
  function applyLang() {
    const t = T();
    document.documentElement.lang = state.lang;
    document.title = t.doc_title;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const v = t[el.dataset.i18n];
      if (typeof v === "string") el.textContent = v;
    });
    document.querySelectorAll("[data-i18n-aria]").forEach((el) => {
      const v = t[el.dataset.i18nAria];
      if (typeof v === "string") el.setAttribute("aria-label", v);
    });
    if (M) M.refresh();  // заголовки с пословной анимацией (после подстановки текста)
    renderGeoStatus();
    document.querySelectorAll(".lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === state.lang)));
    try { localStorage.setItem("aa-lang", state.lang); } catch (_) { /* приватный режим */ }
    renderScale();
    if (!hasMap()) $("map-fallback").textContent = t.map_fallback;
    if (state.snapshot && !state.fc) $("notice").textContent = t.fresh_snapshot;
    if (state.fc) renderAll();
    else if (state.fcError) showForecastError();
    if (state.model) renderModel();
    else if (state.modelError) showModelError();
  }

  // ---------- hero ----------
  function renderHero() {
    const t = T();
    const c = state.fc.city;
    const pm = c.now.pm25;
    const cat = catOf(pm);
    const pmText = countHTML(Math.round(pm), 0, round(pm));
    const text = c.sensors_in_city > 0 ? t.hero_now(pmText, t.cat[cat], c.sensors_in_city) : t.hero_nosensors(pmText, t.cat[cat]);
    const heroNow = $("hero-now");
    heroNow.innerHTML = `<span class="dot" style="background:${COLOR[cat]}"></span><span>${text}</span>`;
    heroNow.classList.add("is-loaded");
    if (M) {
      M.count(heroNow);
      // частицы в hero: плотность = PM2.5 города, скорость дрейфа = средний ветер по районам
      const winds = state.fc.districts.map((d) => d.weather_now && d.weather_now.wind).filter(Number.isFinite);
      M.air(pm, winds.length ? winds.reduce((a, b) => a + b, 0) / winds.length : NaN);
    }
    // Дымка над городом: чем выше PM2.5, тем выше и плотнее смоговый слой.
    const k = Math.min(1, Math.max(0.08, pm / 80));
    const haze = $("haze");
    const y = 440 - k * 270;
    haze.setAttribute("y", y);
    haze.setAttribute("height", 520 - y);
    haze.style.opacity = (0.35 + 0.65 * k).toFixed(2);
    $("haze-drift").style.opacity = (0.2 + 0.8 * k).toFixed(2);
  }

  // ---------- свежесть данных ----------
  function renderFresh() {
    const t = T();
    const fc = state.fc;
    const ageH = (Date.now() - Date.parse(fc.generated_at)) / 36e5;
    const stale = Number.isFinite(ageH) && ageH > STALE_HOURS;
    const listed = fc.city.sensors_listed ?? fc.city.sensors_total;
    // cams_ok === false: фон CAMS не загрузился, «состояние атмосферы» взято по датчикам как постоянный ряд
    // (без тренда), поэтому прогноз менее точен. Старые снимки без поля cams_ok считаем нормальными.
    const noCams = fc.city.cams_ok === false;
    $("fresh").innerHTML =
      `<span class="badge${stale ? " warn" : ""}"><i class="pulse" aria-hidden="true"></i>${t.fresh_updated(fmtFull(fc.generated_at.slice(0, 16)))}</span>` +
      `<span class="badge">${t.fresh_sensors(fc.city.sensors_total, listed)}</span>` +
      (stale ? `<span class="badge warn">${t.fresh_old(Math.round(ageH))}</span>` : "") +
      (navigator.onLine === false ? `<span class="badge warn">${t.offline_badge}</span>` : "") +
      (noCams ? `<span class="badge warn">${t.fresh_nocams_badge}</span>` : "");
    // Пояснения под заголовком: сохранённый снимок и/или прогноз без фона CAMS (пониженная точность).
    const msgs = [state.snapshot && (state.computing ? t.fresh_computing : t.fresh_snapshot), noCams && t.fresh_nocams].filter(Boolean);
    const notice = $("notice");
    notice.hidden = msgs.length === 0;
    notice.textContent = msgs.join(" ");
  }

  // ---------- карта ----------
  function initMap() {
    if (!hasMap()) {
      $("map").hidden = true;
      $("legend").hidden = true;
      $("map-fallback").hidden = false;
      $("map-fallback").textContent = T().map_fallback;
      return;
    }
    // На телефоне карта не перехватывает вертикальную прокрутку: перетаскивание одним пальцем выключено.
    map = L.map("map", {
      zoomControl: true, scrollWheelZoom: false, attributionControl: true, zoomSnap: 0.25,
      dragging: !L.Browser.mobile, tap: !L.Browser.mobile,
    }).fitBounds([[43.18, 76.77], [43.40, 77.04]]);
    const esri = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas";
    L.tileLayer(`${esri}/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}`, {
      maxZoom: 16,
      attribution: 'Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
      crossOrigin: true,  // CORS: плитки кэшируются service worker'ом обычными ответами (без сети видна просмотренная карта)
    }).addTo(map);
    geoLayer = L.geoJSON(state.geo, {
      style: () => ({ weight: 1.5, color: "#fff", fillOpacity: 0.55 }),
      onEachFeature: (f, layer) => {
        layer.on("click", () => select(f.properties.id));
        layer.on("mouseover", () => layer.setStyle({ weight: 3 }));
        layer.on("mouseout", () => styleDistricts());
      },
    }).addTo(map);
    sensorLayer = L.layerGroup().addTo(map);

    $("legend").innerHTML = CATS.map((c, i) => {
      const lo = i === 0 ? 0 : Math.round(LIMITS[i - 1]);
      const label = i === CATS.length - 1 ? `${lo}+` : `${lo}–${Math.round(LIMITS[i])}`;
      return `<span class="${DARK_TEXT.has(c) ? "dark" : ""}" style="background:${COLOR[c]}">${label}</span>`;
    }).join("");
  }

  const byId = (id) => state.fc.districts.find((d) => d.id === id);

  function styleDistricts() {
    if (!geoLayer) return;
    geoLayer.eachLayer((layer) => {
      const id = layer.feature.properties.id;
      const d = byId(id);
      if (!d) return;
      const pm = pmAt(d, state.hour);
      const isSel = id === state.sel;
      layer.setStyle({ fillColor: colorOf(pm), color: isSel ? PAL.ink : "#fff", weight: isSel ? 3 : 1.5, fillOpacity: 0.6 });
      if (isSel) layer.bringToFront();
      const label = `${esc(districtName(d))}<br>${round(pm)}`;
      if (layer.getTooltip()) layer.setTooltipContent(label);
      else layer.bindTooltip(label, { permanent: true, direction: "center", className: "dist-label" });
    });
  }

  function renderSensors() {
    $("sensor-count").textContent = `(${state.fc.sensors.length})`;
    if (!sensorLayer) return;
    sensorLayer.clearLayers();
    if (!$("show-sensors").checked) return;
    const t = T();
    state.fc.sensors.forEach((s) => {
      const marker = L.circleMarker([s.lat, s.lon], {
        radius: 5, weight: 1.5, color: "#fff", fillColor: colorOf(s.pm25), fillOpacity: 0.95,
      }).bindTooltip(`${esc(s.name)}<br><b>${round(s.pm25)}</b> ${t.unit} · ${t.cat[catOf(s.pm25)]}`)
        .bindPopup(() => sensorPopupHTML(s, state.history), { className: "sensor-pop", maxWidth: 290, minWidth: 250 })
        .addTo(sensorLayer);
      // если история ещё не пришла — окно открывается заново, когда она загрузится (карта сдвинется под его размер)
      marker.on("popupopen", () => {
        if (state.history !== undefined) return;
        loadHistory().then(() => { if (marker.isPopupOpen()) { marker.closePopup(); marker.openPopup(); } });
      });
    });
    loadHistory();   // датчики на карте включены — историю подгружаем заранее, к первому клику она уже есть
  }

  // ---------- история датчика за сутки (снимки из архива прогнозов, scripts/archive_forecast.py) ----------
  const HIST_H = 24;
  let historyLoad = null;
  function loadHistory() {
    historyLoad ||= getJSON("data/sensor_history.json", 10000)
      .then((h) => { state.history = h; })
      .catch(() => { state.history = null; });   // файла нет (архив недоступен) — окно скажет, что истории нет
    return historyLoad;
  }

  // Время показаний датчиков — UTC; на сайте всё в местном времени Алматы (пояс берём из generated_at).
  const tzOffsetMs = () => {
    const m = /([+-])(\d\d):(\d\d)$/.exec(state.fc.generated_at || "");
    return m ? (m[1] === "-" ? -1 : 1) * (Number(m[2]) * 60 + Number(m[3])) * 60000 : 5 * 3600000;
  };
  const localHHMM = (ms) => new Date(ms + tzOffsetMs()).toISOString().slice(11, 16);

  /** Точки [время в мс, PM2.5] за последние HIST_H часов до выпуска прогноза + текущее показание. */
  function sensorPoints(s, hist) {
    const end = Date.parse(state.fc.generated_at);
    const start = end - HIST_H * 3600000;
    const raw = (hist && hist.sensors && hist.sensors[String(s.id)]) || [];
    const pts = raw.map(([iso, v]) => [Date.parse(iso), v]).filter(([ms]) => ms >= start && ms <= end + 600000);
    const nowMs = s.timestamp ? Date.parse(s.timestamp) : NaN;
    if (s.pm25 != null && nowMs >= start && (!pts.length || nowMs > pts[pts.length - 1][0])) pts.push([nowMs, s.pm25]);
    return { pts, start, end };
  }

  function sparkSVG(pts, start, end) {
    const W = 250, H = 92, L0 = 26, R0 = 6, T0 = 6, B0 = 18;
    const top = Math.max(...pts.map((p) => p[1]), LIMITS[1]) * 1.12;   // шкала не мельче «умеренно»
    const x = (ms) => L0 + ((ms - start) / (end - start)) * (W - L0 - R0);
    const y = (v) => T0 + (1 - v / top) * (H - T0 - B0);
    // фон — полосы категорий: видно, в какую зону попадало показание
    let lo = 0;
    const bands = CATS.map((c, i) => {
      const hi = i < LIMITS.length ? LIMITS[i] : top;
      const band = lo < top ? `<rect x="${L0}" width="${W - L0 - R0}" y="${y(Math.min(hi, top)).toFixed(1)}" height="${(y(lo) - y(Math.min(hi, top))).toFixed(1)}" fill="${COLOR[c]}" opacity=".16"/>` : "";
      lo = hi;
      return band;
    }).join("");
    // разрыв линии там, где снимков не было дольше 4 ч
    const segs = [];
    pts.forEach((p, i) => {
      if (!i || p[0] - pts[i - 1][0] > 4 * 3600000) segs.push([]);
      segs[segs.length - 1].push(`${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`);
    });
    const lines = segs.filter((s) => s.length > 1).map((s) => `<polyline points="${s.join(" ")}"/>`).join("");
    const dots = pts.map(([ms, v]) => `<circle cx="${x(ms).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3" fill="${colorOf(v)}"><title>${localHHMM(ms)} — ${round(v)}</title></circle>`).join("");
    const yTicks = [0, Math.round(top / 2), Math.round(top / 1.12)]
      .map((v) => `<text x="${L0 - 4}" y="${(y(v) + 3).toFixed(1)}" text-anchor="end">${v}</text>`).join("");
    const xTicks = [start, (start + end) / 2, end]
      .map((ms, i) => `<text x="${x(ms).toFixed(1)}" y="${H - 4}" text-anchor="${["start", "middle", "end"][i]}">${localHHMM(ms)}</text>`).join("");
    return `<svg class="spark" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(T().sp_title(HIST_H))}">${bands}<g class="spark-line">${lines}</g>${dots}<g class="spark-ax">${yTicks}${xTicks}</g></svg>`;
  }

  function sensorPopupHTML(s, hist) {
    const t = T();
    const d = s.district ? byId(s.district) : null;
    let html = `<div class="sp-name">${esc(s.name)}</div>` +
      `<div class="sp-sub">${d ? esc(districtName(d)) : t.sp_outside}</div>` +
      `<div class="sp-now"><b style="color:${colorOf(s.pm25)}">${round(s.pm25)}</b> ${t.unit} · ${t.cat[catOf(s.pm25)]}</div>`;
    if (hist === undefined) return `${html}<p class="sp-note">${t.sp_loading}</p>`;
    const { pts, start, end } = sensorPoints(s, hist);
    if (pts.length < 2) return `${html}<p class="sp-note">${t.sp_empty}</p>`;
    const vals = pts.map((p) => p[1]);
    html += `<div class="sp-title">${t.sp_title(HIST_H)}</div>${sparkSVG(pts, start, end)}` +
      `<p class="sp-note">${t.sp_range(round(Math.min(...vals)), round(Math.max(...vals)), pts.length)}</p>`;
    return html;
  }

  // ---------- шкала времени ----------
  function renderTicks() {
    $("ticks").innerHTML = [0, 24, 48, 72].map((h) => {
      const label = h === 0 ? T().now : fmt(timeAt(h), { weekday: "short", hour: "2-digit", minute: "2-digit" });
      return `<span style="left:${(h / 72) * 100}%">${label}</span>`;
    }).join("");
  }

  function renderTimeLabel() {
    const t = T();
    $("time-label").textContent = state.hour === 0 ? t.now : `+${state.hour} ${t.hours_short} · ${fmtFull(timeAt(state.hour))}`;
    $("slider").setAttribute("aria-valuetext", $("time-label").textContent);
    $("play").setAttribute("aria-label", state.timer ? t.pause : t.play);
    $("play-icon").setAttribute("d", state.timer ? "M6 5h4v14H6z M14 5h4v14h-4z" : "M7 5 L19 12 L7 19Z");
  }

  function setHour(h) {
    state.hour = h;
    $("slider").value = h;
    renderTimeLabel();
    styleDistricts();
    renderRanking();
    renderPanel(false);
    renderOthers(false);
  }

  // ---------- PM10 и NO₂: прогноз CAMS для всего города ----------
  // Шкалы US EPA: PM10 — мкг/м³ (24-часовая, как ориентир для часовых значений), NO₂ — ppb (часовая).
  const OTHER = {
    pm10: { limits: [54, 154, 254, 354, 424, Infinity], toScale: (v) => Math.floor(v) },
    no2: { limits: [53, 100, 360, 649, 1249, Infinity], toScale: (v) => Math.floor(v / 1.8816) },  // мкг/м³ → ppb
  };
  const otherCat = (pol, v) => CATS[OTHER[pol].limits.findIndex((l) => OTHER[pol].toScale(Math.max(0, v)) <= l)];
  const otherAt = (p, h) => (h === 0 ? p.now : p.series[h - 1]);

  function renderOthers(rebuildChart) {
    const box = $("others");
    const P = state.fc && state.fc.city && state.fc.city.pollutants;
    box.hidden = !P;
    if (!P) return;
    const t = T();
    $("oth-grid").innerHTML = ["pm10", "no2"].map((k) => {
      const v = otherAt(P[k], state.hour);
      const cat = v == null ? null : otherCat(k, v);
      const days = P[k].daily.slice(0, 3).map((d) => {
        const i = dayIdx(d.date);
        const wd = fmt(`${d.date}T12:00`, { weekday: "short" });
        return `<li><span>${t.days[i] || wd}</span><span style="color:${COLOR[d.category]}">●</span> ${t.oth_max(round(d.max))}</li>`;
      }).join("");
      return `<div class="oth-card"><div class="oth-head"><b>${t[`oth_${k}`]}</b>
          ${cat ? `<span class="chip${DARK_TEXT.has(cat) ? " dark" : ""}" style="background:${COLOR[cat]}">${t.cat[cat]}</span>` : ""}</div>
        <div class="oth-val"><b>${round(v)}</b> ${t.unit}</div><ul class="oth-days">${days}</ul></div>`;
    }).join("");
    if (!hasCharts()) return;
    if (!rebuildChart && charts.others) {
      charts.others.options.plugins.nowLine.hour = state.hour;
      charts.others.update("none");
      return;
    }
    if (charts.others) charts.others.destroy();
    const labels = [0, ...state.fc.times.map((_, i) => i + 1)];
    charts.others = new Chart($("oth-chart"), {
      type: "line",
      data: {
        labels,
        datasets: [
          { label: t.oth_pm10, data: [P.pm10.now, ...P.pm10.series], borderColor: PAL.persist, borderWidth: 2, pointRadius: 0, tension: 0.3 },
          { label: t.oth_no2, data: [P.no2.now, ...P.no2.series], borderColor: PAL.ink, borderWidth: 1.6, borderDash: [5, 4], pointRadius: 0, tension: 0.3 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: animated() ? { duration: 700, easing: "easeOutQuart" } : false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "linear", min: 0, max: 72, grid: { display: false },
            ticks: { stepSize: small() ? 24 : 12, maxRotation: 0, font: { size: 11 },
              callback: (v) => (v === 0 ? t.now : fmt(timeAt(v), { weekday: "short", hour: "2-digit" })) } },
          y: { min: 0, grid: { color: PAL.grid }, ticks: { font: { size: 11 } }, title: { display: !small(), text: t.unit, font: { size: 11 } } },
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 18, boxHeight: 2, font: { size: 12 } } },
          tooltip: { callbacks: {
            title: (items) => (items[0].parsed.x === 0 ? t.now : fmtFull(timeAt(items[0].parsed.x))),
            label: (it) => {
              const k = it.datasetIndex === 0 ? "pm10" : "no2";
              return `${it.dataset.label}: ${round(it.parsed.y)} ${t.unit} (${t.cat[otherCat(k, it.parsed.y)]})`;
            },
          } },
          nowLine: { hour: state.hour },
        },
        onClick: (e, _el, chart) => {
          const x = Math.round(chart.scales.x.getValueForPixel(e.x));
          if (x >= 0 && x <= 72) setHour(x);
        },
      },
      plugins: [nowLinePlugin],
    });
  }

  function togglePlay() {
    if (state.timer) { clearInterval(state.timer); state.timer = null; renderTimeLabel(); return; }
    if (state.hour >= 72) setHour(0);
    state.timer = setInterval(() => {
      if (state.hour >= 72) { clearInterval(state.timer); state.timer = null; renderTimeLabel(); return; }
      setHour(state.hour + 1);
    }, 280);
    renderTimeLabel();
  }

  // ---------- рейтинг: от чистого к грязному ----------
  function renderRanking() {
    const t = T();
    const rows = [...state.fc.districts].sort((a, b) => pmAt(a, state.hour) - pmAt(b, state.hour));
    const draw = () => { $("rank").innerHTML = rows.map((d) => {
      const pm = pmAt(d, state.hour);
      const cat = catOf(pm);
      return `<li data-flip="${d.id}"><button type="button" data-id="${d.id}" aria-current="${d.id === state.sel}">
        <span class="rank-name">${esc(districtName(d))}</span>
        <span class="rank-cat${DARK_TEXT.has(cat) ? " dark" : ""}" style="background:${COLOR[cat]}">${t.cat[cat]}</span>
        <span class="rank-val">${round(pm)}</span></button></li>`;
    }).join(""); };
    // Частые обновления (проигрывание прогноза, перетаскивание ползунка) — строки переезжают быстрее и без подсветки.
    const now = performance.now();
    const fast = Boolean(state.timer) || now - (state.lastRankAt || 0) < 400;
    state.lastRankAt = now;
    if (M) M.flip($("rank"), draw, fast ? { duration: 240, highlight: false } : {}); else draw();
  }

  // ---------- шкала категорий ----------
  function renderScale() {
    const t = T();
    let cur = null;
    if (state.fc) cur = catOf(pmAt(byId(state.sel), state.hour));
    $("scale").innerHTML = CATS.map((c, i) => {
      const lo = i === 0 ? "0" : num(LIMITS[i - 1] + 0.1, 1);
      const range = i === CATS.length - 1 ? `${lo}+` : `${lo}–${num(LIMITS[i], 1)}`;
      return `<li class="${c === cur ? "on" : ""}"${c === cur ? ' aria-current="true"' : ""}>
        <i style="background:${COLOR[c]}"></i><span class="s-name">${t.cat[c]}</span>
        <span class="s-pm">${range} ${t.unit}</span><span class="s-aqi">AQI ${AQI_RANGES[i]}</span></li>`;
    }).join("");
  }

  // ---------- приложение (PWA): работа без сети и установка ----------
  function initPwa() {
    // service worker кэширует сайт и последний прогноз (web/sw.js); file:// и старые браузеры — без него
    if ("serviceWorker" in navigator && location.protocol !== "file:") {
      window.addEventListener("load", () => navigator.serviceWorker.register("sw.js").catch(() => { /* сайт работает и без него */ }));
    }
    // сеть пропала или вернулась — обновить значок «нет сети» у свежести прогноза
    const onNet = () => { if (state.fc) renderFresh(); };
    window.addEventListener("online", onNet);
    window.addEventListener("offline", onNet);
    // кнопка «Установить приложение» — только когда браузер сам предлагает установку (Chrome, Edge, Android)
    let deferred = null;
    const btn = $("install-btn");
    window.addEventListener("beforeinstallprompt", (e) => {
      e.preventDefault();
      deferred = e;
      btn.hidden = false;
    });
    btn.addEventListener("click", async () => {
      if (!deferred) return;
      deferred.prompt();
      await deferred.userChoice.catch(() => null);
      deferred = null;
      btn.hidden = true;
    });
    window.addEventListener("appinstalled", () => { btn.hidden = true; });
  }

  // ---------- «Мой район»: геолокация браузера ----------
  // Координаты используются только здесь: район определяется в браузере (web/geo.js), никуда не отправляется
  // и не сохраняется; запоминается, как и при обычном выборе, только id района.
  function renderGeoStatus() {
    const t = T();
    const g = state.geoStatus;
    const el = $("geo-status");
    if (!g) { el.textContent = t.geo_note; el.className = "geo-status muted small"; return; }
    const v = t[g.key];
    el.textContent = typeof v === "function" ? v(g.arg && byId(g.arg) ? districtName(byId(g.arg)) : "") : v;
    el.className = `geo-status small${g.warn ? " warn" : ""}`;
  }

  function locate() {
    const btn = $("geo-btn");
    if (!("geolocation" in navigator) || !state.geo || !window.AirGeo) return;
    state.geoStatus = { key: "geo_locating" };
    renderGeoStatus();
    btn.disabled = true;
    navigator.geolocation.getCurrentPosition((pos) => {
      btn.disabled = false;
      const { latitude: lat, longitude: lon } = pos.coords;
      const id = window.AirGeo.districtOf(lat, lon, state.geo);
      if (map) {
        if (youMarker) youMarker.remove();
        youMarker = L.circleMarker([lat, lon], { radius: 8, weight: 3, color: "#fff", fillColor: PAL.accent, fillOpacity: 1 })
          .bindTooltip(T().geo_you, { direction: "top" }).addTo(map);
      }
      if (!id || !state.fc || !byId(id)) {
        state.geoStatus = { key: "geo_outside", warn: true };
        renderGeoStatus();
        return;
      }
      select(id);
      state.geoStatus = { key: "geo_found", arg: id };
      renderGeoStatus();
      const calm = !M || M.reduced;
      if (map) map.setView([lat, lon], Math.max(map.getZoom(), 12), { animate: !calm });
      // на телефоне панель района ниже карты — показываем её
      if (window.matchMedia("(max-width: 900px)").matches) $("panel").scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
    }, (err) => {
      btn.disabled = false;
      state.geoStatus = { key: err.code === 1 ? "geo_denied" : "geo_error", warn: true };
      renderGeoStatus();
    }, { enableHighAccuracy: false, timeout: 10000, maximumAge: 10 * 60 * 1000 });
  }

  // ---------- панель района ----------
  function select(id) {
    state.sel = id;
    try { localStorage.setItem("aa-district", id); } catch (_) { /* ok */ }
    styleDistricts();
    renderRanking();
    renderPanel(true);
    renderVerification();
  }

  // Бытовые подсказки на 48 часов: лучшее двухчасовое окно днём (07–22) и самое грязное трёхчасовое окно.
  function tips(d) {
    const t = T();
    const times = state.fc.times.slice(0, 48);
    const pm = d.pm25.slice(0, 48);
    const mean = (a, b) => pm.slice(a, b).reduce((s, v) => s + v, 0) / (b - a);
    let best = null;
    for (let i = 0; i + 2 <= pm.length; i++) {
      const h = Number(times[i].slice(11, 13));
      if (h < 7 || h > 20) continue;
      const m = mean(i, i + 2);
      if (!best || m < best.m) best = { i, m };
    }
    let peak = null;
    for (let i = 0; i + 3 <= pm.length; i++) {
      const m = mean(i, i + 3);
      if (!peak || m > peak.m) peak = { i, m, max: Math.max(...pm.slice(i, i + 3)) };
    }
    const out = [];
    if (best) {
      const a = times[best.i];
      out.push(`<li class="tip good">${t.tip_best(t.range(dayWord(a), hhmm(a), plusHour(times[best.i + 1])), round(best.m))}</li>`);
    }
    if (peak) {
      const cat = catOf(peak.max);
      if (cat === "good" || cat === "moderate") {
        out.push(`<li class="tip calm">${t.tip_nopeak(round(Math.max(...pm)))}</li>`);
      } else {
        const a = times[peak.i];
        out.push(`<li class="tip peak">${t.tip_peak(t.range(dayWord(a), hhmm(a), plusHour(times[peak.i + 2])), round(peak.max), t.cat[cat])}</li>`);
      }
    }
    return out.join("");
  }

  function renderPanel(rebuildChart) {
    const t = T();
    const d = byId(state.sel);
    const panel = $("panel");
    // Новая сборка панели (другой район) — каскад появления; смена часа — без повторных анимаций.
    if (rebuildChart && M) M.enter(panel); else if (M) M.settle(panel);
    const pm = pmAt(d, state.hour);
    const cat = catOf(pm);
    $("d-name").textContent = districtName(d);
    const chip = $("d-chip");
    chip.textContent = `${round(pm)} ${t.unit} · ${t.cat[cat]}`;
    chip.style.background = COLOR[cat];
    chip.classList.toggle("dark", DARK_TEXT.has(cat));
    const nowPm = Math.round(d.now.pm25);
    $("d-now").innerHTML = t.d_now(rebuildChart ? countHTML(nowPm, 0, round(d.now.pm25), state.lastNow) : round(d.now.pm25), d.now.sensors);
    if (rebuildChart && M) M.count($("d-now"));
    state.lastNow = nowPm;
    $("d-advice").textContent = t.advice[cat];

    $("d-days").innerHTML = d.daily.slice(0, 3).map((x, di) => {
      const i = dayIdx(x.date);
      const wd = fmt(`${x.date}T12:00`, { weekday: "long" });
      const name = t.days[i] || wd.charAt(0).toUpperCase() + wd.slice(1);
      return `<div class="day" data-tilt style="border-left-color:${colorOf(x.max)};--i:${di}"><div class="dn">${name}</div>
        <div class="dv">${t.day_val(round(x.mean), round(x.max))}</div>${x.p_usg_max != null
          ? `<div class="dr${x.p_usg_max >= 0.5 ? " hi" : ""}">${t.day_risk(Math.round(x.p_usg_max * 100))}</div>` : ""}</div>`;
    }).join("");

    $("d-tips").innerHTML = tips(d);
    // Кнопка подписки на уведомления: ссылка t.me/<бот>?start=<район> сразу подписывает на открытый район.
    const tg = state.fc.notify && state.fc.notify.telegram;
    const tgLink = $("tg-link");
    tgLink.hidden = !tg;
    if (tg) {
      tgLink.href = `${tg}?start=${encodeURIComponent(d.id)}`;
      $("tg-text").textContent = t.notify_btn(districtName(d));
    }
    $("d-tips").querySelectorAll(".tip").forEach((el, i) => el.style.setProperty("--i", i));

    const f = d.explain.factors.filter((x) => Math.abs(x.effect_pct) >= 1).slice(0, 6);
    const maxAbs = Math.max(15, ...f.map((x) => Math.abs(x.effect_pct)));
    $("d-factors").innerHTML = f.map((x, fi) => {
      const w = (Math.abs(x.effect_pct) / maxAbs) * 50;
      const up = x.effect_pct > 0;
      const style = (up ? `left:50%;width:${w}%;background:${COLOR.unhealthy};transform-origin:left` : `right:50%;width:${w}%;background:${COLOR.good};transform-origin:right`) + `;--i:${fi}`;
      return `<li><span>${t.factors[x.factor] || x.factor}</span><span class="fbar"><i style="${style}"></i></span>
        <span class="fval">${up ? "+" : "−"}${Math.abs(x.effect_pct).toFixed(0)}%</span></li>`;
    }).join("");

    const w = d.weather_now;
    $("d-weather").textContent = w && w.temp != null ? t.weather({ ...w, temp: round(w.temp), wind: round(w.wind), rh: round(w.rh), blh: round(w.blh) }) : "";

    renderScale();
    if (!hasCharts()) return;
    if (rebuildChart || !charts.district) buildDistrictChart(d);
    else { charts.district.options.plugins.nowLine.hour = state.hour; charts.district.update("none"); }
  }

  // Плагины Chart.js: цветные полосы AQI и вертикальная линия выбранного часа.
  const bandsPlugin = {
    id: "aqiBands",
    beforeDatasetsDraw(chart) {
      const { ctx, chartArea: a, scales: { y } } = chart;
      ctx.save();
      let lo = 0;
      LIMITS.forEach((hi, i) => {
        if (lo < y.max) {
          const top = y.getPixelForValue(Math.min(hi, y.max));
          const bot = y.getPixelForValue(lo);
          ctx.fillStyle = `${COLOR[CATS[i]]}26`;
          ctx.fillRect(a.left, top, a.right - a.left, bot - top);
        }
        lo = hi;
      });
      ctx.restore();
    },
  };
  const nowLinePlugin = {
    id: "nowLine",
    afterDatasetsDraw(chart, _args, opts) {
      const { ctx, chartArea: a, scales: { x } } = chart;
      const px = x.getPixelForValue(opts.hour);
      ctx.save();
      ctx.strokeStyle = PAL.ink;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
      ctx.restore();
    },
  };
  const small = () => window.matchMedia("(max-width: 480px)").matches;

  function buildDistrictChart(d) {
    const t = T();
    if (charts.district) charts.district.destroy();
    const labels = [0, ...state.fc.times.map((_, i) => i + 1)];
    const data = [d.now.pm25, ...d.pm25];
    const showModel = Math.abs(d.sensor_ratio - 1) > 0.05;
    // Интервал 80% (если в прогнозе есть): полоса между нижней и верхней границей. «Сейчас» — без разброса.
    const hasBand = Array.isArray(d.pm25_lo) && Array.isArray(d.pm25_hi);
    const band = hasBand ? [
      { label: "lo", bandRole: "lo", data: [d.now.pm25, ...d.pm25_lo], borderWidth: 0, pointRadius: 0, tension: 0.3, fill: false },
      { label: t.chart_band, bandRole: "hi", data: [d.now.pm25, ...d.pm25_hi], borderWidth: 0, pointRadius: 0, tension: 0.3,
        fill: "-1", backgroundColor: `rgba(${PAL.inkRgb}, .13)`, borderColor: `rgba(${PAL.inkRgb}, .13)` },
    ] : [];
    const max = Math.max(...data, ...(showModel ? d.model_only : []), ...(hasBand ? d.pm25_hi : [])) * 1.1;
    charts.district = new Chart($("d-chart"), {
      type: "line",
      data: {
        labels,
        datasets: [
          ...band,
          { label: t.chart_pm, data, borderColor: PAL.ink, borderWidth: 2.2, pointRadius: 0, tension: 0.3,
            segment: { borderColor: (c) => colorOf((c.p0.parsed.y + c.p1.parsed.y) / 2) } },
          ...(showModel ? [{ label: t.chart_model, data: [null, ...d.model_only], borderColor: PAL.muted,
            borderDash: [5, 4], borderWidth: 1.4, pointRadius: 0, tension: 0.3 }] : []),
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        animation: animated() ? { duration: 800, easing: "easeOutQuart" } : false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "linear", min: 0, max: 72, grid: { display: false },
            ticks: { stepSize: small() ? 24 : 12, maxRotation: 0, font: { size: 11 },
              callback: (v) => (v === 0 ? t.now : fmt(timeAt(v), { weekday: "short", hour: "2-digit" })) } },
          y: { min: 0, max: Math.max(40, Math.ceil(max / 10) * 10), grid: { color: PAL.grid }, ticks: { font: { size: 11 } },
            title: { display: !small(), text: t.unit, font: { size: 11 } } },
        },
        plugins: {
          legend: { display: showModel || hasBand, position: "bottom",
            labels: { boxWidth: 18, boxHeight: 8, font: { size: 12 }, filter: (item, cd) => cd.datasets[item.datasetIndex].bandRole !== "lo" } },
          tooltip: {
            filter: (it) => it.dataset.bandRole !== "lo" && !(it.dataset.bandRole === "hi" && it.parsed.x === 0),
            callbacks: {
              title: (items) => (items[0].parsed.x === 0 ? t.now : fmtFull(timeAt(items[0].parsed.x))),
              label: (it) => (it.dataset.bandRole === "hi"
                ? `${t.chart_band}: ${round(d.pm25_lo[it.parsed.x - 1])}–${round(d.pm25_hi[it.parsed.x - 1])}`
                : `${it.dataset.label}: ${round(it.parsed.y)} (${t.cat[catOf(it.parsed.y)]})`),
            },
          },
          nowLine: { hour: state.hour },
        },
        onClick: (e, _el, chart) => {
          const x = Math.round(chart.scales.x.getValueForPixel(e.x));
          if (x >= 0 && x <= 72) setHour(x);
        },
      },
      plugins: [bandsPlugin, nowLinePlugin],
    });
  }

  // Разброс районов: на сколько % самый грязный район выше самого чистого.
  const spread = (i) => {
    const v = state.fc.districts.map((d) => d.pm25[i]);
    return Math.round((Math.max(...v) / Math.max(0.1, Math.min(...v)) - 1) * 100);
  };

  // ---------- блок «как работает» ----------
  function renderModel() {
    const t = T();
    const m = state.model;
    const w = m.blend.weights;
    $("p3-d").textContent = t.p3_d(Math.round((w["1"] ?? 0) * 100), Math.round((w["2"] ?? 0) * 100));
    if (state.fc) $("f-text").textContent = t.f_text(spread(0), spread(71));
    // Честная ошибка: на прогнозной погоде (если посчитана), а не при «идеально известной» погоде.
    const fw = m.test_forecast_weather;
    const honest = fw ? [fw.overall.hybrid.mae, fw.winter.hybrid.mae] : [m.test_overall.hybrid.mae, m.test_winter.hybrid.mae];
    $("eth-1").textContent = t.eth_1(num(honest[0], 2), num(honest[1], 2));
    const iv = m.intervals && m.intervals.test;
    if (iv) {
      $("m-int").textContent = t.m_int(Math.round(iv.coverage * 100), Math.round((iv.coverage_winter ?? iv.coverage) * 100),
        num(iv.width_median, 0), num(iv.width_median_winter ?? iv.width_median, 0), num(iv.brier_skill, 2));
      $("m-int").hidden = false;
    }
    if (fw) {
      const h72 = fw.by_horizon.find((r) => r.h === 72);
      $("m-fw").textContent = t.m_fw(num(fw.overall.hybrid_ideal_weather.mae, 2), num(fw.overall.hybrid.mae, 2),
        num(fw.winter.hybrid_ideal_weather.mae, 2), num(fw.winter.hybrid.mae, 2),
        num(h72.hybrid_ideal_weather, 2), num(h72.hybrid, 2));
      $("m-fw").hidden = false;
    }

    $("m-split").innerHTML = ["train", "validation", "test"].map((k) =>
      `<div data-tilt><dt>${t.m_split[k]}</dt><dd>${m.split[k].replace("→", "–")}</dd></div>`).join("");
    $("m-gap").textContent = t.m_gap(m.split.gap_hours);

    const rows = ["hybrid", "catboost", "persistence", "climatology"];
    const o = m.test_overall, wi = m.test_winter;
    $("m-table").innerHTML = `<thead><tr>${t.m_head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>` +
      rows.map((k) => `<tr class="${k === "hybrid" ? "best" : ""}"><th scope="row">${t.m_rows[k]}</th>
        <td>${countHTML(o[k].mae, 2, num(o[k].mae, 2))}</td><td>${countHTML(wi[k].mae, 2, num(wi[k].mae, 2))}</td>
        <td>${countHTML(Math.round(o[k].aqi_category_accuracy * 100), 0, Math.round(o[k].aqi_category_accuracy * 100))}%</td>
        <td>${countHTML(o[k].aqi_category_macro_f1, 2, num(o[k].aqi_category_macro_f1, 2))}</td></tr>`).join("") + "</tbody>";
    if (M) M.count($("m-table"));

    const byH = m.test_by_horizon;
    const h1 = byH.find((r) => r.h === 1) || byH[0];
    const allBest = byH.every((r) => r.hybrid <= Math.min(r.catboost, r.persistence, r.climatology) + 0.005);
    $("h-note").textContent = t.h_note(num(h1.hybrid, 2), num(h1.persistence, 2), num(h1.catboost, 2), allBest);

    const imp = m.importance.slice(0, 12);
    const top = imp[0].importance;
    $("imp").innerHTML = imp.map((r, i) => `<li style="--i:${i}"><span>${r.label[state.lang] || r.label.ru}</span>
      <span class="bar"><i style="width:${(r.importance / top) * 100}%"></i></span><span class="v">${num(r.importance, 1)}</span></li>`).join("");

    if (!hasCharts()) return;
    if (M && !state.metricChartsShown) {
      if (!state.metricChartsPending) {
        state.metricChartsPending = true;
        M.whenVisible($("h-chart"), () => { state.metricChartsShown = true; buildMetricCharts(!M.reduced); });
      }
      return;
    }
    buildMetricCharts(false);
  }

  function buildMetricCharts(animate) {
    const t = T();
    const m = state.model;
    const byH = m.test_by_horizon;
    const anim = animate ? { duration: 1100, easing: "easeOutQuart" } : false;
    const { ink, muted: grey, persist: haze, accent } = PAL;
    const legend = { position: "bottom", labels: { boxWidth: 18, boxHeight: 2, font: { size: small() ? 11 : 12 } } };
    if (charts.h) charts.h.destroy();
    charts.h = new Chart($("h-chart"), {
      type: "line",
      data: {
        labels: byH.map((r) => r.h),
        datasets: [
          { label: t.m_rows.hybrid, data: byH.map((r) => r.hybrid), borderColor: accent, backgroundColor: accent, borderWidth: 3, pointRadius: 2 },
          { label: t.m_rows.catboost, data: byH.map((r) => r.catboost), borderColor: ink, backgroundColor: ink, borderDash: [2, 3], borderWidth: 1.6, pointRadius: 0 },
          { label: t.m_rows.persistence, data: byH.map((r) => r.persistence), borderColor: haze, backgroundColor: haze, borderWidth: 1.6, pointRadius: 0 },
          { label: t.m_rows.climatology, data: byH.map((r) => r.climatology), borderColor: grey, backgroundColor: grey, borderDash: [6, 4], borderWidth: 1.6, pointRadius: 0 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: anim,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "linear", min: 1, max: 72, title: { display: true, text: t.h_axis }, ticks: { stepSize: 12 }, grid: { display: false } },
          y: { min: 0, title: { display: true, text: t.mae_axis }, grid: { color: PAL.grid } },
        },
        plugins: {
          legend,
          tooltip: { callbacks: {
            title: (it) => `+${it[0].parsed.x} ${t.hours_short}`,
            label: (it) => `${it.dataset.label}: ${num(it.parsed.y, 2)} ${t.unit}`,
          } },
        },
      },
    });

    const ex = m.example_winter_24h;
    if (charts.ex) charts.ex.destroy();
    charts.ex = new Chart($("ex-chart"), {
      type: "line",
      data: {
        labels: ex.t,
        datasets: [
          { label: t.ex_actual, data: ex.actual, borderColor: ink, backgroundColor: ink, borderWidth: 1.8, pointRadius: 0, tension: 0.2 },
          { label: t.ex_fc, data: ex.forecast, borderColor: accent, backgroundColor: accent, borderWidth: 1.8, pointRadius: 0, tension: 0.2 },
          { label: t.ex_pers, data: ex.persistence, borderColor: haze, backgroundColor: haze, borderWidth: 1, pointRadius: 0, hidden: true },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: anim,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { ticks: { maxTicksLimit: small() ? 4 : 8, maxRotation: 0, callback: (_v, i) => fmt(ex.t[i], { day: "numeric", month: "short" }) }, grid: { display: false } },
          y: { min: 0, title: { display: true, text: t.chart_pm }, grid: { color: PAL.grid } },
        },
        plugins: {
          legend,
          tooltip: { callbacks: {
            title: (it) => fmtFull(ex.t[it[0].dataIndex]),
            label: (it) => `${it.dataset.label}: ${round(it.parsed.y)} ${t.unit}`,
          } },
        },
      },
    });
  }

  // ---------- прогноз против факта (data/verification.json, пишет scripts/archive_forecast.py) ----------
  const VF_FEW_DAYS = 14;   // меньше двух недель архива — честно предупреждаем, что выводы делать рано
  function renderVerification() {
    const box = $("vf");
    const v = state.vf;
    if (v === undefined) return;          // ещё грузится
    const t = T();
    box.hidden = false;
    if (!v || !v.pairs) {
      ["vf-lead", "vf-cards", "vf-dname", "vf-table"].forEach((id) => { $(id).innerHTML = ""; });
      $("vf-chart").parentElement.hidden = true;
      $("vf-note").textContent = t.vf_none;
      return;
    }
    const [a, b] = v.period;
    $("vf-lead").textContent = t.vf_lead(fmtFull(a), fmtFull(b), v.records, v.pairs.toLocaleString(t.locale === "kk-KZ" ? "ru-RU" : t.locale));
    const keys = ["forecast", "model_only", "persistence"];
    const best = keys.reduce((x, k) => (v.overall[k] < v.overall[x] ? k : x), keys[0]);
    $("vf-cards").innerHTML = keys.map((k) => `<div class="vf-card${k === best ? " best" : ""}"><b>${num(v.overall[k], 1)}</b><span>${t.vf_cards[k]}</span></div>`).join("") +
      `<p class="muted small vf-cap">${t.vf_mae}</p>`;

    const spanH = Math.round((asDate(b) - asDate(a)) / 3600000);
    const span = spanH >= 48 ? t.vf_days(Math.round(spanH / 24)) : t.vf_hours(spanH);
    $("vf-note").textContent = `${spanH < VF_FEW_DAYS * 24 ? `${t.vf_few(span)} ` : ""}${t.vf_note}`;

    const ids = Object.keys(v.by_district || {});
    const name = (id) => { const d = state.fc && byId(id); return d ? districtName(d) : id; };
    $("vf-table").innerHTML = `<thead><tr>${t.vf_cols.map((c) => `<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>${
      ids.map((id) => {
        const r = v.by_district[id];
        const win = keys.reduce((x, k) => (r[k] != null && r[k] < r[x] ? k : x), keys[0]);
        return `<tr data-id="${esc(id)}" class="${id === state.sel ? "sel" : ""}"><th scope="row">${esc(name(id))}</th><td>${r.n}</td>${
          keys.map((k) => `<td class="${k === win ? "win" : ""}">${r[k] == null ? "–" : num(r[k], 1)}</td>`).join("")}</tr>`;
      }).join("")}</tbody>`;

    const series = (v.series && v.series.districts && v.series.districts[state.sel]) || [];
    $("vf-dname").textContent = t.vf_chart(name(state.sel));
    $("vf-chart").parentElement.hidden = !hasCharts() || !series.length;
    if (!hasCharts() || !series.length) return;
    const leads = v.series.leads;
    const { ink, persist: haze, accent } = PAL;
    const styles = [{ color: accent, dash: [] }, { color: haze, dash: [5, 4] }];
    // ось времени — настоящие часы: пропуски между выпусками видны, а не схлопываются
    const t0 = asDate(series[0][0]);
    const hx = (iso) => Math.round((asDate(iso) - t0) / 3600000);
    const isoAt = (x) => new Date(t0.getTime() + x * 3600000).toISOString().slice(0, 16);
    // разрыв линии там, где снимков не было дольше 4 ч: не рисуем того, чего не измеряли
    const pts = (col) => series.filter((p) => p[col] != null).map((p) => ({ x: hx(p[0]), y: p[col] }))
      .flatMap((pt, i, arr) => (i && pt.x - arr[i - 1].x > 4 ? [{ x: pt.x - 1, y: null }, pt] : [pt]));
    if (charts.vf) charts.vf.destroy();
    charts.vf = new Chart($("vf-chart"), {
      type: "line",
      data: {
        datasets: [
          { label: t.vf_fact, data: pts(1), borderColor: ink, backgroundColor: ink, borderWidth: 2, pointRadius: 3, tension: 0.2 },
          ...leads.map((h, i) => ({
            label: t.vf_lead_lbl(h), data: pts(2 + i),
            borderColor: styles[i % 2].color, backgroundColor: styles[i % 2].color, borderDash: styles[i % 2].dash,
            borderWidth: 2, pointRadius: 2, tension: 0.2,
          })).filter((ds) => ds.data.length),   // выпусков с такой заблаговременностью ещё нет — линии нет
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: animated() ? { duration: 700, easing: "easeOutQuart" } : false,
        interaction: { mode: "x", intersect: false },
        scales: {
          x: { type: "linear", min: 0, max: hx(series[series.length - 1][0]), grid: { display: false },
            ticks: { maxTicksLimit: small() ? 4 : 7, maxRotation: 0, font: { size: 11 }, stepSize: 3,
              callback: (x) => fmt(isoAt(x), { weekday: "short", hour: "2-digit" }) } },
          y: { min: 0, grid: { color: PAL.grid }, title: { display: !small(), text: t.chart_pm, font: { size: 11 } } },
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 18, boxHeight: 2, font: { size: small() ? 11 : 12 } } },
          tooltip: { callbacks: {
            title: (it) => fmtFull(isoAt(it[0].parsed.x)),
            label: (it) => `${it.dataset.label}: ${it.parsed.y == null ? "–" : round(it.parsed.y)} ${t.unit}`,
          } },
        },
      },
    });
  }

  function renderAll() {
    renderVerification();
    renderHero();
    renderFresh();
    renderTicks();
    renderTimeLabel();
    styleDistricts();
    renderSensors();
    renderRanking();
    renderPanel(true);
    renderOthers(true);
    renderApiExample();
  }

  // ---------- ошибки: вместо «вечных» скелетонов — понятный текст ----------
  function showForecastError() {
    const t = T();
    const msg = `<span class="error-text">${t.err_load}</span>`;
    $("hero-now").innerHTML = msg;
    $("fresh").innerHTML = "";
    $("rank").innerHTML = "";
    $("d-name").textContent = "";
    $("d-now").innerHTML = msg;
    $("ticks").innerHTML = "";
    const notice = $("notice");
    notice.hidden = false;
    notice.textContent = t.err_load;
  }
  function showModelError() {
    const t = T();
    $("m-split").innerHTML = `<div><dd class="error-text">${t.err_model}</dd></div>`;
    $("eth-1").textContent = t.err_model;
  }

  // ---------- окно «API и данные» ----------
  function renderApiExample() {
    const fc = state.fc;
    const d = fc.districts[0];
    const cut = (a, n = 3) => [...a.slice(0, n), "…"];
    const sample = {
      generated_at: fc.generated_at,
      issue_time: fc.issue_time,
      timezone: fc.timezone,
      times: cut(fc.times),
      city: { now: fc.city.now, sensors_total: fc.city.sensors_total, sensors_listed: fc.city.sensors_listed },
      districts: [{ id: d.id, name: d.name, now: d.now, pm25: cut(d.pm25), peak: d.peak, daily: [d.daily[0], "…"] }, "…"],
      sensors: [fc.sensors[0], "…"],
    };
    $("api-example").textContent = JSON.stringify(sample, null, 2);
  }

  function initDialog() {
    const dlg = $("api-dialog");
    const open = () => (M ? M.openDialog(dlg) : (typeof dlg.showModal === "function" ? dlg.showModal() : dlg.setAttribute("open", "")));
    const close = () => (M ? M.closeDialog(dlg) : (typeof dlg.close === "function" ? dlg.close() : dlg.removeAttribute("open")));
    $("api-open").addEventListener("click", open);
    $("api-close").addEventListener("click", close);
    // Клик по затемнённому фону и Esc закрывают окно — с анимацией закрытия.
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  }

  // ---------- старт ----------
  async function start() {
    try {
      const saved = localStorage.getItem("aa-lang");
      if (saved && window.I18N[saved]) state.lang = saved;
      const sd = localStorage.getItem("aa-district");
      if (sd) state.sel = sd;
    } catch (_) { /* ok */ }

    if (!hasCharts()) document.querySelectorAll(".chart-box").forEach((el) => { el.hidden = true; });
    else { Chart.defaults.color = cssVar("--ink-2"); Chart.defaults.borderColor = PAL.grid; }
    document.querySelectorAll(".lang button").forEach((b) => b.addEventListener("click", () => {
      if (b.dataset.lang === state.lang) return;
      const go = () => { state.lang = b.dataset.lang; applyLang(); };
      if (M) M.transition(go); else go();
    }));
    $("slider").addEventListener("input", (e) => setHour(Number(e.target.value)));
    $("play").addEventListener("click", togglePlay);
    $("show-sensors").addEventListener("change", renderSensors);
    $("geo-btn").addEventListener("click", locate);
    initPwa();
    $("rank").addEventListener("click", (e) => { const b = e.target.closest("button[data-id]"); if (b) select(b.dataset.id); });
    $("vf-table").addEventListener("click", (e) => { const r = e.target.closest("tr[data-id]"); if (r && state.fc && byId(r.dataset.id)) select(r.dataset.id); });
    initDialog();
    applyLang();

    const fcTask = (async () => {
      try {
        const [geo, fc] = await Promise.all([getJSON("data/districts.geojson").catch(() => null), loadForecast()]);
        state.geo = geo; state.fc = fc;
        if (!byId(state.sel)) state.sel = fc.districts[0].id;
        if (geo) initMap(); else { $("map").hidden = true; $("map-fallback").hidden = false; $("map-fallback").textContent = T().map_fallback; }
        // «Мой район» — только если браузер умеет геолокацию и границы районов загрузились
        $("geo-row").hidden = !(geo && "geolocation" in navigator && window.AirGeo);
        renderAll();
        if (state.model) $("f-text").textContent = T().f_text(spread(0), spread(71));
      } catch (e) {
        console.error(e);
        state.fcError = true;
        showForecastError();
      }
    })();
    const modelTask = (async () => {
      try {
        state.model = await getJSON("data/model.json");
        renderModel();  // метрики не ждут прогноза: живой пересчёт в FastAPI может идти десятки секунд
      } catch (e) {
        console.error(e);
        state.modelError = true;
        showModelError();
      }
    })();
    // сверка с датчиками не мешает остальному: нет файла — блок честно скажет, что её пока нет
    const vfTask = getJSON("data/verification.json", 10000)
      .then((v) => { state.vf = v; }, () => { state.vf = null; })
      .then(() => renderVerification());
    await Promise.all([fcTask, modelTask, vfTask]);
  }

  start();
})();
