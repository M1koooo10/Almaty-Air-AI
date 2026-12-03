/* Almaty Air AI — фронтенд: карта, ползунок времени, панель района, метрики модели */
(() => {
  "use strict";

  const CATS = ["good", "moderate", "usg", "unhealthy", "very_unhealthy", "hazardous"];
  const LIMITS = [9.0, 35.4, 55.4, 125.4, 225.4, Infinity];
  const DARK_TEXT = new Set(["moderate", "usg"]);
  const css = getComputedStyle(document.documentElement);
  const COLOR = Object.fromEntries(CATS.map((c) => [c, css.getPropertyValue(`--q-${c}`).trim()]));

  const state = { lang: "ru", fc: null, model: null, geo: null, hour: 0, sel: "almaly", timer: null, apiMode: false };
  const charts = {};
  let map, geoLayer, sensorLayer;

  const $ = (id) => document.getElementById(id);
  const T = () => window.I18N[state.lang];
  const catOf = (pm) => CATS[LIMITS.findIndex((l) => Math.floor(Math.max(0, pm) * 10) / 10 <= l)];
  const colorOf = (pm) => COLOR[catOf(pm)];
  const round = (v) => (v == null ? "—" : Math.round(v));
  const pmAt = (d, h) => (h === 0 ? d.now.pm25 : d.pm25[h - 1]);
  const districtName = (d) => d.name[state.lang] || d.name.ru;

  // Время приходит как локальное время Алматы без пояса — форматируем как UTC, чтобы не сдвинуть.
  const asDate = (iso) => {
    const [d, t] = iso.split("T");
    const [y, m, dd] = d.split("-").map(Number);
    const [hh, mm] = t.split(":").map(Number);
    return new Date(Date.UTC(y, m - 1, dd, hh, mm));
  };
  // Не во всех браузерах Intl знает казахский — для него форматируем вручную.
  const KK = {
    wdShort: ["Жс", "Дс", "Сс", "Ср", "Бс", "Жм", "Сб"],
    wdLong: ["Жексенбі", "Дүйсенбі", "Сейсенбі", "Сәрсенбі", "Бейсенбі", "Жұма", "Сенбі"],
    mon: ["қаң.", "ақп.", "нау.", "сәу.", "мам.", "мау.", "шіл.", "там.", "қыр.", "қаз.", "қар.", "жел."],
  };
  const fmtKK = (dt, o) => {
    const p = [];
    if (o.weekday) p.push((o.weekday === "long" ? KK.wdLong : KK.wdShort)[dt.getUTCDay()]);
    if (o.day) p.push(`${dt.getUTCDate()} ${KK.mon[dt.getUTCMonth()]}`);
    if (o.hour) p.push(`${String(dt.getUTCHours()).padStart(2, "0")}:${String(o.minute ? dt.getUTCMinutes() : 0).padStart(2, "0")}`);
    return p.join(", ");
  };
  const fmt = (iso, opts) => (state.lang === "kk"
    ? fmtKK(asDate(iso), opts)
    : new Intl.DateTimeFormat(T().locale, { timeZone: "UTC", ...opts }).format(asDate(iso)));
  const fmtHour = (iso) => iso.slice(11, 16);
  const fmtFull = (iso) => fmt(iso, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const timeAt = (h) => (h === 0 ? state.fc.issue_time : state.fc.times[h - 1]);

  // ---------- загрузка данных ----------
  async function getJSON(url, timeoutMs = 25000) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch(url, { signal: ctl.signal, cache: "no-cache" });
      if (!r.ok) throw new Error(r.status);
      return await r.json();
    } finally { clearTimeout(t); }
  }

  async function loadForecast() {
    // Если сайт открыт через FastAPI — берём живой прогноз, на GitHub Pages — готовый JSON.
    if (location.hostname.endsWith("github.io")) return getJSON("data/forecast.json");
    try {
      const h = await getJSON("api/health", 4000);
      if (h && h.status === "ok") {
        state.apiMode = true;
        return await getJSON("api/forecast", 60000);
      }
    } catch (_) { /* статический режим */ }
    return getJSON("data/forecast.json");
  }

  // ---------- язык ----------
  function applyLang() {
    const t = T();
    document.documentElement.lang = state.lang === "kk" ? "kk" : state.lang;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const v = t[el.dataset.i18n];
      if (typeof v === "string") el.textContent = v;
    });
    document.querySelectorAll(".lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === state.lang)));
    try { localStorage.setItem("aa-lang", state.lang); } catch (_) { /* приватный режим */ }
    if (state.fc) { renderAll(); }
    if (state.model) { renderModel(); }
  }

  // ---------- hero ----------
  function renderHero() {
    const c = state.fc.city;
    const pm = c.now.pm25;
    const cat = catOf(pm);
    $("hero-now").innerHTML = `<span class="dot" style="background:${COLOR[cat]}"></span><span>${T().hero_now(round(pm), T().cat[cat], c.sensors_in_city)}</span>`;
    // Дымка над городом: чем выше PM2.5, тем выше и плотнее смоговый слой.
    const k = Math.min(1, Math.max(0.08, pm / 80));
    const haze = $("haze");
    const y = 440 - k * 270;
    haze.setAttribute("y", y);
    haze.setAttribute("height", 520 - y);
    haze.style.opacity = (0.35 + 0.65 * k).toFixed(2);
  }

  // ---------- карта ----------
  function initMap() {
    map = L.map("map", { zoomControl: true, scrollWheelZoom: false, attributionControl: true, zoomSnap: 0.25 })
      .fitBounds([[43.18, 76.77], [43.40, 77.04]]);
    const esri = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas";
    L.tileLayer(`${esri}/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}`, {
      maxZoom: 16,
      attribution: 'Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors · Районы &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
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
    geoLayer.eachLayer((layer) => {
      const id = layer.feature.properties.id;
      const d = byId(id);
      const pm = pmAt(d, state.hour);
      const isSel = id === state.sel;
      layer.setStyle({ fillColor: colorOf(pm), color: isSel ? "#1C2A3A" : "#fff", weight: isSel ? 3 : 1.5, fillOpacity: 0.6 });
      if (isSel) layer.bringToFront();
      const label = `${districtName(d)}<br>${round(pm)}`;
      if (layer.getTooltip()) layer.setTooltipContent(label);
      else layer.bindTooltip(label, { permanent: true, direction: "center", className: "dist-label" });
    });
  }

  function renderSensors() {
    sensorLayer.clearLayers();
    const show = $("show-sensors").checked;
    $("sensor-count").textContent = T().sensors_n(state.fc.sensors.length);
    if (!show) return;
    state.fc.sensors.forEach((s) => {
      L.circleMarker([s.lat, s.lon], {
        radius: 5, weight: 1.5, color: "#fff", fillColor: colorOf(s.pm25), fillOpacity: 0.95,
      }).bindTooltip(`${s.name}<br><b>${round(s.pm25)}</b> ${T().unit} · ${T().now.toLowerCase()}`)
        .addTo(sensorLayer);
    });
  }

  // ---------- шкала времени ----------
  function renderTicks() {
    const ticks = [0, 24, 48, 72].map((h) => {
      const label = h === 0 ? T().now : fmt(timeAt(h), { weekday: "short", hour: "2-digit", minute: "2-digit" });
      return `<span style="left:${(h / 72) * 100}%">${label}</span>`;
    });
    $("ticks").innerHTML = ticks.join("");
  }

  function renderTimeLabel() {
    $("time-label").textContent = state.hour === 0 ? T().now : `+${state.hour} ч · ${fmtFull(timeAt(state.hour))}`.replace(" ч", state.lang === "en" ? " h" : state.lang === "kk" ? " сағ" : " ч");
    $("play").setAttribute("aria-label", state.timer ? T().pause : T().play);
    $("play-icon").setAttribute("d", state.timer ? "M6 5h4v14H6z M14 5h4v14h-4z" : "M7 5 L19 12 L7 19Z");
  }

  function setHour(h) {
    state.hour = h;
    $("slider").value = h;
    renderTimeLabel();
    styleDistricts();
    renderRanking();
    renderPanel(false);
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

  // ---------- рейтинг ----------
  function renderRanking() {
    const rows = [...state.fc.districts].sort((a, b) => pmAt(b, state.hour) - pmAt(a, state.hour));
    $("rank").innerHTML = rows.map((d) => {
      const pm = pmAt(d, state.hour);
      return `<li><button type="button" data-id="${d.id}" aria-current="${d.id === state.sel}">
        <span>${districtName(d)}</span>
        <span class="rank-val"><i style="background:${colorOf(pm)}"></i>${round(pm)}</span></button></li>`;
    }).join("");
  }

  // ---------- панель района ----------
  function select(id) {
    state.sel = id;
    try { localStorage.setItem("aa-district", id); } catch (_) { /* ok */ }
    styleDistricts();
    renderRanking();
    renderPanel(true);
  }

  function renderPanel(rebuildChart) {
    const t = T();
    const d = byId(state.sel);
    const pm = pmAt(d, state.hour);
    const cat = catOf(pm);
    $("d-name").textContent = districtName(d);
    const chip = $("d-chip");
    chip.textContent = `${round(pm)} · ${t.cat[cat]}`;
    chip.style.background = COLOR[cat];
    chip.classList.toggle("dark", DARK_TEXT.has(cat));
    $("d-now").innerHTML = t.d_now(round(d.now.pm25), d.now.sensors);
    $("d-advice").textContent = t.advice[cat];

    const issueDate = state.fc.issue_time.slice(0, 10);
    const dayIdx = (date) => Math.round((asDate(date + "T00:00") - asDate(issueDate + "T00:00")) / 864e5);
    $("d-days").innerHTML = d.daily.slice(0, 3).map((x) => {
      const i = dayIdx(x.date);
      const wd = fmt(x.date + "T12:00", { weekday: "long" });
      const name = t.days[i] || wd.charAt(0).toUpperCase() + wd.slice(1);
      return `<div class="day" style="border-left-color:${colorOf(x.max)}"><div class="dn">${name}</div>
        <div class="dv">${t.day_val(round(x.mean), round(x.max))}</div></div>`;
    }).join("");

    $("d-walk").innerHTML = d.best_walk ? t.walk(fmtHour(d.best_walk.from), nextHour(d.best_walk.to), round(d.best_walk.pm25)) : "";

    const f = d.explain.factors.filter((x) => Math.abs(x.effect_pct) >= 1).slice(0, 6);
    const maxAbs = Math.max(15,...f.map((x) => Math.abs(x.effect_pct)));
    $("d-factors").innerHTML = f.map((x) => {
      const w = (Math.abs(x.effect_pct) / maxAbs) * 50;
      const up = x.effect_pct > 0;
      const style = up ? `left:50%;width:${w}%;background:${COLOR.unhealthy}` : `right:50%;width:${w}%;background:${COLOR.good}`;
      return `<li><span>${t.factors[x.factor]}</span><span class="fbar"><i style="${style}"></i></span>
        <span class="fval">${up ? "+" : "−"}${Math.abs(x.effect_pct).toFixed(0)}%</span></li>`;
    }).join("");

    const w = d.weather_now;
    $("d-weather").textContent = w && w.temp != null ? t.weather({ ...w, rh: round(w.rh), blh: round(w.blh) }) : "";

    if (rebuildChart || !charts.district) buildDistrictChart(d);
    else { charts.district.options.plugins.nowLine.hour = state.hour; charts.district.update("none"); }
  }

  const nextHour = (iso) => {
    const h = (Number(iso.slice(11, 13)) + 1) % 24;
    return `${String(h).padStart(2, "0")}:00`;
  };

  // Плагины Chart.js: цветные полосы AQI и вертикальная линия выбранного часа.
  const bandsPlugin = {
    id: "aqiBands",
    beforeDatasetsDraw(chart) {
      const { ctx, chartArea: a, scales: { y } } = chart;
      ctx.save();
      let lo = 0;
      LIMITS.forEach((hi, i) => {
        const top = y.getPixelForValue(Math.min(hi, y.max));
        const bot = y.getPixelForValue(lo);
        if (lo < y.max) {
          ctx.fillStyle = COLOR[CATS[i]] + "26";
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
      ctx.strokeStyle = "#1C2A3A";
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
      ctx.restore();
    },
  };

  function buildDistrictChart(d) {
    const t = T();
    if (charts.district) charts.district.destroy();
    const labels = [0, ...state.fc.times.map((_, i) => i + 1)];
    const data = [d.now.pm25, ...d.pm25];
    const ratio = d.sensor_ratio;
    const max = Math.max(...data, ...d.model_only) * 1.15;
    charts.district = new Chart($("d-chart"), {
      type: "line",
      data: {
        labels,
        datasets: [
          { label: t.chart_pm, data, borderColor: "#1C2A3A", borderWidth: 2.2, pointRadius: 0, tension: 0.3,
            segment: { borderColor: (c) => colorOf((c.p0.parsed.y + c.p1.parsed.y) / 2) } },
          ...(Math.abs(ratio - 1) > 0.05 ? [{ label: t.chart_model, data: [null, ...d.model_only], borderColor: "#8A98A6",
            borderDash: [5, 4], borderWidth: 1.4, pointRadius: 0, tension: 0.3 }] : []),
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "linear", min: 0, max: 72, grid: { display: false },
            ticks: { stepSize: 12, callback: (v) => (v === 0 ? t.now : fmt(timeAt(v), { weekday: "short", hour: "2-digit" })), maxRotation: 0, font: { size: 11 } } },
          y: { min: 0, max: Math.max(40, Math.ceil(max / 10) * 10), grid: { color: "#D5DEE6" }, ticks: { font: { size: 11 } } },
        },
        plugins: {
          legend: { display: Math.abs(ratio - 1) > 0.05, position: "bottom", labels: { boxWidth: 18, boxHeight: 2, font: { size: 12 } } },
          tooltip: { callbacks: { title: (items) => (items[0].parsed.x === 0 ? t.now : fmtFull(timeAt(items[0].parsed.x))),
            label: (it) => `${it.dataset.label}: ${round(it.parsed.y)}` } },
          nowLine: { hour: state.hour },
        },
        onClick: (_e, _el, chart) => {
          const x = Math.round(chart.scales.x.getValueForPixel(_e.x));
          if (x >= 0 && x <= 72) setHour(x);
        },
      },
      plugins: [bandsPlugin, nowLinePlugin],
    });
  }

  // ---------- блок «как работает» ----------
  function renderModel() {
    const t = T();
    const m = state.model;
    $("m-split").textContent = t.m_split(m.split);
    const rows = ["catboost", "persistence", "climatology"];
    const o = m.test_overall;
    $("m-table").innerHTML = `<thead><tr>${t.m_head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>` +
      rows.map((k) => `<tr class="${k === "catboost" ? "best" : ""}"><td>${t.m_rows[k]}</td><td>${o[k].mae.toFixed(2)}</td>
        <td>${o[k].r2.toFixed(2)}</td><td>${Math.round(o[k].aqi_category_accuracy * 100)}%</td></tr>`).join("") + "</tbody>";

    const ink = "#1C2A3A", grey = "#8A98A6", haze = "#B08F55";
    if (charts.h) charts.h.destroy();
    charts.h = new Chart($("h-chart"), {
      type: "line",
      data: {
        labels: m.test_by_horizon.map((r) => r.h),
        datasets: [
          { label: t.m_rows.catboost, data: m.test_by_horizon.map((r) => r.catboost), borderColor: "#1F7A8C", backgroundColor: "#1F7A8C", borderWidth: 2.5, pointRadius: 2 },
          { label: t.m_rows.persistence, data: m.test_by_horizon.map((r) => r.persistence), borderColor: haze, backgroundColor: haze, borderWidth: 1.6, pointRadius: 0 },
          { label: t.m_rows.climatology, data: m.test_by_horizon.map((r) => r.climatology), borderColor: grey, backgroundColor: grey, borderDash: [5, 4], borderWidth: 1.6, pointRadius: 0 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { type: "linear", min: 1, max: 72, title: { display: true, text: t.h_axis }, ticks: { stepSize: 12 }, grid: { display: false } },
          y: { min: 0, title: { display: true, text: t.mae_axis }, grid: { color: "#E3E9EE" } },
        },
        plugins: { legend: { position: "bottom", labels: { boxWidth: 18, boxHeight: 2 } } },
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
          { label: t.ex_fc, data: ex.forecast, borderColor: "#1F7A8C", backgroundColor: "#1F7A8C", borderWidth: 1.8, pointRadius: 0, tension: 0.2 },
          { label: t.ex_pers, data: ex.persistence, borderColor: haze, backgroundColor: haze, borderWidth: 1, pointRadius: 0, hidden: true },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { ticks: { maxTicksLimit: 8, maxRotation: 0, callback: (_v, i) => fmt(ex.t[i], { day: "numeric", month: "short" }) }, grid: { display: false } },
          y: { min: 0, title: { display: true, text: t.chart_pm }, grid: { color: "#E3E9EE" } },
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 18, boxHeight: 2 } },
          tooltip: { callbacks: { title: (it) => fmtFull(ex.t[it[0].dataIndex]) } },
        },
      },
    });

    const imp = m.importance.slice(0, 12);
    const top = imp[0].importance;
    $("imp").innerHTML = imp.map((r) => `<li><span>${r.label[state.lang] || r.label.ru}</span>
      <span class="bar"><i style="width:${(r.importance / top) * 100}%"></i></span><span class="v">${r.importance.toFixed(1)}</span></li>`).join("");
  }

  function renderAll() {
    $("issued").textContent = T().issued(fmtFull(state.fc.issue_time));
    renderHero();
    renderTicks();
    renderTimeLabel();
    styleDistricts();
    renderSensors();
    renderRanking();
    renderPanel(true);
  }

  function showError() {
    const box = document.createElement("p");
    box.className = "error-box";
    box.textContent = T().err;
    $("map-section").prepend(box);
    $("hero-now").textContent = "";
  }

  // ---------- старт ----------
  async function start() {
    try {
      const saved = localStorage.getItem("aa-lang");
      if (saved && window.I18N[saved]) state.lang = saved;
      const sd = localStorage.getItem("aa-district");
      if (sd) state.sel = sd;
    } catch (_) { /* ok */ }

    document.querySelectorAll(".lang button").forEach((b) => b.addEventListener("click", () => { state.lang = b.dataset.lang; applyLang(); }));
    $("slider").addEventListener("input", (e) => setHour(Number(e.target.value)));
    $("play").addEventListener("click", togglePlay);
    $("show-sensors").addEventListener("change", renderSensors);
    $("rank").addEventListener("click", (e) => { const b = e.target.closest("button[data-id]"); if (b) select(b.dataset.id); });

    applyLang();
    try {
      const [geo, fc] = await Promise.all([getJSON("data/districts.geojson"), loadForecast()]);
      state.geo = geo; state.fc = fc;
      if (!byId(state.sel)) state.sel = fc.districts[0].id;
      $("api-link").href = state.apiMode ? "docs" : "https://github.com/M1koooo10/Almaty-Air-AI#api";
      initMap();
      renderAll();
    } catch (e) {
      console.error(e);
      showError();
    }
    try {
      state.model = await getJSON("data/model.json");
      renderModel();
    } catch (e) { console.error(e); }
  }

  start();
})();
