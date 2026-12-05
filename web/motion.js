/* Almaty Air AI — motion.js: единая система движения сайта без внешних библиотек.

   Почему без GSAP / Lenis / Motion: сайт — статический HTML/JS без сборки и без React. Всё нужное
   покрывают IntersectionObserver, Web Animations API, View Transitions API и CSS; это ~10 КБ
   вместо ~70+ КБ библиотек. Плавную прокрутку не подменяем: нативная лучше для доступности
   и не конфликтует с картой Leaflet.

   Правила:
   • двигаем только transform / opacity / clip-path, всё тяжёлое — в одном requestAnimationFrame;
   • эффекты курсора — только на устройствах с мышью (hover: hover, pointer: fine);
   • prefers-reduced-motion: reduce → никаких анимаций, контент сразу на месте;
   • если этот файл не загрузился, app.js работает как раньше (все вызовы через window.Motion?.…).

   API (window.Motion): split, refresh, num, count, flip, enter, settle, air, openDialog,
   closeDialog, transition, whenVisible, reduced, quiet. */
(() => {
  "use strict";

  const root = document.documentElement;
  const mqReduce = matchMedia("(prefers-reduced-motion: reduce)");
  const mqFine = matchMedia("(hover: hover) and (pointer: fine)");
  const mqSmall = matchMedia("(max-width: 700px)");
  const hasIO = "IntersectionObserver" in window;
  const EASE_OUT = "cubic-bezier(.22, 1, .36, 1)";
  const easeOutExpo = (t) => (t >= 1 ? 1 : 1 - Math.pow(2, -10 * t));
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

  let reduced = mqReduce.matches;
  let quiet = false; // во время смены языка: перерисовка без повторных анимаций

  // ---------- текст по словам ----------
  /** Разбивает заголовок на слова для пословного раскрытия. Текст остаётся в DOM (SEO, дикторы). */
  function split(el) {
    if (!el) return;
    // при смене языка уже показанные заголовки не анимируются заново; ещё не показанные — раскроются при прокрутке
    const host = el.closest("[data-reveal]");
    el.classList.toggle("no-anim", quiet && (!host || host.classList.contains("is-in")));
    const text = el.textContent.replace(/\s+/g, " ").trim();
    if (el.querySelector(".w") && el.dataset.splitText === text) return;
    const words = text.split(" ");
    const frag = document.createDocumentFragment();
    words.forEach((word, i) => {
      const outer = document.createElement("span");
      outer.className = "w";
      const inner = document.createElement("span");
      inner.textContent = word;
      inner.style.setProperty("--i", i);
      outer.append(inner);
      frag.append(outer);
      if (i < words.length - 1) frag.append(" ");
    });
    el.textContent = "";
    el.append(frag);
    el.dataset.splitText = text;
    el.classList.add("is-split");
  }
  const refresh = () => document.querySelectorAll("[data-split]").forEach(split);

  // ---------- появление при прокрутке ----------
  const revealIO = hasIO && new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.classList.add("is-in");
      revealIO.unobserve(e.target);
    }
  }, { rootMargin: "0px 0px -8% 0px", threshold: 0.06 });

  function observeReveals() {
    document.querySelectorAll("[data-reveal]:not(.is-in)").forEach((el) => {
      if (el.dataset.reveal === "stagger") [...el.children].forEach((c, i) => c.style.setProperty("--i", i));
      revealIO.observe(el);
    });
  }

  function whenVisible(el, cb) {
    if (!el || !hasIO) { cb(); return; }
    const io = new IntersectionObserver((es) => {
      if (es.some((e) => e.isIntersecting)) { io.disconnect(); cb(); }
    }, { rootMargin: "0px 0px -10% 0px" });
    io.observe(el);
  }

  // ---------- счётчики ----------
  const locale = () => (root.lang === "en" ? "en-GB" : "ru-RU");
  const fmt = (v, d) => v.toLocaleString(locale(), { minimumFractionDigits: d, maximumFractionDigits: d });
  const escAttr = (s) => String(s).replace(/"/g, "&quot;");

  /** Разметка числа-счётчика: анимируется видимая копия, экранным дикторам — итоговое значение. */
  function num(value, decimals, text, from) {
    if (typeof value !== "number" || !Number.isFinite(value)) return text;
    const f = from != null && Number.isFinite(from) ? ` data-from="${from}"` : "";
    return `<span class="count" data-count="${value}" data-dec="${decimals}"${f} aria-hidden="true">${text}</span>` +
      `<span class="vh">${text}</span>`;
  }

  function runCount(el) {
    const to = Number(el.dataset.count);
    const d = Number(el.dataset.dec) || 0;
    const from = el.dataset.from != null ? Number(el.dataset.from) : 0;
    const finalText = el.textContent;
    if (from === to) return;
    const dur = 900 + Math.min(600, Math.abs(to - from) * 8);
    const t0 = performance.now();
    const step = (now) => {
      if (!el.isConnected) return;
      const p = Math.min(1, (now - t0) / dur);
      el.textContent = p >= 1 ? finalText : fmt(from + (to - from) * easeOutExpo(p), d);
      if (p < 1) requestAnimationFrame(step);
    };
    el.textContent = fmt(from, d);
    requestAnimationFrame(step);
  }

  const countIO = hasIO && new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      countIO.unobserve(e.target);
      runCount(e.target);
    }
  }, { threshold: 0.6 });

  function count(scope) {
    if (reduced || quiet || !countIO || !scope) return;
    scope.querySelectorAll(".count[data-count]").forEach((el) => countIO.observe(el));
  }

  // ---------- FLIP: элементы списка плавно переезжают на новые места ----------
  /** mutate() перестраивает список; элементы с одинаковым data-flip «доезжают» до новой позиции. */
  function flip(container, mutate, { duration = 560, highlight = true } = {}) {
    if (reduced || quiet || !container || !Element.prototype.animate) { mutate(); return; }
    const before = new Map();
    container.querySelectorAll("[data-flip]").forEach((el) => before.set(el.dataset.flip, el.getBoundingClientRect().top));
    mutate();
    if (!before.size) return;
    container.querySelectorAll("[data-flip]").forEach((el) => {
      const top0 = before.get(el.dataset.flip);
      if (top0 == null) return;
      const dy = top0 - el.getBoundingClientRect().top;
      if (Math.abs(dy) < 1) return;
      el.animate([{ transform: `translate3d(0, ${dy}px, 0)` }, { transform: "none" }], { duration, easing: EASE_OUT });
      // строка, которая поднялась (воздух стал чище), на миг подсвечивается
      if (highlight && dy > 0) el.animate([{ backgroundColor: "rgba(76, 175, 122, .16)" }, { backgroundColor: "transparent" }], { duration: 900, easing: "ease-out" });
    });
  }

  // ---------- пересборка блока (панель района) ----------
  function enter(el) {
    if (!el || reduced || quiet) return;
    el.classList.remove("enter");
    void el.offsetWidth; // перезапуск CSS-анимаций
    el.classList.add("enter");
    clearTimeout(el._enterT);
    el._enterT = setTimeout(() => el.classList.remove("enter"), 1700);
  }
  const settle = (el) => { if (el) { clearTimeout(el._enterT); el.classList.remove("enter"); } };

  // ---------- шапка, прогресс, параллакс hero, активный раздел ----------
  function initScroll() {
    const hero = document.querySelector(".hero");
    const topbar = document.querySelector(".topbar");
    const progress = document.createElement("span");
    progress.className = "progress";
    progress.setAttribute("aria-hidden", "true");
    topbar.append(progress);

    let heroH = hero.offsetHeight;
    let ticking = false;
    const update = () => {
      ticking = false;
      const y = window.scrollY;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      progress.style.setProperty("--p", max > 0 ? (y / max).toFixed(4) : 0);
      topbar.classList.toggle("is-scrolled", y > 8);
      if (!reduced && y < heroH + 200) {
        const sy = Math.min(y, heroH);
        hero.style.setProperty("--sy", sy.toFixed(1));
        hero.style.setProperty("--hp", clamp(y / (heroH * 0.75), 0, 1).toFixed(3));
      }
    };
    const onScroll = () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } };
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", () => { heroH = hero.offsetHeight; onScroll(); }, { passive: true });
    update();

    // подсветка пункта меню текущего раздела
    if (!hasIO) return;
    const links = new Map([...document.querySelectorAll(".nav a[href^='#']")].map((a) => [a.getAttribute("href").slice(1), a]));
    const spy = new IntersectionObserver((entries) => {
      for (const e of entries) {
        const a = links.get(e.target.id);
        if (a && e.isIntersecting) links.forEach((l) => l.classList.toggle("is-active", l === a));
      }
    }, { rootMargin: "-45% 0px -50% 0px" });
    links.forEach((_, id) => { const s = document.getElementById(id); if (s) spy.observe(s); });
    const heroSpy = new IntersectionObserver(([e]) => { if (e.isIntersecting) links.forEach((l) => l.classList.remove("is-active")); },
      { rootMargin: "-45% 0px -50% 0px" });
    heroSpy.observe(hero);
  }

  // ---------- переключатель языка: перетекающая «таблетка» ----------
  function initLangPill() {
    const group = document.querySelector(".lang");
    if (!group) return;
    const pill = document.createElement("span");
    pill.className = "lang-pill";
    pill.setAttribute("aria-hidden", "true");
    group.prepend(pill);
    // instant — без анимации: первая расстановка и пересчёт после загрузки шрифтов/ресайза
    const place = (instant) => {
      const b = group.querySelector('button[aria-pressed="true"]');
      if (!b) return;
      if (instant === true) pill.style.transition = "none";
      pill.style.width = `${b.offsetWidth}px`;
      pill.style.transform = `translateX(${b.offsetLeft}px)`;
      if (instant === true) { void pill.offsetWidth; pill.style.transition = ""; }
    };
    // анимируем только выбор пользователя; восстановление сохранённого языка при загрузке — мгновенно
    let clickedAt = -1e9;
    group.addEventListener("click", () => { clickedAt = performance.now(); });
    new MutationObserver(() => place(performance.now() - clickedAt > 1000)).observe(group, { subtree: true, attributes: true, attributeFilter: ["aria-pressed"] });
    if ("ResizeObserver" in window) new ResizeObserver(() => place(true)).observe(group);
    if (document.fonts) document.fonts.ready.then(() => place(true));
    place(true);
  }

  // ---------- курсор: прожектор, 3D-наклон, магнитные кнопки ----------
  function initPointer() {
    let ev = null;
    let raf = 0;
    let lit = null;
    let tilted = null;
    const magnets = [...document.querySelectorAll("[data-magnetic]")];
    const active = new Set();

    const releaseTilt = () => {
      if (!tilted) return;
      tilted.classList.add("tilt-release");
      tilted.style.transform = "";
      const el = tilted;
      setTimeout(() => el.classList.remove("tilt-release"), 800);
      tilted = null;
    };
    const releaseMagnet = (el) => {
      el.classList.add("magnet-release");
      el.style.transform = "";
      active.delete(el);
      setTimeout(() => el.classList.remove("magnet-release"), 700);
    };

    const frame = () => {
      raf = 0;
      if (!ev || reduced) return;
      const { clientX: x, clientY: y, target } = ev;
      const t = target instanceof Element ? target : null;

      // прожектор
      const s = t && t.closest("[data-spotlight]");
      if (s !== lit) { if (lit) lit.classList.remove("is-lit"); lit = s; if (s) s.classList.add("is-lit"); }
      if (s) {
        const r = s.getBoundingClientRect();
        s.style.setProperty("--mx", `${x - r.left}px`);
        s.style.setProperty("--my", `${y - r.top}px`);
      }

      // 3D-наклон
      const tl = t && t.closest("[data-tilt]");
      if (tilted && (tl !== tilted || !tilted.isConnected)) releaseTilt();
      if (tl) {
        tl.classList.remove("tilt-release");
        const r = tl.getBoundingClientRect();
        const px = (x - r.left) / r.width - 0.5;
        const py = (y - r.top) / r.height - 0.5;
        tl.style.transform = `perspective(700px) rotateX(${(-py * 8).toFixed(2)}deg) rotateY(${(px * 10).toFixed(2)}deg) translateZ(0)`;
        tilted = tl;
      }

      // магнитные кнопки: притягиваются, когда курсор рядом
      for (const m of magnets) {
        const r = m.getBoundingClientRect();
        const cx = r.left + r.width / 2;
        const cy = r.top + r.height / 2;
        const dx = x - cx;
        const dy = y - cy;
        const reach = Math.max(r.width, r.height) * 0.5 + 46;
        if (Math.hypot(dx, dy) < reach) {
          m.classList.remove("magnet-release");
          m.style.transform = `translate3d(${(dx * 0.26).toFixed(1)}px, ${(dy * 0.34).toFixed(1)}px, 0)`;
          active.add(m);
        } else if (active.has(m)) releaseMagnet(m);
      }
    };

    document.addEventListener("pointermove", (e) => {
      if (e.pointerType !== "mouse") return;
      ev = e;
      if (!raf) raf = requestAnimationFrame(frame);
    }, { passive: true });
    document.addEventListener("pointerleave", () => {
      ev = null;
      releaseTilt();
      active.forEach(releaseMagnet);
      if (lit) { lit.classList.remove("is-lit"); lit = null; }
    });
  }

  // ---------- частицы PM2.5 в hero ----------
  /* Пылинки над городом — это сама величина прогноза: их плотность растёт с PM2.5,
     скорость дрейфа — с ветром. Курсор работает как порыв ветра и расталкивает их. */
  const air = (() => {
    let canvas, ctx, hero;
    let dust = "rgb(120, 86, 58)"; // тон пыли берётся из палитры (--dust), см. init()
    let W = 0, H = 0, dpr = 1;
    let target = 0, wind = 1, alpha = 0.4;
    let visible = true, running = false, last = 0;
    const ps = [];
    const mouse = { x: -1e4, y: -1e4 };

    const spawn = (anywhere) => ({
      x: anywhere ? Math.random() * W : -8,
      y: H * (0.12 + 0.88 * Math.pow(Math.random(), 0.65)), // плотнее у земли, где копится смог
      r: 0.8 + Math.random() * 1.9,
      a: 0.4 + Math.random() * 0.6,
      vx: 0.12 + Math.random() * 0.32,
      ph: Math.random() * Math.PI * 2,
      ox: 0, oy: 0, life: 0, // каждая пылинка проявляется плавно
    });

    function resize() {
      const r = hero.getBoundingClientRect();
      dpr = Math.min(1.5, window.devicePixelRatio || 1);
      W = r.width; H = r.height;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function tick(t) {
      if (!visible || document.hidden || reduced) { running = false; return; }
      const dt = Math.min(3, (t - (last || t)) / 16.67);
      last = t;
      // плотность меняется плавно, а не скачком
      if (ps.length < target) for (let k = 0; k < 3 && ps.length < target; k++) ps.push(spawn(true));
      else if (ps.length > target) ps.pop();

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = dust;
      const R = 130;
      for (const p of ps) {
        p.x += p.vx * wind * dt;
        p.y += Math.sin(t * 0.0005 + p.ph) * 0.12 * dt;
        const dx = p.x + p.ox - mouse.x;
        const dy = p.y + p.oy - mouse.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < R * R && d2 > 1) {
          const d = Math.sqrt(d2);
          const f = (1 - d / R) * 2.2 * dt;
          p.ox += (dx / d) * f;
          p.oy += (dy / d) * f;
        }
        p.ox *= 0.96; p.oy *= 0.96;
        p.life = Math.min(1, p.life + 0.012 * dt);
        if (p.x > W + 8) Object.assign(p, spawn(false));
        ctx.globalAlpha = p.a * alpha * p.life;
        ctx.beginPath();
        ctx.arc(p.x + p.ox, p.y + p.oy, p.r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      requestAnimationFrame(tick);
    }

    function start() {
      if (running || !visible || document.hidden || reduced) return;
      running = true; last = 0;
      requestAnimationFrame(tick);
    }

    function init() {
      hero = document.querySelector(".hero");
      canvas = document.createElement("canvas");
      canvas.className = "air-canvas";
      canvas.setAttribute("aria-hidden", "true");
      hero.prepend(canvas);
      ctx = canvas.getContext("2d");
      dust = getComputedStyle(root).getPropertyValue("--dust").trim() || dust;
      resize();
      if ("ResizeObserver" in window) new ResizeObserver(resize).observe(hero);
      if (hasIO) new IntersectionObserver(([e]) => { visible = e.isIntersecting; start(); }).observe(hero);
      document.addEventListener("visibilitychange", start);
      if (mqFine.matches) {
        hero.addEventListener("pointermove", (e) => {
          const r = canvas.getBoundingClientRect();
          mouse.x = e.clientX - r.left; mouse.y = e.clientY - r.top;
        }, { passive: true });
        hero.addEventListener("pointerleave", () => { mouse.x = mouse.y = -1e4; });
      }
    }

    /** pm — текущий PM2.5 города, windKmh — средний ветер, км/ч. */
    return function set(pm, windKmh) {
      if (reduced || !Number.isFinite(pm)) return;
      if (!canvas) init();
      const n = clamp(Math.round(pm * 2.4), 18, 170);
      target = Math.round(n * (mqSmall.matches ? 0.45 : 1));
      wind = 0.35 + clamp(Number.isFinite(windKmh) ? windKmh : 5, 0, 30) / 10;
      alpha = 0.6 + clamp(pm / 80, 0, 1) * 0.35;
      start();
    };
  })();

  // ---------- диалоги ----------
  function openDialog(dlg) {
    if (typeof dlg.showModal === "function") dlg.showModal(); else dlg.setAttribute("open", "");
  }
  function closeDialog(dlg) {
    const done = () => { dlg.classList.remove("closing"); if (typeof dlg.close === "function") dlg.close(); else dlg.removeAttribute("open"); };
    if (reduced || !dlg.open || !dlg.animate) { done(); return; }
    dlg.classList.add("closing");
    const t = setTimeout(done, 400);
    dlg.addEventListener("animationend", function h(e) {
      if (e.target !== dlg) return;
      dlg.removeEventListener("animationend", h);
      clearTimeout(t);
      done();
    });
  }

  // ---------- смена состояния всей страницы (язык) ----------
  function transition(fn) {
    const run = () => { quiet = true; try { fn(); } finally { quiet = false; } };
    if (!reduced && typeof document.startViewTransition === "function") document.startViewTransition(run);
    else run();
  }

  // ---------- старт ----------
  function init() {
    if (!reduced && hasIO) {
      root.classList.add("motion-ready");
      observeReveals();
    }
    initScroll();
    initLangPill();
    if (mqFine.matches && !reduced) initPointer();
    // печать: показать всё, что ещё не появилось
    window.addEventListener("beforeprint", () => document.querySelectorAll("[data-reveal]").forEach((el) => el.classList.add("is-in")));
    mqReduce.addEventListener?.("change", (e) => {
      reduced = e.matches;
      root.classList.toggle("motion-ready", !reduced && hasIO);
      document.querySelectorAll("[data-reveal]").forEach((el) => el.classList.add("is-in"));
    });
  }

  init();

  window.Motion = {
    split, refresh, num, count, flip, enter, settle, air,
    openDialog, closeDialog, transition, whenVisible,
    get reduced() { return reduced; },
    get quiet() { return quiet; },
  };
})();
