"""Архив выпущенных прогнозов и сверка их с реальными датчиками.

Каждый запуск прогноза (раз в 3 ч) сохраняет компактную запись: прогноз по районам на 72 ч
(с поправкой датчиков и без неё) и снимок всех датчиков AirGradient в момент выпуска.
Снимок датчиков в момент t — это «наблюдение» для всех прогнозов, выпущенных раньше
и покрывающих час t. Так копится то, чего у проекта пока нет: история прогноз ↔ реальность
по районам. На ней можно:

* честно посчитать ошибку прогноза относительно наземных датчиков, а не CAMS;
* подобрать по данным константы затухания поправки датчиков (сейчас 0.30 и 6 ч — подобраны по эталонной станции OpenAQ, airai/groundtruth.py);
* показать на карте сайта историю каждого датчика за сутки (sensor_history → web/data/sensor_history.json).

Записи лежат в отдельной ветке `data` (см. .github/workflows/forecast.yml), чтобы не раздувать main.
"""
from __future__ import annotations

import gzip
import json
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .sensors import epa_pm25

# v1: pm25 датчиков — сырой pm02; v2: pm25 после EPA-коррекции, сырой — в pm25_raw (airai/sensors.py)
FORMAT_VERSION = 2
MIN_OBS_SENSORS = 3            # район участвует в сверке, если в снимке ≥ 3 датчиков
SENSOR_MAX_AGE = timedelta(hours=2)  # более старые показания (датчик «завис») не считаем наблюдением
HORIZON_BUCKETS = [(1, 6), (7, 24), (25, 48), (49, 72)]
FLOOR_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
TAU_GRID = [3, 6, 9, 12, 18, 24, 36, 48, 72, 1e9]  # 1e9 ≈ поправка не затухает
MIN_PAIRS_FOR_FIT = 500
HISTORY_HOURS = 24             # сколько показывать на карте по клику на датчик
SITE_HOURS = 72                # «прогноз против факта» на сайте: последние трое суток
SITE_LEADS = (24, 6)           # что обещали за сутки и за 6 часов до часа наблюдения
SITE_LEAD_TOL = 3              # выпуски идут раз в ~3 ч: допускаем заблаговременность lead ± 3 ч


# ---------- запись ----------

def make_record(fc: dict) -> dict:
    """Компактная запись архива из forecast.json (без погоды, SHAP и текстов для сайта)."""
    return {
        "v": FORMAT_VERSION,
        "issue_time": fc["issue_time"],
        "generated_at": fc["generated_at"],
        "city": {k: fc["city"].get(k) for k in ("cams_now", "cams_ok", "sensors_total", "sensors_listed")},
        "method": fc.get("method", {}),
        "districts": {
            d["id"]: {
                "now": d["now"]["pm25"], "n": d["now"]["sensors"], "source": d["now"]["source"],
                "ratio": d["sensor_ratio"], "pm25": d["pm25"], "model_only": d["model_only"],
            } for d in fc["districts"]
        },
        "sensors": fc["sensors"],
    }


def record_path(root: Path, issue_time: str) -> Path:
    t = datetime.fromisoformat(issue_time)
    return root / "forecasts" / f"{t:%Y}" / f"{t:%m}" / f"{t:%Y-%m-%dT%H}.json.gz"


def save_record(root: Path, fc: dict) -> Path:
    rec = make_record(fc)
    path = record_path(root, rec["issue_time"])
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 — одинаковый прогноз даёт побайтно одинаковый файл (нет пустых коммитов)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return path


def load_records(root: Path) -> list[dict]:
    out = []
    for p in sorted((root / "forecasts").glob("*/*/*.json.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


# ---------- наблюдения ----------

def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def observations(rec: dict) -> dict[str, dict]:
    """Медиана свежих датчиков по районам в момент выпуска записи: {district: {pm25, n}}."""
    gen = datetime.fromisoformat(rec["generated_at"])
    legacy_raw = rec.get("v", 1) < 2  # старые записи: показания сырые — корректируем так же, как новые
    by_d: dict[str, list[float]] = {}
    for s in rec["sensors"]:
        ts = _parse_ts(s.get("timestamp"))
        if not s.get("district") or s.get("pm25") is None or ts is None or abs(gen - ts) > SENSOR_MAX_AGE:
            continue
        if legacy_raw and s.get("rh") is None:
            continue  # без влажности сырое показание не сопоставимо с исправленными
        pm = epa_pm25(s["pm25"], s["rh"]) if legacy_raw else float(s["pm25"])
        by_d.setdefault(s["district"], []).append(pm)
    return {d: {"pm25": statistics.median(v), "n": len(v)} for d, v in by_d.items() if len(v) >= MIN_OBS_SENSORS}


# ---------- история датчиков для карты ----------

def sensor_history(records: list[dict], hours: int = HISTORY_HOURS) -> dict:
    """Показания каждого датчика за последние hours часов из снимков архива (для всплывающего окна на карте).

    Время точки — время самого показания (timestamp датчика, UTC), а не выпуска прогноза: одно и то же
    показание из двух соседних снимков попадает один раз, «зависшее» (старше SENSOR_MAX_AGE) — ни разу.
    """
    if not records:
        return {"generated_at": None, "hours": hours, "sensors": {}}
    end = datetime.fromisoformat(records[-1]["generated_at"])
    start = end - timedelta(hours=hours)
    points: dict[str, dict[str, float]] = {}
    for rec in records:
        gen = datetime.fromisoformat(rec["generated_at"])
        if gen < start - SENSOR_MAX_AGE:
            continue  # старые записи архива — сразу мимо
        legacy_raw = rec.get("v", 1) < 2
        for s in rec["sensors"]:
            ts = _parse_ts(s.get("timestamp"))
            if s.get("pm25") is None or ts is None or abs(gen - ts) > SENSOR_MAX_AGE or not start <= ts <= end:
                continue
            if legacy_raw:
                if s.get("rh") is None:
                    continue
                pm = epa_pm25(s["pm25"], s["rh"])
            else:
                pm = float(s["pm25"])
            key = ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")
            points.setdefault(str(s["id"]), {})[key] = round(pm, 1)
    return {
        "generated_at": records[-1]["generated_at"],
        "hours": hours,
        "sensors": {sid: [[t, v] for t, v in sorted(p.items())] for sid, p in sorted(points.items())},
    }


# ---------- «обещали и было» для сайта ----------

def actual_vs_forecast(records: list[dict], hours: int = SITE_HOURS, leads: tuple[int, ...] = SITE_LEADS,
                       tol: int = SITE_LEAD_TOL) -> dict:
    """Ряды по районам за последние hours часов: факт (медиана датчиков) и что прогноз обещал на тот час
    заранее — за ~lead часов (берётся выпуск с заблаговременностью в пределах lead ± tol, ближайший к lead).

    Точка: [время ГГГГ-ММ-ДДTЧЧ:ММ (местное), факт, прогноз за leads[0], прогноз за leads[1], …];
    null — если в тот час не было факта или подходящего выпуска.
    """
    if not records:
        return {"hours": hours, "leads": list(leads), "districts": {}}
    by_issue = {datetime.fromisoformat(r["issue_time"]): r for r in records}
    obs = {t: observations(r) for t, r in by_issue.items()}
    end = max(by_issue)
    start = end - timedelta(hours=hours)
    districts = sorted({d for r in records for d in r["districts"]})
    out: dict[str, list] = {d: [] for d in districts}
    for t in sorted(x for x in obs if x > start):
        promised = []
        for lead in leads:
            best = None
            for dh in sorted(range(-tol, tol + 1), key=abs):
                h = lead + dh
                r = by_issue.get(t - timedelta(hours=h))
                if 1 <= h <= 72 and r is not None:
                    best = (h, r)
                    break
            promised.append(best)
        for d in districts:
            fact = obs[t].get(d, {}).get("pm25")
            vals = []
            for best in promised:
                v = None
                if best is not None and d in best[1]["districts"]:
                    v = best[1]["districts"][d]["pm25"][best[0] - 1]
                vals.append(None if v is None else round(float(v), 1))
            if fact is None and all(v is None for v in vals):
                continue
            out[d].append([t.strftime("%Y-%m-%dT%H:%M"), None if fact is None else round(float(fact), 1), *vals])
    return {"hours": hours, "leads": list(leads), "districts": {d: v for d, v in out.items() if v}}


# ---------- сверка ----------

def pairs(records: list[dict]) -> dict[str, np.ndarray]:
    """Все пары «прогноз на час t ↔ наблюдение в час t» по районам."""
    obs = {r["issue_time"]: observations(r) for r in records}
    cols = {k: [] for k in ("h", "obs", "forecast", "model_only", "persistence", "ratio", "district")}
    for r in records:
        t0 = datetime.fromisoformat(r["issue_time"])
        for h in range(1, 73):
            o = obs.get((t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M"))
            if not o:
                continue
            for d_id, d in r["districts"].items():
                if d_id not in o or d["pm25"][h - 1] is None or d["model_only"][h - 1] is None:
                    continue
                cols["h"].append(h)
                cols["obs"].append(o[d_id]["pm25"])
                cols["forecast"].append(d["pm25"][h - 1])
                cols["model_only"].append(d["model_only"][h - 1])
                cols["persistence"].append(d["now"])
                cols["ratio"].append(d["ratio"])
                cols["district"].append(d_id)
    return {k: np.asarray(v, dtype=object if k == "district" else float) for k, v in cols.items()}


def corrected(model_only: np.ndarray, ratio: np.ndarray, h: np.ndarray, floor: float, tau: float) -> np.ndarray:
    """Та же формула, что в airai/forecast.py: k(h) = 1 + (r − 1)·(floor + (1 − floor)·e^(−h/τ))."""
    k = 1 + (ratio - 1) * (floor + (1 - floor) * np.exp(-h / tau))
    return np.clip(model_only * k, 0.5, 500)


def fit_decay(p: dict[str, np.ndarray]) -> dict:
    """Подбор floor и τ по минимуму MAE относительно датчиков."""
    best = None
    for floor in FLOOR_GRID:
        for tau in TAU_GRID:
            mae = float(np.mean(np.abs(corrected(p["model_only"], p["ratio"], p["h"], floor, tau) - p["obs"])))
            if best is None or mae < best["mae"]:
                best = {"floor": float(floor), "tau_h": float(tau), "mae": round(mae, 2)}
    return best


def verify(records: list[dict], current_decay: tuple[float, float]) -> dict:
    p = pairs(records)
    n = len(p["h"])
    report: dict = {
        "generated_at": datetime.now().isoformat(timespec="minutes"),
        "records": len(records),
        "period": [records[0]["issue_time"], records[-1]["issue_time"]] if records else None,
        "pairs": n,
        "min_obs_sensors": MIN_OBS_SENSORS,
    }
    if n == 0:
        return report

    def mae(key, m):
        return round(float(np.mean(np.abs(p[key][m] - p["obs"][m]))), 2) if m.any() else None

    methods = ("forecast", "model_only", "persistence")
    everything = np.ones(n, dtype=bool)
    report["overall"] = {k: mae(k, everything) for k in methods}
    report["by_horizon"] = []
    for lo, hi in HORIZON_BUCKETS:
        m = (p["h"] >= lo) & (p["h"] <= hi)
        report["by_horizon"].append({"h": f"{lo}-{hi}", "n": int(m.sum()), **{k: mae(k, m) for k in methods}})
    report["by_district"] = {}
    for d_id in sorted(set(p["district"])):
        m = p["district"] == d_id
        report["by_district"][d_id] = {"n": int(m.sum()), **{k: mae(k, m) for k in methods}}

    floor, tau = current_decay
    cur = float(np.mean(np.abs(corrected(p["model_only"], p["ratio"], p["h"], floor, tau) - p["obs"])))
    report["decay_current"] = {"floor": floor, "tau_h": tau, "mae": round(cur, 2)}
    if n >= MIN_PAIRS_FOR_FIT:
        report["decay_fitted"] = fit_decay(p)
    else:
        report["decay_fitted"] = None
        report["decay_note"] = f"нужно ≥ {MIN_PAIRS_FOR_FIT} пар для подбора, сейчас {n}"
    return report
