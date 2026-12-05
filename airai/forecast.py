"""Боевой прогноз PM2.5 по районам Алматы на 72 часа.

Шаги:
1. Прогноз погоды Open-Meteo для каждого района (+3 прошедших дня для скользящих окон).
2. Текущий фон PM2.5 (CAMS) — «состояние атмосферы» в момент выпуска прогноза.
3. CatBoost предсказывает PM2.5 на 1..72 ч для каждого района по его собственной погоде.
   На горизонтах до 8 ч прогноз смешивается с инерцией (airai/blend.py, веса из валидации).
4. Поправка по живым датчикам AirGradient: модель обучена на модельных данных CAMS,
   а датчики показывают реальный уровень в каждом районе. Отношение r = «медиана датчиков
   района / CAMS сейчас» переносится на прогноз с весом, который затухает с горизонтом:

       k(h) = 1 + (r − 1) · (0.30 + 0.70 · exp(−h / 6))

   При h → 72 ч вес стремится к 0.30, а не к нулю: районные различия (частный сектор
   с печным отоплением, рельеф) устойчивы, поэтому 30% поправки сохраняются. Константы
   подобраны задним числом по эталонной станции OpenAQ (airai/groundtruth.py): на 2022–2024
   подбор, на 2025 проверка — MAE 12.38 против 12.85 у прежних экспертных 0.35 и 18 ч.
   Когда наберётся архив районных датчиков, их можно уточнить по нему (airai/archive.py).
5. SHAP-значения CatBoost объясняют, какие факторы подняли или снизили прогноз.

Запуск:  python -m airai.forecast   (печатает сводку и пишет web/data/forecast.json)
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from . import blend, intervals, modeling
from .advice import best_window
from .aqi import aqi, category, pm25_to_aqi
from .config import DISTRICTS, FORECAST_HOURS, MODELS_DIR, TIMEZONE, WEB_DIR
from .data_sources import airgradient_almaty, other_pollutants_forecast, pm25_recent, weather_forecast
from .features import FEATURES, STATE_HISTORY_H, calendar_features, state_features, weather_features
from .geo import district_of
from .sensors import CORRECTION_NAME, correct_sensors

CITY = (43.25, 76.92)
MIN_SENSORS = 3          # сколько датчиков нужно району, чтобы доверять его медиане полностью
RATIO_CLIP = (0.3, 4.0)  # защита от аномалий
DECAY_FLOOR = 0.30       # доля поправки датчиков, которая сохраняется на дальних горизонтах
DECAY_TAU_H = 6.0        # характерное время затухания поправки, часы (см. models/ground_truth.json)

FACTOR_GROUPS = {
    "wind": ["wind_speed_10m", "wind_gusts_10m", "wind_u", "wind_v", "wind_speed_24h", "calm_hours_24h"],
    "inversion": ["boundary_layer_height", "blh_min_12h", "inv_dt", "inv_dt_max_12h", "inv_hours_24h"],
    "temperature": ["temperature_2m", "temp_24h", "temp_change_24h", "dew_point_2m"],
    "humidity": ["relative_humidity_2m", "rh_24h", "precipitation", "precip_24h", "snowfall", "snow_24h", "cloud_cover"],
    "pressure": ["surface_pressure", "pressure_change_24h"],
    "sun": ["shortwave_radiation"],
    "daytime": ["hour", "hour_issue"],
    "season": ["doy_sin", "doy_cos", "heating_season"],
    "weekday": ["dow", "is_weekend"],
    "current": ["pm25_now", "pm25_24h", "pm25_trend_6h", "horizon"],
}


@lru_cache(maxsize=1)
def load_model() -> CatBoostRegressor:
    m = CatBoostRegressor()
    m.load_model(str(MODELS_DIR / "catboost_pm25.cbm"))
    return m


@lru_cache(maxsize=1)
def load_interval_model() -> tuple[CatBoostRegressor, dict] | None:
    """Квантильная модель и калибровка интервала (airai/intervals.py); None — если ещё не обучена."""
    calib = intervals.load_calibration()
    if calib is None or not intervals.MODEL_FILE.exists():
        return None
    m = CatBoostRegressor()
    m.load_model(str(intervals.MODEL_FILE))
    return m, calib


def _r(x, n=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def district_ratio(sensors: list[dict], d_id: str, city_median: float | None, cams_now: float) -> tuple[float, float | None, int]:
    """Отношение реального уровня в районе к фону CAMS, со «сжатием» к городской медиане при малом числе датчиков."""
    vals = [s["pm25"] for s in sensors if s["district"] == d_id]
    n = len(vals)
    if city_median is None:
        return 1.0, None, 0
    if n == 0:
        level = city_median
    else:
        med = statistics.median(vals)
        level = (n * med + MIN_SENSORS * city_median) / (n + MIN_SENSORS) if n < MIN_SENSORS else med
    ratio = float(np.clip(level / max(cams_now, 1.0), *RATIO_CLIP))
    return ratio, level, n


def ratio_weight(h: np.ndarray) -> np.ndarray:
    """Насколько сильно переносить поправку датчиков на горизонт h часов."""
    return DECAY_FLOOR + (1 - DECAY_FLOOR) * np.exp(-h / DECAY_TAU_H)


def explain(model: CatBoostRegressor, X: pd.DataFrame) -> tuple[float, list[dict]]:
    """SHAP по группам факторов, усреднённый за ближайшие 24 часа. Эффект в процентах."""
    shap = model.get_feature_importance(Pool(X), type="ShapValues")  # (n, f+1), в шкале сырого выхода (логарифм)
    base = float(modeling.from_raw(shap[0, -1], model))
    mean_contrib = shap[:24, :-1].mean(axis=0)
    idx = {f: i for i, f in enumerate(FEATURES)}
    out = []
    for g, feats in FACTOR_GROUPS.items():
        s = float(sum(mean_contrib[idx[f]] for f in feats))
        out.append({"factor": g, "effect_pct": round((math.exp(s) - 1) * 100, 1)})
    out.sort(key=lambda r: -abs(r["effect_pct"]))
    return base, out


# История фона PM2.5 для признаков состояния: окно pm25_7d — 168 ч, плюс запас на пропуски.
# Раньше запрашивалось 3 дня, и «недельный фон» на сайте на деле был трёхдневным (тест test_train_serve_*).
STATE_HISTORY_DAYS = STATE_HISTORY_H // 24 + 1
WEATHER_PAST_DAYS = 3  # для погодных окон хватает 24 ч, берём с запасом


def assemble_features(w: pd.DataFrame, pm_hist: pd.Series, t0: pd.Timestamp, horizons) -> pd.DataFrame:
    """Признаки модели для прогноза из момента t0 — те же функции, что и в airai/train.py.

    w — почасовая погода района (прошлые дни + прогноз), pm_hist — фон PM2.5 до t0 включительно.
    """
    target_times = pd.DatetimeIndex([t0 + pd.Timedelta(int(h), unit="h") for h in horizons])
    X = pd.concat([weather_features(w).reindex(target_times), calendar_features(target_times)], axis=1)
    for k, v in state_features(pm_hist, t0).items():
        X[k] = v
    X["horizon"] = np.asarray(horizons)
    return X[FEATURES]


def other_pollutants(t0: pd.Timestamp, target_times: pd.DatetimeIndex) -> dict | None:
    """PM10 и NO₂ для всего города — прогноз CAMS как есть (своей модели и поправки по датчикам нет:
    датчиков NO₂ в городе нет, PM10 у AirGradient не калибруется). None — если CAMS недоступен."""
    try:
        df = other_pollutants_forecast(*CITY)
    except Exception:  # noqa: BLE001 — дополнительный блок; основной прогноз PM2.5 от него не зависит
        return None
    out = {"source": "CAMS (Open-Meteo Air Quality)", "scope": "city"}
    for key in ("pm10", "no2"):
        s = df[key].astype(float)
        now = s.get(t0)
        now = None if now is None or pd.isna(now) else float(now)
        series = s.reindex(target_times)
        daily = []
        for day, grp in series.groupby(target_times.date):
            grp = grp.dropna()
            if len(grp) < 6:
                continue
            mx = float(grp.max())
            daily.append({"date": str(day), "max": _r(mx), "aqi_max": aqi(mx, key), "category": category(mx, key)})
        out[key] = {"now": _r(now), "aqi": aqi(now, key), "category": category(now, key),
                    "series": [_r(v) for v in series], "daily": daily}
    return out


def make_forecast(now: datetime | None = None) -> dict:
    tz = ZoneInfo(TIMEZONE)
    now = now or datetime.now(tz)
    t0 = pd.Timestamp(now.replace(minute=0, second=0, microsecond=0, tzinfo=None))
    model = load_model()
    qm = load_interval_model()
    weights = blend.load()

    # 1. Погода для 8 районов + центр
    points = [(d["lat"], d["lon"]) for d in DISTRICTS]
    weather = weather_forecast(points, past_days=WEATHER_PAST_DAYS, days=4)

    # 2. Фон PM2.5 (CAMS)
    try:
        cams = pm25_recent(*CITY, past_days=STATE_HISTORY_DAYS)["pm25"].interpolate(limit=3)
        cams_hist = cams.loc[:t0].dropna()
        cams_ok = len(cams_hist) >= 24
    except Exception:  # noqa: BLE001 — любой сбой CAMS: прогноз продолжается по датчикам (cams_ok=False на сайте)
        cams_ok = False

    # 3. Живые датчики
    try:
        sensors, sensors_listed = airgradient_almaty()
    except Exception:  # noqa: BLE001 — без датчиков прогноз всё равно строится по CAMS
        sensors, sensors_listed = [], 0
    # pm02 в API AirGradient сырой: поправка EPA на влажность и завышение недорогих датчиков (airai/sensors.py)
    correct_sensors(sensors)
    for s in sensors:
        s["district"] = district_of(s["lat"], s["lon"])
    in_city = [s["pm25"] for s in sensors if s["district"]]
    city_median = statistics.median(in_city) if in_city else None

    if not cams_ok:
        # запасной вариант: состояние атмосферы берём по датчикам
        level = city_median if city_median is not None else 25.0
        cams_hist = pd.Series(level, index=pd.date_range(t0 - pd.Timedelta(47, unit="h"), t0, freq="h"))
    state = state_features(cams_hist, t0)
    cams_now = state["pm25_now"]

    horizons = np.arange(1, FORECAST_HOURS + 1)
    target_times = pd.DatetimeIndex([t0 + pd.Timedelta(int(h), unit="h") for h in horizons])
    times = [t.strftime("%Y-%m-%dT%H:%M") for t in target_times]

    districts_out = []
    all_series = []
    for d, w in zip(DISTRICTS, weather, strict=True):  # меньше погодных рядов, чем районов, — ошибка, а не тихий пропуск района
        X = assemble_features(w, cams_hist, t0, horizons)
        base_pred = blend.apply(horizons, state["pm25_now"], modeling.predict(model, X), weights)

        ratio, level_now, n_sens = district_ratio(sensors, d["id"], city_median, cams_now)
        k = 1 + (ratio - 1) * ratio_weight(horizons)
        pm = np.clip(base_pred * k, 0.5, 500)
        all_series.append(pm)

        # Неопределённость: интервал 80% и вероятность смога. Поправка датчиков k масштабирует распределение
        # так же, как точечный прогноз: границы × k, а P(k·Y > порог) = P(Y > порог / k).
        unc = {}
        if qm is not None:
            Q = intervals.sorted_quantiles(qm[0], X)
            lo, hi = intervals.interval(Q, horizons, qm[1]["shift_log"])
            lo, hi = np.minimum(lo * k, pm), np.maximum(hi * k, pm)
            p_usg = intervals.p_exceed(Q, intervals.USG_THRESHOLD / k)
            unc = {"pm25_lo": [_r(v) for v in lo], "pm25_hi": [_r(v) for v in hi],
                   "p_usg": [round(float(v), 2) for v in p_usg]}

        base, factors = explain(model, X)
        cur = w.reindex([t0]).iloc[0]
        now_pm = level_now if level_now is not None else float(cams_now)

        daily = []
        for day, grp in pd.Series(pm, index=target_times).groupby(target_times.date):
            if len(grp) < 6:
                continue
            row = {"date": str(day), "mean": _r(grp.mean()), "max": _r(grp.max()),
                   "aqi_max": pm25_to_aqi(grp.max()), "category": category(grp.mean())}
            if unc:
                # самый рискованный час дня: вероятность, что PM2.5 превысит порог «вредно для чувствительных»
                idx = np.isin(target_times.date, [day])
                row["p_usg_max"] = round(float(np.max(np.asarray(unc["p_usg"])[idx])), 2)
            daily.append(row)

        districts_out.append({
            "id": d["id"],
            "name": {"ru": d["name_ru"], "kk": d["name_kk"], "en": d["name_en"]},
            "now": {"pm25": _r(now_pm), "aqi": pm25_to_aqi(now_pm), "category": category(now_pm),
                    "sensors": n_sens, "source": "sensors" if n_sens else ("city_sensors" if city_median else "model")},
            "pm25": [_r(v) for v in pm],
            "model_only": [_r(v) for v in base_pred],
            **unc,
            "sensor_ratio": round(ratio, 2),
            "weather_now": {
                "temp": _r(cur.get("temperature_2m")), "rh": _r(cur.get("relative_humidity_2m"), 0),
                "wind": _r(cur.get("wind_speed_10m")), "wind_dir": _r(cur.get("wind_direction_10m"), 0),
                "blh": _r(cur.get("boundary_layer_height"), 0), "cloud": _r(cur.get("cloud_cover"), 0),
            },
            "weather_hourly": {
                "temp": [_r(v) for v in X["temperature_2m"]],
                "wind": [_r(v) for v in X["wind_speed_10m"]],
                "blh": [_r(v, 0) for v in X["boundary_layer_height"]],
            },
            "daily": daily,
            "peak": {"t": times[int(np.argmax(pm))], "pm25": _r(pm.max()), "aqi": pm25_to_aqi(pm.max())},
            "best_walk": best_window(times, pm),
            "explain": {"base_pm25": _r(base), "factors": factors},
        })

    city = np.mean(all_series, axis=0)
    city_now = city_median if city_median is not None else float(cams_now)
    return {
        "generated_at": datetime.now(tz).isoformat(timespec="minutes"),
        "issue_time": t0.strftime("%Y-%m-%dT%H:%M"),
        "timezone": TIMEZONE,
        "times": times,
        "city": {
            "now": {"pm25": _r(city_now), "aqi": pm25_to_aqi(city_now), "category": category(city_now)},
            "pm25": [_r(v) for v in city],
            "cams_now": _r(cams_now),
            "cams_ok": cams_ok,
            "pollutants": other_pollutants(t0, target_times),  # PM10 и NO₂ — прогноз CAMS для всего города
            "sensors_total": len(sensors),
            "sensors_listed": sensors_listed,
            "sensors_in_city": len(in_city),
        },
        "method": {
            "blend_weights": {str(k): v for k, v in weights.items()},
            "sensor_decay": {"floor": DECAY_FLOOR, "tau_h": DECAY_TAU_H, "ratio_clip": list(RATIO_CLIP),
                             "min_sensors": MIN_SENSORS},
            "sensor_correction": CORRECTION_NAME,
            "intervals": ({"coverage": intervals.COVERAGE, "usg_threshold": intervals.USG_THRESHOLD,
                           "method": "MultiQuantile + CQR"} if qm is not None else None),
        },
        "districts": districts_out,
        # pm10, rh, temp сайту не нужны, но сохраняются в архиве (scripts/archive_forecast.py):
        # по ним потом можно подобрать поправку недорогих датчиков на влажность.
        "sensors": [{k: s.get(k) for k in ("id", "name", "lat", "lon", "pm25", "pm25_raw", "pm10", "rh", "temp", "district", "timestamp")}
                    for s in sensors],
        "sources": {
            "weather": "Open-Meteo Forecast API",
            "background": "Open-Meteo Air Quality API (CAMS)",
            "sensors": "AirGradient public API (Almaty Air Initiative), EPA-коррекция показаний",
            "boundaries": "© OpenStreetMap contributors",
        },
    }


def main() -> None:
    fc = make_forecast()
    out = WEB_DIR / "data" / "forecast.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fc, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(f"issue {fc['issue_time']}  sensors in city {fc['city']['sensors_in_city']}, online "
          f"{fc['city']['sensors_total']} of {fc['city']['sensors_listed']}  "
          f"city now PM2.5={fc['city']['now']['pm25']}  CAMS={fc['city']['cams_now']}")
    for d in fc["districts"]:
        print(f"  {d['id']:10s} now={d['now']['pm25']:>6} (n={d['now']['sensors']:>2})  ratio={d['sensor_ratio']:<5} "
              f"peak={d['peak']['pm25']} @ {d['peak']['t']}  top factor: {d['explain']['factors'][0]}")
    print("saved", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
