"""Клиенты открытых источников данных.

* Open-Meteo Archive (ERA5)      — историческая погода, бесплатно, без ключа.
* Open-Meteo Forecast            — прогноз погоды на 3 дня + 3 прошедших дня.
* Open-Meteo Air Quality (CAMS)  — история и текущие значения PM2.5.
* AirGradient public API         — текущие показания городской сети датчиков Алматы.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

import pandas as pd

from .config import TIMEZONE, USER_AGENT, WEATHER_VARS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
AIRGRADIENT_URL = "https://api.airgradient.com/public/api/v1/world/locations/measures/current"

# Прямоугольник, в который попадает Алматы с пригородами.
ALMATY_BBOX = (43.03, 76.70, 43.45, 77.20)  # lat_min, lon_min, lat_max, lon_max


def _get_json(url: str, params: dict | None = None, retries: int = 4, timeout: int = 120):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        # сеть может моргнуть — повторяем с паузой. OSError покрывает таймауты, обрывы и HTTP-ошибки urllib,
        # ValueError — битый JSON. Ошибки в нашем коде (TypeError, KeyError…) не прячем за повторами.
        except (OSError, ValueError, http.client.HTTPException) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Не удалось получить {url}: {last}")


def _hourly_frame(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def _chunks(start: date, end: date, days: int = 365):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


# Сила инверсии: T(850 гПа, ~1.5 км над морем, ~700 м над городом) − T(2 м). Обычно воздух выше холоднее
# (разность около −4…−5 °C); если разность > 0 — тёплый слой лежит сверху, холодный воздух с дымом заперт
# у земли. Обе температуры берутся из ОДНОГО источника, иначе в разность попадёт расхождение моделей.
# В архиве ERA5 Open-Meteo уровней давления нет, поэтому для истории — Historical Forecast API
# (те же прогностические модели, что и в боевом режиме, данные с 2022-08).
INVERSION_VARS = ["temperature_2m", "temperature_850hPa"]


def _inversion(df: pd.DataFrame) -> pd.Series:
    return (df["temperature_850hPa"] - df["temperature_2m"]).rename("inversion_dt")


def inversion_history(lat: float, lon: float, start: date, end: date) -> pd.Series:
    parts = []
    for a, b in _chunks(start, end, days=180):
        p = _get_json(HIST_FORECAST_URL, {
            "latitude": lat, "longitude": lon, "start_date": a.isoformat(), "end_date": b.isoformat(),
            "hourly": ",".join(INVERSION_VARS), "timezone": TIMEZONE,
        })
        parts.append(_inversion(_hourly_frame(p)))
    return pd.concat(parts).sort_index()


def weather_history(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Почасовая погода ERA5 за период (местное время Алматы) + сила инверсии inversion_dt."""
    parts = []
    for a, b in _chunks(start, end):
        p = _get_json(ARCHIVE_URL, {
            "latitude": lat, "longitude": lon, "start_date": a.isoformat(), "end_date": b.isoformat(),
            "hourly": ",".join(WEATHER_VARS), "timezone": TIMEZONE, "models": "best_match",
        })
        parts.append(_hourly_frame(p))
    w = pd.concat(parts).sort_index()
    return w.join(inversion_history(lat, lon, start, end), how="left")


def pm25_history(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Почасовой PM2.5 и PM10 (CAMS) за период."""
    parts = []
    for a, b in _chunks(start, end):
        p = _get_json(AIR_URL, {
            "latitude": lat, "longitude": lon, "start_date": a.isoformat(), "end_date": b.isoformat(),
            "hourly": "pm2_5,pm10", "timezone": TIMEZONE,
        })
        parts.append(_hourly_frame(p))
    return pd.concat(parts).sort_index().rename(columns={"pm2_5": "pm25"})


PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
# Previous Runs API: суффикс _previous_dayN — прогноз, выпущенный за N суток до целевого часа
# (заблаговременность 24·N … 24·N+23 ч). Высоты слоя перемешивания там нет — её берём
# из Historical Forecast API (короткая заблаговременность, но та же прогностическая модель).
NO_PREVIOUS_RUNS = {"boundary_layer_height"}


def weather_forecast_archive(lat: float, lon: float, start: date, end: date, lead_day: int) -> pd.DataFrame:
    """Архивный прогноз погоды с заблаговременностью lead_day суток (0 = ближайший прогон).

    Нужен, чтобы проверить модель на той погоде, которую она получает в боевом режиме,
    а не на реанализе ERA5 («идеально известной» погоде).
    """
    suffix = f"_previous_day{lead_day}" if lead_day else ""
    main_vars = [v for v in WEATHER_VARS if v not in NO_PREVIOUS_RUNS]
    parts = []
    for a, b in _chunks(start, end, days=120):
        p = _get_json(PREVIOUS_RUNS_URL, {
            "latitude": lat, "longitude": lon, "start_date": a.isoformat(), "end_date": b.isoformat(),
            "hourly": ",".join(v + suffix for v in main_vars), "timezone": TIMEZONE,
        })
        df = _hourly_frame(p)
        df.columns = [c.removesuffix(suffix) if suffix else c for c in df.columns]
        q = _get_json(HIST_FORECAST_URL, {
            "latitude": lat, "longitude": lon, "start_date": a.isoformat(), "end_date": b.isoformat(),
            "hourly": ",".join(sorted(NO_PREVIOUS_RUNS | set(INVERSION_VARS))), "timezone": TIMEZONE,
        })
        hf = _hourly_frame(q)
        # уровней давления в Previous Runs нет: инверсия, как и высота слоя перемешивания, — короткой заблаговременности
        parts.append(df.join(hf[sorted(NO_PREVIOUS_RUNS)]).join(_inversion(hf)))
    return pd.concat(parts).sort_index()[[*WEATHER_VARS, "inversion_dt"]]


def weather_forecast(points: list[tuple[float, float]], past_days: int = 3, days: int = 4) -> list[pd.DataFrame]:
    """Прогноз погоды для нескольких точек одним запросом (+ прошедшие дни для скользящих окон)."""
    p = _get_json(FORECAST_URL, {
        "latitude": ",".join(str(a) for a, _ in points),
        "longitude": ",".join(str(b) for _, b in points),
        "hourly": ",".join([*WEATHER_VARS, "temperature_850hPa"]), "timezone": TIMEZONE,
        "past_days": past_days, "forecast_days": days,
    })
    if isinstance(p, dict):
        p = [p]
    out = []
    for x in p:
        f = _hourly_frame(x)
        f["inversion_dt"] = _inversion(f)
        out.append(f.drop(columns="temperature_850hPa"))
    return out


def other_pollutants_forecast(lat: float, lon: float, days: int = 4) -> pd.DataFrame:
    """Прогноз CAMS для PM10 и NO₂, мкг/м³. Сетка CAMS над Алматы грубая — районы не различаются,
    поэтому это прогноз для всего города (проверено: все 8 точек районов дают одинаковые значения)."""
    p = _get_json(AIR_URL, {
        "latitude": lat, "longitude": lon, "hourly": "pm10,nitrogen_dioxide", "timezone": TIMEZONE,
        "past_days": 1, "forecast_days": days,
    })
    return _hourly_frame(p).rename(columns={"nitrogen_dioxide": "no2"})


def pm25_recent(lat: float, lon: float, past_days: int = 3) -> pd.DataFrame:
    """Последние дни PM2.5 (CAMS) — нужны модели как «текущее состояние»."""
    p = _get_json(AIR_URL, {
        "latitude": lat, "longitude": lon, "hourly": "pm2_5,pm10", "timezone": TIMEZONE,
        "past_days": past_days, "forecast_days": 1,
    })
    return _hourly_frame(p).rename(columns={"pm2_5": "pm25"})


def airgradient_almaty() -> tuple[list[dict], int]:
    """Текущие показания датчиков AirGradient в Алматы (публичный API, без ключа).

    Возвращает (работающие датчики с данными, всего датчиков сети в районе Алматы).
    """
    rows = _get_json(AIRGRADIENT_URL, timeout=90)
    lat0, lon0, lat1, lon1 = ALMATY_BBOX
    out = []
    listed = 0
    for r in rows:
        lat, lon, pm = r.get("latitude"), r.get("longitude"), r.get("pm02")
        if lat is None or lon is None or not (lat0 <= lat <= lat1 and lon0 <= lon <= lon1):
            continue
        listed += 1
        if pm is None or r.get("offline"):
            continue
        out.append({
            "id": r.get("locationId"),
            "name": r.get("publicLocationName") or r.get("locationName") or "",
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "pm25": float(pm),
            "pm10": r.get("pm10"),
            "rh": r.get("rhum"),
            "temp": r.get("atmp"),
            "timestamp": r.get("timestamp"),
        })
    return out, listed
