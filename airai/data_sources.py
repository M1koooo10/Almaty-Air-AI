"""Клиенты открытых источников данных.

* Open-Meteo Archive (ERA5)      — историческая погода, бесплатно, без ключа.
* Open-Meteo Forecast            — прогноз погоды на 3 дня + 3 прошедших дня.
* Open-Meteo Air Quality (CAMS)  — история и текущие значения PM2.5.
* AirGradient public API         — текущие показания городской сети датчиков Алматы.
"""
from __future__ import annotations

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
        except Exception as e:  # сеть может моргнуть — повторяем с паузой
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


def weather_history(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Почасовая погода ERA5 за период (местное время Алматы)."""
    parts = []
    for a, b in _chunks(start, end):
        p = _get_json(ARCHIVE_URL, {
            "latitude": lat, "longitude": lon, "start_date": a.isoformat(), "end_date": b.isoformat(),
            "hourly": ",".join(WEATHER_VARS), "timezone": TIMEZONE, "models": "best_match",
        })
        parts.append(_hourly_frame(p))
    return pd.concat(parts).sort_index()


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


def weather_forecast(points: list[tuple[float, float]], past_days: int = 3, days: int = 4) -> list[pd.DataFrame]:
    """Прогноз погоды для нескольких точек одним запросом (+ прошедшие дни для скользящих окон)."""
    p = _get_json(FORECAST_URL, {
        "latitude": ",".join(str(a) for a, _ in points),
        "longitude": ",".join(str(b) for _, b in points),
        "hourly": ",".join(WEATHER_VARS), "timezone": TIMEZONE,
        "past_days": past_days, "forecast_days": days,
    })
    if isinstance(p, dict):
        p = [p]
    return [_hourly_frame(x) for x in p]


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
            "rh": r.get("rhum"),
            "temp": r.get("atmp"),
            "timestamp": r.get("timestamp"),
        })
    return out, listed
