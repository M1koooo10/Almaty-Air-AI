"""Перевод ТЭЦ-2 на газ: изменился ли фон PM2.5 (пункт 5.2, методика — airai/tpp2.py).

Запуск:  python scripts/check_tpp2.py            (нужен ключ OpenAQ: OPENAQ_API_KEY или файл .env)
         python scripts/check_tpp2.py --refresh  (скачать суточные ряды датчиков заново)
Берёт:   суточные средние датчиков AirGradient в Алматы из OpenAQ API v3 (сырой PM2.5 и влажность),
         CAMS PM2.5 и погоду ERA5 для центра города (Open-Meteo)
Пишет:   data/raw/openaq_airgradient_daily.csv.gz (кэш датчиков), models/tpp2_check.json
Повторить после 1 апреля 2027: сравнивается январь–март 2027 с январём–мартом 2026.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai import openaq, tpp2
from airai.config import MODELS_DIR, RAW_DIR
from airai.data_sources import ALMATY_BBOX, pm25_history, weather_history
from airai.train import load_history

CITY = (43.25, 76.92)
CACHE = RAW_DIR / "openaq_airgradient_daily.csv.gz"


def fetch_sensors(key: str) -> pd.DataFrame:
    locs = [loc for loc in openaq.find_locations(*ALMATY_BBOX)
            if loc["provider"] == "AirGradient" and (loc["last"] or "") >= tpp2.BEFORE_START.isoformat()]
    parts = []
    for i, loc in enumerate(locs, 1):
        d = openaq.location_daily(loc["id"], key)
        if {"pm25", "relativehumidity"} <= set(d.columns):
            parts.append(d.rename_axis("date").reset_index().assign(location=loc["id"]))
        print(f"\r{i}/{len(locs)} датчиков", end="", flush=True)
        time.sleep(3.1)  # ≤ 60 запросов в минуту (лимит бесплатного ключа)
    print()
    return pd.concat(parts, ignore_index=True)[["date", "location", "pm25", "relativehumidity"]]


def main() -> None:
    if CACHE.exists() and "--refresh" not in sys.argv:
        sensors = pd.read_csv(CACHE, parse_dates=["date"])
    else:
        sensors = fetch_sensors(openaq.api_key())
        sensors.round({"pm25": 2, "relativehumidity": 2}).to_csv(CACHE, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"датчиков: {sensors['location'].nunique()}, суточных значений: {len(sensors)}")

    start, end = tpp2.BEFORE_START - timedelta(days=2), date.today() - timedelta(days=6)  # ERA5 — с задержкой ~5 сут
    hourly = weather_history(*CITY, start, end).join(pm25_history(*CITY, start, end)[["pm25"]], how="inner")
    d = tpp2.daily_frame(tpp2.city_daily(sensors), hourly)
    # естественный разброс «год к году» — эталонная станция AirNow против CAMS (data/raw/openaq_8876.csv.gz,
    # см. scripts/fetch_openaq.py) на погоде и CAMS из data/raw/history.csv.gz
    st = openaq.load_station()
    st_day = st.resample("D").mean()[st.resample("D").count() >= 18].rename("sensors")
    ref = tpp2.daily_frame(st_day, load_history())
    report = {"generated_at": datetime.now().isoformat(timespec="minutes"),
              "sensors": int(sensors["location"].nunique()), **tpp2.analyze(d, ref)}
    out = MODELS_DIR / "tpp2_check.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
