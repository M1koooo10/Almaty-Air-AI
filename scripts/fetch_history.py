"""Скачивает историю погоды и PM2.5 для обучения модели.

Запуск:  python scripts/fetch_history.py
Результат:
  data/raw/history.csv.gz           почасовые ERA5 + CAMS PM2.5, центр Алматы (обучение)
  data/raw/forecast_weather.csv.gz  архивные ПРОГНОЗЫ погоды на тестовый период с заблаговременностью
                                    0–3 суток (честная проверка: модель видит ту погоду, что и в боевом режиме)
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai.config import FORECAST_LEAD_DAYS, HISTORY_START, RAW_DIR, TEST_START  # noqa: E402
from airai.data_sources import pm25_history, weather_forecast_archive, weather_history  # noqa: E402

CITY = (43.25, 76.92)  # центр города, ячейка CAMS накрывает всю застройку


def fetch_forecast_weather(end: date) -> pd.DataFrame:
    # на 2 суток раньше теста — для скользящих окон признаков (24 ч)
    start = date.fromisoformat(TEST_START) - timedelta(days=2)
    parts = []
    for lead in range(FORECAST_LEAD_DAYS + 1):
        print(f"Прогноз погоды, заблаговременность {lead} сут, {start} → {end} ...")
        w = weather_forecast_archive(*CITY, start, end, lead)
        parts.append(w.add_suffix(f"__d{lead}"))
    return pd.concat(parts, axis=1)


def main() -> None:
    start = date.fromisoformat(HISTORY_START)
    end = date.today() - timedelta(days=6)  # ERA5 публикуется с задержкой ~5 дней
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if "--forecast-only" not in sys.argv:
        print(f"Погода ERA5 {start} → {end} ...")
        w = weather_history(*CITY, start, end)
        print(f"  {len(w)} часов")
        print(f"PM2.5 CAMS {start} → {end} ...")
        a = pm25_history(*CITY, start, end)
        print(f"  {len(a)} часов, пропусков PM2.5: {a['pm25'].isna().sum()}")
        df = w.join(a, how="inner")
        out = RAW_DIR / "history.csv.gz"
        df.to_csv(out, float_format="%.2f")
        print("saved", out, len(df), "rows")

    fw = fetch_forecast_weather(end)
    out = RAW_DIR / "forecast_weather.csv.gz"
    fw.to_csv(out, float_format="%.2f")
    print("saved", out, len(fw), "rows, пропусков:", int(fw.isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
