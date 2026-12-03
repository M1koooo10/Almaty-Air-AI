"""Скачивает историю погоды и PM2.5 для обучения модели.

Запуск:  python scripts/fetch_history.py
Результат: data/raw/history.csv.gz  (почасовые данные, центр Алматы)
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai.config import HISTORY_START, RAW_DIR  # noqa: E402
from airai.data_sources import pm25_history, weather_history  # noqa: E402

CITY = (43.25, 76.92)  # центр города, ячейка CAMS накрывает всю застройку


def main() -> None:
    start = date.fromisoformat(HISTORY_START)
    end = date.today() - timedelta(days=6)  # ERA5 публикуется с задержкой ~5 дней
    print(f"Погода ERA5 {start} → {end} ...")
    w = weather_history(*CITY, start, end)
    print(f"  {len(w)} часов")
    print(f"PM2.5 CAMS {start} → {end} ...")
    a = pm25_history(*CITY, start, end)
    print(f"  {len(a)} часов, пропусков PM2.5: {a['pm25'].isna().sum()}")
    df = w.join(a, how="inner")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / "history.csv.gz"
    df.to_csv(out, float_format="%.2f")
    print("saved", out, len(df), "rows")


if __name__ == "__main__":
    main()
