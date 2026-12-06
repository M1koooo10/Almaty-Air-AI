"""Скачивает историю PM2.5 станций OpenAQ из открытого архива (без ключа).

    python scripts/fetch_openaq.py                 → data/raw/openaq_8876.csv.gz (эталонная станция AirNow)
    python scripts/fetch_openaq.py 3243331         → датчик AirGradient «Qapparov» (сырой PM2.5 + влажность,
                                                      нужен для python scripts/check_sensor_correction.py)
    python scripts/fetch_openaq.py 8876 12345      → указанные станции
    OPENAQ_API_KEY=… python scripts/fetch_openaq.py --find   → список станций OpenAQ в Алматы (нужен ключ)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai import openaq
from airai.config import RAW_DIR
from airai.data_sources import ALMATY_BBOX


def main() -> None:
    args = sys.argv[1:]
    if args == ["--find"]:
        print(json.dumps(openaq.find_locations(*ALMATY_BBOX), ensure_ascii=False, indent=1))
        return
    ids = [int(a) for a in args] or [openaq.REFERENCE_STATION["id"]]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for loc in ids:
        df = openaq.fetch_station(loc)
        path = openaq.station_path(loc)
        df.round(1).to_csv(path, compression={"method": "gzip", "mtime": 0})
        s = df["pm25"].dropna()
        print(f"{loc}: {len(s)} hours, {s.index.min()} … {s.index.max()}, mean {s.mean():.1f}, "
              f"columns {list(df.columns)} → {path}")


if __name__ == "__main__":
    main()
