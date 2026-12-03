"""Собирает статическую версию сайта для GitHub Pages.

Запуск:  python scripts/build_static.py
Пишет:   web/data/forecast.json, web/data/districts.geojson, web/data/model.json
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai.config import DATA_DIR, MODELS_DIR, WEB_DIR  # noqa: E402
from airai.forecast import main as forecast_main  # noqa: E402


def main() -> None:
    out = WEB_DIR / "data"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA_DIR / "almaty_districts.geojson", out / "districts.geojson")
    shutil.copy(MODELS_DIR / "metrics.json", out / "model.json")
    forecast_main()


if __name__ == "__main__":
    main()
