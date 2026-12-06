"""Проверка EPA-коррекции датчиков AirGradient по эталонной станции в Алматы (airai/calibration.py).

    python scripts/fetch_openaq.py 8876 3243331      # один раз: эталон и датчик AirGradient рядом
    python scripts/check_sensor_correction.py        → models/sensor_correction_check.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai import calibration
from airai.config import MODELS_DIR


def main() -> None:
    rep = calibration.run()
    (MODELS_DIR / "sensor_correction_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), "utf-8")
    print(f"days {rep['days']} {rep['period']}, local fit {rep['local_fit_all_days']}")
    for part, methods in rep["daily"].items():
        print(f"  {part:9s}", {k: (v["n"], v["mae"], v["bias"], v["r2"]) for k, v in methods.items()})
    print("verdict:", rep["verdict"])


if __name__ == "__main__":
    main()
