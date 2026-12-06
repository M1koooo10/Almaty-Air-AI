"""Сохраняет свежий прогноз и снимок датчиков в архив и пересчитывает сверку с реальностью.

Запуск:  python scripts/archive_forecast.py [папка_архива]   (по умолчанию ./archive)
Берёт:   web/data/forecast.json  (его пишет scripts/build_static.py)
Пишет:   <архив>/forecasts/ГГГГ/ММ/ГГГГ-ММ-ДДTЧЧ.json.gz,  <архив>/verification.json
         и для сайта: web/data/sensor_history.json — показания датчиков за сутки (карта),
         web/data/verification.json — сверка с датчиками и «обещали / было» по районам

В GitHub Actions папка архива — рабочее дерево ветки `data` (см. .github/workflows/forecast.yml).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai.archive import actual_vs_forecast, load_records, save_record, sensor_history, verify
from airai.config import WEB_DIR
from airai.forecast import DECAY_FLOOR, DECAY_TAU_H


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "archive"
    fc = json.loads((WEB_DIR / "data" / "forecast.json").read_text("utf-8"))
    path = save_record(root, fc)
    print("saved", path, path.stat().st_size, "bytes")

    records = load_records(root)
    report = verify(records, (DECAY_FLOOR, DECAY_TAU_H))
    (root / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"records {report['records']}, pairs forecast↔sensors {report['pairs']}")
    if report.get("overall"):
        print("  MAE vs sensors:", report["overall"])
        print("  decay current:", report["decay_current"], " fitted:", report.get("decay_fitted"))

    site = {**report, "series": actual_vs_forecast(records)}
    vpath = WEB_DIR / "data" / "verification.json"
    vpath.write_text(json.dumps(site, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(f"site verification: {sum(len(v) for v in site['series']['districts'].values())} points, "
          f"{vpath.stat().st_size} bytes")

    hist = sensor_history(records)
    out = WEB_DIR / "data" / "sensor_history.json"
    out.write_text(json.dumps(hist, ensure_ascii=False, separators=(",", ":")), "utf-8")
    n_pts = sum(len(v) for v in hist["sensors"].values())
    print(f"sensor history: {len(hist['sensors'])} sensors, {n_pts} points, {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
