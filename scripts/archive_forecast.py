"""Сохраняет свежий прогноз и снимок датчиков в архив и пересчитывает сверку с реальностью.

Запуск:  python scripts/archive_forecast.py [папка_архива]   (по умолчанию ./archive)
Берёт:   web/data/forecast.json  (его пишет scripts/build_static.py)
Пишет:   <архив>/forecasts/ГГГГ/ММ/ГГГГ-ММ-ДДTЧЧ.json.gz  и  <архив>/verification.json

В GitHub Actions папка архива — рабочее дерево ветки `data` (см. .github/workflows/forecast.yml).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai.archive import load_records, save_record, verify  # noqa: E402
from airai.config import WEB_DIR  # noqa: E402
from airai.forecast import DECAY_FLOOR, DECAY_TAU_H  # noqa: E402


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "archive"
    fc = json.loads((WEB_DIR / "data" / "forecast.json").read_text("utf-8"))
    path = save_record(root, fc)
    print("saved", path, path.stat().st_size, "bytes")

    report = verify(load_records(root), (DECAY_FLOOR, DECAY_TAU_H))
    (root / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"records {report['records']}, pairs forecast↔sensors {report['pairs']}")
    if report.get("overall"):
        print("  MAE vs sensors:", report["overall"])
        print("  decay current:", report["decay_current"], " fitted:", report.get("decay_fitted"))


if __name__ == "__main__":
    main()
