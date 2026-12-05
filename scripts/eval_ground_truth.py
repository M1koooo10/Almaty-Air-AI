"""Проверка цели обучения и поправки по датчикам на эталонной станции OpenAQ (airai/groundtruth.py).

    python scripts/fetch_openaq.py        # один раз: data/raw/openaq_8876.csv.gz
    python scripts/eval_ground_truth.py   → models/ground_truth.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai import groundtruth
from airai.config import MODELS_DIR


def main() -> None:
    rep = groundtruth.run()
    (MODELS_DIR / "ground_truth.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({k: rep[k] for k in ("target_vs_reality", "decay", "period_B", "check_B")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
