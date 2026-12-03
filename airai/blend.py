"""Гибрид «инерция + CatBoost» для коротких горизонтов.

На 1–2 часа вперёд текущее значение PM2.5 («инерция») почти всегда ближе к правде,
чем любая модель. Поэтому итоговый прогноз:

    PM2.5(h) = w(h) · PM2.5_сейчас + (1 − w(h)) · CatBoost(h)

Веса w(h) подбираются ТОЛЬКО на валидационной выборке (2025-01 … 2025-08)
для горизонтов h ≤ BLEND_MAX_H и линейно уходят в 0 к горизонту BLEND_ZERO_H.
Тестовая выборка в подборе не участвует.
"""
from __future__ import annotations

import json

import numpy as np

from .config import MODELS_DIR

BLEND_MAX_H = 6
BLEND_ZERO_H = 8
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
BLEND_FILE = MODELS_DIR / "blend.json"


def fit_weights(horizon: np.ndarray, persistence: np.ndarray, model: np.ndarray, y: np.ndarray) -> dict[int, float]:
    """Подбор w(h) по минимуму MAE для каждого горизонта h ≤ BLEND_MAX_H."""
    weights: dict[int, float] = {}
    for h in sorted(set(int(x) for x in horizon)):
        if h > BLEND_MAX_H:
            continue
        m = horizon == h
        maes = [np.mean(np.abs(w * persistence[m] + (1 - w) * model[m] - y[m])) for w in GRID]
        weights[h] = float(GRID[int(np.argmin(maes))])
    return weights


def weight(h, weights: dict) -> np.ndarray:
    """w(h) для любых горизонтов: интерполяция между подобранными точками, 0 начиная с BLEND_ZERO_H."""
    if not weights:
        return np.zeros_like(np.asarray(h, dtype=float))
    xs = [int(k) for k in sorted(weights, key=int)] + [BLEND_ZERO_H]
    ys = [float(weights[k]) for k in sorted(weights, key=int)] + [0.0]
    return np.interp(np.asarray(h, dtype=float), xs, ys, left=ys[0], right=0.0)


def apply(h, persistence, model, weights: dict) -> np.ndarray:
    w = weight(h, weights)
    return w * np.asarray(persistence, dtype=float) + (1 - w) * np.asarray(model, dtype=float)


def save(weights: dict[int, float]) -> None:
    BLEND_FILE.write_text(json.dumps({str(k): v for k, v in weights.items()}, indent=1), "utf-8")


def load() -> dict[int, float]:
    if not BLEND_FILE.exists():
        return {}
    return {int(k): float(v) for k, v in json.loads(BLEND_FILE.read_text("utf-8")).items()}
