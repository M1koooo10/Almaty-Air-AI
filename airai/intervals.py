"""Неопределённость прогноза: интервал 80% и вероятность смога (≥ «вредно для чувствительных»).

Отдельная модель CatBoost `MultiQuantile` предсказывает квантили log1p(PM2.5) на уровнях LEVELS.
Квантили не меняются при монотонных преобразованиях, поэтому после expm1 это квантили самого PM2.5.

1. Интервал 80% = квантили 10% и 90%, откалиброванные конформно (CQR, Romano et al. 2019): на отдельной
   части валидации считается, на сколько нужно расширить (или сузить) интервал в лог-шкале, чтобы он
   накрывал правду в 80% случаев. Сдвиг свой для каждой группы горизонтов.
2. Вероятность P(PM2.5 > порога) — по функции распределения, кусочно-линейной между квантилями.

Точечный прогноз на сайте — по-прежнему основная модель (Tweedie + инерция); интервал строится вокруг неё
и всегда её содержит.
"""
from __future__ import annotations

import json

import numpy as np

from .config import MODELS_DIR

LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
LO, HI = LEVELS.index(0.1), LEVELS.index(0.9)
COVERAGE = 0.8
GROUPS = [(1, 6), (7, 24), (25, 48), (49, 72)]
USG_THRESHOLD = 35.5  # мкг/м³: начало категории «вредно для чувствительных» (US EPA 2024)
LOSS = "MultiQuantile:alpha=" + ",".join(str(x) for x in LEVELS)
MODEL_FILE = MODELS_DIR / "catboost_pm25_q.cbm"
CALIB_FILE = MODELS_DIR / "intervals.json"


def group_of(h) -> np.ndarray:
    h = np.asarray(h)
    return np.select([(h >= a) & (h <= b) for a, b in GROUPS], list(range(len(GROUPS))), default=len(GROUPS) - 1)


def sorted_quantiles(model, X) -> np.ndarray:
    """Квантили log1p(PM2.5), shape (n, len(LEVELS)); сортировка устраняет редкие пересечения квантилей."""
    q = np.asarray(model.predict(X), dtype=float)
    return np.sort(q.reshape(len(q), -1), axis=1)


def fit_shift(Q: np.ndarray, y, h) -> dict[int, float]:
    """Конформный сдвиг для интервала 10–90% по группам горизонтов (в лог-шкале)."""
    ly = np.log1p(np.asarray(y, dtype=float))
    g = group_of(h)
    out = {}
    for i in range(len(GROUPS)):
        m = g == i
        n = int(m.sum())
        if n == 0:
            out[i] = 0.0
            continue
        e = np.maximum(Q[m, LO] - ly[m], ly[m] - Q[m, HI])
        out[i] = float(np.quantile(e, min(1.0, COVERAGE * (1 + 1 / n))))
    return out


def interval(Q: np.ndarray, h, shift: dict) -> tuple[np.ndarray, np.ndarray]:
    """Нижняя и верхняя граница интервала 80%, мкг/м³."""
    s = np.array([shift[int(g)] for g in group_of(h)])
    lo = np.expm1(Q[:, LO] - s)
    hi = np.expm1(Q[:, HI] + s)
    return np.clip(lo, 0, None), np.clip(hi, 0, None)


def p_exceed(Q: np.ndarray, threshold=USG_THRESHOLD) -> np.ndarray:
    """P(PM2.5 > threshold): функция распределения линейна между квантилями (в лог-шкале).

    threshold — число или массив (свой порог для каждой строки: так учитывается поправка датчиков,
    P(k·Y > t) = P(Y > t / k)). За крайними квантилями точнее сказать нельзя: ниже 5%-квантиля → 0.975,
    выше 95%-го → 0.025.
    """
    lt = np.log1p(np.broadcast_to(np.asarray(threshold, dtype=float), (len(Q),)))
    lv = np.asarray(LEVELS)
    out = np.empty(len(Q))
    for i, row in enumerate(Q):
        if lt[i] <= row[0]:
            out[i] = 1 - lv[0] / 2
        elif lt[i] >= row[-1]:
            out[i] = (1 - lv[-1]) / 2
        else:
            out[i] = 1 - np.interp(lt[i], row, lv)
    return out


def evaluate(Q: np.ndarray, y, h, shift: dict, point, base_rate: float, winter=None) -> dict:
    """Качество неопределённости на отложенных данных: покрытие интервала, ширина, Brier, надёжность.

    point — точечный прогноз сайта: интервал, как и на сайте, расширяется так, чтобы его содержать.
    base_rate — доля смоговых часов на обучении (климатологический прогноз вероятности для Brier skill).
    """
    y = np.asarray(y, dtype=float)
    lo, hi = interval(Q, h, shift)
    point = np.asarray(point, dtype=float)
    lo, hi = np.minimum(lo, point), np.maximum(hi, point)
    cov = (y >= lo) & (y <= hi)
    width = hi - lo
    p = p_exceed(Q)
    o = (y >= USG_THRESHOLD).astype(float)
    brier = float(np.mean((p - o) ** 2))
    brier_ref = float(np.mean((base_rate - o) ** 2))
    g = group_of(h)
    rel = []
    for a, b in [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        m = (p >= a) & (p < b)
        if m.any():
            rel.append({"bin": f"{a:.1f}–{min(b, 1):.1f}", "n": int(m.sum()),
                        "predicted": round(float(p[m].mean()), 3), "observed": round(float(o[m].mean()), 3)})
    out = {
        "coverage_target": COVERAGE,
        "coverage": round(float(cov.mean()), 3),
        "coverage_by_horizon": {f"{a}-{b}": round(float(cov[g == i].mean()), 3) for i, (a, b) in enumerate(GROUPS) if (g == i).any()},
        "width_median": round(float(np.median(width)), 1),
        "usg_threshold": USG_THRESHOLD,
        "brier": round(brier, 4), "brier_climatology": round(brier_ref, 4),
        "brier_skill": round(1 - brier / brier_ref, 3) if brier_ref > 0 else None,
        "reliability": rel,
    }
    if winter is not None and np.any(winter):
        w = np.asarray(winter)
        out["coverage_winter"] = round(float(cov[w].mean()), 3)
        out["width_median_winter"] = round(float(np.median(width[w])), 1)
    return out


def save_calibration(shift: dict, extra: dict) -> None:
    CALIB_FILE.write_text(json.dumps({"levels": LEVELS, "coverage": COVERAGE, "groups": GROUPS,
                                      "shift_log": {str(k): v for k, v in shift.items()}, **extra}, indent=1), "utf-8")


def load_calibration() -> dict | None:
    if not CALIB_FILE.exists():
        return None
    c = json.loads(CALIB_FILE.read_text("utf-8"))
    c["shift_log"] = {int(k): float(v) for k, v in c["shift_log"].items()}
    return c
