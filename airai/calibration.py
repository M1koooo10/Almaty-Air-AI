"""Проверка EPA-коррекции датчиков AirGradient в Алматы по эталонной станции.

Формула EPA (airai/sensors.py) выведена по станциям США. Здесь она сверяется с местной реальностью:
датчик AirGradient «Qapparov» (OpenAQ 3243331: сырой pm02 и влажность) против эталонного монитора
AirNow (OpenAQ 8876) за ноябрь 2024 – ноябрь 2025. Других датчиков AirGradient, работавших
одновременно с эталоном, в OpenAQ нет: сеть Almaty Air Initiative появилась там в декабре 2025,
а эталон замолчал 14.11.2025.

Как у EPA (Barkjohn et al., 2021), сравнение — по суточным средним: они не зависят от сдвига
часов между источниками (у AirNow в OpenAQ время, похоже, расходится с датчиками на 1–2 ч)
и сглаживают разницу мест: датчик стоит в 4.9 км от эталона.

Сравниваются: сырое значение, формула EPA и местная формула той же формы
    PM2.5 = a · raw + b · RH + c,
подобранная методом наименьших квадратов. Местная формула проверяется честно — по месяцам:
каждый месяц предсказан формулой, подобранной на остальных (leave-one-month-out).
Запуск:  python scripts/check_sensor_correction.py  → models/sensor_correction_check.json
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .openaq import REFERENCE_STATION, load_station
from .sensors import CORRECTION_NAME, epa_pm25

SENSOR = {"id": 3243331, "name": "Qapparov köşesı (akbota.info)", "network": "AirGradient", "distance_km": 4.85}
USG = 35.4
MIN_HOURS = 18                     # сутки участвуют, если есть ≥ 18 общих часов
WINTER = [11, 12, 1, 2]
# заметно лучше — это не «на сотые»: менять формулу стоит, если местная снижает MAE хотя бы на 10%
MIN_GAIN = 0.10


def daily_pairs(raw: pd.Series, rh: pd.Series, ref: pd.Series, min_hours: int = MIN_HOURS) -> pd.DataFrame:
    """Суточные средние по часам, где есть и датчик (сырой PM2.5, влажность), и эталон."""
    j = pd.concat([raw.rename("raw"), rh.rename("rh"), ref.rename("ref")], axis=1, sort=True).dropna()
    n = j.resample("D").size()
    d = j.resample("D").mean()
    return d[n >= min_hours].dropna()


def fit_linear(d: pd.DataFrame) -> np.ndarray:
    X = np.c_[d["raw"], d["rh"], np.ones(len(d))]
    return np.linalg.lstsq(X, d["ref"].to_numpy(), rcond=None)[0]


def apply_linear(coef: np.ndarray, d: pd.DataFrame) -> np.ndarray:
    return coef[0] * d["raw"].to_numpy() + coef[1] * d["rh"].to_numpy() + coef[2]


def leave_month_out(d: pd.DataFrame) -> np.ndarray:
    """Прогноз местной формулы для каждого месяца по формуле, подобранной без него."""
    month = d.index.to_period("M")
    pred = np.empty(len(d))
    for m in month.unique():
        test = np.asarray(month == m)
        pred[test] = apply_linear(fit_linear(d[~test]), d[test])
    return pred


def scores(obs: np.ndarray, pred: np.ndarray) -> dict:
    e = pred - obs
    ss = float(((obs - obs.mean()) ** 2).sum())
    return {"n": len(obs), "mae": round(float(np.abs(e).mean()), 2), "bias": round(float(e.mean()), 2),
            "r2": round(1 - float((e ** 2).sum()) / ss, 3) if ss > 0 else None}


def compare(d: pd.DataFrame) -> dict:
    obs = d["ref"].to_numpy()
    methods = {
        "raw": d["raw"].to_numpy(),
        "epa": np.array([epa_pm25(r, h) for r, h in zip(d["raw"], d["rh"], strict=True)]),
        "local_cv": leave_month_out(d),
    }
    masks = {"all": np.ones(len(d), bool), "smog_days": obs > USG,
             "winter": np.asarray(d.index.month.isin(WINTER))}
    return {name: {k: scores(obs[m], v[m]) for k, v in methods.items()} for name, m in masks.items() if m.any()}


def verdict(cmp: dict) -> dict:
    epa, local = cmp["all"]["epa"]["mae"], cmp["all"]["local_cv"]["mae"]
    gain = (epa - local) / epa
    smog_worse = "smog_days" in cmp and cmp["smog_days"]["local_cv"]["mae"] > cmp["smog_days"]["epa"]["mae"]
    keep = gain < MIN_GAIN or smog_worse
    return {"keep_epa": keep, "local_gain": round(gain, 3), "local_worse_on_smog_days": smog_worse}


def run() -> dict:
    ref = load_station()
    raw = load_station(SENSOR["id"], "pm25")
    rh = load_station(SENSOR["id"], "relativehumidity")
    d = daily_pairs(raw, rh, ref)
    coef = fit_linear(d)
    cmp = compare(d)
    return {
        "generated_at": datetime.now().isoformat(timespec="minutes"),
        "reference": REFERENCE_STATION | {"source": "OpenAQ archive (AirNow)"},
        "sensor": SENSOR,
        "current_correction": CORRECTION_NAME,
        "days": len(d),
        "period": [str(d.index.min().date()), str(d.index.max().date())],
        "local_fit_all_days": {"a_raw": round(float(coef[0]), 3), "b_rh": round(float(coef[1]), 3),
                               "c": round(float(coef[2]), 2)},
        "daily": cmp,
        "verdict": verdict(cmp),
    }
