"""Проверка задним числом по наземной эталонной станции (OpenAQ 8876, AirNow, Алмалинский район).

Модель учится на CAMS — у него многолетняя история, но это модель, а не измерение. Эталонная станция
даёт то, чего нет у CAMS: реальность. Здесь проверяется:

1. **Цель обучения:** насколько CAMS отличается от реальности — в среднем, по месяцам и в часы смога.
2. **Поправка по датчикам:** станция подставляется вместо датчиков района. Для каждого выпуска t0
   r = реальность(t0) / CAMS(t0), прогноз = модель · k(h) — ровно как в airai/forecast.py.
   Сравниваются: модель без поправки, с поправкой (текущие константы затухания и подобранные
   на более раннем периоде, и прежние экспертные 0.35 / 18 ч) и инерция реальности. Ошибка считается относительно станции.

Подбор констант — на периоде A (до VAL_START), проверка — на периоде B (с VAL_START), где модель
ещё и сама не видела данных. Запуск:  python scripts/eval_ground_truth.py  → models/ground_truth.json
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from . import archive, blend, modeling
from .config import VAL_START
from .features import FEATURES
from .forecast import DECAY_FLOOR, DECAY_TAU_H, RATIO_CLIP, load_model
from .openaq import REFERENCE_STATION, load_station
from .train import build_dataset, load_history

USG = 35.4                       # порог «вредно для чувствительных» (US EPA), мкг/м³
WINTER = [11, 12, 1, 2]          # отопительный сезон
BUCKETS = [(1, 6), (7, 24), (25, 48), (49, 72)]
EXPERT = (0.35, 18.0)           # прежние экспертные константы затухания — для сравнения


def target_comparison(cams: pd.Series, ref: pd.Series) -> dict:
    """CAMS против реальности на общих часах."""
    j = pd.concat([ref.rename("ref"), cams.rename("cams")], axis=1, sort=True).dropna()
    smog = j[j["ref"] > USG]
    by_month = j.groupby(j.index.month).mean()
    return {
        "hours": len(j),
        "period": [j.index.min().strftime("%Y-%m-%d"), j.index.max().strftime("%Y-%m-%d")],
        "mean": {"ref": round(j["ref"].mean(), 1), "cams": round(j["cams"].mean(), 1)},
        "mae": round(float((j["cams"] - j["ref"]).abs().mean()), 2),
        "corr_log": round(float(np.corrcoef(np.log1p(j["ref"]), np.log1p(j["cams"]))[0, 1]), 3),
        "by_month": [{"m": int(m), "ref": round(r.ref, 1), "cams": round(r.cams, 1)} for m, r in by_month.iterrows()],
        "smog_hours": {"n": len(smog), "share": round(len(smog) / len(j), 3),
                       "ref": round(smog["ref"].mean(), 1), "cams": round(smog["cams"].mean(), 1),
                       "cams_also_usg": round(float((smog["cams"] > USG).mean()), 3)},
    }


def hindcast(data: pd.DataFrame, ref: pd.Series) -> pd.DataFrame:
    """Прогнозы модели по выпускам истории + реальность в момент выпуска и в момент цели."""
    d = data.copy()
    d["ref_now"] = ref.reindex(d["t_issue"]).to_numpy()
    d["obs"] = ref.reindex(d["t_target"]).to_numpy()
    d = d.dropna(subset=["ref_now", "obs"]).reset_index(drop=True)
    model = load_model()
    h = d["horizon"].to_numpy()
    d["model_only"] = blend.apply(h, d["pm25_now"].to_numpy(), modeling.predict(model, d[FEATURES]), blend.load())
    d["ratio"] = np.clip(d["ref_now"] / np.maximum(d["pm25_now"], 1.0), *RATIO_CLIP)
    return d


def _scores(obs: np.ndarray, pred: np.ndarray) -> dict:
    smog = obs > USG
    hit = (pred > USG)
    return {
        "mae": round(float(np.mean(np.abs(pred - obs))), 2),
        "bias": round(float(np.mean(pred - obs)), 2),
        # смог угадан: доля смоговых часов, где и прогноз выше порога; ложные тревоги — доля прогнозов смога без смога
        "smog_recall": round(float(hit[smog].mean()), 3) if smog.any() else None,
        "false_alarm": round(float((~smog[hit]).mean()), 3) if hit.any() else None,
    }


def evaluate(d: pd.DataFrame, current: tuple[float, float], fitted: tuple[float, float]) -> dict:
    h, obs, mo, r = (d[k].to_numpy() for k in ("horizon", "obs", "model_only", "ratio"))
    methods = {
        "model_only": mo,
        "corrected_expert": archive.corrected(mo, r, h, *EXPERT),
        "corrected_current": archive.corrected(mo, r, h, *current),
        "corrected_fitted": archive.corrected(mo, r, h, *fitted),
        "persistence": d["ref_now"].to_numpy(),
    }
    winter = d["t_target"].dt.month.isin(WINTER).to_numpy()
    out = {"n": len(d), "overall": {k: _scores(obs, v) for k, v in methods.items()},
           "winter": {k: _scores(obs[winter], v[winter]) for k, v in methods.items()}, "by_horizon": []}
    for lo, hi in BUCKETS:
        m = (h >= lo) & (h <= hi)
        out["by_horizon"].append({"h": f"{lo}-{hi}", **{k: round(float(np.mean(np.abs(v[m] - obs[m]))), 2)
                                                         for k, v in methods.items()}})
    return out


def run() -> dict:
    ref = load_station()
    hist = load_history()
    d = hindcast(build_dataset(hist), ref)
    a = d[d["t_issue"] < pd.Timestamp(VAL_START)]
    b = d[d["t_issue"] >= pd.Timestamp(VAL_START)]
    fit = archive.fit_decay({"h": a["horizon"].to_numpy(dtype=float),
                             **{k: a[k].to_numpy(dtype=float) for k in ("obs", "model_only", "ratio")}})
    current = (DECAY_FLOOR, DECAY_TAU_H)
    fitted = (fit["floor"], fit["tau_h"])
    return {
        "generated_at": datetime.now().isoformat(timespec="minutes"),
        "station": REFERENCE_STATION | {"source": "OpenAQ archive (AirNow)"},
        "target_vs_reality": target_comparison(hist["pm25"], ref),
        "decay": {"current": {"floor": current[0], "tau_h": current[1]},
                  "expert": {"floor": EXPERT[0], "tau_h": EXPERT[1]},
                  "fitted_on_A": fit, "period_A": [str(a["t_issue"].min().date()), str(a["t_issue"].max().date())]},
        "period_B": [str(b["t_issue"].min().date()), str(b["t_issue"].max().date())],
        "check_B": evaluate(b, current, fitted),
    }
