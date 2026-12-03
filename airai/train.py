"""Обучение CatBoost-модели прогноза PM2.5 на 1–72 часа вперёд.

Запуск:  python -m airai.train
Нужно:   data/raw/history.csv.gz  (см. scripts/fetch_history.py)
Пишет:   models/catboost_pm25.cbm, models/metrics.json, web/data/model.json

Схема «прямого многошагового прогноза»: одна модель, горизонт (1..72 ч) — это признак.
Для каждого момента выпуска t0 и горизонта h строится пример:
    признаки погоды и календаря в момент t0+h  +  состояние PM2.5 в момент t0  →  PM2.5(t0+h)
Проверка честная: модель учится на прошлом и проверяется на будущем (сплит по времени).
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from .aqi import category
from .config import MODELS_DIR, RAW_DIR, WEB_DIR
from .features import FEATURE_LABELS, FEATURES, calendar_features, weather_features

HORIZONS = [1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 30, 36, 42, 48, 54, 60, 66, 72]
ISSUE_EVERY_H = 3
VAL_START = pd.Timestamp("2025-01-01")
TEST_START = pd.Timestamp("2025-09-01")
GAP = pd.Timedelta(hours=72)  # зазор между выборками, чтобы цели не пересекались

PARAMS = dict(
    loss_function="RMSE",
    iterations=3000,
    learning_rate=0.03,  # подобрано на валидации (2025-01..2025-08), см. README
    depth=6,
    l2_leaf_reg=6,
    random_seed=42,
    thread_count=-1,
    verbose=250,
    allow_writing_files=False,
)


def load_history() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "history.csv.gz", parse_dates=["time"], index_col="time")
    df = df[~df.index.duplicated()].asfreq("h")
    df["pm25"] = df["pm25"].interpolate(limit=3)
    return df


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    p = df["pm25"]
    W = weather_features(df)
    C = calendar_features(df.index)
    X_t = pd.concat([W, C], axis=1)  # признаки «в момент цели»

    state = pd.DataFrame({
        "pm25_now": p,
        "pm25_24h": p.rolling(24, min_periods=12).mean(),
        "pm25_7d": p.rolling(168, min_periods=48).mean(),
        "pm25_trend_6h": p - p.shift(6),
        "hour_issue": df.index.hour,
    }, index=df.index)
    issue = state[(df.index.hour % ISSUE_EVERY_H == 0)].dropna()

    parts = []
    for h in HORIZONS:
        tgt_time = issue.index + pd.Timedelta(hours=int(h))
        part = issue.copy()
        part["horizon"] = h
        part[X_t.columns] = X_t.reindex(tgt_time).to_numpy()
        part["y"] = p.reindex(tgt_time).to_numpy()
        part["t_issue"] = issue.index
        part["t_target"] = tgt_time
        parts.append(part)
    data = pd.concat(parts, ignore_index=True)
    return data.dropna(subset=["y"]).reset_index(drop=True)


def split(data: pd.DataFrame):
    ti = data["t_issue"]
    train = data[ti < VAL_START - GAP]
    val = data[(ti >= VAL_START) & (ti < TEST_START - GAP)]
    test = data[ti >= TEST_START]
    return train, val, test


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    cat_true = [category(v) for v in y]
    cat_pred = [category(v) for v in p]
    return {
        "mae": round(float(np.mean(np.abs(err))), 2),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "r2": round(1 - ss_res / ss_tot, 3),
        "aqi_category_accuracy": round(float(np.mean([a == b for a, b in zip(cat_true, cat_pred)])), 3),
        "n": int(len(y)),
    }


def main() -> None:
    t_start = time.time()
    df = load_history()
    data = build_dataset(df)
    train, val, test = split(data)
    print(f"rows: train={len(train)} val={len(val)} test={len(test)}")

    def pool(d):
        return Pool(d[FEATURES], np.log1p(d["y"]))

    model = CatBoostRegressor(**PARAMS, od_type="Iter", od_wait=300, use_best_model=True)
    model.fit(pool(train), eval_set=pool(val))
    best_iter = int(model.get_best_iteration()) + 1
    print("best iteration:", best_iter)

    # --- Оценка на будущем периоде (сентябрь 2025 → конец данных) ---
    pred = np.expm1(model.predict(test[FEATURES]))
    y = test["y"].to_numpy()
    persistence = test["pm25_now"].to_numpy()
    clim_tbl = train.assign(m=train["t_target"].dt.month, hh=train["t_target"].dt.hour).groupby(["m", "hh"])["y"].mean()
    clim = clim_tbl.reindex(pd.MultiIndex.from_arrays([test["t_target"].dt.month, test["t_target"].dt.hour])).to_numpy()

    overall = {
        "catboost": metrics(y, pred),
        "persistence": metrics(y, persistence),
        "climatology": metrics(y, clim),
    }
    winter = test["t_target"].dt.month.isin([11, 12, 1, 2]).to_numpy()
    winter_m = {
        "catboost": metrics(y[winter], pred[winter]),
        "persistence": metrics(y[winter], persistence[winter]),
        "climatology": metrics(y[winter], clim[winter]),
    }
    by_h = []
    for h in HORIZONS:
        m = (test["horizon"] == h).to_numpy()
        by_h.append({
            "h": h,
            "catboost": round(float(np.mean(np.abs(pred[m] - y[m]))), 2),
            "persistence": round(float(np.mean(np.abs(persistence[m] - y[m]))), 2),
            "climatology": round(float(np.mean(np.abs(clim[m] - y[m]))), 2),
        })
    print(json.dumps(overall, indent=1))

    # Пример: как модель прогнозировала на сутки вперёд прошлой зимой.
    ex = test[(test["horizon"] == 24)].copy()
    ex["pred"] = pred[(test["horizon"] == 24).to_numpy()]
    ex = ex[(ex["t_target"] >= "2025-12-01") & (ex["t_target"] < "2026-01-15")].sort_values("t_target")
    example = {
        "t": ex["t_target"].dt.strftime("%Y-%m-%dT%H:%M").tolist(),
        "actual": ex["y"].round(1).tolist(),
        "forecast": ex["pred"].round(1).tolist(),
        "persistence": ex["pm25_now"].round(1).tolist(),
    }

    # --- Финальная модель на всех данных ---
    final_params = {**PARAMS, "iterations": best_iter, "verbose": 500}
    final = CatBoostRegressor(**final_params)
    final.fit(pool(data))
    MODELS_DIR.mkdir(exist_ok=True)
    final.save_model(str(MODELS_DIR / "catboost_pm25.cbm"))

    imp = final.get_feature_importance(type="PredictionValuesChange")
    importance = sorted(
        ({"feature": f, "importance": round(float(v), 2), "label": FEATURE_LABELS[f]} for f, v in zip(FEATURES, imp)),
        key=lambda r: -r["importance"],
    )
    monthly = df["pm25"].resample("MS").mean().round(1)

    report = {
        "model": "CatBoostRegressor",
        "version": datetime.now().strftime("%Y.%m.%d"),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "data_period": [str(df.index.min().date()), str(df.index.max().date())],
        "hours_of_data": int(df["pm25"].notna().sum()),
        "training_rows": int(len(data)),
        "features": FEATURES,
        "n_features": len(FEATURES),
        "horizons": HORIZONS,
        "best_iteration": best_iter,
        "params": {k: v for k, v in PARAMS.items() if k not in ("verbose", "thread_count", "allow_writing_files")},
        "split": {
            "train": f"{df.index.min().date()} → {(VAL_START - GAP).date()}",
            "validation": f"{VAL_START.date()} → {(TEST_START - GAP).date()}",
            "test": f"{TEST_START.date()} → {df.index.max().date()}",
        },
        "test_overall": overall,
        "test_winter": winter_m,
        "test_by_horizon": by_h,
        "importance": importance,
        "example_winter_24h": example,
        "monthly_pm25": {"t": monthly.index.strftime("%Y-%m").tolist(), "pm25": monthly.tolist()},
        "train_seconds": round(time.time() - t_start, 1),
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    (WEB_DIR / "data").mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "data" / "model.json").write_text(json.dumps(report, ensure_ascii=False), "utf-8")
    print(f"done in {report['train_seconds']} s")


if __name__ == "__main__":
    main()
