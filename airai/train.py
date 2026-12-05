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

import argparse
import json
import os
import sys
import time
from datetime import date, datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from . import blend, intervals, modeling
from .aqi import category
from .config import FORECAST_LEAD_DAYS, MODELS_DIR, RAW_DIR, WEB_DIR
from .config import TEST_START as _TEST_START
from .config import VAL_START as _VAL_START
from .features import FEATURE_LABELS, FEATURES, WEATHER_FEATURES, calendar_features, state_frame, weather_features

HORIZONS = [1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 30, 36, 42, 48, 54, 60, 66, 72]
ISSUE_EVERY_H = 3
VAL_START = pd.Timestamp(_VAL_START)
TEST_START = pd.Timestamp(_TEST_START)
# Интервалы — через Timedelta(n, unit="h"): форма Timedelta(hours=n) с NumPy 2.5 и pandas 2.2 давала
# DeprecationWarning (в будущих версиях NumPy — ошибка). Сейчас pandas 3, форма оставлена как надёжная.
GAP = pd.Timedelta(72, unit="h")  # зазор между выборками, чтобы цели не пересекались

PARAMS = {
    "loss_function": modeling.LOSS,  # Tweedie на самом PM2.5 (раньше log1p + RMSE занижал пики), см. airai/modeling.py
    "iterations": 3000,
    "learning_rate": 0.03,  # подобрано на валидации (2025-01..2025-08), см. README
    "depth": 6,
    "l2_leaf_reg": 6,
    "random_seed": 42,
    "thread_count": -1,
    "verbose": 250,
    "allow_writing_files": False,
}

# Контроль качества при переобучении: новая модель не публикуется, если на том же тестовом окне
# её MAE хуже прежней более чем на MAX_DEGRADATION или она не лучше простых базовых методов.
MAX_DEGRADATION = 0.03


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

    state = state_frame(p)  # та же функция, что и в боевом прогнозе (airai/features.py)
    issue = state[(state.index.hour % ISSUE_EVERY_H == 0)].dropna()

    parts = []
    for h in HORIZONS:
        tgt_time = issue.index + pd.Timedelta(int(h), unit="h")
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
        "aqi_category_accuracy": round(float(np.mean([a == b for a, b in zip(cat_true, cat_pred, strict=True)])), 3),
        "aqi_category_macro_f1": round(macro_f1(cat_true, cat_pred), 3),
        "n": len(y),
    }


def macro_f1(true: list, pred: list) -> float:
    """Macro-F1 по категориям AQI (среднее F1 по всем встретившимся категориям)."""
    labels = sorted(set(true) | set(pred))
    f1s = []
    for c in labels:
        tp = sum(1 for a, b in zip(true, pred, strict=True) if a == c and b == c)
        fp = sum(1 for a, b in zip(true, pred, strict=True) if a != c and b == c)
        fn = sum(1 for a, b in zip(true, pred, strict=True) if a == c and b != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def lead_day(horizon) -> np.ndarray:
    """Какой архивный прогноз погоды брать для горизонта h: выпущенный не позже чем за h часов.

    Прогноз «за N суток» имеет заблаговременность 24·N … 24·N+23 ч, поэтому N = ⌈h/24⌉
    гарантирует заблаговременность ≥ h (оценка с запасом, а не в пользу модели).
    """
    return np.minimum(np.ceil(np.asarray(horizon) / 24).astype(int), FORECAST_LEAD_DAYS)


def forecast_weather_eval(test: pd.DataFrame, model: CatBoostRegressor, weights: dict, clim: np.ndarray) -> dict | None:
    """Проверка на ПРОГНОЗНОЙ погоде — той, что модель получает в боевом режиме.

    Основные метрики считаются с погодой «как она случилась» (реанализ/анализ), то есть
    в предположении идеального прогноза погоды. Здесь погодные признаки целевого часа заменяются
    признаками из архивного прогноза Open-Meteo, выпущенного за ⌈h/24⌉ суток до цели.
    """
    path = RAW_DIR / "forecast_weather.csv.gz"
    if not path.exists():
        print("нет", path, "— проверка на прогнозной погоде пропущена (scripts/fetch_history.py)")
        return None
    fw = pd.read_csv(path, parse_dates=["time"], index_col="time")
    fw = fw[~fw.index.duplicated()].asfreq("h")
    X = test[FEATURES].copy()
    lead = lead_day(test["horizon"].to_numpy())
    for n in range(1, FORECAST_LEAD_DAYS + 1):
        cols = [c for c in fw.columns if c.endswith(f"__d{n}")]
        W = weather_features(fw[cols].rename(columns=lambda c: c.split("__")[0]))
        m = lead == n
        X.loc[m, WEATHER_FEATURES] = W.reindex(test.loc[m, "t_target"]).to_numpy()
    ok = X[WEATHER_FEATURES].notna().all(axis=1).to_numpy()
    if ok.mean() < 0.8:
        print(f"прогнозная погода покрывает только {ok.mean():.0%} теста — проверка пропущена")
        return None

    sub = test[ok]
    y = sub["y"].to_numpy()
    h = sub["horizon"].to_numpy()
    pers = sub["pm25_now"].to_numpy()
    pred_fw = modeling.predict(model, X[ok])
    pred_ideal = modeling.predict(model, sub[FEATURES])
    methods = {
        "hybrid": blend.apply(h, pers, pred_fw, weights),
        "catboost": pred_fw,
        "hybrid_ideal_weather": blend.apply(h, pers, pred_ideal, weights),
        "persistence": pers,
        "climatology": clim[ok],
    }
    winter = sub["t_target"].dt.month.isin([11, 12, 1, 2]).to_numpy()
    by_h = []
    for hh in HORIZONS:
        m = h == hh
        by_h.append({"h": hh, "lead_day": int(lead_day(hh)),
                     **{k: round(float(np.mean(np.abs(v[m] - y[m]))), 2) for k, v in methods.items()}})
    return {
        "source": "Open-Meteo Previous Runs API (best_match), заблаговременность ⌈h/24⌉ сут; "
                  "высота слоя перемешивания — Historical Forecast API (короткая заблаговременность)",
        "coverage": round(float(ok.mean()), 3),
        "overall": {k: metrics(y, v) for k, v in methods.items()},
        "winter": {k: metrics(y[winter], v[winter]) for k, v in methods.items()},
        "by_horizon": by_h,
    }


def _window_end(split_text: str) -> date:
    return date.fromisoformat(split_text.split("→")[-1].strip())


def quality_gate(prev: dict | None, test: pd.DataFrame, hybrid: np.ndarray, overall: dict) -> dict:
    """Решает, можно ли заменить опубликованную модель новой."""
    checks = []
    for base in ("persistence", "climatology"):
        checks.append({
            "check": f"hybrid_beats_{base}",
            "passed": overall["hybrid"]["mae"] < overall[base]["mae"],
            "new": overall["hybrid"]["mae"], "baseline": overall[base]["mae"],
        })
    if prev is not None:
        try:
            prev_start = date.fromisoformat(prev["split"]["test"].split("→")[0].strip())
            prev_end = _window_end(prev["split"]["test"])
            prev_mae = float(prev["test_overall"]["hybrid"]["mae"])
        except (KeyError, ValueError):
            prev_start = None
        if prev_start is None or prev_start != test["t_target"].min().date():
            checks.append({"check": "no_regression_vs_previous", "passed": True,
                           "note": "тестовое окно прежней модели другое — сравнение пропущено"})
        else:
            # сравниваем на тех же строках, что были в тесте прежней модели: то же окно дат и те же часы выпуска
            # (раньше выпуски шли раз в 3 ч; у метрик без поля issue_every_h — тоже 3 ч)
            prev_every = int(prev.get("issue_every_h", 3))
            m = ((test["t_target"].dt.date <= prev_end) & (test["t_issue"].dt.hour % prev_every == 0)).to_numpy()
            new_mae = round(float(np.mean(np.abs(hybrid[m] - test["y"].to_numpy()[m]))), 2)
            checks.append({
                "check": "no_regression_vs_previous",
                "passed": new_mae <= prev_mae * (1 + MAX_DEGRADATION),
                "window": f"{prev_start} → {prev_end}", "issues_every_h": prev_every, "new": new_mae, "previous": prev_mae,
                "previous_version": prev.get("version"), "max_degradation": MAX_DEGRADATION,
            })
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def _step_summary(gate: dict, fw_eval: dict | None) -> None:
    """В GitHub Actions — короткий отчёт на странице запуска (виден и при провале контроля)."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = [f"### Контроль качества: {'пройден ✅' if gate['passed'] else 'НЕ пройден ❌'}", "",
             "| Проверка | Итог | Детали |", "|---|---|---|"]
    for c in gate["checks"]:
        details = ", ".join(f"{k}={v}" for k, v in c.items() if k not in ("check", "passed"))
        lines.append(f"| {c['check']} | {'✅' if c['passed'] else '❌'} | {details} |")
    if fw_eval:
        o = fw_eval["overall"]
        lines += ["", (f"MAE гибрида на прогнозной погоде: **{o['hybrid']['mae']}** "
                       f"(при идеально известной погоде {o['hybrid_ideal_weather']['mae']})")]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Обучение модели PM2.5")
    ap.add_argument("--force", action="store_true", help="сохранить модель, даже если контроль качества не пройден")
    args = ap.parse_args(argv)
    t_start = time.time()
    metrics_path = MODELS_DIR / "metrics.json"
    prev = json.loads(metrics_path.read_text("utf-8")) if metrics_path.exists() else None
    df = load_history()
    data = build_dataset(df)
    train, val, test = split(data)
    print(f"rows: train={len(train)} val={len(val)} test={len(test)}")

    def pool(d):
        return Pool(d[FEATURES], modeling.target(d["y"]))

    # Валидация делится по времени. Первая половина (январь–апрель, с зимой и отопительным сезоном) —
    # ранняя остановка обеих моделей: на ней у кривой потерь чёткий минимум. На всей валидации кривая почти
    # плоская (весна–лето с чистым воздухом), и «минимум» случайно гуляет от 455 до 1091 дерева.
    # Вторая половина (через зазор) — калибровка интервала. Веса гибрида — по всей валидации.
    cut = val["t_issue"].quantile(0.5)
    v_es, v_cal = val[val["t_issue"] < cut], val[val["t_issue"] >= cut + GAP]
    model = CatBoostRegressor(**PARAMS, od_type="Iter", od_wait=300, use_best_model=True)
    model.fit(pool(train), eval_set=pool(v_es))
    best_iter = int(model.get_best_iteration()) + 1
    print("best iteration:", best_iter)

    # --- Гибрид с инерцией: веса подбираются только на валидации ---
    val_pred = modeling.predict(model, val[FEATURES])
    weights = blend.fit_weights(val["horizon"].to_numpy(), val["pm25_now"].to_numpy(), val_pred, val["y"].to_numpy())
    print("blend weights (validation):", weights)

    # --- Оценка на будущем периоде (сентябрь 2025 → конец данных) ---
    pred = modeling.predict(model, test[FEATURES])
    y = test["y"].to_numpy()
    persistence = test["pm25_now"].to_numpy()
    hybrid = blend.apply(test["horizon"].to_numpy(), persistence, pred, weights)
    clim_tbl = train.assign(m=train["t_target"].dt.month, hh=train["t_target"].dt.hour).groupby(["m", "hh"])["y"].mean()
    clim = clim_tbl.reindex(pd.MultiIndex.from_arrays([test["t_target"].dt.month, test["t_target"].dt.hour])).to_numpy()

    methods = {"hybrid": hybrid, "catboost": pred, "persistence": persistence, "climatology": clim}
    overall = {k: metrics(y, v) for k, v in methods.items()}
    # Зима = отопительный сезон с самым сильным смогом: ноябрь–февраль.
    winter = test["t_target"].dt.month.isin([11, 12, 1, 2]).to_numpy()
    winter_m = {k: metrics(y[winter], v[winter]) for k, v in methods.items()}
    by_h = []
    for h in HORIZONS:
        m = (test["horizon"] == h).to_numpy()
        by_h.append({"h": h, **{k: round(float(np.mean(np.abs(v[m] - y[m]))), 2) for k, v in methods.items()}})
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

    # --- Честная проверка: погода из прогноза, а не «как случилась» ---
    fw_eval = forecast_weather_eval(test, model, weights, clim)
    if fw_eval:
        print("на прогнозной погоде:", {k: v["mae"] for k, v in fw_eval["overall"].items()})

    # --- Контроль качества: не заменяем опубликованную модель худшей ---
    gate = quality_gate(prev, test, hybrid, overall)
    print("quality gate:", json.dumps(gate, ensure_ascii=False))
    _step_summary(gate, fw_eval)
    if not gate["passed"]:
        if not args.force:
            print("Контроль качества НЕ пройден — модель и метрики не сохранены. "
                  "Чтобы сохранить всё равно: python -m airai.train --force", file=sys.stderr)
            sys.exit(1)
        print("Контроль качества не пройден, но указан --force — сохраняем.")
    gate["forced"] = bool(args.force and not gate["passed"])

    # --- Финальная модель на всех данных ---
    final_params = {**PARAMS, "iterations": best_iter, "verbose": 500}
    final = CatBoostRegressor(**final_params)
    final.fit(pool(data))
    MODELS_DIR.mkdir(exist_ok=True)
    final.save_model(str(MODELS_DIR / "catboost_pm25.cbm"))
    blend.save(weights)

    # --- Неопределённость: квантильная модель + конформная калибровка интервала 80% (airai/intervals.py) ---
    # Та же схема, что у основной модели: ранняя остановка — v_es, калибровка интервала — v_cal.
    def qpool(d):
        return Pool(d[FEATURES], np.log1p(d["y"]))

    qparams = {**PARAMS, "loss_function": intervals.LOSS}
    qmodel = CatBoostRegressor(**qparams, od_type="Iter", od_wait=300, use_best_model=True)
    qmodel.fit(qpool(train), eval_set=qpool(v_es))
    q_iter = int(qmodel.get_best_iteration()) + 1
    shift = intervals.fit_shift(intervals.sorted_quantiles(qmodel, v_cal[FEATURES]), v_cal["y"], v_cal["horizon"])
    base_rate = float(np.mean(train["y"] >= intervals.USG_THRESHOLD))
    interval_report = intervals.evaluate(
        intervals.sorted_quantiles(qmodel, test[FEATURES]), y, test["horizon"].to_numpy(), shift,
        point=hybrid, base_rate=base_rate, winter=winter)
    print("intervals (test):", {k: interval_report[k] for k in ("coverage", "width_median", "brier_skill")})
    qfinal = CatBoostRegressor(**{**qparams, "iterations": q_iter, "verbose": 500})
    qfinal.fit(qpool(data))
    qfinal.save_model(str(intervals.MODEL_FILE))
    intervals.save_calibration(shift, {"iterations": q_iter, "calibrated_on": "validation, 2nd half"})

    imp = final.get_feature_importance(type="PredictionValuesChange")
    importance = sorted(
        ({"feature": f, "importance": round(float(v), 2), "label": FEATURE_LABELS[f]} for f, v in zip(FEATURES, imp, strict=True)),
        key=lambda r: -r["importance"],
    )
    monthly = df["pm25"].resample("MS").mean().round(1)

    report = {
        "model": "CatBoostRegressor",
        "version": datetime.now().strftime("%Y.%m.%d"),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "data_period": [str(df.index.min().date()), str(df.index.max().date())],
        "hours_of_data": int(df["pm25"].notna().sum()),
        "training_rows": len(data),
        "features": FEATURES,
        "n_features": len(FEATURES),
        "horizons": HORIZONS,
        "issue_every_h": ISSUE_EVERY_H,
        "best_iteration": best_iter,
        "params": {k: v for k, v in PARAMS.items() if k not in ("verbose", "thread_count", "allow_writing_files")},
        "split": {
            # даты целевых часов в каждой части. Части разделены по моменту выпуска прогноза
            # с зазором 72 ч, поэтому ни один целевой час не попадает в две части сразу.
            "train": f"{train['t_target'].min().date()} → {train['t_target'].max().date()}",
            "validation": f"{val['t_target'].min().date()} → {val['t_target'].max().date()}",
            "test": f"{test['t_target'].min().date()} → {test['t_target'].max().date()}",
            "gap_hours": int(GAP / pd.Timedelta(1, unit="h")),
        },
        "target": "CAMS PM2.5 (Open-Meteo Air Quality), центр Алматы — не показания наземных датчиков",
        "winter_months": [11, 12, 1, 2],
        "blend": {"weights": {str(k): v for k, v in weights.items()}, "zero_from_h": blend.BLEND_ZERO_H,
                  "fitted_on": "validation"},
        "test_overall": overall,
        "test_winter": winter_m,
        "test_by_horizon": by_h,
        "test_forecast_weather": fw_eval,
        "quality_gate": gate,
        "intervals": {"method": "CatBoost MultiQuantile + конформная калибровка (CQR) по группам горизонтов",
                      "levels": intervals.LEVELS, "iterations": q_iter,
                      "shift_log": {f"{a}-{b}": round(shift[i], 3) for i, (a, b) in enumerate(intervals.GROUPS)},
                      "test": interval_report},
        "importance": importance,
        "example_winter_24h": example,
        "monthly_pm25": {"t": monthly.index.strftime("%Y-%m").tolist(), "pm25": monthly.tolist()},
        "train_seconds": round(time.time() - t_start, 1),
    }
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    (WEB_DIR / "data").mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "data" / "model.json").write_text(json.dumps(report, ensure_ascii=False), "utf-8")
    print(f"done in {report['train_seconds']} s")


if __name__ == "__main__":
    main()
