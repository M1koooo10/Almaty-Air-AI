"""Цель обучения и перевод выхода модели в мкг/м³ — в одном месте для обучения, прогноза и SHAP.

Сейчас модель учится на самом PM2.5 с функцией потерь Tweedie (лог-связь). Раньше цель была log1p(PM2.5)
с RMSE: такая модель после expm1 даёт оценку ближе к медиане, чем к среднему, и систематически занижает
смоговые пики. Сравнение вариантов (README, «Цель обучения»): выбор сделан по валидации, тест — только
для итоговых цифр.

Старые модели (log1p + RMSE) по-прежнему читаются: способ перевода определяется по функции потерь модели.
"""
from __future__ import annotations

import numpy as np
from catboost import CatBoostError, CatBoostRegressor

LOSS = "Tweedie:variance_power=1.5"


def target(y) -> np.ndarray:
    """Что подаётся в модель при обучении."""
    return np.asarray(y, dtype=float)


def _loss_of(model: CatBoostRegressor) -> str:
    try:
        return str(model.get_all_params().get("loss_function", ""))
    except CatBoostError:  # модель не обучена / не загружена
        return str(model.get_params().get("loss_function", ""))


def is_log_link(model: CatBoostRegressor) -> bool:
    """Tweedie/Poisson: сырой выход — логарифм ожидаемого PM2.5."""
    return _loss_of(model).startswith(("Tweedie", "Poisson"))


def from_raw(raw, model: CatBoostRegressor) -> np.ndarray:
    """Сырой выход модели (RawFormulaVal, в т.ч. сумма SHAP) → PM2.5, мкг/м³."""
    raw = np.asarray(raw, dtype=float)
    return np.exp(raw) if is_log_link(model) else np.expm1(raw)


def predict(model: CatBoostRegressor, X) -> np.ndarray:
    """Прогноз PM2.5, мкг/м³."""
    return from_raw(model.predict(X, prediction_type="RawFormulaVal"), model)
