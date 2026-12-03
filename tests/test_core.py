"""Базовые тесты: AQI, геометрия районов, признаки, модель. Запуск: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airai import blend  # noqa: E402
from airai.aqi import category, pm25_to_aqi  # noqa: E402
from airai.config import MODELS_DIR, WEATHER_VARS  # noqa: E402
from airai.features import FEATURES, calendar_features, heating_season, state_features, weather_features  # noqa: E402
from airai.forecast import district_ratio, ratio_weight  # noqa: E402
from airai.geo import district_of  # noqa: E402


@pytest.mark.parametrize("pm,aqi,cat", [
    (0, 0, "good"), (9.0, 50, "good"), (9.1, 51, "moderate"), (35.4, 100, "moderate"),
    (35.5, 101, "usg"), (55.5, 151, "unhealthy"), (125.5, 201, "very_unhealthy"), (300, 449, "hazardous"),
])
def test_aqi_breakpoints(pm, aqi, cat):
    assert pm25_to_aqi(pm) == aqi
    assert category(pm) == cat


def test_district_lookup():
    assert district_of(43.2382, 76.9455) == "bostandyk"  # площадь Республики (южнее ул. Сатпаева)
    assert district_of(43.255, 76.905) == "almaly"
    assert district_of(43.22, 76.85) == "auezov"
    assert district_of(43.36, 76.97) == "turksib"
    assert district_of(42.9, 74.6) is None  # Бишкек — не Алматы


def test_heating_season():
    idx = pd.to_datetime(["2025-01-10", "2025-04-20", "2025-07-01", "2025-10-14", "2025-10-15"])
    assert list(heating_season(idx)) == [1, 0, 0, 0, 1]


def test_feature_pipeline_shapes():
    idx = pd.date_range("2025-01-01", periods=96, freq="h")
    rng = np.random.default_rng(0)
    w = pd.DataFrame({v: rng.random(96) * 10 for v in WEATHER_VARS}, index=idx)
    W = weather_features(w)
    C = calendar_features(idx)
    s = state_features(pd.Series(rng.random(96) * 50, index=idx), idx[-1])
    assert W.shape[0] == 96 and C.shape[0] == 96
    assert set(FEATURES) == set(W.columns) | set(C.columns) | set(s) | {"horizon"}


def test_sensor_correction_is_bounded():
    sensors = [{"pm25": 300.0, "district": "almaly"}] * 5
    ratio, level, n = district_ratio(sensors, "almaly", city_median=30.0, cams_now=10.0)
    assert ratio == 4.0 and n == 5  # обрезано сверху
    ratio, level, n = district_ratio([], "medeu", city_median=None, cams_now=10.0)
    assert ratio == 1.0
    w = ratio_weight(np.array([1, 24, 72]))
    assert w[0] > w[1] > w[2] >= 0.35


def test_sensor_decay_formula():
    # k(h) = 1 + (r − 1) · (0.35 + 0.65 · e^(−h/18)): у h=0 поправка полная, дальше стремится к 35%.
    w = ratio_weight(np.array([0, 18, 72, 1000]))
    assert w[0] == pytest.approx(1.0)
    assert w[1] == pytest.approx(0.35 + 0.65 * np.exp(-1))
    assert w[3] == pytest.approx(0.35, abs=1e-6)


def test_blend_weights_interpolate_and_vanish():
    weights = {1: 0.8, 2: 0.4, 6: 0.1}
    w = blend.weight(np.array([1, 2, 4, 6, 7, 8, 24, 72]), weights)
    assert list(w[:2]) == [0.8, 0.4]
    assert w[2] == pytest.approx(0.25)  # середина между 2 ч (0.4) и 6 ч (0.1)
    assert w[4] == pytest.approx(0.05)  # между 6 ч (0.1) и 8 ч (0)
    assert all(w[5:] == 0)               # с 8 ч — чистый CatBoost
    out = blend.apply(np.array([1, 24]), np.array([10.0, 10.0]), np.array([20.0, 20.0]), weights)
    assert out[0] == pytest.approx(0.8 * 10 + 0.2 * 20) and out[1] == 20.0
    assert all(blend.weight(np.array([1, 3]), {}) == 0)  # нет весов → без смешивания


def test_blend_fit_uses_persistence_when_it_is_exact():
    rng = np.random.default_rng(1)
    y = rng.random(200) * 50
    h = np.array([1] * 100 + [12] * 100)
    weights = blend.fit_weights(h, y.copy(), y + 10, y)  # инерция идеальна, модель смещена
    assert weights == {1: 1.0}  # горизонты > 6 ч не смешиваются


@pytest.mark.skipif(not (MODELS_DIR / "catboost_pm25.cbm").exists(), reason="модель не обучена")
def test_model_predicts_more_pollution_in_calm_frosty_winter():
    from airai.forecast import load_model
    m = load_model()
    base = {f: 0.0 for f in FEATURES}
    base.update(pm25_now=30, pm25_24h=30, pm25_7d=30, horizon=12, hour=20, hour_issue=8, doy_sin=0.17, doy_cos=0.98,
                heating_season=1, surface_pressure=930, relative_humidity_2m=80, rh_24h=80)
    calm = {**base, "temperature_2m": -15, "temp_24h": -12, "wind_speed_10m": 1, "wind_speed_24h": 2,
            "calm_hours_24h": 22, "boundary_layer_height": 50, "blh_min_12h": 30}
    windy = {**base, "temperature_2m": 2, "temp_24h": 3, "wind_speed_10m": 25, "wind_speed_24h": 20,
             "calm_hours_24h": 0, "boundary_layer_height": 1200, "blh_min_12h": 600, "precip_24h": 5}
    X = pd.DataFrame([calm, windy])[FEATURES]
    p_calm, p_windy = np.expm1(m.predict(X))
    assert p_calm > p_windy
