"""Базовые тесты: AQI, геометрия районов, признаки, модель. Запуск: python -m pytest"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datetime import UTC

from airai import blend
from airai.aqi import category, pm25_to_aqi
from airai.config import MODELS_DIR, WEATHER_VARS
from airai.features import FEATURES, calendar_features, heating_season, state_features, weather_features
from airai.forecast import district_ratio, ratio_weight
from airai.geo import district_of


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
    ratio, _level, n = district_ratio(sensors, "almaly", city_median=30.0, cams_now=10.0)
    assert ratio == 4.0 and n == 5  # обрезано сверху
    ratio, _level, n = district_ratio([], "medeu", city_median=None, cams_now=10.0)
    assert ratio == 1.0
    w = ratio_weight(np.array([1, 24, 72]))
    assert w[0] > w[1] > w[2] >= 0.30


def test_sensor_decay_formula():
    # k(h) = 1 + (r − 1) · (0.30 + 0.70 · e^(−h/6)): у h=0 поправка полная, дальше стремится к 30%.
    w = ratio_weight(np.array([0, 6, 72, 1000]))
    assert w[0] == pytest.approx(1.0)
    assert w[1] == pytest.approx(0.30 + 0.70 * np.exp(-1))
    assert w[3] == pytest.approx(0.30, abs=1e-6)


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
    base = dict.fromkeys(FEATURES, 0.0)
    base.update(pm25_now=30, pm25_24h=30, pm25_7d=30, horizon=12, hour=20, hour_issue=8, doy_sin=0.17, doy_cos=0.98,
                heating_season=1, surface_pressure=930, relative_humidity_2m=80, rh_24h=80)
    calm = {**base, "temperature_2m": -15, "temp_24h": -12, "wind_speed_10m": 1, "wind_speed_24h": 2,
            "calm_hours_24h": 22, "boundary_layer_height": 50, "blh_min_12h": 30}
    windy = {**base, "temperature_2m": 2, "temp_24h": 3, "wind_speed_10m": 25, "wind_speed_24h": 20,
             "calm_hours_24h": 0, "boundary_layer_height": 1200, "blh_min_12h": 600, "precip_24h": 5}
    X = pd.DataFrame([calm, windy])[FEATURES]
    from airai import modeling
    p_calm, p_windy = modeling.predict(m, X)
    assert p_calm > p_windy


# ---------- архив прогнозов и сверка с датчиками (airai/archive.py) ----------

def _fake_forecast(issue: str, sensors_pm: float, fc_pm: float, model_pm: float, ratio: float = 1.0) -> dict:
    from datetime import datetime, timedelta, timezone
    gen = datetime.fromisoformat(issue).replace(tzinfo=timezone(timedelta(hours=5))) + timedelta(minutes=20)
    ts = gen.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return {
        "issue_time": issue, "generated_at": gen.isoformat(timespec="minutes"),
        "city": {"cams_now": 10.0, "cams_ok": True, "sensors_total": 4, "sensors_listed": 4},
        "method": {},
        "districts": [{"id": "almaly", "now": {"pm25": sensors_pm, "sensors": 3, "source": "sensors"},
                       "sensor_ratio": ratio, "pm25": [fc_pm] * 72, "model_only": [model_pm] * 72}],
        "sensors": [{"id": i, "lat": 43.25, "lon": 76.9, "pm25": sensors_pm, "district": "almaly", "timestamp": ts}
                    for i in range(3)] + [{"id": 9, "lat": 0, "lon": 0, "pm25": 999.0, "district": None, "timestamp": ts}],
    }


def test_archive_roundtrip_and_verification(tmp_path):
    from airai import archive
    # три выпуска через 3 ч: датчики показывают 20, прогноз 25, модель без поправки 15
    for hh in ("00", "03", "06"):
        archive.save_record(tmp_path, _fake_forecast(f"2026-12-01T{hh}:00", 20.0, 25.0, 15.0))
    recs = archive.load_records(tmp_path)
    assert [r["issue_time"] for r in recs] == ["2026-12-01T00:00", "2026-12-01T03:00", "2026-12-01T06:00"]
    assert archive.observations(recs[0]) == {"almaly": {"pm25": 20.0, "n": 3}}  # датчик вне районов не считается
    rep = archive.verify(recs, (0.35, 18.0))
    assert rep["pairs"] == 3  # 00→03, 00→06, 03→06
    assert rep["overall"] == {"forecast": 5.0, "model_only": 5.0, "persistence": 0.0}
    assert rep["decay_fitted"] is None  # мало пар для подбора констант


def test_archive_ignores_stale_sensors_and_is_deterministic(tmp_path):
    from airai import archive
    fc = _fake_forecast("2026-12-01T00:00", 20.0, 25.0, 15.0)
    for s in fc["sensors"]:
        s["timestamp"] = "2026-11-30T00:00:00.000Z"  # сутки назад — «зависший» датчик
    assert archive.observations(archive.make_record(fc)) == {}
    p1 = archive.save_record(tmp_path, fc).read_bytes()
    p2 = archive.save_record(tmp_path, fc).read_bytes()
    assert p1 == p2  # повторный запуск не создаёт изменений в ветке data


def test_sensor_history_for_map(tmp_path):
    """История датчика за сутки: окно 24 ч, одно показание из двух снимков — одна точка, зависшие не берём."""
    from airai import archive
    for issue, pm in [("2026-11-29T21:00", 99.0), ("2026-12-01T03:00", 30.0), ("2026-12-01T06:00", 40.0)]:
        archive.save_record(tmp_path, _fake_forecast(issue, pm, 25.0, 15.0))
    dup = _fake_forecast("2026-12-01T07:00", 40.0, 25.0, 15.0)
    for s in dup["sensors"]:   # датчики не обновились с прошлого снимка — то же показание
        s["timestamp"] = archive.make_record(_fake_forecast("2026-12-01T06:00", 40.0, 25.0, 15.0))["sensors"][0]["timestamp"]
    archive.save_record(tmp_path, dup)
    stale = _fake_forecast("2026-12-01T09:00", 55.0, 25.0, 15.0)
    stale["sensors"][0]["timestamp"] = "2026-12-01T00:00:00.000Z"   # завис на 4 ч
    archive.save_record(tmp_path, stale)

    h = archive.sensor_history(archive.load_records(tmp_path))
    assert h["hours"] == 24 and h["generated_at"] == stale["generated_at"]
    # 29 ноября — больше суток назад; 06:20 и 07:20 — одно показание; у датчика 0 в 09:20 — зависшее
    assert h["sensors"]["0"] == [["2026-11-30T22:20Z", 30.0], ["2026-12-01T01:20Z", 40.0]]
    assert h["sensors"]["1"][-1] == ["2026-12-01T04:20Z", 55.0]
    assert "9" in h["sensors"]          # датчик вне районов тоже на карте
    assert archive.sensor_history([])["sensors"] == {}


def test_decay_fit_recovers_true_constants():
    from airai import archive
    rng = np.random.default_rng(2)
    n = 2000
    h = rng.integers(1, 73, n).astype(float)
    ratio = rng.uniform(0.5, 2.5, n)
    model_only = rng.uniform(5, 60, n)
    obs = archive.corrected(model_only, ratio, h, 0.6, 12)
    fit = archive.fit_decay({"h": h, "ratio": ratio, "model_only": model_only, "obs": obs})
    assert fit["floor"] == pytest.approx(0.6) and fit["tau_h"] == 12 and fit["mae"] == 0


# ---------- честная проверка и контроль качества (airai/train.py) ----------

def test_lead_day_is_never_shorter_than_horizon():
    from airai.train import lead_day
    h = np.array([1, 23, 24, 25, 48, 49, 72])
    assert list(lead_day(h)) == [1, 1, 1, 2, 2, 3, 3]
    assert all(24 * lead_day(h) >= np.minimum(h, 72))


def _gate_inputs(new_err: float):
    t = pd.date_range("2025-09-01", periods=100, freq="D")
    test = pd.DataFrame({"t_target": t, "t_issue": t, "y": np.full(100, 10.0)})
    hybrid = test["y"].to_numpy() + new_err
    overall = {"hybrid": {"mae": new_err}, "persistence": {"mae": 9.0}, "climatology": {"mae": 7.0}}
    return test, hybrid, overall


def test_quality_gate():
    from airai.train import quality_gate
    prev = {"version": "old", "split": {"test": "2025-09-01 → 2025-10-31"}, "test_overall": {"hybrid": {"mae": 5.0}}}
    assert quality_gate(prev, *_gate_inputs(5.1))["passed"]          # +2% — в пределах допуска
    g = quality_gate(prev, *_gate_inputs(5.5))                         # +10% — регрессия
    assert not g["passed"] and g["checks"][-1]["window"] == "2025-09-01 → 2025-10-31"
    assert not quality_gate(None, *_gate_inputs(8.0))["passed"]       # хуже климатологии
    other = {**prev, "split": {"test": "2024-01-01 → 2024-06-01"}}
    assert quality_gate(other, *_gate_inputs(5.5))["passed"]          # другое окно — не сравниваем


# ---------- коррекция датчиков AirGradient (airai/sensors.py) ----------

@pytest.mark.parametrize("raw,rh,expected", [
    (20, 50, 0.524 * 20 - 0.0862 * 50 + 5.75),   # < 30
    (100, 40, 0.786 * 100 - 0.0862 * 40 + 5.75),  # 50–210
    (300, 60, 2.966 + 0.69 * 300 + 8.84e-4 * 300 ** 2),  # ≥ 260: влажность не участвует
    (1, 95, 0.0),                                  # отрицательное → 0
])
def test_epa_pm25_reference_points(raw, rh, expected):
    from airai.sensors import epa_pm25
    assert epa_pm25(raw, rh) == pytest.approx(expected)


def test_epa_pm25_is_continuous_at_breakpoints():
    from airai.sensors import epa_pm25
    for x in (30, 50, 210, 260):
        for rh in (20, 60, 95):
            assert epa_pm25(x - 1e-6, rh) == pytest.approx(epa_pm25(x, rh), abs=1e-3)


def test_epa_pm25_humidity_lowers_value():
    from airai.sensors import epa_pm25
    assert epa_pm25(40, 90) < epa_pm25(40, 40) < 40  # сырые показания завышены, сильнее при высокой влажности


def test_correct_sensors_fills_missing_humidity_from_city():
    from airai.sensors import correct_sensors, epa_pm25
    s = correct_sensors([{"pm25": 40.0, "rh": 80}, {"pm25": 40.0, "rh": 40}, {"pm25": 40.0, "rh": None}])
    assert s[0]["pm25_raw"] == 40.0 and s[0]["pm25"] < s[1]["pm25"]
    assert s[2]["pm25"] == round(epa_pm25(40, 60), 1) and s[2]["pm25_corrected"]  # медиана 80 и 40
    lone = correct_sensors([{"pm25": 40.0, "rh": None}])
    assert lone[0]["pm25"] == 40.0 and lone[0]["pm25_corrected"] is False  # влажность не выдумываем


def test_archive_corrects_legacy_raw_records(tmp_path):
    from airai import archive
    from airai.sensors import epa_pm25
    rec = archive.make_record(_fake_forecast("2026-12-01T00:00", 40.0, 25.0, 15.0))
    rec["v"] = 1
    for s in rec["sensors"]:
        s["rh"] = 70
    assert archive.observations(rec)["almaly"]["pm25"] == pytest.approx(epa_pm25(40.0, 70))


# ---------- неопределённость прогноза (airai/intervals.py) ----------

def _quantiles_of_lognormal(mu, sigma):
    """Точные квантили log1p(y) для y = expm1(N(mu, sigma)) на уровнях intervals.LEVELS."""
    from statistics import NormalDist

    from airai.intervals import LEVELS
    z = np.array([NormalDist().inv_cdf(a) for a in LEVELS])
    return mu[:, None] + sigma * z[None, :]


def test_conformal_shift_restores_target_coverage():
    from airai import intervals
    rng = np.random.default_rng(3)
    n = 4000
    mu, h = rng.uniform(1, 4, n), rng.integers(1, 73, n)
    y = np.expm1(rng.normal(mu, 0.6))
    Q = _quantiles_of_lognormal(mu, 0.3)  # модель слишком уверена: интервал вдвое уже
    lo, hi = intervals.interval(Q, h, dict.fromkeys(range(4), 0.0))
    assert np.mean((y >= lo) & (y <= hi)) < 0.6
    shift = intervals.fit_shift(Q, y, h)
    y2 = np.expm1(rng.normal(mu, 0.6))  # новые данные из того же распределения
    lo, hi = intervals.interval(Q, h, shift)
    assert abs(np.mean((y2 >= lo) & (y2 <= hi)) - 0.8) < 0.03


def test_p_exceed_matches_distribution_and_threshold_scaling():
    from airai import intervals
    mu = np.array([np.log1p(10.0), np.log1p(35.5), np.log1p(120.0)])
    Q = _quantiles_of_lognormal(mu, 0.5)
    p = intervals.p_exceed(Q)
    assert p[0] < 0.05 and abs(p[1] - 0.5) < 1e-9 and p[2] > 0.95  # медиана на пороге → 50%
    # поправка датчиков ×2 эквивалентна порогу вдвое ниже: вероятность растёт
    assert intervals.p_exceed(Q[:1], intervals.USG_THRESHOLD / 2)[0] > p[0]


def test_interval_evaluation_reports_coverage_and_skill():
    from airai import intervals
    rng = np.random.default_rng(4)
    n = 3000
    mu, h = rng.uniform(1.5, 4.5, n), rng.integers(1, 73, n)
    y = np.expm1(rng.normal(mu, 0.5))
    Q = _quantiles_of_lognormal(mu, 0.5)  # идеально откалиброванная модель
    rep = intervals.evaluate(Q, y, h, dict.fromkeys(range(4), 0.0), point=np.expm1(mu),
                             base_rate=float(np.mean(y >= intervals.USG_THRESHOLD)))
    assert abs(rep["coverage"] - 0.8) < 0.03 and rep["brier_skill"] > 0.3
    assert all(abs(r["predicted"] - r["observed"]) < 0.1 for r in rep["reliability"] if r["n"] > 200)


# ---------- признаки инверсии (2.1) ----------

def test_inversion_features():
    from airai.features import weather_features
    idx = pd.date_range("2025-01-01", periods=48, freq="h")
    w = pd.DataFrame({v: np.ones(48) for v in WEATHER_VARS}, index=idx)
    inv = np.full(48, -4.0)
    inv[30:36] = [1, 3, 6, 4, 2, 0.5]  # шесть часов инверсии, пик +6 °C
    w["inversion_dt"] = inv
    W = weather_features(w)
    assert W["inv_dt"].iloc[32] == 6
    assert W["inv_dt_max_12h"].iloc[40] == 6           # пик ещё в окне 12 ч
    assert W["inv_dt_max_12h"].iloc[47] == -4          # пик вышел из окна
    assert W["inv_hours_24h"].iloc[40] == 6
    # старые данные без колонки инверсии: признаки пустые (CatBoost обработает NaN), остальное считается
    W2 = weather_features(w.drop(columns="inversion_dt"))
    assert W2["inv_dt"].isna().all() and W2["wind_speed_24h"].notna().iloc[-1]


# ---------- Telegram-бот уведомлений (airai/notify.py) ----------

class FakeTelegram:
    def __init__(self, blocked=()):
        self.sent, self.blocked, self.profiles = [], set(blocked), []

    def send(self, chat, text, keyboard=None, silent=False):
        if chat in self.blocked:
            return False
        self.sent.append({"chat": chat, "text": text, "keyboard": keyboard, "silent": silent})
        return True

    def answer_callback(self, _id):
        pass

    def set_profile(self, lang, commands, description, short):
        self.profiles.append((lang, commands, description, short))


def _bot_forecast(p_almaly, start="2026-12-05T13:00"):
    """Прогноз на 72 ч: у Алмалинского заданные вероятности смога, у остальных районов чисто."""
    from datetime import datetime, timedelta
    t0 = datetime.fromisoformat(start)
    times = [(t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(72)]
    from airai.notify import DISTRICT_IDS
    ds = []
    for d in DISTRICT_IDS:
        p = list(p_almaly) + [0.0] * (72 - len(p_almaly)) if d == "almaly" else [0.0] * 72
        pm = [60.0 if v >= 0.5 else 15.0 for v in p]
        ds.append({"id": d, "now": {"pm25": 20.0}, "pm25": pm, "p_usg": p})
    return {"times": times, "issue_time": start, "generated_at": start + "+05:00", "districts": ds}


def _msg(chat, text, lang="ru"):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "from": {"language_code": lang}, "text": text}}


def _press(chat, data):
    return {"update_id": 2, "callback_query": {"id": "q", "data": data, "message": {"chat": {"id": chat}}, "from": {}}}


def test_bot_subscription_flow_and_privacy():
    from airai import notify
    api, state, fc = FakeTelegram(), {}, _bot_forecast([0.0] * 72)
    notify.handle_update(_msg(42, "/start"), state, api, fc)
    assert state["subs"] == {}                                   # до выбора района ничего не храним
    assert "inline_keyboard" in api.sent[-1]["keyboard"]
    notify.handle_update(_press(42, "d:medeu"), state, api, fc)
    assert state["subs"]["42"] == {"lang": "ru", "d": "medeu"}  # только район и язык
    notify.handle_update(_msg(42, "/now"), state, api, fc)
    assert "Медеуский" in api.sent[-1]["text"]
    notify.handle_update(_press(42, "l:kk"), state, api, fc)
    assert state["subs"]["42"]["lang"] == "kk"
    notify.handle_update(_msg(42, "/stop"), state, api, fc)
    assert "42" not in state["subs"]                             # /stop удаляет запись целиком
    notify.handle_update(_press(7, "d:../../etc"), state, api, fc)
    assert "7" not in state["subs"]                              # чужие данные в кнопке игнорируются


def test_bot_alert_once_per_episode_then_clear():
    from datetime import datetime

    from airai import notify
    api = FakeTelegram()
    state = {"subs": {"1": {"d": "almaly", "lang": "en"}, "2": {"d": "medeu", "lang": "ru"}}}
    noon = datetime(2026, 12, 5, 13)
    smog = _bot_forecast([0.0] * 5 + [0.8] * 6)
    assert notify.notify_all(state, api, smog, noon)["alert"] == 1      # только подписчик Алмалинского
    assert api.sent[-1]["chat"] == "1" and "smog expected" in api.sent[-1]["text"] and not api.sent[-1]["silent"]
    longer = _bot_forecast([0.0] * 5 + [0.8] * 9)                         # тот же эпизод, но длиннее
    assert notify.notify_all(state, api, longer, noon) == {"alert": 0, "clear": 0, "removed": 0}
    clean = _bot_forecast([0.1] * 72)
    assert notify.notify_all(state, api, clean, noon)["clear"] == 1       # один «отбой»
    assert notify.notify_all(state, api, clean, noon)["clear"] == 0       # и не повторяется
    assert notify.notify_all(state, api, smog, datetime(2026, 12, 5, 23))["alert"] == 1  # новый эпизод
    assert api.sent[-1]["silent"]                                         # ночью — без звука


def test_bot_removes_blocked_users():
    from datetime import datetime

    from airai import notify
    state = {"subs": {"1": {"d": "almaly", "lang": "ru"}}}
    stats = notify.notify_all(state, FakeTelegram(blocked={"1"}), _bot_forecast([0.9] * 10), datetime(2026, 12, 5, 13))
    assert stats["removed"] == 1 and state["subs"] == {}


def test_bot_state_is_encrypted(tmp_path):
    from cryptography.fernet import Fernet

    from airai.notify import StateStore
    key = Fernet.generate_key()
    st = StateStore(tmp_path / "state.enc", key)
    st.save({"offset": 5, "subs": {"123456789": {"d": "almaly", "lang": "ru"}}})
    raw = (tmp_path / "state.enc").read_bytes()
    assert b"123456789" not in raw and b"almaly" not in raw        # в файле нет открытых данных
    assert st.load()["subs"]["123456789"]["d"] == "almaly"
    from cryptography.fernet import InvalidToken
    with pytest.raises(InvalidToken):
        StateStore(tmp_path / "state.enc", Fernet.generate_key()).load()  # чужим ключом не прочитать


def test_bot_texts_exist_for_all_languages():
    from airai import notify
    keys = set(notify.T["ru"])
    for lang in notify.LANGS:
        assert set(notify.T[lang]) == keys
        fc = _bot_forecast([0.0] * 3 + [0.7] * 4)
        ep = notify.episode(fc, "almaly")
        assert notify.NAMES["almaly"][lang] in notify.alert_text(fc, "almaly", ep, lang, "https://x")


def test_bot_profile_set_once_within_telegram_limits():
    import re

    from airai import notify
    api, state = FakeTelegram(), {}
    assert notify.setup_profile(state, api) is True
    assert [p[0] for p in api.profiles] == ["ru", "kk", "en", None]
    for _lang, commands, description, short in api.profiles:
        assert len(description) <= 512 and len(short) <= 120
        for cmd, text in commands:
            assert re.fullmatch(r"[a-z0-9_]{1,32}", cmd) and 1 <= len(text) <= 256
    handled = {"now", "district", "lang", "stop", "privacy"}     # меню — только команды, которые бот понимает
    assert all({c for c, _ in api.profiles[i][1]} == handled for i in range(4))
    assert notify.setup_profile(state, api) is False and len(api.profiles) == 4  # второй раз не трогаем


def test_bot_deep_link_from_site_subscribes():
    from airai import notify
    api, state = FakeTelegram(), {}
    notify.handle_update(_msg(5, "/start bostandyk", lang="kk"), state, api, _bot_forecast([0.0] * 72))
    assert state["subs"]["5"] == {"lang": "kk", "d": "bostandyk"}
    assert "Бостандық" in api.sent[-1]["text"]


# ---------- API: кэш «отдать сразу, обновить в фоне» (api/cache.py, api/main.py) ----------

def _snapshot_file(tmp_path, issue="2026-12-05T10:00"):
    fc = {"generated_at": issue + "+05:00", "issue_time": issue, "times": ["2026-12-05T11:00"],
          "districts": [{"id": "almaly", "pm25": [20.0]}], "sensors": [{"id": 1, "pm25": 20.0}]}
    p = tmp_path / "forecast.json"
    p.write_text(json.dumps(fc), "utf-8")
    return p


class _SlowSource:
    """Источник прогноза, которого можно «задержать» (как медленный Open-Meteo) или «уронить»."""

    def __init__(self, fail=False):
        import threading
        self.release, self.calls, self.fail = threading.Event(), 0, fail

    def __call__(self):
        self.calls += 1
        self.release.wait(5)
        if self.fail:
            raise RuntimeError("Open-Meteo timeout")
        return {"generated_at": "2026-12-05T13:00+05:00", "issue_time": "2026-12-05T13:00", "times": ["2026-12-05T14:00"],
                "districts": [{"id": "almaly", "pm25": [42.0]}], "sensors": []}


def test_cache_answers_immediately_and_refreshes_in_background(tmp_path):
    import time as _t

    from api.cache import ForecastCache
    src = _SlowSource()
    c = ForecastCache(src, snapshot=_snapshot_file(tmp_path))
    assert c.load_snapshot()
    t0 = _t.time()
    data = c.get()                                  # снимок устарел → фоновое обновление, но ответ сразу
    assert _t.time() - t0 < 0.5 and data["issue_time"] == "2026-12-05T10:00"
    assert c.status()["refreshing"] and c.status()["source"] == "snapshot"
    assert not c.refresh_in_background()            # второй пересчёт параллельно не запускается
    src.release.set()
    for _ in range(50):
        if c.status()["source"] == "live":
            break
        _t.sleep(0.05)
    assert c.get()["issue_time"] == "2026-12-05T13:00" and src.calls == 1


def test_cache_keeps_last_data_when_sources_fail(tmp_path):
    from api.cache import ForecastCache
    now = [1000.0]
    src = _SlowSource(fail=True)
    src.release.set()
    c = ForecastCache(src, snapshot=_snapshot_file(tmp_path), retry_after=300, clock=lambda: now[0])
    c.load_snapshot()
    assert c.get(force=True)["issue_time"] == "2026-12-05T10:00"   # сбой → прежние данные, не исключение
    assert "Open-Meteo timeout" in c.status()["last_error"]
    calls = src.calls
    now[0] += 60
    c.get()
    assert src.calls == calls                        # в пределах retry_after упавший источник не дёргаем
    empty = ForecastCache(src)                       # ни снимка, ни живых данных
    assert empty.get() is None


def _api_client(monkeypatch, tmp_path, fail=False):
    from fastapi.testclient import TestClient

    import api.main as m
    from api.cache import ForecastCache
    src = _SlowSource(fail=fail)
    monkeypatch.setattr(m, "cache", ForecastCache(src, snapshot=_snapshot_file(tmp_path)))
    return TestClient(m.app), src


def test_api_responds_without_waiting_for_sources(monkeypatch, tmp_path):
    import time as _t
    client, src = _api_client(monkeypatch, tmp_path)
    with client:                                     # lifespan: снимок + фоновый пересчёт (источник «завис»)
        t0 = _t.time()
        r = client.get("/api/forecast")
        assert r.status_code == 200 and _t.time() - t0 < 1.0
        assert r.json()["service"]["source"] == "snapshot" and r.json()["service"]["refreshing"]
        assert client.get("/api/forecast/almaly").status_code == 200
        assert client.get("/api/sensors").json()["count"] == 1
        assert client.get("/api/forecast/nowhere").status_code == 404
        assert src.calls == 1   # район и датчики больше не запускают пересчёт (раньше Query(False) был «истинным»)
        h = client.get("/api/health").json()
        assert h["status"] == "ok" and h["forecast"]["source"] == "snapshot"
        assert client.get("/api/aqi", params={"pm25": 42}).json()["category"] == "usg"
        src.release.set()


def test_api_serves_snapshot_instead_of_503_when_sources_fail(monkeypatch, tmp_path):
    client, src = _api_client(monkeypatch, tmp_path, fail=True)
    src.release.set()
    with client:
        r = client.get("/api/forecast", params={"refresh": "true"})
        assert r.status_code == 200 and r.json()["issue_time"] == "2026-12-05T10:00"
        assert "Open-Meteo timeout" in r.json()["service"]["last_error"]


# ---------- сторож свежести прогноза (scripts/forecast_watchdog.py) ----------

def _watchdog():
    import importlib.util
    spec = importlib.util.spec_from_file_location("forecast_watchdog", Path(__file__).resolve().parents[1] / "scripts" / "forecast_watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_watchdog_age_and_decision():
    from datetime import datetime
    w = _watchdog()
    now = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    assert w.forecast_age_min("2026-12-05T17:30+05:00", now) == pytest.approx(30)   # 12:30 UTC — учёт пояса
    assert w.forecast_age_min(None, now) is None and w.forecast_age_min("мусор", now) is None
    assert w.should_dispatch(30, 0, 200)[0] is False                    # свежий — не трогаем
    assert w.should_dispatch(260, 0, 200)[0] is True                    # cron пропустил запуск — запускаем
    assert w.should_dispatch(None, 0, 200)[0] is True                   # прогноза ещё нет
    assert w.should_dispatch(600, 1, 200)[0] is False                   # уже считается — не дублируем


# ---------- лучшее время на улице (airai/advice.py) ----------

def _hours(start, n):
    from datetime import datetime, timedelta
    t0 = datetime.fromisoformat(start)
    return [(t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(n)]


def test_best_window_prefers_cleanest_daytime_window():
    from airai.advice import best_window
    times = _hours("2026-12-05T00:00", 24)           # 00:00 … 23:00
    pm = [5.0] * 6 + [40.0] * 18                       # ночью чище всего, но ночь не предлагаем
    pm[14], pm[15] = 12.0, 14.0                        # самое чистое дневное окно — 14:00–15:00
    b = best_window(times, pm)
    assert b == {"from": "2026-12-05T14:00", "to": "2026-12-05T15:00", "pm25": 13.0}


def test_best_window_day_bounds_and_horizon():
    from airai.advice import best_window
    times = _hours("2026-12-05T00:00", 48)
    pm = [50.0] * 48
    pm[20] = pm[21] = 10.0                             # 20:00–22:00 — последнее допустимое окно
    assert best_window(times, pm)["from"] == "2026-12-05T20:00"
    pm2 = [50.0] * 48
    pm2[21] = pm2[22] = 10.0                           # 21:00–23:00 заходит за 22:00 — не предлагаем
    assert best_window(times, pm2)["from"] != "2026-12-05T21:00"
    pm3 = [50.0] * 48
    pm3[33] = pm3[34] = 1.0                            # завтра в 09:00 чище, но это за пределами 24 ч
    assert best_window(times, pm3)["from"].startswith("2026-12-05")
    assert best_window(times, pm3, hours=48)["from"] == "2026-12-06T09:00"


def test_best_window_ties_gaps_and_night_only():
    from airai.advice import best_window
    times = _hours("2026-12-05T07:00", 6)
    assert best_window(times, [20.0] * 6)["from"] == "2026-12-05T07:00"     # при равенстве — раньше
    assert best_window(times, [None, 1.0, 30, 30, 30, 30])["from"] == "2026-12-05T08:00"  # окно с пропуском пропущено
    night = _hours("2026-12-05T22:00", 8)
    assert best_window(night, [5.0] * 8) is None                             # дневных часов нет


def test_forecast_and_bot_agree_on_best_window():
    from airai import advice, forecast, notify
    assert forecast.best_window is advice.best_window                         # одна реализация
    times = _hours("2026-12-05T13:00", 72)
    pm = [30.0 + (i % 24) for i in range(72)]
    fc = {"times": times, "districts": [{"id": "almaly", "pm25": pm, "now": {"pm25": 30.0}}]}
    assert notify.best_window(fc, "almaly") == advice.best_window(times, pm)  # бот без best_walk считает так же
    fc["districts"][0]["best_walk"] = {"from": "X", "to": "Y", "pm25": 1.0}
    assert notify.best_window(fc, "almaly")["from"] == "X"                    # а с best_walk берёт готовое


def test_bot_module_does_not_need_numpy():
    import subprocess
    code = "import sys; import airai.notify; print('numpy' in sys.modules, 'catboost' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1], check=True).stdout.split()
    assert out == ["False", "False"]                  # бот в Actions ставит только cryptography


# ---------- совпадение признаков при обучении и в боевом прогнозе (3.4) ----------

def _synthetic_history(days=14, seed=11):
    """Почасовая история со всеми колонками, которые читает обучение: погода, инверсия, PM2.5 с суточным ходом."""
    idx = pd.date_range("2025-12-01", periods=24 * days, freq="h")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({v: rng.normal(10, 5, len(idx)) for v in WEATHER_VARS}, index=idx)
    df["wind_direction_10m"] = rng.uniform(0, 360, len(idx))
    df["precipitation"] = df["snowfall"] = rng.exponential(0.2, len(idx))
    df["inversion_dt"] = rng.normal(-1, 3, len(idx))
    hour = idx.hour.to_numpy()
    df["pm25"] = 30 + 15 * np.sin(2 * np.pi * hour / 24) + np.cumsum(rng.normal(0, 1, len(idx)))
    return df


def test_train_serve_features_are_identical():
    from airai.forecast import STATE_HISTORY_DAYS, WEATHER_PAST_DAYS, assemble_features
    from airai.train import HORIZONS, build_dataset
    df = _synthetic_history()
    t0 = df.index[24 * 9]                                     # 00:00, как выпуски при обучении (каждые 3 ч)
    train_rows = build_dataset(df)
    train_rows = train_rows[train_rows["t_issue"] == t0]
    train_rows.index = train_rows["horizon"].to_numpy()

    # ровно то, что получает боевой прогноз: погода за WEATHER_PAST_DAYS до t0 и прогноз на 72 ч вперёд,
    # фон PM2.5 за STATE_HISTORY_DAYS до t0
    weather = df.drop(columns="pm25").loc[t0 - pd.Timedelta(WEATHER_PAST_DAYS, unit="D"): t0 + pd.Timedelta(72, unit="h")]
    pm_hist = df["pm25"].loc[t0 - pd.Timedelta(STATE_HISTORY_DAYS, unit="D"): t0]
    X = assemble_features(weather, pm_hist, t0, np.arange(1, 73))
    X.index = np.arange(1, 73)

    assert len(train_rows) == len(HORIZONS)
    for h in HORIZONS:
        a, b = train_rows.loc[h, FEATURES].astype(float), X.loc[h, FEATURES].astype(float)
        mism = [f for f in FEATURES if not np.isclose(a[f], b[f], equal_nan=True)]
        assert not mism, f"h={h}: признаки расходятся: {mism}"


def test_serving_history_covers_weekly_background():
    from airai.features import STATE_HISTORY_H, state_features
    from airai.forecast import STATE_HISTORY_DAYS
    assert STATE_HISTORY_DAYS * 24 >= STATE_HISTORY_H          # прогноз запрашивает не меньше 7 суток фона
    df = _synthetic_history()
    t0 = df.index[24 * 9]
    full = state_features(df["pm25"].loc[t0 - pd.Timedelta(STATE_HISTORY_DAYS, unit="D"): t0], t0)
    three_days = state_features(df["pm25"].loc[t0 - pd.Timedelta(3, unit="D"): t0], t0)
    expected = df["pm25"].loc[t0 - pd.Timedelta(167, unit="h"): t0].mean()
    assert full["pm25_7d"] == pytest.approx(expected)              # недельный фон — правда за неделю
    assert three_days["pm25_7d"] != pytest.approx(expected)        # так было раньше: 3 дня вместо 7


def test_state_trend_uses_time_not_position():
    from airai.features import state_features
    idx = pd.date_range("2025-12-01", periods=30, freq="h")
    pm = pd.Series(np.arange(30, dtype=float), index=idx)
    t0 = idx[-1]
    gappy = pm.drop(idx[-4])                                       # пропуск за 3 ч до t0
    assert state_features(gappy, t0)["pm25_trend_6h"] == 6.0       # «6 часов назад» — по времени, как при обучении
    late = pm.loc[: idx[-3]]                                       # источник ещё не выложил 2 последних часа
    assert state_features(late, t0)["pm25_now"] == pm[idx[-3]]     # держим последнее значение до 3 ч


def test_quality_gate_compares_on_previous_issue_hours():
    from airai.train import quality_gate
    # новая модель: выпуски каждый час; прежняя мерилась только на выпусках в 0, 3, …, 21 ч
    t = pd.date_range("2025-09-01", periods=24 * 10, freq="h")
    test = pd.DataFrame({"t_target": t, "t_issue": t, "y": np.full(len(t), 10.0)})
    err = np.where(t.hour % 3 == 0, 5.0, 50.0)            # «неучебные» часы — с огромной ошибкой
    overall = {"hybrid": {"mae": 1.0}, "persistence": {"mae": 9.0}, "climatology": {"mae": 7.0}}
    prev = {"split": {"test": "2025-09-01 → 2025-09-10"}, "test_overall": {"hybrid": {"mae": 5.0}}}
    g = quality_gate(prev, test, test["y"].to_numpy() + err, overall)
    assert g["checks"][-1]["new"] == 5.0 and g["checks"][-1]["issues_every_h"] == 3  # сравнение — как у прежней модели


# ---------- целостность внешних библиотек (SRI, 3.6) ----------

def test_external_scripts_and_styles_have_sri():
    import re
    html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text("utf-8")
    tags = re.findall(r"<(?:script|link)\b[^>]*>", html)
    external = [t for t in tags if re.search(r'(?:src|href)="https?://', t)
                and ("<script" in t or 'rel="stylesheet"' in t)]
    checked = 0
    for t in external:
        if "fonts.googleapis.com" in t:       # CSS шрифтов Google генерируется под браузер — SRI невозможен
            continue
        assert re.search(r'integrity="sha(384|512)-[A-Za-z0-9+/=]{60,}"', t), f"нет хэша целостности: {t[:90]}"
        assert 'crossorigin="anonymous"' in t, f"без crossorigin браузер не проверит хэш: {t[:90]}"
        checked += 1
    assert checked == 3                       # Leaflet CSS, Leaflet JS, Chart.js


# ---------- «Мой район»: браузер и сервер определяют район одинаково (4.2) ----------

def test_js_and_python_agree_on_district():
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js не установлен")
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(42)
    pts = [(float(a), float(b)) for a, b in zip(rng.uniform(43.03, 43.45, 2000), rng.uniform(76.70, 77.20, 2000), strict=True)]
    pts += [(43.2382, 76.9455), (43.255, 76.905), (43.22, 76.85), (43.36, 76.97), (42.9, 74.6)]  # точки из test_district_lookup
    script = (
        "const g=require(process.argv[1]); const fs=require('fs');"
        "const geo=JSON.parse(fs.readFileSync(process.argv[2],'utf8')); const pts=JSON.parse(fs.readFileSync(0,'utf8'));"
        "process.stdout.write(JSON.stringify(pts.map(([la,lo])=>g.districtOf(la,lo,geo))));"
    )
    out = subprocess.run([node, "-e", script, str(root / "web" / "geo.js"), str(root / "data" / "almaty_districts.geojson")],
                         input=json.dumps(pts), capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    py = [district_of(la, lo) for la, lo in pts]
    diff = [(p, a, b) for p, a, b in zip(pts, js, py, strict=True) if a != b]
    assert not diff, f"JS и Python расходятся: {diff[:5]}"
    assert sum(x is not None for x in py) > 500        # проверка реально задела точки внутри районов
    assert js[-5:] == ["bostandyk", "almaly", "auezov", "turksib", None]


# ---------- приложение (PWA): service worker и манифест (4.3) ----------

def test_service_worker_precaches_current_assets():
    import re
    web = Path(__file__).resolve().parents[1] / "web"
    html = (web / "index.html").read_text("utf-8")
    sw = (web / "sw.js").read_text("utf-8")
    versions = set(re.findall(r'\?v=(\d+)"', html))
    assert len(versions) == 1, f"в index.html разные версии ресурсов: {versions}"
    version = versions.pop()
    assert re.search(rf'const VERSION = "{version}";', sw), "VERSION в sw.js не совпадает с ?v= в index.html"

    shell_block = re.search(r"const SHELL = \[(.*?)\];", sw, re.S).group(1)
    shell = {s.replace("${VERSION}", version) for s in re.findall(r'["`]([^"`]+)["`]', shell_block)}
    tags = re.findall(r"<(?:script|link)\b[^>]*>", html)
    local = {m for t in tags for m in re.findall(r'(?:src|href)="([^":#]+)"', t)
             if "preconnect" not in t and not m.startswith("data/")}
    assert local <= shell, f"не кэшируются для работы без сети: {sorted(local - shell)}"
    for f in shell - {"./"}:
        assert (web / f.split("?")[0]).exists(), f"в кэше несуществующий файл: {f}"

    cdn_page = {m for t in tags for m in re.findall(r'(?:src|href)="(https://cdnjs[^"]+)"', t)}
    cdn_sw = set(re.findall(r'"(https://cdnjs[^"]+)"', sw))
    assert cdn_page == cdn_sw, f"CDN в sw.js и index.html расходятся: {cdn_page ^ cdn_sw}"


def test_manifest_icons_exist_with_declared_sizes():
    import struct
    web = Path(__file__).resolve().parents[1] / "web"
    man = json.loads((web / "manifest.webmanifest").read_text("utf-8"))
    assert man["display"] == "standalone" and man["start_url"] == "./"
    purposes = set()
    for icon in man["icons"]:
        data = (web / icon["src"]).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", data[16:24])                   # размер из заголовка IHDR
        assert f"{w}x{h}" == icon["sizes"], icon["src"]
        purposes.add(icon.get("purpose", "any"))
    assert {"any", "maskable"} <= purposes
    sizes = {i["sizes"] for i in man["icons"]}
    assert {"192x192", "512x512"} <= sizes                          # минимум для установки в Chrome


# ---------- AQI для PM10 и NO₂ (4.4) ----------

@pytest.mark.parametrize("ug,expected_aqi,cat", [
    (54, 50, "good"), (54.9, 50, "good"), (55, 51, "moderate"), (154, 100, "moderate"),
    (155, 101, "usg"), (254, 150, "usg"), (300, 173, "unhealthy"), (500, 384, "hazardous"),  # по формуле EPA
])
def test_pm10_aqi_breakpoints(ug, expected_aqi, cat):
    from airai.aqi import aqi, category
    assert aqi(ug, "pm10") == expected_aqi and category(ug, "pm10") == cat


def test_no2_aqi_uses_ppb():
    from airai.aqi import NO2_UG_PER_PPB, aqi, category, upper_limits_ug
    assert NO2_UG_PER_PPB == pytest.approx(1.8816, abs=1e-3)
    assert category(53 * NO2_UG_PER_PPB, "no2") == "good" and aqi(53 * NO2_UG_PER_PPB, "no2") == 50
    assert category(54 * NO2_UG_PER_PPB + 0.01, "no2") == "moderate"
    assert category(101 * NO2_UG_PER_PPB + 0.01, "no2") == "usg"   # 101 ppb ≈ 190 мкг/м³
    assert category(35.0, "no2") == "good"                          # типичный фон Алматы ~35 мкг/м³ = 18 ppb
    lim = upper_limits_ug("no2")
    assert lim[0] == pytest.approx(99.7, abs=0.1) and lim[1] == pytest.approx(188.2, abs=0.1)
    assert upper_limits_ug("pm10")[:2] == [54, 154]


def test_other_pollutants_block(monkeypatch):
    import airai.forecast as f
    idx = pd.date_range("2026-12-05T00:00", periods=96, freq="h")
    df = pd.DataFrame({"pm10": np.linspace(20, 200, 96), "no2": np.full(96, 40.0)}, index=idx)
    monkeypatch.setattr(f, "other_pollutants_forecast", lambda lat, lon: df)
    t0 = idx[10]
    targets = pd.DatetimeIndex([t0 + pd.Timedelta(h, unit="h") for h in range(1, 73)])
    out = f.other_pollutants(t0, targets)
    assert out["scope"] == "city" and len(out["pm10"]["series"]) == 72
    assert out["no2"]["category"] == "good" and out["no2"]["aqi"] == 20         # 40 мкг/м³ ≈ 21 ppb
    assert out["pm10"]["daily"][-1]["category"] in ("moderate", "usg")
    assert all(d["max"] >= d2["max"] for d, d2 in zip(out["pm10"]["daily"][1:], out["pm10"]["daily"][:-1], strict=True))

    def boom(lat, lon):
        raise OSError("CAMS недоступен")
    monkeypatch.setattr(f, "other_pollutants_forecast", boom)
    assert f.other_pollutants(t0, targets) is None                                # основной прогноз не ломается


# ---------- OpenAQ: эталонная станция и проверка задним числом (airai/openaq.py, airai/groundtruth.py) ----------

def test_openaq_parse_local_time_and_cleanup():
    from airai import openaq
    day = pd.DataFrame({
        "location_id": 8876, "parameter": ["pm25", "pm25", "pm25", "pm10", "pm25"],
        "datetime": ["2025-01-15T01:00:00+05:00", "2025-01-15T02:00:00+05:00", "2025-01-15T03:00:00+05:00",
                     "2025-01-15T01:00:00+05:00", "2025-01-14T21:00:00Z"],
        "value": [5.0, -999.0, 7.0, 50.0, 9.0],
    })
    s = openaq.parse([day])
    # конец часа → начало часа, местное время без пояса; −999 и другие вещества отброшены; UTC переведено
    assert s[pd.Timestamp("2025-01-15T00:00")] == 5.0
    assert s[pd.Timestamp("2025-01-15T02:00")] == 7.0
    assert s[pd.Timestamp("2025-01-15T01:00")] == 9.0   # 21:00Z = 02:00 местного, конец часа → 01:00
    assert len(s) == 3 and s.index.tz is None


def test_ground_truth_scores_and_target_comparison():
    from airai import groundtruth
    obs = np.array([10.0, 50.0, 80.0, 20.0])
    sc = groundtruth._scores(obs, np.array([12.0, 40.0, 90.0, 40.0]))
    assert sc["mae"] == 10.5 and sc["bias"] == 5.5
    assert sc["smog_recall"] == 1.0 and sc["false_alarm"] == 0.333   # оба смоговых часа угаданы; 40 при 20 — ложная тревога
    t = pd.date_range("2025-01-01", periods=4, freq="h")
    tc = groundtruth.target_comparison(pd.Series([10.0, 20.0, 30.0, 40.0], index=t), pd.Series(obs, index=t))
    assert tc["hours"] == 4 and tc["smog_hours"]["n"] == 2 and tc["smog_hours"]["cams_also_usg"] == 0.0


def test_sensor_correction_check_on_synthetic_colocation():
    """Проверка EPA-коррекции (airai/calibration.py): местная формула находит истинные коэффициенты, а вердикт
    не меняет формулу без заметного выигрыша."""
    from airai import calibration
    rng = np.random.default_rng(0)
    t = pd.date_range("2025-01-01", periods=24 * 120, freq="h")
    raw = pd.Series(rng.uniform(5, 120, len(t)), index=t)
    rh = pd.Series(rng.uniform(20, 90, len(t)), index=t)
    ref = 0.6 * raw - 0.1 * rh + 4.0
    ref.iloc[:30] = np.nan                       # первые сутки неполные (< 18 ч) — выпадают
    d = calibration.daily_pairs(raw, rh, ref)
    assert len(d) == 119 and d.index[0] == pd.Timestamp("2025-01-02")
    assert calibration.fit_linear(d) == pytest.approx([0.6, -0.1, 4.0], abs=1e-6)
    assert calibration.leave_month_out(d) == pytest.approx(d["ref"].to_numpy(), abs=1e-6)
    cmp = calibration.compare(d)
    assert cmp["all"]["local_cv"]["mae"] == 0 and cmp["all"]["raw"]["mae"] > 0
    # 1% выигрыша — мало; 30% без провала на смоговых днях — повод менять
    same = {"all": {"epa": {"mae": 5.0}, "local_cv": {"mae": 4.95}}}
    better = {"all": {"epa": {"mae": 5.0}, "local_cv": {"mae": 3.5}},
              "smog_days": {"epa": {"mae": 9.0}, "local_cv": {"mae": 8.0}}}
    assert calibration.verdict(same)["keep_epa"] and not calibration.verdict(better)["keep_epa"]


def test_forecast_vs_actual_for_site(tmp_path):
    """«Прогноз против факта» (airai/archive.py): что обещали за ~6 и ~24 ч, ошибка по районам."""
    from airai import archive
    # выпуски каждые 3 ч сутки с лишним; прогноз на h часов вперёд = 100 + h, факт (датчики) = 20 + номер выпуска
    issues = [f"2026-12-0{1 + i // 8}T{(i % 8) * 3:02d}:00" for i in range(10)]
    for i, issue in enumerate(issues):
        fc = _fake_forecast(issue, 20.0 + i, 25.0, 15.0)
        fc["districts"][0]["pm25"] = [100.0 + h for h in range(1, 73)]
        archive.save_record(tmp_path, fc)
    recs = archive.load_records(tmp_path)
    s = archive.actual_vs_forecast(recs, hours=72, leads=(24, 6), tol=3)
    pts = {p[0]: p[1:] for p in s["districts"]["almaly"]}
    assert s["leads"] == [24, 6] and len(pts) == 10
    assert pts["2026-12-01T00:00"] == [20.0, None, None]          # раньше прогнозов не было
    assert pts["2026-12-01T06:00"] == [22.0, None, 106.0]         # за 6 ч: выпуск 00:00, h=6
    assert pts["2026-12-02T03:00"] == [29.0, 124.0, 106.0]        # за сутки: выпуск 01T03, h=24
    rep = archive.verify(recs, (0.3, 6.0))
    assert rep["by_district"]["almaly"]["n"] == rep["pairs"] > 0
    assert set(rep["by_district"]["almaly"]) == {"n", "forecast", "model_only", "persistence"}
    assert archive.actual_vs_forecast([])["districts"] == {}


def test_tpp2_before_after_finds_planted_effect_and_no_placebo():
    """ТЭЦ-2 на газ (airai/tpp2.py): январь–март «после» против «до» находит заложенный эффект, плацебо — нет."""
    from airai import tpp2
    rng = np.random.default_rng(0)

    def frame(start, end, effect_from=None):
        idx = pd.date_range(start, end, freq="D")
        w = pd.DataFrame({c: rng.normal(size=len(idx)) for c in tpp2.WEATHER}, index=idx)
        y = 0.4 + 0.3 * w["inversion_dt"] - 0.2 * w["wind_speed_10m"] + rng.normal(0, 0.03, len(idx))
        if effect_from:
            y = y + np.where(idx >= effect_from, np.log(0.8), 0.0)   # газ снизил отношение на 20%
        return w.assign(y=y, heating=heating_season(idx))

    d = frame("2026-01-01", "2027-03-31", effect_from="2027-01-01")
    ref = frame("2023-01-01", "2025-03-31")                          # «станция»: годы без перехода
    r = tpp2.analyze(d, ref, n_boot=100)
    assert r["status"] == "ok" and r["days"]["after"] == 90
    assert r["after"]["change_pct"] == pytest.approx(-20, abs=3) and r["after"]["significant"]
    assert abs(r["placebo_seasons"]["change_pct"]) < 2
    assert [y["years"] for y in r["year_to_year_reference"]] == ["2023→2024", "2024→2025"]
    assert all(abs(v) < 2 for v in r["natural_range_pct"])
    # пока января–марта 2027 меньше 30 суток — выводов нет
    early = tpp2.analyze(d[d.index < "2027-01-15"], ref, n_boot=50)
    assert early["after"] is None and early["status"].startswith("мало данных")


def test_openaq_daily_parse_drops_incomplete_days():
    from airai.openaq import parse_days
    day = lambda d, v, cov: {"value": v, "coverage": {"percentComplete": cov},  # noqa: E731
                             "period": {"datetimeFrom": {"local": f"{d}T00:00:00+05:00"}}}
    s = parse_days([day("2026-01-02", 40.0, 100), day("2026-01-01", 30.0, 90), day("2026-01-03", 50.0, 29),
                    day("2026-01-04", -999.0, 100)])
    assert list(s.index.strftime("%Y-%m-%d")) == ["2026-01-01", "2026-01-02"] and list(s) == [30.0, 40.0]
