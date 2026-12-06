"""Перевод ТЭЦ-2 на газ: изменился ли фон PM2.5 в городе (пункт 5.2 в IMPROVEMENTS.md).

Хронология (Минэнерго РК, «Самрук-Энерго»): 25.11.2026 — розжиг первой газовой турбины,
30.11.2026 — первые мегаватты в сеть, ещё две турбины — в декабре, полный переход — до конца 2026 года.

Почему не признак в модели. Модель учится на CAMS, а CAMS берёт выбросы из инвентаризаций и о переходе
не узнает: «после» его ряд для модели не изменится. Реальное изменение видят только датчики — и прогноз его
уже учитывает через поправку по датчикам (r = датчики / CAMS в момент выпуска).

Как проверяем. CAMS здесь — «город без перехода»: те же погода и инвентаризация выбросов. Если газ снизил
приземный фон, отношение «медиана датчиков AirGradient / CAMS» после перехода упадёт. Отношение тоже зависит
от погоды (CAMS сильнее занижает в инверсию), поэтому log(датчики / CAMS) объясняется суточной погодой по дням
«до», а эффект — средний остаток по дням «после».

Сравниваются ОДНИ И ТЕ ЖЕ месяцы: январь–март 2027 против января–марта 2026. Разные сезоны сравнивать нельзя —
это показала проверка «плацебо»: модель погоды по январю–апрелю 2026 на октябре–ноябре 2026 (оба периода до
перехода) находит «эффект» +31% на пустом месте. Естественный разброс «год к году» оценивается по эталонной
станции AirNow: январь–март 2023 → 2024 → 2025, тоже без всякого перехода. Эффект ТЭЦ-2 можно назвать
реальным, только если он выходит за этот разброс.
"""
from __future__ import annotations

from datetime import date
from itertools import pairwise

import numpy as np
import pandas as pd

from .features import heating_season
from .sensors import epa_pm25

FIRST_TURBINE = date(2026, 11, 25)      # розжиг первой газовой турбины
FULL_SWITCH = date(2026, 12, 31)        # полный переход (план — «до конца декабря 2026»)
BEFORE_START = date(2026, 1, 1)         # с января 2026 в OpenAQ ~100 датчиков AirGradient
WINDOW_MONTHS = (1, 2, 3)               # сравнение «год к году»: январь–март
BEFORE_YEAR, AFTER_YEAR = 2026, 2027
PLACEBO_SPLIT = date(2026, 7, 1)        # плацебо сезонов: январь–апрель → октябрь–ноябрь 2026
MIN_SENSORS = 20                        # сутки берутся, если есть ≥ 20 датчиков с полными сутками
MIN_AFTER_DAYS = 30                     # меньше — выводов не делаем
# без высоты слоя перемешивания: в истории Open-Meteo её нет за январь–март 2024, а инверсию и так задаёт inversion_dt
WEATHER = ["temperature_2m", "wind_speed_10m", "inversion_dt", "relative_humidity_2m"]
N_BOOT = 1000


def city_daily(sensors: pd.DataFrame, min_sensors: int = MIN_SENSORS) -> pd.Series:
    """Медиана по датчикам суточного PM2.5 после EPA-коррекции. sensors: date, location, pm25 (сырой), relativehumidity."""
    d = sensors.dropna(subset=["pm25", "relativehumidity"])
    corr = np.array([epa_pm25(r, h) for r, h in zip(d["pm25"], d["relativehumidity"], strict=True)])
    g = pd.Series(corr, index=pd.DatetimeIndex(d["date"])).groupby(level=0)
    med, n = g.median(), g.size()
    return med[n >= min_sensors].rename("sensors")


def daily_frame(city: pd.Series, hourly: pd.DataFrame) -> pd.DataFrame:
    """Суточная таблица: медиана датчиков, CAMS (pm25) и погода (средние за сутки) по почасовому ряду Open-Meteo."""
    day = hourly.resample("D").mean()
    out = pd.concat([city, day["pm25"].rename("cams"), day[WEATHER]], axis=1).dropna()
    out = out[(out["cams"] > 1) & (out["sensors"] > 1)]
    out["y"] = np.log(out["sensors"] / out["cams"])
    out["heating"] = heating_season(out.index)
    return out


def _design(d: pd.DataFrame, mu: pd.Series, sd: pd.Series) -> np.ndarray:
    return np.c_[np.ones(len(d)), ((d[WEATHER] - mu) / sd).to_numpy()]


def shift(before: pd.DataFrame, after: pd.DataFrame) -> tuple[float, float]:
    """Сдвиг log-отношения «после» относительно «до» с поправкой на погоду, и R² модели погоды на «до»."""
    mu, sd = before[WEATHER].mean(), before[WEATHER].std().replace(0, 1)
    X = _design(before, mu, sd)
    coef = np.linalg.lstsq(X, before["y"].to_numpy(), rcond=None)[0]
    res_b = before["y"].to_numpy() - X @ coef
    res_a = after["y"].to_numpy() - _design(after, mu, sd) @ coef
    ss = float(((before["y"] - before["y"].mean()) ** 2).sum())
    r2 = 1 - float((res_b ** 2).sum()) / ss if ss > 0 else 0.0
    return float(res_a.mean() - res_b.mean()), r2


def _weeks(d: pd.DataFrame) -> list[pd.DataFrame]:
    return [g for _, g in d.groupby(d.index.to_period("W"))]


def bootstrap(before: pd.DataFrame, after: pd.DataFrame, n: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """95% интервал сдвига: недели «до» и «после» пересэмплируются блоками (дни внутри недели зависимы)."""
    rng = np.random.default_rng(seed)
    wb, wa = _weeks(before), _weeks(after)
    vals = []
    for _ in range(n):
        b = pd.concat([wb[i] for i in rng.integers(0, len(wb), len(wb))])
        a = pd.concat([wa[i] for i in rng.integers(0, len(wa), len(wa))])
        vals.append(shift(b, a)[0])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _pct(x: float) -> float:
    return round((np.exp(x) - 1) * 100, 1)


def compare(before: pd.DataFrame, after: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    eff, r2 = shift(before, after)
    lo, hi = bootstrap(before, after, n_boot)
    return {
        "days_before": len(before), "days_after": len(after),
        "ratio_median_before": round(float(np.exp(before["y"].median())), 3),
        "ratio_median_after": round(float(np.exp(after["y"].median())), 3),
        "weather_r2_before": round(r2, 3),
        "change_pct": _pct(eff), "ci95_pct": [_pct(lo), _pct(hi)],
        "significant": bool(lo > 0 or hi < 0),
    }


def window(d: pd.DataFrame, year: int) -> pd.DataFrame:
    return d[(d.index.year == year) & d.index.month.isin(WINDOW_MONTHS)]


def year_to_year(ref: pd.DataFrame, n_boot: int = N_BOOT, min_days: int = 40) -> list[dict]:
    """Естественный разброс: тот же расчёт по эталонной станции для соседних лет без перехода (январь–март)."""
    years = sorted({y for y in ref.index.year if len(window(ref, y)) >= min_days})
    return [{"years": f"{a}→{b}", **compare(window(ref, a), window(ref, b), n_boot)}
            for a, b in pairwise(years) if b == a + 1]


def analyze(d: pd.DataFrame, ref: pd.DataFrame | None = None, n_boot: int = N_BOOT) -> dict:
    hs = d[d["heating"] == 1]
    idx = hs.index.date
    season_before = hs[(idx >= BEFORE_START) & (idx < FIRST_TURBINE)]
    p_fit = season_before[season_before.index.date < PLACEBO_SPLIT]
    p_test = season_before[season_before.index.date >= PLACEBO_SPLIT]
    before, after = window(d, BEFORE_YEAR), window(d, AFTER_YEAR)
    yy = year_to_year(ref, n_boot) if ref is not None else []
    out = {
        "first_turbine": FIRST_TURBINE.isoformat(), "full_switch": FULL_SWITCH.isoformat(),
        "window": f"январь–март {BEFORE_YEAR} против {AFTER_YEAR}",
        "data_until": str(d.index.max().date()),
        "days": {"before": len(before), "after": len(after)},
        "placebo_seasons": compare(p_fit, p_test, n_boot) if len(p_fit) >= 20 and len(p_test) >= 20 else None,
        "year_to_year_reference": yy,
        "natural_range_pct": ([min(r["change_pct"] for r in yy), max(r["change_pct"] for r in yy)] if yy else None),
    }
    if len(after) >= MIN_AFTER_DAYS and len(before) >= MIN_AFTER_DAYS:
        out["after"] = compare(before, after, n_boot)
        out["status"] = "ok"
    else:
        out["after"] = None
        out["status"] = (f"мало данных после перехода: {len(after)} сут января–марта {AFTER_YEAR} из {MIN_AFTER_DAYS} нужных; "
                         f"повторить после 1 апреля {AFTER_YEAR}")
    return out
