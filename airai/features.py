"""Признаки для модели. Один и тот же код используется при обучении и при прогнозе,
чтобы не было расхождений между тренировкой и боевым режимом."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Порядок признаков фиксирован — модель ждёт именно его.
WEATHER_FEATURES = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
    "precipitation", "snowfall", "cloud_cover", "wind_speed_10m", "wind_gusts_10m",
    "shortwave_radiation", "boundary_layer_height",
    "wind_u", "wind_v",
    "wind_speed_24h", "precip_24h", "snow_24h", "temp_24h", "temp_change_24h",
    "pressure_change_24h", "blh_min_12h", "calm_hours_24h", "rh_24h",
    # прямые признаки инверсии: T(850 гПа) − T(2 м), см. airai/data_sources.py
    "inv_dt", "inv_dt_max_12h", "inv_hours_24h",
]
INVERSION_FEATURES = ["inv_dt", "inv_dt_max_12h", "inv_hours_24h"]
CALENDAR_FEATURES = ["hour", "dow", "is_weekend", "doy_sin", "doy_cos", "heating_season"]
STATE_FEATURES = ["pm25_now", "pm25_24h", "pm25_7d", "pm25_trend_6h", "horizon", "hour_issue"]

FEATURES = WEATHER_FEATURES + CALENDAR_FEATURES + STATE_FEATURES

# Человекочитаемые названия для сайта (объяснение прогноза).
FEATURE_LABELS = {
    "temperature_2m": {"ru": "Температура воздуха", "kk": "Ауа температурасы", "en": "Air temperature"},
    "relative_humidity_2m": {"ru": "Влажность", "kk": "Ылғалдылық", "en": "Humidity"},
    "dew_point_2m": {"ru": "Точка росы", "kk": "Шық нүктесі", "en": "Dew point"},
    "surface_pressure": {"ru": "Атмосферное давление", "kk": "Атмосфералық қысым", "en": "Pressure"},
    "precipitation": {"ru": "Осадки", "kk": "Жауын-шашын", "en": "Precipitation"},
    "snowfall": {"ru": "Снегопад", "kk": "Қар жауу", "en": "Snowfall"},
    "cloud_cover": {"ru": "Облачность", "kk": "Бұлттылық", "en": "Cloud cover"},
    "wind_speed_10m": {"ru": "Скорость ветра", "kk": "Жел жылдамдығы", "en": "Wind speed"},
    "wind_gusts_10m": {"ru": "Порывы ветра", "kk": "Жел екпіні", "en": "Wind gusts"},
    "shortwave_radiation": {"ru": "Солнечная радиация", "kk": "Күн радиациясы", "en": "Solar radiation"},
    "boundary_layer_height": {"ru": "Высота слоя перемешивания", "kk": "Араласу қабатының биіктігі", "en": "Mixing layer height"},
    "wind_u": {"ru": "Ветер запад–восток", "kk": "Батыс–шығыс желі", "en": "Wind W–E"},
    "wind_v": {"ru": "Ветер юг–север (горный бриз)", "kk": "Оңтүстік–солтүстік желі", "en": "Wind S–N (mountain breeze)"},
    "wind_speed_24h": {"ru": "Средний ветер за сутки", "kk": "Тәуліктік орташа жел", "en": "24h mean wind"},
    "precip_24h": {"ru": "Осадки за сутки", "kk": "Тәуліктік жауын", "en": "24h precipitation"},
    "snow_24h": {"ru": "Снег за сутки", "kk": "Тәуліктік қар", "en": "24h snowfall"},
    "temp_24h": {"ru": "Средняя температура за сутки", "kk": "Тәуліктік орташа температура", "en": "24h mean temperature"},
    "temp_change_24h": {"ru": "Перепад температуры за сутки", "kk": "Тәуліктік температура өзгерісі", "en": "24h temperature change"},
    "pressure_change_24h": {"ru": "Изменение давления", "kk": "Қысымның өзгеруі", "en": "Pressure change"},
    "blh_min_12h": {"ru": "Инверсия (мин. слой перемешивания)", "kk": "Инверсия", "en": "Inversion (min mixing layer)"},
    "calm_hours_24h": {"ru": "Часы штиля за сутки", "kk": "Тымық сағаттар", "en": "Calm hours (24h)"},
    "inv_dt": {"ru": "Инверсия: тепло на высоте 1,5 км", "kk": "Инверсия: 1,5 км биіктіктегі жылу", "en": "Inversion: warmth at 1.5 km"},
    "inv_dt_max_12h": {"ru": "Самая сильная инверсия за 12 ч", "kk": "12 сағаттағы ең күшті инверсия", "en": "Strongest inversion (12h)"},
    "inv_hours_24h": {"ru": "Часы инверсии за сутки", "kk": "Тәуліктегі инверсия сағаттары", "en": "Inversion hours (24h)"},
    "rh_24h": {"ru": "Средняя влажность за сутки", "kk": "Тәуліктік ылғалдылық", "en": "24h humidity"},
    "hour": {"ru": "Время суток", "kk": "Тәулік уақыты", "en": "Hour of day"},
    "dow": {"ru": "День недели", "kk": "Апта күні", "en": "Day of week"},
    "is_weekend": {"ru": "Выходной", "kk": "Демалыс күні", "en": "Weekend"},
    "doy_sin": {"ru": "Сезон", "kk": "Маусым", "en": "Season"},
    "doy_cos": {"ru": "Сезон (зима/лето)", "kk": "Маусым (қыс/жаз)", "en": "Season (winter/summer)"},
    "heating_season": {"ru": "Отопительный сезон", "kk": "Жылыту маусымы", "en": "Heating season"},
    "pm25_now": {"ru": "Текущий уровень PM2.5", "kk": "Қазіргі PM2.5", "en": "Current PM2.5"},
    "pm25_24h": {"ru": "PM2.5 за последние сутки", "kk": "Соңғы тәуліктегі PM2.5", "en": "PM2.5 last 24h"},
    "pm25_7d": {"ru": "Фон PM2.5 за неделю", "kk": "Апталық PM2.5 фоны", "en": "PM2.5 7-day background"},
    "pm25_trend_6h": {"ru": "Тренд PM2.5 за 6 часов", "kk": "PM2.5 трендi (6 сағ)", "en": "PM2.5 6h trend"},
    "horizon": {"ru": "Дальность прогноза", "kk": "Болжам қашықтығы", "en": "Forecast horizon"},
    "hour_issue": {"ru": "Час выпуска прогноза", "kk": "Болжам шыққан сағат", "en": "Issue hour"},
}


def heating_season(idx: pd.DatetimeIndex) -> np.ndarray:
    """В Алматы отопительный сезон примерно с 15 октября по 15 апреля."""
    m, d = idx.month, idx.day
    return (((m == 10) & (d >= 15)) | (m >= 11) | (m <= 3) | ((m == 4) & (d <= 15))).astype(int)


def weather_features(w: pd.DataFrame) -> pd.DataFrame:
    """Погодные признаки по непрерывному почасовому ряду (история или прогноз)."""
    w = w.sort_index().copy()
    rad = np.deg2rad(w["wind_direction_10m"].fillna(0))
    ws = w["wind_speed_10m"]
    w["wind_u"] = -ws * np.sin(rad)
    w["wind_v"] = -ws * np.cos(rad)
    w["wind_speed_24h"] = ws.rolling(24, min_periods=6).mean()
    w["precip_24h"] = w["precipitation"].rolling(24, min_periods=6).sum()
    w["snow_24h"] = w["snowfall"].rolling(24, min_periods=6).sum()
    w["temp_24h"] = w["temperature_2m"].rolling(24, min_periods=6).mean()
    w["temp_change_24h"] = w["temperature_2m"] - w["temperature_2m"].shift(24)
    w["pressure_change_24h"] = w["surface_pressure"] - w["surface_pressure"].shift(24)
    w["blh_min_12h"] = w["boundary_layer_height"].rolling(12, min_periods=3).min()
    w["calm_hours_24h"] = (ws < 5.0).astype(float).rolling(24, min_periods=6).sum()  # < 5 км/ч
    w["rh_24h"] = w["relative_humidity_2m"].rolling(24, min_periods=6).mean()
    # T(850 гПа) − T(2 м): > 0 — инверсия (тёплый слой сверху запирает холодный воздух с дымом у земли)
    inv = w["inversion_dt"] if "inversion_dt" in w else pd.Series(np.nan, index=w.index)
    w["inv_dt"] = inv
    w["inv_dt_max_12h"] = inv.rolling(12, min_periods=3).max()
    w["inv_hours_24h"] = (inv > 0).astype(float).where(inv.notna()).rolling(24, min_periods=6).sum()
    return w[WEATHER_FEATURES]


def calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    doy = idx.day_of_year.to_numpy()  # day_of_year/day_of_week: dayofyear устарел в pandas 3
    return pd.DataFrame({
        "hour": idx.hour,
        "dow": idx.day_of_week,
        "is_weekend": (idx.day_of_week >= 5).astype(int),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "heating_season": heating_season(idx),
    }, index=idx)


# Сколько истории PM2.5 нужно для признаков состояния: окно pm25_7d — 168 ч. Боевой прогноз должен
# запрашивать не меньше (см. airai/forecast.py), иначе «недельный фон» молча превращается в трёхдневный.
STATE_HISTORY_H = 168


def state_frame(pm: pd.Series) -> pd.DataFrame:
    """Состояние атмосферы на каждый час почасового ряда PM2.5. ОДНА реализация для обучения и прогноза.

    Окна считаются по времени (ряд приводится к почасовой сетке), а не по позиции: пропуск в данных не
    сдвигает «6 часов назад» на другой час.
    """
    p = pm.sort_index()
    p = p[~p.index.duplicated()].asfreq("h")
    return pd.DataFrame({
        "pm25_now": p,
        "pm25_24h": p.rolling(24, min_periods=12).mean(),
        "pm25_7d": p.rolling(STATE_HISTORY_H, min_periods=48).mean(),
        "pm25_trend_6h": p - p.shift(6),
        "hour_issue": p.index.hour,
    }, index=p.index)


def state_features(pm: pd.Series, t0: pd.Timestamp) -> dict:
    """Состояние атмосферы в момент выпуска прогноза t0 (та же state_frame, что и при обучении).

    Если источник ещё не выложил последние часы, последнее значение держится до 3 ч — как
    interpolate(limit=3) в обучающей истории; дальше признаки становятся NaN, а не «молча старыми».
    """
    p = pm.loc[:t0].sort_index()
    p = p[~p.index.duplicated()]
    if len(p) and p.index[-1] < t0:
        p = pd.concat([p, pd.Series([np.nan], index=pd.DatetimeIndex([t0]))])
    row = state_frame(p.asfreq("h").ffill(limit=3)).loc[t0]
    return {k: (int(v) if k == "hour_issue" else float(v)) for k, v in row.items()}
