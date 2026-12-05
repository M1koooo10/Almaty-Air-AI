"""Коррекция показаний недорогих оптических датчиков AirGradient (модуль Plantower PMS5003).

Публичный API AirGradient отдаёт в поле `pm02` СЫРОЕ значение («The raw PM 2.5 value», swagger
api.airgradient.com/public/docs/api/v1). Сырые показания таких датчиков завышены, особенно при высокой
влажности: частицы впитывают воду и «разбухают». Поэтому применяем формулу EPA, разработанную для
PurpleAir с тем же модулем PMS5003 (Barkjohn et al., 2021, расширенная версия 2022 для высоких
концентраций). Её же AirGradient использует для «EPA calibrated» данных на своей карте
(airgradient.com/documentation/correction-algorithms). Влажность — сырая `rhum` датчика (RHraw).

Отрицательный результат (бывает при очень чистом воздухе и высокой влажности) обрезается до 0.
"""
from __future__ import annotations

import statistics

CORRECTION_NAME = "EPA (Barkjohn et al. 2021/2022) для PMS5003, как «EPA calibrated» у AirGradient"


def epa_pm25(raw: float, rh: float) -> float:
    """PM2.5, мкг/м³, после коррекции EPA. raw — сырой pm02, rh — сырая относительная влажность, %."""
    x = max(0.0, float(raw))
    h = min(100.0, max(0.0, float(rh)))
    if x < 30:
        v = 0.524 * x - 0.0862 * h + 5.75
    elif x < 50:
        f = x / 20 - 3 / 2
        v = (0.786 * f + 0.524 * (1 - f)) * x - 0.0862 * h + 5.75
    elif x < 210:
        v = 0.786 * x - 0.0862 * h + 5.75
    elif x < 260:
        f = x / 50 - 21 / 5
        v = ((0.69 * f + 0.786 * (1 - f)) * x - 0.0862 * h * (1 - f)
             + 2.966 * f + 5.75 * (1 - f) + 8.84e-4 * x * x * f)
    else:
        v = 2.966 + 0.69 * x + 8.84e-4 * x * x
    return max(0.0, v)


def correct_sensors(sensors: list[dict]) -> list[dict]:
    """Добавляет каждому датчику pm25_raw и заменяет pm25 на скорректированное значение.

    Если у датчика нет влажности, берём медиану влажности остальных датчиков города; если её нет ни у кого,
    показание остаётся сырым (pm25_corrected = False), чтобы не подставлять выдуманную влажность.
    """
    rhs = [s["rh"] for s in sensors if s.get("rh") is not None]
    rh_city = statistics.median(rhs) if rhs else None
    for s in sensors:
        raw = s.get("pm25_raw", s["pm25"])
        rh = s.get("rh") if s.get("rh") is not None else rh_city
        s["pm25_raw"] = raw
        if rh is None:
            s["pm25"] = raw
            s["pm25_corrected"] = False
        else:
            s["pm25"] = round(epa_pm25(raw, rh), 1)
            s["pm25_corrected"] = True
    return sensors
