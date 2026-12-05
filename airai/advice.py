"""Бытовые подсказки по прогнозу: лучшее время, чтобы выйти на улицу.

Одна реализация для прогноза (поле best_walk в forecast.json) и Telegram-бота. Только стандартная
библиотека: бот запускается без numpy/catboost. Сайт считает то же самое в web/app.js (tips) по тем же
правилам, но на 48 часов — подсказки там на двое суток.
"""
from __future__ import annotations

from collections.abc import Sequence

DAY_START_H = 7   # окно начинается не раньше 07:00 …
DAY_END_H = 22    # … и заканчивается не позже 22:00


def best_window(times: Sequence[str], pm: Sequence[float | None], hours: int = 24, width: int = 2,
                start_h: int = DAY_START_H, end_h: int = DAY_END_H) -> dict | None:
    """Самое чистое окно из width часов в первые hours часов прогноза, целиком внутри start_h…end_h.

    times — «YYYY-MM-DDTHH:MM» (местное время), pm — PM2.5 по тем же часам. При равенстве берётся более
    раннее окно. Окна с пропусками (None) пропускаются. Возвращает {"from", "to", "pm25"} или None.
    """
    best = None
    n = min(hours, len(pm), len(times))
    for i in range(n - width + 1):
        h = int(times[i][11:13])
        if not start_h <= h <= end_h - width:
            continue
        chunk = pm[i:i + width]
        if any(v is None for v in chunk):
            continue
        v = sum(float(x) for x in chunk) / width
        if best is None or v < best["pm25"]:
            best = {"from": times[i], "to": times[i + width - 1], "pm25": v}
    if best is not None:
        best["pm25"] = round(best["pm25"], 1)
    return best
