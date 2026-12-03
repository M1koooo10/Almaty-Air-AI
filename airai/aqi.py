"""Перевод PM2.5 (мкг/м³) в индекс качества воздуха US EPA AQI (шкала 2024 года)."""
from __future__ import annotations

# (C_low, C_high, I_low, I_high, категория)
BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "good"),
    (9.1, 35.4, 51, 100, "moderate"),
    (35.5, 55.4, 101, 150, "usg"),
    (55.5, 125.4, 151, 200, "unhealthy"),
    (125.5, 225.4, 201, 300, "very_unhealthy"),
    (225.5, 325.4, 301, 500, "hazardous"),
]

CATEGORIES = ["good", "moderate", "usg", "unhealthy", "very_unhealthy", "hazardous"]


def pm25_to_aqi(pm25: float | None) -> int | None:
    if pm25 is None:
        return None
    c = max(0.0, int(pm25 * 10) / 10)  # EPA: усечение до 0.1
    for lo, hi, ilo, ihi, _ in BREAKPOINTS:
        if c <= hi:
            c = max(c, lo)
            return round((ihi - ilo) / (hi - lo) * (c - lo) + ilo)
    return 500


def category(pm25: float | None) -> str | None:
    if pm25 is None:
        return None
    c = int(max(0.0, pm25) * 10) / 10
    for _, hi, _, _, name in BREAKPOINTS:
        if c <= hi:
            return name
    return "hazardous"
