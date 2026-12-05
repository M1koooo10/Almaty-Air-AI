"""Индекс качества воздуха US EPA AQI: PM2.5 (шкала 2024 года), PM10 и NO₂.

Шкалы EPA для разных веществ разные: PM2.5 и PM10 — в мкг/м³ (24-часовые), NO₂ — в ppb (часовая).
Как и для PM2.5, к часовым значениям PM10 применяется 24-часовая шкала — это ориентир, а не норматив.
NO₂ пересчитывается из мкг/м³ в ppb при 25 °C: 1 ppb = 46.0055 / 24.45 ≈ 1.88 мкг/м³.
"""
from __future__ import annotations

# (C_low, C_high, I_low, I_high, категория); C — в единицах шкалы, после усечения EPA
BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "good"),
    (9.1, 35.4, 51, 100, "moderate"),
    (35.5, 55.4, 101, 150, "usg"),
    (55.5, 125.4, 151, 200, "unhealthy"),
    (125.5, 225.4, 201, 300, "very_unhealthy"),
    (225.5, 325.4, 301, 500, "hazardous"),
]
PM10_BREAKPOINTS = [
    (0, 54, 0, 50, "good"),
    (55, 154, 51, 100, "moderate"),
    (155, 254, 101, 150, "usg"),
    (255, 354, 151, 200, "unhealthy"),
    (355, 424, 201, 300, "very_unhealthy"),
    (425, 604, 301, 500, "hazardous"),
]
NO2_PPB_BREAKPOINTS = [
    (0, 53, 0, 50, "good"),
    (54, 100, 51, 100, "moderate"),
    (101, 360, 101, 150, "usg"),
    (361, 649, 151, 200, "unhealthy"),
    (650, 1249, 201, 300, "very_unhealthy"),
    (1250, 2049, 301, 500, "hazardous"),
]
NO2_UG_PER_PPB = 46.0055 / 24.45

CATEGORIES = ["good", "moderate", "usg", "unhealthy", "very_unhealthy", "hazardous"]

# вещество → (шкала, перевод мкг/м³ в единицы шкалы, усечение EPA)
SCALES = {
    "pm25": (BREAKPOINTS, lambda v: v, lambda c: int(c * 10) / 10),       # до 0.1 мкг/м³
    "pm10": (PM10_BREAKPOINTS, lambda v: v, lambda c: float(int(c))),      # до целых мкг/м³
    "no2": (NO2_PPB_BREAKPOINTS, lambda v: v / NO2_UG_PER_PPB, lambda c: float(int(c))),  # до целых ppb
}


def _scaled(value: float, pollutant: str) -> tuple[list, float]:
    table, convert, truncate = SCALES[pollutant]
    return table, truncate(max(0.0, convert(float(value))))


def aqi(value: float | None, pollutant: str = "pm25") -> int | None:
    """AQI по концентрации в мкг/м³."""
    if value is None:
        return None
    table, c = _scaled(value, pollutant)
    for lo, hi, ilo, ihi, _ in table:
        if c <= hi:
            c = max(c, lo)
            return round((ihi - ilo) / (hi - lo) * (c - lo) + ilo)
    return 500


def category(value: float | None, pollutant: str = "pm25") -> str | None:
    """Категория AQI по концентрации в мкг/м³."""
    if value is None:
        return None
    table, c = _scaled(value, pollutant)
    for _, hi, _, _, name in table:
        if c <= hi:
            return name
    return "hazardous"


def upper_limits_ug(pollutant: str) -> list[float]:
    """Верхние границы категорий в мкг/м³ (для сайта)."""
    table, convert, _ = SCALES[pollutant]
    factor = 1 / convert(1.0)
    return [round(hi * factor, 1) for _, hi, _, _, _ in table[:-1]]


def pm25_to_aqi(pm25: float | None) -> int | None:
    return aqi(pm25, "pm25")
