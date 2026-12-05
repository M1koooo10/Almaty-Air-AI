"""Общие настройки проекта Almaty Air AI."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"
WEB_DIR = ROOT / "web"

USER_AGENT = "almaty-air-ai/1.0 (educational project)"
TIMEZONE = "Asia/Almaty"

# Восемь районов Алматы. lat/lon — точка в жилой части района (для погоды).
# Для Медеуского берём городскую часть, а не горы.
DISTRICTS = [
    {"id": "alatau", "name_ru": "Алатауский", "name_kk": "Алатау", "name_en": "Alatau",
     "lat": 43.295, "lon": 76.835, "osm_query": "Алатауский район, Алматы"},
    {"id": "almaly", "name_ru": "Алмалинский", "name_kk": "Алмалы", "name_en": "Almaly",
     "lat": 43.252, "lon": 76.912, "osm_query": "Алмалинский район, Алматы"},
    {"id": "auezov", "name_ru": "Ауэзовский", "name_kk": "Әуезов", "name_en": "Auezov",
     "lat": 43.228, "lon": 76.855, "osm_query": "Ауэзовский район, Алматы"},
    {"id": "bostandyk", "name_ru": "Бостандыкский", "name_kk": "Бостандық", "name_en": "Bostandyk",
     "lat": 43.205, "lon": 76.905, "osm_query": "Бостандыкский район, Алматы"},
    {"id": "zhetysu", "name_ru": "Жетысуский", "name_kk": "Жетісу", "name_en": "Zhetysu",
     "lat": 43.290, "lon": 76.945, "osm_query": "Жетысуский район, Алматы"},
    {"id": "medeu", "name_ru": "Медеуский", "name_kk": "Медеу", "name_en": "Medeu",
     "lat": 43.240, "lon": 76.970, "osm_query": "Медеуский район, Алматы"},
    {"id": "nauryzbay", "name_ru": "Наурызбайский", "name_kk": "Наурызбай", "name_en": "Nauryzbay",
     "lat": 43.195, "lon": 76.795, "osm_query": "Наурызбайский район, Алматы"},
    {"id": "turksib", "name_ru": "Турксибский", "name_kk": "Түрксіб", "name_en": "Turksib",
     "lat": 43.345, "lon": 76.975, "osm_query": "Турксибский район, Алматы"},
]
DISTRICT_IDS = [d["id"] for d in DISTRICTS]

# Погодные переменные Open-Meteo, которые идут в модель.
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "precipitation",
    "snowfall",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "boundary_layer_height",
]

HISTORY_START = "2022-08-01"  # с этой даты в Open-Meteo есть ряд PM2.5 (CAMS) для Алматы
FORECAST_HOURS = 72

# Разбиение по времени (даты момента выпуска прогноза), см. airai/train.py
VAL_START = "2025-01-01"
TEST_START = "2025-09-01"
# Для честной проверки берём архивные прогнозы погоды с заблаговременностью 0..3 суток
FORECAST_LEAD_DAYS = 3
