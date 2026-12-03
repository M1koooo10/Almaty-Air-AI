"""REST API Almaty Air AI (FastAPI).

Запуск:  uvicorn api.main:app --reload
Документация: http://127.0.0.1:8000/docs
Сайт:         http://127.0.0.1:8000/
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai import __version__  # noqa: E402
from airai.aqi import category, pm25_to_aqi  # noqa: E402
from airai.config import MODELS_DIR, WEB_DIR  # noqa: E402
from airai.forecast import make_forecast  # noqa: E402
from airai.geo import districts_geojson  # noqa: E402

CACHE_TTL = 30 * 60  # прогноз пересчитываем не чаще раза в 30 минут

app = FastAPI(
    title="Almaty Air AI",
    version=__version__,
    description="Прогноз загрязнения воздуха (PM2.5) по районам Алматы на 72 часа. CatBoost + погода + датчики.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

_cache: dict = {"t": 0.0, "data": None}
_lock = threading.Lock()


def _forecast(refresh: bool = False) -> dict:
    with _lock:
        if refresh or _cache["data"] is None or time.time() - _cache["t"] > CACHE_TTL:
            _cache["data"] = make_forecast()
            _cache["t"] = time.time()
        return _cache["data"]


@app.get("/api/health", tags=["service"])
def health():
    return {"status": "ok", "version": __version__, "model_loaded": (MODELS_DIR / "catboost_pm25.cbm").exists()}


@app.get("/api/forecast", tags=["forecast"], summary="Прогноз по всем районам на 72 часа")
def forecast(refresh: bool = Query(False, description="Пересчитать, не дожидаясь кэша")):
    try:
        return _forecast(refresh)
    except Exception as e:  # внешние API могут быть недоступны
        raise HTTPException(503, f"Источник данных недоступен: {e}") from e


@app.get("/api/forecast/{district_id}", tags=["forecast"], summary="Прогноз по одному району")
def forecast_district(district_id: str):
    fc = forecast()
    for d in fc["districts"]:
        if d["id"] == district_id:
            return {"issue_time": fc["issue_time"], "times": fc["times"], **d}
    raise HTTPException(404, f"Район '{district_id}' не найден")


@app.get("/api/sensors", tags=["data"], summary="Живые показания датчиков AirGradient")
def sensors():
    fc = forecast()
    return {"issue_time": fc["issue_time"], "count": len(fc["sensors"]), "sensors": fc["sensors"]}


@app.get("/api/districts", tags=["data"], summary="Границы районов (GeoJSON)")
def districts():
    return districts_geojson()


@app.get("/api/model", tags=["model"], summary="Метрики качества и важность признаков")
def model_info():
    p = MODELS_DIR / "metrics.json"
    if not p.exists():
        raise HTTPException(404, "Модель ещё не обучена: python -m airai.train")
    return json.loads(p.read_text("utf-8"))


@app.get("/api/aqi", tags=["service"], summary="Перевести PM2.5 в индекс AQI")
def aqi(pm25: float = Query(..., ge=0, le=1000)):
    return {"pm25": pm25, "aqi": pm25_to_aqi(pm25), "category": category(pm25)}


# Сайт — статические файлы из web/. Подключаем последним, чтобы /api/* имел приоритет.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
