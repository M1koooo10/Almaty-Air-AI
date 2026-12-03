"""Минимальная геометрия: к какому району относится датчик (без тяжёлых GIS-библиотек)."""
from __future__ import annotations

import json
from functools import lru_cache

from .config import DATA_DIR


def _in_ring(x: float, y: float, ring: list) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi:
            inside = not inside
        j = i
    return inside


def _in_polygon(x: float, y: float, poly: list) -> bool:
    if not _in_ring(x, y, poly[0]):
        return False
    return not any(_in_ring(x, y, hole) for hole in poly[1:])


@lru_cache(maxsize=1)
def districts_geojson() -> dict:
    return json.loads((DATA_DIR / "almaty_districts.geojson").read_text("utf-8"))


def district_of(lat: float, lon: float) -> str | None:
    for f in districts_geojson()["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        if any(_in_polygon(lon, lat, p) for p in polys):
            return f["properties"]["id"]
    return None
