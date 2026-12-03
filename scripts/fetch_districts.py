"""Скачивает границы 8 районов Алматы из OpenStreetMap (Nominatim) и сохраняет GeoJSON.

Запуск:  python scripts/fetch_districts.py
Результат: data/almaty_districts.geojson
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai.config import DISTRICTS, USER_AGENT  # noqa: E402

OUT = ROOT / "data" / "almaty_districts.geojson"


def simplify(coords, step: int):
    """Грубое упрощение кольца: берём каждую step-ю точку (для лёгкого веб-файла)."""
    if len(coords) < 50:
        return coords
    out = coords[::step]
    if out[-1] != coords[-1]:
        out.append(coords[-1])
    return [[round(x, 5), round(y, 5)] for x, y in out]


def fetch(query: str) -> dict:
    params = urllib.parse.urlencode(
        {"q": query, "format": "json", "polygon_geojson": 1, "limit": 3, "accept-language": "ru"}
    )
    url = f"https://nominatim.openstreetmap.org/search?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.loads(r.read())
    for item in res:
        if item.get("geojson", {}).get("type") in ("Polygon", "MultiPolygon"):
            return item["geojson"]
    raise RuntimeError(f"Полигон не найден: {query}")


def main() -> None:
    features = []
    for d in DISTRICTS:
        geom = fetch(d["osm_query"])
        if geom["type"] == "Polygon":
            geom["coordinates"] = [simplify(r, 4) for r in geom["coordinates"]]
        else:
            geom["coordinates"] = [[simplify(r, 4) for r in poly] for poly in geom["coordinates"]]
        features.append({"type": "Feature", "properties": {"id": d["id"]}, "geometry": geom})
        print("ok", d["id"])
        time.sleep(1.2)  # правила Nominatim: не чаще 1 запроса в секунду
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False), "utf-8")
    print("saved", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
