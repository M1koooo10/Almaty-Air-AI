"""История наземных измерений PM2.5 из открытого архива OpenAQ (без ключа).

OpenAQ складывает все почасовые измерения в публичный бакет S3 `openaq-data-archive`:
    records/csv.gz/locationid=<id>/year=<ГГГГ>/month=<ММ>/location-<id>-<ГГГГММДД>.csv.gz
Список станций по координатам отдаёт только API v3, а ему нужен ключ (бесплатная регистрация на openaq.org).
Поэтому станции задаются по id, а поиск — по желанию, с ключом в переменной OPENAQ_API_KEY.

Для AirGradient OpenAQ хранит сырой pm02 (как в его API, без EPA-коррекции) и влажность — по ним
проверяется EPA-коррекция в Алматы (airai/calibration.py).

Главная станция — 8876 «Almaty»: эталонный монитор программы AirNow (Госдепартамент США),
Алмалинский район, почасовой PM2.5 с апреля 2020 по ноябрь 2025. Это «реальность», с которой
сверяется цель обучения (CAMS) и поправка по датчикам (airai/groundtruth.py).
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .config import RAW_DIR, TIMEZONE, USER_AGENT

BUCKET = "https://openaq-data-archive.s3.amazonaws.com"
API = "https://api.openaq.org/v3"
REFERENCE_STATION = {"id": 8876, "name": "Almaty (AirNow, US Department of State)", "lat": 43.252855, "lon": 76.93118}


def _get(url: str, headers: dict | None = None, retries: int = 3) -> bytes | None:
    """Содержимое по URL; None — если файла нет (404). Сетевые сбои повторяются."""
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last = e
        except OSError as e:
            last = e
    raise RuntimeError(f"Не удалось получить {url}: {last}")


def list_days(location_id: int) -> list[str]:
    """Ключи всех суточных файлов станции в архиве (листинг S3 страницами по 1000)."""
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": f"records/csv.gz/locationid={location_id}/"}
        if token:
            params["continuation-token"] = token
        xml = _get(f"{BUCKET}/?{urllib.parse.urlencode(params)}").decode("utf-8")
        keys += re.findall(r"<Key>([^<]+\.csv\.gz)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return sorted(keys)
        token = m.group(1)


def _read_day(key: str) -> pd.DataFrame | None:
    raw = _get(f"{BUCKET}/{key}")
    if raw is None:
        return None
    return pd.read_csv(io.BytesIO(gzip.decompress(raw)))


def parse(frames: list[pd.DataFrame], parameter: str = "pm25") -> pd.Series:
    """Почасовой ряд в местном времени Алматы (без пояса, как data/raw/history.csv.gz)."""
    df = pd.concat(frames, ignore_index=True)
    df = df[df["parameter"] == parameter]
    t = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(), index=t, name=parameter)
    s = s[(s >= 0) & (s < 1000)]        # отрицательные и «−999» — служебные значения пропуска
    if parameter == "relativehumidity":
        s = s[s <= 100]
    s = s.groupby(level=0).mean().sort_index()
    # OpenAQ ставит время КОНЦА часа усреднения; в history.csv.gz (Open-Meteo) время — начало часа
    s.index = s.index - pd.Timedelta(1, unit="h")
    s.index.name = "time"
    return s


def fetch_station(location_id: int, parameters: tuple[str, ...] = ("pm25", "relativehumidity"),
                  workers: int = 16) -> pd.DataFrame:
    """Почасовые ряды станции: столбец на каждое вещество из parameters, которое она измеряет."""
    keys = list_days(location_id)
    if not keys:
        raise RuntimeError(f"В архиве OpenAQ нет данных станции {location_id}")
    with ThreadPoolExecutor(workers) as ex:
        frames = [f for f in ex.map(_read_day, keys) if f is not None]
    measured = set(pd.concat([f["parameter"] for f in frames]).unique())
    cols = [parse(frames, p) for p in parameters if p in measured]
    return pd.concat(cols, axis=1, sort=True)


def station_path(location_id: int):
    return RAW_DIR / f"openaq_{location_id}.csv.gz"


def load_station(location_id: int = REFERENCE_STATION["id"], column: str = "pm25") -> pd.Series:
    df = pd.read_csv(station_path(location_id), parse_dates=["time"], index_col="time")
    return df[column]


def _key_from_dotenv() -> str | None:
    """OPENAQ_API_KEY=… из файла .env в корне проекта (он в .gitignore и не попадает в репозиторий)."""
    path = RAW_DIR.parents[1] / ".env"
    if not path.exists():
        return None
    for line in path.read_text("utf-8-sig").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == "OPENAQ_API_KEY":
            return value.strip().strip("'\"") or None
    return None


def _api(path: str, key: str) -> dict:
    return json.loads(_get(f"{API}/{path}", headers={"X-API-Key": key}))


def api_key() -> str:
    key = os.environ.get("OPENAQ_API_KEY") or _key_from_dotenv()
    if not key:
        raise RuntimeError("Нужен ключ OpenAQ API: переменная OPENAQ_API_KEY или строка в файле .env")
    return key


def parse_days(results: list[dict], min_coverage: float = 75.0) -> pd.Series:
    """Суточные средние API v3 (/sensors/{id}/days) → ряд по местной дате; дни с покрытием < min_coverage% отброшены."""
    rows = {}
    for r in results:
        cov = (r.get("coverage") or {}).get("percentComplete") or 0
        v = r.get("value")
        if v is None or cov < min_coverage or not (0 <= v < 1000):
            continue
        rows[pd.Timestamp(r["period"]["datetimeFrom"]["local"][:10])] = float(v)
    return pd.Series(rows, dtype=float).sort_index()


def location_daily(location_id: int, key: str, parameters: tuple[str, ...] = ("pm25", "relativehumidity")) -> pd.DataFrame:
    """Суточные средние станции по API v3: столбец на каждое вещество из parameters (вся история одним запросом)."""
    loc = _api(f"locations/{location_id}", key)["results"][0]
    cols = {}
    for s in loc.get("sensors", []):
        name = s["parameter"]["name"]
        if name in parameters and name not in cols:
            cols[name] = parse_days(_api(f"sensors/{s['id']}/days?limit=1000", key)["results"])
    return pd.DataFrame(cols)


def find_locations(lat0: float, lon0: float, lat1: float, lon1: float) -> list[dict]:
    """Станции OpenAQ в прямоугольнике (нужен ключ API в OPENAQ_API_KEY)."""
    key = api_key()
    out, page = [], 1
    while True:
        q = urllib.parse.urlencode({"bbox": f"{lon0},{lat0},{lon1},{lat1}", "limit": 1000, "page": page})
        res = json.loads(_get(f"{API}/locations?{q}", headers={"X-API-Key": key}))["results"]
        for r in res:
            out.append({
                "id": r["id"], "name": r.get("name"), "provider": (r.get("provider") or {}).get("name"),
                "reference": bool(r.get("isMonitor")),   # True — эталонный монитор, False — недорогой датчик
                "lat": r["coordinates"]["latitude"], "lon": r["coordinates"]["longitude"],
                "first": (r.get("datetimeFirst") or {}).get("local"), "last": (r.get("datetimeLast") or {}).get("local"),
            })
        if len(res) < 1000:
            return out
        page += 1
