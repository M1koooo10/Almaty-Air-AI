"""Кэш прогноза для API по схеме «отдать сразу, обновить в фоне» (stale-while-revalidate).

Раньше расчёт прогноза шёл под общей блокировкой: пока Open-Meteo и AirGradient отвечали (до минут),
все запросы к API ждали, а при сбое источников API отвечал 503. Теперь:

* при старте кэш наполняется сохранённым прогнозом (web/data/forecast.json) — первый запрос мгновенный;
* читатели никогда не ждут сети: получают то, что есть, а устаревший прогноз обновляется в фоне;
* одновременно идёт не больше одного пересчёта (single-flight);
* если источники недоступны, остаётся последний удачный прогноз (или снимок), а ошибка видна в статусе;
  повторная попытка — не чаще RETRY_AFTER, чтобы не долбить упавшие API на каждый запрос.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path


class ForecastCache:
    def __init__(self, fetch: Callable[[], dict], snapshot: Path | None = None,
                 ttl: float = 30 * 60, retry_after: float = 5 * 60, clock: Callable[[], float] = time.time):
        self._fetch = fetch
        self._snapshot = snapshot
        self.ttl, self.retry_after, self._clock = ttl, retry_after, clock
        self._state_lock = threading.Lock()      # короткая: только чтение/запись полей
        self._refresh_lock = threading.Lock()    # single-flight: держится, пока идёт пересчёт
        self.data: dict | None = None
        self.source: str | None = None           # "live" — посчитан сервером, "snapshot" — сохранённый файл
        self.fetched_at = 0.0
        self.last_attempt = -1e18
        self.last_error: str | None = None

    # ---------- наполнение ----------

    def load_snapshot(self) -> bool:
        if not self._snapshot or not Path(self._snapshot).exists():
            return False
        try:
            data = json.loads(Path(self._snapshot).read_text("utf-8"))
        except (OSError, ValueError):
            return False
        with self._state_lock:
            if self.data is None:
                self.data, self.source = data, "snapshot"
        return True

    def refresh(self, wait: bool = False) -> bool:
        """Пересчитать прогноз. wait=False: если пересчёт уже идёт — сразу выйти; True — дождаться его."""
        if not self._refresh_lock.acquire(blocking=wait):
            return False
        try:
            with self._state_lock:
                self.last_attempt = self._clock()
            try:
                data = self._fetch()
            except Exception as e:  # noqa: BLE001 — любой сбой расчёта: остаёмся на прежних данных, ошибка видна в статусе
                with self._state_lock:
                    self.last_error = f"{type(e).__name__}: {e}"[:300]
                return False
            with self._state_lock:
                self.data, self.source = data, "live"
                self.fetched_at = self._clock()
                self.last_error = None
            return True
        finally:
            self._refresh_lock.release()

    def refresh_in_background(self) -> bool:
        if self._refresh_lock.locked():
            return False
        threading.Thread(target=self.refresh, name="forecast-refresh", daemon=True).start()
        return True

    # ---------- чтение ----------

    def _stale(self) -> bool:
        now = self._clock()
        if now - self.last_attempt < self.retry_after and self.last_error:
            return False  # недавно пытались и упали — не повторяем на каждый запрос
        return self.source != "live" or now - self.fetched_at > self.ttl

    def get(self, force: bool = False) -> dict | None:
        """Текущий прогноз без ожидания сети. Ждём только если данных нет совсем или запрошен пересчёт."""
        if force or self.data is None:
            self.refresh(wait=True)
        elif self._stale():
            self.refresh_in_background()
        with self._state_lock:
            return self.data

    def status(self) -> dict:
        with self._state_lock:
            age = None
            if self.source == "live":
                age = round(self._clock() - self.fetched_at)
            elif self.data and self.data.get("generated_at"):
                try:
                    age = round(self._clock() - datetime.fromisoformat(self.data["generated_at"]).timestamp())
                except ValueError:
                    age = None
            return {
                "source": self.source,
                "age_seconds": age,
                "refreshing": self._refresh_lock.locked(),
                "last_error": self.last_error,
            }
