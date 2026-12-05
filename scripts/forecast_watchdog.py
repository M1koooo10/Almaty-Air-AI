"""Сторож свежести прогноза: если прогноз устарел, запускает .github/workflows/forecast.yml.

Зачем: cron в GitHub Actions срабатывает с большими задержками и пропусками. 4–5 декабря 2026 при расписании
«каждые 3 часа» запуски шли через 7–11 ч. Сторож запускается часто (watchdog.yml, а также из бота)
и, если последний прогноз в ветке data старше MAX_AGE_MIN, запускает прогноз через workflow_dispatch.
Это разрешено даже встроенному GITHUB_TOKEN и не требует личных токенов.

Только стандартная библиотека: на раннере не нужно ставить зависимости, задание занимает секунды.

    GITHUB_TOKEN=... GITHUB_REPOSITORY=owner/repo python scripts/forecast_watchdog.py [--dry-run]

Переменные: MAX_AGE_MIN (по умолчанию 200 = 3 ч 20 мин), FORECAST_WORKFLOW (forecast.yml), FORECAST_REF (main).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

API = "https://api.github.com"
DEFAULT_MAX_AGE_MIN = 200


def forecast_age_min(generated_at: str | None, now: datetime) -> float | None:
    """Возраст прогноза в минутах по полю generated_at (ISO со смещением). None — прогноза нет."""
    if not generated_at:
        return None
    try:
        t = datetime.fromisoformat(generated_at)
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return (now - t).total_seconds() / 60


def should_dispatch(age_min: float | None, active_runs: int, max_age_min: float) -> tuple[bool, str]:
    if active_runs > 0:
        return False, f"прогноз уже считается ({active_runs} запуск(а) в работе или в очереди)"
    if age_min is None:
        return True, "свежего прогноза в ветке data нет"
    if age_min > max_age_min:
        return True, f"прогноз устарел: {age_min:.0f} мин > {max_age_min:.0f}"
    return False, f"прогноз свежий: {age_min:.0f} мин"


class GitHub:
    def __init__(self, token: str, repo: str):
        self.token, self.repo = token, repo

    def _req(self, method: str, path: str, body: dict | None = None, accept: str = "application/vnd.github+json"):
        req = urllib.request.Request(f"{API}/repos/{self.repo}{path}", method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.token}", "Accept": accept,
                                              "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "almaty-air-ai-watchdog"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return r.status, raw

    def latest_generated_at(self) -> str | None:
        try:
            _, raw = self._req("GET", "/contents/latest/forecast.json?ref=data", accept="application/vnd.github.raw+json")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        return json.loads(raw).get("generated_at")

    def active_runs(self, workflow: str) -> int:
        n = 0
        for status in ("in_progress", "queued", "waiting", "pending"):
            _, raw = self._req("GET", f"/actions/workflows/{workflow}/runs?status={status}&per_page=1")
            n += json.loads(raw).get("total_count", 0)
        return n

    def dispatch(self, workflow: str, ref: str) -> None:
        status, _ = self._req("POST", f"/actions/workflows/{workflow}/dispatches", {"ref": ref})
        if status != 204:
            raise RuntimeError(f"dispatch: HTTP {status}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Запустить прогноз, если он устарел")
    ap.add_argument("--dry-run", action="store_true", help="только показать решение, ничего не запускать")
    args = ap.parse_args()
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        sys.exit("нужны GITHUB_TOKEN и GITHUB_REPOSITORY")
    max_age = float(os.environ.get("MAX_AGE_MIN") or DEFAULT_MAX_AGE_MIN)
    workflow = os.environ.get("FORECAST_WORKFLOW", "forecast.yml")
    ref = os.environ.get("FORECAST_REF", "main")

    gh = GitHub(token, repo)
    age = forecast_age_min(gh.latest_generated_at(), datetime.now(timezone.utc))
    go, why = should_dispatch(age, gh.active_runs(workflow), max_age)
    print(("ЗАПУСК прогноза: " if go else "Ничего не делаем: ") + why)
    if go and not args.dry_run:
        gh.dispatch(workflow, ref)
        print(f"{workflow} запущен на {ref}")


if __name__ == "__main__":
    main()
