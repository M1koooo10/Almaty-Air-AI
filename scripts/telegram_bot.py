"""Telegram-бот уведомлений о смоге (airai/notify.py). Сервер не нужен: бот запускается по расписанию в GitHub Actions.

    python scripts/telegram_bot.py keygen
        новый ключ шифрования → добавить в секрет репозитория BOT_STATE_KEY
    python scripts/telegram_bot.py run --state data/bot/state.enc --forecast web/data/forecast.json
        ответить на накопившиеся команды и, если прогноз свежий, разослать уведомления.
        Нужны переменные окружения TELEGRAM_BOT_TOKEN и BOT_STATE_KEY; SITE_URL — ссылка в сообщениях.
    python scripts/telegram_bot.py preview [--forecast web/data/forecast.json] [--lang ru]
        показать, что получил бы подписчик каждого района, без Telegram и без ключей.

В лог пишутся только счётчики — никаких chat_id.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from airai import notify
from airai.config import TIMEZONE, WEB_DIR

MAX_FORECAST_AGE_H = 12  # по устаревшему прогнозу уведомления не рассылаем
MAX_UPDATE_BATCHES = 20


def load_forecast(path: Path) -> dict | None:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def forecast_age_h(fc: dict, now: datetime) -> float:
    return (now - datetime.fromisoformat(fc["generated_at"])).total_seconds() / 3600


def cmd_keygen(_args) -> None:
    from cryptography.fernet import Fernet
    print(Fernet.generate_key().decode())


def cmd_run(args) -> None:
    token, key = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("BOT_STATE_KEY")
    if not token or not key:
        print("TELEGRAM_BOT_TOKEN или BOT_STATE_KEY не заданы — бот пропущен.")
        return
    from airai.telegram import Telegram
    api = Telegram(token)
    store = notify.StateStore(Path(args.state), key)
    state = store.load()
    # шифр Fernet каждый раз даёт новые байты, поэтому пишем файл, только если состояние реально изменилось —
    # иначе бот коммитил бы в ветку data каждые 30 минут
    saved = json.dumps(state, sort_keys=True)

    def save_if_changed() -> None:
        nonlocal saved
        now_json = json.dumps(state, sort_keys=True)
        if now_json != saved:
            store.save(state)
            saved = now_json
    site = os.environ.get("SITE_URL") or None
    fc = load_forecast(Path(args.forecast))
    now = datetime.now(ZoneInfo(TIMEZONE))

    try:
        if notify.setup_profile(state, api):
            print("profile: меню команд и описания обновлены")
    except Exception as e:  # noqa: BLE001 — без меню бот всё равно работает; повторим в следующий запуск
        print("profile error:", type(e).__name__, e)

    handled = 0
    for _ in range(MAX_UPDATE_BATCHES):
        updates = api.get_updates(state.get("offset", 0))
        if not updates:
            break
        for upd in updates:
            try:
                notify.handle_update(upd, state, api, fc, site)
                handled += 1
            except Exception as e:  # noqa: BLE001 — одно кривое сообщение не должно ломать бота для всех
                print("update error:", type(e).__name__, e)
            state["offset"] = upd["update_id"] + 1
        save_if_changed()  # после каждой пачки: offset не даст обработать команды дважды

    stats = {}
    if fc and forecast_age_h(fc, now) <= MAX_FORECAST_AGE_H and state.get("last_issue") != fc["issue_time"]:
        stats = notify.notify_all(state, api, fc, now, site)
        state["last_issue"] = fc["issue_time"]
    save_if_changed()
    print(f"updates: {handled}, subscribers: {len(state.get('subs', {}))}, sent: {stats or 'нет нового прогноза'}")


def cmd_preview(args) -> None:
    fc = load_forecast(Path(args.forecast))
    if not fc:
        sys.exit(f"нет прогноза: {args.forecast}")
    site = os.environ.get("SITE_URL") or None
    for d in notify.DISTRICT_IDS:
        ep = notify.episode(fc, d)
        text = notify.alert_text(fc, d, ep, args.lang, site) if ep else notify.now_text(fc, d, args.lang, site)
        print(f"===== {d}: {'УВЕДОМЛЕНИЕ' if ep else 'без уведомления (/now)'} =====\n{text}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keygen").set_defaults(func=cmd_keygen)
    r = sub.add_parser("run")
    r.add_argument("--state", required=True)
    r.add_argument("--forecast", default=str(WEB_DIR / "data" / "forecast.json"))
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("preview")
    p.add_argument("--forecast", default=str(WEB_DIR / "data" / "forecast.json"))
    p.add_argument("--lang", default="ru", choices=notify.LANGS)
    p.set_defaults(func=cmd_preview)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
