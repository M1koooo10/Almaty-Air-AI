"""Минимальный клиент Telegram Bot API (только стандартная библиотека). Токен не попадает в логи и ошибки."""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class TelegramError(RuntimeError):
    pass


class Telegram:
    def __init__(self, token: str, timeout: int = 30):
        self._base = f"https://api.telegram.org/bot{token}/"
        self.timeout = timeout

    def _call(self, method: str, payload: dict) -> dict:
        req = urllib.request.Request(self._base + method, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except urllib.error.HTTPError as e:  # в тексте ошибки — только код и описание Telegram, без URL с токеном
            try:
                body = json.loads(e.read())
            except ValueError:  # тело ответа — не JSON
                body = {"ok": False, "error_code": e.code, "description": "HTTP error"}
        except urllib.error.URLError as e:
            raise TelegramError(f"{method}: сеть недоступна ({e.reason})") from None
        if not body.get("ok"):
            raise TelegramError(f"{method}: {body.get('error_code')} {body.get('description')}")
        return body["result"]

    def get_updates(self, offset: int) -> list[dict]:
        return self._call("getUpdates", {"offset": offset, "timeout": 0,
                                         "allowed_updates": ["message", "callback_query"]})

    def send(self, chat_id: str, text: str, keyboard: dict | None = None, silent: bool = False) -> bool | None:
        """True — отправлено; False — пользователь заблокировал бота или чат удалён (данные нужно стереть);
        None — временная ошибка (данные не трогаем)."""
        payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML",
                   "disable_web_page_preview": True, "disable_notification": silent}
        if keyboard:
            payload["reply_markup"] = keyboard
        try:
            self._call("sendMessage", payload)
            return True
        except TelegramError as e:
            msg = str(e)
            if " 403 " in msg or "chat not found" in msg:
                return False
            print("sendMessage:", msg)
            return None

    def set_profile(self, lang: str | None, commands: list[tuple[str, str]], description: str, short: str) -> None:
        """Меню команд и описания бота для языка lang (None — для всех остальных языков)."""
        extra = {"language_code": lang} if lang else {}
        self._call("setMyCommands", {"commands": [{"command": c, "description": d} for c, d in commands], **extra})
        self._call("setMyDescription", {"description": description, **extra})
        self._call("setMyShortDescription", {"short_description": short, **extra})

    def answer_callback(self, callback_id: str) -> None:
        try:
            self._call("answerCallbackQuery", {"callback_query_id": callback_id})
        except TelegramError as e:
            print("answerCallbackQuery:", e)
