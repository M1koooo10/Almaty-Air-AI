"""Уведомления о смоге в Telegram: подписка на район, эпизоды смога, антиспам, тексты на трёх языках.

Модуль не ходит в сеть: Telegram передаётся объектом `api` (см. airai/telegram.py), поэтому вся логика
покрыта тестами с поддельным API. Запуск — scripts/telegram_bot.py (GitHub Actions, .github/workflows/bot.yml).

Как работает
* Пользователь пишет боту /start и выбирает район кнопкой. До выбора района о нём ничего не сохраняется.
* После каждого прогноза бот смотрит на ближайшие ALERT_WINDOW_H часов района. Эпизод смога — часы, где
  вероятность превысить 35.4 мкг/м³ («вредно для чувствительных») не меньше ALERT_P.
* Антиспам: одно уведомление на эпизод. Пока эпизод продолжается (новые часы смога не дальше EPISODE_GAP_H от
  прежних), повторных сообщений нет. Когда риск ушёл — одно сообщение «отбой». Ночью (22:00–08:00) — без звука.

Персональные данные: хранятся только chat_id, район, язык и время последнего уведомления — в зашифрованном
файле (Fernet, ключ в секрете репозитория). /stop удаляет запись полностью.
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timedelta
from pathlib import Path

from . import advice
from .config import DISTRICTS

ALERT_P = 0.5            # порог вероятности смога для уведомления
ALERT_WINDOW_H = 36      # насколько вперёд смотрим
EPISODE_GAP_H = 6        # смог через ≤ 6 ч после прежнего — тот же эпизод
QUIET_HOURS = (22, 8)    # ночью уведомления приходят без звука
LANGS = ("ru", "kk", "en")
DISTRICT_IDS = [d["id"] for d in DISTRICTS]
NAMES = {d["id"]: {"ru": d["name_ru"], "kk": d["name_kk"], "en": d["name_en"]} for d in DISTRICTS}

CAT = {
    "good": {"ru": "хорошо", "kk": "жақсы", "en": "good"},
    "moderate": {"ru": "умеренно", "kk": "қалыпты", "en": "moderate"},
    "usg": {"ru": "вредно для чувствительных", "kk": "сезімталдарға зиянды", "en": "unhealthy for sensitive groups"},
    "unhealthy": {"ru": "вредно", "kk": "зиянды", "en": "unhealthy"},
    "very_unhealthy": {"ru": "очень вредно", "kk": "өте зиянды", "en": "very unhealthy"},
    "hazardous": {"ru": "опасно", "kk": "қауіпті", "en": "hazardous"},
}
LIMITS = [(9.0, "good"), (35.4, "moderate"), (55.4, "usg"), (125.4, "unhealthy"), (225.4, "very_unhealthy")]

WD = {"ru": ["пн", "вт", "ср", "чт", "пт", "сб", "вс"], "kk": ["дс", "сс", "ср", "бс", "жм", "сб", "жс"],
      "en": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]}
MON = {"ru": ["янв", "фев", "мар", "апр", "мая", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"],
       "kk": ["қаң", "ақп", "нау", "сәу", "мам", "мау", "шіл", "там", "қыр", "қаз", "қар", "жел"],
       "en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]}

T = {
    "ru": {
        "welcome": "Привет! Я присылаю предупреждение, когда в вашем районе Алматы ожидается смог — уровень PM2.5 «вредно для чувствительных» и выше. Одно сообщение на эпизод, без спама.\n\nВыберите район:",
        "choose": "Выберите район:",
        "subscribed": "Готово: район <b>{d}</b>. Я напишу, если там ожидается смог.\n\nКоманды: /now — прогноз сейчас, /district — сменить район, /stop — отписаться, /privacy — какие данные хранятся.",
        "alert": "⚠️ <b>{d}: ожидается смог</b>\n\nС {start} уровень PM2.5 может подняться до «{cat}». Пик — около {pm} мкг/м³ ({peak}), вероятность смога до {p}%.\n{best}\nСовет: закрыть окна в часы пика, прогулки и спорт перенести.",
        "best": "Лучшее время на улице в ближайшие сутки: {t} (около {pm} мкг/м³).",
        "clear": "✅ <b>{d}: риск смога снизился.</b> Ближайшие {h} ч вероятность смога ниже {p}%.",
        "now": "<b>{d}</b>\nСейчас: {now} мкг/м³ — {cat_now}.\nМаксимум в ближайшие сутки: {max} мкг/м³ ({tmax}).\nРиск смога в ближайшие {h} ч: до {p}%.\n{best}",
        "stopped": "Вы отписались, ваши данные удалены. Чтобы вернуться — /start.",
        "not_subscribed": "Вы пока не подписаны. Нажмите /start и выберите район.",
        "privacy": "Храню только: id чата, выбранный район, язык и время последнего уведомления — в зашифрованном виде. Больше ничего. /stop удаляет всё.",
        "help": "/now — прогноз для вашего района\n/district — сменить район\n/lang — язык\n/stop — отписаться и удалить данные\n/privacy — какие данные хранятся",
        "lang": "Выберите язык:",
        "lang_set": "Язык: русский.",
        "footer": "\n\n<i>Это прогноз, а не измерение и не медицинский совет.</i> {site}",
        "no_data": "Свежего прогноза пока нет, попробуйте позже.",
    },
    "kk": {
        "welcome": "Сәлем! Алматыдағы ауданыңызда түтін күтілсе — PM2.5 деңгейі «сезімталдарға зиянды» және одан жоғары — ескерту жіберемін. Бір эпизодқа бір хабар, спамсыз.\n\nАуданды таңдаңыз:",
        "choose": "Ауданды таңдаңыз:",
        "subscribed": "Дайын: <b>{d}</b> ауданы. Онда түтін күтілсе, жазамын.\n\nПәрмендер: /now — қазіргі болжам, /district — ауданды ауыстыру, /stop — жазылудан бас тарту, /privacy — қандай деректер сақталады.",
        "alert": "⚠️ <b>{d}: түтін күтіледі</b>\n\n{start} бастап PM2.5 деңгейі «{cat}» дейін көтерілуі мүмкін. Шыңы — шамамен {pm} мкг/м³ ({peak}), түтін ықтималдығы {p}%-ға дейін.\n{best}\nКеңес: шың сағаттарында терезені жабыңыз, серуен мен спортты кейінге қалдырыңыз.",
        "best": "Алдағы тәулікте далаға шығуға ең жақсы уақыт: {t} (шамамен {pm} мкг/м³).",
        "clear": "✅ <b>{d}: түтін қаупі азайды.</b> Алдағы {h} сағатта түтін ықтималдығы {p}%-дан төмен.",
        "now": "<b>{d}</b>\nҚазір: {now} мкг/м³ — {cat_now}.\nАлдағы тәуліктегі ең жоғары: {max} мкг/м³ ({tmax}).\nАлдағы {h} сағаттағы түтін қаупі: {p}%-ға дейін.\n{best}",
        "stopped": "Сіз жазылудан бас тарттыңыз, деректеріңіз жойылды. Қайту үшін — /start.",
        "not_subscribed": "Сіз әлі жазылмағансыз. /start басып, ауданды таңдаңыз.",
        "privacy": "Тек мыналарды сақтаймын: чат id, таңдалған аудан, тіл және соңғы ескерту уақыты — шифрланған түрде. Басқа ештеңе жоқ. /stop бәрін жояды.",
        "help": "/now — ауданыңызға болжам\n/district — ауданды ауыстыру\n/lang — тіл\n/stop — жазылудан бас тарту және деректерді жою\n/privacy — қандай деректер сақталады",
        "lang": "Тілді таңдаңыз:",
        "lang_set": "Тіл: қазақша.",
        "footer": "\n\n<i>Бұл өлшеу емес, болжам және медициналық кеңес емес.</i> {site}",
        "no_data": "Жаңа болжам әзірге жоқ, кейінірек көріңіз.",
    },
    "en": {
        "welcome": "Hi! I send a warning when smog is expected in your Almaty district — PM2.5 at \"unhealthy for sensitive groups\" or worse. One message per episode, no spam.\n\nChoose your district:",
        "choose": "Choose your district:",
        "subscribed": "Done: <b>{d}</b> district. I will write if smog is expected there.\n\nCommands: /now — current forecast, /district — change district, /stop — unsubscribe, /privacy — what data is stored.",
        "alert": "⚠️ <b>{d}: smog expected</b>\n\nFrom {start}, PM2.5 may rise to \"{cat}\". Peak around {pm} µg/m³ ({peak}), smog probability up to {p}%.\n{best}\nTip: keep windows closed during the peak, move walks and sports to cleaner hours.",
        "best": "Best time to be outside in the next 24 hours: {t} (about {pm} µg/m³).",
        "clear": "✅ <b>{d}: smog risk has dropped.</b> Over the next {h} hours the smog probability is below {p}%.",
        "now": "<b>{d}</b>\nNow: {now} µg/m³ — {cat_now}.\nMaximum in the next 24 hours: {max} µg/m³ ({tmax}).\nSmog risk over the next {h} hours: up to {p}%.\n{best}",
        "stopped": "You have unsubscribed and your data has been deleted. To come back — /start.",
        "not_subscribed": "You are not subscribed yet. Press /start and choose a district.",
        "privacy": "I store only: chat id, chosen district, language and the time of the last alert — encrypted. Nothing else. /stop deletes everything.",
        "help": "/now — forecast for your district\n/district — change district\n/lang — language\n/stop — unsubscribe and delete data\n/privacy — what data is stored",
        "lang": "Choose a language:",
        "lang_set": "Language: English.",
        "footer": "\n\n<i>This is a forecast, not a measurement or medical advice.</i> {site}",
        "no_data": "No fresh forecast yet, please try again later.",
    },
}


# Профиль бота: меню команд («/») и описания в Telegram. Ставится один раз; при изменении текстов поднять версию.
PROFILE_VERSION = 1
COMMANDS = {
    "ru": [("now", "прогноз для вашего района"), ("district", "сменить район"), ("lang", "язык"),
           ("stop", "отписаться и удалить данные"), ("privacy", "какие данные хранятся")],
    "kk": [("now", "ауданыңызға болжам"), ("district", "ауданды ауыстыру"), ("lang", "тіл"),
           ("stop", "жазылудан бас тарту, деректерді жою"), ("privacy", "қандай деректер сақталады")],
    "en": [("now", "forecast for your district"), ("district", "change district"), ("lang", "language"),
           ("stop", "unsubscribe and delete data"), ("privacy", "what data is stored")],
}
DESCRIPTION = {  # видно в пустом чате до нажатия «Start» (до 512 символов)
    "ru": "Предупреждаю о смоге в вашем районе Алматы за сутки–полтора: прогноз PM2.5 по 8 районам, "
          "одно сообщение на эпизод и «отбой», когда риск ушёл. Без рекламы; храню только район и язык, зашифрованно.",
    "kk": "Алматыдағы ауданыңызда түтін болатынын бір-бір жарым тәулік бұрын ескертемін: 8 аудан бойынша PM2.5 болжамы, "
          "бір эпизодқа бір хабар және қауіп кеткенде «тоқтату». Жарнамасыз; тек аудан мен тілді шифрлап сақтаймын.",
    "en": "Smog warnings for your Almaty district a day to a day and a half ahead: a PM2.5 forecast for 8 districts, "
          "one message per episode and an all-clear when the risk is gone. No ads; only district and language are stored, encrypted.",
}
SHORT_DESCRIPTION = {  # в профиле бота (до 120 символов)
    "ru": "Прогноз смога (PM2.5) по районам Алматы: предупреждение за сутки–полтора.",
    "kk": "Алматы аудандары бойынша түтін (PM2.5) болжамы: бір-бір жарым тәулік бұрын ескерту.",
    "en": "Smog (PM2.5) forecast for Almaty districts: warnings a day or more ahead.",
}


def setup_profile(state: dict, api) -> bool:
    """Меню команд и описания на трёх языках (русский — и для остальных языков). Один раз на PROFILE_VERSION."""
    if state.get("profile_v") == PROFILE_VERSION:
        return False
    for lang in (*LANGS, None):
        src = lang or "ru"
        api.set_profile(lang, COMMANDS[src], DESCRIPTION[src], SHORT_DESCRIPTION[src])
    state["profile_v"] = PROFILE_VERSION
    return True

# ---------- форматирование ----------

def lang_of(code: str | None) -> str:
    code = (code or "").lower()
    return "kk" if code.startswith("kk") else "en" if code.startswith("en") else "ru"


def category(pm: float) -> str:
    v = int(max(0.0, pm) * 10) / 10
    for hi, name in LIMITS:
        if v <= hi:
            return name
    return "hazardous"


def fmt_time(iso: str, lang: str) -> str:
    t = datetime.fromisoformat(iso)
    return f"{WD[lang][t.weekday()]} {t.day} {MON[lang][t.month - 1]}, {t:%H:%M}"


def _footer(lang: str, site: str | None) -> str:
    return T[lang]["footer"].format(site=html.escape(site) if site else "").rstrip()


# ---------- эпизод смога ----------

def episode(fc: dict, district: str, window_h: int = ALERT_WINDOW_H, p_min: float = ALERT_P) -> dict | None:
    """Ближайший эпизод смога района в окне window_h: часы с p_usg ≥ p_min. None — смога не ожидается."""
    d = next((x for x in fc["districts"] if x["id"] == district), None)
    if d is None or not d.get("p_usg"):
        return None
    times, p, pm = fc["times"][:window_h], d["p_usg"][:window_h], d["pm25"][:window_h]
    hot = [i for i, v in enumerate(p) if v is not None and v >= p_min]
    if not hot:
        return None
    peak = max(hot, key=lambda i: pm[i])
    return {"start": times[hot[0]], "end": times[hot[-1]], "peak_t": times[peak], "peak_pm": pm[peak],
            "p_max": max(p[i] for i in hot)}


def best_window(fc: dict, district: str) -> dict | None:
    """Лучшее время на улице в ближайшие сутки: готовое поле best_walk прогноза, а если его нет —
    та же функция airai.advice.best_window. Возвращает {"from", "to", "pm25"} или None."""
    d = next((x for x in fc["districts"] if x["id"] == district), None)
    if d is None:
        return None
    return d.get("best_walk") or advice.best_window(fc["times"], d["pm25"])


def decide(sub: dict, ep: dict | None) -> str | None:
    """Что отправить подписчику: 'alert', 'clear' или ничего. Меняет sub['alert'] (антиспам)."""
    last = sub.get("alert")
    if ep:
        new = (last is None or last.get("cleared")
               or datetime.fromisoformat(ep["start"]) > datetime.fromisoformat(last["end"]) + timedelta(hours=EPISODE_GAP_H))
        if new:
            sub["alert"] = {"start": ep["start"], "end": ep["end"], "cleared": False}
            return "alert"
        last["end"] = max(last["end"], ep["end"])  # тот же эпизод продолжается — молчим
        return None
    if last and not last.get("cleared"):
        last["cleared"] = True
        return "clear"
    return None


def alert_text(fc: dict, district: str, ep: dict, lang: str, site: str | None = None) -> str:
    t = T[lang]
    b = best_window(fc, district)
    best = t["best"].format(t=fmt_time(b["from"], lang), pm=round(b["pm25"])) if b else ""
    return t["alert"].format(
        d=NAMES[district][lang], start=fmt_time(ep["start"], lang), cat=CAT[category(ep["peak_pm"])][lang],
        pm=round(ep["peak_pm"]), peak=fmt_time(ep["peak_t"], lang), p=round(ep["p_max"] * 100), best=best,
    ) + _footer(lang, site)


def clear_text(district: str, lang: str, site: str | None = None) -> str:
    return T[lang]["clear"].format(d=NAMES[district][lang], h=ALERT_WINDOW_H, p=round(ALERT_P * 100)) + _footer(lang, site)


def now_text(fc: dict, district: str, lang: str, site: str | None = None) -> str:
    t = T[lang]
    d = next(x for x in fc["districts"] if x["id"] == district)
    pm24 = d["pm25"][:24]
    imax = max(range(len(pm24)), key=lambda i: pm24[i])
    p = max(d.get("p_usg", [0])[:ALERT_WINDOW_H] or [0])
    b = best_window(fc, district)
    best = t["best"].format(t=fmt_time(b["from"], lang), pm=round(b["pm25"])) if b else ""
    return t["now"].format(
        d=NAMES[district][lang], now=round(d["now"]["pm25"]), cat_now=CAT[category(d["now"]["pm25"])][lang],
        max=round(pm24[imax]), tmax=fmt_time(fc["times"][imax], lang), h=ALERT_WINDOW_H, p=round(p * 100), best=best,
    ) + _footer(lang, site)


# ---------- клавиатуры ----------

def district_keyboard(lang: str) -> dict:
    btn = [{"text": NAMES[i][lang], "callback_data": f"d:{i}"} for i in DISTRICT_IDS]
    return {"inline_keyboard": [btn[k:k + 2] for k in range(0, len(btn), 2)]}


def lang_keyboard() -> dict:
    return {"inline_keyboard": [[{"text": "Қазақша", "callback_data": "l:kk"}, {"text": "Русский", "callback_data": "l:ru"},
                                 {"text": "English", "callback_data": "l:en"}]]}


# ---------- обработка входящих сообщений ----------

def handle_update(upd: dict, state: dict, api, fc: dict | None, site: str | None = None) -> None:
    """Одно обновление Telegram: команда или нажатие кнопки. state — {'offset', 'subs': {chat_id: {...}}}."""
    subs = state.setdefault("subs", {})

    def subscribe(chat: str, district: str, lang: str) -> None:
        sub = subs.setdefault(chat, {"lang": lang})
        sub["d"] = district
        sub.pop("alert", None)
        text = T[lang]["subscribed"].format(d=NAMES[district][lang])
        if fc:
            ep = episode(fc, district)
            if ep:  # смог уже ожидается — сообщаем сразу и считаем эпизод отправленным
                decide(sub, ep)
                text += "\n\n" + alert_text(fc, district, ep, lang, site)
            else:
                text += "\n\n" + now_text(fc, district, lang, site)
        api.send(chat, text)

    if "callback_query" in upd:
        q = upd["callback_query"]
        chat = str(q["message"]["chat"]["id"])
        lang = subs.get(chat, {}).get("lang") or lang_of(q.get("from", {}).get("language_code"))
        data = q.get("data", "")
        api.answer_callback(q["id"])
        if data.startswith("d:") and data[2:] in NAMES:
            subscribe(chat, data[2:], lang)
        elif data.startswith("l:") and data[2:] in LANGS:
            lang = data[2:]
            if chat in subs:
                subs[chat]["lang"] = lang
            api.send(chat, T[lang]["lang_set"])
        return

    msg = upd.get("message") or {}
    text = (msg.get("text") or "").strip()
    if not text.startswith("/") or "chat" not in msg:
        return
    chat = str(msg["chat"]["id"])
    cmd = text.split()[0].split("@")[0].lower()
    lang = subs.get(chat, {}).get("lang") or lang_of(msg.get("from", {}).get("language_code"))
    args = text.split()[1:]
    if cmd == "/start" and args and args[0] in NAMES:
        # ссылка с сайта t.me/<бот>?start=<район>: человек сам нажал «Start» — подписываем на этот район
        subscribe(chat, args[0], lang)
    elif cmd == "/start":
        if chat in subs and subs[chat].get("d"):
            api.send(chat, T[lang]["subscribed"].format(d=NAMES[subs[chat]["d"]][lang]))
        else:
            api.send(chat, T[lang]["welcome"], keyboard=district_keyboard(lang))
    elif cmd == "/district":
        api.send(chat, T[lang]["choose"], keyboard=district_keyboard(lang))
    elif cmd == "/now":
        if chat not in subs or not subs[chat].get("d"):
            api.send(chat, T[lang]["not_subscribed"])
        elif not fc:
            api.send(chat, T[lang]["no_data"])
        else:
            api.send(chat, now_text(fc, subs[chat]["d"], lang, site))
    elif cmd == "/stop":
        subs.pop(chat, None)
        api.send(chat, T[lang]["stopped"])
    elif cmd == "/privacy":
        api.send(chat, T[lang]["privacy"])
    elif cmd == "/lang":
        api.send(chat, T[lang]["lang"], keyboard=lang_keyboard())
    else:
        api.send(chat, T[lang]["help"])


def quiet_now(now: datetime) -> bool:
    a, b = QUIET_HOURS
    return now.hour >= a or now.hour < b


def notify_all(state: dict, api, fc: dict, now: datetime, site: str | None = None) -> dict:
    """Рассылка по подписчикам после свежего прогноза. Возвращает счётчики для лога (без chat_id)."""
    stats = {"alert": 0, "clear": 0, "removed": 0}
    silent = quiet_now(now)
    for chat, sub in list(state.get("subs", {}).items()):
        if not sub.get("d"):
            continue
        ep = episode(fc, sub["d"])
        what = decide(sub, ep)
        if what is None:
            continue
        lang = sub.get("lang", "ru")
        text = alert_text(fc, sub["d"], ep, lang, site) if what == "alert" else clear_text(sub["d"], lang, site)
        if api.send(chat, text, silent=silent) is False:  # пользователь заблокировал бота — удаляем данные
            state["subs"].pop(chat, None)
            stats["removed"] += 1
            continue
        stats[what] += 1
    return stats


# ---------- зашифрованное хранилище подписчиков ----------

class StateStore:
    """Состояние бота в зашифрованном файле (Fernet: AES-128-CBC + HMAC). Ключ — секрет BOT_STATE_KEY."""

    def __init__(self, path: Path, key: str | bytes):
        from cryptography.fernet import Fernet
        self.path = Path(path)
        self.fernet = Fernet(key)

    def load(self) -> dict:
        if not self.path.exists():
            return {"offset": 0, "subs": {}}
        return json.loads(self.fernet.decrypt(self.path.read_bytes()))

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(self.fernet.encrypt(json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()))
