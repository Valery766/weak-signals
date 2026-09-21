"""Страж бюджетов стенда: раз в час смотрит, на что ещё хватает денег.

Повод. В ночь на 21.09.2026 прогоны выбрали весь бюджет OpenAlex — и дневной
лимит ключа (10 000 кредитов), и предоплату в 10 $, — а узнали мы об этом из
отказов источника, то есть когда чинить было уже поздно. На экспертизе
30.09–14.10 стенд работает без нас две недели, и правило простое: **жюри не
должно узнавать об исчерпании бюджета из пустой выдачи**. Значит, кто-то
обязан смотреть на остатки регулярно и говорить о них словами.

Что делает один запуск:

1. спрашивает `/api/health` стенда — там же, где смотрит жюри, тем же путём;
2. если задан ключ OpenAlex, спрашивает остаток бюджета у самого OpenAlex
   (один самый дешёвый вызов, 1 кредит из 10 000 в сутки): `/api/health`
   знает только то, что видел конвейер, а после перезапуска контейнера он не
   видел ничего;
3. складывает из этого вердикты — по одному на источник, понятным текстом,
   с ответом «что делать»;
4. пишет в лог стенда `/srv/ws-data/budget.log` то, что изменилось, плюс
   отметку «проверка идёт» раз в несколько часов, чтобы пустой лог не
   означал «страж умер»;
5. кладёт машинную сводку в `/srv/ws-data/budget-last.json`.

Запуск (на самой ВМ, по таймеру `ws-budget.timer`):

    python3 tools/stand_budget.py --base-url https://signals.digital-projects.tech

Коды выхода: 0 — все бюджеты живы; 1 — есть деградация (для systemd это
`failed`, и её видно в `systemctl list-timers` и `journalctl -u ws-budget`);
2 — стенд не ответил вовсе.

Сети в автотестах нет: разбор ответа и вердикты — чистые функции, они
проверяются на готовых телах ответа (`tests/test_stand_budget.py`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stand_warmup import Journal  # noqa: E402  (тот же лог с обрезкой, что у прогрева)
from stand_loadtest import Stand  # noqa: E402

OPENALEX_URL = "https://api.openalex.org/works"
# Тариф OpenAlex: дневной лимит бесплатного ключа — 10 000 кредитов на $1,00
# (help.openalex.org/access/example-costs), то есть кредит стоит $0,0001.
CREDIT_USD = 1.0 / 10_000
DAY_CREDITS = 10_000
# Ниже этого остатка бюджета ключа хватит примерно на один запрос жюри
# (замер 20.09.2026: одна область — около 1 000 кредитов), поэтому это уже
# повод сказать о расходе вслух, не дожидаясь нуля.
LOW_CREDITS = 1_000

# Уровни вердикта, от лучшего к худшему: по ним считается код выхода.
OK, WARN, ALARM = "норма", "внимание", "ТРЕВОГА"
RANK = {OK: 0, WARN: 1, ALARM: 2}


def now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def human_time(seconds: float | None) -> str:
    """Секунды до сброса — в «22 ч 24 мин», а не в 80647."""
    if seconds is None:
        return "срок сброса источник не назвал"
    seconds = int(seconds)
    if seconds <= 0:
        return "сброс вот-вот"
    hours, minutes = divmod(seconds // 60, 60)
    return f"{hours} ч {minutes} мин" if hours else f"{minutes} мин"


def credits_of(usd: float | None) -> int | None:
    return None if usd is None else int(round(usd / CREDIT_USD))


def _num(value) -> float | None:
    try:
        out = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return out if out == out else None


# --- прямой вопрос к OpenAlex ---------------------------------------------

def probe_openalex(api_key: str, mailto: str = "", timeout: float = 20.0) -> dict:
    """Спросить у OpenAlex остаток бюджета ключа. Один вызов, 1 кредит.

    Остаток приходит в заголовках `x-ratelimit-*-usd` любого ответа, в том
    числе отказа 429, — поэтому и отказ здесь не ошибка, а ответ по существу.
    Ключ в лог не попадает никогда: наружу отдаются только цифры.
    """
    params = [("per_page", "1"), ("select", "id")]
    if mailto:
        params.append(("mailto", mailto))
    if api_key:
        params.append(("api_key", api_key))
    url = OPENALEX_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "weak-signals-budget/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            headers, code = response.headers, response.status
    except urllib.error.HTTPError as exc:            # 429 «денег нет» — тоже ответ
        headers, code = exc.headers, exc.code
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"код": 0, "ошибка": f"{type(exc).__name__}: {exc}"}
    return read_openalex_headers(headers, code)


def read_openalex_headers(headers, code: int) -> dict:
    """Заголовки ответа OpenAlex → остаток бюджета в кредитах и долларах."""
    def header(name: str) -> float | None:
        try:
            return _num(headers.get(name))
        except Exception:  # noqa: BLE001 — заголовков может не быть вовсе
            return None

    out: dict = {"код": code}
    remaining = header("x-ratelimit-remaining-usd")
    if remaining is not None:
        out["остаток_долларов"] = round(remaining, 4)
        out["остаток_кредитов"] = credits_of(remaining)
    limit = header("x-ratelimit-limit-usd")
    if limit is not None:
        out["лимит_долларов"] = round(limit, 4)
        out["лимит_кредитов"] = credits_of(limit)
    prepaid = header("x-ratelimit-prepaid-remaining-usd")
    if prepaid is not None:
        out["предоплата_долларов"] = round(prepaid, 4)
    reset = header("x-ratelimit-reset")
    if reset is not None:
        out["сброс_через_с"] = int(reset)
    return out


# --- вердикты --------------------------------------------------------------

def _verdict(source: str, level: str, code: str, text: str) -> dict:
    return {"источник": source, "уровень": level, "код": code, "текст": text}


def openalex_verdict(body: dict, probe: dict | None = None) -> dict:
    """Что сейчас с бюджетом OpenAlex — одной строкой для оператора.

    Два свидетеля, и они дополняют друг друга. `/api/health` знает, как
    источник вёл себя в работе (отказал, ушёл в анонимный пул), но после
    перезапуска контейнера не знает ничего. Прямой вопрос к OpenAlex знает
    остаток всегда, но не знает, чем это обернулось для выдачи. Поэтому
    сначала смотрим на отказ в работе, потом на остаток.

    Отдельная осторожность с тем, ЧЕЙ это остаток. У ключа и у анонимного
    пула бюджеты разные (10 000 кредитов в сутки против 1 000), и сказать
    «остаток 543 из 10 000», когда 543 — это остаток пула, значит соврать
    оператору ровно в ту сторону, в которую врать нельзя.
    """
    section = ((body.get("источники") or {}).get("openalex") or {})
    spend = (((body.get("расход") or {}).get("источники") or {}).get("openalex") or {})
    budget = spend.get("бюджет") or {}
    remaining = None
    if probe and probe.get("остаток_кредитов") is not None:
        remaining = int(probe["остаток_кредитов"])
    elif budget.get("остаток_кредитов") is not None:
        remaining = int(budget["остаток_кредитов"])
    limit = int((probe or {}).get("лимит_кредитов")
                or budget.get("лимит_кредитов") or DAY_CREDITS)
    # Достаточно одного свидетеля: раздел «источники» и сводка расхода читают
    # один и тот же клиент, и если хоть один говорит «пул» — значит пул.
    anon = "анонимный пул" in {budget.get("режим"), section.get("режим")}
    чей = "анонимного пула" if anon else "ключа"
    reset = (probe or {}).get("сброс_через_с", budget.get("сброс_через_с"))
    prepaid = (probe or {}).get("предоплата_долларов", budget.get("предоплата_долларов"))
    потрачено = spend.get("кредитов")
    хвост = (f" С запуска стенда потрачено кредитов: {потрачено}."
             if isinstance(потрачено, int) and потрачено else "")
    делать = ("Что делать: пополнить ключ или дождаться сброса; до тех пор выдача идёт"
              " по прогретому кэшу и анонимному пулу — docs/stand.md, «Бюджеты источников»")
    остаток = "0" if remaining is None else str(remaining)

    if section.get("доступен") is False:
        # Остаток здесь не называем: источник отказал, и число из последнего
        # ответа могло относиться к другому пулу — сказать «исчерпан, остаток
        # 8130» значит запутать того, кто читает лог ночью.
        чем = ("кончились оба бюджета — и ключа (10 000 кредитов в сутки), и анонимного "
               "пула (1 000 в сутки)" if anon
               else "исчерпан бюджет ключа — 10 000 кредитов в сутки")
        return _verdict("openalex", ALARM, "openalex_исчерпан",
                        f"OpenAlex недоступен: {чем}, сброс через {human_time(reset)}. "
                        f"Научные признаки — публикации OpenAlex и препринты arXiv — "
                        f"сейчас не считаются.{хвост} {делать}")
    if anon or section.get("деградация"):
        сколько = (f", остаток {остаток} из {limit} кредитов" if remaining is not None else "")
        return _verdict("openalex", WARN, "openalex_анонимный_пул",
                        f"OpenAlex работает на анонимном пуле: бюджет ключа кончился, у пула "
                        f"свой — 1 000 кредитов в сутки против 10 000 у ключа{сколько}. Это "
                        f"режим доживания, до сброса {human_time(reset)}.{хвост} {делать}")
    if remaining is not None and remaining <= 0 and prepaid and float(prepaid) > 0:
        # Дневной лимит выбран, но ключ живёт на предоплате: OpenAlex отвечает 200
        # и списывает с неё. Тревога здесь была бы ложной — жюри увидело бы
        # «останется без научных признаков» при исправно работающем источнике.
        кредитов = int(float(prepaid) * 10_000)
        уровень = WARN if float(prepaid) < 1.0 else OK
        return _verdict("openalex", уровень, "openalex_предоплата",
                        f"OpenAlex: дневной лимит {чей} выбран, работает предоплата — "
                        f"${prepaid} ≈ {кредитов} кредитов (≈ {кредитов // 1500} холодных "
                        f"запросов), сброс дневного лимита через {human_time(reset)}.{хвост}"
                        + (" Предоплата на исходе — пополнить ключ." if уровень == WARN else ""))
    if remaining is not None and remaining <= 0:
        return _verdict("openalex", ALARM, "openalex_остаток_ноль",
                        f"OpenAlex: остаток бюджета {чей} — 0 кредитов, сброс через "
                        f"{human_time(reset)}. Следующий запрос жюри останется без научных "
                        f"признаков.{хвост} {делать}")
    if remaining is not None and remaining < LOW_CREDITS:
        запас = f", предоплата ${prepaid}" if prepaid else ""
        return _verdict("openalex", WARN, "openalex_остаток_мал",
                        f"OpenAlex: осталось {remaining} кредитов из {limit} у {чей}{запас} — "
                        f"это примерно один запрос жюри. Сброс через {human_time(reset)}."
                        f"{хвост} {делать}")
    if remaining is None:
        return _verdict("openalex", WARN, "openalex_остаток_неизвестен",
                        "OpenAlex не сообщил остаток бюджета: с запуска стенда к нему не было "
                        "ни одного обращения, а прямой вопрос не задан (нет OPENALEX_API_KEY "
                        "в окружении стража). Запас неизвестен — проверьте вручную")
    return _verdict("openalex", OK, "openalex_норма",
                    f"OpenAlex: остаток {remaining} из {limit} кредитов у {чей}, сброс через "
                    f"{human_time(reset)}.{хвост}")


def gnews_verdict(body: dict) -> dict:
    """Google News: бан адреса — это тревога, единичные отказы — нет."""
    section = ((body.get("источники") or {}).get("gnews") or {})
    if not section:
        return _verdict("gnews", OK, "gnews_молчит",
                        "Google News: с запуска стенда обращений не было — судить не о чем")
    причина = section.get("причина") or "источник не отвечает"
    if section.get("доступен") is False:
        бан = "закрыл доступ" in причина or "Sorry" in причина
        текст = ("Google News в бане: адрес ВМ закрыт за автоматические запросы. "
                 if бан else f"Google News недоступен: {причина}. ")
        return _verdict("gnews", ALARM, "gnews_бан" if бан else "gnews_отказал",
                        текст + "Новости берутся из прогретого кэша и остальных лент "
                        "(Яндекс.Поиск, RSS, венчурная пресса). Что делать: ничего не "
                        "перезапускать — адрес остывает сам; если бан держится больше суток, "
                        "docs/SOURCES.md, «Запасной путь: собрать новости с чистого адреса»")
    доля = section.get("доля_отказов") or 0
    if доля > 0.2:
        return _verdict("gnews", WARN, "gnews_через_раз",
                        f"Google News отвечает через раз: отказов {section.get('отказов')} из "
                        f"{section.get('обращений')} обращений ({причина}). Пока это не бан, "
                        f"но к нему идёт — трогать адрес не нужно")
    return _verdict("gnews", OK, "gnews_норма",
                    f"Google News: обращений {section.get('обращений')}, отказов "
                    f"{section.get('отказов')}")


def yandex_verdict(body: dict) -> dict:
    """Яндекс.Поиск: единственный источник, за который платим рублями."""
    spend = (((body.get("расход") or {}).get("источники") or {}).get("yandex") or {})
    if not spend:
        return _verdict("yandex", OK, "yandex_молчит",
                        "Яндекс.Поиск: с запуска стенда обращений не было")
    бюджет = spend.get("бюджет") or {}
    if бюджет.get("включён") is False:
        return _verdict("yandex", WARN, "yandex_выключен",
                        "Яндекс.Поиск выключен: нет YC_API_KEY или YC_FOLDER_ID — русские "
                        "страницы в выдачу не попадают. Что делать: проверить .env на ВМ")
    return _verdict("yandex", OK, "yandex_норма",
                    f"Яндекс.Поиск: обращений {spend.get('обращений')}, потрачено "
                    f"{spend.get('рублей')} ₽ (по {бюджет.get('на_запрос')} обращений на запрос)")


def verdicts(body: dict, probe: dict | None = None) -> list[dict]:
    """Все вердикты по телу `/api/health` и (если был) прямому вопросу к OpenAlex."""
    out = [openalex_verdict(body, probe), gnews_verdict(body), yandex_verdict(body)]
    if probe and probe.get("код") == 0:
        out.append(_verdict("openalex", WARN, "openalex_недоступен_напрямую",
                            f"Прямой вопрос к OpenAlex не прошёл ({probe.get('ошибка')}): "
                            f"остаток бюджета известен только со слов стенда"))
    return out


def worst(rows: list[dict]) -> str:
    return max((r["уровень"] for r in rows), key=lambda level: RANK.get(level, 0), default=OK)


def exit_code(level: str) -> int:
    return 0 if level == OK else 1


# --- состояние между запусками --------------------------------------------

def load_state(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(path: Path | None, state: dict) -> None:
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        print(f"не удалось записать состояние {path}: {exc}", file=sys.stderr)


def changed(rows: list[dict], previous: dict) -> list[dict]:
    """Вердикты, которых в прошлый раз не было (или они были другими).

    Иначе лог за две недели превратится в 336 одинаковых строк, и настоящая
    перемена в нём потеряется.
    """
    return [r for r in rows if previous.get(r["источник"]) != r["код"]]


# --- запуск ----------------------------------------------------------------

def check(stand: Stand, journal: Journal, state_path: Path | None,
          api_key: str = "", mailto: str = "", beat_hours: float = 6.0) -> dict:
    """Одна проверка: спросить стенд, спросить OpenAlex, рассказать о переменах."""
    health = stand.health()
    if health.status != 200 and not health.data:
        journal.say(f"{ALARM} стенд не ответил: {stand.base}/api/health → "
                    f"{health.status or 'нет связи'} ({health.text[:120]}). "
                    f"Бюджеты проверить не по чему — смотреть docs/stand.md, "
                    f"«Что делать, если стенд повёл себя странно»")
        return {"проверено": now(), "стенд": stand.base, "код_здоровья": health.status,
                "итог": ALARM, "вердикты": [], "выход": 2}

    probe = probe_openalex(api_key, mailto) if api_key else None
    rows = verdicts(health.data, probe)
    level = worst(rows)

    previous = load_state(state_path)
    news = changed(rows, previous.get("коды") or {})
    beat = time.time() - float(previous.get("последняя_отметка") or 0) >= beat_hours * 3600
    for row in news:
        journal.say(f"{row['уровень']} {row['текст']}")
    if beat and not news:
        # Пустой лог не должен означать «страж умер»: раз в несколько часов
        # говорим, что проверка идёт, и повторяем главные цифры. Когда всё в
        # норме, повторяем именно их — по ним видно скорость расхода.
        плохие = [r["текст"] for r in rows if r["уровень"] != OK]
        journal.say(f"проверка идёт, итог «{level}»: "
                    + "; ".join(плохие or [r["текст"] for r in rows]))
    save_state(state_path, {"коды": {r["источник"]: r["код"] for r in rows},
                            "итог": level,
                            "последняя_отметка": time.time() if (beat or news)
                            else float(previous.get("последняя_отметка") or 0)})
    return {"проверено": now(), "стенд": stand.base, "версия": health.data.get("версия"),
            "код_здоровья": health.status, "итог": level, "вердикты": rows,
            "опрос_openalex": probe, "расход": health.data.get("расход"),
            "выход": exit_code(level)}


def main(argv: list[str] | None = None) -> int:
    import os

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="https://signals.digital-projects.tech")
    ap.add_argument("--log", default="/srv/ws-data/budget.log", help="лог стенда для вердиктов")
    ap.add_argument("--summary", default="/srv/ws-data/budget-last.json",
                    help="машинная сводка последней проверки")
    ap.add_argument("--state", default="/srv/ws-data/budget.state",
                    help="что уже было сказано — чтобы не повторяться каждый час")
    ap.add_argument("--beat-hours", type=float, default=6.0,
                    help="как часто отмечаться в логе, даже когда ничего не изменилось")
    ap.add_argument("--no-probe", action="store_true",
                    help="не спрашивать остаток у самого OpenAlex (экономит 1 кредит)")
    ap.add_argument("--every", type=float, default=0.0,
                    help="повторять проверку каждые N секунд (без systemd-таймера)")
    args = ap.parse_args(argv)

    journal = Journal(args.log)
    stand = Stand(args.base_url, timeout=40.0)
    api_key = "" if args.no_probe else (os.getenv("OPENALEX_API_KEY") or "")
    mailto = os.getenv("OPENALEX_MAILTO") or ""
    state = Path(args.state) if args.state else None

    while True:
        summary = check(stand, journal, state, api_key=api_key, mailto=mailto,
                        beat_hours=args.beat_hours)
        if args.summary:
            try:
                Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
                Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
            except OSError as exc:
                journal.say(f"не удалось записать сводку {args.summary}: {exc}")
        if args.every <= 0:
            return int(summary["выход"])
        time.sleep(args.every)


if __name__ == "__main__":
    raise SystemExit(main())
