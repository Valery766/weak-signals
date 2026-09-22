"""Нагрузочная проверка стенда без расхода токенов.

Работает по HTTP, поэтому годится и для развёрнутого стенда, и для контейнера,
поднятого рядом. Конвейер на проверяемом сервисе должен быть подменён
заглушкой (`WS_FAKE_QUERY=1`): тогда прогоняются очередь, дедупликация, лимит
по IP, предел времени и коды ответов, но ни один источник и ни один токен
YandexGPT не расходуются.

    python tools/stand_loadtest.py --base-url http://127.0.0.1:8010
    python tools/stand_loadtest.py --base-url http://127.0.0.1:8010 \
        --scenario parallel --experts 5 --json /tmp/loadtest.json

Сценарии (`--scenario all` по умолчанию):

* `parallel` — «пять экспертов одновременно»: N разных запросов с N адресов.
  Смотрим, сколько заданий считается разом, какую позицию в очереди получают
  остальные и растёт ли эта позиция до нуля.
* `burst`    — N запросов подряд с одного адреса: где срабатывает лимит по IP
  и какой текст видит человек.
* `repeat`   — тот же запрос ещё раз: дедупликация обязана вернуть тот же
  `job_id` без нового прогона.
* `overflow` — переполнение очереди: запросы сверх `WS_QUEUE_MAX` должны
  получать 429 с понятным русским объяснением, а не падать.
* `timeout`  — задание, которое заведомо дольше `WS_QUERY_TIMEOUT_S`
  (нужен сервис с `WS_FAKE_QUERY_SECONDS` больше предела времени).

Адрес «эксперта» подставляется заголовком `X-Forwarded-For` — так же, как его
видит API за Caddy и nginx. На публичном стенде заголовок перезаписывает Caddy,
поэтому подмена работает только при обращении к контейнеру API напрямую.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

# Шесть областей ТЗ: на них же прогревается кэш стенда.
QUERIES = [
    "технологии периферийных вычислений (edge)",
    "защита систем искусственного интеллекта от атак",
    "индустриальный искусственный интеллект",
    "инфраструктура для искусственного интеллекта",
    "перспективные технологии в робототехнике",
    "перспективные решения в финтехе",
]


@dataclass
class Reply:
    """Ответ сервиса: код, разобранное тело и сколько заняло обращение."""

    status: int
    data: dict = field(default_factory=dict)
    seconds: float = 0.0
    text: str = ""

    @property
    def detail(self) -> str:
        """Сообщение для человека: FastAPI кладёт его в поле detail."""
        value = self.data.get("detail") if isinstance(self.data, dict) else None
        return str(value) if value else self.text[:200]


class Stand:
    """Минимальный клиент API стенда на стандартной библиотеке."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, body: dict | None = None,
                ip: str | None = None) -> Reply:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if ip:
            headers["X-Forwarded-For"] = ip
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw, status = resp.read().decode("utf-8", "replace"), resp.status
        except urllib.error.HTTPError as exc:          # 4xx/5xx — это тоже результат
            raw, status = exc.read().decode("utf-8", "replace"), exc.code
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return Reply(status=0, seconds=time.time() - t0, text=f"{type(exc).__name__}: {exc}")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {}
        return Reply(status=status, data=parsed if isinstance(parsed, dict) else {},
                     seconds=time.time() - t0, text=raw)

    def submit(self, text: str, ip: str | None = None, top: int = 15,
               force: bool = False, openalex_max: int | None = None,
               deep: bool = False) -> Reply:
        """Поставить запрос в очередь стенда.

        `openalex_max` — потолок кредитов OpenAlex на этот прогон. Сервис его
        только ПОНИЖАЕТ (app._openalex_cap_value), поднять действующий потолок
        через API нельзя; им пользуется ночной прогрев, чтобы не съесть
        суточный бюджет ключа перед рабочим днём жюри.
        """
        body: dict = {"text": text, "top": top, "force": force}
        if openalex_max is not None:
            body["openalex_max"] = int(openalex_max)
        if deep:
            body["deep"] = True           # глубокий поиск (stage2.DEEP_*)
        return self.request("POST", "/api/query", body, ip)

    def job(self, job_id: str, ip: str | None = None) -> Reply:
        return self.request("GET", f"/api/job/{job_id}", None, ip)

    def health(self) -> Reply:
        return self.request("GET", "/api/health")

    def wait(self, job_id: str, limit: float = 180.0, poll: float = 0.5,
             ip: str | None = None) -> tuple[Reply, list[int]]:
        """Дождаться конца задания. Возвращает последний ответ и ряд позиций в очереди."""
        positions: list[int] = []
        deadline = time.time() + limit
        reply = self.job(job_id, ip)
        while time.time() < deadline:
            status = reply.data.get("status")
            if reply.status != 200 or status in ("done", "error"):
                return reply, positions
            position = reply.data.get("queue_position")
            if status == "queued" and isinstance(position, int):
                positions.append(position)
            time.sleep(poll)
            reply = self.job(job_id, ip)
        return reply, positions


def settings(stand: Stand) -> dict:
    """Настройки проверяемого сервиса — чтобы отчёт не врал про чужие значения."""
    reply = stand.health()
    body = reply.data or {}
    out = dict(body.get("настройки") or {})
    jobs = body.get("задания") or {}
    out["лимит_очереди"] = jobs.get("лимит_очереди")     # лежит рядом со счётчиками заданий
    out["заглушка"] = bool((body.get("llm") or {}).get("заглушка"))
    out["статус"] = body.get("status")
    out["версия"] = body.get("версия")
    out["код"] = reply.status
    return out


# --- сценарии --------------------------------------------------------------

def scenario_parallel(stand: Stand, experts: int = 5, wait_s: float = 180.0) -> dict:
    """Пять экспертов нажали «Найти» одновременно."""
    queries = [QUERIES[i % len(QUERIES)] for i in range(experts)]
    results: list[dict] = [{} for _ in range(experts)]
    start = time.time()

    def go(i: int) -> None:
        ip = f"198.51.100.{i + 1}"                 # TEST-NET-2: такие адреса не существуют
        reply = stand.submit(queries[i], ip=ip)
        row = {"эксперт": i + 1, "запрос": queries[i], "адрес": ip, "код": reply.status,
               "позиция_при_постановке": reply.data.get("queue_position"),
               "дедупликация": bool(reply.data.get("deduplicated")),
               "ответ_мс": round(reply.seconds * 1000)}
        job_id = reply.data.get("job_id")
        if reply.status == 200 and job_id:
            final, positions = stand.wait(job_id, limit=wait_s, ip=ip)
            row.update({"job_id": job_id, "итог": final.data.get("status"),
                        "секунд_до_ответа": round(time.time() - start, 1),
                        "позиции_в_очереди": positions,
                        "ошибка": final.data.get("error")})
        else:
            row["итог"] = "отказ"
            row["ошибка"] = reply.detail
        results[i] = row

    threads = [threading.Thread(target=go, args=(i,), name=f"expert-{i}") for i in range(experts)]
    peak = {"в_работе": 0, "в_очереди": 0}
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):      # пока считают — смотрим загрузку
        jobs = (stand.health().data or {}).get("задания") or {}
        peak["в_работе"] = max(peak["в_работе"], int(jobs.get("в_работе") or 0))
        peak["в_очереди"] = max(peak["в_очереди"], int(jobs.get("в_очереди") or 0))
        time.sleep(0.5)
    for t in threads:
        t.join()
    return {"сценарий": "parallel", "экспертов": experts,
            "всего_секунд": round(time.time() - start, 1), "пик": peak, "строки": results}


def scenario_burst(stand: Stand, count: int = 25, ip: str = "198.51.100.77",
                   same_query: bool = False) -> dict:
    """N запросов подряд с одного адреса: лимит по IP и его формулировка."""
    rows = []
    for i in range(count):
        text = QUERIES[0] if same_query else f"{QUERIES[i % len(QUERIES)]} — проверка {i + 1}"
        reply = stand.submit(text, ip=ip)
        rows.append({"№": i + 1, "код": reply.status, "job_id": reply.data.get("job_id"),
                     "дедупликация": bool(reply.data.get("deduplicated")),
                     "сообщение": reply.detail if reply.status != 200 else ""})
    accepted = [r for r in rows if r["код"] == 200]
    refused = [r for r in rows if r["код"] != 200]
    return {"сценарий": "burst", "запросов": count, "адрес": ip, "один_запрос": same_query,
            "принято": len(accepted), "отказов": len(refused),
            "первый_отказ": refused[0]["№"] if refused else None,
            "текст_отказа": refused[0]["сообщение"] if refused else "",
            "дедупликаций": sum(1 for r in rows if r["дедупликация"]), "строки": rows}


def scenario_repeat(stand: Stand, text: str | None = None, ip: str = "198.51.100.88") -> dict:
    """Повтор той же формулировки: тот же job_id, нового прогона нет."""
    text = text or QUERIES[1]
    first = stand.submit(text, ip=ip)
    second = stand.submit(text, ip=ip)
    third = stand.submit(text.upper() + " .", ip=ip)     # регистр и точка не считаются
    forced = stand.submit(text, ip=ip, force=True)       # принудительный пересчёт
    return {"сценарий": "repeat", "запрос": text,
            "первый": {"код": first.status, "job_id": first.data.get("job_id"),
                       "дедупликация": bool(first.data.get("deduplicated"))},
            "повтор": {"код": second.status, "job_id": second.data.get("job_id"),
                       "дедупликация": bool(second.data.get("deduplicated")),
                       "тот_же_job_id": second.data.get("job_id") == first.data.get("job_id")},
            "другой_регистр": {"код": third.status, "job_id": third.data.get("job_id"),
                               "тот_же_job_id": third.data.get("job_id") == first.data.get("job_id")},
            "force": {"код": forced.status, "job_id": forced.data.get("job_id"),
                      "новый_job_id": forced.data.get("job_id") != first.data.get("job_id"),
                      "сообщение": forced.detail if forced.status != 200 else ""}}


def scenario_overflow(stand: Stand, extra: int = 6, wait_s: float = 120.0) -> dict:
    """Переполнение очереди: запросы сверх лимита получают 429, сервис жив."""
    conf = settings(stand)
    limit = int(conf.get("лимит_очереди") or 20)
    workers = int(conf.get("воркеров") or 2)
    total = limit + workers + extra
    rows = []
    for i in range(total):
        # Каждый запрос с нового адреса и с новым текстом: мешает только длина
        # очереди, а не лимит по IP и не дедупликация.
        reply = stand.submit(f"{QUERIES[i % len(QUERIES)]} — поток {i + 1}",
                             ip=f"203.0.113.{(i % 250) + 1}")
        rows.append({"№": i + 1, "код": reply.status, "job_id": reply.data.get("job_id"),
                     "позиция": reply.data.get("queue_position"),
                     "сообщение": reply.detail if reply.status != 200 else ""})
    full = [r for r in rows if r["код"] == 429]
    other = [r for r in rows if r["код"] not in (200, 429)]
    max_position = max([r["позиция"] for r in rows if isinstance(r.get("позиция"), int)] or [0])
    # После отказа сервис обязан остаться живым и разобрать очередь.
    deadline = time.time() + wait_s
    tail = {}
    while time.time() < deadline:
        tail = (stand.health().data or {}).get("задания") or {}
        if not int(tail.get("в_очереди") or 0):
            break
        time.sleep(1.0)
    return {"сценарий": "overflow", "лимит_очереди": limit, "воркеров": workers,
            "поставлено": total, "принято": sum(1 for r in rows if r["код"] == 200),
            "отказов_429": len(full), "иных_кодов": len(other),
            "первый_отказ": full[0]["№"] if full else None,
            "текст_отказа": full[0]["сообщение"] if full else "",
            "максимальная_позиция": max_position,
            "очередь_после": int(tail.get("в_очереди") or 0),
            "здоровье_после": (stand.health().data or {}).get("status"), "строки": rows}


def scenario_timeout(stand: Stand, wait_s: float = 120.0, ip: str = "198.51.100.99") -> dict:
    """Задание дольше предела времени: ошибка с понятным текстом, воркер свободен."""
    conf = settings(stand)
    reply = stand.submit("проверка предела времени выполнения", ip=ip, force=True)
    out = {"сценарий": "timeout", "предел_с": conf.get("таймаут_с"), "код": reply.status}
    job_id = reply.data.get("job_id")
    if reply.status != 200 or not job_id:
        out["ошибка"] = reply.detail
        return out
    final, _ = stand.wait(job_id, limit=wait_s, ip=ip)
    jobs = (stand.health().data or {}).get("задания") or {}
    out.update({"итог": final.data.get("status"), "текст": final.data.get("error"),
                "таймаутов_всего": jobs.get("таймаутов"), "воркеров": jobs.get("воркеров"),
                "здоровье_после": (stand.health().data or {}).get("status")})
    # Задание уложилось в предел — значит, сценарий ничего не проверил. Без этой
    # пометки строка «итог done» в отчёте читается как успешная проверка предела.
    if out["итог"] == "done":
        out["проверено"] = False
        out["почему"] = (f"заглушка короче предела ({out['предел_с']} с) — предел не сработал; "
                         "нужен экземпляр с WS_QUERY_TIMEOUT_S меньше WS_FAKE_QUERY_SECONDS")
    else:
        out["проверено"] = out["итог"] == "error" and bool(out.get("текст"))
    return out


SCENARIOS = {"parallel": scenario_parallel, "burst": scenario_burst, "repeat": scenario_repeat,
             "overflow": scenario_overflow, "timeout": scenario_timeout}


def drain(stand: Stand, limit: float = 180.0) -> dict:
    """Дождаться, пока очередь разберётся: сценарии не должны мешать друг другу."""
    deadline = time.time() + limit
    jobs: dict = {}
    while time.time() < deadline:
        jobs = (stand.health().data or {}).get("задания") or {}
        if not int(jobs.get("в_очереди") or 0) and not int(jobs.get("в_работе") or 0):
            break
        time.sleep(1.0)
    return jobs


# --- отчёт -----------------------------------------------------------------

def render(report: dict) -> str:
    """Человеческий отчёт по-русски: то, что идёт в docs/stand.md."""
    lines = [f"Стенд: {report['адрес']}", f"Версия: {report['настройки'].get('версия')}, "
             f"статус {report['настройки'].get('статус')}, "
             f"заглушка конвейера: {'да' if report['настройки'].get('заглушка') else 'НЕТ'}",
             f"Настройки: воркеров {report['настройки'].get('воркеров')}, "
             f"очередь {report['настройки'].get('лимит_очереди')}, "
             f"таймаут {report['настройки'].get('таймаут_с')} с, "
             f"дедупликация {report['настройки'].get('кэш_результата_мин')} мин, "
             f"лимит с IP {report['настройки'].get('лимит_с_ip')} за "
             f"{report['настройки'].get('окно_лимита_мин')} мин", ""]
    for item in report["сценарии"]:
        name = item["сценарий"]
        if name == "parallel":
            lines.append(f"[параллельно] экспертов {item['экспертов']}, всего "
                         f"{item['всего_секунд']} с, пик: в работе {item['пик']['в_работе']}, "
                         f"в очереди {item['пик']['в_очереди']}")
            for row in item["строки"]:
                lines.append(f"    эксперт {row['эксперт']}: код {row['код']}, позиция "
                             f"{row.get('позиция_при_постановке')}, итог {row.get('итог')}, "
                             f"{row.get('секунд_до_ответа')} с, позиции в очереди "
                             f"{row.get('позиции_в_очереди')}")
        elif name == "burst":
            lines.append(f"[подряд] {item['запросов']} запросов с {item['адрес']}: принято "
                         f"{item['принято']}, отказов {item['отказов']}, первый отказ на "
                         f"{item['первый_отказ']}-м, дедупликаций {item['дедупликаций']}")
            if item["текст_отказа"]:
                lines.append(f"    текст: {item['текст_отказа']}")
        elif name == "repeat":
            lines.append(f"[повтор] тот же job_id: {item['повтор']['тот_же_job_id']}, "
                         f"другой регистр: {item['другой_регистр']['тот_же_job_id']}, "
                         f"force даёт новое задание: {item['force']['новый_job_id']}")
        elif name == "overflow":
            lines.append(f"[переполнение] лимит {item['лимит_очереди']}, поставлено "
                         f"{item['поставлено']}, принято {item['принято']}, отказов 429 "
                         f"{item['отказов_429']} (первый на {item['первый_отказ']}-м), "
                         f"иных кодов {item['иных_кодов']}, максимальная позиция "
                         f"{item['максимальная_позиция']}, после разбора очередь "
                         f"{item['очередь_после']}, здоровье {item['здоровье_после']}")
            if item["текст_отказа"]:
                lines.append(f"    текст: {item['текст_отказа']}")
        elif name == "timeout":
            lines.append(f"[предел времени] {item.get('предел_с')} с → итог {item.get('итог')}, "
                         f"таймаутов всего {item.get('таймаутов_всего')}, воркеров "
                         f"{item.get('воркеров')}, здоровье {item.get('здоровье_после')}")
            if item.get("проверено") is False and item.get("почему"):
                lines.append(f"    ПРЕДЕЛ НЕ ПРОВЕРЕН: {item['почему']}")
            if item.get("текст"):
                lines.append(f"    текст: {item['текст']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="адрес API стенда")
    ap.add_argument("--scenario", default="all",
                    choices=["all", *SCENARIOS], help="какой сценарий прогнать")
    ap.add_argument("--experts", type=int, default=5, help="сколько экспертов в parallel")
    ap.add_argument("--count", type=int, default=25, help="сколько запросов подряд в burst")
    ap.add_argument("--same-query", action="store_true",
                    help="в burst повторять одну формулировку (проверка дедупликации под нагрузкой)")
    ap.add_argument("--ip", default="198.51.100.77", help="адрес «эксперта» для burst")
    ap.add_argument("--wait", type=float, default=180.0, help="предел ожидания задания, с")
    ap.add_argument("--json", help="куда сложить машинный отчёт")
    ap.add_argument("--allow-live", action="store_true",
                    help="разрешить прогон по сервису без заглушки (расходует токены)")
    args = ap.parse_args(argv)

    stand = Stand(args.base_url)
    conf = settings(stand)
    if not conf.get("код"):
        print(f"стенд {args.base_url} не отвечает", file=sys.stderr)
        return 2
    if not conf.get("заглушка") and not args.allow_live:
        print("на сервисе не включена заглушка WS_FAKE_QUERY=1 — проверка расходовала бы "
              "токены и часы. Включите заглушку или запустите с --allow-live.", file=sys.stderr)
        return 3

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    report: dict = {"адрес": args.base_url, "настройки": conf,
                    "начало": time.strftime("%Y-%m-%d %H:%M:%S"), "сценарии": []}
    for name in names:
        if name == "parallel":
            item = scenario_parallel(stand, experts=args.experts, wait_s=args.wait)
        elif name == "burst":
            item = scenario_burst(stand, count=args.count, ip=args.ip,
                                  same_query=args.same_query)
        elif name == "overflow":
            item = scenario_overflow(stand, wait_s=args.wait)
        elif name == "timeout":
            item = scenario_timeout(stand, wait_s=args.wait)
        else:
            item = scenario_repeat(stand)
        report["сценарии"].append(item)
        print(f"== {name}: готово", flush=True)
        drain(stand, limit=args.wait)
    text = render(report)
    print()
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"\nмашинный отчёт: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
