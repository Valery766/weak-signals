"""Общий сетевой слой коннекторов: вежливый User-Agent, таймаут, повторы.

Правила одинаковы для всех источников (arXiv, Crossref, EPO, Wikipedia):
таймаут не больше 20 с, до трёх повторов с растущей паузой, отказ источника
не роняет пайплайн — вызывающий получает None и предупреждение в лог.

## Keep-alive (правка 21.09.2026, ревизия 1, п. 13)

Раньше здесь стояли модульные `httpx.get` и `httpx.post`. Каждый такой вызов
создаёт клиент, устанавливает соединение, делает рукопожатие TLS и закрывает
всё обратно. Этим слоем ходят arXiv, Crossref, EPO, Wikipedia, аналитические
отчёты и венчурная пресса — на холодном запросе это сотни лишних рукопожатий
по 200–400 мс с адреса дата-центра.

Команда уже разбирала ровно этот случай на Google News (`gnews.py`,
«новое соединение на каждый запрос — 14 удачных из 30, keep-alive — 28 из
30») и починила его там, а здесь оставила. Теперь и здесь один общий клиент
на процесс: соединения переиспользуются, а заголовки и таймаут по-прежнему
задаются на КАЖДЫЙ запрос — поэтому перебор User-Agent у arXiv работает как
работал.
"""

from __future__ import annotations

import logging
import threading
import time

import httpx

from . import runctx

# Контакт в User-Agent обязателен: Wikimedia без него отдаёт 403,
# Crossref переводит в polite pool, EPO и arXiv считают запросы по нему.
USER_AGENT = "weak-signals/0.1 (https://digital-projects.tech; valeracerevko766@gmail.com)"

# Запасной UA: arXiv за Cloudflare иногда режет «не-браузерные» строки (429),
# контакт при этом сохраняем — это не маскировка, а вежливый компромисс.
BROWSER_UA = ("Mozilla/5.0 (compatible; weak-signals/0.1; "
              "+https://digital-projects.tech; valeracerevko766@gmail.com)")

TIMEOUT = 20.0
RETRIES = 3
PAUSE = 2.0

RETRY_CODES = (408, 429, 500, 502, 503, 504)

# Общий клиент на процесс. Заголовки и таймаут идут на запрос, поэтому
# клиенту не нужно знать ни про UA, ни про источник.
_client_lock = threading.Lock()
_client: httpx.Client | None = None


def client() -> httpx.Client:
    """Общий httpx-клиент с keep-alive. Потокобезопасно и идемпотентно."""
    global _client
    with _client_lock:
        if _client is None or _client.is_closed:
            _client = httpx.Client(timeout=TIMEOUT, follow_redirects=True)
        return _client


def reset_client() -> None:
    """Закрыть общий клиент (нужно тестам и после долгого простоя)."""
    global _client
    with _client_lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:      # noqa: BLE001 — закрытие не обязано удаваться
                pass
        _client = None


# Прогон вышел за жёсткий дедлайн (`runctx.stop_after`): в сеть не ходим.
# Это не отказ источника — реестр здоровья не трогаем, в лог пишем одной
# строкой на прогон, а не по строке на каждое непошедшее обращение.
STOP_REASON = "прогон вышел за жёсткий дедлайн — обращение к источнику не делалось"


def refused_by_deadline(url: str, log: logging.Logger | None = None) -> bool:
    """True — прогон остановлен по времени, обращение делать не нужно."""
    if not runctx.stopped():
        return False
    if runctx.stop_logged_once():
        (log or logging.getLogger(__name__)).warning("%s: %s", url.split("?")[0], STOP_REASON)
    return True


def get(url: str, params: dict | None = None, *,
        headers: dict | None = None,
        timeout: float = TIMEOUT,
        retries: int = RETRIES,
        pause: float = PAUSE,
        user_agents: tuple[str, ...] = (USER_AGENT,),
        health=None,
        log: logging.Logger | None = None) -> httpx.Response | None:
    """GET с повторами. Возвращает ответ 200 либо None (с предупреждением).

    `user_agents` — список строк UA: первая попытка идёт с первой строкой,
    следующие перебирают остальные (нужно для arXiv).

    `health` — счётчик источника из `ws.sources.health`. Отмечаем здесь, а не
    у каждого коннектора по отдельности: половина источников (arXiv, Crossref,
    EPO, Википедия, отчёты) в реестр не писала вовсе, поэтому их отказы не
    были видны ни в `/api/health`, ни в `stats["источники"]` — `snapshot()`
    пропускает источник без единого обращения. Для ТЗ это прямая потеря:
    «как вы видите, что источник упал» по половине источников оставалось
    без ответа.
    """
    log = log or logging.getLogger(__name__)
    if refused_by_deadline(url, log):
        return None
    last = ""
    for attempt in range(retries):
        ua = user_agents[min(attempt, len(user_agents) - 1)]
        h = {"User-Agent": ua, "Accept-Encoding": "gzip"}
        if headers:
            h.update(headers)
        try:
            r = client().get(url, params=params, headers=h, timeout=timeout)
            if r.status_code == 200:
                if health is not None:
                    health.ok()
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code not in RETRY_CODES:
                break
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries - 1:
            time.sleep(pause * (attempt + 1))
    if health is not None:
        health.fail(last or "источник не ответил")
    log.warning("%s не ответил (%s)", url, last)
    return None


def post(url: str, data: dict, *,
         headers: dict | None = None,
         timeout: float = TIMEOUT,
         retries: int = RETRIES,
         pause: float = PAUSE,
         health=None,
         log: logging.Logger | None = None) -> httpx.Response | None:
    """POST с теми же правилами (нужен для длинных SPARQL-запросов EPO)."""
    log = log or logging.getLogger(__name__)
    if refused_by_deadline(url, log):
        return None
    last = ""
    for attempt in range(retries):
        h = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
        if headers:
            h.update(headers)
        try:
            r = client().post(url, data=data, headers=h, timeout=timeout)
            if r.status_code == 200:
                if health is not None:
                    health.ok()
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code not in RETRY_CODES:
                break
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries - 1:
            time.sleep(pause * (attempt + 1))
    if health is not None:
        health.fail(last or "источник не ответил")
    log.warning("%s не ответил (%s)", url, last)
    return None
