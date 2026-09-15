"""Общий сетевой слой коннекторов: вежливый User-Agent, таймаут, повторы.

Правила одинаковы для всех источников (arXiv, Crossref, EPO, Wikipedia):
таймаут не больше 20 с, до трёх повторов с растущей паузой, отказ источника
не роняет пайплайн — вызывающий получает None и предупреждение в лог.
"""

from __future__ import annotations

import logging
import time

import httpx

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


def get(url: str, params: dict | None = None, *,
        headers: dict | None = None,
        timeout: float = TIMEOUT,
        retries: int = RETRIES,
        pause: float = PAUSE,
        user_agents: tuple[str, ...] = (USER_AGENT,),
        log: logging.Logger | None = None) -> httpx.Response | None:
    """GET с повторами. Возвращает ответ 200 либо None (с предупреждением).

    `user_agents` — список строк UA: первая попытка идёт с первой строкой,
    следующие перебирают остальные (нужно для arXiv).
    """
    log = log or logging.getLogger(__name__)
    last = ""
    for attempt in range(retries):
        ua = user_agents[min(attempt, len(user_agents) - 1)]
        h = {"User-Agent": ua, "Accept-Encoding": "gzip"}
        if headers:
            h.update(headers)
        try:
            r = httpx.get(url, params=params, headers=h, timeout=timeout,
                          follow_redirects=True)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code not in RETRY_CODES:
                break
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries - 1:
            time.sleep(pause * (attempt + 1))
    log.warning("%s не ответил (%s)", url, last)
    return None


def post(url: str, data: dict, *,
         headers: dict | None = None,
         timeout: float = TIMEOUT,
         retries: int = RETRIES,
         pause: float = PAUSE,
         log: logging.Logger | None = None) -> httpx.Response | None:
    """POST с теми же правилами (нужен для длинных SPARQL-запросов EPO)."""
    log = log or logging.getLogger(__name__)
    last = ""
    for attempt in range(retries):
        h = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
        if headers:
            h.update(headers)
        try:
            r = httpx.post(url, data=data, headers=h, timeout=timeout,
                           follow_redirects=True)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code not in RETRY_CODES:
                break
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries - 1:
            time.sleep(pause * (attempt + 1))
    log.warning("%s не ответил (%s)", url, last)
    return None
