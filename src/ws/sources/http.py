"""Общий сетевой слой для коннекторов: единый User-Agent, таймаут, повторы.

Требования ТЗ к вежливости: таймаут <= 20 с, не больше 3 повторов,
идентифицируемый User-Agent. Отказ источника не должен ронять пайплайн —
поэтому `get_json` возвращает None вместо исключения, а вызывающий код
логирует предупреждение и отдаёт пустой результат.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time

import httpx

from . import runctx

UA = "weak-signals/0.1 (https://digital-projects.tech; valeracerevko766@gmail.com)"

TIMEOUT = 20.0
RETRIES = 3

# Коды, при которых повторять бессмысленно: это не «попробуй позже», а «нам
# тут не рады» либо «такого нет». 403 сюда входит намеренно: раньше по нему
# ждали до 60 с и повторяли трижды — 180 секунд на запрос, который не пройдёт
# никогда, в каждом из источников, ходящих этим путём (TechCrunch, Hugging
# Face, Y Combinator, опрос RSS-лент). А 403 с HTML-заглушкой и капчей у лент
# — рабочий сценарий, он прямо перечислен в `feeds.BROKEN`.
PERMANENT = (401, 403, 404, 410)
# Потолок ожидания между попытками ВНУТРИ запроса жюри. Заголовок сервера
# может просить и минуту, но ждать минуту внутри ответа, ограниченного
# сверху бюджетом конвейера, бессмысленно: лучше отдать частичный результат.
MAX_WAIT_S = float(os.getenv("WS_HTTP_MAX_WAIT_S") or 10)

log = logging.getLogger("ws.sources")

_clients: dict[tuple, httpx.Client] = {}
# Замок вокруг пула. Без него два потока на первом обращении создавали два
# клиента, один перезаписывал другого в словаре, а потерянный не закрывался —
# утечка сокетов на процессе, живущем неделями (ревизия 1, п. 13).
_clients_lock = threading.Lock()


def client(headers: dict | None = None) -> httpx.Client:
    """Переиспользуемый httpx-клиент (keep-alive экономит рукопожатия TLS)."""
    key = tuple(sorted((headers or {}).items()))
    with _clients_lock:
        c = _clients.get(key)
        if c is None or c.is_closed:
            h = {"User-Agent": UA, "Accept": "application/json"}
            h.update(headers or {})
            c = httpx.Client(timeout=TIMEOUT, headers=h, follow_redirects=True)
            _clients[key] = c
        return c


def reset_clients() -> None:
    """Закрыть и забыть все клиенты (нужно тестам)."""
    with _clients_lock:
        for c in _clients.values():
            try:
                c.close()
            except Exception:      # noqa: BLE001
                pass
        _clients.clear()


def _retry_after(resp: httpx.Response) -> float:
    """Сколько ждать по заголовкам сервера (Retry-After / X-RateLimit-Reset)."""
    ra = resp.headers.get("Retry-After")
    if ra:
        try:
            return min(float(ra), 60.0)
        except ValueError:
            pass
    reset = resp.headers.get("X-RateLimit-Reset") or resp.headers.get("x-ratelimit-reset")
    if reset:
        try:
            return max(0.0, min(float(reset) - time.time(), 60.0))
        except ValueError:
            pass
    return 5.0


def request(url: str, params: dict | None = None, headers: dict | None = None,
            retries: int = RETRIES, health=None) -> httpx.Response | None:
    """GET с повторами. Возвращает ответ 2xx либо None (и пишет предупреждение).

    `health` — счётчик источника из `ws.sources.health`; отмечается здесь,
    чтобы отказ был виден в `/api/health` и в отчёте о прогоне, а не только
    в логе контейнера.
    """
    if runctx.stopped():
        # Прогон вышел за жёсткий дедлайн (`runctx.stop_after`): в сеть не
        # идём и отказом источника это не считаем — виновато время, не он.
        if runctx.stop_logged_once():
            log.warning("%s: прогон вышел за жёсткий дедлайн — обращение не делалось",
                        url.split("?")[0])
        return None
    last = ""
    for attempt in range(retries):
        try:
            resp = client(headers).get(url, params=params)
        except Exception as exc:  # noqa: BLE001 — сеть: любой отказ терпим
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code < 300:
            if health is not None:
                health.ok()
            return resp
        last = f"HTTP {resp.status_code}"
        if resp.status_code in PERMANENT:
            log.warning("%s -> %s (постоянный отказ, не повторяем)", url, last)
            break
        if resp.status_code in (429, 500, 502, 503, 504):
            # Джиттер: без него все потоки, поймавшие один и тот же 429,
            # просыпаются одновременно и бьют по источнику снова разом.
            wait = min(_retry_after(resp), MAX_WAIT_S) * (0.75 + random.random() * 0.5)
            log.warning("%s -> %s, ждём %.1f с", url, last, wait)
            time.sleep(wait)
            continue
        break
    if health is not None:
        health.fail(last or "источник не ответил")
    log.warning("не удалось получить %s: %s", url, last)
    return None


def cache_set(cache, key: str, value) -> None:
    """Запись в DiskCache, устойчивая к тому, что каталог кэша снесли извне.

    Кэш лежит в ~/Library/Caches — его чистит и система, и соседние скрипты,
    поэтому каталог может исчезнуть между вызовами.
    """
    for attempt in (0, 1):
        try:
            cache.set(key, value)
            return
        except FileNotFoundError:
            if attempt == 0:
                cache.dir.mkdir(parents=True, exist_ok=True)
                continue
        except OSError as exc:
            log.warning("не записали кэш %s: %s", key, exc)
            return


def get_json(url: str, params: dict | None = None, headers: dict | None = None,
             retries: int = RETRIES, health=None):
    """GET + разбор JSON. None при любом отказе."""
    resp = request(url, params=params, headers=headers, retries=retries, health=health)
    if resp is None:
        return None
    try:
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        # Ответ пришёл, но он не данные — для потребителя это такой же отказ.
        if health is not None:
            health.fail(f"не разобрали ответ: {exc}")
        log.warning("не разобрали JSON из %s: %s", url, exc)
        return None
