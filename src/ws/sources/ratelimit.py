"""Ограничитель темпа обращений к источнику — один на процесс.

Зачем отдельный модуль. У GitHub поиск ограничен 30 запросами в минуту на
токен, и лимит этот **общий**: на все потоки, на все объекты коннектора и на
все процессы, которые ходят с тем же токеном. Пока пауза жила внутри объекта
коннектора (`self._last_call` под `self._lock`), она держала только один
объект в одном процессе, а этого мало:

* прогрев кэша (`ws-warmup.timer`) ходит в GitHub своим процессом
  одновременно с запросом жюри — каждый выдерживает свою паузу, вместе
  получается двойной темп и `403`;
* повторы внутри `http.request` паузу не выдерживали вовсе: получив `403`,
  поток спал по `Retry-After` и стучался снова, причём каждый поток
  независимо — как раз в тот момент, когда стучаться нельзя.

В прогоне по энергетике это дало 177 отказов `403` и 1 455 секунд ожидания
в потоках (365 секунд из 460 всего запроса ушли в фазу признаков).

Поэтому ограничитель здесь:

1. **Общий на процесс** — берётся по имени через `limiter()`, поэтому сколько
   бы объектов коннектора ни создали, темп у них один.
2. **Слушает сервер.** Заголовки `x-ratelimit-remaining` и `x-ratelimit-reset`
   говорят, сколько запросов осталось и когда лимит обнулится. Когда остаток
   нулевой, ограничитель закрывается до сброса — и закрывается для ВСЕХ
   потоков сразу, а не для того, кто первым это заметил. Это же лечит и
   соседний процесс: он видит те же заголовки того же общего лимита.
3. **Один на всех и для повторов.** Повтор после отказа проходит через
   `wait()` так же, как первый запрос.

Модуль намеренно не знает ни про GitHub, ни про httpx: ему дают минимальный
интервал и показывают заголовки ответа.
"""

from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("ws.sources.ratelimit")

# Дольше этого не ждём ни при каких заголовках: лучше признать источник
# недоступным и идти дальше, чем держать запрос жюри в ожидании.
MAX_WAIT_S = 75.0


class RateLimiter:
    """Минимальный интервал между запросами плюс уважение к лимиту сервера."""

    def __init__(self, name: str, min_interval: float):
        self.name = name
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last = 0.0
        # До какого момента источник закрыт (лимит исчерпан).
        self._blocked_until = 0.0
        self.waited_s = 0.0        # сколько всего проспали — видно в отчёте
        self.blocks = 0            # сколько раз упирались в исчерпанный лимит

    # --- перед запросом ---------------------------------------------------

    def wait(self) -> None:
        """Дождаться момента, когда можно обратиться к источнику.

        Спит под замком: смысл именно в том, чтобы потоки шли по очереди, а не
        просыпались все разом и стреляли одновременно.
        """
        with self._lock:
            now = time.time()
            until = max(self._last + self.min_interval, self._blocked_until)
            pause = min(until - now, MAX_WAIT_S)
            if pause > 0:
                if self._blocked_until > now:
                    log.info("%s: лимит исчерпан, ждём %.1f с до сброса", self.name, pause)
                time.sleep(pause)
                self.waited_s += pause
            self._last = time.time()

    # --- после ответа -----------------------------------------------------

    def observe(self, headers) -> None:
        """Прочитать в ответе, сколько запросов осталось до сброса лимита.

        Заголовки — единственный честный источник правды про общий лимит:
        в нём учтены и соседние процессы, и прошлые прогоны.
        """
        remaining = _int(headers.get("x-ratelimit-remaining"))
        reset = _int(headers.get("x-ratelimit-reset"))
        if remaining is None or reset is None:
            return
        if remaining <= 0:
            self.block_until(float(reset), f"остаток лимита {remaining}")

    def block_until(self, when: float, reason: str = "") -> None:
        """Закрыть источник до указанного момента (UNIX-время) для всех потоков."""
        with self._lock:
            if when > self._blocked_until:
                self._blocked_until = when
                self.blocks += 1
                wait = max(0.0, when - time.time())
                log.warning("%s: лимит закрыт на %.0f с%s",
                            self.name, wait, f" ({reason})" if reason else "")

    def retry_after(self, headers, default: float = 5.0) -> float:
        """Сколько ждать по заголовкам отказа (`Retry-After` или сброс лимита)."""
        ra = _float(headers.get("retry-after"))
        if ra is not None:
            return min(ra, MAX_WAIT_S)
        reset = _int(headers.get("x-ratelimit-reset"))
        if reset is not None:
            return max(0.0, min(reset - time.time(), MAX_WAIT_S))
        return default

    def snapshot(self) -> dict:
        return {"ожидание_с": round(self.waited_s, 1), "упёрлись_в_лимит": self.blocks,
                "интервал_с": self.min_interval}


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


_LIMITERS: dict[str, RateLimiter] = {}
_LIMITERS_LOCK = threading.Lock()


def limiter(name: str, min_interval: float) -> RateLimiter:
    """Ограничитель по имени — один на процесс.

    Идемпотентно: сколько бы объектов коннектора ни создали, темп у них общий.
    Если интервал попросили больше прежнего, он повышается (осторожность
    побеждает): так переменная `WS_GITHUB_MIN_INTERVAL` из одного места
    замедляет всех.
    """
    with _LIMITERS_LOCK:
        lim = _LIMITERS.get(name)
        if lim is None:
            lim = RateLimiter(name, min_interval)
            _LIMITERS[name] = lim
        elif min_interval > lim.min_interval:
            lim.min_interval = min_interval
        return lim


def reset() -> None:
    """Забыть все ограничители (нужно тестам)."""
    with _LIMITERS_LOCK:
        _LIMITERS.clear()
