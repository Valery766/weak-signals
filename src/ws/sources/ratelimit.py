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

## Правка 21.09.2026: сон под замком, бюджет ожидания и отказ ждать

Ревизия 1, п. 3 разобрала три способа, которыми прежний `wait()` мог
заморозить стенд на всю экспертизу:

* **спали `time.sleep(pause)` внутри `with self._lock`.** Замок один на
  процесс, поэтому паузу ждал не только тот, кому она назначена: поток,
  которому очередь подойдёт через две секунды, всё это время не мог даже
  спросить, когда ему идти. Теперь момент старта вычисляется под замком и
  тут же **резервируется** (`self._next = start`), а спит поток уже снаружи.
  Очередь та же — потоки по-прежнему стартуют строго по одному в
  `min_interval`, — но замок держится микросекунды вместо десятков секунд;
* **суммарного предела ожидания не было.** `MAX_WAIT_S = 75` ограничивал
  ОДНО ожидание, а `_request` на 403/429 делал `continue` и шёл в `wait()`
  снова. Полтораста обращений фазы признаков × 75 с = три часа, и это при
  таймауте запроса в 1200 с. Теперь у каждого пользовательского запроса есть
  общий бюджет ожидания (`WS_RATELIMIT_BUDGET_S`, по умолчанию 120 с на
  источник): он кончился — источник для этого запроса молчит;
* **ждали закрытый лимит, даже когда ждать бессмысленно.** GitHub на 403
  называет сброс через час. Ждать его внутри запроса жюри незачем: теперь
  при `blocked_until` дальше `SKIP_AFTER_S` (по умолчанию 150 с) `wait()`
  сразу возвращает False, коннектор отдаёт пустой ряд, а в реестре здоровья
  появляется честная отметка «ограничен» — её видно и в `/api/health`, и в
  отчёте о прогоне.

`wait()` поэтому возвращает **bool**: True — можно идти в сеть, False — в
сеть не идём. Прежний контракт «вернулись из wait() — стучимся» был
источником обоих зависаний.
"""

from __future__ import annotations

import logging
import os
import threading
import time

from . import health, runctx

log = logging.getLogger("ws.sources.ratelimit")

# Дольше этого не ждём ни при каких заголовках: лучше признать источник
# недоступным и идти дальше, чем держать запрос жюри в ожидании.
MAX_WAIT_S = 75.0


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name) or 0)
    except ValueError:
        return default
    return value if value > 0 else default


# Сколько секунд один пользовательский запрос готов суммарно простоять в
# очереди к ОДНОМУ источнику. Фаза признаков и так самая дорогая (медиана
# 262 с из 404 с прогона, замер по шести холодным прогонам 20.09), и ждать
# в ней дольше двух минут одного источника бессмысленно: остальные семь
# ответят и без него, а ряд отсутствующего источника честно помечается
# неизвестным (см. `ws.features`).
def BUDGET_S() -> float:            # noqa: N802 — читается при каждом запросе
    return _env_float("WS_RATELIMIT_BUDGET_S", 120.0)


# Окно процессного счётчика ожидания. Поток, которому прогон не передали,
# бюджет ожидания всё равно тратит — иначе предохранителя у него нет вовсе;
# но раз сбрасывать этот счётчик некому, он прокручивается по окну.
# Привязанные потоки (`runctx.bind`) считают точно на свой запрос, и окно им
# не нужно.
WAIT_WINDOW_S = 300.0


# Закрытый лимит дальше этого — не ждём вовсе. GitHub на 403 называет сброс
# через час; полтора часа ожидания внутри запроса жюри не нужны никому.
def SKIP_AFTER_S() -> float:        # noqa: N802
    return _env_float("WS_RATELIMIT_SKIP_AFTER_S", 150.0)


class RateLimiter:
    """Минимальный интервал между запросами плюс уважение к лимиту сервера."""

    def __init__(self, name: str, min_interval: float, title: str = ""):
        self.name = name
        self.title = title or name
        self.min_interval = min_interval
        self._lock = threading.Lock()
        # Когда фактически ушёл в сеть предыдущий поток. Следующий стартует
        # не раньше, чем через `min_interval` после него.
        self._last_start = 0.0
        # До какого момента источник закрыт (лимит исчерпан).
        self._blocked_until = 0.0
        self.waited_s = 0.0        # сколько всего проспали — видно в отчёте
        self.blocks = 0            # сколько раз упирались в исчерпанный лимит
        self.skipped = 0           # сколько раз решили не ждать вовсе

    # --- перед запросом ---------------------------------------------------

    def wait(self) -> bool:
        """Дождаться своей очереди. False — в сеть идти не нужно.

        Ни одной секунды сна под замком: под замком только арифметика
        «когда можно», сам сон — снаружи. После сна момент проверяется
        заново, поэтому фактические старты по-прежнему разнесены ровно на
        `min_interval` — очередь осталась очередью, а замок больше не держит
        потоки, которым идти уже можно.

        Отказываемся ждать в трёх случаях: лимит закрыт дальше
        `SKIP_AFTER_S`, у запроса кончился общий бюджет ожидания и одно
        ожидание переросло `MAX_WAIT_S`.
        """
        skip_after, budget = SKIP_AFTER_S(), BUDGET_S()
        slept = 0.0
        while True:
            with self._lock:
                now = time.time()
                blocked_for = self._blocked_until - now
                if blocked_for > skip_after:
                    return self._skip(f"лимит источника закрыт ещё на {int(blocked_for)} с — "
                                      f"дольше {int(skip_after)} с в запросе не ждём")
                pause = max(self._last_start + self.min_interval, self._blocked_until) - now
                # Жёсткий дедлайн прогона (`runctx.stop_after`): ожидание,
                # которое закончится за отметкой, не начинаем, и после отметки
                # в очередь не встаём вовсе. Это не «ограничен» и не отказ —
                # источник ни при чём, кончилось время запроса.
                if runctx.stopped(max(pause, 0.0)):
                    self.skipped += 1
                    if runctx.stop_logged_once():
                        log.warning("%s: прогон вышел за жёсткий дедлайн — в очередь к "
                                    "источнику не встаём", self.name)
                    return False
                if pause <= 0:
                    # Очередь подошла: занимаем её и уходим в сеть.
                    self._last_start = now
                    if slept:
                        self.waited_s += slept
                    return True
                if slept + pause > MAX_WAIT_S:
                    return self._skip(f"одно ожидание дольше {int(MAX_WAIT_S)} с "
                                      f"(источник закрыт или очередь слишком длинная)")
                left = budget - runctx.spent(self._wait_key) - slept
                if pause > left:
                    return self._skip(f"бюджет ожидания {int(budget)} с на запрос исчерпан "
                                      f"(очередь просила ещё {pause:.0f} с)")
                if blocked_for > 0:
                    log.info("%s: лимит исчерпан, ждём %.1f с до сброса", self.name, pause)
            # Бюджет списываем ДО сна: соседние потоки должны видеть занятое
            # время сразу, иначе десять потоков разом решат, что бюджет цел.
            runctx.note(self._wait_key, int(round(pause)), window_s=WAIT_WINDOW_S)
            time.sleep(pause)
            slept += pause

    def _skip(self, reason: str) -> bool:
        """Отметить пропуск источника и вернуть False. Зовётся под замком."""
        self.skipped += 1
        health.tracker(self.name, self.title).limited(reason)
        log.warning("%s: %s — источник в этом запросе пропущен", self.name, reason)
        return False

    @property
    def _wait_key(self) -> str:
        return f"ожидание:{self.name}"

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
        """Сколько ждать по заголовкам отказа (`Retry-After` или сброс лимита).

        Верхняя граница НЕ режется: `block_until` должен знать настоящий
        момент сброса, иначе поток раз за разом упирается в «ещё 75 секунд»
        вместо того, чтобы один раз признать источник закрытым на час и
        пропустить его (см. `wait`). Ограничение времени сна живёт в `wait`.
        """
        ra = _float(headers.get("retry-after"))
        if ra is not None:
            return max(ra, 0.0)
        reset = _int(headers.get("x-ratelimit-reset"))
        if reset is not None:
            return max(0.0, reset - time.time())
        return default

    def snapshot(self) -> dict:
        out = {"ожидание_с": round(self.waited_s, 1), "упёрлись_в_лимит": self.blocks,
               "интервал_с": self.min_interval}
        if self.skipped:
            out["пропущено_без_ожидания"] = self.skipped
        blocked_for = self._blocked_until - time.time()
        if blocked_for > 0:
            out["закрыт_ещё_с"] = int(blocked_for)
        return out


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


def limiter(name: str, min_interval: float, title: str = "") -> RateLimiter:
    """Ограничитель по имени — один на процесс.

    Идемпотентно: сколько бы объектов коннектора ни создали, темп у них общий.
    Если интервал попросили больше прежнего, он повышается (осторожность
    побеждает): так переменная `WS_GITHUB_MIN_INTERVAL` из одного места
    замедляет всех.
    """
    with _LIMITERS_LOCK:
        lim = _LIMITERS.get(name)
        if lim is None:
            lim = RateLimiter(name, min_interval, title)
            _LIMITERS[name] = lim
        elif min_interval > lim.min_interval:
            lim.min_interval = min_interval
        return lim


def snapshot() -> dict:
    """Что происходило с очередями источников — для отчёта о прогоне.

    Ревизия 3, §8 п. 3: пропорция «TechCrunch против GitHub» внутри шага
    признаков была выведена арифметикой, а не измерена, потому что наружу
    ничего не выводилось. Теперь выводится.
    """
    with _LIMITERS_LOCK:
        items = list(_LIMITERS.items())
    return {name: lim.snapshot() for name, lim in items
            if lim.waited_s or lim.blocks or lim.skipped}


def reset() -> None:
    """Забыть все ограничители (нужно тестам)."""
    with _LIMITERS_LOCK:
        _LIMITERS.clear()
