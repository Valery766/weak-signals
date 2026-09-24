"""Счётчики источников «на пользовательский запрос»: прогон вместо глобала.

## Что было сломано

Потолки Google News (30 обращений), OpenAlex (1500 кредитов) и Яндекс.Поиска
(40 обращений) названы «на пользовательский запрос», а считались модульными
глобалами на весь процесс. `parse_query` в начале каждого запроса звал
`reset_*`, и тот **обнулял счётчик соседа на середине его работы**: при
`WS_QUERY_WORKERS=2` (а на стенде именно 2) запрос B открывал запросу A
бюджет заново, и вдвоём они тратили вдвое больше потолка. Ровно та защита,
ради которой счётчик заведён, переставала работать именно под нагрузкой —
см. ревизию 1, п. 5 и ревизию 3, §4.

У Яндекс.Поиска было зеркальное: `reset()` определён, но его **никто не
звал**, поэтому первый вопрос жюри выбирал 40 обращений, а следующие
15 минут оставались без единственного источника русских веб-страниц.

## Что здесь сделано

Счётчик живёт в **контексте прогона** (`contextvars`), а не в модуле:

    runctx.begin("разбор запроса")     # новый прогон в этом потоке
    runctx.take("gnews", 1, run_limit=30, cap=30)   # занять обращение

Каждый пользовательский запрос получает свой объект `Run`, и обнулить его
может только он сам. Сосед физически не достаёт до чужого счётчика.

## Честная оговорка про потоки

`contextvars` НЕ наследуются рабочими потоками `ThreadPoolExecutor` — поток
пула стартует с пустым контекстом. Поэтому у прогона есть две границы:

1. **Привязанные потоки.** Поток, которому прогон передали явно
   (`runctx.bind(fn)` при отправке задачи в пул), считает точно — свой
   счётчик, свой потолок. Так сделан пул признаков (`ws.features`) и пул
   венчурной прессы. Соседним агентам достаточно обернуть задачи своих
   пулов: `ex.map(runctx.bind(fn), items)` — больше ничего не нужно.

2. **Непривязанные потоки.** Пока какой-то пул не обёрнут, его потоки
   считают в общий процессный счётчик. Чтобы сосед и там не мог выдать
   живому запросу лишнего, процессный счётчик **никогда не обнуляется
   сбросом** — вместо этого сброс выдаёт разрешение:

       выдано = max(выдано, израсходовано) + потолок

   Итог: N запросов за окно тратят суммарно не больше `N × потолок`, и
   обнуление счётчика соседом больше невозможно. Один запрос ведёт себя
   ровно как раньше (выдано = потолок), поэтому ни поведение, ни тесты
   одиночного прогона не меняются.

Окно (`window_s`) осталось прежним предохранителем: коннекторы живут одним
экземпляром на процесс, и без окна источник замолчал бы навсегда у того, кто
зовёт его мимо разбора запроса (прогрев кэша, офлайновые скрипты).
"""

from __future__ import annotations

import contextvars
import threading
import time
from typing import Callable


class Run:
    """Один пользовательский запрос: свои счётчики источников.

    Объект намеренно глупый — только числа и замок. Правила потолков знают
    сами источники (у каждого своя цена вызова и свой смысл окна).
    """

    __slots__ = ("name", "started", "_lock", "_spent", "_opened", "_reserved", "_granted", "depth")

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self._spent: dict[str, int] = {}
        self.depth = 1.0                # множитель бюджетов прогона (глубокий поиск)
        # Какие бюджеты этот прогон уже открывал: по ним видно, что пришёл
        # СЛЕДУЮЩИЙ запрос того же потока (см. `reset`).
        self._opened: set[str] = set()
        # Сколько этот прогон уже внёс в процессное разрешение по каждому
        # ключу (`reset` — потолок источника). Нужно `take`: глубокий прогон
        # объявляет потолок ×2 ПОСЛЕ разбора запроса, то есть после `reset`,
        # и без доплаты процессный счётчик держал бы его на одинарном потолке.
        self._granted: dict[str, int] = {}
        # Сколько обращений источника отложено под поздний шаг прогона: ранние
        # шаги (сбор, вторая волна) не вправе выбрать потолок целиком, если
        # позже он ещё понадобится (см. `reserve`).
        self._reserved: dict[str, int] = {}

    def spent(self, key: str) -> int:
        with self._lock:
            return self._spent.get(key, 0)

    def add(self, key: str, cost: int) -> int:
        with self._lock:
            value = self._spent.get(key, 0) + max(int(cost), 0)
            self._spent[key] = value
            return value

    def clear(self, key: str) -> None:
        with self._lock:
            self._spent[key] = 0

    def snapshot(self) -> dict[str, int]:
        """Что потратил ЭТОТ запрос — для отчёта о прогоне."""
        with self._lock:
            return dict(self._spent)

    def __repr__(self) -> str:      # pragma: no cover — только для отладки
        return f"<Run {self.name or '—'} {self.snapshot()}>"


_CURRENT: contextvars.ContextVar[Run | None] = contextvars.ContextVar("ws_run", default=None)


# --- прогон ----------------------------------------------------------------

def begin(name: str = "") -> Run:
    """Начать новый прогон в этом потоке и вернуть его."""
    run = Run(name)
    _CURRENT.set(run)
    return run


def current_run() -> Run | None:
    """Прогон этого потока или None, если поток прогону не принадлежит."""
    return _CURRENT.get()


def adopt(run: Run | None) -> None:
    """Привязать к текущему потоку чужой прогон (так работает `bind`)."""
    _CURRENT.set(run)


def bind(fn: Callable) -> Callable:
    """Обёртка задачи для пула: перенести прогон вызывающего в поток-исполнитель.

    `ThreadPoolExecutor` контекст не наследует, поэтому без обёртки задача
    считала бы расход в общий процессный счётчик, а не в счётчик своего
    запроса. Применение: `ex.map(runctx.bind(self.one), keys)`.
    """
    run = _CURRENT.get()
    if run is None:
        return fn

    def wrapped(*args, **kwargs):
        if _CURRENT.get() is None:
            _CURRENT.set(run)
        return fn(*args, **kwargs)

    return wrapped


# --- что нужно открыть заново на каждый пользовательский запрос ------------
#
# Зачем механизм. Разбор запроса (`llm.parse_query`) открывает заново бюджеты
# новостной ленты и OpenAlex — это две строки, написанные до того, как у
# Яндекс.Поиска появился свой потолок. В итоге его `reset()` не звал никто
# (ревизия 3, §4): первый вопрос жюри выбирал 40 оплачиваемых обращений, и
# следующие четверть часа русских веб-страниц не было вовсе.
#
# Чинить это дописыванием третьей строки в разбор запроса неправильно:
# завтра появится четвёртый источник с потолком, и забудут снова. Поэтому
# источник САМ подписывается на начало запроса, а началом запроса считается
# первый `reset` в потоке.
_ON_START: list[Callable[[], None]] = []
_STARTING = threading.local()


def on_request_start(fn: Callable[[], None]) -> None:
    """Подписать источник на начало пользовательского запроса. Идемпотентно."""
    if fn not in _ON_START:
        _ON_START.append(fn)


def _fire_start() -> None:
    """Позвать подписчиков ровно один раз на запрос, без рекурсии."""
    if getattr(_STARTING, "busy", False):
        return
    _STARTING.busy = True
    try:
        for fn in list(_ON_START):
            try:
                fn()
            except Exception:        # noqa: BLE001 — счётчик не роняет запрос
                pass
    finally:
        _STARTING.busy = False


def reset_all() -> None:
    """Забыть прогон и все процессные бюджеты (нужно тестам)."""
    _CURRENT.set(None)
    with _BUDGETS_LOCK:
        _BUDGETS.clear()


# --- процессный предохранитель --------------------------------------------

class _Budget:
    """Расход источника за окно по всему процессу плюс сумма выданных разрешений."""

    __slots__ = ("key", "spent", "granted", "window_start", "window_s", "logged")

    def __init__(self, key: str) -> None:
        self.key = key
        self.spent = 0
        self.granted = 0
        self.window_start = 0.0
        # Длина окна запоминается при первом обращении: её знает источник,
        # а читатели (`spent`, `granted`) окно только прокручивают. None —
        # окно ещё не назвали, значит и прокручивать нечего. Ноль — это
        # ЗАДАННОЕ окно нулевой длины: «открывать заново на каждом вызове»
        # (так тесты проверяют, что окно вообще работает).
        self.window_s: float | None = None
        self.logged = False


_BUDGETS: dict[str, _Budget] = {}
_BUDGETS_LOCK = threading.Lock()


def _budget(key: str) -> _Budget:
    with _BUDGETS_LOCK:
        b = _BUDGETS.get(key)
        if b is None:
            b = _Budget(key)
            _BUDGETS[key] = b
        return b


def _roll(b: _Budget, window_s: float | None = None) -> bool:
    """Окно вышло — считаем с нуля. Зовётся под `_BUDGETS_LOCK`.

    True — окно ПРОЦЕССНОГО счётчика прокрутилось. Счётчик прогона при этом
    не обнуляется: окно — предохранитель для тех, кто `reset` не зовёт вовсе
    (прогрев кэша, офлайновые скрипты), а потолок «на пользовательский запрос»
    обязан держаться весь запрос, сколько бы он ни шёл. Раньше прокрутка
    обнуляла и счётчик прогона — и запрос длиннее окна получал второй полный
    потолок: холодный прогрев шести областей 21.09.2026 занял 1 088 с при
    окне 900 с, то есть на 901-й секунде открывались заново и тридцать
    обращений к Google News, и сорок оплаченных к Яндекс.Поиску. Счётчик
    прогона обнуляет только `reset`, то есть начало следующего запроса.
    """
    if window_s is not None:
        b.window_s = float(window_s)
    if (b.window_start and b.window_s is not None
            and time.monotonic() - b.window_start > b.window_s):
        b.spent, b.granted, b.window_start, b.logged = 0, 0, 0.0, False
        return True
    return False


def reset(key: str, cap: int, window_s: float | None = None, name: str = "") -> Run:
    """Открыть бюджет источника заново на новый пользовательский запрос.

    Делает ровно две вещи: даёт этому потоку чистый прогон и выдаёт
    процессному счётчику ещё одно разрешение размером в потолок. Счётчик
    соседа при этом не трогается — в этом вся правка.
    """
    run = _CURRENT.get()
    if run is None or key in run._opened:
        # Прогона нет — начался первый запрос этого потока. Ключ уже
        # открывали — значит, начался СЛЕДУЮЩИЙ запрос того же потока
        # (так ходят офлайновые скрипты и автотесты).
        run = begin(name or key)
        run._opened.add(key)
        _fire_start()
    else:
        run._opened.add(key)
    run.clear(key)
    with run._lock:
        run._granted[key] = max(int(cap), 0)
    b = _budget(key)
    with _BUDGETS_LOCK:
        _roll(b, window_s)
        b.granted = max(b.granted, b.spent) + max(int(cap), 0)
        b.logged = False
    return run


def reserve(key: str, cost: int) -> None:
    """Отложить часть потолка источника под поздний шаг ЭТОГО прогона.

    Пока резерв стоит, `take` считает потолок прогона на `cost` меньше; шаг,
    ради которого резерв сделан, снимает его (`reserve(key, 0)`) и получает
    отложенное. Без прогона ничего не делает: офлайновым скриптам и тестам
    резерв не нужен.
    """
    run = _CURRENT.get()
    if run is not None:
        with run._lock:
            run._reserved[key] = max(int(cost), 0)


def set_depth(value: float) -> None:
    """Глубина ЭТОГО прогона: во сколько раз больше документов, кандидатов и
    времени ему положено. Без прогона ничего не делает."""
    run = _CURRENT.get()
    if run is not None:
        run.depth = max(float(value), 1.0)


def depth() -> float:
    """Множитель бюджетов текущего прогона; 1.0 без прогона и в обычном режиме."""
    run = _CURRENT.get()
    return run.depth if run is not None else 1.0


def reserved(key: str) -> int:
    """Сколько обращений источника отложено в текущем прогоне (0 без прогона)."""
    run = _CURRENT.get()
    if run is None:
        return 0
    with run._lock:
        return run._reserved.get(key, 0)


def take(key: str, cost: int, run_limit: int, cap: int,
         window_s: float | None = None) -> bool:
    """Занять расход под один вызов. False — потолок выбран, в сеть не идём.

    `run_limit` — потолок этого прогона (у шага может быть свой подбюджет,
    меньше общего). `cap` — общий потолок источника на запрос: из него
    складывается процессное разрешение для потоков без прогона.

    Потолок прогона бывает больше того, что его `reset` внёс в процессное
    разрешение: глубокий поиск ставит глубину ПОСЛЕ разбора запроса
    (`stage2.run_query` → `runctx.set_depth`), а сбросы источников идут внутри
    разбора. Яндекс.Поиск на глубоком прогоне объявляет `cap` = 40 × 2, а
    внесено было 40 — и процессный счётчик молча держал прогон на одинарном
    потолке: в финальных прогонах стенда 23.09.2026 каждый глубокий запрос
    сделал ровно 40 обращений вместо 80 (`расход.израсходовано_в_окне`).
    Поэтому разница между объявленным потолком и внесённым доплачивается в
    процессное разрешение здесь — один раз на прогон и ключ. Правило «N
    запросов за окно тратят не больше суммы своих потолков» сохраняется.
    """
    cost = max(int(cost), 0)
    cap = max(int(cap), 0)
    run = _CURRENT.get()
    b = _budget(key)
    with _BUDGETS_LOCK:
        # Прокрутка окна обнуляет ПРОЦЕССНЫЙ счётчик, но не счётчик прогона:
        # иначе запрос длиннее окна получал бы второй полный потолок (см.
        # `_roll`). Свой счётчик прогону обнуляет только `reset`.
        _roll(b, window_s)
        if not b.granted:
            # Никто не звал `reset` (прогрев кэша, офлайновый скрипт): в окне
            # действует ровно один потолок.
            b.granted = cap
            if run is not None:
                with run._lock:
                    run._granted[key] = cap
        elif run is not None:
            with run._lock:
                given = run._granted.get(key, 0)
                if given and cap > given:
                    b.granted += cap - given
                    run._granted[key] = cap
        if run is not None and run.spent(key) + cost > max(int(run_limit), 0):
            return False
        if b.spent + cost > b.granted:
            return False
        if not b.window_start:
            b.window_start = time.monotonic()
        b.spent += cost
    if run is not None:
        run.add(key, cost)
    return True


def note(key: str, cost: int, window_s: float | None = None) -> None:
    """Записать расход, не спрашивая разрешения (там, где отказать нельзя)."""
    cost = max(int(cost), 0)
    run = _CURRENT.get()
    b = _budget(key)
    with _BUDGETS_LOCK:
        _roll(b, window_s)
        if not b.window_start:
            b.window_start = time.monotonic()
        b.spent += cost
        b.granted = max(b.granted, b.spent)
    if run is not None:
        run.add(key, cost)


def spent(key: str) -> int:
    """Израсходовано в окне: своим прогоном, если он есть, иначе всем процессом.

    Так один и тот же вызов отвечает и конвейеру («сколько потратил ЭТОТ
    запрос»), и сводке расхода стенда, которая спрашивает из потока HTTP,
    прогону не принадлежащего («сколько ушло всего»).
    """
    run = _CURRENT.get()
    if run is not None:
        return run.spent(key)
    return process_spent(key)


def process_spent(key: str) -> int:
    """Израсходовано в окне всеми прогонами процесса."""
    b = _budget(key)
    with _BUDGETS_LOCK:
        _roll(b)
        return b.spent


def granted(key: str) -> int:
    """Сколько разрешено в окне (потолок × число открытых прогонов)."""
    b = _budget(key)
    with _BUDGETS_LOCK:
        _roll(b)
        return b.granted


def mark_logged(key: str) -> bool:
    """True ровно один раз на окно — чтобы не писать одно и то же в лог сотню раз."""
    b = _budget(key)
    with _BUDGETS_LOCK:
        if b.logged:
            return False
        b.logged = True
        return True


# --- суточный предохранитель ------------------------------------------------
#
# Зачем он отдельно от потолков «на запрос». Потолок на запрос ограничивает
# ОДИН вопрос жюри, а денег стоит поток вопросов: при двух воркерах и медиане
# 400 секунд стенд успевает 432 запроса в сутки, то есть до 8 500 ₽ платного
# веб-поиска и около 100 $ OpenAlex — остаток гранта сгорает за неполный
# рабочий день, а дальше списания идут с карты. Одного зациклившегося
# клиента для этого достаточно: разные тексты запросов дедупликация не
# склеивает.
#
# Потолки намеренно ВЫШЕ наблюдаемого дневного расхода экспертизы (по журналу
# день из двадцати запросов — это около 800 обращений Яндекса и 30 000
# кредитов OpenAlex): это предохранитель от зацикливания, а не режим экономии.
# Исчерпание — не авария: источник отмечается «ограничен» и отвечает из кэша,
# ровно как при исчерпании потолка на запрос.
#
# Счётчик живёт в памяти процесса и обнуляется при перезапуске контейнера —
# это честное ограничение: накопительного учёта на диске у стенда нет.
DAY_WINDOW_S = 24 * 3600


def day_take(key: str, cost: int, cap: int) -> bool:
    """Занять расход из СУТОЧНОГО потолка источника. False — потолок выбран.

    Ноль или минус в `cap` снимает потолок (так ходят офлайновые скрипты).
    """
    if cap <= 0:
        return True
    cost = max(int(cost), 0)
    b = _budget(f"сутки:{key}")
    with _BUDGETS_LOCK:
        _roll(b, DAY_WINDOW_S)
        if not b.granted:
            b.granted = int(cap)
        if b.spent + cost > b.granted:
            return False
        if not b.window_start:
            b.window_start = time.monotonic()
        b.spent += cost
    return True


def day_spent(key: str) -> int:
    """Сколько источник израсходовал за текущие сутки процесса."""
    return process_spent(f"сутки:{key}")
