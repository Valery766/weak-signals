"""Реестр состояния источников: кто отвечает, кто отказал и почему.

Зачем это нужно. Отказ источника пайплайн не роняет — коннектор пишет
предупреждение в `logging` и возвращает пустой список. Для одного запроса это
правильно, но на стенде получалось так: 20.09.2026 Google News отказывал
примерно в половине обращений, в логах контейнера за час накопилось 1 130
предупреждений, а снаружи сервис выглядел здоровым — `/api/health` знал
только про OpenAlex, и в выдаче не было ни следа того, что главный поставщик
новостей молчал. Жюри на экспертизе увидело бы обеднённый результат и не
узнало бы, почему он такой.

Поэтому коннектор теперь не только пишет в лог, но и отмечается здесь:
`tracker("gnews", "Google News").ok()` на успехе и `.fail(причина)` на отказе.
Реестр считает попытки и отказы, помнит последнюю причину и решает, в каком
источник состоянии:

* `ok`       — отказов подряд нет;
* `частично` — отказы были, но источник отвечает (деградация, не авария);
* `отказал`  — подряд `fail_threshold` отказов и ни одного успеха после них,
               либо коннектор объявил аварию сам через `.down(причина)`.

`down` нужен для отказов, которые видны с первого ответа и относятся ко всему
источнику, а не к запросу: страница «Sorry» у Google News означает, что адрес
закрыт целиком. После неё коннектор уходит в паузу и в сеть не ходит, новых
отказов не набирается — и без прямого объявления источник снаружи выглядел бы
«частично работающим» после единственного отказа.

Состояние читают `/api/health` (раздел «источники») и отчёт о прогоне, чтобы
про недоступность источника было видно снаружи, а не только в логах.

Реестр живёт в памяти процесса и считает «за время жизни процесса»: на стенде
это ровно то, что нужно (контейнер api живёт неделями, счётчики копятся с его
старта). Счётчики можно обнулить `reset()` — этим пользуются тесты.

Потокобезопасно: у API стенда пул воркеров, источники зовут из нескольких
потоков сразу.
"""

from __future__ import annotations

import threading
import time

# Сколько отказов подряд считаем аварией источника, а не единичной неудачей.
# Пять — это заметно больше, чем даёт случайный сбой сети на повторах внутри
# коннектора, и заметно меньше, чем длина обычного прогона (сотни обращений).
FAIL_THRESHOLD = 5


class SourceHealth:
    """Счётчики и состояние одного источника."""

    def __init__(self, key: str, title: str = "", fail_threshold: int = FAIL_THRESHOLD):
        self.key = key
        self.title = title or key
        self.fail_threshold = fail_threshold
        self.attempts = 0            # обращений в сеть (попадания в кэш не в счёт)
        self.failures = 0            # из них неудачных
        self.stale_answers = 0       # сколько раз ответили из просроченного кэша
        self.skipped_by_limit = 0    # обращений не сделано: исчерпан бюджет на запрос
        self.limit_reason = ""       # чем именно ограничен источник
        self.streak = 0              # отказов подряд прямо сейчас
        self.worst_streak = 0
        self.last_error = ""         # причина последнего отказа
        self.last_ok_at: float | None = None
        self.last_fail_at: float | None = None
        # Причина, объявленная источником напрямую (см. `down`), а не набранная
        # серией отказов.
        self.forced_reason = ""
        self._lock = threading.Lock()

    # --- события от коннектора -------------------------------------------

    def ok(self) -> None:
        """Источник ответил: серия отказов прервана, объявленная авария снята."""
        with self._lock:
            self.attempts += 1
            self.streak = 0
            self.forced_reason = ""
            self.last_ok_at = time.time()

    def fail(self, reason: str) -> None:
        """Источник не ответил. `reason` — короткая причина на русском."""
        with self._lock:
            self.attempts += 1
            self.failures += 1
            self.streak += 1
            self.worst_streak = max(self.worst_streak, self.streak)
            self.last_error = reason
            self.last_fail_at = time.time()

    def down(self, reason: str) -> None:
        """Источник сам знает, что недоступен, — не дожидаясь серии отказов.

        Нужно для отказов, которые видны с первого ответа и относятся не к
        запросу, а ко всему источнику: страница «Sorry» у Google News означает,
        что адрес закрыт целиком. Без этого получалось глухо: коннектор уходил
        в паузу и переставал ходить в сеть, новых отказов не набиралось,
        и снаружи источник выглядел «частично работающим» — ровно та слепота,
        ради устранения которой этот реестр и заведён.
        """
        with self._lock:
            self.forced_reason = reason
            self.last_fail_at = time.time()

    def stale(self) -> None:
        """Ответили из просроченного кэша вместо живого запроса."""
        with self._lock:
            self.stale_answers += 1

    def limited(self, reason: str) -> None:
        """В сеть не пошли: исчерпан бюджет обращений на пользовательский запрос.

        Это НЕ отказ: источник исправен, просто мы сами решили больше его не
        тревожить (у Google News бюджет защищает адрес стенда от бана, у
        Яндекс.Поиска — кошелёк). Поэтому счётчики отказов не трогаем: иначе
        здоровый источник выглядел бы сломанным и доля отказов в отчёте
        перестала бы что-либо значить. Но и молчать нельзя — жюри должно
        видеть, что часть новостей мы не запрашивали и почему.
        """
        with self._lock:
            self.skipped_by_limit += 1
            self.limit_reason = reason

    def unlimit(self) -> None:
        """Бюджет открыт заново — отметка об ограничении снимается."""
        with self._lock:
            self.skipped_by_limit = 0
            self.limit_reason = ""

    # --- чтение -----------------------------------------------------------

    @property
    def unavailable(self) -> str:
        """Причина, если источник считается отказавшим; иначе пустая строка.

        Тот же смысл, что у `unavailable` у клиента OpenAlex, — чтобы
        `/api/health` читал оба источника одинаково.
        """
        if self.forced_reason:
            return self.forced_reason
        if self.streak >= self.fail_threshold:
            return self.last_error or "источник не отвечает"
        return ""

    @property
    def state(self) -> str:
        if self.unavailable:
            return "отказал"
        if self.failures:
            return "частично"
        return "ok"

    @property
    def fail_share(self) -> float:
        return round(self.failures / self.attempts, 3) if self.attempts else 0.0

    def snapshot(self) -> dict:
        """Состояние для `/api/health` и отчёта о прогоне."""
        with self._lock:
            out = {
                "название": self.title,
                "состояние": self.state,
                "доступен": not self.unavailable,
                "обращений": self.attempts,
                "отказов": self.failures,
                "доля_отказов": self.fail_share,
                "отказов_подряд": self.streak,
                "худшая_серия": self.worst_streak,
                "причина": self.last_error or None,
            }
            if self.stale_answers:
                out["ответов_из_старого_кэша"] = self.stale_answers
            if self.skipped_by_limit:
                out["пропущено_по_лимиту"] = self.skipped_by_limit
                out["ограничен"] = self.limit_reason
            return out


_REGISTRY: dict[str, SourceHealth] = {}
_REGISTRY_LOCK = threading.Lock()


def tracker(key: str, title: str = "", fail_threshold: int = FAIL_THRESHOLD) -> SourceHealth:
    """Счётчик источника по ключу реестра (`gnews`, `techcrunch`, …).

    Идемпотентно: один и тот же ключ всегда даёт один и тот же объект, поэтому
    коннектор может звать `tracker()` хоть на каждом запросе.
    """
    with _REGISTRY_LOCK:
        h = _REGISTRY.get(key)
        if h is None:
            h = SourceHealth(key, title, fail_threshold)
            _REGISTRY[key] = h
        elif title and h.title == h.key:
            h.title = title
        return h


def snapshot() -> dict:
    """Состояние всех источников, которые хоть раз ходили в сеть."""
    with _REGISTRY_LOCK:
        items = list(_REGISTRY.items())
    return {key: h.snapshot() for key, h in items if h.attempts}


def warnings() -> list[str]:
    """Человеческие предупреждения для `/api/health` и отчёта.

    Про отказавший источник говорим всегда; про деградацию — только когда
    отказов заметно много (больше пятой части обращений), иначе на живом
    стенде раздел зарастает шумом от единичных сетевых неудач.
    """
    out: list[str] = []
    with _REGISTRY_LOCK:
        items = list(_REGISTRY.values())
    for h in items:
        if not h.attempts:
            continue
        if h.unavailable:
            out.append(f"{h.title} недоступен: {h.unavailable}")
        elif h.fail_share > 0.2:
            out.append(f"{h.title} отвечает через раз: отказов "
                       f"{h.failures} из {h.attempts} обращений"
                       + (f" ({h.last_error})" if h.last_error else ""))
    return out


def reset() -> None:
    """Забыть все счётчики (нужно тестам, чтобы прогоны не влияли друг на друга)."""
    with _REGISTRY_LOCK:
        _REGISTRY.clear()


class Window:
    """Счётчики за один прогон, а не за всё время жизни процесса.

    `/api/health` показывает накопленное с запуска контейнера — это верно для
    мониторинга стенда, но в отчёт о конкретном запросе нужно другое: «пока
    искали вот это, такой-то источник молчал». Окно снимает счётчики на старте
    и показывает разницу:

        window = health.Window()          # перед сбором документов
        ...                               # сбор
        stats["источники"] = window.snapshot()

    Источники, которые за прогон ни разу не ходили в сеть (всё пришло из
    кэша), в срез не попадают — иначе отчёт заполняется нулями.
    """

    def __init__(self) -> None:
        self._before = self._counters()

    @staticmethod
    def _counters() -> dict[str, tuple[int, int, int, int]]:
        with _REGISTRY_LOCK:
            items = list(_REGISTRY.items())
        return {key: (h.attempts, h.failures, h.stale_answers, h.skipped_by_limit)
                for key, h in items}

    def snapshot(self) -> dict:
        """Что происходило с источниками за время окна."""
        with _REGISTRY_LOCK:
            items = list(_REGISTRY.items())
        out: dict = {}
        for key, h in items:
            was = self._before.get(key, (0, 0, 0, 0))
            attempts = h.attempts - was[0]
            # Счётчик пропусков обнуляет `unlimit()` — то есть открытие
            # бюджета. Бюджеты теперь пер-запросные (`ws.sources.runctx`), но
            # отметка в реестре здоровья общая на процесс, поэтому сосед,
            # начавший запрос посреди нашего окна, по-прежнему может сбросить
            # её в ноль. Без зажима разность уходила в минус, и жюри читало в
            # отчёте «пропущено_по_лимиту: −22» (ревизия 1, п. 10).
            skipped = max(0, h.skipped_by_limit - was[3])
            # Источник попадает в срез и тогда, когда в сеть он не ходил вовсе:
            # «ни одного обращения, потому что исчерпан бюджет» — это ровно то,
            # что жюри обязано увидеть, а не пустая строка.
            if attempts <= 0 and skipped <= 0:
                continue
            failures = h.failures - was[1]
            stale = h.stale_answers - was[2]
            row = {
                "название": h.title,
                "обращений": attempts,
                "отказов": failures,
                "доля_отказов": round(failures / attempts, 3) if attempts else 0.0,
                "доступен": not h.unavailable,
            }
            if failures:
                row["причина"] = h.last_error or None
            if stale:
                row["ответов_из_старого_кэша"] = stale
            if skipped:
                row["пропущено_по_лимиту"] = skipped
                row["ограничен"] = h.limit_reason
            out[key] = row
        return out

    def refused(self) -> str:
        """Кто из источников в этом окне ОТКАЗАЛ, а не «ничего не нашёл».

        Это узкая часть `degraded`, и нужна она тем, кто кэширует ответ
        источников надолго: «источники ответили, ничего нет» кэшировать можно,
        «источники молчали» — нельзя (кэш подтверждений этапа 2 живёт сутки).

        Отказом считаем только два случая:

        * источник объявлен недоступным (серия отказов подряд или `down`);
        * все обращения к источнику в этом окне неудачны — то есть ответа от
          него не было вовсе.

        Единичный отказ при удачных соседних и пропуски по потолку бюджета
        сюда НЕ входят намеренно. Потолок — это штатное состояние, а не
        авария: платный веб-поиск выбирает свои сорок обращений в каждом
        запросе, и считать это отказом значило бы никогда не писать кэш и
        платить полную цену за каждый повтор вопроса жюри.
        """
        beaten: list[str] = []
        for row in self.snapshot().values():
            if not row["доступен"]:
                beaten.append(f"{row['название']} не отвечал")
            elif row["отказов"] and row["отказов"] >= row["обращений"]:
                beaten.append(f"{row['название']}: отказов {row['отказов']} "
                              f"из {row['обращений']}")
        return "; ".join(beaten)

    def degraded(self) -> str:
        """Почему собранному за это окно нельзя верить как ПОЛНОМУ ответу.

        Пустая строка — все источники, к которым обращались, ответили, и
        ничего не пропущено по потолкам: «нашли столько» действительно
        означает «столько и есть». Непустая — короткая причина на русском.

        Зачем отдельно от `warnings`. Кэш подтверждений этапа 2 кладёт на
        СУТКИ то, что вернул `search_evidence`, не различая «источники
        ответили, подтверждений нет» и «источники молчали». Пятиминутный
        обрыв сети или бан адреса у Google News в момент прогона фиксировал
        обеднённый набор подтверждений на 24 часа: повтор того же запроса
        через полчаса давал те же неполные подтверждения, ту же причину
        исключения «недостаточно подтверждений» и тот же ТОП (ревизия 1,
        п. 12). Проверять это должен тот, кто кэширует, и вот чем:

            window = health.Window()
            found = search_evidence(...)
            неполно = window.degraded()
            if not неполно:
                EVIDENCE_CACHE.set(key, ...)          # как раньше, на сутки
            else:
                EVIDENCE_CACHE.set(key, ..., ttl_hours=1, partial=неполно)

        Оговорка: счётчики реестра общие на процесс, поэтому при двух
        одновременных запросах в окно попадут и отказы соседа. Ошибка при
        этом идёт в безопасную сторону — «не кэшировать то, что могло быть
        неполным», — но саму причину в отчёт жюри выносить нельзя, пока
        счётчики не станут пер-запросными (ревизия 1, п. 9).
        """
        beaten: list[str] = []
        for row in self.snapshot().values():
            if not row["доступен"]:
                beaten.append(f"{row['название']} не отвечал")
            elif row["отказов"]:
                beaten.append(f"{row['название']}: отказов {row['отказов']} "
                              f"из {row['обращений']}")
            if row.get("пропущено_по_лимиту"):
                beaten.append(f"{row['название']}: {row['пропущено_по_лимиту']} "
                              f"обращений не сделано ({row.get('ограничен') or 'потолок'})")
            if row.get("ответов_из_старого_кэша"):
                beaten.append(f"{row['название']}: ответы из просроченного кэша")
        return "; ".join(beaten)

    def warnings(self) -> list[str]:
        """Предупреждения по этому прогону — теми же словами, что и в `/api/health`."""
        out: list[str] = []
        for row in self.snapshot().values():
            if not row["доступен"]:
                out.append(f"{row['название']} недоступен: "
                           f"{row.get('причина') or 'источник не отвечает'}")
            elif row["доля_отказов"] > 0.2:
                out.append(f"{row['название']} отвечал через раз: отказов "
                           f"{row['отказов']} из {row['обращений']} обращений")
            if row.get("ответов_из_старого_кэша"):
                out.append(f"{row['название']}: {row['ответов_из_старого_кэша']} "
                           f"ответов взято из просроченного кэша (источник не отвечал)")
        return out
