"""Очередь к источникам: ограничитель темпа и цена ряда по годам. Без сети.

Здесь проверяется то, что 21.09.2026 нашли ревизия 1 (п. 3) и ревизия 3
(§6 п. 1–2) — три способа, которыми шаг признаков мог съесть весь запрос
жюри или заморозить стенд на всю экспертизу:

1. **Сон под замком.** `RateLimiter.wait()` спал `time.sleep(pause)` внутри
   `with self._lock`. Замок один на процесс, поэтому паузу ждал не только
   тот, кому она назначена. Та же схема стояла у TechCrunch собственным
   замком (`with self._lock: time.sleep(gap)`).
2. **Ожидание без общего предела.** `MAX_WAIT_S = 75` ограничивал ОДНО
   ожидание, а повтор после 403 шёл в `wait()` снова: полтораста обращений
   фазы признаков × 75 с = три часа при таймауте запроса в 1200 с.
3. **Ждали заведомо закрытый лимит.** GitHub на 403 называет сброс через
   час, и мы честно его ждали внутри вопроса жюри.

Плюс цена ряда: TechCrunch спрашивал по одному запросу на КАЖДЫЙ год окна
(8–24 запроса на кандидата при общем шаге очереди 0,35 с — 140–364 секунды
на сорока кандидатах), хотя у GitHub та же задача давно решается одним
оконным запросом с локальной раскладкой по годам.

Времени тесты не жгут: интервалы микроскопические, а `time.sleep` там, где
он не проверяется, подменён.
"""

from __future__ import annotations

import threading
import time

import pytest

from ws.sources import github as gh
from ws.sources import health, ratelimit, runctx
from ws.sources import techcrunch as tc


# --------------------------------------------------------------------------
# Заглушки сети
# --------------------------------------------------------------------------

class _GhResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"total_count": 0, "items": []}
        self.headers = headers or {}

    def json(self):
        return self._payload


class _GhClient:
    """Двойник общего httpx-клиента GitHub: помнит моменты и параметры."""

    def __init__(self, answers=None):
        self.answers = list(answers or [])
        self.calls: list[tuple[float, str]] = []

    def get(self, url, params=None):
        self.calls.append((time.time(), (params or {}).get("q", "")))
        return self.answers.pop(0) if self.answers else _GhResponse()


class _WpResponse:
    def __init__(self, items, total):
        self._items = items
        self.headers = {"X-WP-Total": str(total)}

    def json(self):
        return self._items


class ФальшивыеЧасы:
    """Часы, которые двигает сон.

    Настоящий `time.sleep` в тестах подменять нулём нельзя: `wait()` после
    сна перепроверяет момент, и при неподвижных часах очередь не подходит
    никогда — тест мерил бы не поведение, а заглушку. Поэтому сон двигает
    часы ровно на столько, на сколько спал, и всё поведение ограничителя
    (очередь, бюджет ожидания, закрытый лимит) воспроизводится мгновенно.
    """

    def __init__(self, старт: float = 1_600_000_000.0):
        self.now = старт
        self.слепки: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.слепки.append(s)
        self.now += max(float(s), 0.0)


@pytest.fixture
def часы(monkeypatch) -> ФальшивыеЧасы:
    ч = ФальшивыеЧасы()
    monkeypatch.setattr(ratelimit, "time", ч)
    return ч


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    ratelimit.reset()
    health.reset()
    runctx.reset_all()
    monkeypatch.setenv("WS_CACHE_SWEEP", "0")
    yield
    ratelimit.reset()
    health.reset()
    runctx.reset_all()


def github(tmp_path, interval=0.05) -> gh.GitHub:
    src = gh.GitHub(token="t")
    src.cache.dir = tmp_path / "gh"
    src.cache.dir.mkdir(parents=True, exist_ok=True)
    src.limiter = ratelimit.limiter("github", interval, "GitHub")
    return src


def techcrunch(tmp_path, gap=0.05) -> tc.TechCrunch:
    src = tc.TechCrunch(gap=gap)
    src.cache.dir = tmp_path / "tc"
    src.cache.dir.mkdir(parents=True, exist_ok=True)
    src.limiter = ratelimit.limiter("techcrunch", gap, "TechCrunch")
    return src


# --------------------------------------------------------------------------
# 1. Сон вне замка — и у GitHub, и у TechCrunch
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["github", "techcrunch"])
def test_ожидание_не_держит_замок(name):
    """Поток, который спит в очереди, не мешает другим даже спросить.

    Прежний `wait()` спал под `self._lock`, поэтому соседний поток не мог
    войти в ограничитель вовсе. Проверяем прямо: пока один поток стоит в
    длинной очереди, другой обязан успеть взять и отпустить тот же замок.
    """
    lim = ratelimit.limiter(name, 0.4, name)
    lim.wait()                                   # занимаем очередь: следующий ждёт 0,4 с

    ждущий = threading.Thread(target=lim.wait)
    ждущий.start()
    time.sleep(0.05)                             # даём ему уйти в сон

    захвачен = lim._lock.acquire(timeout=0.2)
    if захвачен:
        lim._lock.release()
    ждущий.join(timeout=3)

    assert захвачен, "ограничитель держит замок во время сна — вернулась заморозка стенда"


@pytest.mark.parametrize("name", ["github", "techcrunch"])
def test_очередь_остаётся_очередью(name):
    """Сон вне замка не должен сломать то, ради чего замок заводили."""
    lim = ratelimit.limiter(name, 0.05, name)
    моменты: list[float] = []

    def один():
        if lim.wait():
            моменты.append(time.time())

    потоки = [threading.Thread(target=один) for _ in range(6)]
    for t in потоки:
        t.start()
    for t in потоки:
        t.join(timeout=10)

    моменты.sort()
    промежутки = [b - a for a, b in zip(моменты, моменты[1:])]
    assert len(моменты) == 6
    assert all(g >= 0.045 for g in промежутки), промежутки


# --------------------------------------------------------------------------
# 2. Закрытый надолго лимит: не ждём, а помечаем
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["github", "techcrunch"])
def test_закрытый_на_час_лимит_не_ждут(name, часы):
    """GitHub на 403 называет сброс через час — внутри вопроса жюри его не ждут."""
    lim = ratelimit.limiter(name, 0.01, name)
    lim.block_until(часы.time() + 3600, "HTTP 403")

    assert lim.wait() is False
    assert часы.слепки == [], "ни секунды сна: ждать закрытый на час лимит незачем"

    отметка = health.tracker(name).snapshot()
    assert отметка["пропущено_по_лимиту"] >= 1
    assert "закрыт" in отметка["ограничен"]
    assert отметка["отказов"] == 0, "пропуск по лимиту — не отказ источника"


def test_гитхаб_отдаёт_пустой_ряд_а_не_нули(tmp_path, monkeypatch, часы):
    """Ряда нет — значит None, а не восемь нулей.

    Нули означали бы «репозиториев с такой фразой не создавали», и признаки
    кандидата получили бы честный на вид пустой ряд вместо отметки «источник
    не ответил» (ревизия 1, п. 4).
    """
    клиент = _GhClient()
    monkeypatch.setattr(gh, "client", lambda headers=None: клиент)
    src = github(tmp_path, interval=0.01)
    src.limiter.block_until(часы.time() + 3600, "HTTP 403")

    assert src.year_counts("agentic payments", list(range(2019, 2027))) is None
    assert клиент.calls == [], "в сеть не ходили — и не должны были"


def test_техкранч_отдаёт_пустой_ряд_а_не_нули(tmp_path, monkeypatch, часы):
    monkeypatch.setattr(tc, "request", lambda *a, **kw: pytest.fail("вышли в сеть"))
    src = techcrunch(tmp_path, gap=0.01)
    src.limiter.block_until(часы.time() + 3600, "HTTP 403")

    assert src.year_counts("agentic payments", list(range(2019, 2027))) is None


# --------------------------------------------------------------------------
# 3. Общий бюджет ожидания на запрос
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["github", "techcrunch"])
def test_бюджет_ожидания_на_запрос_кончается(name, monkeypatch, часы):
    """Полтораста обращений по 75 с — это три часа. Теперь есть общий потолок.

    Бюджет считается на ПРОГОН, поэтому ждать по паре секунд можно ровно до
    его исчерпания, а дальше источник для этого запроса молчит.
    """
    monkeypatch.setenv("WS_RATELIMIT_BUDGET_S", "7")
    runctx.begin("запрос жюри")
    lim = ratelimit.limiter(name, 2.0, name)

    разрешено = sum(1 for _ in range(10) if lim.wait())

    assert 1 <= разрешено <= 5, разрешено
    assert lim.skipped >= 1
    assert sum(часы.слепки) <= 8, часы.слепки
    assert "бюджет ожидания" in health.tracker(name).limit_reason


def test_бюджет_ожидания_у_каждого_запроса_свой(monkeypatch, часы):
    """Прогон соседа не имеет права отнять у нас право подождать источник."""
    monkeypatch.setenv("WS_RATELIMIT_BUDGET_S", "7")
    lim = ratelimit.limiter("github", 2.0, "GitHub")

    runctx.begin("запрос A")
    while lim.wait():
        pass
    assert lim.skipped >= 1

    runctx.begin("запрос B")
    assert lim.wait() is True, "новый запрос — новый бюджет ожидания"


# --------------------------------------------------------------------------
# 4. Цена ряда: TechCrunch одним оконным запросом
# --------------------------------------------------------------------------

ГОДЫ = list(range(2019, 2027))


def _посты(годы_и_числа: dict[int, int], фраза: str = "agentic payments") -> list[dict]:
    """Статьи так, как их отдаёт WordPress REST: заголовок, лид, дата."""
    out = []
    for год, n in годы_и_числа.items():
        for i in range(n):
            out.append({"id": f"{год}-{i}",
                        "date": f"{год}-03-0{(i % 9) + 1}T00:00:00",
                        "title": {"rendered": f"{фраза} again #{i}"},
                        "excerpt": {"rendered": "lead"}})
    return out


def test_ряд_техкранча_берётся_одним_запросом(tmp_path, monkeypatch, часы):
    """Было 8–24 запроса на кандидата, стало 1 — при том же ряде.

    Раскладка по годам делается локально по полю `date`, ровно как в
    `github.year_counts`.
    """
    посты = _посты({2019: 1, 2024: 2, 2026: 3})
    запросы: list[dict] = []

    def fake_request(url, params=None, **kw):
        запросы.append(params or {})
        return _WpResponse(посты, len(посты))

    monkeypatch.setattr(tc, "request", fake_request)
    src = techcrunch(tmp_path, gap=0.0)

    ряд = src.year_counts("agentic payments", ГОДЫ)

    assert ряд == {2019: 1, 2020: 0, 2021: 0, 2022: 0, 2023: 0, 2024: 2, 2025: 0, 2026: 3}
    assert len(запросы) == 1, запросы
    # Один запрос на всё окно, а не по запросу на год.
    assert запросы[0]["after"].startswith("2019-01-01")
    assert запросы[0]["before"].startswith("2026-12-31")


def test_ряд_техкранча_ложится_в_кэш(tmp_path, monkeypatch, часы):
    """Повторный прогон по тому же термину бесплатен."""
    посты = _посты({2026: 2})
    счёт = {"n": 0}

    def fake_request(url, params=None, **kw):
        счёт["n"] += 1
        return _WpResponse(посты, len(посты))

    monkeypatch.setattr(tc, "request", fake_request)
    src = techcrunch(tmp_path, gap=0.0)

    первый = src.year_counts("agentic payments", ГОДЫ)
    второй = src.year_counts("agentic payments", ГОДЫ)

    assert первый == второй
    assert счёт["n"] == 1


def test_зрелая_тема_считается_по_годам_как_раньше(tmp_path, monkeypatch, часы):
    """Окно спасает не всех: у «open banking» 678 статей за один 2022 год.

    Если статей в окне больше, чем мы готовы просмотреть, счёт по-прежнему
    идёт по годам с переносом доли — качество ряда не падает, падает только
    цена там, где падать можно.
    """
    запросы: list[dict] = []

    def fake_request(url, params=None, **kw):
        params = params or {}
        запросы.append(params)
        if int(params.get("per_page", 0)) == 100 and "page" in params:
            начало, конец = params["after"][:4], params["before"][:4]
            if начало != конец:                    # оконный запрос на все годы
                return _WpResponse(_посты({2026: 100}, "open banking"), 5000)
            return _WpResponse(_посты({int(начало): 1}, "open banking"), 1)
        return _WpResponse([], 0)

    monkeypatch.setattr(tc, "request", fake_request)
    src = techcrunch(tmp_path, gap=0.0)
    ряд = src.year_counts("open banking", ГОДЫ)

    assert ряд is not None and sum(ряд.values()) == len(ГОДЫ)
    # Один оконный запрос, увидели «статей слишком много» — и ушли на годы.
    assert len(запросы) == 1 + len(ГОДЫ), len(запросы)


def test_объём_окна_техкранча_не_стоит_отдельного_запроса(tmp_path, monkeypatch, часы):
    """`bag_total` за всё окно знает тот же ответ, что и ряд по годам.

    Экстрактор просит И-объём дважды (окно и последние два года); первый из
    двух вопросов теперь бесплатен.
    """
    посты = _посты({2026: 2})
    запросы: list[dict] = []

    def fake_request(url, params=None, **kw):
        запросы.append(params or {})
        return _WpResponse(посты, 42)

    monkeypatch.setattr(tc, "request", fake_request)
    src = techcrunch(tmp_path, gap=0.0)

    src.year_counts("agentic payments", ГОДЫ)
    было = len(запросы)
    assert src.bag_total("agentic payments", ГОДЫ) == 42
    assert len(запросы) == было, "И-объём окна взяли из ответа, который уже получили"


# --------------------------------------------------------------------------
# 5. Цена И-объёма GitHub
# --------------------------------------------------------------------------

def test_гитхаб_берёт_оба_объёма_одним_поиском(tmp_path, monkeypatch, часы):
    """Два поиска по 2,1 с превращаются в один, когда репозиториев ≤ 100."""
    items = ([{"created_at": "2020-05-01T00:00:00Z"}] * 3
             + [{"created_at": "2026-05-01T00:00:00Z"}] * 4)
    клиент = _GhClient([_GhResponse(200, {"total_count": len(items), "items": items})])
    monkeypatch.setattr(gh, "client", lambda headers=None: клиент)
    src = github(tmp_path, interval=0.0)

    окно, последние = src.bag_totals("agentic payments", ГОДЫ)

    assert (окно, последние) == (7, 4)
    assert len(клиент.calls) == 1, "второй поиск не понадобился"


def test_объём_гитхаба_кэшируется_двумя_числами(tmp_path, monkeypatch, часы):
    """Повтор термина бесплатен, а в кэше не лежит ответ на сотню репозиториев.

    `bag_totals` просит сотню репозиториев вместо одного, чтобы разложить
    последние два года локально. Если класть в кэш весь ответ, каталог
    `github` (уже 526 МБ на 8 633 записи, замер 21.09.2026) вырастет ещё на
    ~60 КБ на каждого кандидата каждого запроса жюри. Нужны оттуда два числа
    — их и храним.
    """
    items = [{"created_at": "2026-05-01T00:00:00Z", "name": "x" * 500}] * 7
    клиент = _GhClient([_GhResponse(200, {"total_count": 7, "items": items})])
    monkeypatch.setattr(gh, "client", lambda headers=None: клиент)
    src = github(tmp_path, interval=0.0)

    assert src.bag_totals("agentic payments", ГОДЫ) == (7, 7)
    assert src.bag_totals("agentic payments", ГОДЫ) == (7, 7)
    assert len(клиент.calls) == 1, "повтор обязан прийти из кэша"

    вес = sum(f.stat().st_size for f in src.cache.dir.glob("*.json"))
    assert вес < 500, f"в кэш положили весь ответ ({вес} байт), а не два числа"


def test_тёплый_кэш_избавляет_от_тяжёлого_запроса(tmp_path, monkeypatch, часы):
    """Прошлые прогоны уже знают, что репозиториев больше сотни.

    Тогда раскладывать последние два года локально всё равно не выйдет, и
    просить сотню репозиториев незачем: хватает прежнего дешёвого вопроса.
    """
    src = github(tmp_path, interval=0.0)
    ГОД0, ГОДN = ГОДЫ[0], ГОДЫ[-1]
    q = f"agentic payments in:name,description created:{ГОД0}-01-01..{ГОДN}-12-31"
    src.cache.set(f"{gh.SERIES_VERSION}|{q}|1||desc", {"total_count": 5000, "items": []})

    клиент = _GhClient([_GhResponse(200, {"total_count": 900, "items": []})])
    monkeypatch.setattr(gh, "client", lambda headers=None: клиент)

    assert src.bag_totals("agentic payments", ГОДЫ) == (5000, 900)
    assert len(клиент.calls) == 1, "тяжёлый запрос на сотню репозиториев не нужен"
    # Единственный запрос — дешёвый, за последние два года.
    assert f"created:{ГОДЫ[-2]}-01-01" in клиент.calls[0][1]


def test_гитхаб_дозапрашивает_только_когда_репозиториев_больше_сотни(tmp_path, monkeypatch, часы):
    """Больше сотни — раскладку по годам локально не сделать, нужен дозапрос."""
    клиент = _GhClient([
        _GhResponse(200, {"total_count": 5000, "items": [{"created_at": "2024-01-01T00:00:00Z"}] * 100}),
        _GhResponse(200, {"total_count": 900, "items": []}),
    ])
    monkeypatch.setattr(gh, "client", lambda headers=None: клиент)
    src = github(tmp_path, interval=0.0)

    assert src.bag_totals("agentic payments", ГОДЫ) == (5000, 900)
    assert len(клиент.calls) == 2
