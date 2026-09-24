"""Бюджеты на запрос, дисковый кэш, keep-alive и потоки признаков. Без сети.

Четыре дефекта ревизии 21.09.2026, у каждого своя часть файла:

* **п. 5 — бюджеты источников были общими на процесс и сбрасывались соседом.**
  `parse_query` в начале каждого запроса звал `reset_*`, а те обнуляли
  модульные глобалы. При `WS_QUERY_WORKERS=2` (а на стенде именно 2) запрос B
  открывал бюджет запросу A на середине его работы: «30 обращений к Google
  News на запрос» превращалось в «30 на каждый разбор запроса», и защита
  адреса от бана переставала работать ровно под нагрузкой. У Яндекс.Поиска
  было зеркальное: `reset()` не звал никто, и первый вопрос жюри забирал все
  40 оплачиваемых обращений на четверть часа (ревизия 3, §4).
* **п. 4 — отказ источника был неотличим от «ничего не нашлось».** Признаки
  получали нули, и «OpenAlex молчал» читалось как «публикаций нет».
* **п. 7 — `DiskCache.set` писал прямо в целевой файл**, без временного файла
  и переноса; обрезанный файл читался как отказ источника, и запрос шёл в
  сеть заново. Просроченное при этом никто не удалял: 80 337 файлов, 758,5 МБ.
* **п. 12 — кэш подтверждений на сутки запоминал результат, собранный при
  отказе источников.** Здесь проверяется интерфейс, которым это чинится.
* **п. 13/14 — рукопожатие TLS на каждый запрос и до 85 потоков на запрос.**
"""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from ws import features as F
from ws import openalex as oa
from ws.sources import gnews, health, runctx
from ws.sources import yandex_search as ys
from ws.sources.base import DiskCache, sweep


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    health.reset()
    runctx.reset_all()
    monkeypatch.setenv("WS_CACHE_SWEEP", "0")
    yield
    health.reset()
    runctx.reset_all()


# --------------------------------------------------------------------------
# 1. Бюджеты считаются на запрос, а не на процесс (п. 5)
# --------------------------------------------------------------------------

def в_потоке(fn):
    """Выполнить функцию в отдельном потоке и вернуть результат.

    Поток без привязки — это ровно те рабочие потоки пулов, которые
    `contextvars` не наследуют. Нужен, чтобы проверить предохранитель.
    """
    итог = {}

    def run():
        итог["v"] = fn()

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=5)
    return итог.get("v")


def test_сосед_не_обнуляет_счётчик_живого_запроса(monkeypatch):
    """Главный дефект: запрос B открывал бюджет запросу A прямо посреди работы."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 4)

    a = runctx.begin("запрос A")
    gnews.reset_budget()
    for i in range(3):
        assert gnews._take_slot(f"a{i}", 30) == 1
    assert a.spent("gnews") == 3

    # Сосед приходит своим потоком и открывает СВОЙ бюджет.
    def сосед():
        runctx.begin("запрос B")
        gnews.reset_budget()
        return [gnews._take_slot(f"b{i}", 30) for i in range(4)]

    assert в_потоке(сосед) == [1, 1, 1, 1], "соседу положен полный потолок"
    assert a.spent("gnews") == 3, "счётчик запроса A сосед не трогал"
    assert gnews._take_slot("a3", 30) == 1, "у A оставалось одно обращение — оно его"
    assert gnews._take_slot("a4", 30) == 0, "а пятого не было и быть не должно"


def test_потолок_на_запрос_соблюдается_внутри_запроса(monkeypatch):
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 3)
    runctx.begin("запрос")
    gnews.reset_budget()

    взято = [gnews._take_slot(f"t{i}", 30) for i in range(6)]

    assert взято == [1, 1, 1, 0, 0, 0]
    assert gnews.spent_requests() == 3


def test_непривязанный_поток_не_получает_лишнего(monkeypatch):
    """Предохранитель для потоков, которым прогон не передали.

    `contextvars` рабочие потоки пула не наследуют, и пока соседний агент не
    обернул свои пулы в `runctx.bind`, их потоки считают в общий процессный
    счётчик. Чтобы и там потолок не рассыпался, процессный счётчик НЕ
    обнуляется сбросом: сброс лишь выдаёт ещё одно разрешение размером в
    потолок. Два запроса за окно тратят из непривязанных потоков не больше
    двух потолков — а не по потолку на каждый `reset`, как было.
    """
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 2)

    runctx.begin("запрос A")
    gnews.reset_budget()
    a = в_потоке(lambda: sum(gnews._take_slot(f"a{i}", 30) for i in range(20)))

    runctx.begin("запрос B")
    gnews.reset_budget()
    b = в_потоке(lambda: sum(gnews._take_slot(f"b{i}", 30) for i in range(20)))

    assert a == 2, a
    assert b == 2, b
    assert gnews.process_requests() == 4, "двум запросам положено ровно два потолка"


def test_бюджет_опенальекса_тоже_на_запрос(monkeypatch):
    monkeypatch.setattr(oa, "MAX_CREDITS", 20)
    monkeypatch.setattr(oa, "SERIES_RESERVE", 0)

    a = runctx.begin("запрос A")
    oa.reset_budget()
    assert oa.take(10, "поиск") and oa.take(10, "поиск")
    assert oa.take(1, "ряд") is False, "потолок запроса выбран"

    def сосед():
        runctx.begin("запрос B")
        oa.reset_budget()
        return oa.take(10, "поиск")

    assert в_потоке(сосед) is True
    assert a.spent("openalex") == 20, "расход запроса A сосед не обнулил"


def test_яндекс_открывается_вместе_с_запросом(monkeypatch):
    """`reset()` у веб-поиска не звал никто — теперь он подписан на начало запроса.

    Проверяем через сброс новостной ленты: именно его зовёт разбор запроса
    первой строкой, и именно он начинает новый прогон.
    """
    monkeypatch.setattr(ys, "MAX_REQUESTS", 2)
    src = ys.YandexSearch(api_key="k", folder_id="f")

    runctx.begin("запрос A")
    gnews.reset_budget()
    assert [src._take_slot(f"t{i}") for i in range(3)] == [1, 1, 0]
    assert src.requests_made == 2 and src.spent_rub == pytest.approx(2 * ys.PRICE_RUB)

    # Следующий вопрос жюри: разбор запроса снова открывает бюджеты.
    gnews.reset_budget()
    assert src.requests_made == 0, "веб-поиск обязан открыться вместе с запросом"
    assert src._take_slot("новый термин") == 1


def test_исчерпание_веб_поиска_видно_в_реестре_здоровья(monkeypatch):
    monkeypatch.setattr(ys, "MAX_REQUESTS", 1)
    src = ys.YandexSearch(api_key="k", folder_id="f")
    runctx.begin("запрос")
    gnews.reset_budget()

    src._take_slot("первый")
    src._take_slot("второй")

    отметка = health.tracker("yandex").snapshot()
    assert отметка["пропущено_по_лимиту"] == 1
    assert "обращений на запрос" in отметка["ограничен"]
    assert отметка["отказов"] == 0, "исчерпание бюджета — не отказ источника"


def test_прогон_переносится_в_поток_пула():
    """`runctx.bind` — то, чем пул отдаёт свой прогон рабочему потоку."""
    from concurrent.futures import ThreadPoolExecutor

    runctx.begin("запрос")
    with ThreadPoolExecutor(max_workers=2) as ex:
        без = list(ex.map(lambda _: runctx.current_run() is None, range(2)))
        с_привязкой = list(ex.map(runctx.bind(lambda _: runctx.current_run() is not None),
                                  range(2)))

    assert any(без), "поток пула контекст не наследует — на этом и держится вся правка"
    assert all(с_привязкой)


# --------------------------------------------------------------------------
# 2. «Источник не ответил» против «источник ничего не нашёл» (п. 4)
# --------------------------------------------------------------------------

class Молчун:
    """Источник, который не отвечает: ряда нет (None), а не пустой ряд."""

    def year_counts(self, term, years):
        return None

    def bag_total(self, term, years):
        return 0


class Пустой:
    """Источник, который ответил и ничего не нашёл: это результат."""

    def year_counts(self, term, years):
        return {y: 0 for y in years}

    def bag_total(self, term, years):
        return 0


class Живой:
    def year_counts(self, term, years):
        return {y: (3 if y >= years[-2] else 1) for y in years}

    def bag_total(self, term, years):
        return 40


def экстрактор(**источники) -> F.FeatureExtractor:
    return F.FeatureExtractor(sources=источники, wikipedia=None, news_store=None)


def test_отказ_источника_не_пишет_нулей():
    """Ноль в признаках означает «посмотрели, ничего нет» — и только это."""
    e = экстрактор(openalex=Молчун(), github=Живой())
    f = e.extract("agentic payments")
    e.close()

    assert f["openalex_known"] == 0.0
    for имя in ("openalex_total", "openalex_present", "openalex_recent_share",
                "openalex_growth", "openalex_older_share", "openalex_active_years"):
        assert имя not in f, f"{имя}: за отказавший источник записан ноль"
    assert f["github_known"] == 1.0 and f["github_present"] == 1.0


def test_пустой_ряд_остаётся_ответом():
    """Источник ответил «ничего нет» — это знание, его нули законны."""
    e = экстрактор(openalex=Пустой())
    f = e.extract("agentic payments")
    e.close()

    assert f["openalex_known"] == 1.0
    assert f["openalex_total"] == 0.0 and f["openalex_present"] == 0.0


def test_список_неответивших_источников_готов_для_отчёта():
    """Этап 2 обязан показать это жюри отдельной строкой — вот из чего."""
    e = экстрактор(openalex=Молчун(), arxiv=Молчун(), github=Живой())
    f = e.extract("agentic payments")
    e.close()

    неизвестные = F.unknown_sources(f)
    assert set(неизвестные) >= {"openalex", "arxiv"}
    assert "github" not in неизвестные
    # Русское название берётся из того же словаря, что и описания признаков.
    assert F.COUNT_SOURCES["openalex"] == "научные публикации (OpenAlex)"


def test_вход_модели_не_изменился():
    """`_known` — отметка качества данных, а не предиктор.

    Обученный файл принимает ровно 71 признак; добавь мы отметку на вход,
    пришлось бы переобучать модель, то есть менять выдачу.
    """
    assert len(F.MODEL_FEATURES) == 71
    assert not [n for n in F.MODEL_FEATURES if n.endswith(F.KNOWN_SUFFIX)]
    вектор = F.to_vector({"openalex_known": 0.0})
    assert len(вектор) == 71 and set(вектор) == {0.0}


def test_отказавший_источник_не_считается_найденным():
    """Производные признаки считаются по источникам, которые ОТВЕТИЛИ."""
    молчали = F.derived({"openalex_known": 0.0, "arxiv_known": 0.0})
    assert "openalex_present" not in молчали and "arxiv_present" not in молчали
    assert F.cross_features(молчали)["breadth"] == 0.0

    сырые = {"openalex_known": 1.0, "openalex_total": 2.0, "openalex_last2": 1.5,
             "openalex_growth": 0.4, "openalex_older_share": 0.2,
             "openalex_recent_share": 0.6, "openalex_first_age": 2.0,
             "openalex_active_years": 4.0, "openalex_slope": 0.3}
    assert F.derived(сырые)["openalex_present"] == 1.0
    assert F.cross_features(сырые)["breadth"] == 1.0


# --- те же правила у остальных счётных источников -------------------------
#
# Правило «отказ — это не ноль» стоит ровно столько, сколько стоит самый
# небрежный источник: пока хоть один отвечает нулями вместо отказа, признаки
# по-прежнему врут, просто реже. Поэтому проверяются все четыре сетевых
# источника ряда, а не один OpenAlex, с которого началась ревизия.

def test_епо_не_выдаёт_нули_за_молчание(monkeypatch, tmp_path):
    """У патентов ноль — сильное утверждение: именно его нет у зрелых тем."""
    from ws.sources import epo as E

    src = E.EPOSource()
    src.cache.dir = tmp_path / "epo"
    src.cache.dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(E._http, "post", lambda *a, **k: None)

    assert src.year_counts("agentic payments", [2024, 2025, 2026]) is None


def test_хаггингфейс_не_кэширует_неполный_ответ(monkeypatch, tmp_path):
    """Один таймаут не должен делать «моделей нет» правдой на неделю."""
    from ws.sources import huggingface as H

    src = H.HuggingFace(max_items=10)
    src.cache.dir = tmp_path / "hf"
    src.cache.dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(H, "get_json", lambda *a, **k: None)

    assert src.year_counts("agentic payments", [2024, 2025, 2026]) is None
    assert not list(src.cache.dir.glob("*.json")), "неполный ответ лёг в кэш"

    # Источник вернулся — ряд считается как обычно и кэшируется.
    monkeypatch.setattr(H, "get_json",
                        lambda *a, **k: [{"id": "org/m", "createdAt": "2025-04-01"}])
    assert src.year_counts("agentic payments", [2024, 2025, 2026]) == {2024: 0, 2025: 1, 2026: 0}


def test_новостное_хранилище_отличает_отказ_базы_от_тишины(monkeypatch):
    """База занята прогревом лент — это не «новостей с фразой не было»."""
    from sqlalchemy.exc import SQLAlchemyError

    from ws.sources import news as N

    src = N.News.__new__(N.News)
    src.store = type("Хранилище", (), {"engine": object()})()
    # Объект собран мимо `__init__`, поэтому счётчик состояния подставляем
    # руками: с 22.09.2026 хранилище лент отмечается в реестре здоровья, и
    # его отказ виден в `/api/health` и в отчёте о прогоне.
    src.health = N.health.tracker("news", N.News.name)

    def взрыв(*a, **k):
        raise SQLAlchemyError("база занята")

    monkeypatch.setattr(N, "Session", взрыв)
    # Запасной путь запросами к базе (WS_NEWS_CACHE=0).
    src.use_cache = False
    assert src.year_counts("agentic payments", [2025, 2026]) is None
    # Основной путь — снимок в памяти: снимка ещё нет, база не ответила.
    src.use_cache = True
    src.store.cache = type("Снимок", (), {"rows": взрыв, "degraded": False})()
    assert src.year_counts("agentic payments", [2025, 2026]) is None


def test_каталог_yc_не_скачался_это_не_отсутствие_стартапов(monkeypatch, tmp_path):
    """Неудачная выкачка каталога YC жила до перезапуска процесса.

    Прежний код на отказ писал `self._companies = []`, и дальше КАЖДЫЙ
    кандидат получал ряд из нулей — то есть утверждение «стартапов из YC по
    этой теме не выходило». Ряд YC независим от публикаций и работает как
    свидетельство «технологию берут в дело»; его подмена нулями не опустошает
    выдачу, а тихо перекашивает её, и снаружи это было не видно вовсе.
    """
    from ws.sources import ycombinator as Y

    src = Y.YCombinator()
    src.cache.dir = tmp_path / "yc"
    src.cache.dir.mkdir(parents=True, exist_ok=True)
    звонков = []

    def молчит(*a, **k):
        звонков.append(1)
        return None

    monkeypatch.setattr(Y, "get_json", молчит)
    assert src.year_counts("agentic payments", [2024, 2025, 2026]) is None
    assert src.search("agentic payments") == [], "поиск обязан пережить отказ"
    assert health.tracker("yc", "Y Combinator").failures == 1

    # Внутри прогона файл на 10 МБ не дёргаем заново: отказ так и останется
    # отказом, а сорок кандидатов дали бы сорок выкачек.
    assert src.year_counts("open banking", [2024, 2025, 2026]) is None
    assert len(звонков) == 1

    # Но НЕ навсегда: следующий вопрос жюри получает живой источник.
    monkeypatch.setattr(Y, "get_json", lambda *a, **k: [
        {"name": "Acme", "one_liner": "agentic payments for teams", "batch": "W25"}])
    src._failed_at = 0.0
    assert src.year_counts("agentic payments", [2024, 2025, 2026]) == {2024: 0, 2025: 1, 2026: 0}


def test_отказ_диска_не_делает_источники_пустыми(monkeypatch, tmp_path):
    """Кончилось место — это не «источники ничего не нашли».

    `openalex_src` и `yandex_search` писали в кэш напрямую, вне try. Место на
    диске кончается для всех сразу, `OSError` уходил наверх, его ловил общий
    `except` расчёта признаков — и внешне выходило «источники не вернули
    документов» при исправной сети (ревизия 1, п. 7).
    """
    from ws.sources import openalex_src as OS

    def нет_места(self, key, value):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(DiskCache, "set", нет_места)

    клиент = type("Клиент", (), {"year_counts": lambda self, q: {2025: 3}})()
    src = OS.OpenAlexSource(client=клиент)
    src.cache.dir = tmp_path / "oa"
    src.cache.dir.mkdir(parents=True, exist_ok=True)

    # Ряд посчитан и отдан, хотя записать его не вышло.
    assert src.year_counts("agentic payments", [2024, 2025, 2026]) == {2024: 0, 2025: 3, 2026: 0}


def test_все_счётные_источники_умеют_сказать_не_знаю():
    """Контракт `base.Source.year_counts` — один на всех, и он проверяемый.

    Список здесь — это ВСЕ сетевые источники ряда из `features.COUNT_SOURCES`.
    Правило «отказ — это не ноль» стоит ровно столько, сколько стоит самый
    небрежный из них.
    """
    from ws.sources import (arxiv, epo, github, huggingface, news, openalex_src,
                            techcrunch, ycombinator)

    for модуль, имя in ((openalex_src, "OpenAlexSource"), (github, "GitHub"),
                        (techcrunch, "TechCrunch"), (epo, "EPOSource"),
                        (huggingface, "HuggingFace"), (news, "News"),
                        (arxiv, "ArxivSource"), (ycombinator, "YCombinator")):
        аннотация = getattr(модуль, имя).year_counts.__annotations__.get("return")
        assert аннотация and "None" in str(аннотация), (
            f"{имя}.year_counts не умеет ответить «не знаю» — "
            f"значит, его отказ снова станет нулями в признаках")
    # Ни один счётный источник не забыт: список выше сверяется с реестром.
    assert set(F.COUNT_SOURCES) == {"openalex", "arxiv", "epo", "github",
                                    "huggingface", "yc", "news", "techcrunch"}


# --------------------------------------------------------------------------
# 3. Дисковый кэш: атомарная запись и уборка (п. 7)
# --------------------------------------------------------------------------

def кэш(tmp_path, namespace="probe", ttl=24.0) -> DiskCache:
    c = DiskCache(namespace, ttl)
    c.dir = tmp_path / namespace
    c.dir.mkdir(parents=True, exist_ok=True)
    return c


def test_запись_атомарна(tmp_path):
    """Читатель видит либо старое значение, либо новое — но не половину."""
    c = кэш(tmp_path)
    c.set("k", {"v": "старое"})
    путь = c._path("k")

    ошибки: list[str] = []
    стоп = threading.Event()

    def писать():
        i = 0
        while not стоп.is_set():
            c.set("k", {"v": "x" * (i % 5000)})
            i += 1

    def читать():
        while not стоп.is_set():
            try:
                got = json.loads(путь.read_text(encoding="utf-8"))
                if not isinstance(got, dict) or "v" not in got:
                    ошибки.append(str(got)[:80])
            except FileNotFoundError:
                ошибки.append("файл исчез")
            except Exception as e:      # noqa: BLE001
                ошибки.append(f"{type(e).__name__}: {e}")

    потоки = [threading.Thread(target=писать) for _ in range(4)]
    потоки += [threading.Thread(target=читать) for _ in range(2)]
    for t in потоки:
        t.start()
    time.sleep(0.4)
    стоп.set()
    for t in потоки:
        t.join(timeout=5)

    assert not ошибки, ошибки[:5]
    assert not list(c.dir.glob("*.tmp")), "временные файлы остались на диске"


def test_битый_файл_это_промах_а_не_отказ(tmp_path):
    """Обрезанный посередине символа файл раньше бросал UnicodeDecodeError.

    `get` ловил только `JSONDecodeError`, и исключение уходило наверх — в
    общий `except` вызывающего, где приписывалось сети.
    """
    c = кэш(tmp_path)
    c.set("k", {"v": 1})
    путь = c._path("k")
    сырое = путь.read_bytes()
    путь.write_bytes(('{"v": "' + "ё" * 5).encode("utf-8")[:-1])   # обрыв в середине символа

    assert c.get("k") is None

    путь.write_bytes(сырое[: len(сырое) // 2])                      # обрыв JSON
    assert c.get("k") is None


def test_уборка_удаляет_просроченное(tmp_path, monkeypatch):
    """TTL проверялся только при чтении, и каталог рос без границ."""
    monkeypatch.setattr("ws.sources.base.DATA", tmp_path)
    (tmp_path / "sources" / "github").mkdir(parents=True)
    свежий = tmp_path / "sources" / "github" / "fresh.json"
    старый = tmp_path / "sources" / "github" / "old.json"
    свежий.write_text("{}", encoding="utf-8")
    старый.write_text("{}", encoding="utf-8")
    древний = time.time() - 40 * 24 * 3600
    os.utime(старый, (древний, древний))
    брошенный = tmp_path / "sources" / "github" / "x.json.1.2.3.tmp"
    брошенный.write_text("половина", encoding="utf-8")
    os.utime(брошенный, (древний, древний))

    отчёт = sweep(max_age_h=24 * 14)

    assert отчёт["удалено"] == 1 and отчёт["осталось"] == 1
    assert свежий.exists() and not старый.exists()
    assert not брошенный.exists(), "брошенные временные файлы тоже убираются"


def test_уборка_выключается_переменной(tmp_path, monkeypatch):
    monkeypatch.setattr("ws.sources.base.DATA", tmp_path)
    monkeypatch.setenv("WS_CACHE_SWEEP", "0")
    from ws.sources import base

    assert base.maybe_sweep() is False


# --------------------------------------------------------------------------
# 4. Неполнота ответа видна тому, кто кэширует (п. 12)
# --------------------------------------------------------------------------

def test_окно_называет_неполноту_ответа():
    """Кэш подтверждений на сутки обязан спросить, полон ли ответ."""
    окно = health.Window()
    health.tracker("gnews", "Google News").ok()
    assert окно.degraded() == "", "все ответили — ответ полон, кэшировать можно"

    health.tracker("gnews", "Google News").fail("HTTP 503")
    причина = окно.degraded()
    assert "Google News" in причина and "отказов" in причина


def test_в_отчёте_не_бывает_отрицательных_пропусков():
    """Сосед открыл свой бюджет посреди нашего окна — это не «минус 22».

    `unlimit()` обнуляет отметку об ограничении, а она общая на процесс:
    разность «стало минус было» уходила в минус и попадала в отчёт жюри
    числом со знаком (ревизия 1, п. 10).
    """
    h = health.tracker("gnews", "Google News")
    h.limited("исчерпан бюджет 30 обращений на запрос")
    h.limited("исчерпан бюджет 30 обращений на запрос")
    окно = health.Window()          # окно открылось с двумя пропусками
    h.fail("HTTP 503")              # обращение было, значит строка в срезе будет
    h.unlimit()                     # сосед начал свой запрос

    строка = окно.snapshot()["gnews"]
    assert строка.get("пропущено_по_лимиту", 0) >= 0, строка


def test_окно_видит_пропуск_по_потолку():
    окно = health.Window()
    health.tracker("openalex", "OpenAlex").limited("исчерпан бюджет 1500 кредитов")
    причина = окно.degraded()
    assert "OpenAlex" in причина and "кредитов" in причина


# --------------------------------------------------------------------------
# 5. Keep-alive и потолок потоков (п. 13, 14)
# --------------------------------------------------------------------------

def test_коннекторы_ходят_общим_клиентом():
    """arXiv, Crossref, EPO и Википедия создавали клиент на каждый запрос."""
    from ws.sources import _http

    _http.reset_client()
    первый, второй = _http.client(), _http.client()
    assert первый is второй, "новый клиент на каждый вызов — это рукопожатие TLS"
    _http.reset_client()
    assert _http.client() is not первый


def test_пул_клиентов_потокобезопасен():
    """Два потока на первом обращении создавали двух клиентов; лишний утекал."""
    from ws.sources import http as h

    h.reset_clients()
    клиенты: list = []
    барьер = threading.Barrier(8)

    def взять():
        барьер.wait()
        клиенты.append(h.client({"X-Test": "1"}))

    потоки = [threading.Thread(target=взять) for _ in range(8)]
    for t in потоки:
        t.start()
    for t in потоки:
        t.join(timeout=5)

    assert len({id(c) for c in клиенты}) == 1, "на набор заголовков клиент обязан быть один"
    h.reset_clients()


def test_потоки_признаков_под_потолком(monkeypatch):
    """Было 6 терминов × 8 источников = 48 потоков и 448 созданий пула на запрос."""
    monkeypatch.setenv("WS_FEATURE_THREADS", "8")
    пик = {"n": 0}
    старт = threading.active_count()

    class Считающий:
        def year_counts(self, term, years):
            пик["n"] = max(пик["n"], threading.active_count() - старт)
            time.sleep(0.005)
            return {y: 1 for y in years}

        def bag_total(self, term, years):
            return 1

    e = F.FeatureExtractor(sources={k: Считающий() for k in F.COUNT_SOURCES})
    e.extract_many([f"термин {i}" for i in range(12)], workers=6)
    e.close()

    # Восемь потоков источников плюс шесть потоков терминов — и ни одним больше.
    assert пик["n"] <= 8 + 6 + 1, пик["n"]


def test_пул_источников_создаётся_один_раз():
    """Пул на каждый термин — это 448 созданий потока за запрос."""
    e = F.FeatureExtractor(sources={"github": Живой()})
    первый = e.pool()
    e.extract("a")
    e.extract("b")
    assert e.pool() is первый
    e.close()
    assert e.pool() is not первый


def test_признаки_терминов_считаются_все():
    """Потолок потоков не имеет права терять термины."""
    e = F.FeatureExtractor(sources={"github": Живой(), "openalex": Молчун()})
    термины = [f"термин {i}" for i in range(15)]
    got = e.extract_many(термины, workers=6)
    e.close()

    assert list(got) == термины
    assert all(g["github_present"] == 1.0 for g in got.values())
