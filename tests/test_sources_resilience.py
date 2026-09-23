"""Слой источников: отказ виден снаружи, деньги под потолком, тексты чистые.

Проверки по итогам разбора слоя источников 21.09.2026. Каждая закрывает
дефект, который на двухнедельной экспертизе стоил бы либо выдачи, либо денег,
либо доверия жюри:

1. один ответ «Insufficient budget» выключал OpenAlex (а с ним и arXiv) до
   ПЕРЕЗАПУСКА КОНТЕЙНЕРА, в том числе после полуночи UTC, когда бюджет уже
   восстановился;
2. повторы внутри одного вызова OpenAlex тарифицируются сервисом, а списывался
   один кредит на все четыре;
3. суточного потолка расхода не было ни у платного веб-поиска, ни у OpenAlex:
   зацикленный клиент сжигал остаток гранта за неполный рабочий день;
4. `403` («нам тут не рады») повторялся трижды с ожиданием до минуты — 180
   секунд на запрос, который не пройдёт никогда;
5. восемь коннекторов из тринадцати не писали в реестр здоровья вовсе, то есть
   на вопрос «как вы видите, что источник упал» по половине источников ответа
   не было;
6. отказ И-объёма и частичный ряд возвращались нулями и читались моделью как
   «технология мертва»;
7. HTML-сущности уходили в заголовок карточки как есть;
8. ряд GitHub кэшировался вместе с ответом на сотню репозиториев — 73 МБ в
   сутки роста каталога;
9. у сбора документов не было потолка времени вовсе;
10. документ с датой из будущего проходил фильтр свежести и становился самым
    свежим в пуле.

Сеть не нужна: `conftest.no_network` её глушит, ответы задают заглушки.
"""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from ws import openalex, stage2, wiki
from ws.sources import health, http as http_mod, runctx
from ws.sources.base import NEWS, SourceDoc
from ws.sources.github import GitHub
from ws.sources.techcrunch import TechCrunch


def документ(published: str | None) -> SourceDoc:
    return SourceDoc(title="agentic payments launch", url="https://example.org/1",
                     published=published, source_name="RSS · СМИ", source_type=NEWS,
                     language="en", trust_level=2, snippet="", extra={})


# --------------------------------------------------------------------------
# 1. OpenAlex оживает сам
# --------------------------------------------------------------------------


class _Ответ:
    def __init__(self, status, headers=None, payload=None, text=""):
        self.status_code = status
        self.headers = headers or {}
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        raise httpx.HTTPStatusError("err", request=None, response=None)


def test_openalex_оживает_после_паузы(monkeypatch):
    """Отметка о недоступности жила до конца процесса, а контейнер — неделями.

    Дневной бюджет OpenAlex восстанавливается в полночь UTC, но клиент
    собирается один раз на процесс (`app.runtime`): один ответ «денег нет»
    выключал два самых сильных положительных предиктора модели (публикации
    OpenAlex и препринты arXiv, которые ходят тем же индексом) до перезапуска.
    """
    monkeypatch.setattr(openalex, "ANON_PAUSE_S", 0)
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    client = openalex.OpenAlex(api_key="secret", mailto="t@example.com")
    ходов = {"n": 0}

    def мёртв(url, params=None):
        ходов["n"] += 1
        return _Ответ(429, {"x-ratelimit-remaining-usd": "0",
                            "x-ratelimit-prepaid-remaining-usd": "0"})

    monkeypatch.setattr(client.client, "get", мёртв)
    with pytest.raises(openalex.OpenAlexUnavailable):
        client._get("/works", {"per_page": 1})
    assert client.unavailable

    # Пока пауза не вышла — в сеть не идём вовсе.
    было = ходов["n"]
    with pytest.raises(openalex.OpenAlexUnavailable):
        client._get("/works", {"per_page": 1})
    assert ходов["n"] == было, "в паузе источник обязан молчать"

    # Бюджет пополнили, пауза вышла — пробуем снова.
    monkeypatch.setattr(client.client, "get",
                        lambda url, params=None: _Ответ(200, {}, {"meta": {"count": 1}}))
    client._down_until = time.time() - 1

    assert client._get("/works", {"per_page": 1}) == {"meta": {"count": 1}}
    assert not client.unavailable and not openalex.key_exhausted()


def test_повтор_openalex_тоже_стоит_кредитов(monkeypatch):
    """Сервис тарифицирует каждый запрос, а списывался один на все попытки."""
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    monkeypatch.setattr(openalex, "MAX_CREDITS", 1000)
    runctx.reset_all()
    runctx.adopt(None)
    client = openalex.OpenAlex(api_key="secret", mailto="t@example.com")
    monkeypatch.setattr(client.client, "get",
                        lambda url, params=None: _Ответ(503, {}))

    with pytest.raises(RuntimeError):
        client._get("/works", {"filter": "title_and_abstract.search:x"})

    # Четыре попытки по цене поиска, а не одна.
    assert runctx.process_spent("openalex") == 4 * openalex.SEARCH_COST
    runctx.reset_all()


def test_суточный_потолок_openalex_деградирует_а_не_падает(monkeypatch):
    """Потолок на запрос не защищает от ПОТОКА запросов: 432 в сутки — это 100 $."""
    runctx.reset_all()
    runctx.adopt(None)
    monkeypatch.setattr(openalex, "MAX_CREDITS", 1000)
    monkeypatch.setattr(openalex, "DAY_CREDITS", openalex.SEARCH_COST)

    assert openalex.take(openalex.SEARCH_COST, "первый")
    assert not openalex.take(openalex.SEARCH_COST, "второй"), "суточный потолок не сработал"
    # Это деградация, а не авария: источник отмечен «ограничен».
    assert health.tracker("openalex", "OpenAlex").limit_reason
    runctx.reset_all()
    health.reset()


# --------------------------------------------------------------------------
# 2. Повторы на постоянных отказах
# --------------------------------------------------------------------------


def test_403_не_повторяется(monkeypatch):
    """403 — «нам тут не рады», а не «попробуй позже».

    Три попытки по 60 секунд ожидания — это 180 секунд на запрос, который не
    пройдёт никогда, и этим путём ходят TechCrunch, Hugging Face,
    Y Combinator и опрос RSS-лент.
    """
    попыток = {"n": 0}
    спали = []

    class Клиент:
        def get(self, url, params=None):
            попыток["n"] += 1
            return _Ответ(403, {"Retry-After": "60"})

    monkeypatch.setattr(http_mod, "client", lambda headers=None: Клиент())
    monkeypatch.setattr(http_mod.time, "sleep", спали.append)

    assert http_mod.request("https://example.org/x") is None
    assert попыток["n"] == 1 and спали == []


def test_429_ждёт_но_не_минуту(monkeypatch):
    """Ждать минуту внутри ответа, ограниченного бюджетом конвейера, бессмысленно."""
    спали = []

    class Клиент:
        def get(self, url, params=None):
            return _Ответ(429, {"Retry-After": "60"})

    monkeypatch.setattr(http_mod, "client", lambda headers=None: Клиент())
    monkeypatch.setattr(http_mod.time, "sleep", спали.append)

    http_mod.request("https://example.org/x", retries=2)

    assert спали and all(s <= http_mod.MAX_WAIT_S * 1.25 for s in спали), спали


# --------------------------------------------------------------------------
# 3. Реестр здоровья: молчавшие коннекторы
# --------------------------------------------------------------------------


def test_отказ_молчавшего_коннектора_виден_в_реестре(monkeypatch):
    """`health.snapshot()` пропускает источник без единого обращения.

    Восемь коннекторов из тринадцати не отмечались вовсе — их отказы не были
    видны ни в `/api/health`, ни в `stats["источники"]`.
    """
    from ws.sources import _http
    from ws.sources.crossref import CrossrefSource

    health.reset()
    monkeypatch.setattr(_http, "client", lambda: None)
    monkeypatch.setattr(_http.time, "sleep", lambda s: None)

    class Клиент:
        def get(self, url, params=None, headers=None, timeout=None):
            return _Ответ(503, {})

    monkeypatch.setattr(_http, "client", lambda: Клиент())
    src = CrossrefSource()
    src._get({"query": "x"})

    assert "crossref" in health.snapshot(), "отказ Crossref не виден снаружи"
    health.reset()


def test_отказ_яндекса_виден_в_реестре(monkeypatch):
    """Обращение оплачено, ответ не разобран — и раньше об этом не было ни следа."""
    from ws.sources.yandex_search import YandexSearch

    health.reset()
    src = YandexSearch(api_key="k", folder_id="f")
    monkeypatch.setattr(src, "_post", lambda body: None)

    assert src.search("агентные платежи") == []

    состояние = health.snapshot().get("yandex")
    assert состояние and состояние["отказов"] == 1, состояние
    health.reset()


# --------------------------------------------------------------------------
# 4. Отказ против пустоты по всей цепочке
# --------------------------------------------------------------------------


def test_отказ_и_объёма_это_не_ноль(monkeypatch):
    """Ноль означал бы «по словам названия нет вообще ничего».

    Замер по рабочей модели: расходится 10 входов из 71, медиана сдвига
    вероятности −0,093, через порог 0,38 перескакивает 18 % кандидатов.
    """
    src = GitHub.__new__(GitHub)
    src.cache = type("Кэш", (), {"get": lambda self, k: None})()
    monkeypatch.setattr(GitHub, "_search", lambda self, *a, **k: None)

    assert src.bag_totals("agentic payments", [2025, 2026]) is None
    assert src.bag_total("agentic payments", [2025, 2026]) is None


def test_частичный_ряд_techcrunch_это_не_ряд(monkeypatch):
    """Отказ на СВЕЖЕМ годе оставлял в ряду ноль, и ряд уходил в кэш на 7 суток.

    Модель читает такой ряд как «технология мертва»: рост ноль, доля свежего
    ноль, возраст первого упоминания максимальный.
    """
    src = TechCrunch.__new__(TechCrunch)
    src.cache = type("Кэш", (), {"get": lambda self, k: None})()
    годы = [2024, 2025, 2026]

    def счёт(t, year, forms):
        return 1 if year == 2024 else None       # свежие годы не ответили

    src._year_phrase_count = счёт
    monkeypatch.setattr("ws.sources.techcrunch.cache_set", lambda *a, **k: None)

    assert src._per_year_counts("agentic payments", годы, ("agentic payments",)) is None


def test_частичный_ряд_гитхаба_это_не_ряд(monkeypatch):
    """Отказ дозапроса раскидывал весь остаток репозиториев по СТАРЫМ годам."""
    src = GitHub.__new__(GitHub)
    src.cache = type("Кэш", (), {"get": lambda self, k: None})()
    годы = list(range(2019, 2027))

    вызовов = {"n": 0}

    def поиск(self, q, **kw):
        вызовов["n"] += 1
        if вызовов["n"] == 1:
            return {"total_count": 4000, "items": [{"created_at": "2019-01-01"}]}
        return None                              # дозапрос не прошёл

    monkeypatch.setattr(GitHub, "_search", поиск)

    assert src.year_counts("agentic payments", годы) is None


def test_ряд_гитхаба_кэшируется_числами_а_не_ответом(monkeypatch, tmp_path):
    """Под ряд кэшировался ответ на сотню репозиториев: 73 МБ роста в сутки."""
    from ws.sources.base import DiskCache

    src = GitHub.__new__(GitHub)
    src.cache = DiskCache("github-test", 168)
    src.cache.dir = tmp_path
    годы = list(range(2019, 2027))
    ответ = {"total_count": 2, "items": [{"created_at": "2025-01-01"},
                                         {"created_at": "2026-01-01"}]}
    monkeypatch.setattr(GitHub, "_search", lambda self, q, **kw: ответ)

    ряд = src.year_counts("agentic payments", годы)

    assert ряд[2025] == 1 and ряд[2026] == 1
    файлы = list(tmp_path.glob("*.json"))
    assert файлы, "ряд не закэширован"
    assert all(f.stat().st_size < 1024 for f in файлы), "в кэш лёг ответ, а не ряд"
    # Повторный вопрос бесплатен: в сеть не идём вовсе.
    monkeypatch.setattr(GitHub, "_search",
                        lambda self, q, **kw: pytest.fail("повторный вопрос пошёл в сеть"))
    assert src.year_counts("agentic payments", годы) == ряд


# --------------------------------------------------------------------------
# 5. HTML-сущности
# --------------------------------------------------------------------------


@pytest.mark.parametrize("модуль", ["techcrunch", "venture_press", "news"])
def test_сущности_разбираются(модуль):
    """24 % заголовков TechCrunch и 100 % аннотаций Google News — с сущностями.

    Пять настоящих заголовков из кэша стенда попадали в карточку как есть:
    «The 18 most interesting startups from YC&#8217;s Demo Day».
    """
    import importlib

    strip = importlib.import_module(f"ws.sources.{модуль}")._strip_html

    assert strip("YC&#8217;s Demo Day") == "YC’s Demo Day"
    assert strip("Robotics Q&#038;A with Boston Dynamics") == "Robotics Q&A with Boston Dynamics"
    assert strip("Klarna&#x27;s BNPL &hellip; 40&nbsp;% growth") == "Klarna's BNPL … 40 % growth"
    # Порядок важен: сначала теги, потом сущности — иначе «&lt;script&gt;»
    # превратится в тег и будет вырезан.
    assert strip("<p>&lt;script&gt; in a headline</p>") == "<script> in a headline"


def test_сущности_google_news_разбираются():
    """`&nbsp;` стоял в 100 % аннотаций ленты и уходил в промпт карточки."""
    from ws.sources.gnews import _parse

    xml = ("<?xml version='1.0'?><rss version='2.0'><channel><item>"
           "<title>Nvidia&#8217;s H200 - Reuters</title>"
           "<link>https://example.org/a</link>"
           "<description>40&nbsp;% growth &amp; more</description>"
           "<source url='https://reuters.com'>Reuters</source>"
           "</item></channel></rss>").encode()

    items = _parse(xml, "en")

    assert items[0]["title"] == "Nvidia’s H200"
    assert "&nbsp;" not in items[0]["summary"] and "&amp;" not in items[0]["summary"]


# --------------------------------------------------------------------------
# 6. Даты и экранирование
# --------------------------------------------------------------------------


def test_документ_из_будущего_не_проходит_фильтр_свежести():
    """Пресс-релиз с датой 2099 выигрывал все сортировки по дате."""
    assert stage2._recent(документ("2026-05-01"), 2025)
    assert stage2._recent(документ(None), 2025), "даты нет — документ берём"
    assert not stage2._recent(документ("2099-01-01"), 2025)
    assert not stage2._recent(документ("2010-01-01"), 2025)


def test_проценты_и_подчёркивания_не_становятся_шаблоном():
    """«50% growth_rate» превращался в «любые символы» и давал ложные попадания."""
    from ws.sources.news import _like

    assert _like("50%") == "%50\\%%"
    assert _like("growth_rate") == "%growth\\_rate%"


# --------------------------------------------------------------------------
# 7. Потолок времени у сбора документов
# --------------------------------------------------------------------------


class МедленныйИсточник:
    def __init__(self, пауза: float):
        self.пауза = пауза
        self.вызовов = 0

    def search(self, term, limit=20):
        self.вызовов += 1
        time.sleep(self.пауза)
        return [SourceDoc(title=f"{term} launch", url=f"https://example.org/{term}",
                          published="2026-05-01", source_name="RSS · СМИ",
                          source_type=NEWS, language="en", trust_level=2,
                          snippet="", extra={})]


def test_сбор_документов_останавливается_по_дедлайну(monkeypatch):
    """У сбора не было потолка времени вовсе: 408 заданий и ни одной проверки.

    Худший случай одного задания по коду коннекторов — 240 секунд, и жюри
    получало ошибку по таймауту стенда вместо частичного ответа.
    """
    источник = МедленныйИсточник(0.05)
    monkeypatch.setattr(stage2, "HARVEST", {"news": 5})
    monkeypatch.setattr(stage2, "HARVEST_TERM_LIMIT", {})
    monkeypatch.setattr(stage2, "HARVEST_RU", ())
    monkeypatch.setattr(stage2, "WAVE2", ())
    фразы = [f"фраза {i}" for i in range(40)]

    docs = stage2.harvest({"news": источник}, фразы, 2025,
                          deadline=time.time() + 0.15)

    assert источник.вызовов < len(фразы), "дедлайн сбора не сработал"
    assert docs, "то, что успели собрать, обязано остаться"


# --------------------------------------------------------------------------
# 8. Кэш Википедии (режим v1)
# --------------------------------------------------------------------------


def test_отказ_википедии_не_кэшируется_навсегда(monkeypatch, tmp_path):
    """У файла кэша нет TTL: «статьи нет» по факту обрыва сети жило вечно."""
    файл = tmp_path / "wiki_cache.json"
    monkeypatch.setattr(wiki, "check_batch",
                        lambda titles, client: (_ for _ in ()).throw(RuntimeError("обрыв")))
    monkeypatch.setattr(wiki.httpx, "Client", lambda **kw: _Пустой())

    got = wiki.annotate(["digital twin"], файл)

    assert got == {"digital twin": {}}
    assert not файл.exists() or "digital twin" not in json.loads(файл.read_text()), \
        "отказ сети закрепился в кэше навсегда"

    monkeypatch.setattr(wiki, "check_batch",
                        lambda titles, client: {titles[0]: {"title": "Digital twin"}})
    got = wiki.annotate(["digital twin"], файл)
    assert got["digital twin"], "после восстановления сети статья обязана найтись"


class _Пустой:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_кэш_википедии_не_теряет_записи_соседних_потоков(tmp_path, monkeypatch):
    """Файл читался целиком и писался целиком: из 30 записей оставалось 5."""
    файл = tmp_path / "wiki_cache.json"
    monkeypatch.setattr(wiki.httpx, "Client", lambda **kw: _Пустой())
    monkeypatch.setattr(wiki, "check_batch",
                        lambda titles, client: {t: {"title": t} for t in titles})

    def один(i: int):
        wiki.annotate([f"термин {i}"], файл)

    потоки = [threading.Thread(target=один, args=(i,)) for i in range(6)]
    for t in потоки:
        t.start()
    for t in потоки:
        t.join()

    assert len(json.loads(файл.read_text())) == 6
    assert not list(tmp_path.glob("*.tmp")), "брошенный временный файл"


# --------------------------------------------------------------------------
# 9. Кэш подтверждений: уникальное имя временного файла
# --------------------------------------------------------------------------


def test_временный_файл_кэша_подтверждений_уникален(tmp_path, monkeypatch):
    """Имя по одному ключу — два потока на одном кандидате рвали файл."""
    кэш = stage2.EvidenceCache()
    кэш.dir = tmp_path
    имена = []
    настоящий = stage2.os.replace

    def подсмотреть(src, dst):
        имена.append(str(src))
        настоящий(src, dst)

    monkeypatch.setattr(stage2.os, "replace", подсмотреть)

    кэш.set("ключ", [{"a": 1}])
    кэш.set("ключ", [{"a": 2}])

    assert len(set(имена)) == 2, "имя временного файла зависит только от ключа"
    assert not list(tmp_path.glob("*.tmp"))


def test_суточный_счётчик_яндекса_не_списывается_за_отказанные_прогоном_обращения(monkeypatch, tmp_path):
    """Аудит 23.09.2026: суточная единица списывалась ДО проверки потолка прогона —
    сотни отказанных обращений выбирали суточный потолок, и источник молчал сутки."""
    from ws.sources import runctx, yandex_search
    runctx.reset_all()
    monkeypatch.setattr(yandex_search, "MAX_REQUESTS", 5)
    monkeypatch.setattr(yandex_search, "DAY_MAX", 100)
    monkeypatch.setenv("YANDEX_SEARCH_FOLDER", "f"); monkeypatch.setenv("YANDEX_SEARCH_API_KEY", "k")
    src = yandex_search.YandexSearch()
    src.max_requests = 5
    yandex_search.reset_budget()
    allowed = sum(src._take_slot(f"фраза {i}") for i in range(200))
    assert allowed == 5
    assert runctx.day_spent(yandex_search.BUDGET_KEY) == 5, "суточный счётчик — только за разрешённые обращения"
    runctx.reset_all()
