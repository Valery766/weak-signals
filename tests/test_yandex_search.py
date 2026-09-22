"""Коннектор «Яндекс.Поиск»: разбор ответа, доверие по домену, кэш и бюджет.

Сети здесь нет и быть не может (`tests/conftest.py` глушит httpx): ответ
поиска подменяется готовым XML, как его отдаёт Search API v2 в поле `rawData`.
Проверяем ровно то, что обещает источник: контракт `SourceDoc`, уровень
доверия по домену, дату из `modtime`, молчание без ключа и при ошибке,
дисковый кэш и лимит оплачиваемых обращений.
"""

from __future__ import annotations

import base64

import pytest

from ws.sources.base import BLOG, CODE, ENCYCLOPEDIA, NEWS, PUBLICATION, SOCIAL
from ws.sources.registry import build_sources
from ws.sources.yandex_search import (PRICE_RUB, YandexSearch, _date, domain_profile,
                                      parse_xml)

# Ответ поиска: восемь групп по одному документу. Собран по живому ответу
# 18.09.2026 и урезан до пяти документов, которые различаются всем существенным:
# издание, корпоративный блог, агрегатор, наука, документ без `passage`.
XML = """<?xml version="1.0" encoding="utf-8"?>
<yandexsearch version="1.0">
<request><query>агентные платежи</query></request>
<response date="20260918T104958">
<found priority="phrase">3897809</found>
<results><grouping attr="d">
<group><doc id="A1">
  <url>https://www.cnews.ru/news/agent-pay</url>
  <domain>www.cnews.ru</domain>
  <title>Банки тестируют <hlword>агентные</hlword> платежи</title>
  <modtime>20260624T170540</modtime>
  <passages><passage>Первый пилот <hlword>агентных</hlword> платежей запущен в 2026 году.</passage>
  <passage>Второй абзац о лимитах.</passage></passages>
  <properties><lang>ru</lang></properties>
</doc></group>
<group><doc id="A2">
  <url>https://habr.com/ru/articles/1/</url>
  <domain>habr.com</domain>
  <title>Как устроены агентные платежи / Хабр</title>
  <modtime>20260901T120000</modtime>
  <headline>Разбор протокола и подводных камней</headline>
  <properties><lang>ru</lang></properties>
</doc></group>
<group><doc id="A3">
  <url>https://dzen.ru/a/xxx</url>
  <domain>dzen.ru</domain>
  <title>Агентные платежи: коротко</title>
  <modtime>не-дата</modtime>
  <properties><lang>ru</lang><extended-text>Пересказ новости про платежи агентов.</extended-text></properties>
</doc></group>
<group><doc id="A4">
  <url>https://cyberleninka.ru/article/n/agentnye-platezhi</url>
  <domain>cyberleninka.ru</domain>
  <title>Агентные платежи в банковской практике</title>
  <modtime>20250110T090000</modtime>
  <passages><passage>В статье рассмотрены сценарии автономных расчётов.</passage></passages>
  <properties><lang>ru</lang></properties>
</doc></group>
<group><doc id="A5">
  <domain>example.org</domain>
  <title>Документ без ссылки</title>
  <modtime>20260101T000000</modtime>
</doc></group>
</grouping></results>
</response>
</yandexsearch>
"""

ERROR_XML = """<?xml version="1.0" encoding="utf-8"?>
<yandexsearch version="1.0"><response date="20260918T104958">
<error code="15">Нет результатов</error></response></yandexsearch>
"""


def answer(xml: str = XML) -> dict:
    """Ответ API: JSON с единственным полем rawData (base64 от XML)."""
    return {"rawData": base64.b64encode(xml.encode()).decode()}


@pytest.fixture(autouse=True)
def _fresh_budget():
    """Бюджет обращений открываем перед каждым тестом.

    С 21.09.2026 счётчик живёт не в объекте коннектора, а в контексте прогона
    (`ws.sources.runctx`): коннектор в сервисе один на процесс, и «свой»
    счётчик объекта на деле был общим на все запросы жюри. Поэтому чистым
    объектом изоляция больше не достигается — нужен сброс, как в тестах
    Google News.
    """
    import ws.sources.yandex_search as ys_mod
    ys_mod.reset_budget()
    yield
    ys_mod.reset_budget()


@pytest.fixture
def source(tmp_path):
    """Источник с ключом-заглушкой и собственным каталогом кэша."""
    src = YandexSearch(api_key="test-key", folder_id="test-folder")
    src.cache.dir = tmp_path / "cache"
    src.cache.dir.mkdir(parents=True, exist_ok=True)
    return src


@pytest.fixture
def calls(source, monkeypatch):
    """Подменённая сеть: считает обращения и всегда отдаёт один и тот же XML."""
    seen: list[dict] = []

    def fake_post(body):
        seen.append(body)
        return answer()

    monkeypatch.setattr(source, "_post", fake_post)
    return seen


# --------------------------------------------------------------------------
# 1. Уровень доверия и тип документа по домену
# --------------------------------------------------------------------------


def test_trust_levels_follow_the_scale_from_base():
    """Профильные СМИ — 2, блоги и корпоративные площадки — 3, агрегаторы — 4."""
    assert domain_profile("www.cnews.ru") == (2, NEWS)
    assert domain_profile("plusworld.ru") == (2, NEWS)
    assert domain_profile("habr.com") == (3, BLOG)
    assert domain_profile("vc.ru") == (3, BLOG)
    assert domain_profile("dzen.ru") == (4, SOCIAL)
    assert domain_profile("t.me") == (4, SOCIAL)
    assert domain_profile("cyberleninka.ru") == (1, PUBLICATION)
    assert domain_profile("cbr.ru") == (1, PUBLICATION)
    assert domain_profile("en.wikipedia.org") == (2, ENCYCLOPEDIA)
    assert domain_profile("github.com") == (3, CODE)


def test_subdomains_and_www_resolve_to_the_same_rule():
    """«secrets.tbank.ru» — тот же сайт, что «tbank.ru»; www не мешает."""
    assert domain_profile("secrets.tbank.ru") == domain_profile("tbank.ru")
    assert domain_profile("www.rbc.ru") == domain_profile("rbc.ru") == (2, NEWS)
    assert domain_profile("news.mail.ru") == (4, SOCIAL)


def test_unknown_domain_is_treated_carefully():
    """Незнакомый сайт — «блог/пресс-релиз» с доверием 3, а не «новость».

    Так документ не может стать единственным неакадемическим подтверждением
    сигнала (stage2.PRACTICAL_KINDS), как и требует ТЗ от блогов.
    """
    assert domain_profile("neizvestnyj-sajt.ru") == (3, BLOG)
    assert domain_profile("") == (3, BLOG)
    # Ведомства и вузы узнаются и по зоне, а не только по списку.
    assert domain_profile("nauka.gov.ru") == (1, PUBLICATION)
    assert domain_profile("cs.stanford.edu") == (1, PUBLICATION)


# --------------------------------------------------------------------------
# 2. Разбор XML
# --------------------------------------------------------------------------


def test_date_from_modtime():
    assert _date("20260624T170540") == "2026-06-24"
    assert _date("не-дата") is None and _date("") is None and _date(None) is None
    # Абсурдный год (встречается у страниц без даты) — лучше пусто, чем ложь.
    assert _date("18000101T000000") is None


def test_parse_collects_title_snippet_and_skips_doc_without_url():
    items = parse_xml(XML)

    assert [i["domain"] for i in items] == ["www.cnews.ru", "habr.com", "dzen.ru", "cyberleninka.ru"]
    first = items[0]
    # Подсветка <hlword> склеивается в обычный текст заголовка.
    assert first["title"] == "Банки тестируют агентные платежи"
    assert first["published"] == "2026-06-24" and first["language"] == "ru"
    # Фрагмент — два первых <passage> подряд.
    assert first["snippet"].startswith("Первый пилот агентных платежей")
    assert "Второй абзац" in first["snippet"]


def test_parse_falls_back_to_headline_then_extended_text():
    """<headline> и <passage> есть не всегда — фрагмент всё равно не пустой."""
    items = {i["domain"]: i for i in parse_xml(XML)}
    assert items["habr.com"]["snippet"] == "Разбор протокола и подводных камней"
    assert items["dzen.ru"]["snippet"] == "Пересказ новости про платежи агентов."
    assert items["dzen.ru"]["published"] is None


def test_parse_is_silent_on_error_and_broken_xml():
    assert parse_xml(ERROR_XML) == []
    assert parse_xml("<yandexsearch>не закрытый тег") == []
    assert parse_xml("") == []


# --------------------------------------------------------------------------
# 3. Контракт источника: search()
# --------------------------------------------------------------------------


def test_search_returns_documents_in_common_contract(source, calls):
    docs = source.search("агентные платежи")

    assert len(docs) == 4
    d = docs[0]
    assert d.source_name == "Яндекс.Поиск · www.cnews.ru"
    assert d.source_type == NEWS and d.trust_level == 2
    assert d.url == "https://www.cnews.ru/news/agent-pay"
    assert d.published == "2026-06-24" and d.language == "ru"
    assert d.extra["domain"] == "www.cnews.ru"
    # Уровень доверия и тип у каждого документа свои — по его домену.
    assert [x.trust_level for x in docs] == [2, 3, 4, 1]
    assert [x.source_type for x in docs] == [NEWS, BLOG, SOCIAL, PUBLICATION]


def test_search_asks_the_ru_index_with_the_exact_phrase(source, calls):
    """Составной термин уходит в поиск фразой, иначе слова ищутся порознь."""
    source.search("агентные платежи")

    body = calls[0]
    assert body["query"] == {"searchType": "SEARCH_TYPE_RU", "queryText": '"агентные платежи"'}
    assert body["folderId"] == "test-folder"
    assert body["responseFormat"] == "FORMAT_XML"
    assert body["groupSpec"]["groupMode"] == "GROUP_MODE_DEEP"


def test_search_respects_limit_and_short_terms(source, calls):
    assert len(source.search("агентные платежи", limit=2)) == 2
    assert source.search("ии") == [] and source.search("") == []
    assert len(calls) == 1, "короткий термин не должен стоить денег"


def test_repeat_query_is_served_from_disk_cache(source, calls):
    """Повтор того же термина не оплачивается: ответ лежит в дисковом кэше."""
    first = source.search("агентные платежи")
    second = source.search("агентные платежи")

    assert [d.url for d in first] == [d.url for d in second]
    assert len(calls) == 1
    assert source.requests_made == 1 and source.spent_rub == pytest.approx(PRICE_RUB)


# --------------------------------------------------------------------------
# 4. Деньги: лимит обращений и счётчик расхода
# --------------------------------------------------------------------------


def test_budget_limits_paid_requests_per_query(source, calls):
    """Больше WS_YANDEX_SEARCH_MAX обращений на запрос источник не делает."""
    source.max_requests = 2

    assert source.search("первый термин") and source.search("второй термин")
    assert source.search("третий термин") == []

    assert len(calls) == 2
    assert source.requests_made == 2
    assert source.spent_rub == pytest.approx(2 * PRICE_RUB)


def test_reset_opens_the_budget_for_the_next_query(source, calls):
    source.max_requests = 1
    source.search("первый термин")
    assert source.search("второй термин") == []

    source.reset()

    assert source.search("второй термин"), "новый запрос — новый бюджет"
    assert source.requests_made == 1 and len(calls) == 2


def test_budget_window_reopens_on_its_own(source, calls, monkeypatch):
    """Коннектор живёт в сервисе одним экземпляром: окно бюджета истекает само.

    Окно — предохранитель для того, кто `reset` не зовёт вовсе: прогрев кэша
    и офлайновые скрипты ходят в источник мимо разбора запроса, и без окна он
    замолчал бы у них навсегда. Поэтому проверяем именно такой поток — без
    прогона.
    """
    import ws.sources.runctx as runctx
    import ws.sources.yandex_search as ys

    runctx.reset_all()               # чистые счётчики процесса
    runctx.adopt(None)               # поток без прогона: так ходят скрипты
    # Без прогона потолок держит процессный счётчик, а он считает по общему
    # `MAX_REQUESTS`, а не по подбюджету экземпляра.
    monkeypatch.setattr(ys, "MAX_REQUESTS", 1)
    source.max_requests = 1
    assert source.search("первый термин")
    assert source.search("второй термин") == []

    monkeypatch.setattr(ys, "BUDGET_WINDOW_S", 0.0)

    assert source.search("третий термин"), "после окна бюджет открывается заново"


def test_window_does_not_give_a_second_budget_to_one_query(source, calls, monkeypatch):
    """Запрос длиннее окна не получает второй потолок.

    Холодный прогон шести областей 21.09.2026 занял 1 088 секунд при окне в
    900: на 901-й секунде прокрутка окна обнуляла и счётчик прогона, то есть
    один пользовательский запрос забирал сорок оплаченных обращений дважды.
    Счётчик прогона обнуляет теперь только `reset`, то есть начало
    следующего запроса.
    """
    import ws.sources.runctx as runctx
    import ws.sources.yandex_search as ys

    source.max_requests = 1
    source.reset()                   # новый пользовательский запрос
    assert source.search("первый термин")
    assert source.search("второй термин") == []

    monkeypatch.setattr(ys, "BUDGET_WINDOW_S", 0.0)   # окно вышло посреди запроса

    assert source.search("третий термин") == [], "окно выдало прогону второй потолок"
    assert len(calls) == 1
    runctx.adopt(None)               # не оставляем прогон соседним тестам


# --------------------------------------------------------------------------
# 5. Отказоустойчивость: нет ключа, нет ответа, ошибка поиска
# --------------------------------------------------------------------------


def test_without_key_the_source_is_silent_and_does_not_call_network(tmp_path, monkeypatch):
    """Без YC_API_KEY/YC_FOLDER_ID источник выключен и в сеть не ходит.

    Ключи снимаем здесь, а не полагаемся на conftest: соседний тест импортирует
    `scripts/predict_stage1.py`, а тот читает настоящий .env через load_dotenv,
    и переменные окружения появляются посреди прогона.
    """
    monkeypatch.delenv("YC_API_KEY", raising=False)
    monkeypatch.delenv("YC_FOLDER_ID", raising=False)
    src = YandexSearch()
    src.cache.dir = tmp_path / "cache"
    monkeypatch.setattr(src, "_post", lambda body: pytest.fail("вышли в сеть без ключа"))

    assert src.enabled is False
    assert src.search("агентные платежи") == []
    assert src.requests_made == 0 and src.spent_rub == 0.0


def test_network_failure_does_not_break_the_pipeline(source, monkeypatch):
    """Отказ сети — предупреждение и пустой список, а не исключение."""
    monkeypatch.setattr(source, "_post", lambda body: None)
    assert source.search("агентные платежи") == []


def test_search_error_in_response_gives_no_documents(source, monkeypatch):
    monkeypatch.setattr(source, "_post", lambda body: answer(ERROR_XML))
    assert source.search("агентные платежи") == []


def test_broken_rawdata_is_survivable(source, monkeypatch):
    monkeypatch.setattr(source, "_post", lambda body: {"rawData": "не base64 !!!"})
    assert source.search("агентные платежи") == []
    monkeypatch.setattr(source, "_post", lambda body: {})
    assert source.search("другой термин") == []


# --------------------------------------------------------------------------
# 6. Ряд по годам и место в реестре источников
# --------------------------------------------------------------------------


def test_year_counts_uses_only_the_cache_and_costs_nothing(source, calls):
    """Ряда по годам у веб-поиска нет: считаем только уже собранное, без сети."""
    years = [2024, 2025, 2026]
    assert source.year_counts("агентные платежи", years) == {2024: 0, 2025: 0, 2026: 0}
    assert calls == [], "ряд по годам не должен оплачивать обращения"

    source.search("агентные платежи")

    # Две страницы 2026 года, одна 2025-го, у страницы без даты года нет.
    assert source.year_counts("агентные платежи", years) == {2024: 0, 2025: 1, 2026: 2}
    assert len(calls) == 1


def test_registry_knows_the_source_under_the_yandex_key():
    """Реестр отдаёт коннектор по ключу «yandex» даже без ключей доступа."""
    sources = build_sources({"yandex"})

    assert set(sources) == {"yandex"}
    src = sources["yandex"]
    assert src.name == "Яндекс.Поиск"
    assert hasattr(src, "search") and hasattr(src, "year_counts")


@pytest.mark.parametrize("url, junk", [
    ("https://yandex.ru/images/search?text=microfluidic+chip", True),
    ("https://yandex.ru/search/?text=chip", True),
    ("https://yandex.ru/video/preview/123", True),
    ("https://www.google.com/search?q=chip", True),
    ("https://tr-page.yandex.ru/translate?url=https%3A%2F%2Fexample.org", True),
    ("https://www.youtube.com/watch?v=abc", True),
    ("https://aiew.ru/glossary/rlhf", True),
    ("https://www.ultralytics.com/ru/glossary/foundation-model", True),
    ("https://www.made-in-china.com/products/lfp-cells", True),
    ("https://hh.ru/vacancy/12345", True),
    ("https://yandex.ru/company/press_center/news/2026", False),
    ("https://arxiv.org/abs/2509.12345", False),
    ("https://habr.com/ru/articles/123/", False),
    ("", False),
])
def test_служебные_страницы_поисковика_не_документы(url, junk):
    """«Картинки по запросу …» и выдача поисковика — не подтверждение позиции."""
    from ws.sources.yandex_search import junk_page
    assert junk_page(url) is junk
