"""Потолок расхода OpenAlex: сколько кредитов стоит один вопрос жюри.

Повод. В ночь на 21.09.2026 замеры и прогоны выбрали весь бюджет OpenAlex —
и дневной лимит ключа (10 000 кредитов = 1,00 $), и предоплату в 10 $.
Замер расхода на один пользовательский запрос (финтех, холодный кэш,
настоящий код планирования обращений) объяснил почему:

    проверка поисковых фраз        40 кредитов
    сбор документов             1 180
    признаки кандидатов           209
    подтверждения кандидатов    4 140
    проверка терминности           12
    итого                       5 581  (0,56 $)

То есть двух вопросов жюри хватало, чтобы закрыть источник на сутки, а на
экспертизе 30.09–14.10 стенд работает без присмотра две недели.

Лечение — то же, что у Google News (`tests/test_gnews_budget.py`), только
бережём не репутацию адреса, а кошелёк: жёсткий потолок расхода на
пользовательский запрос, общий на процесс счётчик и честная отметка в
реестре здоровья. Плюс две вещи, которых у ленты нет:

* **цена вызова разная.** Поиск документов стоит 10 кредитов, ряд по годам —
  1 (замер тарифа по заголовку `x-ratelimit-cost-usd`);
* **приоритет у дешёвого.** Ряды идут в признаки модели, а публикации
  OpenAlex и препринты arXiv — два самых сильных положительных предиктора.
  Поэтому последние `SERIES_RESERVE` кредитов потолка может занять только
  ряд: выбранный бюджет не имеет права обнулить признаки.

Здесь же проверяются дешёвые ворота «спросить ряд за 1 кредит вместо поиска
за 10»: у пустого ряда и пустого поиска один ответ (проверено на 240 записях
кэша ночных прогонов — ни одного расхождения), а цена разная в десять раз.

Сети нет: HTTP-слой подменён двойником.
"""

from __future__ import annotations

import pytest

from ws import openalex
from ws.sources import arxiv as arxiv_mod
from ws.sources import health
from ws.sources.openalex_src import OpenAlexSource

YEARS = [2025, 2026]


class _Resp:
    def __init__(self, payload):
        self.status_code = 200
        self.headers = {}
        self.text = ""
        self._payload = payload

    def json(self):
        return self._payload


def works(n: int = 3) -> dict:
    return {"results": [{"id": f"https://openalex.org/W{i}", "title": f"работа {i}",
                         "publication_date": "2026-01-01", "language": "en",
                         "primary_location": {"source": {"display_name": "Журнал"},
                                              "landing_page_url": f"https://x/{i}"},
                         "abstract_inverted_index": None, "cited_by_count": 1}
                        for i in range(n)],
            "group_by": [], "meta": {"count": n}}


def series(counts: dict[int, int]) -> dict:
    return {"group_by": [{"key": str(y), "count": n} for y, n in counts.items()],
            "results": [], "meta": {"count": sum(counts.values())}}


class FakeHTTP:
    """Двойник сети: запоминает вызовы и отвечает тем, что велено."""

    def __init__(self, reply=None):
        self.calls: list[dict] = []
        # По умолчанию индекс фразу знает: иначе дешёвые ворота отменяли бы
        # поиск, и проверялись бы они, а не потолок.
        self.reply = reply or (lambda params: series({2026: 5})
                               if params.get("group_by") else works())

    def get(self, url, params=None):
        params = params or {}
        self.calls.append(params)
        return _Resp(self.reply(params))

    @property
    def searches(self) -> int:
        return sum(1 for p in self.calls if not p.get("group_by"))

    @property
    def series_calls(self) -> int:
        return sum(1 for p in self.calls if p.get("group_by"))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    health.reset()
    openalex.reset_budget()
    monkeypatch.setattr(openalex.time, "sleep", lambda _s: None)
    monkeypatch.setattr(openalex, "ANON_PAUSE_S", 0)
    yield
    openalex.reset_budget()
    health.reset()


@pytest.fixture
def client(monkeypatch):
    """Клиент OpenAlex с подменённой сетью."""
    c = openalex.OpenAlex(api_key="", mailto="t@example.com")
    http = FakeHTTP()
    monkeypatch.setattr(c, "client", http)
    c.http = http
    return c


def source(client, tmp_path, ttl_hours: float = 24) -> OpenAlexSource:
    src = OpenAlexSource(client=client, ttl_hours=ttl_hours)
    src.cache.dir = tmp_path
    return src


# --- цена вызова -----------------------------------------------------------

def test_поиск_стоит_десять_кредитов_а_ряд_один():
    """Тариф замерен, а не выведен: тот же фразовый фильтр стоит по-разному."""
    assert openalex.call_cost({"filter": 'title_and_abstract.search:"x"'}) == 10
    assert openalex.call_cost({"filter": 'title_and_abstract.search:"x"',
                               "group_by": "publication_year"}) == 1


def test_расход_считается_по_виду_вызова(client, tmp_path):
    src = source(client, tmp_path)
    src.year_counts("agentic payments", YEARS)      # 1 кредит
    src.search("tokenized deposits", 8)             # ряд (1) + поиск (10)

    assert openalex.spent_credits() == 12


# --- сам потолок -----------------------------------------------------------

def test_после_потолка_в_сеть_не_ходим(client, tmp_path, monkeypatch):
    """Иначе один вопрос жюри закрывает источник на сутки для всех остальных."""
    monkeypatch.setattr(openalex, "MAX_CREDITS", 25)
    monkeypatch.setattr(openalex, "SERIES_RESERVE", 0)
    src = source(client, tmp_path)

    for i in range(9):
        src.search(f"фраза {i}", 8)

    # На каждую фразу уходит 11 кредитов (ряд + поиск), в 25 их помещается два.
    assert client.http.searches == 2
    assert openalex.spent_credits() <= 25


def test_кошелёк_общий_для_клиента_и_коннектора_arxiv(monkeypatch, tmp_path):
    """Платит один ключ: ряд препринтов arXiv идёт через тот же индекс OpenAlex.

    Пока они не знали друг о друге, потолок соблюдался дважды по отдельности,
    то есть не соблюдался вовсе.
    """
    monkeypatch.setattr(openalex, "MAX_CREDITS", 12)
    monkeypatch.setattr(openalex, "SERIES_RESERVE", 0)
    ушло: list[dict] = []

    def fake_get(url, params=None, **kw):
        ушло.append(params or {})
        return _Resp(series({2026: 4}))

    monkeypatch.setattr(arxiv_mod._http, "get", fake_get)
    ax = arxiv_mod.ArxivSource()
    monkeypatch.setattr(ax.cache, "get", lambda k: None)
    monkeypatch.setattr(ax.cache, "set", lambda k, v: None)

    openalex.take(openalex.SEARCH_COST, "поиск клиента")     # 10 из 12
    ax._openalex_years("agentic payments", [2026])           # 1 — проходит
    ax._openalex_years("tokenized deposits", [2026])         # 1 — проходит
    ax._openalex_years("know your agent", [2026])            # уже не проходит

    assert len(ушло) == 2, "третий ряд обязан упереться в общий потолок"


def test_ряды_проходят_даже_когда_поиск_выбрал_всё(client, tmp_path, monkeypatch):
    """Заповедник для дешёвого: признаки важнее широкого поиска документов.

    Без него исчерпанный бюджет обнулял бы `openalex_*` и `arxiv_*` — два
    самых сильных положительных предиктора модели.
    """
    monkeypatch.setattr(openalex, "MAX_CREDITS", 30)
    monkeypatch.setattr(openalex, "SERIES_RESERVE", 20)
    src = source(client, tmp_path)

    # Поиску отведены первые 10 кредитов: ряд (1) + поиск (10) уже не влезают,
    # значит поиска не будет ни одного, а ряды пойдут дальше.
    for i in range(4):
        src.search(f"фраза {i}", 8)
    assert client.http.searches == 0

    ряды = [src.year_counts(f"термин {i}", YEARS) for i in range(10)]
    assert sum(1 for r in ряды if r) == 10, "ряды обязаны досчитаться до конца"


def test_ноль_снимает_потолок(client, tmp_path, monkeypatch):
    """Офлайновый пересчёт датасета — это десятки тысяч терминов, не один запрос."""
    monkeypatch.setattr(openalex, "MAX_CREDITS", 0)
    src = source(client, tmp_path)

    for i in range(20):
        src.search(f"фраза {i}", 8)

    assert client.http.searches == 20
    assert openalex.spent_credits() == 20 * 11     # счёт всё равно ведётся


# --- честность отчёта ------------------------------------------------------

def test_исчерпание_бюджета_не_считается_отказом(client, tmp_path, monkeypatch):
    """Источник исправен — это мы решили его больше не тревожить.

    Если писать такие пропуски в отказы, здоровый источник выглядел бы
    сломанным, а доля отказов в отчёте перестала бы что-либо значить.
    """
    monkeypatch.setattr(openalex, "MAX_CREDITS", 11)
    monkeypatch.setattr(openalex, "SERIES_RESERVE", 0)
    src = source(client, tmp_path)

    for i in range(5):
        src.search(f"фраза {i}", 8)

    assert src.health.failures == 0
    assert src.health.state == "ok"


def test_исчерпание_видно_в_реестре_здоровья(client, tmp_path, monkeypatch):
    """Жюри обязано видеть, что часть документов мы не запрашивали, и почему."""
    monkeypatch.setattr(openalex, "MAX_CREDITS", 11)
    monkeypatch.setattr(openalex, "SERIES_RESERVE", 0)
    src = source(client, tmp_path)
    окно = health.Window()

    for i in range(5):
        src.search(f"фраза {i}", 8)

    строка = окно.snapshot()["openalex"]
    assert строка["пропущено_по_лимиту"] >= 1
    assert "кредит" in строка["ограничен"]
    assert строка["доля_отказов"] == 0.0


def test_отказ_бюджета_не_кладёт_нули_в_кэш(client, tmp_path, monkeypatch):
    """Иначе следующий прогон — уже с деньгами — молча прочитал бы нули."""
    monkeypatch.setattr(openalex, "MAX_CREDITS", 1)
    monkeypatch.setattr(openalex, "SERIES_RESERVE", 0)
    openalex.take(1, "единственный кредит окна")
    src = source(client, tmp_path)

    # None — потолок выбран, ряда нет. Нули в этом месте означали бы
    # «публикаций нет» и уехали бы в признаки (ревизия 1, п. 4).
    assert src.year_counts("agentic payments", YEARS) is None
    assert src.search("agentic payments", 8) == []
    assert not list(tmp_path.iterdir()), "в кэш попали данные неотвеченного запроса"


# --- границы бюджета -------------------------------------------------------

def test_бюджет_открывается_на_каждый_запрос(client, tmp_path, monkeypatch):
    """Сервис живёт неделями; без сброса второй вопрос жюри остался бы без науки."""
    monkeypatch.setattr(openalex, "MAX_CREDITS", 11)
    monkeypatch.setattr(openalex, "SERIES_RESERVE", 0)
    src = source(client, tmp_path)

    for i in range(4):
        src.search(f"первый {i}", 8)
    assert client.http.searches == 1 and src.health.skipped_by_limit

    openalex.reset_budget()
    assert openalex.spent_credits() == 0
    assert src.health.skipped_by_limit == 0        # отметка снята вместе со сбросом

    for i in range(4):
        src.search(f"второй {i}", 8)
    assert client.http.searches == 2


def test_разбор_запроса_открывает_бюджет(monkeypatch):
    """Сброс висит на первом шаге запроса — там же, где у новостной ленты."""
    from ws import llm as llm_mod

    openalex.take(openalex.SEARCH_COST, "прошлый запрос")
    assert openalex.spent_credits() == openalex.SEARCH_COST

    llm_mod.reset_science_budget()

    assert openalex.spent_credits() == 0


# --- дешёвые ворота --------------------------------------------------------

def test_пустой_ряд_отменяет_поиск(client, tmp_path, monkeypatch):
    """Ряд за 1 кредит отвечает на тот же вопрос, что и поиск за 10.

    Замер по кэшу прогонов 20–21.09: из 544 названий кандидатов, чей ряд
    известен, пустых 200 (37 %); ни в одной из 240 проверенных записей поиск
    по фразе с пустым рядом не нашёл ничего.
    """
    monkeypatch.setattr(client.http, "reply", lambda p: series({}))
    src = source(client, tmp_path)

    assert src.search("quantum grid teleportation", 8) == []
    assert client.http.searches == 0, "за пустой ответ незачем платить десятикратно"
    assert openalex.spent_credits() == openalex.SERIES_COST


def test_непустой_ряд_ворота_пропускают(client, tmp_path, monkeypatch):
    """Ворота экономят кредиты, а не документы."""
    monkeypatch.setattr(client.http, "reply",
                        lambda p: series({2026: 12}) if p.get("group_by") else works(3))
    src = source(client, tmp_path)

    docs = src.search("agentic payments", 8)

    assert len(docs) == 3 and client.http.searches == 1


def test_отказ_ворот_не_отменяет_поиск(client, tmp_path, monkeypatch):
    """Собственная неудача ворот не имеет права стоить документов."""
    def reply(params):
        if params.get("group_by"):
            raise RuntimeError("индекс не ответил на ряд")
        return works(2)

    monkeypatch.setattr(client.http, "reply", reply)
    src = source(client, tmp_path)

    assert len(src.search("agentic payments", 8)) == 2


def test_ворота_бесплатны_на_готовом_ряде(client, tmp_path, monkeypatch):
    """Ряд кладут туда проверка фраз и признаки — поиск читает готовое."""
    monkeypatch.setattr(client.http, "reply",
                        lambda p: series({2026: 5}) if p.get("group_by") else works(1))
    src = source(client, tmp_path)

    src.year_counts("agentic payments", YEARS)      # ряд посчитан и лёг в кэш
    потрачено = openalex.spent_credits()
    src.search("agentic payments", 8)

    assert openalex.spent_credits() - потрачено == openalex.SEARCH_COST


# --- arXiv через индекс OpenAlex -------------------------------------------

def test_arxiv_не_ищет_когда_препринтов_нет(monkeypatch, tmp_path):
    """Работы в OpenAlex есть, а препринтов нет — так у 35 % названий (124 из 353).

    Ряд по годам признакам модели нужен в любом случае, поэтому заслон не
    добавляет запроса: он лишь делает дешёвый вопрос первым.
    """
    вызовы: list[dict] = []

    def fake_get(url, params=None, **kw):
        вызовы.append(params or {})
        return _Resp(series({}))

    monkeypatch.setattr(arxiv_mod._http, "get", fake_get)
    ax = arxiv_mod.ArxivSource()
    ax.cache.dir = tmp_path

    assert ax._openalex_search("agentic payments", 4) == []
    assert all(p.get("group_by") for p in вызовы), "поиска за 10 кредитов быть не должно"


def test_arxiv_запоминает_пустой_ответ(monkeypatch, tmp_path):
    """Иначе одна бесплодная фраза стоит 10 кредитов в каждом прогоне."""
    вызовы: list[dict] = []

    def fake_get(url, params=None, **kw):
        вызовы.append(params or {})
        return _Resp(series({2026: 3}) if (params or {}).get("group_by")
                     else {"results": []})

    monkeypatch.setattr(arxiv_mod._http, "get", fake_get)
    ax = arxiv_mod.ArxivSource()
    ax.cache.dir = tmp_path

    assert ax._openalex_search("agentic payments", 4) == []
    было = len(вызовы)
    assert ax._openalex_search("agentic payments", 4) == []
    assert len(вызовы) == было, "пустой ответ — тоже ответ, переспрашивать не за что"


def test_ворота_arxiv_читают_кэш_общего_индекса(monkeypatch, tmp_path):
    """Реестр источников отдаёт коннектору ОБЩИЙ экземпляр OpenAlex.

    Иначе ворота читали бы чужой (пустой) кэш рядов и стоили бы кредит вместо
    того, чтобы быть бесплатными.
    """
    from ws.sources.registry import build_sources

    sources = build_sources({"openalex", "arxiv"})
    assert sources["arxiv"].science is sources["openalex"]
