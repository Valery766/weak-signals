"""Потолок обращений к Google News: сколько раз за запрос можно тревожить адрес.

Зачем правило. Замер соседней сессии на боевой ВМ 20.09.2026: один
пользовательский запрос этапа 2 делал 291 обращение к новостной ленте
(кандидаты и подтверждения × два языка), а адрес ВМ выдерживает около одного
обращения в минуту. После такой пачки Google отдаёт страницу «Sorry» сразу
всем соединениям, и источник выключается целиком — то есть на экспертизе
30.09–14.10 лента умерла бы на первом же запросе жюри.

Никаким транспортом это не лечится: дело не в соединениях, а в объёме.
Лечится счётчиком — жёстким потолком обращений на пользовательский запрос
(`gnews.MAX_REQUESTS`), таким же, как `WS_YANDEX_SEARCH_MAX` у Яндекс.Поиска,
только бережём не кошелёк, а репутацию адреса.

Здесь проверяется пять вещей:

* потолок соблюдается и считается общим на процесс (адрес-то один);
* попадание в кэш обращением не считается — повтор вопроса адрес не тревожит;
* исчерпание бюджета НЕ отказ: доля отказов не портится, а в реестре здоровья
  появляется честная отметка «ограничен», которую видно в `/api/health`;
* бюджет открывается заново на каждый пользовательский запрос;
* у шагов есть подбюджеты, поэтому проверка фраз не съедает запас сбора.

Сети нет: клиент httpx подменён двойником.
"""

from __future__ import annotations

import pytest

from ws.sources import gnews, health

FEED = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>test</title>
<item>
  <title>Acme raised $20M for agentic payments - Reuters</title>
  <link>https://news.google.com/rss/articles/abc</link>
  <pubDate>Mon, 15 Sep 2026 10:00:00 GMT</pubDate>
  <description>Acme raised a round</description>
  <source url="https://reuters.com">Reuters</source>
</item>
</channel></rss>"""


class _Response:
    def __init__(self, status_code: int, content: bytes = b""):
        self.status_code = status_code
        self.content = content


class FakeClient:
    """Двойник клиента: всегда отдаёт ленту и считает обращения."""

    def __init__(self):
        self.calls: list[str] = []
        self.is_closed = False

    def get(self, url: str):
        self.calls.append(url)
        return _Response(200, FEED)

    def close(self):
        self.is_closed = True


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    health.reset()
    gnews.reset_client()
    gnews.reset_budget()
    monkeypatch.setattr(gnews.time, "sleep", lambda _s: None)
    monkeypatch.setattr(gnews, "_pace", lambda: None)
    yield
    gnews.reset_client()
    gnews.reset_budget()
    health.reset()


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(gnews, "_new_client", lambda: fake)
    gnews.reset_client()
    return fake


def source(tmp_path, **kw) -> gnews.GoogleNews:
    src = gnews.GoogleNews(ttl_hours=12, **kw)
    src.cache.dir = tmp_path
    src.stale_cache.dir = tmp_path
    return src


# --- сам потолок -----------------------------------------------------------

def test_после_потолка_в_сеть_не_ходим(client, tmp_path, monkeypatch):
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 5)
    src = source(tmp_path)

    for i in range(9):
        src.search(f"фраза {i}", 10)

    assert len(client.calls) == 5
    assert gnews.spent_requests() == 5


def test_потолок_общий_на_все_экземпляры(client, tmp_path, monkeypatch):
    """Адрес один, поэтому и запас один: сбор, проверка фраз и подтверждения
    берут обращения из общего кошелька, а не каждый из своего."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 4)
    сбор, проверка = source(tmp_path), source(tmp_path)

    for i in range(3):
        сбор.search(f"сбор {i}", 10)
    for i in range(3):
        проверка.search(f"проверка {i}", 10)

    assert len(client.calls) == 4


def test_повтор_из_кэша_обращением_не_считается(client, tmp_path, monkeypatch):
    """Повторный вопрос адрес не тревожит, значит и бюджета стоить не должен."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 3)
    src = source(tmp_path)

    for _ in range(5):
        src.search("agentic payments", 10)

    assert len(client.calls) == 1
    assert gnews.spent_requests() == 1


def test_две_ленты_стоят_двух_обращений(client, tmp_path, monkeypatch):
    """Почему по умолчанию лента одна: каждый язык — отдельное обращение."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 30)
    обе = source(tmp_path, languages=("en", "ru"))

    обе.search("agentic payments", 10)

    assert len(client.calls) == 2
    assert gnews.spent_requests() == 2


def test_по_умолчанию_спрашиваем_только_английскую_ленту(client, tmp_path):
    """Русскую часть картины дают Яндекс.Поиск и русские RSS-ленты."""
    src = source(tmp_path)
    assert src.languages == ("en",)

    src.search("agentic payments", 10)

    assert len(client.calls) == 1
    assert "hl=en-US" in client.calls[0]


# --- честность отчёта ------------------------------------------------------

def test_исчерпание_бюджета_не_считается_отказом(client, tmp_path, monkeypatch):
    """Источник исправен — это мы решили его больше не тревожить.

    Если писать такие пропуски в отказы, здоровый источник выглядел бы
    сломанным, а доля отказов в отчёте перестала бы что-либо значить.
    """
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 2)
    src = source(tmp_path)

    for i in range(6):
        src.search(f"фраза {i}", 10)

    assert src.health.failures == 0
    assert src.health.attempts == 2
    assert src.health.state == "ok"


def test_исчерпание_видно_в_реестре_здоровья(client, tmp_path, monkeypatch):
    """Жюри обязано видеть, что часть новостей мы не запрашивали, и почему."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 2)
    src = source(tmp_path)
    окно = health.Window()

    for i in range(5):
        src.search(f"фраза {i}", 10)

    строка = окно.snapshot()["gnews"]
    assert строка["обращений"] == 2
    assert строка["пропущено_по_лимиту"] == 3
    assert "бюджет" in строка["ограничен"]
    assert строка["доля_отказов"] == 0.0


def test_источник_попадает_в_отчёт_даже_если_в_сеть_не_ходил(client, tmp_path, monkeypatch):
    """«Ни одного обращения, потому что бюджет исчерпан» — это тоже факт."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 0)
    src = source(tmp_path)
    окно = health.Window()

    src.search("agentic payments", 10)

    строка = окно.snapshot()["gnews"]
    assert строка["обращений"] == 0 and строка["пропущено_по_лимиту"] == 1


def test_при_исчерпании_отдаём_просроченный_кэш(client, tmp_path, monkeypatch):
    """Лучше новости недельной давности с пометкой, чем пустой раздел."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 1)
    src = source(tmp_path)
    src.search("agentic payments", 10)          # положили в кэш
    src.cache.ttl = 0.0000001                   # запись протухла
    gnews.reset_budget()
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 0)

    docs = src.search("agentic payments", 10)

    assert docs and docs[0].title.startswith("Acme raised")
    assert src.health.stale_answers == 1


# --- границы бюджета -------------------------------------------------------

def test_бюджет_открывается_на_каждый_запрос(client, tmp_path, monkeypatch):
    """Сервис живёт неделями; без сброса второй запрос жюри остался бы без новостей."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 2)
    src = source(tmp_path)

    for i in range(4):
        src.search(f"первый {i}", 10)
    assert gnews.spent_requests() == 2 and src.health.skipped_by_limit == 2

    gnews.reset_budget()
    assert gnews.spent_requests() == 0
    assert src.health.skipped_by_limit == 0     # отметка снята вместе со сбросом

    for i in range(4):
        src.search(f"второй {i}", 10)

    assert len(client.calls) == 4               # по два живых обращения на запрос


def test_подбюджет_шага_меньше_общего(client, tmp_path, monkeypatch):
    """Проверка поисковых фраз идёт первой и не имеет права съесть весь запас."""
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 10)
    проверка = source(tmp_path, max_requests=3)
    сбор = source(tmp_path)

    for i in range(6):
        проверка.search(f"probe {i}", 10)
    израсходовано_проверкой = gnews.spent_requests()
    for i in range(6):
        сбор.search(f"harvest {i}", 10)

    # Проверке досталось три обращения — её подбюджет; остальное осталось сбору.
    assert израсходовано_проверкой == 3
    assert sum(1 for u in client.calls if "probe" in u) == 3
    assert sum(1 for u in client.calls if "harvest" in u) == 6


def test_подбюджет_не_поднимает_общий_потолок(client, tmp_path, monkeypatch):
    monkeypatch.setattr(gnews, "MAX_REQUESTS", 2)
    src = source(tmp_path, max_requests=50)

    for i in range(5):
        src.search(f"фраза {i}", 10)

    assert len(client.calls) == 2
