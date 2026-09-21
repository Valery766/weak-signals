"""Сводка расхода: во сколько обошёлся запрос и сколько бюджета осталось.

Повод. В ночь на 21.09.2026 прогоны выбрали весь бюджет OpenAlex — и дневной
лимит ключа (10 000 кредитов), и предоплату в 10 $. Расход при этом нигде не
показывался: ни в `/api/health`, ни в ответе на запрос, — и об исчерпании
команда узнала из отказов источника, то есть когда чинить было уже поздно.
На экспертизе 30.09–14.10 так нельзя: жюри не должно узнавать об исчерпании
бюджета из пустой выдачи.

Здесь проверяется, что расход виден и посчитан честно:

* рубли Яндекс.Поиска считаются по замеренной цене 0,49 ₽ за обращение;
* доллары OpenAlex пересчитываются в кредиты по тарифу 10 000 кредитов = $1;
* остаток бюджета берётся из заголовков ответа источника, а не выдумывается
  и не стоит лишнего платного запроса;
* в ответе на запрос показан расход ИМЕННО этого запроса, а не всё, что
  потрачено с запуска контейнера;
* бесплатный источник тоже попадает в сводку — с нулём рублей и с числом
  обращений, которые мы пропустили, чтобы не потерять адрес.

Сети нет: коннекторы подменены двойниками, заголовки задаёт тест.
"""

from __future__ import annotations

import pytest

import app as appmod
from ws import openalex as openalex_mod
from ws.sources import health


# --- двойники коннекторов --------------------------------------------------

class FakeHttp:
    """Двойник httpx.Client: от него нужны только event_hooks."""

    def __init__(self) -> None:
        self.event_hooks: dict = {"request": [], "response": []}


class FakeOpenAlexClient:
    """Двойник `ws.openalex.OpenAlex`: тратит доллары, помнит режим."""

    def __init__(self, cost_usd: float = 0.0, calls: int = 0, unavailable: str = "",
                 anonymous: bool = False, api_key: str = "secret") -> None:
        self.cost_usd = cost_usd
        self.calls = calls
        self.unavailable = unavailable
        self.anonymous = anonymous
        self.api_key = api_key
        self.client = FakeHttp()


class FakeOpenAlexSource:
    name = "OpenAlex"

    def __init__(self, **kw) -> None:
        self.client = FakeOpenAlexClient(**kw)


class FakeYandex:
    name = "Яндекс.Поиск"

    def __init__(self, requests_made: int = 0, max_requests: int = 40,
                 enabled: bool = True) -> None:
        self.requests_made = requests_made
        self.max_requests = max_requests
        self.enabled = enabled


class FakeResponse:
    def __init__(self, **headers: str) -> None:
        self.headers = dict(headers)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Счётчики живут на процесс — между тестами их быть не должно."""
    health.reset()
    appmod.OPENALEX_METER.clear()
    monkeypatch.setattr(appmod, "USD_RUB", 100.0)
    monkeypatch.setattr(appmod, "USD_RUB_IS_DEFAULT", True)
    yield
    health.reset()
    appmod.OPENALEX_METER.clear()


# --- деньги ----------------------------------------------------------------

def test_рубли_яндекса_считаются_по_цене_обращения():
    """0,49 ₽ за обращение — единственный источник, за который платим деньгами."""
    отчёт = appmod._spend_report({"yandex": FakeYandex(requests_made=10)})

    строка = отчёт["источники"]["yandex"]
    assert строка["обращений"] == 10
    assert строка["рублей"] == 4.9
    assert "0,49" in строка["цена"]
    assert отчёт["итого"]["рублей"] == 4.9


def test_доллары_опенальекса_переведены_в_кредиты():
    """Тариф 10 000 кредитов = $1,00: $0,05 — это 500 кредитов."""
    отчёт = appmod._spend_report({"openalex": FakeOpenAlexSource(cost_usd=0.05, calls=120)})

    строка = отчёт["источники"]["openalex"]
    assert строка["кредитов"] == 500
    assert строка["долларов"] == 0.05
    assert строка["обращений"] == 120
    assert строка["рублей"] == 5.0                  # по курсу из настройки
    assert отчёт["итого"]["кредитов"] == 500


def test_курс_помечен_как_настройка():
    """Курс доллара мы не замеряем — сводка обязана это признавать."""
    отчёт = appmod._spend_report({})
    assert отчёт["курс_доллара"] == 100.0
    assert отчёт["курс_по_умолчанию"] is True


def test_бесплатный_источник_виден_с_нулём_и_с_пропусками():
    """«Ни рубля» — не повод молчать: пропуски по лимиту жюри тоже касаются."""
    tracker = health.tracker("gnews", "Google News")
    for _ in range(22):
        tracker.ok()
    for _ in range(192):
        tracker.limited("исчерпан бюджет 30 обращений на запрос")

    отчёт = appmod._spend_report({})

    строка = отчёт["источники"]["gnews"]
    assert строка["обращений"] == 22
    assert строка["пропущено_по_лимиту"] == 192
    assert строка["рублей"] == 0.0
    assert "репутацией адреса" in строка["цена"]


# --- остаток бюджета -------------------------------------------------------

def test_остаток_бюджета_снят_с_заголовков_ответа():
    """Остаток приходит в каждом ответе OpenAlex — лишний платный запрос не нужен."""
    appmod._note_openalex_response(FakeResponse(**{
        "x-ratelimit-cost-usd": "0.001",
        "x-ratelimit-remaining-usd": "0.4231",
        "x-ratelimit-limit-usd": "1",
        "x-ratelimit-prepaid-remaining-usd": "3.5",
        "x-ratelimit-reset": "80647",
    }))

    бюджет = appmod._spend_report({"openalex": FakeOpenAlexSource()})["источники"]["openalex"]["бюджет"]

    assert бюджет["остаток_кредитов"] == 4231
    assert бюджет["лимит_кредитов"] == 10000
    assert бюджет["предоплата_долларов"] == 3.5
    assert бюджет["сброс_через_с"] == 80647
    assert бюджет["режим"] == "ключ" and бюджет["исчерпан"] is False


def test_молчание_источника_не_выдаётся_за_нулевой_остаток():
    """«Не сообщил» и «ноль» — разные вещи: спутать их значит соврать оператору."""
    бюджет = appmod._spend_report({"openalex": FakeOpenAlexSource()})["источники"]["openalex"]["бюджет"]
    assert "остаток_кредитов" not in бюджет
    assert "не сообщил" in бюджет["остаток"]


def test_исчерпанный_ключ_виден_в_бюджете():
    src = FakeOpenAlexSource(unavailable="HTTP 429 «Insufficient budget»", anonymous=True)
    бюджет = appmod._spend_report({"openalex": src})["источники"]["openalex"]["бюджет"]
    assert бюджет["исчерпан"] is True
    assert бюджет["режим"] == "анонимный пул"


def test_счётчик_вешается_один_раз():
    """Коннектор пересобирается на каждый прогрев — хуков от этого не должно множиться."""
    sources = {"openalex": FakeOpenAlexSource()}
    assert appmod._attach_openalex_meter(sources) is True
    assert appmod._attach_openalex_meter(sources) is True
    hooks = sources["openalex"].client.client.event_hooks["response"]
    assert hooks.count(appmod._note_openalex_response) == 1


def test_мусор_в_заголовке_не_считается_остатком():
    """Пустое и нечисловое значение — это «не сообщено», а не ноль."""
    appmod._note_openalex_response(FakeResponse(**{"x-ratelimit-remaining-usd": "",
                                                   "x-ratelimit-reset": "?"}))
    бюджет = appmod._spend_report({"openalex": FakeOpenAlexSource()})["источники"]["openalex"]["бюджет"]
    assert "остаток_кредитов" not in бюджет and "сброс_через_с" not in бюджет


# --- расход одного запроса -------------------------------------------------

def test_в_ответе_на_запрос_расход_именно_этого_запроса():
    """Иначе жюри увидит счёт за все запросы с запуска контейнера."""
    sources = {"yandex": FakeYandex(requests_made=8),
               "openalex": FakeOpenAlexSource(cost_usd=0.02, calls=50)}
    ledger = appmod.SpendLedger(sources)               # до прогона уже что-то потрачено

    sources["yandex"].requests_made = 12
    sources["openalex"].client.cost_usd = 0.03
    sources["openalex"].client.calls = 80

    отчёт = ledger.report()
    assert отчёт["окно"] == "за этот запрос"
    assert отчёт["источники"]["yandex"]["обращений"] == 4
    assert отчёт["источники"]["yandex"]["рублей"] == 1.96
    assert отчёт["источники"]["openalex"]["обращений"] == 30
    assert отчёт["источники"]["openalex"]["кредитов"] == 100


def test_обнуление_бюджета_в_середине_прогона_не_даёт_минуса():
    """У Яндекс.Поиска окно бюджета 15 минут: счётчик может обнулиться при нас."""
    sources = {"yandex": FakeYandex(requests_made=30)}
    ledger = appmod.SpendLedger(sources)
    sources["yandex"].requests_made = 5                # окно открылось заново

    отчёт = ledger.report()
    assert отчёт["источники"]["yandex"]["обращений"] == 5


def test_расход_дописывается_в_ответ_конвейера():
    sources = {"yandex": FakeYandex(requests_made=0)}
    ledger = appmod.SpendLedger(sources)
    sources["yandex"].requests_made = 3
    result = {"stats": {"documents": 12}}

    appmod._attach_spend(result, ledger)

    assert result["stats"]["documents"] == 12
    assert result["stats"]["расход"]["источники"]["yandex"]["рублей"] == 1.47


def test_сбой_учёта_не_ломает_ответ(monkeypatch):
    """Счёт денег — не главное: ответ жюри важнее любой сводки."""
    monkeypatch.setattr(appmod, "_raw_spend", lambda sources: (_ for _ in ()).throw(RuntimeError("сломалось")))
    ledger = appmod.SpendLedger({"yandex": FakeYandex()})
    result = {"stats": {"documents": 1}}

    appmod._attach_spend(result, ledger)

    assert "расход" not in result["stats"]


# --- /api/health -----------------------------------------------------------

def test_health_показывает_расход(monkeypatch):
    """Оператор стенда смотрит один эндпоинт — расход обязан быть в нём."""
    monkeypatch.setitem(appmod._RT, "sources", {"yandex": FakeYandex(requests_made=100)})
    monkeypatch.setattr(appmod, "db_factory", lambda: (_ for _ in ()).throw(RuntimeError("без базы")))
    monkeypatch.setattr(appmod, "ensure_workers", lambda: {"живых": 2, "поднято": 0, "ошибка": None})
    monkeypatch.setattr(appmod, "_reap_lost_jobs", lambda: [])

    body = appmod.json.loads(appmod.health().body)

    расход = body["расход"]
    assert расход["окно"] == "с запуска процесса"
    assert расход["источники"]["yandex"]["рублей"] == 49.0
    assert расход["итого"]["рублей"] == 49.0


# --- потолок кредитов на запрос и предупреждения ---------------------------

def test_кредиты_считает_коннектор_а_не_заголовки(monkeypatch):
    """Анонимный пул цену вызова в заголовке отдаёт не всегда, коннектор знает её всегда."""
    # Счётчик кредитов больше не модульный глобал `_spent`: он живёт в
    # контексте прогона (`ws.sources.runctx`), поэтому подменяем публичный
    # `spent_credits` — именно его и спрашивает сводка расхода.
    monkeypatch.setattr(openalex_mod, "spent_credits", lambda: 398)

    строка = appmod._spend_report({"openalex": FakeOpenAlexSource(cost_usd=0.0026)})["источники"]["openalex"]

    assert строка["кредитов"] == 398
    assert строка["долларов"] == 0.0398, "доллары обязаны сойтись с кредитами"
    assert строка["рублей"] == 3.98


def test_потолок_кредитов_на_запрос_виден(monkeypatch):
    """Дневной лимит бережёт сутки, потолок на запрос — один вопрос жюри."""
    monkeypatch.setattr(openalex_mod, "MAX_CREDITS", 1500, raising=False)
    monkeypatch.setattr(openalex_mod, "spent_credits", lambda: 400)

    бюджет = appmod._spend_report({"openalex": FakeOpenAlexSource()})["источники"]["openalex"]["бюджет"]

    assert бюджет["на_запрос_кредитов"] == 1500
    assert бюджет["израсходовано_в_окне"] == 400


def test_заповедник_для_рядов_виден_рядом_с_потолком(monkeypatch):
    """Выбранный потолок закрывает широкий поиск, но не признаки кандидатов.

    Без этой строки сводка читалась бы как «источник замолчал целиком», а
    замолкает он только для дорогих вызовов: последние кредиты потолка
    зарезервированы под ряды по годам, то есть под `openalex_*` и `arxiv_*`.
    """
    monkeypatch.setattr(openalex_mod, "MAX_CREDITS", 1500, raising=False)
    monkeypatch.setattr(openalex_mod, "SERIES_RESERVE", 400, raising=False)

    бюджет = appmod._spend_report({"openalex": FakeOpenAlexSource()})["источники"]["openalex"]["бюджет"]

    assert бюджет["заповедник_для_рядов"] == 400


def test_обеднённая_выдача_помечена_для_жюри():
    """Без научных рядов ТОП беднее — узнать об этом из ответа, а не из пустоты."""
    ledger = appmod.SpendLedger({"openalex": FakeOpenAlexSource(
        unavailable="HTTP 429 «Insufficient budget»")})
    result = {"stats": {"documents": 10}}

    appmod._attach_spend(result, ledger)

    плашка = result["stats"]["предупреждения_источников"]
    assert any("OpenAlex недоступен" in w and "arXiv" in w for w in плашка), плашка


def test_анонимный_пул_помечен_но_отказом_не_назван():
    ledger = appmod.SpendLedger({"openalex": FakeOpenAlexSource(anonymous=True)})
    appmod._note_openalex_response(FakeResponse(**{"x-ratelimit-remaining-usd": "0.06"}))
    result = {"stats": {}}

    appmod._attach_spend(result, ledger)

    плашка = result["stats"]["предупреждения_источников"]
    assert any("анонимном пуле" in w and "600 кредитов" in w for w in плашка), плашка
    assert not any("недоступен" in w for w in плашка)


def test_предупреждения_источников_не_затираются():
    """Плашку строит конвейер — дописываем в неё, а не поверх."""
    ledger = appmod.SpendLedger({"openalex": FakeOpenAlexSource(unavailable="429")})
    result = {"stats": {"предупреждения_источников": ["Google News недоступен: бан адреса"]}}

    appmod._attach_spend(result, ledger)

    плашка = result["stats"]["предупреждения_источников"]
    assert плашка[0].startswith("Google News") and len(плашка) == 2


def test_живой_бюджет_плашку_не_рисует():
    ledger = appmod.SpendLedger({"openalex": FakeOpenAlexSource()})
    appmod._note_openalex_response(FakeResponse(**{"x-ratelimit-remaining-usd": "0.9"}))
    result = {"stats": {}}

    appmod._attach_spend(result, ledger)

    assert "предупреждения_источников" not in result["stats"]


def test_реестр_уже_сказал_про_отказ_повтора_не_будет():
    """Две почти одинаковые строки в плашке читаются как две разные беды."""
    ledger = appmod.SpendLedger({"openalex": FakeOpenAlexSource(unavailable="HTTP 429")})
    result = {"stats": {"предупреждения_источников": [
        "OpenAlex недоступен: HTTP 429 «Insufficient budget» — исчерпан бюджет ключа"]}}

    appmod._attach_spend(result, ledger)

    плашка = result["stats"]["предупреждения_источников"]
    assert len(плашка) == 1, плашка
