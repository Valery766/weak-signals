"""Время ответа, бюджеты новостей и адаптивная глубина (правки 24–25.09.2026).

Что здесь проверяется и почему:

1. **TechCrunch в подтверждениях — без синонимов.** Его общий на процесс шаг
   0,35 с задаёт длительность фазы «признаки и подтверждения»; синонимы стоили
   ~2 обращения на кандидата (≈ 150 с на прогон) и приносили меньше девяти
   подтверждений на 90 позиций ТОП-15. Название и компании остаются.
2. **Резерв новостных бюджетов под подтверждения.** Сбор, вторая волна и
   проверка фраз выбирали Google News и Яндекс.Поиск до шага подтверждений,
   и десять сигналов датасета уходили в «недостаточно подтверждений» без
   единого обращения к новостям. Резерв ставится после разбора запроса и
   снимается перед подтверждениями; подбюджеты проверки фраз он не трогает.
3. **Процессное разрешение следует за глубиной.** Глубокий прогон объявляет
   потолок Яндекса ×2 после разбора запроса, а сброс источника идёт внутри
   разбора: в финальных прогонах стенда 23.09.2026 каждый глубокий запрос
   сделал ровно 40 обращений вместо 80. Теперь разница доплачивается.
4. **Очередь подтверждений — по приоритету кандидата**, чтобы дефицитные
   обращения доставались сильным.
5. **Адаптивная глубина.** Второй одновременный глубокий прогон получает
   бюджеты ×1 и честную отметку в `stats`; дедлайн времени у него прежний.

Сети нет: источники, модель и экстрактор — заглушки соседних тестов.
"""

from __future__ import annotations

from collections import Counter

import pytest

from test_pipeline_budget import (ЛЛМ, Лента, Модель, ПамятныйКэш, ХОРОШАЯ_КАРТОЧКА,
                                  Экстрактор, документ, кандидат)
from ws import stage2
from ws.sources import gnews, runctx, yandex_search
from ws.sources.base import NEWS, SourceDoc


@pytest.fixture(autouse=True)
def чистый_прогон(monkeypatch):
    """Счётчики прогона и процесса — общие на процесс: каждый тест начинает с нуля."""
    runctx.reset_all()
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())
    yield
    runctx.reset_all()


# --------------------------------------------------------------------------
# 1. TechCrunch: название и компании, без синонимов
# --------------------------------------------------------------------------


class Источник:
    """Источник-заглушка: помнит, о чём его спрашивали."""

    def __init__(self):
        self.queries: list[str] = []

    def search(self, term, limit=20):
        self.queries.append(term)
        return [SourceDoc(title=f"{term} launches", url=f"https://x/{term}", published="2026-01-01",
                          source_name="Издание", source_type=NEWS, language="en", trust_level=2)]


def test_techcrunch_получает_название_и_компании_но_не_синонимы():
    источники = {k: Источник() for k in ("techcrunch", "news", "gnews", "openalex")}
    stage2.search_evidence(источники, "tokenized mmf", 4,
                           aliases=["tokenized money market", "tokenized mmf shares"],
                           companies=["Acme", "Beta", "Gamma"])
    assert "techcrunch" in stage2.EVIDENCE_NAME_AND_FIRMS
    # Поиск фраз параллельный; состав и кратность обращений — контракт,
    # порядок входа потоков в search — нет. Приоритет кандидатов проверяется отдельно.
    assert Counter(источники["techcrunch"].queries) == Counter(["tokenized mmf", "Acme", "Beta"]), \
        "TechCrunch: название и до двух компаний, синонимов нет"
    # Бесплатные новостные источники синонимы по-прежнему получают.
    фразы = Counter(["tokenized mmf", "tokenized money market", "tokenized mmf shares", "Acme", "Beta"])
    assert Counter(источники["news"].queries) == фразы
    assert Counter(источники["gnews"].queries) == фразы
    assert источники["openalex"].queries == ["tokenized mmf"], "науке — только название, как и было"


# --------------------------------------------------------------------------
# 2. Резерв новостных бюджетов под подтверждения
# --------------------------------------------------------------------------


def test_резерв_ставится_и_снимается_для_обоих_новостных_бюджетов():
    runctx.begin("запрос жюри")
    stage2.reserve_news_for_evidence(True)
    assert runctx.reserved(stage2.GNEWS_BUDGET_KEY) == stage2.GNEWS_EVIDENCE_RESERVE == 12
    ожидание = int(round(yandex_search.MAX_REQUESTS * stage2.YANDEX_EVIDENCE_SHARE))
    assert runctx.reserved(stage2.YANDEX_BUDGET_KEY) == ожидание == 36, "60 % от 60 обращений"
    # В глубоком режиме потолок Яндекса ×2 — резерв считается от него.
    runctx.set_depth(2.0)
    stage2.reserve_news_for_evidence(True)
    assert runctx.reserved(stage2.YANDEX_BUDGET_KEY) == 72
    stage2.reserve_news_for_evidence(False)
    assert runctx.reserved(stage2.GNEWS_BUDGET_KEY) == 0
    assert runctx.reserved(stage2.YANDEX_BUDGET_KEY) == 0


def test_резерв_без_прогона_ничего_не_делает():
    stage2.reserve_news_for_evidence(True)
    assert runctx.reserved(stage2.GNEWS_BUDGET_KEY) == 0
    assert runctx.reserved(stage2.YANDEX_BUDGET_KEY) == 0


def test_лента_отдаёт_сбору_восемнадцать_из_тридцати_а_подтверждениям_остальное():
    gnews.reset_budget()
    runctx.reserve(gnews.BUDGET_KEY, stage2.GNEWS_EVIDENCE_RESERVE)
    сбор = sum(gnews._take_slot("x", gnews.MAX_REQUESTS) for _ in range(gnews.MAX_REQUESTS))
    assert сбор == gnews.MAX_REQUESTS - 12 == 18
    runctx.reserve(gnews.BUDGET_KEY, 0)
    подтверждения = sum(gnews._take_slot("x", gnews.MAX_REQUESTS) for _ in range(gnews.MAX_REQUESTS))
    assert подтверждения == 12, "отложенное достаётся шагу подтверждений целиком"


def test_резерв_ленты_не_обнуляет_подбюджет_проверки_фраз():
    """У проверки фраз свой коннектор на 8 обращений: резерв в 12 из него не вычитается."""
    gnews.reset_budget()
    runctx.reserve(gnews.BUDGET_KEY, stage2.GNEWS_EVIDENCE_RESERVE)
    проверка = sum(gnews._take_slot("x", 8) for _ in range(20))
    assert проверка == 8


def _yandex(max_requests=None):
    return yandex_search.YandexSearch(api_key="k", folder_id="f", max_requests=max_requests)


def test_яндекс_отдаёт_сбору_сорок_процентов_потолка_прогона():
    gnews.reset_budget()                      # начало запроса, Яндекс сброшен подписчиком
    runctx.reserve(yandex_search.BUDGET_KEY, 36)
    источник = _yandex()
    сбор = sum(источник._take_slot("x") for _ in range(100))
    assert сбор == 24, "60 − 36: сбору и второй волне остаётся 40 %"
    runctx.reserve(yandex_search.BUDGET_KEY, 0)
    подтверждения = sum(источник._take_slot("x") for _ in range(100))
    assert подтверждения == 36


def test_резерв_яндекса_не_обнуляет_подбюджет_проверки_фраз():
    gnews.reset_budget()
    runctx.reserve(yandex_search.BUDGET_KEY, 36)
    проверка = sum(_yandex(max_requests=10)._take_slot("x") for _ in range(20))
    assert проверка == 10


# --------------------------------------------------------------------------
# 3. Глубокий прогон получает удвоенный потолок Яндекса и на уровне процесса
# --------------------------------------------------------------------------


def test_глубокий_прогон_получает_удвоенный_потолок_яндекса_не_только_на_бумаге():
    """Сброс внёс 60, глубина объявлена после — процессное разрешение доплачивается.

    Порядок как в сервисе: прогон начинает разбор запроса (первым сбрасывается
    Google News, Яндекс подписан на начало запроса и сбрасывается один раз),
    глубина ставится в `run_query` уже после разбора.
    """
    gnews.reset_budget()                      # начало запроса: подписчики, в том числе Яндекс
    assert runctx.granted(yandex_search.BUDGET_KEY) == yandex_search.MAX_REQUESTS
    runctx.set_depth(2.0)                     # как в run_query: сразу после разбора
    источник = _yandex()
    assert sum(источник._take_slot("x") for _ in range(200)) == 2 * yandex_search.MAX_REQUESTS == 120
    assert runctx.granted(yandex_search.BUDGET_KEY) == 120


def test_доплата_разрешения_идёт_один_раз_и_не_ломает_обычный_прогон():
    gnews.reset_budget()                      # начало запроса, Яндекс сброшен подписчиком
    источник = _yandex()
    assert sum(источник._take_slot("x") for _ in range(200)) == yandex_search.MAX_REQUESTS
    assert runctx.granted(yandex_search.BUDGET_KEY) == yandex_search.MAX_REQUESTS
    # Второй запрос того же потока: разрешение растёт ровно на свой потолок.
    gnews.reset_budget()
    assert runctx.granted(yandex_search.BUDGET_KEY) == 2 * yandex_search.MAX_REQUESTS


# --------------------------------------------------------------------------
# 4. Очередь подтверждений — по приоритету
# --------------------------------------------------------------------------


def test_очередь_подтверждений_база_знаний_первой_затем_по_приоритету_и_имени():
    cands = [{"name_en": "weak", "knowledge_base": None}, {"name_en": "strong"},
             {"name_en": "kb one", "knowledge_base": {"id": "pos-1"}}, {"name_en": "mid b"},
             {"name_en": "mid a"}]
    priority = {"weak": 0.1, "strong": 0.9, "mid a": 0.5, "mid b": 0.5}
    assert [c["name_en"] for c in stage2.evidence_order(cands, priority)] == \
        ["kb one", "strong", "mid a", "mid b", "weak"]


# --------------------------------------------------------------------------
# 5. Конвейер: резервы по шагам и адаптивная глубина
# --------------------------------------------------------------------------


class ЛентаСоСчётчиком(Лента):
    """Помнит, какой резерв стоял в момент каждого обращения."""

    def __init__(self, docs):
        super().__init__(docs)
        self.резервы: list[tuple[int, int]] = []

    def search(self, term, limit=20):
        self.резервы.append((runctx.reserved(stage2.GNEWS_BUDGET_KEY),
                             runctx.reserved(stage2.YANDEX_BUDGET_KEY)))
        return super().search(term, limit)


def прогон(monkeypatch, имена, **kw):
    """`run_query` на заглушках; прогон уже начат, чтобы резервы и глубина действовали."""
    docs = []
    кандидаты = [кандидат(имя) for имя in имена]
    for c in кандидаты:
        c["docs"] = []
        for i in range(2):
            c["docs"].append(len(docs))
            docs.append(документ(f"{c['name_en']} launches in production, round {i}", len(docs) + 1))
    лента = ЛентаСоСчётчиком(docs)
    лог: list[str] = []
    runctx.begin("запрос жюри")
    res = stage2.run_query("перспективный финтех", ЛЛМ(кандидаты, карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": лента}, Экстрактор(), Модель(), top=2, progress=лог.append, **kw)
    return res, лог, лента


def test_резервы_стоят_на_сборе_и_сняты_на_подтверждениях(monkeypatch):
    res, _, лента = прогон(monkeypatch, ["agentic payments"], deep=True)
    assert res["trends"], "прогон должен дойти до выдачи"
    резервы_ленты = [g for g, _ in лента.резервы]
    assert 12 in резервы_ленты and 0 in резервы_ленты, "сначала резерв стоит, потом снят"
    assert резервы_ленты == sorted(резервы_ленты, reverse=True), "резерв снимается один раз — перед подтверждениями"
    assert 72 in [y for _, y in лента.резервы], "Яндекс: 60 % от 120 в глубоком режиме"
    assert runctx.reserved(stage2.GNEWS_BUDGET_KEY) == 0


def test_адаптивная_глубина_отмечена_в_ответе_и_в_логе(monkeypatch):
    res, лог, _ = прогон(monkeypatch, ["agentic payments"], deep=True, depth=1.0)
    assert res["stats"]["режим"] == "глубокий поиск" and res["stats"]["глубокий_поиск"] is True
    assert res["stats"]["глубина"] == 1.0
    assert "другой глубокий запрос" in res["stats"]["глубина_снижена"]
    assert any("стенд считает другой запрос" in s and "×1 вместо ×2" in s for s in лог)


def test_глубокий_прогон_без_соседа_идёт_на_полных_бюджетах(monkeypatch):
    res, лог, _ = прогон(monkeypatch, ["agentic payments"], deep=True)
    assert res["stats"]["глубина"] == stage2.DEEP_DEPTH == 2.0
    assert "глубина_снижена" not in res["stats"]
    assert any(s.startswith("Глубокий поиск: бюджеты ×2") for s in лог)


@pytest.mark.parametrize("depth, ожидание", [(5.0, 2.0), (0.5, 1.0), (1.5, 1.5)])
def test_множитель_зажат_между_единицей_и_полной_глубиной(monkeypatch, depth, ожидание):
    res, _, _ = прогон(monkeypatch, ["agentic payments"], deep=True, depth=depth)
    assert res["stats"]["глубина"] == ожидание


def test_в_обычном_режиме_глубина_не_действует(monkeypatch):
    res, лог, _ = прогон(monkeypatch, ["agentic payments"], deep=False, depth=1.0)
    assert res["stats"]["режим"] == "обычный" and res["stats"]["глубина"] == 1.0
    assert "глубина_снижена" not in res["stats"]
    assert not any("Глубокий поиск" in s for s in лог)


# --------------------------------------------------------------------------
# 6. Арифметика обещания «до 20 минут»
# --------------------------------------------------------------------------


def test_дедлайны_укладываются_в_предел_задания_стенда():
    """1000 + 60 (канонизация) + 90 (карточки) + 10 (хвост) < 1260 — иначе жюри
    видит «ошибку по таймауту» вместо ответа."""
    import app as appmod

    худший = stage2.DEEP_PIPELINE_S + 60 + stage2.CARD_BUDGET_S + 10
    assert худший == 1160
    assert худший < appmod.QUERY_TIMEOUT_S == 1260
    assert stage2.DEEP_PIPELINE_S > stage2.PIPELINE_BUDGET_S, "глубокий дедлайн не короче обычного"
    assert stage2.DEEP_PIPELINE_S <= 20 * 60, "ожидаемый худший ответ — в пределах 20 минут"


def test_потоки_к_модели_не_превышают_квоту_каталога():
    """10 одновременных сессий генерации на все модели при двух дорожках стенда."""
    import app as appmod
    from ws import llm as llm_mod

    assert stage2.CARD_WORKERS * appmod.QUERY_WORKERS <= 10
    assert llm_mod.EXTRACT_WORKERS * appmod.QUERY_WORKERS <= 10
