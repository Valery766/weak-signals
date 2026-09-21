"""Правила, которые решают попадание сигналов организаторов в ТОП-15.

Заказчик проверяет сервис свободным запросом и сверяет выдачу с датасетом
(ответ организаторов 20.09.2026), поэтому главная метрика — сколько их
сигналов из области попадает в наш ТОП-15 по запросу этой области. Здесь
проверяются правки, сделанные по замеру этой метрики: поисковые фразы,
венчурный поток направления, неизвестные звёзды репозитория, одно понижение
за научность вместо двух и честная формулировка причины исключения.

Сеть не нужна: у каждого шага здесь свои заглушки.
"""

from __future__ import annotations

from datetime import date

import pytest

from ws import stage2
from ws.llm import LLM, MAX_TERMS
from ws.sources.base import CODE, MODEL, PUBLICATION


# --------------------------------------------------------------------------
# 1. Поисковые фразы: проверка по индексам решает ПОРЯДОК, а не состав
# --------------------------------------------------------------------------

class FakeLLM(LLM):
    """LLM, у которой оба шага разбора отвечают заранее заданным."""

    def __init__(self, terms):
        super().__init__(api_key="x", folder="y")
        self._terms = list(terms)

    def complete_json(self, step, system, user, max_tokens=3000, use_cache=True):
        return {"area": "другое", "topic_ru": "тема", "topic_en": "topic", "terms_en": []}

    def search_terms(self, topic_ru, topic_en, text, hint=()):
        return list(self._terms)


def _probe(confirmed: set[str]):
    """Проверка фразы по индексам: подтверждаем только перечисленные."""
    return lambda term: ({"OpenAlex": 7} if term in confirmed else {})


def test_неподтверждённые_фразы_занимают_свободные_места_поиска():
    """Индексы молчат о рыночных формулировках — но искать по ним всё равно надо.

    В шести прогонах 20.09.2026 ВСЕ подтверждённые фразы пришли из одного
    индекса публикаций, а снятыми оказывались ровно рыночные формулировки
    («liquid cooling AI rack», «sovereign AI cloud»). Поиск от этого сужался
    до академических тем, тогда как сигналы заказчика живут в венчурных
    новостях. Число фраз при этом не растёт: потолок MAX_TERMS тот же.
    """
    предложено = [f"фраза номер {i}" for i in range(MAX_TERMS + 6)]
    подтверждены = set(предложено[:3])

    data = FakeLLM(предложено).parse_query("запрос", probe=_probe(подтверждены))

    выбраны = data["terms_en"]
    assert len(выбраны) == MAX_TERMS, "потолок числа поисковых фраз не изменился"
    assert выбраны[:3] == предложено[:3], "подтверждённые фразы идут первыми"
    assert set(предложено[3:MAX_TERMS]) <= set(выбраны), "свободные места заняты остальными"
    # Отчёт о прогоне обязан показывать, какие фразы пошли в поиск без подтверждения.
    без_подтверждения = data["terms_probe"]["в поиске без подтверждения"]
    assert set(без_подтверждения) == set(выбраны) - подтверждены


def test_подтверждённых_фраз_хватило_и_неподтверждённые_не_берутся():
    """Когда индексы ответили по всем местам, непроверенным фразам места нет."""
    предложено = [f"фраза номер {i}" for i in range(MAX_TERMS + 6)]
    подтверждены = set(предложено[:MAX_TERMS])

    data = FakeLLM(предложено).parse_query("запрос", probe=_probe(подтверждены))

    assert len(data["terms_en"]) == MAX_TERMS
    assert set(data["terms_en"]) == подтверждены
    assert data["terms_probe"]["в поиске без подтверждения"] == []


# --------------------------------------------------------------------------
# 2. Венчурный поток самого направления
# --------------------------------------------------------------------------

class Recorder:
    def __init__(self, doc, name):
        self.doc, self.name = doc, name
        self.queries: list[str] = []

    def search(self, term, limit=20):
        self.queries.append(term)
        slug = "".join(ch if ch.isalnum() else "-" for ch in term)
        return [self.doc(f"{self.name}: {term}", url=f"https://{self.name}.test/{slug}")]


@pytest.fixture
def sources(doc):
    return {k: Recorder(doc, k) for k in ("gnews", "news", "techcrunch", "openalex")}


def test_новостную_ленту_спрашивают_о_венчурном_потоке_направления(sources, monkeypatch):
    """Узкая фраза находит компанию, только если мы угадали её подобласть.

    Замер 20.09.2026: 47 сигналов организаторов из 100 не встретились в
    собранных документах ни разу. При этом все сто размечены одинаково —
    названа компания и назван раунд или выход из стелса. Запрос по самому
    направлению берёт этот поток целиком и от угадывания подобластей не
    зависит.
    """
    monkeypatch.setattr(stage2, "WAVE2", {})

    stage2.harvest(sources, ["узкая фраза"], 2025, topic="edge AI")

    # Порядок запросов задают потоки, поэтому сравниваем составы.
    венчурные = sorted(q for q in sources["gnews"].queries if q.startswith("edge AI"))
    assert венчурные == sorted(f"edge AI{suf}" for suf in stage2.TOPIC_VENTURE)
    # Остальные источники лишних запросов не получают: это запросы к ленте.
    assert sources["openalex"].queries == ["узкая фраза"]


def test_без_тега_направления_берётся_первый_термин(sources, monkeypatch):
    """Разбор запроса тег не вернул — направление называет первая фраза."""
    monkeypatch.setattr(stage2, "WAVE2", {})

    stage2.harvest(sources, ["промышленный ИИ", "вторая фраза"], 2025)

    венчурные = sorted(q for q in sources["gnews"].queries
                       if q in {f"промышленный ИИ{suf}" for suf in stage2.TOPIC_VENTURE})
    assert венчурные == sorted(f"промышленный ИИ{suf}" for suf in stage2.TOPIC_VENTURE)
    # Вторая фраза направлением не считается: венчурных запросов по ней нет.
    assert not [q for q in sources["gnews"].queries
                if q in {f"вторая фраза{suf}" for suf in stage2.TOPIC_VENTURE}]


# --------------------------------------------------------------------------
# 3. Неизвестные звёзды репозитория — не «мало звёзд»
# --------------------------------------------------------------------------

def test_репозиторий_без_метаданных_о_звёздах_остаётся_практикой(doc):
    """Тот же репозиторий, найденный веб-поиском, приходит без числа звёзд.

    Считать его любительским — значит наказывать кандидата за то, каким
    путём мы нашли его код. Практическим подтверждением он остаётся, а вот
    первичным документом (на который можно опереть сигнал в одиночку) — нет:
    заметность неизвестными звёздами не доказана.
    """
    найден_поиском = doc("GitHub - ensemble-edge/conductor: edge-native orchestration",
                         source_type=CODE, source_name="Яндекс.Поиск · github.com",
                         trust_level=3, url="https://github.com/ensemble-edge/conductor")

    assert stage2.repo_stars(найден_поиском) is None
    assert stage2.amateur_repo(найден_поиском) is False
    assert stage2.notable_repo(найден_поиском) is False
    assert stage2.is_primary_doc(найден_поиском) is False


def test_учебный_репозиторий_любительский_и_без_звёзд(doc):
    """Учебное название решает само по себе: звёзды тут ничего не меняют."""
    курс = doc("awesome-robotics — a curated list", source_type=CODE,
               source_name="Яндекс.Поиск · github.com", trust_level=3,
               url="https://github.com/x/awesome-robotics")
    assert stage2.amateur_repo(курс) is True


@pytest.mark.parametrize("stars, любительский", [(58, True), (1200, False)])
def test_известные_звёзды_решают_как_раньше(doc, stars, любительский):
    repo = doc("org/project", source_type=CODE, source_name="GitHub", trust_level=3,
               url="https://github.com/org/project", extra={"stars": stars})
    assert stage2.amateur_repo(repo) is любительский
    assert stage2.notable_repo(repo) is (not любительский)
    assert stage2.is_primary_doc(repo) is (not любительский)


def test_владельцем_редакции_считается_только_заметный_репозиторий(doc):
    """Счёт независимых редакций от правки не изменился.

    Репозиторий без метаданных о звёздах отдельной редакцией не становится:
    заметность не доказана, а «github:владелец» редакцией и не является.
    """
    безымянный = doc("GitHub - team/lib", source_type=CODE, trust_level=3,
                     source_name="Яндекс.Поиск · github.com", url="https://github.com/team/lib")
    заметный = doc("org/project", source_type=CODE, trust_level=3, source_name="GitHub",
                   url="https://github.com/org/project", extra={"stars": 1200})
    новость = doc("Стартап привлёк раунд", source_name="Google News · Forbes")

    assert stage2.independent_publishers([безымянный, новость]) == 1
    assert stage2.independent_publishers([заметный, новость]) == 2


def test_карточка_модели_без_лайков_практикой_остаётся(doc):
    карточка = doc("org/model", source_type=MODEL, source_name="Яндекс.Поиск · huggingface.co",
                   trust_level=3, url="https://huggingface.co/org/model")
    assert stage2.amateur_repo(карточка) is False
    assert stage2.notable_repo(карточка) is False


# --------------------------------------------------------------------------
# 4. Одно понижение за научность вместо двух
# --------------------------------------------------------------------------

def _row(name, docs, probability=0.9, score=5):
    return {"name_en": name, "probability": probability, "score": score,
            "documents": [d.to_dict() for d in docs], "features": {}}


def test_научность_понижает_ранг_один_раз(doc):
    """Позиция без практики всегда имеет долю научных 1,0 — и получала ×0,25.

    Такого множителя не задумывало ни одно из двух правил: он получался сам,
    когда оба правила применялись подряд к одному и тому же свойству.
    """
    статьи = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                  trust_level=1, url=f"https://example.org/p{i}") for i in range(4)]
    строка = _row("mqtt enabled iot architecture", статьи)

    stage2.rank_included([строка], {})

    assert "нет практических подтверждений" in строка["rank_penalty"]
    assert "подтверждения преимущественно научные" not in строка["rank_penalty"]
    assert "paper_share" not in строка


def test_доля_научных_считается_там_где_практика_есть(doc):
    """При наличии практики доля научных говорит новое — и понижение остаётся."""
    статьи = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                  trust_level=1, url=f"https://example.org/p{i}") for i in range(3)]
    новость = doc("Стартап привлёк раунд", source_name="Google News · Forbes")
    строка = _row("robot foundation model", статьи + [новость])

    stage2.rank_included([строка], {})

    assert "нет практических подтверждений" not in (строка.get("rank_penalty") or "")
    assert "подтверждения преимущественно научные" in строка["rank_penalty"]
    assert строка["paper_share"] == 0.75


# --------------------------------------------------------------------------
# 5. Причина исключения называет то, что нашли на самом деле
# --------------------------------------------------------------------------

def _papers(doc, n, publisher="OpenAlex · Журнал {}"):
    return [doc(f"Работа {i}", source_type=PUBLICATION, source_name=publisher.format(i),
                trust_level=1, published="2024-01-01", url=f"https://example.org/w{i}")
            for i in range(n)]


def test_одна_работа_называется_единичной(doc, prediction):
    reason = stage2.exclusion_reason("continuous coherence security", prediction(0.4, label=0), {},
                                     _papers(doc, 2, "OpenAlex · Zenodo"),
                                     name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     today=date(2026, 9, 18))
    assert reason and reason.startswith("единичная научная работа")


def test_несколько_работ_единичной_не_называются(doc, prediction):
    """«Единичная научная работа: 7 публикаций» — причина, противоречащая себе.

    Решение правила прежнее: подтверждения вне науки нет, кандидат снимается.
    Меняется только формулировка, которую читает жюри.
    """
    reason = stage2.exclusion_reason("optical circuit switching", prediction(0.4, label=0), {},
                                     _papers(doc, 7),
                                     name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     today=date(2026, 9, 18))
    assert reason and reason.startswith("подтверждается только наукой: 7 разных работ")
    assert "ни одного подтверждения вне науки" in reason
