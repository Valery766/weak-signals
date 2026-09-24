"""Порядок выдачи этапа 2: ранг позиции и потолок кандидатов.

Здесь собраны правила, которые отвечают на один замер. Заказчик проверяет
решение свободным запросом по области своего датасета и сверяет нашу выдачу
со своими сигналами этой области. На замере 20.09.2026 по шести областям
двадцать сигналов организаторов дошли до кандидатов, но в ТОП-15 не попали,
и семь из двадцати потерялись не на правилах исключения, а на порядке:

  * пять были включены в выдачу, но стояли ниже пятнадцатого места;
  * два были срезаны потолком в сорок кандидатов, ни разу не дойдя
    до расчёта признаков.

Разбор показал две причины, и обе — свойства кода, а не данных.

Первая: ранг складывался из вероятности модели, балла по методике и числа
типов источников, после чего делился на понижения-множители. Понижение «нет
практических подтверждений» срабатывало у половины включённых строк, и весь
хвост списка сжимался в полосу 0,16…0,45, где порядок решало округление.
Свежесть подтверждений, число независимых редакций, венчурный след и узость
названия — то, чем сигнал организаторов отличается от наполнителя, — в ранге
не участвовали вовсе.

Вторая: порядок кандидатов до расчёта признаков знал ровно одно число —
из скольких документов кандидат выписан, — а оно у большинства равно единице
(в области Edge — у 43 кандидатов из 65). Внутри этих двух третей список
сортировался ПО АЛФАВИТУ, и потолок резал по первой букве имени.

Тесты детерминированные, без сети, LLM и обученной модели. Фикстура `doc` —
из tests/conftest.py; даты везде заданы явно, чтобы результат не менялся
завтра.
"""

from __future__ import annotations

from datetime import date

import pytest

from ws import stage2
from ws.sources.base import CODE, COMPANY, NEWS, PREPRINT, PUBLICATION, REPORT

TODAY = date(2026, 9, 20)


def _row(name, docs, probability=0.9, score=5, features=None, companies=None):
    return {"name_en": name, "probability": probability, "score": score,
            "documents": [d.to_dict() if hasattr(d, "to_dict") else d for d in docs],
            "features": features or {}, "companies": list(companies or [])}


# --- свежесть подтверждений -----------------------------------------------

def test_evidence_freshness_counts_only_dated_documents(doc):
    """Свежесть — доля подтверждений за последние 18 месяцев.

    У части лент даты нет вовсе, и штрафовать за это кандидата не за что:
    документ без даты не идёт ни в числитель, ни в знаменатель, а если дат
    нет ни у одного подтверждения — слагаемое берётся нейтральным.
    """
    fresh = doc("Свежая заметка", published="2026-06-01")
    stale = doc("Старая заметка", published="2019-01-01")
    undated = doc("Заметка без даты", published=None)

    assert stage2.evidence_freshness([fresh, fresh], TODAY) == 1.0
    assert stage2.evidence_freshness([stale, stale], TODAY) == 0.0
    assert stage2.evidence_freshness([fresh, stale], TODAY) == 0.5
    assert stage2.evidence_freshness([fresh, undated], TODAY) == 1.0
    # Дат нет вовсе — свежесть неизвестна, а не равна нулю: ноль означал бы
    # «технология старая», а это утверждение, которого мы не проверяли.
    assert stage2.evidence_freshness([undated], TODAY) == stage2.RANK_FRESH_UNKNOWN
    assert stage2.evidence_freshness([], TODAY) == stage2.RANK_FRESH_UNKNOWN


def test_evidence_freshness_horizon_is_eighteen_months(doc):
    """Граница горизонта — ровно `RANK_FRESH_DAYS`, без «почти свежих»."""
    inside = TODAY.toordinal() - stage2.RANK_FRESH_DAYS
    outside = inside - 1
    assert stage2.evidence_freshness(
        [doc("на границе", published=date.fromordinal(inside).isoformat())], TODAY) == 1.0
    assert stage2.evidence_freshness(
        [doc("за границей", published=date.fromordinal(outside).isoformat())], TODAY) == 0.0


# --- венчурный след и узость названия --------------------------------------

def test_venture_trace_saturates_and_survives_missing_features():
    """Венчурный след — 0…1; у кандидата без признаков он равен нулю, а не ломает ранг."""
    assert stage2.venture_trace({}) == 0.0
    assert stage2.venture_trace({"venture": None}) == 0.0
    assert stage2.venture_trace({"venture": "мусор"}) == 0.0
    assert 0.0 < stage2.venture_trace({"venture": 1.0}) < 1.0
    assert stage2.venture_trace({"venture": 99.0}) == 1.0


@pytest.mark.parametrize("name, narrow, why", [
    ("industrial time series foundation models", 1.0, "три конкретных слова сверх направления"),
    ("industrial foundation models", 2 / 3, "зонтичный термин: слов меньше"),
    ("industrial ai platform", 0.0, "одни слова-обёртки и слова направления"),
    ("why industrial ai will change manufacturing in 2026", 0.0, "это газетная шапка, а не термин"),
])
def test_name_narrowness(name, narrow, why):
    """Узость названия: сигнал стоит на ступень ниже зонтичного термина."""
    assert stage2.name_narrowness(name, {"industrial", "ai"}) == pytest.approx(narrow), why


# --- ранг позиции ----------------------------------------------------------

def test_rank_weights_sum_to_one_and_perfect_row_scores_one(doc):
    """Ранг остаётся долей: понижения-множители сохраняют смысл «во столько раз ниже».

    Одиннадцать слагаемых в сумме дают ровно 1,0, и строка, у которой все
    они насыщены, — в том числе шесть первичных документов
    (`RANK_PRIMARY_FULL`), — получает ранг 1,0 без единого понижения.
    """
    weights = (stage2.RANK_W_PROB + stage2.RANK_W_SCORE + stage2.RANK_W_KINDS
               + stage2.RANK_W_PUBS + stage2.RANK_W_FRESH + stage2.RANK_W_VENTURE
               + stage2.RANK_W_NARROW + stage2.RANK_W_POOL + stage2.RANK_W_TRACE
               + stage2.RANK_W_EVENT + stage2.RANK_W_PRIMARY)
    assert weights == pytest.approx(1.0)

    docs = [doc("Новость", source_type=NEWS, source_name=f"RSS · Издание {i}",
                published="2026-08-01") for i in range(4)]
    docs += [doc("Патент", source_type=stage2.PATENT, source_name="EPO", published="2026-08-01"),
             doc("Репозиторий", source_type=CODE, source_name="GitHub",
                 url="https://github.com/acme/thing", published="2026-08-01",
                 extra={"stars": 900}),
             doc("Noetive", source_type=COMPANY, source_name="Y Combinator",
                 published="2026-08-01"),
             doc("Отчёт", source_type=REPORT, source_name="Аналитические отчёты · McKinsey",
                 published="2026-08-01", trust_level=1)]
    row = _row("tokenized deposit collateral", docs, probability=1.0, score=7,
               features={"venture": 9.0, "github_total": 5.0, "openalex_total": 5.0},
               companies=["Noetive"])
    stats = {"tokenized deposit collateral": {"doc_n": 9, "doc_pub": 5}}

    stage2.rank_included([row], stats, {"fintech"}, TODAY)

    # четыре заметки уровня 2, патент, заметный репозиторий и карточка компании —
    # первичных документов не меньше `RANK_PRIMARY_FULL`, слагаемое насыщено
    assert len(stage2.real_primary_docs(row["name_en"], row["documents"],
                                        row["companies"])) >= stage2.RANK_PRIMARY_FULL
    assert row["rank_score"] == pytest.approx(1.0)
    assert row.get("rank_penalty") is None


def test_primary_documents_are_a_rank_term_saturating_at_six(doc):
    """Число первичных документов — слагаемое ранга с насыщением на шести.

    Слабый сигнал по определению методологов — узкая технология с научными
    и практическими подтверждениями; число первичных документов (публикация,
    патент, заметный репозиторий, заметка уровня 1–2) — прямая мера этого.
    Вес взят из слагаемого вероятности, которое среди уже включённых строк
    сигналы не различает (замер 24.09.2026: 0,504 против 0,60 у первичных).
    Насыщение на `RANK_PRIMARY_FULL` = 6: объединённая канонизацией позиция
    несёт до двенадцати документов, и без потолка слагаемое награждало бы
    склейку, а не технологию.
    """
    def строка(n_primary: int) -> dict:
        # Восемь заметок разных редакций; первичные — уровня доверия 2, остальные —
        # пересказы уровня 4. Тип источника, число редакций, свежесть и практика
        # у всех строк одни и те же, понижений нет: разница ранга — только
        # слагаемое первичных документов.
        docs = [doc(f"Заметка {i}", source_type=NEWS, trust_level=2 if i < n_primary else 4,
                    source_name=f"RSS · Издание {i}", published="2026-06-01")
                for i in range(8)]
        return _row("tactile sensing skins", docs, probability=0.9, score=5)

    rows = {n: строка(n) for n in (1, 3, 6, 8)}
    stats = {"tactile sensing skins": {"doc_n": 4, "doc_pub": 3}}
    stage2.rank_included(list(rows.values()), stats, {"robotics"}, TODAY)
    assert all(r.get("rank_penalty") is None for r in rows.values())
    шаг = stage2.RANK_W_PRIMARY / stage2.RANK_PRIMARY_FULL
    assert rows[3]["rank_score"] - rows[1]["rank_score"] == pytest.approx(2 * шаг, abs=2e-4)
    assert rows[6]["rank_score"] - rows[3]["rank_score"] == pytest.approx(3 * шаг, abs=2e-4)
    # насыщение: седьмой и восьмой первичные документы ранга уже не прибавляют
    assert rows[8]["rank_score"] == pytest.approx(rows[6]["rank_score"], abs=1e-4)


@pytest.mark.parametrize("pubs, multiplier, why", [
    (2, 0.6, "минимум ТЗ — две редакции: понижение самое сильное"),
    (4, 0.7, "две редакции сверх минимума — по 0,05 за каждую"),
    (7, 0.85, "потолок: пять редакций сверх минимума дали бы 0,85 ровно"),
    (12, 0.85, "выше потолка множитель не растёт: пересказы не заменяют первичного документа"),
])
def test_lowered_trust_softens_with_independent_newsrooms(doc, pubs, multiplier, why):
    """Отметка о пониженной доверенности остаётся, а её сила зависит от числа редакций.

    ТЗ требует отметку при любом числе независимых редакций, но семь изданий,
    независимо пишущих об одном и том же, — не то же самое, что два: множитель
    растёт от `NO_PRIMARY_RANK` = 0,6 при минимуме ТЗ на `NO_PRIMARY_STEP` = 0,05
    за каждую редакцию сверх него до потолка `NO_PRIMARY_SOFT` = 0,85.
    Замер 24.09.2026 на шести сохранённых прогонах: +1 сигнал методологов
    в ТОП («ai red teaming», семь редакций), потерянных нет.
    """
    assert stage2.AGGREGATOR_MIN_PUBS == 2, "тест написан для минимума ТЗ в две редакции"
    docs = [doc(f"Заметка {i}", source_type=NEWS, trust_level=3,
                source_name=f"Google News · Издание {i}", url=f"https://news.google.com/{i}",
                published="2026-06-01") for i in range(pubs)]
    row = _row("ai red teaming", docs, probability=0.9, score=5)
    stage2.rank_included([row], {"ai red teaming": {"doc_n": 4, "doc_pub": 3}}, {"ai", "security"}, TODAY)

    assert "пониженная доверенность" in row["rank_penalty"], why
    assert f"{pubs} независимых редакций" in row["rank_penalty"]
    assert f"множитель {multiplier:.2f}" in row["rank_penalty"]
    # других понижений у строки нет: практика (заметки) есть, науки нет, имя узкое
    assert row["rank_multiplier"] == pytest.approx(multiplier), why


def test_lowered_trust_at_the_minimum_is_still_the_floor(doc):
    """Мягкая доверенность не ослабляет предел понижений.

    При минимуме ТЗ (две редакции) множитель доверенности — прежние 0,6, и
    вместе с «нет практических подтверждений» (0,85) произведение упирается
    в `RANK_PENALTY_FLOOR` = 0,6 ровно так же, как до смягчения: предел равен
    самому сильному понижению, а не мягкому потолку.
    """
    docs = [doc(f"Статья {i}", source_type=PUBLICATION, trust_level=3,
                source_name=f"OpenAlex · Журнал {i}", published="2026-06-01") for i in range(2)]
    row = _row("agent identity verification", docs, probability=0.9, score=5)
    stage2.rank_included([row], {"agent identity verification": {"doc_n": 4, "doc_pub": 3}},
                         {"fintech"}, TODAY)
    assert "нет практических подтверждений" in row["rank_penalty"]
    assert "пониженная доверенность" in row["rank_penalty"]
    assert "2 независимых редакций, множитель 0.60" in row["rank_penalty"]
    assert row["rank_multiplier"] == pytest.approx(stage2.RANK_PENALTY_FLOOR)


def test_fresh_signal_with_independent_newsrooms_outranks_a_stale_twin(doc):
    """Главное свойство слабого сигнала — свежесть и независимые редакции.

    Две позиции с ОДИНАКОВОЙ вероятностью модели и одинаковым баллом: у одной
    четыре разных редакции пишут о ней в этом году, у другой один источник
    и материалы пятилетней давности. Прежний ранг не различал их вовсе.
    """
    fresh = _row("agentic settlement rails",
                 [doc("Новость", source_name=f"RSS · Издание {i}", published="2026-07-01")
                  for i in range(4)])
    stale = _row("agentic settlement layer",
                 [doc("Старая новость", source_name="RSS · Одно издание",
                      published="2018-07-01") for _ in range(4)])

    stage2.rank_included([fresh, stale], {}, set(), TODAY)

    assert fresh["rank_score"] > stale["rank_score"]
    assert fresh["independent_publishers"] == 4 and stale["independent_publishers"] == 1
    assert fresh["evidence_freshness"] == 1.0 and stale["evidence_freshness"] == 0.0


def test_venture_trace_lifts_a_signal_over_an_equally_probable_paper(doc):
    """Венчурный след поднимает сигнал над равновероятным «бумажным» кандидатом.

    Сигналы датасета венчурно-новостные, а не академические: балл организаторов
    у 97 строк из 100 складывается из стадии и тренда, а не из числа статей.
    """
    market = [doc("Стартап привлёк раунд", published="2026-08-01"),
              doc("Вендор запустил продукт", source_name="RSS · Другое СМИ",
                  published="2026-08-01")]
    with_venture = _row("agent payment protocols", market, features={"venture": 3.0})
    without = _row("agent payment schemes", market, features={"venture": 0.0})

    stage2.rank_included([with_venture, without], {}, set(), TODAY)

    assert with_venture["rank_score"] > without["rank_score"]


def test_penalties_still_beat_the_sum_of_the_terms(doc):
    """Понижения остались множителями: новые слагаемые их не перевешивают.

    Сравниваются две позиции, у которых СОВПАДАЕТ всё, что умеет считать ранг:
    вероятность, балл, число подтверждений, редакции, свежесть, узость имени.
    Отличие ровно одно — у первой подтверждения научные, у второй те же четыре
    документа пришли из новостей. Понижение обязано решать такую пару.
    """
    papers = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                  trust_level=1, url=f"https://example.org/p{i}", published="2026-08-01")
              for i in range(4)]
    news = [doc(f"Заметка {i}", source_type=NEWS, source_name=f"RSS · Издание {i}",
                trust_level=2, published="2026-08-01") for i in range(4)]
    paper_row = _row("mqtt enabled iot architecture", papers, probability=1.0, score=7,
                     features={"venture": 9.0})
    market_row = _row("mqtt enabled iot telemetry", news, probability=1.0, score=7,
                      features={"venture": 9.0})

    stage2.rank_included([paper_row, market_row], {}, set(), TODAY)

    assert "нет практических подтверждений" in paper_row["rank_penalty"]
    assert market_row.get("rank_penalty") is None
    assert paper_row["rank_score"] < market_row["rank_score"]


# --- уточнение понятия в ТОП ----------------------------------------------

def test_two_extra_words_make_a_different_technology_not_a_twin():
    """Два лишних слова в ядре — другой класс технологии, а не «то же, только уже».

    Так потерялся сигнал организаторов «industrial time series foundation
    models»: он уходил в конец списка как уточнение взятого «industrial
    foundation models», хотя фундаментальная модель и фундаментальная модель
    временных рядов — разные вещи, и у организаторов это два разных сигнала.
    Позиция стояла в ранге одиннадцатой и в ТОП-15 не попадала.
    """
    rows = [{"name_en": "industrial foundation models", "rank_score": 0.9},
            {"name_en": "industrial time series foundation models", "rank_score": 0.8},
            {"name_en": "industrial digital twin", "rank_score": 0.7}]

    top = stage2.select_top(rows, top=2, area_words={"industrial", "ai"}, name_stats={})

    assert [r["name_en"] for r in top] == ["industrial foundation models",
                                           "industrial time series foundation models"]
    assert "duplicate_of" not in rows[1] and "refines" not in rows[1]


def test_select_top_keeps_a_refinement_that_the_pool_writes_about_separately():
    """Уточнение с собственной опорой остаётся на своём месте.

    У организаторов уточнения — это и есть сигналы (deposit token при
    tokenized deposit, local currency stablecoin при stablecoin). Прежнее
    правило уводило их в конец списка вместе с настоящими двойниками.
    Основание оставить — документное, то же, что в `inherit_maturity`:
    об уточнении пишут отдельно.
    """
    rows = [{"name_en": "swarm robotics", "rank_score": 0.9},
            {"name_en": "agricultural swarm robotics", "rank_score": 0.8},
            {"name_en": "robot foundation models", "rank_score": 0.7}]
    stats = {"agricultural swarm robotics":
             {"doc_n": stage2.NAME_DOC_N, "doc_pub": stage2.NAME_DOC_PUB}}

    top = stage2.select_top(rows, top=2, area_words={"robotics"}, name_stats=stats)

    assert [r["name_en"] for r in top] == ["swarm robotics", "agricultural swarm robotics"]
    assert top[1]["refines"] == "swarm robotics"
    assert "duplicate_of" not in top[1]


def test_select_top_defers_a_refinement_without_its_own_evidence():
    """Опоры нет — правило работает как прежде: уточнение уходит в конец."""
    rows = [{"name_en": "swarm robotics", "rank_score": 0.9},
            {"name_en": "agricultural swarm robotics", "rank_score": 0.8},
            {"name_en": "robot foundation models", "rank_score": 0.7}]
    stats = {"agricultural swarm robotics": {"doc_n": 1, "doc_pub": 1}}

    top = stage2.select_top(rows, top=2, area_words={"robotics"}, name_stats=stats)

    assert [r["name_en"] for r in top] == ["swarm robotics", "robot foundation models"]
    assert rows[1]["duplicate_of"] == "swarm robotics"


def test_select_top_takes_only_one_refinement_per_parent():
    """Третий оттенок одного понятия в ТОП не идёт: разнообразие важнее."""
    rows = [{"name_en": "swarm robotics", "rank_score": 0.9},
            {"name_en": "agricultural swarm robotics", "rank_score": 0.8},
            {"name_en": "underwater swarm robotics", "rank_score": 0.7},
            {"name_en": "robot foundation models", "rank_score": 0.6}]
    own = {"doc_n": stage2.NAME_DOC_N, "doc_pub": stage2.NAME_DOC_PUB}
    stats = {"agricultural swarm robotics": own, "underwater swarm robotics": own}

    top = stage2.select_top(rows, top=3, area_words={"robotics"}, name_stats=stats)

    assert [r["name_en"] for r in top] == ["swarm robotics", "agricultural swarm robotics",
                                           "robot foundation models"]
    assert rows[2]["duplicate_of"] == "swarm robotics"


def test_select_top_defers_the_same_core_said_in_other_words():
    """Пересказ того же ядра другими словами — дубль, а не вторая технология.

    Замер 21.09.2026: в ТОП инфраструктуры подряд стояли «direct to chip
    liquid cooling», «cold plate liquid cooling» и «liquid cooling for data
    centers» — три места под одно жидкостное охлаждение. Ядра не вложены
    ни одно в другое, поэтому правило уточнений молчало, а по ТЗ ТОП-15 —
    это пятнадцать РАЗНЫХ технологий.
    """
    rows = [{"name_en": "direct to chip liquid cooling", "rank_score": 0.9},
            {"name_en": "cold plate liquid cooling", "rank_score": 0.8},
            {"name_en": "optical circuit switching", "rank_score": 0.7}]

    top = stage2.select_top(rows, top=2, area_words={"ai", "infrastructure"}, name_stats={})

    assert [r["name_en"] for r in top] == ["direct to chip liquid cooling",
                                           "optical circuit switching"]
    assert rows[1]["duplicate_of"] == "direct to chip liquid cooling"
    assert "другими словами" in rows[1]["rank_penalty"]


def test_one_shared_core_word_is_not_a_duplicate():
    """Одно общее слово ядра дублем не делает: оно есть у половины направления."""
    rows = [{"name_en": "optical circuit switching", "rank_score": 0.9},
            {"name_en": "photonic interconnect fabric", "rank_score": 0.8},
            {"name_en": "optical transceiver modules", "rank_score": 0.7}]

    top = stage2.select_top(rows, top=3, area_words={"ai", "infrastructure"}, name_stats={})

    assert [r["name_en"] for r in top] == [r["name_en"] for r in rows]
    assert all("duplicate_of" not in r for r in rows)


def test_same_core_rule_leaves_nested_cores_to_the_refinement_rule():
    """К вложенным ядрам правило пересказа не применяется намеренно.

    «industrial time series foundation models» делит с «industrial foundation
    models» два слова ядра, но его ядро — НАДМНОЖЕСТВО, и это уточнение,
    а у организаторов уточнение бывает отдельным сигналом. Решает такие случаи
    `SAME_CONCEPT_EXTRA`, и решает в пользу позиции: два лишних слова — другой
    класс технологии.
    """
    rows = [{"name_en": "industrial foundation models", "rank_score": 0.9},
            {"name_en": "industrial time series foundation models", "rank_score": 0.8}]

    top = stage2.select_top(rows, top=2, area_words={"industrial", "ai"}, name_stats={})

    assert [r["name_en"] for r in top] == ["industrial foundation models",
                                           "industrial time series foundation models"]
    assert "duplicate_of" not in rows[1]


def test_same_core_position_stays_when_the_pool_writes_about_it_separately():
    """Исключение у правила пересказа то же, что у правила уточнений.

    Если о позиции пишут ОТДЕЛЬНО — точная фраза имени встречается в пуле
    не меньше чем в `NAME_DOC_N` документах у `NAME_DOC_PUB` независимых
    издателей, — она остаётся на своём месте. Больше одной такой позиции
    на родителя в ТОП не идёт.
    """
    rows = [{"name_en": "direct to chip liquid cooling", "rank_score": 0.9},
            {"name_en": "cold plate liquid cooling", "rank_score": 0.8},
            {"name_en": "liquid cooling for data centers", "rank_score": 0.7},
            {"name_en": "optical circuit switching", "rank_score": 0.6}]
    своя = {"doc_n": stage2.NAME_DOC_N, "doc_pub": stage2.NAME_DOC_PUB}
    stats = {"cold plate liquid cooling": своя, "liquid cooling for data centers": своя}

    top = stage2.select_top(rows, top=3, area_words={"ai", "infrastructure"}, name_stats=stats)

    assert [r["name_en"] for r in top] == ["direct to chip liquid cooling",
                                           "cold plate liquid cooling",
                                           "optical circuit switching"]
    assert rows[1]["refines"] == "direct to chip liquid cooling"
    assert rows[2]["duplicate_of"] == "direct to chip liquid cooling"


# --- порядок кандидатов и адаптивный потолок -------------------------------

def test_candidate_priority_weights_sum_to_one(doc):
    """Приоритет кандидата — тоже доля: его можно сравнивать с `CANDIDATE_STRONG`."""
    weights = (stage2.CAND_W_DOCS + stage2.CAND_W_PUBS + stage2.CAND_W_KINDS
               + stage2.CAND_W_FRESH + stage2.CAND_W_POOL + stage2.CAND_W_EVENT
               + stage2.CAND_W_NARROW + stage2.CAND_W_COMPANY)
    assert weights == pytest.approx(1.0)

    docs = [doc(f"Заметка {i}", source_type=t, source_name=f"RSS · Издание {i}",
                published="2026-08-01")
            for i, t in enumerate((NEWS, CODE, COMPANY, NEWS))]
    cand = {"name_en": "tokenized deposit collateral", "docs": [0, 1, 2, 3],
            "companies": ["Acme"]}
    prio = stage2.candidate_priority(cand, docs,
                                     {"tokenized deposit collateral": {"doc_n": 9, "doc_pub": 4}},
                                     {"fintech"})
    assert prio == pytest.approx(1.0)


def test_candidate_priority_prefers_pool_support_over_the_alphabet(doc):
    """Порядок кандидатов решают документы, а не первая буква имени.

    Так потерялись «in sensor edge ai» и «small language models for edge»:
    у обоих была ровно одна опора, как и у трёх десятков соседей, и потолок
    резал список по алфавиту.
    """
    docs = [doc("Заметка A", source_name="RSS · Издание A", published="2026-08-01"),
            doc("Заметка B", source_name="RSS · Издание B", published="2026-08-01"),
            doc("Старьё", source_name="RSS · Издание A", published="2017-01-01")]
    strong = {"name_en": "zzz in sensor edge ai", "docs": [0, 1], "companies": ["Acme"]}
    weak = {"name_en": "aaa edge ai platform", "docs": [2], "companies": []}

    assert (stage2.candidate_priority(strong, docs)
            > stage2.candidate_priority(weak, docs))


def test_candidate_priority_counts_the_whole_pool_not_just_own_documents(doc):
    """Имя, встреченное во всём пуле, важнее числа документов извлечения."""
    docs = [doc("Заметка", published="2026-08-01")]
    cand = {"name_en": "in sensor edge ai", "docs": [0], "companies": []}
    without = stage2.candidate_priority(cand, docs)
    with_pool = stage2.candidate_priority(cand, docs,
                                          {"in sensor edge ai": {"doc_n": 3, "doc_pub": 2}})
    assert with_pool > without


def test_limit_candidates_never_cuts_through_a_group_of_equals():
    """Резать группу с одинаковым приоритетом — значит выбирать по алфавиту."""
    names = [f"c{i:02d}" for i in range(50)]
    priority = {n: (0.9 if i < 3 else 0.4) for i, n in enumerate(names)}

    kept, dropped = stage2.limit_candidates(names, priority, key=lambda n: n, limit=10)

    assert len(kept) == 14           # 10 бюджета + вся группа равных до предела 1,4 × 10
    assert dropped == 50 - 14


def test_limit_candidates_lets_a_strong_candidate_through_over_the_budget():
    """Сильный кандидат проходит сверх бюджета, слабый — нет."""
    names = ["a", "b", "c", "d"]
    priority = {"a": 0.9, "b": 0.9, "c": stage2.CANDIDATE_STRONG, "d": 0.1}

    kept, dropped = stage2.limit_candidates(names, priority, key=lambda n: n, limit=2)

    assert kept == ["a", "b", "c"] and dropped == 1


def test_limit_candidates_holds_the_promise_on_run_time():
    """Жёсткий предел — `CANDIDATE_CEILING` бюджетов, каким бы сильным ни был хвост.

    Расчёт признаков и подтверждений — главная статья времени прогона, сбор
    документов и написание карточек от числа кандидатов не зависят. Поэтому
    предел по кандидатам и есть обещание по времени.
    """
    names = [f"c{i:02d}" for i in range(200)]
    priority = {n: 1.0 for n in names}

    kept, dropped = stage2.limit_candidates(names, priority, key=lambda n: n, limit=40)

    assert len(kept) == round(40 * stage2.CANDIDATE_CEILING) == 56
    assert dropped == 200 - 56
    assert stage2.CANDIDATE_CEILING <= 1.5


def test_limit_candidates_does_nothing_when_there_is_room():
    """Кандидатов меньше бюджета — список не трогаем."""
    names = ["a", "b"]
    kept, dropped = stage2.limit_candidates(names, {"a": 0.5, "b": 0.5}, key=lambda n: n, limit=40)
    assert kept == names and dropped == 0


def test_limit_candidates_keeps_a_prefix_of_the_list():
    """Отобранные — начало списка, без перестановок и дырок.

    На этом стоит поимённый список срезанных (`cut_by_limit`): взять их
    можно ровно из хвоста. Если отбор когда-нибудь начнёт переставлять
    кандидатов, в исключённых окажутся чужие имена — проверяем здесь.
    """
    names = [f"c{i:02d}" for i in range(60)]
    priority = {n: round(1.0 - i * 0.01, 3) for i, n in enumerate(names)}

    kept, dropped = stage2.limit_candidates(names, priority, key=lambda n: n, limit=20)

    assert kept == names[:len(kept)]
    assert len(kept) + dropped == len(names)


# --- срез по потолку: он обязан быть виден --------------------------------

def test_cut_by_limit_names_every_dropped_candidate():
    """Срезанный потолком — такой же исключённый, и называется поимённо.

    Раньше срез был единственным местом пайплайна, где кандидат исчезал
    молча: ни в счётчиках, ни в таблице исключённых, которую требует ТЗ.
    А режет потолок много — в сохранённых прогонах из 126 кандидатов до
    признаков доходило 43.
    """
    cands = [{"name_en": f"c{i:02d}", "name_ru": f"к{i:02d}"} for i in range(6)]
    # Хвост слабее и бюджета, и порога «силён сам по себе»: потолок режет ровно трёх.
    priority = {"c00": 0.90, "c01": 0.80, "c02": 0.70, "c03": 0.20, "c04": 0.10, "c05": 0.05}

    kept, dropped = stage2.limit_candidates(cands, priority, limit=3)
    rows = stage2.cut_by_limit(cands, kept, priority)

    assert len(rows) == dropped == 3
    assert [r["name_en"] for r in rows] == ["c03", "c04", "c05"]
    assert [r["name_ru"] for r in rows] == ["к03", "к04", "к05"]
    # Строка исключённых читается теми же полями, что и все остальные.
    assert all(set(r) == {"name_en", "name_ru", "probability", "score", "exclusion_reason"}
               for r in rows)


def test_cut_by_limit_explains_the_cut_by_the_numbers_it_was_made_on():
    """Причина называет опору кандидата и опору самого слабого из отобранных.

    По этим двум числам срез проверяется без повторного прогона: видно, что
    ни один срезанный не был сильнее оставленного.
    """
    cands = [{"name_en": "strong"}, {"name_en": "weak"}]
    priority = {"strong": 0.62, "weak": 0.31}

    rows = stage2.cut_by_limit(cands, cands[:1], priority)

    assert len(rows) == 1
    assert "потолку" in rows[0]["exclusion_reason"]
    assert "0.31" in rows[0]["exclusion_reason"] and "0.62" in rows[0]["exclusion_reason"]


def test_cut_by_limit_is_silent_when_nothing_was_cut():
    """Потолок не сработал — лишних строк в исключённых не появляется."""
    cands = [{"name_en": "a"}, {"name_en": "b"}]
    assert stage2.cut_by_limit(cands, cands, {"a": 0.5, "b": 0.5}) == []


# --- след имени: в собранном пуле и в независимых индексах ------------------

def test_pool_trace_saturates_and_survives_a_missing_statistic():
    """След в пуле — доля от `RANK_POOL_FULL`, а отсутствие статистики не ошибка."""
    assert stage2.pool_trace(None) == 0.0
    assert stage2.pool_trace({}) == 0.0
    assert stage2.pool_trace({"doc_n": 1}) == pytest.approx(1 / stage2.RANK_POOL_FULL)
    assert stage2.pool_trace({"doc_n": stage2.RANK_POOL_FULL}) == 1.0
    # Насыщение: пятьдесят упоминаний не «в двенадцать раз лучше» четырёх.
    assert stage2.pool_trace({"doc_n": 50}) == 1.0
    # Мусор в статистике не роняет прогон и не награждает кандидата.
    assert stage2.pool_trace({"doc_n": None}) == 0.0
    assert stage2.pool_trace({"doc_n": "много"}) == 0.0


def test_index_trace_adds_up_two_independent_indexes():
    """Собственный след складывается по двум индексам и насыщается на единице.

    Складываются именно логарифмические ряды: след сразу в коде и в
    публикациях весомее двойного следа в одном месте.
    """
    both = stage2.index_trace({"github_total": 2.0, "openalex_total": 2.0})
    one = stage2.index_trace({"github_total": 4.0})
    assert both == one == pytest.approx(4.0 / stage2.RANK_TRACE_FULL)
    assert stage2.index_trace({}) == 0.0
    assert stage2.index_trace({"github_total": 99.0}) == 1.0
    # Новостные ряды в это слагаемое не входят: пул уже собран запросом
    # пользователя, и о нём говорит отдельное слагаемое «след в пуле».
    assert stage2.index_trace({"news_total": 9.0, "techcrunch_total": 9.0}) == 0.0
    assert stage2.index_trace({"github_total": None, "openalex_total": "нет"}) == 0.0


def test_pool_mentions_lift_a_term_over_a_phrase_seen_once(doc):
    """Об устоявшемся названии пишут не раз и не одной редакцией.

    Самое сильное из измеренных свойств: у сигналов организаторов точная
    фраза имени встречается в среднем в 4,9 документах пула, у прочих
    включённых строк — в 1,5. Две позиции ниже совпадают во всём остальном.
    """
    docs = [doc(f"Заметка {i}", source_name=f"RSS · Издание {i}", published="2026-08-01")
            for i in range(2)]
    term = _row("agentic settlement rails", docs)
    once = _row("agentic settlement ramps", docs)
    stats = {"agentic settlement rails": {"doc_n": 6, "doc_pub": 4},
             "agentic settlement ramps": {"doc_n": 1, "doc_pub": 1}}

    stage2.rank_included([term, once], stats, set(), TODAY)

    assert term["rank_score"] > once["rank_score"]
    assert term["pool_mentions"] == 6 and once["pool_mentions"] == 1


def test_own_index_trace_lifts_a_technology_over_a_one_off_headline(doc):
    """Пул собран запросом пользователя — индексы кода и публикаций от него не зависят.

    Если точная фраза имени живёт ещё и там, перед нами термин, а не фрагмент
    чьего-то заголовка. Прежний ранг этой разницы не видел вовсе.
    """
    docs = [doc(f"Заметка {i}", source_name=f"RSS · Издание {i}", published="2026-08-01")
            for i in range(2)]
    known = _row("federated learning on edge devices", docs,
                 features={"github_total": 4.0, "openalex_total": 4.0})
    unknown = _row("federated learning for edge fleets", docs, features={})

    stage2.rank_included([known, unknown], {}, set(), TODAY)

    assert known["rank_score"] > unknown["rank_score"]
    assert known["index_trace"] == 1.0 and unknown["index_trace"] == 0.0


def test_missing_practice_is_a_markdown_not_a_cliff(doc):
    """«Нет практических подтверждений» понижает соразмерно, а не делит выдачу надвое.

    Прежнее значение 0,5 было обрывом: любая строка без практических
    подтверждений стояла ниже любой строки с ними, какими бы ни были
    остальные слагаемые. На 189 включённых строках шести областей у самого
    свойства «есть практические подтверждения» различающей силы не нашлось
    (доля пар 0,500 — ровно случайность), и обрыв стоил двух сигналов
    из двадцати трёх. Требование банковского жюри осталось: позиция
    понижается и несёт причину понижения в выдаче.
    """
    assert stage2.NO_PRACTICE_RANK > 0.5

    papers = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                  trust_level=1, url=f"https://example.org/p{i}", published="2026-08-01")
              for i in range(4)]
    weak_news = [doc("Заметка", source_type=NEWS, source_name="RSS · Издание",
                     trust_level=2, published="2018-01-01")]
    strong_paper = _row("industrial time series foundation models", papers, probability=0.99,
                        score=6, features={"github_total": 4.0, "openalex_total": 4.0})
    weak_market = _row("industrial analytics suites", weak_news, probability=0.4, score=2)
    stats = {"industrial time series foundation models": {"doc_n": 6, "doc_pub": 4}}

    stage2.rank_included([strong_paper, weak_market], stats, {"industrial"}, TODAY)

    assert "нет практических подтверждений" in strong_paper["rank_penalty"]
    assert strong_paper["rank_score"] > weak_market["rank_score"]


# --- устойчивость выдачи ---------------------------------------------------
#
# Замер 20.09.2026 показал: повтор того же запроса через сорок минут дал
# ДРУГОЙ состав ТОП-15. Жюри будет делать ровно это — свободный запрос и
# сверка с датасетом, — поэтому вопрос устойчивости отдельный от вопроса
# качества. Причин у расхождения может быть две, и различать их обязательно:
#   * пул документов другой — источники за сорок минут ответили иначе.
#     Это свойство живого поиска: ТЗ требует искать в реальном времени,
#     и «заморозить» выдачу значило бы нарушить требование;
#   * порядок нестабилен сам по себе — одни и те же строки дают разный ТОП.
#     Это дефект, и тесты ниже закрывают именно его.
# Ранг, отбор ТОП и потолок кандидатов — чистые функции от собранных строк,
# поэтому свойство проверяется без сети.

def test_top_does_not_depend_on_the_order_candidates_arrive(doc):
    """Тот же набор строк в другом порядке даёт тот же ТОП и те же места.

    Порядок, в котором кандидаты приходят из извлечения, зависит от того,
    какой источник ответил первым, — то есть от сети. Если бы от него зависел
    и ТОП, два прогона подряд расходились бы даже на одном и том же пуле.
    """
    rows = []
    for i in range(12):
        docs = [doc(f"Заметка {i}-{j}", source_name=f"RSS · Издание {j}",
                    published="2026-08-01") for j in range(1 + i % 3)]
        rows.append(_row(f"technology number {i:02d}", docs,
                         probability=0.5 + (i % 4) / 10, score=4 + i % 3))
    stats = {r["name_en"]: {"doc_n": 2, "doc_pub": 2} for r in rows}

    def top_of(order):
        items = [dict(r, documents=list(r["documents"])) for r in order]
        stage2.rank_included(items, stats, set(), TODAY)
        items.sort(key=lambda r: (-r["rank_score"], r["name_en"]))
        picked = stage2.select_top(items, 5, set(), stats)
        stage2.order_top(picked)
        return [(r["rank"], r["name_en"], r["rank_score"]) for r in picked]

    straight = top_of(rows)
    assert top_of(list(reversed(rows))) == straight
    assert top_of(rows[5:] + rows[:5]) == straight
    assert len(straight) == 5


def test_rank_is_reproducible_on_the_same_rows(doc):
    """Повторный расчёт ранга на тех же строках даёт те же числа.

    Ранг пересчитывается ещё раз после написания карточек (`drop_nameless_cases`
    умножает его на месте), поэтому он обязан быть идемпотентным: иначе
    понижения накапливались бы от прогона к прогону.
    """
    docs = [doc("Статья", source_type=PUBLICATION, source_name="OpenAlex · Журнал",
                url="https://example.org/p", trust_level=1, published="2026-08-01")]
    rows = [_row("post quantum key exchange", docs, features={"openalex_total": 3.0})]
    stats = {"post quantum key exchange": {"doc_n": 2, "doc_pub": 2}}

    stage2.rank_included(rows, stats, set(), TODAY)
    first = (rows[0]["rank_score"], rows[0]["rank_penalty"])
    stage2.rank_included(rows, stats, set(), TODAY)

    assert (rows[0]["rank_score"], rows[0]["rank_penalty"]) == first


def test_rank_does_not_depend_on_the_order_of_evidence(doc):
    """Подтверждения приходят из источников в непредсказуемом порядке.

    Все слагаемые ранга — доли и счётчики по множеству подтверждений, а не
    по первому из них, поэтому порядок документов на ранг влиять не должен.
    """
    docs = [doc("Новость", source_name="RSS · Издание A", published="2026-08-01"),
            doc("Статья", source_type=PUBLICATION, source_name="OpenAlex · Журнал",
                url="https://example.org/p", trust_level=1, published="2019-01-01"),
            doc("Репозиторий", source_type=CODE, source_name="GitHub",
                url="https://github.com/acme/thing", published="2026-08-01",
                extra={"stars": 900})]
    stats = {"edge native orchestration": {"doc_n": 3, "doc_pub": 2}}

    scores = set()
    for order in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
        row = _row("edge native orchestration", [docs[i] for i in order])
        stage2.rank_included([row], stats, set(), TODAY)
        scores.add(row["rank_score"])

    assert len(scores) == 1


def test_limit_candidates_cuts_by_priority_and_never_by_chance():
    """Потолок режет строго по приоритету и одинаково на каждом повторе.

    На границе потолка стоят кандидаты с ОДИНАКОВЫМ приоритетом: у двух
    третей кандидатов области опора ровно одна, и различать их нечем.
    Жёсткий срез выбирал среди них по первой букве имени, и любое дрожание
    пула меняло состав. Гарантий здесь две, и обе проверяются ниже: ни один
    отброшенный кандидат не сильнее оставленного, и повтор на тех же числах
    даёт тот же список — а значит, расхождение двух прогонов всегда можно
    объяснить изменившимися числами, а не случайностью отбора.
    """
    names = [f"c{i:02d}" for i in range(60)]
    priority = {n: round(0.9 - (i // 7) * 0.05, 3) for i, n in enumerate(names)}
    order = sorted(names, key=lambda n: (-priority[n], n))

    kept, dropped = stage2.limit_candidates(order, priority, key=lambda n: n, limit=20)

    assert dropped == len(names) - len(kept)
    worst_kept = min(priority[n] for n in kept)
    assert all(priority[n] <= worst_kept for n in names if n not in kept)
    # Повтор на тех же числах — тот же список, вплоть до порядка.
    again, _ = stage2.limit_candidates(list(order), dict(priority), key=lambda n: n, limit=20)
    assert again == kept


def test_limit_candidates_survives_a_missing_priority():
    """Кандидата без посчитанного приоритета потолок не роняет.

    Приоритет считается по именам кандидатов; если имя почему-то не попало
    в словарь (склейка двойников переписала его), кандидат идёт как самый
    слабый, но прогон не падает — на демо это дороже любой потери.
    """
    kept, dropped = stage2.limit_candidates(["a", "b", "c"], {"a": 0.9},
                                            key=lambda n: n, limit=1)
    assert kept[0] == "a"
    assert len(kept) + dropped == 3


# --------------------------------------------------------------------------
# Правка 21.09.2026 (круг по отбору в ТОП). Замер по шести областям показал,
# что после починки сбора узкое место ровно одно — отбор. Разбор потерь:
#   * срез по потолку кандидатов снимал 150 имён из 219 по сотым долям
#     приоритета, и среди снятых были настоящие сигналы;
#   * ранг вёл широту подтверждений, а она систематически выше у ОБЩИХ
#     названий: общее слово встречается в любой заметке направления;
#   * два понижения подряд (0,6 × 0,85) уводили позицию с вероятностью 0,985
#     ниже позиции с вероятностью 0,32;
#   * позиция ниже порога модели этапа 1 попадала в ТОП наравне с теми,
#     кого модель сигналом признала.
# Ниже — по тесту на каждое из этих правил.
# --------------------------------------------------------------------------


def test_candidate_budget_grows_with_the_pool():
    """Бюджет кандидатов зависит от того, сколько документов мы прочитали."""
    assert stage2.candidate_budget(100) == stage2.MAX_CANDIDATES
    assert stage2.candidate_budget(stage2.CAND_POOL_BASE) == stage2.MAX_CANDIDATES
    assert stage2.candidate_budget(stage2.CAND_POOL_WIDE) == stage2.MAX_CANDIDATES_WIDE
    assert stage2.candidate_budget(5000) == stage2.MAX_CANDIDATES_WIDE
    середина = stage2.candidate_budget((stage2.CAND_POOL_BASE + stage2.CAND_POOL_WIDE) // 2)
    assert stage2.MAX_CANDIDATES < середина < stage2.MAX_CANDIDATES_WIDE
    # Монотонность: больше документов — не меньше кандидатов.
    ряд = [stage2.candidate_budget(n) for n in range(0, 1200, 50)]
    assert ряд == sorted(ряд)


def test_candidate_floor_takes_an_event_or_two_newsrooms(doc):
    """Признаки считаются всем, о ком в пуле уже известно главное.

    Два основания, и оба — факт в собранных документах: рыночное событие
    среди первоисточников либо две независимые редакции за ними. Имя с одной
    опорой и без события основанием не располагает — оно идёт в общий спор
    за места бюджета.
    """
    событие = doc("Noetive Raises $41 Million for agentic underwriting",
                  source_name="RSS · Одно издание")
    обычная = doc("Как устроен агентный андеррайтинг", source_name="RSS · Одно издание")
    вторая = doc("Обзор рынка агентного андеррайтинга", source_name="RSS · Другое издание")
    docs = [событие, обычная, вторая]

    с_событием = {"name_en": "agentic underwriting", "docs": [0]}
    две_редакции = {"name_en": "agentic underwriting", "docs": [1, 2]}
    одинокий = {"name_en": "agentic underwriting", "docs": [1]}

    assert stage2.candidate_floor(с_событием, docs) is True
    assert stage2.candidate_floor(две_редакции, docs) is True
    assert stage2.candidate_floor(одинокий, docs) is False


def test_candidate_priority_counts_a_market_event(doc):
    """Событие среди первоисточников поднимает кандидата над равным соседом."""
    событие = doc("Cleargrid raises $10M to automate debt collection",
                  source_name="RSS · Издание A")
    обзор = doc("Автоматизация взыскания: что изменилось", source_name="RSS · Издание A")
    docs = [событие, обзор]
    с_событием = stage2.candidate_priority({"name_en": "ai debt collection", "docs": [0]}, docs)
    без = stage2.candidate_priority({"name_en": "ai debt collection", "docs": [1]}, docs)
    assert с_событием > без


def test_limit_candidates_keeps_every_obligatory_candidate(doc):
    """Обязательные кандидаты проходят сверх бюджета — до жёсткого предела.

    Ровно этим срез и был плох: он резал по сотым долям приоритета тех, о ком
    уже было известно, что за ними стоит событие или две редакции.
    """
    имена = [f"имя {i:02}" for i in range(30)]
    обяз = set(имена[:20])
    # Обязательные идут в начале списка (так их ставит `run_query`), а за ними —
    # слабый хвост, который бюджет и должен отсекать.
    priority = {n: (0.90 - i * 0.01 if n in обяз else 0.20) for i, n in enumerate(имена)}
    kept, dropped = stage2.limit_candidates(имена, priority, key=lambda n: n,
                                            limit=15, floor=обяз)
    assert len(kept) == 20 and dropped == 10
    assert обяз <= set(kept)


def test_limit_candidates_holds_the_ceiling_even_with_many_obligatory():
    """Обещание по времени прогона сильнее: предел остаётся `CANDIDATE_CEILING`."""
    имена = [f"имя {i:03}" for i in range(300)]
    priority = {n: 0.9 for n in имена}
    kept, dropped = stage2.limit_candidates(имена, priority, key=lambda n: n,
                                            limit=40, floor=set(имена))
    предел = int(round(40 * stage2.CANDIDATE_CEILING))
    assert len(kept) == предел and dropped == 300 - предел


def test_limit_candidates_keeps_a_prefix_with_obligatory_candidates():
    """Отобранные — по-прежнему начало списка: на этом стоит `cut_by_limit`."""
    имена = [f"имя {i:02}" for i in range(40)]
    priority = {n: 1.0 - i * 0.01 for i, n in enumerate(имена)}
    kept, _ = stage2.limit_candidates(имена, priority, key=lambda n: n,
                                      limit=5, floor=set(имена[:12]))
    assert kept == имена[:len(kept)]


# --- ранг: широта подтверждений и общность имени ---------------------------

def test_breadth_scale_discounts_a_general_name():
    """Чем общее имя, тем меньше весит его широта подтверждений."""
    область = {"fintech"}
    узкое = stage2.breadth_scale("tokenized deposit collateral", область)
    среднее = stage2.breadth_scale("deposit tokenization", область)
    общее = stage2.breadth_scale("fintech payments", область)
    assert узкое == pytest.approx(1.0)
    assert stage2.RANK_BREADTH_MIN <= общее < среднее < узкое


def test_general_name_no_longer_outranks_a_narrow_twin_on_breadth_alone(doc):
    """Одинаковые подтверждения, разная общность имени — узкое имя выше.

    Это и была системная ошибка порядка: ОБЩЕЕ название собирает больше
    документов и редакций просто потому, что общее слово встречается в любой
    заметке направления, — и ранг вознаграждал ровно то, что заказчик
    слабым сигналом не считает.
    """
    docs = [doc(f"Заметка {i}", source_name=f"RSS · Издание {i}", published="2026-08-01")
            for i in range(4)]
    feats = {"openalex_total": 4.0, "github_total": 4.0}
    stats = {"payments infrastructure": {"doc_n": 9, "doc_pub": 5},
             "programmable deposit tokens": {"doc_n": 9, "doc_pub": 5}}
    общее = _row("payments infrastructure", docs, features=feats)
    узкое = _row("programmable deposit tokens", docs, features=feats)
    stage2.rank_included([общее, узкое], stats, {"fintech"}, TODAY)
    assert узкое["rank_score"] > общее["rank_score"]


# --- ранг: зонтичное имя ---------------------------------------------------

@pytest.mark.parametrize("name, area, umbrella, why", [
    ("ai native accounting", {"fintech"}, True, "сверх направления одно слово — это класс"),
    ("edge ai agents", {"edge", "ai"}, True, "то же самое в Edge"),
    ("deposit tokenization", {"fintech"}, False, "два содержательных слова — уже технология"),
    ("tokenized deposit collateral", {"fintech"}, False, "три слова — точное имя"),
    ("ai in 2026", {"ai"}, False, "это газетная шапка, у неё своё правило"),
])
def test_umbrella_name_is_a_class_not_a_technology(name, area, umbrella, why):
    """Зонтичное имя называет класс технологий, а не технологию."""
    assert stage2.umbrella_name(name, area) is umbrella, why


def test_umbrella_name_is_lowered_with_the_reason_named(doc):
    """Зонтичное имя уходит из головы списка, и жюри читает, почему.

    Замер 21.09.2026 по шести сохранённым прогонам: три места из девяноста
    в ТОП занимали именно такие имена («ai native accounting» третьим местом
    в финтехе, «edge ai agents» восьмым в Edge, «ai guardrails» двенадцатым
    в защите ИИ). Каждое из них автосопоставление приписывало сразу нескольким
    сигналам заказчика — и ни одного из них не называло.
    """
    docs = [doc(f"Заметка {i}", source_name=f"RSS · Издание {i}", published="2026-08-01")
            for i in range(3)]
    docs.append(doc("Карточка компании", source_type=COMPANY, source_name="Y Combinator",
                    published="2026-08-01"))
    feats = {"openalex_total": 4.0, "github_total": 4.0, "venture": 2.0}
    stats = {"ai native accounting": {"doc_n": 4, "doc_pub": 3},
             "invoice reconciliation agents": {"doc_n": 4, "doc_pub": 3}}
    зонт = _row("ai native accounting", docs, features=feats)
    узкое = _row("invoice reconciliation agents", docs, features=feats)

    stage2.rank_included([зонт, узкое], stats, {"fintech"}, TODAY)

    assert зонт["umbrella_name"] is True
    assert "зонтичное имя" in зонт["rank_penalty"]
    assert зонт["rank_multiplier"] == pytest.approx(stage2.RANK_UMBRELLA)
    assert узкое.get("rank_penalty") is None
    assert зонт["rank_score"] < узкое["rank_score"]


def test_umbrella_penalty_is_not_capped_by_the_penalty_floor(doc):
    """Предел понижений защищает решение модели, а не зонтичное имя.

    Предел (`RANK_PENALTY_FLOOR`) запрещает перемножаться претензиям
    к КАЧЕСТВУ подтверждений. Здесь претензия к самому имени, и она
    складывается с ними: строка, у которой и подтверждений нет, и имя
    зонтичное, теряет больше, чем строка с одной бедой.
    """
    наука = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                 trust_level=3, published="2026-06-01") for i in range(3)]
    row = _row("ai native accounting", наука)
    stage2.rank_included([row], {"ai native accounting": {"doc_n": 4, "doc_pub": 3}},
                         {"fintech"}, TODAY)
    assert row["rank_multiplier"] == pytest.approx(stage2.RANK_PENALTY_FLOOR * stage2.RANK_UMBRELLA)
    assert "зонтичное имя" in row["rank_penalty"]
    assert "нет практических подтверждений" in row["rank_penalty"]


# --- ранг: разнообразие типов подтверждений --------------------------------

def test_evidence_of_different_kinds_outranks_the_same_number_of_one_kind(doc):
    """Четыре подтверждения РАЗНОГО рода весят больше четырёх однородных.

    Это сильнейшее различие между сигналами заказчика и наполнителем выдачи
    из всех, что есть у нас среди включённых строк: на 278 строках шести
    областей доля пар «сигнал выше не-сигнала» — 0,637 (вероятность модели
    там же — 0,467). Смысл прямой и тот же, что в ТЗ: у живой технологии
    подтверждения разного рода — заметка, репозиторий, карточка компании,
    патент; у пересказа чужого заголовка — только лента.
    """
    однородные = [doc(f"Заметка {i}", source_name=f"RSS · Издание {i}", published="2026-08-01")
                  for i in range(4)]
    разные = [doc("Заметка", source_name="RSS · Издание 0", published="2026-08-01"),
              doc("Заметка ещё", source_name="RSS · Издание 1", published="2026-08-01"),
              doc("Репозиторий", source_type=CODE, source_name="GitHub",
                  url="https://github.com/acme/thing", published="2026-08-01",
                  extra={"stars": 900}),
              doc("Карточка компании", source_type=COMPANY, source_name="Y Combinator",
                  published="2026-08-01")]
    stats = {"agentic payment rails": {"doc_n": 4, "doc_pub": 3},
             "agentic payment routing": {"doc_n": 4, "doc_pub": 3}}
    одним = _row("agentic payment rails", однородные)
    разным = _row("agentic payment routing", разные)

    stage2.rank_included([одним, разным], stats, {"fintech"}, TODAY)

    assert одним["evidence_kinds"] == 1 and разным["evidence_kinds"] == 3
    # Слагаемое независимых редакций у обеих строк насыщено, то есть равно:
    # разницу делает именно разнообразие ТИПОВ, а не число редакций.
    assert min(одним["independent_publishers"], stage2.RANK_PUBS_FULL) == \
           min(разным["independent_publishers"], stage2.RANK_PUBS_FULL) == stage2.RANK_PUBS_FULL
    assert одним["pool_mentions"] == разным["pool_mentions"]
    assert одним["evidence_freshness"] == разным["evidence_freshness"]
    assert разным["rank_score"] > одним["rank_score"]


def test_market_event_lifts_a_position_over_an_equal_neighbour(doc):
    """Раунд, названный вместе с компанией кандидата, — довод в пользу позиции."""
    общие = [doc("Обзор рынка", source_name="RSS · Издание A", published="2026-08-01"),
             doc("Разбор технологии", source_name="RSS · Издание B", published="2026-08-01")]
    раунд = doc("Cleargrid raises $10M seed round", source_name="RSS · Издание C",
                published="2026-08-01")
    нейтральный = doc("Технология в деталях", source_name="RSS · Издание C",
                      published="2026-08-01")
    с_событием = _row("ai debt collection", общие + [раунд], companies=["Cleargrid"])
    без = _row("ai debt collection", общие + [нейтральный], companies=["Cleargrid"])
    stats = {"ai debt collection": {"doc_n": 4, "doc_pub": 3}}
    stage2.rank_included([с_событием], stats, {"fintech"}, TODAY)
    stage2.rank_included([без], stats, {"fintech"}, TODAY)
    assert с_событием["event_evidence"] == 1 and без["event_evidence"] == 0
    assert с_событием["rank_score"] > без["rank_score"]


def test_penalties_do_not_multiply_past_the_floor(doc):
    """Два понижения подряд стоят столько же, сколько худшее из них.

    Без предела 0,6 × 0,85 = 0,51, и позиция с вероятностью 0,98 оказывалась
    ниже позиции с вероятностью 0,32. Предел не ослабляет ни одно правило
    по отдельности — он запрещает им перемножаться, и обе причины остаются
    в выдаче, каждая своей строкой.
    """
    наука = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                 trust_level=3, published="2026-06-01") for i in range(3)]
    уверенная = _row("agent identity verification", наука, probability=0.98)
    stats = {"agent identity verification": {"doc_n": 4, "doc_pub": 3}}

    stage2.rank_included([уверенная], stats, {"fintech"}, TODAY)

    assert "нет практических подтверждений" in уверенная["rank_penalty"]
    assert "пониженная доверенность" in уверенная["rank_penalty"]
    assert уверенная["rank_multiplier"] == pytest.approx(stage2.RANK_PENALTY_FLOOR)


def test_the_model_verdict_is_protected_by_the_threshold_not_by_the_weight(doc):
    """Решение этапа 1 держит правило порога, а не арифметика ранга.

    Прежде это требование держалось весом вероятности: он был настолько
    велик, что понижения не успевали опустить уверенную позицию ниже
    сомнительной. Держалось едва — на замере 21.09.2026 разрыв между строкой
    с вероятностью 0,98 и строкой с 0,32 составлял 0,0017 ранга, то есть
    требование выполнялось случайно и рассыпалось бы от любого изменения
    весов. Структурно его выполняет `select_top`: строка ниже порога модели
    идёт в ТОП только тогда, когда выше порога мест не набралось. Это
    правило не зависит ни от одного веса и работает при любом ранге.
    """
    наука = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                 trust_level=3, published="2026-06-01") for i in range(3)]
    уверенная = _row("agent identity verification", наука, probability=0.98)
    новости = [doc(f"Заметка {i}", source_name=f"RSS · Издание {i}", published="2026-06-01",
                   trust_level=1) for i in range(3)]
    сомнительная = _row("blockchain security", новости, probability=0.32)
    stats = {"agent identity verification": {"doc_n": 4, "doc_pub": 3},
             "blockchain security": {"doc_n": 6, "doc_pub": 4}}
    stage2.rank_included([уверенная, сомнительная], stats, {"fintech"}, TODAY)
    rows = sorted([уверенная, сомнительная], key=lambda r: -r["rank_score"])

    top = stage2.select_top(rows, 2, {"fintech"}, stats, threshold=0.38)

    assert [r["name_en"] for r in top] == ["agent identity verification", "blockchain security"]
    assert сомнительная["below_threshold"] is True
    assert "ниже порога модели" in сомнительная["rank_penalty"]


# --- порог модели этапа 1 --------------------------------------------------

def _thr_row(name, probability, rank_score):
    return {"name_en": name, "probability": probability, "rank_score": rank_score,
            "score": 5, "documents": [], "features": {}}


def test_select_top_defers_a_position_below_the_model_threshold():
    """Строка ниже порога не занимает место, пока есть строки выше порога."""
    rows = [_thr_row("слабая модель", 0.32, 0.90),
            _thr_row("первая", 0.80, 0.50),
            _thr_row("вторая", 0.90, 0.40)]
    top = stage2.select_top(rows, 2, set(), {}, threshold=0.38)
    assert [r["name_en"] for r in top] == ["первая", "вторая"]
    слабая = rows[0]
    assert слабая.get("below_threshold") is True
    assert "ниже порога модели" in слабая["rank_penalty"]


def test_select_top_takes_a_below_threshold_position_when_no_one_else_is_left():
    """Мест выше порога не хватило — строка ниже порога идёт в ТОП с причиной."""
    rows = [_thr_row("слабая модель", 0.32, 0.90), _thr_row("первая", 0.80, 0.50)]
    top = stage2.select_top(rows, 3, set(), {}, threshold=0.38)
    assert [r["name_en"] for r in top] == ["первая", "слабая модель"]
    assert "ниже порога модели" in rows[0]["rank_penalty"]


def test_select_top_without_a_threshold_keeps_the_old_order():
    """Без порога правило выключено: порядок прежний."""
    rows = [_thr_row("слабая модель", 0.32, 0.90), _thr_row("первая", 0.80, 0.50)]
    top = stage2.select_top(rows, 2, set(), {})
    assert [r["name_en"] for r in top] == ["слабая модель", "первая"]
    assert "below_threshold" not in rows[0]


# --- разнообразие ТОП: одно слово не занимает все места ----------------------

def test_select_top_caps_positions_sharing_one_core_word(monkeypatch):
    """Пятая позиция со словом «agent» уступает место другой технологии.

    Живой замер 22.09.2026 (защита ИИ): восемь позиций из пятнадцати несли
    слово «agent», а «ai model watermarking» и «synthetic data for privacy»
    стояли ниже ТОП. Позиция не исключается — уходит в конец очереди и
    занимает место, только если других технологий не хватило.
    """
    monkeypatch.setattr(stage2, "TOP_CLUSTER_CAP", 2)
    rows = [{"name_en": "agent runtime security", "rank_score": 0.9},
            {"name_en": "agent identity verification", "rank_score": 0.8},
            {"name_en": "agent sandboxing tools", "rank_score": 0.7},
            {"name_en": "model watermarking", "rank_score": 0.6},
            {"name_en": "synthetic data privacy", "rank_score": 0.5}]

    top = stage2.select_top(rows, top=4, area_words={"ai", "security"}, name_stats={})

    assert [r["name_en"] for r in top] == ["agent runtime security", "agent identity verification",
                                           "model watermarking", "synthetic data privacy"]
    assert "со словом «agent»" in rows[2]["rank_penalty"]


def test_select_top_lets_a_crowded_word_back_when_nothing_else_is_left(monkeypatch):
    monkeypatch.setattr(stage2, "TOP_CLUSTER_CAP", 1)
    rows = [{"name_en": "agent runtime security", "rank_score": 0.9},
            {"name_en": "agent sandboxing tools", "rank_score": 0.7}]
    top = stage2.select_top(rows, top=2, area_words={"ai"}, name_stats={})
    assert [r["name_en"] for r in top] == ["agent runtime security", "agent sandboxing tools"]



def test_merge_similar_keeps_absorbed_names_for_the_answer():
    """Имя, склеенное до расчёта признаков, остаётся при позиции как `merged_from`."""
    cands = [{"name_en": "agentic payments", "name_ru": "а", "docs": [0], "aliases": [], "companies": []},
             {"name_en": "ai agentic payments", "name_ru": "б", "docs": [1], "aliases": [], "companies": []}]
    out = stage2.merge_similar(cands, {"fintech"})
    assert len(out) == 1 and out[0]["name_en"] == "agentic payments"
    assert out[0]["merged_from"] == ["ai agentic payments"]


def test_shares_query_phrase_needs_two_meaningful_words():
    assert stage2.shares_query_phrase("event based vision sensors", ["event-based vision sensor", "edge AI chip"])
    assert not stage2.shares_query_phrase("vision transformer", ["event-based vision sensor"])
    assert not stage2.shares_query_phrase("ai", ["ai agent"])


# --- гипотеза аналитика уступает находке ------------------------------------

def test_rank_multiplier_applies_only_to_pure_hypotheses(doc):
    """Множитель `HYP_RANK` получает только чистая гипотеза аналитика.

    Круг R1 25.09.2026 («Защита ИИ»): восемь позиций ТОП из пятнадцати — имена,
    предложенные моделью, с вероятностью ≈ 0,98, ни одно не совпало с сигналом
    датасета. Имя из головы модели при прочих равных уступает имени из
    документа. Три одинаковые строки, различаются только происхождением:
    находка живого поиска, чистая гипотеза, гипотеза, слившаяся с находкой;
    четвёртая — строка старого прогона без поля `origin`, но с паспортом.
    """
    from ws import hypotheses

    def row(origin=None):
        docs = [doc("Secure aggregation for inference launched", source_name="RSS · Издание А",
                    published="2026-08-01"),
                doc("Secure aggregation for inference in production", source_name="RSS · Издание Б",
                    published="2026-08-02")]
        r = _row("secure aggregation for inference", docs, probability=0.98, score=5)
        if origin:
            r["origin"] = origin
        return r

    находка, чистая, слитая, старая = row(), row(hypotheses.ORIGIN_HYP), row(hypotheses.ORIGIN_BOTH), row()
    старая["hypothesis"] = {"name_en": "secure aggregation for inference"}
    stage2.rank_included([находка, чистая, слитая, старая], {}, {"ai", "security"}, TODAY)

    assert чистая["rank_score"] == pytest.approx(находка["rank_score"] * stage2.HYP_RANK, abs=2e-4)
    assert чистая["rank_score"] < находка["rank_score"]
    assert stage2.HYP_RANK_NOTE in чистая["rank_penalty"]
    for r in (находка, слитая, старая):
        assert r["rank_score"] == находка["rank_score"]
        assert stage2.HYP_RANK_NOTE not in (r.get("rank_penalty") or "")


def test_hypothesis_multiplier_is_not_bounded_by_the_penalty_floor(doc):
    """Претензия к имени, а не к подтверждениям: предел понижений её не касается."""
    from ws import hypotheses
    docs = [doc("Статья", source_type=PUBLICATION, source_name="OpenAlex", published="2026-06-01",
                trust_level=3),
            doc("Препринт", source_type=PREPRINT, source_name="arXiv", published="2026-06-01",
                trust_level=3)]
    находка = _row("latent space anomaly detection", docs, probability=0.97, score=5)
    чистая = dict(находка, origin=hypotheses.ORIGIN_HYP, documents=[dict(d) for d in находка["documents"]])
    stage2.rank_included([находка, чистая], {}, {"ai", "security"}, TODAY)
    assert находка["rank_multiplier"] >= stage2.RANK_PENALTY_FLOOR
    assert чистая["rank_multiplier"] == pytest.approx(находка["rank_multiplier"] * stage2.HYP_RANK, abs=2e-3)


def _hyp(name: str, rank_score: float, origin: str | None = "hyp") -> dict:
    from ws import hypotheses
    row = {"name_en": name, "rank_score": rank_score}
    if origin == "hyp":
        row["origin"] = hypotheses.ORIGIN_HYP
    elif origin == "both":
        row["origin"] = hypotheses.ORIGIN_BOTH
    return row


def test_select_top_caps_pure_hypotheses_in_the_top(monkeypatch):
    """Четвёртая чистая гипотеза уступает место находке из документов.

    Слившаяся с живой находкой гипотеза («живой поиск и гипотеза аналитика»)
    в счёт потолка не идёт — это находка. Отложенная не исключается: уходит в
    конец очереди с причиной и стоит сразу ниже ТОП.
    """
    monkeypatch.setattr(stage2, "HYP_TOP_CAP", 3)
    rows = [_hyp("latent anomaly detection", 0.9),
            _hyp("activation clustering defense", 0.8),
            _hyp("model extraction prevention", 0.75, "both"),
            _hyp("input sanitization layer", 0.7),
            _hyp("gradient leakage prevention", 0.6),
            _hyp("content watermarking", 0.5, None),
            _hyp("red teaming", 0.4, None)]

    top = stage2.select_top(rows, top=6, area_words={"ai", "security"}, name_stats={})

    assert [r["name_en"] for r in top] == ["latent anomaly detection", "activation clustering defense",
                                           "model extraction prevention", "input sanitization layer",
                                           "content watermarking", "red teaming"]
    assert rows[4]["rank_penalty"] == "в ТОП уже 3 гипотезы аналитика — приоритет у находок из документов"
    assert all("rank_penalty" not in r for r in rows if r is not rows[4])


def test_select_top_lets_a_capped_hypothesis_back_when_nothing_else_is_left(monkeypatch):
    monkeypatch.setattr(stage2, "HYP_TOP_CAP", 1)
    rows = [_hyp("latent anomaly detection", 0.9), _hyp("input sanitization layer", 0.7)]
    top = stage2.select_top(rows, top=2, area_words={"ai"}, name_stats={})
    assert [r["name_en"] for r in top] == ["latent anomaly detection", "input sanitization layer"]
    assert "в ТОП уже 1 гипотеза аналитика" in rows[1]["rank_penalty"]


def test_select_top_ignores_the_cap_for_rows_without_origin(monkeypatch):
    """Старый прогон без поля `origin` (и без гипотез) потолка не замечает."""
    monkeypatch.setattr(stage2, "HYP_TOP_CAP", 1)
    rows = [{"name_en": "latent anomaly detection", "rank_score": 0.9, "hypothesis": {"name_en": "x"}},
            {"name_en": "input sanitization layer", "rank_score": 0.7},
            {"name_en": "content watermarking", "rank_score": 0.5}]
    top = stage2.select_top(rows, top=2, area_words={"ai"}, name_stats={})
    assert [r["name_en"] for r in top] == ["latent anomaly detection", "input sanitization layer"]
    assert all("rank_penalty" not in r for r in rows)
