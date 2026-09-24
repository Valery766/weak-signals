"""Правила этапа 2: что считается кандидатом, двойником и слабым сигналом.

Это те самые правила, которые в ТЗ называются «исключить зрелые технологии,
хайп, стандарты и шум с указанием причины». Они детерминированные и не ходят
в сеть, поэтому проверяются на синтетических документах — без источников,
без LLM и без обученной модели (её заменяет заглушка предсказания).
"""

from __future__ import annotations

import math
from datetime import date

import pytest

from ws import stage2
from ws.sources.base import COMPANY, NEWS, PREPRINT, PUBLICATION, REPORT, SourceDoc

# --------------------------------------------------------------------------
# 1. Имя кандидата: общее понятие и класс серийных изделий
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, area_words, generic", [
    ("ai powered platform", set(), True),            # одни слова-обёртки
    ("edge ai infrastructure", {"edge"}, True),      # обёртки плюс слово направления
    ("next generation digital solutions", set(), True),
    ("agentic payments", set(), False),              # оба слова содержательные
    ("optical circuit switching", {"fintech"}, False),
    ("ai agents in fintech", {"fintech"}, False),    # «agents» — уже суть, не обёртка
])
def test_is_generic_name(name, area_words, generic):
    assert stage2.is_generic_name(name, area_words) is generic


@pytest.mark.parametrize("name, mass", [
    ("commercial robotic mowers", True),   # изделие названо прямо
    ("robotic lawnmower fleet", True),
    ("consumer devices", True),            # «рыночное» слово в паре со словом-изделием
    ("household appliances", True),
    ("commercial deployment", False),      # «рыночное» слово само по себе — не приговор
    ("agentic payments", False),
    ("robot foundation model", False),
])
def test_mass_product_name(name, mass):
    assert stage2.mass_product_name(name) is mass


# --------------------------------------------------------------------------
# 2. Склейка двойников
# --------------------------------------------------------------------------


def test_core_words_ignores_wrappers_and_word_forms():
    """Смысловое ядро не зависит от обёрток, предлогов и числа слова."""
    core = stage2._core_words("robot foundation model", set())
    assert stage2._core_words("robotic foundation models", set()) == core
    assert stage2._core_words("foundation models for robots", set()) == core
    # Слова направления в ядро не входят: иначе «ai payments in fintech» и
    # «payments» в запросе про финтех оказались бы разными сигналами.
    assert stage2._core_words("ai agentic payments in fintech", {"fintech"}) == \
        stage2._core_words("agentic payments", set())


def test_stem_snimaet_mnozhestvennoe_chislo_do_obrezaniya_osnovy():
    """«markets» и «market» — одно слово. Раньше семибуквенное «markets»
    обрезалось до «marke», а «market» оставалось целым, и «prediction markets»
    с «prediction market platform» стояли в ТОП финтеха вдвоём (24.09.2026)."""
    assert stage2._stem("markets") == stage2._stem("market") == "market"
    assert stage2._stem("systems") == stage2._stem("system")
    assert stage2._stem("devices") == stage2._stem("device")
    # Длинные слова и прежние примеры — как были.
    assert stage2._stem("robotics") == stage2._stem("robots") == stage2._stem("robot") == "robot"
    assert stage2._stem("payments") == stage2._stem("payment") == "payme"
    assert stage2._stem("foundation") == "found" and stage2._stem("process") == "proce"
    core = set(stage2._core_words("prediction markets", set()))
    assert core < set(stage2._core_words("prediction market platform", set())), "ядра вложены"


def test_select_top_defers_prediction_market_platform_after_prediction_markets():
    rows = [{"name_en": "prediction markets", "rank_score": 0.9},
            {"name_en": "prediction market platform", "rank_score": 0.8},
            {"name_en": "tokenized deposits", "rank_score": 0.7}]
    top = stage2.select_top(rows, top=2, area_words={"fintech"})
    assert [r["name_en"] for r in top] == ["prediction markets", "tokenized deposits"]
    assert rows[1]["duplicate_of"] == "prediction markets"


def test_merge_similar_glues_twins_and_keeps_shortest_name():
    """Три формулировки одного понятия — один кандидат с самым коротким именем."""
    cands = [
        {"name_en": "robotic foundation models", "docs": [0], "aliases": ["RFM"], "companies": ["Skild"]},
        {"name_en": "robot foundation model", "docs": [1]},
        {"name_en": "foundation models for robots", "docs": [2], "companies": ["Physical Intelligence"]},
    ]
    merged = stage2.merge_similar(cands, set())
    assert len(merged) == 1
    one = merged[0]
    assert one["name_en"] == "robot foundation model"        # обёртки — шум
    assert one["docs"] == [0, 1, 2]                          # подтверждения складываются
    assert "robotic foundation models" in one["aliases"]     # длинные варианты — в синонимы
    assert "foundation models for robots" in one["aliases"]
    assert one["companies"] == ["Skild", "Physical Intelligence"]


def test_merge_similar_glues_subset_with_one_extra_word():
    """«agentic payments» ⊂ «agentic payments for apis» — один сигнал."""
    merged = stage2.merge_similar([{"name_en": "agentic payments", "docs": [0]},
                                   {"name_en": "agentic payments for apis", "docs": [1]}], set())
    assert [c["name_en"] for c in merged] == ["agentic payments"]
    assert merged[0]["aliases"] == ["agentic payments for apis"]


def test_merge_similar_keeps_different_technologies_apart():
    """Общее слово «security» не делает межсетевой экран облачной платформой."""
    merged = stage2.merge_similar([{"name_en": "ai security firewall", "docs": [0]},
                                   {"name_en": "ai security platform for cloud", "docs": [1]}], set())
    assert [c["name_en"] for c in merged] == ["ai security firewall", "ai security platform for cloud"]


# --------------------------------------------------------------------------
# 3. Препринт и журнальная версия — одна работа
# --------------------------------------------------------------------------


def test_unique_works_merges_preprint_and_journal_version(doc):
    """Самый частый способ выдать заголовок статьи за сигнал — посчитать её трижды."""
    preprint = doc("Federated learning for data fusion in IoMT",
                   source_type=PREPRINT, source_name="arXiv", trust_level=1)
    journal = doc("Federated Learning for Data Fusion in IoMT: a survey",
                  source_type=PUBLICATION, source_name="OpenAlex", trust_level=1)
    other = doc("Quantum error correction with surface codes",
                source_type=PUBLICATION, source_name="OpenAlex", trust_level=1)

    kept = stage2.unique_works([preprint, journal, other])

    assert [d.title for d in kept] == [preprint.title, other.title]


# --------------------------------------------------------------------------
# 4. Документ действительно про запрос
# --------------------------------------------------------------------------


def test_mentions_strict_requires_both_words(doc):
    """Строгий режим: у двухсловного запроса должны найтись оба слова."""
    about = doc("Stripe launches agentic payments for merchants",
                snippet="Новые рельсы agentic payments позволяют агентам платить.")
    aside = doc("Agentic AI arrives in retail", snippet="Агенты повсюду, о платежах ни слова")

    assert stage2._mentions(about, "agentic payments") is True
    assert stage2._mentions(aside, "agentic payments") is False
    # Мягкий режим (новость о компании): хватает одного значимого слова.
    assert stage2._mentions(aside, "agentic payments", loose=True) is True


def test_mentions_two_thirds_for_long_queries(doc):
    """Три слова и больше — не меньше двух третей, иначе теряются уместные документы."""
    two_of_three = doc("Robot foundation models for warehouses", snippet="новая модель")
    assert stage2._mentions(two_of_three, "robot foundation model") is True
    assert stage2._mentions(two_of_three, "vision language action model for robots") is False


# --------------------------------------------------------------------------
# 5. Причина исключения
# --------------------------------------------------------------------------


@pytest.fixture
def market_docs(doc):
    """Три рыночных подтверждения: кандидат проходит все «жёсткие» правила."""
    return [doc("Fintech startup raises $10M", snippet="startup raises seed round"),
            doc("Vendor launches the product", snippet="launches in production"),
            doc("Обзор рынка", snippet="нейтральный текст без слов внедрения")]


def test_exclusion_few_documents(doc, prediction):
    """Один документ — не подтверждение, даже если модель уверена."""
    reason = stage2.exclusion_reason("agentic payments", prediction(0.95), {},
                                     [doc("Agentic payments pilot")])
    assert reason and reason.startswith("недостаточно подтверждений")


def test_exclusion_only_untrusted_documents(doc, prediction):
    """Два документа уровня доверия 3–4 — тоже мало: нужен третий."""
    weak = [doc("Пост в блоге", trust_level=3), doc("Агрегатор", trust_level=4)]
    assert stage2.exclusion_reason("agentic payments", prediction(0.95), {}, weak)


def test_exclusion_only_reports(doc, prediction):
    """Абзац отчёта совпадает почти с любым кандидатом направления."""
    reports = [doc("Отчёт McKinsey", source_type=REPORT, trust_level=1),
               doc("Отчёт WEF", source_type=REPORT, trust_level=1)]
    reason = stage2.exclusion_reason("agentic payments", prediction(0.95), {}, reports)
    assert reason and "только цитаты из аналитических отчётов" in reason


def test_exclusion_single_paper_despite_high_probability(doc, prediction):
    """Препринт плюс его журнальная версия при вероятности 0,95 — всё равно статья."""
    docs = [doc("Federated learning for data fusion in IoMT",
                source_type=PREPRINT, source_name="arXiv", trust_level=1),
            doc("Federated Learning for Data Fusion in IoMT: a survey",
                source_type=PUBLICATION, source_name="OpenAlex", trust_level=1)]

    reason = stage2.exclusion_reason("federated data fusion", prediction(0.95), {}, docs)

    assert reason.startswith("единичная научная работа: 1 публикация")
    assert "препринт и журнальная версия считаются одной работой (2 документа → 1)" in reason


def test_exclusion_mass_product_by_name(doc, prediction, market_docs):
    """«Commercial robotic mowers» модель оценивает в 0,94 — решаем по имени."""
    reason = stage2.exclusion_reason("commercial robotic mowers", prediction(0.94), {}, market_docs)
    assert reason and reason.startswith("массовый продукт")


def test_exclusion_standard(doc, prediction, market_docs):
    """Стандарт и протокол — не зарождающаяся технология."""
    reason = stage2.exclusion_reason("ISO 20022 messaging", prediction(0.9), {}, market_docs)
    assert reason == "стандарт или протокол, а не зарождающаяся технология"


def test_exclusion_mature_by_wikipedia(doc, prediction, market_docs):
    """Низкая вероятность плюс давняя статья в Википедии — зрелая, с числами в причине."""
    feats = {"wiki_age": 9.0, "openalex_total": 7.0}
    reason = stage2.exclusion_reason("kubernetes operators", prediction(0.05), feats, market_docs)
    assert reason and reason.startswith("зрелая технология: статья в Википедии 9 лет")


def test_exclusion_hype(doc, prediction, market_docs):
    """Много новостей и ни публикаций, ни кода, ни патентов — хайп."""
    feats = {"news_365d": 2.5, "openalex_total": 0.5, "github_total": 0.0}
    reason = stage2.exclusion_reason("quantum fintech", prediction(0.05), feats, market_docs)
    assert reason == "хайп: много новостей, но нет ни публикаций, ни кода, ни патентов"


def test_borderline_candidate_stays(doc, prediction, market_docs):
    """Пограничный кандидат остаётся в выдаче: жюри видит честную вероятность."""
    feats = {"wiki_age": 1.0, "openalex_total": 1.2, "news_365d": 1.0}
    assert stage2.exclusion_reason("agentic payments", prediction(0.4, label=0), feats, market_docs) is None


# --------------------------------------------------------------------------
# 6. Стадия и тренд (балл по методике организаторов = стадия + тренд)
# --------------------------------------------------------------------------
# Правила откалиброваны на разметке организаторов 17.09.2026 (прежняя лестница
# давала MAE стадии 1,6 против 0,85 у константы); их граничные случаи —
# в tests/test_stage_trend.py.


# --------------------------------------------------------------------------
# 7. Подтверждения: порядок, дубликаты и лимит цитат из отчётов
# --------------------------------------------------------------------------


def test_evidence_for_order_duplicates_and_report_limit(doc, list_source):
    """Первоисточники впереди, дубликаты сняты, отчётов не больше MAX_REPORT_DOCS."""
    name = "agentic payments"
    base = [doc("Stripe launches agentic payments", url="https://example.org/base-1"),
            doc("Agentic payments: a survey", source_type=PREPRINT, source_name="arXiv",
                trust_level=1, url="https://example.org/base-2")]
    # Прямой поиск возвращает два дубликата (по ссылке и по названию) и две новинки.
    same_url = doc("Другой заголовок про agentic payments", url="https://example.org/base-1")
    same_title = doc("Agentic payments: a survey", url="https://example.org/other")
    fresh_2026 = doc("Visa pilots agentic payments", published="2026-04-01")
    fresh_2025 = doc("Mastercard tests agentic payments", published="2025-11-01")
    news = list_source([same_url, same_title, fresh_2026, fresh_2025])
    reports = list_source([doc(f"Отчёт {i} про agentic payments", source_type=REPORT,
                               source_name="Аналитические отчёты · McKinsey", trust_level=1)
                           for i in range(1, 4)])

    out = stage2.evidence_for({"news": news, "reports": reports}, name, base, use_cache=False)

    assert [d.url for d in out[:2]] == [b.url for b in base]          # первоисточники первыми
    assert [d.title for d in out[2:4]] == [fresh_2026.title, fresh_2025.title]  # свежие вперёд
    assert sum(1 for d in out if d.source_type == REPORT) == stage2.MAX_REPORT_DOCS
    assert [d.source_type for d in out[-2:]] == [REPORT, REPORT]      # отчёты — в конце
    assert len(out) == 6


def test_evidence_for_limits_to_eight(doc, list_source):
    """Подтверждений на кандидата не больше восьми: карточка пишется по ним."""
    base = [doc("Stripe launches agentic payments")]
    many = list_source([doc(f"Банк {i} внедряет agentic payments") for i in range(10)])
    out = stage2.evidence_for({"news": many}, "agentic payments", base, limit=10, use_cache=False)
    assert len(out) == 8


def test_evidence_for_uses_disk_cache(doc, list_source, monkeypatch, tmp_path):
    """Повторный запрос берёт подтверждения с диска, а не из десяти сетевых вызовов."""
    monkeypatch.setattr(stage2.EVIDENCE_CACHE, "dir", tmp_path / "evidence_cache")
    news = list_source([doc("Visa pilots agentic payments")])
    base = [doc("Stripe launches agentic payments")]

    first = stage2.evidence_for({"news": news}, "agentic payments", base)
    queries_after_first = len(news.queries)
    second = stage2.evidence_for({"news": news}, "agentic payments", base)

    assert queries_after_first == 1
    assert len(news.queries) == 1                                     # второй раз в источник не ходили
    assert [d.url for d in second] == [d.url for d in first]
    assert all(isinstance(d, SourceDoc) for d in second)


def test_научные_индексы_спрашивают_только_названием(doc, list_source):
    """Синоним стоит научному индексу 10 кредитов, а бесплатному — ничего.

    Замер 21.09.2026: подтверждения кандидатов делали 410 поисков в OpenAlex
    и его arXiv-части на один вопрос жюри — 4 100 кредитов при дневном лимите
    ключа 10 000, то есть дороже, чем сбор, признаки и проверка фраз вместе
    взятые. При этом из 190 научных подтверждений семи прогонов 129 (68 %)
    находятся и по самому названию, а синонимы дали 61 документ на семь
    областей. Поэтому синонимы остаются у всех бесплатных источников и
    уходят из двух платных.
    """
    наука = list_source([doc("Agentic payments в научной работе")], name="OpenAlex")
    лента = list_source([doc("Agentic payments в новостях")], name="RSS")

    stage2.search_evidence({"openalex": наука, "news": лента}, "agentic payments",
                           aliases=["agent payment protocols", "know your agent"])

    assert [q for q, _ in наука.queries] == ["agentic payments"]
    assert sorted(q for q, _ in лента.queries) == sorted(
        ["agentic payments", "agent payment protocols", "know your agent"])


def test_evidence_for_skips_documents_not_about_the_candidate(doc, list_source):
    """Найденный документ должен быть про кандидата, а не просто свежий."""
    base = [doc("Stripe launches agentic payments")]
    off_topic = list_source([doc("Крупный банк обновил мобильное приложение")])
    out = stage2.evidence_for({"news": off_topic}, "agentic payments", base, use_cache=False)
    assert [d.url for d in out] == [base[0].url]


def test_merge_parenthetical_and_specialisation():
    """Аббревиатура в скобках и уточнение трёхсловного ядра склеиваются
    (пример с живого стенда 17.09: два «know your agent» в одном ТОП)."""
    from ws.stage2 import merge_similar
    names = ["know your agent", "know your agent (kya) identity verification", "agent identity standard"]
    cands = [{"name_en": n, "name_ru": n, "docs": [i], "aliases": [], "companies": []} for i, n in enumerate(names)]
    merged = merge_similar(cands, {"fintech", "finance"})
    got = {m["name_en"]: sorted(m["docs"]) for m in merged}
    assert got["know your agent"] == [0, 1]
    assert "agent identity standard" in got


# --------------------------------------------------------------------------
# 8. Правила зрелости, не зависящие от вероятности модели
# --------------------------------------------------------------------------
# Пороги подобраны так, чтобы ни одно правило не сняло ни одного из 100 слабых
# сигналов организаторов (data/features/stage2.jsonl, канонические термины).
# Ровно поэтому правило «по Википедии» осталось под воротами вероятности:
# у пяти сигналов организаторов статья старше шести лет, у swarm robotics —
# 22 года. Замеры и цены правил — docs/methodology.md, раздел 5.


def test_mature_long_in_science_is_hard_rule(prediction, market_docs):
    """«Давно в науке и не растёт» работает при любой вероятности модели."""
    feats = {"openalex_total": 9.2, "openalex_older_share": 0.38, "openalex_growth": 0.21}
    reason = stage2.exclusion_reason("algorithmic load planning", prediction(0.95), feats, market_docs)
    assert reason and reason.startswith("давно в науке и не растёт")
    assert "38 %" in reason and "рост за два года +0.2" in reason


def test_mature_long_in_science_keeps_organizers_signal(prediction, market_docs):
    """Запас порога: у самого «научного» сигнала организаторов openalex_total 7,93."""
    feats = {"openalex_total": 7.93, "openalex_older_share": 0.40, "openalex_growth": 0.37}
    assert stage2.exclusion_reason("swarm robotics", prediction(0.64), feats, market_docs) is None


def test_mature_by_older_share_survives_silent_openalex(prediction, market_docs):
    """Страховка на случай, когда OpenAlex молчит: считаем по всем источникам."""
    feats = {"openalex_total": 0.0, "w_older_share": 0.49, "total_volume": 14.6, "n_old": 3.0}
    reason = stage2.exclusion_reason("collaborative robotics", prediction(0.33), feats, market_docs)
    assert reason and reason.startswith("зрелая технология: 49 % упоминаний старше четырёх лет")
    # У сигналов организаторов взвешенная доля старых упоминаний не выше 0,39.
    near = dict(feats, w_older_share=0.39)
    assert stage2.exclusion_reason("collaborative robotics", prediction(0.33), near, market_docs) is None


def test_mature_mass_technology_by_breadth(prediction, market_docs):
    """Массовая технология: найдена везде, публикаций десятки тысяч, роста нет."""
    feats = {"breadth": 5.0, "openalex_total": 9.96, "openalex_growth": 0.9,
             "openalex_older_share": 0.13}
    reason = stage2.exclusion_reason("edge ai applications", prediction(0.5), feats, market_docs)
    assert reason and reason.startswith("массовая технология: найдена в 5 источниках")


def test_mature_by_wikipedia_stays_behind_probability_gate(prediction, market_docs):
    """Мягкое правило (статья от шести лет, ~400 публикаций) остаётся ниже ворот:
    организаторы зовут слабым сигналом и swarm robotics со статьёй 2004 года —
    пока наука по ней растёт, уверенный классификатор её оставляет."""
    feats = {"wiki_exists_en": 1.0, "wiki_age": 22.0, "openalex_total": 7.93, "openalex_growth": 1.2}
    assert stage2.exclusion_reason("swarm robotics", prediction(0.64), feats, market_docs) is None
    reason = stage2.exclusion_reason("swarm robotics", prediction(0.05), feats, market_docs)
    assert reason and reason.startswith("зрелая технология: статья в Википедии 22 лет")


def test_mature_by_wikipedia_with_big_stagnant_science_is_hard_rule(prediction, market_docs):
    """LFP-катоды: статья 19 лет, ~1 700 публикаций, роста нет — зрелая при любой
    вероятности. Проверка «как жюри» 22.09.2026 нашла их первыми в ТОП с 0,87."""
    feats = {"wiki_exists_en": 1.0, "wiki_age": 19.0, "openalex_total": 7.4, "openalex_growth": 0.1}
    reason = stage2.exclusion_reason("lfp cathodes", prediction(0.87), feats, market_docs)
    assert reason and reason.startswith("зрелая технология: статья в Википедии 19 лет")
    assert "сформированное направление" in reason
    # Растущая наука при той же статье — правило молчит: направление ещё движется.
    feats["openalex_growth"] = 1.4
    assert stage2.exclusion_reason("lfp cathodes", prediction(0.87), feats, market_docs) is None


# --------------------------------------------------------------------------
# 9. Проверка названия: имя технологии или кусок шапки одной статьи
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, penalty", [
    ("agentic commerce", 0),                       # канонический термин
    ("robot foundation model", 0),
    ("P&ID generation", 0),                        # «&» внутри аббревиатуры не штрафуется
    ("zero-shot sim-to-real", 0),
    ("ai & insurtech innovations", 5),             # союз, хвост-рубрика, обёртки
    ("ai enabled robotic system for refurbishment", 3),   # длина плюс одни обёртки
    ("cv and robotics for fish farms", 4),         # союз «and» и длина
    ("Transforming crypto asset management", 2),   # глагол заголовка
    ("The future of payments", 2),                 # артикль в начале заголовка
])
def test_headline_penalty(name, penalty):
    assert stage2.headline_penalty(name) == penalty


def test_name_evidence_counts_documents_and_publishers(doc):
    """Точная фраза, устойчивая к дефису, множественному числу и «&»."""
    pool = [doc("Agentic payments arrive at checkout", source_name="Google News · Forbes"),
            doc("Agentic-payment rails for banks", source_name="Google News · Reuters"),
            doc("Всё про платежи", source_name="Google News · Forbes"),
            doc("Agentic payments arrive at checkout", source_name="Google News · Yahoo")]

    st = stage2.name_evidence("agentic payments", pool)

    assert st["doc_n"] == 2                 # четвёртый документ — дубль по заголовку
    assert st["doc_pub"] == 2               # Forbes и Reuters
    assert st["solo_head"] is False
    assert st["pool"] == 4


def test_name_evidence_marks_name_cut_from_the_headline(doc):
    """Имя — начало заголовка единственного документа (правило C)."""
    pool = [doc("AI-Driven Algorithmic Engine: transforming crypto asset management",
                source_name="OpenAlex · Journal"),
            doc("Рынок криптоактивов", source_name="Google News · Forbes")]
    st = stage2.name_evidence("ai driven algorithmic engine", pool)
    assert st == {"doc_n": 1, "doc_pub": 1, "solo_head": True, "pool": 2}


def test_publisher_of_separates_repositories_of_one_site(doc):
    """Шесть репозиториев GitHub — шесть издателей, а не один github.com."""
    a = doc("Proof of reserves attestations", source_name="GitHub",
            url="https://github.com/chainsafe/por")
    b = doc("Proof of reserves attestations", source_name="GitHub",
            url="https://github.com/ledger/por")
    assert stage2.publisher_of(a) != stage2.publisher_of(b)
    assert stage2.publisher_of(doc("Новость", source_name="Google News · Forbes")) == "forbes"


def test_name_check_rejects_title_of_a_single_article():
    """Правило A: имя есть ровно в одном документе и ни в одном индексе."""
    stats = {"doc_n": 1, "doc_pub": 1, "solo_head": True, "pool": 300}
    reason, penalty = stage2.name_check("ai driven algorithmic engine", stats, {"openalex_total": 0.69})
    assert reason and reason.startswith("название встречается только в одном документе")
    assert penalty is False


def test_name_check_rejects_headline_without_confirmation():
    """Правило B: признаки заголовка и ни одного независимого подтверждения."""
    stats = {"doc_n": 1, "doc_pub": 1, "solo_head": False, "pool": 300}
    feats = {"github_total": 1.39}          # 3 упоминания в одном индексе — ИНД есть, СИЛЬН.ИНД нет
    reason, _ = stage2.name_check("ai & insurtech innovations", stats, feats)
    assert reason and reason.startswith("похоже на заголовок статьи")


@pytest.mark.parametrize("name, stats, feats", [
    # Два независимых документа отменяют обе проверки.
    ("cloud native embedded finance platform", {"doc_n": 2, "doc_pub": 2, "pool": 300}, {}),
    # Статья в Википедии отменяет правило A.
    ("agentic commerce", {"doc_n": 1, "doc_pub": 1, "pool": 300}, {"wiki_exists_en": 1.0}),
    # Устоявшийся термин: 1974 публикации в индексе.
    ("agentic commerce", {"doc_n": 1, "doc_pub": 1, "pool": 300}, {"openalex_total": 7.59}),
    # Офлайн-расчёт без пула документов: правило A не применяется.
    ("neuromorphic ip", {"doc_n": 0, "doc_pub": 0, "pool": 0}, {}),
])
def test_name_check_passes_confirmed_names(name, stats, feats):
    assert stage2.name_check(name, stats, feats)[0] is None


def test_name_check_soft_penalty_for_name_from_one_headline():
    """Правило C — только штраф ранга, не исключение."""
    stats = {"doc_n": 1, "doc_pub": 1, "solo_head": True, "pool": 300}
    reason, penalty = stage2.name_check("all optical edge computing", stats, {"openalex_total": 3.0})
    assert reason is None and penalty is True


def test_name_check_runs_before_maturity(doc, prediction, market_docs):
    """Причина исключения называет именно название, а не зрелость."""
    stats = {"doc_n": 1, "doc_pub": 1, "solo_head": True, "pool": 300}
    reason = stage2.exclusion_reason("ai driven algorithmic engine", prediction(0.99), {},
                                     market_docs, name_stats=stats)
    assert reason and reason.startswith("название встречается только в одном документе")


# --------------------------------------------------------------------------
# 10. Смягчение правила «единичная научная работа»
# --------------------------------------------------------------------------


def _papers(doc, n, published="2026-08-01", venue="OpenAlex · Журнал {}"):
    return [doc(f"Работа {i} про тактильные сенсорные покрытия", source_type=PUBLICATION,
                source_name=venue.format(i), trust_level=1, published=published,
                url=f"https://example.org/p{i}") for i in range(n)]


def test_fresh_science_at_high_probability_stays(doc, prediction):
    """Три свежие работы от трёх издателей при вероятности 0,95 — ранняя стадия."""
    feats = {"openalex_total": 0.0}
    reason = stage2.exclusion_reason("tactile sensing skin", prediction(0.95), feats,
                                     _papers(doc, 3), name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     today=date(2026, 9, 18))
    assert reason is None


def test_one_work_republished_is_still_one_work(doc, prediction):
    """Одна статья, выложенная пять раз одним издателем, смягчения не даёт."""
    papers = [doc(f"Security architecture of the AI-native fintech {i}", source_type=PUBLICATION,
                  source_name="OpenAlex · Zenodo", trust_level=1, published="2026-08-29",
                  url=f"https://example.org/z{i}") for i in range(5)]
    reason = stage2.exclusion_reason("continuous coherence security", prediction(0.89), {},
                                     papers, name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     today=date(2026, 9, 18))
    assert reason and reason.startswith("единичная научная работа")


def test_mature_term_with_fresh_search_results_is_not_softened(doc, prediction):
    """Свежи только результаты поиска, а термин науке известен шесть лет."""
    feats = {"openalex_total": 3.83, "openalex_first_age": 6.0}
    reason = stage2.exclusion_reason("facial biometrics in mfa", prediction(0.91), feats,
                                     _papers(doc, 5), name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     today=date(2026, 9, 18))
    # Формулировка зависит от числа найденных работ («единичная научная работа»
    # при одной-двух, «подтверждается только наукой» при трёх и больше), само
    # решение — нет: подтверждения вне науки не нашлось.
    assert reason and "ни одного подтверждения вне науки" in reason


def test_old_papers_are_not_softened(doc, prediction):
    """Публикации старше 18 месяцев — по-прежнему «тема статьи»."""
    reason = stage2.exclusion_reason("tactile sensing skin", prediction(0.95), {},
                                     _papers(doc, 3, published="2024-01-01"),
                                     name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     today=date(2026, 9, 18))
    assert reason and "ни одного подтверждения вне науки" in reason


def test_low_probability_is_not_softened(doc, prediction):
    """Смягчение работает только при высокой вероятности модели."""
    reason = stage2.exclusion_reason("tactile sensing skin", prediction(0.4, label=0), {},
                                     _papers(doc, 3), name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     today=date(2026, 9, 18))
    assert reason and "ни одного подтверждения вне науки" in reason


# --- «подтверждается только наукой»: растущий ряд вместо исключения --------
# Разбор потерь 21.09.2026: исключение по этому правилу стоило восьми
# кандидатов, и среди них были сигналы заказчика — орбитальные вычисления
# (7 работ), магнитоуправляемые микророботы, самозалечивающийся
# диэлектрический эластомер, эластомерные искусственные мышцы. В deep-tech
# ранняя стадия так и выглядит: год-полтора технология живёт в публикациях
# и только потом попадает в ленту. ТЗ прямо называет научные публикации
# источником, поэтому исключать такое нельзя; понижать ранг — можно, и
# понижение «нет практических подтверждений» остаётся при позиции.


def _series(last2: int, growth: float, source: str = "openalex") -> dict:
    """Признаки ряда публикаций: столько-то работ за два года и такой-то рост."""
    return {f"{source}_last2": math.log1p(last2), f"{source}_growth": growth}


@pytest.mark.parametrize("last2, growth, растёт", [
    (3, 0.4, True),      # три работы за два года и рост — ранняя стадия
    (9, 0.2, True),
    (2, 0.9, False),     # работ мало: две бывают препринтом и журнальной версией
    (9, 0.0, False),     # ряд не растёт
    (9, -0.5, False),    # ряд падает — тема доживает свой век
    (0, 0.0, False),
])
def test_growing_papers(last2, growth, растёт):
    assert stage2.growing_papers(_series(last2, growth)) is растёт


def test_science_only_candidate_with_a_growing_series_stays(doc, prediction):
    """Ряд свежий и растёт — кандидат остаётся в выдаче, а не исключается.

    Вероятность здесь ниже `FRESH_PAPER_PROB`, а даты работ — трёхлетней
    давности: прежнее смягчение по найденным документам не срабатывает
    ни по одному из двух своих условий. Решает именно ряд в индексе.
    """
    reason = stage2.exclusion_reason(
        "orbital edge computing", prediction(0.62), _series(7, 0.8),
        _papers(doc, 4, published="2023-05-01"),
        name_stats={"doc_n": 4, "doc_pub": 4, "pool": 300}, today=date(2026, 9, 21))
    assert reason is None


def test_science_only_candidate_with_a_flat_series_is_still_excluded(doc, prediction):
    """Ряд не растёт — это тема статьи, и правило работает как прежде."""
    reason = stage2.exclusion_reason(
        "orbital edge computing", prediction(0.62), _series(7, -0.3),
        _papers(doc, 4, published="2023-05-01"),
        name_stats={"doc_n": 4, "doc_pub": 4, "pool": 300}, today=date(2026, 9, 21))
    assert reason and "ни одного подтверждения вне науки" in reason


def test_a_growing_science_only_position_still_loses_rank(doc):
    """Смягчение не бесплатное: позиция без практики остаётся с понижением.

    Банковское жюри справедливо требует практики, и ТЗ разрешает оставить
    такой сигнал только с честной отметкой. Отметка называет и то, и другое:
    практических подтверждений нет, но ряд публикаций растёт.
    """
    row = {"name_en": "orbital edge computing", "probability": 0.62, "score": 5,
           "documents": [d.to_dict() for d in _papers(doc, 4)],
           "features": _series(7, 0.8), "companies": []}
    stage2.rank_included([row], {"orbital edge computing": {"doc_n": 4, "doc_pub": 4}},
                         {"edge"}, date(2026, 9, 21))
    assert "нет практических подтверждений" in row["rank_penalty"]
    assert "ряд публикаций свежий и растёт" in row["rank_penalty"]


# --------------------------------------------------------------------------
# 11. Направление, ТОП без двойников и практические подтверждения
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, topic, belongs", [
    ("humanoid robots", {"robotics"}, True),            # робот в запросе о робототехнике
    ("space robotics", {"robotics"}, True),
    ("drone swarm defence", {"robotics"}, False),       # слова направления в имени нет
    ("autonomous driving", {"robotics"}, False),
    ("deepfake detection", {"fintech", "innovations"}, False),
    # Слова-обёртки направления в расчёт не идут, иначе вердикт снимался бы у всех.
    ("quantum proofing", {"fintech", "innovations"}, False),
])
def test_belongs_to_topic(name, topic, belongs):
    assert stage2.belongs_to_topic(name, topic) is belongs


def test_select_top_moves_narrower_twin_out_of_the_top():
    """Одно понятие не занимает два места в ТОП: уточнение уходит в конец."""
    rows = [{"name_en": "swarm robotics", "rank_score": 0.9},
            {"name_en": "agricultural swarm robotics", "rank_score": 0.8},
            {"name_en": "robot foundation model", "rank_score": 0.7}]

    top = stage2.select_top(rows, top=2, area_words={"robotics"})

    assert [r["name_en"] for r in top] == ["swarm robotics", "robot foundation model"]
    assert rows[1]["duplicate_of"] == "swarm robotics"
    assert "то же понятие" in rows[1]["rank_penalty"]


def test_select_top_takes_the_twin_when_there_is_nothing_else():
    """Если позиций не хватает, уточнение всё-таки попадает в ТОП — с пометкой."""
    rows = [{"name_en": "swarm robotics", "rank_score": 0.9},
            {"name_en": "agricultural swarm robotics", "rank_score": 0.8}]
    top = stage2.select_top(rows, top=15, area_words={"robotics"})
    assert [r["name_en"] for r in top] == ["swarm robotics", "agricultural swarm robotics"]
    assert top[1]["duplicate_of"] == "swarm robotics"


def test_merge_similar_glues_swarm_robotics_and_robot_swarms():
    """«swarm robotics» и «robot swarms» — одно понятие: основа слова направления
    считается так же, как основа слова имени."""
    cands = [{"name_en": "swarm robotics", "docs": [0]},
             {"name_en": "robot swarms", "docs": [1]},
             {"name_en": "collaborative robots", "docs": [2]},
             {"name_en": "collaborative robotics", "docs": [3]}]
    merged = stage2.merge_similar(cands, {"robotics", "robots"})
    assert len(merged) == 2
    assert sorted(merged[0]["docs"]) == [0, 1] and sorted(merged[1]["docs"]) == [2, 3]
    assert merged[0]["aliases"] == ["swarm robotics"]      # длинный вариант — в синонимы
    assert merged[1]["aliases"] == ["collaborative robotics"]


def test_merge_similar_keeps_umbrella_term_apart_from_its_specialisation():
    """«stablecoins» не поглощает «stablecoin settlement rails»: зрелое имя
    не должно вытеснять настоящий сигнал (уточнения разбираются по документам)."""
    merged = stage2.merge_similar([{"name_en": "stablecoins", "docs": [0]},
                                   {"name_en": "stablecoin settlement rails", "docs": [1]}],
                                  {"fintech"})
    assert [c["name_en"] for c in merged] == ["stablecoins", "stablecoin settlement rails"]


# --------------------------------------------------------------------------
# 12. Наследование зрелости
# --------------------------------------------------------------------------


def test_inherit_maturity_removes_child_of_mature_parent():
    """«agricultural robotics» снята как зрелая — «agricultural swarm robotics»
    не занимает место в ТОП того же ответа."""
    rows = [{"name_en": "agricultural robotics",
             "exclusion_reason": "зрелая технология: статья в Википедии 19 лет, публикаций около 2879"},
            {"name_en": "agricultural swarm robotics", "exclusion_reason": None},
            {"name_en": "robot foundation model", "exclusion_reason": None}]
    stats = {"agricultural swarm robotics": {"doc_n": 1, "doc_pub": 1},
             "robot foundation model": {"doc_n": 1, "doc_pub": 1}}

    assert stage2.inherit_maturity(rows, stats, {"robotics"}) == 1

    assert rows[1]["exclusion_reason"].startswith("уточнение зрелой технологии «agricultural robotics»")
    assert rows[2]["exclusion_reason"] is None        # другое понятие — не трогаем


def test_inherit_maturity_spares_child_with_its_own_documents():
    """Уточнения зрелых понятий бывают настоящими сигналами: «stablecoins»
    зрелые, а «stablecoin settlement rails» — нет. Спасает документная ветка."""
    rows = [{"name_en": "stablecoins",
             "exclusion_reason": "зрелая технология: статья в Википедии 8 лет, публикаций около 4151"},
            {"name_en": "stablecoin settlement rails", "exclusion_reason": None}]
    stats = {"stablecoin settlement rails": {"doc_n": 4, "doc_pub": 3}}

    assert stage2.inherit_maturity(rows, stats, {"fintech"}) == 0
    assert rows[1]["exclusion_reason"] is None


def test_inherit_maturity_ignores_non_maturity_reasons():
    """Родитель снят как шум или как заголовок — наследовать нечего."""
    rows = [{"name_en": "agricultural robotics",
             "exclusion_reason": "шум: не технология, а область применения"},
            {"name_en": "agricultural swarm robotics", "exclusion_reason": None}]
    assert stage2.inherit_maturity(rows, {"agricultural swarm robotics": {"doc_n": 0}}, {"robotics"}) == 0
    assert rows[1]["exclusion_reason"] is None


# --------------------------------------------------------------------------
# 13. Практические подтверждения и реестр источников
# --------------------------------------------------------------------------


def test_yandex_is_registered_as_evidence_source():
    """Поиск Яндекса — источник подтверждений; реестр пропускает недоступные."""
    assert "yandex" in stage2.EVIDENCE
    assert "yandex" in stage2.NEWSY


def test_evidence_works_without_the_yandex_connector(doc, list_source):
    """Пока коннектора нет, ключ просто не встречается в реестре источников."""
    base = [doc("Stripe launches agentic payments")]
    news = list_source([doc("Visa pilots agentic payments")])
    out = stage2.evidence_for({"news": news}, "agentic payments", base, use_cache=False)
    assert len(out) == 2


def test_evidence_uses_the_yandex_connector_when_it_is_registered(doc, list_source):
    """Когда коннектор появится, подтверждения из него попадут в карточку."""
    base = [doc("Stripe launches agentic payments")]
    ya = list_source([doc("Банк тестирует agentic payments", language="ru",
                          source_name="Яндекс · vedomosti.ru")])
    out = stage2.evidence_for({"yandex": ya}, "agentic payments", base, use_cache=False)
    assert [d.source_name for d in out] == ["RSS · Тестовое СМИ", "Яндекс · vedomosti.ru"]


def _row(name, docs, probability=0.9, score=5):
    return {"name_en": name, "probability": probability, "score": score,
            "documents": docs, "features": {"openalex_total": 7.0}}


def test_rank_penalty_for_position_without_practical_evidence(doc):
    """Позиция ТОП не может опираться только на научные статьи и отчёты."""
    papers = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                  trust_level=1, url=f"https://example.org/p{i}").to_dict() for i in range(4)]
    report = [doc("Отчёт McKinsey", source_type=REPORT,
                  source_name="Аналитические отчёты · McKinsey", trust_level=1).to_dict()]
    paper_row = _row("mqtt enabled iot architecture", papers + report)
    market = [doc("Стартап привлёк раунд").to_dict(), doc("Вендор запустил продукт").to_dict()]
    market_row = _row("agentic commerce", market)

    stage2.rank_included([paper_row, market_row], {})

    assert "нет практических подтверждений" in paper_row["rank_penalty"]
    # «Научность» понижает ранг ОДИН раз: доля научных подтверждений считается
    # только там, где практические подтверждения есть, иначе два понижения
    # описывают одно и то же свойство и множатся друг на друга.
    assert "подтверждения преимущественно научные" not in paper_row["rank_penalty"]
    assert market_row.get("rank_penalty") is None


def test_paper_position_loses_to_a_market_twin_with_the_same_breadth(doc):
    """При РАВНОЙ широте подтверждений «бумажная» позиция стоит ниже рыночной.

    Проверка нарочно изолирует само понижение. Прежняя её редакция сравнивала
    четыре журнала и отчёт (пять редакций, два типа) с двумя заметками одной
    редакции (одна редакция, один тип) — и держалась на разнице в семь тысячных:
    широта у «бумажной» строки была выше, понижение её только-только
    перевешивало. После круга «отбор» 21.09.2026 вес разнообразия типов
    подтверждений поднят с 0,04 до 0,19 (замер: это сильнейшее различие между
    сигналами заказчика и наполнителем), и такой перевес исчез — но вместе
    с ним исчезла и осмысленность сравнения: строка с пятью редакциями и двумя
    типами и обязана стоять выше строки с одной редакцией.
    Здесь у обеих строк одинаковые число редакций, число типов, свежесть, след
    в пуле, вероятность и длина ядра имени. Разница ровно одна — из чего
    сложены подтверждения, — и понижение обязано её решить.
    """
    научные = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                   trust_level=1, url=f"https://example.org/p{i}").to_dict() for i in range(3)]
    научные += [doc("Отчёт McKinsey", source_type=REPORT,
                    source_name="Аналитические отчёты · McKinsey", trust_level=1).to_dict()]
    рыночные = [doc(f"Заметка {i}", source_name=f"RSS · Издание {i}",
                    url=f"https://example.com/n{i}").to_dict() for i in range(3)]
    рыночные += [doc("Карточка компании", source_type=COMPANY,
                     source_name="Y Combinator").to_dict()]
    paper_row = _row("mqtt enabled iot architecture", научные)
    market_row = _row("agentic payment orchestration", рыночные)
    stats = {"mqtt enabled iot architecture": {"doc_n": 3, "doc_pub": 3},
             "agentic payment orchestration": {"doc_n": 3, "doc_pub": 3}}

    stage2.rank_included([paper_row, market_row], stats)

    assert paper_row["evidence_kinds"] == market_row["evidence_kinds"] == 2
    assert paper_row["independent_publishers"] == market_row["independent_publishers"]
    assert "нет практических подтверждений" in paper_row["rank_penalty"]
    assert market_row.get("rank_penalty") is None
    # Понижение обязано вывести «бумажную» позицию из головы списка.
    assert paper_row["rank_score"] < market_row["rank_score"]


def test_report_alone_is_not_a_practical_confirmation(doc):
    """Абзац отчёта совпадает почти с любым кандидатом направления и практикой
    не считается, а новость — считается."""
    papers = [doc(f"Статья {i}", source_type=PUBLICATION, source_name=f"OpenAlex · Журнал {i}",
                  trust_level=1, url=f"https://example.org/p{i}").to_dict() for i in range(3)]
    with_news = _row("robot foundation model", papers + [doc("Стартап привлёк раунд").to_dict()])
    stage2.rank_included([with_news], {})
    assert "нет практических подтверждений" not in (with_news.get("rank_penalty") or "")


def test_rank_penalty_for_name_from_one_headline(doc):
    """Правило C проверки названия понижает ранг, но не исключает."""
    docs = [doc("Всё об оптических вычислениях").to_dict(), doc("Стартап привлёк раунд").to_dict()]
    row = _row("all optical edge computing", docs)
    stage2.rank_included([row], {"all optical edge computing":
                                 {"doc_n": 1, "doc_pub": 1, "solo_head": True, "pool": 300}})
    assert row["rank_penalty"] == "имя встречается только в шапке одного документа"
    assert row["rank_score"] < _row("x", docs)["probability"]      # ранг действительно понижен


def test_select_top_ignores_names_without_a_core():
    """Имя из одних слов направления даёт пустое ядро — оно не «родитель» всем."""
    rows = [{"name_en": "robotics", "rank_score": 0.9},
            {"name_en": "robot foundation model", "rank_score": 0.8},
            {"name_en": "swarm robotics", "rank_score": 0.7}]
    top = stage2.select_top(rows, top=15, area_words={"robotics"})
    assert [r["name_en"] for r in top] == ["robotics", "robot foundation model", "swarm robotics"]
    assert all("duplicate_of" not in r for r in rows)


def test_index_sources_match_the_feature_set():
    """Индексы проверки названия — ровно те источники, у которых есть фразовый ряд.

    Если в `features.COUNT_SOURCES` добавится источник, пороги терминности
    (NAME_IDX_*) придётся пересчитать: они сняты с распределения по восьми
    индексам на 100 названиях организаторов. Тест — напоминание об этом.
    """
    from ws.features import COUNT_SOURCES
    assert set(stage2.INDEX_SOURCES) == set(COUNT_SOURCES)


# --------------------------------------------------------------------------
# 12. Терминность названия: рубрика вендора вместо названия технологии
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, cores", [
    # Хвост-рубрика снимается, головные модификаторы дают второй вариант ядра.
    ("grid resilience solutions", ["grid resilience"]),
    ("advanced energy storage solutions", ["advanced energy storage", "energy storage"]),
    ("ai driven smart grid optimization", ["ai driven smart grid", "smart grid"]),
    ("ai driven energy consumption optimization",
     ["ai driven energy consumption", "energy consumption"]),
    ("smart metering technology", ["smart metering"]),
    # Служебные слова на краю ядра не оставляем: «robotics as a» не фраза.
    ("robotics as a service", []),
    # Хвоста-рубрики нет — правило неприменимо, как бы ни выглядело имя.
    ("stablecoin settlement rails", []),
    ("private proof of reserves attestations", []),
    ("AI mineral exploration", []),
    # «model», «generation», «computing» — хвост настоящих терминов организаторов.
    ("robot foundation models", []),
    ("P&ID generation", []),
    ("photonic computing", []),
    # От имени остаётся одно слово — такое ядро уже неотличимо от общего слова.
    ("SIEM platform", []),
    ("microgrid management systems", []),
])
def test_rubric_cores(name, cores):
    assert stage2.rubric_cores(name) == cores


def test_rubric_check_excludes_name_absent_from_indexes():
    """Точной фразы нет ни в одном индексе, ядро — тысячи работ."""
    feats = {f"{k}_total": 0.0 for k in stage2.INDEX_SOURCES}
    core = {"core": "grid resilience", "core_n": 2591, "phrase_max": 0.0}
    reason = stage2.rubric_check("grid resilience solutions", feats, core)
    assert reason and reason.startswith("название не является устоявшимся термином")
    assert "grid resilience" in reason and "точной фразы нет" in reason


def test_rubric_check_excludes_rubric_over_mature_core():
    """Фраза в индексе есть, но ядро встречается на три порядка чаще."""
    core = {"core": "energy storage", "core_n": 250996, "phrase_max": 180.0}
    reason = stage2.rubric_check("advanced energy storage solutions", {}, core)
    assert reason and "energy storage" in reason and "реже" in reason


@pytest.mark.parametrize("core", [
    None,                                                          # источник молчит
    {"core": "ai portfolio", "core_n": 80, "phrase_max": 25.0},    # ядро само не устоялось
    {"core": "smart grid", "core_n": 43554, "phrase_max": 2533.0}, # фраза устоялась не хуже ядра
    {"core": "underwater robotic", "core_n": 4224, "phrase_max": 181.0},
])
def test_rubric_check_keeps_names_with_their_own_index_trace(core):
    assert stage2.rubric_check("любое название", {}, core) is None


def test_rubric_check_runs_after_name_check_and_before_maturity(prediction, market_docs):
    """Причина называет именно название-рубрику, а не зрелость ядра."""
    feats = {"openalex_total": 0.0, "wiki_exists_en": 1.0, "wiki_age": 12.0, "news_365d": 3.0}
    core = {"core": "energy storage", "core_n": 250996, "phrase_max": 0.0}
    reason = stage2.exclusion_reason("advanced energy storage solutions", prediction(0.9),
                                     feats, market_docs,
                                     name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                     core_stats=core)
    assert reason.startswith("название не является устоявшимся термином")
    # Без индексного следа ядра правило молчит, и кандидата судят общие правила:
    # те же признаки дают вердикт зрелости, а не вердикт о названии.
    without = stage2.exclusion_reason("advanced energy storage solutions", prediction(0.9),
                                      feats, market_docs,
                                      name_stats={"doc_n": 3, "doc_pub": 3, "pool": 300},
                                      core_stats=None)
    assert without and without.startswith("массовый продукт")


class _CoreCounts:
    """Заглушка OpenAlex: отдаёт заранее заданный ряд по фразе-ядру."""

    def __init__(self, totals: dict, fail: set | None = None):
        self.totals, self.fail, self.asked = totals, fail or set(), []

    def year_counts(self, term, years):
        self.asked.append(term)
        if term in self.fail:
            raise RuntimeError("источник отказал")
        return {years[-1]: self.totals.get(term, 0)}


def test_rubric_core_stats_asks_only_names_with_a_rubric_tail():
    """Цена правила: запрос уходит только по ядрам, и по каждому один раз."""
    feats = {"openalex_total": 0.0}
    names = ["grid resilience solutions", "stablecoin settlement rails",
             "advanced energy storage solutions"]
    src = _CoreCounts({"grid resilience": 2591, "energy storage": 250996,
                       "advanced energy storage": 3000})
    stats = stage2.rubric_core_stats({"openalex": src}, names,
                                     {n: feats for n in names}, [2025, 2026])

    assert sorted(src.asked) == ["advanced energy storage", "energy storage", "grid resilience"]
    assert stats["grid resilience solutions"]["core_n"] == 2591
    # Из двух вариантов ядра берём тот, у которого след в индексе больше.
    assert stats["advanced energy storage solutions"]["core"] == "energy storage"
    assert "stablecoin settlement rails" not in stats


def test_rubric_core_stats_stays_silent_when_the_source_fails():
    """Отказ источника не должен снимать кандидата: статистики просто нет."""
    names = ["grid resilience solutions"]
    feats = {n: {"openalex_total": 0.0} for n in names}
    src = _CoreCounts({}, fail={"grid resilience"})
    assert stage2.rubric_core_stats({"openalex": src}, names, feats, [2025, 2026]) == {}
    assert stage2.rubric_core_stats({}, names, feats, [2025, 2026]) == {}


def test_rubric_rule_does_not_touch_the_organizers_signals():
    """Главная гарантия правила: ни один сигнал организаторов до него не доходит.

    У 100 канонических терминов организаторов (`data/features/stage2.jsonl`,
    поле `query_en` — та самая фраза, по которой считались признаки) нет ни
    одного хвоста-рубрики, поэтому `rubric_cores` возвращает пустой список и
    правило не может их снять ни при каком пороге. Тест сторожит и список
    RUBRIC_TAIL: добавление в него «model» или «generation» уронит его сразу.
    """
    import json
    from pathlib import Path

    dataset = Path(__file__).resolve().parents[1] / "data/features/stage2.jsonl"
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    signals = [r for r in rows if r["label"] == 1]
    assert len(signals) == 100
    touched = [r["query_en"] for r in signals if stage2.rubric_cores(r["query_en"])]
    assert touched == []


def test_stale_confirmations_exclude_a_dormant_technology(doc, prediction):
    """Все датированные подтверждения старше трёх лет — направление не движется.
    Проверка «как жюри» 23.09.2026: продукт зрелого вендора стоял в ТОП на
    страницах 2009 и 2012 годов."""
    from datetime import date
    docs = [doc("Обзор продукта", source_type=NEWS, trust_level=2, published="2012-03-01",
                source_name="RSS · Первое издание"),
            doc("Ещё обзор", source_type=NEWS, trust_level=2, published="2011-05-01",
                source_name="RSS · Второе издание"),
            doc("Статья", source_type=PUBLICATION, trust_level=1, published="2009-01-01",
                source_name="OpenAlex · Журнал")]
    reason = stage2.exclusion_reason("vendor gateway product", prediction(0.9), {}, docs,
                                     today=date(2026, 9, 23))
    assert reason and reason.startswith("нет свежих подтверждений")
    docs[0] = doc("Свежий обзор", source_type=NEWS, trust_level=2, published="2026-05-01",
                  source_name="RSS · Первое издание")
    assert not (stage2.exclusion_reason("vendor gateway product", prediction(0.9), {}, docs,
                                        today=date(2026, 9, 23)) or "").startswith("нет свежих")


def test_mass_product_by_news_confirmations(doc, prediction):
    """Давняя статья в Википедии и поток новостей от разных редакций среди
    подтверждений — сформированный рынок, даже если хранилище лент молчит."""
    docs = [doc(f"Новость {i}", source_type=NEWS, trust_level=2, published="2026-06-0%d" % (i + 1),
                source_name=f"RSS · Издание {i}") for i in range(5)]
    feats = {"wiki_exists_en": 1.0, "wiki_age": 9.0, "news_365d": 0.0}
    reason = stage2.exclusion_reason("lfp cathode", prediction(0.9), feats, docs)
    assert reason and reason.startswith("массовый продукт") and "изданиях" in reason
    feats["wiki_age"] = 2.0          # молодая статья — рынок ещё не сформирован
    assert not (stage2.exclusion_reason("lfp cathode", prediction(0.9), feats, docs) or "").startswith("массовый")


# --------------------------------------------------------------------------
# 12. Тег направления из одних обёрток, синонимы ядра, след имени по подтверждениям
# --------------------------------------------------------------------------


@pytest.mark.parametrize("topic, area, stems", [
    ({"edge", "computing"}, "Edge", {"edge"}),                    # обычный тег: обёртка снята
    ({"robotics", "innovations"}, "Роботы", {"robot"}),
    # Тег из одних слов GENERIC_WORDS: остаётся то, что называет направление.
    ({"ai", "security"}, "Защита ИИ", {"secur"}),
    ({"ai", "infrastructure"}, "Инфраструктура ИИ", {"infra"}),
    ({"industrial", "ai"}, "Индустриальный ИИ", {"indus"}),
    # Одни обёртки и в теге, и в области: слов направления нет — проверка молчит.
    ({"artificial", "intelligence", "technologies"}, "другое", set()),
    # Пустой тег — слова области по тому же правилу.
    (set(), "Edge", {"edge"}),
])
def test_topic_stems_keeps_direction_word_of_wrapper_only_tag(topic, area, stems):
    """«AI security» — направление «security», а не «AI»: в трёх темах из шести
    тег состоит из одних обёрток, и без этой ветки проверка молчала на всю тему."""
    assert stage2.topic_stems(topic, area) == stems


@pytest.mark.parametrize("name, topic, area, belongs", [
    ("mcp security", {"ai", "security"}, "Защита ИИ", True),          # сигнал pos-004, снятый как чужой
    ("neural network accelerator security", {"ai", "security"}, "Защита ИИ", True),
    ("ai driven penetration testing", {"ai", "security"}, "Защита ИИ", False),  # слова «security» нет
    ("ai powered drones", {"ai", "security"}, "Защита ИИ", False),   # «ai» словом направления не стал
    ("eudi wallet infrastructure", {"ai", "infrastructure"}, "Инфраструктура ИИ", True),
    ("industrial private 5g", {"industrial", "ai"}, "Индустриальный ИИ", True),
    ("humanoid robots", {"robotics", "innovations"}, "Роботы", True),   # прежнее поведение
    ("quantum proofing", {"fintech", "innovations"}, "Финтех", False),
])
def test_belongs_to_topic_with_wrapper_only_tag(name, topic, area, belongs):
    assert stage2.belongs_to_topic(name, topic, area) is belongs


def test_shares_query_phrase_counts_wide_seed_phrases():
    """Фразы широкого списка (стартовые фразы направления по механизмам) — тоже
    фразы запроса: «orbital data centers» по «orbital data center» — своё."""
    wide = ["edge computing", "edge AI chip", "orbital data center", "speculative decoding on device"]
    assert stage2.shares_query_phrase("orbital data centers", wide)
    assert stage2.shares_query_phrase("wireless informed speculative decoding", wide)
    assert not stage2.shares_query_phrase("protein folding", wide)


def test_core_words_treats_defense_detection_protection_as_one_word():
    """«defense/defence/detection/mitigation/protection» — один класс решений:
    ядро имени у них одно, и `merge_similar` склеит такие имена."""
    core = stage2._core_words("agent memory poisoning defense", set())
    for word in ("defence", "detection", "mitigation", "protection", "defenses", "protecting"):
        assert stage2._core_words(f"agent memory poisoning {word}", set()) == core, word
    # Односложное ядро от этого не появляется: «fraud» и «fraud detection» — разные ядра.
    assert stage2._core_words("fraud", set()) != stage2._core_words("fraud detection", set())


def test_merge_similar_glues_defense_and_detection_twins():
    """Сигнал pos-076: «…defense» и «…detection» из одного пула шли порознь,
    по одному документу каждый, и правило A снимало обоих."""
    cands = [
        {"name_en": "agent memory poisoning defense", "docs": [0]},
        {"name_en": "agent memory poisoning detection", "docs": [1]},
        {"name_en": "prompt injection detection", "docs": [2]},
    ]
    merged = stage2.merge_similar(cands, set())
    assert [c["name_en"] for c in merged] == ["agent memory poisoning defense", "prompt injection detection"]
    assert merged[0]["docs"] == [0, 1]
    assert merged[0]["merged_from"] == ["agent memory poisoning detection"]


def _pool(doc, name: str) -> list:
    """Пул из трёхсот документов, в котором имя стоит один раз."""
    pool = [doc(f"Unrelated news {i}", source_name=f"RSS · Издание {i}") for i in range(299)]
    pool.append(doc(f"{name} startup emerges from stealth", source_name="RSS · TechCrunch"))
    return pool


def test_name_evidence_with_docs_counts_evidence_from_two_publishers(doc):
    """Пул пишет имя одним документом, прямой поиск нашёл ещё два от двух
    издателей с точной фразой — имя устоялось, статистика пересчитана."""
    name = "chain of thought monitoring"
    index = stage2.pool_index(_pool(doc, name))
    stats = stage2.name_evidence(name, index=index)
    assert stats["doc_n"] == 1
    found = [doc(f"Apollo ships {name} for agents", source_name="RSS · The Register"),
             doc(f"{name} tooling lands in open source", source_name="RSS · VentureBeat")]
    got = stage2.name_evidence_with_docs(name, stats, index, found)
    assert got is not stats
    assert got["doc_n"] == 3 and got["doc_pub"] == 3 and got["with_evidence"] is True


def test_name_evidence_with_docs_keeps_two_publishers_requirement(doc):
    """Два документа одного издателя — не два независимых: пересчёт не
    засчитывается, возвращается та же статистика (правило A остаётся)."""
    name = "chain of thought monitoring"
    index = stage2.pool_index(_pool(doc, name))
    stats = stage2.name_evidence(name, index=index)
    same_pub = [doc(f"{name} explained, part {i}", source_name="RSS · TechCrunch") for i in range(2)]
    assert stage2.name_evidence_with_docs(name, stats, index, same_pub) is stats
    # Подтверждения без точной фразы имени не считаются вовсе.
    vague = [doc("Monitoring agents at scale", source_name=f"RSS · Издание {i}") for i in range(3)]
    assert stage2.name_evidence_with_docs(name, stats, index, vague) is stats
    assert stage2.name_evidence_with_docs(name, stats, index, []) is stats


def test_name_evidence_with_docs_counts_merged_twin_names(doc):
    """Документ с точной фразой склеенного имени — документ об этой же позиции."""
    name = "agent memory poisoning defense"
    twin = "agent memory poisoning detection"
    pool = _pool(doc, name) + [doc(f"{twin} for RAG agents", source_name="RSS · The Register")]
    index = stage2.pool_index(pool)
    stats = stage2.name_evidence(name, index=index)
    assert stats["doc_n"] == 1, "без учёта двойника имя стоит в одном документе"
    found = [doc(f"{twin} benchmark released", source_name="RSS · VentureBeat")]
    got = stage2.name_evidence_with_docs(name, stats, index, found, merged=[twin])
    assert got["doc_n"] == 3 and got["doc_pub"] == 3
    # Два arXiv-препринта — один издатель: требование двух издателей не слабеет.
    arxiv = [doc(f"{twin}: a study", source_name="arXiv", url=f"https://arxiv.org/abs/2609.0000{i}")
             for i in range(2)]
    index_solo = stage2.pool_index(_pool(doc, name)[:299] + arxiv[:1])
    stats_solo = stage2.name_evidence(name, index=index_solo, also=[twin])
    assert stats_solo["doc_n"] == 1
    assert stage2.name_evidence_with_docs(name, stats_solo, index_solo, arxiv[1:], merged=[twin]) is stats_solo


def test_русское_имя_с_прописной_буквы():
    """Первая буква русского названия — прописная; латиница и аббревиатуры не трогаются."""
    from ws.stage2 import cap_ru
    assert cap_ru("биржа долевого владения") == "Биржа долевого владения"
    assert cap_ru("Знай своего агента (KYA)") == "Знай своего агента (KYA)"
    assert cap_ru("eBPF-наблюдаемость") == "eBPF-наблюдаемость"
    assert cap_ru("ёмкостные датчики") == "Ёмкостные датчики"
    assert cap_ru("") == "" and cap_ru(None) is None
