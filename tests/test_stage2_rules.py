"""Правила этапа 2: что считается кандидатом, двойником и слабым сигналом.

Это те самые правила, которые в ТЗ называются «исключить зрелые технологии,
хайп, стандарты и шум с указанием причины». Они детерминированные и не ходят
в сеть, поэтому проверяются на синтетических документах — без источников,
без LLM и без обученной модели (её заменяет заглушка предсказания).
"""

from __future__ import annotations

import pytest

from ws import stage2
from ws.sources.base import (CODE, COMPANY, PATENT, PREPRINT, PUBLICATION,
                             REPORT, SourceDoc)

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


def test_exclusion_named_system(prediction, market_docs):
    """Имя конкретной системы («ForensicNet») — не класс технологии.

    Правило смотрит на регистр букв, а `LLM.extract_technologies` приводит имена
    кандидатов к нижнему регистру, поэтому в живом конвейере эта ветка не
    срабатывает — второй assert фиксирует именно это (подробности в отчёте
    docs/agent-reports/2026-09-17-tests.md). Если регистр начнут сохранять,
    тест останется зелёным, а вторую строку нужно будет поменять на причину.
    """
    assert stage2.exclusion_reason("ForensicNet", prediction(0.9), {}, market_docs) == \
        "название конкретной системы или продукта, а не класс технологии"
    assert stage2.exclusion_reason("forensicnet", prediction(0.9), {}, market_docs) is None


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


def test_estimate_stage(doc):
    paper = doc("Статья", source_type=PUBLICATION, trust_level=1)
    code = doc("Репозиторий", source_type=CODE, trust_level=3)
    patent = doc("Заявка", source_type=PATENT, trust_level=1)
    company = doc("Стартап YC", source_type=COMPANY, trust_level=3)
    deploy = doc("Startup raises $20M", snippet="raises Series A")
    rollout = doc("Bank launches pilot", snippet="pilot rollout with customers")

    assert stage2.estimate_stage([paper], {}) == 1                    # концепция
    assert stage2.estimate_stage([paper, code], {}) == 2              # прототип
    assert stage2.estimate_stage([paper, patent], {}) == 2
    assert stage2.estimate_stage([deploy], {}) == 3                   # пилот
    assert stage2.estimate_stage([company, paper], {}) == 3
    assert stage2.estimate_stage([deploy, rollout], {}) == 4          # раннее внедрение
    assert stage2.estimate_stage([company, deploy], {}) == 4


@pytest.mark.parametrize("feats, trend", [
    ({}, 1),                                   # данных о росте нет
    ({"github_growth": 0.5}, 2),
    ({"news_accel": 0.4}, 2),
    ({"arxiv_growth": 1.2}, 3),
    ({"news_accel": 1.0}, 3),
])
def test_estimate_trend(feats, trend):
    assert stage2.estimate_trend(feats) == trend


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
