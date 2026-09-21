"""Правило A проверки названия: единственное упоминание и венчурное свидетельство.

Правило «имя встречается только в одном документе и ни в одном индексе»
снимает половину всех исключённых кандидатов. Формально оно право: у куска
газетной шапки ровно одно упоминание и пустые ряды. Но ровно так же выглядит
и настоящий ранний сигнал — по определению задачи он живёт в одной-двух
свежих новостях и ещё не попал ни в один индекс. Разводит их то, ЧТО написано
в документе: у сигнала за именем стоит компания и венчурное событие — раунд,
инвестор, оценка, выход из стелса, поглощение, — а у шапки статьи компании
нет вовсе либо она названа в другом качестве.

Здесь проверяется именно этот разбор. Сети и LLM нет: документы синтетические.
"""

from __future__ import annotations

import pytest

from ws import stage2
from ws.sources.base import BLOG, CODE, COMPANY, NEWS, PUBLICATION, REPORT


# Пул из трёхсот документов, в котором имя встретилось один раз: положение,
# в котором правило A и работает. Индексных рядов нет — признаки пустые.
SOLO = {"doc_n": 1, "doc_pub": 1, "solo_head": False, "pool": 300}


# --------------------------------------------------------------------------
# 1. Название компании в заголовке — по словам, а не по подстроке
# --------------------------------------------------------------------------

@pytest.mark.parametrize("title, companies, found", [
    ("Deeptech Startup SiMa.ai Unveils Agentic Software", ["SiMa.ai"], True),
    ("Polish Edge AI Startup CTHINGS.CO Raises €1.8M", ["CTHINGS.CO"], True),
    ("HEVN launches local rail payouts", ["HEVN, inc"], True),        # правовая форма не мешает
    ("Noetive Raises $41 Million", ["Noetive", "Acme"], True),        # хватает одной из компаний
    ("Archery robots for warehouses", ["Archer"], False),             # не подстрока чужого слова
    ("Ant International expands", ["Ant International"], True),
    ("Ant colonies inspire warehouse robots", ["Ant International"], False),  # нужна вся пара слов
    ("Some fintech news", ["AI"], False),                             # двухбуквенное имя не различает
    ("Some fintech news", [], False),
])
def test_company_in_title(title, companies, found):
    assert stage2.company_in_title(title, companies) is found


# --------------------------------------------------------------------------
# 2. Что считается венчурным свидетельством
# --------------------------------------------------------------------------

def test_venture_evidence_takes_funding_news(doc):
    """Компания в заголовке плюс раунд — это и есть ранний сигнал."""
    news = doc("Noetive Raises $41 Million to Create a ChatGPT Moment for Industry",
               source_type=NEWS, trust_level=3, source_name="Google News · TechCrunch")
    assert stage2.venture_evidence([news], ["Noetive"]) is news


def test_venture_evidence_takes_company_card_without_event(doc):
    """Карточка компании из реестра стартапов — сама по себе запись о компании."""
    card = doc("Audun", source_type=COMPANY, trust_level=3, source_name="Y Combinator",
               snippet="AI-native debt collection company")
    assert stage2.venture_evidence([card], ["Audun"]) is card


def test_venture_evidence_ignores_product_launch_of_an_incumbent(doc):
    """Анонс продукта — не венчурное событие.

    Если засчитывать любой анонс, в ТОП поднимаются товарные линейки крупных
    поставщиков: за анонсом мини-ПК идёт «edge ai mini pcs», за анонсом
    одноплатника — «edge ai development boards». Венчурное событие — раунд,
    инвестор, оценка, выход из стелса, поглощение или сам статус стартапа.
    """
    launch = doc("Sapphire представила мини-ПК Edge AI Max+ 395", source_type=NEWS,
                 trust_level=3, language="ru")
    assert stage2.venture_evidence([launch], ["Sapphire"]) is None


def test_venture_evidence_reads_russian_news(doc):
    """Русские публикации приходят из Яндекс.Поиска — событие в них тоже видно."""
    news = doc("Стартап Нейроток привлек 300 млн рублей на промышленный ИИ",
               source_type=NEWS, trust_level=3, language="ru")
    assert stage2.venture_evidence([news], ["Нейроток"]) is news


def test_venture_evidence_ignores_analytical_report(doc):
    """В абзаце отчёта перечислены десятки компаний по любому поводу."""
    report = doc("Big Ideas 2026: Acme raises the bar for tokenized deposits",
                 source_type=REPORT, trust_level=1, source_name="Аналитические отчёты · ARK")
    assert stage2.venture_evidence([report], ["Acme"]) is None


def test_venture_evidence_ignores_repository(doc):
    """У репозитория «компания» — его же владелец: документ подтвердил бы сам себя."""
    repo = doc("aws-samples/sample-tokenized-deposits — cross-border settlement, startup guide",
               source_type=CODE, trust_level=3, source_name="GitHub",
               url="https://github.com/aws-samples/sample-tokenized-deposits")
    assert stage2.venture_evidence([repo], ["aws-samples"]) is None


def test_venture_evidence_needs_the_company_in_the_title(doc):
    """Компания в аннотации не считается: совпадение набралось бы из разных фраз."""
    news = doc("A busy week in AI funding rounds", source_type=NEWS, trust_level=3,
               snippet="Among them Noetive, which raised $41 million")
    assert stage2.venture_evidence([news], ["Noetive"]) is None


# --------------------------------------------------------------------------
# 3. Правило A: одно упоминание засчитывается при венчурном свидетельстве
# --------------------------------------------------------------------------

def test_rule_a_keeps_early_signal_with_venture_evidence(doc):
    """Одна новость о раунде — и имя больше не «заголовок публикации»."""
    docs = [doc("AUM Ventures invests in edge AI startup Latent AI", source_type=NEWS,
                trust_level=3),
            doc("Edge inference survey", source_type=PUBLICATION, trust_level=1)]
    reason, penalty = stage2.name_check("latent space edge ai", SOLO, {}, docs, ["Latent AI"])
    assert reason is None and penalty is False


def test_rule_a_still_removes_the_same_name_without_venture_evidence(doc):
    """Та же строка без венчурного документа снимается, как и раньше."""
    docs = [doc("Latent space methods for edge inference", source_type=PUBLICATION,
                trust_level=1),
            doc("Обзор рынка периферийных вычислений", source_type=NEWS, trust_level=3)]
    reason, _ = stage2.name_check("latent space edge ai", SOLO, {}, docs, ["Latent AI"])
    assert reason and reason.startswith("название встречается только в одном документе")


def test_rule_a_unchanged_when_documents_are_not_passed():
    """Расчёт ранга зовёт проверку без подтверждений — поведение прежнее."""
    reason, _ = stage2.name_check("latent space edge ai", SOLO, {})
    assert reason and reason.startswith("название встречается только в одном документе")


def test_venture_evidence_does_not_save_a_headline(doc):
    """Правило B сильнее: фраза-предложение остаётся заголовком статьи.

    Это граница смягчения: венчурная новость объясняет, почему у имени одно
    упоминание, но не превращает шапку статьи в название технологии.
    """
    name = "credential verifier for a ai agent using blockchain"
    assert stage2.headline_penalty(name) >= stage2.NAME_HEADLINE_REJECT
    docs = [doc("Startup Veridex raises $8M for agent credentials", source_type=NEWS,
                trust_level=3)]
    reason, _ = stage2.name_check(name, SOLO, {}, docs, ["Veridex"])
    assert reason and reason.startswith("похоже на заголовок статьи")


# --------------------------------------------------------------------------
# 4. Сквозь правило исключения
# --------------------------------------------------------------------------

def test_exclusion_reason_keeps_signal_born_in_one_news_item(doc, prediction):
    """Кандидат из одной венчурной новости доходит до выдачи, а не в исключённые."""
    docs = [doc("Noetive Raises $41 Million for agentic AI in physical industries",
                source_type=NEWS, trust_level=2),
            doc("Agentic control loops in plants", source_type=PUBLICATION, trust_level=1)]
    reason = stage2.exclusion_reason("agentic ai for physical industries", prediction(0.95), {},
                                     docs, name_stats=SOLO, companies=["Noetive"])
    assert reason is None


def test_exclusion_reason_removes_the_same_candidate_without_the_round(doc, prediction):
    """Без венчурного документа та же строка снимается с прежней причиной."""
    docs = [doc("Agentic control loops in plants: a review", source_type=PUBLICATION,
                trust_level=1),
            doc("Заводы присматриваются к агентному ИИ", source_type=NEWS, trust_level=2)]
    reason = stage2.exclusion_reason("agentic ai for physical industries", prediction(0.95), {},
                                     docs, name_stats=SOLO, companies=["Noetive"])
    assert reason and reason.startswith("название встречается только в одном документе")


def test_vendor_own_page_is_not_venture_evidence(doc):
    """Собственная страница вендора не считается — её снимает отдельное правило."""
    own = doc("Kinro: autonomous insurance brokerage startup", source_type=BLOG,
              trust_level=3, url="https://kinro.com/products/brokerage")
    assert stage2.venture_evidence([own], ["Kinro"]) is own      # правило A не про вендоров
    assert stage2.vendor_own_page(own, ["Kinro"]) is True        # снимет правило 0а
