"""Качество подтверждений этапа 2: на чём позиции ТОП имеют право стоять.

Здесь собраны правила, которые отвечают на четыре претензии к выдаче
18.09.2026 и на одно требование ТЗ, которое до сих пор выполнялось формально:

  * страница вендора в разделе «products» не может быть единственным
    подтверждением — нужен документ, написанный не вендором;
  * агрегатор тоже не может: нужен хотя бы один первичный документ уровня
    доверия 1–2, и любительский репозиторий им не считается;
  * одна новостная история не занимает в ТОП-15 два места под разными
    именами;
  * кейс в карточке называет компанию, лабораторию или университет, а не ник
    владельца репозитория;
  * цитата из аналитического отчёта доезжает до карточки, а не срезается
    вместе с хвостом списка подтверждений.

Тесты детерминированные, без сети, LLM и обученной модели. Фикстуры `doc`,
`prediction` и `list_source` — из tests/conftest.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ws import stage2
from ws.sources.base import (BLOG, CODE, COMPANY, MODEL, NEWS, PATENT, PREPRINT,
                             PUBLICATION, REPORT)

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# 1. Собственная страница вендора
# --------------------------------------------------------------------------


def test_vendor_own_page_recognised_by_domain_type_and_section(doc):
    """Три признака сразу: корпоративный сайт, домен = имя компании, раздел продуктов."""
    page = doc("Acme Robotics — Autonomous Picking", source_type=BLOG, trust_level=3,
               url="https://acme.com/products/autonomous-picking",
               snippet="Acme Robotics offers autonomous picking for warehouses")
    assert stage2.vendor_own_page(page) is True
    # Главная страница того же вендора — тоже его собственная.
    assert stage2.vendor_own_page(doc("Acme Robotics", source_type=BLOG, trust_level=3,
                                      url="https://acme.com/", snippet="Acme Robotics")) is True


@pytest.mark.parametrize("title, url, source_type, why", [
    ("Acme Robotics raises $10M", "https://techcrunch.com/2026/05/acme-robotics-raises",
     NEWS, "новость стороннего издания о той же компании"),
    ("Autonomous picking benchmark", "https://acme.com/products/bench",
     PUBLICATION, "научная публикация, а не корпоративная страница"),
    ("Acme Robotics", "https://acme.com/blog/2026/hiring",
     BLOG, "запись в блоге, а не раздел продуктов"),
    ("Warehouse robots overview", "https://roboticsreview.org/products/warehouse",
     BLOG, "домен не совпадает с названием компании из текста"),
])
def test_vendor_own_page_does_not_overreach(doc, title, url, source_type, why):
    assert stage2.vendor_own_page(doc(title, url=url, source_type=source_type,
                                      trust_level=3, snippet=title)) is False, why


def test_vendor_own_page_uses_companies_from_extraction(doc):
    """Название компании берём и из документа, и из списка компаний кандидата."""
    page = doc("Autonomous picking", source_type=BLOG, trust_level=3,
               url="https://acme.com/solutions/picking", snippet="Product page")
    assert stage2.vendor_own_page(page) is False              # в тексте компании нет
    assert stage2.vendor_own_page(page, companies=["Acme Robotics"]) is True


def test_exclusion_only_vendor_pages(doc, prediction):
    """Подтверждают только страницы вендора — исключаем с понятной причиной."""
    docs = [doc("Acme Robotics — Autonomous Picking", source_type=BLOG, trust_level=3,
                url="https://acme.com/products/picking", snippet="Acme Robotics product page"),
            doc("Acme Robotics — Solutions", source_type=BLOG, trust_level=3,
                url="https://acme.com/solutions/logistics", snippet="Acme Robotics solutions"),
            doc("Acme Robotics — Platform", source_type=BLOG, trust_level=3,
                url="https://acme.com/platform/core", snippet="Acme Robotics platform")]
    reason = stage2.exclusion_reason("autonomous picking", prediction(0.95), {}, docs)
    assert reason and reason.startswith("подтверждение только со страниц самого вендора")
    assert "acme" in reason and "независимый документ" in reason


def test_exclusion_vendor_page_plus_independent_document_passes(doc, prediction):
    """Один независимый документ снимает претензию: правило про «единственное»."""
    docs = [doc("Acme Robotics — Autonomous Picking", source_type=BLOG, trust_level=3,
                url="https://acme.com/products/picking", snippet="Acme Robotics product page"),
            doc("Acme Robotics raises $10M for autonomous picking", trust_level=2,
                url="https://techcrunch.com/2026/05/acme", snippet="startup raises seed round"),
            doc("Autonomous picking in warehouses", source_type=PUBLICATION, trust_level=1,
                url="https://doi.org/10.1000/x", snippet="autonomous picking study")]
    assert stage2.exclusion_reason("autonomous picking", prediction(0.9), {}, docs) is None


# --------------------------------------------------------------------------
# 2. Первичное подтверждение: агрегатор и любительский репозиторий
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs, primary, why", [
    (dict(source_type=PUBLICATION, trust_level=1), True, "публикация"),
    (dict(source_type=PREPRINT, trust_level=1), True, "препринт"),
    (dict(source_type=PATENT, trust_level=1), True, "патент"),
    (dict(source_type=REPORT, trust_level=1), True, "аналитический отчёт"),
    (dict(source_type=NEWS, trust_level=2, source_name="Google News · Reuters"), True,
     "деловое издание за агрегатором"),
    (dict(source_type=NEWS, trust_level=3, source_name="Google News · tech-insider.org"), False,
     "пересказ в агрегаторе без издания"),
    (dict(source_type=BLOG, trust_level=3), False, "блог или пресс-релиз"),
    (dict(source_type=COMPANY, trust_level=2), True, "карточка компании в Y Combinator"),
])
def test_is_primary_doc(doc, kwargs, primary, why):
    assert stage2.is_primary_doc(doc("Заголовок", **kwargs)) is primary, why


@pytest.mark.parametrize("stars, title, amateur", [
    (58, "nakamotoo/V-GPS — official implementation for our paper", True),     # мало звёзд
    (0, "student/microgrid-system", True),
    (1200, "google-deepmind/robotics-transformer", False),                     # заметный проект
    (9000, "awesome-robot-foundation-models — a curated list", True),          # учебный сборник
    (4000, "llm-course: tutorial notebooks", True),
])
def test_amateur_repo(doc, stars, title, amateur):
    repo = doc(title, source_type=CODE, source_name="GitHub", trust_level=3,
               url="https://github.com/x/y", extra={"stars": stars})
    assert stage2.amateur_repo(repo) is amateur
    assert stage2.is_primary_doc(repo) is (not amateur)


def test_amateur_model_card_counts_likes(doc):
    """У Hugging Face звёзды называются likes — считаем их тем же."""
    card = doc("org/model", source_type=MODEL, source_name="Hugging Face", trust_level=3,
               url="https://huggingface.co/org/model", extra={"likes": 900})
    assert stage2.amateur_repo(card) is False


def test_exclusion_aggregator_without_independent_newsrooms(doc, prediction):
    """Пересказы одной редакции плюс репозиторий на 58 звёзд — не основание.

    ТЗ разрешает оставить позицию с отметкой о пониженной доверенности, если
    сведения «подтверждены независимыми источниками». Независимых редакций
    здесь нет: два издания, из них одно — лента пресс-релизов.
    """
    docs = [doc("Робот-новость 1", source_type=NEWS, trust_level=3,
                source_name="Google News · tech-insider.org", url="https://news.google.com/1"),
            doc("Робот-новость 2", source_type=NEWS, trust_level=3,
                source_name="Google News · tech-insider.org", url="https://news.google.com/2"),
            doc("Пресс-релиз", source_type=NEWS, trust_level=3,
                source_name="Google News · PR Newswire", url="https://news.google.com/3"),
            doc("nakamotoo/V-GPS", source_type=CODE, source_name="GitHub", trust_level=3,
                url="https://github.com/nakamotoo/V-GPS", extra={"stars": 58})]
    reason = stage2.exclusion_reason("robot foundation models", prediction(0.99), {}, docs)
    assert reason and reason.startswith("нет первичного подтверждения")
    assert "доверия 1–2" in reason and "любительский репозиторий" in reason


def test_aggregator_with_independent_newsrooms_gets_a_lowered_trust_mark(doc, prediction):
    """Случай «robot foundation models», 18.09: семь редакций за агрегатором.

    Прежде позиция проходила молча и стояла в ТОП первой: документов больше
    трёх, а требование практического подтверждения закрывал репозиторий на
    58 звёзд. Теперь она остаётся (ТЗ это разрешает — за ней независимые
    редакции), но с отметкой о пониженной доверенности и понижением ранга.
    """
    docs = [doc(f"Робот-новость {i}", source_type=NEWS, trust_level=3,
                source_name=f"Google News · Издание {i}", url=f"https://news.google.com/{i}")
            for i in range(7)]
    docs.append(doc("nakamotoo/V-GPS", source_type=CODE, source_name="GitHub", trust_level=3,
                    url="https://github.com/nakamotoo/V-GPS", extra={"stars": 58}))
    assert stage2.exclusion_reason("robot foundation models", prediction(0.99), {}, docs) is None

    row = {"name_en": "robot foundation models", "probability": 0.99, "score": 6,
           "documents": [d.to_dict() for d in docs], "features": {}}
    stage2.rank_included([row], {})
    assert "пониженная доверенность" in row["rank_penalty"]
    assert "7 независимых редакций" in row["rank_penalty"]   # владелец репозитория не редакция
    assert row["rank_score"] < 0.99 * stage2.NO_PRIMARY_RANK


def test_amateur_repo_is_not_a_practical_confirmation(doc):
    """Репозиторий на полсотни звёзд не закрывает требование практического подтверждения."""
    docs = [doc("Статья 1", source_type=PUBLICATION, trust_level=1),
            doc("Статья 2", source_type=PREPRINT, trust_level=1),
            doc("student/toy-project", source_type=CODE, source_name="GitHub", trust_level=3,
                url="https://github.com/student/toy", extra={"stars": 3})]
    row = {"name_en": "x", "probability": 0.9, "score": 5,
           "documents": [d.to_dict() for d in docs], "features": {}}
    stage2.rank_included([row], {})
    assert "нет практических подтверждений" in row["rank_penalty"]


def test_press_release_wires_are_not_independent_newsrooms(doc):
    """Один релиз, разошедшийся по лентам, — не три независимых источника."""
    docs = [doc("Релиз", source_type=NEWS, trust_level=3, source_name="Google News · PR Newswire"),
            doc("Релиз", source_type=NEWS, trust_level=3, source_name="Google News · Business Wire"),
            doc("Релиз", source_type=NEWS, trust_level=3, source_name="Google News · GlobeNewswire"),
            doc("Заметка", source_type=NEWS, trust_level=3, source_name="Google News · TechNode")]
    assert stage2.independent_publishers(docs) == 1


def test_exclusion_aggregator_with_trade_publication_passes(doc, prediction):
    """Одно профильное издание уровня 2 за агрегатором — позиция имеет основание."""
    docs = [doc(f"Робот-новость {i}", source_type=NEWS, trust_level=3,
                source_name=f"Google News · Издание {i}", url=f"https://news.google.com/{i}")
            for i in range(7)]
    docs.append(doc("IEEE Spectrum про фундаментальные модели роботов", source_type=NEWS,
                    trust_level=2, source_name="Google News · IEEE Spectrum",
                    url="https://news.google.com/ieee"))
    assert stage2.exclusion_reason("robot foundation models", prediction(0.99), {}, docs) is None


def test_primary_sources_counted_for_the_card(doc):
    """`primary_docs` — то самое число, которое уходит в карточку позиции."""
    docs = [doc("Пересказ", source_type=NEWS, trust_level=3),
            doc("Статья", source_type=PUBLICATION, trust_level=1),
            doc("Патент", source_type=PATENT, trust_level=1)]
    assert len(stage2.primary_docs(docs)) == 2


# --------------------------------------------------------------------------
# 3. Склейка одной истории по общим документам
# --------------------------------------------------------------------------


def test_merge_by_docs_glues_one_story_under_two_names():
    """«agentic payments» и «know your agent» пришли из одних заметок — одна позиция.

    Ядра имён у них не пересекаются, поэтому `merge_similar` их не видит;
    видно другое — четыре общих документа из пяти и четырёх.
    """
    cands = [
        {"name_en": "agentic payments", "name_ru": "агентные платежи",
         "docs": [3, 7, 11, 14, 18], "aliases": [], "companies": ["Visa"]},
        {"name_en": "know your agent", "name_ru": "знай своего агента",
         "docs": [3, 7, 11, 14], "aliases": ["KYA"], "companies": ["Ant International"]},
    ]
    merged = stage2.merge_by_docs(cands)
    assert len(merged) == 1
    one = merged[0]
    assert one["name_en"] == "agentic payments"            # за ним больше документов
    assert "know your agent" in one["aliases"]             # синоним ищется в подтверждениях
    assert one["docs"] == [3, 7, 11, 14, 18]               # источники суммируются
    assert set(one["companies"]) == {"Visa", "Ant International"}


def test_merge_by_docs_keeps_different_technologies_apart():
    """Один общий документ — это обзор, в котором названы обе технологии."""
    cands = [
        {"name_en": "stablecoin settlement rails", "docs": [1, 2, 3, 4]},
        {"name_en": "cross chain atomic transactions", "docs": [4, 5, 6, 7]},
    ]
    assert len(stage2.merge_by_docs(cands)) == 2


def test_merge_by_docs_needs_two_common_documents():
    """Доли мало: два кандидата по два документа с одним общим не склеиваются."""
    assert len(stage2.merge_by_docs([{"name_en": "a b", "docs": [1, 2]},
                                     {"name_en": "c d", "docs": [2, 3]}])) == 2


def test_merge_by_docs_does_not_let_a_broad_candidate_swallow_a_narrow_one():
    """«post-quantum cryptography» из восьми заметок не съедает «quantum key
    distribution», названную в двух из тех же восьми: опора несопоставима."""
    cands = [{"name_en": "post quantum cryptography", "docs": list(range(8))},
             {"name_en": "quantum key distribution", "docs": [2, 5]}]
    assert len(stage2.merge_by_docs(cands)) == 2


def test_merge_by_docs_ignores_single_document_candidates():
    """У кандидата с одним документом нет «множества документов» — в склейку не идёт."""
    cands = [{"name_en": "one doc name", "docs": [5]},
             {"name_en": "another name", "docs": [5, 6, 7, 8]}]
    assert len(stage2.merge_by_docs(cands)) == 2


def test_merge_by_docs_is_deterministic_and_keeps_order():
    """Порядок выдачи обязан повторяться, а общим именем становится имя с большей опорой.

    Третий кандидат склеивается с первым (общих документов три из трёх) и
    забирает имя себе: за ним четыре документа против трёх. Группа при этом
    остаётся на месте первого — порядок кандидатов не перетасовывается.
    """
    cands = [{"name_en": "alpha beta", "docs": [1, 2, 3]},
             {"name_en": "gamma delta", "docs": [10, 11, 12]},
             {"name_en": "epsilon zeta", "docs": [1, 2, 3, 4]}]
    first = stage2.merge_by_docs(cands)
    second = stage2.merge_by_docs(cands)
    assert [c["name_en"] for c in first] == [c["name_en"] for c in second] == \
        ["epsilon zeta", "gamma delta"]
    assert first[0]["aliases"] == ["alpha beta"]
    assert first[0]["docs"] == [1, 2, 3, 4]


# --------------------------------------------------------------------------
# 4. Кейс без организации-исполнителя
# --------------------------------------------------------------------------


def _doc_dicts(*types):
    return [{"source_type": t, "trust_level": 3} for t in types]


@pytest.mark.parametrize("case, docs, nameless, why", [
    ("Разработчик ushi86 запустил реализацию в тестовой сети [1].", _doc_dicts(CODE, NEWS),
     True, "единственная опора — репозиторий"),
    ("Kaixi66 разработал инструментарий [1]. LiJiahang617 внедрил систему [2].",
     _doc_dicts(CODE, CODE), True, "оба документа — репозитории"),
    ("Skild AI представила модель S1 [1].", _doc_dicts(NEWS, CODE), False,
     "кейс опирается на новость"),
    ("Исследователи Cornell University предложили схему [2].", _doc_dicts(CODE, PUBLICATION),
     False, "кейс опирается на публикацию"),
    ("Компания сделала что-то важное.", _doc_dicts(NEWS), True, "нет ссылки на документ"),
    ("", _doc_dicts(CODE), False, "пустое поле не является нарушением"),
])
def test_case_without_organization(case, docs, nameless, why):
    assert stage2.case_without_organization(case, docs) is nameless, why


def test_drop_nameless_cases_clears_field_and_lowers_rank():
    """Поле чистится, понижение видно в `rank_penalty`, предупреждение — в карточке."""
    row = {"name_en": "underwater robotic systems", "rank_score": 0.8,
           "documents": _doc_dicts(CODE, CODE),
           "card": {"case": "ShahidHasib586 разработал систему [1].", "card_warnings": []}}
    assert stage2.drop_nameless_cases([row]) == 1
    assert row["card"]["case"] == ""
    assert row["rank_score"] == round(0.8 * stage2.NO_CASE_RANK, 4)
    assert "кейс без организации-исполнителя" in row["rank_penalty"]
    assert any("владелец репозитория" in w for w in row["card"]["card_warnings"])


def test_order_top_puts_specialisations_last_and_numbers_places():
    """Понижение за кейс меняет место, а уточнение чужого понятия остаётся в конце."""
    rows = [{"name_en": "b", "rank_score": 0.40},
            {"name_en": "a", "rank_score": 0.90, "duplicate_of": "b"},
            {"name_en": "c", "rank_score": 0.70}]
    stage2.order_top(rows)
    assert [r["name_en"] for r in rows] == ["c", "b", "a"]
    assert [r["rank"] for r in rows] == [1, 2, 3]


def test_order_top_is_stable_for_equal_ranks():
    """Равный ранг — порядок по названию: тот же запрос даёт тот же ТОП."""
    rows = [{"name_en": "zeta", "rank_score": 0.5}, {"name_en": "alpha", "rank_score": 0.5}]
    stage2.order_top(rows)
    assert [r["name_en"] for r in rows] == ["alpha", "zeta"]


def test_drop_nameless_cases_keeps_existing_penalties():
    """Прежние понижения не затираются: жюри видит все причины сразу."""
    row = {"name_en": "x", "rank_score": 1.0, "documents": _doc_dicts(CODE),
           "rank_penalty": "подтверждения преимущественно научные",
           "card": {"case": "nick42 сделал [1].", "card_warnings": []}}
    stage2.drop_nameless_cases([row])
    assert row["rank_penalty"] == "подтверждения преимущественно научные; кейс без организации-исполнителя"


# --------------------------------------------------------------------------
# 5. Аналитический отчёт доезжает до карточки
# --------------------------------------------------------------------------


def test_report_survives_a_full_list_of_evidence(doc, list_source):
    """Места под отчёты забронированы, а не дописаны в хвост.

    Прежняя строка `(out + reports[:2])[:8]` срезала отчёты у любого
    кандидата, у которого прочих подтверждений набиралось восемь: на прогоне
    робототехники 18.09 в ТОП не попало ни одного отчёта, хотя отчёт нашёлся.
    """
    name = "robot foundation models"
    base = [doc(f"Новость {i} про robot foundation models", url=f"https://example.org/base-{i}")
            for i in range(8)]
    reports = list_source([doc(f"Отчёт {i} про robot foundation models", source_type=REPORT,
                               source_name="Аналитические отчёты · WEF", trust_level=1,
                               url=f"https://example.org/report-{i}") for i in range(3)])

    out = stage2.evidence_for({"reports": reports}, name, base, use_cache=False)

    assert len(out) == stage2.EVIDENCE_LIMIT
    assert sum(1 for d in out if d.source_type == REPORT) == stage2.MAX_REPORT_DOCS
    assert [d.source_type for d in out[-2:]] == [REPORT, REPORT]
    # Первоисточники не выброшены целиком: места остались за шестью из восьми.
    assert sum(1 for d in out if d.source_type == NEWS) == stage2.EVIDENCE_LIMIT - stage2.MAX_REPORT_DOCS


def test_no_reports_means_no_reserved_slots(doc, list_source):
    """Если отчётов нет, все восемь мест достаются обычным подтверждениям."""
    base = [doc(f"Новость {i} про agentic payments", url=f"https://example.org/b-{i}")
            for i in range(10)]
    out = stage2.evidence_for({}, "agentic payments", base, use_cache=False)
    assert len(out) == stage2.EVIDENCE_LIMIT


def test_offtopic_report_does_not_take_a_reserved_slot(doc, list_source):
    """Бронь под отчёт — только для абзаца, где названа технология.

    Бронь заводилась ради поля «оценки в аналитических отчётах», а абзац,
    найденный по доле общих слов, это поле не заполняет. По семи сохранённым
    прогонам (105 позиций ТОП) отчёты занимали 195 мест в карточках и лишь
    11 абзацев называли технологию; вытеснялись при этом препринты и
    публикации прямого поиска — у «agent payment protocols» так не доехали
    три препринта и публикация.
    """
    name = "agent payment protocols"
    base = [doc(f"Пересказ {i} про agent payment protocols", source_type=NEWS, trust_level=3,
                url=f"https://news.google.com/b-{i}") for i in range(6)]
    found = list_source([
        doc("Препринт про agent payment protocols", source_type=PREPRINT, trust_level=1,
            url="https://arxiv.org/abs/1"),
        doc("Публикация про agent payment protocols", source_type=PUBLICATION, trust_level=1,
            url="https://doi.org/2"),
        doc("AI Index Report 2026", source_type=REPORT, trust_level=1,
            source_name="Аналитические отчёты · Stanford HAI",
            snippet="Agent systems in the life sciences operationalize research workflows",
            url="https://example.org/report-1"),
        doc("Big Ideas 2026", source_type=REPORT, trust_level=1,
            source_name="Аналитические отчёты · ARK Invest",
            snippet="Stablecoin transaction volume is dwarfing legacy payment systems",
            url="https://example.org/report-2"),
    ])

    out = stage2.evidence_for({"news": found}, name, base, use_cache=False)

    assert len(out) == stage2.EVIDENCE_LIMIT
    types = [d.source_type for d in out]
    assert PREPRINT in types and PUBLICATION in types, "первичные документы больше не вытесняются"
    assert stage2.real_primary_docs(name, out), "у позиции появилось настоящее первичное подтверждение"


def test_ontopic_report_keeps_its_reserved_slot(doc, list_source):
    """Отчёт, называющий технологию, бронь сохраняет: требование ТЗ не пострадало."""
    name = "post quantum cryptography"
    base = [doc(f"Пересказ {i} про post quantum cryptography", source_type=NEWS, trust_level=3,
                url=f"https://news.google.com/p-{i}") for i in range(8)]
    found = list_source([
        doc("Top 10 Emerging Technologies of 2026", source_type=REPORT, trust_level=1,
            source_name="Аналитические отчёты · WEF",
            snippet="Post-quantum cryptography side-channel timing attacks remain the open risk",
            url="https://example.org/wef"),
    ])

    out = stage2.evidence_for({"news": found}, name, base, use_cache=False)

    assert out[-1].source_type == REPORT, "место под отчёт по теме забронировано"
    assert stage2.real_primary_docs(name, out), "такой отчёт — первичный документ"


def test_offtopic_report_still_shown_when_there_is_room(doc, list_source):
    """У кандидата с двумя документами оценка аналитиков остаётся видна.

    Брони у такого отчёта нет, но и вытеснять ему некого: место свободно.
    Терять оценку по смежной теме там, где больше показать нечего, незачем.
    """
    name = "24 7 cbdc settlement"
    base = [doc("Пересказ про 24 7 cbdc settlement", source_type=NEWS, trust_level=3,
                url="https://news.google.com/c-1")]
    found = list_source([
        doc("Annual Economic Report 2025", source_type=REPORT, trust_level=1,
            source_name="Аналитические отчёты · BIS",
            snippet="Wholesale CBDC pilots cover settlement of tokenised government securities",
            url="https://example.org/bis"),
    ])

    out = stage2.evidence_for({"news": found}, name, base, use_cache=False)

    assert [d.source_type for d in out] == [NEWS, REPORT]
    assert not stage2.real_primary_docs(name, out), "но первичным документом он не стал"


# --------------------------------------------------------------------------
# 6. Обязательное поле «кейс-пример»
# --------------------------------------------------------------------------


def test_fill_missing_cases_replaces_silence_with_an_explicit_line():
    """Пустой кейс — это блок, которого жюри не увидит вовсе; вместо него строка.

    Интерфейс не рисует блок «Кейс» при пустом поле (`CardBlocks.tsx`), а ТЗ
    требует кейс у каждого сигнала. По 14 сохранённым прогонам поле пусто
    у 64 позиций из 210.
    """
    row = {"name_en": "islanding detection methods", "rank_score": 0.8,
           "documents": _doc_dicts(PUBLICATION, PUBLICATION, PREPRINT),
           "card": {"case": "", "card_warnings": []}}

    assert stage2.fill_missing_cases([row]) == 1

    case = row["card"]["case"]
    assert case and "3" in case, "строка называет число подтверждений"
    assert "организация" in case.lower()
    assert row["rank_score"] == round(0.8 * stage2.NO_CASE_RANK, 4)
    assert "кейс без организации-исполнителя" in row["rank_penalty"]
    assert any(w.startswith("кейс") for w in row["card"]["card_warnings"])


def test_fill_missing_cases_leaves_a_real_case_alone():
    """Написанный кейс не трогаем и ранг за него не понижаем."""
    row = {"name_en": "agentic payments", "rank_score": 0.8,
           "documents": _doc_dicts(NEWS),
           "card": {"case": "Visa запустила пилот агентных платежей [1].", "card_warnings": []}}
    assert stage2.fill_missing_cases([row]) == 0
    assert row["card"]["case"].startswith("Visa")
    assert row["rank_score"] == 0.8
    assert "rank_penalty" not in row


def test_fill_missing_cases_penalises_once_after_drop_nameless():
    """Кейс, снятый как «ник владельца репозитория», понижается один раз, а не дважды."""
    row = {"name_en": "underwater robotic systems", "rank_score": 0.8,
           "documents": _doc_dicts(CODE, CODE),
           "card": {"case": "ShahidHasib586 разработал систему [1].", "card_warnings": []}}
    stage2.drop_nameless_cases([row])
    lowered = row["rank_score"]

    assert stage2.fill_missing_cases([row]) == 1

    assert row["rank_score"] == lowered, "второго понижения за тот же кейс нет"
    assert "владелец репозитория" in row["card"]["case"], "причина названа именно та"
    assert row["rank_penalty"].count("кейс без организации-исполнителя") == 1


# --------------------------------------------------------------------------
# 7. Аналитический отчёт как первичное подтверждение
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, snippet, confirms, why", [
    ("islanding detection methods",
     "Detection of anomalies and methods of evaluation across AI benchmarks",
     False, "совпали два слова из трёх — для подтверждения этого мало"),
    ("islanding detection methods",
     "Islanding detection remains the bottleneck for distributed generation",
     True, "в абзаце стоит точная фраза ядра названия"),
    ("solid state transformer",
     "GPhyT: General Physics Transformer trained on 1.8 TB of simulation data",
     False, "совпало одно слово «transformer»"),
    ("ai credit scoring",
     "Credit scoring models are audited for fairness and bias",
     True, "ядро названия без головного модификатора"),
    ("embedded lending",
     "Many are redesigning data flows and moving to quantum-safe encryption",
     False, "абзац вообще про другое"),
    ("stablecoin settlement rails",
     "Stablecoins emerged as an on- and off-ramp to the crypto ecosystem",
     False, "отчёт пишет про стейблкоины, но не про расчётные сети на них"),
])
def test_report_confirms_requires_the_exact_phrase(doc, name, snippet, confirms, why):
    report = doc("Отчёт", source_type=REPORT, trust_level=1,
                 source_name="Аналитические отчёты · Издатель", snippet=snippet)
    assert stage2.report_confirms(name, report) is confirms, why


def test_offtopic_report_is_not_a_primary_document(doc):
    """`real_primary_docs` не считает первичным абзац отчёта про соседнюю тему.

    Именно из-за этого восемь позиций финтех-ТОП из пятнадцати стояли на
    пересказах в агрегаторе и не получали ни одного понижения ранга.
    """
    name = "know your agent"
    docs = [doc(f"Пересказ {i}", source_type=NEWS, trust_level=3,
                source_name=f"Google News · Издание {i}") for i in range(6)]
    docs.append(doc("AI Index Report 2026", source_type=REPORT, trust_level=1,
                    source_name="Аналитические отчёты · Stanford HAI",
                    snippet="Corporate AI adoption by industry, share of respondents"))

    assert len(stage2.primary_docs(docs)) == 1, "по прежнему правилу отчёт был первичным"
    assert stage2.real_primary_docs(name, docs) == []


def test_rank_penalty_for_a_position_held_up_by_an_offtopic_report(doc):
    """Позиция без настоящего первичного подтверждения получает отметку и понижение."""
    name = "know your agent"
    docs = [doc(f"Пересказ {i}", source_type=NEWS, trust_level=3,
                source_name=f"Google News · Издание {i}").to_dict() for i in range(6)]
    docs.append(doc("AI Index Report 2026", source_type=REPORT, trust_level=1,
                    source_name="Аналитические отчёты · Stanford HAI",
                    snippet="Corporate AI adoption by industry, share of respondents").to_dict())
    row = {"name_en": name, "probability": 0.9, "score": 6, "documents": docs, "features": {}}

    stage2.rank_included([row], {})

    assert "пониженная доверенность" in (row.get("rank_penalty") or "")
    assert "названия технологии в них нет" in row["rank_penalty"]


def test_no_rank_penalty_when_the_report_names_the_technology(doc):
    """Отчёт, называющий технологию, отметку о пониженной доверенности снимает."""
    name = "post quantum cryptography"
    docs = [doc(f"Пересказ {i}", source_type=NEWS, trust_level=3,
                source_name=f"Google News · Издание {i}").to_dict() for i in range(6)]
    docs.append(doc("Top 10 Emerging Technologies of 2026", source_type=REPORT, trust_level=1,
                    source_name="Аналитические отчёты · WEF",
                    snippet="Post-quantum cryptography migration is the next compliance "
                            "deadline for banks").to_dict())
    row = {"name_en": name, "probability": 0.9, "score": 6, "documents": docs, "features": {}}

    stage2.rank_included([row], {})

    assert "пониженная доверенность" not in (row.get("rank_penalty") or "")


def test_exclusion_keeps_the_position_when_independent_editors_stand_behind_it(doc, prediction):
    """Строгое правило отчётов не выбрасывает сигнал, за которым стоят редакции.

    ТЗ даёт агрегатору два выхода: подтверждение независимыми источниками
    ЛИБО отметка о пониженной доверенности. Отметку ставит `rank_included`,
    поэтому исключать такую позицию нельзя — иначе из выдачи ушли бы сигналы
    организаторов «know your agent» и «agent payment protocols».
    """
    name = "know your agent"
    docs = [doc(f"Пересказ {i}", source_type=NEWS, trust_level=3,
                source_name=f"Google News · Издание {i}") for i in range(6)]
    docs.append(doc("AI Index Report 2026", source_type=REPORT, trust_level=1,
                    source_name="Аналитические отчёты · Stanford HAI",
                    snippet="Corporate AI adoption by industry, share of respondents"))

    assert stage2.exclusion_reason(name, prediction(0.97), {}, docs) is None


def test_exclusion_names_the_offtopic_report_in_its_reason(doc, prediction):
    """Если редакций мало, причина называет и отчёт: «отчёт» в источниках — не оправдание."""
    name = "fiat stablecoins"
    docs = [doc("Пересказ", source_type=NEWS, trust_level=3,
                source_name="Google News · Одно издание"),
            doc("Пересказ того же", source_type=NEWS, trust_level=3,
                source_name="Google News · Одно издание"),
            doc("Big Ideas 2026", source_type=REPORT, trust_level=1,
                source_name="Аналитические отчёты · ARK Invest",
                snippet="Information technology companies face intense competition")]

    reason = stage2.exclusion_reason(name, prediction(0.97), {}, docs)

    assert reason and "нет первичного подтверждения" in reason
    assert "названия технологии в них нет" in reason


# --------------------------------------------------------------------------
# 8. Ворота правил зрелости подобраны по данным
# --------------------------------------------------------------------------

FEATURES_PATH = ROOT / "data" / "features" / "stage1.jsonl"
MODEL_PATH = ROOT / "data" / "model" / "stage1.joblib"
PREV_GATE = 0.25        # прежние ворота, оставшиеся от порога модели 0,48


def test_low_confidence_gate_is_below_model_threshold():
    """Ворота обязаны лежать ниже порога модели, иначе пограничной зоны нет вовсе."""
    if not MODEL_PATH.exists():
        pytest.skip("нет обученной модели: scripts/train_stage1.py")
    from ws.model import Stage1Model
    threshold = float(Stage1Model.load(MODEL_PATH).threshold)
    assert 0 < stage2.LOW_CONFIDENCE < threshold


@pytest.mark.skipif(not FEATURES_PATH.exists(), reason="нет признаков обучающей выборки")
def test_low_confidence_gate_calibrated_on_dataset():
    """Ворота подобраны по разметке организаторов и нашим негативам.

    Проверяем ровно то свойство, ради которого значение менялось: на
    out-of-fold вероятностях рабочей модели новые ворота не снимают ни одного
    лишнего сигнала организаторов по сравнению с прежними 0,25 и при этом
    отдают правилам зрелости заметно больше негативов. Замер и таблица порогов —
    docs/methodology.md, §5.1.
    """
    import numpy as np
    from sklearn.model_selection import RepeatedStratifiedKFold

    from ws.model import breadth_weights, load_matrix, make_logreg

    # Ровно тот же расчёт, что в scripts/train_stage1.py (cv_oof): 5 фолдов,
    # 3 повтора, вероятности усреднены по повторам. Другой способ разбиения
    # даёт другие вероятности, и порог, подобранный по ним, уже не тот.
    X, y, _areas, _rows = load_matrix(FEATURES_PATH)
    w = breadth_weights(X, y, alpha=0.3)
    repeats = 3
    oof = np.zeros((repeats, len(y)))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
    for k, (tr, te) in enumerate(cv.split(X, y)):
        m = make_logreg(0.1)
        m.fit(X[tr], y[tr], clf__sample_weight=w[tr])
        oof[k // 5, te] = m.predict_proba(X[te])[:, 1]
    oof = oof.mean(axis=0)

    pos, neg = oof[y == 1], oof[y == 0]
    lost_now, lost_before = int((pos < stage2.LOW_CONFIDENCE).sum()), int((pos < PREV_GATE).sum())
    caught_now, caught_before = int((neg < stage2.LOW_CONFIDENCE).sum()), int((neg < PREV_GATE).sum())
    assert lost_now <= lost_before, "новые ворота снимают сигналы организаторов, которых не снимали прежние"
    assert caught_now >= caught_before + 5, "ужесточение не окупилось: негативов снято не больше"


@pytest.mark.skipif(not FEATURES_PATH.exists(), reason="нет признаков обучающей выборки")
def test_dataset_shape_behind_the_gate():
    """Числа, на которых стоит калибровка: 100 сигналов организаторов и 156 наших негативов."""
    rows = [json.loads(line) for line in FEATURES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sum(1 for r in rows if int(r["label"]) == 1) == 100
    assert sum(1 for r in rows if int(r["label"]) == 0) == 156


# --------------------------------------------------------------------------
# Наследование первоисточников и событие среди них (правка 21.09.2026)
#
# Разбор потерь показал, что подтверждения по ИМЕНИ находят прессу далеко не
# всегда: у позиции про проверку личности ИИ-агентов документы-события лежали
# в собранном пуле, а поиск по названию приносил одну науку. Первоисточники
# кандидата — те документы, из которых его выписали, — у него и так есть;
# сломать их могло только одно: мест под подтверждения восемь, а
# первоисточников бывает и четырнадцать, и срез по восьмому месту шёл по
# порядку источника, а не по смыслу.
# --------------------------------------------------------------------------


def test_origin_event_survives_the_evidence_limit(doc, list_source):
    """Событие среди первоисточников не срезается потолком подтверждений."""
    name = "agent identity verification"
    обычные = [doc(f"Разбор {i} про agent identity verification", source_type=NEWS,
                   trust_level=3, url=f"https://example.org/n-{i}") for i in range(9)]
    раунд = doc("Zyphe raises $12M seed round for agent identity verification",
                source_type=NEWS, trust_level=3, url="https://example.org/round")
    out = stage2.evidence_for({"news": list_source([])}, name, обычные + [раунд],
                              use_cache=False)
    assert len(out) == stage2.EVIDENCE_LIMIT
    assert раунд.url in {d.url for d in out}, "первоисточник-событие остался при кандидате"
    assert out[0].url == раунд.url, "и стоит первым: карточка цитирует его"


def test_origin_documents_keep_their_order_when_there_is_no_event(doc, list_source):
    """Без события порядок первоисточников прежний — ответ обязан повторяться."""
    name = "agent identity verification"
    base = [doc(f"Разбор {i}", source_type=NEWS, trust_level=3,
                url=f"https://example.org/n-{i}") for i in range(4)]
    out = stage2.evidence_for({"news": list_source([])}, name, base, use_cache=False)
    assert [d.url for d in out] == [d.url for d in base]


def test_funding_news_about_the_candidate_company_is_a_primary_document(doc):
    """Заметка о раунде — первичное сообщение, а не пересказ чужого.

    Позиция с вероятностью 0,98 получала понижение «ни одного источника
    уровня 1–2» ровно потому, что профильное издание о раундах стоит уровнем
    ниже делового. Между тем пересказывать в момент раунда ещё нечего.
    """
    раунд = doc("Zyphe raises $12M to verify AI agent identity", source_type=NEWS,
                trust_level=3, source_name="Google News · Tech Startups")
    пересказ = doc("Что такое проверка личности ИИ-агентов", source_type=NEWS,
                   trust_level=3, source_name="Google News · Некое издание")
    docs = [пересказ, раунд]
    assert stage2.real_primary_docs("ai agent identity", docs) == []
    assert stage2.real_primary_docs("ai agent identity", docs, ["Zyphe"]) == [раунд]


def test_a_retelling_without_the_company_is_still_not_primary(doc):
    """Требование ТЗ не ослабло: пересказ в агрегаторе первичным не становится."""
    docs = [doc("AI agent identity verification is the next big thing", source_type=NEWS,
                trust_level=3, source_name="Google News · Некое издание"),
            doc("Неделя раундов в ИИ", source_type=NEWS, trust_level=3,
                source_name="Google News · Другое издание",
                snippet="Among them Zyphe, which raised $12M")]
    assert stage2.real_primary_docs("ai agent identity", docs, ["Zyphe"]) == []


def test_a_press_release_about_a_round_is_not_primary(doc):
    """Пресс-релиз ТЗ называет прямо: единственным основанием он быть не может."""
    релиз = doc("Zyphe raises $12M", source_type=BLOG, trust_level=3,
                source_name="PR Newswire")
    assert stage2.real_primary_docs("ai agent identity", [релиз], ["Zyphe"]) == []


def test_two_independent_editions_replace_a_primary_document_with_a_mark(doc, prediction):
    """ТЗ: пересказы «должны быть подтверждены независимыми источниками либо
    сопровождаться отметкой о пониженной доверенности». Две разные редакции —
    независимое подтверждение: позиция остаётся (отметку и понижение ранга
    ставит `rank_included`), а не снимается как «нет первичного подтверждения».
    Было три редакции — на живом замере 22.09.2026 это снимало «prompt injection
    defence» при восьми документах."""
    name = "prompt injection defence"
    docs = [doc("Пересказ первый", source_type=NEWS, trust_level=3,
                source_name="Google News · Первое издание"),
            doc("Пересказ второй", source_type=NEWS, trust_level=3,
                source_name="Google News · Второе издание"),
            doc("Пересказ третий", source_type=NEWS, trust_level=3,
                source_name="Google News · Первое издание")]
    reason = stage2.exclusion_reason(name, prediction(0.9), {}, docs)
    assert not (reason or "").startswith("нет первичного подтверждения")
    assert stage2.AGGREGATOR_MIN_PUBS == 2
