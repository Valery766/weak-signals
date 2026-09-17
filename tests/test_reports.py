"""Источник «Аналитические отчёты»: разбор запроса, абзацы, поиск цитат.

ТЗ относит аналитические отчёты к доверенным источникам и требует показывать
«оценки в аналитических отчётах», поэтому у коннектора две обязанности:
находить абзац по смыслу (а не по точной строке) и не подсовывать вместо
цитаты список литературы или колонку чисел.

Сеть здесь не нужна: каталог создаётся во временной папке и состоит из одного
локального .txt (`kind: local`), фоновый индекс отключён `WS_REPORTS_LAZY=1`
(его ставит `tests/conftest.py`).
"""

from __future__ import annotations

import json
import os

import pytest

from ws.sources.base import REPORT
from ws.sources.reports import MAX_CHARS, MIN_CHARS, Query, Reports, _is_junk, paragraphs

# --------------------------------------------------------------------------
# 1. Разбор поискового запроса
# --------------------------------------------------------------------------


def test_query_normalizes_hyphens():
    """«co-packaged optics» и «co packaged optics» — один и тот же запрос."""
    assert Query("co-packaged optics").phrase == Query("co packaged optics").phrase == "co packaged optics"
    assert Query("Пост-квантовая КРИПТОГРАФИЯ").phrase == "пост квантовая криптография"


def test_query_word_threshold():
    """Порог как в stage2._mentions: два слова — оба, больше — две трети."""
    assert Query("agentic payments").need == 2
    assert Query("robot foundation model").need == 2          # 2 из 3
    assert Query("vision language action model for robots").need == 4   # 4 из 5


def test_query_drops_stop_words_but_never_everything():
    """Служебные слова выбрасываются; у запроса вроде «AI 6G» остаётся хоть что-то."""
    assert "with" not in Query("digital twin with AI").words
    assert Query("AI 6G").words == ["ai", "6g"]


def test_query_hits_and_score():
    """Точная фраза — лучшее совпадение; ниже порога — ноль."""
    q = Query("agentic payments")
    text = "банки тестируют agentic payments: агент платит за клиента, agentic payments растут"
    assert q.hits(text) == 2
    assert q.score(text) > q.score("agentic ai для маркетинга")
    assert q.score("рынок облачных платформ") == 0.0


def test_query_glued_form_for_hyphenated_terms():
    """«post-quantum» ищется и как «postquantum»: издатели пишут и так, и так."""
    q = Query("post-quantum cryptography")
    assert q.score("переход на postquantum cryptography ожидается к 2030 году") > 0


# --------------------------------------------------------------------------
# 2. Абзацы: что попадает в индекс, а что нет
# --------------------------------------------------------------------------


def test_is_junk_drops_bibliography_and_number_tables():
    assert _is_junk("[4] Avanzi R., Bos J. CRYSTALS-Kyber algorithm specifications", "") is True
    assert _is_junk("2019 12,3 2020 15,2 2021 18,7 2022 21,4 2023 25,9 2024 31,0", "") is True
    assert _is_junk("Рынок вырастет на 30 % к 2030 году, считают аналитики.", "") is False
    # Раздел решает сам по себе: в «References» цитат не бывает.
    assert _is_junk("Обычный текст раздела без чисел и ссылок, вполне читаемый.", "References") is True


def test_paragraphs_keeps_meaning_and_drops_junk():
    """Заголовок задаёт раздел, список литературы и таблица чисел отбрасываются."""
    good = ("Аналитики отмечают, что агентные платежи переходят из стадии эксперимента "
            "в стадию пилотов: банки тестируют сценарии, в которых автономный агент "
            "самостоятельно инициирует перевод в пользу поставщика услуги. " * 2)
    refs = ("[1] Авдеев А. Платёжные рельсы. www.example.org [2] Бек Дж. Агенты и деньги. "
            "www.example.com [3] Виан К. Отчёт о рынке. www.example.net " * 2)
    table = "2019 12,3 2020 15,2 2021 18,7 2022 21,4 2023 25,9 2024 31,0 2025 44,1 2026 55,8 " * 3

    out = paragraphs([("h", "Обзор рынка платежей", 0), ("p", good, 0),
                      ("h", "References", 0), ("p", refs, 0), ("p", table, 0)])

    assert len(out) == 1
    assert out[0]["section"] == "Обзор рынка платежей"
    assert MIN_CHARS <= len(out[0]["text"]) <= MAX_CHARS


def test_paragraphs_drops_repeated_header_and_short_scraps():
    """Шапка повторяется на каждой странице — в индексе она должна быть одна."""
    header = "Ежегодный обзор технологических трендов. Все права защищены. " * 6
    out = paragraphs([("p", header, 1), ("p", "Читать далее", 1), ("p", header, 2)])
    assert len(out) == 1


# --------------------------------------------------------------------------
# 3. Коннектор целиком на локальном каталоге
# --------------------------------------------------------------------------

REPORT_TEXT = """===== PAGE 3 =====
Аналитики ожидают, что agentic payments станут массовым сценарием не раньше
конца десятилетия: банкам придётся заново описать лимиты, аутентификацию и
разбор спорных операций, если платёж инициирует автономный программный агент,
а не человек. Пока это пилоты в песочницах, а не продуктовые запуски, и
регуляторы только формулируют требования к таким сценариям.

===== PAGE 4 =====
Отдельного внимания заслуживают agentic payments в сегменте малого бизнеса:
агент подбирает поставщика, согласует условия и проводит оплату в рамках
выданного ему бюджета. Именно здесь agentic payments дают измеримую экономию
времени, и именно здесь острее всего вопрос ответственности за ошибку агента.

===== PAGE 9 =====
[1] Авдеев А. Платёжные рельсы будущего. www.example.org
[2] Бек Дж. Агенты, деньги и доверие. www.example.com
[3] Виан К. Обзор рынка агентных платежей. www.example.net
[4] Гут Л. Регулирование автономных платежей. www.example.info

===== PAGE 10 =====
2019 12,3 2020 15,2 2021 18,7 2022 21,4 2023 25,9 2024 31,0 2025 44,1 2026 55,8
"""


@pytest.fixture
def reports(tmp_path):
    """Каталог из одного локального отчёта плюс собственный дисковый кэш."""
    text_path = tmp_path / "foresight.txt"
    text_path.write_text(REPORT_TEXT, encoding="utf-8")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"reports": [{
        "id": "test-foresight",
        "title": "Технологический форсайт",
        "url": "https://example.org/foresight",
        "publisher": "Тестовый издатель",
        "published": "2026",
        "language": "ru",
        "kind": "local",
        "path": str(text_path),
    }]}, ensure_ascii=False), encoding="utf-8")

    src = Reports(catalog=catalog)
    # Кэш абзацев — во временную папку: прогоны тестов не должны делиться им.
    src.cache.dir = tmp_path / "cache"
    return src


def test_lazy_mode_does_not_start_background_index(reports):
    """WS_REPORTS_LAZY=1 — индекс не строится сам: тесты и CI не ходят в сеть."""
    assert os.environ["WS_REPORTS_LAZY"] == "1"
    assert reports._thread is None and reports.ready is False


def test_build_indexes_only_meaningful_paragraphs(reports):
    """В индекс попали два содержательных абзаца, литература и таблица — нет."""
    status = reports.build()

    assert len(status) == 1
    assert status[0]["id"] == "test-foresight" and status[0]["ok"] is True
    assert status[0]["chunks"] == 2 and status[0]["chars"] > 0
    assert reports.ready is True


def test_search_returns_report_document_with_metadata(reports):
    """Цитата из отчёта — документ с типом «отчёт», доверием 1 и издателем в имени."""
    reports.build()

    docs = reports.search("agentic payments")

    assert len(docs) == 1, "на отчёт приходится один лучший абзац"
    d = docs[0]
    assert d.source_type == REPORT and d.trust_level == 1
    assert d.source_name == "Аналитические отчёты · Тестовый издатель"
    assert d.title.startswith("Технологический форсайт")
    assert d.url == "https://example.org/foresight"
    assert d.published == "2026" and d.language == "ru"
    assert "agentic payments" in d.snippet
    # Лучший абзац — тот, где технология упоминается дважды (страница 4).
    assert d.extra["page"] == 4
    assert d.extra["local"] is True and d.extra["publisher"] == "Тестовый издатель"


def test_search_is_silent_on_unrelated_terms(reports):
    reports.build()
    assert reports.search("optical circuit switching") == []
    assert reports.search("") == []


def test_year_counts_by_report_year(reports):
    """Ряд по годам — для карточки, не для модели: один отчёт 2026 года."""
    reports.build()
    assert reports.year_counts("agentic payments", [2024, 2025, 2026]) == {2024: 0, 2025: 0, 2026: 1}
    assert reports.mentions("agentic payments") == {"test-foresight": 2}


def test_missing_catalog_does_not_break_the_source(tmp_path):
    """Нет каталога — источник пустой, но пайплайн не падает (отказоустойчивость)."""
    src = Reports(catalog=tmp_path / "нет-такого.json")
    src.cache.dir = tmp_path / "cache"
    assert src.catalog() == []
    assert src.build() == []
    assert src.search("agentic payments") == []
