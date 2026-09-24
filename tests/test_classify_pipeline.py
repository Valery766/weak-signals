"""Классификатор в конвейере: что он получает и когда его вердикт не имеет силы.

Аудит финальных прогонов 23.09.2026: вердикт «не по направлению» получили 218
имён на шесть тем, среди них кандидаты шести сигналов методологов; в трёх темах
тег направления состоит из одних обёрток («AI security», «AI infrastructure»,
«industrial AI»), и проверка «в имени есть слово направления» молчала на всю
тему; фразы-механизмы широкого списка модели не показывались; правило A
снимало имена с одним документом в пуле, хотя прямой поиск находил их ещё в
нескольких изданиях. Здесь проверяется, что конвейер:

1. передаёт классификатору широкий список и имена, поддержанные пулом;
2. снимает вердикт «не по направлению» по слову тега из обёрток и по двум
   словам фразы широкого списка — и только так (чужак остаётся чужаком);
3. пересчитывает след имени по подтверждениям для правила A — с прежним
   требованием двух документов от двух издателей.

Сеть не нужна: конвейер собран на заглушках `test_pipeline_budget`, модель
классификации подменена записывающей заглушкой.
"""

from __future__ import annotations

import pytest

from test_pipeline_budget import (ЛЛМ, Лента, Модель, ПамятныйКэш, ХОРОШАЯ_КАРТОЧКА,
                                  Экстрактор, документ, кандидат)
from ws import stage2
from ws.classifier import OFFTOPIC, TECH
from ws.sources.base import NEWS, SourceDoc


@pytest.fixture(autouse=True)
def чистый_кэш_подтверждений(monkeypatch):
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())


class ЛЛМЗащиты(ЛЛМ):
    """Разбор запроса по теме «Защита ИИ»: тег из одних обёрток и широкий список."""

    def parse_query(self, text):
        return {"area": "Защита ИИ", "topic_ru": "технологии защиты ИИ", "topic_en": "AI security",
                "terms_en": ["prompt injection detection"],
                "terms_wide": ["prompt injection detection", "MCP server security", "orbital data center"],
                "terms_ru": ["защита от инъекций"], "terms_ru_wide": ["защита от инъекций"],
                "terms_probe": {}, "seed_terms_used": True}


class Классификатор:
    """Записывающая заглушка `ws.classifier.Classifier`: вердикты заданы заранее."""

    вызовы: list[dict] = []
    вердикты: dict[str, str] = {}

    def __init__(self, model="", **kw):
        self.available = True
        self.tokens = 0
        self.overruled = 0
        self.method_overruled = 0
        self.failed_batches = 0

    def classify(self, area, terms, cache_file, progress=None, topic_ru="", search_terms=None,
                 wide_terms=None, supported=None):
        Классификатор.вызовы.append({"area": area, "terms": list(terms), "search_terms": list(search_terms or []),
                                     "wide_terms": list(wide_terms or []), "supported": set(supported or ())})
        return {t: Классификатор.вердикты.get(t, TECH) for t in terms}


def издание(title: str, n: int, publisher: str) -> SourceDoc:
    return SourceDoc(title=title, url=f"https://{publisher.lower().replace(' ', '')}.example/{n}",
                     published="2026-05-01", source_name=f"RSS · {publisher}", source_type=NEWS,
                     language="en", trust_level=2, snippet=title, extra={})


def прогон(monkeypatch, имена: dict[str, int], вердикты: dict[str, str], *, подтверждения=None):
    """`run_query` по теме «Защита ИИ»: у имени столько документов пула, сколько
    задано; `подтверждения` — что прямой поиск находит по имени сверх пула."""
    monkeypatch.setattr(stage2, "Classifier", Классификатор)
    Классификатор.вызовы = []
    Классификатор.вердикты = dict(вердикты)
    docs, кандидаты = [], []
    for имя, n in имена.items():
        c = кандидат(имя)
        for i in range(n):
            c["docs"].append(len(docs))
            docs.append(документ(f"{имя} moves to production, note {i}", len(docs) + 1))
        кандидаты.append(c)

    class Источник(Лента):
        def search(self, term, limit=20):
            self.queries.append(term)
            extra = (подтверждения or {}).get(term.lower(), [])
            return (list(self.docs) + list(extra))[:limit]

    лог: list[str] = []
    res = stage2.run_query("технологии защиты ИИ", ЛЛМЗащиты(кандидаты, карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": Источник(docs)}, Экстрактор(), Модель(), top=5, progress=лог.append)
    return res, лог


def test_classifier_gets_wide_terms_and_names_supported_by_the_pool(monkeypatch):
    """Широкий список идёт за узким; имя с двумя документами пула — среди
    поддержанных, имя с одним — нет."""
    прогон(monkeypatch, {"mcp security": 2, "watermark stripping": 1}, {})
    assert len(Классификатор.вызовы) == 1
    вызов = Классификатор.вызовы[0]
    assert вызов["search_terms"] == ["AI security", "prompt injection detection"]
    assert вызов["wide_terms"] == ["MCP server security", "orbital data center"], "без повторов узкого"
    assert вызов["supported"] == {"mcp security"}


def test_offtopic_verdict_is_lifted_by_tag_word_and_by_wide_phrase_only(monkeypatch):
    """«mcp security» — слово тега «security»; «orbital data centers» — два слова
    фразы широкого списка; «protein folding» — ни того ни другого."""
    имена = {"mcp security": 2, "orbital data centers": 2, "protein folding": 2}
    res, _ = прогон(monkeypatch, имена, {n: OFFTOPIC for n in имена})
    исключены = {r["name_en"]: r["exclusion_reason"] for r in res["excluded"]}
    assert исключены.get("protein folding") == "не относится к запрошенному направлению"
    assert "mcp security" not in исключены and "orbital data centers" not in исключены
    assert res["stats"]["method_overruled"] == 0


def test_rule_a_is_recounted_by_evidence_from_two_publishers(monkeypatch):
    """Имя с одним документом пула и уверенной моделью: два подтверждения от
    двух изданий с точной фразой — правило A не срабатывает, след пересчитан;
    подтверждения того же издания, что и документ пула, — срабатывает как прежде."""
    имя, тёзка = "chain of thought monitoring", "sparse autoencoder probes"
    подтверждения = {
        имя: [издание(f"Apollo ships {имя} for agents", 101, "The Register"),
              издание(f"{имя} lands in open source", 102, "VentureBeat")],
        # Издание то же, что у документа пула («Тестовое СМИ»): издатель один.
        тёзка: [издание(f"{тёзка} explained, part 1", 103, "Тестовое СМИ"),
                издание(f"{тёзка} explained, part 2", 104, "Тестовое СМИ")],
    }
    res, _ = прогон(monkeypatch, {имя: 1, тёзка: 1}, {}, подтверждения=подтверждения)
    включены = {r["name_en"]: r for r in res["trends"] + res["also_included"]}
    исключены = {r["name_en"]: r["exclusion_reason"] for r in res["excluded"]}
    assert имя in включены, исключены.get(имя)
    assert включены[имя]["name_evidence"] == {"documents": 3, "publishers": 3, "with_evidence": True}
    assert исключены.get(тёзка, "").startswith("название встречается только в одном документе")
