"""Допуск карточек, ограниченный резерв и привязка ссылок к подтверждениям."""

from copy import deepcopy

import pytest

from ws import stage2
from ws.llm import clean_card, finalize_card, refs_in
from ws.relevance import card_documents_for_topic, document_direction_conflict
from ws.sources.base import NEWS, PUBLICATION, SourceDoc
from test_pipeline_budget import (ЛЛМ, ПамятныйКэш, ХОРОШАЯ_КАРТОЧКА, кандидат, прогон)

TITLE = "Distributed Learning for Bank Fraud Detection"


def row(name="signal", **card_changes):
    docs = [{"title": TITLE, "snippet": "Vega evaluated a prototype for bank fraud detection.",
             "source_type": PUBLICATION, "source_name": "Test Journal", "language": "en"}]
    stage2.attach_source_summaries(docs, ["Исследование прототипа для банковского антифрода."])
    return {"name_en": name, "name_ru": name, "rank_score": 0.9, "documents": docs,
            "card": {**deepcopy(ХОРОШАЯ_КАРТОЧКА), **card_changes}}


@pytest.fixture(autouse=True)
def isolated_evidence(monkeypatch):
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())


@pytest.mark.parametrize("top,included,want", [(0, 10, 0), (-1, 10, 0), (2, 0, 0),
                                               (2, -1, 0), (2, 3, 3), (2, 20, 4)])
def test_card_reserve_has_a_fixed_upper_bound(top, included, want):
    assert stage2.card_candidate_budget(top, included) == want


@pytest.mark.parametrize("field", ["description", "advantage", "case", "explanation"])
@pytest.mark.parametrize("value", ["", "  ", stage2.CARD_FIELD_EMPTY, stage2.CARD_NOT_WRITTEN])
def test_placeholder_never_becomes_an_accepted_card(field, value):
    candidate = row(**{field: value})
    accepted, rejected = stage2.accept_complete_cards([candidate], 1)
    assert accepted == [] and rejected == [candidate]
    assert "неполная карточка" in candidate["exclusion_reason"]


@pytest.mark.parametrize("field", ["description", "advantage", "case", "explanation"])
def test_each_required_field_needs_a_citation(field):
    assert "со ссылкой" in stage2.card_acceptance_reason(row(**{field: "Проверяемый текст."}))


@pytest.mark.parametrize("field", ["description", "advantage", "case", "explanation"])
def test_nonexistent_document_cannot_confirm_a_required_field(field):
    assert stage2.card_acceptance_reason(row(**{field: "Проверяемый текст [99]."}))


def test_explanation_can_cite_the_supplied_facts():
    assert stage2.card_acceptance_reason(row(explanation="Тренд растёт, по данным источников.")) == ""


@pytest.mark.parametrize("valid", [True, False])
def test_research_case_passes_through_finalization_and_acceptance(valid):
    title = TITLE if valid else "Another Study of Private Learning"
    candidate = row(case=f"Исследовательский пример: исследование «{title}» оценивает прототип [1].")
    candidate["card"] = finalize_card(clean_card(candidate["card"], candidate["documents"]),
                                      candidate["documents"], 1)
    accepted, rejected = stage2.accept_complete_cards([candidate], 1, "fintech")
    if valid:
        assert accepted == [candidate] and rejected == []
        assert candidate["case_type"] == "research"
        assert "организации" not in " ".join(candidate["card"]["card_warnings"])
    else:
        assert accepted == [] and rejected == [candidate]
        assert "научной публикацией" in candidate["exclusion_reason"]


def test_timeout_is_rejected_even_if_fallback_text_has_citations():
    candidate = row()
    candidate["card_failed"] = True
    accepted, rejected = stage2.accept_complete_cards([candidate], 1)
    assert accepted == [] and rejected == [candidate]
    assert "карточка не сформирована" in candidate["exclusion_reason"]
    assert "бюджет времени" in candidate["exclusion_reason"]
    assert "кейс без организации" not in candidate["exclusion_reason"]
    assert candidate["rank_score"] == 0.9


def test_marking_empty_fields_does_not_make_a_card_complete():
    candidate = row(advantage="", explanation=" ")
    description = candidate["card"]["description"]
    assert stage2.fill_empty_card_fields(candidate) == 2
    assert candidate["card"]["advantage"] == stage2.CARD_FIELD_EMPTY
    assert candidate["card"]["explanation"] == stage2.CARD_FIELD_EMPTY
    assert candidate["card"]["description"] == description
    assert "неполная карточка" in stage2.card_acceptance_reason(candidate)


@pytest.mark.parametrize("field", ["case", "advantage"])
def test_other_application_in_a_financial_card_is_rejected(field):
    candidate = row(**{field: "Компания Vega проверяет прототип для медицинских исследований [1]."})
    assert "другую отрасль" in stage2.card_acceptance_reason(candidate, "fintech")
    assert stage2.card_acceptance_reason(candidate, "healthcare") == ""


def test_financial_evidence_in_a_mixed_application_card_is_preserved():
    candidate = row(advantage="Система проверяет healthcare insurance payments [1].")
    assert stage2.card_acceptance_reason(candidate, "fintech") == ""


def test_short_source_summaries_remain_missing_and_prevent_acceptance():
    candidate = row()
    candidate["documents"].append({"title": "Second source", "language": "en"})
    assert stage2.attach_source_summaries(candidate["documents"], ["Первое резюме."]) == 1
    assert candidate["documents"][1]["auto_translated"] is False
    assert candidate["documents"][1]["translation_missing"] is True
    assert "русские резюме" in stage2.card_acceptance_reason(candidate)


def test_replacement_preserves_input_order_and_accounts_for_each_row():
    rows = [row("failed", case=""), row("first"), row("second"), row("reserve")]
    rows[0]["rank_score"] = 1.0
    accepted, rejected = stage2.accept_complete_cards(rows, 2)
    assert [r["name_en"] for r in accepted] == ["first", "second"]
    assert rejected == [rows[0]]
    included = [r for r in rows if r not in rejected]
    also = stage2.also_included_rows(included, accepted)
    assert [r["name_en"] for r in also] == ["reserve"]
    assert len(accepted) + len(also) + len(rejected) == len(rows)
    assert [r["name_en"] for r in rows] == ["failed", "first", "second", "reserve"]


def test_pipeline_replaces_failed_card_stably_and_balances_counts(monkeypatch):
    names = ["agentic payments", "stablecoin rails", "graph neural fraud"]
    signatures = []
    for _ in range(2):
        monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())
        llm = ЛЛМ([кандидат(n) for n in names],
                  карточка=lambda n: None if n == names[0] else ХОРОШАЯ_КАРТОЧКА)
        result, _ = прогон(monkeypatch, llm, names, top=2)
        top_names = [r["name_en"] for r in result["trends"]]
        excluded_names = [r["name_en"] for r in result["excluded"]]
        assert set(top_names) == set(names[1:])
        assert excluded_names == [names[0]]
        assert len(llm.написано) == len(names)
        assert result["stats"]["качество_карточек"] == {
            "проверено": 3, "не_допущено": 1, "в_ТОП": 2, "исследовательских_кейсов": 0,
            "документов_соседней_отрасли_убрано": 0}
        assert result["stats"]["included"] == len(result["trends"]) + len(result["also_included"])
        assert result["stats"]["candidates"] == result["stats"]["included"] + result["stats"]["excluded"]
        signatures.append((top_names, excluded_names, [r["rank"] for r in result["trends"]]))
    assert signatures[0] == signatures[1]


def test_financial_filter_preserves_evidence_and_generation_citation_numbers(monkeypatch):
    titles = ["distributed learning for medical imaging", "distributed learning for bank fraud",
              "distributed learning protocol", "distributed learning for healthcare insurance payments"]
    docs = [SourceDoc(title=t, snippet=t, url=f"https://example.org/relevance/{i}",
                      published="2026-05-01", source_name="Test Journal", source_type=NEWS,
                      language="en", trust_level=2) for i, t in enumerate(titles)]
    before = [d.to_dict() for d in docs]
    assert not document_direction_conflict("fintech", docs)
    filtered = card_documents_for_topic("fintech", before)
    assert [d["title"] for d in filtered] == titles[1:]
    assert [d.to_dict() for d in docs] == before
    assert [d["title"] for d in card_documents_for_topic("healthcare", before)] == titles
    observed = []

    class RecordingLLM(ЛЛМ):
        def write_card(self, name_en, name_ru, documents, *args):
            observed.append(deepcopy(documents))
            result = super().write_card(name_en, name_ru, documents, *args)
            result["description"] = "Финансовое применение подтверждено [1][3]."
            return result

    monkeypatch.setattr(stage2, "evidence_for", lambda *args, **kwargs: docs)
    llm = RecordingLLM([кандидат("distributed learning")], карточка=ХОРОШАЯ_КАРТОЧКА)
    result, _ = прогон(monkeypatch, llm, ["distributed learning"], top=1)
    assert len(result["trends"]) == 1
    candidate = result["trends"][0]
    assert [d["url"] for d in observed[0]] == [d["url"] for d in candidate["documents"]]
    assert [d["title"] for d in candidate["documents"]] == titles[1:]
    assert refs_in(candidate["card"]["description"]) == [1, 3]
    assert candidate["documents"][0]["title"] == titles[1]
    assert candidate["documents"][2]["title"] == titles[3]
    assert all(d["summary_ru"] and not d["translation_missing"] for d in candidate["documents"])
    assert result["stats"]["качество_карточек"]["документов_соседней_отрасли_убрано"] == 1
    assert [d.to_dict() for d in docs] == before
