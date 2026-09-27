"""Строгий допуск исследовательских кейсов по синтетическим документам, без сети."""

import pytest

from ws.case_evidence import research_case_supported

TITLE = "Distributed Learning for Private Fraud Detection"


def paper(**kwargs):
    doc = {"title": TITLE, "source_type": "публикация", "source_name": "Test Journal",
           "url": "https://example.org/paper", "snippet": "We evaluate a laboratory prototype."}
    doc.update(kwargs)
    return doc


@pytest.mark.parametrize("status", ["Исследование", "Эксперимент", "Прототип", "Study", "Research"])
@pytest.mark.parametrize("kind", ["публикация", "препринт"])
def test_exact_named_research_does_not_need_an_organization(status, kind):
    assert research_case_supported(f'{status} «{TITLE}» описан в научной работе [1].',
                                   [paper(source_type=kind)])


@pytest.mark.parametrize("url", [
    "https://doi.org/10.1234/example.2026",
    "https://dx.doi.org/10.1234/example.2026",
    "https://arxiv.org/abs/2601.12345v2",
    "https://arxiv.org/pdf/2601.12345.pdf",
    "https://arxiv.org/abs/math.GT/0309136",
    "https://www.nature.com/articles/s41586-026-01234-x",
    "https://www.nature.com/articles/nature12345",
])
def test_direct_paper_url_can_supply_scientific_provenance(url):
    assert research_case_supported(f'Исследование «{TITLE}» проверяет прототип [1].',
                                   [paper(source_type="", url=url)])


@pytest.mark.parametrize("url", [
    "https://blog.example.org/post?doi=10.1234/example",
    "https://doi.org.example.org/10.1234/example",
    "https://arxiv.org.example.org/abs/2601.12345",
    "https://example.org/https://arxiv.org/abs/2601.12345",
    "https://doi.org/", "https://arxiv.org/search/", "https://www.nature.com/",
    "https://www.nature.com/news/research-prototype",
    "https://www.nature.com/articles/d41586-026-01234-x",
    "https://www.nature.com/press_releases/prototype.html",
    "not a URL", "https://[broken",
])
def test_domains_mentions_and_nonpaper_pages_do_not_count(url):
    assert not research_case_supported(f'Исследование «{TITLE}» проверяет прототип [1].',
                                       [paper(source_type="блог/пресс-релиз", url=url)])


@pytest.mark.parametrize("case", [
    "", "В исследовании обсуждается федеративное обучение [1].",
    f'В работе «{TITLE}» описаны методы [1].',
    'Исследование «Another Study of Fraud Detection» проверило прототип [1].',
    'Исследование «Distributed Learning» проверило прототип [1].',
    f'Метод «{TITLE}» экономит время [1].',
    f'Это не исследование «{TITLE}», а услуга [1].',
    f'Not a study "{TITLE}", but a service [1].',
    f'Исследование «{TITLE}» проверило прототип.',
    f'Исследование «{TITLE}» проверило прототип [0].',
    f'Исследование «{TITLE}» проверило прототип [2].',
    f'Исследование «{TITLE}» проверило прототип [1][99].',
    f'Исследование «{TITLE}» проверило прототип [1, 2].',
    f'Исследование «{TITLE}» проверило прототип [1',
    f'Исследование «{TITLE}» проверило прототип [-1].',
    f'Исследование «{TITLE}» проверило прототип [01].',
    f'«{TITLE}». Исследование проверило прототип [1].',
    f'Исследование «{TITLE}» проверило прототип [1]. Компания Orion внедрила его в производство.',
    f'Исследование «{TITLE}» подтвердило промышленную эксплуатацию [1].',
    f'Study "{TITLE}" was deployed in production [1].',
    f'Журнал Test Journal провёл исследование «{TITLE}» [1].',
    f'Test Journal developed a prototype in the study "{TITLE}" [1].',
])
def test_missing_evidence_invalid_refs_and_unacceptable_claims_fail(case):
    assert not research_case_supported(case, [paper()])


@pytest.mark.parametrize("kind", ["отчёт", "блог/пресс-релиз", "новость", "патент"])
def test_unrelated_nonscientific_document_cannot_supply_research_case(kind):
    assert not research_case_supported(f'Исследование «{TITLE}» проверяет прототип [1].',
                                       [paper(source_type=kind)])


def test_title_must_belong_to_the_document_actually_cited():
    docs = [paper(), paper(title="Another Research Paper")]
    assert not research_case_supported(f'Исследование «{TITLE}» проверяет прототип [2].', docs)
    assert not research_case_supported(f'Исследование «{TITLE}» проверяет прототип [1][2].', docs)


def test_announcement_is_not_a_paper_even_with_research_words_and_metadata():
    title = "Orion Announces Research Prototype for Fraud Detection"
    assert not research_case_supported(f'Исследование «{title}» проверяет прототип [1].',
                                       [paper(title=title)])


def test_publisher_name_is_not_a_research_title():
    assert not research_case_supported('Исследование «Test Journal» проверяет прототип [1].',
                                       [paper(title="Test Journal")])


def test_research_word_in_title_alone_is_not_a_research_status():
    title = "Experimental Research on Fraud Detection"
    assert not research_case_supported(f'«{title}» снижает задержки [1].', [paper(title=title)])


def test_original_title_preserves_punctuation_and_normalizes_spaces_and_entities():
    title = "A.R.I.A.: Private Learning & Evaluation"
    doc = paper(title="A.R.I.A.: Private Learning &amp; Evaluation")
    assert research_case_supported(f'Исследование «{title.upper()}» описывает эксперимент [1].', [doc])
    assert research_case_supported(f'Исследование «{title.replace(" ", "  ")}» описывает прототип [1].', [doc])


def test_prototype_name_from_snippet_alone_is_not_admitted():
    assert not research_case_supported('Прототип «OrionNet» оценён экспериментально [1].',
                                       [paper(snippet="We implemented and evaluated OrionNet.")])
