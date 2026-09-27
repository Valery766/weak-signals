"""Ограниченный ремонт карточки не ослабляет проверку источников."""

import pytest

from ws.llm import LLM, card_problems, clean_card


def doc():
    return {"title": "Orion plans agentic commerce", "snippet": "",
            "source_type": "новость", "source_name": "Издание", "trust_level": 2,
            "language": "ru"}


def full(**changes):
    result = {"description": "Протокол проверяет поручение платёжного агента [1].",
              "advantage": "Потенциально позволяет проверять поручение агента до платежа [1].",
              "case": "Компания Orion анонсировала протокол [1].",
              "explanation": "По данным источников технология пока на ранней стадии.",
              "reports_assessment": "", "sources_ru": ["Анонс платёжного протокола."]}
    result.update(changes)
    return result


def run(monkeypatch, answers):
    api = LLM(api_key="", folder="")
    calls = []
    queue = iter(answers)

    def answer(step, system, user, **kwargs):
        calls.append((step, kwargs))
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return dict(item)

    monkeypatch.setattr(api, "complete_json", answer)
    card = api.write_card("agentic commerce protocols", "Платёжный протокол", [doc()],
                          "", trend=1)
    return card, calls


def test_empty_mandatory_field_requests_existing_full_retry(monkeypatch):
    card, calls = run(monkeypatch, [full(advantage=""), full()])
    assert len(calls) == 2
    assert card["advantage"] == full()["advantage"]


def test_guard_removed_advantage_gets_only_one_bounded_repair(monkeypatch):
    unsafe = full(advantage="Компания Orion внедрила платёжный протокол [1].")
    card, calls = run(monkeypatch, [unsafe, unsafe, {"advantage": full()["advantage"]}])
    assert [s for s, _ in calls] == ["карточка", "карточка (повтор)", "карточка (пустые поля)"]
    assert calls[-1][1]["max_tokens"] == 700
    assert calls[-1][1]["retry_transport"] is False
    assert card["advantage"] == full()["advantage"]
    assert card["case"] == full()["case"]
    assert card["description"] == full()["description"]


@pytest.mark.parametrize("repair", [
    {"advantage": "Компания Orion внедрила платёжный протокол [1]."},
    RuntimeError("не ответила модель"),
    {"advantage": ""},
])
def test_failed_or_unsafe_repair_stays_empty_without_loop(monkeypatch, repair):
    unsafe = full(advantage="Компания Orion внедрила платёжный протокол [1].")
    card, calls = run(monkeypatch, [unsafe, unsafe, repair])
    assert len(calls) == 3
    assert card["advantage"] == ""
    assert card["case"] == full()["case"]


def test_clean_card_does_not_spend_on_reserve_repairs(monkeypatch):
    card, calls = run(monkeypatch, [full()])
    assert len(calls) == 1
    assert not card["card_warnings"]


def test_partial_field_validation_is_distinct_from_full_card_validation():
    data = clean_card({"explanation": "По данным источников технология новая."}, [doc()])
    assert not card_problems(data, [doc()], 1)
    assert any("advantage пусто" in p for p in card_problems(data, [doc()], 1, require_complete=True))


def test_specific_research_case_survives_generation_checks(monkeypatch):
    api = LLM(api_key="", folder="")
    paper = {**doc(), "title": "ZKCompliance: A Prototype for Financial Privacy",
             "source_type": "препринт", "url": "https://arxiv.org/abs/2606.20760"}
    case = ('Исследовательский пример: в работе «ZKCompliance: A Prototype for Financial Privacy» '
            'исследован прототип проверки соответствия без раскрытия данных [1].')
    monkeypatch.setattr(api, "complete_json", lambda *a, **kw: full(case=case))
    card = api.write_card("zero knowledge compliance", "Проверка соответствия", [paper], "", trend=1)
    assert card["case"] == case
