"""Ограниченные сторожа карточек без сети; не тест семантической гарантии.

Имена синтетические. Сохранение смысла, организации и кванторов задаётся
промптом; строковые проверки закрывают только заголовки и два контекста агентов.
"""

from __future__ import annotations

import pytest

from ws.llm import LLM, card_problems, clean_card, finalize_card


def document(title: str, snippet: str = "") -> dict:
    return {"title": title, "snippet": snippet, "source_name": "Тестовое издание",
            "source_type": "новость", "trust_level": 2, "language": "en"}


def checked(data: dict, docs: list[dict], name: str = "distributed learning"):
    data = clean_card(data, docs)
    return card_problems(data, docs, 1, name, name), finalize_card(data, docs, 1, name, name)


@pytest.mark.parametrize("rule", [
    "различай анонс, план, испытание и завершённое внедрение",
    "Не усиливай модальность",
    "Сохраняй отрицание и квантор",
    "один заголовок анонса",
    "Не сочиняй организацию",
    "из того же цитируемого документа",
    "стадия технологии не доказывает внедрение",
    "Know Your Agent (KYA)",
    "reconnaissance/pentesting",
])
def test_generation_rules_are_explicit(rule):
    # Наличие правила в промпте не доказывает, что модель всегда его выполнит.
    assert rule in LLM.CARD_SYSTEM


@pytest.mark.parametrize("snippet", ["", "Orion Brings Distributed Learning",
                                      "Orion Brings Distributed Learning &nbsp;&nbsp;"])
@pytest.mark.parametrize("field", ["case", "description"])
def test_completion_claim_on_headline_only_is_removed(field, snippet):
    docs = [document("Orion Brings Distributed Learning", snippet)]
    problems, out = checked({field: "Компания Orion внедрила систему [1]."}, docs)
    assert any("только на заголовки" in p for p in problems)
    assert out[field] == ""
    assert any("строковым сторожем" in w for w in out["card_warnings"])


@pytest.mark.parametrize("text", [
    "Компания Orion анонсировала систему [1].",
    "Компания Orion планирует внедрить систему [1].",
    "Компания Orion не внедрила систему [1].",
    "Компания Orion может быть внедрена в систему проверки [1].",
    "Некоторые компании Orion планируют внедрить систему [1].",
    "Не все команды Orion используют систему [1].",
])
def test_noncompletion_wording_is_not_strengthened(text):
    docs = [document("Orion Announces Plans for Distributed Learning")]
    problems, out = checked({"case": text}, docs)
    assert not any("завершённое внедрение" in p for p in problems)
    assert out["case"] == text


def test_substantive_body_can_support_completed_case():
    docs = [document("Orion Brings Distributed Learning",
                     "Orion deployed the system in its production service in May 2026.")]
    text = "Компания Orion внедрила систему в мае 2026 года [1]."
    problems, out = checked({"case": text}, docs)
    assert not problems
    assert out["case"] == text
    assert not out["card_warnings"]


def test_bad_sentence_is_removed_without_losing_another_case():
    docs = [document("Orion Brings Distributed Learning"),
            document("Vega pilot", "Vega tested distributed learning in a laboratory.")]
    problems, out = checked({"case": "Компания Orion внедрила систему [1]. "
                                    "Компания Vega испытала систему в лаборатории [2]."}, docs)
    assert any("завершённое внедрение" in p for p in problems)
    assert out["case"] == "Компания Vega испытала систему в лаборатории [2]."


def agent_documents() -> list[dict]:
    return [document("Agent Identity Interoperability for Agentic Commerce"),
            document("Agent Reconnaissance-Driven Pentesting")]


@pytest.mark.parametrize("name", ["know your agent", "agent verification"])
def test_agent_context_collision_is_flagged_without_guessing_a_meaning(name):
    text = ("Фреймворк проверяет идентичность финансовых агентов [1]. "
            "Технология включает разведывательный пентестинг агентов [2].")
    problems, out = checked({"description": text}, agent_documents(), name)
    assert any("риск смешения" in p for p in problems)
    assert out["description"] == ""
    assert any("identity" in w and "pentesting" in w for w in out["card_warnings"])


@pytest.mark.parametrize("ref", [1, 2])
def test_single_agent_context_survives(ref):
    text = f"Механизм описан для автономных агентов [{ref}]."
    problems, out = checked({"description": text}, agent_documents(), "know your agent")
    assert not problems
    assert out["description"] == text
    assert not out["card_warnings"]


def test_unused_documents_do_not_confirm_a_claim_or_mix_contexts():
    docs = [document("Orion Brings Distributed Learning"),
            document("Another implementation", "Vega deployed a different system.")]
    problems, out = checked({"case": "Компания Orion внедрила систему [1]."}, docs)
    assert any("только на заголовки" in p for p in problems)
    assert out["case"] == ""
    # Источник о pentesting в списке, но не в ссылках, не создаёт коллизию.
    problems, _ = checked({"description": "Верификация финансовых агентов [1]."},
                          agent_documents(), "know your agent")
    assert not problems


def test_user_prompt_marks_headlines_and_agent_contexts():
    api = LLM(api_key="", folder="")
    user = api._card_user("know your agent", "Верификация агентов", agent_documents(),
                          "", "пилот", "без заметного роста", 1)
    assert user.count("только заголовок; статус внедрения не подтверждён") == 2
    assert "контекста агентов: identity" in user
    assert "контекста агентов: pentesting" in user
    assert "не смешивай разные смыслы" in user


def test_existing_single_retry_handles_grounding_failures(monkeypatch):
    docs = [document("Orion Brings Distributed Learning")]
    api = LLM(api_key="", folder="")
    calls = []

    def complete(step, system, user, **kwargs):
        calls.append((step, user))
        # Повтор не исправил утверждение: финализация обязана его убрать.
        return {"case": "Компания Orion внедрила систему [1]."}

    monkeypatch.setattr(api, "complete_json", complete)
    out = api.write_card("distributed learning", "Распределённое обучение", docs, "", trend=1)
    assert [step for step, _ in calls] == ["карточка", "карточка (повтор)",
                                         "карточка (пустые поля)"]
    assert "только на заголовки" in calls[1][1]
    assert out["case"] == ""
    assert out["card_warnings"]
