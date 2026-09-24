"""Извлечение технологий: точная фраза из документа (`term_in_doc`) и редакция промпта.

Разбор пропавших сигналов датасета (24.09.2026) показал, что четыре из них
потеряны обобщением при извлечении: документ называл механизм («TEE-FHE
inference», «cabless electric haul trucks»), а модель выписала только класс
(«privacy preserving transformers»). Редакция промпта v1.5 (в
`tools/overlap/extract_ab.py`) просит выписывать механизм отдельной строкой
рядом с классом, все названные в документе технологии (1–3) и точную фразу
из документа `term_in_doc`; постобработка ставит её первым синонимом — по
синонимам ищутся подтверждения, и фраза из самого документа вылетать за
потолок в четыре синонима не должна. По итогам A/B 24.09 редакция v1.5 в
сервис не пошла (зонтичных имён стало больше), но постобработка поле
понимает: редакцию можно включить одним текстом промпта.

Правило «только технологии, относящиеся к направлению» из промпта не уходит:
его снятие вместе с ослаблением классификатора пускало бы в кандидаты
десятки чужаков на темах вне датасета. Модель заглушена; сети нет.
"""

from __future__ import annotations

import re

from ws.llm import LLM


def _docs(n: int) -> list[dict]:
    return [{"title": f"Документ {i}", "snippet": f"текст {i}", "source_type": "новость"}
            for i in range(1, n + 1)]


def _answer(numbers, **item):
    base = {"name_en": "privacy preserving inference", "name_ru": "приватный инференс",
            "docs": numbers, "aliases": [], "companies": []}
    base.update(item)
    return [base]


def test_промпт_сервиса_редакции_v1_с_отбором_по_направлению():
    """В сервисе — редакция v1: без `term_in_doc` (v1.5 не прошла A/B), с отбором по направлению."""
    text = LLM.EXTRACT_SYSTEM
    assert "term_in_doc" not in text
    assert "обобщай до класса решений" in text
    # Отбор по направлению остаётся на извлечении (см. докстринг модуля).
    assert "только технологии, относящиеся к направлению «{topic}»" in text
    # Промпт форматируется по `{topic}`, фигурные скобки JSON экранированы.
    assert "{topic}" in text and '"name_en": "..."' in text.format(topic="финтех")


def test_точная_фраза_из_документа_идёт_первым_синонимом(monkeypatch):
    def fake_json(self, step, system, user, max_tokens=3000, use_cache=True):
        numbers = [int(n) for n in re.findall(r"^(\d+)\. ", user, re.M)]
        return _answer(numbers, term_in_doc="TEE-FHE hybrid inference",
                       aliases=["confidential inference", "encrypted inference",
                                "private ML inference", "secure inference"])

    monkeypatch.setattr(LLM, "complete_json", fake_json)
    found = LLM(api_key="k", folder="f").extract_technologies("защита ИИ", _docs(5))

    assert len(found) == 1
    # Первым — фраза документа, потолок в четыре синонима соблюдён за счёт хвоста.
    assert found[0]["aliases"] == ["TEE-FHE hybrid inference", "confidential inference",
                                   "encrypted inference", "private ML inference"]
    assert "term_in_doc" not in found[0]          # в кандидат лишнее поле не уходит


def test_фраза_равная_имени_синонимом_не_становится(monkeypatch):
    monkeypatch.setattr(LLM, "complete_json",
                        lambda self, step, system, user, max_tokens=3000, use_cache=True:
                        _answer([1, 2], term_in_doc="Privacy-preserving inference", aliases=["PPI"]))
    found = LLM(api_key="k", folder="f").extract_technologies("защита ИИ", _docs(2))
    assert found[0]["aliases"] == ["PPI"]


def test_абзац_вместо_фразы_и_пустое_поле_не_учитываются(monkeypatch):
    answers = iter([
        _answer([1], term_in_doc="a novel hybrid framework combining trusted execution "
                                 "environments with fully homomorphic encryption for inference"),
        _answer([2], term_in_doc="", aliases=["encrypted inference"]),
    ])
    monkeypatch.setattr(LLM, "complete_json",
                        lambda self, *a, **kw: next(answers))
    found = LLM(api_key="k", folder="f").extract_technologies("защита ИИ", _docs(2), batch=1, workers=1)
    assert len(found) == 1
    assert found[0]["aliases"] == ["encrypted inference"]


def test_первая_встреченная_фраза_остаётся_первой_при_склейке_пакетов(monkeypatch):
    answers = iter([
        _answer([1], term_in_doc="TEE-based inference", aliases=["confidential inference"]),
        _answer([2], term_in_doc="enclave inference", aliases=["secure inference"]),
    ])
    monkeypatch.setattr(LLM, "complete_json", lambda self, *a, **kw: next(answers))
    found = LLM(api_key="k", folder="f").extract_technologies("защита ИИ", _docs(2), batch=1, workers=1)
    assert len(found) == 1
    assert found[0]["docs"] == [0, 1]
    assert found[0]["aliases"][0] == "TEE-based inference"
    assert set(found[0]["aliases"]) == {"TEE-based inference", "confidential inference", "secure inference"}


def test_без_поля_term_in_doc_синонимы_как_раньше(monkeypatch):
    """Ответ старой формы (без `term_in_doc`) разбирается без изменений."""
    monkeypatch.setattr(LLM, "complete_json",
                        lambda self, *a, **kw: _answer([1, 2], aliases=["CPO"], companies=["Ayar Labs"]))
    found = LLM(api_key="k", folder="f").extract_technologies("инфраструктура ИИ", _docs(2))
    assert found[0]["aliases"] == ["CPO"] and found[0]["companies"] == ["Ayar Labs"]
