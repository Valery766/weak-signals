"""LLM-слой: кэш ответов, разбор JSON, термины запроса, деление пакета пополам.

Сеть не нужна: `httpx.Client` подменён заглушкой, которая считает запросы и
отдаёт ответ в формате Yandex AI Studio. Проверяется ровно то, на чём держится
повторяемость живого демо — «тот же запрос даёт тот же ТОП без обращений
к модели» — и отказоустойчивость извлечения технологий.
"""

from __future__ import annotations

import re

import pytest

from ws import llm as llm_mod
from ws.llm import LLM, LLM_TERMS_WITH_SEEDS, MAX_TERMS, SEED_TERMS


class _Response:
    """Ответ httpx: нам нужны только `raise_for_status` и `json`."""

    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class FakeYandex:
    """Заглушка Yandex AI Studio.

    Подставляется вместо `httpx.Client`: вызов `httpx.Client(timeout=120)`
    попадает в `__call__` и возвращает сам объект, а `with` — в `__enter__`.
    Все запросы складываются в `self.requests`, поэтому тест видит, сколько
    раз код реально пошёл в модель.
    """

    def __init__(self, text: str = '{"ok": 1}'):
        self.text = text
        self.requests: list[dict] = []

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.requests.append({"url": url, "payload": json, "headers": headers})
        return _Response({"result": {
            "alternatives": [{"message": {"text": self.text}}],
            "usage": {"inputTextTokens": "11", "completionTokens": "5"},
            "modelVersion": "23.10.2025",
        }})


@pytest.fixture
def api(monkeypatch, tmp_path):
    """Подменённая модель плюс собственный каталог кэша на время теста."""
    fake = FakeYandex()
    monkeypatch.setattr(llm_mod.httpx, "Client", fake)
    # CACHE_DIR вычисляется из WS_DATA_DIR при импорте; уводим его в tmp_path,
    # чтобы прогоны тестов не читали ответы друг друга.
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path / "llm_cache")
    monkeypatch.delenv("WS_LLM_CACHE", raising=False)
    return fake


@pytest.fixture
def model(api):
    return LLM(api_key="test-key", folder="test-folder", model="yandexgpt")


# --------------------------------------------------------------------------
# 1. Кэш ответов
# --------------------------------------------------------------------------


def test_complete_writes_then_reads_cache(model, api):
    """Первый вызов идёт в модель и пишет кэш, второй — читает его."""
    first = model.complete("разбор запроса", "система", "перспективные решения в финтехе")
    assert first == api.text
    assert len(api.requests) == 1
    assert model.calls[0].step == "разбор запроса"
    assert model.calls[0].tokens_in == 11 and model.calls[0].tokens_out == 5
    assert model.model_version == "23.10.2025"

    second = model.complete("разбор запроса", "система", "перспективные решения в финтехе")

    assert second == first
    assert len(api.requests) == 1, "второй вызов обязан обслуживаться кэшем"
    # Лог модели остаётся честным: видно, что ответ из кэша и токены не списаны.
    assert model.calls[1].step == "разбор запроса (кэш)"
    assert (model.calls[1].tokens_in, model.calls[1].tokens_out) == (0, 0)
    assert model.calls[1].model == "YandexGPT Pro 23.10.2025"


def test_complete_cache_key_depends_on_prompt(model, api):
    """Другой запрос — другой ключ: кэш не должен склеивать разные промпты."""
    model.complete("шаг", "система", "первый запрос")
    model.complete("шаг", "система", "второй запрос")
    assert len(api.requests) == 2


def test_cache_disabled_by_env(model, api, monkeypatch):
    """WS_LLM_CACHE=0 выключает кэш целиком (нужно при отладке промптов)."""
    monkeypatch.setenv("WS_LLM_CACHE", "0")

    model.complete("шаг", "система", "один и тот же запрос")
    model.complete("шаг", "система", "один и тот же запрос")

    assert len(api.requests) == 2
    assert [c.step for c in model.calls] == ["шаг", "шаг"]
    assert not llm_mod.CACHE_DIR.exists()


def test_cache_can_be_skipped_per_call(model, api):
    """`use_cache=False` отключает кэш для одного вызова."""
    model.complete("шаг", "система", "запрос", use_cache=False)
    model.complete("шаг", "система", "запрос", use_cache=False)
    assert len(api.requests) == 2


# --------------------------------------------------------------------------
# 2. Разбор JSON
# --------------------------------------------------------------------------


def test_complete_json_cuts_json_out_of_preamble(model, api):
    """Модель любит добавить «Конечно!» и обёртку ```json — JSON всё равно берём."""
    api.text = 'Конечно! Вот результат:\n```json\n{"area": "Финтех", "terms_en": ["agentic payments"]}\n```'
    data = model.complete_json("разбор запроса", "система", "финтех")
    assert data == {"area": "Финтех", "terms_en": ["agentic payments"]}


def test_complete_json_survives_non_breaking_space(model, api):
    """Неразрывный пробел в ответе — не повод ронять запрос."""
    api.text = '{"area": "Финтех"}'
    assert model.complete_json("шаг", "система", "финтех") == {"area": "Финтех"}


def test_complete_json_raises_without_json(model, api):
    """Отказ модели («Я не могу обсуждать…») — понятная ошибка с шагом в тексте."""
    api.text = "Я не могу обсуждать эту тему."
    with pytest.raises(ValueError, match="извлечение технологий"):
        model.complete_json("извлечение технологий", "система", "документы")


# --------------------------------------------------------------------------
# 3. Термины запроса: модель + отраслевой список
# --------------------------------------------------------------------------


def test_parse_query_merges_model_terms_with_seed_terms(monkeypatch):
    """Термины модели идут первыми, отраслевой список добавляется без дублей."""
    answer = {"area": "Финтех", "topic_ru": "финтех", "topic_en": "fintech",
              "terms_en": ["Agentic Payments"] + [f"term {i}" for i in range(13)]}
    monkeypatch.setattr(LLM, "complete_json", lambda self, *a, **kw: dict(answer))

    data = LLM(api_key="k", folder="f").parse_query("перспективные решения в финтехе")
    terms = data["terms_en"]

    assert data["area"] == "Финтех" and data["seed_terms_used"] is True
    assert len(terms) == MAX_TERMS                      # не больше потолка
    assert terms[:LLM_TERMS_WITH_SEEDS] == answer["terms_en"][:LLM_TERMS_WITH_SEEDS]
    # Дубль отличается регистром — остаться должен один, из ответа модели.
    assert [t for t in terms if t.lower() == "agentic payments"] == ["Agentic Payments"]
    # Отраслевые фразы действительно добавились.
    assert "stablecoin settlement rails" in terms
    assert set(terms) - set(answer["terms_en"]) <= set(SEED_TERMS["Финтех"])


def test_parse_query_unknown_area_has_no_seeds(monkeypatch):
    """Для области вне датасета отраслевого списка нет, термины модели не режутся."""
    answer = {"area": "Биотех", "topic_ru": "биотех", "topic_en": "biotech",
              "terms_en": ["organ on a chip", "organ on a chip", "cell free dna"]}
    monkeypatch.setattr(LLM, "complete_json", lambda self, *a, **kw: dict(answer))

    data = LLM(api_key="k", folder="f").parse_query("биотех")

    assert data["area"] == "другое" and data["seed_terms_used"] is False
    assert data["terms_en"] == ["organ on a chip", "cell free dna"]


# --------------------------------------------------------------------------
# 4. Извлечение технологий: отказ на пакете не теряет весь пакет
# --------------------------------------------------------------------------


def _docs(n: int) -> list[dict]:
    return [{"title": f"Документ {i}", "snippet": f"текст {i}", "source_type": "новость"}
            for i in range(1, n + 1)]


def test_extract_technologies_splits_failing_batch(monkeypatch):
    """Пакет из 20 документов модель не осилила — уходят две половины по 10."""
    seen: list[int] = []

    def fake_json(self, step, system, user, max_tokens=3000, use_cache=True):
        numbers = [int(n) for n in re.findall(r"^(\d+)\. ", user, re.M)]
        seen.append(len(numbers))
        if len(numbers) > 10:                       # на полном пакете модель «отказалась»
            raise ValueError("LLM не вернула JSON")
        return [{"name_en": f"tech {numbers[0]}", "name_ru": "технология",
                 "docs": numbers, "aliases": [], "companies": []}]

    monkeypatch.setattr(LLM, "complete_json", fake_json)

    found = LLM(api_key="k", folder="f").extract_technologies("финтех", _docs(20))

    assert seen == [20, 10, 10]
    assert sorted(c["name_en"] for c in found) == ["tech 1", "tech 11"]
    # Номера документов приходят от модели с единицы, внутри — индексы с нуля.
    assert found[0]["docs"] == list(range(0, 10))
    assert found[1]["docs"] == list(range(10, 20))


def test_extract_technologies_gives_up_on_tiny_batch(monkeypatch):
    """Три документа делить дальше некуда: теряем их, но не весь запрос."""
    monkeypatch.setattr(LLM, "complete_json",
                        lambda self, *a, **kw: (_ for _ in ()).throw(ValueError("нет JSON")))
    assert LLM(api_key="k", folder="f").extract_technologies("финтех", _docs(3)) == []


def test_extract_technologies_merges_same_name(monkeypatch):
    """«co-packaged optics» и «co packaged optics» из разных пакетов — одна технология."""
    names = iter(["Co-Packaged Optics", "co packaged optics"])

    def fake_json(self, step, system, user, max_tokens=3000, use_cache=True):
        numbers = [int(n) for n in re.findall(r"^(\d+)\. ", user, re.M)]
        return [{"name_en": next(names), "name_ru": "со-упакованная оптика",
                 "docs": numbers, "aliases": ["CPO"], "companies": ["Ayar Labs"]}]

    monkeypatch.setattr(LLM, "complete_json", fake_json)

    found = LLM(api_key="k", folder="f").extract_technologies("инфраструктура ИИ", _docs(40))

    assert [c["name_en"] for c in found] == ["co packaged optics"]
    assert found[0]["docs"] == list(range(0, 40))
    assert found[0]["aliases"] == ["CPO"] and found[0]["companies"] == ["Ayar Labs"]
