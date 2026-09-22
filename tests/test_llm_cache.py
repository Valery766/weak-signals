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
from ws.llm import (INDEX_MARKET, INDEX_SCIENCE, LLM, LLM_TERMS_WITH_SEEDS, MAX_TERMS,
                    SEED_TERMS, clean_phrase, frequent_words, index_hits, is_rubric,
                    verify_terms)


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
# 3. Поисковые термины: узкие фразы, фильтр рубрик, проверка по индексам
# --------------------------------------------------------------------------
# Правило ТЗ, которое здесь защищается: термины — это расширение поискового
# запроса, а не ответ из знаний модели. Поэтому проверяем три вещи: рубрика
# в поиск не идёт, неподтверждённая индексами фраза в поиск не идёт, а
# заготовленный список шести известных областей — такая же подсказка, как
# фразы модели, и проходит ту же проверку.


class FakeModel:
    """Ответы модели по шагам: «разбор запроса» и «поисковые термины»."""

    def __init__(self, parse: dict, terms: list | None = None, terms_error: Exception | None = None):
        self.parse, self.terms, self.terms_error = parse, terms, terms_error
        self.steps: list[str] = []

    def __call__(self, step, system, user, *args, **kwargs):
        self.steps.append(step)
        if step.startswith("поисковые термины"):
            if self.terms_error is not None:
                raise self.terms_error
            return {"terms_en": list(self.terms or [])}
        return dict(self.parse)


def fake_probe(found: dict[str, int], seen: list[str] | None = None):
    """Проверка по индексам без сети: фраза → сколько документов «нашлось»."""
    def probe(term: str) -> dict[str, int]:
        if seen is not None:
            seen.append(term)
        n = found.get(term.lower(), 0)
        return {INDEX_SCIENCE: n} if n else {}
    return probe


def parsed(area: str = "другое", topic_en: str = "energy tech", terms: list | None = None) -> dict:
    return {"area": area, "topic_ru": "энергетика", "topic_en": topic_en,
            "terms_en": terms if terms is not None else ["smart grid technologies"]}


@pytest.mark.parametrize("term", [
    "smart grid technologies",      # хвост рубрики плюс слово направления
    "energy storage solutions",
    "metamaterials applications",   # две части, вторая — обёртка
    "digital transformation",
    "ai powered platforms",         # одни обёртки
    "robotics",                     # одно слово — это отрасль, а не технология
    "a very long phrase about new materials for grids",
])
def test_rubrics_are_recognised(term):
    """Рубрику узнаём до обращения к индексам: в индексе она есть всегда."""
    assert is_rubric(term, ("energy tech", "energy", "grid"))


@pytest.mark.parametrize("term", [
    "grid forming inverter",
    "solid state transformer",
    "virtual power plant aggregation",
    "robot fleet orchestration software",   # обёртка уточняет реальный предмет
    "embedded lending infrastructure",
    "prime editing in mammalian cells",
])
def test_narrow_phrases_survive_the_filter(term):
    """Узкую фразу фильтр не трогает, даже если в ней есть слово-обёртка."""
    assert not is_rubric(term, ("energy tech", "energy", "grid"))


def test_clean_phrase_drops_parentheses_and_quotes():
    """Скобочная расшифровка ломает поиск по точной фразе — убираем её."""
    assert clean_phrase("high-voltage direct current (HVDC) transmission") == \
        "high-voltage direct current transmission"
    assert clean_phrase('  "agentic payments" ') == "agentic payments"


def test_frequent_words_finds_words_of_the_area():
    """Слово, повторяющееся у трети фраз, — слово области, а не технологии."""
    terms = ["energy storage solutions", "energy forecasting models", "grid forming inverter",
             "energy management software", "solid state transformer", "grid fault detection",
             "grid scale battery", "flow battery electrolyte", "wireless power transfer coil"]
    assert set(frequent_words(terms)) == {"energy", "grid"}


def test_verify_terms_keeps_order_and_survives_broken_index():
    """Порядок фраз сохраняется (от него зависит обрезка), отказ индекса — не отказ запроса."""
    def probe(term):
        if term == "вторая":
            raise RuntimeError("индекс не ответил")
        return {INDEX_SCIENCE: 3} if term == "первая" else {}

    out = verify_terms(["первая", "вторая", "третья"], probe)
    assert [r["term"] for r in out] == ["первая", "вторая", "третья"]
    assert [r["hits"] for r in out] == [3, 0, 0]
    assert out[0]["indexes"] == [INDEX_SCIENCE]


class _Science:
    def __init__(self, counts: dict[int, int]):
        self.counts, self.asked = counts, []

    def year_counts(self, term, years):
        self.asked.append(term)
        return {y: self.counts.get(y, 0) for y in years}


class _Market:
    def __init__(self, docs: list[tuple[str, str]]):
        self.docs, self.asked = docs, []

    def search(self, term, limit=10):
        self.asked.append(term)
        return [type("Doc", (), {"title": t, "snippet": sn})() for t, sn in self.docs]


def test_index_hits_asks_market_only_when_science_is_silent():
    """Новостной индекс — второй заход: лишний запрос к агрегатору не нужен."""
    science, market = _Science({2026: 4}), _Market([("Anything", "")])
    hits = index_hits("grid forming inverter", {INDEX_SCIENCE: science, INDEX_MARKET: market})
    assert hits == {INDEX_SCIENCE: 4} and market.asked == []

    science, market = _Science({}), _Market([("Bank launches stablecoin settlement rails", "")])
    hits = index_hits("stablecoin settlement rails", {INDEX_SCIENCE: science, INDEX_MARKET: market})
    assert hits == {INDEX_MARKET: 1} and market.asked == ["stablecoin settlement rails"]


def test_index_hits_needs_the_exact_phrase_in_the_news():
    """Агрегатор игнорирует кавычки: заметку без самой фразы не засчитываем."""
    market = _Market([("Stablecoins arrive", "banks discuss settlement of payments")])
    assert index_hits("stablecoin settlement rails",
                      {INDEX_SCIENCE: _Science({}), INDEX_MARKET: market}) == {}


def test_terms_are_built_for_unknown_area(monkeypatch):
    """Незнакомая область: фразы строятся на лету, подтверждённые идут первыми.

    Проверка по индексам с 20.09.2026 задаёт ПОРЯДОК, а не состав: места,
    оставшиеся после подтверждённых фраз, добираются неподтверждёнными, и
    отчёт о прогоне называет их поимённо. Причина в `ws.llm.parse_query`:
    индексы снимали не выдумки, а рыночные формулировки.
    """
    model = FakeModel(parsed(), terms=[
        {"phrase": "grid forming inverter", "kind": "устройство"},
        {"phrase": "synchrophasor measurement unit", "kind": "устройство"},
        {"phrase": "virtual power plant aggregation", "kind": "архитектура"},
        {"phrase": "solid state transformer", "kind": "устройство"},
        {"phrase": "energy storage solutions", "kind": "класс продукта"},   # рубрика
        {"phrase": "quantum grid teleportation", "kind": "метод"},          # нет в индексах
    ])
    monkeypatch.setattr(LLM, "complete_json", model)
    probe = fake_probe({"grid forming inverter": 111, "synchrophasor measurement unit": 40,
                        "virtual power plant aggregation": 29, "solid state transformer": 1875,
                        "energy storage solutions": 4808})

    data = LLM(api_key="k", folder="f").parse_query("технологии для энергетики", probe=probe)
    report = data["terms_probe"]

    assert data["area"] == "другое" and data["seed_terms_used"] is False
    # Подтверждённые фразы — первыми и в порядке ответа модели.
    assert data["terms_en"][:4] == ["grid forming inverter", "synchrophasor measurement unit",
                                    "virtual power plant aggregation", "solid state transformer"]
    # Рубрику сняли до индексов — искать по ней нечего.
    assert report["сняты как рубрики"] == ["energy storage solutions"]
    assert "energy storage solutions" not in data["terms_en"]
    # Неподтверждённая фраза в поиск идёт, но отчёт этого не скрывает.
    assert report["нет в индексах"] == ["quantum grid teleportation"]
    assert report["в поиске без подтверждения"] == ["quantum grid teleportation"]
    assert data["terms_en"][-1] == "quantum grid teleportation"
    assert report["источник фраз"] == "шаг «поисковые термины»"
    assert {x["фраза"] for x in report["подтверждены"]} == set(data["terms_en"][:4])
    assert "поисковые термины" in model.steps and "разбор запроса" in model.steps


def test_seed_terms_are_a_hint_and_pass_the_same_check(monkeypatch):
    """Шесть известных областей: заготовка — подсказка, её проверяют так же."""
    own = [f"narrow term {i}" for i in range(12)]
    model = FakeModel(parsed(area="Финтех", topic_en="fintech"), terms=own)
    monkeypatch.setattr(LLM, "complete_json", model)
    # Индекс знает все фразы модели и ровно две заготовленные из двенадцати.
    known = {t: 5 for t in own}
    known["agentic payments"] = 169
    known["tokenized deposits"] = 76
    seen: list[str] = []
    probe = fake_probe(known, seen)

    data = LLM(api_key="k", folder="f").parse_query("перспективные решения в финтехе", probe=probe)
    terms = data["terms_en"]

    assert data["area"] == "Финтех" and data["seed_terms_used"] is True
    # Заготовленные фразы действительно проверялись по индексам.
    assert set(SEED_TERMS["Финтех"]) <= set(seen)
    # Подтверждённые заготовки стоят сразу за фразами модели, до неподтверждённых.
    подтверждённые = terms[:len(own) + 2]
    assert подтверждённые[-2:] == ["agentic payments", "tokenized deposits"]
    assert "proof of reserves attestation" not in подтверждённые
    # Фразы модели не вытесняют подсказку целиком.
    assert terms[:LLM_TERMS_WITH_SEEDS] == own[:LLM_TERMS_WITH_SEEDS]
    assert len(terms) <= MAX_TERMS
    # Подсказка ушла и в промпт шага терминов — как образец нужной узости.
    assert data["terms_probe"]["кандидатов"] == len(own) + len(SEED_TERMS["Финтех"])


def test_parse_query_falls_back_to_parse_terms_when_terms_step_fails(monkeypatch):
    """Отказ шага терминов не роняет запрос: остаются термины разбора."""
    model = FakeModel(parsed(terms=["grid forming inverter", "energy storage solutions"]),
                      terms_error=RuntimeError("LLM недоступна"))
    monkeypatch.setattr(LLM, "complete_json", model)
    probe = fake_probe({"grid forming inverter": 111})

    data = LLM(api_key="k", folder="f").parse_query("технологии для энергетики", probe=probe)

    assert data["terms_en"] == ["grid forming inverter"]
    assert data["terms_probe"]["источник фраз"] == "разбор запроса"


def test_parse_query_keeps_model_terms_when_index_confirms_nothing(monkeypatch):
    """Молчит индекс — ищем по непроверенным фразам, но говорим об этом в отчёте."""
    terms = ["grid forming inverter", "synchrophasor measurement unit", "solid state transformer"]
    model = FakeModel(parsed(), terms=terms)
    monkeypatch.setattr(LLM, "complete_json", model)

    data = LLM(api_key="k", folder="f").parse_query("энергетика", probe=fake_probe({}))

    assert data["terms_en"] == terms
    assert "непроверенные" in data["terms_probe"]["статус"]
    assert data["terms_probe"]["нет в индексах"] == terms


def test_rubric_only_answer_is_reported_not_dropped(monkeypatch):
    """Если модель ответила одними рубриками — ищем по ним, но отчёт это говорит."""
    rubrics = ["energy storage solutions", "smart grid technologies",
               "clean energy technologies", "energy management software"]
    monkeypatch.setattr(LLM, "complete_json", FakeModel(parsed(), terms=rubrics))
    probe = fake_probe({t.lower(): 100 for t in rubrics})

    data = LLM(api_key="k", folder="f").parse_query("энергетика", probe=probe)

    assert data["terms_en"] == rubrics
    assert data["terms_probe"]["сняты как рубрики"] == []
    assert "рубрик" in data["terms_probe"]["статус"]


def test_probe_can_be_switched_off(monkeypatch):
    """WS_TERMS_PROBE=0 — офлайн-прогон: к индексам не ходим, фразы берём как есть."""
    terms = [f"narrow term {i}" for i in range(20)]
    monkeypatch.setattr(LLM, "complete_json", FakeModel(parsed(), terms=terms))
    monkeypatch.setenv("WS_TERMS_PROBE", "0")

    data = LLM(api_key="k", folder="f").parse_query("энергетика")

    assert data["terms_en"] == terms[:MAX_TERMS]
    assert data["terms_probe"]["подтверждены"] == []
    assert "выключена" in data["terms_probe"]["статус"]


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


def test_широкие_стартовые_фразы_направления_идут_в_широкий_список():
    """`SEED_TERMS_WIDE` — направление поиска, а не его результат: фразы
    попадают только в широкий список (бесплатные индексы), стоят перед хвостом
    фраз модели и не меняют узкий список `terms_en`."""
    from ws.llm import SEED_TERMS_WIDE, WIDE_TERMS, _key
    assert set(SEED_TERMS_WIDE) == set(SEED_TERMS), "у каждой из шести областей есть широкие фразы"
    for area, phrases in SEED_TERMS_WIDE.items():
        assert 20 <= len(phrases) <= 40, area
        assert len({_key(p) for p in phrases}) == len(phrases), f"{area}: дубли"
        assert all(2 <= len(p.split()) <= 6 for p in phrases), f"{area}: фраза не 2–6 слов"
    assert WIDE_TERMS >= 80, "широкие фразы должны помещаться в список вместе с фразами модели"
