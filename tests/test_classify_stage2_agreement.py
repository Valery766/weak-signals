"""Согласованность `/api/classify` и этапа 2: жюри проверяет имя из ТОП.

Сценарий, ради которого этот файл существует: член жюри берёт название из ТОП
`/api/query`, отправляет его на страницу проверки (`/api/classify`) и сверяет
вероятность. Разойтись эти два ответа могут по двум причинам:

1. **разные модели** — кандидатов этапа 2 классифицирует модель из
   `WS_QUERY_MODEL`, а `/api/classify` раньше всегда брал stage1; теперь оба
   берут одну и ту же `runtime()["model"]`;
2. **разные термины** — этап 2 считает имя кандидата как есть, а `/api/classify`
   с `route=auto` сжимает длинное английское имя через YandexGPT. Это остаётся
   правилом (модель обучена на коротких терминах), но правило названо вслух:
   ответ несёт `stage2_rule`, у затронутой строки стоит `note`, и `route=«термин»`
   воспроизводит число из ТОП точно.

Сети и ключей тесты не требуют: экстрактор подменён, ключа YandexGPT в
окружении нет (conftest), выход в сеть запрещён.
"""

from __future__ import annotations

import types

import pytest

import app as appmod

# Любой ненулевой вектор: важно не значение вероятности, а то, что обе стороны
# считают её одной моделью по одному и тому же термину.
FEATS = {"github_total": 2.0, "arxiv_total": 1.4, "openalex_total": 1.1}


class FakeExtractor:
    """Экстрактор-заглушка: отдаёт заранее заданные признаки и помнит термины."""

    def __init__(self, feats_by_term: dict[str, dict]):
        self.feats_by_term = feats_by_term
        self.terms: list[str] = []

    def extract_many(self, terms, workers=4, progress=None):
        self.terms = list(terms)
        return {t: dict(self.feats_by_term.get(t, {})) for t in terms}


@pytest.fixture
def rt(monkeypatch):
    """runtime() и гарантированное отсутствие ключа YandexGPT.

    Ключи снимает conftest, но путь «описание» подгружает scripts/predict_stage1.py,
    а тот на импорте читает `.env` разработчика — и `LLM()` следующего запроса
    пошёл бы в сеть. Поэтому модуль загружаем заранее, а ключи убираем после него.
    """
    r = appmod.runtime()
    if r.get("model") is None:
        pytest.skip("нет обученной модели: scripts/train_stage1.py")
    appmod._predict_module()
    for var in ("YC_API_KEY", "YC_FOLDER_ID"):
        monkeypatch.delenv(var, raising=False)
    return r


class FakeRequest:
    """Минимальный Request: из него берётся только адрес клиента (лимит частоты)."""

    def __init__(self, ip: str = "203.0.113.11") -> None:
        self.headers = {"x-forwarded-for": ip}
        self.client = types.SimpleNamespace(host=ip)


def _classify(rt, monkeypatch, names, route="auto", feats=None, ip="203.0.113.11"):
    ex = FakeExtractor(feats if feats is not None else {n: FEATS for n in names})
    monkeypatch.setitem(rt, "extractor", ex)
    # Счётчик обращений общий на процесс: чистим, чтобы порядок тестов в файле
    # не решал, дойдёт ли вызов до модели.
    appmod.RATE.pop(f"классификация|{ip}", None)
    return appmod.classify(appmod.ClassifyRequest(names=names, route=route), FakeRequest(ip)), ex


def test_classify_scores_with_the_same_model_as_stage2(rt, monkeypatch):
    """Вероятность считает та же модель, что и кандидатов этапа 2."""
    body, ex = _classify(rt, monkeypatch, ["agentic payments"])
    item = body["items"][0]

    assert ex.terms == ["agentic payments"], "короткое английское имя идёт в признаки как есть"
    assert item["route"] == "термин" and item["query_en"] == "agentic payments"
    assert item["probability"] == pytest.approx(round(rt["model"].predict(FEATS).probability, 4))
    assert item["model_file"] == appmod.MODEL_CARDS[rt["query_model_info"]["key"]]["file"]
    assert body["models"][rt["query_model_info"]["key"]]["used_for_query"] is True
    assert body["threshold"] == pytest.approx(round(float(rt["model"].threshold), 4))


def test_answer_states_the_stage2_rule(rt, monkeypatch):
    """Правило расхождения — часть ответа, а не только документации."""
    body, _ = _classify(rt, monkeypatch, ["agentic payments"])

    assert "route=«термин»" in body["stage2_rule"]
    assert appmod.STAGE2_RULE == body["stage2_rule"] == appmod.model_info()["stage2_rule"]


def test_long_english_name_is_marked_and_reproducible_with_route_term(rt, monkeypatch):
    """Имя из ТОП длиннее четырёх слов: помечаем и даём точный способ повторить."""
    name = "ai powered robotics for scientific lab automation"
    assert appmod.classify_route(name) == "описание"

    auto, _ = _classify(rt, monkeypatch, [name])
    assert auto["items"][0]["route"] == "описание"
    assert auto["items"][0].get("note") == appmod.STAGE2_ITEM_NOTE

    forced, ex = _classify(rt, monkeypatch, [name], route="термин")
    item = forced["items"][0]
    assert ex.terms == [name], "route=«термин» отправляет имя в признаки как есть — как этап 2"
    assert item["query_en"] == name
    assert item["probability"] == pytest.approx(round(rt["model"].predict(FEATS).probability, 4))
    assert item["warning"], "длинное имя всё равно помечено: ряды разрежены, вероятность завышена"


def test_russian_name_has_no_stage2_note(rt, monkeypatch):
    """Русское название этап 2 никогда не увидит — сравнивать не с чем, пометки нет."""
    body, _ = _classify(rt, monkeypatch, ["Агентные платежи"], feats={"agent payments": FEATS})
    item = body["items"][0]

    assert item["route"] == "описание" and "note" not in item
    # Ключа YandexGPT в тестах нет, а русского описания в поиск не отправляем:
    # такая строка честно возвращает ошибку вместо выдуманной вероятности.
    assert "термин не получен" in item.get("error", "")


def test_health_names_an_unavailable_openalex(rt, monkeypatch):
    """Отказ OpenAlex виден на стенде: без него нет ни публикаций, ни препринтов."""
    import json as _json

    from ws.openalex import OpenAlex

    client = OpenAlex(api_key="secret", mailto="t@example.com")
    monkeypatch.setitem(rt["sources"], "openalex", type("S", (), {"client": client})())

    before = _json.loads(appmod.health().body)["источники"]
    assert before["проверено"] and before["openalex"]["доступен"] and "предупреждения" not in before

    client._mark_unavailable("HTTP 429 «Insufficient budget» — исчерпан бюджет ключа")
    after = _json.loads(appmod.health().body)["источники"]
    assert after["openalex"]["доступен"] is False
    assert after["предупреждения"] and "429" in after["предупреждения"][0]


def test_short_candidate_names_of_stage2_route_to_term():
    """Имена кандидатов этапа 2 — короткие английские термины: их путь «термин».

    Сами имена взяты из выдачи ТОП; длинные описательные имена в этом списке
    намеренно нет — они и есть исключение, описанное в stage2_rule.
    """
    for name in ("agentic payments", "robot foundation model", "swarm robotics",
                 "vision language action model", "optical circuit switching"):
        assert appmod.classify_route(name) == "термин", name
