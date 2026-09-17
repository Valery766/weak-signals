"""Рабочая модель и альтернатива: что лежит в файлах и чем считается этап 2.

17.09.2026 обе стадии переведены на одну модель `data/model/stage1.joblib`:
оба этапа получают на вход короткие английские термины, которые выписывает
LLM, поэтому и классификатор у них один. `data/model/stage2.joblib` (вариант
expert) оставлен как альтернатива для сравнения. Тесты закрывают то, что
легко сломать молча: подмену файла модели, маршрут `/api/classify` и выбор
модели для кандидатов этапа 2. Сети и ключей не требуют.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ws.model import FINGERPRINTS, MODEL_CARDS, NESTED_ACCURACY, Stage1Model

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "model"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "stage1.joblib").exists() or not (MODEL_DIR / "stage2.joblib").exists(),
    reason="нет обученных моделей: scripts/train_stage1.py",
)


@pytest.mark.parametrize("key", ["stage1", "stage2"])
def test_model_file_holds_declared_variant(key):
    """В файле лежит именно тот вариант терминов, метрики которого показывает API.

    Отпечаток коэффициентов сверяется со списком обученных вариантов. Если
    кто-то положит в stage1.joblib старую модель, /api/model честно скажет
    «отпечаток не совпал», а этот тест покраснеет заранее.
    """
    card = MODEL_CARDS[key]
    model = Stage1Model.load(ROOT / card["file"])
    assert FINGERPRINTS.get(model.fingerprint()) == card["variant"]
    assert card["variant"] in NESTED_ACCURACY


def test_fingerprint_changes_with_threshold():
    """Отпечаток обязан реагировать на любую подмену модели, включая порог."""
    model = Stage1Model.load(MODEL_DIR / "stage1.joblib")
    before = model.fingerprint()
    model.threshold = float(model.threshold) + 0.01
    assert model.fingerprint() != before
    other = Stage1Model.load(MODEL_DIR / "stage2.joblib")
    assert other.fingerprint() != before


@pytest.mark.parametrize("key", ["stage1", "stage2"])
def test_metrics_file_matches_model(key):
    """Метрики лежат рядом с моделью и посчитаны на её же признаках и пороге."""
    met = json.loads((MODEL_DIR / f"{key}-metrics.json").read_text())
    model = Stage1Model.load(ROOT / MODEL_CARDS[key]["file"])
    assert met["features"].endswith(Path(MODEL_CARDS[key]["features"]).name)
    assert met["threshold"] == pytest.approx(float(model.threshold), abs=1e-9)
    assert met["n_features"] == len(model.names)


def test_cards_describe_roles():
    """Паспорта обязаны честно называть рабочую модель и альтернативу."""
    assert MODEL_CARDS["stage1"]["role"].startswith("рабочая")
    assert MODEL_CARDS["stage2"]["role"].startswith("альтернатива")
    assert "stage1.joblib" in MODEL_CARDS["stage1"]["file"]


# --------------------------------------------------------------------------
# Маршрут /api/classify: путь решает, откуда взять термин, а не какую модель
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, route", [
    ("Агентные платежи: ИИ-агенты платят за API", "описание"),
    ("Квантово-инспирированное сжатие моделей", "описание"),
    ("agentic payments", "термин"),
    ("vision language action model", "термин"),
    ("robot foundation model", "термин"),
    ("Robot app stores: skill and motion marketplaces", "описание"),   # двоеточие
    ("ai powered robotics for scientific lab automation", "описание"),  # больше четырёх слов
    ("anti money laundering (aml) frameworks", "описание"),            # скобки
])
def test_classify_route(name, route):
    import app as appmod

    assert appmod.classify_route(name) == route


def test_classify_route_aliases_kept():
    """Прежние имена путей (stage1/stage2) остаются понятными вызывающему коду."""
    import app as appmod

    assert appmod.ROUTE_ALIASES["stage1"] == "описание"
    assert appmod.ROUTE_ALIASES["stage2"] == "термин"


def test_query_model_is_working_model_by_default():
    """Кандидатов этапа 2 классифицирует рабочая модель, а не альтернатива."""
    import app as appmod

    assert appmod.QUERY_MODEL_KEY == "stage1"
    rt = appmod.runtime()
    info = rt["query_model_info"]
    assert info["key"] == "stage1" and not info.get("fallback")
    assert rt["model"] is rt["models"]["stage1"]


def test_api_model_shows_both_models_and_query_model():
    # Эндпоинты зовём функциями: TestClient ходит через httpx, а он в тестах
    # закрыт запретом сети (conftest.no_network).
    import app as appmod

    body = appmod.model_info()
    assert body["query_model"] == "stage1"
    for key in ("stage1", "stage2"):
        card = body["models"][key]
        assert card["загружена"] and card["metrics"]["вариант_подтверждён"]
        assert card["metrics"]["вложенная_точность"] is not None
        assert card["actual_variant"] == MODEL_CARDS[key]["variant"]
    assert not [w for w in body["warnings"] if "отпечаток" in w]


def test_api_health_names_working_model():
    import json as _json

    import app as appmod

    body = _json.loads(appmod.health().body)["модель"]
    assert body["для_запросов"] == "stage1"
    assert body["этап1"]["роль"].startswith("рабочая")
    assert body["этап2"]["роль"].startswith("альтернатива")
