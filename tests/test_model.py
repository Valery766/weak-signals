"""Модель этапа 1: загрузка, вероятности, объяснения и порядок признаков.

Проверяется контракт, на котором держатся оба этапа: файл модели в
репозитории обучен ровно на том наборе признаков, который сегодня считает
`features.py`, вероятность лежит в [0; 1], объяснение непустое, а вектор
признаков собирается в стабильном порядке. Расхождение здесь означает, что
модель надо переобучить (`scripts/train_stage1.py`), — именно это и должен
ловить CI, пока никто не запустил живой запрос.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ws.features import COUNT_SOURCES, derived, feature_names, to_vector
from ws.model import Stage1Model, load_matrix

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "data" / "model" / "stage1.joblib"
FEATURES_PATH = ROOT / "data" / "features" / "stage1.jsonl"

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and FEATURES_PATH.exists()),
    reason="нет обученной модели или признаков: scripts/compute_features.py и scripts/train_stage1.py",
)


@pytest.fixture(scope="module")
def model():
    return Stage1Model.load(MODEL_PATH)


@pytest.fixture(scope="module")
def sample_rows():
    """Первые строки обучающих признаков — реальные векторы, а не синтетика."""
    with FEATURES_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()][:5]


# --------------------------------------------------------------------------
# 1. Модель и набор признаков
# --------------------------------------------------------------------------


def test_model_is_trained_on_current_feature_set(model):
    assert model.names == feature_names(), (
        "модель обучена на другом наборе признаков — переобучите: scripts/train_stage1.py")
    assert 0.0 < model.threshold < 1.0


def test_feature_matrix_matches_model(model):
    X, y, areas, rows = load_matrix(FEATURES_PATH)
    assert X.shape[0] == len(y) == len(areas) == len(rows)
    assert X.shape[1] == len(model.names)
    assert set(y.tolist()) == {0, 1}


# --------------------------------------------------------------------------
# 2. Вероятность и объяснение
# --------------------------------------------------------------------------


def test_predict_returns_probability_and_predictors(model, sample_rows):
    for row in sample_rows:
        pred = model.predict(row["features"])

        assert 0.0 <= pred.probability <= 1.0
        assert pred.label == int(pred.probability >= model.threshold)
        assert pred.predictors, f"нет объяснения для {row['name_en']!r}"
        for p in pred.predictors:
            assert set(p) == {"feature", "ru", "value", "contribution"}
            assert p["feature"] in model.names
            assert p["ru"]
        # Предикторы отсортированы по модулю вклада — интерфейс показывает главные.
        weights = [abs(p["contribution"]) for p in pred.predictors]
        assert weights == sorted(weights, reverse=True)


def test_predict_is_deterministic_and_tolerates_gaps(model, sample_rows):
    """Тот же вход — та же вероятность; пропущенный признак = 0, а не падение."""
    feats = dict(sample_rows[0]["features"])
    assert model.predict(feats).probability == model.predict(feats).probability

    feats.pop(model.names[0], None)
    assert 0.0 <= model.predict(feats).probability <= 1.0
    assert 0.0 <= model.predict({}).probability <= 1.0


def test_coefficients_are_readable(model):
    """Интерпретируемость по ТЗ: у каждого признака свой коэффициент с описанием."""
    coefs = model.coefficients()
    assert len(coefs) == len(model.names)
    assert all(c["ru"] for c in coefs)
    weights = [abs(c["coef"]) for c in coefs]
    assert weights == sorted(weights, reverse=True)


# --------------------------------------------------------------------------
# 3. Вектор признаков: порядок обязан быть стабильным
# --------------------------------------------------------------------------


def test_to_vector_order_is_stable():
    names = feature_names()
    assert len(names) == len(set(names)), "имена признаков не должны повторяться"
    assert to_vector({}) == [0.0] * len(names)          # нет значения — ноль, не ошибка

    feats = {name: float(i) for i, name in enumerate(names)}
    assert to_vector(feats) == [float(i) for i in range(len(names))]
    # Лишние ключи в словаре признаков (сырые ряды для этапа 2) в вектор не попадают.
    assert to_vector({**feats, "openalex_growth": 42.0}) == to_vector(feats)


def test_derived_marks_presence_of_sources():
    """Пустой ряд и ряд с данными должны различаться явным признаком присутствия."""
    empty = derived({})
    assert all(empty[f"{k}_present"] == 0.0 for k in COUNT_SOURCES)
    assert empty["total_volume"] == 0.0

    one = derived({"openalex_total": 2.0, "openalex_last2": 1.5, "openalex_growth": 0.8,
                   "openalex_older_share": 0.1, "openalex_recent_share": 0.7,
                   "openalex_first_age": 2.0, "openalex_active_years": 3.0, "openalex_slope": 0.4})
    assert one["openalex_present"] == 1.0
    assert one["arxiv_present"] == 0.0
    assert one["total_volume"] == pytest.approx(2.0)
    assert one["n_new_sources"] == 1.0                   # первое упоминание не старше 2 лет
