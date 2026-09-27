"""Отказ источника не равен нулевому ряду и не доказывает слабый сигнал."""
import json
from pathlib import Path

import numpy as np
import pytest

from ws.features import COUNT_SOURCES, derived, cross_features
from ws.model import Stage1Model
from ws.stage2 import exclusion_reason

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    return Stage1Model.load(ROOT / "data/model/stage1.joblib")


def training_rows():
    return [json.loads(line) for line in
            (ROOT / "data/features/stage1.jsonl").read_text().splitlines() if line.strip()]


def test_all_complete_training_vectors_keep_exact_probabilities(model):
    for row in training_rows():
        feats = row["features"]
        old_x = [[float(feats.get(k, 0.0)) for k in model.names]]
        expected = model.pipeline.predict_proba(old_x)[0, 1]
        pred = model.predict(feats)
        assert pred.assessed
        assert pred.probability == pytest.approx(expected, abs=1e-14)
        assert pred.label == int(expected >= model.threshold)
        assert pred.data_quality["status"] == "complete"


def test_no_features_means_unassessed_not_a_positive(model):
    pred = model.predict({})
    assert not pred.assessed
    assert pred.label == 0
    assert pred.predictors == []
    assert pred.to_dict()["probability"] is None
    assert pred.to_dict()["label"] is None
    assert pred.data_quality["observed_features"] == 0
    reason = exclusion_reason("candidate", pred, {}, [])
    assert reason.startswith("не проверено:")
    assert "отказ источников" in reason


def test_derived_zeros_after_all_sources_fail_do_not_count_as_observations(model):
    feats = {f"{s}_known": 0.0 for s in COUNT_SOURCES}
    feats.update(derived(feats))
    feats.update(cross_features(feats))
    pred = model.predict(feats)
    assert not pred.assessed
    assert pred.data_quality["status"] == "unavailable"
    assert set(pred.data_quality["unknown_sources"]) == set(COUNT_SOURCES)
    assert pred.to_dict()["probability"] is None


def test_failure_flag_beats_stale_numeric_source_values(model):
    feats = dict(training_rows()[0]["features"])
    feats["openalex_known"] = 0
    feats["bag_openalex_known"] = 0
    pred = model.predict(feats)
    missing = set(pred.data_quality["imputed_features"])
    assert pred.assessed
    assert pred.data_quality["status"] == "partial"
    assert {n for n in model.names if n.startswith("openalex_")} <= missing
    assert "phrase_share_openalex" in missing
    assert "breadth" in missing
    assert not any(p["feature"] in missing for p in pred.predictors)
    means = model.pipeline.named_steps["scale"].mean_
    x = [[means[i] if n in missing else feats[n] for i, n in enumerate(model.names)]]
    assert pred.probability == pytest.approx(model.pipeline.predict_proba(x)[0, 1])


def test_missing_one_value_is_neutral_not_zero(model):
    feats = dict(training_rows()[0]["features"])
    name = model.names[0]
    feats.pop(name)
    pred = model.predict(feats)
    assert pred.assessed
    assert name in pred.data_quality["imputed_features"]
    assert not any(p["feature"] == name for p in pred.predictors)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_are_unknown_not_model_errors(model, bad):
    feats = dict(training_rows()[0]["features"])
    feats[model.names[0]] = bad
    pred = model.predict(feats)
    assert np.isfinite(pred.probability)
    assert model.names[0] in pred.data_quality["imputed_features"]


def test_observed_zero_series_is_still_a_real_observation(model):
    feats = dict(training_rows()[0]["features"])
    for n in model.names:
        feats[n] = 0.0
    pred = model.predict(feats)
    assert pred.assessed
    assert pred.data_quality["status"] == "complete"
    assert pred.probability == pytest.approx(model.pipeline.predict_proba([[0.0] * len(model.names)])[0, 1])
