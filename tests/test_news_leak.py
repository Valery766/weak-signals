"""Новостная утечка: модель не должна читать ленту как метку класса.

Лента живая. Между днём, когда посчитаны признаки, и днём, когда жюри
открывает сервис, у технологии может появиться одна заметка — и вердикт от
этого переворачиваться не должен. До 18.09.2026 переворачивался: новости
нашлись у 1 позитива из 100 и у 36 негативов из 156, модель выучила «есть
свежее упоминание — значит, не сигнал», и одно попадание уводило под порог
50 сигналов из 99.

Здесь закреплены четыре правила: новостные признаки не подаются модели;
у каждого исключённого признака есть причина; знак коэффициента не
противоречит смыслу признака; свежий документ не топит сигналы. Сети и
ключей тесты не требуют.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ws.features import (COUNT_SOURCES, FEATURE_RU, FEATURE_SIGN, NOT_IN_MODEL,
                         cross_features, derived, feature_names,
                         simulate_fresh_document)
from ws.model import Stage1Model

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "data" / "model" / "stage1.joblib"
FEATURES_PATH = ROOT / "data" / "features" / "stage1.jsonl"

# Приёмка по задаче: на файле организаторов распознаётся не меньше 95 сигналов
# из 100, и одна свежая новость уводит под порог не больше 10 % из них.
MIN_RECALL_ON_SIGNALS = 0.95
MAX_FRESH_NEWS_LOSS = 0.10

needs_model = pytest.mark.skipif(
    not (MODEL_PATH.exists() and FEATURES_PATH.exists()),
    reason="нет обученной модели или признаков: scripts/compute_features.py и scripts/train_stage1.py")


@pytest.fixture(scope="module")
def model():
    return Stage1Model.load(MODEL_PATH)


@pytest.fixture(scope="module")
def rows():
    with FEATURES_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------
# 1. Состав входа модели
# --------------------------------------------------------------------------


def test_news_features_are_not_model_inputs():
    """Ни один новостной признак не подаётся модели."""
    names = set(feature_names())
    news = [n for n in FEATURE_RU if n.startswith("news_")]
    assert news, "новостные признаки перестали считаться — проверьте features.py"
    assert not [n for n in news if n in names], (
        "новостной признак вернулся на вход модели: лента живая, на чужой машине "
        "она другая, и признак работает как метка класса")


def test_news_series_is_still_computed():
    """Лента остаётся источником: ряд и окна считаются, их читает этап 2."""
    f = derived({"news_total": 1.0, "news_last2": 1.0, "news_growth": 0.7,
                 "news_older_share": 0.0, "news_recent_share": 1.0,
                 "news_first_age": 0.0, "news_active_years": 1.0, "news_slope": 0.5})
    assert f["news_present"] == 1.0
    assert "news" in COUNT_SOURCES


def test_every_excluded_feature_has_a_reason():
    """У каждого исключения — описание и понятная причина, а не «просто убрали»."""
    assert NOT_IN_MODEL, "список исключений пуст"
    for name, why in NOT_IN_MODEL.items():
        assert name in FEATURE_RU, f"{name}: нет русского описания"
        assert why in ("живая лента", "знак против смысла"), f"{name}: непонятная причина «{why}»"
        assert name not in set(feature_names()), f"{name} исключён, но попал на вход модели"


# --------------------------------------------------------------------------
# 2. Знаки коэффициентов
# --------------------------------------------------------------------------


@needs_model
def test_coefficients_do_not_contradict_feature_meaning(model):
    """Свежесть не может понижать вероятность сигнала, а зрелость — повышать."""
    bad = []
    for c in model.coefficients():
        want = FEATURE_SIGN.get(c["feature"])
        if want and c["coef"] * want < 0:
            bad.append(f"{c['feature']} {c['coef']:+.3f} (ожидался "
                       f"{'неотрицательный' if want > 0 else 'неположительный'})")
    assert not bad, ("коэффициенты противоречат смыслу признаков: " + "; ".join(bad)
                     + " — объяснение вердикта будет спорить с методологией")


# --------------------------------------------------------------------------
# 3. Симуляция свежего документа
# --------------------------------------------------------------------------


def test_simulate_fresh_document_marks_the_series_as_fresh():
    """Утилита симуляции делает ровно то, что делает свежая заметка в ленте."""
    empty = {f"{k}_first_age": 10.0 for k in COUNT_SOURCES}
    empty.update(derived(empty))
    after = simulate_fresh_document(empty, source="news", n=1)

    assert after["news_total"] > 0 and after["news_present"] == 1.0
    assert after["news_new"] == 1.0                      # ряд родился в этом году
    assert after["news_recent_share"] == 1.0
    assert after["news_365d"] > 0 and after["news_30d"] > 0
    # Остальные источники не трогаем.
    assert after["openalex_present"] == 0.0


def test_cross_features_match_saved_features(rows):
    """Перекрёстные признаки считаются одной формулой в бою и в симуляции."""
    for row in rows[:50]:
        for name, value in cross_features(row["features"]).items():
            assert value == pytest.approx(row["features"][name], abs=1e-9), (
                f"{row['id']}: {name} посчитан иначе, чем сохранён")


@needs_model
def test_fresh_news_does_not_sink_the_signals(model, rows):
    """Одна свежая новость не должна уводить сигналы под порог."""
    pos = [r for r in rows if int(r["label"]) == 1]
    base = [model.predict(r["features"]).probability for r in pos]
    after = [model.predict(simulate_fresh_document(r["features"])).probability for r in pos]

    above = [b for b in base if b >= model.threshold]
    lost = [r["id"] for r, b, a in zip(pos, base, after)
            if b >= model.threshold > a]
    assert len(lost) / max(len(above), 1) <= MAX_FRESH_NEWS_LOSS, (
        f"свежая новость уводит под порог {len(lost)} сигналов из {len(above)}: {lost[:10]}")


@needs_model
def test_three_fresh_news_and_a_techcrunch_post_do_not_sink_the_signals(model, rows):
    """Тот же запас прочности на трёх заметках и на новости вместе со статьёй TechCrunch."""
    pos = [r for r in rows if int(r["label"]) == 1]
    for title, steps in (("три новости", (("news", 3),)),
                         ("новость и TechCrunch", (("news", 1), ("techcrunch", 1)))):
        lost = 0
        above = 0
        for r in pos:
            b = model.predict(r["features"]).probability
            f = r["features"]
            for src, n in steps:
                f = simulate_fresh_document(f, source=src, n=n)
            if b >= model.threshold:
                above += 1
                lost += int(model.predict(f).probability < model.threshold)
        assert lost / max(above, 1) <= MAX_FRESH_NEWS_LOSS, (
            f"{title}: под порог ушло {lost} сигналов из {above}")


@needs_model
def test_recall_on_organizers_signals(model, rows):
    """Сто сигналов организаторов: модель обязана называть сигналами не меньше 95."""
    pos = [r for r in rows if int(r["label"]) == 1]
    assert len(pos) == 100
    found = sum(1 for r in pos if model.predict(r["features"]).label == 1)
    assert found / len(pos) >= MIN_RECALL_ON_SIGNALS, f"распознано {found} сигналов из {len(pos)}"
