"""Модель этапа 1: интерпретируемый классификатор «слабый сигнал / нет».

Основная модель — логистическая регрессия на стандартизованных признаках:
вклад признака в решение равен коэффициент × стандартизованное значение,
поэтому объяснение каждого вердикта считается точно, без аппроксимаций.
Рядом обучается градиентный бустинг — как проверка, что линейная модель
не теряет качество; в интерфейсе используется только регрессия.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_RU, feature_names, to_vector

MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "model"


def make_logreg(C: float = 0.15) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=5000)),
    ])


def breadth_weights(X: np.ndarray, y: np.ndarray, names: list[str] | None = None,
                    alpha: float = 0.3) -> np.ndarray:
    """Веса примеров, разрывающие связь «широта присутствия ↔ метка».

    В датасете positives — длинные описательные названия («Robot app stores:
    skill and motion marketplaces»), negatives — короткие канонические
    («Kubernetes»). Длина поискового запроса задаёт объём и широту находок
    (corr(длина, breadth) = −0,57), а широта почти линейно предсказывает метку
    (corr(breadth, label) = −0,53). Модель выучивает длину запроса вместо
    стадии зрелости и хоронит любой реальный термин, который нашёлся везде.

    Лечение — взвешивание по корзинам `breadth` (1, 2–4, 5–6, 7+): внутри
    каждой корзины оба класса получают равный суммарный вес. `alpha` задаёт
    силу выравнивания: 0 — как было, 1 — полное. На кросс-валидации и
    leave-one-area-out 0,3 оказалось лучшей точкой.
    """
    names = names or feature_names()
    col = names.index("breadth")
    buckets = np.digitize(X[:, col], [2.5, 4.5, 6.5])
    w = np.ones(len(y), dtype=float)
    if alpha <= 0:
        return w
    for b in np.unique(buckets):
        for lab in (0, 1):
            m = (buckets == b) & (y == lab)
            if m.sum():
                w[m] = (1.0 / m.sum()) ** alpha
    return w * len(y) / w.sum()


def make_gbm() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(n_estimators=300, max_depth=2, learning_rate=0.05,
                                      subsample=0.8, random_state=0)


@dataclass
class Prediction:
    probability: float
    label: int
    predictors: list[dict]      # [{feature, ru, value, contribution}], по убыванию |вклада|

    def to_dict(self) -> dict:
        return {"probability": round(self.probability, 4), "label": self.label,
                "predictors": self.predictors}


class Stage1Model:
    """Обученная модель с объяснениями."""

    def __init__(self, pipeline: Pipeline, threshold: float = 0.5, names: list[str] | None = None):
        self.pipeline = pipeline
        self.threshold = threshold
        self.names = names or feature_names()

    # --- сохранение ---------------------------------------------------------
    def save(self, path: Path = MODEL_DIR / "stage1.joblib") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "threshold": self.threshold, "names": self.names}, path)

    @classmethod
    def load(cls, path: Path = MODEL_DIR / "stage1.joblib") -> "Stage1Model":
        d = joblib.load(path)
        return cls(d["pipeline"], d["threshold"], d["names"])

    # --- инференс -----------------------------------------------------------
    def predict(self, feats: dict[str, float], top: int = 8) -> Prediction:
        x = np.array([[float(feats.get(k, 0.0)) for k in self.names]])
        p = float(self.pipeline.predict_proba(x)[0, 1])
        scaler: StandardScaler = self.pipeline.named_steps["scale"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        z = (x[0] - scaler.mean_) / scaler.scale_
        contrib = clf.coef_[0] * z
        order = np.argsort(-np.abs(contrib))[:top]
        predictors = [{
            "feature": self.names[i],
            "ru": FEATURE_RU.get(self.names[i], self.names[i]),
            "value": round(float(x[0][i]), 3),
            "contribution": round(float(contrib[i]), 3),
        } for i in order if abs(contrib[i]) > 1e-6]
        return Prediction(probability=p, label=int(p >= self.threshold), predictors=predictors)

    def coefficients(self) -> list[dict]:
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        rows = [{"feature": n, "ru": FEATURE_RU.get(n, n), "coef": round(float(c), 4)}
                for n, c in zip(self.names, clf.coef_[0])]
        return sorted(rows, key=lambda r: -abs(r["coef"]))


def load_matrix(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    """Матрица признаков из data/features/stage1.jsonl."""
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    X = np.array([to_vector(r["features"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    areas = [r["area"] for r in rows]
    return X, y, areas, rows
