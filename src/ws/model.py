"""Модель этапа 1: интерпретируемый классификатор «слабый сигнал / нет».

Основная модель — логистическая регрессия на стандартизованных признаках:
вклад признака в решение равен коэффициент × стандартизованное значение,
поэтому объяснение каждого вердикта считается точно, без аппроксимаций.
Рядом обучается градиентный бустинг — как проверка, что линейная модель
не теряет качество; в интерфейсе используется только регрессия.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import COUNT_SOURCES, FEATURE_RU, feature_names, to_vector

MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "model"
FEATURES_DIR = MODEL_DIR.parent / "features"

# Рабочая модель одна — stage1.joblib: оба этапа получают на вход термины
# одного стиля (короткое английское название, которое выписала LLM), поэтому
# и модель у них одна (docs/methodology.md, §4):
#   этап 1 — проверка организаторов: русское описание → YandexGPT
#            (промпт v3) → короткий термин → признаки → модель;
#   этап 2 — свободный запрос: LLM выписывает из документов короткие
#            английские названия кандидатов → признаки → та же модель.
# stage2.joblib — вариант expert (ручные канонические термины). 17.09.2026
# он был моделью этапа 2; сравнение на одних кандидатах и признаках показало,
# что stage1 не хуже (см. checks у карточки), поэтому файл оставлен только
# как воспроизводимая альтернатива: WS_QUERY_MODEL=stage2 или
# scripts/demo_query.py --model data/model/stage2.joblib.
STAGE1_MODEL_PATH = MODEL_DIR / "stage1.joblib"
STAGE2_MODEL_PATH = MODEL_DIR / "stage2.joblib"
STAGE1_FEATURES_PATH = FEATURES_DIR / "stage1.jsonl"
STAGE2_FEATURES_PATH = FEATURES_DIR / "stage2.jsonl"

# Паспорта моделей для /api/model, /api/health, model_log и отчётов.
# variant — какой из вариантов переобучения 17.09.2026 должен лежать в файле;
# проверяется отпечатком коэффициентов (FINGERPRINTS ниже), метрики берутся
# из data/model/stage1-metrics.json и stage2-metrics.json, вложенная точность —
# из NESTED_ACCURACY. checks — проверки из отчётов 17.09.2026, которые нельзя
# пересчитать без сети.
MODEL_CARDS = {
    "stage1": {
        "key": "stage1",
        "name": "LogReg stage1 (короткие англ. термины LLM, промпт v3)",
        "file": "data/model/stage1.joblib",
        "features": "data/features/stage1.jsonl",
        "variant": "inference_v3",
        "role": "рабочая: оба этапа",
        "terms_style": "короткие английские термины, которые выписывает LLM: на обучении — YandexGPT "
                       "из русского описания по промпту data/model/translate_prompt.txt (паре к этой "
                       "модели; копия — data/model/checks/translate_prompt_v3.txt), на этапе 2 — имена "
                       "кандидатов, извлечённые из документов",
        "used_for": "этап 1 (проверка организаторов scripts/predict_stage1.py, /api/classify) и "
                    "этап 2 (/api/query, scripts/demo_query.py)",
        "report": "docs/model-report.md",
        "train_cmd": ".venv/bin/python scripts/train_stage1.py",
        "live_terms": "10 из 10",
        "checks": {
            "recall_на_100_сигналах_организаторов": 0.96,
            "доля_ложных_сигналов_на_156_негативах": 0.147,
            "устойчивость_к_свежей_новости": "0 сигналов из 96 уходит под порог; до 18.09.2026 — "
                                             "50 из 99 (новостные признаки работали как метка класса, "
                                             "docs/model-report.md, «Устойчивость к свежей новости»)",
            "этап2_против_stage2": "на одних кандидатах и признаках (прогоны 17.09.2026): AUC «ранние "
                                   "против общих и зрелых» 0,858 и 0,893 против 0,796 и 0,750 у stage2; "
                                   "состав ТОП при равной длине совпадает",
            "источник": "docs/notes/2026-09-17-terms-retrain.md, §3.2 (inference_v3 · prompt3); "
                        "docs/notes/2026-09-17-dual-model-final.md",
            "оговорка": "пара «модель + промпт v3» хрупкая: с прежним промптом доля ложных сигналов 0,41",
        },
    },
    "stage2": {
        "key": "stage2",
        "name": "LogReg stage2 (ручные канонические термины, вариант expert)",
        "file": "data/model/stage2.joblib",
        "features": "data/features/stage2.jsonl",
        "variant": "expert",
        "role": "альтернатива: по умолчанию не используется",
        "terms_style": "короткие канонические английские термины 2–4 слова, выписанные вручную по "
                       "единым правилам для обоих классов (data/dataset/terms_expert.json)",
        "used_for": "воспроизведение сравнения моделей: WS_QUERY_MODEL=stage2 или "
                    "scripts/demo_query.py --model data/model/stage2.joblib",
        "report": "data/model/stage2-report.md",
        "train_cmd": ".venv/bin/python scripts/train_stage1.py --features data/features/stage2.jsonl "
                     "--model-out data/model/stage2.joblib --report-out data/model/stage2-report.md "
                     "--metrics-out data/model/stage2-metrics.json",
        "live_terms": "10 из 10",
        "checks": {
            "живые_термины": "agentic payments 0,93, vision language action model 0,79; "
                             "federated learning 0,001, blockchain 0,003",
            "почему_не_рабочая": "на одних кандидатах и признаках хуже разделяет ранние сигналы и "
                                 "общие понятия (AUC 0,485 и 0,250 против 0,606 и 0,625 у stage1), "
                                 "сводная AUC «ранние против общих и зрелых» ниже в обоих направлениях",
            "знаки_коэффициентов": "5 признаков берут знак против смысла (epo_older_share, mean_fall, "
                                   "techcrunch_recent_share, epo_new, yc_recent_share); у рабочей "
                                   "модели нарушений нет — см. data/model/stage2-metrics.json",
            "источник": "docs/notes/2026-09-17-stage2-model.md (прогоны), "
                        "docs/notes/2026-09-17-dual-model-final.md (решение)",
            "оговорка": "через перевод русских описаний YandexGPT непригодна: с прежним промптом "
                        "доля ложных сигналов 0,48 — длинные термины дают пустые ряды",
        },
    },
}

# Точность при вложенном подборе порога (порог выбирается внутри каждого
# внешнего фолда CV, а не на тех же out-of-fold вероятностях) — замер
# проверяющего методологии 17.09.2026 по вариантам терминов. Точность из
# *-metrics.json («cv_at_threshold») этим способом не считалась и завышена.
NESTED_ACCURACY = {
    "current": 0.824,
    "inference": 0.827,
    "inference_v3": 0.819,
    "expert": 0.841,
}

# Отпечатки обученных вариантов (Stage1Model.fingerprint). По ним /api/model и
# /api/health отвечают, какой вариант реально лежит в файле модели, не храня
# рядом вторую копию joblib. Отпечатки вариантов current и inference оставлены,
# чтобы старая модель, случайно вернувшаяся в файл, была названа по имени.
FINGERPRINTS = {
    "b182fd040c027688": "inference_v3",   # data/model/stage1.joblib, порог 0,38 (71 признак, с 18.09.2026)
    "02ee5f6d1fbc191f": "expert",         # data/model/stage2.joblib, порог 0,36 (71 признак, с 18.09.2026)
    "a6bf9066d8d695a7": "inference_v3",   # та же пара терминов, но со 107 признаками (до 18.09.2026)
    "9f2216aa945bf681": "expert",         # то же, порог 0,36
    "53bd3e5a6a83c414": "current",        # ручные query_en, порог 0,51 (до 17.09.2026)
    "0a05e96d2acd6343": "inference",      # термины по прежнему промпту, порог 0,59
}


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
    assessed: bool = True
    data_quality: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"probability": round(self.probability, 4) if self.assessed else None,
                "label": self.label if self.assessed else None,
                "predictors": self.predictors, "assessed": self.assessed,
                "data_quality": self.data_quality}


def unavailable_features(feats: dict[str, float], names: list[str]) -> set[str]:
    """Неизвестное значение — не ноль. Исключаем и зависимые агрегаты.

    Старые полные векторы без *_known остаются совместимыми. Даже если
    повреждённый кэш содержит нули вместе с *_known=0, отметка отказа важнее.
    """
    missing = {n for n in names if n not in feats or not np.isfinite(feats[n])}
    failed = {s for s in COUNT_SOURCES if feats.get(f"{s}_known", 1) < 1}
    for source in COUNT_SOURCES:
        bag_failed = feats.get(f"bag_{source}_known", 1) < 1
        if source in failed:
            missing.update(n for n in names if n.startswith(f"{source}_"))
        if source in failed or bag_failed:
            missing.update(n for n in names if n.startswith(f"phrase_share_{source}"))
        if bag_failed:
            missing.update(n for n in names if n.startswith(f"bag_{source}_"))
    # Средние/доли по доступным источникам не равны агрегатам полного
    # обучающего вектора. Не используем их как будто все источники ответили.
    source_prefixes = tuple(f"{s}_" for s in COUNT_SOURCES)
    if failed:
        missing.update(n for n in names if not n.startswith(source_prefixes)
                       and not n.startswith(("bag_", "phrase_share_", "wiki_")))
    return missing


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
        scaler: StandardScaler = self.pipeline.named_steps["scale"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        missing = unavailable_features(feats, self.names)
        # Среднее обучения даёт ровно нулевой вклад после стандартизации.
        # Это нейтральная подстановка, НЕ доказательство отсутствия технологии.
        x = np.array([[float(scaler.mean_[i]) if k in missing else float(feats[k])
                       for i, k in enumerate(self.names)]])
        p = float(self.pipeline.predict_proba(x)[0, 1])
        observed = [k for k in self.names if k not in missing]
        source_names = tuple(f"{s}_" for s in COUNT_SOURCES)
        has_source_inputs = any(k.startswith(source_names) for k in self.names)
        assessed = bool(observed) and (not has_source_inputs or
                                      any(k.startswith(source_names) for k in observed))
        quality = {
            "status": "unavailable" if not assessed else "partial" if missing else "complete",
            "observed_features": len(observed), "total_features": len(self.names),
            "imputed_features": sorted(missing),
            "unknown_sources": [s for s in COUNT_SOURCES if feats.get(f"{s}_known", 1) < 1],
            "imputation": "среднее обучения; нулевой вклад неизвестных признаков" if missing else None,
        }
        z = (x[0] - scaler.mean_) / scaler.scale_
        contrib = clf.coef_[0] * z
        order = np.argsort(-np.abs(contrib))[:top]
        predictors = [{
            "feature": self.names[i],
            "ru": FEATURE_RU.get(self.names[i], self.names[i]),
            "value": round(float(x[0][i]), 3),
            "contribution": round(float(contrib[i]), 3),
        } for i in order if abs(contrib[i]) > 1e-6]
        return Prediction(probability=p, label=int(assessed and p >= self.threshold),
                          predictors=predictors if assessed else [], assessed=assessed,
                          data_quality=quality)

    def coefficients(self) -> list[dict]:
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        rows = [{"feature": n, "ru": FEATURE_RU.get(n, n), "coef": round(float(c), 4)}
                for n, c in zip(self.names, clf.coef_[0])]
        return sorted(rows, key=lambda r: -abs(r["coef"]))

    def fingerprint(self) -> str:
        """Отпечаток обученной модели: порог, коэффициенты, сдвиг и среднее
        стандартизации, округлённые до 6 знаков. По нему /api/model и
        /api/health проверяют, что в файле лежит та самая модель, метрики
        которой показаны (FINGERPRINTS), — без второй копии файла рядом."""
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        scaler: StandardScaler = self.pipeline.named_steps["scale"]
        payload = json.dumps({
            "threshold": round(float(self.threshold), 6),
            "names": list(self.names),
            "coef": [round(float(c), 6) for c in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 6),
            "mean": [round(float(m), 6) for m in scaler.mean_],
        }, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_matrix(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    """Матрица признаков из data/features/stage1.jsonl."""
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    X = np.array([to_vector(r["features"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    areas = [r["area"] for r in rows]
    return X, y, areas, rows
