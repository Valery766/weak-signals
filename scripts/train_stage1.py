"""Обучение и оценка модели этапа 1; отчёт Precision / Recall / F1.

Запуск из корня проекта:
    .venv/bin/python scripts/train_stage1.py [--features data/features/stage2.jsonl]
                                             [--model-out data/model/stage2.joblib]
                                             [--report-out путь.md] [--metrics-out путь.json]

Без аргументов: data/features/stage1.jsonl → data/model/stage1.joblib,
docs/model-report.md и data/model/stage1-metrics.json. С 17.09.2026 признаки
посчитаны по терминам варианта inference_v3: YandexGPT строит их из названия
по промпту data/model/translate_prompt.txt — так же, как scripts/predict_stage1.py
на проверке организаторов. Аргументы нужны, чтобы обучить другой вариант
поисковых терминов тем же кодом (те же признаки, регуляризация, выравнивание
и правило порога), не трогая рабочие файлы: так обучена альтернатива
data/model/stage2.joblib (вариант expert, ручные канонические термины).

Читает data/features/stage1.jsonl (см. compute_features.py), делает:
  1. стратифицированную 5-кратную кросс-валидацию (повтор 3 раза) для
     логистической регрессии и градиентного бустинга;
  2. leave-one-area-out — устойчивость к смене предметной области;
  3. абляции групп признаков и подбор силы выравнивания по широте;
  4. подбор порога по F1 на out-of-fold вероятностях при recall ≥ 0,85;
  5. честную оценку с вложенным подбором порога: во внешнем фолде порог
     выбирается тем же правилом по внутренней 5-кратной CV только на
     обучающей части (3 сида), для 5-кратной CV и leave-one-area-out;
     метрики CV с порогом из п. 4 завышены — порог подобран на тех же OOF;
  6. обучение финальной модели на всех данных, сохранение в data/model/;
  7. отчёт docs/model-report.md с метриками, абляциями и коэффициентами.

Порог требует recall ≥ 0,85: скрытая выборка методологов — это их 100 слабых
сигналов, и каждый пропущенный сигнал бьёт по точности напрямую.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ws.features import BAG_SOURCES, COUNT_SOURCES, FEATURE_RU  # noqa: E402
from ws.model import (Stage1Model, breadth_weights, load_matrix,  # noqa: E402
                      make_gbm, make_logreg)

FEATURES = ROOT / "data" / "features" / "stage1.jsonl"
REPORT = ROOT / "docs" / "model-report.md"

C_LOGREG = 0.15          # подобрано по CV+LOAO, см. таблицу «регуляризация»
WEIGHT_ALPHA = 0.3       # сила выравнивания по широте присутствия
MIN_RECALL = 0.85        # ограничение снизу на recall при подборе порога

NESTED_SEEDS = (42, 7, 2026)  # сиды внешнего и внутреннего разбиений вложенной оценки
INNER_SPLITS = 5                # внутренняя CV для подбора порога на обучающей части

# Предыдущая основная модель (вариант current): те же 107 признаков, код и
# правило порога, но ряды считались по ручным query_en — длинным описаниям
# у позитивов и коротким каноническим терминам у негативов. Её файлы удалены
# 17.09.2026 вместе с остальными вариантами; числа ниже — из её метрик того дня
# (CV и LOAO) и вложенной оценки этим же скриптом. Как пересчитать: термины
# лежат в поле query_en_v1 датасета, порядок — docs/agent-reports/
# 2026-09-17-terms-retrain.md.
BASELINE = {
    "name": "ручные query_en (current)",
    "cv": {"accuracy": 0.844, "precision": 0.746, "recall": 0.910, "f1": 0.820, "roc_auc": 0.903},
    "loao": {"accuracy": 0.813, "recall": 0.871, "roc_auc": 0.896, "min_accuracy": 0.698},
    "threshold": 0.51,
    "nested_cv": {"accuracy": 0.828, "precision": 0.743, "recall": 0.857, "f1": 0.796},
    "nested_loao_accuracy": 0.813,
}

# Ручная проверка на живых терминах (не из датасета). Признаки считаются по сети
# скриптом `predict_stage1.py --no-evidence`, поэтому результат зафиксирован здесь.
# Названий нет в словаре терминов: термин строит YandexGPT Pro — старым промптом
# (data/model/checks/translate_prompt_v1.txt) для модели current и промптом
# v3 (data/model/translate_prompt.txt) для текущей модели. Прогон 17.09.2026,
# data/model/checks/current_live.csv и inference_v3__prompt_v3_live.csv.
LIVE_CHECK = [
    # (название, ожидание, термин старым промптом, P current, термин промптом v3, P текущей модели)
    ("agentic payments", 1, "agentic payments", 0.002, "agentic payments", 0.972),
    ("co-packaged optics", 1, "co-packaged optics", 0.611, "co-packaged optics", 0.447),
    ("stablecoin settlement rails", 1, "stablecoin settlement", 0.263, "stablecoin settlement", 0.833),
    ("know your agent", 1, "know your agent", 0.481, "know your agent", 0.937),
    ("vision language action model", 1, "vision language model", 0.002, "vision language model", 0.997),
    ("machine unlearning", 1, "machine unlearning", 0.137, "machine unlearning", 0.677),
    ("federated learning", 0, "federated learning", 0.000, "federated learning", 0.509),
    ("blockchain", 0, "blockchain technology", 0.000, "blockchain", 0.000),
    ("robotic process automation", 0, "robotic process automation", 0.000, "robotic process automation", 0.192),
    ("open banking", 0, "open banking", 0.000, "open banking", 0.011),
]
LIVE_THRESHOLDS = {"current": 0.51, "now": 0.48}

# Проверка рабочей модели на самих данных организаторов: её нельзя пересчитать
# внутри этого скрипта (нужны сеть и их xlsx), поэтому числа записаны как
# константы с командой, которая их воспроизводит. Замер 17.09.2026, тёплый кэш,
# термины на 100 % из словаря data/dataset/query_terms.json, вызовов LLM 0.
ORGANIZERS_CHECK = {
    "команда": ".venv/bin/python scripts/predict_stage1.py <xlsx организаторов>",
    "сигналов": 100, "распознано": 99,
    "пропуск": "«ИИ-компиляторы и автоматическая оптимизация инференса…» (AI compilers), P = 0.239",
    "негативов": 156, "ложных_сигналов": 13,
    "стадия_совпала": 23, "тренд_совпал": 64, "балл_совпал": 25, "mae_балла": 0.97,
}

# Вторая модель в репозитории — альтернатива, обученная тем же кодом на ручных
# канонических терминах (вариант expert). Числа сравнения — из прогонов этапа 2
# на одних и тех же кандидатах и признаках (docs/agent-reports/
# 2026-09-17-dual-model-final.md); пересчитать их здесь нельзя: нужны сеть и LLM.
ALTERNATIVE = {
    "файл": "data/model/stage2.joblib", "вариант": "expert", "порог": 0.36,
    "вложенная_точность": 0.844, "живые_термины": "10 из 10",
    "auc_ранние_против_общих_и_зрелых": "0.796 / 0.750 (финтех / робототехника) против 0.858 / 0.893 "
                                        "у рабочей модели",
}

# Производные признаки, появившиеся в новой версии: группы для абляции.
GROUPS = {
    "присутствие источников": [f"{k}_present" for k in COUNT_SOURCES],
    "новизна источников": [f"{k}_new" for k in COUNT_SOURCES],
    "рождение против разогрева": ["birth_growth", "hype_growth", "born_share", "n_born_sources",
                                  "new_source_share", "n_new_sources"],
    "насыщенные рост и падение": ["mean_fall", "rise_index", "fall_index"]
                                 + [f"{k}_slope_sat" for k in COUNT_SOURCES],
    "взвешенная по объёму зрелость": ["w_older_share", "w_recent_share", "w_first_age",
                                      "max_first_age", "mean_active_years"],
    "зрелость по Википедии": ["wiki_maturity"],
    "венчурная плотность": ["venture_density"],
    "контекст И-объёма": [f"bag_{k}_{s}" for k in BAG_SOURCES for s in ("volume", "last2", "recent_share")]
                         + [f"phrase_share_{k}" for k in BAG_SOURCES],
}

# Признаки, появившиеся в новой версии представления (для раздела отчёта).
NEW_FEATURES = ([f"bag_{k}_{s}" for k in BAG_SOURCES for s in ("volume", "last2", "recent_share")]
                + [f"phrase_share_{k}" for k in BAG_SOURCES]
                + [f"{k}_present" for k in COUNT_SOURCES] + [f"{k}_new" for k in COUNT_SOURCES]
                + [f"{k}_slope_sat" for k in COUNT_SOURCES]
                + ["mean_fall", "rise_index", "fall_index", "birth_growth", "hype_growth",
                   "born_share", "n_born_sources", "new_source_share", "n_new_sources",
                   "max_first_age", "w_first_age", "w_older_share", "w_recent_share",
                   "wiki_maturity", "venture_density"])


def metrics(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
    }


def cv_oof(make, X, y, w=None, n_splits=5, n_repeats=3, seed=42) -> np.ndarray:
    """Out-of-fold вероятности, усреднённые по повторам."""
    oof = np.zeros((n_repeats, len(y)))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for k, (tr, te) in enumerate(cv.split(X, y)):
        m = make()
        if w is None:
            m.fit(X[tr], y[tr])
        else:
            m.fit(X[tr], y[tr], clf__sample_weight=w[tr])
        oof[k // n_splits, te] = m.predict_proba(X[te])[:, 1]
    return oof.mean(axis=0)


def leave_one_area_out(make, X, y, areas, w=None) -> dict[str, dict]:
    out = {}
    areas = np.array(areas)
    for a in sorted(set(areas)):
        tr, te = areas != a, areas == a
        if len(set(y[te])) < 2:
            continue
        m = make()
        if w is None:
            m.fit(X[tr], y[tr])
        else:
            m.fit(X[tr], y[tr], clf__sample_weight=w[tr])
        out[a] = metrics(y[te], m.predict_proba(X[te])[:, 1])
    return out


def pick_threshold(y, p, min_recall=MIN_RECALL) -> float:
    """Порог по максимуму F1 среди тех, где recall не ниже min_recall."""
    best, best_f1 = 0.5, -1.0
    for thr in np.arange(0.20, 0.71, 0.01):
        yhat = (p >= thr).astype(int)
        if recall_score(y, yhat, zero_division=0) < min_recall:
            continue
        f = f1_score(y, yhat, zero_division=0)
        if f > best_f1:
            best, best_f1 = float(thr), f
    return best


def _fit(make, X, y, w=None):
    m = make()
    if w is None:
        m.fit(X, y)
    else:
        m.fit(X, y, clf__sample_weight=w)
    return m


def label_metrics(y, yhat, p) -> dict:
    """Метрики по готовым меткам (порог уже применён) и ROC-AUC по вероятностям."""
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
    }


def inner_threshold(make, X, y, names, alpha, seed, n_splits=INNER_SPLITS) -> float:
    """Порог только по обучающей части: внутренняя CV → OOF → то же правило pick_threshold.

    Веса выравнивания по широте считаются внутри каждого обучающего фолда:
    метки отложенной части не участвуют ни в весах, ни в пороге.
    """
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y):
        w = breadth_weights(X[tr], y[tr], names, alpha)
        p[te] = _fit(make, X[tr], y[tr], w).predict_proba(X[te])[:, 1]
    return pick_threshold(y, p)


def _summary(per_run: list[dict], thresholds: list[float]) -> dict:
    keys = ("accuracy", "precision", "recall", "f1", "roc_auc")
    return {
        "mean": {k: float(np.mean([m[k] for m in per_run])) for k in keys},
        "std": {k: float(np.std([m[k] for m in per_run])) for k in keys},
        "per_seed": [{k: float(m[k]) for k in keys} for m in per_run],
        "threshold": {"mean": float(np.mean(thresholds)), "min": float(np.min(thresholds)),
                      "max": float(np.max(thresholds))},
    }


def nested_cv(make, X, y, names, alpha, seeds=NESTED_SEEDS, n_splits=5) -> dict:
    """5-кратная CV с вложенным подбором порога, по разу на сид.

    Внешний фолд: порог — inner_threshold на обучающей части, модель — на всей
    обучающей части с её весами, метки отложенной части — по этому порогу.
    Метрики считаются по всем отложенным частям разбиения; mean/std — по сидам.
    """
    per_seed, thresholds = [], []
    for s in seeds:
        p = np.zeros(len(y))
        yhat = np.zeros(len(y), dtype=int)
        for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=s).split(X, y):
            thr = inner_threshold(make, X[tr], y[tr], names, alpha, s)
            w = breadth_weights(X[tr], y[tr], names, alpha)
            p[te] = _fit(make, X[tr], y[tr], w).predict_proba(X[te])[:, 1]
            yhat[te] = (p[te] >= thr).astype(int)
            thresholds.append(thr)
        per_seed.append(label_metrics(y, yhat, p))
    return _summary(per_seed, thresholds)


def nested_loao(make, X, y, areas, names, alpha, seeds=NESTED_SEEDS) -> dict:
    """Leave-one-area-out с порогом, подобранным внутренней CV на остальных областях."""
    areas = np.array(areas)
    by_area: dict[str, list[dict]] = defaultdict(list)
    per_seed, thresholds = [], []
    fitted = {}
    for s in seeds:
        res = {}
        for a in sorted(set(areas)):
            tr, te = areas != a, areas == a
            if len(set(y[te])) < 2:
                continue
            thr = inner_threshold(make, X[tr], y[tr], names, alpha, s)
            if a not in fitted:   # модель от сида не зависит — только порог
                fitted[a] = _fit(make, X[tr], y[tr], breadth_weights(X[tr], y[tr], names, alpha))
            p = fitted[a].predict_proba(X[te])[:, 1]
            res[a] = label_metrics(y[te], (p >= thr).astype(int), p)
            by_area[a].append(res[a])
            thresholds.append(thr)
        per_seed.append({k: float(np.mean([m[k] for m in res.values()]))
                         for k in ("accuracy", "precision", "recall", "f1", "roc_auc")})
    out = _summary(per_seed, thresholds)
    out["areas"] = {a: {k: float(np.mean([m[k] for m in ms])) for k in ("accuracy", "recall", "roc_auc")}
                    for a, ms in by_area.items()}
    out["min_accuracy"] = float(min(v["accuracy"] for v in out["areas"].values()))
    return out


def all_sources_empty(f: dict) -> bool:
    """Ряд пуст во всех источниках: точная фраза нигде ничего не нашла."""
    return sum(f.get(f"{k}_present", 0) for k in COUNT_SOURCES) == 0


def fmt(m: dict) -> str:
    return " | ".join(f"{m[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(FEATURES), help="jsonl признаков (compute_features.py)")
    ap.add_argument("--model-out", default="", help="куда сохранить модель (по умолчанию data/model/stage1.joblib)")
    ap.add_argument("--report-out", default=str(REPORT), help="куда писать отчёт md")
    ap.add_argument("--metrics-out", default="",
                    help="метрики и out-of-fold вероятности в JSON (по умолчанию рядом с моделью: "
                         "data/model/<имя модели>-metrics.json)")
    args = ap.parse_args()
    report_path = Path(args.report_out)
    model_label = args.model_out or "data/model/stage1.joblib"
    # Метрики кладём рядом с моделью: у рабочей модели это
    # data/model/stage1-metrics.json (его читает /api/model), у варианта,
    # обученного с --model-out, — файл с его же именем, чтобы обучение
    # варианта не затирало метрики рабочей модели.
    metrics_out = Path(args.metrics_out) if args.metrics_out else \
        (ROOT / model_label).with_name(Path(model_label).stem + "-metrics.json")

    X, y, areas, rows = load_matrix(Path(args.features))
    names = Stage1Model(make_logreg()).names
    print(f"примеров: {len(y)} (позитивов {int(y.sum())}, негативов {int((1 - y).sum())}), признаков: {X.shape[1]}")

    w = breadth_weights(X, y, names, WEIGHT_ALPHA)

    results = {}
    for name, make, sw in (("Логистическая регрессия", lambda: make_logreg(C_LOGREG), w),
                           ("Градиентный бустинг", make_gbm, None)):
        p = cv_oof(make, X, y, sw)
        results[name] = {"oof": p, "m05": metrics(y, p)}
        print(f"{name:26s} acc/prec/rec/F1/AUC = {fmt(results[name]['m05'])}")

    p = results["Логистическая регрессия"]["oof"]
    best_thr = pick_threshold(y, p)
    m_thr = metrics(y, p, best_thr)
    print(f"порог {best_thr:.2f} (recall ≥ {MIN_RECALL}): {fmt(m_thr)}")

    # --- устойчивость: три разных разбиения CV и leave-one-area-out ---
    seeds = [metrics(y, cv_oof(lambda: make_logreg(C_LOGREG), X, y, w, seed=s), best_thr)
             for s in (42, 7, 2026)]
    seed_acc = (float(np.mean([m["accuracy"] for m in seeds])), float(np.std([m["accuracy"] for m in seeds])))
    loao = leave_one_area_out(lambda: make_logreg(C_LOGREG), X, y, areas, w)
    for a, m in loao.items():
        print(f"  без области «{a}»: {fmt(m)}")
    loao_mean = {k: float(np.mean([v[k] for v in loao.values()]))
                 for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}

    # --- честная оценка: порог подбирается внутри каждого внешнего фолда ---
    nested = nested_cv(lambda: make_logreg(C_LOGREG), X, y, names, WEIGHT_ALPHA)
    nested_la = nested_loao(lambda: make_logreg(C_LOGREG), X, y, areas, names, WEIGHT_ALPHA)
    print(f"вложенный порог, CV 5×{len(NESTED_SEEDS)}: {fmt(nested['mean'])} "
          f"(accuracy ± {nested['std']['accuracy']:.3f}; порог {nested['threshold']['min']:.2f}–"
          f"{nested['threshold']['max']:.2f})")
    print(f"вложенный порог, LOAO: {fmt(nested_la['mean'])}; худшая область {nested_la['min_accuracy']:.3f}")
    empty = {lab: float(np.mean([all_sources_empty(r["features"]) for r in rows if int(r["label"]) == lab]))
             for lab in (1, 0)}

    # --- абляции: что даёт каждая новая группа признаков ---
    abl = {}
    for g, cols in GROUPS.items():
        keep = [i for i, n in enumerate(names) if n not in set(cols)]
        Xa = X[:, keep]
        pa = cv_oof(lambda: make_logreg(C_LOGREG), Xa, y, w)
        la = leave_one_area_out(lambda: make_logreg(C_LOGREG), Xa, y, areas, w)
        abl[g] = {"m": metrics(y, pa, pick_threshold(y, pa)),
                  "loao": float(np.mean([v["accuracy"] for v in la.values()]))}

    # --- регуляризация и сила выравнивания по широте ---
    grid = {}
    for c in (0.05, 0.1, 0.15, 0.3, 0.6):
        for alpha in (0.0, 0.3, 0.5):
            ww = breadth_weights(X, y, names, alpha)
            pg = cv_oof(lambda: make_logreg(c), X, y, ww)
            lg = leave_one_area_out(lambda: make_logreg(c), X, y, areas, ww)
            grid[(c, alpha)] = {"m": metrics(y, pg, pick_threshold(y, pg)),
                                "loao": float(np.mean([v["accuracy"] for v in lg.values()])),
                                "loao_rec": float(np.mean([v["recall"] for v in lg.values()]))}

    errors = [(r["id"], r["name_en"], int(r["label"]), round(float(pp), 3))
              for r, pp in zip(rows, p) if int(pp >= best_thr) != int(r["label"])]

    final = make_logreg(C_LOGREG)
    final.fit(X, y, clf__sample_weight=w)
    model = Stage1Model(final, threshold=best_thr)
    if args.model_out:
        model.save(Path(args.model_out))
    else:
        model.save()
    coefs = model.coefficients()

    by_type = defaultdict(list)
    for r, pp in zip(rows, p):
        by_type[r["id"].split("-")[0]].append((int(r["label"]), pp))

    lines = [
        "# Отчёт по модели этапа 1",
        "",
        f"Примеров: {len(y)} (слабых сигналов {int(y.sum())}, негативов {int((1 - y).sum())}); признаков: {X.shape[1]}.",
        "Признаки считаются только по названию технологии через открытые источники (см. `docs/architecture.md`).",
        "Валидация: стратифицированная 5-кратная кросс-валидация, 3 повтора; метрики на out-of-fold предсказаниях.",
        f"Логистическая регрессия: C = {C_LOGREG}, `class_weight='balanced'`, выравнивание по широте присутствия "
        f"(alpha = {WEIGHT_ALPHA}, см. `ws.model.breadth_weights`).",
        f"Порог выбирается по максимуму F1 при ограничении recall ≥ {MIN_RECALL:.2f}.",
    ]
    is_main = Path(args.features).resolve() == FEATURES.resolve()
    if is_main:
        lines.append("Поисковые термины — вариант inference_v3: YandexGPT Pro строит их из названия по промпту "
                     "`data/model/translate_prompt.txt`, как `scripts/predict_stage1.py` на проверке "
                     "организаторов (словарь `data/dataset/query_terms.json`, поле `query_source` в датасете).")
    else:
        lines.append(f"Вариант поисковых терминов: признаки `{args.features}`, модель `{model_label}`.")

    def nested_row(title: str, n: dict) -> str:
        return (f"| {title} | {n['threshold']['mean']:.2f} ({n['threshold']['min']:.2f}–{n['threshold']['max']:.2f}) | "
                + " | ".join(f"{n['mean'][k]:.3f} ± {n['std'][k]:.3f}" for k in ("accuracy", "precision", "recall", "f1"))
                + f" | {n['mean']['roc_auc']:.3f} |")

    nb = BASELINE["nested_cv"]
    lines += [
        "",
        "## Честная оценка: вложенный подбор порога",
        "",
        "Метрики CV с порогом, выбранным на тех же out-of-fold вероятностях, завышены: порог подогнан "
        "под отложенные данные. Во вложенной оценке порог выбирается тем же правилом (максимум F1 при "
        f"recall ≥ {MIN_RECALL:.2f}), но по внутренней {INNER_SPLITS}-кратной CV только на обучающей части "
        "внешнего фолда; веса выравнивания тоже считаются по обучающей части. Внешнее разбиение — "
        f"5-кратная CV, сиды {', '.join(map(str, NESTED_SEEDS))}; «±» — стандартное отклонение по сидам. "
        "Для LOAO внешний фолд — область, порог — по внутренней CV на остальных пяти областях. "
        "Именно эти числа — ожидание на новых данных.",
        "",
        "| Оценка | Порог | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|---|",
        f"| Обычная CV 5×3, порог по тем же OOF (завышена) | {best_thr:.2f} | {fmt(m_thr)} |",
        nested_row("**Вложенная CV 5×3**", nested),
        f"| Обычный LOAO, порог 0.5 | 0.50 | {fmt(loao_mean)} |",
        nested_row("**Вложенный LOAO**", nested_la),
        "",
        f"Вложенный LOAO по областям (среднее по сидам), accuracy: "
        + "; ".join(f"{a} {v['accuracy']:.3f}" for a, v in nested_la["areas"].items())
        + f". Худшая область — {nested_la['min_accuracy']:.3f}.",
        "",
        "## Проверка на самих данных организаторов",
        "",
        "Кросс-валидация выше считается на признаках; здесь — сквозной путь целиком, как он пойдёт у "
        "организаторов: русское название → поисковый термин (словарь, вне словаря — YandexGPT по промпту "
        "`data/model/translate_prompt.txt`) → ряды источников → модель. Воспроизведение: "
        f"`{ORGANIZERS_CHECK['команда']}`."
        + ("" if is_main else " Раздел относится к рабочей модели `data/model/stage1.joblib`, а не к "
                             "варианту из этого отчёта."),
        "",
        "| Что проверяем | Результат |",
        "|---|---|",
        f"| Вердикт «слабый сигнал» на их 100 сигналах | {ORGANIZERS_CHECK['распознано']} из "
        f"{ORGANIZERS_CHECK['сигналов']} |",
        f"| Единственный пропуск | {ORGANIZERS_CHECK['пропуск']} |",
        f"| Ложные «сигналы» на наших {ORGANIZERS_CHECK['негативов']} негативах | "
        f"{ORGANIZERS_CHECK['ложных_сигналов']} "
        f"({ORGANIZERS_CHECK['ложных_сигналов'] / ORGANIZERS_CHECK['негативов']:.3f}) |",
        f"| Стадия совпала с их разметкой | {ORGANIZERS_CHECK['стадия_совпала']} из "
        f"{ORGANIZERS_CHECK['сигналов']} |",
        f"| Тренд совпал | {ORGANIZERS_CHECK['тренд_совпал']} из {ORGANIZERS_CHECK['сигналов']} |",
        f"| Балл (стадия + тренд) совпал | {ORGANIZERS_CHECK['балл_совпал']} из "
        f"{ORGANIZERS_CHECK['сигналов']}, средняя ошибка {ORGANIZERS_CHECK['mae_балла']:.2f} |",
        "",
        "Эти 100 строк участвовали в обучении, поэтому recall здесь — не оценка на новых данных "
        "(она в таблице вложенной оценки выше), а проверка того, что путь термина и признаков на входе "
        "организаторов работает целиком. Стадия сейчас — константа «пилот»: ни признаки, ни состав "
        "подтверждений стадию организаторов не воспроизводят "
        "(`docs/agent-reports/2026-09-17-scoring-calibration.md`).",
        "",
        "## Вторая модель в репозитории",
        "",
        "Оба этапа подают на вход короткие английские термины, выписанные языковой моделью, поэтому "
        "рабочая модель одна — `data/model/stage1.joblib`; ею считаются и проверка организаторов, и "
        f"кандидаты этапа 2. Рядом лежит `{ALTERNATIVE['файл']}` — тот же код и признаки, но обучена "
        f"на ручных канонических терминах (вариант {ALTERNATIVE['вариант']}, порог "
        f"{ALTERNATIVE['порог']:.2f}, вложенная точность {ALTERNATIVE['вложенная_точность']:.3f}, живые "
        f"термины {ALTERNATIVE['живые_термины']}). В работе она проигрывает: на одних и тех же "
        f"кандидатах и признаках сводная AUC «ранние сигналы против общих понятий и зрелых» — "
        f"{ALTERNATIVE['auc_ранние_против_общих_и_зрелых']}. Поэтому она оставлена только для сравнения "
        "(`WS_QUERY_MODEL=stage2`), решение — `docs/agent-reports/2026-09-17-dual-model-final.md`.",
        "",
        "## До и после смены поисковых терминов",
        "",
        "Было — прошлая основная модель: те же признаки, код и правило порога, но ряды по ручным `query_en` "
        "(у позитивов длинные описания, у негативов короткие канонические термины; термины сохранены "
        "в поле `query_en_v1` датасета). Стало — "
        + ("термины YandexGPT по промпту v3, как на проверке организаторов." if is_main
           else f"признаки `{args.features}`.")
        + " Модель должна получать на входе термины того же стиля, на котором обучена: модель на терминах "
          "v3, получая термины старого промпта, называет «сигналом» 41 % наших негативов, а модель на ручных "
          "терминах с промптом v3 теряет половину recall (`docs/agent-reports/2026-09-17-terms-retrain.md`).",
        "",
        "| Версия | Порог | Accuracy | Precision | Recall | F1 | ROC-AUC | Вложенная accuracy | Вложенный F1 |",
        "|---|---:|---|---|---|---|---|---|---|",
        f"| Было: {BASELINE['name']} | {BASELINE['threshold']:.2f} | "
        + " | ".join(f"{BASELINE['cv'][k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))
        + " | " + (f"{nb['accuracy']:.3f}" if nb["accuracy"] is not None else "—")
        + " | " + (f"{nb['f1']:.3f}" if nb["f1"] is not None else "—") + " |",
        f"| Стало | {best_thr:.2f} | {fmt(m_thr)} | {nested['mean']['accuracy']:.3f} | {nested['mean']['f1']:.3f} |",
        "",
        "| Версия | LOAO accuracy | LOAO recall | LOAO ROC-AUC | Худшая область | Вложенный LOAO accuracy |",
        "|---|---|---|---|---|---|",
        f"| Было | {BASELINE['loao']['accuracy']:.3f} | {BASELINE['loao']['recall']:.3f} | "
        f"{BASELINE['loao']['roc_auc']:.3f} | {BASELINE['loao']['min_accuracy']:.3f} | "
        + (f"{BASELINE['nested_loao_accuracy']:.3f}" if BASELINE["nested_loao_accuracy"] is not None else "—") + " |",
        f"| Стало | {loao_mean['accuracy']:.3f} | {loao_mean['recall']:.3f} | {loao_mean['roc_auc']:.3f} | "
        f"{min(v['accuracy'] for v in loao.values()):.3f} | {nested_la['mean']['accuracy']:.3f} |",
        "",
        f"Разброс по трём разбиениям кросс-валидации: accuracy {seed_acc[0]:.3f} ± {seed_acc[1]:.3f}.",
        "",
        "| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} (порог 0.5) | {fmt(r['m05'])} |")
    lines.append(f"| Логистическая регрессия (порог {best_thr:.2f}) | {fmt(m_thr)} |")

    lines += ["", "## Устойчивость к смене области (leave-one-area-out, регрессия)", "",
              "| Область вне обучения | Accuracy | Precision | Recall | F1 | ROC-AUC |", "|---|---|---|---|---|---|"]
    for a, m in loao.items():
        lines.append(f"| {a} | {fmt(m)} |")

    lines += ["", "## Что даёт каждая группа новых признаков (абляция: группа убрана)", "",
              "Порог в строках абляции подбирается по тем же OOF (как в обычной CV), поэтому строки "
              "сравнимы между собой, но не с вложенной оценкой.",
              "",
              "| Убрана группа | Accuracy | Precision | Recall | F1 | ROC-AUC | LOAO accuracy |",
              "|---|---|---|---|---|---|---|",
              f"| — (полный набор) | {fmt(m_thr)} | {loao_mean['accuracy']:.3f} |"]
    for g, r in sorted(abl.items(), key=lambda kv: kv[1]["m"]["f1"]):
        lines.append(f"| {g} | {fmt(r['m'])} | {r['loao']:.3f} |")
    lines += ["",
              "Строки отсортированы по F1: сверху — группы, без которых модель теряет больше всего. "
              "Смысл «рождения против разогрева» виден и на живых терминах: `hype_growth` отделяет "
              "«выросло с большой базы» (зрелая тема) от «выросло с нуля»."]

    ctx = abl.get("контекст И-объёма", {}).get("m", {})
    lines += ["", "## Признаки: что изменилось", "",
              "Ряды по годам считаются по точной фразе, а возраст ряда — по году, к которому "
              "накопилось 10 % его объёма (было: год первого ненулевого значения). Двенадцать "
              "признаков — контекстный «И-объём»: сколько документов находит поиск по всем словам "
              "названия и какую долю в нём занимает точная фраза. Он нужен, когда точная фраза "
              "ничего не находит: в этой выборке ряд пуст во всех источниках у "
              f"{empty[1]:.0%} позитивов и {empty[0]:.0%} негативов"
              + (f"; без этих признаков accuracy {ctx['accuracy']:.3f}, с ними — {m_thr['accuracy']:.3f}"
                 if ctx else "")
              + ". На ручных `query_en` (прошлая модель) пустых рядов было 63 % у позитивов и 18 % у "
                "негативов: модель во многом училась на форме записи, а не на динамике.",
              "", "| Признак | Смысл |", "|---|---|"]
    for n in NEW_FEATURES:
        if n in FEATURE_RU:
            lines.append(f"| `{n}` | {FEATURE_RU[n]} |")
    now_ok = sum(int((pn >= LIVE_THRESHOLDS["now"]) == bool(exp)) for _, exp, _, _, _, pn in LIVE_CHECK)
    old_ok = sum(int((po >= LIVE_THRESHOLDS["current"]) == bool(exp)) for _, exp, _, po, _, _ in LIVE_CHECK)
    lines += ["",
              "Убраны со входа модели (но по-прежнему считаются и доступны этапу 2): "
              "`{источник}_growth`, `{источник}_first_age`, `{источник}_slope`, `wiki_exists_en`, "
              "`wiki_age`, `max_growth`, `mean_growth`, `mean_rise`, `mean_active_years`. "
              "Первые три смешивали динамику ряда с фактом «источник ничего не нашёл» и получали "
              "знак, обратный физическому смыслу; `wiki_exists_en` + `wiki_age` наказывали свежую "
              "статью сильнее, чем её отсутствие; последние две строго коллинеарны оставшимся.",
              "",
              "## Проверка на живых терминах (вне датасета)",
              "",
              "Признаки считаются по сети скриптом `predict_stage1.py --no-evidence`. Этих названий нет в "
              "словаре терминов, поэтому поисковый термин строит YandexGPT Pro: для прошлой модели — "
              "старым промптом, для текущей — промптом v3 (`data/model/translate_prompt.txt`). Термин "
              "приведён в таблице: ряд считается именно по нему."
              + ("" if is_main else " Таблица относится к основной модели этапа 1 "
                 "(`data/model/stage1.joblib`), а не к варианту из этого отчёта."),
              "",
              f"| Название | Ожидание | Термин (старый промпт) | P прошлой модели (порог {LIVE_THRESHOLDS['current']:.2f}) "
              f"| Термин (промпт v3) | P текущей модели (порог {LIVE_THRESHOLDS['now']:.2f}) |",
              "|---|---|---|---:|---|---:|"]
    for term, exp, q_old, p_old, q_new, p_new in LIVE_CHECK:
        lines.append(f"| {term} | {'слабый сигнал' if exp else 'зрелая'} | {q_old} | {p_old:.3f} | "
                     f"{q_new} | {p_new:.3f} |")
    lines += ["",
              f"Верно: прошлая модель — {old_ok} из {len(LIVE_CHECK)}, текущая — {now_ok} из {len(LIVE_CHECK)}. "
              "Прошлая модель хоронила живые термины («agentic payments» 0,002): у 63 из 100 позитивов "
              "ручной `query_en` был описанием, по которому не находилось ни одного источника, и «термин "
              "нашёлся, и недавно» в обучении встречался почти только у негативов. На терминах промпта v3 "
              "позитивы и негативы записаны по одним правилам, ряды у позитивов в основном не пустые, и "
              "признаки новизны получают смысловой знак. Ошибки текущей модели: «co-packaged optics» чуть "
              "ниже порога и «federated learning» — ложный «сигнал» у самого порога: промпт v3 сжимает "
              "несколько позитивов до этого зрелого термина (pos-019, pos-082), "
              "см. `docs/agent-reports/2026-09-17-terms-retrain.md`.",
              ]

    lines += ["", "## Регуляризация и выравнивание по широте присутствия", "",
              "| C | alpha | Accuracy | Precision | Recall | F1 | ROC-AUC | LOAO acc | LOAO recall |",
              "|---:|---:|---|---|---|---|---|---|---|"]
    for (c, alpha), r in grid.items():
        mark = " ← выбрано" if (c, alpha) == (C_LOGREG, WEIGHT_ALPHA) else ""
        lines.append(f"| {c} | {alpha}{mark} | {fmt(r['m'])} | {r['loao']:.3f} | {r['loao_rec']:.3f} |")

    lines += ["", "## Самые весомые признаки (коэффициенты регрессии, стандартизованные признаки)", "",
              "| Признак | Смысл | Коэффициент |", "|---|---|---|"]
    for cft in coefs[:25]:
        lines.append(f"| `{cft['feature']}` | {cft['ru']} | {cft['coef']:+.3f} |")
    lines += ["", "Положительный коэффициент — признак повышает вероятность «слабого сигнала», отрицательный — понижает.",
              "", f"## Ошибки out-of-fold (порог {best_thr:.2f}): {len(errors)}", "",
              "| id | технология | истина | P(сигнал) |", "|---|---|---|---|"]
    for e in errors:
        lines.append(f"| {e[0]} | {e[1]} | {e[2]} | {e[3]} |")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")
    print(f"отчёт: {report_path}; модель: {model_label}; ошибок: {len(errors)}")

    if metrics_out:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps({
            "features": args.features, "model": model_label, "n": int(len(y)),
            "n_features": int(X.shape[1]), "C": C_LOGREG, "alpha": WEIGHT_ALPHA, "threshold": best_thr,
            "cv_at_threshold": {k: float(v) for k, v in m_thr.items()},
            "cv_at_05": {k: float(v) for k, v in results["Логистическая регрессия"]["m05"].items()},
            "gbm_at_05": {k: float(v) for k, v in results["Градиентный бустинг"]["m05"].items()},
            "seed_accuracy": {"mean": seed_acc[0], "std": seed_acc[1]},
            "loao": {a: {k: float(v) for k, v in m.items()} for a, m in loao.items()},
            "loao_mean": loao_mean,
            "loao_min_accuracy": float(min(v["accuracy"] for v in loao.values())),
            "nested_cv": nested,
            "nested_loao": nested_la,
            "empty_series_share": {"positives": empty[1], "negatives": empty[0]},
            "oof": {r["id"]: float(pp) for r, pp in zip(rows, p)},
            "errors": errors,
            "top_coefficients": coefs[:25],
        }, ensure_ascii=False, indent=1))
        print(f"метрики: {metrics_out}")


if __name__ == "__main__":
    main()
