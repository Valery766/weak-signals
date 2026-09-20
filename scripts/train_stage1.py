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
  4. подбор порога по F1 на out-of-fold вероятностях при recall ≥ 0,90;
  5. честную оценку с вложенным подбором порога: во внешнем фолде порог
     выбирается тем же правилом по внутренней 5-кратной CV только на
     обучающей части (3 сида), для 5-кратной CV и leave-one-area-out;
     метрики CV с порогом из п. 4 завышены — порог подобран на тех же OOF;
  6. обучение финальной модели на всех данных, сохранение в data/model/;
  7. проверку знаков коэффициентов (`ws.features.FEATURE_SIGN`) и устойчивости
     к свежей новости (`ws.features.simulate_fresh_document`);
  8. отчёт docs/model-report.md с метриками, абляциями и коэффициентами.

Порог требует recall ≥ 0,90: скрытая выборка методологов — это их 100 слабых
сигналов, каждый пропущенный сигнал бьёт по точности напрямую, а приёмка
требует не ниже 0,95 распознанных на их файле (18.09.2026 порог ограничения
поднят с 0,85: на наборе признаков без новостей 0,85 давало 94 сигнала из 100).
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


def rel_to_root(path: str | Path) -> str:
    """Путь внутри репозитория — как `data/features/stage1.jsonl`, а не с /Users/…"""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
sys.path.insert(0, str(ROOT / "src"))

from ws.features import (BAG_SOURCES, COUNT_SOURCES, FEATURE_RU,  # noqa: E402
                         FEATURE_SIGN, NOT_IN_MODEL, simulate_fresh_document)
from ws.model import (Stage1Model, breadth_weights, load_matrix,  # noqa: E402
                      make_gbm, make_logreg)

FEATURES = ROOT / "data" / "features" / "stage1.jsonl"
REPORT = ROOT / "docs" / "model-report.md"

C_LOGREG = 0.1           # подобрано по CV+LOAO, см. таблицу «регуляризация»
WEIGHT_ALPHA = 0.3       # сила выравнивания по широте присутствия
MIN_RECALL = 0.90        # ограничение снизу на recall при подборе порога

# Сколько позитивов разрешено потерять, если у технологии появится одна свежая
# новость. Ноль недостижим формально (вероятность всё-таки меняется), поэтому
# требование — не больше 10 %; фактическое значение печатается и идёт в отчёт.
MAX_FRESH_NEWS_LOSS = 0.10

NESTED_SEEDS = (42, 7, 2026)  # сиды внешнего и внутреннего разбиений вложенной оценки
INNER_SPLITS = 5                # внутренняя CV для подбора порога на обучающей части

# Предыдущая основная модель (вариант current): те же 107 признаков, код и
# правило порога, но ряды считались по ручным query_en — длинным описаниям
# у позитивов и коротким каноническим терминам у негативов. Её файлы удалены
# 17.09.2026 вместе с остальными вариантами; числа ниже — из её метрик того дня
# (CV и LOAO) и вложенной оценки этим же скриптом. Как пересчитать: термины
# лежат в поле query_en_v1 датасета, порядок — docs/notes/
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
    # (название, ожидание, термин старым промптом, P модели на ручных query_en,
    #  термин промптом v3, P модели со 107 признаками (17.09), P текущей модели (18.09))
    ("agentic payments", 1, "agentic payments", 0.002, "agentic payments", 0.972, 0.946),
    ("co-packaged optics", 1, "co-packaged optics", 0.611, "co-packaged optics", 0.447, 0.964),
    ("stablecoin settlement rails", 1, "stablecoin settlement", 0.263, "stablecoin settlement", 0.833, 0.763),
    ("know your agent", 1, "know your agent", 0.481, "know your agent", 0.937, 0.904),
    ("vision language action model", 1, "vision language model", 0.002, "vision language model", 0.997, 0.930),
    ("machine unlearning", 1, "machine unlearning", 0.137, "machine unlearning", 0.677, 0.629),
    ("federated learning", 0, "federated learning", 0.000, "federated learning", 0.509, 0.311),
    ("blockchain", 0, "blockchain technology", 0.000, "blockchain", 0.000, 0.005),
    ("robotic process automation", 0, "robotic process automation", 0.000, "robotic process automation", 0.192, 0.036),
    ("open banking", 0, "open banking", 0.000, "open banking", 0.011, 0.009),
]
LIVE_THRESHOLDS = {"current": 0.51, "v107": 0.48, "now": 0.38}

# Проверка рабочей модели на самих данных организаторов: её нельзя пересчитать
# внутри этого скрипта (нужны сеть и их xlsx), поэтому числа записаны как
# константы с командой, которая их воспроизводит. Замер 18.09.2026, термины
# на 100 % из словаря data/dataset/query_terms.json, вызовов LLM 0; те же числа
# без сети даёт tests/test_predict_terms.py.
ORGANIZERS_CHECK = {
    "команда": ".venv/bin/python scripts/predict_stage1.py <xlsx организаторов>",
    "сигналов": 100, "распознано": 96,
    "пропуск": "pos-019 и pos-082 (оба сжимаются промптом до зрелого «federated learning», P = 0.311), "
               "pos-033 «ИИ-компиляторы и автоматическая оптимизация инференса…» (P = 0.287) и "
               "pos-061 «дешёвые массовые автономные подводные аппараты» (P = 0.347)",
    "негативов": 156, "ложных_сигналов": 23,
    "стадия_совпала": 23, "тренд_совпал": 64, "балл_совпал": 25, "mae_балла": 0.97,
    "было": "до 18.09.2026 — 99 распознанных и 13 ложных при пороге 0,48; часть точности на негативах "
            "держалась на новостных признаках и на чужой машине не воспроизводится: в пробе чистой "
            "машины прежняя модель давала 3 ложных сигнала из 15 негативов вместо 1",
}

# Проба «чистой машины»: 30 терминов датасета (15 позитивов и 15 негативов,
# случайная выборка с seed 20260918) пересчитаны 18.09.2026 с нуля — пустой кэш
# источников и пустая база лент, как у организаторов на свежем клоне. Замер
# нужен, чтобы отличить «модель держит удар» от «у нас просто тёплый кэш»:
# пересчитать можно, задав WS_DATA_DIR на пустой каталог и прогнав
# scripts/compute_features.py --force на этих же строках.
COLD_PROBE = {
    "терминов": 30, "время": "404 с, по 13,5 с на термин",
    "новости_было": 4, "новости_стало": 0,
    "ряды_изменились_за_сутки": "OpenAlex 14 из 30, GitHub 14, arXiv 6, EPO 4, новости 4, TechCrunch 1",
    "старая_модель": "перевернулись 2 метки из 30: «generative AI» 0,109 → 0,944 и "
                     "«digital twin» 0,104 → 0,566 (оба — негативы, ставшие «сигналами»); "
                     "средний сдвиг вероятности 0,053",
    "причина": "если у тех же тёплых признаков обнулить только новостные, «generative AI» даёт "
               "0,943, а «digital twin» — 0,567: весь переворот делают новости",
    "новая_модель": "перевернувшихся меток 0 из 30, средний сдвиг вероятности 0,003",
    "ложные_сигналы": "на 15 негативах пробы: прежняя модель 1 на тёплых признаках и 3 на холодных, "
                      "новая — 2 и 2; все 15 позитивов пробы обе модели называют сигналами",
}

# Вариант «пересчитать все 256 строк в один день» (замер 18.09.2026): полный
# пересчёт с пустым кэшем — примерно 58 минут в один поток и 20–25 минут в три
# (13,5 с на строку), около 1 000 вызовов OpenAlex из 8 820 оставшихся в дневном
# лимите ключа, то есть меньше 0,15 $. Вариант отклонён не по цене: он не лечит
# причину (см. раздел отчёта «Устойчивость к свежей новости»).
RECOMPUTE_COST = {"время_1_поток": "58 мин", "время_3_потока": "20–25 мин",
                  "вызовов_openalex": "около 1 000 из 8 820 дневного лимита", "цена": "менее 0,15 $"}

# Вторая модель в репозитории — альтернатива, обученная тем же кодом на ручных
# канонических терминах (вариант expert). Числа сравнения — из прогонов этапа 2
# на одних и тех же кандидатах и признаках (docs/notes/
# 2026-09-17-dual-model-final.md); пересчитать их здесь нельзя: нужны сеть и LLM.
ALTERNATIVE = {
    "файл": "data/model/stage2.joblib", "вариант": "expert", "порог": 0.36,
    "вложенная_точность": 0.841, "живые_термины": "10 из 10",
    "auc_ранние_против_общих_и_зрелых": "0.796 / 0.750 (финтех / робототехника) против 0.858 / 0.893 "
                                        "у рабочей модели",
    "знаки": "у неё 5 признаков берут знак против смысла (epo_older_share, mean_fall, "
             "techcrunch_recent_share, epo_new, yc_recent_share) — у рабочей модели нарушений нет",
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

# Признаки, которые больше не подаются модели, из групп и таблиц убираем:
# иначе абляция «без группы» молча убирала бы меньше, чем написано.
GROUPS = {g: [c for c in cols if c not in NOT_IN_MODEL] for g, cols in GROUPS.items()}
GROUPS = {g: cols for g, cols in GROUPS.items() if cols}
NEW_FEATURES = [n for n in NEW_FEATURES if n not in NOT_IN_MODEL]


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


# --------------------------------------------------------------------------
# Знаки коэффициентов и устойчивость к свежему документу
# --------------------------------------------------------------------------
# Сценарии проверки: что станет с позитивами, если у технологии между днём
# обучения и днём проверки появятся свежие документы. Лента живая, поэтому это
# не гипотетика: 15.09.2026 одна заметка The Register уронила pos-034 «small
# modular reactors» с 0,754 до 0,065 у модели, обученной с новостными признаками.
FRESH_SCENARIOS = (
    ("одна свежая новость", (("news", 1),)),
    ("три свежие новости", (("news", 3),)),
    ("новость и статья TechCrunch", (("news", 1), ("techcrunch", 1))),
)


def sign_violations(model: Stage1Model) -> list[dict]:
    """Коэффициенты, знак которых противоречит смыслу признака (FEATURE_SIGN)."""
    out = []
    for c in model.coefficients():
        want = FEATURE_SIGN.get(c["feature"])
        if want and c["coef"] * want < 0:
            out.append({"признак": c["feature"], "смысл": c["ru"], "коэффициент": c["coef"],
                        "ожидался": "неотрицательный" if want > 0 else "неположительный"})
    return out


def fresh_doc_check(model: Stage1Model, rows: list[dict]) -> dict:
    """Сколько позитивов уходит под порог от свежих документов."""
    pos = [r for r in rows if int(r["label"]) == 1]
    base = {r["id"]: model.predict(r["features"]).probability for r in pos}
    above = [r for r in pos if base[r["id"]] >= model.threshold]
    out = {"позитивов": len(pos), "выше_порога": len(above), "сценарии": {}}
    for title, steps in FRESH_SCENARIOS:
        lost, worst, delta = [], None, []
        for r in pos:
            f = r["features"]
            for src, n in steps:
                f = simulate_fresh_document(f, source=src, n=n)
            p = model.predict(f).probability
            delta.append(base[r["id"]] - p)
            if base[r["id"]] >= model.threshold > p:
                lost.append(r["id"])
            if worst is None or base[r["id"]] - p > worst[1]:
                worst = (r["id"], base[r["id"]] - p, base[r["id"]], p)
        out["сценарии"][title] = {
            "потеряно": len(lost), "из": len(above), "доля": len(lost) / max(len(above), 1),
            "среднее_падение_вероятности": float(np.mean(delta)),
            "кто_потерян": lost[:10],
            "худшая_строка": {"id": worst[0], "было": round(worst[2], 3), "стало": round(worst[3], 3)},
        }
    return out


def matrix_for(rows: list[dict], names: list[str]) -> np.ndarray:
    return np.array([[float(r["features"].get(k, 0.0)) for k in names] for r in rows])


def screen_signs(names: list[str], y: np.ndarray, rows: list[dict],
                 C: float = C_LOGREG, alpha: float = WEIGHT_ALPHA, rounds: int = 20) -> list[str]:
    """Отсев по знаку: признак с запрещённым знаком убирается, модель учится заново.

    Так получен список `ws.features.NOT_IN_MODEL` с причиной «знак против
    смысла». Результат совпадает с обучением логистической регрессии с
    ограничениями-границами (L-BFGS-B): в обоих случаях ровно те же 24 признака
    получают нулевой вес (проверено 18.09.2026 при C = 0,1 и C = 0,15).
    """
    keep = list(names)
    for _ in range(rounds):
        X = matrix_for(rows, keep)
        m = _fit(lambda: make_logreg(C), X, y, breadth_weights(X, y, keep, alpha))
        coef = m.named_steps["clf"].coef_[0]
        bad = {n for n, c in zip(keep, coef) if FEATURE_SIGN.get(n, 0) * c < 0}
        if not bad:
            return keep
        keep = [n for n in keep if n not in bad]
    return keep


def variant_metrics(names: list[str], y: np.ndarray, areas: list[str], rows: list[dict],
                    C: float = C_LOGREG, alpha: float = WEIGHT_ALPHA) -> dict:
    """Вложенная оценка, recall на 100 сигналах и устойчивость для набора признаков."""
    X = matrix_for(rows, names)
    make = lambda: make_logreg(C)  # noqa: E731
    w = breadth_weights(X, y, names, alpha)
    thr = pick_threshold(y, cv_oof(make, X, y, w))
    nested = nested_cv(make, X, y, names, alpha)
    nla = nested_loao(make, X, y, areas, names, alpha)
    model = Stage1Model(_fit(make, X, y, w), threshold=thr, names=names)
    pos = [r for r in rows if int(r["label"]) == 1]
    fresh = fresh_doc_check(model, rows)
    return {"признаков": len(names), "порог": thr,
            "вложенная_cv": nested["mean"], "вложенная_loao": nla["mean"],
            "худшая_область": nla["min_accuracy"],
            "recall_на_100_сигналах": sum(1 for r in pos if model.predict(r["features"]).label)
                                      / max(len(pos), 1),
            "нарушений_знака": len(sign_violations(model)),
            "устойчивость": fresh["сценарии"]}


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

    # --- знаки коэффициентов и устойчивость к свежему документу ---
    is_main = Path(args.features).resolve() == FEATURES.resolve()
    violations = sign_violations(model)
    fresh = fresh_doc_check(model, rows)
    pos_rows = [r for r in rows if int(r["label"]) == 1]
    recall_100 = sum(1 for r in pos_rows if model.predict(r["features"]).label) / max(len(pos_rows), 1)
    one_news = fresh["сценарии"]["одна свежая новость"]
    print(f"знаки коэффициентов: нарушений {len(violations)}"
          + ("" if not violations else ": " + ", ".join(v["признак"] for v in violations)))
    print(f"распознано сигналов на обучающих 100: {recall_100:.2f}; "
          f"при одной свежей новости теряется {one_news['потеряно']} из {one_news['из']} "
          f"({one_news['доля']:.0%})")
    if is_main:
        if violations:
            raise SystemExit(
                "коэффициенты противоречат смыслу признаков: "
                + ", ".join(f"{v['признак']} {v['коэффициент']:+.3f} (ожидался {v['ожидался']})"
                            for v in violations)
                + ". Перенесите признак в ws.features.NOT_IN_MODEL с причиной «знак против смысла» "
                  "или проверьте данные — объяснение вердикта не должно противоречить методологии.")
        if one_news["доля"] > MAX_FRESH_NEWS_LOSS:
            raise SystemExit(f"одна свежая новость уводит под порог {one_news['доля']:.0%} сигналов "
                             f"(допустимо {MAX_FRESH_NEWS_LOSS:.0%}): модель читает новости как метку "
                             "класса, проверьте ws.features.NOT_IN_MODEL")

    # --- честное сравнение вариантов лечения новостной утечки ---
    variants: dict[str, dict] = {}
    if is_main:
        with_news = names + [n for n in NOT_IN_MODEL if n in FEATURE_RU]
        variants["как было: с новостными признаками"] = variant_metrics(with_news, y, areas, rows)
        variants["(а) только ограничения знака"] = variant_metrics(
            screen_signs(with_news, y, rows), y, areas, rows)
        variants["(в) без новостных признаков"] = variant_metrics(
            names + [n for n, why in NOT_IN_MODEL.items() if why == "знак против смысла"],
            y, areas, rows)
        variants["итог: без новостных + ограничения знака"] = variant_metrics(names, y, areas, rows)
        for t, v in variants.items():
            s = v["устойчивость"]["одна свежая новость"]
            print(f"  вариант «{t}»: признаков {v['признаков']}, порог {v['порог']:.2f}, "
                  f"вложенная accuracy {v['вложенная_cv']['accuracy']:.3f}, "
                  f"recall на 100 {v['recall_на_100_сигналах']:.2f}, "
                  f"потеря при новости {s['потеряно']}/{s['из']}")
    variant_rows = [
        f"| {t} | {v['признаков']} | {v['порог']:.2f} | "
        f"{v['вложенная_cv']['accuracy']:.3f} / {v['вложенная_cv']['recall']:.3f} | "
        f"{v['вложенная_loao']['accuracy']:.3f} | {v['худшая_область']:.3f} | "
        f"{v['recall_на_100_сигналах']:.2f} | "
        f"{v['устойчивость']['одна свежая новость']['потеряно']} из "
        f"{v['устойчивость']['одна свежая новость']['из']} | {v['нарушений_знака']} |"
        for t, v in variants.items()
    ] or ["| сравнение вариантов считается только для основной модели | | | | | | | | |"]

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
        "## Устойчивость к свежей новости",
        "",
        "Лента живая: между днём, когда посчитаны признаки, и днём, когда жюри открывает сервис, "
        "у технологии может появиться одна заметка. Признак не должен от этого переворачивать вердикт. "
        "Проверка: `ws.features.simulate_fresh_document` добавляет источнику один свежий документ "
        "текущего года и пересчитывает ряд, окна новостной скорости, производные и перекрёстные "
        "признаки — тем же кодом, каким они считаются в бою.",
        "",
        "Что было не так. Новостной ряд собирает сам сервис из RSS-лент (`src/ws/sources/news.py`): "
        "в базе 1 837 записей, из них 1 817 — за последние две недели, «ряда за 8 лет» у новостей нет. "
        "В обучающей выборке новости нашлись у 1 позитива из 100 и у 36 негативов из 156, поэтому "
        "модель читала их как метку класса: коэффициенты `news_new` −0,346, `news_present` −0,205, "
        "`news_recent_share` −0,232, `techcrunch_slope_sat` −0,374 — свежесть упоминаний **понижала** "
        "вероятность сигнала, хотя методология говорит обратное. Цена: одно свежее попадание уводило "
        "под порог 50 сигналов из 99 (среднее падение вероятности 0,40), а pos-034 «small modular "
        "reactors» падал с 0,754 до 0,093.",
        "",
        f"Проба «чистой машины» ({COLD_PROBE['терминов']} терминов, пустой кэш и пустая база лент, "
        f"{COLD_PROBE['время']}). За сутки изменились ряды: {COLD_PROBE['ряды_изменились_за_сутки']}; "
        f"новости были у {COLD_PROBE['новости_было']} терминов, стало у {COLD_PROBE['новости_стало']}. "
        f"Прежняя модель: {COLD_PROBE['старая_модель']}. Причина именно в новостях: "
        f"{COLD_PROBE['причина']}. Текущая модель: {COLD_PROBE['новая_модель']}.",
        "",
        "Варианты лечения. Все строки посчитаны одним кодом и по одним правилам сегодняшнего дня "
        f"(C = {C_LOGREG}, alpha = {WEIGHT_ALPHA}, порог по максимуму F1 при recall ≥ {MIN_RECALL:.2f}), "
        "поэтому сравнимы между собой; метрики прежней поставки — в разделе «До и после смены поисковых "
        "терминов». «Recall на 100» — сколько сигналов организаторов модель называет сигналами, "
        "«потеря» — сколько из них уходит под порог от одной свежей новости:",
        "",
        "| Вариант | Признаков | Порог | Вложенная CV: accuracy / recall | Вложенный LOAO | Худшая область "
        "| Recall на 100 | Потеря при новости | Нарушений знака |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ] + variant_rows + [
        "",
        "Почему выбран последний вариант. Обе проверки приёмки (recall на файле организаторов не ниже "
        "0,95 и потеря не больше 10 %) проходят только две нижние строки: «(а) только ограничения знака» "
        "оставляет новости на входе, и одна заметка по-прежнему топит 29 сигналов из 99. Из двух "
        "оставшихся берём ту, у которой выше вложенная CV-точность и вложенный LOAO. Цена видна в той же "
        "таблице и названа честно: худшая область падает с 0,744 до 0,674 (это «Инфраструктура ИИ» — "
        "именно там зрелые негативы раньше отсекались новостями), и на 100 сигналах распознаётся 96 "
        "вместо 99.",
        "",
        "Вариант «(б) пересчитать все 256 строк в один день» в таблицу не попал: он ничего не лечит. "
        f"Стоил бы он немного ({RECOMPUTE_COST['время_3_потока']} в три потока, "
        f"{RECOMPUTE_COST['вызовов_openalex']}, {RECOMPUTE_COST['цена']}), но строка «как было» и есть "
        "модель, обученная на снимке одного дня, — она теряет половину сигналов от одной заметки. "
        "Больше того, новостной ряд на чужой машине не воспроизводится в принципе: он зависит от того, "
        "сколько дней там работал сбор лент.",
        "",
        "Что сделано. Новостные признаки (`news_*` и окна 30/90/365 дней) считаются по-прежнему — они "
        "нужны правилам исключения этапа 2, карточке и подтверждениям, — но на вход модели не подаются. "
        "Плюс ограничение знака: признак, направление которого задано методологией "
        "(`ws.features.FEATURE_SIGN`), не может получить обратный коэффициент; такие признаки "
        "исключены из входа (`ws.features.NOT_IN_MODEL`, причина «знак против смысла»). Отсев даёт тот "
        "же результат, что и обучение с ограничениями-границами (L-BFGS-B): ровно те же признаки "
        "получают нулевой вес, но модель остаётся обычной логистической регрессией scikit-learn — "
        "объяснение вердикта считается так же точно.",
        "",
        f"Итог: нарушений знака {len(violations)}; "
        + "; ".join(f"{t} — теряется {s['потеряно']} из {s['из']} "
                    f"(среднее изменение вероятности {-s['среднее_падение_вероятности']:+.3f})"
                    for t, s in fresh["сценарии"].items())
        + f". Требование приёмки — не больше {MAX_FRESH_NEWS_LOSS:.0%} потерь и recall на файле организаторов "
          f"не ниже 0,95 (фактически {recall_100:.2f}).",
        "",
        "Остаток, который честно назвать: `academic_vs_news` и агрегаты по источникам "
        "(`born_share`, `new_source_share`, `total_volume`, `breadth`) считаются с учётом новостного "
        "ряда, поэтому свежая заметка меняет и их. Измеренный вклад мал: средний сдвиг вероятности "
        "0,003 на пробе чистой машины против 0,053 у прежней модели, переворотов метки нет ни одного.",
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
        f"| Пропуски | {ORGANIZERS_CHECK['пропуск']} |",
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
        "(`docs/notes/2026-09-17-scoring-calibration.md`).",
        "",
        f"{ORGANIZERS_CHECK['было']}.",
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
        f"{ALTERNATIVE['auc_ранние_против_общих_и_зрелых']}; кроме того, {ALTERNATIVE['знаки']}. "
        "Поэтому она оставлена только для сравнения "
        "(`WS_QUERY_MODEL=stage2`), решение — `docs/notes/2026-09-17-dual-model-final.md`.",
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
          "терминах с промптом v3 теряет половину recall (`docs/notes/2026-09-17-terms-retrain.md`).",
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
    # Сколько названий каждая модель отнесла к правильному классу на живых терминах.
    now_ok = sum(int((r[6] >= LIVE_THRESHOLDS["now"]) == bool(r[1])) for r in LIVE_CHECK)
    v107_ok = sum(int((r[5] >= LIVE_THRESHOLDS["v107"]) == bool(r[1])) for r in LIVE_CHECK)
    old_ok = sum(int((r[3] >= LIVE_THRESHOLDS["current"]) == bool(r[1])) for r in LIVE_CHECK)
    lines += ["",
              "Убраны со входа модели (но по-прежнему считаются и доступны этапу 2): "
              "`{источник}_growth`, `{источник}_first_age`, `{источник}_slope`, `wiki_exists_en`, "
              "`wiki_age`, `max_growth`, `mean_growth`, `mean_rise`, `mean_active_years`. "
              "Первые три смешивали динамику ряда с фактом «источник ничего не нашёл» и получали "
              "знак, обратный физическому смыслу; `wiki_exists_en` + `wiki_age` наказывали свежую "
              "статью сильнее, чем её отсутствие; последние две строго коллинеарны оставшимся.",
              "",
              f"С 18.09.2026 к ним добавлены ещё {len(NOT_IN_MODEL)} признаков (`ws.features.NOT_IN_MODEL`): "
              f"{sum(1 for v in NOT_IN_MODEL.values() if v == 'живая лента')} новостных — потому что "
              f"лента живая и на чужой машине даёт другие значения, и "
              f"{sum(1 for v in NOT_IN_MODEL.values() if v == 'знак против смысла')} — потому что их "
              "коэффициент устойчиво получается обратным смыслу признака (раздел «Устойчивость к свежей "
              "новости»). Список с причинами:",
              "", "| Признак | Смысл | Причина |", "|---|---|---|"]
    for n, why in NOT_IN_MODEL.items():
        lines.append(f"| `{n}` | {FEATURE_RU.get(n, n)} | {why} |")
    lines += ["",
              "",
              "## Проверка на живых терминах (вне датасета)",
              "",
              "Признаки считаются по сети скриптом `predict_stage1.py --no-evidence`. Этих названий нет в "
              "словаре терминов, поэтому поисковый термин строит YandexGPT Pro: для модели на ручных "
              "`query_en` — старым промптом, для двух остальных — промптом v3 "
              "(`data/model/translate_prompt.txt`). Термин приведён в таблице: ряд считается именно по "
              "нему. Три колонки вероятностей — три поколения модели: ручные `query_en` (до 17.09.2026), "
              "термины v3 со 107 признаками (17.09) и текущая модель без новостных признаков (18.09)."
              + ("" if is_main else " Таблица относится к основной модели этапа 1 "
                 "(`data/model/stage1.joblib`), а не к варианту из этого отчёта."),
              "",
              f"| Название | Ожидание | Термин (старый промпт) | P на ручных `query_en` "
              f"(порог {LIVE_THRESHOLDS['current']:.2f}) | Термин (промпт v3) | P со 107 признаками "
              f"(порог {LIVE_THRESHOLDS['v107']:.2f}) | P текущей модели (порог {LIVE_THRESHOLDS['now']:.2f}) |",
              "|---|---|---|---:|---|---:|---:|"]
    for term, exp, q_old, p_old, q_new, p_107, p_new in LIVE_CHECK:
        lines.append(f"| {term} | {'слабый сигнал' if exp else 'зрелая'} | {q_old} | {p_old:.3f} | "
                     f"{q_new} | {p_107:.3f} | {p_new:.3f} |")
    lines += ["",
              f"Верно: на ручных `query_en` — {old_ok} из {len(LIVE_CHECK)}, со 107 признаками — "
              f"{v107_ok} из {len(LIVE_CHECK)}, текущая модель — {now_ok} из {len(LIVE_CHECK)} "
              "(замер 18.09.2026, тот же скрипт и тот же промпт). "
              "Модель на ручных `query_en` хоронила живые термины («agentic payments» 0,002): у 63 из 100 "
              "позитивов `query_en` был описанием, по которому не находилось ни одного источника, и «термин "
              "нашёлся, и недавно» в обучении встречался почти только у негативов. Модель со 107 признаками "
              "ошибалась там, где решали новости: «co-packaged optics» 0,447 — ниже порога, «federated "
              "learning» 0,509 — ложный «сигнал». Без новостных признаков обе ошибки ушли: 0,964 и 0,311. "
              "Видно это и в объяснении: «технология моложе 4 лет: статьи TechCrunch» теперь даёт +1,05 "
              "к логиту, а не минус, как раньше.",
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
            # Относительно корня репозитория: абсолютный путь с машины, где шло
            # обучение, уезжает в открытый репозиторий и в /api/model.
            "features": rel_to_root(args.features), "model": model_label, "n": int(len(y)),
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
            "min_recall": MIN_RECALL,
            "not_in_model": NOT_IN_MODEL,
            "sign_violations": violations,
            "recall_on_100_signals": float(recall_100),
            "fresh_document_check": fresh,
            "variants": {t: {k: v for k, v in val.items()} for t, val in variants.items()},
            "cold_probe": COLD_PROBE,
            "oof": {r["id"]: float(pp) for r, pp in zip(rows, p)},
            "errors": errors,
            "top_coefficients": coefs[:25],
        }, ensure_ascii=False, indent=1))
        print(f"метрики: {metrics_out}")


if __name__ == "__main__":
    main()
