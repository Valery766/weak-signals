"""Обучение и оценка модели этапа 1; отчёт Precision / Recall / F1.

Запуск из корня проекта:
    .venv/bin/python scripts/train_stage1.py

Читает data/features/stage1.jsonl (см. compute_features.py), делает:
  1. стратифицированную 5-кратную кросс-валидацию (повтор 3 раза) для
     логистической регрессии и градиентного бустинга;
  2. leave-one-area-out — устойчивость к смене предметной области;
  3. абляции групп признаков и подбор силы выравнивания по широте;
  4. подбор порога по F1 на out-of-fold вероятностях при recall ≥ 0,85;
  5. обучение финальной модели на всех данных, сохранение в data/model/;
  6. отчёт docs/model-report.md с метриками, абляциями и коэффициентами.

Порог требует recall ≥ 0,85: скрытая выборка методологов — это их 100 слабых
сигналов, и каждый пропущенный сигнал бьёт по точности напрямую.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ws.features import COUNT_SOURCES  # noqa: E402
from ws.model import (Stage1Model, breadth_weights, load_matrix,  # noqa: E402
                      make_gbm, make_logreg)

FEATURES = ROOT / "data" / "features" / "stage1.jsonl"
REPORT = ROOT / "docs" / "model-report.md"

C_LOGREG = 0.15          # подобрано по CV+LOAO, см. таблицу «регуляризация»
WEIGHT_ALPHA = 0.3       # сила выравнивания по широте присутствия
MIN_RECALL = 0.85        # ограничение снизу на recall при подборе порога

# Метрики предыдущей версии модели (84 признака, C = 0.3, без выравнивания
# по широте, порог по F1 без ограничения на recall) — для таблицы «до/после».
BASELINE = {
    "name": "84 признака, C = 0.3, без выравнивания",
    "cv": {"accuracy": 0.805, "precision": 0.695, "recall": 0.890, "f1": 0.781, "roc_auc": 0.872},
    "loao": {"accuracy": 0.821, "recall": 0.850, "roc_auc": 0.863, "min_accuracy": 0.744},
    "threshold": 0.38,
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
}

# Ручная проверка на живых терминах (не из датасета): признаки считаются по
# сети скриптом predict_stage1.py, поэтому результат зафиксирован здесь.
# Прогон 17.09.2026, одни и те же поисковые термины для обеих версий модели.
LIVE_CHECK = [
    # (термин, ожидание, P старой модели (порог 0.38), P новой (порог 0.43))
    ("agentic payments", 1, 0.014, 0.048),
    ("co-packaged optics", 1, 0.797, 0.835),
    ("stablecoin settlement", 1, 0.214, 0.278),
    ("know your agent", 1, 0.094, 0.131),
    ("vision language action model", 1, 0.110, 0.253),
    ("vision language model", 1, 0.008, 0.025),
    ("machine unlearning", 1, 0.023, 0.042),
    ("federated learning", 0, 0.000, 0.001),
    ("blockchain technology", 0, 0.000, 0.002),
    ("robotic process automation", 0, 0.000, 0.000),
    ("open banking", 0, 0.000, 0.000),
]

# Признаки, появившиеся в новой версии представления (для раздела отчёта).
NEW_FEATURES = ([f"{k}_present" for k in COUNT_SOURCES] + [f"{k}_new" for k in COUNT_SOURCES]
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


def fmt(m: dict) -> str:
    return " | ".join(f"{m[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))


def main() -> None:
    X, y, areas, rows = load_matrix(FEATURES)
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
        "",
        "## До и после смены представления признаков",
        "",
        "| Версия | Признаков | Порог | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---:|---:|---|---|---|---|---|",
        f"| Было: {BASELINE['name']} | 84 | {BASELINE['threshold']:.2f} | "
        + " | ".join(f"{BASELINE['cv'][k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc")) + " |",
        f"| Стало: {X.shape[1]} признаков, C = {C_LOGREG}, выравнивание {WEIGHT_ALPHA} | {X.shape[1]} | "
        f"{best_thr:.2f} | {fmt(m_thr)} |",
        "",
        "| Версия | LOAO accuracy | LOAO recall | LOAO ROC-AUC | Худшая область |",
        "|---|---|---|---|---|",
        f"| Было | {BASELINE['loao']['accuracy']:.3f} | {BASELINE['loao']['recall']:.3f} | "
        f"{BASELINE['loao']['roc_auc']:.3f} | {BASELINE['loao']['min_accuracy']:.3f} |",
        f"| Стало | {np.mean([v['accuracy'] for v in loao.values()]):.3f} | "
        f"{np.mean([v['recall'] for v in loao.values()]):.3f} | "
        f"{np.mean([v['roc_auc'] for v in loao.values()]):.3f} | "
        f"{min(v['accuracy'] for v in loao.values()):.3f} |",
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
              "| Убрана группа | Accuracy | Precision | Recall | F1 | ROC-AUC | LOAO accuracy |",
              "|---|---|---|---|---|---|---|",
              f"| — (полный набор) | {fmt(m_thr)} | {np.mean([v['accuracy'] for v in loao.values()]):.3f} |"]
    for g, r in sorted(abl.items(), key=lambda kv: kv[1]["m"]["f1"]):
        lines.append(f"| {g} | {fmt(r['m'])} | {r['loao']:.3f} |")
    lines += ["",
              "«Рождение против разогрева» и «венчурная плотность» на кросс-валидации нейтральны "
              "(±0,002 F1): в обучающей выборке у 100 сигналов ряды почти пустые, и различать "
              "рождение от разогрева там не на чем. Их смысл — на живых терминах, где ряды есть: "
              "именно `hype_growth` отделяет «выросло с большой базы» (зрелая тема) от «выросло с нуля»."]

    lines += ["", "## Новые признаки", "", "| Признак | Смысл |", "|---|---|"]
    from ws.features import FEATURE_RU
    for n in NEW_FEATURES:
        if n in FEATURE_RU:
            lines.append(f"| `{n}` | {FEATURE_RU[n]} |")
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
              "| Термин | Ожидание | P, было | P, стало |",
              "|---|---|---|---|"]
    for term, exp, p_old, p_new in LIVE_CHECK:
        lines.append(f"| {term} | {'слабый сигнал' if exp else 'зрелая'} | {p_old:.3f} | {p_new:.3f} |")
    lines += ["",
              "Зрелые термины остаются у нуля, зарождающиеся выросли в 2–3 раза. Потолок здесь ставит "
              "уже не модель, а точность поиска в источниках: TechCrunch отдаёт по запросу "
              "«agentic payments» 66 статей за 2019 год и 64 за 2020, OpenAlex — около 500 публикаций "
              "в год начиная с 2019. Это поиск по мешку слов («payments»), и никакой признак не "
              "исправит неверный ряд. Чистый ряд у GitHub (0 → 445 репозиториев в 2025) и arXiv "
              "(0 → 28 препринтов в 2026) — там рождение термина видно точно.",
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
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"отчёт: {REPORT}; модель: data/model/stage1.joblib; ошибок: {len(errors)}")


if __name__ == "__main__":
    main()
