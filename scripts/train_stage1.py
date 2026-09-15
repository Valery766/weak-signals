"""Обучение и оценка модели этапа 1; отчёт Precision / Recall / F1.

Запуск из корня проекта:
    .venv/bin/python scripts/train_stage1.py

Читает data/features/stage1.jsonl (см. compute_features.py), делает:
  1. стратифицированную 5-кратную кросс-валидацию (повтор 3 раза) для
     логистической регрессии и градиентного бустинга;
  2. leave-one-area-out — устойчивость к смене предметной области;
  3. подбор порога по F1 на out-of-fold вероятностях;
  4. обучение финальной модели на всех данных, сохранение в data/model/;
  5. отчёт docs/model-report.md с метриками и коэффициентами.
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

from ws.model import (Stage1Model, load_matrix, make_gbm,  # noqa: E402
                      make_logreg)

FEATURES = ROOT / "data" / "features" / "stage1.jsonl"
REPORT = ROOT / "docs" / "model-report.md"


def metrics(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
    }


def cv_oof(make, X, y, n_splits=5, n_repeats=3) -> np.ndarray:
    """Out-of-fold вероятности, усреднённые по повторам."""
    oof = np.zeros((n_repeats, len(y)))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    for k, (tr, te) in enumerate(cv.split(X, y)):
        m = make()
        m.fit(X[tr], y[tr])
        oof[k // n_splits, te] = m.predict_proba(X[te])[:, 1]
    return oof.mean(axis=0)


def leave_one_area_out(make, X, y, areas) -> dict[str, dict]:
    out = {}
    areas = np.array(areas)
    for a in sorted(set(areas)):
        tr, te = areas != a, areas == a
        if len(set(y[te])) < 2:
            continue
        m = make()
        m.fit(X[tr], y[tr])
        out[a] = metrics(y[te], m.predict_proba(X[te])[:, 1])
    return out


def fmt(m: dict) -> str:
    return " | ".join(f"{m[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))


def main() -> None:
    X, y, areas, rows = load_matrix(FEATURES)
    print(f"примеров: {len(y)} (позитивов {int(y.sum())}, негативов {int((1 - y).sum())}), признаков: {X.shape[1]}")

    results = {}
    for name, make in (("Логистическая регрессия", lambda: make_logreg()),
                       ("Градиентный бустинг", make_gbm)):
        p = cv_oof(make, X, y)
        results[name] = {"oof": p, "m05": metrics(y, p)}
        print(f"{name:26s} acc/prec/rec/F1/AUC = {fmt(results[name]['m05'])}")

    # Порог по F1 на out-of-fold вероятностях регрессии.
    p = results["Логистическая регрессия"]["oof"]
    best_thr, best_f1 = 0.5, -1
    for thr in np.arange(0.3, 0.71, 0.02):
        f = f1_score(y, (p >= thr).astype(int))
        if f > best_f1:
            best_thr, best_f1 = float(thr), f
    m_thr = metrics(y, p, best_thr)
    print(f"порог {best_thr:.2f}: {fmt(m_thr)}")

    loao = leave_one_area_out(lambda: make_logreg(), X, y, areas)
    for a, m in loao.items():
        print(f"  без области «{a}»: {fmt(m)}")

    # Ошибки out-of-fold — для ручного разбора.
    errors = [(r["id"], r["name_en"], int(r["label"]), round(float(pp), 3))
              for r, pp in zip(rows, p) if int(pp >= best_thr) != int(r["label"])]

    final = make_logreg()
    final.fit(X, y)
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
        "",
        "| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} (порог 0.5) | {fmt(r['m05']).replace(' | ', ' | ')} |")
    lines.append(f"| Логистическая регрессия (порог {best_thr:.2f}) | {fmt(m_thr)} |")
    lines += ["", "## Устойчивость к смене области (leave-one-area-out, регрессия)", "",
              "| Область вне обучения | Accuracy | Precision | Recall | F1 | ROC-AUC |", "|---|---|---|---|---|---|"]
    for a, m in loao.items():
        lines.append(f"| {a} | {fmt(m)} |")
    lines += ["", "## Самые весомые признаки (коэффициенты регрессии, стандартизованные признаки)", "",
              "| Признак | Смысл | Коэффициент |", "|---|---|---|"]
    for c in coefs[:25]:
        lines.append(f"| `{c['feature']}` | {c['ru']} | {c['coef']:+.3f} |")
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
