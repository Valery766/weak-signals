"""Сравнение вариантов поисковых терминов этапа 1 (current / expert / inference / inference_v3).

Для каждой модели (обучена `train_stage1.py --metrics-out` на признаках своего
варианта терминов) и каждого «пути терминов на проверке» сводит:

1. CV 5×3 и leave-one-area-out — из метрик обучения;
2. утечку формы: AUC числа слов термина, долю строк, где ряд пуст во всех
   источниках, и AUC out-of-fold внутри корзин длины термина (1–2, 3, 4+ слова);
3. проверку «как у организаторов» — csv от `predict_stage1.py --model …
   [--prompt …]`: recall на xlsx организаторов (доля «слабый сигнал»), доля
   ложных «сигналов» на наших негативах, живые термины, пограничные случаи;
   для путей без csv (термины «чистой машины», полученные мимо кэша LLM)
   модель применяется прямо к признакам — это тот же `Stage1Model.predict`;
4. перекрёстную out-of-fold проверку: те же разбиения CV 5×3, модель учится
   на признаках своего варианта (обучающие фолды, те же веса и C), а отложенный
   фолд предсказывает по признакам пути проверки. Это честная оценка строки,
   которой не было в обучении: xlsx-проверка идёт по тем же 100 строкам, на
   которых модель училась (так же будет и у организаторов).

    .venv/bin/python scripts/compare_term_variants.py \\
        --model inference_v3 --model expert \\
        --path prompt3=data/features/stage1.jsonl,__prompt_v3_ \\
        --out data/model/checks/compare.json

Так выглядит запуск на том, что осталось в репозитории. Полный прогон
17.09.2026 (четыре варианта и четыре пути терминов, включая «чистую машину»
мимо кэша LLM) сохранён в `data/model/checks/compare.json`; команда, которой
он получен, — в `docs/agent-reports/2026-09-17-terms-retrain.md`.

Файлы модели: `data/features/stage1_<имя>.jsonl`, `data/model/stage1_<имя>.joblib`,
`data/model/stage1_<имя>-metrics.json`. У двух вариантов, оставшихся в
репозитории, это канонические имена: `inference_v3` → `stage1.jsonl`,
`stage1.joblib`, `stage1-metrics.json`; `expert` → `stage2.*`. Файлы остальных
вариантов (current, inference) удалены 17.09.2026 вместе с их признаками —
скрипт скажет, чего не хватает, а как их пересоздать, написано в
`docs/agent-reports/2026-09-17-terms-retrain.md`.
Csv проверок: `<checks-dir>/<модель><префикс>{xlsx,neg,live,hard}.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_stage1 import C_LOGREG, WEIGHT_ALPHA  # noqa: E402
from ws.features import COUNT_SOURCES, to_vector  # noqa: E402
from ws.model import Stage1Model, breadth_weights, make_logreg  # noqa: E402

CHECKS = ROOT / "data" / "model" / "checks"
SIGNAL = "слабый сигнал"
# Живые термины (не из датасета) и ожидаемый ответ.
LIVE_EXPECT = {"agentic payments": 1, "co-packaged optics": 1, "stablecoin settlement rails": 1,
               "know your agent": 1, "vision language action model": 1, "machine unlearning": 1,
               "federated learning": 0, "blockchain": 0, "robotic process automation": 0, "open banking": 0}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def word_bucket(term: str) -> str:
    n = len(term.split())
    return "1–2" if n <= 2 else ("3" if n == 3 else "4+")


def all_empty(f: dict) -> bool:
    return sum(f.get(f"{k}_present", 0) for k in COUNT_SOURCES) == 0


def auc_within_buckets(rows: list[dict], p: dict[str, float]) -> dict:
    """AUC внутри корзин длины термина и средневзвешенная по числу строк."""
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(word_bucket(r["query_en"]), []).append((int(r["label"]), p[r["id"]]))
    out, num, den = {}, 0.0, 0
    for b, pairs in sorted(by.items()):
        y = [a for a, _ in pairs]
        s = [c for _, c in pairs]
        pos = sum(y)
        if 0 < pos < len(y):
            auc = float(roc_auc_score(y, s))
            out[b] = {"n": len(y), "pos": pos, "auc": auc}
            num += auc * len(y)
            den += len(y)
        else:
            out[b] = {"n": len(y), "pos": pos, "auc": None}
    return {"buckets": out, "weighted_auc": (num / den) if den else None, "covered": den}


def cross_path(train_rows: list[dict], check: dict[str, dict], threshold: float,
               seed: int = 42) -> dict:
    """OOF: учимся на признаках варианта, предсказываем признаки пути проверки."""
    X = np.array([to_vector(r["features"]) for r in train_rows])
    y = np.array([int(r["label"]) for r in train_rows])
    names = Stage1Model(make_logreg()).names
    w = breadth_weights(X, y, names, WEIGHT_ALPHA)
    ids = [r["id"] for r in train_rows]
    has = np.array([i in check for i in ids])
    Xc = np.array([to_vector(check[i]["features"]) if i in check else [0.0] * X.shape[1] for i in ids])
    n_rep = 3
    oof = np.zeros((n_rep, len(y)))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=seed)
    for k, (tr, te) in enumerate(cv.split(X, y)):
        m = make_logreg(C_LOGREG)
        m.fit(X[tr], y[tr], clf__sample_weight=w[tr])
        oof[k // 5, te] = m.predict_proba(Xc[te])[:, 1]
    p = oof.mean(axis=0)
    pos = has & (y == 1)
    neg = has & (y == 0)
    res = {
        "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
        "recall": float((p[pos] >= threshold).mean()) if pos.any() else None,
        "fpr": float((p[neg] >= threshold).mean()) if neg.any() else None,
    }
    if pos.any() and neg.any():
        sel = pos | neg
        res["accuracy"] = float(((p[sel] >= threshold).astype(int) == y[sel]).mean())
        res["roc_auc"] = float(roc_auc_score(y[sel], p[sel]))
    return res


def confusion(pos_sig: list[bool], neg_sig: list[bool]) -> dict:
    tp, fp = sum(pos_sig), sum(neg_sig)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / len(pos_sig)
    return {"recall": rec, "fpr": fp / len(neg_sig), "n_neg": len(neg_sig),
            "accuracy": (tp + len(neg_sig) - fp) / (len(pos_sig) + len(neg_sig)),
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


# Канонические файлы двух вариантов, которые остались в репозитории.
CANONICAL = {"inference_v3": ("features/stage1.jsonl", "model/stage1.joblib", "model/stage1-metrics.json"),
             "expert": ("features/stage2.jsonl", "model/stage2.joblib", "model/stage2-metrics.json")}


def variant_files(name: str) -> tuple[Path, Path, Path]:
    """Признаки, модель и метрики варианта — с понятной ошибкой, если файлов нет."""
    rel = CANONICAL.get(name) or (f"features/stage1_{name}.jsonl", f"model/stage1_{name}.joblib",
                                  f"model/stage1_{name}-metrics.json")
    out = tuple(ROOT / "data" / r for r in rel)
    missing = [str(f.relative_to(ROOT)) for f in out if not f.exists()]
    if missing:
        raise SystemExit(f"вариант «{name}»: нет файлов {', '.join(missing)}. Варианты current и inference "
                         f"удалены 17.09.2026; как их пересоздать — docs/agent-reports/"
                         f"2026-09-17-terms-retrain.md")
    return out


def evaluate(name: str, paths: dict[str, tuple[Path, str | None]], checks_dir: Path, hard: list[dict]) -> dict:
    feats, model_file, metrics_file = variant_files(name)
    rows = read_jsonl(feats)
    met = json.loads(metrics_file.read_text())
    model = Stage1Model.load(model_file)
    thr = model.threshold
    y = np.array([r["label"] for r in rows])
    words = np.array([len(r["query_en"].split()) for r in rows])
    empty = np.array([all_empty(r["features"]) for r in rows])
    v = {
        "features": str(feats.relative_to(ROOT)), "threshold": thr,
        "words_pos": float(words[y == 1].mean()), "words_neg": float(words[y == 0].mean()),
        "auc_words": float(roc_auc_score(y, words)),
        "all_empty_pos": float(empty[y == 1].mean()), "all_empty_neg": float(empty[y == 0].mean()),
        "cv": met["cv_at_threshold"], "loao": met["loao"], "loao_mean": met["loao_mean"],
        "loao_min_accuracy": met["loao_min_accuracy"], "seed_accuracy": met["seed_accuracy"],
        "auc_by_length": auc_within_buckets(rows, met["oof"]), "paths": {},
    }
    for pname, (fpath, prefix) in paths.items():
        check = {r["id"]: r for r in read_jsonl(fpath)}
        pv: dict = {"cross_oof": cross_path(rows, check, thr)}
        if prefix is None:
            ps = {i: model.predict(r["features"]).probability for i, r in check.items()}
            pv["org"] = confusion([ps[i] >= thr for i, r in check.items() if r["label"] == 1],
                                  [ps[i] >= thr for i, r in check.items() if r["label"] == 0])
        else:
            x = read_csv(checks_dir / f"{name}{prefix}xlsx.csv")
            n = read_csv(checks_dir / f"{name}{prefix}neg.csv")
            if x and n:
                pv["org"] = confusion([r["Вердикт"] == SIGNAL for r in x], [r["Вердикт"] == SIGNAL for r in n])
                pv["org"]["missed"] = [(r["Технология"][:70], r["Поисковый термин"], float(r["P(слабый сигнал)"]))
                                       for r in x if r["Вердикт"] != SIGNAL]
                pv["org"]["false_signals"] = [(r["Технология"][:60], r["Поисковый термин"], float(r["P(слабый сигнал)"]))
                                              for r in n if r["Вердикт"] == SIGNAL]
            live = read_csv(checks_dir / f"{name}{prefix}live.csv")
            if live:
                pv["live"] = [(r["Технология"], r["Поисковый термин"], float(r["P(слабый сигнал)"])) for r in live]
                pv["live_correct"] = sum((float(r["P(слабый сигнал)"]) >= thr) == bool(LIVE_EXPECT[r["Технология"]])
                                         for r in live if r["Технология"] in LIVE_EXPECT)
            h = read_csv(checks_dir / f"{name}{prefix}hard.csv")
            if h and hard and len(h) == len(hard):
                exp = [int(r["expected"]) for r in hard]
                sig = [r["Вердикт"] == SIGNAL for r in h]
                pv["hard"] = {"n": len(h), "signal_share": sum(sig) / len(sig),
                              "accuracy": sum(int(a) == b for a, b in zip(sig, exp)) / len(h),
                              "recall": sum(a for a, b in zip(sig, exp) if b) / max(sum(exp), 1),
                              "fpr": sum(a for a, b in zip(sig, exp) if not b) / max(len(exp) - sum(exp), 1)}
        v["paths"][pname] = pv
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="имя варианта: current, expert, …")
    ap.add_argument("--path", action="append", required=True,
                    help="имя=признаки.jsonl[,префикс csv] — путь терминов на проверке")
    ap.add_argument("--checks-dir", default=str(CHECKS))
    ap.add_argument("--hard", default=str(ROOT / "data" / "dataset" / "hard_cases.jsonl"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    paths: dict[str, tuple[Path, str | None]] = {}
    for spec in args.path:
        pname, _, rest = spec.partition("=")
        fpath, _, prefix = rest.partition(",")
        paths[pname] = (Path(fpath), prefix if "," in rest else None)
    hard = read_jsonl(Path(args.hard)) if args.hard and Path(args.hard).exists() else []
    report = {m: evaluate(m, paths, Path(args.checks_dir), hard) for m in args.model}

    def f3(x):
        return "—" if x is None else f"{x:.3f}"

    for m, v in report.items():
        cv = v["cv"]
        print(f"\n### {m}: порог {v['threshold']:.2f}; слов {v['words_pos']:.2f}/{v['words_neg']:.2f}, "
              f"AUC(слова) {v['auc_words']:.3f}; пусто везде {v['all_empty_pos']:.2f}/{v['all_empty_neg']:.2f}")
        print(f"  CV acc {f3(cv['accuracy'])} P {f3(cv['precision'])} R {f3(cv['recall'])} F1 {f3(cv['f1'])} "
              f"AUC {f3(cv['roc_auc'])} | LOAO acc {f3(v['loao_mean']['accuracy'])} R {f3(v['loao_mean']['recall'])} "
              f"AUC {f3(v['loao_mean']['roc_auc'])} min {f3(v['loao_min_accuracy'])} | "
              f"AUC в корзинах длины {f3(v['auc_by_length']['weighted_auc'])}")
        for p, pv in v["paths"].items():
            org, co = pv.get("org", {}), pv["cross_oof"]
            line = (f"  [{p}] xlsx R {f3(org.get('recall'))} FPR {f3(org.get('fpr'))} acc {f3(org.get('accuracy'))} "
                    f"| OOF R {f3(co['recall'])} FPR {f3(co['fpr'])} acc {f3(co.get('accuracy'))} AUC {f3(co.get('roc_auc'))}")
            if "live_correct" in pv:
                line += f" | живые {pv['live_correct']}/10"
            if "hard" in pv:
                hd = pv["hard"]
                line += f" | пограничные acc {hd['accuracy']:.3f}, доля «сигналов» {hd['signal_share']:.2f}"
            print(line)
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"\nсохранено: {args.out}")


if __name__ == "__main__":
    main()
