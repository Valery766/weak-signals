"""Дешёвый зонд вариантов поисковых терминов до полного пересчёта признаков.

Для каждого варианта терминов (current = прежние ручные термины query_en_v1, inference =
data/dataset/terms_inference.json, expert = data/dataset/terms_expert.json)
и каждой из 256 строк берёт ряд OpenAlex по точной фразе за 2019–2026
(`title_and_abstract.search:"фраза"`, group_by=publication_year) через
существующий `OpenAlexSource.year_counts` — тот же ключ дискового кэша
`yc|phrase-v2|…`, что и при расчёте признаков, поэтому всё скачанное здесь
пригодится полному пересчёту.

Если дневной бюджет ключа исчерпан, клиент переходит в анонимный пул
(api_key пустой) и делает паузу между сетевыми вызовами.

    .venv/bin/python scripts/probe_terms.py [--out data/dataset/terms_probe_openalex.json]
                                            [--stats stats.json] [--variant имя=путь.json ...]

Выход: {"years": [...], "variants": {имя: {id: {"term", "label", "counts"}}}}
и сводная таблица в stdout (JSON со статистикой — в --stats).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# Потолок расхода OpenAlex — «на пользовательский запрос» (см. ws.openalex):
# офлайновому пересчёту он бессмыслен, здесь терминов десятки тысяч, а не
# один вопрос жюри. Снимаем до импорта ws.*, где потолок читается.
os.environ.setdefault("WS_OPENALEX_MAX", "0")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ws.openalex import OpenAlex  # noqa: E402
from ws.sources.base import SERIES_VERSION, clean_term, normalize  # noqa: E402
from ws.sources.openalex_src import OpenAlexSource  # noqa: E402

DATASET = ROOT / "data" / "dataset"
YEARS = list(range(2019, 2027))
RECENT = (2025, 2026)


def _load_terms(path: Path) -> dict[str, str]:
    """{id: термин} или {id: {"term": термин, ...}}."""
    raw = json.load(open(path, encoding="utf-8"))
    return {k: (v["term"] if isinstance(v, dict) else v) for k, v in raw.items()}


def load_variants(extra: list[str] | None = None) -> tuple[dict[str, int], dict[str, dict[str, str]]]:
    rows = [json.loads(line) for f in ("positives", "negatives")
            for line in open(DATASET / f"{f}.jsonl", encoding="utf-8")]
    labels = {r["id"]: int(r["label"]) for r in rows}
    # С 17.09.2026 query_en в датасете — термин v3; прежние ручные термины
    # лежат в query_en_v1, и «current» означает именно их.
    current = {r["id"]: (r.get("query_en_v1") or r["query_en"]) for r in rows}
    inference = json.load(open(DATASET / "terms_inference.json", encoding="utf-8"))
    expert = {k: v["term"] for k, v in
              json.load(open(DATASET / "terms_expert.json", encoding="utf-8")).items()}
    variants = {"current": current, "inference": inference, "expert": expert}
    for spec in extra or []:                 # --variant имя=путь/к/terms.json
        name, _, path = spec.partition("=")
        variants[name] = _load_terms(ROOT / path if not Path(path).is_absolute() else Path(path))
    for name, d in variants.items():
        assert set(d) == set(labels), f"{name}: ключи не совпадают с датасетом"
    return labels, variants


def make_source() -> tuple[OpenAlexSource, bool]:
    client = OpenAlex()
    anon = False
    try:
        rem = client.remaining()
        if client.api_key and float(rem.get("remaining_usd") or 0) <= 0:
            client.api_key = ""
            anon = True
            print(f"ключ OpenAlex исчерпан → анонимный пул: {client.remaining()}")
        else:
            print(f"OpenAlex: {rem}")
    except Exception as e:  # сеть недоступна — работаем только из кэша
        print(f"OpenAlex remaining: {e}")
    return OpenAlexSource(client=client), anon


def fetch_all(src: OpenAlexSource, terms: list[str], pause: float) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    net = errors = 0
    pending = list(dict.fromkeys(clean_term(t) for t in terms))
    for attempt in range(3):
        failed = []
        for i, t in enumerate(pending, 1):
            cached = src.cache.get(f"yc|{SERIES_VERSION}|{t}") is not None
            got = src.year_counts(t, YEARS)
            if not got:                       # {} = ошибка сети (ноль вернулся бы словарём нулей)
                failed.append(t)
                errors += 1
            else:
                out[t] = got
            if not cached:
                net += 1
                time.sleep(pause * (attempt + 1))
                if net % 50 == 0:
                    print(f"  сеть: {net} вызовов, ошибок {errors}")
        pending = failed
        if not pending:
            break
        print(f"  повтор {attempt + 1}: {len(pending)} терминов")
        time.sleep(10)
    print(f"сетевых вызовов OpenAlex: {net}, ошибок: {errors}, не получено: {len(pending)}")
    for t in pending:
        print(f"  НЕ ПОЛУЧЕНО: {t}")
    return out


def words_ws(t: str) -> int:
    return len(t.split())


def words_norm(t: str) -> int:
    return len(normalize(t).split())


def auc_ci(y: np.ndarray, x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    auc = roc_auc_score(y, x)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(roc_auc_score(y[idx], x[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auc), float(lo), float(hi)


def format_matrix(terms: list[str]) -> np.ndarray:
    """Только форма записи термина, без смысла: длина, дефисы, цифры, аббревиатуры."""
    feats = []
    for t in terms:
        toks = t.split()
        feats.append([
            len(toks),
            words_norm(t),
            len(t),
            len(t) / max(len(toks), 1),
            t.count("-"),
            sum(ch.isdigit() for ch in t),
            sum(1 for w in toks if len(w) >= 2 and w.isupper()),
        ])
    return np.array(feats, dtype=float)


def stats(labels: dict[str, int], terms: dict[str, str], series: dict[str, dict[int, int]]) -> dict:
    ids = sorted(labels)
    y = np.array([labels[i] for i in ids])
    tt = [terms[i] for i in ids]
    counts = [series.get(clean_term(terms[i])) for i in ids]
    ok = np.array([c is not None for c in counts])
    total = np.array([sum(c.values()) if c else np.nan for c in counts], dtype=float)
    recent = np.array([sum(c.get(yr, 0) for yr in RECENT) if c else np.nan for c in counts], dtype=float)
    ww = np.array([words_ws(t) for t in tt], dtype=float)
    wn = np.array([words_norm(t) for t in tt], dtype=float)
    ch = np.array([len(t) for t in tt], dtype=float)

    res: dict = {"missing": int((~ok).sum())}
    for cls, name in ((1, "pos"), (0, "neg")):
        m = (y == cls) & ok
        tot = total[m]
        nonempty = tot > 0
        rs = recent[m][nonempty] / tot[nonempty]
        res[name] = {
            "n": int(m.sum()),
            "empty_share": float(np.mean(tot == 0)),
            "lt5_share": float(np.mean(tot < 5)),
            "lt20_share": float(np.mean(tot < 20)),
            "median_total": float(np.median(tot)),
            "median_total_nonempty": float(np.median(tot[nonempty])) if nonempty.any() else 0.0,
            "p25_total": float(np.percentile(tot, 25)),
            "p75_total": float(np.percentile(tot, 75)),
            "mean_words": float(ww[y == cls].mean()),
            "mean_words_norm": float(wn[y == cls].mean()),
            "mean_chars": float(ch[y == cls].mean()),
            "median_recent_share_nonempty": float(np.median(rs)) if len(rs) else float("nan"),
        }
    res["auc_words"] = auc_ci(y, ww)
    res["auc_words_norm"] = auc_ci(y, wn)
    res["auc_chars"] = auc_ci(y, ch)
    res["corr_words_label"] = float(np.corrcoef(ww, y)[0, 1])
    m = ok
    res["auc_log_total"] = auc_ci(y[m], np.log1p(total[m]))
    res["auc_empty"] = float(roc_auc_score(y[m], (total[m] == 0).astype(float)))
    ne = ok & (np.nan_to_num(total) > 0)
    res["auc_recent_share_nonempty"] = float(roc_auc_score(y[ne], recent[ne] / total[ne])) if len(set(y[ne])) == 2 else float("nan")
    res["n_nonempty"] = int(ne.sum())
    # Корреляция длины термина с объёмом: механизм, через который форма уходит в признаки.
    res["spearman_words_logtotal"] = float(spearmanr(ww[m], total[m]).statistic)
    # Классификатор только на форме записи — верхняя оценка утечки формата.
    X = format_matrix(tt)
    aucs = []
    for rep in range(3):
        cvr = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=rep)
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                              X, y, cv=cvr, method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, p))
    res["auc_format_model_cv"] = float(np.mean(aucs))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATASET / "terms_probe_openalex.json"))
    ap.add_argument("--stats", default="")
    ap.add_argument("--pause", type=float, default=0.4)
    ap.add_argument("--variant", action="append", default=[],
                    help="дополнительный вариант: имя=путь к {id: термин} (можно несколько раз)")
    args = ap.parse_args()

    labels, variants = load_variants(args.variant)
    src, anon = make_source()
    all_terms = [t for d in variants.values() for t in d.values()]
    series = fetch_all(src, all_terms, args.pause if anon else 0.1)

    dump = {"years": YEARS, "source": "OpenAlex title_and_abstract.search:\"фраза\"",
            "variants": {}}
    for name, d in variants.items():
        dump["variants"][name] = {
            i: {"term": d[i], "label": labels[i],
                "counts": [series.get(clean_term(d[i]), {}).get(yr) for yr in YEARS]}
            for i in sorted(labels)}
    Path(args.out).write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ряды → {args.out}")

    all_stats = {name: stats(labels, d, series) for name, d in variants.items()}
    if args.stats:
        Path(args.stats).write_text(json.dumps(all_stats, ensure_ascii=False, indent=1), encoding="utf-8")

    def f(x: float, n: int = 2) -> str:
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}"

    for name, s in all_stats.items():
        p, n = s["pos"], s["neg"]
        print(f"\n== {name} (не получено: {s['missing']})")
        print(f"  пустых: поз {f(p['empty_share'])}  нег {f(n['empty_share'])}   "
              f"<5: {f(p['lt5_share'])} / {f(n['lt5_share'])}")
        print(f"  медиана объёма: поз {p['median_total']:.0f}  нег {n['median_total']:.0f}  "
              f"(непустые {p['median_total_nonempty']:.0f} / {n['median_total_nonempty']:.0f})")
        print(f"  слов: поз {f(p['mean_words'])}  нег {f(n['mean_words'])}  "
              f"AUC(слова) {f(s['auc_words'][0], 3)} [{f(s['auc_words'][1], 3)}; {f(s['auc_words'][2], 3)}]  "
              f"AUC(слова, normalize) {f(s['auc_words_norm'][0], 3)}  AUC(символы) {f(s['auc_chars'][0], 3)}")
        print(f"  AUC(форма, CV) {f(s['auc_format_model_cv'], 3)}  AUC(log объём) {f(s['auc_log_total'][0], 3)}  "
              f"AUC(пустой) {f(s['auc_empty'], 3)}  AUC(доля 2025–26 | непустые, n={s['n_nonempty']}) "
              f"{f(s['auc_recent_share_nonempty'], 3)}  ρ(слова, объём) {f(s['spearman_words_logtotal'], 3)}")


if __name__ == "__main__":
    main()
