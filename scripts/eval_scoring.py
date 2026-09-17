"""Стадия, тренд и балл против разметки организаторов (100 сигналов датасета).

У каждого из 100 позитивов в `data/dataset/positives.jsonl` есть разметка
организаторов: `stage_points` (1–4, ведущая стадия), `trend_points` (1–3) и
`score` (стадия + тренд). Это вероятная скрытая разметка проверки. Скрипт
считает нашу оценку и сравнивает её с разметкой:

* **стадия** — `stage2.estimate_stage` по документам-подтверждениям
  (`stage2.evidence_for`, как в `predict_stage1.py`: без выборки этапа 2) по
  трём путям: термин из `terms_inference_v3.json` (путь проверки
  организаторов), `name_en` (длинное английское название) и их объединение;
  отдельно — ровно как в `predict_stage1.py` (нет документов → стадия по
  признакам `_stage_from_features`) и режим `--no-evidence`; с флагом
  `--with-companies` добавляется диагностический путь «термин + компании из
  разметки организаторов» (в `predict_stage1.py` компаний нет, см. отчёт, §7);
* **тренд** — `stage2.estimate_trend` по признакам двух наборов:
  `stage1.jsonl` (термины v3, путь проверки организаторов) и `stage2.jsonl`
  (ручные канонические короткие названия — вариант expert);
* **балл** — сумма, сравнивается с колонкой `score` организаторов.

Метрики: точное совпадение, в пределах ±1, MAE, взвешенная каппа Коэна
(квадратичная; 0 у константы), ρ Спирмена, матрица ошибок. Рядом — константа,
выбранная в тех же фолдах, потолок информации (гребневая регрессия на всех
признаках) и парный бутстреп разницы MAE.

Калибровка без подгонки под 100 строк. Семейства правил (`STAGE_GRID`,
`LADDER_GRID`, `TREND_GRID` и `stage2.stage_by_rule` /
`stage2.trend_by_rule`) заданы по словесным основаниям организаторов
(поля `why`, `stage_raw`, `trend_raw`). Пороги выбираются **внутри обучающих
фолдов**, отложенный фолд только предсказывается: вложенная CV 5×3
(стратификация по стадии) и leave-one-area-out. Критерий — MAE, при
равенстве больше точных совпадений; двумя процедурами: `min` (минимум MAE) и
`1se` (самое простое правило в пределах одной стандартной ошибки от лучшего —
правило Бреймана; ею выбраны итоговые константы). Итоговые пороги — тот же
выбор на всех 100 строках; скрипт сверяет их с `STAGE_RULE` и `TREND_RULE`
в `stage2.py`.

Подтверждения — сетевые (Google News, RSS, TechCrunch, arXiv, OpenAlex, EPO,
отчёты). Полный ответ `search_evidence` по каждому термину сохраняется в
`data/model/checks/scoring_evidence.jsonl.gz` и дальше берётся оттуда, так
что повторный запуск идёт без сети и воспроизводит числа. Термин, на котором
источник предупредил об отказе, не сохраняется — следующий запуск досчитает.

    .venv/bin/python scripts/eval_scoring.py [--offline] [--collect-only] [--pause 3]
                                             [--with-companies]
                                             [--out data/model/checks/scoring_eval.json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from ws import stage2  # noqa: E402
from ws.sources.base import (BLOG, CODE, COMPANY, MODEL, NEWS, PATENT,  # noqa: E402
                             SourceDoc)

POSITIVES = ROOT / "data" / "dataset" / "positives.jsonl"
TERMS = ROOT / "data" / "dataset" / "terms_inference_v3.json"
# Признаки для тренда: v3 — путь проверки организаторов (predict_stage1),
# expert — канонические английские названия, как у кандидатов этапа 2.
# (17.09.2026 копии stage1_inference_v3.jsonl и stage1_expert.jsonl удалены —
# это те же файлы, что stage1.jsonl и stage2.jsonl.)
TREND_FEATURES = {"v3": ROOT / "data" / "features" / "stage1.jsonl",
                  "expert": ROOT / "data" / "features" / "stage2.jsonl"}
STORE = ROOT / "data" / "model" / "checks" / "scoring_evidence.jsonl.gz"
OUT = ROOT / "data" / "model" / "checks" / "scoring_eval.json"
LIMIT = 4                    # limit в evidence_for по умолчанию
FOLDS, REPEATS, SEED = 5, 3, 42

STAGES = [1, 2, 3, 4]
TRENDS = [1, 2, 3]
SCORES = [2, 3, 4, 5, 6, 7]

# --------------------------------------------------------------------------
# Правила «до» — замороженная копия stage2 на 17.09.2026 (до калибровки)
# --------------------------------------------------------------------------
OLD_DEPLOY_RX = re.compile(r"\b(raises|raised|funding|series [abc]|launch|launches|deploy|deployed|pilot|"
                           r"customers|production|rollout|partnership|contract|acquire)\b", re.I)


def old_estimate_stage(docs: list[SourceDoc], feats: dict) -> int:
    types = Counter(d.source_type for d in docs)
    n_deploy = sum(1 for d in docs if d.source_type in (NEWS, BLOG)
                   and OLD_DEPLOY_RX.search(d.title + " " + d.snippet))
    if n_deploy >= 2 or (types[COMPANY] and n_deploy >= 1):
        return 4
    if n_deploy == 1 or types[COMPANY]:
        return 3
    if types[CODE] or types[MODEL] or types[PATENT]:
        return 2
    return 1


def old_estimate_trend(feats: dict) -> int:
    growth = max(feats.get(f"{k}_growth", 0.0) for k in ("github", "arxiv", "openalex", "news", "techcrunch"))
    accel = feats.get("news_accel", 0.0)
    if growth >= 1.0 or accel >= 1.0:
        return 3
    if growth >= 0.3 or accel >= 0.3:
        return 2
    return 1


def _frozen_stage_from_features(f: dict) -> int:
    """Копия predict_stage1._stage_from_features на 17.09.2026 (запасной путь)."""
    if f.get("yc_total", 0) > 0 and f.get("news_365d", 0) >= 1.0:
        return 4
    if f.get("yc_total", 0) > 0 or f.get("news_365d", 0) >= 1.4:
        return 3
    if f.get("github_total", 0) > 0 or f.get("huggingface_total", 0) > 0 or f.get("epo_total", 0) > 0:
        return 2
    return 1


def stage_from_features():
    """Функция стадии без документов из самого predict_stage1.py (или копия)."""
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        import predict_stage1  # noqa: PLC0415
        return predict_stage1._stage_from_features
    except Exception:  # noqa: BLE001
        return _frozen_stage_from_features


# --------------------------------------------------------------------------
# Семейства правил
# --------------------------------------------------------------------------
# Семейство 1 — лестница стадий, задано до подбора по основаниям организаторов
# (поля why/stage_raw): «только публикации — концепция; код, патенты,
# единичные анонсы — прототип; пилоты, контракты, раунды — пилот; клиенты,
# запуск продукта, серийное производство — раннее внедрение». Во вложенной CV
# оно проиграло константе, в stage2 не вошло и оставлено здесь для отчёта.
def ladder_v1(sig: dict, rule: dict) -> int:
    companies = sig["companies"] + (sig["f_companies"] if rule["use_features"] else 0)
    market = (sig["deploy_or_funding"] if rule["funding_is_market"] else sig["deploy"]) + (1 if companies else 0)
    if rule["deploy_min"] is not None and market >= rule["deploy_min"]:
        return 4
    if rule["business_min"] is not None and sig["business"] + (1 if companies else 0) >= rule["business_min"]:
        return 3
    practical = sig["news"] + sig["patents"] + sig["code"] + companies
    if rule["use_features"]:
        practical += sig["f_code"] + sig["f_patents"]
    return 2 if practical else rule["floor"]


LADDER_GRID = [
    {"deploy_min": dm, "business_min": bm, "funding_is_market": fm, "use_features": uf, "floor": fl}
    for uf in (False, True) for fl in (1, 2) for fm in (False, True)
    for dm in (None, 1, 2, 3, 4) for bm in (None, 1, 2, 3)
    if dm is None or bm is None or bm <= dm
]


def ladder_complexity(rule: dict) -> int:
    return ((rule["deploy_min"] is not None) + (rule["business_min"] is not None)
            + rule["funding_is_market"] + rule["use_features"] + (rule["floor"] != 1))


# Семейство 2 — базовая стадия и поправки (stage2.stage_by_rule). Добавлено
# после того, как семейство 1 проиграло константе: отсутствие документов в
# лестнице означало «концепцию», а у организаторов 92 % сигналов — прототип и
# выше. Это лишняя степень свободы, сделанная после взгляда на результаты
# семейства 1, — в отчёте это названо прямо.
STAGE_GRID = [
    {"base": base, "up_companies": uc, "up_market": um, "down_patents": dp, "down_papers": dpp, "concept": con}
    for base in (3, 2, 4) for uc in (False, True) for um in (None, 1, 2, 3)
    for dp in (False, True) for dpp in (None, 1, 2, 3) for con in (False, True)
]


def stage_complexity(rule: dict) -> int:
    return (rule["up_companies"] + (rule["up_market"] is not None) + rule["down_patents"]
            + (rule["down_papers"] is not None) + rule["concept"])


# Тренд: «растёт» по умолчанию; «быстро» — рост ряда за два года (серия
# раундов, препринтов, репозиториев «с нулевой базы»); «стабильный» — роста нет.
TREND_GRID = [
    {"sources": src, "min_last2": v, "fast": f, "n_fast": n, "flat": fl}
    for fl in (None, 0.0, -0.5) for src in ("market", "science", "all")
    for n in (1, 2) for v in (0, 3, 10) for f in (None, 2.0, 1.5, 1.0, 0.5)
    if f is not None or (n == 1 and v == 0)
]


def trend_complexity(rule: dict) -> int:
    return (rule["fast"] is not None) + (rule["flat"] is not None)


# --------------------------------------------------------------------------
# Подтверждения: сбор и хранилище
# --------------------------------------------------------------------------
def load_features(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d["features"]
    return out


class _Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.records: list[str] = []

    def emit(self, record):
        self.records.append(f"{record.name}: {record.getMessage()}")


def load_store(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    out = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out[d["term"]] = d["found"]
    return out


def save_store(path: Path, store: dict[str, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    # mtime=0 — одинаковое содержимое даёт одинаковый файл.
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for term in sorted(store):
            gz.write((json.dumps({"term": term, "found": store[term]}, ensure_ascii=False) + "\n").encode())
    tmp.replace(path)


def firms_key(term: str, firms: list[str]) -> str:
    """Ключ хранилища для поиска с компаниями (у простого термина ключ — сам термин)."""
    return "firms|" + json.dumps([term, firms], ensure_ascii=False)


def clean_firms(companies: list[str]) -> list[str]:
    """Первые две компании из разметки без пояснений в скобках («Cisco (mcp-scanner)» → «Cisco»)."""
    out = []
    for c in companies:
        name = re.sub(r"\s*\([^)]*\)", "", str(c)).strip(" .«»\"")
        if len(name) >= 4 and not re.search(r"[а-яё]", name.lower()):
            out.append(name)
    return out[:2]


def collect(jobs: dict[str, tuple[str, list[str] | None]], store: dict[str, list[dict]], path: Path,
            pause: float = 1.0, max_fail_streak: int = 3, english_news_only: bool = False) -> list[str]:
    """Досчитать подтверждения, которых нет в хранилище; вернуть несохранённые ключи.

    jobs: {ключ хранилища: (термин, компании или None)}. Термины идут по одному
    (внутри термина источники опрашиваются параллельно), между терминами —
    пауза: Google News после ~250 запросов подряд отвечает 503. После
    `max_fail_streak` отказов подряд сбор останавливается, чтобы не долбить
    источник под блокировкой; повторный запуск продолжит.
    """
    todo = [k for k in jobs if k not in store]
    print(f"подтверждения: запросов {len(jobs)}, в хранилище {len(jobs) - len(todo)}, досчитать {len(todo)}",
          flush=True)
    if not todo:
        return []
    from ws.sources.registry import build_sources  # noqa: PLC0415
    sources = build_sources(set(stage2.EVIDENCE))
    if english_news_only and "gnews" in sources:
        # Только для диагностического пути с компаниями: вдвое меньше запросов
        # к Google News (кэш английской ленты общий с обычным коннектором).
        from ws.sources.gnews import GoogleNews  # noqa: PLC0415
        sources["gnews"] = GoogleNews(languages=("en",))
    handler = _Warnings()
    logging.getLogger().addHandler(handler)
    failed = []
    streak = 0
    for i, key in enumerate(todo, 1):
        term, firms = jobs[key]
        handler.records.clear()
        t0 = time.time()
        found = stage2.search_evidence(sources, term, LIMIT, None, firms)
        label = term + (f" + {firms}" if firms else "")
        if handler.records:
            failed.append(key)
            streak += 1
            print(f"  [{i}/{len(todo)}] {label}: источник отказал, не сохранено ({handler.records[0][:160]})",
                  flush=True)
            if streak >= max_fail_streak:
                print(f"  {streak} отказа подряд — сбор остановлен, повторите запуск позже", flush=True)
                failed += todo[i:]
                break
        else:
            streak = 0
            store[key] = [d.to_dict() for d in found]
            print(f"  [{i}/{len(todo)}] {label}: {len(found)} док., {time.time() - t0:.1f} с", flush=True)
        if i % 10 == 0:
            save_store(path, store)
        time.sleep(pause)
    save_store(path, store)
    logging.getLogger().removeHandler(handler)
    return failed


class _FixedCache:
    """Подмена EVIDENCE_CACHE: evidence_for получает сохранённый ответ поиска."""

    def __init__(self, found: list[dict]):
        self.found = found

    def get(self, key):
        return self.found

    def set(self, key, value):
        pass


def _trust_order(d: dict):
    return (d["trust_level"], -(int((d.get("published") or "0000")[:4] or 0) if d.get("published") else 0))


def evidence_docs(found: list[dict]) -> list[SourceDoc]:
    """Ровно то, что вернёт evidence_for(sources, name, []) при таком ответе поиска."""
    saved = stage2.EVIDENCE_CACHE
    stage2.EVIDENCE_CACHE = _FixedCache(found)
    try:
        return stage2.evidence_for({}, "_", [])
    finally:
        stage2.EVIDENCE_CACHE = saved


# --------------------------------------------------------------------------
# Метрики и вложенная CV
# --------------------------------------------------------------------------
def metrics(y, p, labels: list[int]) -> dict:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    err = np.abs(y - p)
    try:
        qwk = float(cohen_kappa_score(y.astype(int), np.rint(p).astype(int), labels=labels, weights="quadratic"))
    except Exception:  # noqa: BLE001
        qwk = float("nan")
    rho = spearmanr(y, p).correlation if np.std(p) > 0 else float("nan")
    conf = [[int(np.sum((y == a) & (np.rint(p) == b))) for b in labels] for a in labels]
    return {"n": int(len(y)), "exact": round(float(np.mean(err < 0.5)), 3),
            "within1": round(float(np.mean(err <= 1.0)), 3), "mae": round(float(np.mean(err)), 3),
            "qwk": None if math.isnan(qwk) else round(qwk, 3),
            "spearman": None if rho is None or math.isnan(rho) else round(float(rho), 3),
            "pred_dist": {str(k): int(v) for k, v in sorted(Counter(np.rint(p).astype(int).tolist()).items())},
            "confusion": conf}


def select(Ps: list[np.ndarray], y: np.ndarray, idx: np.ndarray, complexity: np.ndarray, mode: str) -> int:
    """Строка сетки по обучающим индексам.

    Ps — матрицы предсказаний (правило × строка) по одному или нескольким путям;
    критерий — средний по путям MAE. `min`: минимум MAE, при равенстве больше
    точных совпадений, затем порядок сетки. `1se`: самое простое правило, чей
    MAE не хуже лучшего больше чем на одну стандартную ошибку (правило одной
    стандартной ошибки Бреймана); при равной сложности — меньший MAE.
    """
    E = np.mean([np.abs(P[:, idx] - y[idx]) for P in Ps], axis=0)       # правило × строка
    mae = E.mean(axis=1)
    exact = np.mean([(P[:, idx] == y[idx]).mean(axis=1) for P in Ps], axis=0)
    best = int(np.lexsort((np.arange(len(mae)), -exact, np.round(mae, 9)))[0])
    if mode == "min":
        return best
    se = E[best].std(ddof=1) / math.sqrt(len(idx))
    ok = np.where(mae <= mae[best] + se + 1e-12)[0]
    return int(min(ok, key=lambda k: (complexity[k], round(float(mae[k]), 9), -exact[k], k)))


def best_constant(y: np.ndarray, idx: np.ndarray, labels: list[int]) -> int:
    C = np.array([[c] * len(y) for c in labels], dtype=float)
    return labels[select([C], y, idx, np.zeros(len(labels)), "min")]


def mean_metrics(runs: list[dict]) -> dict:
    out = {}
    for key in ("exact", "within1", "mae", "qwk", "spearman"):
        vals = [r[key] for r in runs if r[key] is not None]
        out[key] = round(float(np.mean(vals)), 3) if vals else None
        if len(vals) > 1:
            out[key + "_sd"] = round(float(np.std(vals)), 3)
    return out


def nested_cv(family: dict, y: np.ndarray, splitsets: list, labels: list[int], mode: str) -> dict:
    """Вложенный отбор: пороги выбираются на обучающих фолдах, отложенный фолд только предсказывается.

    family: {"paths": {путь: матрица}, "select_on": [пути для критерия], "grid": [...],
             "complexity": массив}. Возвращает OOF-предсказания по каждому пути и проходу.
    """
    paths = family["paths"]
    oof = {path: [] for path in paths}
    const = []
    chosen: Counter = Counter()
    for splits in splitsets:
        pred = {path: np.zeros(len(y)) for path in paths}
        c = np.zeros(len(y))
        for tr, te in splits:
            k = select([paths[p] for p in family["select_on"]], y, tr, family["complexity"], mode)
            chosen[k] += 1
            for path, P in paths.items():
                pred[path][te] = P[k, te]
            c[te] = best_constant(y, tr, labels)
        for path in paths:
            oof[path].append(pred[path])
        const.append(c)
    return {"oof": oof, "const": const,
            "chosen": [{"rule": family["grid"][k], "folds": n} for k, n in chosen.most_common(3)],
            "n_folds": sum(chosen.values())}


def paired_bootstrap(y: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = SEED) -> dict:
    """ΔMAE = MAE(a) − MAE(b) и 95 % ДИ парного бутстрепа по строкам (отрицательная — a лучше)."""
    rng = np.random.default_rng(seed)
    d = np.abs(a - y) - np.abs(b - y)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    samples = d[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"delta_mae": round(float(d.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def ml_bound(X: np.ndarray, y: np.ndarray, splitsets: list, labels: list[int]) -> dict:
    """Потолок информации в признаках: гребневая регрессия на всех признаках, те же фолды.

    Если даже она не отрывается от константы, дело не в формулировке правил —
    в признаках просто нет нужного сигнала.
    """
    from sklearn.linear_model import RidgeCV  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415
    runs = []
    for splits in splitsets:
        pred = np.zeros(len(y))
        for tr, te in splits:
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0)))
            model.fit(X[tr], y[tr])
            pred[te] = np.clip(np.rint(model.predict(X[te])), min(labels), max(labels))
        runs.append(pred)
    return summarize(y, runs, labels)


def summarize(y: np.ndarray, runs: list[np.ndarray], labels: list[int]) -> dict:
    ms = [metrics(y, p, labels) for p in runs]
    out = mean_metrics(ms)
    out["confusion_first_pass"] = ms[0]["confusion"]
    out["pred_dist_first_pass"] = ms[0]["pred_dist"]
    return out


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="не ходить в сеть: недостающие подтверждения пусты")
    ap.add_argument("--collect-only", action="store_true", help="только досчитать подтверждения")
    ap.add_argument("--with-companies", action="store_true",
                    help="диагностика: ещё путь v3+компании из разметки (поиск новостей по компаниям)")
    ap.add_argument("--pause", type=float, default=1.0, help="пауза между терминами при сборе, с")
    ap.add_argument("--store", default=str(STORE))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)

    pos = [json.loads(line) for line in POSITIVES.read_text().splitlines() if line.strip()]
    ids = [r["id"] for r in pos]
    v3 = json.loads(TERMS.read_text())
    area = np.array([r["area"] for r in pos])
    y_stage = np.array([r["stage_points"] for r in pos], dtype=float)
    y_trend = np.array([r["trend_points"] for r in pos], dtype=float)
    y_score = np.array([r["score"] for r in pos], dtype=float)

    store_path = Path(args.store)
    store = load_store(store_path)
    terms = [v3[i] for i in ids] + [r["name_en"] for r in pos]
    jobs = {t: (t, None) for t in terms}
    firm_jobs = {}
    if args.with_companies:
        firm_jobs = {firms_key(v3[r["id"]], clean_firms(r["companies"])): (v3[r["id"]], clean_firms(r["companies"]))
                     for r in pos if clean_firms(r["companies"])}
    failed: list[str] = []
    if not args.offline:
        failed = collect(jobs, store, store_path, pause=args.pause)
        if firm_jobs and not failed:
            failed = collect(firm_jobs, store, store_path, pause=args.pause, english_news_only=True)
    if args.collect_only:
        print(f"сбор завершён; не сохранено: {len(failed)}")
        return
    missing = sorted({t for t in list(jobs) + list(firm_jobs) if t not in store})
    if missing:
        print(f"ВНИМАНИЕ: нет подтверждений для {len(missing)} терминов — считаются пустыми: {missing[:3]}…")

    feats = {name: load_features(path) for name, path in TREND_FEATURES.items()}
    F = [feats["v3"][i] for i in ids]
    fallback = stage_from_features()

    found = {"v3": [store.get(v3[i], []) for i in ids], "name_en": [store.get(r["name_en"], []) for r in pos]}
    found["union"] = [sorted(a + b, key=_trust_order) for a, b in zip(found["v3"], found["name_en"])]
    if args.with_companies:
        # Компании из разметки организаторов — диагностика: в predict_stage1 их нет.
        found["v3+companies"] = [store.get(firms_key(v3[r["id"]], clean_firms(r["companies"])), store.get(v3[r["id"]], []))
                                 if clean_firms(r["companies"]) else store.get(v3[r["id"]], []) for r in pos]
    docs = {path: [evidence_docs(f) for f in lst] for path, lst in found.items()}
    sig = {path: [stage2.stage_signals(d, f) for d, f in zip(lst, F)] for path, lst in docs.items()}
    empty = np.array([not d for d in docs["v3"]])
    s_noev = np.array([fallback(f) for f in F], dtype=float)

    # --- описание подтверждений ------------------------------------------
    evidence_summary = {}
    for path, lst in docs.items():
        ss = sig[path]
        evidence_summary[path] = {
            "rows_without_docs": sum(1 for d in lst if not d),
            "mean_docs": round(float(np.mean([len(d) for d in lst])), 2),
            **{f"rows_with_{k}": sum(1 for s in ss if s[k])
               for k in ("news", "funding", "pilot", "deploy", "papers", "patents", "f_companies", "f_code",
                         "f_patents")},
            "mean_stage_with_without": {
                k: [round(float(np.mean([y for y, s in zip(y_stage, ss) if s[k]])), 2) if any(s[k] for s in ss)
                    else None,
                    round(float(np.mean([y for y, s in zip(y_stage, ss) if not s[k]])), 2) if any(not s[k] for s in ss)
                    else None]
                for k in ("news", "funding", "pilot", "deploy", "business", "papers", "patents", "f_companies",
                          "f_code", "f_patents")},
        }

    # --- «до»: правила до калибровки (фиксированы, все 100 строк) -------------
    before = {}
    t_old = {name: np.array([old_estimate_trend(feats[name][i]) for i in ids], dtype=float) for name in feats}
    for name in feats:
        before[f"trend[{name}]"] = metrics(y_trend, t_old[name], TRENDS)
    s_old_by_path = {}
    for path, lst in docs.items():
        s_old = s_old_by_path[path] = np.array([old_estimate_stage(d, f) for d, f in zip(lst, F)], dtype=float)
        before[f"stage[{path}]"] = metrics(y_stage, s_old, STAGES)
        before[f"score[{path}]"] = metrics(y_score, s_old + t_old["v3"], SCORES)
    s_pipe = np.array([old_estimate_stage(d, f) if d else fallback(f) for d, f in zip(docs["v3"], F)], dtype=float)
    before["stage[predict_stage1]"] = metrics(y_stage, s_pipe, STAGES)
    before["score[predict_stage1]"] = metrics(y_score, s_pipe + t_old["v3"], SCORES)
    before["stage[--no-evidence]"] = metrics(y_stage, s_noev, STAGES)
    before["score[--no-evidence]"] = metrics(y_score, s_noev + t_old["v3"], SCORES)

    # --- матрицы предсказаний -------------------------------------------------
    def with_fallback(P):
        P = P.copy()
        P[:, empty] = s_noev[empty]
        return P

    stage_paths = {path: np.array([[stage2.stage_by_rule(s, r) for s in sig[path]] for r in STAGE_GRID], dtype=float)
                   for path in docs}
    stage_paths["predict_stage1"] = with_fallback(stage_paths["v3"])
    ladder_paths = {path: np.array([[ladder_v1(s, r) for s in sig[path]] for r in LADDER_GRID], dtype=float)
                    for path in docs}
    ladder_paths["predict_stage1"] = with_fallback(ladder_paths["v3"])
    trend_paths = {name: np.array([[stage2.trend_by_rule(stage2.trend_signals(feats[name][i]), r) for i in ids]
                                   for r in TREND_GRID], dtype=float) for name in feats}

    families = {
        "stage": {"paths": stage_paths, "select_on": ["v3"], "grid": STAGE_GRID,
                  "complexity": np.array([stage_complexity(r) for r in STAGE_GRID])},
        "stage_ladder_v1": {"paths": ladder_paths, "select_on": ["v3"], "grid": LADDER_GRID,
                            "complexity": np.array([ladder_complexity(r) for r in LADDER_GRID])},
        "trend": {"paths": trend_paths, "select_on": list(feats), "grid": TREND_GRID,
                  "complexity": np.array([trend_complexity(r) for r in TREND_GRID])},
    }
    labels_of = {"stage": (y_stage, STAGES), "stage_ladder_v1": (y_stage, STAGES), "trend": (y_trend, TRENDS)}

    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    all_splits = list(cv.split(np.zeros(len(ids)), y_stage.astype(int)))
    schemes = {
        "cv_5x3": [all_splits[r * FOLDS:(r + 1) * FOLDS] for r in range(REPEATS)],
        "loao": [[(np.where(area != a)[0], np.where(area == a)[0]) for a in sorted(set(area))]],
    }

    results: dict = {}
    boot: dict = {}
    for scheme, splitsets in schemes.items():
        for mode in ("min", "1se"):
            block: dict = {}
            runs = {}
            for fam, spec in families.items():
                y, labels = labels_of[fam]
                runs[fam] = nested_cv(spec, y, splitsets, labels, mode)
                for path, preds in runs[fam]["oof"].items():
                    block[f"{fam}[{path}]"] = summarize(y, preds, labels)
                block[f"{fam}·константа"] = summarize(y, runs[fam]["const"], labels)
                block[f"{fam}·выбор"] = {"chosen": runs[fam]["chosen"], "n_folds": runs[fam]["n_folds"]}
            # Балл: стадия и тренд из одних и тех же фолдов (тренд — по признакам v3).
            t_oof = runs["trend"]["oof"]["v3"]
            for fam in ("stage", "stage_ladder_v1"):
                for path, preds in runs[fam]["oof"].items():
                    block[f"score·{fam}[{path}]"] = summarize(
                        y_score, [s + t for s, t in zip(preds, t_oof)], SCORES)
            block["score·константа"] = summarize(
                y_score, [s + t for s, t in zip(runs["stage"]["const"], runs["trend"]["const"])], SCORES)
            results[f"{scheme}/{mode}"] = block
            if scheme == "cv_5x3" and mode == "1se":
                # Парный бутстреп разницы MAE (первый проход OOF): итоговая
                # процедура против константы и против правил «до».
                s_oof, st_const = runs["stage"]["oof"], runs["stage"]["const"][0]
                t_oof1, tt_const = runs["trend"]["oof"], runs["trend"]["const"][0]
                cmp_ = {
                    "trend[v3]": (y_trend, t_oof1["v3"][0], tt_const, t_old["v3"]),
                    "trend[expert]": (y_trend, t_oof1["expert"][0], tt_const, t_old["expert"]),
                    "stage[v3]": (y_stage, s_oof["v3"][0], st_const, s_old_by_path["v3"]),
                    "stage[predict_stage1]": (y_stage, s_oof["predict_stage1"][0], st_const, s_pipe),
                    "score[v3]": (y_score, s_oof["v3"][0] + t_oof1["v3"][0], st_const + tt_const,
                                  s_old_by_path["v3"] + t_old["v3"]),
                    "score[predict_stage1]": (y_score, s_oof["predict_stage1"][0] + t_oof1["v3"][0],
                                              st_const + tt_const, s_pipe + t_old["v3"]),
                }
                boot = {k: {"vs_constant": paired_bootstrap(y, p, c), "vs_before": paired_bootstrap(y, p, b)}
                        for k, (y, p, c, b) in cmp_.items()}

    # --- потолок: гребневая регрессия на всех признаках, те же фолды -----------
    bound = {}
    for name, ff in feats.items():
        keys = sorted(ff[ids[0]])
        X = np.array([[ff[i].get(k, 0.0) for k in keys] for i in ids])
        for target, y, labels in (("stage", y_stage, STAGES), ("trend", y_trend, TRENDS),
                                  ("score", y_score, SCORES)):
            bound[f"{target}[признаки {name}]"] = ml_bound(X, y, schemes["cv_5x3"], labels)

    # --- итоговые правила: процедура 1se на всех 100 строках ------------------
    everything = np.arange(len(ids))
    final = {}
    in_sample = {}
    for fam in ("stage", "trend"):
        spec = families[fam]
        y, labels = labels_of[fam]
        for mode in ("1se", "min"):
            k = select([spec["paths"][p] for p in spec["select_on"]], y, everything, spec["complexity"], mode)
            final[f"{fam}/{mode}"] = spec["grid"][k]
            for path, P in spec["paths"].items():
                in_sample[f"{fam}/{mode}[{path}]"] = metrics(y, P[k], labels)
    match = {"stage": stage2.STAGE_RULE == final["stage/1se"], "trend": stage2.TREND_RULE == final["trend/1se"]}

    # --- «после»: то, что сейчас стоит в stage2 (все 100 строк) ---------------
    after = {}
    t_now = {name: np.array([stage2.estimate_trend(feats[name][i]) for i in ids], dtype=float) for name in feats}
    for name in feats:
        after[f"trend[{name}]"] = metrics(y_trend, t_now[name], TRENDS)
    for path, lst in docs.items():
        s_now = np.array([stage2.estimate_stage(d, f) for d, f in zip(lst, F)], dtype=float)
        after[f"stage[{path}]"] = metrics(y_stage, s_now, STAGES)
        after[f"score[{path}]"] = metrics(y_score, s_now + t_now["v3"], SCORES)
    s_now_pipe = np.array([stage2.estimate_stage(d, f) if d else fallback(f) for d, f in zip(docs["v3"], F)],
                          dtype=float)
    after["stage[predict_stage1]"] = metrics(y_stage, s_now_pipe, STAGES)
    after["score[predict_stage1]"] = metrics(y_score, s_now_pipe + t_now["v3"], SCORES)
    after["score[--no-evidence]"] = metrics(y_score, s_noev + t_now["v3"], SCORES)

    rows = [{"id": i, "term_v3": v3[i], "stage": int(y_stage[k]), "trend": int(y_trend[k]),
             "score": int(y_score[k]), "docs_v3": len(docs["v3"][k]), "docs_name_en": len(docs["name_en"][k]),
             "stage_old_predict_stage1": int(s_pipe[k]), "stage_now_predict_stage1": int(s_now_pipe[k]),
             "trend_old": int(t_old["v3"][k]), "trend_now": int(t_now["v3"][k]),
             "trend_now_expert": int(t_now["expert"][k]), "signals_v3": sig["v3"][k]}
            for k, i in enumerate(ids)]

    dist = {name: {str(k): int(v) for k, v in sorted(Counter(arr.astype(int).tolist()).items())}
            for name, arr in (("stage", y_stage), ("trend", y_trend), ("score", y_score))}
    out = {
        "labels": dist,
        "grid_sizes": {fam: len(spec["grid"]) for fam, spec in families.items()},
        "evidence": {"store": str(store_path.relative_to(ROOT)) if store_path.is_relative_to(ROOT) else str(store_path),
                     "terms": len(set(terms)), "missing": missing, "failed_now": failed,
                     "summary": evidence_summary},
        "before": before, "nested": results, "bootstrap_cv_1se": boot, "ml_bound_cv_5x3": bound, "final": final, "final_in_sample": in_sample,
        "stage2_constants_match_1se": match, "after_stage2": after, "rows": rows,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))

    # --- сводка в консоль -----------------------------------------------------
    def line(name, m):
        q = m.get("qwk")
        return (f"  {name:34s} exact {m['exact']:.2f}  ±1 {m['within1']:.2f}  MAE {m['mae']:.2f}  "
                f"κw {q if q is not None else '—'}")

    print(f"\nразметка: {dist}")
    print("\nДО калибровки (правила фиксированы, все 100 строк):")
    for k, m in before.items():
        print(line(k, m))
    for key, block in results.items():
        print(f"\nOOF {key}:")
        for k, m in block.items():
            if "·выбор" in k:
                print(f"  {k}: {m['chosen'][0]['folds']}/{m['n_folds']} фолдов — {m['chosen'][0]['rule']}")
            else:
                print(line(k, m))
    print("\nпотолок признаков (гребневая регрессия, OOF 5×3):")
    for k, m in bound.items():
        print(line(k, m))
    print("\nΔMAE итоговой процедуры (OOF, первый проход CV) [95 % ДИ]:")
    for k, v in boot.items():
        print(f"  {k:24s} к константе {v['vs_constant']['delta_mae']:+.2f} {v['vs_constant']['ci95']}   "
              f"к правилам «до» {v['vs_before']['delta_mae']:+.2f} {v['vs_before']['ci95']}")
    print("\nитоговые правила (все 100 строк):")
    for k, r in final.items():
        print(f"  {k}: {r}")
    print(f"  константы stage2.py совпадают с процедурой 1se: {match}")
    print("\nПОСЛЕ (текущие константы stage2, все 100 строк):")
    for k, m in after.items():
        print(line(k, m))
    print(f"\nзаписано: {args.out}")


if __name__ == "__main__":
    main()
