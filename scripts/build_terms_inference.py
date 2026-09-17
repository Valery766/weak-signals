"""Поисковые термины обучающей выборки «как на проверке» (inference-aligned).

На проверке scripts/predict_stage1.py строит английский термин из названия
через YandexGPT (to_queries). Модель должна учиться на терминах того же
вида, поэтому этот скрипт прогоняет через ту же функцию ровно те названия,
которые окажутся во входном файле организаторов:

  * позитивы — поле name (колонка «Технология (слабый сигнал)» их xlsx);
  * негативы — name_ru, а если его нет — name_en.

Порядок — позитивы, затем негативы, пакеты по 25 внутри to_queries: первые
четыре пакета совпадают байт в байт с тем, что уйдёт в модель на xlsx
организаторов (100 строк в исходном порядке), и попадают в кэш LLM.
Словарь терминов при построении не используется — только YandexGPT.

Два режима.

1. Построить термины (YandexGPT, ответы из WS_LLM_CACHE, если уже были):

    .venv/bin/python scripts/build_terms_inference.py --out data/dataset/terms_inference_v3.json
                                                      [--prompt data/model/translate_prompt.txt]
                                                      [--nocache-batches 0] [--no-llm-cache] [--diag diag.json]

   `--prompt` — системный промпт перевода (по умолчанию тот же, что у
   predict_stage1.py: data/model/translate_prompt.txt, он же промпт v3).
   Старый промпт варианта `inference` сохранён в
   data/model/checks/translate_prompt_v1.txt. `--no-llm-cache` — основной
   прогон мимо кэша LLM (ответы не читаются и не пишутся): термины «чистой
   машины организаторов» для оценки недетерминизма YandexGPT.
   Выход: {id: term}.

2. Принять набор терминов как основной (сеть и LLM не нужны):

    .venv/bin/python scripts/build_terms_inference.py --adopt data/dataset/terms_inference_v3.json

   * пишет словарь data/dataset/query_terms.json: нормализованное название
     (как во входном файле) → термин, с sha256 промпта — predict_stage1.py
     берёт термин из словаря раньше, чем идёт в YandexGPT;
   * в data/dataset/positives.jsonl и negatives.jsonl ставит query_en ←
     термин, прежний ручной термин сохраняет в query_en_v1 (только при первом
     принятии), в query_source — имя набора (для terms_inference_v3.json это
     «inference_v3»). scripts/build_dataset.py при пересборке позитивов берёт
     query_en из того же файла терминов.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from predict_stage1 import (DICTIONARY_PATH, PROMPT_PATH, SOURCE_LLM,  # noqa: E402  (грузит .env)
                            SOURCE_LLM_RETRY, load_prompt, normalize_name, prompt_sha256,
                            resolve_queries)
from ws.llm import LLM  # noqa: E402

DATASET = ROOT / "data" / "dataset"


def inference_name(row: dict) -> str:
    if row["id"].startswith("pos-"):
        return row["name"]
    return row.get("name_ru") or row["name_en"]


def load_rows() -> list[dict]:
    rows = []
    for fname in ("positives.jsonl", "negatives.jsonl"):
        for line in (DATASET / fname).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def terms_tag(terms_path: Path) -> str:
    """terms_inference_v3.json → «inference_v3»: значение поля query_source."""
    stem = Path(terms_path).stem
    return stem[len("terms_"):] if stem.startswith("terms_") else stem


def run(names: list[str], system: str | None = None, log: list[str] | None = None):
    """to_queries без словаря → ({название: QueryTerm}, LLM)."""
    llm = LLM()
    if not llm.available:
        raise SystemExit("нет YC_API_KEY / YC_FOLDER_ID — перевод невозможен")
    sink = log.append if log is not None else print
    return resolve_queries(llm, names, system, dictionary=None, log=sink), llm


def with_terms(row: dict, term: str, tag: str) -> dict:
    """Строка датасета с query_en ← term; query_en_v1 и query_source сразу после query_en."""
    old = row.get("query_en_v1", row["query_en"])
    out: dict = {}
    for k, v in row.items():
        if k in ("query_en_v1", "query_source"):
            continue
        out[k] = v
        if k == "query_en":
            out["query_en"] = term
            out["query_en_v1"] = old
            out["query_source"] = tag
    return out


def _rel(path: Path | str) -> str:
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def adopt(terms_path: Path, system: str, prompt_label: str) -> None:
    """Набор терминов → словарь query_terms.json и query_en в датасетах."""
    terms = json.loads(Path(terms_path).read_text())
    tag = terms_tag(terms_path)
    by_file: dict[str, list[dict]] = {}
    for fname in ("positives.jsonl", "negatives.jsonl"):
        by_file[fname] = [json.loads(l) for l in (DATASET / fname).read_text().splitlines() if l.strip()]
    rows = [r for rs in by_file.values() for r in rs]
    missing = [r["id"] for r in rows if not str(terms.get(r["id"], "")).strip()]
    if missing:
        raise SystemExit(f"{terms_path}: нет терминов для {len(missing)} id, например {missing[:5]}")

    dictionary: dict[str, str] = {}
    ids: dict[str, str] = {}
    for r in rows:
        key = normalize_name(inference_name(r))
        if key in dictionary and dictionary[key] != terms[r["id"]]:
            raise SystemExit(f"одно нормализованное название у {ids[key]} и {r['id']} с разными терминами")
        dictionary[key] = str(terms[r["id"]]).strip()
        ids[key] = r["id"]
    payload = {
        "описание": "Словарь поисковых терминов для scripts/predict_stage1.py: нормализованное название "
                    "(predict_stage1.normalize_name) → английский термин. Термины построены YandexGPT "
                    f"по промпту {prompt_label} (scripts/build_terms_inference.py) — на них обучена "
                    "data/model/stage1.joblib. Позитивы — названия из xlsx организаторов, негативы — name_ru.",
        "набор": tag,
        "файл_терминов": _rel(terms_path),
        "промпт": prompt_label,
        "prompt_sha256": prompt_sha256(system),
        "n": len(dictionary),
        "ids": ids,
        "terms": dictionary,
    }
    DICTIONARY_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(f"словарь: {DICTIONARY_PATH.relative_to(ROOT)} ({len(dictionary)} назв.)")

    for fname, rs in by_file.items():
        new = [with_terms(r, str(terms[r["id"]]).strip(), tag) for r in rs]
        changed = sum(a.get("query_en") != b["query_en"] for a, b in zip(rs, new))
        with (DATASET / fname).open("w", encoding="utf-8") as fh:
            for r in new:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{fname}: {len(new)} строк, query_en изменён у {changed}, query_source = {tag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="куда записать термины {id: term} (режим построения)")
    ap.add_argument("--adopt", default="",
                    help="принять файл терминов {id: term}: словарь query_terms.json и query_en в датасетах")
    ap.add_argument("--diag", default="", help="куда записать диагностику (json)")
    ap.add_argument("--nocache-batches", type=int, default=0,
                    help="сколько пакетов перезапросить мимо кэша для проверки детерминизма модели")
    ap.add_argument("--prompt", default="",
                    help="файл с системным промптом перевода (по умолчанию data/model/translate_prompt.txt)")
    ap.add_argument("--no-llm-cache", action="store_true",
                    help="основной прогон мимо кэша LLM (термины «чистой машины»); повтор из кэша не делается")
    args = ap.parse_args()
    system = load_prompt(args.prompt) if args.prompt else load_prompt(PROMPT_PATH)
    prompt_label = args.prompt or str(PROMPT_PATH.relative_to(ROOT))

    if args.adopt:
        adopt(Path(args.adopt), system, prompt_label)
        return
    if not args.out:
        ap.error("нужен --out (построить термины) или --adopt (принять файл терминов)")
    if args.no_llm_cache:
        os.environ["WS_LLM_CACHE"] = "0"

    rows = load_rows()
    names = [inference_name(r) for r in rows]
    assert len(set(names)) == len(names), "названия должны быть уникальны: to_queries ключует по имени"

    # 1. Основной прогон (из кэша, если уже был).
    log1: list[str] = []
    r1, llm1 = run(names, system, log1)
    q1 = {n: q.term for n, q in r1.items()}
    terms = {r["id"]: q1[n] for r, n in zip(rows, names)}
    Path(args.out).write_text(json.dumps(terms, ensure_ascii=False, indent=1) + "\n")

    # 2. Повтор: всё должно прийти из кэша с теми же терминами.
    if args.no_llm_cache:
        q2, llm2 = q1, llm1
    else:
        r2, llm2 = run(names, system, [])
        q2 = {n: q.term for n, q in r2.items()}
    cached2 = sum(c.step.endswith("(кэш)") for c in llm2.calls)

    # 3. Необязательно: перезапрос нескольких пакетов без кэша (temperature 0).
    nocache = []
    if args.nocache_batches:
        prev = os.environ.get("WS_LLM_CACHE")
        os.environ["WS_LLM_CACHE"] = "0"
        try:
            # пакеты берём равномерно: первый позитивный и первый негативный и т. д.
            starts = [0, 100, 25, 125, 50, 150][: args.nocache_batches]
            for s in starts:
                chunk = names[s:s + 25]
                r3, _ = run(chunk, system, [])
                q3 = {n: q.term for n, q in r3.items()}
                nocache.append({"start": s, "same": sum(q3[n] == q1[n] for n in chunk), "n": len(chunk),
                                "diff": [[n, q1[n], q3[n]] for n in chunk if q3[n] != q1[n]]})
        finally:
            if prev is None:
                os.environ.pop("WS_LLM_CACHE", None)
            else:
                os.environ["WS_LLM_CACHE"] = prev

    def words(s: str) -> int:
        return len(s.split())

    def old(r: dict) -> str:
        return r.get("query_en_v1", r["query_en"])

    pos = [r for r in rows if r["id"].startswith("pos-")]
    neg = [r for r in rows if not r["id"].startswith("pos-")]
    norm = lambda s: " ".join(s.lower().split())  # noqa: E731
    diag = {
        "model": llm1.model_name,
        "prompt": prompt_label,
        "prompt_sha256": prompt_sha256(system),
        "calls_run1": [(c.step, c.tokens_in, c.tokens_out) for c in llm1.calls],
        "calls_run2_total": len(llm2.calls),
        "calls_run2_cached": cached2,
        "run2_identical": all(q1[n] == q2[n] for n in names),
        "mean_words_pos": sum(words(terms[r["id"]]) for r in pos) / len(pos),
        "mean_words_neg": sum(words(terms[r["id"]]) for r in neg) / len(neg),
        "old_mean_words_pos": sum(words(old(r)) for r in pos) / len(pos),
        "old_mean_words_neg": sum(words(old(r)) for r in neg) / len(neg),
        "exact_match": sum(terms[r["id"]] == old(r) for r in rows),
        "ci_match_pos": sum(norm(terms[r["id"]]) == norm(old(r)) for r in pos),
        "ci_match_neg": sum(norm(terms[r["id"]]) == norm(old(r)) for r in neg),
        # Термин не от YandexGPT (откат или пусто) и термин со второй попытки.
        "fallback": [(r["id"], r1[n].source) for r, n in zip(rows, names)
                     if r1[n].source not in (SOURCE_LLM, SOURCE_LLM_RETRY)],
        "retry": [r["id"] for r, n in zip(rows, names) if r1[n].source == SOURCE_LLM_RETRY],
        "log": log1,
        "nocache": nocache,
        "rows": [{"id": r["id"], "name": n, "old": old(r), "new": terms[r["id"]], "source": r1[n].source,
                  "area": r.get("area"), "neg_type": r.get("neg_type")} for r, n in zip(rows, names)],
    }
    if args.diag:
        Path(args.diag).write_text(json.dumps(diag, ensure_ascii=False, indent=1))
    print(f"модель: {diag['model']}; вызовов в прогоне 1: {len(llm1.calls)} "
          f"(из кэша {sum(c.step.endswith('(кэш)') for c in llm1.calls)})")
    print(f"прогон 2: вызовов {len(llm2.calls)}, из кэша {cached2}, термины совпали: {diag['run2_identical']}")
    print(f"слов в среднем: позитивы {diag['mean_words_pos']:.2f} (ручные {diag['old_mean_words_pos']:.2f}), "
          f"негативы {diag['mean_words_neg']:.2f} (ручные {diag['old_mean_words_neg']:.2f})")
    print(f"совпало с ручным query_en: точно {diag['exact_match']}, без учёта регистра "
          f"поз {diag['ci_match_pos']} / нег {diag['ci_match_neg']}")
    print(f"эхо и пропуски: {len(log1)} сообщений" + ("".join(f"\n  {m}" for m in log1[:20])))
    print(f"со второй попытки: {diag['retry']}; откат: {diag['fallback']}")
    for b in nocache:
        print(f"без кэша, пакет с {b['start']}: совпало {b['same']}/{b['n']}")
    print(f"готово: {args.out}")


if __name__ == "__main__":
    main()
