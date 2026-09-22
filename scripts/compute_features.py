"""Признаки по источникам для датасета этапа 1 (позитивы + негативы).

Запуск из корня проекта:
    .venv/bin/python scripts/compute_features.py [--only openalex,crossref,...] [--limit N]
                                                 [--terms data/dataset/terms_expert.json]
                                                 [--features-out data/features/stage2.jsonl]

Результат: `data/features/stage1.jsonl` — по строке на пример:
    {"id", "label", "area", "name_en", "query_en", "features": {...}}
Каждый термин считается один раз и кэшируется в WS_DATA_DIR/features/by_term/
по самому термину, поэтому скрипт можно перезапускать после падений и
добавления источников. Ключ — термин, а не id строки: у разных вариантов
терминов один id означает разные запросы, и кэш по id молча возвращал бы
чужие признаки (так и случилось 17.09.2026, когда query_en в датасете стал
термином v3). Термин, при расчёте которого источник предупредил об отказе,
в кэш не пишется и перечисляется в конце — повторный запуск досчитает только
его (ряды остальных источников уже лежат в дисковом кэше источников).

Варианты поисковых терминов (`--terms`): JSON {id: "термин"} или
{id: {"term": "термин", ...}} подменяет `query_en` по id; без `--terms`
берётся `query_en` из датасета.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# Потолок расхода OpenAlex — «на пользовательский запрос» (см. ws.openalex):
# офлайновому пересчёту он бессмыслен, здесь терминов десятки тысяч, а не
# один вопрос жюри. Снимаем до импорта ws.*, где потолок читается.
os.environ.setdefault("WS_OPENALEX_MAX", "0")

from ws.features import COUNT_SOURCES, cross_features, derived, feature_names, known  # noqa: E402
from ws.sources.base import DATA, clean_term  # noqa: E402
from ws.sources.registry import build_extractor  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def load_examples() -> list[dict]:
    rows = []
    for fn in ("positives.jsonl", "negatives.jsonl"):
        for line in (ROOT / "data" / "dataset" / fn).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_terms(path: Path) -> dict[str, str]:
    """{id: термин} из файла варианта; значение — строка или {"term": ...}."""
    raw = json.loads(path.read_text())
    out = {}
    for rid, v in raw.items():
        term = v.get("term") if isinstance(v, dict) else v
        if not isinstance(term, str) or not term.strip():
            raise SystemExit(f"{path}: у {rid} нет термина")
        out[rid] = term.strip()
    return out


class WarningCounter(logging.Handler):
    """Считает предупреждения источников: отказ источника не должен попасть в кэш.

    Счёт ведётся ПО ПОТОКАМ. Обработчик логов один на процесс, а термины
    считаются в несколько потоков (`--workers 3`), и общий счётчик смешивал
    их: предупреждение потока A попадало между «до» и «после» потока B, годный
    результат B не кэшировался и объявлялся подозрительным. Ошибка безопасная
    (в кэш не попадает мусор), но дорогая — повторный запуск гонит термин в
    сеть заново и жжёт кредиты OpenAlex. `n` остаётся общим числом на весь
    прогон: по нему видно, сколько предупреждений было всего.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.n = 0
        self.per_thread: dict[int, int] = {}
        self._lock = threading.Lock()

    # Штатные сообщения, а не отказы: arXiv по умолчанию берёт ряд через OpenAlex.
    BENIGN = ("берём через OpenAlex",)

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno < logging.WARNING:
            return
        msg = record.getMessage()
        if any(b in msg for b in self.BENIGN):
            return
        with self._lock:
            self.n += 1
            tid = threading.get_ident()
            self.per_thread[tid] = self.per_thread.get(tid, 0) + 1

    def mine(self) -> int:
        """Сколько предупреждений записал ЭТОТ поток."""
        with self._lock:
            return self.per_thread.get(threading.get_ident(), 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="ключи источников через запятую")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="пересчитать даже закэшированное")
    ap.add_argument("--terms", help="JSON {id: термин} — подменить query_en по id (вариант терминов)")
    ap.add_argument("--features-out", help="куда писать jsonl (по умолчанию data/features/stage1.jsonl)")
    args = ap.parse_args()

    include = set(args.only.split(",")) if args.only else None
    ex = build_extractor(include=include)
    print(f"источники: {sorted(ex.sources)}; признаков: {len(feature_names())}")

    rows = load_examples()
    terms: dict[str, str] | None = None
    if args.terms:
        terms = load_terms(Path(args.terms))
        missing = [r["id"] for r in rows if r["id"] not in terms]
        if missing:
            raise SystemExit(f"{args.terms}: нет терминов для {len(missing)} id, например {missing[:5]}")
        print(f"термины: {args.terms} (подменяют query_en у {len(rows)} строк)")
    if args.limit:
        rows = rows[:args.limit]
    cache_dir = DATA / "features" / "by_term"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = Path(args.features_out) if args.features_out else ROOT / "data" / "features" / "stage1.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Счётчик предупреждений источников — в обоих режимах: отказ источника
    # (403/429, таймаут, исчерпанный бюджет) превращается в пустой ряд, и такой
    # результат нельзя класть в кэш, иначе нули отказа навсегда станут данными.
    counter = WarningCounter()
    logging.getLogger().addHandler(counter)
    suspect: list[str] = []

    done, t0 = 0, time.time()
    results: dict[str, dict] = {}

    def query(row: dict) -> str:
        return terms[row["id"]] if terms is not None else row["query_en"]

    def cache_file(row: dict) -> Path:
        key = hashlib.sha1(clean_term(query(row)).encode()).hexdigest()[:20]
        return cache_dir / f"{key}.json"

    def one(row: dict) -> tuple[str, dict]:
        f = cache_file(row)
        if f.exists() and not args.force:
            # Производные и перекрёстные признаки пересчитываем из кэша: они
            # считаются из рядовых, сети не требуют, и обновляются вместе с
            # features.py. Порядок тот же, что в FeatureExtractor.extract, —
            # иначе обучающие признаки разошлись бы с живым расчётом.
            feats = json.loads(f.read_text())["features"]
            feats.update(derived(feats))
            feats.update(cross_features(feats))
            return row["id"], feats
        # Сравниваем СВОЙ счётчик, а не общий: соседний поток считает свои
        # термины в то же время, и его предупреждение к этому термину
        # отношения не имеет.
        before = counter.mine()
        feats = ex.extract(query(row))
        # Главный признак отказа — не лог, а сам вектор. Источники опрашиваются
        # в ОБЩЕМ пуле экстрактора, то есть их предупреждения пишутся из чужих
        # потоков, и общий счётчик приписывал отказ на термине A термину B:
        # годный результат не кэшировался и объявлялся подозрительным, а
        # повторный запуск гнал его в сеть заново и жёг кредиты OpenAlex.
        # `{источник}_known = 0` же проставляется по самому термину и ровно
        # тем источником, который не ответил.
        отказали = [k for k in COUNT_SOURCES if k in ex.sources and not known(feats, k)]
        if counter.mine() == before and not отказали:
            payload = {"term": clean_term(query(row)), "features": feats}
            f.write_text(json.dumps(payload, ensure_ascii=False))
        else:
            # Источник отказал (403/429, таймаут, исчерпанный бюджет): не
            # кэшируем, чтобы нули отказа не стали «нулями по данным».
            suspect.append(row["id"])
        return row["id"], feats

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rid, feats in pool.map(one, rows):
            results[rid] = feats
            done += 1
            if done % 10 == 0 or done == len(rows):
                print(f"  {done}/{len(rows)}  {time.time() - t0:.0f} c", flush=True)

    with out_file.open("w") as fh:
        for row in rows:
            rec = {
                "id": row["id"], "label": row["label"], "area": row["area"],
                "name_en": row["name_en"], "query_en": query(row),
                "features": results[row["id"]],
            }
            if terms is not None:
                rec["query_en_dataset"] = row["query_en"]
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"готово: {out_file} ({len(rows)} строк, {time.time() - t0:.0f} c)")
    if suspect:
        print(f"НЕ ЗАКЭШИРОВАНО (источник предупреждал, перезапустите): {len(suspect)} — {', '.join(suspect)}")


if __name__ == "__main__":
    main()
