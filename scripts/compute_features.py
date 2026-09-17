"""Признаки по источникам для датасета этапа 1 (позитивы + негативы).

Запуск из корня проекта:
    .venv/bin/python scripts/compute_features.py [--only openalex,crossref,...] [--limit N]

Результат: `data/features/stage1.jsonl` — по строке на пример:
    {"id", "label", "area", "name_en", "query_en", "features": {...}}
Каждый пример считается один раз и кэшируется в WS_DATA_DIR/features/,
поэтому скрипт можно перезапускать после падений и добавления источников.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from ws.features import derived, feature_names  # noqa: E402
from ws.sources.base import DATA  # noqa: E402
from ws.sources.registry import build_extractor  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def load_examples() -> list[dict]:
    rows = []
    for fn in ("positives.jsonl", "negatives.jsonl"):
        for line in (ROOT / "data" / "dataset" / fn).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="ключи источников через запятую")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="пересчитать даже закэшированное")
    args = ap.parse_args()

    include = set(args.only.split(",")) if args.only else None
    ex = build_extractor(include=include)
    print(f"источники: {sorted(ex.sources)}; признаков: {len(feature_names())}")

    rows = load_examples()
    if args.limit:
        rows = rows[:args.limit]
    cache_dir = DATA / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = ROOT / "data" / "features" / "stage1.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    done, t0 = 0, time.time()
    results: dict[str, dict] = {}

    def one(row: dict) -> tuple[str, dict]:
        f = cache_dir / f"{row['id']}.json"
        if f.exists() and not args.force:
            # Производные признаки пересчитываем из кэша: они считаются из
            # рядовых, сети не требуют, и обновляются вместе с features.py.
            feats = json.loads(f.read_text())
            feats.update(derived(feats))
            return row["id"], feats
        feats = ex.extract(row["query_en"])
        f.write_text(json.dumps(feats, ensure_ascii=False))
        return row["id"], feats

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rid, feats in pool.map(one, rows):
            results[rid] = feats
            done += 1
            if done % 10 == 0 or done == len(rows):
                print(f"  {done}/{len(rows)}  {time.time() - t0:.0f} c")

    with out_file.open("w") as fh:
        for row in rows:
            fh.write(json.dumps({
                "id": row["id"], "label": row["label"], "area": row["area"],
                "name_en": row["name_en"], "query_en": row["query_en"],
                "features": results[row["id"]],
            }, ensure_ascii=False) + "\n")
    print(f"готово: {out_file} ({len(rows)} строк, {time.time() - t0:.0f} c)")


if __name__ == "__main__":
    main()
