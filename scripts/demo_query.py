"""Консольный сценарий этапа 2: свободный запрос → ТОП-15 в терминале и JSON.

    .venv/bin/python scripts/demo_query.py "перспективные решения в финтехе" [--top 15] [--out result.json]

Печатает для каждого сигнала: название, балл (стадия + тренд), вероятность,
краткое объяснение и источники с метаданными; затем исключённых кандидатов
с причинами и лог использованных моделей. Формат промежуточной сдачи
допускает консольный вариант — это он и есть.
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

from ws import stage2  # noqa: E402
from ws.llm import LLM  # noqa: E402
from ws.model import Stage1Model  # noqa: E402
from ws.sources.registry import build_extractor  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.time()
    llm = LLM()
    if not llm.available:
        raise SystemExit("нет ключа Yandex AI Studio в .env (YC_API_KEY, YC_FOLDER_ID)")
    model = Stage1Model.load()
    ex = build_extractor()

    def say(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f} c] {msg}")

    res = stage2.run_query(args.text, llm, ex.sources, ex, model, top=args.top, progress=say)

    print("\n" + "=" * 78)
    print(f"Запрос: {res['query']}   Область: {res['parsed'].get('area')}   Модель: {res['model']}")
    s = res["stats"]
    print(f"Документов: {s['documents']}  Источников: {len(s['sources_used'])}  Кандидатов: {s['candidates']}  "
          f"Включено: {s['included']}  Исключено: {s['excluded']}  Уверенность > 75 %: {s['confident_75']}  "
          f"Время: {s['seconds']} c")
    for r in res["trends"]:
        print("\n" + "-" * 78)
        print(f"{r['rank']:>2}. {r['name_ru']}  ({r['name_en']})")
        print(f"    Балл {r['score']} = стадия «{r['stage_ru']}» ({r['stage']}) + тренд «{r['trend_ru']}» ({r['trend']});"
              f"  P(слабый сигнал) = {r['probability']:.2f}")
        c = r.get("card") or {}
        if c.get("description"):
            print(f"    Описание: {c['description']}")
            print(f"    Преимущество: {c.get('advantage', '')}")
            print(f"    Кейс: {c.get('case', '')}")
            print(f"    Почему слабый сигнал: {c.get('explanation', '')}")
        preds = ", ".join(f"{p['ru']} ({p['contribution']:+.2f})" for p in r["predictors"][:4])
        print(f"    Предикторы: {preds}")
        for d in r["documents"][:5]:
            mark = " [автоперевод]" if d.get("auto_translated") else ""
            print(f"    • {d.get('published') or '????-??-??'} | {d['source_type']} | {d['source_name']} | "
                  f"{d['language']} | доверие {d['trust_level']} | {d['title'][:90]}")
            print(f"      {d['url']}")
            if d.get("summary_ru"):
                print(f"      {d['summary_ru']}{mark}")
    print("\n" + "=" * 78)
    print(f"Исключено кандидатов: {len(res['excluded'])}")
    for r in res["excluded"][:30]:
        print(f"  – {r['name_ru']} ({r['name_en']}): {r['exclusion_reason']}  [P={r['probability']:.2f}]")
    print("\nЛог моделей:")
    for m in res["model_log"]:
        print(f"  {m['step']:24s} {m['model']:28s} токены {m['tokens_in']}+{m['tokens_out']}  {m['latency_ms']} мс")

    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"\nJSON: {args.out}")


if __name__ == "__main__":
    main()
