"""Прогрев кэшей перед живым демо: прогоняет шесть областей ТЗ по очереди.

    .venv/bin/python scripts/warm_cache.py [--queries файл.txt]

После прогрева повторный запрос по любой из областей занимает ~40 с вместо
нескольких минут: ряды по годам, документы и карточки уже лежат в дисковом
кэше (`WS_DATA_DIR`) и в кэше LLM-ответов.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AREAS = [
    "технологии периферийных вычислений (edge)",
    "защита систем искусственного интеллекта от атак",
    "индустриальный искусственный интеллект",
    "инфраструктура для искусственного интеллекта",
    "перспективные технологии в робототехнике",
    "перспективные решения в финтехе",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", help="файл с запросами, по одному в строке")
    args = ap.parse_args()
    queries = AREAS
    if args.queries:
        queries = [q.strip() for q in Path(args.queries).read_text().splitlines() if q.strip()]
    for q in queries:
        t0 = time.time()
        print(f"→ {q}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "demo_query.py"), q],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        print(f"   готово за {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()
