"""Проверка коннектора «Аналитические отчёты» — без ключей API и без .env.

Что делает: собирает индекс по `data/reports/catalog.json` (первый прогон —
сеть, дальше кэш), печатает статус каждого документа и ищет пять терминов,
показывая найденные отчёты и цитаты.

    WS_DATA_DIR=/tmp/ws-ci .venv/bin/python tools/ci/reports_check.py
    .venv/bin/python tools/ci/reports_check.py --force   # мимо кэша
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("WS_DATA_DIR", str(Path.home() / "weak-signals-data"))
Path(os.environ["WS_DATA_DIR"]).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(level=logging.WARNING, format="   %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.ERROR)

from ws.sources.reports import Reports  # noqa: E402

TERMS = ["agentic AI", "co-packaged optics", "humanoid robots",
         "post-quantum cryptography", "stablecoin"]

FORCE = "--force" in sys.argv
LIMIT = 4          # сколько отчётов показывать на термин
QUOTE = 240        # длина цитаты в выводе


def main() -> int:
    src = Reports()
    cat = src.catalog()
    print(f"== каталог: {len(cat)} отчётов, {sum(1 for r in cat if r['language'] == 'ru')} на русском, "
          f"{sum(1 for r in cat if r['kind'] == 'pdf')} PDF / "
          f"{sum(1 for r in cat if r['kind'] == 'html')} HTML / "
          f"{sum(1 for r in cat if r['kind'] == 'local')} локальных")

    t0 = time.time()
    status = src.build(force=FORCE)
    build_sec = time.time() - t0
    ok = [s for s in status if s["ok"]]
    bad = [s for s in status if not s["ok"]]
    from_net = sum(1 for s in ok if s["source"] == "сеть")
    print(f"== индекс собран за {build_sec:.1f} с: {len(ok)} из {len(status)} документов "
          f"({from_net} из сети, {len(ok) - from_net} из кэша), "
          f"{sum(s['chunks'] for s in ok)} абзацев, "
          f"{sum(s['chars'] for s in ok) / 1_000_000:.2f} млн символов")
    for s in ok:
        print(f"   {s['id']:34} {s['chunks']:5} абз  {s['chars']:8} симв  {s['source']:>4}  {s['sec']:5.1f} с")
    for s in bad:
        print(f"   {s['id']:34} НЕДОСТУПЕН (пропущен, пайплайн работает дальше)")

    print()
    found_any = 0
    for term in TERMS:
        t0 = time.time()
        docs = src.search(term, limit=LIMIT)
        dt = time.time() - t0
        print(f"== «{term}» — {len(docs)} отчётов за {dt * 1000:.0f} мс")
        if not docs:
            print("   ничего не найдено")
            continue
        found_any += 1
        for d in docs:
            page = d.extra.get("page")
            where = f", с. {page}" if page else ""
            print(f"   [{d.published or '—'}] {d.extra.get('publisher')} — {d.title}{where}")
            print(f"      {d.url}")
            print(f"      тип: {d.source_type}, язык: {d.language}, доверие: {d.trust_level}")
            quote = " ".join(d.snippet.split())
            print(f"      «{quote[:QUOTE]}{'…' if len(quote) > QUOTE else ''}»")
        print()

    years = list(range(2019, 2027))
    print("== ряд по годам (число отчётов, упоминающих термин)")
    for term in TERMS:
        yc = src.year_counts(term, years)
        print(f"   {term:28} " + "  ".join(f"{y}:{yc[y]}" for y in years if yc[y]))

    assert ok, "ни один отчёт не загрузился"
    assert found_any >= 3, f"термины нашлись только в {found_any} случаях из {len(TERMS)}"
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
