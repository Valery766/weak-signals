"""Прогон всех веб-коннекторов: RSS, GitHub, Hugging Face, YC, TechCrunch.

Запуск из корня проекта:
    .venv/bin/python scripts/probe_sources_web.py

Что делает: собирает все 34 RSS-ленты в базу, затем гоняет каждый коннектор
по трём терминам за 2016–2026, печатает ряды и по два документа, замеряет
время ответа и кладёт отчёт в docs/probe-web.md.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from ws.sources import feeds as feeds_mod  # noqa: E402
from ws.sources.github import GitHub  # noqa: E402
from ws.sources.huggingface import HuggingFace  # noqa: E402
from ws.sources.news import News, NewsStore, fetch_all  # noqa: E402
from ws.sources.techcrunch import TechCrunch  # noqa: E402
from ws.sources.ycombinator import YCombinator  # noqa: E402

logging.basicConfig(level=logging.WARNING,
                    format="%(levelname)s %(name)s: %(message)s")

TERMS = ["optical circuit switching", "orbital data center", "agentic AI"]
YEARS = list(range(2016, 2027))

LINES: list[str] = []


def out(text: str = "") -> None:
    print(text)
    LINES.append(text)


def row(counts: dict[int, int]) -> str:
    return "  ".join(f"{y}:{counts.get(y, 0)}" for y in YEARS)


def probe(src, term: str) -> dict:
    """Один источник × один термин: ряд, документы, время ответа."""
    t0 = time.time()
    try:
        counts = src.year_counts(term, YEARS)
    except Exception as exc:  # noqa: BLE001
        counts, err = {}, f"{type(exc).__name__}: {exc}"
        out(f"    ОШИБКА year_counts: {err}")
    counts = counts or {}          # None = источник не ответил (см. base.Source)
    t1 = time.time()
    try:
        docs = src.search(term, limit=2)
    except Exception as exc:  # noqa: BLE001
        docs = []
        out(f"    ОШИБКА search: {type(exc).__name__}: {exc}")
    t2 = time.time()
    out(f"    ряд:  {row(counts)}   (сумма {sum(counts.values())}, "
        f"{t1 - t0:.1f} с)")
    for d in docs:
        out(f"    док:  {d.published} | {d.title[:90]}")
        out(f"          {d.url}")
        if d.snippet:
            out(f"          {d.snippet[:120]}")
    if not docs:
        out("    док:  — пусто —")
    out(f"    поиск документов: {t2 - t1:.1f} с")
    return {"год_ряд": t1 - t0, "поиск": t2 - t1,
            "сумма": sum(counts.values()), "документов": len(docs)}


def main() -> None:
    timings: dict[str, dict] = {}
    from ws.sources.base import DATA
    out(f"кэш источников: {DATA / 'sources'} "
        f"(чтобы замерить холодные времена, удалите каталоги нужных источников)")

    out("=" * 78)
    out("1. RSS: опрос всех лент")
    out("=" * 78)
    t0 = time.time()
    store = NewsStore()
    stats = fetch_all(feeds_mod.FEEDS, store=store)
    rss_time = time.time() - t0
    out(f"БД: {store.url}")
    out(f"лент {stats['лент']}, получено записей {stats['получено']}, "
        f"новых {stats['новых']}, всего в базе {stats['всего_в_базе']}, "
        f"время {rss_time:.1f} с")
    out()
    out(f"{'лента':<28} {'записей':>8}  ошибка")
    for name, info in sorted(stats["по_лентам"].items(),
                             key=lambda kv: -kv[1]["записей"]):
        out(f"{name:<28} {info['записей']:>8}  {info['ошибка']}")
    timings["RSS (34 ленты)"] = {"год_ряд": rss_time, "поиск": 0.0,
                                 "сумма": stats["получено"],
                                 "документов": stats["всего_в_базе"]}

    sources = [
        ("GitHub", GitHub()),
        ("Hugging Face", HuggingFace()),
        ("Y Combinator", YCombinator()),
        ("TechCrunch (WP REST)", TechCrunch()),
        ("Новости (RSS-база)", News(store)),
    ]

    for label, src in sources:
        out()
        out("=" * 78)
        out(f"2. {label}  [{src.source_type}, доверие {src.trust_level}]")
        out("=" * 78)
        agg = {"год_ряд": 0.0, "поиск": 0.0, "сумма": 0, "документов": 0}
        for term in TERMS:
            out(f"  «{term}»")
            r = probe(src, term)
            for k in agg:
                agg[k] += r[k]
        timings[label] = agg

    # Новостная скорость — отдельный признак, его нет в контракте Source.
    out()
    out("=" * 78)
    out("3. Новостная скорость (recent_counts)")
    out("=" * 78)
    news = News(store)
    for term in TERMS:
        out(f"  «{term}»: {news.recent_counts(term)}")

    out()
    out("=" * 78)
    out("4. Итоги по времени ответа")
    out("=" * 78)
    out(f"{'источник':<24} {'ряд по годам, с':>16} {'поиск, с':>10} "
        f"{'сумма ряда':>12} {'документов':>11}")
    for label, t in timings.items():
        out(f"{label:<24} {t['год_ряд']:>16.1f} {t['поиск']:>10.1f} "
            f"{t['сумма']:>12} {t['документов']:>11}")

    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    report = docs_dir / "probe-web.md"
    report.write_text(
        "# Прогон веб-источников\n\n"
        f"Дата прогона: {time.strftime('%Y-%m-%d %H:%M')}. "
        f"Термины: {', '.join(TERMS)}. Годы: {YEARS[0]}–{YEARS[-1]}.\n\n"
        "```\n" + "\n".join(LINES) + "\n```\n",
        encoding="utf-8")
    print(f"\nотчёт: {report}")


if __name__ == "__main__":
    main()
