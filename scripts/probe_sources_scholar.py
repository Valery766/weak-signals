"""Прогон научных/патентных/энциклопедических коннекторов на трёх терминах.

Запуск из корня проекта:
    .venv/bin/python scripts/probe_sources_scholar.py

Печатает ряды по годам и по два документа с источника, замеряет время ответа
и складывает отчёт в docs/probe-scholar.md.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

env = ROOT / ".env"
if env.exists():
    for line in env.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

from ws.sources.arxiv import ArxivSource          # noqa: E402
from ws.sources.crossref import CrossrefSource    # noqa: E402
from ws.sources.epo import EPOSource              # noqa: E402
from ws.sources.wikipedia import WikipediaSource  # noqa: E402

logging.basicConfig(level=logging.WARNING,
                    format="%(levelname)s %(name)s: %(message)s")

TERMS = ["optical circuit switching", "federated learning", "orbital data center"]
YEARS = list(range(2016, 2027))


def timed(fn, *args, **kwargs):
    """Вызов с замером времени; исключение не роняет прогон."""
    t0 = time.monotonic()
    try:
        value, err = fn(*args, **kwargs), ""
    except Exception as exc:                        # noqa: BLE001 — прогон не должен падать
        value, err = None, f"{type(exc).__name__}: {exc}"
    return value, round(time.monotonic() - t0, 2), err


def series_line(counts: dict[int, int]) -> str:
    if not counts:
        return "—"
    return " ".join(f"{y}:{counts.get(y, 0)}" for y in YEARS)


def main() -> None:
    sources = [ArxivSource(), CrossrefSource(), EPOSource(), WikipediaSource()]
    # Времена имеют смысл только вместе с состоянием кэша — фиксируем его.
    cached = sum(1 for s in sources for _ in s.cache.dir.glob("*.json"))
    state = "кэш пустой" if not cached else f"кэш тёплый ({cached} файлов)"
    report: list[str] = [
        "# Прогон коннекторов: наука, патенты, энциклопедия",
        "",
        f"Запуск: {time.strftime('%Y-%m-%d %H:%M')} (МСК), сеть — РФ, {state}.",
        f"Термины: {', '.join(TERMS)}. Годы: {YEARS[0]}–{YEARS[-1]}.",
        "",
        "## Что не работает и какие компромиссы приняты",
        "",
        "| Источник | Симптом | Что сделано |",
        "|---|---|---|",
        "| arXiv Atom API | `HTTP 429 Rate exceeded` на любой запрос с этого IP, "
        "включая `search_query=all:electron`. Ответ приходит через ~16 с, то есть "
        "каждая неудачная попытка дорогая. Один раз тот же запрос с браузерным "
        "User-Agent прошёл, при повторе — снова 429, значит режет по IP, а не по UA |"
        " три попытки (обычный UA → браузерный), пауза 3 с между вызовами по правилам "
        "arXiv; после первого отказа в прогоне коннектор помечает себя заблокированным "
        "и берёт **тот же корпус arXiv через индекс OpenAlex** "
        "(`primary_location.source.id:S4306400194`). В `extra[\"via\"]=\"openalex\"` "
        "это помечено |",
        "| EPO SPARQL, `FILTER(CONTAINS(LCASE(?title), …))` | таймаут: 60 с, "
        "пустое тело (curl code 000) — подтверждает research/03 §4.4 |"
        " полнотекстовый индекс jena-text: "
        "`(?s ?score) text:query (patent:titleOfInvention \"\\\"фраза\\\"\" N)` — "
        "0.3–0.6 с вместо таймаута |",
        "| EPO, булев поиск | `optical AND circuit AND switching` → 0 результатов, "
        "`+optical +circuit` → HTTP 500, без кавычек слова объединяются по ИЛИ "
        "(«optical circuit switching» = 49 966 = счётчик слова «optical») |"
        " ищем строго точной фразой по названию ИЛИ реферату (оба поля "
        "проиндексированы), «почти совпадения» осознанно не ловим |",
        "| Crossref, `sort=published&order=desc` | наверх всплывают записи с датой "
        "из будущего (2029 год у издателя) и мусор по bag-of-words: по запросу "
        "«optical circuit switching» — офтальмологическая статья |"
        " серверный `filter=until-pub-date:<сегодня>`, затем выборка по "
        "релевантности с запасом, отсев «все слова термина есть в названии» и "
        "только потом сортировка по дате |",
        "| `~/Library/Caches/weak-signals` | macOS вычистил каталог прямо посреди "
        "первого прогона: `FileNotFoundError` на записи через минуту после успешного "
        "создания |"
        " `sources/_cache.py::SafeCache` пересоздаёт каталог на каждой записи и "
        "гасит любую ошибку ввода-вывода в предупреждение |",
        "",
    ]
    timings: list[tuple[str, str, str, float, str]] = []

    for term in TERMS:
        print(f"\n{'=' * 72}\n{term}\n{'=' * 72}")
        report += [f"## «{term}»", ""]

        for src in sources:
            counts, t_counts, err_c = timed(src.year_counts, term, YEARS)
            docs, t_docs, err_d = timed(src.search, term, 5)
            counts = counts or {}
            docs = docs or []
            timings.append((term, src.name, "year_counts", t_counts, err_c))
            timings.append((term, src.name, "search", t_docs, err_d))

            print(f"\n[{src.name}] тип={src.source_type} доверие={src.trust_level}")
            print(f"  ряд ({t_counts} с): {series_line(counts)}{'  ОШИБКА: ' + err_c if err_c else ''}")
            print(f"  документов ({t_docs} с): {len(docs)}{'  ОШИБКА: ' + err_d if err_d else ''}")

            report += [
                f"### {src.name} — {src.source_type}, доверие {src.trust_level}",
                "",
                f"- ряд по годам ({t_counts} с): `{series_line(counts)}`"
                + (f" — **ошибка**: {err_c}" if err_c else ""),
                f"- поиск ({t_docs} с): найдено {len(docs)}"
                + (f" — **ошибка**: {err_d}" if err_d else ""),
            ]

            for d in docs[:2]:
                print(f"    • {d.published} | {d.title[:90]}")
                print(f"      {d.url}")
                if d.snippet:
                    print(f"      {d.snippet[:140]}…")
                report.append(f"  - `{d.published}` [{d.title[:110]}]({d.url}) "
                              f"— {d.language}, {d.source_type}")
            report.append("")

            if src.name == "arXiv" and getattr(src, "fallback_used", False):
                note = "arXiv API отдал 429 — данные взяты через индекс OpenAlex."
                print(f"    ! {note}")
                report += [f"  > {note}", ""]

            if src.name == "Wikipedia":
                p, _, err_p = timed(src.profile, term)
                p = p or {}
                line = (f"en={p.get('exists_en')} ru={p.get('exists_ru')} "
                        f"создана={p.get('created')} "
                        f"просмотров за 12 мес={p.get('pageviews_12m')}"
                        + (f"  ОШИБКА: {err_p}" if err_p else ""))
                print(f"    профиль: {line}")
                report += [f"  - профиль: {line}",
                           f"  - описание: {(p.get('extract') or '—')[:200]}", ""]

    report += ["## Времена ответа (с)", "",
               "| термин | источник | метод | секунд | ошибка |",
               "|---|---|---|---|---|"]
    for term, name, method, sec, err in timings:
        report.append(f"| {term} | {name} | {method} | {sec} | {err or '—'} |")
    report.append("")

    out = ROOT / "docs" / "probe-scholar.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"\nОтчёт: {out}")


if __name__ == "__main__":
    main()
