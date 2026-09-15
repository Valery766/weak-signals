#!/usr/bin/env python3
"""Свободный запрос -> ТОП-15 зарождающихся технологических трендов.

Двухэтапная схема:
  1) ДИСКАВЕРИ — по сбалансированной по годам выборке корпуса локально
     находим кандидатов-термины (дёшево, без расхода лимита API);
  2) ПРОВЕРКА — по короткому списку кандидатов запрашиваем точные годовые ряды
     из OpenAlex и пересчитываем индекс уже на полных данных, включая
     «первый год упоминания» по всей базе (этого требует ТЗ).

    python run_demo.py "технологии в ИИ"
    python run_demo.py "artificial intelligence" --verify 60 --top 15
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import corpus, emergence, openalex as oa, terms, verify  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", help="технологическое направление, свободный текст")
    ap.add_argument("--year-now", type=int, default=2026)
    ap.add_argument("--year-from", type=int, default=2016)
    ap.add_argument("--per-year", type=int, default=1000)
    ap.add_argument("--min-docs", type=int, default=12, help="минимум упоминаний в выборке")
    ap.add_argument("--verify", type=int, default=60, help="сколько кандидатов проверять точными рядами")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--cutoff", type=int, default=None, help="бэктест: считать, будто сейчас этот год")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    year_to = args.cutoff or args.year_now

    scope = corpus.resolve_scope(args.query)
    print(f"Область: {scope.label or scope.mode}  [{scope.filter_expr[:80]}]")

    works, sample_sizes, true_totals = corpus.fetch_corpus(
        scope, year_from=args.year_from, year_to=year_to, per_year=args.per_year
    )
    print(f"Корпус: {len(works)} работ за {len(sample_sizes)} лет; {oa.BUDGET}")

    stats = terms.build_term_index(works, min_docs=args.min_docs, min_years=2)
    stats = terms.drop_subsumed(stats)
    print(f"Кандидатов после фильтров: {len(stats)}")

    draft = emergence.score_terms(stats, sample_sizes, year_now=year_to, top_k=10_000)

    if args.no_verify:
        final = draft[: args.top]
    else:
        shortlist = verify.discovery_rank(draft, year_now=year_to, top_n=args.verify)
        print(f"Проверяю точными рядами: {len(shortlist)} кандидатов…")
        verified = []
        for i, s in enumerate(shortlist, 1):
            try:
                es = verify.exact_series(s.term, scope.filter_expr)
            except Exception as exc:
                print(f"  ! {s.term}: {exc}")
                continue
            st = stats[s.term]
            extras = {
                "diffusion": s.components.diffusion,
                "cross_domain": s.components.cross_domain,
                "impact": s.components.impact,
                "venues": len(st.venues),
                "institutions": len(st.institutions),
                "countries": sorted(st.countries)[:12],
                "topics": sorted(st.topics)[:6],
                "citations_per_doc": round(st.citations / max(1, st.total), 1),
                "evidence": st.work_ids[:8],
            }
            verified.append(
                emergence.score_exact(
                    s.term,
                    es.in_scope,
                    true_totals,
                    first_year_global=es.first_year_global,
                    year_now=year_to,
                    extras=extras,
                )
            )
            if i % 10 == 0:
                print(f"  … {i}/{len(shortlist)}  {oa.BUDGET}")
        verified.sort(key=lambda x: -x.score)
        final = verified[: args.top]

    print(f"\nТОП-{len(final)} зарождающихся трендов: «{args.query}» (на {year_to} г.)\n")
    for i, s in enumerate(final, 1):
        r = s.raw
        print(f"{i:2}. {s.term}   [{s.score}]")
        print(f"    {s.why}")
        print(f"    ряд: {r['by_year']}")
        print()

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "query": args.query,
                    "scope": scope.__dict__,
                    "year_now": year_to,
                    "signals": [
                        {
                            "term": s.term,
                            "score": s.score,
                            "why": s.why,
                            "components": s.components.__dict__,
                            "raw": s.raw,
                            "evidence": s.evidence,
                        }
                        for s in final
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"Сохранено: {args.out}")
    print(f"Время: {time.time() - t0:.1f} с; {oa.BUDGET}")


if __name__ == "__main__":
    main()
