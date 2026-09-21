"""Проверка методологии на живых данных OpenAlex.

Запуск:
    .venv/bin/python scripts/experiment.py "artificial intelligence" --end-year 2025

Что делает: качает выборку работ области по годам, строит индекс терминов,
считает Emergence Score по Porter (2019) и составной индекс, печатает ТОП-15.
Сюда же встроен режим бэктеста: --end-year 2019 обрезает корпус по дате и
показывает, что алгоритм сказал бы тогда, не зная будущего.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for line in (ROOT / ".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

# Потолок расхода OpenAlex — «на пользовательский запрос» (см. ws.openalex):
# офлайновому пересчёту он бессмыслен, здесь терминов десятки тысяч, а не
# один вопрос жюри. Снимаем до импорта ws.*, где потолок читается.
os.environ.setdefault("WS_OPENALEX_MAX", "0")

from ws.openalex import OpenAlex, abstract_text  # noqa: E402
from ws.terms import TermIndex  # noqa: E402
from ws import scoring, series  # noqa: E402


SUBFIELD_DOMAIN = json.loads((Path(__file__).resolve().parents[1] / "data" /
                              "subfield_domain.json").read_text())


def build_index(oa: OpenAlex, query: str, years: list[int],
                per_year: int, cache: Path) -> TermIndex:
    idx = TermIndex(n_min=1, n_max=3)
    cache.mkdir(parents=True, exist_ok=True)

    for year in years:
        qk = hashlib.sha1(query.encode()).hexdigest()[:10]
        cfile = cache / f"{qk}_{year}_{per_year}.jsonl"
        works = []
        if cfile.exists():
            works = [json.loads(l) for l in cfile.read_text().splitlines() if l.strip()]
            print(f"  {year}: {len(works)} работ из кэша")
        else:
            flt = (f"title_and_abstract.search:{query},"
                   f"publication_year:{year},"
                   f"type:article")
            t0 = time.time()
            try:
                for w in oa.iter_works(flt, per_page=200, max_records=per_year):
                    works.append({
                        "id": w.get("id"),
                        "title": w.get("title") or "",
                        "abstract": abstract_text(w.get("abstract_inverted_index")),
                        "year": w.get("publication_year"),
                        "cited": w.get("cited_by_count", 0),
                        "subfield": ((w.get("primary_topic") or {}).get("subfield") or {}).get("display_name"),
                        "source": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                        "institutions": list({
                            i["display_name"]
                            for a in (w.get("authorships") or [])
                            for i in (a.get("institutions") or [])
                            if i.get("display_name")
                        }),
                        "countries": list({
                            c
                            for a in (w.get("authorships") or [])
                            for c in (a.get("countries") or [])
                        }),
                    })
            except Exception as exc:
                print(f"  {year}: ошибка {exc}")
            cfile.write_text("\n".join(json.dumps(w, ensure_ascii=False) for w in works))
            print(f"  {year}: {len(works)} работ за {time.time()-t0:.1f} c")

        for w in works:
            if not w.get("year"):
                continue
            text = (w["title"] + ". " + w.get("abstract", ""))[:4000]
            idx.add_work(
                year=w["year"],
                text=text,
                subfield=w.get("subfield"),
                meta={"id": w["id"], "title": w["title"], "year": w["year"],
                      "cited": w.get("cited", 0), "source": w.get("source")},
                institutions=w.get("institutions"),
                countries=w.get("countries"),
                title=w["title"],
                domain=SUBFIELD_DOMAIN.get(w.get("subfield") or ""),
            )
    return idx


def score_all(idx: TermIndex, years: list[int], current_year: int,
              exact: dict[str, dict[int, int]] | None = None,
              totals: dict[int, int] | None = None) -> list[dict]:
    """exact/totals — точные ряды из API; если не переданы, считаем по выборке."""
    rows = []
    for term, per_year in idx.counts.items():
        src = (exact or {}).get(term, per_year)
        tot = totals or idx.totals
        if exact is not None and not (exact or {}).get(term):
            continue
        ts = scoring.TermSeries(
            term=term,
            counts={y: src.get(y, 0) for y in years},
            totals={y: tot.get(y, 0) for y in years},
            years=years,
        )
        ok, reason = scoring.passes_porter_filters(ts)
        if not ok:
            continue

        es = scoring.escore(ts)
        fy = scoring.first_mention_year(ts)
        sf = idx.subfields.get(term, {})
        early = set().union(*[sf.get(y, set()) for y in years[:3]]) if sf else set()
        late = set().union(*[sf.get(y, set()) for y in years[-3:]]) if sf else set()

        c = scoring.Components(
            escore=es,
            novelty=scoring.novelty(fy, current_year),
            acceleration=scoring.acceleration(ts),
            persistence=scoring.persistence(ts),
            diffusion=scoring.diffusion(early, late),
            technicality=scoring.technicality(dict(idx.domains.get(term, {}))),
            first_year=fy,
            total_records=sum(ts.counts.values()),
            passed_filters=True,
        )
        rows.append({"term": term, "c": c, "ts": ts,
                     "insts": idx.institutions.get(term, {}),
                     "examples": idx.examples.get(term, [])})

    es_norm = scoring.rank_norm([r["c"].escore for r in rows])
    for r, e in zip(rows, es_norm):
        r["c"].e = e
        r["score"] = scoring.composite(r["c"])
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--per-year", type=int, default=1200)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--max-candidates", type=int, default=500)
    args = ap.parse_args()

    end = args.end_year
    years = list(range(end - 9, end + 1))  # база 3 + актив 7 = 10 лет
    print(f"Область: «{args.query}» | окно {years[0]}-{years[-1]} "
          f"(база {years[0]}-{years[2]}, актив {years[3]}-{years[-1]})")

    oa = OpenAlex()
    lim = oa.remaining()
    print(f"Лимит OpenAlex: остаток {lim['remaining']} из {lim['limit']} запросов\n")

    idx = build_index(oa, args.query, years, args.per_year, ROOT / "data" / "corpus")
    print(f"\nРабот в индексе: {idx.n_works}, сырых терминов: {len(idx.counts)}")

    idx.prune(min_total=scoring.MIN_RECORDS, max_share=0.30)
    print(f"После отсечения редких и общих: {len(idx.counts)}")
    d_t = idx.prune_not_in_titles(min_title_hits=2)
    print(f"После требования встречаться в заголовках: {len(idx.counts)} (убрано {d_t})")
    dropped = idx.prune_unspecific(max_subfields=12)
    print(f"После отсечения неспецифичных (в >12 областях): {len(idx.counts)} (убрано {dropped})")
    idx.dedupe_substrings(ratio=0.85)
    print(f"После склейки подстрок: {len(idx.counts)}")

    freq = {t: sum(v.values()) for t, v in idx.counts.items()}
    cands = sorted(freq, key=freq.get, reverse=True)[:args.max_candidates]
    for t in list(idx.counts):
        if t not in set(cands):
            idx.counts.pop(t, None)
    print(f"\nТочные ряды из API для {len(cands)} кандидатов "
          f"(примерно ${len(cands)*0.0001:.3f})...")
    exact = series.fetch_series(oa, args.query, cands, years, ROOT / "data" / "series")
    totals = series.area_totals(oa, args.query, years, ROOT / "data" / "series")
    got = sum(1 for t in cands if exact.get(t))
    print(f"Получено рядов: {got}")

    rows = score_all(idx, years, end, exact=exact, totals=totals)
    print(f"Прошли пороги Porter: {len(rows)}")
    print(f"Потрачено вызовов: {oa.calls}, примерно ${oa.cost_usd:.4f}\n")

    print(f"{'#':>3} {'терм':<38} {'score':>6} {'EScore':>7} {'тех':>4} {'1-й год':>8} {'работ':>7}")
    print("-" * 86)
    for i, r in enumerate(rows[:args.top], 1):
        c = r["c"]
        print(f"{i:>3} {r['term'][:38]:<38} {r['score']:>6.3f} {c.escore:>7.2f} "
              f"{c.technicality:>4.2f} {str(c.first_year):>8} {c.total_records:>7}")

    out = ROOT / "data" / f"top_{args.query.replace(' ', '_')}_{end}.json"
    out.write_text(json.dumps([
        {"rank": i, "term": r["term"], "score": round(r["score"], 4),
         "components": r["c"].to_dict(),
         "series": {str(y): r["ts"].counts.get(y, 0) for y in years},
         "top_institutions": dict(sorted(r["insts"].items(), key=lambda x: -x[1])[:5]),
         "examples": r["examples"][:3]}
        for i, r in enumerate(rows[:50], 1)
    ], ensure_ascii=False, indent=2))
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()
