"""Полный пайплайн: запрос пользователя -> ТОП-N зарождающихся трендов.

Ровно то, что требует ТЗ Газпромбанка: пользователь вводит технологическое
направление, сервис возвращает список трендов с мотивацией, кейс-примером,
источником и прозрачной методологией.

Ускорение против первой версии: кандидатов ищем ТОЛЬКО в свежих работах
(последние 3 года окна) — зарождающиеся термины по определению там и живут,
а качать десять лет корпуса ради этого незачем. Точные ряды всё равно берутся
из API по каждому кандидату, поэтому качество не страдает.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path

from .openalex import OpenAlex, abstract_text
from .terms import TermIndex
from . import scoring, series, wiki
from .classifier import Classifier

ROOT = Path(__file__).resolve().parents[2]
# Данные держим ВНЕ iCloud: папка на Рабочем столе синхронизируется, и тысячи
# мелких файлов кэша загоняют fileproviderd/bird в полку по CPU, из-за чего
# тормозит вся система, включая наш сервер.
DATA = Path(os.environ.get("WS_DATA_DIR") or (Path.home() / "weak-signals-data"))
DATA.mkdir(parents=True, exist_ok=True)
# Карта «подобласть → домен» нужна только режиму v1; в свежем контейнере её
# может не быть — тогда technicality считается без неё.
_sd = DATA / "subfield_domain.json"
SUBFIELD_DOMAIN = json.loads(_sd.read_text()) if _sd.exists() else {}


@dataclass
class TrendCard:
    """Карточка тренда — единица выдачи сервиса."""
    rank: int
    term: str
    score: float
    escore: float
    first_year: int | None
    total_works: int
    series: dict[str, int]
    components: dict
    top_institutions: dict[str, int]
    top_countries: dict[str, int]
    examples: list[dict]
    growth_x: float          # во сколько раз выросло за окно
    category: str = ""       # вердикт классификатора
    motivation: str = ""     # заполняет LLM-слой
    case_example: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _cache_key(area: str, end_year: int, per_year: int, max_cand: int) -> str:
    raw = f"{area}|{end_year}|{per_year}|{max_cand}|v5"
    return hashlib.sha1(raw.encode()).hexdigest()[:14]


def collect_candidates(oa: OpenAlex, area: str, years: list[int],
                       per_year: int, recent_years: int = 4) -> TermIndex:
    """Кандидаты из свежих работ области."""
    idx = TermIndex(n_min=1, n_max=3)
    cache = DATA / "corpus"
    cache.mkdir(parents=True, exist_ok=True)
    qk = hashlib.sha1(area.encode()).hexdigest()[:10]

    for year in years[-recent_years:]:
        f = cache / f"{qk}_{year}_{per_year}.jsonl"
        if f.exists():
            works = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        else:
            works = []
            flt = (f'title_and_abstract.search:"{area}",'
                   f"publication_year:{year},type:article")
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
                        if i.get("display_name")}),
                    "countries": list({
                        c for a in (w.get("authorships") or [])
                        for c in (a.get("countries") or [])}),
                })
            f.write_text("\n".join(json.dumps(w, ensure_ascii=False) for w in works))

        for w in works:
            if not w.get("year"):
                continue
            idx.add_work(
                year=w["year"],
                text=(w["title"] + ". " + w.get("abstract", ""))[:4000],
                subfield=w.get("subfield"),
                meta={"id": w["id"], "title": w["title"], "year": w["year"],
                      "cited": w.get("cited", 0), "source": w.get("source")},
                institutions=w.get("institutions"),
                countries=w.get("countries"),
                title=w["title"],
                domain=SUBFIELD_DOMAIN.get(w.get("subfield") or ""),
            )
    return idx


def analyze(area: str, end_year: int = 2025, per_year: int = 1500,
            max_candidates: int = 300, top: int = 15,
            use_cache: bool = True, progress=None) -> dict:
    """Главная функция сервиса."""
    def say(msg: str) -> None:
        if progress:
            progress(msg)

    years = list(range(end_year - 9, end_year + 1))
    key = _cache_key(area, end_year, per_year, max_candidates)
    result_file = DATA / "results" / f"{key}.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)

    if use_cache and result_file.exists():
        say("готово из кэша")
        return json.loads(result_file.read_text())

    oa = OpenAlex()
    say(f"Собираю свежие работы области «{area}»")
    idx = collect_candidates(oa, area, years, per_year)
    say(f"Работ: {idx.n_works}, сырых терминов: {len(idx.counts)}")

    idx.prune(min_total=scoring.MIN_RECORDS, max_share=0.30)
    idx.prune_not_in_titles(min_title_hits=2)
    idx.prune_unspecific(max_subfields=12)
    idx.dedupe_substrings(ratio=0.85)
    dp = idx.dedupe_plurals()
    if dp:
        say(f"Склеено форм единственного и множественного числа: {dp}")
    say(f"Кандидатов после фильтров: {len(idx.counts)}")

    freq = {t: sum(v.values()) for t, v in idx.counts.items()}
    cands = sorted(freq, key=freq.get, reverse=True)[:max_candidates]

    say(f"Точные ряды по {len(cands)} кандидатам")
    exact = series.fetch_series(oa, area, cands, years, DATA / "series")
    totals = series.area_totals(oa, area, years, DATA / "series")

    say("Проверяю кандидатов по Википедии")
    wikis = wiki.annotate(cands, DATA / "wiki_cache.json", progress=say)

    clf = Classifier(model=os.getenv("YC_MODEL", "yandexgpt"))
    if clf.available:
        say(f"Классифицирую {len(cands)} кандидатов моделью")
        cats = clf.classify(area, cands, DATA / "classify_cache.json", progress=say)
        kept = [t for t in cands if cats.get(t) == "технология"]
        say(f"Признано технологиями: {len(kept)} из {len(cands)}"
            f" (вызовов {clf.calls}, токенов {clf.tokens})")
        if kept:
            cands = kept
    else:
        cats = {}
        say("Классификатор недоступен: нет ключа Yandex AI Studio")

    rows = []
    for term in cands:
        counts = exact.get(term) or {}
        if not counts:
            continue
        ts = scoring.TermSeries(
            term=term,
            counts={y: counts.get(y, 0) for y in years},
            totals={y: totals.get(y, 0) for y in years},
            years=years,
        )
        ok, _ = scoring.passes_porter_filters(ts)
        if not ok:
            continue

        fy = scoring.first_mention_year(ts)
        sf = idx.subfields.get(term, {})
        early = set().union(*[sf.get(y, set()) for y in years[:3]]) if sf else set()
        late = set().union(*[sf.get(y, set()) for y in years[-3:]]) if sf else set()

        c = scoring.Components(
            escore=scoring.escore(ts),
            novelty=scoring.novelty(fy, end_year),
            acceleration=scoring.acceleration(ts),
            persistence=scoring.persistence(ts),
            diffusion=scoring.diffusion(early, late),
            technicality=scoring.technicality(dict(idx.domains.get(term, {}))),
            notability=1.0 if (wikis.get(term) or {}).get("extract") else 0.25,
            first_year=fy,
            total_records=sum(ts.counts.values()),
            passed_filters=True,
        )
        first3 = sum(ts.counts.get(y, 0) for y in years[:3]) or 1
        last3 = sum(ts.counts.get(y, 0) for y in years[-3:])
        rows.append({"term": term, "c": c, "ts": ts,
                     "growth": round(last3 / first3, 1),
                     "insts": idx.institutions.get(term, {}),
                     "countries": idx.countries.get(term, {}),
                     "wiki": wikis.get(term) or {},
                     "category": cats.get(term, ""),
                     "examples": idx.examples.get(term, [])})

    for r, e in zip(rows, scoring.rank_norm([r["c"].escore for r in rows])):
        r["c"].e = e
        r["score"] = scoring.composite(r["c"])
    rows.sort(key=lambda r: r["score"], reverse=True)

    cards = [
        TrendCard(
            rank=i,
            term=r["term"],
            score=round(r["score"], 4),
            escore=round(r["c"].escore, 2),
            first_year=r["c"].first_year,
            total_works=r["c"].total_records,
            series={str(y): r["ts"].counts.get(y, 0) for y in years},
            components={k: round(v, 3) for k, v in r["c"].to_dict().items()
                        if isinstance(v, float)},
            top_institutions=dict(sorted(r["insts"].items(), key=lambda x: -x[1])[:5]),
            top_countries=dict(sorted(r["countries"].items(), key=lambda x: -x[1])[:5]),
            examples=r["examples"][:3],
            growth_x=r["growth"],
            category=r["category"],
            motivation=(r["wiki"].get("extract") or "")[:400],
        ).to_dict()
        for i, r in enumerate(rows[:top], 1)
    ]

    out = {
        "area": area,
        "end_year": end_year,
        "years": years,
        "base_period": [years[0], years[2]],
        "active_period": [years[3], years[-1]],
        "area_totals": {str(y): totals.get(y, 0) for y in years},
        "candidates_scored": len(rows),
        "api_calls": oa.calls,
        "weights": scoring.WEIGHTS,
        "trends": cards,
    }
    result_file.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    say("готово")
    return out
