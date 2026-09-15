"""Точные временные ряды по кандидатам через OpenAlex.

Зачем отдельный модуль. Первая версия считала ряды по выборке корпуса
(2000 работ в год из миллионов) — статистический шум забивал сигнал, и в топ
лезли случайные обороты. Формула Porter рассчитана на ПОЛНЫЙ корпус темы
(в его статье наборы 3–50 тысяч записей целиком), а не на подвыборку.

Решение: выборка используется только для ПОИСКА кандидатов, а ряды берутся
точные — один запрос group_by=publication_year на кандидата по всей базе.
Стоимость: $0.10 за 1000 вызовов, то есть 400 кандидатов обходятся в $0.04.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .openalex import OpenAlex


def _key(area: str, term: str) -> str:
    return hashlib.sha1(f"{area}||{term}".encode()).hexdigest()[:16]


def build_query(area: str, term: str) -> str:
    """Поисковое выражение «термин внутри области».

    OpenAlex понимает фразы в кавычках и оператор AND в title_and_abstract.search.
    Проверено 9 сентября 2026: '"artificial intelligence" AND "federated learning"'
    даёт 2016: 1 ... 2025: 2915 — реальную кривую зарождения.
    """
    return f'"{area}" AND "{term}"'


def fetch_series(oa: OpenAlex, area: str, terms: list[str], years: list[int],
                 cache_dir: Path, workers: int = 4,
                 progress_every: int = 25) -> dict[str, dict[int, int]]:
    """Точные годовые ряды для списка кандидатов. Кэшируется на диск."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[int, int]] = {}
    todo: list[str] = []

    for t in terms:
        f = cache_dir / f"{_key(area, t)}.json"
        if f.exists():
            try:
                raw = json.loads(f.read_text())
                out[t] = {int(k): v for k, v in raw["counts"].items()}
                continue
            except Exception:
                pass
        todo.append(t)

    if not todo:
        return out

    def one(term: str) -> tuple[str, dict[int, int]]:
        counts = oa.year_counts(build_query(area, term))
        f = cache_dir / f"{_key(area, term)}.json"
        f.write_text(json.dumps({"area": area, "term": term,
                                 "counts": {str(k): v for k, v in counts.items()}},
                                ensure_ascii=False))
        return term, counts

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, t): t for t in todo}
        for fut in as_completed(futures):
            term = futures[fut]
            try:
                t, counts = fut.result()
                out[t] = counts
            except Exception as exc:
                print(f"    ряд не получен для «{term}»: {exc}")
                out[term] = {}
            done += 1
            if done % progress_every == 0:
                print(f"    получено рядов: {done}/{len(todo)}")

    return out


def area_totals(oa: OpenAlex, area: str, years: list[int],
                cache_dir: Path) -> dict[int, int]:
    """Годовой ряд по всей области — знаменатель нормировки."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"AREA_{_key(area, '')}.json"
    if f.exists():
        raw = json.loads(f.read_text())
        return {int(k): v for k, v in raw["counts"].items()}
    counts = oa.year_counts(f'"{area}"')
    f.write_text(json.dumps({"area": area, "counts": {str(k): v for k, v in counts.items()}},
                            ensure_ascii=False))
    return counts
