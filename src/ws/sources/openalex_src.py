"""OpenAlex как коннектор по общему контракту (обёртка над ws.openalex.OpenAlex)."""

from __future__ import annotations

import logging

from ..openalex import OpenAlex, abstract_text
from .base import (PUBLICATION, SERIES_VERSION, DiskCache, SourceDoc,
                   clean_term)

log = logging.getLogger(__name__)


class OpenAlexSource:
    name = "OpenAlex"
    source_type = PUBLICATION
    trust_level = 1

    def __init__(self, client: OpenAlex | None = None, ttl_hours: float = 24 * 7):
        self.client = client or OpenAlex()
        self.cache = DiskCache("openalex", ttl_hours)

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряд по годам: точная фраза в названии или аннотации, один вызов API.

        Кавычки в фильтре `title_and_abstract.search` — это фразовый поиск
        OpenAlex. Раньше здесь стоял И-поиск (все слова термина по отдельности,
        со стеммингом), и он ломал саму методику: «agentic payments» получал
        ~500 публикаций в год начиная с 2019 — это работы про «agents» и
        «payments» по отдельности, термин выглядел старым и объёмным.
        Замер 17.09.2026 («agentic payments», 2019 → 2026):
            И-поиск: 469, 530, 489, 497, 509, 505, 609, 1682
            фраза  :   2,   1,   2,   2,   3,   3,  13,  143
        Дефисы OpenAlex нормализует сам: «co-packaged optics» и
        «co packaged optics» дают один и тот же ряд (проверено).

        Ноль по фразе означает ноль: отката на И-поиск нет — именно он и был
        источником грязных рядов.
        """
        term = clean_term(term)
        if not term:
            return {y: 0 for y in years}
        key = f"yc|{SERIES_VERSION}|{term}"
        got = self.cache.get(key)
        if got is None:
            try:
                raw = self.client.year_counts(f'"{term}"')
                got = {str(y): n for y, n in raw.items()}
            except Exception as e:
                log.warning("OpenAlex ряд «%s»: %s", term, e)
                return {}
            self.cache.set(key, got)
        return {y: int(got.get(str(y), 0)) for y in years}

    def bag_total(self, term: str, years: list[int]) -> int:
        """Контекстный объём: сколько работ находит И-поиск (мешок слов).

        Это НЕ ряд технологии — это масштаб темы, к которой относятся слова
        названия. Нужен ровно для одного: отличить «фразы нет, потому что о
        предмете никто не пишет» от «фразы нет, потому что у зрелой области
        другое устоявшееся название». В признаки идёт только суммарный объём
        и его отношение к фразовому — динамику по-прежнему берём из фразового
        ряда (см. docs/methodology.md, раздел 3).
        """
        term = clean_term(term)
        if not term:
            return 0
        key = f"bag|{SERIES_VERSION}|{term}"
        got = self.cache.get(key)
        if got is None:
            try:
                got = {str(y): n for y, n in self.client.year_counts(term).items()}
            except Exception as e:
                log.warning("OpenAlex И-объём «%s»: %s", term, e)
                return 0
            self.cache.set(key, got)
        return sum(int(got.get(str(y), 0)) for y in years)

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        term = clean_term(term)
        if len(term) < 3:      # пустой фильтр вернул бы просто самые свежие работы
            return []
        key = f"s|{term}|{limit}"
        got = self.cache.get(key)
        if got is None:
            try:
                data = self.client._get("/works", {
                    "filter": f'title_and_abstract.search:"{term}"',
                    "sort": "publication_date:desc",
                    "per_page": min(limit, 50),
                    "select": "id,doi,title,publication_date,language,primary_location,abstract_inverted_index,cited_by_count",
                })
            except Exception as e:
                log.warning("OpenAlex поиск «%s»: %s", term, e)
                return []
            got = []
            for w in data.get("results", []):
                loc = (w.get("primary_location") or {}).get("source") or {}
                got.append({
                    "title": w.get("title") or "",
                    "url": w.get("doi") or w.get("id") or "",
                    "published": w.get("publication_date"),
                    "source_name": "OpenAlex" + (f" · {loc['display_name']}" if loc.get("display_name") else ""),
                    "source_type": PUBLICATION,
                    "language": w.get("language") or "en",
                    "trust_level": 1,
                    "snippet": abstract_text(w.get("abstract_inverted_index"))[:600],
                    "extra": {"cited": w.get("cited_by_count", 0)},
                })
            self.cache.set(key, got)
        return [SourceDoc(**d) for d in got[:limit]]
