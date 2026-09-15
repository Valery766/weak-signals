"""OpenAlex как коннектор по общему контракту (обёртка над ws.openalex.OpenAlex)."""

from __future__ import annotations

import logging

from ..openalex import OpenAlex, abstract_text
from .base import PUBLICATION, DiskCache, SourceDoc, clean_term

log = logging.getLogger(__name__)


class OpenAlexSource:
    name = "OpenAlex"
    source_type = PUBLICATION
    trust_level = 1

    def __init__(self, client: OpenAlex | None = None, ttl_hours: float = 24 * 7):
        self.client = client or OpenAlex()
        self.cache = DiskCache("openalex", ttl_hours)

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряд по годам: все слова термина в названии или аннотации (И, со стеммингом).

        Точная фраза слишком строга для описательных названий сигналов
        («AI agent identity management»: фраза — 2 работы, слова — 754,
        из них 704 за 2025–2026), а именно динамика нам и нужна.
        """
        term = clean_term(term)
        key = f"yc-and|{term}"
        got = self.cache.get(key)
        if got is None:
            try:
                got = {str(y): n for y, n in self.client.year_counts(term).items()}
            except Exception as e:
                log.warning("OpenAlex ряд «%s»: %s", term, e)
                return {}
            self.cache.set(key, got)
        return {y: int(got.get(str(y), 0)) for y in years}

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
