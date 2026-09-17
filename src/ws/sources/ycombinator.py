"""Y Combinator — независимое от публикаций подтверждение «зарождения».

Официальный API (`https://api.ycombinator.com/v0.1/companies?page=N`) отдаёт
по 25 компаний на страницу, то есть весь каталог — 249 запросов. Зеркало
`yc-oss.github.io/api/companies/all.json` отдаёт те же ~6 220 компаний одним
файлом (10 МБ), поэтому берём его: скачиваем один раз, кладём в кэш, дальше
ищем локально без сетевых лимитов.

Поле `batch` («Winter 2012», иногда «W12») даёт год → ряд «сколько стартапов
по теме X вышло из YC в каком году».
"""

from __future__ import annotations

import logging
from collections import Counter

from .base import COMPANY, DiskCache, SourceDoc, has_phrase, phrase_forms
from .http import cache_set, get_json

log = logging.getLogger("ws.sources.yc")

ALL_JSON = "https://yc-oss.github.io/api/companies/all.json"

SEASONS = {"winter": 1, "spring": 2, "summer": 3, "fall": 4, "autumn": 4,
           "w": 1, "s": 3, "f": 4, "x": 2, "ik": 3}

# Поля, которые реально нужны карточке — остальное не тащим в кэш.
KEEP = ("name", "slug", "website", "url", "batch", "tags", "industries",
        "team_size", "one_liner", "long_description", "status", "regions",
        "all_locations", "stage", "top_company")


def batch_year(batch: str | None) -> int | None:
    """Год из батча: «Winter 2012» → 2012, «W25» → 2025, «IK12» → 2012."""
    if not batch:
        return None
    b = batch.strip()
    parts = b.split()
    if len(parts) == 2 and parts[1].isdigit():            # «Summer 2024»
        return int(parts[1])
    digits = "".join(ch for ch in b if ch.isdigit())      # «W25», «S26», «IK12»
    if len(digits) == 4:
        return int(digits)
    if len(digits) == 2:
        return 2000 + int(digits)
    return None


class YCombinator:
    """Локальный поиск по каталогу YC."""

    name = "Y Combinator"
    source_type = COMPANY
    trust_level = 3

    def __init__(self, ttl_hours: float = 24 * 30):
        self.cache = DiskCache("ycombinator", ttl_hours)
        self._companies: list[dict] | None = None

    def companies(self) -> list[dict]:
        """Весь каталог: из кэша, иначе одна выкачка."""
        if self._companies is not None:
            return self._companies
        cached = self.cache.get("all")
        if cached is not None:
            self._companies = cached
            return cached
        data = get_json(ALL_JSON)
        if not isinstance(data, list):
            log.warning("Y Combinator: каталог не скачался, отдаём пусто")
            self._companies = []
            return []
        slim = [{k: c.get(k) for k in KEEP} for c in data]
        cache_set(self.cache, "all", slim)
        self._companies = slim
        return slim

    def _match(self, term: str) -> list[dict]:
        """Компании, у которых точная фраза есть в названии, описании или тегах.

        Раньше здесь стояло «фраза ИЛИ все слова по отдельности», то есть
        фактически мешок слов: под «agentic payments» попадала любая компания,
        у которой в описании где-то есть «agent» и где-то «payments». Теперь
        только фраза, с нормализацией дефисов и множественного числа
        (`base.phrase_forms`), поэтому ряд YC совпадает по смыслу с рядами
        остальных источников.
        """
        forms = phrase_forms(term)
        if not forms:
            return []
        hits = []
        for c in self.companies():
            blob = " ".join(str(c.get(k) or "") for k in
                            ("name", "one_liner", "long_description"))
            blob += " " + " ".join(
                str(x) for x in (c.get("tags") or []) + (c.get("industries") or []))
            if has_phrase(blob, forms):
                hits.append(c)
        return hits

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Сколько компаний по теме вышло из YC в каждый год (по батчу)."""
        hist = Counter()
        for c in self._match(term):
            y = batch_year(c.get("batch"))
            if y:
                hist[y] += 1
        return {y: hist.get(y, 0) for y in years}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Компании по теме, самые свежие батчи первыми."""
        hits = self._match(term)
        hits.sort(key=lambda c: (batch_year(c.get("batch")) or 0,
                                 c.get("team_size") or 0), reverse=True)
        docs = []
        for c in hits[:limit]:
            year = batch_year(c.get("batch"))
            one = (c.get("one_liner") or "").strip()
            docs.append(SourceDoc(
                title=c.get("name") or "",
                url=c.get("website") or c.get("url") or "",
                published=f"{year}-01-01" if year else None,
                source_name=self.name,
                source_type=self.source_type,
                language="en",
                trust_level=self.trust_level,
                # Однострочник плюс развёрнутое описание: по нему LLM понимает,
                # какой класс технологии строит стартап.
                snippet=(one + ". " + (c.get("long_description") or "")).strip(". ")[:600],
                extra={
                    "batch": c.get("batch"),
                    "year": year,
                    "tags": c.get("tags") or [],
                    "industries": c.get("industries") or [],
                    "team_size": c.get("team_size"),
                    "status": c.get("status"),
                    "stage": c.get("stage"),
                    "yc_url": c.get("url"),
                    "regions": c.get("regions") or [],
                },
            ))
        return docs
