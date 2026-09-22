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
import os
import threading
import time
from collections import Counter

from . import health
from .base import COMPANY, DiskCache, SourceDoc, normalize, phrase_forms
from .http import cache_set, get_json

log = logging.getLogger("ws.sources.yc")

ALL_JSON = "https://yc-oss.github.io/api/companies/all.json"

# Сколько секунд не повторять выкачку после неудачи. Каталог — один файл на
# 10 МБ, и дёргать его заново на каждого из сорока кандидатов незачем: внутри
# одного прогона отказ так и останется отказом. Но и запоминать его навсегда
# нельзя — следующий вопрос жюри должен получить живой источник.
RETRY_AFTER_S = float(os.getenv("WS_YC_RETRY_AFTER_S") or 300)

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
        # Нормализованный текст каталога: (каталог, список строк). Считается
        # один раз на загрузку — см. `_blobs`.
        self._blob_cache: tuple[list[dict], list[str]] | None = None
        self._failed_at = 0.0
        self._lock = threading.Lock()
        self.health = health.tracker("yc", self.name)

    def companies(self) -> list[dict] | None:
        """Весь каталог: из кэша, иначе одна выкачка. None — каталога нет.

        Правка 21.09.2026 (ревизия 1, п. 4). Раньше неудачная выкачка писала
        `self._companies = []` — и это «пусто» жило до перезапуска процесса.
        Дальше каждый кандидат получал от источника ряд из одних нулей, то
        есть утверждение «по этой теме стартапов из YC не выходило». Ряд YC —
        независимое от публикаций свидетельство того, что технологию берут в
        дело, поэтому подменять его отказ нулями нельзя: выдача при этом не
        пустеет, а тихо перекашивается, и увидеть это снаружи было нечем.

        Теперь отказ — это `None`, и запоминается он на `RETRY_AFTER_S`, а не
        навсегда: внутри одного прогона повторная выкачка десятимегабайтного
        файла бессмысленна, а следующий вопрос жюри должен получить живой
        источник.
        """
        with self._lock:
            if self._companies is not None:
                return self._companies
            if self._failed_at and time.monotonic() - self._failed_at < RETRY_AFTER_S:
                return None
        cached = self.cache.get("all")
        if cached is not None:
            with self._lock:
                self._companies = cached
            return cached
        data = get_json(ALL_JSON)
        if not isinstance(data, list):
            log.warning("Y Combinator: каталог не скачался — по этому запросу "
                        "источник отвечает «не знаю», а не «стартапов нет»")
            self.health.fail("каталог не скачался")
            with self._lock:
                self._failed_at = time.monotonic()
            return None
        slim = [{k: c.get(k) for k in KEEP} for c in data]
        cache_set(self.cache, "all", slim)
        self.health.ok()
        with self._lock:
            self._companies = slim
            self._failed_at = 0.0
        return slim

    def _match(self, term: str) -> list[dict] | None:
        """Компании, у которых точная фраза есть в названии, описании или тегах.

        `None` — каталога нет вовсе (см. `companies`), и это не то же самое,
        что «совпадений нет».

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
        каталог = self.companies()
        if каталог is None:
            return None
        # Нормализованный текст каталога считается ОДИН раз на загрузку, а не
        # на каждую фразу. Раньше на каждый вызов пересобиралась строка по
        # всем ~5 000 компаниям и прогонялась через `normalize()` с
        # регулярным выражением; вызовов за прогон — шесть десятков фраз
        # сбора плюс кандидаты с синонимами, то есть десятки секунд чистого
        # CPU под GIL, тормозящие и соседние потоки. Результат не меняется:
        # `has_phrase` всё равно нормализует текст перед поиском.
        blobs = self._blobs(каталог)
        return [c for c, blob in zip(каталог, blobs)
                if any(f in blob for f in forms)]

    def _blobs(self, каталог: list[dict]) -> list[str]:
        """Нормализованный текст каждой компании; считается один раз на каталог."""
        with self._lock:
            готово = self._blob_cache
            if готово is not None and готово[0] is каталог:
                return готово[1]
        blobs = []
        for c in каталог:
            text = " ".join(str(c.get(k) or "") for k in
                            ("name", "one_liner", "long_description"))
            text += " " + " ".join(
                str(x) for x in (c.get("tags") or []) + (c.get("industries") or []))
            blobs.append(normalize(text))
        with self._lock:
            self._blob_cache = (каталог, blobs)
        return blobs

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Сколько компаний по теме вышло из YC в каждый год (по батчу).

        `None` — каталог не скачался, ряда нет. Нули означали бы «стартапов
        по теме не выходило» — другое утверждение (ревизия 1, п. 4).
        """
        hits = self._match(term)
        if hits is None:
            return None
        hist = Counter()
        for c in hits:
            y = batch_year(c.get("batch"))
            if y:
                hist[y] += 1
        return {y: hist.get(y, 0) for y in years}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Компании по теме, самые свежие батчи первыми."""
        hits = self._match(term) or []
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
