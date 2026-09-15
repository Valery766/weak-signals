"""Google News RSS — свежие новости по любому запросу из сотен изданий.

Один запрос — до 100 заметок за последние недели с названием издания,
датой и ссылкой; работает и для русскоязычной ленты (hl=ru). Это главный
поставщик венчурно-новостных подтверждений: именно в таких новостях
(«стартап X привлёк раунд на Y») рождаются сигналы из датасета методологов.

Google News — агрегатор, поэтому уровень доверия ставим по изданию:
деловые и профильные СМИ — 2, остальное — 3, а тип документа — «новость».
Ряд по годам агрегатор не даёт (только свежее окно), поэтому в признаки
источник не входит — только в сбор кандидатов и подтверждения.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from urllib.parse import quote_plus

import feedparser
import httpx

from .base import NEWS, DiskCache, SourceDoc, clean_term

log = logging.getLogger("ws.sources.gnews")

UA = "weak-signals/0.1 (https://digital-projects.tech; valeracerevko766@gmail.com)"
RSS = "https://news.google.com/rss/search?q={q}&hl={hl}&gl={gl}&ceid={ceid}"

# Издания, которым ставим доверие 2 (деловые и профильные). Всё остальное — 3.
TRUSTED = ("reuters", "bloomberg", "financial times", "ft.com", "wall street journal", "wsj",
           "techcrunch", "the verge", "wired", "mit technology review", "nature", "science",
           "ieee spectrum", "the register", "venturebeat", "siliconangle", "the information",
           "cnbc", "forbes", "the economist", "коммерсант", "ведомости", "рбк", "интерфакс",
           "тасс", "cnews", "tadviser", "хабр", "habr", "forbes.ru", "banki.ru", "frank media")


def _trust(outlet: str) -> int:
    o = outlet.lower()
    return 2 if any(t in o for t in TRUSTED) else 3


def _date(entry) -> str | None:
    tp = entry.get("published_parsed")
    if tp:
        return datetime(*tp[:3]).strftime("%Y-%m-%d")
    return None


class GoogleNews:
    name = "Google News"
    source_type = NEWS
    trust_level = 3

    def __init__(self, ttl_hours: float = 12, languages: tuple[str, ...] = ("en", "ru")):
        self.cache = DiskCache("gnews", ttl_hours)
        self.languages = languages
        self._last = 0.0

    def _fetch(self, term: str, lang: str) -> list[dict]:
        key = f"{lang}|{term}"
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        hl, gl, ceid = ("ru", "RU", "RU:ru") if lang == "ru" else ("en-US", "US", "US:en")
        url = RSS.format(q=quote_plus(f'"{term}"' if " " in term else term), hl=hl, gl=gl, ceid=ceid)
        # Лёгкая пауза: агрегатор не любит очереди одинаковых запросов.
        gap = 0.4 - (time.monotonic() - self._last)
        if gap > 0:
            time.sleep(gap)
        items: list[dict] = []
        try:
            r = httpx.get(url, headers={"User-Agent": UA}, timeout=20, follow_redirects=True)
            self._last = time.monotonic()
            r.raise_for_status()
            for e in feedparser.parse(r.content).entries:
                title = e.get("title", "")
                outlet = ((e.get("source") or {}).get("title")) or ""
                if outlet and title.endswith(" - " + outlet):
                    title = title[: -len(outlet) - 3]
                summary = re.sub(r"<[^>]+>", " ", e.get("summary", "") or "")
                summary = " ".join(summary.split())
                if outlet and summary.endswith(outlet):
                    summary = summary[: -len(outlet)].rstrip(" -–—")
                items.append({"title": title.strip(), "url": e.get("link", ""), "published": _date(e),
                              "outlet": outlet, "summary": summary[:600], "language": lang})
        except Exception as ex:  # noqa: BLE001
            log.warning("Google News «%s» (%s): %s", term, lang, ex)
            return []
        self.cache.set(key, items)
        return items

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Только свежее окно агрегатора — в признаки не идёт, но сгодится как справка."""
        out = {y: 0 for y in years}
        for it in self._fetch(clean_term(term), "en"):
            y = int((it.get("published") or "0000")[:4] or 0)
            if y in out:
                out[y] += 1
        return out

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        term = clean_term(term)
        if len(term) < 3:
            return []
        docs: list[SourceDoc] = []
        seen: set[str] = set()
        per_lang = max(limit // len(self.languages), 5)
        for lang in self.languages:
            for it in self._fetch(term, lang)[:per_lang]:
                if not it["url"] or it["title"] in seen:
                    continue
                seen.add(it["title"])
                docs.append(SourceDoc(
                    title=it["title"], url=it["url"], published=it["published"],
                    source_name=f"Google News · {it['outlet']}" if it["outlet"] else "Google News",
                    source_type=NEWS, language=lang, trust_level=_trust(it["outlet"]),
                    snippet=it["summary"] or it["title"], extra={"outlet": it["outlet"]}))
        docs.sort(key=lambda d: d.published or "", reverse=True)
        return docs[:limit]
