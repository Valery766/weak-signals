"""TechCrunch через WordPress REST — единственный из проверенных СМИ,
который отдаёт архивный ряд по годам без ключа.

Проверено из этой сети 15.09.2026:
    GET https://techcrunch.com/wp-json/wp/v2/posts?search=...&after=...&per_page=1
    -> HTTP 200, заголовок `X-WP-Total` = число статей, попавших под фильтр.

Важное ограничение: WordPress ищет по ИЛИ (все слова термина по отдельности),
поэтому счётчик завышен относительно точной фразы. В `search` мы дополнительно
отсеиваем документы, где не встретились все слова термина, а `year_counts`
используем как грубый индикатор внимания прессы, не как точный счётчик.
"""

from __future__ import annotations

import logging
import threading
import time

from .base import NEWS, DiskCache, SourceDoc, clean_term
from .http import cache_set, request

log = logging.getLogger("ws.sources.techcrunch")

API = "https://techcrunch.com/wp-json/wp/v2/posts"


class TechCrunch:
    """Коннектор к архиву TechCrunch."""

    name = "TechCrunch"
    source_type = NEWS
    trust_level = 2

    def __init__(self, ttl_hours: float = 24 * 7):
        self.cache = DiskCache("techcrunch", ttl_hours)
        # WordPress REST у TechCrunch отвечает 403 на очередь параллельных
        # запросов; держим один поток и паузу между вызовами.
        self._lock = threading.Lock()
        self._last = 0.0

    def _get(self, params: dict):
        key = "|".join(f"{k}={v}" for k, v in sorted(params.items()))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        with self._lock:
            gap = 0.8 - (time.monotonic() - self._last)
            if gap > 0:
                time.sleep(gap)
            resp = request(API, params=params)
            self._last = time.monotonic()
        if resp is None:
            log.warning("TechCrunch: нет ответа на %s", key)
            return None
        try:
            body = resp.json()
        except Exception as exc:  # noqa: BLE001
            log.warning("TechCrunch: не разобрали JSON: %s", exc)
            return None
        out = {"total": int(resp.headers.get("X-WP-Total", 0) or 0), "items": body}
        cache_set(self.cache, key, out)
        return out

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Число статей за каждый год.

        Один запрос вместо восьми: берём 100 самых свежих статей окна с датами
        и общий счётчик `X-WP-Total`. Если статей ≤ 100 — распределение по
        годам точное; иначе свежие годы (после года сотой статьи) точные, а
        остаток равномерно ложится на более ранние годы окна. WordPress-API
        TechCrunch однопоточный и медленный, поэтому это главный выигрыш
        по времени живого демо.
        """
        t = clean_term(term)
        out = {y: 0 for y in years}
        data = self._get({
            "search": t,
            "after": f"{years[0]}-01-01T00:00:00",
            "before": f"{years[-1]}-12-31T23:59:59",
            "per_page": 100,
            "orderby": "date",
            "order": "desc",
            "_fields": "date",
        })
        if not data:
            return out
        items = data.get("items") or []
        if not isinstance(items, list):
            return out
        for it in items:
            y = int((it.get("date") or "0000")[:4] or 0)
            if y in out:
                out[y] += 1
        total = int(data.get("total") or 0)
        if total <= len(items) or not items:
            return out
        cutoff = min(int((it.get("date") or "9999")[:4]) for it in items)
        rest = max(total - len(items), 0)
        span = [y for y in years if y < cutoff] or [years[0]]
        for y in span:
            out[y] += rest // len(span)
        out[span[0]] += rest - (rest // len(span)) * len(span)
        return out

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие статьи по термину; оставляем только те, где есть все слова."""
        t = clean_term(term)
        words = [w.lower() for w in t.split() if len(w) > 1]
        data = self._get({
            "search": t,
            "per_page": min(max(limit * 3, 10), 100),
            "orderby": "date",
            "order": "desc",
            "_fields": "id,date,link,title,excerpt",
        })
        if not data:
            return []
        docs = []
        for p in data["items"]:
            title = _strip_html((p.get("title") or {}).get("rendered", ""))
            excerpt = _strip_html((p.get("excerpt") or {}).get("rendered", ""))
            blob = f"{title} {excerpt}".lower()
            if words and not all(w in blob for w in words):
                continue
            docs.append(SourceDoc(
                title=title,
                url=p.get("link", ""),
                published=(p.get("date") or "")[:10] or None,
                source_name=self.name,
                source_type=self.source_type,
                language="en",
                trust_level=self.trust_level,
                snippet=excerpt[:400],
                extra={"wp_id": p.get("id")},
            ))
            if len(docs) >= limit:
                break
        return docs


def _strip_html(text: str) -> str:
    """Убираем разметку и HTML-сущности, которые WordPress отдаёт в rendered."""
    out, tag = [], False
    for ch in text or "":
        if ch == "<":
            tag = True
        elif ch == ">":
            tag = False
        elif not tag:
            out.append(ch)
    s = "".join(out)
    for a, b in (("&#8217;", "’"), ("&#8216;", "‘"), ("&#8220;", "“"),
                 ("&#8221;", "”"), ("&amp;", "&"), ("&nbsp;", " "),
                 ("&#8211;", "–"), ("&#8212;", "—")):
        s = s.replace(a, b)
    return " ".join(s.split())
