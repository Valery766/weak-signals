"""Crossref REST — издательская активность по термину.

Эндпоинт `https://api.crossref.org/works`, ключ не нужен; параметр `mailto`
переводит в polite pool (быстрее и стабильнее).

Годовой ряд: один запрос на год с `filter=from-pub-date:…,until-pub-date:…`
и `rows=0`, читаем `message.total-results`.

⚠️ Честное ограничение, замеренное в research/02 §3.3: `query.bibliographic`
и `query.title` — это bag-of-words, а не фразовый поиск. «optical circuit
switching» даёт десятки тысяч работ, в которых просто встречаются эти слова
порознь. Поэтому Crossref у нас — вторичный сигнал издательской активности
(и резолвер DOI), а не детектор тренда; вес в скоринге должен быть низким.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

from . import _http, health
from ._cache import SafeCache
from .base import PUBLICATION, SourceDoc, clean_term

log = logging.getLogger(__name__)

API = "https://api.crossref.org/works"
MAILTO = "valeracerevko766@gmail.com"


class CrossrefSource:
    """Коннектор к Crossref REST API."""

    name = "Crossref"
    source_type = PUBLICATION
    trust_level = 1

    def __init__(self, ttl_hours: float = 24 * 7, mailto: str = MAILTO):
        self.cache = SafeCache("crossref", ttl_hours)
        self.mailto = mailto
        # Счётчик состояния источника: без него отказы Crossref не видны
        # ни в /api/health, ни в отчёте о прогоне — `health.snapshot()`
        # пропускает источник, который ни разу не отметился.
        self.health = health.tracker("crossref", self.name)

    def _get(self, params: dict) -> dict | None:
        p = dict(params)
        p["mailto"] = self.mailto
        r = _http.get(API, p, health=self.health, log=log)
        if r is None:
            return None
        try:
            return r.json().get("message", {})
        except ValueError:
            log.warning("Crossref отдал не JSON")
            return None

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Публикаций с термином за каждый год (bag-of-words, см. докстринг)."""
        term = clean_term(term)
        if not term:
            return {}
        out: dict[int, int] = {}
        for y in years:
            key = f"count|{term}|{y}"
            hit = self.cache.get(key)
            if hit is not None:
                out[y] = hit
                continue
            msg = self._get({
                "query.bibliographic": f'"{term}"',
                "filter": f"from-pub-date:{y}-01-01,until-pub-date:{y}-12-31",
                "rows": 0,
            })
            if msg is None:
                log.warning("Crossref: ряд по «%s» неполный, год %s пропущен", term, y)
                continue
            n = int(msg.get("total-results", 0))
            self.cache.set(key, n)
            out[y] = n
        return {y: out[y] for y in years if y in out}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие публикации по термину, новые первыми."""
        term = clean_term(term)
        if not term:
            return []
        key = f"search|{term}|{limit}"
        hit = self.cache.get(key)
        if hit is not None:
            return [SourceDoc(**d) for d in hit]

        today = date.today().isoformat()
        msg = self._get({
            "query.bibliographic": f'"{term}"',
            # Без верхней границы наверх всплывают записи с датой из будущего
            # (издатели ставят 2029 год) — сортировка по дате их и поднимает.
            "filter": f"until-pub-date:{today}",
            # Берём релевантные (сортировка Crossref по умолчанию) с запасом,
            # отсеиваем по словам термина и уже потом сортируем по дате.
            # Чистая сортировка по дате даёт мусор: bag-of-words вытаскивает
            # офтальмологию по запросу «optical circuit switching».
            "rows": max(20, min(limit * 10, 100)),
        })
        if msg is None:
            return []

        horizon = (date.today() + timedelta(days=90)).isoformat()
        words = [w for w in term.lower().split() if len(w) > 2]
        raw: list[tuple[bool, str, dict]] = []
        for it in msg.get("items", []):
            titles = it.get("title") or []
            title = (titles[0] if titles else "").strip()
            doi = it.get("DOI") or ""
            if not title or not doi:
                continue
            published = _date(it)
            if published and published > horizon:
                continue
            hay = title.lower()
            raw.append((all(w in hay for w in words), published or "", it))

        # Сначала записи, где все слова термина есть в названии; внутри — свежие
        # первыми. Если точных совпадений нет, остаётся выдача по релевантности.
        strict = [r for r in raw if r[0]]
        chosen = strict if strict else raw
        chosen.sort(key=lambda r: r[1], reverse=True)

        docs: list[SourceDoc] = []
        for exact, published, it in chosen:
            title = (it.get("title") or [""])[0].strip()
            doi = it.get("DOI") or ""
            containers = it.get("container-title") or []
            docs.append(SourceDoc(
                title=title,
                url=f"https://doi.org/{doi}",
                published=published or None,
                source_name=self.name,
                source_type=self.source_type,
                language=(it.get("language") or "en")[:2],
                trust_level=self.trust_level,
                snippet=_abstract(it),
                extra={
                    "doi": doi,
                    "container": containers[0] if containers else "",
                    "publisher": it.get("publisher", ""),
                    "type": it.get("type", ""),
                    "cited_by": it.get("is-referenced-by-count", 0),
                    "match": "все слова в названии" if exact else "bag-of-words",
                },
            ))
            if len(docs) >= limit:
                break
        if docs:
            self.cache.set(key, [d.to_dict() for d in docs])
        return docs


def _date(item: dict) -> str | None:
    """ISO-дата публикации из date-parts (Crossref даёт [[Y]], [[Y,M]] или [[Y,M,D]])."""
    for field in ("published", "published-online", "published-print", "issued"):
        parts = ((item.get(field) or {}).get("date-parts") or [[]])[0]
        if parts and parts[0]:
            y = int(parts[0])
            m = int(parts[1]) if len(parts) > 1 and parts[1] else 1
            d = int(parts[2]) if len(parts) > 2 and parts[2] else 1
            return f"{y:04d}-{m:02d}-{d:02d}"
    return None


def _abstract(item: dict) -> str:
    """Аннотация есть примерно у 5% записей и приходит в JATS-разметке."""
    raw = item.get("abstract") or ""
    if not raw:
        return ""
    text = raw
    while "<" in text and ">" in text:
        start = text.index("<")
        end = text.index(">", start)
        text = text[:start] + " " + text[end + 1:]
    return " ".join(text.split())[:600]
