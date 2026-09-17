"""TechCrunch через WordPress REST — единственный из проверенных СМИ,
который отдаёт архивный ряд по годам без ключа.

Проверено из этой сети 15.09.2026:
    GET https://techcrunch.com/wp-json/wp/v2/posts?search=...&after=...&per_page=1
    -> HTTP 200, заголовок `X-WP-Total` = число статей, попавших под фильтр.

Фразового режима у WP REST нет — проверено 17.09.2026 на «agentic payments»
за 2019 год: `search=agentic payments`, `search="agentic payments"`,
`search_semantics=exact`, `sentence=1`, `exact=1`, `search_columns=post_title`
дают один и тот же `X-WP-Total` = 51. Поиск идёт по И со стеммингом
(«agentic» → 284 статьи за 2019, «payments» → 985, вместе → 51, а
«zzzqq payments» → 0), то есть 51 статья 2019 года — это «agents» и
«payments» по отдельности.

Поэтому ряд считается так: по каждому году забираем сами статьи (страницами
по 100, поля id/date/title/excerpt) и фильтруем фразу локально по заголовку и
лиду. Если статей с мешком слов не больше 300 — просмотрены все, счёт точный;
если больше, счёт масштабируется по доле фразовых попаданий в просмотренных.
Замер по «agentic payments»: 2019 — 51 статья по словам и 0 по фразе,
2026 — 47 и 1.
"""

from __future__ import annotations

import logging
import threading
import time

from .base import (NEWS, SERIES_VERSION, DiskCache, SourceDoc, clean_term,
                   has_phrase, phrase_forms)
from .http import cache_set, request

log = logging.getLogger("ws.sources.techcrunch")

API = "https://techcrunch.com/wp-json/wp/v2/posts"

# Сколько страниц по 100 статей просматриваем в одном году, прежде чем
# перейти к оценке по доле. Триста статей в год хватает: даже у самых
# «прессуемых» терминов («open banking» — 678 статей за 2022 год по
# мешку слов) фразовых попаданий единицы.
MAX_PAGES = 3


class TechCrunch:
    """Коннектор к архиву TechCrunch."""

    name = "TechCrunch"
    source_type = NEWS
    trust_level = 2

    def __init__(self, ttl_hours: float = 24 * 7, workers: int = 3, gap: float = 0.35):
        self.cache = DiskCache("techcrunch", ttl_hours)
        # WordPress REST у TechCrunch отвечает 403 на плотную очередь запросов.
        # Замер 17.09.2026: 24 запроса в три потока с шагом 0,3 с — все 200,
        # 0,30 с на запрос (в один поток выходило 0,90 с — время съедала сеть,
        # а не сервер). Фразовый ряд требует до 8–20 запросов на термин, так
        # что именно этот запас и делает пересчёт реальным по времени.
        self._sem = threading.Semaphore(workers)
        self._lock = threading.Lock()
        self._gap = gap
        self._last = 0.0

    def _get(self, params: dict, key_prefix: str = ""):
        """Запрос с кэшированием тела ответа (нужен `search`)."""
        key = key_prefix + "|".join(f"{k}={v}" for k, v in sorted(params.items()))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        out = self._fetch(params, key)
        if out is not None:
            cache_set(self.cache, key, out)
        return out

    def _fetch(self, params: dict, key: str = ""):
        """Один вызов API без кэша: возвращает {"total", "items"} или None."""
        with self._sem:
            with self._lock:
                gap = self._gap - (time.monotonic() - self._last)
                if gap > 0:
                    time.sleep(gap)
                self._last = time.monotonic()
            resp = request(API, params=params)
        if resp is None:
            log.warning("TechCrunch: нет ответа на %s", key)
            return None
        try:
            body = resp.json()
        except Exception as exc:  # noqa: BLE001
            log.warning("TechCrunch: не разобрали JSON: %s", exc)
            return None
        return {"total": int(resp.headers.get("X-WP-Total", 0) or 0), "items": body}

    def _year_phrase_count(self, term: str, year: int, forms: tuple[str, ...]) -> int | None:
        """Статей с фразой за один год. None — источник не ответил.

        Забираем статьи страницами по 100 (поля id/date/title/excerpt) и
        проверяем фразу локально. Если статей по мешку слов не больше
        `MAX_PAGES * 100`, мы видим все — счёт точный. Если больше (у зрелых
        тем бывает 400–700 за год), доля фразовых попаданий в просмотренных
        300 статьях переносится на весь год; выборка берётся внутри одного
        года, поэтому перекоса «только свежие годы» не возникает.
        """
        seen = hits = 0
        total = None
        for page in range(1, MAX_PAGES + 1):
            data = self._fetch({
                "search": term,
                "after": f"{year}-01-01T00:00:00",
                "before": f"{year}-12-31T23:59:59",
                "per_page": 100,
                "page": page,
                "orderby": "date",
                "order": "desc",
                "_fields": "id,date,title,excerpt",
            })
            if data is None:
                return None if total is None else self._scale(total, hits, seen)
            items = data.get("items") or []
            total = int(data.get("total") or 0)
            hits += sum(1 for p in items if has_phrase(_blob(p), forms))
            seen += len(items)
            if seen >= total or len(items) < 100:
                return hits                   # просмотрены все статьи года
        return self._scale(total or 0, hits, seen)

    @staticmethod
    def _scale(total: int, hits: int, seen: int) -> int:
        """Перенос доли фразовых попаданий из выборки на весь год."""
        if not seen or not total:
            return 0
        return hits if total <= seen else int(round(total * hits / seen))

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряд по годам: статьи с точной фразой в заголовке или лиде.

        Считается по годам (`_year_phrase_count`), 1–3 запроса на год вместо
        прежних трёх на весь ряд. Дороже по времени, но прежний ряд был
        главным источником грязи в признаках: 66 статей 2019 года по «agentic
        payments» делали любой новый термин восьмилетним, а сам ряд —
        убывающим (66 в 2019 → 58 в 2026), то есть с обратной динамикой.
        В кэш ложится посчитанное число, поэтому повторные прогоны бесплатны.
        """
        t = clean_term(term)
        out = {y: 0 for y in years}
        forms = phrase_forms(t)
        if not forms:
            return out
        for y in years:
            # В кэш ложится только посчитанное число: сотня статей на каждый
            # год каждого термина раздула бы каталог кэша до сотен мегабайт.
            key = f"{SERIES_VERSION}|count{MAX_PAGES}|{t}|{y}"
            hit = self.cache.get(key)
            if hit is not None:
                out[y] = int(hit)
                continue
            n = self._year_phrase_count(t, y, forms)
            if n is None:
                continue                      # источник не ответил — год пропускаем
            out[y] = n
            cache_set(self.cache, key, n)
        return out

    def bag_total(self, term: str, years: list[int]) -> int:
        """Контекстный объём: статьи по мешку слов за переданные годы, один запрос.

        Тот самый счётчик, который раньше служил рядом по годам. Как ряд он
        негоден (66 статей 2019 года про «agentic payments» — это «agents» и
        «payments» по отдельности), но как контекст полезен: показывает, есть
        ли вообще пресса вокруг слов названия и насколько она свежая.
        Экстрактор зовёт метод дважды — на всё окно и на последние два года.
        """
        t = clean_term(term)
        if not t:
            return 0
        data = self._get({"search": t, "after": f"{years[0]}-01-01T00:00:00",
                          "before": f"{years[-1]}-12-31T23:59:59",
                          "per_page": 1, "_fields": "id"})
        return int(data.get("total") or 0) if data else 0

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


def _blob(post: dict) -> str:
    """Заголовок и лид статьи — то, по чему проверяется фраза."""
    return (_strip_html((post.get("title") or {}).get("rendered", "")) + " "
            + _strip_html((post.get("excerpt") or {}).get("rendered", "")))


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
