"""Википедия — признаки зрелости термина, а не зарождения.

Логика для карточки тренда: у настоящей технологии рано или поздно появляется
статья, и по ней видно, насколько тема уже «всем известна».

  * есть ли статья в en- и ru-Википедии (`action=query&titles=`, с редиректами);
  * дата создания статьи — первая ревизия
    (`prop=revisions&rvlimit=1&rvdir=newer`);
  * просмотры за последние 12 полных месяцев — Wikimedia pageviews REST
    (research/04 §Г.5), ряд месячный, с 2015 года, без ключа;
  * краткое описание (`prop=extracts&exintro`) — идёт прямо в поле
    «мотивация» карточки.

⚠️ Статья появляется ПОСЛЕ того, как тренд стал заметен, поэтому дата создания
завышает «первый год упоминания». Это подтверждение зрелости и отрицательный
фильтр («слишком известно — уже не слабый сигнал»), а не сигнал зарождения.
Поэтому `year_counts` здесь осознанно пустой.

⚠️ User-Agent с контактом обязателен: Wikimedia отдаёт 403 анонимным клиентам.
"""

from __future__ import annotations

import logging
from datetime import date
from urllib.parse import quote

from . import _http
from ._cache import SafeCache
from .base import ENCYCLOPEDIA, SourceDoc, clean_term

log = logging.getLogger(__name__)

API = "https://{lang}.wikipedia.org/w/api.php"
PAGEVIEWS = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
             "{lang}.wikipedia/all-access/all-agents/{title}/monthly/{start}/{end}")


class WikipediaSource:
    """Коннектор к Википедии и Wikimedia pageviews."""

    name = "Wikipedia"
    source_type = ENCYCLOPEDIA
    trust_level = 2

    def __init__(self, ttl_hours: float = 24 * 7):
        self.cache = SafeCache("wikipedia", ttl_hours)

    # --- низкий уровень -------------------------------------------------

    def _api(self, lang: str, params: dict) -> dict | None:
        p = {"format": "json", "formatversion": "2", **params}
        r = _http.get(API.format(lang=lang), p, log=log)
        if r is None:
            return None
        try:
            return r.json().get("query", {})
        except ValueError:
            log.warning("Википедия (%s) отдала не JSON", lang)
            return None

    def _created(self, lang: str, title: str) -> str | None:
        """Дата первой ревизии статьи — когда её вообще завели."""
        q = self._api(lang, {
            "action": "query", "titles": title, "redirects": 1,
            "prop": "revisions", "rvlimit": 1, "rvdir": "newer",
            "rvprop": "timestamp",
        })
        for page in (q or {}).get("pages", []):
            revs = page.get("revisions") or []
            if revs:
                return (revs[0].get("timestamp") or "")[:10] or None
        return None

    def _pageviews(self, lang: str, title: str) -> tuple[int, dict[str, int]]:
        """Сумма и помесячный ряд просмотров за 12 последних полных месяцев."""
        today = date.today()
        cur = today.year * 12 + today.month - 1          # текущий месяц, 0-based
        first = cur - 12
        start = f"{first // 12:04d}{first % 12 + 1:02d}0100"
        end = f"{cur // 12:04d}{cur % 12 + 1:02d}0100"
        url = PAGEVIEWS.format(lang=lang, title=quote(title.replace(" ", "_"), safe=""),
                               start=start, end=end)
        r = _http.get(url, log=log)
        if r is None:
            return 0, {}
        try:
            items = r.json().get("items", [])
        except ValueError:
            return 0, {}
        series: dict[str, int] = {}
        for it in items:
            ts = it.get("timestamp", "")[:6]
            if not ts:
                continue
            month = int(ts[:4]) * 12 + int(ts[4:6]) - 1
            if month >= cur:          # текущий месяц неполный — не берём
                continue
            series[f"{ts[:4]}-{ts[4:6]}"] = it.get("views", 0)
        keep = dict(sorted(series.items())[-12:])
        return sum(keep.values()), keep

    # --- профиль термина ------------------------------------------------

    def profile(self, term: str) -> dict:
        """Признаки зрелости термина по Википедии. При сбое — пустые поля."""
        term = clean_term(term)
        empty = {"exists_en": False, "exists_ru": False, "title_en": None,
                 "title_ru": None, "url": None, "created": None,
                 "pageviews_12m": 0, "pageviews_monthly": {}, "extract": ""}
        if not term:
            return empty
        key = f"profile|{term}"
        hit = self.cache.get(key)
        if hit is not None:
            return hit

        q = self._api("en", {
            "action": "query", "titles": term, "redirects": 1,
            "prop": "extracts|langlinks|pageprops",
            "exintro": 1, "explaintext": 1, "exsentences": 3,
            "lllang": "ru", "lllimit": 1,
        })
        if q is None:
            log.warning("Википедия: профиль «%s» не получен", term)
            return empty

        out = dict(empty)
        pages = q.get("pages", [])
        page = pages[0] if pages else {}
        props = page.get("pageprops") or {}
        if not page.get("missing") and "disambiguation" not in props:
            title = page.get("title") or term
            out["exists_en"] = True
            out["title_en"] = title
            out["url"] = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
            out["extract"] = " ".join((page.get("extract") or "").split())
            out["created"] = self._created("en", title)
            out["pageviews_12m"], out["pageviews_monthly"] = self._pageviews("en", title)
            links = page.get("langlinks") or []
            if links:
                out["exists_ru"] = True
                out["title_ru"] = links[0].get("title")

        if not out["exists_ru"]:
            # Термин могли перевести иначе или ru-статья живёт отдельно.
            qr = self._api("ru", {"action": "query", "titles": term, "redirects": 1})
            for p in (qr or {}).get("pages", []):
                if not p.get("missing"):
                    out["exists_ru"] = True
                    out["title_ru"] = p.get("title")

        if not out["exists_en"] and out["exists_ru"]:
            out["created"] = self._created("ru", out["title_ru"])
            out["pageviews_12m"], out["pageviews_monthly"] = self._pageviews(
                "ru", out["title_ru"])
            out["url"] = "https://ru.wikipedia.org/wiki/" + quote(
                (out["title_ru"] or "").replace(" ", "_"))

        self.cache.set(key, out)
        return out

    # --- контракт источника ---------------------------------------------

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряд по годам Википедия не даёт — см. докстринг модуля."""
        return {}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Одна статья-энциклопедия, если она существует."""
        p = self.profile(term)
        if not p.get("url"):
            return []
        lang = "en" if p.get("exists_en") else "ru"
        return [SourceDoc(
            title=p.get("title_en") or p.get("title_ru") or term,
            url=p["url"],
            published=p.get("created"),
            source_name=self.name,
            source_type=self.source_type,
            language=lang,
            trust_level=self.trust_level,
            snippet=(p.get("extract") or "")[:600],
            extra={
                "exists_en": p["exists_en"],
                "exists_ru": p["exists_ru"],
                "title_ru": p.get("title_ru"),
                "pageviews_12m": p.get("pageviews_12m", 0),
            },
        )][:max(1, limit)]
