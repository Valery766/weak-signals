"""OpenAlex как коннектор по общему контракту (обёртка над ws.openalex.OpenAlex).

## Дешёвый вопрос перед дорогим (21.09.2026)

Поиск документов стоит 10 кредитов, ряд по годам — 1 (замер тарифа, см.
`ws.openalex`). При этом обе операции спрашивают одно и то же: фразу в
названии и аннотации. Значит, у пустого ряда и пустого поиска один ответ, и
платить за него десятикратно незачем.

Замер по кэшу ночных прогонов: из 59 фраз сбора по финтеху 20 вернули ноль
документов, из 544 названий кандидатов, по которым известен ряд, пустых 200
(37 %). Проверка соответствия на 240 записях кэша: там, где ряд пустой,
поиск документов НЕ нашёл ничего ни разу — ворота не теряют документов, они
экономят 9 кредитов на каждом пустом вопросе.

Поэтому `search` сначала спрашивает ряд (1 кредит, и он всё равно понадобится
признакам модели — ложится в тот же дисковый кэш), и только если фраза в
индексе есть, идёт за документами. Ряд неизвестен и спросить не вышло —
поиск делаем как раньше: ворота не имеют права отнимать документы из-за
собственного отказа.
"""

from __future__ import annotations

import logging

from ..openalex import OpenAlex, OpenAlexBudgetSpent, abstract_text
from . import health
from .base import (PUBLICATION, SERIES_VERSION, DiskCache, SourceDoc,
                   clean_term)
from .http import cache_set

log = logging.getLogger(__name__)


class OpenAlexSource:
    name = "OpenAlex"
    source_type = PUBLICATION
    trust_level = 1

    def __init__(self, client: OpenAlex | None = None, ttl_hours: float = 24 * 7):
        self.client = client or OpenAlex()
        self.cache = DiskCache("openalex", ttl_hours)
        self.health = health.tracker("openalex", self.name)

    # --- учёт обращений ---------------------------------------------------

    def _failed(self, what: str, term: str, exc: Exception) -> None:
        """Отметить неудачу так, чтобы её было видно снаружи, а не только в логе.

        Исчерпанный потолок кредитов отказом НЕ считается: источник исправен,
        это мы решили его больше не тревожить. Отметку об ограничении ставит
        сам счётчик бюджета (`ws.openalex.take`), здесь остаётся только не
        испортить долю отказов — иначе здоровый источник выглядел бы сломанным.
        """
        if isinstance(exc, OpenAlexBudgetSpent):
            log.info("OpenAlex %s «%s»: %s", what, term, exc)
            return
        self.health.fail(str(exc)[:200])
        log.warning("OpenAlex %s «%s»: %s", what, term, exc)

    # --- дешёвые ворота ---------------------------------------------------

    def total_works(self, term: str) -> int | None:
        """Сколько всего работ с этой фразой знает OpenAlex; None — не знаем.

        Считается по тому же ряду по годам, что идёт в признаки, и по всем
        годам ряда, а не по окну признаков: вопрос здесь другой — «существует
        ли фраза в индексе вообще». Ответ берётся из дискового кэша, если он
        там есть, поэтому чаще всего ворота бесплатны.
        """
        term = clean_term(term)
        if not term:
            return 0
        key = f"yc|{SERIES_VERSION}|{term}"
        got = self.cache.get(key)
        if got is None:
            try:
                got = {str(y): n for y, n in self.client.year_counts(f'"{term}"').items()}
            except Exception as e:      # noqa: BLE001 — отказ ворот не должен стоить документов
                self._failed("ряд", term, e)
                return None
            cache_set(self.cache, key, got)
            self.health.ok()
        return sum(int(v) for v in got.values())

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Ряд по годам: точная фраза в названии или аннотации, один вызов API.

        **None — ряда нет вовсе** (источник не ответил либо выбран потолок
        кредитов), и это не то же самое, что пустой ряд. Раньше здесь
        возвращался `{}`, экстрактор признаков превращал его в нули, и
        «OpenAlex молчал» становилось неотличимо от «публикаций нет»: у
        кандидата обнулялись `openalex_present`, `_recent_share`, `_growth`,
        переставали срабатывать правила зрелости `MATURE_OA_*`, а проверка
        названия теряла индексный след и начинала снимать настоящие имена
        как «кусок шапки» (ревизия 1, п. 4). Запрет писать нули при отказе
        прямо назван в docstring `OpenAlexUnavailable` — теперь он соблюдён.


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
                self._failed("ряд", term, e)
                return None
            cache_set(self.cache, key, got)
            self.health.ok()
        return {y: int(got.get(str(y), 0)) for y in years}

    def bag_total(self, term: str, years: list[int]) -> int | None:
        """Контекстный объём: сколько работ находит И-поиск (мешок слов).

        Это НЕ ряд технологии — это масштаб темы, к которой относятся слова
        названия. Нужен ровно для одного: отличить «фразы нет, потому что о
        предмете никто не пишет» от «фразы нет, потому что у зрелой области
        другое устоявшееся название». В признаки идёт только суммарный объём
        и его отношение к фразовому — динамику по-прежнему берём из фразового
        ряда (см. docs/methodology.md, раздел 3).

        `None` — источник не ответил, и это ровно тот случай, ради которого
        признак и заведён: ноль здесь означал бы «по словам названия нет
        вообще ничего», то есть самое сильное из возможных утверждений,
        сделанное по факту отказа сети.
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
                self._failed("И-объём", term, e)
                return None
            cache_set(self.cache, key, got)
            self.health.ok()
        return sum(int(got.get(str(y), 0)) for y in years)

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        term = clean_term(term)
        if len(term) < 3:      # пустой фильтр вернул бы просто самые свежие работы
            return []
        key = f"s|{term}|{limit}"
        got = self.cache.get(key)
        if got is None:
            # Ворота: ряд за 1 кредит вместо поиска за 10 там, где искать
            # нечего. Ноль работ по фразе — ноль документов по ней же.
            if self.total_works(term) == 0:
                return []
            try:
                data = self.client._get("/works", {
                    "filter": f'title_and_abstract.search:"{term}"',
                    "sort": "publication_date:desc",
                    "per_page": min(limit, 50),
                    "select": "id,doi,title,publication_date,language,primary_location,abstract_inverted_index,cited_by_count",
                })
            except Exception as e:
                self._failed("поиск", term, e)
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
            cache_set(self.cache, key, got)
            self.health.ok()
        return [SourceDoc(**d) for d in got[:limit]]
