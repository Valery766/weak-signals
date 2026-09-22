"""EPO Linked Open Data — патентный ряд по годам без ключа и регистрации.

Эндпоинт `https://data.epo.org/linked-data/query` (Apache Jena Fuseki, видно
по заголовку `fuseki-request-id`), работает из РФ, квота на неделю огромная
(`x-quotaperweek-remaining` ≈ 2.1e7).

Как ищем по тексту. В research/03 §4.4 зафиксировано, что `FILTER(CONTAINS(...))`
по названиям уходит в таймаут (проверено ещё раз 15.09.2026: 60 с, пустой
ответ). Зато у Fuseki включён полнотекстовый индекс jena-text, и запрос
`(?s ?score) text:query (patent:titleOfInvention "…" N)` отрабатывает за
доли секунды. На нём и строим оба метода. Проиндексированы и название, и
реферат — берём объединение, так заметно выше полнота.

Синтаксис индекса (проверено 15.09.2026, экономит полдня):
  * работает только точная фраза в кавычках Lucene: `"\\"federated learning\\""`;
  * без кавычек слова объединяются по ИЛИ — «optical circuit switching» даёт
    49 966 попаданий, то есть ровно счётчик слова «optical». Бесполезно;
  * `optical AND circuit AND switching` возвращает 0 (оператор AND
    анализатором не распознаётся), `+optical +circuit` — HTTP 500.
Отсюда: ищем строго фразой, «почти совпадения» не ловим.

Ограничения источника (из research/03 §4.4, не изменились):
  * полные данные только по EP-публикациям; US/CN — библиографические
    заглушки без названий, RU — ноль записей. Ряд читать как «патентная
    активность в Европе», не как мировую;
  * запаздывание публикации заявки — 18 месяцев от приоритета, поэтому по
    настоящему слабому сигналу патентный ряд часто пустой. Это не сбой
    коннектора, а содержательный факт: технология ещё не дошла до патентов.
"""

from __future__ import annotations

import logging
import re

from . import _http, health
from ._cache import SafeCache
from .base import PATENT, SourceDoc, clean_term

log = logging.getLogger(__name__)

ENDPOINT = "https://data.epo.org/linked-data/query"
JSON = "application/sparql-results+json"

PREFIXES = """PREFIX patent: <http://data.epo.org/linked-data/def/patent/>
PREFIX dcterms: <http://purl.org/dc/terms/>
PREFIX text: <http://jena.apache.org/text#>
"""

# Сколько попаданий берём из полнотекстового индекса под ряд по годам.
# 20 000 хватает с запасом: у «слабого сигнала» публикаций единицы-сотни,
# а больший лимит заметно замедляет ответ.
TEXT_LIMIT = 20000

PUB_URI = re.compile(r"/publication/([A-Z]{2})/([^/]+)/([^/]+)/")


class EPOSource:
    """Коннектор к EPO Linked Open Data (SPARQL)."""

    name = "EPO"
    source_type = PATENT
    trust_level = 1

    def __init__(self, ttl_hours: float = 24 * 7):
        self.cache = SafeCache("epo", ttl_hours)
        # Счётчик состояния источника: без него отказы EPO не видны
        # ни в /api/health, ни в отчёте о прогоне — `health.snapshot()`
        # пропускает источник, который ни разу не отметился.
        self.health = health.tracker("epo", self.name)

    def _sparql(self, query: str, timeout: float = 20.0) -> list[dict] | None:
        """POST запроса (он длинный) → список биндингов или None."""
        r = _http.post(ENDPOINT, {"query": query, "format": JSON},
                       headers={"Accept": JSON}, timeout=timeout,
                       retries=3, pause=3.0, health=self.health, log=log)
        if r is None:
            return None
        try:
            return r.json().get("results", {}).get("bindings", [])
        except ValueError:
            log.warning("EPO отдал не JSON (вероятно, таймаут запроса)")
            return None

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """EP-публикаций, в названии которых есть фраза, по годам публикации.

        `None` — SPARQL-конечная точка не ответила (она отвечает таймаутом
        чаще прочих источников, см. `_sparql`). Нулевой ряд тогда означал бы
        «патентных заявок нет», а у патентов это сильное утверждение: именно
        их отсутствие отличает зарождающуюся технологию от зрелой. Отличать
        обязан экстрактор признаков (ревизия 1, п. 4).
        """
        term = clean_term(term)
        if not term:
            return {}
        key = f"years|{term}"
        hit = self.cache.get(key)
        if hit is None:
            q = PREFIXES + f"""SELECT ?y (COUNT(DISTINCT ?s) AS ?n) WHERE {{
{_match(term)}
  ?s patent:publicationDate ?d .
  BIND(YEAR(?d) AS ?y)
}} GROUP BY ?y ORDER BY ?y"""
            rows = self._sparql(q)
            if rows is None:
                log.warning("EPO: ряд по «%s» не получен", term)
                return None
            hit = {r["y"]["value"]: int(r["n"]["value"]) for r in rows if "y" in r}
            self.cache.set(key, hit)
        # Только точная фраза: откат на двухсловное «ядро» термина измерял
        # активность всего семейства технологий и на кросс-валидации
        # ухудшал модель — ноль здесь честнее, чем чужой ряд.
        return {y: int(hit.get(str(y), 0)) for y in years}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие EP-публикации с фразой в названии, новые первыми."""
        term = clean_term(term)
        if not term:
            return []
        key = f"search|{term}|{limit}"
        hit = self.cache.get(key)
        if hit is not None:
            return [SourceDoc(**d) for d in hit]

        # Берём с запасом: на одну публикацию приходится до трёх названий
        # (en/de/fr), их схлопываем уже в Python.
        q = PREFIXES + f"""SELECT ?s ?d ?title WHERE {{
{_match(term)}
  ?s patent:publicationDate ?d ; patent:titleOfInvention ?title .
}} ORDER BY DESC(?d) LIMIT {max(3, limit * 3)}"""
        rows = self._sparql(q)
        if rows is None:
            return []

        by_uri: dict[str, dict] = {}
        for r in rows:
            uri = r.get("s", {}).get("value")
            if not uri:
                continue
            title = r.get("title", {})
            lang = title.get("xml:lang", "") or "en"
            slot = by_uri.setdefault(uri, {
                "date": r.get("d", {}).get("value", "")[:10],
                "titles": {},
            })
            slot["titles"][lang] = title.get("value", "").strip()

        docs: list[SourceDoc] = []
        for uri, v in sorted(by_uri.items(), key=lambda kv: kv[1]["date"], reverse=True):
            titles = v["titles"]
            lang = "en" if "en" in titles else next(iter(titles), "en")
            title = titles.get(lang, "")
            if not title:
                continue
            m = PUB_URI.search(uri)
            country, number, kind = m.groups() if m else ("EP", "", "")
            espacenet = ("https://worldwide.espacenet.com/patent/search?q=pn%3D"
                         f"{country}{number}") if number else ""
            docs.append(SourceDoc(
                title=title, url=uri, published=v["date"] or None,
                source_name=self.name, source_type=self.source_type,
                language=lang, trust_level=self.trust_level,
                snippet="",
                extra={
                    "publication": f"{country} {number} {kind}".strip(),
                    "espacenet": espacenet,
                    "titles": titles,
                },
            ))
            if len(docs) >= limit:
                break
        if docs:
            self.cache.set(key, [d.to_dict() for d in docs])
        return docs


def _phrase(term: str) -> str:
    """Фраза для jena-text: кавычки Lucene внутри SPARQL-строки."""
    safe = term.replace("\\", " ").replace('"', " ")
    return '"\\"' + safe + '\\""'


def _match(term: str) -> str:
    """Попадание фразы в название ИЛИ в реферат — оба поля проиндексированы."""
    p = _phrase(term)
    return (f"  {{ (?s ?score) text:query (patent:titleOfInvention {p} {TEXT_LIMIT}) }}\n"
            f"  UNION\n"
            f"  {{ (?s ?score) text:query (dcterms:abstract {p} {TEXT_LIMIT}) }}")
