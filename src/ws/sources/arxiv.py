"""arXiv — препринты, самый ранний след термина в науке.

Atom API: https://export.arxiv.org/api/query (только https, http отдаёт 301).
Годовой ряд считаем фильтром по дате подачи `submittedDate:[YYYY... TO YYYY...]`
и читаем `<opensearch:totalResults>` — один запрос на год, результат кэшируется.

Ограничение сети: arXiv лимитирует 1 запрос / 3 с и режет по IP («Rate
exceeded», HTTP 429). Поэтому между запросами выдерживаем паузу, а если API
упорно отдаёт 429 — берём тот же корпус arXiv через индекс OpenAlex
(source S4306400194). Это честный запасной путь: данные всё те же arXiv-овские,
меняется только индекс, и в `extra["via"]` это помечено.

У запасного пути есть своя цена: он платный, и платит за него тот же ключ
OPENALEX_API_KEY. Значит, кончившийся бюджет ключа бьёт по arXiv вдвойне —
прямой API и так закрыт, а индекс отвечает 429. Поэтому ключ прикладывается
не «если он есть в окружении», а через `ws.openalex.credentials`: это общее
на процесс решение «идти с ключом или без». Если запрос с ключом не прошёл,
коннектор один раз переспрашивает анонимно: ответ без ключа означает, что
дело в бюджете, и об этом отмечается на весь процесс
(`ws.openalex.note_key_exhausted`) — дальше и клиент, и коннектор сразу идут
в анонимный пул, вместо того чтобы поодиночке упираться в один и тот же 429.

## Цена запасного пути и три правила бережливости (21.09.2026)

Замер расхода на один запрос жюри показал, что запасной путь давно перестал
быть запасным: из 5 581 кредита OpenAlex, потраченного за вопрос, около
половины уходило через ЭТОТ коннектор — он получал тот же широкий список
фраз, что и OpenAlex, и те же названия кандидатов с синонимами. Отсюда:

1. **общий кошелёк.** Обращения идут через `ws.openalex.take`, то есть из
   того же потолка кредитов на запрос, что и у клиента OpenAlex: ключ-то
   один. Потолок выбран — в сеть не идём, отвечаем кэшем;
2. **дешёвый вопрос перед дорогим.** Работы arXiv в индексе OpenAlex — это
   подмножество всех работ OpenAlex. Значит, если фразы нет во всём индексе
   (ряд по годам, 1 кредит, обычно уже в кэше), то в arXiv её тем более нет,
   и поиск за 10 кредитов не нужен;
3. **пустой ответ — тоже ответ.** Раньше пустой результат в кэш не попадал
   («if docs»), и одна и та же бесплодная фраза стоила 10 кредитов в каждом
   прогоне. Теперь пустой список кэшируется наравне с непустым.
"""

from __future__ import annotations

import logging
import os
import time
import xml.etree.ElementTree as ET

from .. import openalex as openalex_api
from . import _http, health
from ._cache import SafeCache
from .base import PREPRINT, SourceDoc, clean_term

log = logging.getLogger(__name__)

API = "https://export.arxiv.org/api/query"
OPENALEX = "https://api.openalex.org/works"
ARXIV_IN_OPENALEX = "S4306400194"

NS = {
    "a": "http://www.w3.org/2005/Atom",
    "os": "http://a9.com/-/spec/opensearch/1.1/",
}

MIN_GAP = 3.0        # лимит arXiv: не чаще одного запроса в 3 секунды


class ArxivSource:
    """Коннектор к arXiv Atom API с запасным путём через OpenAlex."""

    name = "arXiv"
    source_type = PREPRINT
    trust_level = 1

    def __init__(self, ttl_hours: float = 24 * 7, science=None):
        self.cache = SafeCache("arxiv", ttl_hours)
        # Счётчик состояния источника: без него отказы arXiv не были видны
        # ни в /api/health, ни в отчёте о прогоне — `snapshot()` пропускает
        # источник, который ни разу не отметился.
        self.health = health.tracker("arxiv", self.name)
        self._last_call = 0.0
        # Прямой API arXiv отдаёт 429 с наших адресов, а каждая попытка стоит
        # ~16 с × число потоков. По умолчанию идём сразу через индекс OpenAlex
        # (тот же корпус); прямой API включается переменной ARXIV_DIRECT=1.
        self._blocked = os.getenv("ARXIV_DIRECT", "0") != "1"
        self.fallback_used = False
        # Коннектор OpenAlex, у которого спрашиваем дешёвые ворота (знает ли
        # индекс такую фразу вообще). Реестр источников подставляет сюда
        # ОБЩИЙ экземпляр (`registry.build_sources`), чтобы ворота читали тот
        # же дисковый кэш рядов, который заполняют признаки и проверка фраз.
        self.science = science

    def _known_phrase(self, term: str) -> bool:
        """Есть ли фраза в индексе OpenAlex вообще.

        Ворота бесплатны, когда ряд уже в кэше (его кладут туда проверка фраз
        и признаки), и стоят 1 кредит, когда нет. Ворота молчат — отвечаем
        «есть»: собственный отказ ворот не имеет права стоить документов.
        """
        src = self.science
        if src is None:
            return True
        try:
            total = src.total_works(term)
        except Exception as e:      # noqa: BLE001 — ворота не должны ронять сбор
            log.warning("arXiv: ворота по «%s» не сработали: %s", term, e)
            return True
        return total is None or total > 0

    def _preprint_total(self, term: str) -> int | None:
        """Сколько препринтов с этой фразой в индексе; None — выяснить не вышло.

        Заслон точнее предыдущего: работы в OpenAlex есть, а препринтов может
        не быть вовсе. Замер по кэшу прогонов 20–21.09: из 353 названий, чью
        фразу OpenAlex знает, у 124 (35 %) препринтов ноль — и поиск по ним
        стоил бы 10 кредитов за пустой ответ.

        Ряд по годам признакам модели нужен в любом случае (`arxiv_*`),
        поэтому заслон не добавляет запроса, а лишь делает его первым.
        """
        key = f"oa|years|{term}"
        hit = self.cache.get(key)
        if hit is None:
            self._openalex_years(term, [])          # ряд ляжет в кэш, 1 кредит
            hit = self.cache.get(key)
        if hit is None:
            return None
        return sum(int(v) for v in hit.values())

    # --- низкий уровень -------------------------------------------------

    def _query(self, params: dict) -> ET.Element | None:
        """Один вызов API с соблюдением паузы. None — если не ответил."""
        if self._blocked:
            return None
        gap = MIN_GAP - (time.monotonic() - self._last_call)
        if gap > 0:
            time.sleep(gap)
        r = _http.get(API, params, retries=3, pause=5.0,
                      user_agents=(_http.USER_AGENT, _http.BROWSER_UA,
                                   _http.BROWSER_UA),
                      health=self.health, log=log)
        self._last_call = time.monotonic()
        if r is None:
            # Каждая неудачная попытка стоит ~16 с: дальше в этом прогоне
            # идём сразу запасным путём.
            self._blocked = True
            return None
        try:
            return ET.fromstring(r.text)
        except ET.ParseError as exc:
            log.warning("arXiv отдал не XML: %s", exc)
            return None

    def _openalex_get(self, params: dict):
        """Запрос в OpenAlex по общим правилам ключа, с проверкой бюджета.

        `_http.get` отдаёт только «ответ или None», поэтому причину отказа
        выясняем действием: повторяем тот же запрос без ключа. Ответил —
        значит отказ был про бюджет ключа, а не про сеть, и этот факт
        объявляется на весь процесс. Лишний запрос уходит только при отказе.

        Кредиты списываются из общего на процесс потолка: платит за этот
        запрос тот же ключ, что и за все остальные.
        """
        if not openalex_api.take(openalex_api.call_cost(params), params.get("filter") or "arXiv"):
            return None
        p = openalex_api.credentials(params)
        # Отказ индекса OpenAlex — не отказ arXiv: в реестр состояния arXiv
        # он не пишется (аудит 23.09.2026: жюри видело ложное «arXiv
        # недоступен», когда кончался бюджет ключа OpenAlex). Отказ по бюджету
        # отмечаем как ограничение, а не как поломку.
        r = _http.get(OPENALEX, p, health=None, log=log)
        if r is not None or "api_key" not in p:
            if r is None:
                self.health.limited("индекс OpenAlex не ответил")
            return r
        bare = {k: v for k, v in p.items() if k != "api_key"}
        r = _http.get(OPENALEX, bare, retries=1, health=None, log=log)
        if r is not None:
            openalex_api.note_key_exhausted(
                "индекс OpenAlex ответил без ключа и отказал с ключом —"
                " бюджет OPENALEX_API_KEY исчерпан; продолжаю через анонимный пул")
            log.warning("arXiv: %s", openalex_api.key_exhausted())
            self.health.limited("бюджет ключа OpenAlex исчерпан — через анонимный пул")
        else:
            self.health.limited("индекс OpenAlex не ответил")
        return r

    def _openalex_years(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Запасной ряд: работы arXiv в индексе OpenAlex, один вызов.

        None — ряд выяснить не вышло (индекс не ответил или выбран потолок
        кредитов). Нули в таком случае писать нельзя: ряд препринтов —
        второй по силе положительный предиктор модели, и «мы не спросили»
        не имеет права выглядеть как «препринтов нет» (ревизия 1, п. 4).
        """
        key = f"oa|years|{term}"
        hit = self.cache.get(key)
        if hit is not None:
            self.fallback_used = True
            return {y: int(hit.get(str(y), 0)) for y in years}
        if not self._known_phrase(term):
            # Фразы нет во всём индексе OpenAlex — в его арxiv-части тем более.
            # Пустой ряд здесь — это ответ, а не отказ: кэшируем и не платим.
            self.cache.set(key, {})
            self.fallback_used = True
            return {y: 0 for y in years}
        params = {
            "filter": (f'title_and_abstract.search:"{term}",'
                       f"primary_location.source.id:{ARXIV_IN_OPENALEX}"),
            "group_by": "publication_year",
            "per_page": 200,
            "mailto": os.getenv("OPENALEX_MAILTO", "valeracerevko766@gmail.com"),
        }
        r = self._openalex_get(params)
        if r is None:
            return None
        try:
            groups = r.json().get("group_by", [])
        except ValueError:
            return None
        self.fallback_used = True
        by_year = {str(g.get("key")): g.get("count", 0) for g in groups
                   if str(g.get("key", "")).isdigit()}
        self.cache.set(key, by_year)
        return {y: int(by_year.get(str(y), 0)) for y in years}

    # --- контракт источника ---------------------------------------------

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Сколько препринтов с фразой подано в каждом году. None — не выяснили."""
        term = clean_term(term)
        if not term:
            return {}
        out: dict[int, int] = {}
        missing: list[int] = []
        for y in years:
            hit = self.cache.get(f"count|{term}|{y}")
            if hit is None:
                missing.append(y)
            else:
                out[y] = hit
        # По этому термину уже уходили на запасной путь — не тратим по 16 с
        # на каждую заведомо отбитую попытку достучаться до arXiv.
        if missing and self.cache.get(f"oa|years|{term}") is not None:
            return self._openalex_years(term, years)

        for y in missing:
            q = (f'all:"{term}" AND '
                 f"submittedDate:[{y}01010000 TO {y}12312359]")
            root = self._query({"search_query": q, "start": 0, "max_results": 1})
            node = root.find("os:totalResults", NS) if root is not None else None
            if node is None or not (node.text or "").strip().isdigit():
                # arXiv недоступен — добираем весь ряд через OpenAlex
                log.warning("arXiv: ряд по «%s» берём через OpenAlex", term)
                alt = self._openalex_years(term, years)
                if alt is None:
                    # Ни arXiv, ни индекс OpenAlex не ответили. Годы из кэша
                    # есть, но дописать остальные нулями значит соврать.
                    return None
                for yy, n in alt.items():
                    out.setdefault(yy, n)
                return {y: out.get(y, 0) for y in years}
            n = int(node.text.strip())
            self.cache.set(f"count|{term}|{y}", n)
            out[y] = n
        return {y: out.get(y, 0) for y in years}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие препринты по фразе, новые первыми."""
        term = clean_term(term)
        if not term:
            return []
        key = f"search|{term}|{limit}"
        hit = self.cache.get(key)
        if hit is not None:
            return [SourceDoc(**d) for d in hit]
        if self.cache.get(f"oa|search|{term}|{limit}") is not None:
            return self._openalex_search(term, limit)

        root = self._query({
            "search_query": f'all:"{term}"',
            "start": 0,
            "max_results": max(1, min(limit, 100)),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        if root is None:
            return self._openalex_search(term, limit)

        docs: list[SourceDoc] = []
        for e in root.findall("a:entry", NS):
            title = (e.findtext("a:title", "", NS) or "").strip()
            url = (e.findtext("a:id", "", NS) or "").strip()
            if not title or not url:
                continue
            published = (e.findtext("a:published", "", NS) or "")[:10] or None
            summary = " ".join((e.findtext("a:summary", "", NS) or "").split())
            cats = [c.get("term") for c in e.findall("a:category", NS) if c.get("term")]
            authors = [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)]
            docs.append(SourceDoc(
                title=title, url=url, published=published,
                source_name=self.name, source_type=self.source_type,
                language="en", trust_level=self.trust_level,
                snippet=summary[:600],
                extra={"categories": cats, "authors": authors[:8]},
            ))
        if docs:
            self.cache.set(key, [d.to_dict() for d in docs])
        return docs

    def _openalex_search(self, term: str, limit: int) -> list[SourceDoc]:
        """Запасной поиск: свежие работы arXiv через OpenAlex."""
        key = f"oa|search|{term}|{limit}"
        hit = self.cache.get(key)
        if hit is not None:
            self.fallback_used = True
            return [SourceDoc(**d) for d in hit]
        # Заслон: сначала ряд по годам (1 кредит, и он всё равно нужен
        # признакам), и только если препринты по фразе есть — поиск за 10.
        if self._preprint_total(term) == 0:
            self.cache.set(key, [])
            self.fallback_used = True
            return []
        params = {
            "filter": (f'title_and_abstract.search:"{term}",'
                       f"primary_location.source.id:{ARXIV_IN_OPENALEX}"),
            "sort": "publication_date:desc",
            "per_page": max(1, min(limit, 50)),
            "mailto": os.getenv("OPENALEX_MAILTO", "valeracerevko766@gmail.com"),
        }
        r = self._openalex_get(params)
        if r is None:
            return []
        try:
            results = r.json().get("results", [])
        except ValueError:
            return []
        self.fallback_used = True
        docs: list[SourceDoc] = []
        seen: set[str] = set()
        for w in results:
            title = (w.get("title") or "").strip()
            if not title:
                continue
            # OpenAlex держит один препринт дважды: страница abs и DOI-запись.
            fp = " ".join(title.lower().split())
            if fp in seen:
                continue
            seen.add(fp)
            loc = (w.get("primary_location") or {}).get("landing_page_url") or w.get("id")
            docs.append(SourceDoc(
                title=title, url=loc, published=w.get("publication_date"),
                source_name=self.name, source_type=self.source_type,
                language="en", trust_level=self.trust_level,
                snippet="", extra={"via": "openalex",
                                   "cited_by": w.get("cited_by_count", 0)},
            ))
        # Пустой список кэшируем наравне с непустым: «по этой фразе препринтов
        # нет» — такой же ответ индекса, и переспрашивать его в каждом прогоне
        # по 10 кредитов не за что.
        self.cache.set(key, [d.to_dict() for d in docs])
        return docs
