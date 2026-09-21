"""Профильная венчурная пресса через WordPress REST: архив, а не лента.

Зачем источник заведён (21.09.2026). Слабые сигналы рождаются в новостях
о раундах, выходах из стелса и первых внедрениях, и до сих пор весь этот
поток держал на себе один Google News. Это оказалось и узким местом качества,
и угрозой стенду:

* **качество.** Замер на шести областях датасета методологов: из ста сигналов
  организаторов 19 не находились НИ ОДНИМ источником, даже если спросить их
  собственной формулировкой. Разбор доменов, на которые ссылаются методологи,
  показал почему: это профильные отраслевые издания — обзоры ИИ-инфраструктуры,
  трекеры раундов, робототехнические и edge-издания. В научных индексах их
  нет по определению, в RSS-лентах видно только последние два десятка заметок,
  а лента агрегатора отдаёт лишь свежее окно;
* **стенд.** Адрес боевой ВМ выдерживает около одного обращения в минуту к
  Google News, после чего Google закрывает его целиком (см. `gnews.py`).
  Строить сбор новостей на источнике, который умирает от объёма, нельзя.

WordPress REST решает обе задачи сразу. У площадок на WordPress открыт
`/wp-json/wp/v2/posts` с полнотекстовым поиском по всему архиву, без ключа и
без лимитов такого рода: один запрос отдаёт до ста статей за всю историю
издания, а не «за последние сутки». Проверено из этой сети 21.09.2026 —
`X-WP-Total` по слову «ai»:

    siliconangle.com                 77 416 статей
    pulse2.com                       42 674
    semiengineering.com              18 331
    techstartups.com                 16 990
    theaiinsider.tech                 8 773
    edge-ai-vision.com                7 620

Площадки выбраны по трём признакам, а не по конкретным названиям технологий:
открытый архив WordPress REST; профиль — венчурные раунды и отраслевые
внедрения (то есть тот самый жанр, из которого берутся слабые сигналы);
вместе они покрывают все шесть направлений датасета — ИИ-инфраструктуру,
защиту ИИ, промышленный ИИ, роботов, Edge и финтех. Добавить площадку —
одна строка в `SITES`.

Уровень доверия 2 («деловое и профильное издание») и тип NEWS: это редакции
со штатом и правкой, а не блоги. Для ТЗ важно, что агрегатором они не
являются — значит, могут быть первичным подтверждением сигнала.

Чего источник не умеет: ряда упоминаний по годам он не считает, поэтому в
признаки модели (`features.COUNT_SOURCES`) не входит — только в сбор
документов и в подтверждения. Фразового поиска у WP REST нет (поиск идёт по И
со стеммингом), поэтому все слова фразы проверяются локально по заголовку и
лиду — ровно как в коннекторе TechCrunch.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import health
from ._http import USER_AGENT
from .base import NEWS, DiskCache, SourceDoc, clean_term
from .http import cache_set

log = logging.getLogger("ws.sources.press")

# Площадка: адрес WordPress REST, имя для карточки и уровень доверия.
SITES: tuple[dict, ...] = (
    {"api": "https://siliconangle.com/wp-json/wp/v2/posts",
     "name": "SiliconANGLE", "trust": 2},
    {"api": "https://pulse2.com/wp-json/wp/v2/posts",
     "name": "Pulse 2.0", "trust": 3},
    {"api": "https://theaiinsider.tech/wp-json/wp/v2/posts",
     "name": "The AI Insider", "trust": 3},
    {"api": "https://techstartups.com/wp-json/wp/v2/posts",
     "name": "Tech Startups", "trust": 3},
    {"api": "https://semiengineering.com/wp-json/wp/v2/posts",
     "name": "Semiconductor Engineering", "trust": 2},
    {"api": "https://www.edge-ai-vision.com/wp-json/wp/v2/posts",
     "name": "Edge AI and Vision Alliance", "trust": 3},
)
# Площадки, которые пришлось отклонить при отборе 21.09.2026, чтобы их не
# проверяли заново: roboticsandautomationnews.com отдаёт неполную цепочку
# TLS-сертификатов (httpx её не проверяет, а отключать проверку ради одной
# редакции нельзя); eetimes.eu игнорирует параметры запроса и на любую фразу
# возвращает последние статьи; eu-startups.com, therobotreport.com,
# datacenterdynamics.com, securityweek.com, geekwire.com и venturebeat.com
# закрывают `/wp-json` от неизвестных клиентов (403/429).

# Пауза между запросами к ОДНОЙ площадке и сколько запросов к ней держим
# одновременно. Значения те же, что у TechCrunch: там 24 запроса в три потока
# с шагом 0,3 с прошли без единого 403, а в один поток время съедала сеть.
GAP_S = 0.35
PER_SITE_WORKERS = 3
# Площадки опрашиваются параллельно: серверы разные, и ждать их по очереди
# значит вшестеро удлинить сбор без всякой причины.
SITE_WORKERS = 6
# Сколько статей просим у площадки. Поиск у WP REST идёт по И со стеммингом,
# поэтому часть ответа отсеется локальной проверкой слов; запас втрое.
OVERSAMPLE = 3
MAX_PER_PAGE = 100

# --- как площадка не может задержать запрос жюри --------------------------
# Что случилось при первом же замере 21.09.2026: одна площадка перестала
# отвечать, общий `http.request` терпеливо ждал 20 с и повторял трижды, и
# тридцать фраз превратились в десятки минут ожидания. Для источника, который
# обязан быть дополнением к остальным, это недопустимо: лучше собрать меньше,
# чем задержать ответ.
#
# Отсюда три ограничения. Свой клиент с коротким таймаутом; один повтор
# вместо трёх; и предохранитель — площадка, отказавшая `SITE_FAILS` раз
# подряд, выключается на `SITE_COOLDOWN_S` и в сеть не идёт вовсе. Худший
# случай на площадку — SITE_FAILS × TIMEOUT_S, то есть меньше полуминуты,
# сколько бы фраз мы ни задали.
TIMEOUT_S = float(os.getenv("WS_PRESS_TIMEOUT_S") or 8.0)
SITE_FAILS = 3
SITE_COOLDOWN_S = 300.0

_client: httpx.Client | None = None
_client_lock = threading.Lock()


def client() -> httpx.Client:
    """Один клиент с keep-alive на весь процесс — площадок шесть, а не одна."""
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(timeout=TIMEOUT_S, follow_redirects=True,
                                   headers={"User-Agent": USER_AGENT,
                                            "Accept": "application/json"},
                                   limits=httpx.Limits(max_keepalive_connections=12,
                                                       max_connections=24))
        return _client


def reset_client() -> None:
    """Закрыть пул (нужно тестам и после долгой паузы)."""
    global _client
    with _client_lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:  # noqa: BLE001 — закрытие пула ничего не роняет
                pass
        _client = None


def _strip_html(text: str) -> str:
    """Убрать разметку и сущности, которые WordPress отдаёт в `rendered`."""
    out, tag = [], False
    for ch in text or "":
        if ch == "<":
            tag = True
        elif ch == ">":
            tag = False
        elif not tag:
            out.append(ch)
    return (" ".join("".join(out).split())
            .replace("&#8217;", "’").replace("&#8216;", "‘")
            .replace("&#8220;", "«").replace("&#8221;", "»")
            .replace("&#8211;", "–").replace("&#8212;", "—")
            .replace("&amp;", "&").replace("&nbsp;", " ")
            .replace("&quot;", '"').replace("&#039;", "'"))


class _Site:
    """Одна площадка: свой кэш, своя пауза, свой счётчик состояния."""

    def __init__(self, api: str, name: str, trust: int, ttl_hours: float):
        self.api = api
        self.name = name
        self.trust = trust
        self.cache = DiskCache("press", ttl_hours)
        self._sem = threading.Semaphore(PER_SITE_WORKERS)
        self._lock = threading.Lock()
        self._last = 0.0
        self._fails = 0              # отказов подряд
        self._off_until = 0.0        # до какого момента площадка выключена

    @property
    def off(self) -> bool:
        """Площадка отказала подряд столько раз, что в сеть к ней не идём."""
        return time.monotonic() < self._off_until

    def _trip(self, reason: str) -> None:
        """Сосчитать отказ и, если их накопилось, выключить площадку."""
        with self._lock:
            self._fails += 1
            if self._fails >= SITE_FAILS:
                self._off_until = time.monotonic() + SITE_COOLDOWN_S
                log.warning("%s: %d отказа подряд (%s), молчим %d мин",
                            self.name, self._fails, reason, int(SITE_COOLDOWN_S / 60))

    def _get(self, params: dict):
        """Один запрос с единственным повтором: ждать площадку долго нельзя."""
        last = ""
        for attempt in range(2):
            try:
                resp = client().get(self.api, params=params)
            except Exception as exc:  # noqa: BLE001 — сеть: любой отказ терпим
                last = type(exc).__name__
            else:
                if resp.status_code < 300:
                    return resp
                last = f"HTTP {resp.status_code}"
            if attempt == 0:
                time.sleep(GAP_S)
        log.warning("%s: %s", self.name, last)
        return None

    def fetch(self, term: str, per_page: int) -> list[dict] | None:
        """Статьи площадки по термину. None — площадка не ответила."""
        key = f"{self.api}|{per_page}|{term}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if self.off:
            return None
        params = {"search": term, "per_page": per_page, "orderby": "date", "order": "desc",
                  "_fields": "id,date,link,title,excerpt"}
        with self._sem:
            with self._lock:
                gap = GAP_S - (time.monotonic() - self._last)
                if gap > 0:
                    time.sleep(gap)
                self._last = time.monotonic()
            resp = self._get(params)
        if resp is None:
            self._trip("нет ответа")
            return None
        try:
            items = resp.json()
        except Exception as exc:  # noqa: BLE001 — чужой сервер, любой ответ терпим
            log.warning("%s: не разобрали JSON: %s", self.name, exc)
            self._trip("ответ не JSON")
            return None
        if not isinstance(items, list):
            log.warning("%s: ответ не список статей", self.name)
            self._trip("ответ не список статей")
            return None
        with self._lock:
            self._fails = 0          # площадка жива — счётчик отказов сброшен
        cache_set(self.cache, key, items)
        return items


class VenturePress:
    """Поиск по архивам профильных изданий сразу на всех площадках."""

    name = "Венчурная пресса"
    source_type = NEWS
    trust_level = 2

    def __init__(self, ttl_hours: float = 24 * 7, sites: tuple[dict, ...] = SITES):
        self.sites = [_Site(s["api"], s["name"], int(s.get("trust", 3)), ttl_hours)
                      for s in sites]
        self.health = health.tracker("press", self.name)

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Статьи со ВСЕМИ словами фразы, свежие сверху.

        Площадка, которая не ответила, отмечается в реестре состояния и просто
        не даёт документов: одна упавшая редакция не должна ронять запрос.
        """
        t = clean_term(term)
        if len(t) < 3:
            return []
        words = [w.lower() for w in t.split() if len(w) > 1]
        per_page = min(max(limit * OVERSAMPLE, 10), MAX_PER_PAGE)

        def one(site: _Site) -> list[SourceDoc]:
            items = site.fetch(t, per_page)
            if items is None:
                self.health.fail(f"{site.name} не ответил")
                return []
            self.health.ok()
            out: list[SourceDoc] = []
            for p in items:
                title = _strip_html((p.get("title") or {}).get("rendered", ""))
                excerpt = _strip_html((p.get("excerpt") or {}).get("rendered", ""))
                blob = f"{title} {excerpt}".lower()
                # У WP REST нет фразового режима: он ищет по И со стеммингом,
                # поэтому все слова фразы проверяем сами.
                if words and not all(w in blob for w in words):
                    continue
                out.append(SourceDoc(
                    title=title,
                    url=p.get("link", "") or "",
                    published=(p.get("date") or "")[:10] or None,
                    source_name=f"{self.name} · {site.name}",
                    source_type=NEWS,
                    language="en",
                    trust_level=site.trust,
                    snippet=excerpt[:400] or title,
                    extra={"outlet": site.name, "wp_id": p.get("id")},
                ))
            return out

        docs: list[SourceDoc] = []
        with ThreadPoolExecutor(max_workers=min(SITE_WORKERS, len(self.sites) or 1)) as ex:
            for part in ex.map(one, self.sites):
                docs.extend(part)
        # Порядок детерминирован: свежие сверху, при равной дате — по ссылке.
        # Иначе один и тот же запрос давал бы разный пул в зависимости от того,
        # какая площадка ответила раньше.
        docs.sort(key=lambda d: (d.published or "", d.url), reverse=True)
        seen: set[str] = set()
        unique: list[SourceDoc] = []
        for d in docs:
            if not d.url or d.url in seen:
                continue
            seen.add(d.url)
            unique.append(d)
            if len(unique) >= limit:
                break
        return unique

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряда по годам у источника нет — в признаки модели он не входит."""
        return {y: 0 for y in years}
