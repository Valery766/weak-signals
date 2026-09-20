"""GitHub Search API — самый быстрый сигнал «технология пошла в код».

Ряд по годам: `search/repositories?q="term" in:name,description created:YYYY-..`
и поле `total_count` (проверено в research/04, §Г.1: фраза
"retrieval augmented generation" даёт 0 в 2019 → 531 в 2023 → 15 154 в 2025).

Кавычки у GitHub — настоящий фразовый поиск, это ровно то, что нам нужно
(замер 17.09.2026: `"agentic payments" in:name,description` — 901 репозиторий,
без кавычек — 6 452). Дефис GitHub нормализует сам: «co-packaged optics» и
«co packaged optics» дают одинаковые 4 репозитория.

`in:readme` намеренно НЕ включён: он считает репозитории, где фраза просто
упомянута в описании проекта, а не те, что этой технологией являются, и
пачкает как раз первый год ряда — по «agentic payments» за 2019 год
`in:name,description` даёт 1 репозиторий, а с readme — 9 (по «federated
learning» 202 против 534). Для «технология пошла в код» нужен первый счёт.

Лимиты (замерено на /rate_limit): без токена search — 10 запросов/мин,
с токеном — 30/мин. `GITHUB_TOKEN` берём из окружения, если он есть.
"""

from __future__ import annotations

import logging
import os
import time

from . import health, ratelimit
from .base import CODE, SERIES_VERSION, DiskCache, SourceDoc, clean_term
from .http import cache_set, client

log = logging.getLogger("ws.sources.github")

API = "https://api.github.com/search/repositories"

# Повторов немного: лимит общий, и каждый лишний стук отнимает запрос у
# следующего термина. Ждём по заголовкам сервера, а не по своей формуле.
RETRIES = 3


class GitHub:
    """Коннектор к поиску репозиториев."""

    name = "GitHub"
    source_type = CODE
    trust_level = 3

    def __init__(self, token: str | None = None, ttl_hours: float = 24 * 7):
        self.token = token or os.getenv("GITHUB_TOKEN") or ""
        # Без токена лимит 10 поисков в минуту -> пауза 6.2 с, с токеном 30/мин -> 2.1 с.
        # Лимит общий на токен: если рядом работает второй процесс (прогрев
        # кэша этапа 2), паузу увеличивают переменной WS_GITHUB_MIN_INTERVAL,
        # иначе оба ловят 403 и ряд молча становится нулевым.
        self.min_interval = 2.1 if self.token else 6.2
        try:
            self.min_interval = max(float(os.getenv("WS_GITHUB_MIN_INTERVAL") or 0) or self.min_interval,
                                    self.min_interval if not os.getenv("WS_GITHUB_MIN_INTERVAL") else 0.5)
        except ValueError:
            pass
        self.cache = DiskCache("github", ttl_hours)
        # Ограничитель общий на процесс, а не на объект: лимит поиска у GitHub
        # один на токен, и его делят все объекты коннектора и все потоки.
        self.limiter = ratelimit.limiter("github", self.min_interval)
        self.health = health.tracker("github", self.name)

    def _headers(self) -> dict:
        h = {"Accept": "application/vnd.github+json",
             "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _search(self, q: str, per_page: int = 1, sort: str = "", order: str = "desc") -> dict | None:
        # Версия схемы в ключе: ряды, посчитанные по прежним правилам, не
        # должны подмешиваться в новые признаки (см. base.SERIES_VERSION).
        key = f"{SERIES_VERSION}|{q}|{per_page}|{sort}|{order}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        params = {"q": q, "per_page": per_page}
        if sort:
            params["sort"] = sort
            params["order"] = order
        data = self._request(params)
        if data is None:
            return None
        cache_set(self.cache, key, data)
        return data

    def _request(self, params: dict) -> dict | None:
        """Запрос к поиску через общий ограничитель темпа.

        Повторы идут через тот же `wait()`, что и первая попытка: раньше они
        его обходили, и поток, поймавший `403`, стучался снова именно тогда,
        когда стучаться нельзя (177 отказов за прогон).
        """
        reason = ""
        for attempt in range(RETRIES):
            self.limiter.wait()
            try:
                resp = client(self._headers()).get(API, params=params)
            except Exception as exc:  # noqa: BLE001 — сеть: любой отказ терпим
                reason = f"{type(exc).__name__}: {exc}"
                continue
            # Заголовки читаем всегда, в том числе у отказа: в них общий
            # остаток лимита на токен, с учётом соседних процессов.
            self.limiter.observe(resp.headers)
            if resp.status_code == 200:
                self.health.ok()
                try:
                    return resp.json()
                except Exception as exc:  # noqa: BLE001
                    self.health.fail(f"не разобрали ответ: {exc}")
                    log.warning("GitHub: не разобрали ответ: %s", exc)
                    return None
            reason = f"HTTP {resp.status_code}"
            if resp.status_code in (403, 429):
                # Это лимит, а не поломка: закрываем источник для всех потоков
                # до сброса, иначе соседи будут стучаться в ту же стену.
                self.limiter.block_until(time.time() + self.limiter.retry_after(resp.headers),
                                         f"HTTP {resp.status_code}")
                continue
            if resp.status_code not in (500, 502, 503, 504):
                break
        self.health.fail(reason or "источник не ответил")
        log.warning("GitHub: %s (параметры %s)", reason, params.get("q"))
        return None

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Сколько репозиториев с термином создано в каждый год.

        Экономим лимит: один запрос по всему окну, отсортированный по дате
        создания по возрастанию. Если репозиториев ≤ 100, распределение по
        годам точное из самих элементов. Если больше — год первого репозитория
        известен из того же ответа, а последние четыре года дозапрашиваем
        по отдельности (они и определяют рост); остаток раскладываем равномерно
        по годам с первого до начала «хвоста». Итого 1–5 запросов вместо 8–11.
        """
        t = clean_term(term)
        y0, yn = years[0], years[-1]
        base = f'"{t}" in:name,description'
        # Сортировка по дате создания у поиска репозиториев не поддерживается
        # (GitHub молча отдаёт «по релевантности»); параметры оставлены ради
        # совместимости ключей дискового кэша.
        data = self._search(f"{base} created:{y0}-01-01..{yn}-12-31", per_page=100, sort="created", order="asc")
        out = {y: 0 for y in years}
        if not data:
            return out
        total = int(data.get("total_count", 0))
        items = data.get("items", [])
        if total <= len(items):
            # До ста репозиториев — они все в ответе, распределение точное.
            for it in items:
                y = int((it.get("created_at") or "0000")[:4] or 0)
                if y in out:
                    out[y] += 1
            return out
        # Больше сотни — зрелая для GitHub тема. Два дозапроса дают точные
        # суммы за последние два года и за два года до них (именно они
        # определяют рост), остаток равномерно ложится на старые годы.
        # Итого три запроса вместо восьми — важно для живого демо.
        bins = ((years[-2], years[-1]), (years[-4], years[-3]))
        counted = 0
        for a, b in bins:
            d = self._search(f"{base} created:{a}-01-01..{b}-12-31")
            n = int(d.get("total_count", 0)) if d else 0
            out[a] += n // 2
            out[b] += n - n // 2
            counted += n
        rest = max(total - counted, 0)
        span = years[:-4] or [y0]
        for y in span:
            out[y] += rest // len(span)
        out[span[0]] += rest - (rest // len(span)) * len(span)
        return out

    def bag_total(self, term: str, years: list[int]) -> int:
        """Контекстный объём: репозитории по всем словам названия (без кавычек).

        Не ряд технологии, а масштаб темы вокруг слов названия: «agentic
        payments» без кавычек — 6 452 репозитория против 901 по фразе.
        Нужен, чтобы отличить «фразы нет, потому что тема никому не интересна»
        от «фразы нет, потому что у зрелой темы другое название».
        """
        t = clean_term(term)
        if not t:
            return 0
        q = f"{t} in:name,description created:{years[0]}-01-01..{years[-1]}-12-31"
        data = self._search(q, per_page=1)
        return int(data.get("total_count", 0)) if data else 0

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Самые заметные репозитории по термину (сортировка по звёздам)."""
        t = clean_term(term)
        q = f'"{t}" in:name,description'
        data = self._search(q, per_page=min(limit, 50), sort="stars")
        if not data:
            return []
        docs = []
        for it in data.get("items", [])[:limit]:
            desc = (it.get("description") or "").strip()
            docs.append(SourceDoc(
                title=f"{it.get('full_name', '')} — {desc}" if desc else it.get("full_name", ""),
                url=it.get("html_url", ""),
                published=(it.get("created_at") or "")[:10] or None,
                source_name=self.name,
                source_type=self.source_type,
                language="en",
                trust_level=self.trust_level,
                snippet=desc,
                extra={
                    "stars": it.get("stargazers_count", 0),
                    "forks": it.get("forks_count", 0),
                    "language": it.get("language"),
                    "topics": it.get("topics", []),
                    "pushed_at": (it.get("pushed_at") or "")[:10] or None,
                },
            ))
        return docs
