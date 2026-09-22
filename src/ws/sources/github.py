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

    def _search(self, q: str, per_page: int = 1, sort: str = "", order: str = "desc",
                store: bool = True) -> dict | None:
        """Поиск репозиториев через общий ограничитель темпа, с кэшем ответа.

        `store=False` — ответ в кэш не класть. Нужно там, где от сотни
        репозиториев остаются два числа: полный ответ `per_page=100` весит
        около 60 КБ (каталог `github` в кэше — 526 МБ на 8 633 записи), и
        хранить его ради двух чисел незачем; вызывающий кладёт в кэш их сами
        (см. `bag_totals`). Чтение из кэша при этом остаётся: если тот же
        запрос уже делал `year_counts`, второй раз в сеть не идём.
        """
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
        if store:
            cache_set(self.cache, key, data)
        return data

    def _request(self, params: dict) -> dict | None:
        """Запрос к поиску через общий ограничитель темпа.

        Повторы идут через тот же `wait()`, что и первая попытка: раньше они
        его обходили, и поток, поймавший `403`, стучался снова именно тогда,
        когда стучаться нельзя (177 отказов за прогон).

        `wait()` теперь может ответить «не ходи»: лимит закрыт на час либо у
        запроса кончился бюджет ожидания. Это НЕ отказ источника — отметку
        «ограничен» ставит сам ограничитель, — поэтому счётчики отказов мы
        здесь не трогаем и возвращаем пустоту молча (ревизия 1, п. 3).
        """
        reason = ""
        for attempt in range(RETRIES):
            if not self.limiter.wait():
                log.info("GitHub: «%s» пропущен — ждать очереди дольше бюджета не стали",
                         params.get("q"))
                return None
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

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Сколько репозиториев с термином создано в каждый год. None — не выяснили.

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
        # Готовый ряд из кэша: восемь чисел вместо ответа на сотню
        # репозиториев. Раньше под ряд кэшировался весь ответ поиска (~60 КБ
        # на термин, `store=True`), и каталог `sources/github` рос на 73 МБ в
        # сутки — 1,0 ГБ за две недели экспертизы и 87 % всего роста кэша.
        years_key = f"{SERIES_VERSION}|years|{t}|{y0}-{yn}"
        готовое = self.cache.get(years_key)
        if isinstance(готовое, dict):
            return {y: int(готовое.get(str(y), 0)) for y in years}
        # Сортировка по дате создания у поиска репозиториев не поддерживается
        # (GitHub молча отдаёт «по релевантности»); параметры оставлены ради
        # совместимости ключей дискового кэша.
        data = self._search(f"{base} created:{y0}-01-01..{yn}-12-31", per_page=100,
                            sort="created", order="asc", store=False)
        out = {y: 0 for y in years}
        if not data:
            # Источник не ответил (или очередь дороже бюджета запроса). Нули
            # здесь означали бы «репозиториев нет» — это другое утверждение,
            # и признаки обязаны их различать (ревизия 1, п. 4).
            return None
        total = int(data.get("total_count", 0))
        items = data.get("items", [])
        if total <= len(items):
            # До ста репозиториев — они все в ответе, распределение точное.
            for it in items:
                y = int((it.get("created_at") or "0000")[:4] or 0)
                if y in out:
                    out[y] += 1
            cache_set(self.cache, years_key, {str(y): n for y, n in out.items()})
            return out
        # Больше сотни — зрелая для GitHub тема. Два дозапроса дают точные
        # суммы за последние два года и за два года до них (именно они
        # определяют рост), остаток равномерно ложится на старые годы.
        # Итого три запроса вместо восьми — важно для живого демо.
        bins = ((years[-2], years[-1]), (years[-4], years[-3]))
        counted = 0
        for a, b in bins:
            d = self._search(f"{base} created:{a}-01-01..{b}-12-31")
            if not d:
                # Дозапрос не прошёл — ряда нет. Раньше здесь ставился ноль, и
                # весь остаток репозиториев уезжал в старые годы: ряд вида
                # «2019-2022 по тысяче, 2023-2026 нули» модель читает как
                # «технология мертва», хотя на деле мы просто не досчитали.
                return None
            n = int(d.get("total_count", 0))
            out[a] += n // 2
            out[b] += n - n // 2
            counted += n
        rest = max(total - counted, 0)
        span = years[:-4] or [y0]
        for y in span:
            out[y] += rest // len(span)
        out[span[0]] += rest - (rest // len(span)) * len(span)
        cache_set(self.cache, years_key, {str(y): n for y, n in out.items()})
        return out

    def bag_total(self, term: str, years: list[int]) -> int | None:
        """Контекстный объём: репозитории по всем словам названия (без кавычек).

        Не ряд технологии, а масштаб темы вокруг слов названия: «agentic
        payments» без кавычек — 6 452 репозитория против 901 по фразе.
        Нужен, чтобы отличить «фразы нет, потому что тема никому не интересна»
        от «фразы нет, потому что у зрелой темы другое название».

        `None` — источник не ответил: ноль здесь означал бы «репозиториев по
        этим словам нет вовсе», а это другое утверждение.
        """
        t = clean_term(term)
        if not t:
            return 0
        q = f"{t} in:name,description created:{years[0]}-01-01..{years[-1]}-12-31"
        data = self._search(q, per_page=1)
        return int(data.get("total_count", 0)) if data else None

    def bag_totals(self, term: str, years: list[int]) -> tuple[int, int] | None:
        """И-объём сразу за всё окно и за последние два года.

        Экстрактор просит оба числа (`features.bag`), и раньше это стоило два
        отдельных поиска — при общей паузе 2,1 с на запрос это 84 секунды на
        сорока кандидатах (ревизия 3, §6 п. 2).

        Убрать `github` из `BAG_SOURCES`, как предлагал план ревизии, нельзя.
        Обученная модель принимает ровно 71 признак, и три `bag_github_*`
        среди них — не балласт (замер по `data/model/stage1.joblib`,
        рабочей модели запроса: −0,278 — десятое место из 71 по модулю,
        −0,233 — шестнадцатое, +0,115 — тридцать седьмое при медиане |коэф.|
        0,122; у запасной `stage2.joblib` −0,172 / −0,147 / −0,127). Удаление
        потребовало бы переобучения и сменило бы выдачу — то есть цену
        заплатили бы качеством, чего ревизия как раз запрещает.

        Поэтому экономим иначе: просим сотню репозиториев вместо одного и,
        если в окне их не больше сотни, считаем последние два года локально
        по `created_at` — тем же приёмом, что и `year_counts`. Больше сотни —
        дозапрос, то есть не хуже прежнего.
        """
        t = clean_term(term)
        if not t:
            return 0, 0
        # В кэше лежат два числа, а не ответ на сотню репозиториев: повтор
        # этого термина бесплатен, а каталог кэша не растёт на 60 КБ за
        # кандидата.
        key = f"{SERIES_VERSION}|bag2|{t}|{years[0]}-{years[-1]}"
        hit = self.cache.get(key)
        if isinstance(hit, list) and len(hit) == 2:
            return int(hit[0]), int(hit[1])
        q = f"{t} in:name,description created:{years[0]}-01-01..{years[-1]}-12-31"
        # Прежний дешёвый вопрос («сколько всего», `per_page=1`) мог остаться в
        # кэше с прошлых прогонов. Если он говорит, что репозиториев больше
        # сотни, локальная раскладка всё равно невозможна — тогда сотню
        # репозиториев не запрашиваем вовсе и идём прежним путём, вторым
        # дешёвым запросом. Так тёплый кэш работает на нас, а не против.
        известно = self.cache.get(f"{SERIES_VERSION}|{q}|1||desc")
        if isinstance(известно, dict) and int(известно.get("total_count", 0)) > 100:
            total = int(известно["total_count"])
            n = self.bag_total(term, years[-2:])
            if n is None:
                return None
            cache_set(self.cache, key, [total, n])
            return total, n
        data = self._search(q, per_page=100, store=False)
        if not data:
            # Отказ, а не «репозиториев нет»: пара нулей ушла бы в модель как
            # данные и утянула бы за собой `phrase_share_github`.
            return None
        total = int(data.get("total_count", 0))
        items = data.get("items", [])
        if total <= len(items):
            last = set(years[-2:])
            n = sum(1 for it in items
                    if int((it.get("created_at") or "0000")[:4] or 0) in last)
        else:
            n = self.bag_total(term, years[-2:])
            if n is None:
                return None
        cache_set(self.cache, key, [total, n])
        return total, n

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
