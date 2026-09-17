"""Клиент OpenAlex.

Тарифы (проверено 9 сентября 2026 на help.openalex.org/access/example-costs):
  без ключа            $0.10 в день
  с бесплатным ключом  $1.00 в день  (~10 000 вызовов list/filter)
  list + filter        $0.10 за 1000 вызовов
  полнотекстовый поиск $1.00 за 1000 вызовов
  получение одной сущности — бесплатно
Отсюда стратегия: скачиваем корпус области ОДИН раз постранично по 200 записей,
все временные ряды по терминам считаем локально, без запроса на каждый термин.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Iterator

import httpx

log = logging.getLogger(__name__)
BASE = "https://api.openalex.org"

WORK_FIELDS = ",".join([
    "id",
    "title",
    "publication_year",
    "type",
    "cited_by_count",
    "primary_topic",
    "topics",
    "keywords",
    "authorships",
    "primary_location",
    "abstract_inverted_index",
])


# Пауза между успешными запросами без ключа: вежливый темп для анонимного пула.
ANON_PAUSE_S = float(os.getenv("OPENALEX_ANON_PAUSE_S", "0.15"))


def _budget_exhausted(headers) -> bool:
    """429 из-за денег, а не из-за частоты: у ключа не осталось ни дневного,
    ни предоплаченного бюджета (заголовки OpenAlex x-ratelimit-*-usd)."""
    def num(name: str) -> float:
        try:
            return float(headers.get(name, "") or "nan")
        except ValueError:
            return float("nan")
    daily, prepaid = num("x-ratelimit-remaining-usd"), num("x-ratelimit-prepaid-remaining-usd")
    known = [v for v in (daily, prepaid) if v == v]      # без NaN
    return bool(known) and all(v <= 0 for v in known)


class OpenAlex:
    def __init__(self, api_key: str | None = None, mailto: str | None = None,
                 timeout: float = 60.0):
        self.api_key = api_key or os.getenv("OPENALEX_API_KEY") or ""
        self.mailto = mailto or os.getenv("OPENALEX_MAILTO") or ""
        self.client = httpx.Client(timeout=timeout, headers={
            "User-Agent": f"weak-signals/0.1 (mailto:{self.mailto})"
        })
        self.calls = 0
        self.cost_usd = 0.0

    def _params(self, extra: dict) -> dict:
        p = dict(extra)
        if self.api_key:
            p["api_key"] = self.api_key
        if self.mailto:
            p["mailto"] = self.mailto
        return p

    def _get(self, path: str, params: dict, retries: int = 4) -> dict:
        last = None
        for attempt in range(retries):
            try:
                r = self.client.get(BASE + path, params=self._params(params))
                self.calls += 1
                cost = r.headers.get("x-ratelimit-cost-usd")
                if cost:
                    try:
                        self.cost_usd += float(cost)
                    except ValueError:
                        pass
                if r.status_code == 200:
                    if not self.api_key and ANON_PAUSE_S:
                        time.sleep(ANON_PAUSE_S)
                    return r.json()
                if r.status_code == 429 and self.api_key and _budget_exhausted(r.headers):
                    # Бюджет ключа (дневной и предоплаченный) кончился посреди расчёта.
                    # Без этого перехода запрос падал бы, источник возвращал пустой
                    # ряд, и в признаки молча попадали нули. Анонимный пул медленнее,
                    # но отдаёт те же данные; переключаемся для всего клиента.
                    log.warning("OpenAlex: бюджет ключа исчерпан (сброс через %s с) — перехожу в анонимный пул",
                                r.headers.get("x-ratelimit-reset", "?"))
                    self.api_key = ""
                    last = "HTTP 429 (бюджет ключа)"
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    last = f"HTTP {r.status_code}"
                    continue
                r.raise_for_status()
            except httpx.RequestError as exc:
                last = str(exc)
                time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenAlex {path} не ответил: {last}")

    def remaining(self) -> dict:
        """Остаток дневного лимита (по заголовкам последнего ответа)."""
        r = self.client.get(BASE + "/works", params=self._params({"per_page": 1}))
        self.calls += 1
        h = r.headers
        return {
            "limit": h.get("x-ratelimit-limit"),
            "remaining": h.get("x-ratelimit-remaining"),
            "remaining_usd": h.get("x-ratelimit-remaining-usd"),
        }

    def year_counts(self, search: str, field: str = "title_and_abstract.search") -> dict[int, int]:
        """Годовой ряд для поискового выражения. Один вызов."""
        data = self._get("/works", {
            "filter": f"{field}:{search}",
            "group_by": "publication_year",
            "per_page": 200,
        })
        out = {}
        for g in data.get("group_by", []):
            if str(g["key"]).isdigit():
                out[int(g["key"])] = g["count"]
        return out

    def topics_search(self, query: str, per_page: int = 10) -> list[dict]:
        """Поиск тем OpenAlex по свободному запросу пользователя."""
        data = self._get("/topics", {"search": query, "per_page": per_page})
        return data.get("results", [])

    def iter_works(self, filters: str, per_page: int = 200,
                   max_records: int | None = None,
                   select: str = WORK_FIELDS) -> Iterator[dict]:
        """Постраничная выгрузка работ курсором. per_page=200 — максимум OpenAlex."""
        cursor = "*"
        fetched = 0
        while cursor:
            data = self._get("/works", {
                "filter": filters,
                "per_page": per_page,
                "cursor": cursor,
                "select": select,
            })
            results = data.get("results", [])
            if not results:
                return
            for w in results:
                yield w
                fetched += 1
                if max_records and fetched >= max_records:
                    return
            cursor = data.get("meta", {}).get("next_cursor")

    def count(self, filters: str) -> int:
        data = self._get("/works", {"filter": filters, "per_page": 1})
        return data.get("meta", {}).get("count", 0)


def abstract_text(inverted: dict | None) -> str:
    """Восстановление текста аннотации из inverted index OpenAlex."""
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)
