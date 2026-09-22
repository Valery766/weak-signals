"""Hugging Face Hub API — ряд «моделей по годам» и свежие релизы.

Ключ не нужен (research/04, §Г.2). Поиск отдаёт список моделей, где `id`
имеет вид `<организация>/<модель>` — источник сам называет разработчика,
это прямо закрывает требование ТЗ про кейс-пример компании.

Ряд по годам считаем локально по `createdAt`: качаем до `max_items`
записей постранично (limit=1000) и группируем. Официальных лимитов для
анонима не объявлено, заголовков x-ratelimit нет — держим паузу сами.
"""

from __future__ import annotations

import logging
import time
from collections import Counter

from . import health
from .base import MODEL, SERIES_VERSION, DiskCache, SourceDoc, clean_term
from .http import cache_set, get_json

log = logging.getLogger("ws.sources.hf")

MODELS = "https://huggingface.co/api/models"
DATASETS = "https://huggingface.co/api/datasets"
PAGE = 1000
MAX_ITEMS = 5000       # разумный потолок: 5 страниц на термин


class HuggingFace:
    """Коннектор к моделям (по умолчанию) или датасетам Hub."""

    name = "Hugging Face"
    source_type = MODEL
    trust_level = 3

    def __init__(self, kind: str = "models", ttl_hours: float = 24 * 7,
                 max_items: int = MAX_ITEMS):
        self.kind = kind
        self.api = MODELS if kind == "models" else DATASETS
        self.name = "Hugging Face" if kind == "models" else "Hugging Face Datasets"
        self.cache = DiskCache(f"huggingface-{kind}", ttl_hours)
        self.max_items = max_items
        # Счётчик состояния источника: без него отказы Hugging Face не видны
        # ни в /api/health, ни в отчёте о прогоне — `health.snapshot()`
        # пропускает источник, который ни разу не отметился.
        self.health = health.tracker(f"huggingface-{kind}" if kind != "models" else "huggingface",
                                     self.name)

    def _fetch(self, term: str, limit: int, full: bool = False) -> list[dict] | None:
        """Постраничная выкачка результатов поиска (сортировка по дате создания).

        `None` — Hub не ответил. Это не то же самое, что пустой список:
        раньше оба случая давали `[]`, и **неполный результат ложился в кэш
        на неделю** — один таймаут делал «моделей нет» правдой до истечения
        TTL, а признаки получали нули вместо отметки «источник не ответил»
        (ревизия 1, пп. 4 и 12). Теперь в кэш идёт только полный ответ.
        """
        key = f"{SERIES_VERSION}|{self.kind}|{term}|{limit}|{int(full)}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        items: list[dict] = []
        while len(items) < limit:
            params = {
                "search": term,
                "limit": min(PAGE, limit - len(items)),
                "skip": len(items),
                "sort": "createdAt",
                "direction": -1,
            }
            if full:
                params["full"] = "true"
            data = get_json(self.api, params=params, health=self.health)
            if data is None:
                log.warning("Hugging Face: нет ответа по «%s»", term)
                # Ни в кэш, ни в признаки. Недосчитанный ряд опаснее
                # отсутствующего: он показывает технологию тише и моложе,
                # чем она есть, то есть двигает её В ТОП как «слабый
                # сигнал». Честное «не знаю» такого не делает.
                return None
            if not data:   # пустой список — просто нет моделей с таким названием
                break
            if not isinstance(data, list):
                break
            items.extend(data)
            if len(data) < params["limit"]:
                break
            time.sleep(0.4)
        cache_set(self.cache, key, items)
        return items

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Сколько моделей/датасетов с термином создано в каждый год.

        `None` — Hub не ответил, ряда нет вовсе. Нули здесь означали бы
        «моделей с таким названием не выкладывали», а это другое утверждение:
        экстрактор признаков обязан их различать (ревизия 1, п. 4).

        Поиск Hub уже фразовый: он сопоставляет запрос с идентификатором
        модели целиком, разделители внутри имени ему безразличны. Проверено
        17.09.2026: «machine unlearning» и «machine-unlearning» дают одни и те
        же три модели (`Azraelix/machine-unlearning-bias` и другие),
        «federated learning» — 13 моделей с `Federated_Learning` и
        `FederatedLearning` в имени, «agentic payments» — ноль. Мешка слов
        здесь нет, поэтому запрос менять не потребовалось; изменилась только
        версия ключа кэша.
        """
        term = clean_term(term)
        items = self._fetch(term, self.max_items)
        if items is None:
            return None
        hist = Counter()
        for it in items:
            created = it.get("createdAt") or it.get("lastModified") or ""
            if len(created) >= 4 and created[:4].isdigit():
                hist[int(created[:4])] += 1
        # Только точное совпадение: откат на двухсловное «ядро» давал чужой ряд
        # и на кросс-валидации ухудшал модель.
        return {y: hist.get(y, 0) for y in years}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие модели/датасеты по термину, самые новые первыми.

        Выкачку переиспользуем с рядом по годам: `year_counts` уже спросил
        `_fetch(term, max_items)`, и это ДРУГОЙ ключ кэша — то есть один и тот
        же термин уходил в Hub дважды за прогон (около 70 лишних запросов).
        Сначала смотрим в готовую большую выборку, и только если её нет —
        спрашиваем свою, маленькую. Порядок и состав результата не меняются:
        выборка отсортирована по дате создания, и первые `limit` элементов
        большой выборки — те же самые.
        """
        term = clean_term(term)
        большая = self.cache.get(f"{SERIES_VERSION}|{self.kind}|{term}|{self.max_items}|0")
        items = (большая if большая is not None else self._fetch(term, max(limit, 20)) or [])[:limit]
        base = "https://huggingface.co/" + ("" if self.kind == "models" else "datasets/")
        docs = []
        for it in items:
            mid = it.get("id") or it.get("modelId") or ""
            org = mid.split("/")[0] if "/" in mid else ""
            docs.append(SourceDoc(
                title=mid,
                url=base + mid,
                published=(it.get("createdAt") or "")[:10] or None,
                source_name=self.name,
                source_type=self.source_type,
                language="en",
                trust_level=self.trust_level,
                snippet=(it.get("pipeline_tag") or "") + (
                    " · " + ", ".join(it.get("tags", [])[:6]) if it.get("tags") else ""),
                extra={
                    "downloads": it.get("downloads", 0),
                    "likes": it.get("likes", 0),
                    "org": org,
                    "pipeline_tag": it.get("pipeline_tag"),
                    "tags": it.get("tags", [])[:12],
                },
            ))
        return docs
