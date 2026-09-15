"""Отказоустойчивая обёртка над DiskCache.

Кэш раньше лежал в ~/Library/Caches/weak-signals, который macOS чистит без
предупреждения — прямо посреди прогона (поймано 15.09.2026: FileNotFoundError
на записи через минуту после успешного создания). Источник не должен ронять
пайплайн ни из-за сети, ни из-за кэша, поэтому каталог пересоздаём на каждой
записи, а любую ошибку ввода-вывода гасим в предупреждение.
"""

from __future__ import annotations

import logging

from .base import DiskCache

log = logging.getLogger(__name__)


class SafeCache(DiskCache):
    """DiskCache, который не бросает исключений наружу."""

    def get(self, key: str):
        try:
            return super().get(key)
        except OSError:
            return None

    def set(self, key: str, value) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            super().set(key, value)
        except OSError as exc:
            log.warning("кэш %s недоступен: %s", self.dir, exc)
