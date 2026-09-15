"""Общий контракт коннекторов к открытым источникам.

ТЗ требует показывать по каждому источнику название, ссылку, дату, тип,
язык оригинала и уровень доверия, а также считать динамику упоминаний по
годам. Поэтому каждый коннектор умеет две вещи: `year_counts` (ряд по годам
для термина) и `search` (свежие документы с полными метаданными).

Уровни доверия (чем меньше, тем надёжнее):
  1 — рецензируемые публикации, патенты, регуляторы, отчёты консалтинга;
  2 — деловые и профильные СМИ (Reuters, Bloomberg, TechCrunch, CNews…);
  3 — блоги вендоров, пресс-релизы, GitHub/Hugging Face;
  4 — соцсети, агрегаторы (только как подтверждение, никогда как единственный
      источник — прямое требование ТЗ).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Protocol

# Кэш держим вне iCloud (см. pipeline.py).
DATA = Path(os.environ.get("WS_DATA_DIR") or (Path.home() / "weak-signals-data"))

# Типы источников — ровно те формулировки, что пойдут в интерфейс.
PUBLICATION = "публикация"
PREPRINT = "препринт"
PATENT = "патент"
NEWS = "новость"
BLOG = "блог/пресс-релиз"
CODE = "код"
MODEL = "модель"
COMPANY = "компания"
ENCYCLOPEDIA = "энциклопедия"
REPORT = "отчёт"
SOCIAL = "соцсеть/агрегатор"


@dataclass
class SourceDoc:
    """Один найденный документ со всеми метаданными, которые требует ТЗ."""
    title: str
    url: str
    published: str | None        # ISO-дата "YYYY-MM-DD" или None, если неизвестна
    source_name: str             # "arXiv", "TechCrunch", "EPO"…
    source_type: str             # одна из констант выше
    language: str                # "en", "ru", …
    trust_level: int             # 1..4
    snippet: str = ""            # аннотация/лид на языке оригинала
    extra: dict = field(default_factory=dict)   # звёзды, цитирования, компании…

    def to_dict(self) -> dict:
        return asdict(self)


class Source(Protocol):
    """Что обязан уметь каждый коннектор."""
    name: str
    source_type: str
    trust_level: int

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Сколько документов с термином вышло в каждый год."""
        ...

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие документы по термину, самые новые первыми."""
        ...


class DiskCache:
    """Простейший JSON-кэш на диске: один файл на ключ, с TTL."""

    def __init__(self, namespace: str, ttl_hours: float = 24 * 7):
        self.dir = DATA / "sources" / namespace
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_hours * 3600

    def _path(self, key: str) -> Path:
        return self.dir / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".json")

    def get(self, key: str):
        p = self._path(key)
        if not p.exists():
            return None
        if self.ttl and time.time() - p.stat().st_mtime > self.ttl:
            return None
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return None

    def set(self, key: str, value) -> None:
        self._path(key).write_text(json.dumps(value, ensure_ascii=False))


def clean_term(term: str) -> str:
    """Нормализация термина для запросов: без лишних пробелов и кавычек."""
    return " ".join(term.replace('"', " ").split())
