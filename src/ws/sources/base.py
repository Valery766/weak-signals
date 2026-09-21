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
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Protocol

log = logging.getLogger("ws.sources.cache")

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

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Сколько документов с термином вышло в каждый год.

        Пустой словарь и словарь нулей — это ОТВЕТ: «источник посмотрел,
        ничего нет». `None` — это отсутствие ответа: источник не отозвался,
        был пропущен по потолку расхода или по бюджету ожидания в очереди.
        Различать обязательно: экстрактор признаков пишет по такому источнику
        только отметку `{источник}_known = 0` и ни одного нуля, иначе
        «OpenAlex молчал» становится неотличимо от «публикаций нет» и ломает
        и вероятность модели, и правила зрелости этапа 2 (ревизия 1, п. 4).
        """
        ...

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие документы по термину, самые новые первыми."""
        ...


class DiskCache:
    """Простейший JSON-кэш на диске: один файл на ключ, с TTL.

    ## Почему запись атомарная (правка 21.09.2026, ревизия 1, п. 7)

    Раньше `set` делал `path.write_text(...)` — то есть открывал целевой файл
    на запись и писал в него. В пике запрос держит десятки потоков признаков
    и подтверждений, `DiskCache` (а не `SafeCache`) используют openalex,
    github, gnews, techcrunch, yandex, press, huggingface, ycombinator, и два
    потока на одном ключе давали обрезанный файл: читатель получал
    `JSONDecodeError` и шёл в сеть заново — за деньги и за время.

    Теперь значение пишется во временный файл с уникальным именем (процесс +
    поток + случайный хвост) и переносится на место `os.replace`, а он
    атомарен в пределах одной файловой системы. Недописанного файла по
    целевому имени не бывает в принципе.

    ## Почему `get` ловит не только JSONDecodeError

    Тот же пункт ревизии: файл, обрезанный посередине многобайтового символа,
    даёт `UnicodeDecodeError`, а `get` его не ловил вовсе — исключение уходило
    наверх, в общий `except` вызывающего, и «источник отказал» приписывалось
    сети. Теперь любой сбой чтения — это просто «в кэше ничего нет».
    """

    def __init__(self, namespace: str, ttl_hours: float = 24 * 7):
        self.dir = DATA / "sources" / namespace
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_hours * 3600
        maybe_sweep()

    def _path(self, key: str) -> Path:
        return self.dir / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".json")

    def get(self, key: str):
        p = self._path(key)
        try:
            if self.ttl and time.time() - p.stat().st_mtime > self.ttl:
                return None
            return json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, UnicodeDecodeError):
            # ValueError покрывает JSONDecodeError; UnicodeDecodeError даёт
            # файл, обрезанный посередине символа. И то и другое значит одно:
            # годного значения в кэше нет.
            return None

    def set(self, key: str, value) -> None:
        """Атомарная запись: временный файл + `os.replace`.

        Имя временного файла уникально на поток, а не на процесс: карточки и
        признаки пишутся из шести-двенадцати потоков одного процесса, и общий
        `f"{key}.{os.getpid()}.tmp"` два потока с одинаковым ключом делили бы
        между собой (тот же дефект в кэше LLM — ревизия 1, п. 18).
        """
        path = self._path(key)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}."
                             f"{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


# --- уборка просроченного --------------------------------------------------
#
# Замер 21.09.2026 (ревизия 1, п. 7): `~/weak-signals-data/sources` — 80 337
# файлов и 758,5 МБ, и ничего их не удаляет: TTL проверялся только при
# чтении, а ключ, который больше никто не спросит, лежит вечно. За две недели
# экспертизы каталог продолжил бы расти, а когда место кончится, `cache.set`
# бросит `OSError` из места, где он стоит ВНЕ try (`openalex_src`), и все
# источники разом начнут возвращать пустоту при исправной сети.
#
# Поэтому уборка. Она ленивая и дешёвая: раз в `SWEEP_EVERY_S` первый же
# созданный `DiskCache` запускает фоновый обход каталога и удаляет файлы
# старше их TTL. Отметка о последнем обходе лежит файлом, поэтому соседние
# процессы (прогрев кэша, офлайновые скрипты) друг друга не дублируют.
# `WS_CACHE_SWEEP=0` выключает уборку совсем.

SWEEP_EVERY_S = float(os.getenv("WS_CACHE_SWEEP_EVERY_S") or 6 * 3600)
# Сколько часов хранить запись, у которой TTL коннектора неизвестен.
SWEEP_MAX_AGE_H = float(os.getenv("WS_CACHE_MAX_AGE_H") or 24 * 14)
_sweep_lock = threading.Lock()


def _sweep_enabled() -> bool:
    return (os.getenv("WS_CACHE_SWEEP", "1").strip().lower()
            not in {"0", "no", "нет", "false"})


def sweep(max_age_h: float | None = None) -> dict:
    """Удалить просроченные записи кэша источников. Возвращает отчёт.

    Возраст считается по времени изменения файла: коннекторы пишут значение
    один раз и не трогают, поэтому `st_mtime` и есть момент получения ответа.
    """
    root = DATA / "sources"
    limit = (SWEEP_MAX_AGE_H if max_age_h is None else max_age_h) * 3600
    now = time.time()
    removed = kept = freed = 0
    if not root.exists():
        return {"удалено": 0, "осталось": 0, "освобождено_байт": 0}
    for path in root.rglob("*.json"):
        try:
            st = path.stat()
        except OSError:
            continue
        if now - st.st_mtime > limit:
            try:
                path.unlink()
            except OSError:
                continue
            removed += 1
            freed += st.st_size
        else:
            kept += 1
    # Брошенные временные файлы: их оставляет процесс, убитый между записью
    # и переносом. Живут они секунды, поэтому час запаса — с избытком.
    for path in root.rglob("*.tmp"):
        try:
            if now - path.stat().st_mtime > 3600:
                path.unlink()
        except OSError:
            continue
    return {"удалено": removed, "осталось": kept, "освобождено_байт": freed}


def maybe_sweep() -> bool:
    """Запустить уборку в фоне, если с прошлой прошло больше `SWEEP_EVERY_S`."""
    if not _sweep_enabled() or SWEEP_EVERY_S <= 0:
        return False
    stamp = DATA / "sources" / ".sweep"
    with _sweep_lock:
        try:
            if stamp.exists() and time.time() - stamp.stat().st_mtime < SWEEP_EVERY_S:
                return False
            stamp.parent.mkdir(parents=True, exist_ok=True)
            # Отметку ставим ДО обхода: иначе десять коннекторов, созданных
            # подряд в `build_sources`, запустят десять обходов сразу.
            stamp.write_text(str(int(time.time())), encoding="utf-8")
        except OSError:
            return False

    def run() -> None:
        try:
            report = sweep()
            if report["удалено"]:
                log.info("кэш источников: удалено %d просроченных записей (%.1f МБ)",
                         report["удалено"], report["освобождено_байт"] / 1048576)
        except Exception as exc:      # noqa: BLE001 — уборка не роняет сервис
            log.warning("уборка кэша источников не удалась: %s", exc)

    threading.Thread(target=run, name="ws-cache-sweep", daemon=True).start()
    return True


def clean_term(term: str) -> str:
    """Нормализация термина для запросов: без лишних пробелов и кавычек."""
    return " ".join(term.replace('"', " ").split())


# Версия схемы ключей дискового кэша для рядов по годам. Менять при любом
# изменении смысла ряда: старые записи тогда просто не находятся, и в признаки
# не подмешиваются ряды, посчитанные по прежним правилам. `phrase-v2` —
# переход с поиска «все слова термина» (И-поиск, мешок слов) на точную фразу,
# 17.09.2026.
SERIES_VERSION = "phrase-v2"

_PUNCT = re.compile(r"[^a-z0-9а-яё'\s]+")


def normalize(text: str) -> str:
    """Текст к виду, в котором сравнивается фраза.

    Нижний регистр; дефис, подчёркивание и слэш — разделители слов (в текстах
    пишут и «co-packaged optics», и «co packaged optics»); остальная пунктуация
    выбрасывается; результат обрамлён пробелами, поэтому проверка вхождения
    фразы автоматически идёт по границам слов, а не по подстроке (иначе
    «agent» находился бы в «agentic»).
    """
    s = (text or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    for ch in "-_/\u2013\u2014":
        s = s.replace(ch, " ")
    return " " + " ".join(_PUNCT.sub(" ", s).split()) + " "


def phrase_forms(term: str) -> tuple[str, ...]:
    """Варианты фразы, которые считаем одним и тем же термином.

    Удалённые поисковики (OpenAlex, GitHub) приводят слова к основе сами, а
    локальная проверка этого не умеет — поэтому допускаем единственное и
    множественное число последнего слова: «digital twin» ↔ «digital twins»,
    «settlement rails» ↔ «settlement rail». Больше никаких вольностей:
    ноль по фразе должен означать ноль.
    """
    base = normalize(term).strip()
    if not base:
        return ()
    forms = {base}
    if base.endswith("ies") and len(base) > 4:
        forms.add(base[:-3] + "y")
    elif base.endswith("es") and len(base) > 3:
        forms.add(base[:-2])
    if base.endswith("s") and len(base) > 2:
        forms.add(base[:-1])
    else:
        forms.add(base + "s")
        if base.endswith(("s", "x", "z", "ch", "sh")):
            forms.add(base + "es")
    return tuple(f" {f} " for f in sorted(forms))


def has_phrase(text: str, forms: tuple[str, ...]) -> bool:
    """Встречается ли фраза (любая из её форм) в тексте."""
    if not forms:
        return False
    blob = normalize(text)
    return any(f in blob for f in forms)
