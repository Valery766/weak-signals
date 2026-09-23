"""Новостной слой: сбор RSS в базу и поиск по накопленному корпусу.

Логика простая: новости — быстрый сигнал, но лента отдаёт только последние
20–250 записей, ряда по годам в ней нет. Поэтому мы копим ленты в свою базу
(один опрос ≈2 400 записей, см. feeds.py), а `year_counts` и `recent_counts`
считаем уже по накопленному. Чем дольше сервис живёт, тем длиннее история.

База: `DATABASE_URL` из окружения, иначе SQLite в кэш-каталоге. Модель
написана на нейтральных типах (String/Text/DateTime/Integer), поэтому та же
схема работает и на PostgreSQL.
"""

from __future__ import annotations

import html
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import feedparser
from sqlalchemy import (Integer, String, Text, DateTime, create_engine, func,
                        select, or_, and_)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from . import health
from .base import DATA, NEWS, SourceDoc, clean_term, has_phrase, phrase_forms
from .feeds import FEEDS
from .http import request

log = logging.getLogger("ws.sources.news")

FEED_HEADERS = {"Accept": "application/rss+xml, application/atom+xml, "
                          "application/xml;q=0.9, text/xml;q=0.9, */*;q=0.8"}

# По сколько строк база отдаёт выборку. Лент 34, воркер пополняет их каждый
# час, чистки базы нет, а поле `summary` бывает длиной в 20 000 символов —
# «взять всё сразу» на популярном слове это десятки мегабайт на один термин.
ROW_BATCH = int(os.getenv("WS_NEWS_ROW_BATCH") or 500)


class Base(DeclarativeBase):
    pass


class NewsItem(Base):
    """Одна новость. URL — естественный ключ дедупликации."""

    __tablename__ = "news_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(1000), nullable=False)
    url: Mapped[str] = mapped_column(String(1000), unique=True, nullable=False, index=True)
    published: Mapped[datetime | None] = mapped_column(DateTime, index=True)
    source_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    source_url: Mapped[str] = mapped_column(String(1000), default="")
    language: Mapped[str] = mapped_column(String(8), default="ru")
    trust_level: Mapped[int] = mapped_column(Integer, default=2)
    summary: Mapped[str] = mapped_column(Text, default="")
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))



def _safe_url(url: str) -> str:
    """Адрес базы без пароля — для журнала (аудит 23.09.2026: пароль PostgreSQL попадал в лог)."""
    return re.sub(r"://([^:/@]+):[^@]*@", r"://\1:***@", str(url or ""))

def _default_url() -> str:
    DATA.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DATA / 'news.db'}"


def _entry_dt(entry) -> datetime | None:
    """Дата записи: published_parsed, иначе updated_parsed.

    Наивный `datetime` в UTC — именно так feedparser разбирает оба поля, и
    так же хранится колонка `published`. Дата дальше суток вперёд
    отбраковывается: опечатка издателя или сбитые часы ленты делали запись
    «самой свежей» навсегда и попадали во все окна новостной скорости сразу,
    а это вход модели.
    """
    предел = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=1)
    for key in ("published_parsed", "updated_parsed"):
        t = entry.get(key)
        if t:
            try:
                dt = datetime(*t[:6])
            except (TypeError, ValueError):
                continue
            if dt > предел:
                log.warning("лента отдала дату из будущего (%s) — считаем, что даты нет", dt)
                return None
            return dt
    return None


class NewsStore:
    """Хранилище новостей поверх SQLAlchemy 2.0."""

    def __init__(self, url: str | None = None):
        self.url = url or os.getenv("DATABASE_URL") or _default_url()
        try:
            self.engine = create_engine(self.url, future=True)
            Base.metadata.create_all(self.engine)
        except (SQLAlchemyError, ImportError, ModuleNotFoundError) as exc:
            # Например, не установлен драйвер PostgreSQL — не роняем пайплайн.
            log.warning("БД %s недоступна (%s), откатываемся на SQLite", _safe_url(self.url), exc)
            self.url = _default_url()
            self.engine = create_engine(self.url, future=True)
            Base.metadata.create_all(self.engine)

    def known_urls(self) -> set[str]:
        with Session(self.engine) as s:
            return set(s.scalars(select(NewsItem.url)))

    def add_many(self, items: list[dict]) -> int:
        """Вставка с пропуском уже известных url. Возвращает число новых."""
        if not items:
            return 0
        seen = self.known_urls()
        fresh, batch = 0, []
        for it in items:
            url = (it.get("url") or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            batch.append(NewsItem(**it))
            fresh += 1
        if not batch:
            return 0
        with Session(self.engine) as s:
            s.add_all(batch)
            try:
                s.commit()
            except SQLAlchemyError as exc:
                s.rollback()
                log.warning("не записали пачку новостей: %s", exc)
                return 0
        return fresh

    def count(self) -> int:
        with Session(self.engine) as s:
            return int(s.scalar(select(func.count()).select_from(NewsItem)) or 0)

    def counts_by_source(self) -> dict[str, int]:
        with Session(self.engine) as s:
            rows = s.execute(
                select(NewsItem.source_name, func.count()).group_by(NewsItem.source_name)
            ).all()
        return {name: int(n) for name, n in sorted(rows, key=lambda r: -r[1])}


def _parse_feed(feed: dict) -> tuple[dict, list[dict], str]:
    """Разбор одной ленты. Ошибка ленты не должна ронять опрос.

    Качаем через httpx, а не встроенным в feedparser urllib: на macOS у urllib
    нет связки корневых сертификатов (SSLCertVerificationError на всех 34
    лентах), а httpx ходит через certifi.
    """
    try:
        resp = request(feed["url"], headers=FEED_HEADERS)
        if resp is None:
            return feed, [], "нет ответа"
        parsed = feedparser.parse(resp.content)
    except Exception as exc:  # noqa: BLE001
        log.warning("лента %s упала: %s", feed["name"], exc)
        return feed, [], f"{type(exc).__name__}"
    entries = parsed.get("entries") or []
    if not entries:
        # Три ленты из проверенных отдают 200 с пустым телом — это тоже отказ.
        return feed, [], (f"пусто (HTTP {resp.status_code}, "
                          f"bozo={int(bool(parsed.get('bozo')))}, "
                          f"{len(resp.content)} б)")
    items = []
    for e in entries:
        url = (e.get("link") or "").strip()
        title = (e.get("title") or "").strip()
        if not url or not title:
            continue
        summary = (e.get("summary") or "")
        if e.get("content"):
            summary = e["content"][0].get("value", summary)
        items.append({
            "title": title[:1000],
            "url": url[:1000],
            "published": _entry_dt(e),
            "source_name": feed["name"],
            "source_url": feed["url"],
            "language": feed.get("language", "ru"),
            "trust_level": int(feed.get("trust_level", 2)),
            "summary": summary[:20000],
            "fetched_at": datetime.now(timezone.utc),
        })
    return feed, items, ""


def fetch_all(feeds: list[dict] | None = None, store: NewsStore | None = None,
              workers: int = 8) -> dict:
    """Опросить все ленты в 8 потоков и сложить новое в хранилище."""
    feeds = feeds or FEEDS
    store = store or NewsStore()
    per_feed: dict[str, dict] = {}
    everything: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for feed, items, err in pool.map(_parse_feed, feeds):
            per_feed[feed["name"]] = {"записей": len(items), "ошибка": err,
                                      "url": feed["url"]}
            if err:
                log.warning("лента %s: %s", feed["name"], err)
            everything.extend(items)
    added = store.add_many(everything)
    return {"лент": len(feeds), "получено": len(everything), "новых": added,
            "всего_в_базе": store.count(), "по_лентам": per_feed}


class News:
    """Коннектор поиска по накопленным новостям (контракт base.Source)."""

    name = "Новости (RSS)"
    source_type = NEWS
    trust_level = 2

    def __init__(self, store: NewsStore | None = None):
        self.store = store or NewsStore()
        # Счётчик состояния источника: хранилище лент — вход модели
        # (`features.COUNT_SOURCES`), и его отказ обязан быть виден снаружи,
        # а не только в логе контейнера. `health.snapshot()` пропускает
        # источник, который ни разу не отметился, — раньше это был как раз
        # наш случай.
        self.health = health.tracker("news", self.name)

    def _where(self, term: str):
        """SQL-предфильтр: все слова термина есть в заголовке или в тексте.

        Точную фразу база не проверяет: в текстах она встречается и через
        дефис, и через пробел, а нормализовать поле средствами SQL одинаково
        на SQLite и PostgreSQL нельзя. Поэтому SQL отбирает кандидатов по И
        (дёшево и с тем же индексом, что раньше), а фразу проверяет уже
        Python — `_hit` ниже. Дефис в слове заменён на пробел, потому что в
        LIKE он не должен обрезать слово: «co-packaged» → «co» и «packaged».
        """
        words = [w for w in clean_term(term).replace("-", " ").lower().split() if len(w) > 1]
        if not words:
            return None
        return and_(*[
            or_(func.lower(NewsItem.title).like(_like(w), escape="\\"),
                func.lower(NewsItem.summary).like(_like(w), escape="\\"))
            for w in words
        ])

    @staticmethod
    def _hit(title: str, summary: str, forms: tuple[str, ...]) -> bool:
        """Есть ли точная фраза в заголовке или в тексте новости."""
        return has_phrase(f"{title or ''} {_strip_html(summary or '')}", forms)

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Сколько новостей с точной фразой вышло в каждый год (по сохранённым).

        `None` — хранилище не ответило (база занята записью прогрева лент или
        файл недоступен). Нули означали бы «новостей с этой фразой не
        выходило», а это самостоятельное утверждение: признаки новостной
        скорости — одни из сильнейших, и подменять отказ базы нулями нельзя
        (ревизия 1, п. 4).
        """
        cond = self._where(term)
        forms = phrase_forms(term)
        out = {y: 0 for y in years}
        if cond is None or not forms:
            return out
        try:
            with Session(self.store.engine) as s:
                # Выборку читаем порциями (`yield_per`), а не одним списком:
                # поле `summary` бывает до 20 000 символов, лент 34 и растут
                # они две недели без чистки, поэтому «взять всё сразу» — это
                # десятки мегабайт в памяти воркера на один термин.
                rows = s.execute(
                    select(NewsItem.published, NewsItem.title, NewsItem.summary)
                    .where(cond, NewsItem.published.is_not(None))
                    .execution_options(yield_per=ROW_BATCH))
                for dt, title, summary in rows:
                    if dt and dt.year in out and self._hit(title, summary, forms):
                        out[dt.year] += 1
        except SQLAlchemyError as exc:
            self.health.fail(f"хранилище не ответило: {exc}")
            log.warning("поиск по новостям не удался: %s", exc)
            return None
        self.health.ok()
        return out

    def recent_counts(self, term: str, days: tuple[int, ...] = (30, 90, 365)) -> dict:
        """Признак «новостная скорость»: публикаций с фразой за последние N дней."""
        cond = self._where(term)
        forms = phrase_forms(term)
        out = {d: 0 for d in days}
        if cond is None or not forms:
            return out
        # Время в UTC и без часового пояса — ровно так, как лежит в базе
        # (`_entry_dt`). Раньше здесь стояло локальное `datetime.now()`: на
        # стенде (UTC) совпадало, на машине разработчика давало сдвиг в три
        # часа, то есть окна 30/90/365 считались по другой границе.
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        horizon = now - timedelta(days=max(days))
        try:
            with Session(self.store.engine) as s:
                rows = s.execute(
                    select(NewsItem.published, NewsItem.title, NewsItem.summary)
                    .where(cond, NewsItem.published.is_not(None),
                           NewsItem.published >= horizon)
                    .execution_options(yield_per=ROW_BATCH))
                # Одна выборка на все окна: фразу проверяем в Python, счётчик
                # SQL для этого уже не годится.
                for dt, title, summary in rows:
                    if not dt or not self._hit(title, summary, forms):
                        continue
                    # Запись из будущего (опечатка издателя или сбой часов
                    # ленты) давала отрицательный возраст и попадала во ВСЕ
                    # окна сразу, завышая новостную скорость — а это вход
                    # модели. Зажимаем снизу нулём.
                    age = max((now - dt).days, 0)
                    for d in days:
                        if age <= d:
                            out[d] += 1
        except SQLAlchemyError as exc:
            self.health.fail(f"хранилище не ответило: {exc}")
            log.warning("recent_counts не удался: %s", exc)
            return out
        self.health.ok()
        return out

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие новости с точной фразой, самые новые первыми."""
        cond = self._where(term)
        forms = phrase_forms(term)
        if cond is None or not forms:
            return []
        try:
            with Session(self.store.engine) as s:
                # Читаем порциями и останавливаемся, как только набрали
                # `limit` попаданий: раньше в память тянулись ВСЕ подходящие
                # строки целиком, включая `summary` до 20 000 символов, и
                # только потом список резался до limit. Порядок и состав
                # результата прежние — сортировка делается базой.
                rows = []
                поток = s.scalars(
                    select(NewsItem).where(cond)
                    .order_by(NewsItem.published.desc().nulls_last())
                    .execution_options(yield_per=ROW_BATCH))
                for r in поток:
                    if self._hit(r.title, r.summary, forms):
                        rows.append(r)
                        if len(rows) >= limit:
                            break
                self.health.ok()
                return [SourceDoc(
                    title=r.title,
                    url=r.url,
                    published=r.published.strftime("%Y-%m-%d") if r.published else None,
                    source_name=r.source_name,
                    source_type=self.source_type,
                    language=r.language,
                    trust_level=r.trust_level,
                    snippet=_strip_html(r.summary)[:400],
                    extra={"feed": r.source_url},
                ) for r in rows]
        except SQLAlchemyError as exc:
            self.health.fail(f"хранилище не ответило: {exc}")
            log.warning("поиск по новостям не удался: %s", exc)
            return []


def _like(word: str) -> str:
    """Шаблон LIKE со снятыми подстановочными знаками.

    `%` и `_` в термине — это символы шаблона, а не буквы: запрос
    «50% growth_rate» превращался в «любые символы» и давал ложные попадания
    в новостном ряду, а ряд новостей — вход модели.
    """
    safe = word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{safe}%"


def _strip_html(text: str) -> str:
    """Чистка тегов и HTML-сущностей: в лид карточки не должно попадать разметки.

    До 22.09.2026 здесь не разбиралась НИ ОДНА сущность, а через этот разбор
    идут все 34 RSS-ленты, то есть основной источник русских документов:
    «Самолет Москва &mdash; Анталья» попадало в карточку как есть. Порядок
    важен: сначала теги, потом `html.unescape`, иначе `&lt;script&gt;`
    превратится в тег и будет вырезан.
    """
    out, tag = [], False
    for ch in text or "":
        if ch == "<":
            tag = True
        elif ch == ">":
            tag = False
        elif not tag:
            out.append(ch)
    return " ".join(html.unescape("".join(out)).split())
