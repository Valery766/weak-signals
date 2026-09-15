"""Хранилище результатов: PostgreSQL в проде, SQLite для локальной разработки.

Таблицы отражают требования ТЗ к прозрачности: каждый запрос, каждый
кандидат с признаками и вердиктом, каждый источник с метаданными и лог
использованных моделей сохраняются и доступны через API.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import (JSON, DateTime, Float, ForeignKey, Integer, String,
                        Text, create_engine)
from sqlalchemy.orm import (DeclarativeBase, Mapped, mapped_column,
                            relationship, sessionmaker)

from .sources.base import DATA


class Base(DeclarativeBase):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Query(Base):
    """Один запрос пользователя (этап 2) или прогон валидации (этап 1)."""
    __tablename__ = "queries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    area: Mapped[str | None] = mapped_column(String(64))
    terms_en: Mapped[list] = mapped_column(JSON, default=list)   # английские термины поиска
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stats: Mapped[dict] = mapped_column(JSON, default=dict)      # кандидатов, источников, >75 %…
    candidates: Mapped[list["Candidate"]] = relationship(back_populates="query")


class Candidate(Base):
    """Кандидат в слабые сигналы внутри запроса."""
    __tablename__ = "candidates"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    query_id: Mapped[int] = mapped_column(ForeignKey("queries.id"), index=True)
    name_en: Mapped[str] = mapped_column(String(256))
    name_ru: Mapped[str | None] = mapped_column(String(256))
    features: Mapped[dict] = mapped_column(JSON, default=dict)
    probability: Mapped[float | None] = mapped_column(Float)      # P(слабый сигнал)
    stage: Mapped[str | None] = mapped_column(String(32))
    stage_points: Mapped[int | None] = mapped_column(Integer)
    trend: Mapped[str | None] = mapped_column(String(32))
    trend_points: Mapped[int | None] = mapped_column(Integer)
    score: Mapped[int | None] = mapped_column(Integer)            # балл 3–7 по методике организаторов
    rank: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="кандидат")   # топ / исключён / кандидат
    exclusion_reason: Mapped[str | None] = mapped_column(Text)
    predictors: Mapped[list] = mapped_column(JSON, default=list)  # [{признак, вклад, описание}]
    query: Mapped[Query] = relationship(back_populates="candidates")
    documents: Mapped[list["Document"]] = relationship(back_populates="candidate")
    card: Mapped["Card | None"] = relationship(back_populates="candidate", uselist=False)


class Document(Base):
    """Источник-подтверждение с метаданными, которые требует ТЗ."""
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id"), index=True)
    title: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    published: Mapped[str | None] = mapped_column(String(10))
    source_name: Mapped[str] = mapped_column(String(64))
    source_type: Mapped[str] = mapped_column(String(32))
    language: Mapped[str] = mapped_column(String(8))
    trust_level: Mapped[int] = mapped_column(Integer)
    snippet: Mapped[str | None] = mapped_column(Text)
    summary_ru: Mapped[str | None] = mapped_column(Text)          # русское резюме (автоперевод)
    extra: Mapped[dict] = mapped_column(JSON, default=dict)
    candidate: Mapped[Candidate] = relationship(back_populates="documents")


class Card(Base):
    """Русская карточка сигнала — единица выдачи и страницы-отчёта."""
    __tablename__ = "cards"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id"), unique=True)
    description: Mapped[str] = mapped_column(Text)
    advantage: Mapped[str] = mapped_column(Text)
    case_example: Mapped[str] = mapped_column(Text)
    explanation: Mapped[str] = mapped_column(Text)                # почему это слабый сигнал
    model: Mapped[str] = mapped_column(String(64))                # какая LLM писала карточку
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    candidate: Mapped[Candidate] = relationship(back_populates="card")


class ModelLog(Base):
    """Лог обращений к моделям: ТЗ требует раскрывать и логировать выбор модели."""
    __tablename__ = "model_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    query_id: Mapped[int | None] = mapped_column(ForeignKey("queries.id"), index=True)
    step: Mapped[str] = mapped_column(String(64))                 # разбор запроса / извлечение / карточка
    model: Mapped[str] = mapped_column(String(64))
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


def database_url() -> str:
    return os.environ.get("DATABASE_URL") or f"sqlite:///{DATA / 'signals.db'}"


def make_engine(url: str | None = None):
    url = url or database_url()
    kw = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kw["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kw)


def init_db(engine=None):
    """Создать таблицы, если их нет; вернуть фабрику сессий."""
    engine = engine or make_engine()
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def persist_result(session_factory, result: dict) -> int:
    """Сохранить ответ этапа 2 целиком; вернуть id запроса."""
    with session_factory() as s:
        q = Query(text=result.get("query", ""), area=(result.get("parsed") or {}).get("area"),
                  terms_en=(result.get("parsed") or {}).get("terms_en", []),
                  finished_at=_now(), stats=result.get("stats", {}))
        s.add(q)
        s.flush()
        for r in result.get("trends", []):
            c = Candidate(query_id=q.id, name_en=r["name_en"], name_ru=r.get("name_ru"),
                          features=r.get("features", {}), probability=r.get("probability"),
                          stage=r.get("stage_ru"), stage_points=r.get("stage"),
                          trend=r.get("trend_ru"), trend_points=r.get("trend"),
                          score=r.get("score"), rank=r.get("rank"), status="топ",
                          predictors=r.get("predictors", []))
            s.add(c)
            s.flush()
            for d in r.get("documents", []):
                s.add(Document(candidate_id=c.id, title=d.get("title", ""), url=d.get("url", ""),
                               published=d.get("published"), source_name=d.get("source_name", ""),
                               source_type=d.get("source_type", ""), language=d.get("language", ""),
                               trust_level=int(d.get("trust_level", 4)), snippet=d.get("snippet"),
                               summary_ru=d.get("summary_ru"), extra=d.get("extra", {})))
            card = r.get("card") or {}
            if card.get("description"):
                s.add(Card(candidate_id=c.id, description=card["description"],
                           advantage=card.get("advantage", ""), case_example=card.get("case", ""),
                           explanation=card.get("explanation", ""), model=result.get("model", "")))
        for r in result.get("excluded", []):
            s.add(Candidate(query_id=q.id, name_en=r["name_en"], name_ru=r.get("name_ru"),
                            probability=r.get("probability"), score=r.get("score"),
                            status="исключён", exclusion_reason=r.get("exclusion_reason")))
        for m in result.get("model_log", []):
            s.add(ModelLog(query_id=q.id, step=m.get("step", ""), model=m.get("model", ""),
                           tokens_in=m.get("tokens_in", 0), tokens_out=m.get("tokens_out", 0),
                           latency_ms=m.get("latency_ms", 0)))
        s.commit()
        return q.id
