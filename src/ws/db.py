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
    status: Mapped[str] = mapped_column(String(16), default="кандидат")   # топ / ниже ТОП / исключён / кандидат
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
        # Позиции ниже ТОП: признаны слабыми сигналами, но мест не хватило. Это
        # тоже результат анализа, и ТЗ требует хранить его в базе; карточек у
        # них нет (карточку модель пишет только для ТОП), документы — в короткой
        # форме, как они отданы в ответе.
        for r in result.get("also_included") or []:
            c = Candidate(query_id=q.id, name_en=r["name_en"], name_ru=r.get("name_ru"),
                          probability=r.get("probability"),
                          stage=r.get("stage_ru"), stage_points=r.get("stage"),
                          trend=r.get("trend_ru"), trend_points=r.get("trend"),
                          score=r.get("score"), rank=r.get("rank"), status="ниже ТОП")
            s.add(c)
            s.flush()
            for d in r.get("sources") or []:
                s.add(Document(candidate_id=c.id, title=d.get("title", ""), url=d.get("url", ""),
                               published=(d.get("date") or "")[:10] or None,
                               source_name=d.get("source_name", ""),
                               source_type=d.get("source_type", ""), language=d.get("language", ""),
                               trust_level=int(d.get("trust") or 4)))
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


# ---------------------------------------------------------------------------
# Задания API. Нужны, чтобы перезапуск контейнера не терял историю: жюри
# работает со стендом две недели, ссылка на отчёт должна открываться и после
# передеплоя. Полный JSON ответа лежит рядом со сводкой — страница отчёта
# собирается из него без повторного прогона конвейера.
# ---------------------------------------------------------------------------


class Job(Base):
    """Задание API: один запрос пользователя и его результат."""
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)      # job_id из API
    text: Mapped[str] = mapped_column(Text)                            # исходный запрос
    norm: Mapped[str] = mapped_column(String(400), index=True)         # ключ дедупликации
    top: Mapped[int] = mapped_column(Integer, default=15)
    status: Mapped[str] = mapped_column(String(16), default="done")    # done / error
    stage: Mapped[str | None] = mapped_column(Text)                    # последний шаг конвейера
    error: Mapped[str | None] = mapped_column(Text)
    log: Mapped[list] = mapped_column(JSON, default=list)              # лог шагов
    result: Mapped[dict | None] = mapped_column(JSON)                  # полный ответ этапа 2
    trends: Mapped[int] = mapped_column(Integer, default=0)            # сколько сигналов в ТОПе
    seconds: Mapped[float | None] = mapped_column(Float)               # длительность прогона
    db_query_id: Mapped[int | None] = mapped_column(Integer)           # ссылка на queries.id
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


def _job_to_dict(j: "Job", with_result: bool = True) -> dict:
    out = {
        "job_id": j.id,
        "query": j.text,
        "norm": j.norm,
        "top": j.top,
        "status": j.status,
        "stage": j.stage or "",
        "error": j.error,
        "log": list(j.log or []),
        "trends": j.trends or 0,
        "seconds": j.seconds,
        "db_query_id": j.db_query_id,
        "created_at": j.created_at.isoformat() if j.created_at else None,
        "finished_at": j.finished_at.isoformat() if j.finished_at else None,
    }
    if with_result:
        out["result"] = j.result
    return out


def save_job(session_factory, job: dict) -> None:
    """Записать (или обновить) задание. Ошибки записи гасятся вызывающим кодом."""
    with session_factory() as s:
        row = s.get(Job, job["job_id"])
        if row is None:
            row = Job(id=job["job_id"])
            s.add(row)
        row.text = job.get("query", "")
        row.norm = (job.get("norm") or "")[:400]
        row.top = int(job.get("top", 15) or 15)
        row.status = job.get("status", "done")
        row.stage = job.get("stage")
        row.error = job.get("error")
        row.log = list(job.get("log") or [])
        row.result = job.get("result")
        row.trends = len(((job.get("result") or {}).get("trends") or []))
        row.seconds = job.get("seconds")
        row.db_query_id = job.get("db_query_id")
        if job.get("created_at"):
            row.created_at = job["created_at"]
        row.finished_at = job.get("finished_at") or _now()
        s.commit()


def load_job(session_factory, job_id: str) -> dict | None:
    """Достать завершённое задание по id — так GET /api/job/{id} переживает перезапуск."""
    with session_factory() as s:
        row = s.get(Job, job_id)
        return _job_to_dict(row) if row else None


def find_job_by_norm(session_factory, norm: str, top: int, since: datetime) -> dict | None:
    """Последнее успешное задание с таким же нормализованным запросом — для дедупликации."""
    with session_factory() as s:
        row = (s.query(Job)
               .filter(Job.norm == norm, Job.top == top, Job.status == "done",
                       Job.finished_at >= since)
               .order_by(Job.finished_at.desc())
               .first())
        return _job_to_dict(row) if row else None


def recent_jobs(session_factory, limit: int = 20) -> list[dict]:
    """Сводки последних заданий без тяжёлого JSON результата."""
    with session_factory() as s:
        rows = s.query(Job).order_by(Job.created_at.desc()).limit(max(1, min(limit, 100))).all()
        return [_job_to_dict(r, with_result=False) for r in rows]
