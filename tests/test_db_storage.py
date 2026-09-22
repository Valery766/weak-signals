"""Хранилище: что стоит публичный список заданий и что не сломается на PostgreSQL.

Три вопроса, на которые отвечает этот файл.

1. **Цена `GET /api/jobs`.** Эндпоинт публичный и без лимита частоты, а в
   колонке `jobs.result` лежит полный ответ этапа 2 — до полумегабайта JSON на
   строку. Пока сводка читалась через `s.query(Job)`, ORM грузил и разбирал
   этот JSON, чтобы тут же его выбросить: замер 21.09.2026 на 82 строках по
   0,46 МБ дал 0,72 с и 103 МБ пиковой памяти за один вызов при потолке
   контейнера 1 920 МБ.
2. **Длины колонок.** SQLite `String(n)` не проверяет, PostgreSQL проверяет.
   Одно длинное поле из нового источника роняет `persist_result` целиком — и
   тогда ответ жюри виден, а таблицы `queries/candidates/documents/cards`
   по этому запросу пусты, то есть обещание ТЗ «каждый кандидат и каждый
   источник сохраняются в базе» тихо перестаёт выполняться.
3. **Часовой пояс.** SQLite отдаёт наивное время, браузер читает наивный ISO
   как местное, и шапка отчёта на локальном запуске показывала время на
   часовой пояс раньше.

Сети и PostgreSQL здесь не нужно: база — SQLite во временном каталоге.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event, select

from ws import db


@pytest.fixture
def factory(tmp_path):
    """Своя пустая база на каждый тест."""
    engine = db.make_engine(f"sqlite:///{tmp_path / 'signals.db'}")
    yield db.init_db(engine), engine
    engine.dispose()


def _job(job_id: str, *, norm: str = "нормализованный запрос", result: dict | None = None,
         status: str = "done") -> dict:
    return {"job_id": job_id, "query": "перспективные решения в финтехе", "norm": norm,
            "top": 15, "status": status, "stage": "готово", "error": None,
            "log": ["шаг один", "шаг два"], "result": result or {"trends": []},
            "seconds": 431.0, "db_query_id": None}


def _big_result(cards: int = 15) -> dict:
    """Реалистичный по весу ответ этапа 2: карточки, документы, признаки."""
    return {"trends": [{"name_en": f"technology {i}", "name_ru": f"технология {i}",
                        "features": {f"признак_{k}": k * 0.01 for k in range(137)},
                        "documents": [{"title": "заголовок " * 20, "url": "https://example.invalid",
                                       "snippet": "цитата " * 60} for _ in range(10)]}
                       for i in range(cards)]}


# --- цена публичного списка заданий ----------------------------------------

def test_сводка_заданий_не_читает_json_результата(factory):
    session_factory, engine = factory
    for i in range(3):
        db.save_job(session_factory, _job(f"задание{i}", norm=f"запрос {i}",
                                          result=_big_result()))

    запросы: list[str] = []

    def подслушать(conn, cursor, statement, *a):
        запросы.append(statement)

    event.listen(engine, "before_cursor_execute", подслушать)
    try:
        rows = db.recent_jobs(session_factory, 10)
    finally:
        event.remove(engine, "before_cursor_execute", подслушать)

    выборки = [s for s in запросы if s.lstrip().upper().startswith("SELECT")]
    assert выборки, "не видно ни одного SELECT — тест ничего не проверил"
    for s in выборки:
        assert "jobs.result" not in s, f"сводка всё ещё тянет полный JSON результата: {s}"
        assert "jobs.log" not in s, f"сводка тянет лог задания: {s}"
    assert len(rows) == 3
    for row in rows:
        assert "result" not in row, "в сводке не должно быть полного ответа"
        assert row["log"] == [], "лог в сводке не нужен — его читает load_job"
    # Поля, на которые опирается app: восстановление подвисших заданий и список
    # «недавние запросы» в интерфейсе.
    for key in ("job_id", "query", "status", "trends", "seconds", "created_at",
                "finished_at", "error", "stage", "norm", "top", "db_query_id"):
        assert key in rows[0], f"в сводке пропало поле {key}"


def test_сводка_не_отдаёт_больше_сотни_строк(factory):
    session_factory, _ = factory
    for i in range(5):
        db.save_job(session_factory, _job(f"з{i}", norm=f"запрос {i}"))
    assert len(db.recent_jobs(session_factory, 1000)) == 5
    assert len(db.recent_jobs(session_factory, 2)) == 2
    assert len(db.recent_jobs(session_factory, 0)) == 5      # мусор в limit не ломает выборку


def test_публичный_список_просит_не_больше_двадцати_пяти(monkeypatch):
    """Потолок /api/jobs опущен со ста: интерфейсу хватает восьми строк."""
    import app as appmod

    просили: list[int] = []
    monkeypatch.setattr(appmod.db, "recent_jobs",
                        lambda f, limit: (просили.append(limit), [])[1])
    monkeypatch.setattr(appmod, "db_factory", lambda: "фабрика")
    appmod.jobs(limit=1000)
    assert просили == [25], f"эндпоинт попросил у базы {просили} строк"


def test_архив_листает_список_смещением(monkeypatch):
    """Архив отчётов листает тот же эндпоинт: `offset` пропускает показанное.

    Пропуск считается ПОСЛЕ сортировки, поэтому у базы просят страницу вместе
    с пропуском — иначе вторая страница начиналась бы с той же строки, что и
    первая, и «показать ещё» дублировало бы прогоны.
    """
    import app as appmod

    просили: list[int] = []
    строки = [{"job_id": f"з{i}", "query": f"запрос {i}", "status": "done", "trends": 15,
               "seconds": 1.0, "created_at": f"2026-09-{22 - i:02d}T10:00:00+00:00",
               "finished_at": None, "error": None}
              for i in range(6)]
    monkeypatch.setattr(appmod.db, "recent_jobs",
                        lambda f, limit: (просили.append(limit), строки[:limit])[1])
    monkeypatch.setattr(appmod, "db_factory", lambda: "фабрика")
    monkeypatch.setattr(appmod, "JOBS", {})

    первая = appmod.jobs(limit=2)["items"]
    вторая = appmod.jobs(limit=2, offset=2)["items"]
    assert просили == [2, 4], f"со смещением у базы попросили {просили} строк"
    assert [r["job_id"] for r in первая] == ["з0", "з1"]
    assert [r["job_id"] for r in вторая] == ["з2", "з3"]
    # Мусор в параметре не должен ломать выборку — ссылку правит кто угодно.
    assert appmod.jobs(limit=2, offset=-5)["items"] == первая


def test_архив_видит_область_запроса(monkeypatch):
    """В архиве есть колонка «область» — она берётся из разбора запроса."""
    import app as appmod

    monkeypatch.setattr(appmod.db, "recent_jobs", lambda f, limit: [])
    monkeypatch.setattr(appmod, "db_factory", lambda: "фабрика")
    monkeypatch.setattr(appmod, "JOBS", {
        "з1": {"job_id": "з1", "kind": "query", "query": "перспективные решения в финтехе",
               "status": "done", "created_ts": 1.0, "created_at": "2026-09-22T10:00:00+00:00",
               "result": {"parsed": {"area": "Финтех"}, "trends": [{}, {}]}},
        "з2": {"job_id": "з2", "kind": "query", "query": "ещё не досчитан", "status": "running",
               "created_ts": 2.0, "created_at": "2026-09-21T10:00:00+00:00", "result": None},
    })
    строки = {r["job_id"]: r for r in appmod.jobs(limit=5)["items"]}
    assert строки["з1"]["area"] == "Финтех"
    assert строки["з2"]["area"] is None, "у незавершённого задания области ещё нет"
    assert строки["з2"]["status"] == "running", "незавершённые тоже видны в архиве"


# --- длины колонок ----------------------------------------------------------

def test_защитное_усечение_под_длины_колонок(factory):
    """Длинное поле из нового источника не должно ронять сохранение целиком."""
    session_factory, _ = factory
    результат = {
        "query": "перспективные решения в финтехе",
        "parsed": {"area": "х" * 200, "terms_en": ["a", "b"]},
        "stats": {"candidates": 1},
        "model": "м" * 200,
        "trends": [{
            "name_en": "n" * 500, "name_ru": "р" * 500, "features": {}, "probability": 0.9,
            "stage_ru": "с" * 100, "stage": 3, "trend_ru": "т" * 100, "trend": 2,
            "score": 5, "rank": 1, "predictors": [],
            "documents": [{"title": "заголовок", "url": "https://example.invalid",
                           # ровно тот случай из отчёта: коннектор отдал полную
                           # отметку времени вместо даты
                           "published": "2026-05-19T12:00:00Z",
                           "source_name": "и" * 200, "source_type": "т" * 100,
                           "language": "русский язык целиком", "trust_level": 2}],
            "card": {"description": "описание", "advantage": "преимущество",
                     "case": "кейс", "explanation": "почему"},
        }],
        "also_included": [{"name_en": "a" * 400, "rank": 2, "score": 4,
                           "sources": [{"title": "т", "url": "u",
                                        "date": "2026-05-19T12:00:00Z",
                                        "source_name": "с" * 200, "source_type": "т" * 100,
                                        "language": "английский язык", "trust": 3}]}],
        "excluded": [{"name_en": "e" * 400, "name_ru": "и" * 400,
                      "exclusion_reason": "зрелая технология"}],
        "model_log": [{"step": "ш" * 200, "model": "м" * 200,
                       "tokens_in": 10, "tokens_out": 20, "latency_ms": 30}],
    }
    query_id = db.persist_result(session_factory, результат)
    assert query_id

    with session_factory() as s:
        запрос = s.get(db.Query, query_id)
        assert len(запрос.area) == 64
        кандидаты = s.execute(select(db.Candidate)).scalars().all()
        assert {c.status for c in кандидаты} == {"топ", "ниже ТОП", "исключён"}
        for c in кандидаты:
            assert len(c.name_en) <= 256 and len(c.name_ru or "") <= 256
            assert len(c.stage or "") <= 32 and len(c.trend or "") <= 32
            assert len(c.status) <= 16
        документы = s.execute(select(db.Document)).scalars().all()
        assert документы, "документы обязаны сохраниться"
        for d in документы:
            assert d.published == "2026-05-19", "дата обязана укладываться в десять символов"
            assert len(d.source_name) <= 64 and len(d.source_type) <= 32
            assert len(d.language) <= 8
        карточка = s.execute(select(db.Card)).scalars().first()
        assert карточка and len(карточка.model) <= 64
        строка_лога = s.execute(select(db.ModelLog)).scalars().first()
        assert строка_лога and len(строка_лога.step) <= 64 and len(строка_лога.model) <= 64


def test_пустое_значение_не_превращается_в_пустую_строку():
    assert db._cut(None, 10) is None
    assert db._cut("", 10) is None
    assert db._cut("2026-05-19T12:00:00Z", 10) == "2026-05-19"
    assert db._cut(2026, 3) == "202"


# --- часовой пояс -----------------------------------------------------------

def test_время_из_базы_всегда_с_зоной(factory):
    """Наивный ISO браузер читает как местное время и сдвигает дату отчёта."""
    session_factory, _ = factory
    db.save_job(session_factory, _job("сжоной"))
    loaded = db.load_job(session_factory, "сжоной")
    for key in ("created_at", "finished_at"):
        assert loaded[key], f"нет поля {key}"
        разобрано = datetime.fromisoformat(loaded[key])
        assert разобрано.tzinfo is not None, f"{key} без часового пояса: {loaded[key]}"
    сводка = db.recent_jobs(session_factory, 5)[0]
    assert datetime.fromisoformat(сводка["created_at"]).tzinfo is not None


# --- ключ дедупликации ------------------------------------------------------

def test_дедупликация_ищет_по_усечённому_ключу(factory):
    """Запись усекает `norm` до длины колонки — поиск обязан делать то же самое.

    Иначе очень длинный нормализованный запрос (NFKC разворачивает символы
    вида «㍿» вчетверо) никогда не нашёлся бы в базе и считался бы заново —
    за деньги.
    """
    session_factory, _ = factory
    длинный = "очень длинный запрос " * 40                 # заведомо больше 400 символов
    assert len(длинный) > 400
    db.save_job(session_factory, _job("длинное", norm=длинный))
    найдено = db.find_job_by_norm(session_factory, длинный, 15,
                                  datetime.now(timezone.utc) - timedelta(hours=1))
    assert найдено and найдено["job_id"] == "длинное"
