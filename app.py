"""Веб-сервис поиска зарождающихся технологических трендов.

Запуск:
    .venv/bin/python app.py
    открыть http://127.0.0.1:8000

Что внутри:
    GET  /                     — интерфейс
    POST /api/query            — этап 2: свободный запрос (очередь заданий)
    GET  /api/job/{id}         — статус, позиция в очереди и результат
    GET  /api/jobs             — последние запросы (для «недавних» в интерфейсе)
    GET  /api/health           — состояние сервиса для мониторинга стенда
    POST /api/analyze          — библиометрический режим v1 (фоновая задача)
    GET  /api/cached           — что уже посчитано
    GET  /api/methodology      — веса, пороги, формула (ТЗ требует прозрачности)

Надёжность (стенд для жюри работает две недели без участия команды):
пул воркеров с очередью, дедупликация одинаковых запросов, жёсткий таймаут
задания, сохранение заданий в БД, ограничение частоты по IP. Все параметры —
переменными окружения, см. docs/stand.md.
"""

from __future__ import annotations

import os
import sys
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Локально ключи берём из .env; в контейнере файла нет — переменные задаёт compose.
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from collections import deque  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from ws import pipeline, scoring  # noqa: E402


# ---------------------------------------------------------------------------
# Параметры надёжности. Значения по умолчанию рассчитаны на ВМ стенда
# (2 vCPU / 4 ГБ): два одновременных прогона конвейера, остальные ждут.
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int, low: int, high: int) -> int:
    """Целое из окружения с защитой от мусора и абсурдных значений."""
    try:
        value = int(str(os.getenv(name, "")).strip() or default)
    except ValueError:
        value = default
    return max(low, min(high, value))


def _env_flag(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in ("1", "true", "yes", "on")


QUERY_WORKERS = _env_int("WS_QUERY_WORKERS", 2, 1, 16)          # одновременных прогонов
QUEUE_MAX = _env_int("WS_QUEUE_MAX", 20, 1, 500)                # сколько ждёт в очереди
QUERY_TIMEOUT_S = _env_int("WS_QUERY_TIMEOUT_S", 600, 5, 7200)   # предел на задание
RESULT_TTL_MIN = _env_int("WS_RESULT_TTL_MIN", 360, 0, 43200)   # окно дедупликации
RATE_PER_IP = _env_int("WS_RATE_PER_IP", 10, 1, 1000)           # новых заданий с IP
RATE_WINDOW_S = _env_int("WS_RATE_WINDOW_MIN", 10, 1, 1440) * 60
MAX_QUERY_CHARS = _env_int("WS_MAX_QUERY_CHARS", 300, 10, 4000)
FAKE_QUERY = _env_flag("WS_FAKE_QUERY")                          # заглушка для тестов очереди
FAKE_QUERY_S = _env_int("WS_FAKE_QUERY_SECONDS", 5, 0, 600)
JOBS_IN_MEMORY = 40                                              # хвост истории в памяти
LOG_TAIL = 200                                                   # строк лога на задание

# Логи. Один обработчик на всё дерево `ws.*` — иначе под uvicorn сообщения
# источников и LLM-слоя не видны в `docker compose logs api`.
_log_level = (os.getenv("WS_LOG_LEVEL") or "INFO").upper()
_ws_logger = logging.getLogger("ws")
if not _ws_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s",
                                            datefmt="%Y-%m-%d %H:%M:%S"))
    _ws_logger.addHandler(_handler)
_ws_logger.setLevel(getattr(logging, _log_level, logging.INFO))
log = logging.getLogger("ws.api")


def _version() -> str:
    """Версия кода: переменная окружения, затем git, затем файл VERSION."""
    env = (os.getenv("WS_VERSION") or "").strip()
    if env:
        return env[:40]
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=3)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:  # noqa: BLE001 — git может отсутствовать (контейнер)
        pass
    f = ROOT / "VERSION"
    if f.exists():
        try:
            return f.read_text().strip()[:40]
        except OSError:
            pass
    return "неизвестно"


VERSION = _version()
STARTED_AT = time.time()


# ---------------------------------------------------------------------------
# Реестр заданий, очередь и пул воркеров.
# LOCK защищает JOBS, очередь и индекс дедупликации; тяжёлая инициализация
# моделей и коннекторов вынесена под отдельный замок, чтобы опрос статуса
# не ждал прогрева.
# ---------------------------------------------------------------------------

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
QUEUE_CV = threading.Condition(LOCK)
QUEUE: deque[str] = deque()
INDEX: dict[str, str] = {}              # нормализованный запрос → job_id
RATE: dict[str, deque[float]] = {}      # IP → отметки времени запусков
WORKERS: list[threading.Thread] = []
STOPPING = threading.Event()
STATS = {"выполнено": 0, "ошибок": 0, "таймаутов": 0, "повторов_из_кэша": 0, "зависших": 0}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _norm_query(text: str) -> str:
    """Ключ дедупликации: регистр, пробелы, ё/е и хвостовая пунктуация не считаются."""
    s = unicodedata.normalize("NFKC", text or "").strip().lower().replace("ё", "е")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,!?;:—-")


def _ts_from_iso(value: str | None) -> float:
    """ISO-строка из БД → unix-время. Наивное время считаем UTC (так пишет SQLite)."""
    if not value:
        return time.time()
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return time.time()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _dedup_key(kind: str, norm: str, top: int) -> str:
    return f"{kind}|{top}|{norm}"


def _job_public(job: dict, position: int | None = None) -> dict:
    """Ответ GET /api/job/{id}. Поле area оставлено для совместимости с интерфейсом."""
    out = {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job.get("stage", ""),
        "log": list(job.get("log") or []),
        "result": job.get("result"),
        "error": job.get("error"),
        "area": job.get("query", ""),
        "query": job.get("query", ""),
        "queue_position": position,
        "queue_size": len(QUEUE),
        "created_at": job.get("created_at"),
        "finished_at": job.get("finished_at"),
        "seconds": job.get("seconds"),
        "deduplicated": bool(job.get("deduplicated")),
    }
    return out


def _queue_position(job_id: str) -> int | None:
    """Позиция в очереди (1 — следующий на выполнение). Вызывать под LOCK."""
    try:
        return list(QUEUE).index(job_id) + 1
    except ValueError:
        return None


def _trim_jobs() -> None:
    """Держим в памяти только хвост истории: всё завершённое лежит в БД."""
    if len(JOBS) <= JOBS_IN_MEMORY:
        return
    finished = sorted((j for j in JOBS.values() if j["status"] in ("done", "error")),
                      key=lambda j: j.get("created_ts", 0.0))
    for job in finished[: len(JOBS) - JOBS_IN_MEMORY]:
        JOBS.pop(job["job_id"], None)
        if INDEX.get(job.get("key", "")) == job["job_id"]:
            INDEX.pop(job["key"], None)


def _progress(job_id: str):
    """Колбэк прогресса для конвейера: пишет шаг и лог в реестр заданий."""
    def say(msg: str) -> None:
        with LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return
            job["stage"] = msg
            job["log"].append(msg)
            if len(job["log"]) > LOG_TAIL:
                del job["log"][: len(job["log"]) - LOG_TAIL]
    return say


def _finish_job(job_id: str, status: str, result: dict | None = None,
                error: str | None = None) -> None:
    """Завершить задание: обновить реестр, сохранить в БД."""
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        if job["status"] in ("done", "error"):
            if not job.get("timed_out"):
                return                       # обычный повторный вызов — игнорируем
            # Брошенный после таймаута прогон всё-таки дошёл до конца.
            job["timed_out"] = False
            STATS["зависших"] = max(0, STATS["зависших"] - 1)
            if status != "done":
                return                       # поздняя ошибка — оставляем текст про таймаут
            log.info("event=late_result job=%s — результат пришёл после таймаута", job_id)
        job["status"] = status
        job["result"] = result
        job["error"] = None if status == "done" else error
        job["finished_at"] = _now().isoformat()
        job["seconds"] = round(time.time() - job["created_ts"], 1)
        if status == "done":
            job["stage"] = "готово"
            STATS["выполнено"] += 1
            INDEX[job["key"]] = job_id       # поздний результат снова годится для дедупликации
        else:
            STATS["ошибок"] += 1
            INDEX.pop(job.get("key", ""), None)   # неудачу не переиспользуем
        snapshot = dict(job)
        snapshot["log"] = list(job["log"])
        _trim_jobs()
    _persist_job(snapshot)
    log.info("event=job_finished job=%s status=%s seconds=%s", job_id, status,
             snapshot.get("seconds"))


def _persist_job(job: dict) -> None:
    """Записать задание в БД. База не должна ломать ответ пользователю."""
    if job.get("kind") != "query":
        return
    try:
        db.save_job(db_factory(), {
            "job_id": job["job_id"], "query": job.get("query", ""), "norm": job.get("norm", ""),
            "top": job.get("top", 15), "status": job["status"], "stage": job.get("stage"),
            "error": job.get("error"), "log": job.get("log") or [], "result": job.get("result"),
            "seconds": job.get("seconds"), "db_query_id": job.get("db_query_id"),
            "created_at": datetime.fromtimestamp(job["created_ts"], timezone.utc),
        })
        with LOCK:
            live = JOBS.get(job["job_id"])
            if live is not None:
                live["persisted"] = True
    except Exception as exc:  # noqa: BLE001
        log.warning("event=persist_failed job=%s error=%s", job.get("job_id"), exc)


# --- заглушка конвейера для нагрузочных проверок ---------------------------

def _fake_run_query(text: str, top: int, progress) -> dict:
    """WS_FAKE_QUERY=1: спит несколько секунд и отдаёт минимальный ответ.

    Нужна, чтобы проверять очередь, таймауты и дедупликацию, не расходуя
    платные токены YandexGPT.
    """
    steps = max(1, FAKE_QUERY_S)
    for i in range(steps):
        progress(f"заглушка: шаг {i + 1} из {steps}")
        time.sleep(1 if FAKE_QUERY_S else 0)
    return {
        "query": text,
        "parsed": {"area": "Финтех", "topic_ru": text, "topic_en": text, "terms_en": [text]},
        "model": "заглушка WS_FAKE_QUERY (модель не вызывалась)",
        "model_log": [],
        "stats": {"documents": 0, "sources_used": [], "candidates": 1, "included": 1,
                  "excluded": 0, "confident_75": 0, "seconds": float(FAKE_QUERY_S)},
        "trends": [{"rank": 1, "name_en": "fake signal", "name_ru": "Тестовый сигнал",
                    "probability": 0.9, "score": 6, "stage": 3, "stage_ru": "пилоты",
                    "trend": 3, "trend_ru": "растёт быстро", "predictors": [], "documents": [],
                    "features": {}, "card": {"description": "Ответ заглушки WS_FAKE_QUERY.",
                                             "advantage": "—", "case": "—",
                                             "explanation": "Проверка очереди, не результат поиска."}}][:top],
        "excluded": [],
        "feature_names_ru": {},
    }


# --- выполнение задания ----------------------------------------------------

def _run_pipeline(job_id: str) -> None:
    """Тело задания: конвейер этапа 2 или библиометрический режим v1."""
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        kind, text, params = job["kind"], job["query"], dict(job.get("params") or {})
    progress = _progress(job_id)
    try:
        if kind == "analyze":
            result = pipeline.analyze(area=text, progress=progress, **params)
        elif FAKE_QUERY:
            result = _fake_run_query(text, int(params.get("top", 15)), progress)
        else:
            rt = runtime()
            if rt["model"] is None:
                raise RuntimeError("модель этапа 1 ещё не обучена: запустите scripts/train_stage1.py")
            llm = LLM()   # свой лог вызовов на каждый запрос
            if not llm.available:
                raise RuntimeError("нет ключа Yandex AI Studio (YC_API_KEY / YC_FOLDER_ID)")
            result = stage2.run_query(text, llm, rt["sources"], rt["extractor"], rt["model"],
                                      top=int(params.get("top", 15)), progress=progress)
            try:
                result["db_query_id"] = db.persist_result(rt["db"], result)
                with LOCK:
                    if job_id in JOBS:
                        JOBS[job_id]["db_query_id"] = result["db_query_id"]
            except Exception as exc:  # noqa: BLE001 — база не должна ломать ответ
                log.warning("event=persist_result_failed job=%s error=%s", job_id, exc)
                progress(f"не удалось сохранить в базу: {exc}")
        _finish_job(job_id, "done", result=result)
    except Exception as exc:  # noqa: BLE001
        log.exception("event=job_failed job=%s", job_id)
        _finish_job(job_id, "error", error=f"{type(exc).__name__}: {exc}")


def _execute_with_timeout(job_id: str) -> None:
    """Прогон с жёстким пределом времени.

    Конвейер синхронный и прервать его нельзя, поэтому запускаем во вложенном
    потоке и ждём не дольше WS_QUERY_TIMEOUT_S. По истечении задание помечается
    ошибкой (частичной выдачи конвейер не поддерживает — пользователю остаётся
    лог пройденных шагов), воркер освобождается и берёт следующее. Если брошенный
    прогон всё-таки закончится, его результат подхватывается: задание станет
    «done», а кэши источников и LLM останутся прогретыми.
    """
    thread = threading.Thread(target=_run_pipeline, args=(job_id,), daemon=True,
                              name=f"ws-pipeline-{job_id}")
    thread.start()
    thread.join(QUERY_TIMEOUT_S)
    if not thread.is_alive():
        return
    with LOCK:
        job = JOBS.get(job_id)
        if job is None or job["status"] in ("done", "error"):
            return
        job["timed_out"] = True
        STATS["таймаутов"] += 1
        STATS["зависших"] += 1
    log.warning("event=job_timeout job=%s limit=%ss", job_id, QUERY_TIMEOUT_S)
    _finish_job(job_id, "error",
                error=f"превышено время выполнения запроса ({QUERY_TIMEOUT_S} с). "
                      "Часть источников уже попала в кэш — повторите запрос, он пройдёт быстрее.")


def _worker_loop(number: int) -> None:
    """Воркер: берёт задание из очереди и не умирает ни от какой ошибки."""
    log.info("event=worker_start worker=%s", number)
    while not STOPPING.is_set():
        with QUEUE_CV:
            while not QUEUE and not STOPPING.is_set():
                QUEUE_CV.wait(timeout=1.0)
            if STOPPING.is_set():
                break
            job_id = QUEUE.popleft()
            job = JOBS.get(job_id)
            if job is None or job["status"] != "queued":
                continue
            job["status"] = "running"
            job["stage"] = "старт"
            job["started_ts"] = time.time()
        log.info("event=job_start job=%s worker=%s query=%r", job_id, number, job.get("query"))
        try:
            _execute_with_timeout(job_id)
        except Exception:  # noqa: BLE001 — воркер обязан пережить любую ошибку
            log.exception("event=worker_error job=%s worker=%s", job_id, number)
            _finish_job(job_id, "error", error="внутренняя ошибка сервиса, попробуйте ещё раз")
    log.info("event=worker_stop worker=%s", number)


def ensure_workers() -> None:
    """Поднять пул воркеров. Идемпотентно: зовётся из lifespan и из POST /api/query."""
    with LOCK:
        alive = [t for t in WORKERS if t.is_alive()]
        WORKERS[:] = alive
        missing = QUERY_WORKERS - len(alive)
        for i in range(missing):
            t = threading.Thread(target=_worker_loop, args=(len(alive) + i + 1,),
                                 daemon=True, name=f"ws-worker-{len(alive) + i + 1}")
            WORKERS.append(t)
            t.start()


# --- ограничение частоты по IP ---------------------------------------------

def client_ip(request: Request) -> str:
    """Реальный адрес клиента: за nginx и Caddy это левый элемент X-Forwarded-For."""
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first[:64]
    real = (request.headers.get("x-real-ip") or "").strip()
    if real:
        return real[:64]
    return request.client.host if request.client else "неизвестно"


def _rate_check(ip: str) -> int | None:
    """Сколько секунд ждать, если лимит исчерпан; None — можно запускать. Под LOCK."""
    now = time.time()
    marks = RATE.setdefault(ip, deque())
    while marks and now - marks[0] > RATE_WINDOW_S:
        marks.popleft()
    if len(marks) >= RATE_PER_IP:
        return int(RATE_WINDOW_S - (now - marks[0])) + 1
    marks.append(now)
    for key in [k for k, v in RATE.items() if not v]:
        RATE.pop(key, None)
    if len(RATE) > 5000:   # две недели публичного стенда: не копим адреса бесконечно
        for key in [k for k, v in RATE.items() if not v or now - v[-1] > RATE_WINDOW_S]:
            RATE.pop(key, None)
    return None


# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_workers()
    log.info("event=startup workers=%s queue_max=%s timeout=%ss ttl=%sмин version=%s fake=%s",
             QUERY_WORKERS, QUEUE_MAX, QUERY_TIMEOUT_S, RESULT_TTL_MIN, VERSION, int(FAKE_QUERY))
    try:
        yield
    finally:
        _shutdown()


def _shutdown() -> None:
    """Остановка контейнера: досохранить всё, что успели посчитать."""
    STOPPING.set()
    with QUEUE_CV:
        QUEUE_CV.notify_all()
        pending = [dict(j, log=list(j["log"])) for j in JOBS.values()
                   if j["status"] in ("queued", "running")]
        finished = [dict(j, log=list(j["log"])) for j in JOBS.values()
                    if j["status"] == "done" and not j.get("persisted")]
    for job in finished:
        _persist_job(job)
    for job in pending:
        job["status"] = "error"
        job["error"] = "сервис был перезапущен во время выполнения запроса — повторите поиск"
        job["finished_at"] = _now().isoformat()
        _persist_job(job)
    for t in WORKERS:
        t.join(timeout=2.0)
    log.info("event=shutdown saved_done=%s saved_pending=%s", len(finished), len(pending))


app = FastAPI(title="Слабые сигналы", version="0.1", lifespan=lifespan)


@app.middleware("http")
async def access_log(request: Request, call_next):
    """Структурированный лог обращений к API поверх access-лога uvicorn."""
    t0 = time.time()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("event=request_error method=%s path=%s ip=%s",
                      request.method, request.url.path, client_ip(request))
        raise
    if request.url.path.startswith("/api/"):
        log.info("event=request method=%s path=%s status=%s ms=%d ip=%s",
                 request.method, request.url.path, response.status_code,
                 int((time.time() - t0) * 1000), client_ip(request))
    return response


class AnalyzeRequest(BaseModel):
    area: str
    end_year: int = 2025
    top: int = 15
    per_year: int = 1500
    max_candidates: int = 300
    use_cache: bool = True


class QueryRequest(BaseModel):
    text: str
    top: int = 15
    force: bool = False      # принудительно считать заново, минуя дедупликацию


def _submit(kind: str, text: str, top: int, params: dict, request: Request,
            force: bool = False) -> dict:
    """Общая точка постановки задания: проверки, дедупликация, очередь."""
    text = (text or "").strip()
    if not text:
        raise HTTPException(400, "пустой запрос: опишите направление словами")
    if len(text) > MAX_QUERY_CHARS:
        raise HTTPException(400, f"слишком длинный запрос: {len(text)} символов, "
                                 f"максимум {MAX_QUERY_CHARS}")
    ensure_workers()
    norm = _norm_query(text)
    key = _dedup_key(kind, norm, top)
    ttl = timedelta(minutes=RESULT_TTL_MIN)

    if not force and RESULT_TTL_MIN > 0:
        with LOCK:
            twin_id = INDEX.get(key)
            twin = JOBS.get(twin_id) if twin_id else None
            if twin is not None:
                fresh = twin["status"] in ("queued", "running") or (
                    twin["status"] == "done"
                    and time.time() - twin.get("created_ts", 0.0) <= ttl.total_seconds())
                if fresh:
                    STATS["повторов_из_кэша"] += 1
                    position = _queue_position(twin_id)
                    log.info("event=dedup_hit job=%s query=%r", twin_id, text)
                    return {"job_id": twin_id, "status": twin["status"], "deduplicated": True,
                            "queue_position": position,
                            "сообщение": "такой запрос уже выполняется или выполнен недавно — "
                                         "отдаём тот же результат"}
                INDEX.pop(key, None)
        if kind == "query":
            # После перезапуска памяти нет, но результат лежит в базе.
            try:
                saved = db.find_job_by_norm(db_factory(), norm, top, _now() - ttl)
            except Exception as exc:  # noqa: BLE001
                saved = None
                log.warning("event=dedup_db_failed error=%s", exc)
            if saved:
                STATS["повторов_из_кэша"] += 1
                _restore_job(saved)
                log.info("event=dedup_db_hit job=%s query=%r", saved["job_id"], text)
                return {"job_id": saved["job_id"], "status": "done", "deduplicated": True,
                        "queue_position": None,
                        "сообщение": "такой запрос уже выполнялся — отдаём сохранённый результат"}

    ip = client_ip(request)
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        if len(QUEUE) >= QUEUE_MAX:
            raise HTTPException(429, f"очередь заданий заполнена ({QUEUE_MAX}). "
                                     "Сервис считает предыдущие запросы — повторите через "
                                     "несколько минут.")
        wait = _rate_check(ip)
        if wait is not None:
            raise HTTPException(429, f"слишком много запросов с одного адреса: не больше "
                                     f"{RATE_PER_IP} за {RATE_WINDOW_S // 60} минут. "
                                     f"Повторите через {wait // 60 + 1} мин.")
        JOBS[job_id] = {
            "job_id": job_id, "kind": kind, "status": "queued", "stage": "в очереди",
            "log": [], "result": None, "error": None, "query": text, "norm": norm,
            "key": key, "top": top, "params": params, "created_ts": time.time(),
            "created_at": _now().isoformat(), "finished_at": None, "seconds": None,
            "ip": ip,
        }
        INDEX[key] = job_id
        QUEUE.append(job_id)
        position = len(QUEUE)
        QUEUE_CV.notify()
        _trim_jobs()
    log.info("event=job_queued job=%s position=%s ip=%s query=%r", job_id, position, ip, text)
    return {"job_id": job_id, "status": "queued", "deduplicated": False,
            "queue_position": position}


def _restore_job(saved: dict) -> None:
    """Поднять завершённое задание из БД обратно в память (для опроса и дедупликации)."""
    with LOCK:
        if saved["job_id"] in JOBS:
            return
        JOBS[saved["job_id"]] = {
            "job_id": saved["job_id"], "kind": "query", "status": saved.get("status", "done"),
            "stage": saved.get("stage") or "готово", "log": list(saved.get("log") or []),
            "result": saved.get("result"), "error": saved.get("error"),
            "query": saved.get("query", ""), "norm": saved.get("norm", ""),
            "key": _dedup_key("query", saved.get("norm", ""), saved.get("top", 15)),
            "top": saved.get("top", 15), "params": {"top": saved.get("top", 15)},
            "created_ts": _ts_from_iso(saved.get("created_at")), "created_at": saved.get("created_at"),
            "finished_at": saved.get("finished_at"), "seconds": saved.get("seconds"),
            "db_query_id": saved.get("db_query_id"), "persisted": True, "restored": True,
        }
        if saved.get("status") == "done":
            INDEX[JOBS[saved["job_id"]]["key"]] = saved["job_id"]
        _trim_jobs()


@app.post("/api/query")
def query(req: QueryRequest, request: Request) -> dict:
    """Этап 2: свободный запрос, ответ — ТОП-15 с источниками и причинами исключения."""
    top = max(1, min(int(req.top or 15), 50))
    return _submit("query", req.text, top, {"top": top}, request, force=bool(req.force))


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest, request: Request) -> dict:
    """Библиометрический режим v1 — через ту же очередь, чтобы не перегружать ВМ."""
    params = {"end_year": req.end_year, "per_year": req.per_year,
              "max_candidates": req.max_candidates, "top": req.top, "use_cache": req.use_cache}
    return _submit("analyze", req.area, req.top, params, request)


@app.get("/api/job/{job_id}")
def job(job_id: str) -> dict:
    with LOCK:
        j = JOBS.get(job_id)
        if j is not None:
            return _job_public(j, _queue_position(job_id))
    # В памяти нет — ищем в базе: после перезапуска ссылка на отчёт обязана работать.
    try:
        saved = db.load_job(db_factory(), job_id)
    except Exception as exc:  # noqa: BLE001
        log.warning("event=job_db_failed job=%s error=%s", job_id, exc)
        saved = None
    if not saved:
        raise HTTPException(404, "нет такой задачи: она не найдена ни в памяти, ни в базе")
    _restore_job(saved)
    with LOCK:
        return _job_public(JOBS[job_id], None)


@app.get("/api/jobs")
def jobs(limit: int = 20) -> dict:
    """Последние запросы — для списка «недавние запросы» в интерфейсе."""
    limit = max(1, min(int(limit or 20), 100))
    items: dict[str, dict] = {}
    try:
        for row in db.recent_jobs(db_factory(), limit):
            items[row["job_id"]] = {
                "job_id": row["job_id"], "query": row["query"], "status": row["status"],
                "trends": row["trends"], "seconds": row["seconds"],
                "created_at": row["created_at"], "finished_at": row["finished_at"],
                "error": row["error"],
            }
    except Exception as exc:  # noqa: BLE001
        log.warning("event=jobs_db_failed error=%s", exc)
    with LOCK:
        live = sorted(JOBS.values(), key=lambda j: j.get("created_ts", 0.0), reverse=True)
        for j in live[:limit]:
            if j.get("kind") != "query":
                continue
            items[j["job_id"]] = {
                "job_id": j["job_id"], "query": j.get("query", ""), "status": j["status"],
                "trends": len(((j.get("result") or {}).get("trends") or [])),
                "seconds": j.get("seconds"), "created_at": j.get("created_at"),
                "finished_at": j.get("finished_at"), "error": j.get("error"),
            }
    out = sorted(items.values(), key=lambda r: r.get("created_at") or "", reverse=True)
    return {"items": out[:limit]}


@app.get("/api/health")
def health() -> JSONResponse:
    """Состояние стенда: база, модель, ключ LLM, загрузка очереди, версия кода."""
    db_ok, db_error = True, None
    try:
        from sqlalchemy import text as sql_text
        with db_factory()() as s:
            s.execute(sql_text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        db_ok, db_error = False, f"{type(exc).__name__}: {exc}"

    model_file = MODEL_DIR / "stage1.joblib"
    model_loaded = _RT.get("model") is not None   # без замка: прогрев не должен блокировать health
    llm_ok = bool(os.getenv("YC_API_KEY") and os.getenv("YC_FOLDER_ID"))

    with LOCK:
        running = sum(1 for j in JOBS.values() if j["status"] == "running")
        queued = len(QUEUE)
        workers_alive = sum(1 for t in WORKERS if t.is_alive())
        counters = dict(STATS)

    ok = db_ok and model_file.exists() and llm_ok and workers_alive > 0
    body = {
        "status": "ok" if ok else "degraded",
        "версия": VERSION,
        "аптайм_с": int(time.time() - STARTED_AT),
        "база": {"доступна": db_ok, "движок": db.database_url().split("://")[0],
                 "ошибка": db_error},
        "модель": {"файл_есть": model_file.exists(), "загружена": model_loaded},
        "llm": {"ключ_есть": llm_ok, "модель": os.getenv("YC_MODEL", "yandexgpt"),
                "заглушка": FAKE_QUERY},
        "задания": {"в_работе": running, "в_очереди": queued, "воркеров": workers_alive,
                    "лимит_очереди": QUEUE_MAX, **counters},
        "настройки": {"воркеров": QUERY_WORKERS, "таймаут_с": QUERY_TIMEOUT_S,
                      "кэш_результата_мин": RESULT_TTL_MIN, "лимит_с_ip": RATE_PER_IP,
                      "окно_лимита_мин": RATE_WINDOW_S // 60,
                      "максимум_символов": MAX_QUERY_CHARS},
    }
    return JSONResponse(body, status_code=200 if ok else 503)


@app.get("/api/cached")
def cached() -> dict:
    out = []
    d = pipeline.DATA / "results"
    if d.exists():
        for f in sorted(d.glob("*.json")):
            try:
                r = json.loads(f.read_text())
                out.append({"area": r.get("area"), "end_year": r.get("end_year"),
                            "trends": len(r.get("trends", [])), "file": f.name})
            except Exception:
                continue
    return {"items": out}


@app.get("/api/result/{name}")
def result(name: str) -> dict:
    f = pipeline.DATA / "results" / name
    if not f.exists() or ".." in name:
        raise HTTPException(404, "нет такого результата")
    return json.loads(f.read_text())


@app.get("/api/methodology")
def methodology() -> dict:
    return {
        "источник_формулы": "Porter, Garner, Carley, Newman (2019), "
                            "Technological Forecasting and Social Change, 146, 628-643",
        "окно": {"базовый_период_лет": scoring.BASE_YEARS,
                 "активный_период_лет": scoring.ACTIVE_YEARS},
        "пороги_Porter": {
            "минимум_лет_присутствия": scoring.MIN_YEARS,
            "минимум_записей": scoring.MIN_RECORDS,
            "рост_активный_к_базовому": scoring.MIN_ACTIVE_BASE,
            "максимальная_доля_в_базовом_периоде": scoring.MAX_BASE_SHARE,
            "порог_EScore": scoring.ESCORE_THRESHOLD,
        },
        "формула_EScore": "EScore = 2*ActivePeriodTrend + (RecentTrend + MidToLastSlope); "
                          "каждая компонента нормирована на корень из общего числа "
                          "записей периода — поправка на рост базы данных",
        "веса_составного_индекса": scoring.WEIGHTS,
        "описание_компонент": {
            "e": "Emergence Score по Porter, перцентильный ранг среди кандидатов",
            "novelty": "первый год устойчивого упоминания (метрика названа в ТЗ)",
            "acceleration": "растёт ли темп роста, считается на долях",
            "persistence": "термин держится годами, а не однодневка",
            "diffusion": "расползание между тематическими областями",
            "technicality": "доля работ в технических доменах, а не в социальных",
            "notability": "существует ли статья в Википедии",
            "lead": "патенты, гранты, компании (в разработке)",
            "quality": "качество источников (в разработке)",
        },
    }


# ---------------------------------------------------------------------------
# Этап 2 (свободный запрос → ТОП-15) и этап 1 (классификация по названиям).
# Тяжёлые объекты создаются лениво: первый запрос прогревает коннекторы и модель.
# ---------------------------------------------------------------------------
from ws import db, stage2  # noqa: E402
from ws.llm import LLM  # noqa: E402
from ws.model import Stage1Model, MODEL_DIR  # noqa: E402
from ws.sources.registry import build_extractor  # noqa: E402

_RT: dict = {}
_RT_LOCK = threading.Lock()
_DB: dict = {}
_DB_LOCK = threading.Lock()


def db_factory():
    """Фабрика сессий отдельно от тяжёлого runtime(): /api/health не ждёт прогрева."""
    with _DB_LOCK:
        if "factory" not in _DB:
            _DB["factory"] = db.init_db()
        return _DB["factory"]


def runtime() -> dict:
    with _RT_LOCK:
        if not _RT:
            extractor = build_extractor()
            _RT["extractor"] = extractor
            _RT["sources"] = extractor.sources
            model_file = MODEL_DIR / "stage1.joblib"
            _RT["model"] = Stage1Model.load(model_file) if model_file.exists() else None
            _RT["db"] = db_factory()
        return _RT


class ClassifyRequest(BaseModel):
    names: list[str]


@app.post("/api/classify")
def classify(req: ClassifyRequest) -> dict:
    """Этап 1: для списка названий технологий — вероятность «слабый сигнал» и предикторы."""
    rt = runtime()
    if rt["model"] is None:
        raise HTTPException(503, "модель этапа 1 ещё не обучена")
    names = [n.strip() for n in req.names if n.strip()][:50]
    feats = rt["extractor"].extract_many(names, workers=4)
    out = []
    for n in names:
        p = rt["model"].predict(feats.get(n, {}))
        out.append({"name": n, **p.to_dict()})
    return {"model": "логистическая регрессия на признаках открытых источников",
            "threshold": rt["model"].threshold, "items": out}


@app.get("/api/model")
def model_info() -> dict:
    rt = runtime()
    if rt["model"] is None:
        raise HTTPException(503, "модель этапа 1 ещё не обучена")
    report = ROOT / "docs" / "model-report.md"
    return {"threshold": rt["model"].threshold,
            "coefficients": rt["model"].coefficients()[:30],
            "report_md": report.read_text() if report.exists() else ""}


@app.get("/api/sources")
def sources_info() -> dict:
    rt = runtime()
    return {"sources": [{"key": k, "name": s.name, "type": s.source_type, "trust_level": s.trust_level}
                        for k, s in rt["sources"].items()]}


INDEX_HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
WEB_DIST = ROOT / "web" / "dist"


@app.get("/v1", response_class=HTMLResponse)
def index_v1() -> HTMLResponse:
    """Библиометрический интерфейс v1 — оставлен для сравнения."""
    return HTMLResponse(INDEX_HTML)


if (WEB_DIST / "index.html").exists():
    # Собранный React-интерфейс: статика плюс SPA-fallback на index.html.
    from fastapi.staticfiles import StaticFiles  # noqa: E402

    app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")
    SPA_HTML = (WEB_DIST / "index.html").read_text(encoding="utf-8")

    @app.get("/{path:path}")
    def spa(path: str):
        f = WEB_DIST / path
        if path and f.is_file() and ".." not in path:
            import mimetypes
            from fastapi.responses import Response
            return Response(f.read_bytes(), media_type=mimetypes.guess_type(path)[0] or "application/octet-stream")
        return HTMLResponse(SPA_HTML)
else:
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        """Пока React-сборки нет — старая страница строкой (FileResponse подвисал)."""
        return HTMLResponse(INDEX_HTML)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
