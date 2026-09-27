"""Веб-сервис поиска зарождающихся технологических трендов.

Запуск:
    .venv/bin/python app.py
    открыть http://127.0.0.1:8000

Что внутри:
    GET  /                     — интерфейс
    POST /api/query            — этап 2: свободный запрос (очередь заданий)
    GET  /api/job/{id}         — статус, позиция в очереди и результат
    GET  /api/jobs             — последние запросы (для «недавних» в интерфейсе)
    GET  /api/health           — состояние сервиса для мониторинга стенда (и какие модели загружены)
    GET  /api/ready            — готовность процесса (её и проверяют healthcheck и сторож)
    POST /api/classify         — этап 1: вероятность «слабый сигнал» по списку названий
    GET  /api/model            — обе модели: файл, порог, стиль терминов, метрики, коэффициенты
    POST /api/analyze          — библиометрический режим v1 (фоновая задача)
    GET  /api/cached           — что уже посчитано
    GET  /api/methodology      — веса, пороги, формула (ТЗ требует прозрачности)

Классификатор один на оба этапа — data/model/stage1.joblib (ws.model.MODEL_CARDS):
он обучен на коротких английских терминах, которые выписывает LLM, а именно
такие названия получают и проверка организаторов (русское описание →
YandexGPT → термин), и этап 2 (имена кандидатов из документов). Вариант
expert (data/model/stage2.joblib) оставлен как альтернатива для сравнения:
WS_QUERY_MODEL=stage2 переключает на него классификацию кандидатов.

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

import ipaddress  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import mimetypes  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from collections import deque  # noqa: E402
from contextlib import asynccontextmanager, contextmanager  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from ws import hypotheses, knowledge, pipeline, scoring  # noqa: E402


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
# Предел времени на задание. 1260 с — это страховка от «ошибки по таймауту», а
# не ожидаемое время ответа: глубокий прогон (режим по умолчанию с 25.09.2026)
# в худшем случае занимает дедлайн конвейера `stage2.DEEP_PIPELINE_S` = 1000 с,
# плюс канонизация под отметкой отмены ≤ 60 с, карточки ≤ `CARD_BUDGET_S` = 90 с
# и хвост ≤ 10 с — 1160 с, запас 100 с. Ожидаемый худший случай ответа жюри
# ≈ 19,3 мин — в пределах «до 20 минут», названных организаторами.
QUERY_TIMEOUT_S = _env_int("WS_QUERY_TIMEOUT_S", 1260, 5, 7200)   # предел на задание
# Окно дедупликации — сутки. Было шесть часов, и тогда результаты ночного
# прогрева переставали отдаваться к 10:30 МСК, то есть ровно к началу рабочего
# дня жюри: область считалась заново и уже на выбранном бюджете OpenAlex
# (ревизия 2, п. 1). Сутки покрывают весь день экспертизы одним прогревом.
RESULT_TTL_MIN = _env_int("WS_RESULT_TTL_MIN", 1440, 0, 43200)
RATE_PER_IP = _env_int("WS_RATE_PER_IP", 10, 1, 1000)           # новых заданий с IP
RATE_WINDOW_S = _env_int("WS_RATE_WINDOW_MIN", 10, 1, 1440) * 60
# Отдельный, более узкий счётчик на `force`. Обычное задание чаще всего
# отдаётся дедупликацией и не стоит ничего, а `force` — это всегда холодный
# прогон: 25–39 ₽ языковых моделей, до 19,6 ₽ Яндекс.Поиска и около 1 500
# кредитов OpenAlex. Поле нужно ночному прогреву (deploy/ws-warmup.service
# шлёт `--force`), поэтому не убираем его, а даём собственный бюджет: шесть
# областей прогрева идут по одной и каждая занимает минуты, так что в окно
# WS_RATE_WINDOW_MIN их попадает две-три, а сплошной скрипт с одного адреса
# упирается в потолок после четвёртого пересчёта.
FORCE_PER_IP = _env_int("WS_FORCE_PER_IP", 4, 1, 1000)
# /api/classify мимо очереди не идёт, но каждое название — это живые
# обращения к OpenAlex (10 кредитов за поиск), arXiv, GitHub и EPO. Свой
# счётчик щедрее, чем у запросов: жюри проверяет имена из ТОП подряд.
CLASSIFY_PER_IP = _env_int("WS_CLASSIFY_PER_IP", 30, 1, 1000)
CLASSIFY_NAMES_MAX = _env_int("WS_CLASSIFY_NAMES_MAX", 10, 1, 50)
MAX_QUERY_CHARS = _env_int("WS_MAX_QUERY_CHARS", 300, 10, 4000)
# Потолок тела запроса. Самое большое, что принимает API, — строка запроса в
# MAX_QUERY_CHARS символов; всё остальное лишнее. Замер 21.09.2026: тело в
# 50 МБ Pydantic молча игнорировал, задание ставилось, а процессу это стоило
# +180 МБ RSS на ВМ с 4 ГБ. Тот же потолок стоит в deploy/Caddyfile и
# web/nginx.conf — здесь он на случай прямого обращения к :8000.
MAX_BODY_BYTES = _env_int("WS_MAX_BODY_KB", 256, 16, 8192) * 1024
FAKE_QUERY = _env_flag("WS_FAKE_QUERY")                          # заглушка для тестов очереди
# Глубокий поиск — режим по умолчанию для запроса без поля `deep` (с 25.09.2026).
# Организаторы готовы ждать до 20 минут, а на шести темах датасета глубокий
# режим давал 29 сигналов в ТОП-15 против 25 у обычного; шесть тем при этом
# лежат в базе готовыми и дорожек не занимают. Ноль возвращает прежнее
# умолчание — обычный режим; явное поле `deep` в запросе сильнее переменной.
DEEP_DEFAULT = (os.getenv("WS_DEEP_DEFAULT") or "1").strip().lower() in ("1", "true", "yes", "on")
FAKE_QUERY_S = _env_int("WS_FAKE_QUERY_SECONDS", 5, 0, 600)
JOBS_IN_MEMORY = 40                                              # хвост истории в памяти
LOG_TAIL = 200                                                   # строк лога на задание
# Сколько ещё ждать брошенный по таймауту прогон, прежде чем перестать
# придерживать ради него дорожку конвейера. Замер 21.09.2026: обрыв соединения
# с моделью на шаге карточек растягивал прогон до 7 816 с — ждать столько
# нельзя, но и бросаться следующим расчётом через секунду после таймаута тоже
# (сирота в это время держит все общие ограничители источников).
ORPHAN_GRACE_S = _env_int("WS_ORPHAN_GRACE_S", 600, 0, 7200)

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
# job_id → время старта прогона конвейера. Нужен, чтобы отличить работающий
# прогон от брошенного и не держать дорожку ради сироты вечно.
PIPELINE_STARTED: dict[str, float] = {}
_PIPELINE_LOCK = threading.Lock()
STATS = {"выполнено": 0, "ошибок": 0, "таймаутов": 0, "повторов_из_кэша": 0, "зависших": 0}


def _now() -> datetime:
    return datetime.now(timezone.utc)



def _made_with_registry(job: dict) -> bool:
    """Прогон считался со сверкой с реестром (отметки «база знаний» в выдаче)."""
    stats = ((job.get("result") or {}).get("stats") or {})
    kb = stats.get("knowledge_base") or {}
    return bool(kb.get("enabled")) and bool(kb.get("signals"))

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
        # Доля пройденного, 0…1. Считается по шагу конвейера, а не по длине
        # лога: интерфейс рисует по ней полосу и не имеет права её выдумывать.
        "progress": job.get("progress"),
        # Предел времени вышел, а прогон продолжается. Интерфейсу это значит
        # «не переставай опрашивать»: результат обычно доезжает через минуты,
        # и раньше он терялся молча (ревизия 3, § 4).
        "продолжается_в_фоне": bool(job.get("timed_out")) and _pipeline_alive(job["job_id"]),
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


# Доля прогона, пройденная к НАЧАЛУ каждого шага конвейера. Не выдумана:
# посчитана по шести холодным прогонам 20.09.2026 (медианы по шагам — разбор
# запроса 3 %, сбор документов 13 %, извлечение и фильтр 5 %, признаки и
# подтверждения 73 %, ранг 0,2 %, карточки 4 %). Ключ — начало строки прогресса,
# которую пишет конвейер; порядок здесь и есть порядок шагов.
PIPELINE_MARKS: tuple[tuple[str, float], ...] = (
    ("разбираю запрос", 0.00),
    ("область:", 0.03),
    ("собираю свежие документы", 0.04),
    ("событийный обход", 0.10),
    ("вторая волна", 0.13),
    ("собрано документов", 0.16),
    ("извлекаю названия технологий", 0.17),
    ("склеено", 0.20),
    ("без подтверждения названия", 0.21),
    ("кандидатов:", 0.22),
    ("собираю подтверждения и считаю признаки", 0.23),
    # Этот участок конвейер проходит двумя счётчиками сразу, в два потока:
    # «признаки: N/M» пишет расчёт признаков (features.py, stage2.features_within),
    # «подтверждения: N/M — …» — сбор первоисточников (stage2.ev_say). Обе строки
    # ведут по одному и тому же списку кандидатов и ведут к одной и той же
    # границе, поэтому у них одна доля начала и один участок; доля берётся по
    # тому из двух, кто ушёл дальше (она не уменьшается).
    ("признаки:", 0.23),
    ("подтверждения:", 0.23),
    ("признаки не посчитаны", 0.93),
    ("проверяю терминность названий", 0.94),
    ("снято как уточнения", 0.95),
    ("сведено имён", 0.95),
    ("позиций в топ", 0.96),
    ("пишу карточки", 0.96),
    ("кейсов без организации", 0.99),
    ("позиций без проверяемого кейса", 0.99),
    ("готово", 1.00),
)
# Внутри какого шага доля считается по счётчику «N/M» из самой строки.
# «признаки: 17/40» — это 73 % прогона, ровно тот участок, на котором полоса
# раньше замирала на 95 % и стояла там пять минут (ревизия 3, § 4).
_COUNTER_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


def _progress_fraction(msg: str, previous: float) -> float:
    """Доля прогона по строке прогресса: 0…1, никогда не уменьшается.

    Считается по шагу, а не по длине лога. Длина лога врала дважды: строк
    «признаки: N/40» набегает больше, чем шагов в списке, поэтому полоса
    упиралась в потолок на первой минуте прогона длиной в семь, а счётчик
    показывал «шаг 51» при одиннадцати шагах.
    """
    text = (msg or "").strip().lower()
    base, span = previous, 0.0
    for i, (mark, value) in enumerate(PIPELINE_MARKS):
        if text.startswith(mark):
            base = value
            # Конец участка — ближайшая метка СТРОГО правее, а не просто
            # следующая по списку. Иначе две метки с одной долей (у шага
            # признаков их две: «признаки:» и «подтверждения:») давали бы
            # первой из них нулевой участок, и счётчик «N/M» внутри самого
            # длинного шага прогона перестал бы двигать полосу вовсе.
            span = next((v - value for _, v in PIPELINE_MARKS[i + 1:] if v > value), 0.0)
            break
    else:
        return previous
    hit = _COUNTER_RE.search(text)
    if hit and span > 0:
        done, total = int(hit.group(1)), int(hit.group(2))
        if total > 0:
            base += span * max(0.0, min(1.0, done / total))
    return round(max(previous, min(1.0, base)), 4)


def _progress(job_id: str):
    """Колбэк прогресса для конвейера: пишет шаг, лог и долю в реестр заданий.

    `progress=` — необязательный именованный аргумент: если конвейер сам знает
    свою долю (доля посчитанных кандидатов, номер этапа), он передаёт её, и
    она сильнее любой оценки по тексту. Старые вызовы `say("...")` работают
    без изменений.
    """
    def say(msg: str, *, progress: float | None = None) -> None:
        with LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return
            job["stage"] = msg
            job["log"].append(msg)
            if len(job["log"]) > LOG_TAIL:
                del job["log"][: len(job["log"]) - LOG_TAIL]
            was = float(job.get("progress") or 0.0)
            if isinstance(progress, (int, float)) and not isinstance(progress, bool):
                job["progress"] = round(max(was, min(1.0, max(0.0, float(progress)))), 4)
            else:
                job["progress"] = _progress_fraction(msg, was)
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
        # Время расчёта, а не ожидания: до 23.09.2026 считалось от постановки в
        # очередь, и в архиве «время поиска» показывало очередь (аудит).
        job["seconds"] = round(time.time() - (job.get("started_ts") or job["created_ts"]), 1)
        if status == "done":
            job["stage"] = "готово"
            job["progress"] = 1.0
            STATS["выполнено"] += 1
            INDEX[job["key"]] = job_id       # поздний результат снова годится для дедупликации
        elif job.get("timed_out") and _pipeline_alive(job_id):
            # Предел времени вышел, но брошенный прогон ещё считается. Ключ
            # дедупликации не снимаем: иначе повтор той же формулировки (а жюри
            # после ошибки повторяет почти всегда) запустил бы на двух воркерах
            # ВМ второй точно такой же расчёт — вдвое дольше и вдвое дороже.
            STATS["ошибок"] += 1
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

# Абсолютный путь в тексте ошибки: /app/data/model/stage1.joblib и подобные.
# Пробел после слэша не считается, поэтому «YC_API_KEY / YC_FOLDER_ID» цел.
_ABS_PATH = re.compile(r"(?<![\w/])/(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]*")


def _safe_error(exc: BaseException) -> str:
    """Текст ошибки задания для интерфейса: класс ошибки и её сообщение без
    внутренних путей. Стенд публичный, и `FileNotFoundError:
    /app/data/...` рассказывает постороннему про устройство контейнера
    больше, чем нужно. Полная трассировка остаётся в логе (log.exception)."""
    text = _ABS_PATH.sub(lambda m: m.group(0).rsplit("/", 1)[-1] or "файл",
                         f"{type(exc).__name__}: {exc}".strip())
    return text[:600]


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
                raise RuntimeError("нет ни data/model/stage1.joblib, ни data/model/stage2.joblib: "
                                   "обучите модель scripts/train_stage1.py")
            llm = LLM()   # свой лог вызовов на каждый запрос
            if not llm.available:
                raise RuntimeError("нет ключа Yandex AI Studio (YC_API_KEY / YC_FOLDER_ID)")
            if rt["query_model_info"].get("fallback"):
                progress(f"ВНИМАНИЕ: нет {MODEL_PATHS[QUERY_MODEL_KEY].name} — кандидатов классифицирует "
                         f"{rt['query_model_info'].get('file')}, обученная на другом стиле терминов")
            # Счётчики источников и денег — только про этот запрос: при двух
            # воркерах соседний прогон иначе попадает в отчёт жюри (п. 9, 10).
            with _source_request_scope() as isolated, \
                    _openalex_cap(params.get("openalex_max")) as cap:
                if cap:
                    progress(f"потолок OpenAlex на этот запрос понижен до {cap} кредитов")
                # Цена этого запроса: обращения, кредиты и рубли по каждому
                # источнику. Считается разницей показаний до и после прогона.
                ledger = SpendLedger(rt["sources"])
                deep = bool(params.get("deep"))
                result = stage2.run_query(text, llm, rt["sources"], rt["extractor"], rt["model"],
                                          top=int(params.get("top", 15)), progress=progress,
                                          model_info=rt["query_model_info"],
                                          knowledge_base=params.get("use_knowledge_base"),
                                          deep=deep,
                                          depth=_pipeline_depth(job_id) if deep else None,
                                          hypotheses=params.get("hypotheses"))
                _attach_spend(result, ledger)
                if isinstance(result, dict) and isinstance(result.get("stats"), dict):
                    result["stats"]["счётчики_изолированы"] = bool(isolated)
                    _clean_counters(result["stats"])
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
        _finish_job(job_id, "error", error=_safe_error(exc))
    finally:
        # Дорожка конвейера освободилась. Для брошенного по таймауту прогона
        # это единственный момент, когда об этом можно сказать вслух: воркер
        # его уже не ждёт и сам не проснётся.
        with _PIPELINE_LOCK:
            PIPELINE_STARTED.pop(job_id, None)
        with QUEUE_CV:
            QUEUE_CV.notify_all()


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
    with _PIPELINE_LOCK:
        PIPELINE_STARTED[job_id] = time.time()
    thread.start()
    thread.join(QUERY_TIMEOUT_S)
    if not thread.is_alive():
        with _PIPELINE_LOCK:
            PIPELINE_STARTED.pop(job_id, None)
        return
    with LOCK:
        job = JOBS.get(job_id)
        if job is None or job["status"] in ("done", "error"):
            return
        job["timed_out"] = True
        STATS["таймаутов"] += 1
        STATS["зависших"] += 1
    log.warning("event=job_timeout job=%s limit=%ss — прогон продолжается в фоне и держит "
                "дорожку конвейера ещё до %s с", job_id, QUERY_TIMEOUT_S, ORPHAN_GRACE_S)
    _finish_job(job_id, "error",
                error=f"превышено отведённое время ({QUERY_TIMEOUT_S} с). Расчёт продолжается "
                      "в фоне и обычно заканчивается в ближайшие минуты: повторите тот же "
                      "запрос — готовый результат вернётся сразу, источники уже в кэше.")


def _worker_loop(number: int) -> None:
    """Воркер: берёт задание из очереди и не умирает ни от какой ошибки."""
    log.info("event=worker_start worker=%s", number)
    try:
        while not STOPPING.is_set():
            with QUEUE_CV:
                # Ждём и очередь, и свободную дорожку. Дорожку может занимать
                # брошенный по таймауту прогон — он не заметен в JOBS как
                # «running», но ВМ и лимиты источников занимает по-настоящему
                # (см. _live_pipelines). Смерть такого потока никто не
                # сигналит, поэтому ждём с шагом в секунду, а не бесконечно.
                while not STOPPING.is_set() and (not QUEUE or _busy_slots() >= QUERY_WORKERS):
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
    except BaseException:  # noqa: BLE001 — поток не имеет права умереть молча
        # Сюда доходит только то, что не ловится выше: например MemoryError в
        # самом цикле или SystemExit из библиотеки. Пул поднимет ensure_workers()
        # (его зовут /api/health и POST /api/query), но в логе должна остаться
        # причина, иначе «воркеров: 1» через неделю никто не объяснит.
        log.exception("event=worker_crash worker=%s", number)
        raise
    finally:
        log.info("event=worker_stop worker=%s", number)


def ensure_workers() -> dict:
    """Поднять пул воркеров. Идемпотентно: lifespan, POST /api/query, /api/health.

    Не бросает исключений: если ОС отказывается создавать поток (кончилась
    память на ВМ), это повод показать причину в /api/health, а не уронить
    запрос жюри. Возвращает состояние пула для ответа мониторинга.
    """
    started, error = 0, None
    with LOCK:
        if STOPPING.is_set():
            return {"живых": 0, "поднято": 0, "ошибка": "сервис останавливается"}
        WORKERS[:] = [t for t in WORKERS if t.is_alive()]
        for _ in range(QUERY_WORKERS - len(WORKERS)):
            number = len(WORKERS) + 1
            t = threading.Thread(target=_worker_loop, args=(number,), daemon=True,
                                 name=f"ws-worker-{number}")
            try:
                t.start()
            except RuntimeError as exc:   # can't start new thread — кончились ресурсы
                error = f"{type(exc).__name__}: {exc}"
                log.error("event=worker_start_failed number=%s error=%s", number, exc)
                break
            WORKERS.append(t)
            started += 1
        alive = sum(1 for t in WORKERS if t.is_alive())
    if started:
        log.info("event=workers_restored started=%s alive=%s", started, alive)
    return {"живых": alive, "поднято": started, "ошибка": error}


def _pipeline_alive(job_id: str) -> bool:
    """Жив ли поток, считающий это задание (имя потока задаёт _execute_with_timeout)."""
    name = f"ws-pipeline-{job_id}"
    return any(t.name == name and t.is_alive() for t in threading.enumerate())


def _live_pipelines() -> list[tuple[str, float]]:
    """Прогоны конвейера, идущие прямо сейчас: (job_id, сколько секунд идёт).

    Предел времени освобождает воркера, но не сам прогон: конвейер синхронный,
    прервать его нечем, и поток `ws-pipeline-*` продолжает работать (ревизия 1,
    п. 8). Такой сирота никуда не делся из общих очередей — он стоит в
    ограничителе GitHub, держит шаг TechCrunch, тратит кредиты OpenAlex. Если
    воркер в этот момент возьмёт следующее задание, одновременных конвейеров
    станет больше, чем воркеров, и каждый следующий вопрос жюри будет считаться
    дольше предыдущего: положительная обратная связь, «чем хуже, тем хуже».
    """
    live = {t.name[len("ws-pipeline-"):] for t in threading.enumerate()
            if t.name.startswith("ws-pipeline-") and t.is_alive()}
    now = time.time()
    with _PIPELINE_LOCK:
        for job_id in [k for k in PIPELINE_STARTED if k not in live]:
            PIPELINE_STARTED.pop(job_id, None)
        return sorted((job_id, round(now - PIPELINE_STARTED.get(job_id, now), 1))
                      for job_id in live)


def _busy_slots() -> int:
    """Сколько дорожек конвейера занято — столько новых прогонов начинать нельзя.

    Брошенный прогон занимает дорожку, но не навсегда: если он не кончился и
    за `ORPHAN_GRACE_S` после своего предела времени, ждать его дальше значит
    остановить стенд насмерть. С этого момента он дорожку не держит — в логе
    остаётся строка, а в `/api/health` он виден как «брошенный».
    """
    grace = QUERY_TIMEOUT_S + ORPHAN_GRACE_S
    return sum(1 for _, age in _live_pipelines() if age < grace)


def _pipeline_depth(job_id: str) -> float:
    """Множитель бюджетов для глубокого прогона `job_id` — адаптивная глубина.

    Ёмкость стенда задаёт общий на процесс шаг TechCrunch (0,35 с между
    обращениями): два одновременных глубоких прогона по 250 кандидатов делят
    его пополам, и на бюджетах ×2 пара упиралась в дедлайн конвейера
    (Индустриальный ИИ 23.09.2026: 1100 с, 50 кандидатов без признаков).
    Поэтому прогон, который стартует, когда другую дорожку уже занимает живой
    прогон, получает бюджет пула и кандидатов ×1 вместо `stage2.DEEP_DEPTH`
    — и оба укладываются в «до 20 минут». Дедлайн времени у него прежний.

    Считаются только чужие живые конвейеры: собственный поток `ws-pipeline-*`
    к этому моменту уже запущен и виден в `_live_pipelines`. Брошенные по
    таймауту прогоны старше `QUERY_TIMEOUT_S + ORPHAN_GRACE_S` не считаются —
    как и в `_busy_slots`. Если два прогона стартовали в одну секунду, оба
    увидят соседа и оба получат ×1 — это честнее, чем оба ×2 в дедлайн.
    Отметка о снижении попадает в `stats` ответа (`stage2.run_query`).
    """
    grace = QUERY_TIMEOUT_S + ORPHAN_GRACE_S
    others = sum(1 for other, age in _live_pipelines() if other != job_id and age < grace)
    return stage2.DEEP_DEPTH if others == 0 else 1.0


def _orphan_pipelines() -> list[dict]:
    """Брошенные по таймауту прогоны, которые всё ещё считаются, — для /api/health."""
    ages = dict(_live_pipelines())
    with LOCK:
        return [{"job_id": j["job_id"], "идёт_с": round(ages[j["job_id"]], 1),
                 "запрос": j.get("query", "")}
                for j in JOBS.values()
                if j.get("timed_out") and j["job_id"] in ages]


def _reap_lost_jobs() -> list[str]:
    """Добить задания, чей обработчик исчез.

    Штатный предел времени ставит `_execute_with_timeout`, но он живёт внутри
    воркера: если упал сам воркер, задание остаётся «в работе» навсегда.
    Дедупликация считает такое задание свежим и отдаёт его жюри на каждый
    повтор запроса — то есть один упавший поток тихо ломает целую
    формулировку. Проверка дешёвая, её делает /api/health раз в 30 секунд.
    """
    limit = QUERY_TIMEOUT_S + 60
    now = time.time()
    with LOCK:
        lost = [j["job_id"] for j in JOBS.values()
                if j["status"] == "running"
                and now - (j.get("started_ts") or j.get("created_ts") or now) > limit
                and not _pipeline_alive(j["job_id"])]
    for job_id in lost:
        log.error("event=job_lost job=%s limit=%ss", job_id, limit)
        _finish_job(job_id, "error",
                    error="задание потеряно: обработчик остановился. Повторите поиск — "
                          "источники уже в кэше, и он пройдёт быстрее.")
    return lost


# --- ограничение частоты по IP ---------------------------------------------

# Сети, изнутри которых заголовкам о чужом адресе можно верить: петля и
# частные диапазоны. В них живут Caddy стенда и nginx контейнера web; всё
# остальное — это сам посетитель, и его слову о собственном адресе цена нулевая.
_TRUSTED_NETS = tuple(ipaddress.ip_network(net) for net in (
    "127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "169.254.0.0/16", "fc00::/7", "fe80::/10",
))


def _internal_addr(value: str) -> bool:
    """Адрес из нашей же инфраструктуры (петля, docker-сеть, частная сеть)."""
    try:
        addr = ipaddress.ip_address((value or "").strip().strip("[]").split("%", 1)[0])
    except ValueError:
        return False
    return any(addr in net for net in _TRUSTED_NETS)


def client_ip(request: Request) -> str:
    """Адрес клиента, по которому считается лимит частоты.

    Заголовок X-Forwarded-For пишет не только прокси: цепочка стенда
    (клиент → Caddy → nginx контейнера web → api) дописывает свой взгляд
    СПРАВА, поэтому левый элемент — это ровно то, что прислал посетитель.
    Проверено 21.09.2026 на локальном экземпляре: при лимите 2 четыре запроса
    без заголовка давали 2×200 и 2×429, а шесть запросов с ротацией
    X-Forwarded-For — шесть успешных постановок. То есть лимит, который стережёт
    платный бюджет публичного стенда, не работал вовсе.

    Поэтому: заголовку верим только тогда, когда соединение пришло от своего
    прокси, и берём в цепочке ПРАВЫЙ внешний адрес — тот, который дописал
    ближайший наш прокси, а не тот, который клиент себе придумал. Такой разбор
    верен и когда впереди стоит Caddy с `header_up X-Forwarded-For {remote_host}`
    (см. deploy/Caddyfile), и когда интерфейс поднят одним nginx из базового
    docker-compose.yml.
    """
    peer = (request.client.host if request.client else "") or ""
    if _internal_addr(peer):
        chain = [p.strip() for p in (request.headers.get("x-forwarded-for") or "").split(",")
                 if p.strip()]
        for candidate in reversed(chain[-8:]):     # цепочка длиннее восьми — мусор
            if not _internal_addr(candidate):
                return candidate[:64]
        real = (request.headers.get("x-real-ip") or "").strip()
        if real and not _internal_addr(real):
            return real[:64]
        if chain:
            return chain[-1][:64]
    return (peer or "неизвестно")[:64]


_RATE_SWEEPS = 0        # счётчик вызовов: полную уборку делаем не на каждом


def _rate_check(ip: str, limit: int | None = None) -> int | None:
    """Сколько секунд ждать, если лимит исчерпан; None — можно запускать. Под LOCK.

    `limit` задаёт отдельный бюджет для отдельного ключа: `force` и
    /api/classify считаются своими счётчиками (ключ с приставкой), но живут в
    том же словаре — так их не приходится чистить и сбрасывать по отдельности.
    """
    global _RATE_SWEEPS
    now = time.time()
    limit = RATE_PER_IP if limit is None else limit
    marks = RATE.setdefault(ip, deque())
    while marks and now - marks[0] > RATE_WINDOW_S:
        marks.popleft()
    if len(marks) >= limit:
        return int(RATE_WINDOW_S - (now - marks[0])) + 1
    marks.append(now)
    # Уборка словаря — проход по всем адресам, и раньше он шёл под LOCK на
    # каждом запросе: при пяти тысячах посетителей это пять тысяч итераций на
    # каждую постановку задания. Чистим редко, а не всякий раз.
    _RATE_SWEEPS += 1
    if _RATE_SWEEPS % 200 == 0 or len(RATE) > 5000:
        for key in [k for k, v in RATE.items() if not v or now - v[-1] > RATE_WINDOW_S]:
            RATE.pop(key, None)
    return None


# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------

def _recover_stale_db_jobs() -> list[str]:
    """Закрыть задания, оставшиеся в базе «в работе» после жёсткой остановки.

    `_shutdown()` досохраняет незаконченные задания при штатной остановке, но
    SIGKILL (OOM-killer на ВМ 4 ГБ, `docker kill`, падение демона docker)
    штатным не бывает: finally не выполняется, и строка задания остаётся
    навсегда в состоянии «queued»/«running». Ссылка жюри на такой отчёт
    показывала бы вечный индикатор ожидания, а дедупликация считала бы
    задание свежим и отдавала бы его на каждый повтор формулировки
    (ревизия 2, п. 5).

    Ошибки базы не мешают старту: без починки сервис работает, просто в
    истории остаются подвисшие строки.
    """
    fixed: list[str] = []
    try:
        factory = db_factory()
        rows = db.recent_jobs(factory, 100)
    except Exception as exc:  # noqa: BLE001
        log.warning("event=recover_jobs_failed error=%s", exc)
        return fixed
    for row in rows:
        if row.get("status") not in ("queued", "running"):
            continue
        try:
            saved = db.load_job(factory, row["job_id"]) or dict(row)
            created = saved.get("created_at")
            if isinstance(created, str):
                try:
                    saved["created_at"] = datetime.fromisoformat(created)
                except ValueError:
                    saved["created_at"] = None
            saved["status"] = "error"
            saved["error"] = ("сервис был остановлен во время выполнения запроса "
                              "(перезапуск контейнера или нехватка памяти) — повторите поиск, "
                              "источники уже в кэше")
            saved["finished_at"] = _now()
            db.save_job(factory, saved)
            fixed.append(row["job_id"])
        except Exception as exc:  # noqa: BLE001
            log.warning("event=recover_job_failed job=%s error=%s", row.get("job_id"), exc)
    if fixed:
        log.warning("event=recovered_stale_jobs count=%s jobs=%s", len(fixed), ",".join(fixed))
    return fixed


def _in_container() -> bool:
    """Мы внутри docker: отметку кладёт сам демон при запуске контейнера."""
    return Path("/.dockerenv").exists()


def _warn_if_web_dist_missing() -> bool:
    """Сказать в лог, если рядом нет собранного интерфейса.

    `web/dist` не лежит в репозитории (он в .gitignore), поэтому на свежем
    клоне ветка «React-интерфейс» ложна, и по адресу 127.0.0.1:8000
    открывается библиометрическая страница v1 — без ТОП-15 с карточками, без
    отчёта и без страницы «Модель». Молча это делать нельзя: тот, кто поднял
    сервис по README без Docker, иначе оценит решение по интерфейсу прошлой
    версии. Падать при этом не за что: API и этап 1 работают полностью.

    В контейнере `api` сборки нет по устройству образа (`.dockerignore`
    исключает `web/`, интерфейс отдаёт отдельный контейнер `web`), поэтому там
    это не предупреждение, а справка: тревожная строка в первом же
    `docker compose logs api` жюри не нужна.
    """
    if (WEB_DIST / "index.html").exists():
        return True
    if _in_container():
        log.info("event=web_dist_missing путь=%s — штатно для контейнера api: "
                 "интерфейс собран в отдельном образе и отдаётся контейнером web", WEB_DIST)
    else:
        log.warning("event=web_dist_missing путь=%s — интерфейс не собран, по адресу :8000 "
                    "откроется запасная страница v1 без ТОП-15, отчёта и страницы «Модель». "
                    "Соберите интерфейс: cd web && npm ci && npm run build (нужен Node 22)",
                    WEB_DIST)
    return False


def _warm_runtime() -> None:
    """Прогрев коннекторов и моделей в фоне (замер 21.09.2026 — 0,5 с).

    Без него `/api/health` до первого запроса показывает «модель.загружена:
    false, порог: null, источники: {}» — а `curl /api/health` стоит первой
    командой в docs/quickstart-jury.md, и эксперт читает это как поломку.
    Прогрев идёт отдельным потоком: старт сервиса он задерживать не должен, а
    без ключей и без сети обязан не падать, а записать причину в лог.
    """
    try:
        runtime()
        log.info("event=runtime_warm models=%s sources=%s",
                 sum(1 for m in (_RT.get("models") or {}).values() if m),
                 len(_RT.get("sources") or {}))
    except Exception as exc:  # noqa: BLE001 — прогрев не имеет права уронить сервис
        log.warning("event=runtime_warm_failed error=%s: %s", type(exc).__name__, exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _recover_stale_db_jobs()
    ensure_workers()
    _warn_if_web_dist_missing()
    threading.Thread(target=_warm_runtime, name="ws-warmup", daemon=True).start()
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

from ws.security import SECURITY_HEADERS, html_policy  # noqa: E402


async def security_headers(request: Request, call_next):
    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value
    if request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    if response.headers.get("content-type", "").startswith("text/html"):
        if request.url.path == "/docs":
            from fastapi.openapi.docs import get_swagger_ui_html
            trusted = get_swagger_ui_html(openapi_url=app.openapi_url,
                                          title=app.title + " - Swagger UI").body.decode()
            policy = html_policy(trusted, documentation=True)
        elif request.url.path == "/redoc":
            from fastapi.openapi.docs import get_redoc_html
            trusted = get_redoc_html(openapi_url=app.openapi_url,
                                    title=app.title + " - ReDoc").body.decode()
            policy = html_policy(trusted, documentation=True)
        else:
            # Из файла/константы, не из динамического тела HTTP-ответа.
            trusted = (globals().get("SPA_HTML") or INDEX_HTML) if request.url.path != "/v1" else INDEX_HTML
            policy = html_policy(trusted)
        response.headers["Content-Security-Policy"] = policy
    return response


@app.middleware("http")
async def limit_body(request: Request, call_next):
    """Отказ по объявленной длине тела, не читая его.

    Проверка MAX_QUERY_CHARS стоит ПОСЛЕ разбора тела Pydantic, то есть тело
    к этому моменту уже целиком в памяти процесса; лишние поля Pydantic молча
    игнорирует, поэтому запрос с телом в десятки мегабайт раньше отвечал 200.
    Здесь смотрим только заголовок Content-Length — до чтения байтов.
    """
    if request.method in ("POST", "PUT", "PATCH"):
        declared = (request.headers.get("content-length") or "").strip()
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return JSONResponse(
                {"detail": f"слишком большое тело запроса: {int(declared)} байт, "
                           f"максимум {MAX_BODY_BYTES // 1024} КБ"},
                status_code=413)
    return await call_next(request)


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


# Внешний слой: заголовки нужны и у раннего отказа limit_body (413).
app.middleware("http")(security_headers)


class AnalyzeRequest(BaseModel):
    """Библиометрический режим v1. Границы полей заданы намеренно: эндпоинт
    публичный, а `per_year` уходит в `oa.iter_works(max_records=...)` — без
    потолка `{"area": "x", "per_year": 10000000}` означал бы пятьдесят тысяч
    страниц OpenAlex за один HTTP-запрос. Пределы те же по смыслу, что у
    /api/query, где `top` зажат в 1…50."""
    area: str
    end_year: int = Field(2025, ge=2000, le=2030)
    top: int = Field(15, ge=1, le=50)
    per_year: int = Field(1500, ge=100, le=5000)
    max_candidates: int = Field(300, ge=10, le=1000)
    use_cache: bool = True


class QueryRequest(BaseModel):
    text: str
    top: int = 15
    force: bool = False      # принудительно считать заново, минуя дедупликацию
    # Потолок кредитов OpenAlex на этот прогон. Только ПОНИЖАЕТ действующий
    # (см. _openalex_cap_value), поэтому поле безопасно на публичном
    # эндпоинте: им пользуется ночной прогрев, чтобы не съесть суточный
    # бюджет ключа перед рабочим днём жюри.
    openalex_max: int | None = None
    # Второй канал кандидатов — сверка с реестром методологов (`ws.knowledge`).
    # По умолчанию выключен (включает `WS_KNOWLEDGE_BASE=1`); `true` — режим
    # аналитика, `false`/пусто — только живой поиск, который оценивает жюри.
    use_knowledge_base: bool | None = None
    # Третий канал кандидатов — гипотезы аналитика (`ws.hypotheses`): модель
    # называет узкие технологии по теме, каждая проверяется живым поиском, без
    # документов позиции нет. По умолчанию включён (`WS_HYPOTHESES`); `false` —
    # только извлечение из документов, `true` — включить вопреки переменной.
    hypotheses: bool | None = None
    # Глубокий поиск: тот же конвейер с бюджетами побольше, до 20 минут
    # (`stage2.DEEP_*`). Результат хранится отдельно от обычного: в ключе
    # дедупликации стоит своя отметка. Поле не задано — как настроен сервис
    # (`WS_DEEP_DEFAULT`, по умолчанию глубокий); явное `false` — обычный режим.
    deep: bool | None = None


# Пометка режима в ключе дедупликации: результат «только живой поиск» и
# результат с базой знаний — разные ответы на один и тот же текст запроса.
LIVE_ONLY_MARK = " ⟨только живой поиск⟩"   # старая отметка: до 23.09 ставилась, если поле use_knowledge_base=false
KB_MARK = " ⟨сверка с реестром⟩"          # сверка с реестром включена (по умолчанию выключена с 22.09)
DEEP_MARK = " ⟨глубокий поиск⟩"      # отметка глубокого поиска в ключе дедупликации
# Гипотезы аналитика: отметка ставится только когда запрос ОТКЛОНЯЕТСЯ от
# умолчания сервиса (поле `hypotheses` против `WS_HYPOTHESES`). Сохранённые
# прогоны считались в режиме, который был умолчанием на их момент, и ключ без
# отметки остаётся ключом умолчания: смена умолчания не обесценивает базу.
HYP_ON_MARK = " ⟨с гипотезами⟩"
HYP_OFF_MARK = " ⟨без гипотез⟩"
# Результаты, сохранённые до этого момента, считались со сверкой с реестром по
# умолчанию, а в ключе отметки не несли. Для запроса без сверки они не годятся:
# жюри увидело бы пометки «база знаний» в выдаче, которую оценивает как живой
# поиск. Ключ у них тот же, поэтому отсекаем по времени создания.
LIVE_ONLY_SINCE = datetime(2026, 9, 22, 17, 0, tzinfo=timezone.utc)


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
    # Отметка сверки с реестром ставится по ФАКТИЧЕСКОМУ режиму прогона, а не
    # по тому, прислал ли клиент поле: интерфейс всегда шлёт
    # use_knowledge_base=false, а прогрев — не шлёт ничего, и до 23.09.2026
    # эти два запроса получали разные ключи — готовые глубокие прогоны шести
    # тем не доставались жюри из интерфейса и считались заново.
    kb_on = params.get("use_knowledge_base")
    if kind == "query" and (kb_on if kb_on is not None else knowledge.enabled(None)):
        norm += KB_MARK
    hyp_flag = params.get("hypotheses")
    if kind == "query" and hyp_flag is not None and bool(hyp_flag) != hypotheses.enabled(None):
        norm += HYP_ON_MARK if hyp_flag else HYP_OFF_MARK
    # Глубокий ответ на тот же вопрос — ответ лучше обычного: обычный запрос
    # берёт готовый глубокий результат, если он есть, а глубокий запрос
    # обычным не довольствуется. Так шесть тем, посчитанные глубоко до
    # экспертизы, достаются жюри без флажка и без ожидания.
    if kind == "query" and params.get("deep"):
        norm += DEEP_MARK
        norms = [norm]
    elif kind == "query":
        norms = [norm + DEEP_MARK, norm]
    else:
        norms = [norm]
    key = _dedup_key(kind, norm, top)
    ttl = timedelta(minutes=RESULT_TTL_MIN)

    if not force and RESULT_TTL_MIN > 0:
        for norm_try in norms:
            key_try = _dedup_key(kind, norm_try, top)
            with LOCK:
                twin_id = INDEX.get(key_try)
                twin = JOBS.get(twin_id) if twin_id else None
                if twin is not None:
                    # Задание после таймаута числится ошибкой, но его прогон ещё идёт:
                    # такой повтор прицепляем к нему, а не считаем заново.
                    still_running = (twin["status"] == "error" and twin.get("timed_out")
                                     and _pipeline_alive(twin_id))
                    fresh = twin["status"] in ("queued", "running") or still_running or (
                        twin["status"] == "done"
                        and time.time() - twin.get("created_ts", 0.0) <= ttl.total_seconds())
                    if fresh and kind == "query" and KB_MARK not in norm_try and _made_with_registry(twin):
                        fresh = False        # старый прогон со сверкой — не ответ на живой поиск
                    if fresh:
                        STATS["повторов_из_кэша"] += 1
                        position = _queue_position(twin_id)
                        log.info("event=dedup_hit job=%s query=%r", twin_id, text)
                        return {"job_id": twin_id, "status": twin["status"], "deduplicated": True,
                                "queue_position": position,
                                "сообщение": ("расчёт по этому запросу всё ещё идёт после "
                                              "превышения отведённого времени — откройте тот же "
                                              "отчёт через несколько минут") if still_running else
                                             "такой запрос уже выполняется или выполнен недавно — "
                                             "отдаём тот же результат"}
                    INDEX.pop(key_try, None)
            if kind == "query":
                # После перезапуска памяти нет, но результат лежит в базе.
                try:
                    since = _now() - ttl
                    if KB_MARK not in norm_try and LIVE_ONLY_SINCE > since:
                        since = LIVE_ONLY_SINCE     # до этого момента все прогоны шли со сверкой
                    saved = db.find_job_by_norm(db_factory(), norm_try, top, since)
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
        # Пересчёт мимо дедупликации стоит денег каждый раз, поэтому у него
        # свой, более узкий бюджет (см. FORCE_PER_IP). Проверяем его первым:
        # отказ не должен съедать слот общего лимита.
        if force:
            wait = _rate_check(f"пересчёт|{ip}", limit=FORCE_PER_IP)
            if wait is not None:
                raise HTTPException(429, f"слишком много пересчётов с одного адреса: не больше "
                                         f"{FORCE_PER_IP} с force=true за "
                                         f"{RATE_WINDOW_S // 60} минут — каждый считается заново "
                                         f"и расходует бюджет источников. Повторите через "
                                         f"{-(-wait // 60)} мин или снимите force.")
        wait = _rate_check(ip)
        if wait is not None:
            raise HTTPException(429, f"слишком много запросов с одного адреса: не больше "
                                     f"{RATE_PER_IP} за {RATE_WINDOW_S // 60} минут. "
                                     f"Повторите через {-(-wait // 60)} мин.")
        JOBS[job_id] = {
            "job_id": job_id, "kind": kind, "status": "queued", "stage": "в очереди",
            "log": [], "result": None, "error": None, "query": text, "norm": norm,
            "key": key, "top": top, "params": params, "created_ts": time.time(),
            "created_at": _now().isoformat(), "finished_at": None, "seconds": None,
            "ip": ip, "progress": 0.0,
        }
        INDEX[key] = job_id
        QUEUE.append(job_id)
        position = len(QUEUE)
        QUEUE_CV.notify()
        _trim_jobs()
    log.info("event=job_queued job=%s position=%s ip=%s query=%r", job_id, position, ip, text)
    # Строка задания появляется в базе в момент постановки в очередь, а не по
    # завершении: если процесс убьют посередине (OOM на ВМ 4 ГБ), ссылка жюри
    # на отчёт отдаст внятную ошибку, а не 404 «нет такой задачи» (ревизия 2,
    # п. 5). Ошибку записи _persist_job гасит сам — запрос от неё не падает.
    with LOCK:
        snapshot = dict(JOBS.get(job_id) or {})
    if snapshot:
        _persist_job(snapshot)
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
    params = {"top": top}
    if req.openalex_max is not None:
        params["openalex_max"] = int(req.openalex_max)
    if req.use_knowledge_base is not None:
        params["use_knowledge_base"] = bool(req.use_knowledge_base)
    if req.hypotheses is not None:
        params["hypotheses"] = bool(req.hypotheses)
    # Режим решается ЗДЕСЬ, а не в `_submit`: ключ дедупликации строится по
    # фактическому режиму прогона, и запрос без поля `deep` при включённом
    # умолчании обязан находить шесть сохранённых глубоких прогонов стенда
    # (их ключ несёт DEEP_MARK) так же, как запрос с явным `deep=true`.
    if req.deep if req.deep is not None else DEEP_DEFAULT:
        params["deep"] = True
    return _submit("query", req.text, top, params, request, force=bool(req.force))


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


def _job_area(job: dict) -> str | None:
    """Область запроса так, как её разобрала модель (`result.parsed.area`).

    Нужна архиву отчётов: по области видно, к какой из шести тем ТЗ относится
    прогон и какие запросы были свободными формулировками. Задание, поднятое
    из базы без результата, области не знает — тогда здесь None, а интерфейс
    ставит прочерк.
    """
    parsed = (job.get("result") or {}).get("parsed") or {}
    area = parsed.get("area")
    return area if isinstance(area, str) and area.strip() else None


@app.get("/api/jobs")
def jobs(limit: int = 20, offset: int = 0) -> dict:
    """Последние запросы — «недавние» на главной и архив отчётов.

    Потолок `limit` опущен со ста до двадцати пяти: эндпоинт публичный и без
    лимита частоты, а странице хватает одной порции (`SearchPage` просит
    восемь на каждую смену статуса). Архив листает тем же эндпоинтом:
    `offset` пропускает уже показанные строки, считая от новых к старым.
    Чтобы пропуск считался по тому же порядку, что и выдача, у базы просим
    страницу вместе с пропуском и режем список уже после сортировки.
    """
    limit = max(1, min(int(limit or 20), 25))
    offset = max(0, min(int(offset or 0), 75))
    need = limit + offset
    items: dict[str, dict] = {}
    try:
        for row in db.recent_jobs(db_factory(), need):
            items[row["job_id"]] = {
                "job_id": row["job_id"], "query": row["query"], "status": row["status"],
                "trends": row["trends"], "seconds": row["seconds"],
                "created_at": row["created_at"], "finished_at": row["finished_at"],
                "error": row["error"], "area": row.get("area"),
            }
    except Exception as exc:  # noqa: BLE001
        log.warning("event=jobs_db_failed error=%s", exc)
    with LOCK:
        live = sorted(JOBS.values(), key=lambda j: j.get("created_ts", 0.0), reverse=True)
        for j in live[:need]:
            if j.get("kind") != "query":
                continue
            items[j["job_id"]] = {
                "job_id": j["job_id"], "query": j.get("query", ""), "status": j["status"],
                "trends": len(((j.get("result") or {}).get("trends") or [])),
                "seconds": j.get("seconds"), "created_at": j.get("created_at"),
                "finished_at": j.get("finished_at"), "error": j.get("error"),
                "area": _job_area(j),
            }
    out = sorted(items.values(), key=lambda r: r.get("created_at") or "", reverse=True)
    return {"items": out[offset:offset + limit]}


# ---------------------------------------------------------------------------
# Сводка расхода по источникам
#
# Зачем. В ночь на 21.09.2026 прогоны съели весь бюджет OpenAlex — и дневной
# лимит ключа (10 000 кредитов), и предоплату в 10 $. Снаружи это стало видно
# только постфактум, по отказам источника: расхода не было видно нигде, ни в
# `/api/health`, ни в ответе на запрос. Теперь виден, и в двух окнах сразу:
#
#   * `/api/health` → «расход» — с запуска процесса: по нему оператор стенда
#     за минуту понимает, с какой скоростью уходит суточный бюджет и сколько
#     его осталось;
#   * ответ на запрос → `stats.расход` — за один запрос: цена одного вопроса
#     жюри, её можно сверить с оценкой в docs/SOURCES.md.
#
# Чем платим. Деньгами напрямую — только Яндекс.Поиск: 0,49 ₽ за обращение.
# OpenAlex — кредитами: 10 за поиск документов, 1 за ряд по годам, а
# 10 000 кредитов = $1.00 дневного лимита бесплатного ключа
# (help.openalex.org/access/example-costs). Остальные источники денег не
# стоят, но стоят репутации адреса — у Google News поэтому свой потолок
# обращений, и пропуски по нему тоже попадают в сводку.
# ---------------------------------------------------------------------------

# Курс пересчёта долларовых источников в рубли. Это НАСТРОЙКА, а не замер:
# предоплата OpenAlex покупалась картой, курс дня закупки знает только банк.
# Поставьте WS_USD_RUB=<курс>, и рублёвая строка станет точной; по умолчанию
# сводка честно помечает, что курс взят из настройки.
USD_RUB_DEFAULT = 100.0
USD_RUB = float(os.getenv("WS_USD_RUB") or USD_RUB_DEFAULT)
USD_RUB_IS_DEFAULT = not (os.getenv("WS_USD_RUB") or "").strip()

# Цена кредита OpenAlex: дневной лимит бесплатного ключа — 10 000 кредитов
# на $1.00, то есть кредит стоит $0.0001.
OPENALEX_CREDIT_USD = 1.0 / 10_000

# Чем и за что платит каждый источник — строкой, понятной без документации.
SOURCE_PRICE_RU = {
    "yandex": "0,49 ₽ за обращение (Yandex Search API v2)",
    "openalex": "кредитами: 10 за поиск документов, 1 за ряд по годам; 10 000 кредитов = $1,00",
    "arxiv": "кредитами OpenAlex: ряд препринтов идёт через его индекс",
    "gnews": "деньгами бесплатно, платим репутацией адреса — отсюда потолок обращений",
}
SOURCE_PRICE_FREE = "бесплатно"

# Остаток бюджета и цена вызова приходят в заголовках КАЖДОГО ответа OpenAlex,
# но клиент их не хранит: `OpenAlex.remaining()` спрашивает остаток отдельным
# запросом, а звать его из /api/health нельзя — эндпоинт обязан отвечать
# быстро и не тратить кредиты. Поэтому заголовки снимаются на лету хуком
# httpx (`_attach_openalex_meter`), и к моменту вопроса остаток уже известен.
OPENALEX_METER: dict = {}
_METER_LOCK = threading.Lock()


def _num(value) -> float | None:
    """Число из заголовка. Пустое, «?» и мусор — это «не сообщено», а не ноль."""
    try:
        out = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return out if out == out else None            # NaN — тоже «не сообщено»


def _note_openalex_response(response) -> None:
    """Запомнить цену вызова и остаток бюджета из заголовков ответа OpenAlex."""
    try:
        headers = response.headers
    except Exception:  # noqa: BLE001 — учёт расхода не имеет права ломать запрос
        return
    with _METER_LOCK:
        OPENALEX_METER["обращений"] = int(OPENALEX_METER.get("обращений", 0)) + 1
        cost = _num(headers.get("x-ratelimit-cost-usd"))
        if cost is not None:
            OPENALEX_METER["долларов"] = round(float(OPENALEX_METER.get("долларов", 0.0)) + cost, 6)
        for header, field in (("x-ratelimit-remaining-usd", "остаток_долларов"),
                              ("x-ratelimit-limit-usd", "лимит_долларов"),
                              ("x-ratelimit-prepaid-remaining-usd", "предоплата_долларов"),
                              ("x-ratelimit-reset", "сброс_через_с")):
            value = _num(headers.get(header))
            if value is not None:
                OPENALEX_METER[field] = value
        OPENALEX_METER["обновлено"] = time.time()


def _attach_openalex_meter(sources: dict) -> bool:
    """Повесить счётчик на httpx-клиент коннектора OpenAlex. Идемпотентно."""
    http = getattr(getattr(sources.get("openalex"), "client", None), "client", None)
    hooks = getattr(http, "event_hooks", None)
    if not isinstance(hooks, dict):
        return False
    bucket = list(hooks.get("response") or [])
    if _note_openalex_response not in bucket:
        bucket.append(_note_openalex_response)
    try:
        http.event_hooks = {"request": list(hooks.get("request") or []), "response": bucket}
    except Exception as exc:  # noqa: BLE001 — без счётчика сервис работает, просто молча
        log.warning("event=openalex_meter_failed error=%s", exc)
        return False
    return True


def _first_number(holder, names: tuple[str, ...]) -> float | None:
    """Первое заданное число среди атрибутов (или методов без аргументов).

    Нужно, чтобы сводка не зависела от того, как именно коннектор назовёт свой
    счётчик кредитов: цену вызова источник знает точнее заголовков (анонимный
    пул их отдаёт не всегда), и если счётчик появился — верим ему.
    """
    for name in names:
        value = getattr(holder, name, None)
        if callable(value):
            try:
                value = value()
            except Exception:  # noqa: BLE001
                continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _raw_spend(sources: dict) -> dict[str, dict]:
    """Показания счётчиков расхода на текущий момент, по ключам реестра.

    Реестр здоровья (`ws.sources.health`) считает обращения всех источников,
    которые в нём отмечаются. OpenAlex и Яндекс.Поиск считают себя сами —
    кредитами и рублями, а не попытками, — поэтому их показания берутся прямо
    у коннекторов.
    """
    from ws.sources import health as sources_health

    out: dict[str, dict] = {}
    for key, row in sources_health.snapshot().items():
        out[key] = {"обращений": int(row.get("обращений") or 0),
                    "пропущено_по_лимиту": int(row.get("пропущено_по_лимиту") or 0)}

    client = getattr(sources.get("openalex"), "client", None)
    if client is not None:
        with _METER_LOCK:
            meter = dict(OPENALEX_METER)
        usd = max(float(getattr(client, "cost_usd", 0.0) or 0.0),
                  float(meter.get("долларов") or 0.0))
        credits = usd / OPENALEX_CREDIT_USD
        own = _first_number(client, ("spent_credits", "credits_spent", "credits"))
        if own is None:
            own = _first_number(sys.modules.get("ws.openalex"),
                                ("spent_credits", "credits_spent"))
        if own is not None and own > credits:
            # Коннектор знает цену вызова точнее заголовков (поиск — 10
            # кредитов, ряд по годам — 1), а анонимный пул заголовок с ценой
            # отдаёт не всегда. Доллары тогда пересчитываем из кредитов,
            # иначе в сводке рядом оказались бы 398 кредитов и $0,0026.
            credits = own
            usd = max(usd, credits * OPENALEX_CREDIT_USD)
        row = out.setdefault("openalex", {"обращений": 0, "пропущено_по_лимиту": 0})
        row["обращений"] = max(int(row.get("обращений") or 0),
                               int(getattr(client, "calls", 0) or 0),
                               int(meter.get("обращений") or 0))
        row["кредитов"] = int(round(credits))
        row["долларов"] = round(usd, 4)

    yandex = sources.get("yandex")
    if yandex is not None:
        row = out.setdefault("yandex", {"обращений": 0, "пропущено_по_лимиту": 0})
        row["обращений"] = int(getattr(yandex, "requests_made", 0) or 0)
    return out


def _spend_delta(now: dict[str, dict], before: dict[str, dict]) -> dict[str, dict]:
    """Разница показаний: что израсходовано между двумя снимками.

    Счётчик источника может обнулиться прямо во время прогона: у Яндекс.Поиска
    и Google News бюджет открывается заново каждые 15 минут, а при двух
    воркерах соседний запрос зовёт `reset_budget() → unlimit()` в середине
    нашего окна и обнуляет «пропущено_по_лимиту». Тогда разница ушла бы в
    минус, и жюри прочитало бы в отчёте по своему запросу
    «пропущено_по_лимиту: -22» (ревизия 1, п. 10). В этом случае честнее взять
    текущее значение — оно уже относится к нашему окну, — и ни при каких
    обстоятельствах не отдавать наружу отрицательное число.
    """
    out: dict[str, dict] = {}
    for key, row in now.items():
        was = before.get(key) or {}
        delta = {}
        for field, value in row.items():
            old = was.get(field) or 0
            delta[field] = max(0, value - old) if value >= old else max(0, value)
        out[key] = delta
    return out


def _openalex_cap_value(asked) -> int | None:
    """Проверить потолок кредитов OpenAlex, запрошенный на один прогон.

    Правило одно и оно делает поле безопасным для публичного эндпоинта:
    потолок можно только ПОНИЗИТЬ. Ноль, отрицательное, мусор и любое
    значение не меньше действующего — это «ничего не менять». Поднять
    потолок и разорить ключ через POST /api/query нельзя.
    """
    try:
        value = int(asked)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    module = sys.modules.get("ws.openalex")
    current = getattr(module, "MAX_CREDITS", 0) if module is not None else 0
    if not isinstance(current, int) or current <= 0:
        return value          # потолок снят вовсе — просьба понизить всё равно в силе
    return value if value < current else None


@contextmanager
def _openalex_cap(asked):
    """Понизить потолок кредитов OpenAlex на время одного прогона.

    Зачем. Ночной прогрев шести областей ТЗ съедал почти весь суточный бюджет
    ключа (6 × 1 500 = 9 000 из 10 000) за полтора часа после его сброса, и
    рабочий день жюри целиком проходил на нулевом остатке (ревизия 2, п. 1).
    Прогреву столько кредитов и не нужно: его задача — сложить в кэш результат
    запроса, а результат жюри получает дедупликацией целиком, не пересчитывая.
    Поэтому `tools/stand_warmup.py` просит себе потолок поменьше
    (`--openalex-max`), а вопросы жюри идут с полным.

    Как. Счётчик и потолок OpenAlex — общие на процесс, поэтому понижение
    применяется, только когда другого прогона рядом нет: иначе соседний вопрос
    жюри считался бы по прогревочному потолку. Ночью, когда работает таймер
    прогрева, это условие выполняется всегда; днём понижение просто не
    применяется, о чём остаётся строка в логе. Значение возвращается на место
    в `finally` при любом исходе.
    """
    limit = _openalex_cap_value(asked)
    module = sys.modules.get("ws.openalex")
    if limit is None or module is None:
        yield None
        return
    if len(_live_pipelines()) > 1:
        log.info("event=openalex_cap_skipped limit=%s — рядом считается другой запрос", limit)
        yield None
        return
    was = module.MAX_CREDITS
    module.MAX_CREDITS = limit
    log.info("event=openalex_cap limit=%s was=%s", limit, was)
    try:
        yield limit
    finally:
        module.MAX_CREDITS = was


@contextmanager
def _source_request_scope():
    """Счётчики источников — про этот запрос, а не про соседний.

    Реестр здоровья (`ws.sources.health`) и сводка расхода считают разницу
    ГЛОБАЛЬНЫХ счётчиков до и после прогона. При `WS_QUERY_WORKERS=2` окно
    запроса A включает обращения и отказы запроса B, и жюри читает в отчёте по
    своему запросу чужие цифры — «Google News отвечал через раз: отказов 14 из
    40 обращений» про чужой поиск (ревизия 1, п. 9).

    Правильное место для изоляции — сам реестр: счётчики заводятся на контекст
    прогона (`contextvars`), и тогда никакой разницы снимать не надо. Мы этим
    контекстом пользуемся, если он есть, и работаем по-старому, если его ещё
    нет: разница глобальных счётчиков, но без отрицательных значений.

    Возвращает True, если изоляция настоящая, — это видно в `stats.расход.окно`
    и в тесте.
    """
    sources_health = sys.modules.get("ws.sources.health")
    if sources_health is None:
        try:
            from ws.sources import health as sources_health
        except Exception:  # noqa: BLE001 — учёт не имеет права ломать запрос
            yield False
            return
    opener = getattr(sources_health, "request_scope", None)
    if not callable(opener):
        yield False
        return
    try:
        scope = opener()
    except Exception as exc:  # noqa: BLE001
        log.warning("event=source_scope_failed error=%s", exc)
        yield False
        return
    with scope:
        yield True


def _clean_counters(stats: dict) -> None:
    """Последний заслон перед жюри: в отчёте о прогоне нет отрицательных счётчиков.

    Раздел `stats["источники"]` собирает конвейер (`ws.sources.health.Window`),
    и он тоже считает разницу глобальных счётчиков. Пока изоляция по запросу не
    везде, отрицательное «пропущено_по_лимиту» может доехать до отчёта отсюда.
    Проверка дешёвая и безусловная: отрицательных обращений не бывает.
    """
    section = stats.get("источники")
    if not isinstance(section, dict):
        return
    for row in section.values():
        if not isinstance(row, dict):
            continue
        for field in ("обращений", "отказов", "пропущено_по_лимиту",
                      "ответов_из_старого_кэша"):
            value = row.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:
                log.warning("event=negative_counter field=%s value=%s", field, value)
                row[field] = 0


def _openalex_budget(client) -> dict:
    """Остаток бюджета OpenAlex так, как его сообщил сам источник."""
    with _METER_LOCK:
        meter = dict(OPENALEX_METER)
    out: dict = {"режим": "анонимный пул" if getattr(client, "anonymous", False) else "ключ",
                 "ключ_есть": bool(getattr(client, "api_key", "")),
                 "исчерпан": bool(getattr(client, "unavailable", ""))}
    remaining = meter.get("остаток_долларов")
    if remaining is None:
        out["остаток"] = "источник не сообщил (с запуска не было ни одного ответа OpenAlex)"
        return out
    out["остаток_долларов"] = round(float(remaining), 4)
    out["остаток_кредитов"] = int(round(float(remaining) / OPENALEX_CREDIT_USD))
    if meter.get("лимит_долларов") is not None:
        out["лимит_долларов"] = round(float(meter["лимит_долларов"]), 4)
        out["лимит_кредитов"] = int(round(float(meter["лимит_долларов"]) / OPENALEX_CREDIT_USD))
    if meter.get("предоплата_долларов") is not None:
        out["предоплата_долларов"] = round(float(meter["предоплата_долларов"]), 4)
    if meter.get("сброс_через_с") is not None:
        out["сброс_через_с"] = int(meter["сброс_через_с"])
    if meter.get("обновлено"):
        out["сколько_секунд_назад"] = int(time.time() - float(meter["обновлено"]))
    return out


def _openalex_request_budget() -> dict:
    """Потолок кредитов на один пользовательский запрос и сколько его занято.

    Дневной лимит ключа защищает сутки, этот потолок — отдельный вопрос жюри:
    без него один запрос способен выбрать весь дневной бюджет (так и вышло
    в ночь на 21.09.2026). Лежит в `ws.openalex`, читается мягко — сводка
    не должна падать, если источник переименует счётчик.
    """
    module = sys.modules.get("ws.openalex")
    if module is None:
        return {}
    out = {}
    cap = getattr(module, "MAX_CREDITS", None)
    if isinstance(cap, int):
        out["на_запрос_кредитов"] = cap
    spent = _first_number(module, ("spent_credits",))
    if spent is not None:
        out["израсходовано_в_окне"] = int(spent)
    # Заповедник для рядов по годам: последние кредиты потолка может занять
    # только дешёвый вызов. Показываем его рядом с потолком, иначе выбранный
    # бюджет выглядел бы как «источник замолчал целиком», а он замолкает
    # только для широкого поиска документов — признаки досчитываются.
    reserve = getattr(module, "SERIES_RESERVE", None)
    if isinstance(reserve, int):
        out["заповедник_для_рядов"] = reserve
    return out


def _gnews_budget() -> dict:
    """Потолок обращений к новостной ленте и сколько его уже занято."""
    try:
        from ws.sources import gnews
        return {"на_запрос": int(gnews.MAX_REQUESTS),
                "израсходовано_в_окне": int(gnews.spent_requests())}
    except Exception:  # noqa: BLE001 — сводка не имеет права падать из-за источника
        return {}


def _spend_report(sources: dict, before: dict[str, dict] | None = None,
                  window: str = "с запуска процесса") -> dict:
    """Сводка расхода: обращения, кредиты, рубли и остаток бюджета по источникам."""
    try:
        from ws.sources.yandex_search import PRICE_RUB as YANDEX_RUB
    except Exception:  # noqa: BLE001
        YANDEX_RUB = 0.49

    now = _raw_spend(sources)
    flows = _spend_delta(now, before) if before is not None else now

    rows: dict[str, dict] = {}
    total = {"обращений": 0, "кредитов": 0, "рублей": 0.0, "долларов": 0.0}
    for key, flow in sorted(flows.items()):
        calls = int(flow.get("обращений") or 0)
        skipped = int(flow.get("пропущено_по_лимиту") or 0)
        if calls <= 0 and skipped <= 0 and key not in ("openalex", "yandex"):
            continue                      # источник в этом окне не работал
        src = sources.get(key)
        row: dict = {"название": getattr(src, "name", None) or key,
                     "обращений": calls,
                     "цена": SOURCE_PRICE_RU.get(key, SOURCE_PRICE_FREE)}
        if skipped:
            row["пропущено_по_лимиту"] = skipped
        rub = usd = 0.0
        credits = 0
        if key == "yandex":
            rub = round(calls * YANDEX_RUB, 2)
        elif key == "openalex":
            credits = int(flow.get("кредитов") or 0)
            usd = round(float(flow.get("долларов") or 0.0), 4)
            rub = round(usd * USD_RUB, 2)
            row["кредитов"] = credits
            row["долларов"] = usd
        row["рублей"] = rub
        if key == "openalex":
            client = getattr(sources.get("openalex"), "client", None)
            if client is not None:
                row["бюджет"] = {**_openalex_budget(client), **_openalex_request_budget()}
        elif key == "yandex" and src is not None:
            row["бюджет"] = {"на_запрос": int(getattr(src, "max_requests", 0) or 0),
                             "израсходовано_в_окне": int(getattr(src, "requests_made", 0) or 0),
                             "включён": bool(getattr(src, "enabled", False))}
        elif key == "gnews":
            budget = _gnews_budget()
            if budget:
                row["бюджет"] = budget
        rows[key] = row
        total["обращений"] += calls
        total["кредитов"] += credits
        total["рублей"] = round(total["рублей"] + rub, 2)
        total["долларов"] = round(total["долларов"] + usd, 4)

    return {
        "окно": window,
        "курс_доллара": USD_RUB,
        "курс_по_умолчанию": USD_RUB_IS_DEFAULT,
        "источники": rows,
        "итого": total,
    }


class SpendLedger:
    """Расход за один прогон: снимает показания до и считает разницу после.

    Тот же приём, что у `ws.sources.health.Window`, только считаются не отказы,
    а деньги и кредиты:

        ledger = SpendLedger(rt["sources"])     # перед прогоном
        ...                                     # прогон
        result["stats"]["расход"] = ledger.report()
    """

    def __init__(self, sources: dict) -> None:
        self.sources = sources or {}
        try:
            self._before = _raw_spend(self.sources)
        except Exception as exc:  # noqa: BLE001 — учёт не должен ломать запрос
            log.warning("event=spend_ledger_failed error=%s", exc)
            self._before = None

    def report(self) -> dict | None:
        if self._before is None:
            return None
        try:
            return _spend_report(self.sources, before=self._before, window="за этот запрос")
        except Exception as exc:  # noqa: BLE001
            log.warning("event=spend_report_failed error=%s", exc)
            return None


def _spend_warnings(report: dict) -> list[tuple[str, str]]:
    """Что в этой выдаче стоило бюджета — словами, для плашки над результатом.

    Отказ источника выдачу не роняет, и это правильно. Но выдача, собранная
    без научных рядов или на запасном бюджете, — обеднённая, и жюри обязано
    узнать об этом из ответа, а не по отсутствию строк в ТОП. Реестр здоровья
    такие случаи не ловит: источник не отказывал, у него просто кончились
    деньги.
    """
    out: list[tuple[str, str]] = []
    row = (report.get("источники") or {}).get("openalex") or {}
    budget = row.get("бюджет") or {}
    остаток = budget.get("остаток_кредитов")
    if budget.get("исчерпан"):
        out.append(("OpenAlex недоступен",
                    "OpenAlex недоступен: исчерпан бюджет — научные признаки "
                    "(публикации OpenAlex и препринты arXiv) в этой выдаче не считались"))
    elif budget.get("режим") == "анонимный пул":
        хвост = f" (осталось {остаток} кредитов)" if остаток is not None else ""
        out.append(("анонимном пуле",
                    "OpenAlex работает на анонимном пуле: бюджет ключа исчерпан, научные ряды "
                    f"считались на запасном бюджете{хвост}"))
    if row.get("пропущено_по_лимиту"):
        out.append(("кредитов на запрос",
                    f"OpenAlex: {row['пропущено_по_лимиту']} обращений пропущено — выбран "
                    f"потолок {budget.get('на_запрос_кредитов', '?')} кредитов на запрос"))
    return out


def _attach_spend(result: dict, ledger: "SpendLedger | None") -> None:
    """Дописать сводку расхода в ответ на запрос (`stats.расход`) и предупреждения."""
    if ledger is None or not isinstance(result, dict):
        return
    report = ledger.report()
    if not report:
        return
    stats = result.get("stats")
    if not isinstance(stats, dict):
        stats = {}
        result["stats"] = stats
    stats["расход"] = report
    # Плашку «Не все источники ответили» интерфейс строит по этому полю —
    # дописываем в него, а не заводим второе место для тех же новостей.
    warnings = list(stats.get("предупреждения_источников") or [])
    for метка, line in _spend_warnings(report):
        # Про отказ OpenAlex мог сказать и реестр здоровья — тогда повторять
        # его другими словами незачем: две похожие строки в плашке читаются
        # как две разные беды.
        if not any(метка in w for w in warnings):
            warnings.append(line)
    if warnings:
        stats["предупреждения_источников"] = warnings


def _sources_health() -> dict:
    """Состояние источников: кто отвечает, кто отказал и почему.

    Два разных механизма, поэтому и собираем из двух мест.

    OpenAlex знает про себя сам: клиент помечается недоступным при
    `429 Insufficient budget` (бюджет кончился) и больше в сеть не ходит. Для
    стенда это важнее, чем кажется: без OpenAlex не считаются ни публикации,
    ни препринты arXiv (ряд arXiv идёт через его индекс), и этап 2 молча
    теряет два самых сильных предиктора.

    Остальные источники отказывают иначе — не «раз и навсегда», а частью
    запросов, и раньше это было видно только в логах контейнера. Так 20.09.2026
    чуть не потерялся Google News: за час 1 130 отказов на ВМ, а снаружи стенд
    выглядел здоровым. Теперь каждый коннектор отмечает свои обращения в
    `ws.sources.health`, и его счётчики попадают сюда.

    Отказ источника намеренно НЕ переводит стенд в `degraded`: общий статус
    читает watchdog, а выдача без одного источника — обеднённая, но рабочая,
    и ронять из-за неё контейнер в перезапуск нельзя. Поэтому недоступность
    источника видна как раздел и предупреждение, а не как код 503.

    Прогрев не форсируем: пока источники не построены, раздел почти пустой —
    /api/health обязан отвечать быстро.
    """
    from ws.sources import health as sources_health

    sources = (_RT.get("sources") or {})
    client = getattr(sources.get("openalex"), "client", None)
    reason = getattr(client, "unavailable", "") if client is not None else ""

    out: dict = {"проверено": client is not None}
    if client is not None:
        degraded = getattr(client, "degraded", "")
        out["openalex"] = {"доступен": not reason, "причина": reason or None,
                           "ключ_есть": bool(getattr(client, "api_key", "")),
                           "режим": "анонимный пул" if getattr(client, "anonymous", False) else "ключ",
                           "деградация": degraded or None}

    # Счётчики живут в памяти процесса и копятся с его старта, поэтому раздел
    # показывает не «прямо сейчас», а «как источник вёл себя за жизнь стенда».
    out.update(sources_health.snapshot())

    warnings = list(sources_health.warnings())
    if reason and not any("OpenAlex недоступен" in w for w in warnings):
        warnings.insert(0, f"OpenAlex недоступен: {reason}")
    elif client is not None and getattr(client, "degraded", ""):
        # Не отказ, но и не штатная работа: жюри должно видеть, что научные
        # ряды считаются на запасном бюджете, до полуночи UTC.
        warnings.insert(0, f"OpenAlex в режиме деградации: {client.degraded}")
    if warnings:
        out["предупреждения"] = warnings
    return out


# Сводка ночного стража бюджетов: он пишет её на диск ВМ, а /srv/ws-data
# смонтирован в контейнер как /data. Путь переопределяется на случай другой
# раскладки каталогов.
WATCH_SUMMARY = Path(os.getenv("WS_WATCH_SUMMARY")
                     or (Path(os.getenv("WS_DATA_DIR") or "/data") / "budget-last.json"))
WATCH_STALE_H = 3.0      # старше — считаем, что страж молчит


def _watchdog_section() -> dict:
    """Последний вердикт стража бюджетов — там, где его увидят.

    Страж (`tools/stand_budget.py`, таймер `ws-budget`) раз в час считает
    остатки и пишет вердикты в `/srv/ws-data/budget.log`, а «тревогу» показывает
    кодом выхода 1 в `systemctl list-timers`. За две недели экспертизы в
    `list-timers` не смотрит никто: 21.09.2026 юнит был в состоянии failed с
    02:12 UTC, и узнал об этом только ревизор, зайдя по ssh (ревизия 2, п. 11).
    Поэтому вердикт едет туда, куда и так смотрят каждый день, — в `/api/health`
    и тонкой строкой в интерфейс.

    Молчание стража — тоже вердикт: сводка старше трёх часов (таймер раз в час)
    означает, что проверок нет, и это видно отдельной строкой.
    """
    out: dict = {"файл": str(WATCH_SUMMARY)}
    try:
        raw = WATCH_SUMMARY.read_text(encoding="utf-8")
        age = time.time() - WATCH_SUMMARY.stat().st_mtime
    except OSError:
        out["итог"] = "страж не отчитывался"
        out["текст"] = ("сводки стража бюджетов нет — проверьте таймер ws-budget "
                        "(systemctl list-timers 'ws-*')")
        out["тревоги"] = [out["текст"]]
        return out
    try:
        data = json.loads(raw)
    except ValueError:
        out["итог"] = "сводка стража нечитаема"
        return out
    if not isinstance(data, dict):
        out["итог"] = "сводка стража нечитаема"
        return out
    rows = [r for r in (data.get("вердикты") or []) if isinstance(r, dict)]
    out["итог"] = data.get("итог") or "нет вердикта"
    out["проверено"] = data.get("проверено")
    out["сколько_часов_назад"] = round(age / 3600, 1)
    out["вердикты"] = [{"источник": r.get("источник"), "уровень": r.get("уровень"),
                        "текст": r.get("текст")} for r in rows]
    тревоги = [r.get("текст") for r in rows if (r.get("уровень") or "") != "норма"]
    if age > WATCH_STALE_H * 3600:
        out["устарел"] = True
        тревоги.insert(0, f"страж бюджетов молчит {out['сколько_часов_назад']} ч — "
                          f"проверьте таймер ws-budget")
    if тревоги:
        out["тревоги"] = [t for t in тревоги if t]
    return out


def _db_ping() -> tuple[bool, str | None]:
    """Отвечает ли база. Один запрос SELECT 1 — им пользуются health и ready."""
    try:
        from sqlalchemy import text as sql_text
        with db_factory()() as s:
            s.execute(sql_text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


@app.get("/api/ready")
def ready() -> JSONResponse:
    """Готовность процесса: сервис отвечает, воркеры живы, база на связи.

    Заведён отдельно от /api/health намеренно. `/api/health` отдаёт 503 при
    ЛЮБОЙ деградации, в том числе когда нет ключа Yandex AI Studio, — а без
    ключей стенд и не обязан считать этап 2 (docs/quickstart-jury.md говорит
    об этом честно). На код этого ответа были завязаны healthcheck контейнера
    `api` и сторож здоровья, поэтому эксперт, поднявший стек по README без
    ключей, первым делом видел `Up (unhealthy)`, а моргнувшая база вызывала
    перезапуск контейнеров — возможно, посреди чужого запроса.

    Готовность про другое: процесс жив, пул воркеров цел, база отвечает.
    Заодно проверка лечит: поднимает недостающие потоки и закрывает задания,
    чей обработчик исчез (раньше это делал только /api/health, который
    healthcheck и дёргал каждые 30 секунд).
    """
    db_ok, db_error = _db_ping()
    pool = ensure_workers()
    lost = _reap_lost_jobs()
    with LOCK:
        queued = len(QUEUE)
    body = {
        "готов": db_ok,
        "версия": VERSION,
        "аптайм_с": int(time.time() - STARTED_AT),
        "база": {"доступна": db_ok, "ошибка": db_error},
        "воркеров": pool["живых"],
        "в_очереди": queued,
        "восстановлено_воркеров": pool["поднято"],
        "потеряно_заданий": len(lost),
        # Богатая картина (модель, источники, расход, бюджеты) — в /api/health.
        "подробности": "/api/health",
    }
    return JSONResponse(body, status_code=200 if db_ok else 503)


@app.get("/api/health")
def health() -> JSONResponse:
    """Состояние стенда: база, модель, источники, ключ LLM, очередь, версия кода."""
    db_ok, db_error = _db_ping()

    models = _models_health()                     # без замка: прогрев не должен блокировать health

    # Раньше health только докладывал о пустом пуле, и стенд оставался
    # «degraded» до первого запроса жюри (пул поднимал лишь POST /api/query).
    # Теперь проверка лечит: поднимает недостающие потоки и добивает задания,
    # чей обработчик исчез. Пустой пул после ремонта — настоящая авария.
    pool = ensure_workers()
    lost = _reap_lost_jobs()
    orphans = _orphan_pipelines()
    busy_slots = _busy_slots()
    llm_ok = bool(os.getenv("YC_API_KEY") and os.getenv("YC_FOLDER_ID"))

    with LOCK:
        running = sum(1 for j in JOBS.values() if j["status"] == "running")
        queued = len(QUEUE)
        workers_alive = pool["живых"]
        counters = dict(STATS)

    # Откат этапа 2 на stage1.joblib сервис не роняет: запросы выполняются,
    # а предупреждение видно в «модель.предупреждения».
    ok = db_ok and models["для_запросов"] is not None and llm_ok and workers_alive > 0
    body = {
        "status": "ok" if ok else "degraded",
        "версия": VERSION,
        "аптайм_с": int(time.time() - STARTED_AT),
        "база": {"доступна": db_ok, "движок": db.database_url().split("://")[0],
                 "ошибка": db_error},
        "модель": models,
        "источники": _sources_health(),
        # Сколько обращений, кредитов и рублей ушло с запуска процесса и
        # сколько бюджета осталось: по этому разделу оператор стенда каждый
        # день решает, доживёт ли ключ до конца экспертизы.
        "расход": _spend_report(_RT.get("sources") or {}),
        "llm": {"ключ_есть": llm_ok, "модель": os.getenv("YC_MODEL", "yandexgpt"),
                "заглушка": FAKE_QUERY},
        "задания": {"в_работе": running, "в_очереди": queued, "воркеров": workers_alive,
                    "лимит_очереди": QUEUE_MAX, **counters,
                    "восстановлено_воркеров": pool["поднято"],
                    "потеряно_заданий": len(lost),
                    # Прогоны, брошенные по таймауту, но всё ещё считающие: они
                    # занимают дорожку конвейера и общие ограничители источников.
                    "брошенных_прогонов": orphans,
                    "занято_дорожек": busy_slots,
                    "ошибка_пула": pool["ошибка"]},
        # Последний вердикт ночного стража бюджетов: его лог никто не читает,
        # а сюда смотрят и мы, и сторож здоровья, и интерфейс.
        "страж": _watchdog_section(),
        "настройки": {"воркеров": QUERY_WORKERS, "таймаут_с": QUERY_TIMEOUT_S,
                      "кэш_результата_мин": RESULT_TTL_MIN, "лимит_с_ip": RATE_PER_IP,
                      "окно_лимита_мин": RATE_WINDOW_S // 60,
                      "максимум_символов": MAX_QUERY_CHARS,
                      # Запрос без поля `deep` считается глубоко (WS_DEEP_DEFAULT).
                      "глубокий_по_умолчанию": DEEP_DEFAULT},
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
    # Имя разбираем ДО обращения к диску: `{name}` в пути не матчит слэши, но
    # порядок «сначала проверили, потом пошли за файлом» — единственный, о
    # котором не надо рассуждать.
    if ".." in name or "/" in name or "\\" in name:
        raise HTTPException(404, "нет такого результата")
    f = pipeline.DATA / "results" / name
    if not f.is_file():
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
from ws.model import (FINGERPRINTS, MODEL_CARDS, MODEL_DIR, NESTED_ACCURACY,  # noqa: E402
                      STAGE1_MODEL_PATH, STAGE2_MODEL_PATH, Stage1Model)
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
    """Ленивая инициализация: коннекторы, модели, сессия базы.

    Собирается в отдельный словарь и присваивается `_RT` ЦЕЛИКОМ — только
    когда все части на месте. Раньше ключи клались в `_RT` по одному, а
    страж был `if not _RT`: одна неудача посередине (Postgres ещё не
    поднялся, кончился диск) навсегда оставляла в `_RT` наполовину собранный
    словарь без `db`, и достроиться он больше не пытался — лечилось только
    перезапуском контейнера (ревизия 1, п. 11).
    """
    with _RT_LOCK:
        if _RT:
            return _RT
        rt: dict = {}
        extractor = build_extractor()
        rt["extractor"] = extractor
        rt["sources"] = extractor.sources
        # Остаток бюджета OpenAlex приходит в заголовках каждого ответа —
        # снимаем их на лету, чтобы /api/health отвечал остатком, а не
        # лишним платным запросом (см. «Сводка расхода по источникам»).
        _attach_openalex_meter(rt["sources"])
        models = {key: _load_model(key) for key in MODEL_PATHS}
        rt["models"] = models
        # Кандидатов этапа 2 классифицирует рабочая модель stage1: имена
        # кандидатов — короткие английские термины LLM, ровно тот стиль, на
        # котором она обучена. WS_QUERY_MODEL=stage2 переключает на вариант
        # expert (сравнение моделей). Нет выбранного файла — откат на второй.
        want = QUERY_MODEL_KEY
        other = "stage2" if want == "stage1" else "stage1"
        if models[want] is not None:
            rt["model"], info = models[want], dict(MODEL_CARDS[want])
        elif models[other] is not None:
            rt["model"], info = models[other], dict(MODEL_CARDS[other], fallback=True)
            log.warning("event=query_model_missing file=%s fallback=%s — кандидатов этапа 2 "
                        "классифицирует модель, обученная на другом стиле терминов",
                        MODEL_PATHS[want].name, MODEL_PATHS[other].name)
        else:
            rt["model"], info = None, {}
            log.error("event=no_models — нет ни stage1.joblib, ни stage2.joblib")
        rt["query_model_info"] = info
        rt["db"] = db_factory()
        _RT.update(rt)          # всё собралось — публикуем одним присваиванием
        return _RT


MODEL_PATHS = {"stage1": STAGE1_MODEL_PATH, "stage2": STAGE2_MODEL_PATH}
# Какая модель классифицирует кандидатов этапа 2. По умолчанию рабочая stage1;
# WS_QUERY_MODEL=stage2 включает вариант expert — им воспроизводится сравнение
# моделей из docs/notes/2026-09-17-dual-model-final.md.
QUERY_MODEL_KEY = "stage2" if os.getenv("WS_QUERY_MODEL", "stage1").strip() == "stage2" else "stage1"


def _load_model(key: str) -> Stage1Model | None:
    path = MODEL_PATHS[key]
    if not path.exists():
        if key == "stage2":
            log.warning("event=model_missing file=%s", path)
        return None
    try:
        return Stage1Model.load(path)
    except Exception as exc:  # noqa: BLE001 — битый файл не должен ронять сервис
        log.error("event=model_load_failed file=%s error=%s", path, exc)
        return None


def _model_warnings() -> list[str]:
    """Предупреждения о моделях по состоянию файлов — без загрузки и без замков."""
    out = []
    s1, s2 = STAGE1_MODEL_PATH.exists(), STAGE2_MODEL_PATH.exists()
    if not s1:
        out.append("нет data/model/stage1.joblib — рабочей модели: без неё не работают ни проверка "
                   "названий, ни классификация кандидатов этапа 2")
    if not MODEL_PATHS[QUERY_MODEL_KEY].exists():
        out.append(f"нет {MODEL_CARDS[QUERY_MODEL_KEY]['file']} (WS_QUERY_MODEL={QUERY_MODEL_KEY}): "
                   "кандидатов этапа 2 классифицирует вторая модель, обученная на другом стиле терминов")
    if not s1 and not s2:
        out.append("нет ни одной модели: этап 2 не работает")
    if QUERY_MODEL_KEY != "stage1":
        out.append("WS_QUERY_MODEL=stage2: кандидатов этапа 2 классифицирует вариант expert — "
                   "режим сравнения моделей, не рабочий по умолчанию")
    for key in MODEL_PATHS:
        if not MODEL_PATHS[key].exists():
            continue
        actual = _variant_of(key)
        expected = MODEL_CARDS[key]["variant"]
        if actual != expected:
            out.append(f"{MODEL_CARDS[key]['file']}: отпечаток не совпал с вариантом «{expected}» "
                       f"(в файле «{actual or 'неизвестный'}») — метрики в /api/model могут быть не от него")
    return out


_VARIANTS: dict = {}
_VARIANTS_LOCK = threading.Lock()


def _variant_of(key: str) -> str | None:
    """Какой вариант терминов реально лежит в файле модели.

    Сверяем отпечаток коэффициентов (Stage1Model.fingerprint) со списком
    обученных вариантов ws.model.FINGERPRINTS. Так /api/model не выдаст метрики
    inference_v3 за модель, которую ещё не заменили, и для этого не нужно
    держать рядом вторую копию joblib. Результат кэшируется по времени
    изменения файла. None — файла нет, он битый или отпечаток незнакомый.
    """
    path = MODEL_PATHS[key]
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    with _VARIANTS_LOCK:
        hit = _VARIANTS.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
    found = None
    try:
        found = FINGERPRINTS.get(Stage1Model.load(path).fingerprint())
    except Exception as exc:  # noqa: BLE001
        log.warning("event=variant_check_failed file=%s error=%s", path, exc)
    with _VARIANTS_LOCK:
        _VARIANTS[key] = (stamp, found)
    return found


def _models_health() -> dict:
    """Раздел «модель» для /api/health. Поля файл_есть/загружена — модели этапа 1
    (как раньше, их проверяет дымовой тест), по моделям — в этап1/этап2."""
    loaded = _RT.get("models") or {}
    per = {}
    for key, ru in (("stage1", "этап1"), ("stage2", "этап2")):
        m = loaded.get(key)
        per[ru] = {"файл": MODEL_CARDS[key]["file"], "файл_есть": MODEL_PATHS[key].exists(),
                   "загружена": m is not None, "порог": round(float(m.threshold), 4) if m else None,
                   "роль": MODEL_CARDS[key]["role"],
                   "вариант_терминов": _variant_of(key), "ожидаемый_вариант": MODEL_CARDS[key]["variant"]}
    if _RT.get("query_model_info") is not None:
        info = _RT["query_model_info"]
        query_key = (info.get("key") + (" (откат)" if info.get("fallback") else "")) if info else None
    elif MODEL_PATHS[QUERY_MODEL_KEY].exists():
        query_key = QUERY_MODEL_KEY
    elif STAGE1_MODEL_PATH.exists() or STAGE2_MODEL_PATH.exists():
        query_key = ("stage2" if QUERY_MODEL_KEY == "stage1" else "stage1") + " (откат)"
    else:
        query_key = None
    return {"файл_есть": STAGE1_MODEL_PATH.exists(), "загружена": loaded.get("stage1") is not None,
            **per, "для_запросов": query_key, "выбор_модели_запросов": f"WS_QUERY_MODEL={QUERY_MODEL_KEY}",
            "предупреждения": _model_warnings()}


def _metrics_summary(key: str) -> dict:
    """Метрики из отчёта обучения того варианта, который реально лежит в файле."""
    actual = _variant_of(key)
    variant = actual or MODEL_CARDS[key]["variant"]
    # Метрики каждой модели лежат рядом с ней: data/model/stage1-metrics.json и
    # stage2-metrics.json. Если отпечаток файла не совпал с ожидаемым вариантом,
    # метрики не подходят — отдаём только вариант и признак «не подтверждён».
    src = MODEL_DIR / f"{key}-metrics.json" if actual == MODEL_CARDS[key]["variant"] else None
    src = src if (src and src.exists()) else None
    out: dict = {"вариант": variant, "вариант_подтверждён": actual == MODEL_CARDS[key]["variant"],
                 "вложенная_точность": NESTED_ACCURACY.get(variant),
                 "вложенная_точность_пояснение": "порог подбирается внутри каждого внешнего фолда — "
                                                 "честная оценка; CV ниже с порогом на тех же OOF завышена"}
    if src is None:
        out["источник"] = None
        return out
    try:
        d = json.loads(src.read_text())
    except (OSError, ValueError) as exc:
        out["ошибка"] = f"{type(exc).__name__}: {exc}"
        return out

    def r(m: dict | None) -> dict | None:
        return {k: round(float(v), 3) for k, v in m.items()} if isinstance(m, dict) else None

    out.update({
        "источник": str(src.relative_to(ROOT)),
        "примеров": d.get("n"), "признаков": d.get("n_features"),
        "порог": round(float(d["threshold"]), 4) if "threshold" in d else None,
        "cv_при_пороге": r(d.get("cv_at_threshold")),
        "cv_разброс_accuracy_по_разбиениям": r(d.get("seed_accuracy")),
        "loao_среднее": r(d.get("loao_mean")),
        "loao_худшая_область_accuracy": round(float(d["loao_min_accuracy"]), 3)
        if d.get("loao_min_accuracy") is not None else None,
    })
    return out


def _model_card(key: str, coefficients: int = 15) -> dict:
    card = dict(MODEL_CARDS[key])
    m = (_RT.get("models") or {}).get(key)
    card.update({
        "файл_есть": MODEL_PATHS[key].exists(),
        "загружена": m is not None,
        "actual_variant": _variant_of(key),
        "threshold": round(float(m.threshold), 4) if m else None,
        "n_features": len(m.names) if m else None,
        "metrics": _metrics_summary(key),
        "coefficients": m.coefficients()[:coefficients] if m else [],
    })
    return card


class ClassifyRequest(BaseModel):
    names: list[str]
    # auto | описание | термин — принудительно выбрать путь получения термина.
    # stage1/stage2 приняты как прежние имена тех же путей.
    route: str = "auto"


_CYRILLIC = re.compile(r"[а-яё]", re.I)
_PREDICT: dict = {}
_PREDICT_LOCK = threading.Lock()
ROUTE_ALIASES = {"stage1": "описание", "stage2": "термин", "описание": "описание", "термин": "термин"}
CLASSIFY_RULE = ("оба пути ведут в одну модель (ту же, что классифицирует кандидатов этапа 2), путь "
                 "решает только, нужно ли сначала получить термин: кириллица, больше четырёх слов или "
                 "скобки/двоеточие/запятая — «описание», термин строит to_queries из "
                 "scripts/predict_stage1.py (словарь терминов → YandexGPT), как на проверке "
                 "организаторов; короткое английское название (до четырёх слов) — «термин», "
                 "оно идёт в признаки как есть, ровно как имена кандидатов этапа 2")

# Этап 2 имена кандидатов не переводит: они уже короткие английские термины из
# документов. Поэтому английское имя длиннее четырёх слов — единственное место,
# где два ответа сервиса на одну и ту же строку расходятся: /api/classify с
# route=auto сожмёт его YandexGPT, а в ТОП этапа 2 стоит вероятность по имени
# как есть. Правило называем вслух и даём точный способ повторить число из ТОП.
STAGE2_RULE = ("этап 2 (/api/query) оценивает имя кандидата как есть, без сжатия: это уже английский "
               "термин из документов. Поэтому у английского названия длиннее четырёх слов (или со "
               "скобками, двоеточием, запятой) route=auto даст другую вероятность, чем ТОП этапа 2, — "
               "оно пойдёт путём «описание». Чтобы получить ровно то же число, что в ТОП, отправьте "
               "это имя с route=«термин»")
STAGE2_ITEM_NOTE = ("этап 2 оценивает это имя без сжатия — чтобы воспроизвести вероятность из ТОП, "
                    "повторите запрос с route=«термин»")


def classify_route(name: str) -> str:
    """Как получить поисковый термин для названия, пришедшего от пользователя.

    Модель обучена на коротких английских терминах, поэтому русское или
    длинное описательное название сначала сжимает YandexGPT — тем же кодом и
    промптом, что и проверка организаторов («описание»). Короткое английское
    название уже является термином, как имена кандидатов этапа 2, и идёт в
    признаки без перевода («термин»).
    """
    if _CYRILLIC.search(name):
        return "описание"
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+.\-]*", name)
    if len(words) > 4 or re.search(r"[:;()\[\],]", name):
        return "описание"
    return "термин"


def _predict_module():
    """scripts/predict_stage1.py как модуль — тот же код перевода, промпт и словарь
    терминов, что у проверки организаторов: путь терминов совпадает по построению."""
    with _PREDICT_LOCK:
        if "mod" not in _PREDICT:
            import importlib.util
            spec = importlib.util.spec_from_file_location("ws_predict_stage1",
                                                          ROOT / "scripts" / "predict_stage1.py")
            mod = importlib.util.module_from_spec(spec)
            # Без регистрации в sys.modules @dataclass внутри скрипта падает
            # (dataclasses ищет модуль класса по имени).
            sys.modules[spec.name] = mod
            try:
                spec.loader.exec_module(mod)
            except Exception:
                sys.modules.pop(spec.name, None)
                raise
            _PREDICT["mod"] = mod
        return _PREDICT["mod"]


def _stage1_terms(llm, names: list[str]) -> dict[str, str]:
    """Описания → термины так же, как в scripts/predict_stage1.py без флагов:
    словарь терминов (если построен по тому же промпту) → YandexGPT пакетами.
    Пустая строка — термин получить не удалось."""
    import inspect
    mod = _predict_module()
    params = inspect.signature(mod.to_queries).parameters
    kwargs: dict = {}
    load_dictionary = getattr(mod, "load_dictionary", None)
    dict_path = getattr(mod, "DICTIONARY_PATH", None)
    if "dictionary" in params and load_dictionary and dict_path and Path(dict_path).exists():
        try:
            dictionary, meta = load_dictionary(dict_path)
            sha = getattr(mod, "prompt_sha256", None)
            system = getattr(mod, "TRANSLATE_SYSTEM", "")
            if not (meta.get("prompt_sha256") and sha and meta["prompt_sha256"] != sha(system)):
                kwargs["dictionary"] = dictionary
        except Exception as exc:  # noqa: BLE001 — без словаря переведёт YandexGPT
            log.warning("event=terms_dictionary_failed error=%s", exc)
    if "log" in params:
        kwargs["log"] = lambda msg: log.info("event=classify_terms %s", str(msg).strip())
    return mod.to_queries(llm, names, **kwargs)


@app.post("/api/classify")
def classify(req: ClassifyRequest, request: Request) -> dict:
    """Этап 1: для списка названий технологий — вероятность «слабый сигнал» и предикторы.

    Считает та же модель, что классифицирует кандидатов этапа 2 (rt["model"];
    по умолчанию рабочая data/model/stage1.joblib, WS_QUERY_MODEL меняет обе
    стороны разом). Это условие проверяемости: член жюри берёт имя из ТОП,
    отправляет сюда и должен получить то же число, а не вердикт другой модели.
    Путь (classify_route) решает только, откуда взять поисковый термин: русское
    или описательное название сжимает YandexGPT (как на проверке организаторов),
    короткое английское идёт в признаки как есть (как имена кандидатов этапа 2).
    """
    # Эндпоинт не проходит через очередь, а каждое название — это живые
    # обращения к OpenAlex (10 кредитов за поиск), arXiv, GitHub и EPO.
    # Приглашение им пользоваться стоит прямо в инструкции для жюри, поэтому
    # счётчик свой и щедрый, но он есть: без него сорок потоков uvicorn
    # выбирали суточный бюджет ключа за минуты.
    ip = client_ip(request)
    with LOCK:
        wait = _rate_check(f"классификация|{ip}", limit=CLASSIFY_PER_IP)
    if wait is not None:
        raise HTTPException(429, f"слишком много обращений к классификации с одного адреса: "
                                 f"не больше {CLASSIFY_PER_IP} за {RATE_WINDOW_S // 60} минут. "
                                 f"Повторите через {-(-wait // 60)} мин.")
    rt = runtime()
    model = rt["model"]
    if model is None:
        raise HTTPException(503, "модели этапа 1 ещё не обучены")
    info = rt.get("query_model_info") or {}
    card = MODEL_CARDS.get(info.get("key")) or MODEL_CARDS["stage1"]
    if req.route not in ("auto", *ROUTE_ALIASES):
        raise HTTPException(400, "route: auto, «описание» или «термин» (прежние имена stage1, stage2)")
    names = list(dict.fromkeys(n.strip() for n in req.names if n.strip()))[:CLASSIFY_NAMES_MAX]
    forced = ROUTE_ALIASES.get(req.route)
    routes = {n: (forced or classify_route(n)) for n in names}

    errors: dict[str, str] = {}
    terms: dict[str, str] = {}
    llm_log: list[dict] = []
    described = [n for n in names if routes[n] == "описание"]
    if described:
        llm = LLM()
        try:
            got = _stage1_terms(llm, described)
        except Exception as exc:  # noqa: BLE001
            log.warning("event=classify_translate_failed error=%s", exc)
            got = {}
            errors.update({n: f"перевод не удался: {type(exc).__name__}" for n in described})
        for n in described:
            if n in errors:
                continue
            if (got.get(n) or "").strip():
                terms[n] = got[n].strip()
            else:
                errors[n] = ("термин не получен" + ("" if llm.available else
                             ": нет ключа YandexGPT, а в словаре терминов этого названия нет")
                             + " — русское описание в поиск не отправляется")
        llm_log = [{"step": c.step, "model": c.model, "tokens_in": c.tokens_in,
                    "tokens_out": c.tokens_out, "latency_ms": c.latency_ms} for c in llm.calls]
    for n in names:
        if routes[n] == "термин":
            terms[n] = n

    todo = [n for n in names if n not in errors and n in terms]
    feats = rt["extractor"].extract_many(list(dict.fromkeys(terms[n] for n in todo)), workers=4)
    out = []
    for n in names:
        base = {"name": n, "route": routes[n], "model": card["name"], "model_file": card["file"]}
        if n in errors:
            out.append({**base, "error": errors[n]})
            continue
        p = model.predict(feats.get(terms[n], {}))
        item = {**base, "query_en": terms[n], "threshold": round(float(model.threshold), 4), **p.to_dict()}
        if not getattr(p, "assessed", True):
            item["error"] = "не проверено: источники не дали признаков для классификации"
        elif getattr(p, "data_quality", {}).get("status") == "partial":
            item["warning"] = ("часть источников недоступна: неизвестные признаки имеют нулевой вклад; "
                               "вероятность при неполных данных отдельно не валидирована")
        # Модель обучена на терминах из 1–4 слов: на длинном описательном имени
        # ряды источников разрежены, и вероятность завышена. Честно помечаем.
        if len(re.findall(r"[A-Za-z0-9][A-Za-z0-9+.\-]*", terms[n])) > 4:
            item["warning"] = ("термин длиннее обучающих (больше четырёх слов): ряды источников "
                               "разрежены, вероятность завышена")
        # Английское имя, ушедшее на сжатие, — единственное расхождение с
        # этапом 2: там такое же имя считается как есть. Говорим, как повторить.
        if routes[n] == "описание" and not _CYRILLIC.search(n):
            item["note"] = STAGE2_ITEM_NOTE
        out.append(item)
    return {"model": "логистическая регрессия на признаках открытых источников",
            "threshold": round(float(model.threshold), 4),
            "routing_rule": CLASSIFY_RULE,
            "stage2_rule": STAGE2_RULE,
            "models": {card["key"]: {"name": card["name"], "file": card["file"],
                                     "threshold": round(float(model.threshold), 4),
                                     "used_for_query": True, "fallback": bool(info.get("fallback"))}},
            "model_log": llm_log,
            "items": out}


@app.get("/api/model")
def model_info() -> dict:
    """Рабочая модель и альтернатива. Поля верхнего уровня (threshold,
    coefficients, report_md) — рабочая модель stage1, как раньше: их показывает
    страница «Модель» интерфейса. models — паспорта обеих моделей (роль,
    вариант, порог, метрики, команда обучения), query_model — чем
    классифицируются кандидаты /api/query."""
    rt = runtime()
    models = rt["models"]
    if models["stage1"] is None and models["stage2"] is None:
        raise HTTPException(503, "модели этапа 1 ещё не обучены")
    main = models["stage1"] or models["stage2"]
    report = ROOT / "docs" / "model-report.md"
    info = rt.get("query_model_info") or {}
    return {"threshold": main.threshold,
            "coefficients": main.coefficients()[:30],
            "report_md": report.read_text() if report.exists() else "",
            "query_model": (info.get("key") + (" (откат)" if info.get("fallback") else "")) if info else None,
            "classify_rule": CLASSIFY_RULE,
            "stage2_rule": STAGE2_RULE,
            "warnings": _model_warnings(),
            "models": {key: _model_card(key) for key in MODEL_PATHS}}


@app.get("/api/sources")
def sources_info() -> dict:
    rt = runtime()
    return {"sources": [{"key": k, "name": s.name, "type": s.source_type, "trust_level": s.trust_level}
                        for k, s in rt["sources"].items()]}


INDEX_HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
WEB_DIST = ROOT / "web" / "dist"


def _dist_file(path: str) -> Path | None:
    """Файл собранного интерфейса по пути из запроса — или None.

    `pathlib` склеивает пути так, что абсолютный справа ПОБЕЖДАЕТ левый:
    `Path("/app/web/dist") / "/etc/passwd"` — это `/etc/passwd`, и прежняя
    проверка «в пути нет ..» этого не ловила. Воспроизведено 21.09.2026:
    `GET //etc/passwd` отдавал 200 и содержимое файла. В образе `api` каталога
    web/dist нет, поэтому на стенде маршрут не регистрировался вовсе, но он
    живёт везде, где app.py поднимают поверх собранного интерфейса — то есть
    ровно на пути «локальный запуск без Docker» из README.

    Поэтому путь разрешаем целиком (`resolve` заодно разворачивает симлинки
    наружу) и требуем, чтобы он остался внутри web/dist.
    """
    rel = (path or "").lstrip("/")
    if not rel:
        return None
    try:
        root = WEB_DIST.resolve(strict=True)
        f = (root / rel).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if not f.is_relative_to(root) or not f.is_file():
        return None
    return f


@app.get("/v1", response_class=HTMLResponse)
def index_v1() -> HTMLResponse:
    """Библиометрический интерфейс v1 — оставлен для сравнения."""
    return HTMLResponse(INDEX_HTML)


if (WEB_DIST / "index.html").exists():
    # Собранный React-интерфейс: статика плюс SPA-fallback на index.html.
    from fastapi.responses import Response  # noqa: E402
    from fastapi.staticfiles import StaticFiles  # noqa: E402

    app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")
    SPA_HTML = (WEB_DIST / "index.html").read_text(encoding="utf-8")

    @app.get("/{path:path}")
    def spa(path: str):
        # Опечатка в адресе метода не должна отдавать 200 и страницу
        # интерфейса: эксперт, проверяющий API курлом, обязан увидеть ошибку.
        if (path or "").lstrip("/").startswith("api/"):
            raise HTTPException(404, "нет такого метода API — список в docs/api.md")
        f = _dist_file(path)
        if f is not None:
            return Response(f.read_bytes(),
                            media_type=mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        return HTMLResponse(SPA_HTML)
else:
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        """Пока React-сборки нет — старая страница строкой (FileResponse подвисал)."""
        return HTMLResponse(INDEX_HTML)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
