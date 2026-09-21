"""Надёжность стенда под самостоятельной работой жюри: очередь, дедупликация,
лимит по адресу, предел времени, самолечение пула воркеров.

Тесты не ходят в сеть и не поднимают HTTP-сервер: эндпоинты зовутся функциями
(TestClient ходит через httpx, а он закрыт запретом сети в conftest), конвейер
подменён встроенной заглушкой `WS_FAKE_QUERY`, база отключена заглушками.
Поэтому здесь проверяется ровно поведение сервиса под нагрузкой, а не работа
источников.
"""

from __future__ import annotations

import importlib.util
import re
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]


# --- окружение ------------------------------------------------------------

class FakeRequest:
    """Минимальный Request: из него берётся только адрес клиента."""

    def __init__(self, ip: str = "203.0.113.5") -> None:
        self.headers = {"x-forwarded-for": ip}
        self.client = types.SimpleNamespace(host=ip)


def _stop_workers(appmod) -> None:
    appmod.STOPPING.set()
    with appmod.QUEUE_CV:
        appmod.QUEUE_CV.notify_all()
    for t in list(appmod.WORKERS):
        t.join(timeout=3.0)
    appmod.WORKERS.clear()
    appmod.STOPPING.clear()


@pytest.fixture
def api(monkeypatch):
    """Чистый сервис с заглушкой конвейера и без базы.

    Реестр заданий, очередь и счётчики — модульные переменные `app`, поэтому
    их обязан чистить каждый тест: иначе воркер прошлого теста заберёт задание
    следующего.
    """
    import app as appmod

    _stop_workers(appmod)
    appmod.JOBS.clear()
    appmod.QUEUE.clear()
    appmod.INDEX.clear()
    appmod.RATE.clear()
    for key in appmod.STATS:
        appmod.STATS[key] = 0

    monkeypatch.setattr(appmod, "FAKE_QUERY", True)
    monkeypatch.setattr(appmod, "FAKE_QUERY_S", 0)
    monkeypatch.setattr(appmod, "_persist_job", lambda job: None)
    monkeypatch.setattr(appmod.db, "find_job_by_norm", lambda *a, **k: None)
    monkeypatch.setattr(appmod.db, "load_job", lambda *a, **k: None)
    yield appmod
    _stop_workers(appmod)


def submit(appmod, text: str, ip: str = "203.0.113.5", force: bool = False, top: int = 15):
    return appmod.query(appmod.QueryRequest(text=text, top=top, force=force), FakeRequest(ip))


def wait_done(appmod, job_id: str, limit: float = 10.0) -> dict:
    deadline = time.time() + limit
    while time.time() < deadline:
        job = appmod.job(job_id)
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"задание {job_id} не закончилось за {limit} с")


# --- очередь и позиция в ней ---------------------------------------------

def test_задание_проходит_очередь_и_отдаёт_результат(api):
    started = submit(api, "перспективные решения в финтехе")
    assert started["status"] == "queued" and started["queue_position"] == 1
    job = wait_done(api, started["job_id"])
    assert job["status"] == "done", job["error"]
    assert job["result"]["trends"], "заглушка обязана вернуть хотя бы один сигнал"
    assert api.STATS["выполнено"] == 1


def test_очередь_показывает_позицию_каждому_ожидающему(api, monkeypatch):
    """Пять экспертов сразу: те, кому не хватило воркера, видят свой номер."""
    monkeypatch.setattr(api, "ensure_workers", lambda: {"живых": 0, "поднято": 0, "ошибка": None})
    ids = [submit(api, f"направление номер {i}", ip=f"198.51.100.{i}") for i in range(1, 6)]
    assert [r["queue_position"] for r in ids] == [1, 2, 3, 4, 5]
    # Позицию видно и при опросе задания — интерфейс печатает «в очереди: N-й».
    third = api.job(ids[2]["job_id"])
    assert third["status"] == "queued" and third["queue_position"] == 3
    assert third["queue_size"] == 5


def test_переполнение_очереди_отвечает_429_по_русски(api, monkeypatch):
    monkeypatch.setattr(api, "ensure_workers", lambda: {"живых": 0, "поднято": 0, "ошибка": None})
    monkeypatch.setattr(api, "QUEUE_MAX", 3)
    for i in range(3):
        assert submit(api, f"направление {i}", ip=f"198.51.100.{i + 1}")["status"] == "queued"
    with pytest.raises(HTTPException) as exc:
        submit(api, "направление сверх лимита", ip="198.51.100.200")
    assert exc.value.status_code == 429
    assert "очередь заданий заполнена (3)" in exc.value.detail
    assert "повторите" in exc.value.detail.lower()
    # Сервис остался жив: очередь не испорчена, счётчики целы.
    assert len(api.QUEUE) == 3 and api.STATS["ошибок"] == 0


# --- дедупликация ---------------------------------------------------------

def test_повтор_запроса_отдаёт_то_же_задание(api):
    first = submit(api, "перспективные технологии в робототехнике")
    second = submit(api, "  Перспективные ТЕХНОЛОГИИ в робототехнике.  ")
    assert second["job_id"] == first["job_id"] and second["deduplicated"]
    assert "тот же результат" in second["сообщение"]
    assert api.STATS["повторов_из_кэша"] == 1
    wait_done(api, first["job_id"])
    # Готовый результат тоже переиспользуется, пока не истёк WS_RESULT_TTL_MIN.
    third = submit(api, "перспективные технологии в робототехнике")
    assert third["job_id"] == first["job_id"] and third["deduplicated"]


def test_force_считает_заново(api):
    first = submit(api, "индустриальный искусственный интеллект")
    wait_done(api, first["job_id"])
    forced = submit(api, "индустриальный искусственный интеллект", force=True)
    assert forced["job_id"] != first["job_id"] and not forced["deduplicated"]


def test_повтор_не_тратит_лимит_адреса(api, monkeypatch):
    """Жюри вводит одну формулировку несколько раз — это не должно их блокировать."""
    monkeypatch.setattr(api, "RATE_PER_IP", 2)
    text = "защита систем искусственного интеллекта от атак"
    ids = {submit(api, text, ip="198.51.100.10")["job_id"] for _ in range(6)}
    assert len(ids) == 1, "повторы создали новые задания"
    assert len(api.RATE.get("198.51.100.10", [])) == 1, "повтор съел лимит адреса"


# --- лимит по адресу ------------------------------------------------------

def test_лимит_адреса_округляет_ожидание_вверх(api, monkeypatch):
    monkeypatch.setattr(api, "RATE_PER_IP", 2)
    monkeypatch.setattr(api, "RATE_WINDOW_S", 600)
    for i in range(2):
        submit(api, f"разные слова {i}", ip="198.51.100.20")
    with pytest.raises(HTTPException) as exc:
        submit(api, "ещё одно направление", ip="198.51.100.20")
    assert exc.value.status_code == 429
    assert "не больше 2 за 10 минут" in exc.value.detail
    # Окно 10 минут — значит и ждать 10, а не 11: иначе текст противоречит сам себе.
    assert "Повторите через 10 мин." in exc.value.detail


def test_лимит_адреса_не_задевает_соседа(api, monkeypatch):
    monkeypatch.setattr(api, "RATE_PER_IP", 1)
    submit(api, "первое направление", ip="198.51.100.30")
    with pytest.raises(HTTPException):
        submit(api, "второе направление", ip="198.51.100.30")
    assert submit(api, "третье направление", ip="198.51.100.31")["status"] == "queued"


# --- предел времени -------------------------------------------------------

def test_превышение_времени_освобождает_воркера(api, monkeypatch):
    """Долгое задание помечается ошибкой, а поздний результат всё равно подхватывается."""
    monkeypatch.setattr(api, "QUERY_TIMEOUT_S", 1)

    def slow(job_id: str) -> None:
        time.sleep(2.0)
        api._finish_job(job_id, "done", result={"trends": [], "stats": {}})

    monkeypatch.setattr(api, "_run_pipeline", slow)
    started = submit(api, "заведомо долгое направление")
    job = wait_done(api, started["job_id"], limit=8.0)
    assert job["status"] == "error" and "превышено отведённое время (1 с)" in job["error"]
    # Текст обязан объяснить, что расчёт не выброшен, а продолжается.
    assert "продолжается" in job["error"] and "повторите" in job["error"].lower()
    assert api.STATS["таймаутов"] == 1 and api.STATS["зависших"] == 1
    # Следующее задание берётся сразу же: воркер не остался занят брошенным прогоном.
    time.sleep(2.0)
    assert api.STATS["зависших"] == 0, "поздний результат не был подхвачен"
    assert api.job(started["job_id"])["status"] == "done"


def test_повтор_после_таймаута_не_запускает_второй_расчёт(api, monkeypatch):
    """Жюри после ошибки по времени повторяет запрос почти всегда.

    Пока брошенный прогон ещё считается, повтор обязан прицепиться к нему:
    иначе на двух воркерах ВМ окажутся два одинаковых тяжёлых конвейера.
    """
    monkeypatch.setattr(api, "QUERY_TIMEOUT_S", 1)
    runs = []

    def slow(job_id: str) -> None:
        runs.append(job_id)
        time.sleep(2.5)
        api._finish_job(job_id, "done", result={"trends": [], "stats": {}})

    monkeypatch.setattr(api, "_run_pipeline", slow)
    first = submit(api, "перспективные решения в финтехе")
    timed_out = wait_done(api, first["job_id"], limit=8.0)
    assert timed_out["status"] == "error"

    again = submit(api, "перспективные решения в финтехе")
    assert again["job_id"] == first["job_id"] and again["deduplicated"]
    assert "всё ещё идёт" in again["сообщение"]
    assert len(runs) == 1, f"запущено конвейеров: {len(runs)} — повтор посчитал заново"

    # Когда брошенный прогон дойдёт до конца, тот же запрос отдаёт готовый результат.
    time.sleep(2.5)
    assert api.job(first["job_id"])["status"] == "done"
    third = submit(api, "перспективные решения в финтехе")
    assert third["job_id"] == first["job_id"] and len(runs) == 1


def test_повтор_после_обычной_ошибки_считает_заново(api, monkeypatch):
    """Неудачу переиспользовать нельзя: сорвавшийся прогон не должен залипнуть в кэше."""
    runs = []

    def broken(job_id: str) -> None:
        # Рабочий _run_pipeline сам ловит исключение и помечает задание ошибкой.
        runs.append(job_id)
        api._finish_job(job_id, "error", error="RuntimeError: источник недоступен")

    monkeypatch.setattr(api, "_run_pipeline", broken)
    first = submit(api, "защита систем искусственного интеллекта от атак")
    assert wait_done(api, first["job_id"])["status"] == "error"
    second = submit(api, "защита систем искусственного интеллекта от атак")
    assert second["job_id"] != first["job_id"] and not second["deduplicated"]
    wait_done(api, second["job_id"])
    assert len(runs) == 2


# --- самолечение пула воркеров -------------------------------------------

def test_health_поднимает_пустой_пул(api):
    """Главная дыра: пул поднимал только POST /api/query, а health молча ставил degraded."""
    _stop_workers(api)
    assert not api.WORKERS
    body = api.health()
    jobs = _json(body)["задания"]
    assert jobs["воркеров"] == api.QUERY_WORKERS
    assert jobs["восстановлено_воркеров"] == api.QUERY_WORKERS
    assert jobs["ошибка_пула"] is None
    # Второй вызов ничего не поднимает: проверка идемпотентна.
    assert _json(api.health())["задания"]["восстановлено_воркеров"] == 0


def test_health_не_поднимает_пул_при_остановке(api):
    """На выключении сервиса воркеры воскресать не должны — иначе compose не остановит контейнер."""
    _stop_workers(api)
    api.STOPPING.set()
    try:
        pool = api.ensure_workers()
    finally:
        api.STOPPING.clear()
    assert pool == {"живых": 0, "поднято": 0, "ошибка": "сервис останавливается"}
    assert not api.WORKERS


def test_пул_переживает_отказ_создания_потока(api, monkeypatch):
    """Кончились ресурсы ВМ — health обязан объяснить причину, а не упасть."""
    _stop_workers(api)

    def refuse(self):                      # noqa: ANN001 — подменяем Thread.start
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    pool = api.ensure_workers()
    assert pool["живых"] == 0 and pool["поднято"] == 0
    assert "can't start new thread" in pool["ошибка"]


def test_потерянное_задание_добивается(api, monkeypatch):
    """Если воркер умер, задание не должно висеть «в работе» и блокировать формулировку."""
    monkeypatch.setattr(api, "ensure_workers", lambda: {"живых": 0, "поднято": 0, "ошибка": None})
    text = "направление с потерянным обработчиком"
    started = submit(api, text)
    job_id = started["job_id"]
    with api.LOCK:
        api.QUEUE.clear()
        api.JOBS[job_id]["status"] = "running"
        api.JOBS[job_id]["started_ts"] = time.time() - (api.QUERY_TIMEOUT_S + 120)
    assert api._reap_lost_jobs() == [job_id]
    assert api.job(job_id)["status"] == "error"
    assert "Повторите поиск" in api.job(job_id)["error"]
    # Дедупликация больше не отдаёт жюри мёртвое задание.
    again = submit(api, text)
    assert again["job_id"] != job_id


def test_живое_задание_не_трогаем(api, monkeypatch):
    """Проверка не имеет права добить прогон, который считается прямо сейчас."""
    monkeypatch.setattr(api, "ensure_workers", lambda: {"живых": 0, "поднято": 0, "ошибка": None})
    started = submit(api, "направление с живым обработчиком")
    job_id = started["job_id"]
    stop = threading.Event()
    worker = threading.Thread(target=stop.wait, name=f"ws-pipeline-{job_id}", daemon=True)
    worker.start()
    try:
        with api.LOCK:
            api.JOBS[job_id]["status"] = "running"
            api.JOBS[job_id]["started_ts"] = time.time() - (api.QUERY_TIMEOUT_S + 120)
        assert api._reap_lost_jobs() == []
    finally:
        stop.set()
        worker.join(timeout=2.0)


def _json(response) -> dict:
    import json as _j

    return _j.loads(response.body)


# --- проверка длины запроса ----------------------------------------------

@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_пустой_запрос_отклоняется(api, text):
    with pytest.raises(HTTPException) as exc:
        submit(api, text)
    assert exc.value.status_code == 400


def test_слишком_длинный_запрос_отклоняется(api):
    with pytest.raises(HTTPException) as exc:
        submit(api, "я" * (api.MAX_QUERY_CHARS + 1))
    assert exc.value.status_code == 400
    assert str(api.MAX_QUERY_CHARS) in exc.value.detail


# --- инструменты стенда ---------------------------------------------------

def _load(name: str, path: Path):
    """Загрузить скрипт из tools/ как модуль.

    Регистрация в sys.modules обязательна: внутри есть dataclass, а он ищет
    свой модуль по имени при разборе аннотаций.
    """
    import sys

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class StandStub:
    """Заглушка клиента стенда для проверки сценариев без сети."""

    def __init__(self, *, dedup: set[str] | None = None, fail: set[str] | None = None) -> None:
        self.dedup, self.fail = dedup or set(), fail or set()
        self.submitted: list[str] = []
        self.caps: list[int | None] = []      # потолок кредитов OpenAlex на каждый запрос
        self.counter = 0

    def health(self):
        return _load_loadtest().Reply(status=200, data={
            "status": "ok", "версия": "тест", "llm": {"заглушка": True},
            "задания": {"в_очереди": 0, "в_работе": 0, "лимит_очереди": 20},
            "настройки": {"воркеров": 2, "таймаут_с": 600}})

    def submit(self, text, ip=None, top=15, force=False, openalex_max=None):
        reply = _load_loadtest().Reply
        self.submitted.append(text)
        self.caps.append(openalex_max)
        if text in self.fail:
            return reply(status=429, data={"detail": "очередь заданий заполнена (20)."})
        if text in self.dedup and not force:
            return reply(status=200, data={"job_id": "повтор", "deduplicated": True})
        self.counter += 1
        return reply(status=200, data={"job_id": f"job{self.counter}", "deduplicated": False})

    def wait(self, job_id, limit=180.0, poll=0.5, ip=None):
        reply = _load_loadtest().Reply
        return reply(status=200, data={"status": "done", "result": {
            "stats": {"documents": 40, "candidates": 12, "included": 7}}}), []


_LOADTEST = None


def _load_loadtest():
    global _LOADTEST
    if _LOADTEST is None:
        _LOADTEST = _load("ws_stand_loadtest", ROOT / "tools" / "stand_loadtest.py")
    return _LOADTEST


def test_прогрев_проходит_шесть_областей(tmp_path):
    warmup = _load("ws_stand_warmup", ROOT / "tools" / "stand_warmup.py")
    assert len(warmup.QUERIES) == 6, "прогреваем шесть областей ТЗ"
    log = tmp_path / "warmup.log"
    journal = warmup.Journal(str(log))
    stand = StandStub(dedup={warmup.QUERIES[0]})
    summary = warmup.warm(stand, warmup.QUERIES, journal, pause_s=0.0)
    assert summary["всего"] == 6 and summary["успешно"] == 6
    assert stand.submitted == warmup.QUERIES
    assert summary["строки"][0]["дедупликация"] is True
    assert summary["строки"][1]["включено"] == 7
    text = log.read_text(encoding="utf-8")
    assert "из кэша" in text and "посчитан" in text
    assert text.count("\n") == 6


def test_прогрев_переживает_отказ_стенда(tmp_path):
    warmup = _load("ws_stand_warmup", ROOT / "tools" / "stand_warmup.py")
    journal = warmup.Journal(str(tmp_path / "warmup.log"))
    stand = StandStub(fail={warmup.QUERIES[2]})
    summary = warmup.warm(stand, warmup.QUERIES, journal, pause_s=0.0, retry_pause_s=0.0)
    assert summary["успешно"] == 5 and summary["всего"] == 6
    assert summary["строки"][2]["итог"] == "отказ"
    assert "ОТКАЗ 429" in (tmp_path / "warmup.log").read_text(encoding="utf-8")
    # Отказавшую область пробуем второй раз, остальные — по одному разу.
    assert stand.submitted.count(warmup.QUERIES[2]) == 2
    assert stand.submitted.count(warmup.QUERIES[0]) == 1


def test_прогрев_повторяет_область_после_превышения_времени(tmp_path):
    """Главный случай ночного прогрева 20.09: область умерла по пределу времени.

    Повтор прицепляется дедупликацией к прогону, который всё ещё считается в
    фоне, и дожидается его результата — область не остаётся холодной к утру.
    """
    warmup = _load("ws_stand_warmup", ROOT / "tools" / "stand_warmup.py")
    reply = _load_loadtest().Reply
    log = tmp_path / "warmup.log"
    journal = warmup.Journal(str(log))
    область = warmup.QUERIES[5]

    class ТаймаутПотомУспех(StandStub):
        """Первая попытка — предел времени, вторая — тот же job из дедупликации."""

        def wait(self, job_id, limit=180.0, poll=0.5, ip=None):
            if len(self.submitted) == 1:
                return reply(status=200, data={
                    "status": "error", "error": "превышено отведённое время (1200 с)."}), []
            return reply(status=200, data={"status": "done", "deduplicated": True, "result": {
                "stats": {"documents": 97, "candidates": 30, "included": 9}}}), []

    stand = ТаймаутПотомУспех()
    summary = warmup.warm(stand, [область], journal, pause_s=0.0, retry_pause_s=0.0)
    assert summary["успешно"] == 1 and summary["всего"] == 1
    строка = summary["строки"][0]
    assert строка["итог"] == "done" and строка["попытка"] == 2
    assert строка["включено"] == 9
    assert строка["первая_попытка"]["итог"] == "error"
    assert "превышено отведённое время" in строка["первая_попытка"]["ошибка"]
    text = log.read_text(encoding="utf-8")
    assert "повтор через" in text and "done (посчитан, повтор)" in text


def test_прогрев_обрезает_разросшийся_лог(tmp_path):
    warmup = _load("ws_stand_warmup", ROOT / "tools" / "stand_warmup.py")
    log = tmp_path / "warmup.log"
    log.write_text("\n".join(f"строка {i} " + "x" * 100 for i in range(50_000)), encoding="utf-8")
    assert log.stat().st_size > warmup.LOG_MAX_BYTES
    warmup.Journal(str(log))
    assert len(log.read_text(encoding="utf-8").splitlines()) == warmup.LOG_KEEP_LINES


def test_сценарий_предела_времени_не_выдаёт_непроверку_за_проверку():
    """Если заглушка короче предела, строка «итог done» не должна читаться как успех."""
    loadtest = _load_loadtest()
    stand = StandStub()
    item = loadtest.scenario_timeout(stand, wait_s=1.0)
    assert item["итог"] == "done"
    assert item["проверено"] is False
    assert "предел не сработал" in item["почему"]
    отчёт = {"адрес": "http://127.0.0.1:8010", "настройки": {}, "сценарии": [item]}
    assert "ПРЕДЕЛ НЕ ПРОВЕРЕН" in loadtest.render(отчёт)


def test_сценарий_повтора_видит_дедупликацию():
    loadtest = _load_loadtest()
    stand = StandStub(dedup={loadtest.QUERIES[1], loadtest.QUERIES[1].upper() + " ."})
    item = loadtest.scenario_repeat(stand)
    assert item["повтор"]["дедупликация"] is True
    assert item["force"]["новый_job_id"] is True


def test_нагрузочная_проверка_требует_заглушку(capsys):
    """Случайный запуск по живому стенду сжёг бы токены — скрипт обязан отказать."""
    loadtest = _load_loadtest()
    stand = StandStub()
    stand.health = lambda: loadtest.Reply(status=200, data={
        "status": "ok", "llm": {"заглушка": False}, "задания": {}, "настройки": {}})
    conf = loadtest.settings(stand)
    assert conf["заглушка"] is False


# --- документация стенда --------------------------------------------------

DOC_VARS = {"WS_QUERY_WORKERS": "WS_QUERY_WORKERS", "WS_QUEUE_MAX": "WS_QUEUE_MAX",
            "WS_QUERY_TIMEOUT_S": "WS_QUERY_TIMEOUT_S", "WS_RESULT_TTL_MIN": "WS_RESULT_TTL_MIN",
            "WS_MAX_QUERY_CHARS": "WS_MAX_QUERY_CHARS"}


def _code_defaults() -> dict[str, str]:
    """Значения по умолчанию прямо из app.py: не зависят от окружения запуска."""
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    found = dict(re.findall(r'_env_int\("(WS_\w+)",\s*(\d+)', source))
    assert found, "в app.py не нашлись значения по умолчанию"
    return found


def test_docs_stand_совпадает_с_кодом():
    """Жюри читает docs/stand.md и повторяет числа — расхождение недопустимо."""
    doc = (ROOT / "docs" / "stand.md").read_text(encoding="utf-8")
    defaults = _code_defaults()
    for name in DOC_VARS:
        row = re.search(rf"\|\s*`{name}`[^|]*\|\s*([^|]+?)\s*\|", doc)
        assert row, f"в docs/stand.md нет строки таблицы про {name}"
        assert defaults[name] in row.group(1), (
            f"{name}: в документации «{row.group(1)}», в app.py {defaults[name]}")
    per_ip = re.search(r"\|\s*`WS_RATE_PER_IP`[^|]*\|\s*([^|]+?)\s*\|", doc)
    assert per_ip and defaults["WS_RATE_PER_IP"] in per_ip.group(1)
    assert defaults["WS_RATE_WINDOW_MIN"] in per_ip.group(1)


def _directives(unit: str) -> str:
    """Юнит без комментариев: `Persistent=true` в пояснении — не настройка."""
    return "\n".join(line for line in unit.splitlines() if not line.lstrip().startswith("#"))


def test_таймеры_стенда_ссылаются_на_существующие_файлы():
    """Опечатка в пути юнита обнаружилась бы только через сутки — ловим сразу."""
    units = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "deploy").glob("ws-*.service")}
    assert set(units) == {"ws-warmup.service", "ws-watchdog.service", "ws-budget.service",
                          "ws-backup.service"}
    for name, body in units.items():
        # Путь ищем в самой строке ExecStart: рядом бывают другие пути
        # (EnvironmentFile с ключами), и они лежат не в репозитории.
        start = re.search(r"ExecStart=.*?/srv/weak-signals/(\S+)", body)
        assert start, f"{name}: в ExecStart нет пути к скрипту"
        assert (ROOT / start.group(1)).exists(), f"{name}: нет файла {start.group(1)}"
    timer = (ROOT / "deploy" / "ws-warmup.timer").read_text(encoding="utf-8")
    assert "Europe/Moscow" in timer, "прогрев должен быть привязан к московскому времени"
    # Пропущенный прогрев НЕ догоняем (было Persistent=true, ревизия 2, п. 10):
    # systemd запустил бы полуторачасовой прогон сразу после дневного включения
    # ВМ — он занял бы дорожку конвейера и остаток суточного бюджета OpenAlex
    # ровно тогда, когда стендом пользуется жюри. Проверяется в
    # tests/test_stand_infra.py вместе со временем запуска.
    assert "Persistent=true" not in _directives(timer), "дневной догоняющий прогрев запрещён"
    watchdog = (ROOT / "deploy" / "ws-watchdog.timer").read_text(encoding="utf-8")
    assert "OnUnitActiveSec=5min" in watchdog
    # Страж бюджетов: раз в час, и пропущенный запуск догоняется — иначе
    # выключенная на ночь ВМ проспала бы исчерпание ключа до следующего утра.
    budget = _directives((ROOT / "deploy" / "ws-budget.timer").read_text(encoding="utf-8"))
    assert "OnUnitActiveSec=1h" in budget and "Persistent=true" in budget
    assert "install-timers.sh" in (ROOT / "deploy" / "ws-budget.service").read_text(encoding="utf-8")
    install = (ROOT / "deploy" / "install-timers.sh").read_text(encoding="utf-8")
    # Каждый юнит из deploy/ должен ставиться скриптом, а каждый таймер — ещё и
    # включаться и сниматься. Раньше имена были вписаны в каждую команду
    # отдельно, и добавленный таймер легко оставался бы неустановленным.
    for unit in sorted(set(units) | {"ws-warmup.timer", "ws-watchdog.timer",
                                     "ws-budget.timer", "ws-backup.timer"}):
        assert unit in install, f"{unit} не ставится deploy/install-timers.sh"
    assert install.count('enable --now "${TIMERS[@]}"') == 1, "таймеры не включаются списком"
    assert install.count('disable --now "${TIMERS[@]}"') == 1, "таймеры не снимаются списком"
