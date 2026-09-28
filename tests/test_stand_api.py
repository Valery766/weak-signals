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


def submit(appmod, text: str, ip: str = "203.0.113.5", force: bool = False, top: int = 15,
           deep: bool = False, use_knowledge_base=None, hypotheses=None):
    return appmod.query(appmod.QueryRequest(text=text, top=top, force=force, deep=deep,
                                            use_knowledge_base=use_knowledge_base,
                                            hypotheses=hypotheses), FakeRequest(ip))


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


def test_глубокий_результат_отдаётся_обычному_запросу_но_не_наоборот(api):
    """Глубокий ответ на тот же вопрос — ответ лучше обычного: обычный запрос
    берёт готовый глубокий, а глубокий запрос обычным не довольствуется."""
    deep = submit(api, "перспективные решения в финтехе", deep=True)
    wait_done(api, deep["job_id"])
    plain = submit(api, "перспективные решения в финтехе")
    assert plain["job_id"] == deep["job_id"] and plain["deduplicated"]
    # Обратное: обычный результат не подменяет глубокий запрос.
    usual = submit(api, "технологии периферийных вычислений")
    wait_done(api, usual["job_id"])
    deeper = submit(api, "технологии периферийных вычислений", deep=True)
    assert deeper["job_id"] != usual["job_id"] and not deeper["deduplicated"]


def test_запрос_из_интерфейса_получает_готовый_глубокий_прогон(api):
    """При отключённой сверке явное false и отсутствие поля используют один ключ."""
    deep = submit(api, "технологии периферийных вычислений (edge)", deep=True)
    wait_done(api, deep["job_id"])
    from_ui = submit(api, "Технологии периферийных вычислений (Edge)", use_knowledge_base=False)
    assert from_ui["job_id"] == deep["job_id"] and from_ui["deduplicated"]
    # Сверка с реестром — другой ответ: у него свой ключ.
    with_registry = submit(api, "технологии периферийных вычислений (edge)", use_knowledge_base=True)
    assert with_registry["job_id"] != deep["job_id"] and not with_registry["deduplicated"]


def test_аналитический_режим_по_умолчанию_имеет_свой_ключ(api, monkeypatch):
    """После смены умолчания запрос без поля не подменяется живым поиском."""
    monkeypatch.setenv("WS_KNOWLEDGE_BASE", "1")
    default = submit(api, "инфраструктура для искусственного интеллекта", deep=True)
    wait_done(api, default["job_id"])
    explicit_on = submit(api, "инфраструктура для искусственного интеллекта",
                         deep=True, use_knowledge_base=True)
    assert explicit_on["job_id"] == default["job_id"] and explicit_on["deduplicated"]
    live_only = submit(api, "инфраструктура для искусственного интеллекта",
                       deep=True, use_knowledge_base=False)
    assert live_only["job_id"] != default["job_id"] and not live_only["deduplicated"]


def test_запрос_без_поля_deep_считается_глубоко_и_находит_сохранённый_глубокий_прогон(api):
    """С 25.09.2026 глубокий режим — умолчание (WS_DEEP_DEFAULT). Шесть тем
    датасета лежат на стенде под ключом с DEEP_MARK: запрос без поля `deep`
    обязан получать их из базы так же, как запрос с `deep=true`."""
    assert api.DEEP_DEFAULT is True, "умолчание кода — глубокий режим"
    deep = submit(api, "перспективные технологии в робототехнике", deep=True)
    wait_done(api, deep["job_id"])
    без_поля = api.query(api.QueryRequest(text="Перспективные технологии в робототехнике"),
                         FakeRequest())
    assert без_поля["job_id"] == deep["job_id"] and без_поля["deduplicated"]
    # Новый запрос без поля — глубокий прогон: параметр уходит в конвейер, а
    # ключ дедупликации несёт отметку глубокого поиска.
    новый = api.query(api.QueryRequest(text="инфраструктура для искусственного интеллекта"),
                      FakeRequest())
    with api.LOCK:
        job = api.JOBS[новый["job_id"]]
    assert job["params"].get("deep") is True
    assert api.DEEP_MARK in job["norm"]
    wait_done(api, новый["job_id"])
    # Явное deep=false — обычный режим, но готовый глубокий ответ он берёт.
    обычный = submit(api, "инфраструктура для искусственного интеллекта", deep=False)
    assert обычный["job_id"] == новый["job_id"] and обычный["deduplicated"]


def test_умолчание_глубокого_режима_выключается_переменной(api, monkeypatch):
    monkeypatch.setattr(api, "DEEP_DEFAULT", False)
    без_поля = api.query(api.QueryRequest(text="защита систем искусственного интеллекта от атак"),
                         FakeRequest())
    with api.LOCK:
        job = api.JOBS[без_поля["job_id"]]
    assert "deep" not in job["params"] and api.DEEP_MARK not in job["norm"]
    # Явное deep=true сильнее переменной.
    явный = submit(api, "защита систем искусственного интеллекта от атак", deep=True)
    with api.LOCK:
        assert api.JOBS[явный["job_id"]]["params"].get("deep") is True


def test_адаптивная_глубина_зависит_от_занятости_второй_дорожки(api, monkeypatch):
    """Прогон, который стартует рядом с другим живым прогоном, получает ×1."""
    monkeypatch.setattr(api, "_live_pipelines", lambda: [("me", 1.0)])
    assert api._pipeline_depth("me") == api.stage2.DEEP_DEPTH == 2.0
    monkeypatch.setattr(api, "_live_pipelines", lambda: [("me", 1.0), ("other", 300.0)])
    assert api._pipeline_depth("me") == 1.0
    # Брошенный прогон старше предела с запасом дорожку уже не держит.
    monkeypatch.setattr(api, "_live_pipelines",
                        lambda: [("me", 1.0), ("stale", api.QUERY_TIMEOUT_S + api.ORPHAN_GRACE_S + 1)])
    assert api._pipeline_depth("me") == 2.0


def test_гипотезы_по_умолчанию_не_меняют_ключ_а_отклонение_от_умолчания_меняет(api, monkeypatch):
    """Сохранённые прогоны считались в режиме, который был умолчанием на их
    момент, и ключ без отметки остаётся ключом умолчания: запрос без поля и
    запрос с полем, равным умолчанию сервиса, получают готовый результат;
    запрос, отклоняющийся от умолчания (`hypotheses=false` при включённом
    канале), хранится под своим ключом."""
    monkeypatch.setenv("WS_HYPOTHESES", "1")
    ready = submit(api, "перспективные решения в финтехе", deep=True)
    wait_done(api, ready["job_id"])
    same = submit(api, "перспективные решения в финтехе", hypotheses=True)
    assert same["job_id"] == ready["job_id"] and same["deduplicated"]
    without = submit(api, "перспективные решения в финтехе", hypotheses=False)
    assert without["job_id"] != ready["job_id"] and not without["deduplicated"]
    # Выключенный канал на сервисе: явное `false` совпадает с умолчанием — ключ прежний.
    monkeypatch.setenv("WS_HYPOTHESES", "0")
    plain = submit(api, "перспективные решения в финтехе", hypotheses=False)
    assert plain["job_id"] == ready["job_id"] and plain["deduplicated"]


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


# --- подмена X-Forwarded-For ----------------------------------------------

class ProxiedRequest:
    """Запрос, пришедший от НАШЕГО прокси: соединение из docker-сети.

    Так он и выглядит на стенде: api видит соединение от nginx контейнера
    `web` (172.x), а настоящий адрес посетителя лежит в цепочке
    X-Forwarded-For. Цепочку собираем ровно так, как её собирают прокси:
    слева то, что прислал клиент, справа — то, что дописали мы.
    """

    def __init__(self, chain: list[str], peer: str = "172.18.0.4") -> None:
        self.headers = {"x-forwarded-for": ", ".join(chain)} if chain else {}
        self.client = types.SimpleNamespace(host=peer)


def test_адрес_берётся_из_цепочки_прокси_а_не_из_того_что_прислал_клиент(api):
    """Левый элемент цепочки пишет клиент — верить ему нельзя.

    Замер 21.09.2026: при лимите 2 четыре запроса без заголовка давали
    2×200 и 2×429, а шесть запросов с ротацией X-Forwarded-For — шесть
    успешных постановок. То есть лимит, который стережёт платный бюджет
    публичного стенда, не работал вовсе.
    """
    # Стенд с Caddy: тот перезаписывает заголовок адресом соединения,
    # nginx дописывает свой взгляд справа.
    assert api.client_ip(ProxiedRequest(["203.0.113.77", "172.18.0.3"])) == "203.0.113.77"
    # Базовый compose без Caddy: клиент прислал свой X-Forwarded-For, nginx
    # дописал настоящий адрес соединения. Берём правый внешний.
    assert api.client_ip(ProxiedRequest(["1.2.3.4", "203.0.113.77", "172.18.0.3"])) \
        == "203.0.113.77"
    # Вся цепочка служебная (запрос изнутри сети) — адрес соединения честнее.
    assert api.client_ip(ProxiedRequest(["10.0.0.9"], peer="127.0.0.1")) == "10.0.0.9"
    # Соединение пришло НЕ от нашего прокси: заголовок не читаем вовсе.
    прямое = ProxiedRequest(["1.2.3.4"], peer="198.51.100.55")
    assert api.client_ip(прямое) == "198.51.100.55"


def test_лимит_не_обходится_ротацией_заголовка(api, monkeypatch):
    """Шесть запросов с разными X-Forwarded-For от одного адреса — два и 429."""
    monkeypatch.setattr(api, "RATE_PER_IP", 2)
    приняты, отказы = 0, 0
    for i in range(6):
        подделка = ProxiedRequest([f"5.5.5.{i}", "203.0.113.90", "172.18.0.3"])
        try:
            api.query(api.QueryRequest(text=f"направление номер {i}"), подделка)
            приняты += 1
        except HTTPException as exc:
            assert exc.status_code == 429
            отказы += 1
    assert (приняты, отказы) == (2, 4), "подмена заголовка всё ещё обходит лимит"
    # А с разных настоящих адресов лимит по-прежнему не мешает.
    assert api.query(api.QueryRequest(text="запрос соседа"),
                     ProxiedRequest(["203.0.113.91", "172.18.0.3"]))["status"] == "queued"


def test_пересчёт_имеет_свой_узкий_бюджет(api, monkeypatch):
    """`force` — всегда холодный платный прогон, поэтому счётчик у него свой."""
    monkeypatch.setattr(api, "FORCE_PER_IP", 2)
    monkeypatch.setattr(api, "RATE_PER_IP", 100)
    for i in range(2):
        assert submit(api, f"пересчёт номер {i}", ip="198.51.100.40", force=True)["status"] == "queued"
    with pytest.raises(HTTPException) as exc:
        submit(api, "пересчёт сверх бюджета", ip="198.51.100.40", force=True)
    assert exc.value.status_code == 429 and "пересчётов" in exc.value.detail
    assert "force" in exc.value.detail
    # Обычный запрос с того же адреса проходит: узкий бюджет только у пересчёта.
    assert submit(api, "обычный запрос", ip="198.51.100.40")["status"] == "queued"


def test_прогрев_ставит_задания_через_force(api, monkeypatch):
    """Ночной прогрев шлёт --force, и бюджета по умолчанию ему хватает.

    Шесть областей идут по одной, каждая занимает минуты, поэтому в окно
    WS_RATE_WINDOW_MIN их попадает две-три. Проверяем, что умолчание не
    сделано настолько узким, что прогрев начнёт получать 429.
    """
    assert api.FORCE_PER_IP >= 3, "ночной прогрев шлёт force по одной области за раз"
    for i in range(3):
        assert submit(api, f"область прогрева {i}", ip="198.51.100.41",
                      force=True)["status"] == "queued"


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


# --- размер тела запроса ---------------------------------------------------

class _BodyRequest:
    def __init__(self, method: str, length) -> None:
        self.method = method
        self.headers = {} if length is None else {"content-length": str(length)}


async def _boom(_request):
    raise AssertionError("тело не должно было дойти до обработчика")


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_слишком_большое_тело_отклоняется_до_чтения(api):
    """Проверка MAX_QUERY_CHARS стоит ПОСЛЕ разбора тела Pydantic.

    То есть тело к этому моменту уже целиком в памяти процесса, а лишние поля
    Pydantic молча игнорирует: замер 21.09.2026 — тело в 50 МБ отвечало 200 и
    стоило процессу +180 МБ RSS на ВМ с 4 ГБ.
    """
    response = _run(api.limit_body(_BodyRequest("POST", api.MAX_BODY_BYTES + 1), _boom))
    assert response.status_code == 413
    assert "тело запроса" in _json(response)["detail"]


def test_обычное_тело_проходит(api):
    async def ok(_request):
        return "дошло"

    assert _run(api.limit_body(_BodyRequest("POST", 2048), ok)) == "дошло"
    assert _run(api.limit_body(_BodyRequest("GET", None), ok)) == "дошло"
    # Мусор в Content-Length не должен отказывать запросу: это дело парсера HTTP.
    assert _run(api.limit_body(_BodyRequest("POST", "много"), ok)) == "дошло"


# --- готовность отдельно от здоровья --------------------------------------

def test_готовность_отвечает_200_без_ключей_llm(api, monkeypatch):
    """Стенд без ключей Yandex AI Studio — это и есть путь жюри по README.

    /api/health в такой ситуации честно отдаёт 503 «degraded», и пока на этот
    код был завязан healthcheck контейнера, эксперт видел `Up (unhealthy)`
    сразу после `docker compose up`. Готовность отвечает про другое.
    """
    for var in ("YC_API_KEY", "YC_FOLDER_ID"):
        monkeypatch.delenv(var, raising=False)
    готов = api.ready()
    assert готов.status_code == 200
    тело = _json(готов)
    assert тело["готов"] is True and тело["база"]["доступна"] is True
    assert тело["воркеров"] == api.QUERY_WORKERS
    assert api.health().status_code == 503, "здоровье без ключа LLM обязано остаться 503"


def test_готовность_поднимает_пустой_пул(api):
    """На /api/ready переехал healthcheck — значит и самолечение пула тоже."""
    _stop_workers(api)
    assert not api.WORKERS
    тело = _json(api.ready())
    assert тело["воркеров"] == api.QUERY_WORKERS
    assert тело["восстановлено_воркеров"] == api.QUERY_WORKERS


def test_готовность_отвечает_503_если_база_молчит(api, monkeypatch):
    monkeypatch.setattr(api, "_db_ping", lambda: (False, "OperationalError: база молчит"))
    ответ = api.ready()
    assert ответ.status_code == 503 and _json(ответ)["готов"] is False


# --- отдача файлов интерфейса ---------------------------------------------

def test_файлы_вне_web_dist_не_отдаются(api, tmp_path, monkeypatch):
    """`Path("/app/web/dist") / "/etc/passwd"` — это `/etc/passwd`.

    Абсолютный путь справа побеждает левый, и прежняя проверка «в пути нет ..»
    этого не ловила: `GET //etc/passwd` отдавал 200 и содержимое файла.
    """
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "assets" / "main.js").write_text("console.log(1)", encoding="utf-8")
    чужой = tmp_path / "секрет.txt"
    чужой.write_text("ключи", encoding="utf-8")
    monkeypatch.setattr(api, "WEB_DIST", dist)

    for путь in ("/etc/passwd", str(чужой), "../секрет.txt", "assets/../../секрет.txt",
                 "..", "", "нет-такого-файла.js"):
        assert api._dist_file(путь) is None, f"отдан файл по пути {путь!r}"
    # Настоящий файл интерфейса по-прежнему отдаётся.
    assert api._dist_file("assets/main.js") == (dist / "assets" / "main.js").resolve()
    assert api._dist_file("/assets/main.js") == (dist / "assets" / "main.js").resolve()


def test_симлинк_наружу_не_отдаётся(api, tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    чужой = tmp_path / "секрет.txt"
    чужой.write_text("ключи", encoding="utf-8")
    (dist / "ссылка.txt").symlink_to(чужой)
    monkeypatch.setattr(api, "WEB_DIST", dist)
    assert api._dist_file("ссылка.txt") is None


def test_несобранный_интерфейс_виден_в_логе(api, tmp_path, monkeypatch, caplog):
    """`web/dist` в .gitignore, и на свежем клоне отдаётся страница v1.

    Молча это делать нельзя: тот, кто поднял сервис по README без Docker,
    иначе оценит решение по интерфейсу прошлой версии. Падать при этом не за
    что — API и этап 1 работают полностью.
    """
    import logging

    monkeypatch.setattr(api, "WEB_DIST", tmp_path / "нет-сборки")
    # Вне контейнера это предупреждение: путь жюри «локальный запуск без Docker».
    monkeypatch.setattr(api, "_in_container", lambda: False)
    with caplog.at_level(logging.INFO, logger="ws.api"):
        assert api._warn_if_web_dist_missing() is False
    сказано = "\n".join(r.getMessage() for r in caplog.records)
    assert "event=web_dist_missing" in сказано
    assert "npm run build" in сказано, "предупреждение обязано говорить, что делать"
    assert any(r.levelno == logging.WARNING for r in caplog.records)

    # А в контейнере api сборки нет по устройству образа (.dockerignore
    # исключает web/), и тревожная строка в первом же `docker compose logs api`
    # жюри не нужна: там это справка.
    monkeypatch.setattr(api, "_in_container", lambda: True)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ws.api"):
        assert api._warn_if_web_dist_missing() is False
    assert caplog.records and all(r.levelno == logging.INFO for r in caplog.records)
    assert "контейнером web" in "\n".join(r.getMessage() for r in caplog.records)

    собрано = tmp_path / "dist"
    собрано.mkdir()
    (собрано / "index.html").write_text("<div id=\"root\"></div>", encoding="utf-8")
    monkeypatch.setattr(api, "WEB_DIST", собрано)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ws.api"):
        assert api._warn_if_web_dist_missing() is True
    assert not caplog.records, "на собранном интерфейсе говорить не о чем"


def test_прогрев_рантайма_не_роняет_старт(api, monkeypatch, caplog):
    """Прогрев идёт фоном и без ключей обязан записать причину, а не упасть."""
    import logging

    def падает():
        raise RuntimeError("Postgres ещё не поднялся")

    monkeypatch.setattr(api, "runtime", падает)
    with caplog.at_level(logging.WARNING, logger="ws.api"):
        api._warm_runtime()                      # не бросает
    assert any("runtime_warm_failed" in r.getMessage() for r in caplog.records)


def test_опечатка_в_пути_api_даёт_404_а_не_страницу(api):
    """Эксперт проверяет API курлом: на неизвестный метод нужен 404, а не HTML."""
    spa = getattr(api, "spa", None)
    if spa is None:
        pytest.skip("интерфейс не собран (web/dist нет) — маршрут не зарегистрирован")
    with pytest.raises(HTTPException) as exc:
        spa("api/опечатка")
    assert exc.value.status_code == 404 and "API" in exc.value.detail
    # Обычный маршрут интерфейса по-прежнему отдаёт страницу.
    assert spa("report/6c3dd87b8135").status_code == 200


# --- лимит частоты у /api/classify ----------------------------------------

class _FakePrediction:
    def to_dict(self) -> dict:
        return {"probability": 0.5, "label": 1, "predictors": []}


class _FakeModel:
    threshold = 0.38

    def predict(self, _feats) -> _FakePrediction:
        return _FakePrediction()


class _FakeExtractor:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def extract_many(self, terms, workers=4, progress=None):
        self.calls.append(list(terms))
        return {t: {} for t in terms}


@pytest.fixture
def classify_rt(api, monkeypatch):
    """runtime() без модели с диска и без сети: проверяем лимиты, а не качество."""
    extractor = _FakeExtractor()
    monkeypatch.setattr(api, "runtime", lambda: {
        "model": _FakeModel(), "extractor": extractor,
        "query_model_info": {"key": "stage1", "fallback": False}})
    return extractor


def _classify(api, names, ip="198.51.100.50", route="термин"):
    return api.classify(api.ClassifyRequest(names=names, route=route), ProxiedRequest([ip]))


def test_классификация_ограничена_по_адресу(api, classify_rt, monkeypatch):
    """Эндпоинт мимо очереди: каждое название — платные обращения к OpenAlex."""
    monkeypatch.setattr(api, "CLASSIFY_PER_IP", 3)
    for _ in range(3):
        assert _classify(api, ["agentic payments"])["items"]
    with pytest.raises(HTTPException) as exc:
        _classify(api, ["agentic payments"])
    assert exc.value.status_code == 429 and "классификации" in exc.value.detail
    # Счётчик свой: постановка задания с того же адреса не задета.
    assert api.query(api.QueryRequest(text="запрос после отказа классификации"),
                     ProxiedRequest(["198.51.100.50"]))["status"] == "queued"


def test_классификация_берёт_не_больше_потолка_названий(api, classify_rt):
    assert api.CLASSIFY_NAMES_MAX <= 10, "потолок списка названий задуман небольшим"
    имена = [f"term number {i}" for i in range(api.CLASSIFY_NAMES_MAX + 15)]
    ответ = _classify(api, имена, ip="198.51.100.51")
    assert len(ответ["items"]) == api.CLASSIFY_NAMES_MAX
    assert len(classify_rt.calls[-1]) == api.CLASSIFY_NAMES_MAX


# --- границы полей библиометрического режима -------------------------------

def test_библиометрический_режим_не_принимает_абсурдных_границ(api):
    """`per_year` уходит в OpenAlex как max_records: без потолка это 50 000 страниц."""
    import pydantic

    for поле, значение in (("per_year", 10_000_000), ("max_candidates", 100_000),
                           ("top", 10_000), ("end_year", 9999)):
        with pytest.raises(pydantic.ValidationError):
            api.AnalyzeRequest(area="финтех", **{поле: значение})
    ок = api.AnalyzeRequest(area="финтех")
    assert (ок.per_year, ок.max_candidates, ок.top, ок.end_year) == (1500, 300, 15, 2025)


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

    def submit(self, text, ip=None, top=15, force=False, openalex_max=None, deep=False):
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
