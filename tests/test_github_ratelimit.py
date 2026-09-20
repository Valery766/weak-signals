"""Ограничитель темпа GitHub. Без сети.

Поиск репозиториев у GitHub ограничен 30 запросами в минуту **на токен**, и
лимит общий: на все потоки, объекты коннектора и процессы. Пока пауза жила
внутри объекта, в прогоне по энергетике набиралось 177 отказов `403` и
1 455 секунд ожидания в потоках — 365 секунд из 460 всего запроса уходили в
фазу признаков.

Тесты стерегут ровно то, чего не хватало:

* темп общий на процесс, а не на объект коннектора;
* повтор после отказа идёт через тот же ограничитель (раньше обходил его);
* `403` понимается как лимит, а не поломка, и закрывает источник для всех
  потоков сразу — до момента сброса, названного самим сервером;
* отказ виден снаружи через `sources.health`.
"""

from __future__ import annotations

import threading
import time

import pytest

from ws.sources import github as gh
from ws.sources import health, ratelimit


class _Response:
    def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"total_count": 1, "items": []}
        self.headers = headers or {}

    def json(self):
        return self._payload


class FakeClient:
    """Двойник общего httpx-клиента: считает запросы и отдаёт заданные ответы."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls: list[float] = []          # моменты обращений
        self._last = self.answers[-1] if self.answers else _Response(200)

    def get(self, url, params=None):
        self.calls.append(time.time())
        answer = self.answers.pop(0) if self.answers else self._last
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    ratelimit.reset()
    health.reset()
    monkeypatch.setattr(gh.DiskCache, "dir", tmp_path, raising=False)
    yield
    ratelimit.reset()
    health.reset()


def install(monkeypatch, answers) -> FakeClient:
    fake = FakeClient(answers)
    monkeypatch.setattr(gh, "client", lambda _headers=None: fake)
    return fake


def source(tmp_path, interval: float = 0.0) -> gh.GitHub:
    src = gh.GitHub(token="x")
    src.cache.dir = tmp_path
    src.limiter.min_interval = interval
    return src


# --- общий темп на процесс -------------------------------------------------

def test_ограничитель_общий_на_процесс():
    """Главная дыра: у каждого объекта коннектора была своя пауза.

    Прогрев кэша и запрос жюри — разные объекты (а бывает, и разные процессы),
    лимит же у них один на токен.
    """
    a, b = gh.GitHub(token="x"), gh.GitHub(token="x")
    assert a.limiter is b.limiter


def test_осторожный_интервал_побеждает():
    """WS_GITHUB_MIN_INTERVAL из одного места обязан замедлить всех."""
    lim = ratelimit.limiter("github", 2.1)
    ratelimit.limiter("github", 6.2)
    assert lim.min_interval == 6.2
    ratelimit.limiter("github", 1.0)
    assert lim.min_interval == 6.2           # быстрее уже не разрешаем


def test_интервал_выдерживается(monkeypatch, tmp_path):
    fake = install(monkeypatch, [_Response(200)])
    src = source(tmp_path, interval=0.05)
    for i in range(4):
        src._request({"q": f"term {i}"})

    gaps = [b - a for a, b in zip(fake.calls, fake.calls[1:])]
    assert all(g >= 0.045 for g in gaps), gaps


def test_потоки_идут_по_очереди(monkeypatch, tmp_path):
    """Шесть потоков не должны стрелять одновременно."""
    fake = install(monkeypatch, [_Response(200)])
    src = source(tmp_path, interval=0.05)

    threads = [threading.Thread(target=src._request, args=({"q": f"t{i}"},)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    calls = sorted(fake.calls)
    gaps = [b - a for a, b in zip(calls, calls[1:])]
    assert len(calls) == 6
    assert all(g >= 0.045 for g in gaps), gaps


# --- отказ по лимиту -------------------------------------------------------

def test_403_закрывает_источник_для_всех(monkeypatch, tmp_path):
    """403 — это лимит, а не поломка: ждать должны все потоки, а не один.

    Потолок ожидания подменён на доли секунды: проверяем, что источник
    закрывается до названного сервером сброса, а не высиживаем эти 30 секунд.
    """
    monkeypatch.setattr(ratelimit, "MAX_WAIT_S", 0.2)
    reset_at = time.time() + 30
    fake = install(monkeypatch, [_Response(403, headers={"x-ratelimit-reset": str(int(reset_at))})])
    src = source(tmp_path, interval=0.0)

    src._request({"q": "edge ai"})

    assert src.limiter._blocked_until > time.time()
    assert src.limiter.blocks >= 1
    assert len(fake.calls) <= gh.RETRIES


def test_повтор_проходит_через_ограничитель(monkeypatch, tmp_path):
    """Регрессия: повторы обходили паузу и стучались в закрытую дверь."""
    fake = install(monkeypatch, [_Response(403, headers={"retry-after": "0"}), _Response(200)])
    src = source(tmp_path, interval=0.05)

    assert src._request({"q": "edge ai"}) is not None

    gaps = [b - a for a, b in zip(fake.calls, fake.calls[1:])]
    assert all(g >= 0.045 for g in gaps), gaps


def test_исчерпанный_остаток_закрывает_источник(monkeypatch, tmp_path):
    """Сервер сказал «осталось 0» — закрываемся, не дожидаясь первого 403."""
    reset_at = int(time.time() + 20)
    install(monkeypatch, [_Response(200, headers={"x-ratelimit-remaining": "0",
                                                  "x-ratelimit-reset": str(reset_at)})])
    src = source(tmp_path, interval=0.0)
    src._request({"q": "edge ai"})

    assert src.limiter._blocked_until >= reset_at - 1


def test_остаток_есть_не_закрывает(monkeypatch, tmp_path):
    install(monkeypatch, [_Response(200, headers={"x-ratelimit-remaining": "17",
                                                  "x-ratelimit-reset": str(int(time.time() + 20))})])
    src = source(tmp_path, interval=0.0)
    src._request({"q": "edge ai"})

    assert src.limiter._blocked_until == 0.0


def test_ожидание_ограничено_сверху(monkeypatch):
    """Запрос жюри не должен вставать намертво из-за далёкого сброса лимита.

    Потолок подменён на доли секунды: проверяем, что он вообще действует,
    а не высиживаем настоящие 75 секунд.
    """
    monkeypatch.setattr(ratelimit, "MAX_WAIT_S", 0.2)
    lim = ratelimit.limiter("github", 0.0)
    lim.block_until(time.time() + 3600, "далёкий сброс")

    t0 = time.time()
    lim.wait()
    assert time.time() - t0 <= 1.0


def test_retry_after_предпочитается_сбросу():
    lim = ratelimit.limiter("github", 0.0)
    assert lim.retry_after({"retry-after": "7"}) == 7.0


def test_retry_after_из_сброса_лимита():
    lim = ratelimit.limiter("github", 0.0)
    wait = lim.retry_after({"x-ratelimit-reset": str(int(time.time() + 12))})
    assert 10 <= wait <= 13


# --- видимость отказа ------------------------------------------------------

def test_отказ_виден_в_health(monkeypatch, tmp_path):
    install(monkeypatch, [_Response(403, headers={"retry-after": "0"})])
    src = source(tmp_path, interval=0.0)
    for i in range(health.FAIL_THRESHOLD):
        src._request({"q": f"term {i}"})

    assert src.health.state == "отказал"
    assert "403" in src.health.unavailable
    assert any("GitHub недоступен" in w for w in health.warnings())


def test_успех_считается(monkeypatch, tmp_path):
    install(monkeypatch, [_Response(200)])
    src = source(tmp_path, interval=0.0)
    src._request({"q": "edge ai"})

    assert src.health.attempts == 1
    assert src.health.failures == 0


def test_сеть_упала_не_роняет_пайплайн(monkeypatch, tmp_path):
    install(monkeypatch, [OSError("сеть отвалилась")])
    src = source(tmp_path, interval=0.0)

    assert src._request({"q": "edge ai"}) is None
    assert src.health.failures == 1


def test_кэш_не_идёт_в_сеть(monkeypatch, tmp_path):
    fake = install(monkeypatch, [_Response(200, {"total_count": 3, "items": []})])
    src = source(tmp_path, interval=0.0)
    src._search("q1")
    src._search("q1")

    assert len(fake.calls) == 1


def test_ожидание_видно_в_срезе(monkeypatch, tmp_path):
    """Сколько прождали — в отчёт: это объясняет время ответа."""
    install(monkeypatch, [_Response(200)])
    src = source(tmp_path, interval=0.05)
    for i in range(3):
        src._request({"q": f"t{i}"})

    snap = src.limiter.snapshot()
    assert snap["ожидание_с"] > 0
    assert snap["интервал_с"] == 0.05
