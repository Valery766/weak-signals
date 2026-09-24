"""Стенд: надёжность под самостоятельной работой жюри две недели без нас.

Что здесь проверяется — по ревизиям 21.09.2026:

* потолок кредитов OpenAlex на прогревочный запрос: его можно только понизить
  (ревизия 2, п. 1);
* дорожки конвейера: брошенный по таймауту прогон не пускает следующий, но и
  не держит стенд вечно (ревизия 1, п. 8);
* счётчики источников и денег не уходят в минус и не смешивают два запроса
  (ревизия 1, п. 9 и 10);
* `runtime()` не запоминает наполовину собранную инициализацию (ревизия 1, п. 11);
* доля прогресса считается по шагу конвейера, а не по длине лога (ревизия 3, § 4);
* задание попадает в базу при постановке в очередь, а подвисшие после жёсткой
  остановки строки закрываются при старте (ревизия 2, п. 5);
* вердикт стража бюджетов виден в `/api/health` (ревизия 2, п. 11);
* файлы стенда: compose, таймеры, сторож, выкладка, интерфейс.

Сети нет ни в одном тесте: конвейер подменён заглушкой `WS_FAKE_QUERY`, база
отключена, резервная копия проверяется на поддельном `docker` в PATH.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "src"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def code_only(text: str) -> str:
    """Текст без комментариев: слово в пояснении — не настройка.

    Все проверки ниже читают файлы стенда как текст (юниты systemd, shell,
    TSX), а пояснения в них длинные и нарочно называют то, что убрано.
    """
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("#", "//", "*", "/*")):
            continue
        out.append(re.sub(r"\s+(#|//).*$", "", line))
    return "\n".join(out)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeRequest:
    def __init__(self, ip: str = "203.0.113.9") -> None:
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
    """Чистый сервис с заглушкой конвейера и без базы."""
    import app as appmod

    _stop_workers(appmod)
    appmod.JOBS.clear()
    appmod.QUEUE.clear()
    appmod.INDEX.clear()
    appmod.RATE.clear()
    with appmod._PIPELINE_LOCK:
        appmod.PIPELINE_STARTED.clear()
    for key in appmod.STATS:
        appmod.STATS[key] = 0

    monkeypatch.setattr(appmod, "FAKE_QUERY", True)
    monkeypatch.setattr(appmod, "FAKE_QUERY_S", 0)
    monkeypatch.setattr(appmod, "_persist_job", lambda job: None)
    monkeypatch.setattr(appmod.db, "find_job_by_norm", lambda *a, **k: None)
    monkeypatch.setattr(appmod.db, "load_job", lambda *a, **k: None)
    yield appmod
    _stop_workers(appmod)
    with appmod._PIPELINE_LOCK:
        appmod.PIPELINE_STARTED.clear()


def submit(appmod, text: str, ip: str = "203.0.113.9", **kw):
    return appmod.query(appmod.QueryRequest(text=text, **kw), FakeRequest(ip))


def wait_done(appmod, job_id: str, limit: float = 10.0) -> dict:
    deadline = time.time() + limit
    while time.time() < deadline:
        job = appmod.job(job_id)
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"задание {job_id} не закончилось за {limit} с")


# --- потолок кредитов OpenAlex на прогревочный запрос ----------------------

def test_потолок_openalex_можно_только_понизить(api, monkeypatch):
    """Поле openalex_max публичное, поэтому поднять потолок через него нельзя.

    Иначе любой желающий одним запросом снял бы защиту кошелька: потолок на
    запрос и заведён для того, чтобы два вопроса подряд не закрывали источник
    на сутки (ревизия 2, п. 1).
    """
    fake = types.SimpleNamespace(MAX_CREDITS=1500)
    monkeypatch.setitem(sys.modules, "ws.openalex", fake)

    assert api._openalex_cap_value(900) == 900          # понижение — можно
    assert api._openalex_cap_value(1500) is None        # ровно столько же — незачем
    assert api._openalex_cap_value(9000) is None        # поднять — нельзя
    assert api._openalex_cap_value(0) is None           # «снять потолок» — нельзя
    assert api._openalex_cap_value(-5) is None
    assert api._openalex_cap_value("много") is None
    assert api._openalex_cap_value(None) is None


def test_потолок_возвращается_на_место_даже_при_ошибке(api, monkeypatch):
    fake = types.SimpleNamespace(MAX_CREDITS=1500)
    monkeypatch.setitem(sys.modules, "ws.openalex", fake)

    with api._openalex_cap(900) as limit:
        assert limit == 900 and fake.MAX_CREDITS == 900
    assert fake.MAX_CREDITS == 1500

    with pytest.raises(RuntimeError):
        with api._openalex_cap(900):
            assert fake.MAX_CREDITS == 900
            raise RuntimeError("прогон упал")
    assert fake.MAX_CREDITS == 1500, "после ошибки потолок обязан вернуться"


def test_потолок_не_понижается_если_рядом_считается_чужой_запрос(api, monkeypatch):
    """Счётчик кредитов общий на процесс: чужой вопрос жюри нельзя урезать."""
    fake = types.SimpleNamespace(MAX_CREDITS=1500)
    monkeypatch.setitem(sys.modules, "ws.openalex", fake)
    monkeypatch.setattr(api, "_live_pipelines", lambda: [("a", 1.0), ("b", 2.0)])

    with api._openalex_cap(900) as limit:
        assert limit is None
        assert fake.MAX_CREDITS == 1500


def test_прогрев_просит_себе_меньший_потолок():
    """Юнит прогрева обязан нести --openalex-max, иначе он снова съест сутки."""
    unit = read(ROOT / "deploy" / "ws-warmup.service")
    hit = re.search(r"--openalex-max\s+(\d+)", unit)
    assert hit, "в ws-warmup.service нет --openalex-max"
    cap = int(hit.group(1))
    assert 400 < cap < 1500, "потолок прогрева: выше заповедника рядов и ниже боевого"
    # Шесть областей ТЗ по этому потолку должны оставить жюри больше половины
    # суточного бюджета ключа (10 000 кредитов).
    assert cap * 6 < 5500, f"шесть прогревов по {cap} кредитов съедают слишком много"


# --- дорожки конвейера: брошенные прогоны ----------------------------------

class _Sleeper:
    """Поддельный прогон конвейера: живой поток с именем ws-pipeline-*."""

    def __init__(self, job_id: str, seconds: float = 3.0) -> None:
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.stop.wait, args=(seconds,),
                                       name=f"ws-pipeline-{job_id}", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=3.0)
        return False


def test_брошенный_прогон_занимает_дорожку(api, monkeypatch):
    monkeypatch.setattr(api, "QUERY_WORKERS", 1)
    with _Sleeper("сирота"):
        with api._PIPELINE_LOCK:
            api.PIPELINE_STARTED["сирота"] = time.time()
        assert [j for j, _ in api._live_pipelines()] == ["сирота"]
        assert api._busy_slots() == 1, "живой сирота обязан занимать дорожку"


def test_слишком_старый_сирота_дорожку_не_держит(api, monkeypatch):
    """Иначе один зависший прогон остановил бы стенд на все две недели."""
    monkeypatch.setattr(api, "QUERY_TIMEOUT_S", 100)
    monkeypatch.setattr(api, "ORPHAN_GRACE_S", 50)
    with _Sleeper("древний"):
        with api._PIPELINE_LOCK:
            api.PIPELINE_STARTED["древний"] = time.time() - 1000
        assert api._busy_slots() == 0
        assert api._live_pipelines()[0][1] > 900, "возраст сироты считается честно"


def test_новое_задание_ждёт_освобождения_дорожки(api, monkeypatch):
    """Воркер свободен, но конвейер уже идёт: задание остаётся в очереди.

    Так снимается лавина «чем хуже, тем хуже»: без этого два таймаута подряд
    давали четыре живых конвейера на два воркера, и следующий вопрос жюри
    гарантированно не укладывался в предел времени (ревизия 1, п. 8).
    """
    monkeypatch.setattr(api, "QUERY_WORKERS", 1)
    with _Sleeper("занял", seconds=1.2):
        with api._PIPELINE_LOCK:
            api.PIPELINE_STARTED["занял"] = time.time()
        started = submit(api, "запрос, который придётся подождать")
        time.sleep(0.4)
        assert api.job(started["job_id"])["status"] == "queued", "задание не должно стартовать"
    # Сирота кончился — задание уходит в работу само, без внешнего толчка.
    assert wait_done(api, started["job_id"], limit=8.0)["status"] == "done"


def test_здоровье_показывает_брошенные_прогоны(api, monkeypatch):
    monkeypatch.setattr(api, "_models_health", lambda: {"для_запросов": "stage1"})
    monkeypatch.setattr(api, "_sources_health", lambda: {})
    monkeypatch.setattr(api, "_spend_report", lambda *a, **k: {})
    monkeypatch.setattr(api.db, "database_url", lambda: "sqlite://x")
    with _Sleeper("брошенный", seconds=2.0):
        with api._PIPELINE_LOCK:
            api.PIPELINE_STARTED["брошенный"] = time.time()
        api.JOBS["брошенный"] = {"job_id": "брошенный", "kind": "query", "status": "error",
                                 "stage": "", "log": [], "result": None, "error": "таймаут",
                                 "query": "робототехника", "timed_out": True,
                                 "created_ts": time.time()}
        rows = api._orphan_pipelines()
        assert [r["job_id"] for r in rows] == ["брошенный"]
        assert rows[0]["запрос"] == "робототехника"


# --- счётчики источников: без минусов и без чужих цифр ---------------------

def test_расход_не_уходит_в_минус(api):
    """`unlimit()` соседнего запроса обнулял счётчик в середине нашего окна."""
    before = {"gnews": {"обращений": 30, "пропущено_по_лимиту": 22}}
    now = {"gnews": {"обращений": 31, "пропущено_по_лимиту": 0}}
    delta = api._spend_delta(now, before)
    assert delta["gnews"]["обращений"] == 1
    assert delta["gnews"]["пропущено_по_лимиту"] == 0, "в отчёте жюри не бывает минусов"
    assert all(v >= 0 for row in delta.values() for v in row.values())


def test_отрицательный_счётчик_в_отчёте_обнуляется(api):
    stats = {"источники": {"gnews": {"название": "Google News", "обращений": 12,
                                     "отказов": 1, "пропущено_по_лимиту": -22}}}
    api._clean_counters(stats)
    assert stats["источники"]["gnews"]["пропущено_по_лимиту"] == 0
    assert stats["источники"]["gnews"]["обращений"] == 12, "здоровые числа не трогаем"


def test_изоляция_счётчиков_используется_если_источники_её_дают(api, monkeypatch):
    """Контекст запроса заводит реестр здоровья; app обязан им пользоваться."""
    вошли = []

    class Scope:
        def __enter__(self):
            вошли.append("вход")
            return self

        def __exit__(self, *exc):
            вошли.append("выход")
            return False

    fake = types.SimpleNamespace(request_scope=Scope)
    monkeypatch.setitem(sys.modules, "ws.sources.health", fake)
    with api._source_request_scope() as isolated:
        assert isolated is True
    assert вошли == ["вход", "выход"]


def test_без_изоляции_сервис_работает_по_старому(api, monkeypatch):
    """Пока контекста нет, считаем разницу глобальных счётчиков — но честно."""
    monkeypatch.setitem(sys.modules, "ws.sources.health", types.SimpleNamespace())
    with api._source_request_scope() as isolated:
        assert isolated is False


# --- runtime(): либо целиком, либо ничего ----------------------------------

def test_неудачная_инициализация_не_кэшируется(api, monkeypatch):
    """Раньше одна неудача навсегда оставляла _RT без ключа `db`."""
    api._RT.clear()
    попытки = []

    def падает():
        попытки.append(1)
        raise RuntimeError("Postgres ещё не поднялся")

    monkeypatch.setattr(api, "build_extractor", падает)
    with pytest.raises(RuntimeError):
        api.runtime()
    assert api._RT == {}, "наполовину собранный runtime запоминать нельзя"

    # Вторая попытка обязана попробовать заново, а не вернуть обрубок.
    extractor = types.SimpleNamespace(sources={"openalex": None})
    monkeypatch.setattr(api, "build_extractor", lambda: extractor)
    monkeypatch.setattr(api, "_attach_openalex_meter", lambda sources: True)
    monkeypatch.setattr(api, "_load_model", lambda key: None)
    monkeypatch.setattr(api, "db_factory", lambda: "фабрика")
    rt = api.runtime()
    assert len(попытки) == 1
    assert set(rt) >= {"extractor", "sources", "models", "model", "query_model_info", "db"}
    assert rt["db"] == "фабрика"
    api._RT.clear()


# --- доля прогресса --------------------------------------------------------

def test_доля_прогресса_идёт_по_шагам_а_не_по_длине_лога(api):
    доли = []
    for line in ["Разбираю запрос",
                 "Область: Финтех; термины: a, b",
                 "Собираю свежие документы из источников",
                 "собрано документов: 655 из 700",
                 "Извлекаю названия технологий из 655 документов",
                 "Собираю подтверждения и считаю признаки",
                 "признаки: 1/40 — agentic payments",
                 "признаки: 20/40 — kya framework",
                 "признаки: 40/40 — zk rollup",
                 "Проверяю терминность названий",
                 "Пишу карточки для 15 сигналов",
                 "готово"]:
        доли.append(api._progress_fraction(line, доли[-1] if доли else 0.0))

    assert доли == sorted(доли), "полоса не имеет права ехать назад"
    assert доли[0] == 0.0 and доли[-1] == 1.0
    # «признаки: 20/40» — середина самого долгого шага (73 % прогона), а не 95 %.
    середина = доли[7]
    assert 0.5 < середина < 0.65, f"середина признаков оценена как {середина}"
    # Сорок строк «признаки: N/40» раньше переполняли список шагов и упирали
    # полосу в потолок; теперь тридцать девятая строка ещё не «почти готово».
    assert api._progress_fraction("признаки: 39/40 — x", 0.0) < 0.94


def test_доля_от_конвейера_сильнее_оценки_по_тексту(api):
    """Если конвейер сам знает долю — берём её, а не гадаем по строке."""
    api.JOBS["дж"] = {"job_id": "дж", "stage": "", "log": [], "progress": 0.0}
    say = api._progress("дж")
    say("неизвестная строка", progress=0.42)
    assert api.JOBS["дж"]["progress"] == 0.42
    say("неизвестная строка", progress=0.1)
    assert api.JOBS["дж"]["progress"] == 0.42, "доля не уменьшается"
    say("Пишу карточки для 15 сигналов")
    assert api.JOBS["дж"]["progress"] >= 0.9
    api.JOBS.pop("дж")


def test_задание_отдаёт_долю_и_признак_фонового_расчёта(api):
    started = submit(api, "финтех для проверки доли")
    job = wait_done(api, started["job_id"])
    assert job["progress"] == 1.0
    assert job["продолжается_в_фоне"] is False

    api.JOBS["сирота"] = {"job_id": "сирота", "kind": "query", "status": "error", "stage": "",
                          "log": [], "result": None, "error": "превышено отведённое время",
                          "query": "x", "timed_out": True, "created_ts": time.time()}
    with _Sleeper("сирота", seconds=1.0):
        with api._PIPELINE_LOCK:
            api.PIPELINE_STARTED["сирота"] = time.time()
        assert api.job("сирота")["продолжается_в_фоне"] is True


# --- база: задание не пропадает --------------------------------------------

def test_задание_пишется_в_базу_при_постановке_в_очередь(api, monkeypatch):
    """OOM убивает процесс без finally: строка задания обязана уже быть в базе."""
    saved: list[dict] = []
    monkeypatch.setattr(api, "_persist_job", lambda job: saved.append(dict(job)))
    monkeypatch.setattr(api, "ensure_workers", lambda: {"живых": 0, "поднято": 0, "ошибка": None})
    started = submit(api, "запрос, который надо пережить")
    assert saved and saved[0]["job_id"] == started["job_id"]
    assert saved[0]["status"] == "queued"


def test_подвисшие_после_жёсткой_остановки_задания_закрываются(api, monkeypatch):
    rows = [{"job_id": "ж1", "status": "running", "created_at": "2026-09-21T01:00:00+00:00"},
            {"job_id": "ж2", "status": "queued", "created_at": "2026-09-21T01:05:00+00:00"},
            {"job_id": "ж3", "status": "done", "created_at": "2026-09-21T01:10:00+00:00"}]
    written: list[dict] = []
    monkeypatch.setattr(api, "db_factory", lambda: "фабрика")
    monkeypatch.setattr(api.db, "recent_jobs", lambda f, n: rows)
    monkeypatch.setattr(api.db, "load_job", lambda f, i: dict(next(r for r in rows if r["job_id"] == i)))
    monkeypatch.setattr(api.db, "save_job", lambda f, job: written.append(job))

    fixed = api._recover_stale_db_jobs()
    assert fixed == ["ж1", "ж2"], "закрываем только незаконченные"
    assert all(w["status"] == "error" for w in written)
    assert "повторите поиск" in written[0]["error"]
    # created_at приходит из базы строкой, а колонка — DateTime.
    assert not isinstance(written[0]["created_at"], str)


def test_ошибка_базы_не_мешает_старту(api, monkeypatch):
    monkeypatch.setattr(api, "db_factory", lambda: (_ for _ in ()).throw(RuntimeError("база молчит")))
    assert api._recover_stale_db_jobs() == []


# --- вердикт стража бюджетов в /api/health ---------------------------------

def test_вердикт_стража_виден_в_здоровье(api, monkeypatch, tmp_path):
    summary = tmp_path / "budget-last.json"
    summary.write_text(json.dumps({
        "проверено": "2026-09-21 05:18:03 +0000", "итог": "ТРЕВОГА",
        "вердикты": [{"источник": "openalex", "уровень": "ТРЕВОГА",
                      "код": "openalex_остаток_ноль",
                      "текст": "OpenAlex: остаток бюджета ключа — 0 кредитов"},
                     {"источник": "yandex", "уровень": "норма", "текст": "Яндекс.Поиск: бюджет цел"}],
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(api, "WATCH_SUMMARY", summary)

    section = api._watchdog_section()
    assert section["итог"] == "ТРЕВОГА"
    assert section["тревоги"] == ["OpenAlex: остаток бюджета ключа — 0 кредитов"]
    assert not section.get("устарел")


def test_молчание_стража_тоже_вердикт(api, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "WATCH_SUMMARY", tmp_path / "нет-такого-файла.json")
    section = api._watchdog_section()
    assert section["итог"] == "страж не отчитывался"
    assert "ws-budget" in section["текст"]
    # Пропавшая сводка — это «страж умер», и сказать об этом обязаны оба: и
    # /api/health, и тонкая строка в интерфейсе (она читает «тревоги»).
    assert section["тревоги"] == [section["текст"]]

    старый = tmp_path / "budget-last.json"
    старый.write_text(json.dumps({"итог": "норма", "вердикты": []}), encoding="utf-8")
    os.utime(старый, (time.time() - 40 * 3600, time.time() - 40 * 3600))
    monkeypatch.setattr(api, "WATCH_SUMMARY", старый)
    section = api._watchdog_section()
    assert section["устарел"] is True
    assert any("молчит" in t for t in section["тревоги"])


def test_страж_и_здоровье_говорят_на_одном_языке(api, monkeypatch, tmp_path):
    """Сводку пишет один наш файл, а читает другой — имена полей должны совпасть.

    `tools/stand_budget.py` кладёт вердикты в `/srv/ws-data/budget-last.json`,
    а `/api/health` читает их оттуда же через смонтированный `/data`. Если
    страж переименует «уровень» или «вердикты», раздел «страж» молча опустеет
    и тревога снова окажется только в логе, который никто не читает. Поэтому
    сводку здесь собираем ЕГО собственными средствами, а не руками.
    """
    страж = _load("stand_budget", ROOT / "tools" / "stand_budget.py")
    rows = [страж._verdict("openalex", страж.ALARM, "openalex_остаток_ноль",
                           "OpenAlex: остаток бюджета ключа — 0 кредитов"),
            страж._verdict("gnews", страж.WARN, "gnews_отказы",
                           "Google News: отказов больше половины"),
            страж._verdict("yandex", страж.OK, "yandex_тихо",
                           "Яндекс.Поиск: обращений не было")]
    # Те же лишние ключи, что кладёт настоящий страж: читатель их игнорирует.
    summary = tmp_path / "budget-last.json"
    summary.write_text(json.dumps({
        "проверено": "2026-09-21 06:19:33 +0000", "стенд": "https://example.invalid",
        "версия": "abc1234", "код_здоровья": 200,
        "итог": страж.worst(rows),
        "вердикты": rows, "опрос_openalex": {}, "расход": {}, "выход": 1,
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(api, "WATCH_SUMMARY", summary)

    section = api._watchdog_section()
    assert section["итог"] == страж.ALARM
    assert len(section["вердикты"]) == 3
    # Наружу идут только строки, требующие внимания: «норма» молчит.
    assert section["тревоги"] == [rows[0]["текст"], rows[1]["текст"]]
    assert all(r["уровень"] for r in section["вердикты"]), "уровень обязан доезжать"


def test_нечитаемая_сводка_не_роняет_здоровье(api, monkeypatch, tmp_path):
    плохой = tmp_path / "budget-last.json"
    плохой.write_text("{это не json", encoding="utf-8")
    monkeypatch.setattr(api, "WATCH_SUMMARY", плохой)
    assert api._watchdog_section()["итог"] == "сводка стража нечитаема"


# --- прогрев: окно запуска и потолок ---------------------------------------

@pytest.fixture(scope="module")
def warmup():
    return _load("ws_stand_warmup_infra", ROOT / "tools" / "stand_warmup.py")


def test_окно_прогрева_разбирается_и_проверяется(warmup):
    assert warmup.parse_window("02:00-06:00") == (120, 360)
    assert warmup.in_window((120, 360), 210) is True          # 03:30 — внутри
    assert warmup.in_window((120, 360), 13 * 60) is False     # 13:00 — снаружи
    # Окно через полночь: 23:00-05:00.
    assert warmup.in_window((23 * 60, 5 * 60), 30) is True
    assert warmup.in_window((23 * 60, 5 * 60), 12 * 60) is False
    with pytest.raises(Exception):
        warmup.parse_window("никогда")


def test_прогрев_вне_окна_не_начинается(warmup, tmp_path, monkeypatch):
    """Полуторачасовой прогрев среди дня — это день экспертизы без бюджета."""
    журнал = tmp_path / "warmup.log"
    # Окно в одну минуту, заведомо не содержащее текущего времени.
    from datetime import datetime, timedelta, timezone
    сейчас = datetime.now(timezone.utc).astimezone()
    далеко = (сейчас + timedelta(hours=5)).strftime("%H:%M")
    ещё = (сейчас + timedelta(hours=5, minutes=1)).strftime("%H:%M")
    code = warmup.main(["--log", str(журнал), "--summary", "",
                        "--only-between", f"{далеко}-{ещё}"])
    assert code == 0, "пропуск по окну — не авария юнита"
    assert "прогрев пропущен" in read(журнал)


class _StandStub:
    """Стенд на том конце провода: отдаёт заданное здоровье и считает запросы."""

    def __init__(self, ttl, версия="90f8013") -> None:
        self.ttl, self.версия, self.submitted = ttl, версия, []

    def __call__(self, *_args, **_kwargs):      # вместо конструктора Stand(...)
        return self

    def health(self):
        настройки = {"воркеров": 2, "таймаут_с": 1200}
        if self.ttl is not None:
            настройки["кэш_результата_мин"] = self.ttl
        return types.SimpleNamespace(
            status=200, detail="", seconds=0.01,
            data={"status": "ok", "версия": self.версия, "llm": {"заглушка": False},
                  "настройки": настройки})

    def submit(self, text, ip=None, top=15, force=False, openalex_max=None, deep=False):
        self.submitted.append((text, openalex_max))
        raise AssertionError("прогрев не должен был дойти до запроса")


@pytest.mark.parametrize("ttl", [360, None])
def test_прогрев_не_идёт_на_стенде_с_коротким_окном(warmup, tmp_path, monkeypatch, ttl):
    """Половинчатая выкладка не должна стоить суточного бюджета ключа.

    `WS_RESULT_TTL_MIN=1440` и понимание поля `openalex_max` приезжают на стенд
    одной выкладкой. Пока её не было, старый API молча отбрасывает неизвестное
    поле тела запроса (так устроен Pydantic), и прогрев считает шесть областей
    по полному потолку 1 500 — ровно та авария, ради которой всё правилось.
    Короткое окно дедупликации — видимый снаружи признак этого состояния, и
    он же сам по себе делает прогрев бессмысленным: результат протухнет до
    обеда. Отсутствие поля (`None`) считаем тем же: непроверяемую премиссу
    оплачивать кредитами нельзя.
    """
    журнал, сводка = tmp_path / "warmup.log", tmp_path / "warmup-last.json"
    стенд = _StandStub(ttl)
    monkeypatch.setattr(warmup, "Stand", стенд)
    code = warmup.main(["--log", str(журнал), "--summary", str(сводка),
                        "--openalex-max", "900", "--require-ttl-min", "1440"])
    assert code == 0, "пропуск по короткому TTL — не авария юнита"
    assert стенд.submitted == [], "ни одного платного запроса быть не должно"
    assert "ПРОГРЕВ НЕ НАЧАТ" in read(журнал)
    # Сводка обязана перезаписаться: иначе warmup-last.json показывал бы
    # вчерашний успех как раз в те дни, когда прогрева не было вовсе.
    итог = json.loads(read(сводка))
    assert итог["итог"] == "пропущен" and "кэш" in итог["причина"]


def test_прогрев_идёт_когда_окно_суточное(warmup, tmp_path, monkeypatch):
    """Обратная сторона заслона: при исправном стенде он не мешает."""
    журнал = tmp_path / "warmup.log"
    стенд = _StandStub(1440, версия="ada746f")
    monkeypatch.setattr(warmup, "Stand", стенд)
    список = tmp_path / "queries.txt"
    список.write_text("агентные платежи\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="не должен был дойти"):
        warmup.main(["--log", str(журнал), "--summary", "", "--queries", str(список),
                     "--openalex-max", "900", "--require-ttl-min", "1440"])
    assert стенд.submitted == [("агентные платежи", 900)], \
        "потолок обязан уехать вместе с запросом"
    assert "ПРОГРЕВ НЕ НАЧАТ" not in read(журнал)


def test_юнит_прогрева_требует_суточного_окна():
    """Заслон должен стоять в юните, иначе он не работает нигде, кроме тестов."""
    unit = read(ROOT / "deploy" / "ws-warmup.service")
    hit = re.search(r"--require-ttl-min\s+(\d+)", unit)
    assert hit, "в ws-warmup.service нет --require-ttl-min"
    # Требование прогрева и значение по умолчанию в compose — одно число.
    compose = read(ROOT / "docker-compose.yml")
    ttl = re.search(r"WS_RESULT_TTL_MIN:\s*\$\{WS_RESULT_TTL_MIN:-(\d+)\}", compose)
    assert ttl and int(hit.group(1)) == int(ttl.group(1)), \
        "прогрев требует не то окно дедупликации, которое ставит compose"


# --- резервная копия базы ---------------------------------------------------

def test_копия_базы_делается_и_ротируется(tmp_path):
    """Скрипт гоняется целиком, но с поддельным docker вместо настоящего."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(
        "#!/bin/sh\n"
        "echo '-- дамп базы signals'\n"
        "i=0\n"
        "while [ $i -lt 3000 ]; do\n"
        "  i=$((i + 1))\n"
        "  echo \"INSERT INTO jobs VALUES ('$i', 'запрос $i', 'результат $i', $i);\"\n"
        "done\n", encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    dest = tmp_path / "backups"
    # Пять старых копий: после прогона должно остаться KEEP=3.
    dest.mkdir()
    for day in range(1, 6):
        old = dest / f"ws-2026-09-0{day}.sql.gz"
        old.write_bytes(b"x" * 2000)
        os.utime(old, (time.time() - day * 86400, time.time() - day * 86400))

    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
               WS_ROOT=str(ROOT), WS_DATA=str(tmp_path), DEST=str(dest),
               LOG=str(tmp_path / "backup.log"), KEEP="3")
    out = subprocess.run(["bash", str(ROOT / "tools" / "stand_backup.sh")],
                         capture_output=True, text=True, env=env, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    копии = sorted(dest.glob("ws-*.sql.gz"))
    assert len(копии) == 3, f"ротация оставила {len(копии)} копий: {копии}"
    свежая = max(копии, key=lambda p: p.stat().st_mtime)
    assert свежая.stat().st_size > 100
    assert oct(свежая.stat().st_mode)[-3:] == "600", "дамп не должен читать кто попало"
    assert "копия готова" in read(tmp_path / "backup.log")


def test_пустой_дамп_не_считается_копией(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
               WS_ROOT=str(ROOT), WS_DATA=str(tmp_path), DEST=str(tmp_path / "b"),
               LOG=str(tmp_path / "backup.log"))
    out = subprocess.run(["bash", str(ROOT / "tools" / "stand_backup.sh")],
                         capture_output=True, text=True, env=env, timeout=60)
    assert out.returncode == 1
    assert not list((tmp_path / "b").glob("ws-*.sql.gz")), "недоделанная копия не остаётся"


# --- файлы стенда: compose, сторож, выкладка -------------------------------

def test_кэш_результата_живёт_сутки():
    """Иначе ночной прогрев обесценивается к 10:30 МСК — к началу дня жюри."""
    compose = read(ROOT / "docker-compose.yml")
    hit = re.search(r"WS_RESULT_TTL_MIN:\s*\$\{WS_RESULT_TTL_MIN:-(\d+)\}", compose)
    assert hit and int(hit.group(1)) >= 1440, "WS_RESULT_TTL_MIN должен покрывать сутки"


def test_у_каждого_контейнера_есть_проверка_и_потолок_памяти():
    base = read(ROOT / "docker-compose.yml")
    prod = read(ROOT / "deploy" / "docker-compose.prod.yml")
    # Сторож чинил только api, потому что healthcheck был только у api и db.
    assert base.count("healthcheck:") >= 3, "проверки нужны и web, а не только api и db"
    assert "healthcheck:" in prod, "у caddy своя проверка"
    for service in ("api", "worker", "db", "web", "caddy"):
        assert re.search(rf"^  {service}:", prod, re.M), f"{service} нет в продовом compose"
    assert prod.count("mem_limit:") >= 5, "потолки памяти нужны всем контейнерам"
    assert prod.count("stop_grace_period: 30s") >= 3, "_shutdown() не укладывается в 10 с"


def test_сторож_не_исполняет_файл_из_смонтированного_каталога():
    """Контейнеры пишут в /srv/ws-data от root: исполнять оттуда нельзя."""
    body = code_only(read(ROOT / "tools" / "stand_watchdog.sh"))
    assert '. "$STATE"' not in body, "состояние сторожа исполнялось как shell-код"
    assert "source " not in body
    assert 'STATE="${STATE:-/run/' in body, "состояние должно лежать вне /srv/ws-data"
    assert "grep -m1 -E" in body, "состояние читается разбором, а не исполнением"
    assert "/tmp/ws-watchdog.json" not in body, "предсказуемый путь в общем /tmp"
    assert "/srv/ws-data/watchdog.state" not in body
    assert "mktemp" in body


def test_лестница_починки_добралась_до_web_caddy_и_db():
    body = read(ROOT / "tools" / "stand_watchdog.sh")
    assert "SERVICES=\"${SERVICES:-api web caddy db worker}\"" in body
    assert "up -d --force-recreate" in body, "последняя ступень должна пересоздавать контейнеры"
    assert "sick_services" in body, "сторож обязан чинить того, кто болен"


def test_секреты_едут_на_стенд_с_правами_600():
    for name in ("deploy.sh", "first-deploy.sh"):
        body = code_only(read(ROOT / "deploy" / name))
        assert "/tmp/env" not in body, f"{name}: секрет проезжает через общий /tmp"
        assert "mktemp" in body and "chmod 600" in body, f"{name}: .env остаётся читаемым всем"


def test_таймер_прогрева_стоит_перед_днём_жюри():
    timer = read(ROOT / "deploy" / "ws-warmup.timer")
    hit = re.search(r"OnCalendar=\*-\*-\* (\d\d):(\d\d):\d\d Europe/Moscow", timer)
    assert hit, "прогрев должен запускаться по московскому времени"
    msk = int(hit.group(1)) * 60 + int(hit.group(2))
    # Бюджет OpenAlex сбрасывается в 00:00 UTC = 03:00 МСК; прогрев идёт до
    # полутора часов и обязан закончиться до начала работы жюри.
    assert 3 * 60 < msk <= 7 * 60, f"прогрев в {hit.group(1)}:{hit.group(2)} МСК — не то окно"
    service = read(ROOT / "deploy" / "ws-warmup.service")
    assert "[Install]" not in code_only(service), \
        "включённый юнит прогрева стартует при каждой загрузке ВМ"
    assert "--only-between" in service, "нужен второй заслон от дневного прогрева"


def test_резервная_копия_поставлена_таймером():
    timer = read(ROOT / "deploy" / "ws-backup.timer")
    assert "OnCalendar=" in timer and "Europe/Moscow" in timer
    service = read(ROOT / "deploy" / "ws-backup.service")
    assert "stand_backup.sh" in service
    install = read(ROOT / "deploy" / "install-timers.sh")
    assert "ws-backup.timer" in install and "ws-backup.service" in install


def test_автообновление_не_трогает_docker():
    body = read(ROOT / "deploy" / "stand-harden.sh")
    assert "Unattended-Upgrade::Package-Blacklist" in body
    for pkg in ("docker.io", "containerd"):
        assert pkg in body, f"{pkg} не защищён от автообновления"
    assert "apt-mark hold" in body and "--remove" in body, "запрет обязан сниматься"
    assert "chmod 600" in body, "права на .env правятся тем же скриптом"


# --- интерфейс --------------------------------------------------------------

def test_опрос_переживает_единичный_сбой():
    body = read(WEB / "useJob.ts")
    assert "MAX_POLL_FAILS" in body and re.search(r"MAX_POLL_FAILS\s*=\s*(8|9|10)", body)
    assert "fails.current += 1" in body, "сбои подряд должны считаться"
    assert "RETRY_MS" in body, "повтор идёт с паузой, а не мгновенно"
    # Один 502 от nginx больше не убивает сеанс: состояние остаётся «идёт поиск».
    assert "status: 'error'" in body
    assert body.count("retry:") >= 3, "интерфейс должен показывать, что повторяет"


def test_после_таймаута_опрос_продолжается():
    body = read(WEB / "useJob.ts")
    assert "keepsCalculating" in body
    assert "продолжается_в_фоне" in body, "признак фонового расчёта приходит с сервера"
    assert "Расчёт продолжается" in body, "совместимость со стендом без нового поля"
    assert "BACKGROUND_MAX_MS" in body, "ждать вечно тоже нельзя"


def test_страница_отчёта_опрашивает_так_же_упрямо():
    """Ссылка из блока ошибки ведёт сюда — значит и здесь сбой опроса не фатален."""
    body = read(WEB / "pages" / "ReportPage.tsx")
    assert "MAX_POLL_FAILS" in body and "RETRY_MS" in body
    assert "BACKGROUND_MAX_MS" in body, "после таймаута отчёт дожидается фонового расчёта"
    assert "продолжается_в_фоне" in body
    assert "fails += 1" in body


def test_из_ошибки_есть_выход_на_отчёт():
    body = read(WEB / "pages" / "SearchPage.tsx")
    block = body[body.index("state.status === 'error'"):]
    assert "state.jobId" in block, "жюри обязано видеть номер своего задания"
    assert "/report/${state.jobId}" in block, "и ссылку на его отчёт"


def test_полоса_прогресса_считается_не_по_длине_лога():
    body = read(WEB / "components" / "Progress.tsx")
    ширина = re.search(r"const width = .*", body)
    assert ширина and "log.length" not in ширина.group(0), "доля по длине лога врала"
    assert "fractionFromStage" in body, "запасная оценка считается по шагу конвейера"
    assert "Math.min(95" not in code_only(body), "полоса больше не упирается в 95 %"
    # Полосу рисуем по доле от сервера, своя оценка — запасная.
    assert "typeof progress === 'number'" in body


def test_запасная_оценка_фронта_знает_настоящие_строки_конвейера():
    """Запасная оценка должна совпадать со стендом, а не с витриной.

    Она считалась по PIPELINE_STAGES — а это описания шагов для мок-режима
    («разбор запроса моделью: область и английские…»), и ни одно из них не
    совпадает с тем, что пишет конвейер («Разбираю запрос»). Поиск промахивался
    всегда, и на стенде со старой сборкой API полоса стояла бы на нуле весь
    прогон. Ключи берём те же, что у сервера.
    """
    import app as appmod

    body = read(WEB / "components" / "Progress.tsx")
    assert "STAGE_MARKS" in body, "у запасной оценки должен быть свой список шагов"
    таблица = body[body.index("const STAGE_MARKS"):body.index("export function fractionFromStage")]
    метки = set(re.findall(r"\['([^']+)',", таблица))
    assert метки, "список шагов пуст"
    серверные = {m for m, _ in appmod.PIPELINE_MARKS}
    чужие = метки - серверные
    assert not чужие, f"фронт ждёт строки, которых сервер не знает: {sorted(чужие)}"
    # Самое дорогое место прогона обязано быть в обоих списках.
    for обязательная in ("признаки:", "подтверждения:"):
        assert обязательная in метки, f"без метки «{обязательная}» полоса замрёт на 23 %"


def test_мок_режим_отдаёт_долю_сам():
    """В витрине настоящих строк конвейера нет — долю там считать нечем.

    Поэтому мок отдаёт `progress` так же, как стенд: иначе полоса в демо-режиме
    (им сняты скриншоты в docs) простояла бы на месте весь показ.
    """
    body = read(WEB / "api.ts")
    mock = body[body.index("function mockJobState"):body.index("// --- публичные вызовы")]
    assert "progress:" in mock, "мок обязан отдавать долю"
    assert "progress: 1" in body, "готовое задание — это 100 %"


def test_вердикт_стража_виден_в_интерфейсе():
    body = read(WEB / "components" / "StandNotice.tsx")
    assert "getWatchdog" in body
    assert "тревоги" in body, "показываем только то, что требует внимания"
    app = read(WEB / "App.tsx")
    assert "<StandNotice />" in app, "тонкая строка должна быть на всех страницах"


def test_обе_строки_самого_долгого_шага_двигают_полосу(api):
    """Шаг «признаки и подтверждения» — 73 % прогона, и счётчиков там два.

    Конвейер идёт по нему в два потока и пишет два ряда строк: «признаки: N/M»
    (расчёт признаков) и «подтверждения: N/M — …» (сбор первоисточников). Если
    полоса знает только про один ряд, она замирает на 23 % ровно на тех пяти
    минутах, ради которых всё и затевалось. Проверяем оба ряда по отдельности.
    """
    for шаблон in ("признаки: {}/40 — agentic payments",
                   "подтверждения: {}/40 — «agentic payments»: найдено 8"):
        доля = api._progress_fraction("Собираю подтверждения и считаю признаки", 0.0)
        начало = доля
        путь = [доля]
        for n in (1, 10, 20, 30, 40):
            доля = api._progress_fraction(шаблон.format(n), доля)
            путь.append(доля)
        assert путь == sorted(путь), f"полоса поехала назад на {шаблон!r}: {путь}"
        assert путь[2] > начало + 0.1, (
            f"строка {шаблон.format(10)!r} не сдвинула полосу: {путь}")
        assert 0.5 < путь[3] < 0.65, f"середина шага оценена как {путь[3]}"
        assert путь[-1] > 0.9, f"конец шага оценён как {путь[-1]}"


def test_метки_совпадают_со_строками_которые_пишет_конвейер():
    """Метки шагов — это не литература, а ключи к строкам конвейера.

    Ревизия смотрела на прогоны 20.09, где шаг подтверждений писал «признаки:»;
    к 21.09 конвейер завёл второй ряд строк, и полоса про него не знала. Чтобы
    это не повторилось молча, держим метки привязанными к исходникам: строки с
    счётчиком «N/M» в `stage2.py` и `features.py` ищем прямо в коде.
    """
    import app as appmod

    исходники = read(ROOT / "src" / "ws" / "stage2.py") + read(ROOT / "src" / "ws" / "features.py")
    счётчики = set(re.findall(r'progress\(f"([а-яёa-z]+): \{', исходники))
    счётчики |= set(re.findall(r'say\(f"([а-яёa-z]+): \{', исходники))
    assert счётчики, "в конвейере не нашлось ни одной строки прогресса со счётчиком"
    метки = {m for m, _ in appmod.PIPELINE_MARKS}
    for слово in счётчики:
        assert f"{слово}:" in метки, (
            f"конвейер пишет «{слово}: N/M», а в PIPELINE_MARKS такой метки нет — "
            f"полоса на этом шаге стоять будет")


def test_у_метки_с_повтором_доли_участок_не_нулевой():
    """Две метки с одной долей не должны съедать участок друг друга.

    Раньше конец участка брался как «следующая метка по списку». Стоило
    добавить рядом вторую метку с той же долей — и у первой участок становился
    нулевым, то есть счётчик «N/M» внутри неё переставал двигать полосу.
    """
    import app as appmod

    доли = [v for _, v in appmod.PIPELINE_MARKS]
    for i, (метка, доля) in enumerate(appmod.PIPELINE_MARKS):
        дальше = [v for v in доли[i + 1:] if v > доля]
        if not дальше:
            continue
        сдвинулась = appmod._progress_fraction(f"{метка} 1/2", доля)
        assert сдвинулась >= доля, f"метка {метка!r} уводит полосу назад"


# --- .env.example: пример не имеет права понижать настройки стенда ---------

def _env_example() -> dict[str, str]:
    """`.env.example` как словарь: только незакомментированные строки."""
    out: dict[str, str] = {}
    for line in read(ROOT / ".env.example").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _app_defaults() -> dict[str, int]:
    """Значения по умолчанию прямо из app.py — не зависят от окружения запуска."""
    source = read(ROOT / "app.py")
    return {k: int(v) for k, v in re.findall(r'_env_int\("(WS_\w+)",\s*(\d+)', source)}


def test_пример_окружения_совпадает_с_умолчаниями_кода():
    """`cp .env.example .env` не должен молча менять поведение сервиса.

    docker compose читает этот файл ДВАЖДЫ: как `env_file` контейнера и как
    источник подстановок `${VAR:-умолчание}` в самом compose. Поэтому значение
    из примера сильнее умолчания compose, и занижение здесь означает, что
    каждый, кто развернул стенд по README, получил другой стенд.
    """
    пример, умолчания = _env_example(), _app_defaults()
    for имя in ("WS_QUERY_WORKERS", "WS_QUEUE_MAX", "WS_RATE_PER_IP", "WS_RATE_WINDOW_MIN",
                "WS_MAX_QUERY_CHARS"):
        assert имя in пример, f"{имя} пропал из .env.example"
        assert int(пример[имя]) == умолчания[имя], (
            f"{имя}: в .env.example {пример[имя]}, в app.py {умолчания[имя]}")
    # Ключевые значения стенда: их занижение и было аварией (TTL 1440→360
    # обесценивал ночной прогрев к 10:30 МСК, таймаут 1200→600 рвал холодный
    # прогон на 758-й секунде).
    assert int(пример["WS_RESULT_TTL_MIN"]) == умолчания["WS_RESULT_TTL_MIN"] == 1440
    прод = read(ROOT / "deploy" / "docker-compose.prod.yml")
    таймаут = re.search(r"WS_QUERY_TIMEOUT_S:\s*\$\{WS_QUERY_TIMEOUT_S:-(\d+)\}", прод)
    assert таймаут, "в продовом compose нет WS_QUERY_TIMEOUT_S"
    assert int(пример["WS_QUERY_TIMEOUT_S"]) >= int(таймаут.group(1)), (
        "пример окружения понижает предел времени ниже стендового")
    # Пароль базы обязан быть в примере: иначе он остаётся «signals» у всех.
    assert "POSTGRES_PASSWORD" in пример, "в .env.example нет POSTGRES_PASSWORD"


def test_пример_окружения_знает_про_глубокий_режим_по_умолчанию():
    """Предел задания и умолчание режима — одной выкладкой: пример и код совпадают."""
    import app as appmod
    from ws import stage2

    пример, умолчания = _env_example(), _app_defaults()
    assert int(пример["WS_QUERY_TIMEOUT_S"]) == умолчания["WS_QUERY_TIMEOUT_S"] == appmod.QUERY_TIMEOUT_S
    текст = read(ROOT / ".env.example")
    assert "WS_DEEP_DEFAULT=1" in текст, "в примере нет переменной умолчания глубокого режима"
    assert f"WS_DEEP_PIPELINE_S={int(stage2.DEEP_PIPELINE_S)}" in текст
    assert f"WS_CARD_BUDGET_S={int(stage2.CARD_BUDGET_S)}" in текст
    assert f"WS_MAX_CANDIDATES_WIDE={stage2.MAX_CANDIDATES_WIDE}" in текст
    # Продовый compose — тот же предел, что и умолчание кода.
    прод = read(ROOT / "deploy" / "docker-compose.prod.yml")
    таймаут = re.search(r"WS_QUERY_TIMEOUT_S:\s*\$\{WS_QUERY_TIMEOUT_S:-(\d+)\}", прод)
    assert таймаут and int(таймаут.group(1)) == appmod.QUERY_TIMEOUT_S
    for doc in ("README.md", "docs/api.md", "docs/stand.md"):
        assert "WS_DEEP_DEFAULT" in read(ROOT / doc), f"{doc} не знает про умолчание глубокого режима"


def test_пример_окружения_не_отменяет_заслон_прогрева():
    """Прогрев не начинается при коротком окне дедупликации — пример это знает."""
    пример = _env_example()
    unit = read(ROOT / "deploy" / "ws-warmup.service")
    требование = re.search(r"--require-ttl-min\s+(\d+)", unit)
    assert требование, "в ws-warmup.service нет --require-ttl-min"
    assert int(пример["WS_RESULT_TTL_MIN"]) >= int(требование.group(1)), (
        "стенд, поднятый по .env.example, отказал бы собственному ночному прогреву")


def test_в_примере_окружения_нет_заполненных_секретов():
    пример = _env_example()
    for имя in ("YC_API_KEY", "OPENALEX_API_KEY", "GITHUB_TOKEN", "POSTGRES_PASSWORD"):
        assert пример.get(имя, "") == "", f"{имя} в .env.example заполнен"


# --- compose: ротация логов, закреплённые образы, готовность ---------------

def _service_blocks(path: Path) -> dict[str, str]:
    """Секция `services:` compose-файла, разобранная на блоки по сервисам.

    Читаем текстом, а не yaml: продовый файл несёт тег `!reset`, которого
    `yaml.safe_load` не знает (разбор целиком делает `docker compose config`).
    """
    body = read(path)
    section = body.split("\nservices:\n", 1)[1]
    section = re.split(r"\n(?=[a-z]\w*:)", section)[0]      # до следующего ключа верхнего уровня
    blocks: dict[str, str] = {}
    name = None
    for line in section.splitlines():
        hit = re.match(r"^  (\w[\w-]*):\s*$", line)
        if hit:
            name = hit.group(1)
            blocks[name] = ""
        elif name:
            blocks[name] += line + "\n"
    return blocks


def test_логи_докера_ротируются_у_всех_контейнеров():
    """Диск ВМ — 30 ГБ, экспертиза идёт две недели без присмотра."""
    for имя, ожидаем in (("docker-compose.yml", {"api", "web", "worker", "db"}),
                         ("deploy/docker-compose.prod.yml",
                          {"api", "web", "worker", "db", "caddy"})):
        body = read(ROOT / имя)
        assert "max-size" in body and "max-file" in body, f"{имя}: нет ограничений на лог"
        blocks = _service_blocks(ROOT / имя)
        assert ожидаем <= set(blocks), f"{имя}: сервисы {ожидаем - set(blocks)} пропали"
        for сервис in sorted(ожидаем):
            assert "logging:" in blocks[сервис], f"{имя}: у сервиса {сервис} нет ротации логов"


def test_теги_базовых_образов_закреплены():
    """Плавающий тег значит, что жюри соберёт не тот образ, который проверяли мы."""
    образы = re.findall(r"image:\s*(\S+)",
                        read(ROOT / "docker-compose.yml")
                        + read(ROOT / "deploy" / "docker-compose.prod.yml"))
    образы += re.findall(r"^FROM\s+(\S+)", read(ROOT / "Dockerfile"), re.M)
    образы += re.findall(r"^FROM\s+(\S+)", read(ROOT / "web" / "Dockerfile"), re.M)
    assert len(образы) >= 5, "образов не нашлось — проверять нечего"
    for образ in образы:
        тег = образ.split(":", 1)[1] if ":" in образ else ""
        # Минимум две числовые части: `python:3.12-slim` и `caddy:2-alpine`
        # означают «какая версия соберётся — узнаем при сборке».
        assert re.match(r"^\d+\.\d+(\.\d+)?", тег), f"тег {образ} не закреплён до версии"


def test_проверка_контейнера_смотрит_на_готовность():
    """/api/health отдаёт 503 без ключей LLM — контейнер выглядел бы больным."""
    base = read(ROOT / "docker-compose.yml")
    проверка = re.search(r"test: \[\"CMD-SHELL\", \"python -c[^\]]+\]", base)
    assert проверка, "не нашлась проверка контейнера api"
    assert "/api/ready" in проверка.group(0)
    assert "/api/health" not in проверка.group(0)
    сторож = code_only(read(ROOT / "tools" / "stand_watchdog.sh"))
    assert 'URL="${URL:-https://signals.digital-projects.tech/api/ready}"' in сторож, \
        "сторож здоровья всё ещё дёргает /api/health и перезапускает стенд на деградации"


def test_сборка_интерфейса_не_откатывается_на_npm_install():
    body = code_only(read(ROOT / "web" / "Dockerfile"))
    assert "npm ci" in body
    assert "npm install" not in body, (
        "запасной npm install собирает дерево зависимостей, которого никто не проверял")


def test_версия_scikit_learn_совпадает_с_той_которой_записаны_модели():
    """`joblib.load` на другой ветке даёт InconsistentVersionWarning и хуже."""
    import sklearn

    req = read(ROOT / "requirements.txt")
    закреплено = re.search(r"^scikit-learn==([\d.]+)", req, re.M)
    assert закреплено, "версия scikit-learn в requirements.txt не закреплена точно"
    assert закреплено.group(1) == sklearn.__version__, (
        f"в requirements.txt scikit-learn {закреплено.group(1)}, "
        f"а модели data/model/*.joblib записаны {sklearn.__version__}")


# --- Caddy и nginx: заголовки, размер тела, подмена адреса -----------------

def test_caddy_перезаписывает_адрес_клиента():
    body = code_only(read(ROOT / "deploy" / "Caddyfile"))
    assert "header_up X-Forwarded-For {remote_host}" in body, (
        "без перезаписи левый элемент цепочки пишет сам посетитель")


def test_caddy_ограничивает_тело_и_ставит_заголовки_безопасности():
    body = code_only(read(ROOT / "deploy" / "Caddyfile"))
    assert "request_body" in body and "max_size 256KB" in body
    for заголовок in ("Strict-Transport-Security", "X-Content-Type-Options",
                      "X-Frame-Options", "Referrer-Policy", "Permissions-Policy"):
        assert заголовок in body, f"в Caddyfile нет заголовка {заголовок}"
    assert "-Server" in body, "версия сервера уходит наружу"
    # CSP выкатывается отдельно и только после проверки страниц в браузере:
    # она способна молча погасить собранный Vite скрипт.
    assert "Content-Security-Policy" not in body


def test_nginx_прячет_версию_и_ограничивает_тело():
    body = code_only(read(ROOT / "web" / "nginx.conf"))
    assert "server_tokens off;" in body
    assert re.search(r"client_max_body_size\s+256k;", body)
