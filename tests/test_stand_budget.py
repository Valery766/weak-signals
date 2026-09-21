"""Ночной страж бюджетов: жюри не должно узнавать об исчерпании из пустой выдачи.

Стенд работает без нас с 30.09 по 14.10. Бюджеты за это время кончаются:
дневной лимит ключа OpenAlex — 10 000 кредитов, одна область стоит около
тысячи; адрес ВМ Google банит за объём обращений. Раньше про это узнавали
постфактум, по обеднённой выдаче. Теперь раз в час `tools/stand_budget.py`
спрашивает стенд и сам OpenAlex и пишет вердикт в лог стенда — понятным
текстом и с ответом «что делать».

Здесь проверяется то, за что страж отвечает:

* исчерпанный ключ и бан адреса названы тревогой, а не строчкой статистики;
* в тексте есть цифры (остаток, срок сброса) и указание, что делать;
* штатная работа тревогой не объявляется;
* лог не зарастает: один и тот же вердикт каждый час не повторяется, но
  отметка «проверка идёт» появляется, чтобы пустой лог не читался как
  «страж умер»;
* код выхода отличает «всё хорошо» от «есть деградация» и от «стенд молчит».

Сети нет: тело `/api/health` и заголовки OpenAlex задаёт тест.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    """Модуль из tools/ — он не пакет, поэтому грузим по пути."""
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


guard = _load("stand_budget", ROOT / "tools" / "stand_budget.py")


# --- тела ответов ----------------------------------------------------------

def health_body(**kw) -> dict:
    """Здоровый стенд; поверх накладывается то, что нужно тесту."""
    body = {
        "status": "ok",
        "версия": "abc1234",
        "источники": {
            "openalex": {"доступен": True, "причина": None, "ключ_есть": True, "режим": "ключ"},
            "gnews": {"название": "Google News", "доступен": True, "обращений": 22,
                      "отказов": 0, "доля_отказов": 0.0, "причина": None},
        },
        "расход": {
            "окно": "с запуска процесса",
            "источники": {
                "openalex": {"название": "OpenAlex", "обращений": 310, "кредитов": 1870,
                             "рублей": 18.7,
                             "бюджет": {"остаток_кредитов": 8130, "сброс_через_с": 43200,
                                        "режим": "ключ", "исчерпан": False}},
                "yandex": {"название": "Яндекс.Поиск", "обращений": 34, "рублей": 16.66,
                           "бюджет": {"на_запрос": 40, "включён": True}},
            },
            "итого": {"обращений": 344, "кредитов": 1870, "рублей": 35.36},
        },
    }
    for key, value in kw.items():
        body[key] = value
    return body


def без_бюджета(body: dict) -> dict:
    """Стенд старой версии: раздела «расход» в ответе ещё нет."""
    body.pop("расход", None)
    return body


# --- OpenAlex --------------------------------------------------------------

def test_исчерпанный_ключ_это_тревога():
    body = health_body()
    body["источники"]["openalex"] = {
        "доступен": False, "ключ_есть": True,
        "причина": "HTTP 429 «Insufficient budget» — исчерпан бюджет ключа OPENALEX_API_KEY",
    }
    body["расход"]["источники"]["openalex"]["бюджет"] = {"остаток_кредитов": 0,
                                                         "сброс_через_с": 80647}

    вердикт = guard.openalex_verdict(body)

    assert вердикт["уровень"] == guard.ALARM
    assert "исчерпан бюджет ключа" in вердикт["текст"]
    assert "22 ч 24 мин" in вердикт["текст"], "срок сброса должен быть человеческим"
    assert "Что делать:" in вердикт["текст"]
    assert "arXiv" in вердикт["текст"], "цена отказа — два самых сильных признака"


def test_анонимный_пул_это_внимание_а_не_норма():
    """Пул отвечает, но его бюджет вдесятеро меньше — это режим доживания."""
    body = health_body()
    body["источники"]["openalex"] = {"доступен": True, "ключ_есть": True,
                                     "режим": "анонимный пул",
                                     "деградация": "бюджет ключа исчерпан"}

    вердикт = guard.openalex_verdict(body)

    assert вердикт["уровень"] == guard.WARN
    assert "анонимном пуле" in вердикт["текст"] and "1 000 кредитов" in вердикт["текст"]


def test_малый_остаток_назван_до_того_как_кончится():
    """Тысяча кредитов — это один запрос жюри: говорить надо сейчас, а не при нуле."""
    body = health_body()
    body["расход"]["источники"]["openalex"]["бюджет"] = {"остаток_кредитов": 600,
                                                         "сброс_через_с": 3600}

    вердикт = guard.openalex_verdict(body)

    assert вердикт["уровень"] == guard.WARN
    assert "600 кредитов" in вердикт["текст"] and "один запрос жюри" in вердикт["текст"]


def test_живой_бюджет_тревогой_не_объявляется():
    вердикт = guard.openalex_verdict(health_body())
    assert вердикт["уровень"] == guard.OK
    assert "8130" in вердикт["текст"]


def test_прямой_опрос_главнее_памяти_стенда():
    """Контейнер перезапустили — стенд про бюджет ещё ничего не знает, OpenAlex знает."""
    body = без_бюджета(health_body())
    probe = {"код": 429, "остаток_кредитов": 0, "сброс_через_с": 7200}

    вердикт = guard.openalex_verdict(body, probe)

    assert вердикт["уровень"] == guard.ALARM
    assert "0 кредитов" in вердикт["текст"] and "2 ч 0 мин" in вердикт["текст"]


def test_неизвестный_остаток_не_выдаётся_за_хороший():
    """Нет ни слова от источника — это повод проверить руками, а не успокоиться."""
    вердикт = guard.openalex_verdict(без_бюджета(health_body()))
    assert вердикт["уровень"] == guard.WARN
    assert "не сообщил остаток" in вердикт["текст"]


def test_заголовки_опенальекса_читаются_в_кредиты():
    class Headers(dict):
        pass

    прочитано = guard.read_openalex_headers(
        Headers({"x-ratelimit-remaining-usd": "0.4231", "x-ratelimit-limit-usd": "1",
                 "x-ratelimit-prepaid-remaining-usd": "3.5", "x-ratelimit-reset": "80647"}), 200)

    assert прочитано["остаток_кредитов"] == 4231
    assert прочитано["лимит_кредитов"] == 10000
    assert прочитано["предоплата_долларов"] == 3.5
    assert прочитано["сброс_через_с"] == 80647


# --- Google News -----------------------------------------------------------

def test_бан_адреса_это_тревога_и_совет_не_трогать():
    body = health_body()
    body["источники"]["gnews"] = {
        "название": "Google News", "доступен": False, "обращений": 281, "отказов": 6,
        "доля_отказов": 0.021,
        "причина": "Google закрыл доступ адресу ВМ: страница «Sorry» про автоматические запросы",
    }

    вердикт = guard.gnews_verdict(body)

    assert вердикт["уровень"] == guard.ALARM and вердикт["код"] == "gnews_бан"
    assert "ничего не перезапускать" in вердикт["текст"]


def test_отказы_через_раз_это_внимание():
    body = health_body()
    body["источники"]["gnews"].update({"отказов": 40, "обращений": 100, "доля_отказов": 0.4,
                                       "причина": "HTTP 503"})
    assert guard.gnews_verdict(body)["уровень"] == guard.WARN


def test_редкие_отказы_не_поднимают_тревогу():
    assert guard.gnews_verdict(health_body())["уровень"] == guard.OK


# --- Яндекс.Поиск ----------------------------------------------------------

def test_рубли_яндекса_попадают_в_отметку():
    вердикт = guard.yandex_verdict(health_body())
    assert вердикт["уровень"] == guard.OK and "16.66 ₽" in вердикт["текст"]


def test_выключенный_яндекс_это_внимание():
    body = health_body()
    body["расход"]["источники"]["yandex"]["бюджет"]["включён"] = False
    вердикт = guard.yandex_verdict(body)
    assert вердикт["уровень"] == guard.WARN and "YC_API_KEY" in вердикт["текст"]


# --- итог и код выхода -----------------------------------------------------

def test_итог_по_худшему_вердикту():
    rows = [{"уровень": guard.OK}, {"уровень": guard.WARN}, {"уровень": guard.ALARM}]
    assert guard.worst(rows) == guard.ALARM
    assert guard.exit_code(guard.ALARM) == 1
    assert guard.exit_code(guard.OK) == 0


# --- лог и повторы ---------------------------------------------------------

class FakeStand:
    """Двойник стенда: отдаёт заранее заданный ответ `/api/health`."""

    base = "https://stand.test"

    def __init__(self, body: dict, status: int = 200) -> None:
        self._reply = type("Reply", (), {"status": status, "data": body, "text": json.dumps(body),
                                         "seconds": 0.0})()

    def health(self):
        return self._reply


def test_один_и_тот_же_вердикт_не_повторяется_каждый_час(tmp_path):
    """За две недели это 336 одинаковых строк — настоящая перемена в них потеряется."""
    body = health_body()
    body["источники"]["openalex"] = {"доступен": False, "ключ_есть": True,
                                     "причина": "HTTP 429 «Insufficient budget»"}
    journal = guard.Journal(str(tmp_path / "budget.log"))
    state = tmp_path / "budget.state"
    stand = FakeStand(body)

    first = guard.check(stand, journal, state, beat_hours=99)
    second = guard.check(stand, journal, state, beat_hours=99)

    строки = (tmp_path / "budget.log").read_text(encoding="utf-8").splitlines()
    assert len([s for s in строки if "исчерпан бюджет ключа" in s]) == 1
    assert first["итог"] == guard.ALARM and second["итог"] == guard.ALARM
    assert first["выход"] == 1


def test_перемена_состояния_попадает_в_лог(tmp_path):
    journal = guard.Journal(str(tmp_path / "budget.log"))
    state = tmp_path / "budget.state"

    guard.check(FakeStand(health_body()), journal, state, beat_hours=99)
    сломанный = health_body()
    сломанный["источники"]["openalex"] = {"доступен": False, "ключ_есть": True,
                                          "причина": "HTTP 429 «Insufficient budget»"}
    guard.check(FakeStand(сломанный), journal, state, beat_hours=99)

    текст = (tmp_path / "budget.log").read_text(encoding="utf-8")
    assert "исчерпан бюджет ключа" in текст


def test_отметка_проверки_появляется_даже_когда_всё_спокойно(tmp_path):
    """Пустой лог не должен означать «страж умер»."""
    journal = guard.Journal(str(tmp_path / "budget.log"))
    state = tmp_path / "budget.state"
    stand = FakeStand(health_body())

    guard.check(stand, journal, state, beat_hours=0)
    guard.check(stand, journal, state, beat_hours=0)

    строки = (tmp_path / "budget.log").read_text(encoding="utf-8").splitlines()
    assert sum(1 for s in строки if "проверка идёт" in s) >= 1


def test_молчащий_стенд_это_отдельный_код_выхода(tmp_path):
    journal = guard.Journal(str(tmp_path / "budget.log"))
    итог = guard.check(FakeStand({}, status=0), journal, tmp_path / "budget.state")

    assert итог["выход"] == 2 and итог["итог"] == guard.ALARM
    assert "стенд не ответил" in (tmp_path / "budget.log").read_text(encoding="utf-8")


def test_деградация_стенда_проверку_не_срывает(tmp_path):
    """`/api/health` отдаёт 503 при degraded — бюджеты при этом проверить можно."""
    journal = guard.Journal(str(tmp_path / "budget.log"))
    итог = guard.check(FakeStand(health_body(status="degraded"), status=503), journal,
                       tmp_path / "budget.state")
    assert итог["выход"] == 0 and итог["вердикты"]


def test_страж_не_ходит_в_сеть_без_ключа(tmp_path, monkeypatch):
    """Прямой опрос OpenAlex стоит кредит — без ключа его быть не должно."""
    monkeypatch.setattr(guard, "probe_openalex",
                        lambda *a, **k: pytest.fail("страж пошёл в сеть без ключа"))
    guard.check(FakeStand(health_body()), guard.Journal(str(tmp_path / "budget.log")),
                tmp_path / "budget.state")


def test_остаток_анонимного_пула_не_выдаётся_за_остаток_ключа():
    """У ключа 10 000 кредитов в сутки, у пула 1 000 — путать их нельзя.

    «Остаток 543 из 10 000» про пул успокаивает ровно в тот момент, когда
    успокаивать нельзя: на самом деле осталась половина запасного бюджета.
    """
    body = без_бюджета(health_body())
    body["расход"] = {"источники": {"openalex": {"кредитов": 2, "бюджет": {
        "режим": "анонимный пул", "остаток_кредитов": 543, "лимит_кредитов": 1000,
        "сброс_через_с": 78260, "исчерпан": False}}}}

    вердикт = guard.openalex_verdict(body)

    assert вердикт["уровень"] == guard.WARN
    assert "543 из 1000" in вердикт["текст"]
    assert "543 из 10000" not in вердикт["текст"]


def test_отказ_на_пуле_называет_оба_бюджета():
    body = health_body()
    body["источники"]["openalex"] = {"доступен": False, "ключ_есть": True,
                                     "режим": "анонимный пул",
                                     "причина": "HTTP 429 «Insufficient budget»"}
    вердикт = guard.openalex_verdict(body)
    assert "оба бюджета" in вердикт["текст"] and "анонимного пула" in вердикт["текст"]


def test_предоплата_не_объявляется_тревогой():
    """Дневной лимит выбран, но на ключе предоплата — источник работает."""
    body = health_body()
    body["расход"]["источники"]["openalex"]["бюджет"] = {"остаток_кредитов": 0,
                                                         "сброс_через_с": 52497}
    probe = {"код": 200, "остаток_кредитов": 0, "лимит_кредитов": 10000,
             "предоплата_долларов": 4.38, "сброс_через_с": 52497}

    вердикт = guard.openalex_verdict(body, probe)

    assert вердикт["уровень"] == guard.OK
    assert "предоплата" in вердикт["текст"] and "43800" in вердикт["текст"]
    assert "без научных признаков" not in вердикт["текст"]


def test_малая_предоплата_это_внимание():
    body = health_body()
    body["расход"]["источники"]["openalex"]["бюджет"] = {"остаток_кредитов": 0,
                                                         "сброс_через_с": 1000}
    probe = {"код": 200, "остаток_кредитов": 0, "лимит_кредитов": 10000,
             "предоплата_долларов": 0.4, "сброс_через_с": 1000}
    вердикт = guard.openalex_verdict(body, probe)
    assert вердикт["уровень"] == guard.WARN
    assert "пополнить" in вердикт["текст"]
