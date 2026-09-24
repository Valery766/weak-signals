"""Судья по смыслу (`tools/overlap/judge.py`): две цифры и кэш без смешения режимов.

Заказчик сверяет ТОП-15 со своим реестром по смыслу, и наш замер повторяет
это языковой моделью. У позиции выдачи, кроме имени, есть сведённые имена
(`merged_names`) — их показывает интерфейс строкой «те же названия», а судья
до 24.09 не видел. Здесь проверяется, что:

* в прежнем режиме судья получает ровно то, что раньше, — содержимое запроса
  (и ключ кэша) не изменилось, старые вердикты в кэше действительны;
* в режиме со сведёнными именами они уходят судье при позиции, а у запроса
  свой ключ кэша — вердикты двух режимов не подменяют друг друга;
* сводка несёт обе цифры и разницу между ними поимённо.

Модель заглушена; сети и ключей нет.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def judge():
    spec = importlib.util.spec_from_file_location("overlap_judge", ROOT / "tools" / "overlap" / "judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _result() -> dict:
    """Ответ сервиса: две позиции ТОП (у второй — сведённое имя) и одна ниже ТОП."""
    return {
        "trends": [
            {"rank": 1, "name_en": "orbital data centers", "name_ru": "орбитальные ЦОД",
             "card": {"description": "Вычисления на орбите. Ещё фраза."}},
            {"rank": 2, "name_en": "asynchronous federated learning", "name_ru": "асинхронное ФО",
             "card": {"description": "Обучение без сбора данных."},
             "merged_names": ["federated learning aggregation", "asynchronous federated learning",
                              "edge native federated learning"]},
        ],
        "also_included": [
            {"rank": 3, "name_en": "ai native orchestration", "name_ru": "оркестрация ИИ",
             "merged_names": ["edge orchestration for ai"]},
        ],
    }


SIGNALS = [
    {"id": "pos-018", "area": "Edge", "query_en": "orbital edge computing", "name": "Орбитальные вычисления",
     "name_en": "Orbital edge computing", "why": "мало игроков"},
    {"id": "pos-019", "area": "Edge", "query_en": "federated learning aggregation", "name": "Агрегация ФО",
     "name_en": "Federated learning aggregation", "why": "растёт"},
    {"id": "pos-020", "area": "Edge", "query_en": "edge orchestration", "name": "Оркестрация периферии",
     "name_en": "Edge orchestration", "why": "новое"},
]


def test_позиции_без_сведённых_имён_как_раньше(judge):
    rows = judge.positions(_result())
    assert [r["n"] for r in rows] == [1, 2, 3]
    assert [r["top"] for r in rows] == [True, True, False]
    assert all(r["merged"] == [] for r in rows)
    # Описание — первая фраза карточки, как и раньше.
    assert rows[0]["desc"] == "Вычисления на орбите"


def test_позиции_со_сведёнными_именами_несут_их_без_дублей(judge):
    rows = judge.positions(_result(), merged=True)
    assert rows[0]["merged"] == []
    # Само имя позиции среди сведённых не повторяется.
    assert rows[1]["merged"] == ["federated learning aggregation", "edge native federated learning"]
    assert rows[2]["merged"] == ["edge orchestration for ai"]


class _Model:
    """Судья-заглушка: находит сигнал по буквальному вхождению термина в текст позиции."""

    def __init__(self):
        self.prompts: list[tuple[str, str]] = []
        self.calls: list = []            # лог вызовов, как у `ws.llm.LLM`

    def complete_json(self, step, system, user, max_tokens=3000, use_cache=True):
        self.prompts.append((system, user))
        lines = [ln for ln in user.split("\n") if ln[:1].isdigit()]
        out = {}
        for s in SIGNALS:
            out[s["id"]] = None
            for ln in lines:
                if s["query_en"] in ln:
                    out[s["id"]] = int(ln.split(".")[0])
                    break
        return out


def _old_payload_key(area: str, rows: list[dict]) -> str:
    """Ключ кэша в том виде, как его считал judge.py до 24.09."""
    payload = {"area": area,
               "signals": [{"id": s["id"], "term": s.get("query_en"), "name": s.get("name"),
                            "name_en": s.get("name_en"), "why": (s.get("why") or "")[:220]} for s in SIGNALS],
               "positions": [{"n": r["n"], "name_en": r["name_en"], "name_ru": r["name_ru"],
                              "desc": r["desc"]} for r in rows]}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def test_прежний_режим_не_меняет_запрос_и_ключ_кэша(judge, tmp_path):
    cache = tmp_path / "judge_cache.json"
    model = _Model()
    rows = judge.positions(_result())
    verdict = judge.ask(model, "Edge", SIGNALS, rows, cache, force=False)
    assert verdict == {"pos-018": None, "pos-019": None, "pos-020": None}
    system, user = model.prompts[-1]
    assert "те же названия" not in user and "те же названия" not in system
    # Ключ — тот же, что у старого скрипта: старые вердикты в кэше остаются в силе.
    store = json.loads(cache.read_text(encoding="utf-8"))
    assert list(store) == [_old_payload_key("Edge", rows)]


def test_режим_со_сведёнными_именами_показывает_их_судье(judge, tmp_path):
    cache = tmp_path / "judge_cache.json"
    model = _Model()
    rows = judge.positions(_result(), merged=True)
    verdict = judge.ask(model, "Edge", SIGNALS, rows, cache, force=False, merged=True)
    system, user = model.prompts[-1]
    assert "2. асинхронное ФО (asynchronous federated learning) — Обучение без сбора данных; " \
           "те же названия: federated learning aggregation, edge native federated learning" in user
    assert "3. оркестрация ИИ (ai native orchestration); те же названия: edge orchestration for ai" in user
    assert "те же названия" in system
    # Сигнал найден по сведённому имени — и в ТОП (№2), и ниже ТОП (№3).
    assert verdict == {"pos-018": None, "pos-019": 2, "pos-020": 3}


def test_кэш_не_смешивает_режимы(judge, tmp_path):
    """Тема без единого сведённого имени: запросы двух режимов всё равно лежат под разными ключами."""
    res = _result()
    for r in res["trends"] + res["also_included"]:
        r.pop("merged_names", None)
    cache = tmp_path / "judge_cache.json"
    model = _Model()
    plain = judge.ask(model, "Edge", SIGNALS, judge.positions(res), cache, force=False)
    merged = judge.ask(model, "Edge", SIGNALS, judge.positions(res, merged=True), cache, force=False, merged=True)
    assert plain == merged
    assert len(model.prompts) == 2
    assert len(json.loads(cache.read_text(encoding="utf-8"))) == 2
    # Повтор — из кэша, без обращения к модели.
    judge.ask(model, "Edge", SIGNALS, judge.positions(res, merged=True), cache, force=False, merged=True)
    assert len(model.prompts) == 2


def test_ссылка_на_несуществующую_позицию_считается_как_нет(judge, tmp_path):
    class Wild:
        def complete_json(self, *a, **kw):
            return {"pos-018": 99, "pos-019": "два", "pos-020": 1}

    rows = judge.positions(_result())
    verdict = judge.ask(Wild(), "Edge", SIGNALS, rows, tmp_path / "c.json", force=False)
    assert verdict == {"pos-018": None, "pos-019": None, "pos-020": 1}


def test_сводка_несёт_обе_цифры(judge, tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    out.mkdir()
    (out / "Edge.json").write_text(json.dumps(_result(), ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(judge.knowledge, "signals", lambda: tuple(SIGNALS))
    monkeypatch.setattr(judge.knowledge, "areas", lambda: ["Edge"])

    class Fake(_Model):
        available = True

    monkeypatch.setattr(judge, "LLM", Fake)
    judge.main([str(out), "--cache", str(tmp_path / "cache.json")])

    summary = json.loads((out / "judge.json").read_text(encoding="utf-8"))
    assert len(summary) == 1 and summary[0]["area"] == "Edge"
    # Основные поля — прежний режим: их читают старые скрипты разбора.
    assert (summary[0]["in_top"], summary[0]["below_top"], summary[0]["missing"]) == (0, 0, ["pos-018", "pos-019", "pos-020"])
    merged = summary[0]["merged"]
    assert (merged["in_top"], merged["below_top"], merged["missing"]) == (1, 1, ["pos-018"])
    assert merged["pairs"] == {"pos-019": "asynchronous federated learning", "pos-020": "ai native orchestration"}
    assert merged["gained_top"] == ["pos-019"] and merged["lost_top"] == []

    md = (out / "judge.md").read_text(encoding="utf-8")
    assert "в ТОП-15 (без сведённых имён)" in md and "в ТОП-15 (со сведёнными именами)" in md
    assert "| Edge | 3 | 0 из 2 | 0% | 0 | 3 | 1 из 2 | 50% | 1 | 1 |" in md
    assert "| **всего** | **3** | **0 из 2** | **0%** | **0** | **3** | **1 из 2** | **50%** | **1** | **1** |" in md
    assert "Со сведёнными именами: в ТОП прибавилось 1 (pos-019), убыло 0." in md
    assert "(те же названия: federated learning aggregation, edge native federated learning)" in md
    printed = capsys.readouterr().out
    assert "Итого в ТОП-15 (без сведённых имён): 0 из 3" in printed
    assert "Итого в ТОП-15 (со сведёнными именами): 1 из 3" in printed


def test_только_прежний_режим_даёт_старую_форму(judge, tmp_path, monkeypatch):
    out = tmp_path / "run"
    out.mkdir()
    (out / "Edge.json").write_text(json.dumps(_result(), ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(judge.knowledge, "signals", lambda: tuple(SIGNALS))

    class Fake(_Model):
        available = True

    monkeypatch.setattr(judge, "LLM", Fake)
    judge.main([str(out), "--areas", "Edge", "--mode", "plain", "--cache", str(tmp_path / "cache.json")])
    summary = json.loads((out / "judge.json").read_text(encoding="utf-8"))
    assert "merged" not in summary[0]
    md = (out / "judge.md").read_text(encoding="utf-8")
    assert "со сведёнными именами)" not in md.split("\n")[4]
