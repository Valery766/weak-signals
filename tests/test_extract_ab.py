"""A/B извлечения на слепке пула (`tools/overlap/extract_ab.py`) — без сети и ключей.

Скрипт сравнивает редакции промпта извлечения на одних и тех же документах и
решает по критерию плана 24.09, внедрять ли новую. Здесь проверяется, что:

* слепок читается без дублей, тип документа берётся из слепка или по источнику;
* вариант применяет СВОЙ промпт (атрибут экземпляра перекрывает атрибут класса),
  модель закреплена без запасной, время и токены считаются;
* судья видит кандидатов с числом документов и синонимами, вердикт кэшируется
  под своим режимом, ссылка на несуществующего кандидата — «нет»;
* критерий внедрения и отчёт сходятся с метриками.

Модель заглушена подменой `LLM.complete_json`.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from ws.llm import LLM, CallLog

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ab():
    spec = importlib.util.spec_from_file_location("overlap_extract_ab", ROOT / "tools" / "overlap" / "extract_ab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_редакции_промпта_в_скрипте_и_в_сервисе(ab):
    assert set(ab.PROMPTS) == {"v1", "v1.5"}
    # Текущая редакция сервиса — одна из хранимых в скрипте: A/B сравнивает именно её.
    assert ab.current_prompt_name() in ab.PROMPTS
    assert ab.PROMPTS[ab.current_prompt_name()] == LLM.EXTRACT_SYSTEM
    # Обе редакции сохраняют отбор по направлению и форматируются по `{topic}`.
    for text in ab.PROMPTS.values():
        assert "только технологии, относящиеся к направлению «{topic}»" in text
        assert '"name_en"' in text.format(topic="edge")


def test_слепок_читается_без_дублей_и_с_типом_по_источнику(ab, tmp_path):
    pool = tmp_path / "pool.jsonl"
    rows = [
        {"title": "A", "url": "https://a", "snippet": "s", "source": "arXiv", "type": ""},
        {"title": "A2", "url": "https://a", "snippet": "s", "source": "arXiv", "type": ""},   # дубль
        {"title": "B", "url": "https://b", "snippet": "s", "source": "Google News · X", "type": "новость"},
        {"title": "C", "url": "https://c", "snippet": "s", "source": "GitHub", "type": ""},
        {"title": "D", "url": "https://d", "snippet": "s", "source": "EPO", "type": ""},
        {"title": "E", "url": "", "snippet": "s", "source": "Неизвестно"},
    ]
    pool.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\nкривая строка\n", encoding="utf-8")
    docs = ab.load_pool(pool)
    assert [d["title"] for d in docs] == ["A", "B", "C", "D", "E"]
    assert [d["source_type"] for d in docs] == ["препринт", "новость", "код", "патент", "новость"]
    assert [d["title"] for d in ab.load_pool(pool, limit=2)] == ["A", "B"]


def test_метрики_формы(ab):
    docs = [{"title": "Speculative decoding on edge devices", "snippet": ""},
            {"title": "Edge platforms news", "snippet": "edge ai platforms grow"}]
    cands = [
        {"name_en": "speculative decoding", "docs": [0], "aliases": []},
        {"name_en": "edge ai platforms", "docs": [0, 1], "aliases": []},
        {"name_en": "computing", "docs": [1], "aliases": ["edge computing stacks"]},
    ]
    m = ab.form_metrics(cands, docs, {"edge", "computing"})
    assert m["имён"] == 3 and m["имён_из_2_и_более_слов"] == 2 and m["односложных"] == 1
    # «edge ai platforms» — сверх слов направления одна обёртка: зонтик и родовое имя;
    # «computing» — только слово направления: родовое, а зонтиком его не считает
    # `umbrella_name` (у односложного имени признаки шапки), — оно идёт в «односложных».
    assert m["зонтичных"] == 1 and m["родовых"] == 2
    assert m["с_2_и_более_документами"] == 1
    # «speculative decoding» и «edge ai platforms» стоят в своих документах буквально.
    assert m["имя_или_синоним_в_своих_документах"] == 2
    assert m["длина"] == {"1": 1, "2": 1, "3": 1, "4": 0, "5+": 0}


def test_стоимость_по_тарифу(ab):
    assert ab.cost_rub("qwen3.6-35b-a3b", 100_000, 30_000) == 29.0
    assert ab.cost_rub("yandexgpt-5.1", 10_000, 0) == 8.0
    assert ab.cost_rub("неизвестная", 10_000, 10_000) == 0.0


def test_контроль_по_словам_термина(ab):
    docs = [{"title": "Orbital edge computing takes off", "snippet": ""},
            {"title": "Edge computing news", "snippet": "nothing orbital here but computing"},
            {"title": "Satellites", "snippet": "orbital data centers"}]
    assert ab.keyword_hits({"query_en": "orbital edge computing"}, docs) == 2
    assert ab.keyword_hits({"query_en": "the"}, docs) == 0


def _pool_docs(n: int) -> list[dict]:
    return [{"title": f"Doc {i} about speculative decoding", "snippet": "text", "source_type": "новость",
             "url": f"https://x/{i}"} for i in range(1, n + 1)]


def test_вариант_применяет_свой_промпт_и_считает_время(ab, monkeypatch):
    seen: list[str] = []

    def fake_json(self, step, system, user, max_tokens=3000, use_cache=True):
        seen.append(system)
        numbers = [int(n) for n in re.findall(r"^(\d+)\. ", user, re.M)]
        self.calls.append(CallLog(step=step, model="m", tokens_in=100, tokens_out=30, latency_ms=5))
        item = {"name_en": "Speculative Decoding", "name_ru": "спекулятивное декодирование",
                "docs": numbers, "aliases": ["draft model decoding"], "companies": []}
        if "term_in_doc" in system:
            item["term_in_doc"] = "on-device speculative decoding"
        return [item, {"name_en": "edge ai", "name_ru": "периферийный ИИ", "docs": numbers[:1]}]

    monkeypatch.setattr(LLM, "complete_json", fake_json)
    monkeypatch.setenv("YC_API_KEY", "k")
    monkeypatch.setenv("YC_FOLDER_ID", "f")
    docs = _pool_docs(4)
    r = ab.run_variant("qwen3.6-35b-a3b:v1.5", docs, "периферийные вычисления", {"edge", "computing"},
                       batch=2, workers=1)
    assert seen and all(s == ab.PROMPTS["v1.5"].format(topic="периферийные вычисления") for s in seen)
    assert r["model"] == "qwen3.6-35b-a3b" and r["prompt"] == "v1.5"
    assert r["обращений"] == 2 and r["токены"] == {"вход": 200, "выход": 60, "макс_выход_на_вызов": 30}
    assert r["рубли"] == round((200 * 0.2 + 60 * 0.3) / 1000, 2)
    assert r["время_с"] >= 0
    assert [c["name_en"] for c in r["raw"]] == ["speculative decoding", "edge ai"]
    assert r["raw"][0]["aliases"][0] == "on-device speculative decoding"   # `term_in_doc` первым
    assert r["склеенных"]["имён"] == 2 and r["склеенных"]["зонтичных"] == 1
    # Промпт класса не тронут: подмена живёт на экземпляре.
    assert LLM.EXTRACT_SYSTEM == ab.PROMPTS[ab.current_prompt_name()]


def test_неизвестная_редакция_промпта_останавливает_прогон(ab, monkeypatch):
    monkeypatch.setenv("YC_API_KEY", "k")
    monkeypatch.setenv("YC_FOLDER_ID", "f")
    with pytest.raises(SystemExit):
        ab.run_variant("qwen3.6-35b-a3b:v9", _pool_docs(1), "t", set(), batch=1, workers=1)


class _Judge:
    def __init__(self):
        self.prompts: list[tuple[str, str]] = []
        self.calls: list = []
        self.model = "yandexgpt-5.1"

    def complete_json(self, step, system, user, max_tokens=3000, use_cache=True):
        self.prompts.append((system, user))
        return {"pos-001": 1, "pos-002": 99, "pos-003": None}


SIGNALS = [{"id": "pos-001", "query_en": "speculative decoding", "name": "СД", "name_en": "SD", "why": "w"},
           {"id": "pos-002", "query_en": "event cameras", "name": "СК", "name_en": "EC", "why": "w"},
           {"id": "pos-003", "query_en": "orbital edge", "name": "ОП", "name_en": "OE", "why": "w"}]


def test_судья_видит_кандидатов_и_кэширует_вердикт(ab, tmp_path):
    cands = [{"name_en": "edge ai", "name_ru": "периферийный ИИ", "docs": [0], "aliases": []},
             {"name_en": "speculative decoding", "name_ru": "спекулятивное декодирование", "docs": [0, 1, 2],
              "aliases": ["draft model decoding", "a", "b", "c"]}]
    judge = _Judge()
    cache = tmp_path / "judge_cache.json"
    got = ab.judge_candidates(judge, "Edge", SIGNALS, cands, cache)
    system, user = judge.prompts[-1]
    # Кандидаты — по убыванию числа документов, с числом документов и не более чем тремя синонимами.
    assert "1. спекулятивное декодирование (speculative decoding) [3 док.; draft model decoding, a, b]" in user
    assert "2. периферийный ИИ (edge ai) [1 док.]" in user
    assert "Кандидаты (номер — кандидат" in user and "ТОП нет" in system
    assert got["verdict"] == {"pos-001": 1, "pos-002": None, "pos-003": None} and got["cached"] is False
    assert got["rows"][0]["name_en"] == "speculative decoding"
    again = ab.judge_candidates(judge, "Edge", SIGNALS, cands, cache)
    assert again["cached"] is True and len(judge.prompts) == 1
    store = json.loads(cache.read_text(encoding="utf-8"))
    assert len(store) == 1


def test_критерий_внедрения_и_отчёт(ab):
    docs = _pool_docs(3)
    base = {"variant": "m:v1", "время_с": 10.0, "обращений": 2, "токены": {"вход": 1, "выход": 1}, "рубли": 0.1,
            "извлечение": {"не разобрано пакетов": 0}, "сырых": {"имён": 3},
            "склеенных": {"имён": 3, "имён_из_2_и_более_слов": 2, "односложных": 1, "зонтичных": 1,
                          "с_2_и_более_документами": 1, "имя_или_синоним_в_своих_документах": 1},
            "найдено": {"pos-001": {"name_en": "speculative decoding", "docs": 3}}}
    new = json.loads(json.dumps(base))
    new.update(variant="m:v1.5", время_с=12.5)
    new["склеенных"].update({"имён_из_2_и_более_слов": 4, "зонтичных": 1})
    new["найдено"]["pos-002"] = {"name_en": "event based vision sensors", "docs": 2}
    cmp_ = ab.compare(base, new)
    assert cmp_["внедрять"] is True and cmp_["рост_времени"] == 0.25
    text = ab.report("Edge", [base, new], SIGNALS, docs)
    assert "| m:v1.5 | 12.5 |" in text and "2 из 3 |" in text
    assert "| `pos-002` | event cameras | 0 | — | event based vision sensors (2 док.) |" in text
    assert "Сигналов прибавилось: 1 (pos-002); пропало: 0." in text
    assert "**Итог: внедрять.**" in text
    # Время выросло больше допустимого — не внедрять, даже если имена лучше.
    new["время_с"] = 14.0
    assert ab.compare(base, new)["внедрять"] is False
    assert "**Итог: НЕ внедрять.**" in ab.report("Edge", [base, new], SIGNALS, docs)
