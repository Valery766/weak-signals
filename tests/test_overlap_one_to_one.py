"""Строгое соответствие сигналов и рангов: свежий ответ, старый кэш и сводка.

Все ответы модели синтетические; кэш и отчёты создаются только в tmp_path.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = [{"id": f"pos-{i:03}", "area": "Edge", "query_en": f"signal {i}"}
           for i in range(1, 5)]
INVALID_RANKS = [True, False, 1.5, 1.0, "1", "1.5", "unknown", 0, -1, 99, [], {}]


@pytest.fixture(scope="module")
def judge():
    spec = importlib.util.spec_from_file_location("overlap_one_to_one", ROOT / "tools/overlap/judge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows():
    return [{"n": n, "name_en": f"technology {n}", "name_ru": f"Технология {n}",
             "desc": "Описание", "top": n < 3, "merged": []} for n in range(1, 4)]


class Model:
    available = True

    def __init__(self, response):
        self.response = response
        self.prompts = []
        self.calls = []

    def complete_json(self, *args, **kwargs):
        self.prompts.append((args, kwargs))
        return self.response


def _seed_cache(cache, response, rows, merged=False):
    """Старый ключ и плоская карта назначений, без новой обёртки/версии."""
    payload = {"area": "Edge",
               "signals": [{"id": s["id"], "term": s.get("query_en"), "name": s.get("name"),
                            "name_en": s.get("name_en"), "why": ""} for s in SIGNALS],
               "positions": [{"n": r["n"], "name_en": r["name_en"], "name_ru": r["name_ru"],
                              "desc": r["desc"], **({"merged": r["merged"]} if merged else {})}
                             for r in rows]}
    if merged:
        payload["mode"] = "merged_names"
    key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    cache.write_text(json.dumps({key: response}), encoding="utf-8")
    return key


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("rank", [1, 3])
@pytest.mark.parametrize("cached", [False, True])
def test_duplicate_assignments_are_ambiguous_on_fresh_and_cached_paths(judge, tmp_path, merged, rank, cached):
    rows = _rows()
    free = [r["n"] for r in rows if r["n"] != rank]
    raw = dict(zip([s["id"] for s in SIGNALS], [rank, rank, *free]))
    cache = tmp_path / "cache.json"
    model = Model(raw)
    if cached:
        _seed_cache(cache, raw, rows, merged)
        before = cache.read_bytes()
    verdict = judge.ask(model, "Edge", SIGNALS, rows, cache, force=False, merged=merged)
    assert verdict == {"pos-001": None, "pos-002": None, "pos-003": free[0], "pos-004": free[1]}
    assert len(model.prompts) == int(not cached)
    if cached:
        assert cache.read_bytes() == before
    # Исходные конфликты остаются в кэше, чтобы повтор не превращал их в обычное «нет».
    assert list(json.loads(cache.read_text()).values()) == [raw]
    repeat = judge.ask(model, "Edge", SIGNALS, rows, cache, force=False, merged=merged)
    first = judge.tally(SIGNALS, rows, verdict)
    second = judge.tally(SIGNALS, rows, repeat)
    assert first == second
    assert first["in_top"] == (1 if rank == 1 else 2)
    assert first["below_top"] == (1 if rank == 1 else 0)
    assert first["missing"] == ["pos-001", "pos-002"]
    assert first["ambiguous"] == [{"rank": rank, "signals": ["pos-001", "pos-002"],
                                   "reason": "duplicate_assignment"}]
    assert first["invalid"] == {}
    assert len(model.prompts) == int(not cached)


def test_direct_tally_cannot_inflate_counts_or_choose_an_arbitrary_winner(judge):
    raw = {"pos-001": 1, "pos-002": 1, "pos-003": 1, "pos-004": 3, "unknown-signal": 3}
    counted = judge.tally(SIGNALS, _rows(), raw)
    assert (counted["in_top"], counted["below_top"]) == (0, 1)
    assert counted["pairs"] == {"pos-004": "technology 3"}
    assert counted["missing"] == ["pos-001", "pos-002", "pos-003"]
    assert counted["ambiguous"][0]["signals"] == counted["missing"]
    # Перестановка сигналов не выбирает другого победителя.
    reverse = judge.tally(list(reversed(SIGNALS)), _rows(), raw)
    assert reverse["pairs"] == counted["pairs"]
    assert raw["pos-001"] == raw["pos-002"] == raw["pos-003"] == 1


@pytest.mark.parametrize("merged", [False, True])
def test_valid_mapping_and_legacy_cache_shape_are_unchanged(judge, tmp_path, merged):
    raw = {"pos-001": 1, "pos-002": 2, "pos-003": 3, "pos-004": None}
    cache = tmp_path / "cache.json"
    key = _seed_cache(cache, raw, _rows(), merged)
    before = cache.read_bytes()
    model = Model(raw)
    cached = judge.ask(model, "Edge", SIGNALS, _rows(), cache, force=False, merged=merged)
    assert cached == raw and not model.prompts
    assert cache.read_bytes() == before
    fresh = judge.ask(model, "Edge", SIGNALS, _rows(), cache, force=True, merged=merged)
    assert fresh == raw and len(model.prompts) == 1
    assert json.loads(cache.read_text()) == {key: raw}
    counted = judge.tally(SIGNALS, _rows(), fresh)
    assert (counted["in_top"], counted["below_top"]) == (2, 1)
    assert counted["pairs"] == {"pos-001": "technology 1", "pos-002": "technology 2",
                                "pos-003": "technology 3"}
    assert counted["missing"] == ["pos-004"]
    assert counted["ambiguous"] == [] and counted["invalid"] == {}


@pytest.mark.parametrize("rank", INVALID_RANKS)
@pytest.mark.parametrize("path", ["fresh", "cached", "tally"])
def test_invalid_rank_is_never_coerced_into_a_match(judge, tmp_path, rank, path):
    raw = {"pos-001": rank, "pos-002": 2, "pos-003": 3}
    model = Model(raw)
    if path == "tally":
        verdict = raw
    else:
        cache = tmp_path / "cache.json"
        if path == "cached":
            _seed_cache(cache, raw, _rows())
        verdict = judge.ask(model, "Edge", SIGNALS, _rows(), cache, force=False)
        assert verdict == {"pos-001": None, "pos-002": 2, "pos-003": 3, "pos-004": None}
    counted = judge.tally(SIGNALS, _rows(), verdict)
    assert (counted["in_top"], counted["below_top"]) == (1, 1)
    assert counted["missing"] == ["pos-001", "pos-004"]
    assert counted["ambiguous"] == []
    assert counted["invalid"] == {"pos-001": {"rank": rank,
                                             "reason": "unknown_rank" if rank == 99 else "invalid_rank"}}
    assert len(model.prompts) == int(path == "fresh")


@pytest.mark.parametrize("cached", [False, True])
def test_repeated_position_number_is_not_an_exact_match(judge, tmp_path, cached):
    rows = _rows()
    rows[2]["n"] = 1  # ТОП и ниже ТОП имеют один номер: by_n не должен молча выбирать последнюю строку.
    raw = {"pos-001": 1, "pos-002": 2, "pos-003": None, "pos-004": None}
    cache = tmp_path / "cache.json"
    if cached:
        _seed_cache(cache, raw, rows)
    verdict = judge.ask(Model(raw), "Edge", SIGNALS, rows, cache, force=False)
    counted = judge.tally(SIGNALS, rows, verdict)
    assert verdict["pos-001"] is None
    assert (counted["in_top"], counted["below_top"]) == (1, 0)
    assert counted["ambiguous"] == [{"rank": 1, "signals": ["pos-001"],
                                    "reason": "duplicate_position_rank"}]


@pytest.mark.parametrize("rank", INVALID_RANKS)
def test_invalid_position_numbers_fail_before_calling_model(judge, tmp_path, rank):
    result = {"trends": [{"rank": rank, "name_en": "technology"}]}
    if rank == 99:
        # Любой положительный целый номер самой позиции допустим, даже вне ТОП-15.
        assert judge.positions(result)[0]["n"] == 99
        return
    with pytest.raises(ValueError, match="номер позиции"):
        judge.positions(result)
    rows = _rows()
    rows[0]["n"] = rank
    model = Model({})
    with pytest.raises(ValueError, match="номер позиции"):
        judge.ask(model, "Edge", SIGNALS, rows, tmp_path / "cache.json", force=False)
    with pytest.raises(ValueError, match="номер позиции"):
        judge.tally(SIGNALS, rows, {})
    assert not model.prompts


def test_missing_position_numbers_keep_sequential_default(judge):
    rows = judge.positions({"trends": [{"name_en": "one"}, {"rank": None, "name_en": "two"}],
                            "also_included": [{"name_en": "three"}]})
    assert [r["n"] for r in rows] == [1, 2, 3]


@pytest.mark.parametrize("response", [None, [], "bad", 1])
@pytest.mark.parametrize("cached", [False, True])
def test_non_object_verdict_fails_explicitly_without_refreshing_cache(judge, tmp_path, response, cached):
    cache = tmp_path / "cache.json"
    model = Model(response)
    if cached:
        _seed_cache(cache, response, _rows())
        before = cache.read_bytes()
    with pytest.raises(ValueError, match="ответ судьи не объект"):
        judge.ask(model, "Edge", SIGNALS, _rows(), cache, force=False)
    assert len(model.prompts) == int(not cached)
    if cached:
        assert cache.read_bytes() == before
    else:
        assert not cache.exists()


@pytest.mark.parametrize("mode", ["plain", "merged", "both"])
def test_report_preserves_ambiguity_on_cached_rerun(judge, tmp_path, monkeypatch, mode):
    import dotenv

    out = tmp_path / "run"
    out.mkdir()
    source = out / "Edge.json"
    result = {"trends": [{"rank": 1, "name_en": "one"}, {"rank": 2, "name_en": "two"}],
              "also_included": [{"rank": 3, "name_en": "three"}]}
    source.write_text(json.dumps(result), encoding="utf-8")
    original = source.read_bytes()
    raw = {"pos-001": 1, "pos-002": 1, "pos-003": 2, "pos-004": 99}
    model = Model(raw)
    monkeypatch.setattr(judge, "LLM", lambda: model)
    monkeypatch.setattr(judge.knowledge, "signals", lambda: SIGNALS)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    args = [str(out), "--areas", "Edge", "--mode", mode, "--cache", str(tmp_path / "cache.json")]
    judge.main(args)
    report = json.loads((out / "judge.json").read_text())[0]
    assert (report["in_top"], report["below_top"]) == (1, 0)
    assert report["pairs"] == {"pos-003": "two"}
    assert report["missing"] == ["pos-001", "pos-002", "pos-004"]
    assert report["ambiguous"] == [{"rank": 1, "signals": ["pos-001", "pos-002"],
                                   "reason": "duplicate_assignment"}]
    assert report["invalid"] == {"pos-004": {"rank": 99, "reason": "unknown_rank"}}
    if mode != "plain":
        assert report["merged"]["ambiguous"] == report["ambiguous"]
        assert report["merged"]["invalid"] == report["invalid"]
    md = (out / "judge.md").read_text()
    assert "неоднозначно: №1 ← pos-001, pos-002" in md
    assert "некорректное назначение: `pos-004` ← 99" in md
    assert "счёт — нижняя оценка" in md
    before = (out / "judge.json").read_bytes(), (out / "judge.md").read_bytes()
    model.available = False
    judge.main(args)
    assert before == ((out / "judge.json").read_bytes(), (out / "judge.md").read_bytes())
    assert len(model.prompts) == (2 if mode == "both" else 1)
    assert source.read_bytes() == original


@pytest.mark.parametrize("force", [False, True])
def test_unavailable_model_requires_cache_and_never_calls_live(judge, tmp_path, force):
    model = Model({"pos-001": 1})
    model.available = False
    cache = tmp_path / "cache.json"
    if force:
        _seed_cache(cache, model.response, _rows())
    reason = "кэш отключён" if force else "нет кэшированного вердикта"
    with pytest.raises(RuntimeError, match=f"Edge: {reason}"):
        judge.ask(model, "Edge", SIGNALS, _rows(), cache, force=force)
    assert not model.prompts
    assert cache.exists() == force


def test_main_reports_missing_mode_cache_without_keys_or_model_call(judge, tmp_path, monkeypatch):
    import dotenv

    source = tmp_path / "Edge.json"
    result = {"trends": [{"rank": 1, "name_en": "one"}], "also_included": []}
    source.write_text(json.dumps(result), encoding="utf-8")
    original = source.read_bytes()
    cache = tmp_path / "cache.json"
    _seed_cache(cache, {"pos-001": 1}, judge.positions(result))
    before = cache.read_bytes()
    model = Model({})
    model.available = False
    monkeypatch.setattr(judge, "LLM", lambda: model)
    monkeypatch.setattr(judge.knowledge, "signals", lambda: SIGNALS)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    # plain есть, merged отсутствует: первое чтение проходит, второе объясняет отсутствие кэша.
    with pytest.raises(SystemExit, match="Edge: нет кэшированного вердикта"):
        judge.main([str(tmp_path), "--areas", "Edge", "--cache", str(cache)])
    assert not model.prompts
    assert cache.read_bytes() == before and source.read_bytes() == original
    assert not (tmp_path / "judge.json").exists()
