"""Стадия и тренд: граничные случаи откалиброванных правил (без сети).

Балл по методике организаторов = стадия (1–4) + тренд (1–3). Правила заданы
семействами (`stage2.stage_by_rule`, `stage2.trend_by_rule`) и выбранными
калибровкой константами (`STAGE_RULE`, `TREND_RULE`, см.
scripts/eval_scoring.py и docs/agent-reports/2026-09-17-scoring-calibration.md).
Здесь проверяются:

1. механика семейств на явно заданных правилах — каждая поправка стадии и
   каждый порог тренда на своей границе, независимо от выбранных констант;
2. что `estimate_stage` / `estimate_trend` — это ровно семейство с константами
   и что их результат всегда в допустимом диапазоне;
3. поведение выбранных констант на характерных входах.
"""

from __future__ import annotations

import math

import pytest

from ws import stage2
from ws.sources.base import CODE, COMPANY, PATENT, PREPRINT, PUBLICATION

OFF = {"base": 3, "up_companies": False, "up_market": None, "down_patents": False,
       "down_papers": None, "concept": False}


def rule(**kw) -> dict:
    return {**OFF, **kw}


def log1p(n: int) -> float:
    return math.log1p(n)


def series(prev2: int, last2: int) -> dict:
    """Признаки одного ряда в формате features.series_features (только нужные ключи)."""
    total = prev2 + last2
    return {"total": log1p(total), "last2": log1p(last2), "growth": math.log((last2 + 1) / (prev2 + 1))}


def feats_with(**rows: tuple[int, int]) -> dict:
    out = {}
    for src, (prev2, last2) in rows.items():
        for k, v in series(prev2, last2).items():
            out[f"{src}_{k}"] = v
    return out


# --------------------------------------------------------------------------
# 1. Сигналы стадии: что считается новостью о раунде, пилоте, запуске
# --------------------------------------------------------------------------

def test_stage_signals_classify_news(doc):
    docs = [
        doc("Startup raises $20M Series A for agentic payments"),               # раунд
        doc("Bank starts pilot of tokenized deposits", snippet="pilot"),         # пилот
        doc("Vendor rolls out product to enterprise customers"),                 # внедрение
        doc("Стартап привлёк раунд на 5 млн долларов", language="ru"),          # раунд, русский
        doc("An essay about the future", snippet="thoughts"),                    # новость без деловых слов
        doc("Paper", source_type=PUBLICATION, trust_level=1),
        doc("Paper", source_type=PREPRINT, trust_level=1),                       # та же работа — одна
        doc("Patent", source_type=PATENT, trust_level=1),
        doc("Repo", source_type=CODE, trust_level=3),
        doc("YC startup", source_type=COMPANY, trust_level=3),
    ]
    sig = stage2.stage_signals(docs, {"yc_total": 0.7, "epo_total": 0.0, "github_total": 1.0})
    assert sig["news"] == 5
    assert sig["funding"] == 2
    assert sig["pilot"] == 1
    assert sig["deploy"] == 1
    assert sig["business"] == 4            # эссе без деловых слов не считается
    assert sig["papers"] == 1              # препринт и публикация одного названия — одна работа
    assert (sig["patents"], sig["code"], sig["companies"]) == (1, 1, 1)
    assert (sig["f_companies"], sig["f_code"], sig["f_patents"]) == (1, 1, 0)


def test_business_words_need_word_boundaries(doc):
    """«seedling» и «launchpad» — не раунд и не запуск."""
    sig = stage2.stage_signals([doc("Seedling launchpad for ideas", snippet="no business here")], {})
    assert sig["business"] == 0


# --------------------------------------------------------------------------
# 2. Семейство стадии: базовая стадия и поправки на границах
# --------------------------------------------------------------------------

def sig(**kw) -> dict:
    base = {"news": 0, "funding": 0, "pilot": 0, "deploy": 0, "deploy_or_funding": 0, "business": 0,
            "papers": 0, "patents": 0, "code": 0, "companies": 0,
            "f_companies": 0, "f_code": 0, "f_patents": 0}
    return {**base, **kw}


@pytest.mark.parametrize("base", [1, 2, 3, 4])
def test_base_stage_without_evidence(base):
    assert stage2.stage_by_rule(sig(), rule(base=base)) == base


def test_up_companies_from_docs_or_features():
    r = rule(up_companies=True)
    assert stage2.stage_by_rule(sig(), r) == 3
    assert stage2.stage_by_rule(sig(companies=1), r) == 4
    assert stage2.stage_by_rule(sig(f_companies=1), r) == 4
    assert stage2.stage_by_rule(sig(f_companies=1), rule(base=4, up_companies=True)) == 4   # потолок 4


@pytest.mark.parametrize("n, stage", [(1, 3), (2, 4), (3, 4)])
def test_up_market_threshold(n, stage):
    r = rule(up_market=2)
    assert stage2.stage_by_rule(sig(news=n, deploy_or_funding=n, business=n), r) == stage


def test_down_patents_only_without_market():
    r = rule(down_patents=True)
    assert stage2.stage_by_rule(sig(f_patents=1), r) == 2
    assert stage2.stage_by_rule(sig(patents=2), r) == 2
    # деловая новость или стартап отменяют понижение
    assert stage2.stage_by_rule(sig(patents=1, news=1, business=1), r) == 3
    assert stage2.stage_by_rule(sig(patents=1, f_companies=1), r) == 3


@pytest.mark.parametrize("papers, news, stage", [(1, 0, 3), (2, 0, 2), (5, 0, 2), (5, 1, 3)])
def test_down_papers_threshold_and_news(papers, news, stage):
    assert stage2.stage_by_rule(sig(papers=papers, news=news), rule(down_papers=2)) == stage


def test_both_downs_and_floor():
    r = rule(base=2, down_patents=True, down_papers=1)
    assert stage2.stage_by_rule(sig(papers=3, patents=1), r) == 1      # 2 − 1 − 1 = 0 → пол 1


def test_concept_only_when_nothing_but_papers():
    r = rule(concept=True)
    assert stage2.stage_by_rule(sig(papers=2), r) == 1
    assert stage2.stage_by_rule(sig(), r) == 3                  # пусто — не «концепция», а базовая стадия
    for extra in ({"news": 1}, {"code": 1}, {"f_code": 1}, {"patents": 1}, {"f_companies": 1}):
        assert stage2.stage_by_rule(sig(papers=2, **extra), r) == 3


# --------------------------------------------------------------------------
# 3. Семейство тренда: пороги роста, объём, число источников, «стабильный»
# --------------------------------------------------------------------------

TREND_OFF = {"sources": "all", "min_last2": 0, "fast": None, "n_fast": 1, "flat": None}


def trend(feats: dict, **kw) -> int:
    return stage2.trend_by_rule(stage2.trend_signals(feats), {**TREND_OFF, **kw})


def test_trend_defaults_to_growing():
    assert trend({}) == 2
    assert trend(feats_with(github=(0, 500))) == 2          # fast=None — «быстро» не ставится никогда


def test_trend_fast_threshold_boundary():
    # growth = ln(15/1) ≈ 2,71; ln(5/2) ≈ 0,92
    assert trend(feats_with(github=(0, 14)), fast=2.0) == 3
    assert trend(feats_with(github=(1, 4)), fast=1.0) == 2
    assert trend(feats_with(github=(1, 4)), fast=0.9) == 3


def test_trend_min_last2_filters_noise():
    f = feats_with(github=(0, 2))                           # 0 → 2: рост ln 3 ≈ 1,1
    assert trend(f, fast=1.0, min_last2=0) == 3
    assert trend(f, fast=1.0, min_last2=3) == 2


def test_trend_sources_and_n_fast():
    f = feats_with(arxiv=(1, 20), openalex=(2, 40), github=(10, 10))
    assert trend(f, sources="science", fast=1.5, n_fast=2) == 3
    assert trend(f, sources="market", fast=1.5, n_fast=1) == 2       # GitHub не растёт
    only_one = feats_with(arxiv=(1, 20), openalex=(40, 40))
    assert trend(only_one, sources="science", fast=1.5, n_fast=2) == 2
    assert trend(only_one, sources="science", fast=1.5, n_fast=1) == 3


def test_trend_flat():
    decline = feats_with(openalex=(100, 60), github=(30, 30))
    assert trend(decline, flat=0.0) == 1
    assert trend(decline, flat=-0.5) == 2                   # падение ln(61/101) ≈ −0,5 не глубже порога
    assert trend({}, flat=0.0) == 2                         # рядов нет — не «стабильный»


def test_trend_ignores_absent_series():
    """Пустой ряд (total = 0) не участвует: «роста 0» у ненайденного источника нет."""
    f = {"arxiv_total": 0.0, "arxiv_growth": 5.0, "arxiv_last2": 3.0}
    assert stage2.trend_signals(f) == {}


# --------------------------------------------------------------------------
# 4. Функции этапов = семейства с выбранными константами
# --------------------------------------------------------------------------

def test_estimate_functions_use_constants(doc):
    docs = [doc("Startup raises seed", snippet="funding"), doc("Patent", source_type=PATENT, trust_level=1)]
    f = {"yc_total": 0.7, "epo_total": 1.0}
    assert stage2.estimate_stage(docs, f) == stage2.stage_by_rule(stage2.stage_signals(docs, f), stage2.STAGE_RULE)
    g = feats_with(arxiv=(0, 30), openalex=(3, 80))
    assert stage2.estimate_trend(g) == stage2.trend_by_rule(stage2.trend_signals(g), stage2.TREND_RULE)


@pytest.mark.parametrize("docs_kind", ["none", "papers", "news", "everything"])
def test_estimate_ranges(doc, docs_kind):
    kinds = {
        "none": [],
        "papers": [doc("P", source_type=PUBLICATION, trust_level=1)],
        "news": [doc("Startup raises Series B and launches with customers")],
        "everything": [doc("Startup raises Series B"), doc("C", source_type=COMPANY, trust_level=3),
                       doc("Patent", source_type=PATENT, trust_level=1)],
    }
    s = stage2.estimate_stage(kinds[docs_kind], {})
    assert s in stage2.STAGE_RU
    assert s + stage2.estimate_trend({}) in range(2, 8)


def test_selected_stage_rule_is_the_base_stage(doc):
    """Калибровка выключила все поправки: стадия сейчас — базовая «пилот».

    Тест фиксирует именно это решение (см. отчёт 2026-09-17-scoring-calibration):
    если поправку включат, тест упадёт и заставит перечитать метрики.
    """
    assert stage2.STAGE_RULE["base"] == 3
    assert not any(stage2.STAGE_RULE[k] for k in ("up_companies", "down_patents", "concept"))
    assert stage2.STAGE_RULE["up_market"] is None and stage2.STAGE_RULE["down_papers"] is None
    cases = [[], [doc("P", source_type=PUBLICATION, trust_level=1)],
             [doc("Startup raises Series B and launches with customers")],
             [doc("C", source_type=COMPANY, trust_level=3)]]
    assert {stage2.estimate_stage(c, {"yc_total": 1.0, "epo_total": 1.0}) for c in cases} == {3}


def test_selected_trend_rule_on_typical_inputs():
    """Выбранное правило: «быстро» — рост ≥ 1,5 (≈ 4,5×) сразу в arXiv и OpenAlex."""
    assert stage2.TREND_RULE == {"sources": "science", "min_last2": 0, "fast": 1.5, "n_fast": 2, "flat": None}
    assert stage2.estimate_trend(feats_with(arxiv=(2, 30), openalex=(5, 60))) == 3
    assert stage2.estimate_trend(feats_with(arxiv=(2, 30), openalex=(40, 60))) == 2   # OpenAlex рос слабо
    assert stage2.estimate_trend(feats_with(github=(0, 900), techcrunch=(0, 20))) == 2  # рынок сам по себе
    assert stage2.estimate_trend({}) == 2
