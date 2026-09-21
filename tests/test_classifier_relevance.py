"""Правило относимости: когда вердикт «не по направлению» не имеет силы.

Сеть не нужна: вердикты модели кладутся в дисковый кэш заранее, ключей API
у классификатора нет, и `classify` работает как чистая функция над кэшем.

Что здесь защищено. Промпт велит модели при сомнении ставить
«не_по_направлению», и она это делает щедро: в сохранённых прогонах по
финтеху подряд исключались «financial operations ai agents», «ai private
credit matching», «cross border remittance infrastructure», «credential
verification for ai agents» — настоящие финтех-кандидаты, причём тот же
концепт в соседнем прогоне та же модель относила к технологиям направления.
ТЗ требует показывать таблицу исключённых, и жюри читает в ней, что
финансовый ИИ-агент «не относится к финтеху»: таблица работает против нас.
Правило снимает вердикт там, где имя написано словами направления, и ровно
там оставляет, где не написано, — «memecoin launchpad» и «ai hospital
billing automation» по запросу о финтехе остаются исключёнными.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from ws.classifier import (Classifier, FIELD, GENERIC, OFFTOPIC, PEER_WORDS_MIN, TECH,
                           industry_roots, offtopic_overruled, topic_vocabulary)
from ws.llm import model_id

AREA = "fintech"
TOPIC_RU = "перспективные решения в финтехе"
# Подобласти — те же, что уходят в промпт модели, и ровно с ними правило сверяется.
TERMS = [AREA, "zero-knowledge proof KYC", "decentralized credit scoring",
         "agentic payments", "stablecoin settlement rails", "tokenized deposits"]


def seed(tmp_path, verdicts: dict[str, str], area: str = AREA,
         terms: list[str] | None = None, model: str = "yandexgpt-5.1"):
    """Кладёт вердикты модели в кэш так, как их туда кладёт сам классификатор."""
    clf = Classifier(api_key="", folder="", model=model)
    terms = TERMS if terms is None else terms
    stamp = hashlib.sha1(clf._system(area, TOPIC_RU, terms).encode("utf-8")).hexdigest()[:8]
    mid = model_id(model).lower()
    cache = {f"{area}|{stamp}|{mid}|{t}": c for t, c in verdicts.items()}
    path = tmp_path / "classify_cache.json"
    path.write_text(json.dumps(cache, ensure_ascii=False))
    return clf, path, terms


def run(tmp_path, verdicts, area: str = AREA, terms: list[str] | None = None):
    clf, path, terms = seed(tmp_path, verdicts, area, terms)
    got = clf.classify(area, list(verdicts), path, topic_ru=TOPIC_RU, search_terms=terms)
    return clf, got, path


# --- за что вердикт снимается --------------------------------------------

def test_topic_word_in_the_name_removes_the_verdict(tmp_path):
    """«humanoid robots» не может быть «не по направлению» в запросе о роботах.

    Жюри видит робота, исключённого из робототехники, и перестаёт верить
    всему блоку исключений.
    """
    _, got, _ = run(tmp_path, {"humanoid robots": OFFTOPIC}, area="robotics",
                    terms=["robotics", "warehouse automation"])
    assert got["humanoid robots"] == TECH


def test_industry_root_of_a_compound_tag_removes_the_verdict(tmp_path):
    """Составной тег несёт корень отрасли: «fintech» обязан узнавать «financial».

    Без этого «financial operations ai agents» уходил в исключённые с
    причиной «не относится к финтеху».
    """
    assert industry_roots(AREA) == {"fin"}
    _, got, _ = run(tmp_path, {"financial operations ai agents": OFFTOPIC,
                               "multimodal foundation models for finance": OFFTOPIC})
    assert got["financial operations ai agents"] == TECH
    assert got["multimodal foundation models for finance"] == TECH


def test_a_short_lookalike_does_not_pass_for_the_industry_root(tmp_path):
    """Корень «fin» узнаёт «finance», но не «fine» и не «final»."""
    voc = topic_vocabulary(AREA, TERMS)
    assert offtopic_overruled("fine grained rollout", AREA, voc, set()) == ""
    assert offtopic_overruled("final mile delivery", AREA, voc, set()) == ""
    assert offtopic_overruled("finance workflow", AREA, voc, set())


def test_subdomain_word_from_the_prompt_removes_the_verdict(tmp_path):
    """Модели велено сверяться со списком подобластей — сверяемся с тем же списком."""
    _, got, _ = run(tmp_path, {"ai private credit matching": OFFTOPIC})
    assert got["ai private credit matching"] == TECH


def test_two_words_of_accepted_technologies_remove_the_verdict(tmp_path):
    """Модель противоречит себе: те же слова она только что назвала словами направления."""
    clf, got, _ = run(tmp_path, {
        "low latency multi venue execution": TECH,
        "cross venue execution infrastructure": OFFTOPIC,
    })
    assert got["cross venue execution infrastructure"] == TECH
    assert clf.overruled == 1


# --- за что вердикт остаётся ---------------------------------------------

def test_a_name_alien_to_the_topic_stays_excluded(tmp_path):
    """Ни слова направления, ни подобласти, ни принятых технологий — вердикт в силе."""
    _, got, _ = run(tmp_path, {"memecoin launchpad": OFFTOPIC,
                               "ai driven causal uplift marketing": OFFTOPIC})
    assert got["memecoin launchpad"] == OFFTOPIC
    assert got["ai driven causal uplift marketing"] == OFFTOPIC


def test_one_shared_word_with_accepted_technologies_is_not_enough(tmp_path):
    """Одного общего слова мало: больничный биллинг финтехом от этого не станет.

    «billing» совпадает со словом принятого платёжного термина, и по одному
    совпадению в выдачу приехала бы вся чужая отрасль. Порог —
    `PEER_WORDS_MIN`.
    """
    assert PEER_WORDS_MIN == 2
    _, got, _ = run(tmp_path, {"instant billing rails": TECH,
                               "ai hospital billing automation": OFFTOPIC})
    assert got["ai hospital billing automation"] == OFFTOPIC


def test_wrapper_words_alone_never_remove_the_verdict(tmp_path):
    """«ai powered platform» состоит из обёрток: отрасль по ним не читается."""
    _, got, _ = run(tmp_path, {"ai driven cloud platform": TECH,
                               "ai powered digital platform": OFFTOPIC})
    assert got["ai powered digital platform"] == OFFTOPIC


def test_the_rule_touches_only_the_offtopic_verdict(tmp_path):
    """Прочие категории — не спор об отрасли, и правило их не трогает."""
    _, got, _ = run(tmp_path, {"financial institutions": FIELD,
                               "credit": GENERIC,
                               "agentic payments": TECH})
    assert got["financial institutions"] == FIELD
    assert got["credit"] == GENERIC


def test_an_overruled_verdict_does_not_widen_the_vocabulary(tmp_path):
    """Снятый вердикт не тянет за собой следующий: иначе итог зависел бы от порядка.

    «cross venue execution infrastructure» снимается по принятой технологии,
    но сам словарём не становится — иначе «venue execution analytics»
    снялся бы только потому, что в словаре оказался предыдущий спорный
    кандидат, и два прогона на одних и тех же вердиктах разошлись бы.
    """
    verdicts = {
        "low latency multi venue execution": TECH,
        "cross venue execution infrastructure": OFFTOPIC,   # снимется
        "wallet passkey rollout": OFFTOPIC,                  # чужие слова, останется
    }
    clf, got, _ = run(tmp_path, verdicts)
    assert got["cross venue execution infrastructure"] == TECH
    assert got["wallet passkey rollout"] == OFFTOPIC
    # Тот же вход в обратном порядке даёт тот же результат.
    clf2, got2, _ = run(tmp_path, dict(reversed(list(verdicts.items()))))
    assert got2 == got and clf2.overruled == clf.overruled == 1


# --- кэш и счётчик --------------------------------------------------------

def test_cache_keeps_the_raw_model_verdict(tmp_path):
    """В кэше лежит ответ модели, а не наша правка.

    Иначе правка правила требовала бы пересчёта вердиктов у модели, а на
    сохранённых прогонах нельзя было бы замерить, что правило меняет.
    """
    _, got, path = run(tmp_path, {"financial operations ai agents": OFFTOPIC})
    assert got["financial operations ai agents"] == TECH
    assert OFFTOPIC in json.loads(path.read_text()).values()


def test_the_counter_reports_every_overruled_verdict(tmp_path):
    """Правило спорит с моделью — и говорит вслух, сколько раз (идёт в `stats`)."""
    clf, got, _ = run(tmp_path, {"financial operations ai agents": OFFTOPIC,
                                 "ai private credit matching": OFFTOPIC,
                                 "memecoin launchpad": OFFTOPIC})
    assert clf.overruled == 2
    assert set(clf.overruled_terms) == {"financial operations ai agents",
                                        "ai private credit matching"}


def test_an_empty_name_does_not_break_the_rule():
    """Пустое или чисто служебное имя — не повод падать на демо."""
    voc = topic_vocabulary(AREA, TERMS)
    assert offtopic_overruled("", AREA, voc, set()) == ""
    assert offtopic_overruled("of the", AREA, voc, set()) == ""
