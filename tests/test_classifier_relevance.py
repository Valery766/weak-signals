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


# --- правило сомнения, широкий список и фраза запроса ------------------------

from ws.classifier import (DOUBT_DROP, DOUBT_KEEP, METHOD, PROMPT_TERMS, VOCAB_TERMS,
                           method_overruled)

# Широкий список длиннее потолка промпта: последняя фраза до модели не доходит.
WIDE = [f"wide phrase number {i}" for i in range(PROMPT_TERMS)] + ["orbital data center"]


def test_prompt_shows_narrow_terms_first_then_wide_up_to_the_cap(tmp_path):
    """Модель видит узкий список, за ним широкий (стартовые фразы по механизмам),
    всего не больше PROMPT_TERMS; правило сомнения по умолчанию — строгое."""
    clf = Classifier(api_key="", folder="")
    system = clf._system(AREA, TOPIC_RU, TERMS, WIDE)
    shown = [line[4:] for line in system.splitlines() if line.startswith("  - ")]
    assert shown[:len(TERMS)] == TERMS
    assert len(shown) == PROMPT_TERMS and "orbital data center" not in shown, "потолок списка"
    assert shown[len(TERMS)] == WIDE[0]
    assert DOUBT_DROP in system and DOUBT_KEEP not in system
    assert PROMPT_TERMS >= 3 * VOCAB_TERMS, "широкий список показывается модели"


def test_supported_names_get_the_soft_doubt_rule_and_their_own_cache_keys(tmp_path):
    """Имена, которые пул пишет в нескольких документах, идут отдельным пакетом
    с мягким правилом сомнения; у двух редакций промпта разные отпечатки в кэше."""
    clf = Classifier(api_key="", folder="", model="yandexgpt-5.1")
    strict = clf._system(AREA, TOPIC_RU, TERMS, WIDE, doubt_keep=False)
    soft = clf._system(AREA, TOPIC_RU, TERMS, WIDE, doubt_keep=True)
    assert DOUBT_KEEP in soft and DOUBT_DROP not in soft
    assert strict.replace(DOUBT_DROP, "") == soft.replace(DOUBT_KEEP, ""), "разница только в правиле"
    mid = model_id("yandexgpt-5.1").lower()
    keys = {}
    for system, name, verdict in ((strict, "memecoin launchpad", OFFTOPIC),
                                  (soft, "agentic payments hub", TECH)):
        stamp = hashlib.sha1(system.encode("utf-8")).hexdigest()[:8]
        keys[f"{AREA}|{stamp}|{mid}|{name}"] = verdict
    path = tmp_path / "classify_cache.json"
    path.write_text(json.dumps(keys, ensure_ascii=False))
    got = clf.classify(AREA, ["memecoin launchpad", "agentic payments hub"], path, topic_ru=TOPIC_RU,
                       search_terms=TERMS, wide_terms=WIDE, supported={"agentic payments hub"})
    assert got == {"memecoin launchpad": OFFTOPIC, "agentic payments hub": TECH}
    # Тот же вердикт под строгим отпечатком для поддержанного имени не читается:
    # без ключа API модель не спрашивается, и вердикта нет.
    got = clf.classify(AREA, ["agentic payments hub"], path, topic_ru=TOPIC_RU,
                       search_terms=TERMS, wide_terms=WIDE, supported=set())
    assert got == {"agentic payments hub": ""}


def test_one_word_vocabulary_is_the_narrow_list_not_the_wide_one(tmp_path):
    """По одному слову широкого списка вердикт не снимается: иначе фильтр
    направления ослаблялся бы дважды (широкий список сверяется по двум словам
    в `ws.stage2.shares_query_phrase`)."""
    voc = topic_vocabulary(AREA, TERMS + WIDE)
    assert "orbit" not in voc and "orbital" not in voc
    clf = Classifier(api_key="", folder="", model="yandexgpt-5.1")
    system = clf._system(AREA, TOPIC_RU, TERMS, WIDE)
    stamp = hashlib.sha1(system.encode("utf-8")).hexdigest()[:8]
    mid = model_id("yandexgpt-5.1").lower()
    path = tmp_path / "classify_cache.json"
    path.write_text(json.dumps({f"{AREA}|{stamp}|{mid}|orbital launch insurance": OFFTOPIC}))
    got = clf.classify(AREA, ["orbital launch insurance"], path, topic_ru=TOPIC_RU,
                       search_terms=TERMS, wide_terms=WIDE)
    assert got["orbital launch insurance"] == OFFTOPIC and clf.overruled == 0


@pytest.mark.parametrize("name, terms, overruled", [
    ("teleoperation data collection", ["teleoperation data collection"], True),   # фраза запроса
    ("VR teleoperation data-collection", ["teleoperation data collection"], True),  # уточнение фразы
    ("physical ai data collection", ["teleoperation data collection"], False),    # общее слово — не фраза
    ("robotics data collection", ["robotics"], False),                            # одно слово не считается
    ("cohort study", ["teleoperation data collection"], False),
    ("cohort study", [], False),
])
def test_method_overruled_matches_the_query_phrase_inside_the_name(name, terms, overruled):
    assert method_overruled(name, terms) is overruled


def test_method_verdict_is_removed_for_query_phrases(tmp_path):
    """Сигнал pos-014: «vr teleoperation data collection» — уточнение фразы узкого
    списка, вердикт «метод исследования» на ней не стоит; на чужом методе стоит."""
    terms = [AREA, "teleoperation data collection"]
    clf, got, _ = run(tmp_path, {"vr teleoperation data collection": METHOD,
                                 "quasi-experimental design": METHOD}, terms=terms)
    assert got["vr teleoperation data collection"] == TECH
    assert got["quasi-experimental design"] == METHOD
    assert clf.method_overruled == 1 and clf.overruled == 0
