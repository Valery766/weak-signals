"""Тексты карточек: промпт, проверки после ответа модели и один повтор.

Сеть не нужна: `httpx.Client` подменён заглушкой, которая отдаёт заранее
заданные ответы по очереди. Проверяется то, что требует ТЗ от карточки:
у каждого утверждения — номерная ссылка на документ, кейс назван по имени
исполнителя, объяснение не противоречит вердикту методики, а оценка по
аналитическим отчётам заполняется только по документам-отчётам.

Регресс считается на реальных карточках двух боевых прогонов
(`tests/data/cards_stage2.json` — выдержка из
`~/weak-signals-data/results2/area5-stage2model.json` и `area6-stage2model.json`):
именно на них разбор 17.09 нашёл дефекты, и именно их проверки обязаны видеть.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ws import llm as llm_mod
from ws.llm import (LLM, CASE_VAGUE_RX, card_problems, clean_card, finalize_card, has_ref,
                    normalize_refs, offtopic_report_indexes, refs_in, report_indexes,
                    report_names_topic, topic_phrases, trend_from_facts)
from ws.sources.base import NEWS, PREPRINT, REPORT

FIXTURE = Path(__file__).resolve().parent / "data" / "cards_stage2.json"


def load_cards() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def by_name(name: str) -> dict:
    return next(c for c in load_cards() if c["name_en"] == name)


def checked(card: dict) -> tuple[dict, list[str]]:
    """Карточка боевого прогона → (итоговая карточка, претензии к исходной)."""
    docs = card["documents"]
    name = f"{card['name_en']} {card['name_ru']}"
    data = clean_card(dict(card["card"]), docs, card["name_en"])
    problems = card_problems(data, docs, card["trend"], name)
    return finalize_card(data, docs, card["trend"], name), problems


def mkdoc(**kw) -> dict:
    """Документ карточки: словарь ровно тех полей, что читает `write_card`."""
    base = {"title": "Заголовок", "snippet": "Аннотация", "source_name": "RSS · СМИ",
            "source_type": NEWS, "published": "2026-05-01", "language": "en", "trust_level": 2}
    base.update(kw)
    return base


# --------------------------------------------------------------------------
# 1. Формат ссылок
# --------------------------------------------------------------------------


def test_bracketed_facts_reference_is_not_a_document_link():
    """«[по данным источников]» в квадратных скобках подделывает ссылку на документ."""
    out = normalize_refs("Динамика слабая [по данным источников].", 8)
    assert out == "Динамика слабая по данным источников."
    assert not refs_in(out)          # номера документа не появилось
    assert has_ref(out)              # но опора на строку фактов осталась


@pytest.mark.parametrize("raw, want", [
    ("Рост [1, 2, 3].", "Рост [1][2][3]."),
    ("Рост [1; 4].", "Рост [1][4]."),
    ("Рост [2][5].", "Рост [2][5]."),
    ("Рост [1], [2].", "Рост [1], [2]."),
])
def test_reference_format_is_single(raw, want):
    """Формат ссылки один — [2][5]; перечисления через запятую разворачиваются."""
    assert normalize_refs(raw, 8) == want


def test_reference_out_of_range_is_dropped(caplog):
    """Ссылка на несуществующий документ — ссылка в никуда: убираем и пишем в лог."""
    with caplog.at_level("WARNING"):
        out = normalize_refs("Технология применяется [99].", 8, "тест")
    assert out == "Технология применяется."
    assert "вне диапазона" in caplog.text


def test_missing_reference_is_a_problem():
    """Утверждение без ссылки — претензия по каждому полю отдельно."""
    docs = [mkdoc()]
    data = clean_card({"description": "Технология про интерфейсы.",
                       "advantage": "Расчёты между площадками закрываются за минуты вместо суток [1]."}, docs)
    problems = card_problems(data, docs, 2)
    assert any("поле description" in p for p in problems)
    assert not any("поле advantage" in p for p in problems)


def test_field_without_reference_survives_but_is_flagged():
    """После повтора поле не выбрасываем — помечаем как неподтверждённое."""
    docs = [mkdoc()]
    out = finalize_card(clean_card({"description": "Технология про интерфейсы."}, docs), docs, 2)
    assert out["description"]        # текст остался
    assert any("без ссылки на документ" in w for w in out["card_warnings"])


# --------------------------------------------------------------------------
# 2. Кейс с названием исполнителя
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", [
    "В документе [1] описывается применение адаптивной архитектуры [1].",
    "В статье [2] обсуждается внедрение ИИ в AML-системы в Индии [2].",
    "Рассматривается использование роботов на складах [3].",
])
def test_case_retelling_a_document_is_not_a_case(case):
    docs = [mkdoc(), mkdoc(), mkdoc()]
    assert CASE_VAGUE_RX.match(case)
    assert any("case" in p for p in card_problems(clean_card({"case": case}, docs), docs, 2))


@pytest.mark.parametrize("case", [
    "Компания Zeon Systems запустила роботизированную лабораторию в 2025 году [1].",
    "Лаборатория Сколтеха испытала сенсорную кожу на манипуляторе [2].",
])
def test_case_with_named_actor_passes(case):
    docs = [mkdoc(), mkdoc()]
    assert not any("case" in p for p in card_problems(clean_card({"case": case}, docs), docs, 2))


def test_case_without_any_name_is_cleared():
    """Пустой кейс честнее пересказа: поле очищается, причина уходит в предупреждения."""
    docs = [mkdoc()]
    out = finalize_card(clean_card({"case": "Технология применяется на складах [1]."}, docs), docs, 2)
    assert out["case"] == ""
    assert "кейс без названного исполнителя — поле очищено" in out["card_warnings"]


def test_case_only_on_aggregators_is_flagged():
    """AGENTS.md: агрегаторы и пресс-релизы не могут быть единственным основанием."""
    docs = [mkdoc(source_name="Google News · Business Wire", trust_level=3),
            mkdoc(source_type=PREPRINT, source_name="arXiv", trust_level=1)]
    case = "Компания Lendflow объявила о запуске платформы [1]."
    out = finalize_card(clean_card({"case": case}, docs), docs, 2)
    assert "кейс подтверждён только агрегаторами и пресс-релизами" in out["card_warnings"]
    # Та же формулировка со ссылкой на препринт предупреждения не даёт.
    out2 = finalize_card(clean_card({"case": case.replace("[1]", "[2]")}, docs), docs, 2)
    assert not out2["card_warnings"]


# --------------------------------------------------------------------------
# 3. Шаблонные обороты и утечка «для бизнеса/банка»
# --------------------------------------------------------------------------


def test_prompt_does_not_leak_business_bank_slash():
    """Формулировка «для бизнеса/банка» ушла из промпта: она протекала в тексты."""
    assert "бизнеса/банка" not in LLM.CARD_SYSTEM.replace("«бизнеса/банка»", "")
    assert "запрещённые обороты" in LLM.CARD_SYSTEM


@pytest.mark.parametrize("text, label", [
    ("Позволяет повысить эффективность процессов [1].", "повысить эффективность"),
    ("Даёт снижение затрат на обслуживание [1].", "снизить затраты"),
    ("Преимущество заключается в возможности автоматизации [1].", "заключается в возможности"),
    ("Преимущество для бизнеса/банка состоит в скорости [1].", "бизнеса/банка"),
])
def test_template_phrases_are_reported(text, label):
    docs = [mkdoc()]
    problems = card_problems(clean_card({"advantage": text}, docs), docs, 2)
    assert any(label in p for p in problems)


def test_empty_advantage_after_stripping_boilerplate():
    """Если кроме шаблона и названия в преимуществе ничего нет — это не преимущество."""
    docs = [mkdoc()]
    data = clean_card({"advantage": "Токенизация активов позволяет повысить эффективность [1]."}, docs)
    problems = card_problems(data, docs, 2, "tokenization of assets токенизация активов")
    assert any("общих слов" in p for p in problems)


# --------------------------------------------------------------------------
# 4. Объяснение не противоречит вердикту методики
# --------------------------------------------------------------------------


def test_trend_from_facts_when_verdict_not_passed():
    facts = ("GitHub: около 2 за 8 лет, рост за 2 года +0.7, первое упоминание 4 лет назад; "
             "arXiv: около 26 за 8 лет, рост за 2 года +1.5, первое упоминание 6 лет назад")
    assert trend_from_facts(facts) == 3
    assert trend_from_facts("публикации: около 5 за 8 лет, рост за 2 года +0.4, "
                            "первое упоминание 6 лет назад") == 2
    assert trend_from_facts("числовых данных мало") == 1


@pytest.mark.parametrize("expl", [
    "Динамика интереса на GitHub показывает незначительный рост [1].",
    "Упоминаний мало, технология обсуждается редко [1].",
    "Динамика упоминаний остаётся низкой [1].",
    "Рост интереса не является взрывным [1].",
])
def test_flat_dynamics_contradicts_growing_trend(expl):
    docs = [mkdoc()]
    data = clean_card({"explanation": expl}, docs)
    assert any("противоречит вердикту" in p for p in card_problems(data, docs, 2))
    # При тренде «стабильный» та же фраза претензией не является.
    assert not any("противоречит вердикту" in p for p in card_problems(data, docs, 1))


def test_contradicting_sentence_is_cut_not_the_whole_card():
    docs = [mkdoc()]
    expl = ("Технология на стадии пилота, её обсуждают стартапы [1]. "
            "Динамика показывает медленный рост [1].")
    out = finalize_card(clean_card({"explanation": expl}, docs), docs, 2)
    assert "медленный рост" not in out["explanation"]
    assert "стадии пилота" in out["explanation"]
    assert any("убрано утверждение о слабой динамике" in w for w in out["card_warnings"])


# --------------------------------------------------------------------------
# 5. Оценка в аналитических отчётах
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, expected", [
    ("islanding detection methods", ["islanding detection methods", "islanding detection"]),
    ("ai credit scoring", ["ai credit scoring", "credit scoring"]),
    ("know your agent (kya)", ["know your agent"]),
    ("stablecoin settlement rails", ["stablecoin settlement rails"]),
    ("SIEM platform", ["SIEM platform"]),
])
def test_topic_phrases_keep_the_core_and_drop_the_wrapper(name, expected):
    """Ядро — непрерывный кусок названия без обёрток; короче двух слов не берём."""
    assert topic_phrases(name) == expected


@pytest.mark.parametrize("name, snippet, names_it, why", [
    ("islanding detection methods",
     "Detection of anomalies and methods of evaluation across AI benchmarks",
     False, "две трети слов названия — это совпадение, а не оценка технологии"),
    ("islanding detection methods",
     "Islanding detection stays the bottleneck for distributed generation",
     True, "точная фраза ядра названия"),
    ("post quantum cryptography",
     "Post-quantum cryptography migration is the next deadline for banks",
     True, "дефис и пробел — одно и то же"),
    ("tokenized equities",
     "Tokenized equity volumes grew fivefold over the year",
     True, "единственное и множественное число последнего слова"),
])
def test_report_names_topic(name, snippet, names_it, why):
    doc = {"title": "Отчёт", "snippet": snippet}
    assert report_names_topic(name, doc) is names_it, why


def test_report_indexes_split_by_the_name():
    """Отчёты делятся на два списка: оценка этой технологии и оценка соседней темы."""
    docs = [mkdoc(),
            mkdoc(title="AI Index Report 2026", source_type=REPORT, trust_level=1,
                  source_name="Аналитические отчёты · Stanford HAI",
                  snippet="Corporate AI adoption by industry, share of respondents"),
            mkdoc(title="Top 10 Emerging Technologies", source_type=REPORT, trust_level=1,
                  source_name="Аналитические отчёты · WEF",
                  snippet="Know your agent schemes are being drafted by card networks")]
    assert report_indexes(docs, "know your agent") == [3]
    assert offtopic_report_indexes(docs, "know your agent") == [2]
    # Без названия правило молчит: старое поведение вызывающего кода сохраняется.
    assert report_indexes(docs) == [2, 3]


def test_assessment_built_on_an_offtopic_report_is_cleared():
    """Оценка, собранная по абзацу про соседнюю тему, удаляется с объяснением."""
    docs = [mkdoc(title="AI Index Report 2026", source_type=REPORT, trust_level=1,
                  source_name="Аналитические отчёты · Stanford HAI",
                  snippet="Corporate AI adoption by industry, share of respondents")]
    out = finalize_card(clean_card(
        {"reports_assessment": "Stanford HAI отмечает рост внедрения [1]."}, docs), docs, 2,
        name_en="know your agent")
    assert out["reports_assessment"] == ""
    assert any("название технологии не названо" in w for w in out["card_warnings"])
    assert any("первичным подтверждением они не считаются" in w for w in out["card_warnings"])


def test_no_assessment_is_demanded_for_an_offtopic_report():
    """Пустая оценка при отчёте про соседнюю тему — не претензия, а верный ответ."""
    docs = [mkdoc(title="AI Index Report 2026", source_type=REPORT, trust_level=1,
                  source_name="Аналитические отчёты · Stanford HAI",
                  snippet="Corporate AI adoption by industry, share of respondents")]
    data = clean_card({"description": "Описание механизма [1].", "reports_assessment": ""}, docs)
    assert not any("reports_assessment" in p for p in
                   card_problems(data, docs, 2, name_en="know your agent"))
    # А если отчёт технологию называет — оценку по нему спрашиваем по-прежнему.
    docs[0]["snippet"] = "Know your agent schemes are being drafted by card networks"
    assert any("reports_assessment" in p for p in
               card_problems(data, docs, 2, name_en="know your agent"))



def test_reports_assessment_without_any_report_is_cleared():
    """Google News · Statista — не аналитический отчёт."""
    docs = [mkdoc(source_name="Google News · Statista", trust_level=3)]
    assert report_indexes(docs) == []
    out = finalize_card(clean_card(
        {"reports_assessment": "Аналитические отчёты прогнозируют рост рынка [1]."}, docs), docs, 2)
    assert out["reports_assessment"] == ""
    assert any("нет ни одного отчёта" in w for w in out["card_warnings"])


def test_reports_assessment_citing_non_reports_is_cleared():
    docs = [mkdoc(), mkdoc(source_name="Аналитические отчёты · NIST", source_type=REPORT, trust_level=1)]
    out = finalize_card(clean_card(
        {"reports_assessment": "Оценка рынка приводится в публикации [1]."}, docs), docs, 2)
    assert out["reports_assessment"] == ""
    assert any("отчётами этой технологии не являются" in w for w in out["card_warnings"])


@pytest.mark.parametrize("text", [
    "Аналитические отчёты не содержат прямой оценки технологии, но упоминают робототехнику [1].",
    "Отчёт Stanford HAI напрямую не оценивает эту технологию [1].",
])
def test_report_about_nothing_is_cleared(text):
    docs = [mkdoc(source_name="Аналитические отчёты · Stanford HAI", source_type=REPORT, trust_level=1)]
    out = finalize_card(clean_card({"reports_assessment": text}, docs), docs, 2)
    assert out["reports_assessment"] == ""
    assert any("не оценивают" in w for w in out["card_warnings"])


def test_empty_reports_assessment_with_reports_is_asked_again_and_flagged():
    docs = [mkdoc(), mkdoc(source_name="Аналитические отчёты · WEF", source_type=REPORT, trust_level=1)]
    data = clean_card({"reports_assessment": ""}, docs)
    assert any("аналитические отчёты ([2])" in p for p in card_problems(data, docs, 2))
    out = finalize_card(data, docs, 2)
    assert any("оценка по ним не заполнена" in w for w in out["card_warnings"])


def test_correct_reports_assessment_passes():
    docs = [mkdoc(), mkdoc(source_name="Аналитические отчёты · WEF", source_type=REPORT, trust_level=1)]
    text = "Отчёт World Economic Forum 2026 года включил технологию в список ключевых [2]."
    out = finalize_card(clean_card({"reports_assessment": text}, docs), docs, 2)
    assert out["reports_assessment"] == text
    assert not out["card_warnings"]


# --------------------------------------------------------------------------
# 6. Выгода для банка — только по документам
# --------------------------------------------------------------------------


def test_bank_advantage_without_bank_context_in_documents():
    docs = [mkdoc(title="Autonomous navigation in greenhouses", snippet="slope compensation")]
    data = clean_card({"advantage": "Для банка технология даст устойчивость систем [1]."}, docs)
    assert any("банковского контекста" in p for p in card_problems(data, docs, 2))
    out = finalize_card(data, docs, 2)
    assert "выгода для банка не следует из документов" in out["card_warnings"]


def test_bank_advantage_with_bank_context_passes():
    docs = [mkdoc(title="Bank launches agentic payments pilot", snippet="payment authorisation")]
    data = clean_card({"advantage": "Банк сокращает время расчётов с дней до минут [1]."}, docs)
    assert not any("банковского контекста" in p for p in card_problems(data, docs, 2))


# --------------------------------------------------------------------------
# 7. Запрос к модели: вердикт, отчёты, уровень доверия
# --------------------------------------------------------------------------


class Studio:
    """Заглушка Yandex AI Studio: отдаёт заготовленные ответы по очереди."""

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.requests: list[dict] = []

    def __call__(self, *a, **kw):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.requests.append(json)
        text = self.answers.pop(0) if self.answers else "{}"
        if isinstance(text, Exception):
            raise text
        return _Ok({"choices": [{"message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    @property
    def users(self) -> list[str]:
        return [r["messages"][1]["content"] for r in self.requests]


class _Ok:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


GOOD_CARD = json.dumps({
    "description": "Система переводит описание эксперимента в код для манипулятора [1].",
    "advantage": "Лаборатории запускают опыты без программиста [1].",
    "case": "Компания Zeon Systems запустила такую установку [1].",
    "explanation": "Стадия пилота, обсуждают стартапы, по данным источников динамика растёт.",
    "reports_assessment": "",
    "sources_ru": ["Профиль компании Zeon Systems."],
}, ensure_ascii=False)

BAD_CARD = json.dumps({
    "description": "Это технология, которая позволяет повысить эффективность [1].",
    "advantage": "Преимущество для бизнеса/банка заключается в возможности автоматизации.",
    "case": "В документе [1] описывается применение технологии.",
    "explanation": "Динамика показывает незначительный рост [1].",
    "reports_assessment": "",
    "sources_ru": ["Профиль компании."],
}, ensure_ascii=False)


@pytest.fixture
def studio(monkeypatch, tmp_path):
    def make(answers: list) -> Studio:
        fake = Studio(answers)
        monkeypatch.setattr(llm_mod.httpx, "Client", fake)
        monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path / "llm_cache")
        monkeypatch.setattr(llm_mod, "RETRY_SLEEP_S", 0.0)
        return fake

    for var in ("WS_LLM_MODEL", "WS_LLM_MODEL_CARD", "WS_LLM_FALLBACK", "WS_LLM_CACHE"):
        monkeypatch.delenv(var, raising=False)
    return make


CARD_DOCS = [
    mkdoc(title="Zeon Systems", source_name="Y Combinator", source_type="компания", trust_level=3),
    mkdoc(title="AI Index Report 2026", source_name="Аналитические отчёты · Stanford HAI",
          source_type=REPORT, trust_level=1),
]
FACTS = "публикации: около 5 за 8 лет, рост за 2 года +1.1, первое упоминание 6 лет назад"


def test_user_text_carries_verdict_reports_and_trust(studio):
    """Отчёт, называющий технологию, промпт перечисляет как источник оценки."""
    docs = [CARD_DOCS[0],
            mkdoc(title="AI Index Report 2026", source_name="Аналитические отчёты · Stanford HAI",
                  source_type=REPORT, trust_level=1,
                  snippet="Lab robotics platforms now run synthesis campaigns without operators")]
    fake = studio([GOOD_CARD])
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    api.write_card("lab robotics", "лабораторная робототехника", docs, FACTS,
                   stage_ru="пилот", trend_ru="растёт", trend=2)
    user = fake.users[0]
    assert "Вердикт методики: стадия — пилот; тренд — растёт" in user
    assert "Документы-отчёты, называющие технологию: [2]." in user
    assert "(аналитический отчёт) Аналитические отчёты · Stanford HAI" in user
    assert "доверие 3/4" in user and "доверие 1/4" in user


def test_user_text_marks_a_report_that_does_not_name_the_technology(studio):
    """Абзац отчёта про соседнюю тему промпт помечает, а оценку по нему не просит.

    Без пометки модель принимала абзац Stanford AI Index про долю компаний
    за оценку «lab robotics» — именно так появлялись оценки из общих слов.
    """
    fake = studio([GOOD_CARD])
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    api.write_card("lab robotics", "лабораторная робототехника", CARD_DOCS, FACTS,
                   stage_ru="пилот", trend_ru="растёт", trend=2)
    user = fake.users[0]
    assert "названия технологии в абзаце нет" in user
    assert "Отчётов, называющих технологию, нет" in user


def test_user_text_without_verdict_uses_facts_trend(studio):
    fake = studio([GOOD_CARD])
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    api.write_card("lab robotics", "лабораторная робототехника", [CARD_DOCS[0]], FACTS)
    user = fake.users[0]
    assert "Динамика по строке фактов: растёт" in user
    assert "Отчётов, называющих технологию, нет" in user


def test_one_retry_with_the_list_of_problems(studio):
    fake = studio([BAD_CARD, GOOD_CARD])
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    card = api.write_card("lab robotics", "лабораторная робототехника", CARD_DOCS, FACTS,
                          stage_ru="пилот", trend_ru="растёт", trend=2)
    assert len(fake.requests) == 2, "повтор ровно один"
    assert "В предыдущем ответе были ошибки" in fake.users[1]
    assert "бизнеса/банка" in fake.users[1]
    assert card["case"].startswith("Компания Zeon Systems")
    assert [c.step for c in api.calls] == ["карточка", "карточка (повтор)"]


def test_no_retry_when_the_answer_is_clean(studio):
    fake = studio([GOOD_CARD])
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    docs = [mkdoc(title="Zeon Systems", source_name="TechCrunch", trust_level=2)]
    card = api.write_card("lab robotics", "лабораторная робототехника", docs, FACTS)
    assert len(fake.requests) == 1
    assert card["card_warnings"] == []


def test_retry_is_a_separate_cache_key(studio, monkeypatch, tmp_path):
    """Повтор кэшируется своим ключом, поэтому второй прогон запроса бесплатен."""
    fake = studio([BAD_CARD, GOOD_CARD])
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    args = ("lab robotics", "лабораторная робототехника", CARD_DOCS, FACTS)
    first = api.write_card(*args, stage_ru="пилот", trend_ru="растёт", trend=2)
    again = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    second = again.write_card(*args, stage_ru="пилот", trend_ru="растёт", trend=2)
    assert len(fake.requests) == 2, "второй прогон ушёл в кэш"
    assert first == second, "выдача повторяема"
    assert [c.step for c in again.calls] == ["карточка (кэш)", "карточка (повтор) (кэш)"]


def test_failed_retry_keeps_the_first_answer(studio):
    """Отказ модели на повторе не должен стоить карточки."""
    fake = studio([BAD_CARD] + [RuntimeError("503")] * 3 + [RuntimeError("503")] * 3)
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    card = api.write_card("lab robotics", "лабораторная робототехника", CARD_DOCS, FACTS,
                          stage_ru="пилот", trend_ru="растёт", trend=2)
    assert card["description"]                       # первый ответ на месте
    assert card["case"] == ""                        # пересказ вместо кейса вычищен
    assert any("без ссылки на документ" in w for w in card["card_warnings"])
    assert len(fake.requests) > 1


def test_worse_retry_is_rejected(studio):
    """Второй ответ берём, только если он не хуже первого."""
    fake = studio([GOOD_CARD.replace('"reports_assessment": ""',
                                     '"reports_assessment": "Отчёт Stanford HAI оценивает [2]."'),
                   BAD_CARD])
    api = LLM(api_key="k", folder="f", model="qwen3-235b-a22b-fp8")
    card = api.write_card("lab robotics", "лабораторная робототехника", CARD_DOCS, FACTS,
                          stage_ru="пилот", trend_ru="растёт", trend=2)
    assert card["case"].startswith("Компания Zeon Systems")


# --------------------------------------------------------------------------
# 8. Регресс на карточках боевых прогонов
# --------------------------------------------------------------------------


def test_fixture_is_the_real_output():
    cards = load_cards()
    assert len(cards) == 8
    assert {c["run"] for c in cards} == {"area5-stage2model", "area6-stage2model"}
    assert all(c["documents"] and c["card"]["description"] for c in cards)


def test_reference_theatre_of_the_real_run_is_undone():
    """11 карточек прогона писали «[по данным источников]» как ссылку на документ."""
    fakes = [c for c in load_cards() if "[по данным источников]" in json.dumps(c["card"], ensure_ascii=False)]
    assert fakes, "фикстура обязана содержать этот дефект"
    for c in fakes:
        cleaned = clean_card(dict(c["card"]), c["documents"], c["name_en"])
        joined = json.dumps(cleaned, ensure_ascii=False)
        # Квадратных скобок больше нет, опора на строку фактов осталась словами.
        assert "[по данным источников]" not in joined
        assert "по данным источников" in joined
        assert not any(refs_in(v) == [] and not has_ref(v) for k, v in cleaned.items()
                       if k == "explanation" and v)
        # И в итоговой карточке подделки тоже нет.
        out, _ = checked(c)
        assert "[по данным источников]" not in json.dumps(out, ensure_ascii=False)


@pytest.mark.parametrize("name", ["adaptive control architecture", "agentic commerce"])
def test_real_cards_without_a_named_actor_lose_the_case(name):
    out, problems = checked(by_name(name))
    assert any("case" in p for p in problems)
    assert out["case"] == ""


@pytest.mark.parametrize("name", ["adaptive control architecture", "autonomous agricultural robotics"])
def test_real_cards_with_reports_but_empty_assessment(name):
    card = by_name(name)
    assert report_indexes(card["documents"]), "в этих карточках отчёты есть"
    out, problems = checked(card)
    assert any("аналитические отчёты" in p for p in problems)
    assert out["reports_assessment"] == ""
    assert any("оценка по ним не заполнена" in w for w in out["card_warnings"])


def test_real_card_with_assessment_but_no_reports():
    """`tokenization of assets`: «аналитические отчёты» — это Google News · Statista."""
    card = by_name("tokenization of assets")
    assert report_indexes(card["documents"]) == []
    assert card["card"]["reports_assessment"]
    out, _ = checked(card)
    assert out["reports_assessment"] == ""
    assert any("нет ни одного отчёта" in w for w in out["card_warnings"])


def test_real_card_report_about_nothing():
    """`ai powered robotics…`: «отчёты не содержат оценки, но упоминают…» — пустое поле."""
    out, _ = checked(by_name("ai powered robotics for scientific lab automation"))
    assert out["reports_assessment"] == ""
    assert any("не оценивают" in w for w in out["card_warnings"])


@pytest.mark.parametrize("name", ["robot swarms", "agentic commerce", "embedded lending",
                                  "ai & insurtech innovations"])
def test_real_cards_contradicting_the_assigned_trend(name):
    card = by_name(name)
    assert card["trend"] >= 2
    _, problems = checked(card)
    assert any("противоречит вердикту" in p for p in problems)


def test_real_card_invents_value_for_the_bank():
    """`adaptive control architecture`: теплицы, гиперзвук и патент 2006 года — банка в них нет."""
    out, problems = checked(by_name("adaptive control architecture"))
    assert any("банковского контекста" in p for p in problems)
    assert "выгода для банка не следует из документов" in out["card_warnings"]


def test_every_real_card_was_defective():
    """До правки ни одна из восьми карточек прогона проверку не проходила."""
    for card in load_cards():
        _, problems = checked(card)
        assert problems, card["name_en"]


def test_facts_reference_in_other_wording_still_counts():
    """Промпт просит «по данным источников», модель пишет «согласно данным источников»."""
    docs = [mkdoc()]
    for text in ("Динамика растёт, по данным источников.",
                 "Динамика растёт, согласно данным источников.",
                 "Рост подтверждается данными источников."):
        assert has_ref(text)
        assert not card_problems(clean_card({"explanation": text}, docs), docs, 2)
    assert not has_ref("Динамика растёт третий год подряд.")
