"""Канонизация финального списка этапа 2: имена одной технологии — одна позиция.

Замер, ради которого это написано. Заказчик проверяет сервис свободным
запросом и сверяет ТОП-15 со своим датасетом, то есть читает список глазами.
На сохранённых прогонах по финтеху (`~/weak-signals-data`, overlap/repeat,
overlap2-pilot, results4) пятнадцать мест занимали девять-двенадцать различных
технологий: «know your agent» и «kya (know your agent)»; «stablecoin
infrastructure», «stablecoin rails» и «stablecoin payments»; «agent identity
verification», «ai agent verification» и «ai identity verification»; «quantum
resistant cryptography» и «post quantum cryptography». Обе прежние склейки эти
пары пропускали: `merge_similar` ищет общие СЛОВА, `merge_by_docs` — общие
ДОКУМЕНТЫ, а здесь разные слова и разные заметки об одном и том же.

Переигровка тех же прогонов после канонизации (те же строки, тот же отбор
ТОП): различных технологий в ТОП-15 стало 13, 14 и 13 против 11, 12 и 11,
и ни одно имя, по которому сигнал организаторов попал в ТОП, из выдачи не
пропало — снятые имена остаются при позиции полем `merged_names`.

Тесты детерминированные, без сети и без ключей: вердикт модели по спорным
парам подставляется заглушкой.
"""

from __future__ import annotations

import json

import pytest

from ws import stage2
from ws.sources.base import CODE, NEWS, PUBLICATION

AREA = {"fintech", "финтех"}


def shape(name: str, expansions=None):
    return stage2.name_shape(name, AREA, expansions)


def same(a: str, b: str, expansions=None) -> str:
    return stage2.same_technology(shape(a, expansions), shape(b, expansions))


def row(name: str, rank: float = 0.5, docs=None, **extra) -> dict:
    """Строка финального списка: имя, ранг и подтверждения — больше правилу нечего."""
    return dict({"name_en": name, "name_ru": name, "probability": 0.9, "score": 5,
                 "rank_score": rank,
                 "documents": docs if docs is not None else [
                     {"url": f"https://example.org/{name.replace(' ', '-')}",
                      "title": name, "source_type": NEWS, "trust_level": 2}]},
                **extra)


# --- разбор имени ---------------------------------------------------------

def test_canon_text_folds_synonyms():
    """«quantum resistant» и «post quantum» — одно и то же слово, «-» не мешает."""
    assert stage2.canon_text("Quantum-resistant cryptography") == "postquantum cryptography"
    assert stage2.canon_text("post quantum cryptography") == "postquantum cryptography"
    assert stage2.canon_text("quantum resistant distributed ledger") == "postquantum blockchain"


def test_canon_forms_splits_the_parenthetical():
    """Имя со скобками называет обе формы сразу — сравнивать надо с каждой."""
    assert stage2.canon_forms("kya (know your agent)") == ["kya", "know your agent"]
    assert stage2.canon_forms("explainable ai (xai)") == ["explainable ai", "xai"]
    assert stage2.canon_forms("stablecoin rails") == ["stablecoin rails"]


@pytest.mark.parametrize("phrase, abbr", [
    ("know your agent", "kya"),
    ("proof of reserves", "por"),          # служебное слово входит в аббревиатуру
    ("proof of reserves", "pr"),           # и не входит — обе формы живут
    ("post quantum cryptography", "pqc"),
])
def test_canon_initials(phrase, abbr):
    assert abbr in stage2.canon_initials(phrase)


def test_canon_initials_ignores_single_words_and_long_forms():
    """Однословная фраза аббревиатуры не даёт, длинная — не аббревиатура."""
    assert stage2.canon_initials("stablecoins") == set()
    assert "abcdefg" not in stage2.canon_initials("a b c d e f g")


def test_canon_head_drops_the_class_of_solution():
    """«infrastructure», «rails», «payments» — класс решения, а не технология."""
    assert stage2.canon_head(("infra", "stabl")) == ("stabl",)
    assert stage2.canon_head(("payme", "stabl")) == ("stabl",)
    # Имя из одного класса решений: отбрасывать нечего, иначе оно слилось бы
    # с любым другим таким же.
    assert stage2.canon_head(("payme", "rail")) == ("payme", "rail")


def test_canon_expansions_reads_the_decoding_from_the_list_itself():
    """Расшифровка берётся из соседнего имени прогона, а не из словаря сокращений."""
    exp = stage2.canon_expansions(["tokenized real world assets", "institutional rwa tokenization"])
    assert set(exp["rwa"]) == {"real", "world", "asset"}
    assert stage2.canon_expansions(["stablecoin rails"]).get("rwa") is None


# --- дешёвые правила ------------------------------------------------------

def test_abbreviation_and_its_expansion_are_one_technology():
    """«kya framework» и «know your agent»: общих слов нет вовсе."""
    assert same("kya framework", "know your agent") == "аббревиатура и расшифровка"
    assert same("kya (know your agent)", "know your agent") == "одно ядро имени"
    assert same("kya (know your agent)", "kya framework")


def test_synonymous_tail_is_one_class_of_solutions():
    """Три имени одного: «rails», «infrastructure», «payments» — хвост-класс."""
    for other in ("stablecoin rails", "stablecoin payments", "regulated stablecoin payments"):
        assert same("stablecoin infrastructure", other).startswith("синонимичный хвост")
    assert same("agentic payments", "agent payment protocols").startswith("синонимичный хвост")


def test_generic_head_does_not_hold_an_extra_word():
    """«agentic payments» и «ai loan servicing agents» — не один класс решений.

    Оба имени с хвостом-классом («payments», «servicing»), головы «agent» и
    «agent loan» вложены с одним лишним словом — но общее в них только слово
    действующего лица. На стенде 22.09.2026 по этой вложенности в «agentic
    payments» свелись четыре имени со словом «agent». Равные головы правило
    не трогает: «agentic payments» и «agent payment protocols» — одно.
    """
    assert not same("agentic payments", "ai loan servicing agents")
    assert not same("agentic payments", "financial agentic platforms")
    assert same("agentic payments", "agent payment protocols").startswith("синонимичный хвост")
    # Лишнее слово держится на настоящем слове технологии — вложенность работает.
    assert same("stablecoin infrastructure", "regulated stablecoin payments")
    assert same("agent to agent finance", "agentic finance automation")


def test_synonymous_wording_is_one_technology():
    """«quantum resistant» и «post quantum» — два написания одного понятия."""
    assert same("quantum resistant cryptography", "post quantum cryptography") == "одно ядро имени"
    assert same("quantum resistant blockchain", "quantum resistant distributed ledger")


def test_nested_cores_are_one_technology():
    """«ai agent verification» ⊂ «agent identity verification» — уточнение, не вторая технология."""
    assert same("agent identity verification", "ai agent verification")
    assert same("agent identity verification", "ai identity verification")


def test_abbreviation_inside_the_name_is_expanded_before_comparison():
    """«institutional RWA tokenization» и «tokenized real world assets» — одно."""
    names = ["tokenized real world assets", "institutional rwa tokenization"]
    exp = stage2.canon_expansions(names)
    assert same(*names, expansions=exp)
    assert not same(*names)          # без расшифровки правило молчит


@pytest.mark.parametrize("a, b", [
    # Зонтичное имя без хвоста-класса не поглощает инфраструктуру: ровно та
    # опасность, из-за которой `merge_similar` не трогает односложные ядра.
    ("fiat stablecoins", "stablecoin infrastructure"),
    ("local currency stablecoin", "stablecoin rails"),
    ("stablecoin yield", "stablecoin payments"),
    # Разные технологии одной области.
    ("embedded lending", "tokenized equities"),
    ("decentralized identity wallets", "agent identity verification"),
    ("zero knowledge kyc", "ai credit scoring"),
    # Два лишних слова в ядре — уже другой класс решения.
    ("industrial foundation models", "industrial time series foundation models"),
])
def test_different_technologies_stay_apart(a, b):
    assert same(a, b) == ""


# --- свод строк -----------------------------------------------------------

def test_canonize_collapses_the_four_groups_of_the_saved_runs():
    """Четыре группы двойников с сохранённых прогонов — четыре позиции."""
    names = ["know your agent", "kya (know your agent)", "kya framework",
             "stablecoin infrastructure", "stablecoin rails", "stablecoin payments",
             "agent identity verification", "ai agent verification", "ai identity verification",
             "quantum resistant cryptography", "post quantum cryptography"]
    rows = [row(n, rank=1.0 - i / 100) for i, n in enumerate(names)]
    out, merges = stage2.canonize(rows, AREA)
    assert [r["name_en"] for r in out] == [
        "know your agent", "stablecoin infrastructure",
        "agent identity verification", "quantum resistant cryptography"]
    assert sum(len(m["merged"]) for m in merges) == len(names) - 4


def test_canonize_does_not_depend_on_the_order_of_rows():
    """Сравниваются ВСЕ пары: у `merge_similar` результат зависел от порядка."""
    names = ["ai identity verification", "agent identity verification", "ai agent verification"]
    for order in (names, list(reversed(names)), [names[1], names[0], names[2]]):
        rows = [row(n, rank=0.9 if n == "agent identity verification" else 0.5) for n in order]
        out, _ = stage2.canonize(rows, AREA)
        assert [r["name_en"] for r in out] == ["agent identity verification"]


def test_canonize_keeps_the_strongest_row_of_the_group():
    """Позицией остаётся строка с большим рангом: у неё измерены признаки.

    На прогоне по робототехнике «neuromorphic optoelectronic sensors» с рангом
    0,82 иначе ушёл бы под имя двойника с рангом 0,32 — сигнал организаторов
    упал бы из головы списка в хвост.
    """
    rows = [row("stablecoin payments", rank=0.30), row("stablecoin rails", rank=0.82)]
    out, _ = stage2.canonize(rows, AREA)
    assert [r["name_en"] for r in out] == ["stablecoin rails"]
    assert out[0]["rank_score"] == 0.82


def test_canonize_prefers_the_expansion_to_the_abbreviation():
    """«kya framework» не станет именем позиции, даже если её ранг выше."""
    rows = [row("kya framework", rank=0.9), row("know your agent", rank=0.4)]
    out, _ = stage2.canonize(rows, AREA)
    assert out[0]["name_en"] == "know your agent"
    assert out[0]["merged_names"] == ["kya framework"]


def test_merged_position_keeps_every_name_and_says_why():
    """Ни одно имя не пропадает: заказчик сверяет ТОП со своим датасетом по именам."""
    rows = [row("quantum resistant cryptography", rank=0.7),
            row("post quantum cryptography", rank=0.6)]
    out, merges = stage2.canonize(rows, AREA)
    assert out[0]["merged_names"] == ["post quantum cryptography"]
    assert "одно ядро имени" in out[0]["merged_reason"]
    assert merges == [{"kept": "quantum resistant cryptography",
                       "merged": ["post quantum cryptography"],
                       "reason": out[0]["merged_reason"]}]


def test_merged_position_inherits_the_documents_of_every_twin():
    """Подтверждения берутся по кругу: у лидера их обычно уже восемь, и
    источники двойника иначе не попали бы в карточку вовсе."""
    lead = row("stablecoin infrastructure", rank=0.8, docs=[
        {"url": f"https://a.example/{i}", "title": f"a{i}", "source_type": NEWS,
         "trust_level": 2} for i in range(stage2.EVIDENCE_LIMIT)])
    twin = row("stablecoin rails", rank=0.4, docs=[
        {"url": f"https://b.example/{i}", "title": f"b{i}", "source_type": CODE,
         "trust_level": 2, "extra": {"stars": 900}} for i in range(4)])
    out, _ = stage2.canonize([lead, twin], AREA)
    urls = [d["url"] for d in out[0]["documents"]]
    assert len(urls) == len(set(urls)) <= stage2.CANON_DOCS_MAX
    assert any(u.startswith("https://b.example") for u in urls)
    # Число первичных подтверждений пересчитано по объединённому набору.
    assert out[0]["primary_sources"] == len(stage2.primary_docs(out[0]["documents"]))


def test_merged_position_drops_the_same_document_under_two_addresses():
    one = {"url": "https://x.example/a", "title": "Одна и та же заметка",
           "source_type": NEWS, "trust_level": 2}
    two = dict(one, url="https://x.example/a?utm=1")
    out, _ = stage2.canonize([row("stablecoin rails", 0.8, [one]),
                              row("stablecoin payments", 0.4, [two])], AREA)
    assert len(out[0]["documents"]) == 1


def test_canonize_leaves_different_technologies_alone():
    names = ["embedded lending", "tokenized equities", "decentralized identity wallets",
             "fiat stablecoins", "stablecoin infrastructure"]
    out, merges = stage2.canonize([row(n) for n in names], AREA)
    assert [r["name_en"] for r in out] == names
    assert merges == []
    assert all("merged_names" not in r for r in out)


# --- спорные пары и вердикт модели ----------------------------------------

def test_disputed_pairs_are_only_those_the_rules_did_not_solve():
    """«agentic commerce» и «agentic payments» правилом не решить: ответ зависит
    от того, стоит ли за уточнением отдельная технология."""
    rows = [row("agentic commerce"), row("agentic payments"),
            row("agent payment protocols"), row("embedded lending")]
    shapes = [shape(r["name_en"]) for r in rows]
    pairs = stage2.canon_disputed(rows, shapes, lambda i, j: False)
    assert ("agentic commerce", "agentic payments") in pairs
    # У пары, решённой правилом, спрашивать нечего — её отсеивает `joined`.
    solved = stage2.canon_disputed(rows, shapes, lambda i, j: {i, j} == {1, 2})
    assert ("agentic payments", "agent payment protocols") not in solved
    # Имя без общих слов в вопрос не идёт.
    assert all("embedded lending" not in p for p in pairs)


def test_disputed_pairs_are_capped_by_similarity():
    """Если пар больше потолка, вопрос достаётся самым похожим."""
    rows = [row("agentic payments"), row("agentic commerce"),
            row("agentic finance"), row("multi agent ai governance")]
    shapes = [shape(r["name_en"]) for r in rows]
    pairs = stage2.canon_disputed(rows, shapes, lambda i, j: False, limit=2)
    assert len(pairs) == 2
    assert ("agentic payments", "agentic commerce") in pairs


def test_model_verdict_joins_a_disputed_pair():
    """Вердикт модели «одна технология» сводит пару, которую правила не решили."""
    rows = [row("agentic commerce", rank=0.8), row("agentic payments", rank=0.7)]
    asked: list = []

    def judge(pairs):
        asked.extend(pairs)
        return {p: True for p in pairs}

    out, merges = stage2.canonize(rows, AREA, judge=judge)
    assert ("agentic commerce", "agentic payments") in asked
    assert [r["name_en"] for r in out] == ["agentic commerce"]
    assert merges[0]["reason"].endswith("модель: одна и та же технология")


def test_model_verdict_no_keeps_the_rows_apart():
    out, merges = stage2.canonize([row("agentic commerce"), row("agentic payments")],
                                  AREA, judge=lambda pairs: {p: False for p in pairs})
    assert len(out) == 2 and merges == []


def test_canonize_survives_a_broken_judge():
    """Отказ модели не ломает запрос: правила по именам уже отработали."""
    def judge(pairs):
        raise RuntimeError("429")

    rows = [row("stablecoin rails", 0.8), row("stablecoin payments", 0.4),
            row("agentic commerce"), row("agentic payments")]
    out, _ = stage2.canonize(rows, AREA, judge=judge)
    assert [r["name_en"] for r in out] == ["stablecoin rails", "agentic commerce",
                                           "agentic payments"]


# --- вопрос к модели: кэш и деградация ------------------------------------

class FakeLLM:
    """Двойник `ws.llm.LLM` на один шаг: отвечает заранее заданным JSON."""

    def __init__(self, answer=None, fail=False, available=True):
        self.model = "yandexgpt-5.1"
        self.available = available
        self.answer = answer
        self.fail = fail
        self.asked: list[str] = []

    def complete_json(self, step, system, user, max_tokens=3000):
        self.asked.append(user)
        if self.fail:
            raise RuntimeError("сеть недоступна")
        return self.answer


def test_ask_same_technology_reads_the_answer(tmp_path):
    llm = FakeLLM([{"i": 0, "same": True}, {"i": 1, "same": False}])
    pairs = [("a b", "c d"), ("e f", "g h")]
    got = stage2.ask_same_technology(llm, pairs, cache_file=tmp_path / "canon.json")
    assert got == {pairs[0]: True, pairs[1]: False}
    assert json.loads(user_of(llm)) == [{"i": 0, "a": "a b", "b": "c d"},
                                        {"i": 1, "a": "e f", "b": "g h"}]


def user_of(llm: FakeLLM) -> str:
    return llm.asked[-1]


def test_ask_same_technology_reuses_the_cache(tmp_path):
    """Вердикт по паре не зависит от того, что ещё попало в выдачу, — и
    переиспользуется в соседнем прогоне той же области без обращения к модели."""
    cache = tmp_path / "canon.json"
    first = FakeLLM([{"i": 0, "same": True}])
    stage2.ask_same_technology(first, [("a b", "c d")], cache_file=cache)
    second = FakeLLM([{"i": 0, "same": False}])
    got = stage2.ask_same_technology(second, [("a b", "c d")], cache_file=cache)
    assert got == {("a b", "c d"): True}
    assert second.asked == []


def test_ask_same_technology_keys_the_cache_by_model(tmp_path):
    """После смены модели вердикты пересчитываются: иначе замер моделей
    сравнивал бы кэш сам с собой."""
    cache = tmp_path / "canon.json"
    stage2.ask_same_technology(FakeLLM([{"i": 0, "same": True}]), [("a b", "c d")],
                               cache_file=cache)
    other = FakeLLM([{"i": 0, "same": False}])
    other.model = "qwen3.6-35b-a3b"
    assert stage2.ask_same_technology(other, [("a b", "c d")], cache_file=cache) == {
        ("a b", "c d"): False}


@pytest.mark.parametrize("llm", [
    FakeLLM(fail=True),                       # сеть, 429, таймаут
    FakeLLM(answer={"не": "массив"}),         # нечитаемый ответ
    FakeLLM(answer=[{"i": 0, "same": True}], available=False),   # ключей нет
])
def test_ask_same_technology_degrades_without_an_answer(llm, tmp_path):
    assert stage2.ask_same_technology(llm, [("a b", "c d")], cache_file=tmp_path / "c.json") == {}


def test_ask_same_technology_does_not_cache_a_refusal(tmp_path):
    """Отказ пакета — не данные: иначе один сбой навсегда оставил бы пару
    неразобранной."""
    cache = tmp_path / "canon.json"
    stage2.ask_same_technology(FakeLLM(fail=True), [("a b", "c d")], cache_file=cache)
    good = FakeLLM([{"i": 0, "same": True}])
    assert stage2.ask_same_technology(good, [("a b", "c d")], cache_file=cache) == {
        ("a b", "c d"): True}


# --- ранг считается дважды ------------------------------------------------

def test_rank_included_is_idempotent(doc):
    """Ранг считается до канонизации и после неё; пометка прошлого прохода,
    которой в новом ранге уже нет, не должна оставаться в выдаче."""
    paper = doc("Статья", source_type=PUBLICATION, trust_level=1)
    r = {"name_en": "solid state battery", "probability": 0.9, "score": 5,
         "documents": [paper.to_dict()], "features": {}}
    stage2.rank_included([r], {}, set())
    assert "нет практических подтверждений" in r["rank_penalty"]
    r["documents"].append(doc("Новость", source_type=NEWS, trust_level=2).to_dict())
    stage2.rank_included([r], {}, set())
    assert "нет практических подтверждений" not in (r.get("rank_penalty") or "")


# --- вместе с отбором ТОП -------------------------------------------------

def test_canonization_frees_places_in_the_top():
    """Место, освобождённое двойником, достаётся следующему кандидату.

    Ровно это и меряет заказчик: он читает пятнадцать строк и считает, сколько
    в них РАЗЛИЧНЫХ технологий.
    """
    twins = ["stablecoin infrastructure", "stablecoin rails", "stablecoin payments"]
    others = ["embedded lending", "tokenized equities", "decentralized identity wallets"]
    rows = [row(n, rank=0.9 - i / 100) for i, n in enumerate(twins + others)]
    assert len(stage2.select_top([dict(r) for r in rows], 4, AREA, {})) == 4
    merged, _ = stage2.canonize(rows, AREA)
    top = stage2.select_top(merged, 4, AREA, {})
    assert [r["name_en"] for r in top] == ["stablecoin infrastructure"] + others
