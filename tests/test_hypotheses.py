"""Гипотезы аналитика — третий канал кандидатов этапа 2 (`ws.hypotheses`).

Языковая модель по названию темы называет узкие технологии, каждая
проверяется живым поиском тем же конвейером, что и находки из документов.
Граница честности одна: гипотеза — вход поиска, не выдача; без документа
позиции нет. Проверяется, что канал:

1. чистит ответ модели (рубрики, повторы, само направление, самооценка
   ниже порога) и строит кандидата той же формы, что реестр методологов;
   якорь модели идёт в подсказки поиска, а не в имена;
2. не заводит вторую строку, если живой поиск нашёл ту же технологию сам;
3. ведёт гипотезу тем же конвейером: без двух документов — в исключённые с
   причиной, с документами — в выдачу с происхождением и паспортом, без
   приоритета в ранге;
4. считает счётчики с тождеством и не теряет ни одной гипотезы молча;
5. выключается флагом запроса и переменной окружения;
6. на пути генерации не читает ни датасет, ни стартовые списки фраз;
7. при исчерпании бюджета времени срезается сам, а не роняет прогон;
8. ограничивает платный веб-поиск и ленту, а резерв под него уменьшает
   потолок ранних шагов;
9. интерфейс рендерит старые ответы без полей канала.

Сеть не нужна: конвейер собран на заглушках соседних модулей.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from test_pipeline_budget import (ЛЛМ, Лента, Модель, ПамятныйКэш, ХОРОШАЯ_КАРТОЧКА,
                                  Экстрактор, документ, кандидат)
from test_yandex_search import answer as ответ_яндекса
from ws import hypotheses, knowledge, stage2
from ws import llm as llm_mod
from ws.sources import runctx
import ws.sources.yandex_search as ys

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "src"
СТАРЫЙ_ОТВЕТ = Path(__file__).resolve().parent / "data" / "deep_final_fintech_excerpt.json"


@pytest.fixture(autouse=True)
def чистый_кэш_подтверждений(monkeypatch):
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())


# --------------------------------------------------------------------------
# 1. Модуль канала
# --------------------------------------------------------------------------


@pytest.mark.parametrize("значение,ожидание", [("", True), ("1", True), ("да", True), ("0", False),
                                               ("false", False), ("off", False), ("нет", False)])
def test_канал_включён_по_умолчанию_и_выключается_переменной(monkeypatch, значение, ожидание):
    monkeypatch.setenv("WS_HYPOTHESES", значение)
    assert hypotheses.enabled() is ожидание
    assert hypotheses.enabled(True) is True and hypotheses.enabled(False) is False


def test_бюджет_гипотез_зависит_от_режима():
    assert hypotheses.limit(True) == hypotheses.HYP_MAX == 60
    assert hypotheses.limit(False) == hypotheses.HYP_MAX_NORMAL == 30


def test_очистка_снимает_рубрики_повторы_и_само_направление():
    сырые = [
        {"name_en": "Purpose-Bound Money", "name_ru": "Целевые деньги",
         "aliases": ["PBM", "purpose bound money", "programmable conditional money"],
         "companies": ["Acme Pay", ""], "where": "пилоты центробанков", "why": "первые пилоты"},
        {"name_en": "fintech solutions"},                       # рубрика: обёртка вокруг направления
        {"name_en": "agentic"},                                 # одно слово — вся отрасль
        {"name_en": "purpose bound money"},                     # повтор по ключу имени
        {"name_en": "fintech"},                                 # само направление
        {"name_en": "a very long name of six words here"},     # длиннее пяти слов
        "мусор вместо объекта",
        {"name_en": "onchain credit scoring", "why": "x" * 300},
    ]
    got = hypotheses.clean(сырые, ("fintech",), "fintech")
    assert [h["name_en"] for h in got] == ["purpose-bound money", "onchain credit scoring"]
    assert got[0]["aliases"] == ["pbm", "programmable conditional money"], "свой ключ имени в синонимы не идёт"
    assert got[0]["companies"] == ["Acme Pay"] and got[0]["name_ru"] == "Целевые деньги"
    assert len(got[1]["why"]) == 200 and got[1]["name_ru"] == "onchain credit scoring"


def test_кандидат_из_гипотезы_несёт_паспорт_и_синонимы_как_имена():
    c = hypotheses.candidate({"name_en": "purpose bound money", "name_ru": "Целевые деньги",
                              "aliases": ["pbm"], "companies": ["Acme"], "why": "ранние пилоты",
                              "where": "блоги центробанков"}, model="Qwen3 235B A22B FP8")
    assert c["name_en"] == "purpose bound money" and c["docs"] == []
    assert c["identity"] == ["purpose bound money", "pbm"], "синонимы гипотезы — тоже её имена"
    assert c["aliases_ru"] == ["Целевые деньги"]
    паспорт = c["hypothesis"]
    assert паспорт["source"] == hypotheses.SOURCE and паспорт["model"] == "Qwen3 235B A22B FP8"
    assert паспорт["name_en"] == "purpose bound money" and паспорт["companies_hint"] == ["Acme"]
    assert паспорт["why"] == "ранние пилоты" and паспорт["where"] == "блоги центробанков"
    assert паспорт["anchor"] == "" and паспорт["confidence"] is None, "полей нет — паспорт честно пуст"


@pytest.mark.parametrize("значение,ожидание", [
    (0.8, 0.8), ("0.35", 0.35), ("0,7", 0.7), ("80 %", 0.8), (80, 0.8), (1, 1.0), (0, 0.0),
    (None, None), ("", None), ("высокая", None), (True, None), (150, None), (-1, None),
])
def test_самооценка_модели_читается_как_число_от_нуля_до_единицы(значение, ожидание):
    assert hypotheses.confidence_of(значение) == ожидание


def test_очистка_разбирает_якорь_и_отбрасывает_низкую_уверенность():
    сырые = [
        {"name_en": "purpose bound money", "anchor": "Project Orchid", "confidence": 0.9,
         "aliases": ["pbm"], "companies": ["Acme Pay"]},
        {"name_en": "onchain credit scoring", "anchor": "onchain credit scoring", "confidence": "0.6"},
        {"name_en": "agentic checkout flows", "anchor": "Acme Pay", "companies": ["Acme Pay"], "confidence": "70 %"},
        {"name_en": "tokenized money market funds"},                            # поля нет — остаётся
        {"name_en": "photonic payment chip", "anchor": "none", "confidence": 0.3},  # ниже порога
        {"name_en": "nanomagnetic transaction tag", "confidence": 0.49},        # ниже порога
        {"name_en": "quantum ledger cryptography", "confidence": 0.5,           # ровно порог — остаётся
         "anchor": "a very long anchor of seven words here"},
    ]
    got = hypotheses.clean(сырые, ("fintech",), "fintech")
    assert [h["name_en"] for h in got] == ["purpose bound money", "onchain credit scoring",
                                           "agentic checkout flows", "tokenized money market funds",
                                           "quantum ledger cryptography"]
    по_имени = {h["name_en"]: h for h in got}
    assert по_имени["purpose bound money"]["anchor"] == "Project Orchid", "написание модели сохраняется"
    assert по_имени["purpose bound money"]["confidence"] == 0.9
    assert по_имени["onchain credit scoring"]["anchor"] == "", "якорь, равный имени, не дублируется"
    assert по_имени["agentic checkout flows"]["anchor"] == "" and по_имени["agentic checkout flows"]["confidence"] == 0.7, \
        "якорь, равный компании, остаётся компанией"
    assert по_имени["tokenized money market funds"]["confidence"] is None
    assert по_имени["quantum ledger cryptography"]["anchor"] == "", "слишком длинный якорь — описание, не якорь"


def test_порог_уверенности_настраивается_и_нулевой_порог_ничего_не_снимает(monkeypatch):
    сырые = [{"name_en": "purpose bound money", "confidence": 0.2},
             {"name_en": "onchain credit scoring", "confidence": 0.7}]
    monkeypatch.setattr(hypotheses, "HYP_MIN_CONFIDENCE", 0.0)
    assert len(hypotheses.clean(сырые, ("fintech",), "fintech")) == 2
    monkeypatch.setattr(hypotheses, "HYP_MIN_CONFIDENCE", 0.75)
    assert hypotheses.clean(сырые, ("fintech",), "fintech") == []


def test_якорь_идёт_в_подсказки_поиска_а_не_в_имена_гипотезы():
    c = hypotheses.candidate({"name_en": "zero knowledge tls proofs", "name_ru": "zkTLS-доказательства",
                              "aliases": ["zk tls"], "companies": ["Acme Labs"], "anchor": "zkTLS",
                              "confidence": 0.85}, model="Qwen3 235B A22B FP8")
    assert c["identity"] == ["zero knowledge tls proofs", "zk tls"], "якорь — не имя технологии"
    assert c["aliases"] == ["zk tls"], "и не поисковая фраза, засчитываемая по одному упоминанию"
    assert c["companies"] == ["Acme Labs", "zkTLS"], "якорь ищут как компанию: нужен и он, и слова технологии"
    assert c["hypothesis"]["anchor"] == "zkTLS" and c["hypothesis"]["confidence"] == 0.85
    assert c["hypothesis"]["companies_hint"] == ["Acme Labs"], "в паспорте якорь — отдельное поле"
    без_якоря = hypotheses.candidate({"name_en": "purpose bound money", "companies": ["Acme"], "anchor": ""})
    assert без_якоря["companies"] == ["Acme"]


def test_якорь_ищется_как_компания_с_упоминанием_технологии():
    """Документ по якорю засчитывается, только если в нём есть и слова технологии:
    новость о конференции или продукте, где технология не названа, — не подтверждение."""
    class Лента:
        def __init__(self):
            self.queries = []

        def search(self, term, limit=20):
            self.queries.append(term)
            if term == "zkTLS":
                return [документ("zkTLS hackathon: zero knowledge proofs of TLS sessions", 1),
                        документ("zkTLS meetup schedule announced", 2)]
            return []

    лента = Лента()
    c = hypotheses.candidate({"name_en": "zero knowledge tls proofs", "aliases": [], "anchor": "zkTLS"})
    got = stage2.search_evidence({"news": лента}, c["name_en"], aliases=c["aliases"],
                                 companies=c["companies"], wide=True,
                                 web_terms=hypotheses.HYP_YANDEX_TERMS, feed_terms=hypotheses.HYP_GNEWS_TERMS)
    assert "zkTLS" in лента.queries
    assert [d.title for d in got] == ["zkTLS hackathon: zero knowledge proofs of TLS sessions"]


def test_находка_живого_поиска_получает_паспорт_гипотезы_а_не_дубль():
    h = hypotheses.candidate({"name_en": "purpose bound money", "aliases": ["pbm"], "companies": ["Acme"]})
    найден = {"name_en": "PBM", "name_ru": "как назвал поиск", "aliases": [], "companies": ["Beta"], "docs": [3]}
    новые, совпали = hypotheses.match([найден], [h])
    assert новые == [] and совпали == ["purpose bound money"]
    assert найден["hypothesis"]["found_by_search"] is True
    # Документы и формулировка находки остаются при ней; гипотеза даёт синонимы и компании.
    assert найден["docs"] == [3] and найден["name_ru"] == "как назвал поиск"
    assert "purpose bound money" in найден["aliases"] and найден["companies"] == ["Beta", "Acme"]


def test_гипотеза_не_отбирает_паспорт_у_сигнала_реестра_и_у_другой_гипотезы():
    h1 = hypotheses.candidate({"name_en": "tokenized deposits"})
    h2 = hypotheses.candidate({"name_en": "deposit tokens", "aliases": ["tokenized deposits"]})
    строка = {"name_en": "tokenized deposits", "aliases": [], "companies": [], "docs": [1],
              "knowledge_base": {"id": "pos-1"}}
    новые, совпали = hypotheses.match([строка], [h1])
    assert новые == [] and совпали == ["tokenized deposits"] and "hypothesis" not in строка
    находка = {"name_en": "tokenized deposits", "aliases": [], "companies": [], "docs": [1]}
    новые, совпали = hypotheses.match([находка], [h1, h2])
    assert новые == [] and совпали == ["tokenized deposits", "deposit tokens"]
    assert находка["hypothesis"]["name_en"] == "tokenized deposits", "паспорт — от первой совпавшей"


def test_гипотеза_равная_поглощённому_имени_считается_совпавшей():
    """`merge_similar` обрезает синонимы находки до четырёх, а поглощённые имена
    хранит все: гипотеза, равная такому имени, должна прирасти к находке, а не
    заводить вторую строку (дымовой прогон 25.09.2026, «decentralized identity wallet»)."""
    h = hypotheses.candidate({"name_en": "decentralized identity wallet"})
    находка = {"name_en": "identity wallet", "name_ru": "x", "aliases": ["a1", "a2", "a3", "a4"],
               "companies": [], "docs": [1], "merged_from": ["decentralized identity wallet"]}
    новые, совпали = hypotheses.match([находка], [h])
    assert новые == [] and совпали == ["decentralized identity wallet"]
    assert находка["hypothesis"]["found_by_search"] is True


def test_счётчики_верят_паспорту_а_не_совпадению_имён():
    """Имя гипотезы из ТОП совпало с именем, поглощённым склейкой у чужой
    исключённой строки: гипотеза всё равно «в ТОП», а не «слилась»."""
    top = [{"name_en": "decentralized identity wallet",
            "hypothesis": {"name_en": "decentralized identity wallet"}}]
    excluded = [{"name_en": "identity wallet", "merged_names": ["decentralized identity wallet"],
                 "exclusion_reason": "зрелая"}]
    got = hypotheses.ledger(["decentralized identity wallet"], [], top, [], excluded, stage2.OVER_BUDGET_REASON)
    assert got["in_top"] == 1 and got["merged"] == 0 and "lost" not in got


def test_тождество_счётчиков_канала():
    def п(n, **kw):
        return {"name_en": n, "hypothesis": {"name_en": n, **kw}}
    top = [п("a"), {"name_en": "живая", "merged_names": ["b"]}, п("c", found_by_search=True)]
    # «k» стоит ниже ТОП, потому что её отложил потолок гипотез в ТОП: это
    # часть «ниже ТОП», а `deferred_by_cap` — сверх тождества.
    also = [п("d"), dict(п("k"), rank_penalty="подтверждения преимущественно научные; "
                                                + hypotheses.CAP_NOTE.format(n=3, word="гипотезы"))]
    excluded = [dict(п("e"), exclusion_reason=hypotheses.UNCONFIRMED + "недостаточно подтверждений"),
                dict(п("f"), exclusion_reason=hypotheses.FILTERED + "не по направлению"),
                dict(п("g"), exclusion_reason=stage2.OVER_BUDGET_REASON),
                dict(п("h"), exclusion_reason=hypotheses.UNCHECKED),
                dict(п("i"), exclusion_reason="модель отнесла к зрелым")]
    got = hypotheses.ledger(list("abcdefghijk"), ["j"], top, also, excluded, stage2.OVER_BUDGET_REASON)
    assert got == {"merged": 3, "in_top": 1, "below_top": 2, "not_confirmed": 1, "filtered": 1,
                   "rejected": 1, "cut_by_deadline": 2, "confirmed": 3, "deferred_by_cap": 1}
    assert sum(v for k, v in got.items() if k not in ("confirmed", "deferred_by_cap")) == 11, \
        "каждая гипотеза учтена ровно раз"
    потеря = hypotheses.ledger(["a", "z"], [], top, [], [], stage2.OVER_BUDGET_REASON)
    assert потеря["lost"] == ["z"]


# --------------------------------------------------------------------------
# 2. Конвейер: тот же путь, что у находок живого поиска
# --------------------------------------------------------------------------

ГИПОТЕЗЫ = [
    {"name_en": "purpose bound money", "name_ru": "Целевые деньги",
     "aliases": ["programmable conditional money"], "companies": ["Acme Pay"],
     "where": "пилоты центробанков", "why": "первые пилоты"},
    {"name_en": "agentic checkout flows", "name_ru": "Агентные сценарии оплаты",
     "aliases": [], "companies": [], "where": "", "why": ""},          # её же нашёл живой поиск
    {"name_en": "onchain credit scoring", "name_ru": "Ончейн-скоринг",
     "aliases": ["decentralized credit scoring"], "companies": [], "where": "", "why": ""},
    {"name_en": "tokenized money market funds", "name_ru": "Токенизированные фонды",
     "aliases": [], "companies": [], "where": "", "why": ""},          # документов нет
]


def прогон_с_гипотезами(monkeypatch, *, гипотезы=ГИПОТЕЗЫ, флаг=None, top: int = 15,
                        лишние_кандидаты=(), llm=None, генерация=None, **env):
    """Запрос по теме «Финтех»: одна живая находка, четыре гипотезы модели.

    Пул сбора содержит документы о живой находке и о «purpose bound money»
    (извлечение её не вынесло — как бывает с нишей в пуле); документы об
    «onchain credit scoring» приходят ТОЛЬКО прямым поиском по имени — в пуле
    сбора их нет вовсе, как у настоящей гипотезы, и они от двух изданий: след
    имени по найденным подтверждениям засчитывается только полный — два
    документа двух независимых издателей с точной фразой
    (`stage2.name_evidence_with_docs`); «tokenized money market funds» не
    находится нигде.
    """
    for k, v in env.items():
        monkeypatch.setattr(stage2, k, v)
    docs = []
    for i in range(2):
        docs.append(документ(f"agentic checkout flows launches in production, round {i}", len(docs) + 1))
    for i in range(2):
        docs.append(документ(f"purpose bound money pilot announced by bank, round {i}", len(docs) + 1))
    скрытые = [replace(документ(f"onchain credit scoring startup raises seed round {i}", 100 + i),
                       source_name=f"RSS · Издание {'AB'[i]}")
               for i in range(2)]
    вызовы: list[tuple] = []

    def стандартная(llm_, topic_ru, topic_en, text, limit=60, sink=None):
        вызовы.append((topic_ru, topic_en, text, limit))
        return [dict(h) for h in гипотезы]

    # `генерация` — своя заглушка генерации (тесты ожидания срезов).
    monkeypatch.setattr(hypotheses, "generate", генерация or стандартная)

    class ЛЛМПоиска(ЛЛМ):
        def extract_technologies(self, topic, docs_, **kw):
            свои = [{**кандидат("agentic checkout flows"),
                     "docs": [i for i, d in enumerate(docs_) if "agentic checkout flows" in d["title"]]}]
            return свои + [dict(c) for c in лишние_кандидаты]

    class ЛентаПоТермину(Лента):
        ТЕМА = {"fintech", "agentic payments", "агентные платежи", "финтех"}

        def search(self, term, limit=20):
            self.queries.append(term)
            if term.lower() in self.ТЕМА:
                return list(self.docs)[:limit * 10]
            t = term.lower()
            return [d for d in self.docs + скрытые if t in d.title.lower()][:limit]

    лента = ЛентаПоТермину(docs)
    лог: list[str] = []
    res = stage2.run_query("перспективные решения в финтехе",
                           llm or ЛЛМПоиска([], карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": лента}, Экстрактор(), Модель(), top=top,
                           progress=лог.append, hypotheses=флаг)
    return res, лог, вызовы, лента


def показанные(res) -> dict[str, dict]:
    return {r["name_en"]: r for r in res["trends"] + res["also_included"]}


def test_генерация_получает_только_тему_и_текст_запроса(monkeypatch):
    _, лог, вызовы, _ = прогон_с_гипотезами(monkeypatch)
    assert вызовы == [("финтех", "fintech", "перспективные решения в финтехе", hypotheses.HYP_MAX_NORMAL)]
    assert any("Гипотезы аналитика: предложено 4, взято в проверку 4" in s for s in лог)


def test_подтверждённые_гипотезы_стоят_в_выдаче_с_происхождением_и_документами(monkeypatch):
    res, _, _, _ = прогон_с_гипотезами(monkeypatch)
    рядом = показанные(res)
    for имя in ("purpose bound money", "onchain credit scoring"):
        r = рядом[имя]
        assert r["origin"] == hypotheses.ORIGIN_HYP
        assert r["hypothesis"]["name_en"] == имя and not r["hypothesis"].get("found_by_search")
        assert r["knowledge_base"] is None
        docs = r.get("documents") or r.get("sources")
        assert len(docs) >= 2, "в выдаче только гипотезы, подтверждённые живым поиском"
    assert рядом["purpose bound money"]["name_ru"] == "Целевые деньги", "русская формулировка модели"


def test_гипотеза_без_документов_в_исключённых_с_причиной(monkeypatch):
    res, _, _, _ = прогон_с_гипотезами(monkeypatch)
    assert "tokenized money market funds" not in показанные(res)
    строка = next(e for e in res["excluded"] if e["name_en"] == "tokenized money market funds")
    assert строка["exclusion_reason"].startswith(hypotheses.UNCONFIRMED)
    assert "недостаточно подтверждений" in строка["exclusion_reason"]
    assert строка["hypothesis"] is True and "knowledge_base" not in строка


def test_гипотеза_совпавшая_с_находкой_не_заводит_второй_строки(monkeypatch):
    res, _, _, _ = прогон_с_гипотезами(monkeypatch)
    все = [r["name_en"] for r in res["trends"] + res["also_included"] + res["excluded"]]
    assert все.count("agentic checkout flows") == 1
    r = показанные(res)["agentic checkout flows"]
    assert r["origin"] == hypotheses.ORIGIN_BOTH and r["hypothesis"]["found_by_search"] is True
    assert r["name_ru"] == "agentic checkout flows", "формулировка находки остаётся её собственной"


def test_порядок_в_топ_только_по_рангу_без_приоритета_канала(monkeypatch):
    res, _, _, _ = прогон_с_гипотезами(monkeypatch)
    порядок = [r["name_en"] for r in res["trends"]]
    ожидаемый = [r["name_en"] for r in sorted(res["trends"], key=lambda r: (-r["rank_score"], r["name_en"]))]
    assert порядок == ожидаемый and len(порядок) >= 3
    assert not any(r.get("knowledge_base") for r in res["trends"])


def test_счётчики_канала_сходятся(monkeypatch):
    res, лог, _, _ = прогон_с_гипотезами(monkeypatch)
    h = res["stats"]["hypotheses"]
    assert h["enabled"] is True and h["title"] == hypotheses.TITLE
    assert h["generated"] == 4 and h["checked"] == 4 and h["cut_by_budget"] == 0
    assert h["merged"] == 1 and h["not_confirmed"] == 1 and h["confirmed"] == 2
    assert h["in_top"] + h["below_top"] == 2 and h["filtered"] == 0 and h["rejected"] == 0
    assert h["cut_by_deadline"] == 0 and "lost" not in h
    assert h["checked"] == (h["merged"] + h["in_top"] + h["below_top"] + h["not_confirmed"]
                            + h["filtered"] + h["rejected"] + h["cut_by_deadline"])
    assert h["generated"] == h["checked"] + h["cut_by_budget"]
    assert any("Гипотезы аналитика: подтверждено документами 2 из 4" in s for s in лог)
    # Общий баланс прогона тоже сходится: гипотезы — кандидаты, как все.
    assert res["stats"]["candidates"] == len(res["excluded"]) + res["stats"]["included"]


def test_бюджет_канала_срезает_лишние_гипотезы_и_считает_их(monkeypatch):
    monkeypatch.setattr(hypotheses, "HYP_MAX_NORMAL", 2)
    res, лог, вызовы, _ = прогон_с_гипотезами(monkeypatch)
    h = res["stats"]["hypotheses"]
    assert вызовы[0][3] == 2
    assert h["generated"] == 4 and h["checked"] == 2 and h["cut_by_budget"] == 2
    assert any("срезано бюджетом 2" in s for s in лог)
    assert "onchain credit scoring" not in показанные(res)


def test_имя_снятое_фильтром_текста_уступает_гипотезе_с_документами(monkeypatch):
    """Извлечение выписало имя не из тех документов; гипотеза с тем же именем
    проходит полную проверку — в выдаче имя стоит один раз."""
    лишний = {**кандидат("onchain credit scoring"), "docs": [0]}     # документ о другом
    res, _, _, _ = прогон_с_гипотезами(monkeypatch, лишние_кандидаты=[лишний])
    все = [r["name_en"] for r in res["trends"] + res["also_included"] + res["excluded"]]
    assert все.count("onchain credit scoring") == 1
    assert показанные(res)["onchain credit scoring"]["origin"] == hypotheses.ORIGIN_HYP
    assert res["stats"]["candidates"] == len(res["excluded"]) + res["stats"]["included"]


def test_флаг_запроса_выключает_канал(monkeypatch):
    res, _, вызовы, _ = прогон_с_гипотезами(monkeypatch, флаг=False)
    assert вызовы == [], "генерация не зовётся вовсе"
    assert res["stats"]["hypotheses"] == {"enabled": False, "title": hypotheses.TITLE,
                                          "generated": 0, "checked": 0}
    assert not any(r.get("hypothesis") for r in res["trends"] + res["also_included"])
    assert not any(e.get("hypothesis") for e in res["excluded"])


def test_переменная_окружения_выключает_канал_а_флаг_сильнее(monkeypatch):
    monkeypatch.setenv("WS_HYPOTHESES", "0")
    res, _, вызовы, _ = прогон_с_гипотезами(monkeypatch)
    assert вызовы == [] and res["stats"]["hypotheses"]["enabled"] is False
    res, _, вызовы, _ = прогон_с_гипотезами(monkeypatch, флаг=True)
    assert len(вызовы) == 1 and res["stats"]["hypotheses"]["checked"] == 4


def test_отказ_генерации_не_роняет_прогон(monkeypatch):
    def поломка(*a, **k):
        raise RuntimeError("LLM недоступна на шаге «гипотезы аналитика»")
    monkeypatch.setattr(hypotheses, "generate", поломка)
    лента_лог: list[str] = []
    res = stage2.run_query("перспективные решения в финтехе", ЛЛМ([кандидат("agentic checkout flows")],
                                                                 карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": Лента([документ("agentic checkout flows launches, round 0", 1),
                                           документ("agentic checkout flows launches, round 1", 2)])},
                           Экстрактор(), Модель(), top=5, progress=лента_лог.append)
    h = res["stats"]["hypotheses"]
    assert h["enabled"] is True and h["generated"] == 0 and h["checked"] == 0
    assert "LLM недоступна" in h["error"]
    assert "error" not in res


# --------------------------------------------------------------------------
# 3. Честность: датасет и стартовые списки на пути генерации не читаются
# --------------------------------------------------------------------------


class Ловушка(dict):
    """Словарь, который нельзя читать: любое обращение — провал теста."""

    def _стоп(self, *a, **k):
        raise AssertionError("стартовые списки фраз прочитаны на пути генерации гипотез")

    __getitem__ = get = items = values = keys = __iter__ = __contains__ = _стоп


def test_датасет_и_стартовые_списки_не_читаются_на_пути_генерации(monkeypatch):
    # Что именно не должно попасть в промпт — снимаем ДО установки ловушек.
    стартовые = {ph.lower() for lst in llm_mod.SEED_TERMS.values() for ph in lst}
    стартовые |= {ph.lower() for lst in llm_mod.SEED_TERMS_WIDE.values() for ph in lst}
    сигналы = {str(s.get("query_en") or "").lower() for s in knowledge.signals()} - {""}
    assert стартовые and сигналы

    monkeypatch.setattr(llm_mod, "SEED_TERMS", Ловушка())
    monkeypatch.setattr(llm_mod, "SEED_TERMS_WIDE", Ловушка())
    for имя in ("signals", "relevant", "search_terms", "features_by_id"):
        monkeypatch.setattr(knowledge, имя, lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("датасет прочитан на пути генерации гипотез")))

    промпты: list[tuple] = []

    class Модель235:
        available = True

        def model_for(self, step):
            return "qwen3-235b-a22b-fp8"

        def complete_json(self, step, system, user, max_tokens=3000, use_cache=True,
                          valid=None, timeout=None):
            промпты.append((step, system, user, max_tokens, valid, timeout))
            return {"hypotheses": [{"name_en": "purpose bound money", "aliases": ["pbm"],
                                    "anchor": "Project Orchid", "confidence": 0.9},
                                   {"name_en": "fintech platforms", "confidence": 0.95},
                                   {"name_en": "photonic payment chip", "anchor": "", "confidence": 0.2}]}

    got = hypotheses.generate(Модель235(), "финтех", "fintech", "перспективные решения в финтехе", limit=30)
    assert [h["name_en"] for h in got] == ["purpose bound money"], \
        "три среза — один список без повторов; рубрика и низкая уверенность сняты"
    assert got[0]["anchor"] == "Project Orchid" and got[0]["confidence"] == 0.9
    assert len(промпты) == len(hypotheses.LENSES)
    for step, system, user, max_tokens, valid, timeout in промпты:
        assert step == hypotheses.STEP and llm_mod.step_role(step) == llm_mod.ROLE_HYP
        assert user.startswith("Направление: финтех (fintech)\nЗапрос пользователя: «перспективные решения в финтехе».\n"
                               "Подобласти этого захода: ")
        assert user.endswith("Дай 12 гипотез.")          # (30 + 6) / 3 среза
        assert valid is hypotheses.answer_is_useful and timeout == hypotheses.HYP_TIMEOUT_S
        текст = (system + "\n" + user).lower()
        assert not any(ph in текст for ph in стартовые), "в промпт попали стартовые списки"
        assert not any(ph in текст for ph in сигналы), "в промпт попали формулировки датасета"
    assert {u.split("Подобласти этого захода: ")[1].split(".\n")[0] for _, _, u, *_ in промпты} == set(hypotheses.LENSES)
    assert hypotheses.model_name(Модель235()) == "Qwen3 235B A22B FP8"


def test_промпт_генерации_требует_якорь_самооценку_и_запрещает_выдумки():
    """Промпт после настройки 25.09.2026: только то, о чём модель знает публикации
    и проекты, с якорем и самооценкой; «первые в мире» устройства запрещены;
    примеры в промпте — не из датасета и не из стартовых списков (см. ловушку выше)."""
    текст = hypotheses.HYP_SYSTEM
    assert "аналитик технологического радара" in текст
    for поле in ("name_en", "name_ru", "aliases", "anchor", "companies", "where", "confidence"):
        assert f'"{поле}"' in текст, поле
    assert "якор" in текст.lower() and "первые в мире" in текст
    assert "0.5" in текст and str(hypotheses.HYP_MIN_CONFIDENCE) == "0.5", "порог в промпте и в коде один"
    assert "2–4" in текст and "searchable name" in текст


def test_модуль_гипотез_не_импортирует_реестр_и_стартовые_списки():
    дерево = ast.parse(Path(hypotheses.__file__).read_text(encoding="utf-8"))
    for узел in ast.walk(дерево):
        if isinstance(узел, ast.ImportFrom):
            assert "knowledge" not in (узел.module or "")
            assert not any("knowledge" in a.name or "SEED" in a.name for a in узел.names)
        if isinstance(узел, ast.Import):
            assert not any("knowledge" in a.name for a in узел.names)
    имена = {n.id for n in ast.walk(дерево) if isinstance(n, ast.Name)}
    имена |= {n.attr for n in ast.walk(дерево) if isinstance(n, ast.Attribute)}
    assert not {"SEED_TERMS", "SEED_TERMS_WIDE", "signals", "relevant", "search_terms"} & имена


def test_пустой_ответ_модели_негоден_и_в_кэш_не_идёт():
    """Qwen3 235B на первой версии промпта отвечал `{"hypotheses": []}` за секунду;
    такой ответ — не данные, и на 30 суток в кэш он попадать не должен."""
    assert not hypotheses.answer_is_useful('{"hypotheses": []}')
    assert not hypotheses.answer_is_useful("Не могу помочь с этим запросом")
    assert not hypotheses.answer_is_useful('{"hypotheses": [{"name_en": "a b"}, {"name_en": "c d"}]}')
    assert hypotheses.answer_is_useful('{"hypotheses": [{"name_en": "a b"}, {"name_en": "c d"}, {"name_en": "e f"}]}')
    assert hypotheses.answer_is_useful('[{"name_en": "a"}, {"name_en": "b"}, {"name_en": "c"}]')


def test_срезы_сливаются_вперемежку_а_отказ_одного_среза_не_роняет_шаг():
    ответы = {
        hypotheses.LENSES[0]: [{"name_en": "grid forming inverter"}, {"name_en": "solid state sodium battery"},
                               {"name_en": "perovskite tandem cell"}],
        hypotheses.LENSES[1]: None,                       # срез отказал
        hypotheses.LENSES[2]: [{"name_en": "dynamic line rating"}, {"name_en": "grid forming inverter"},
                               {"name_en": "virtual power plant"}],
    }

    class Модель:
        available = True

        def complete_json(self, step, system, user, max_tokens=3000, use_cache=True, valid=None, timeout=None):
            lens = user.split("Подобласти этого захода: ")[1].split(".\n")[0]
            if ответы[lens] is None:
                raise RuntimeError("LLM недоступна на шаге «гипотезы аналитика»")
            return {"hypotheses": ответы[lens]}

    got = [h["name_en"] for h in hypotheses.generate(Модель(), "энергетика", "energy", "энергетика", limit=30)]
    assert got == ["grid forming inverter", "dynamic line rating", "solid state sodium battery",
                   "perovskite tandem cell", "virtual power plant"]

    class ВсёОтказало:
        available = True

        def complete_json(self, *a, **k):
            raise RuntimeError("LLM недоступна на шаге «гипотезы аналитика»")

    with pytest.raises(RuntimeError, match="ни по одному срезу"):
        hypotheses.generate(ВсёОтказало(), "энергетика", "energy", "энергетика", limit=30)


@pytest.mark.parametrize("имя", [
    "ai security incident response systems", "ai security threat hunting tools",
    "adversarial training algorithms", "ai security zero-trust architectures",
    "ai security blockchain integration", "regulatory tech compliance platforms",
    "ai security machine learning models",
])
def test_зонтики_запасной_модели_снимаются(имя):
    """Ответ YandexGPT 5.1 на первую версию промпта (25.09.2026): четыре-пять
    слов, из которых содержательных нет, — такие имена не должны доходить до
    поиска подтверждений и тратить обращения. Зрелые, но содержательные имена
    («ai-driven fraud detection») здесь не снимаются: это дело правил зрелости."""
    assert hypotheses.is_umbrella(имя, ("ai", "security", "fintech"))


@pytest.mark.parametrize("имя", [
    "ai model watermarking", "homomorphic encryption for ai", "privacy-preserving ai training",
    "purpose bound money", "on-chain credit scoring", "federated learning security protocols",
    "zero-knowledge proofs for payments", "robot foundation model",
])
def test_имена_механизмов_за_зонтики_не_принимаются(имя):
    assert not hypotheses.is_umbrella(имя, ("ai", "security", "fintech", "robotics"))


def test_без_ключа_модели_канал_молчит():
    class БезКлюча:
        available = False

        def complete_json(self, *a, **k):
            raise AssertionError("без ключа модель не зовётся")

    assert hypotheses.generate(БезКлюча(), "финтех", "fintech", "финтех") == []


# --------------------------------------------------------------------------
# 4. Бюджет времени и обращений
# --------------------------------------------------------------------------


def test_дедлайн_срезает_гипотезы_а_не_роняет_прогон(monkeypatch):
    """Гипотеза, до которой не дошли по времени, — «не проверена», а не
    «не подтверждена документами»: причина и счётчик называют время."""
    # Извлечение «думает» дольше бюджета: к шагу подтверждений он исчерпан.
    # Документы 0 и 1 пула — о живой находке (см. `прогон_с_гипотезами`).
    llm = ЛЛМ([{**кандидат("agentic checkout flows"), "docs": [0, 1]}],
              карточка=ХОРОШАЯ_КАРТОЧКА, пауза_извлечения=0.08)
    res, лог, _, _ = прогон_с_гипотезами(monkeypatch, llm=llm, PIPELINE_BUDGET_S=0.03)
    assert "error" not in res
    h = res["stats"]["hypotheses"]
    assert h["cut_by_deadline"] == 3 and h["merged"] == 1 and "lost" not in h
    assert h["checked"] == (h["merged"] + h["in_top"] + h["below_top"] + h["not_confirmed"]
                            + h["filtered"] + h["rejected"] + h["cut_by_deadline"])
    причины = {e["name_en"]: e["exclusion_reason"] for e in res["excluded"]}
    for имя in ("purpose bound money", "onchain credit scoring", "tokenized money market funds"):
        assert причины[имя] in (hypotheses.UNCHECKED, stage2.OVER_BUDGET_REASON)
        assert not причины[имя].startswith(hypotheses.UNCONFIRMED)
    assert res["stats"]["ограничение_времени"]["гипотез не проверено"] == 3
    assert any("не проверено по времени" in s for s in лог)
    assert res["stats"]["candidates"] == len(res["excluded"]) + res["stats"]["included"]


class Запись:
    """Источник, который только записывает запросы."""

    def __init__(self):
        self.queries: list[str] = []

    def search(self, term, limit=20):
        self.queries.append(term)
        return []


def test_гипотезе_достаются_два_обращения_веб_поиска_и_одно_к_ленте():
    ya, gn, news = Запись(), Запись(), Запись()
    stage2.search_evidence({"yandex": ya, "gnews": gn, "news": news}, "purpose bound money",
                           aliases=["programmable conditional money", "pbm"],
                           companies=["Acme Pay", "Beta"], ru_terms=["целевые деньги"],
                           wide=True, web_terms=hypotheses.HYP_YANDEX_TERMS,
                           feed_terms=hypotheses.HYP_GNEWS_TERMS)
    # Задания выполняются параллельно: важны состав и число обращений,
    # а не порядок входа потоков в заглушку источника.
    assert Counter(ya.queries) == Counter(["purpose bound money", "целевые деньги"]), \
        "ровно два обращения: имя и русская формулировка, компании не идут"
    assert gn.queries == ["purpose bound money"]
    # Бесплатной ленте — всё: синонимы, русская формулировка, компании.
    assert Counter(news.queries) == Counter(["purpose bound money", "programmable conditional money",
                                           "целевые деньги", "Acme Pay", "Beta"])


def test_широкий_поиск_реестра_потолками_не_ограничен():
    ya, gn = Запись(), Запись()
    stage2.search_evidence({"yandex": ya, "gnews": gn}, "purpose bound money",
                           aliases=["programmable conditional money", "pbm"],
                           companies=["Acme Pay"], ru_terms=["целевые деньги"], wide=True)
    assert len(ya.queries) > hypotheses.HYP_YANDEX_TERMS and len(gn.queries) == 2


def test_кэш_подтверждений_различает_поиск_с_потолками(monkeypatch):
    кэш = ПамятныйКэш()
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", кэш)
    stage2.evidence_for({"yandex": Запись()}, "purpose bound money", [], wide=True, web_terms=2, feed_terms=1)
    stage2.evidence_for({"yandex": Запись()}, "purpose bound money", [], wide=True)
    assert len(кэш.data) == 2, "широкий поиск и поиск с потолками — разные ответы"


def test_резерв_под_гипотезы_уменьшает_потолок_веб_поиска_для_ранних_шагов(tmp_path, monkeypatch):
    ys.reset_budget()
    try:
        src = ys.YandexSearch(api_key="test-key", folder_id="test-folder")
        src.cache.dir = tmp_path / "cache"
        src.cache.dir.mkdir(parents=True, exist_ok=True)
        обращения: list[dict] = []
        monkeypatch.setattr(src, "_post", lambda body: (обращения.append(body), ответ_яндекса())[1])
        # Резерв вычитается из потолка ПРОГОНА (`MAX_REQUESTS`), а не из
        # подбюджета экземпляра — иначе он обнулял бы маленький коннектор
        # проверки фраз (`llm.PROBE_WEB_MAX`); здесь потолок прогона и есть 3.
        monkeypatch.setattr(ys, "MAX_REQUESTS", 3)
        src.max_requests = 3
        runctx.reserve(ys.BUDGET_KEY, 2)
        assert src.search("первый термин"), "один слот сверх резерва есть"
        assert src.search("второй термин") == [], "резерв ранним шагам недоступен"
        runctx.reserve(ys.BUDGET_KEY, 0)
        assert src.search("третий термин") and src.search("четвёртый термин"), "шаг гипотез получает отложенное"
        assert src.search("пятый термин") == []
        assert len(обращения) == 3
    finally:
        ys.reset_budget()


# --------------------------------------------------------------------------
# 5. Совместимость: старые ответы без полей канала
# --------------------------------------------------------------------------


def test_старый_ответ_без_гипотез_рендерится_интерфейсом():
    """Выдержка из финального глубокого прогона 23.09.2026 (deep-final, Финтех):
    ни `stats.hypotheses`, ни `hypothesis` у позиций нет — интерфейс обязан
    читать эти поля как необязательные, а сводка и пометки — молчать."""
    data = json.loads(СТАРЫЙ_ОТВЕТ.read_text(encoding="utf-8"))
    assert "hypotheses" not in data["stats"] and data["stats"]["режим"] == "глубокий поиск"
    assert all("hypothesis" not in t for t in data["trends"] + data["also_included"] + data["excluded"])
    assert all(t.get("origin") == "живой поиск" for t in data["trends"])

    types = (WEB / "types.ts").read_text(encoding="utf-8")
    assert "hypothesis?: HypothesisPassport | null;" in types
    assert "hypotheses?: HypothesesStats;" in types and "hypothesis?: boolean;" in types
    origin = (WEB / "components" / "Origin.tsx").read_text(encoding="utf-8")
    assert "if (!hyp) return null;" in origin, "паспорт без поля не рисуется"
    assert "if (!h || !h.checked) return '';" in origin, "сводка без счётчиков молчит"
    stats_bar = (WEB / "components" / "StatsBar.tsx").read_text(encoding="utf-8")
    assert "stats.hypotheses;" in stats_bar and "if (hyp?.checked)" in stats_bar
    report = (WEB / "pages" / "ReportPage.tsx").read_text(encoding="utf-8")
    assert "hypothesesSummary(stats?.hypotheses)" in report
    assert "<HypothesisBlock hyp={t.hypothesis} />" in report
    excluded = (WEB / "components" / "ExcludedTable.tsx").read_text(encoding="utf-8")
    assert "item.hypothesis && <OriginBadge" in excluded
    # Ниже ТОП поле переносится в строку только если пришло объектом.
    also = (WEB / "components" / "AlsoIncluded.tsx").read_text(encoding="utf-8")
    assert "typeof item.hypothesis === 'object' ? item.hypothesis : null" in also


def test_строки_ниже_топ_и_исключённые_несут_паспорт_гипотезы(monkeypatch):
    """Форма ответа: `hypothesis` — объект у позиций, `true` у исключённых, как у реестра."""
    res, _, _, _ = прогон_с_гипотезами(monkeypatch, top=1)
    ниже = {r["name_en"]: r for r in res["also_included"]}
    assert ниже, "мест в ТОП одно — остальные позиции ниже ТОП"
    for r in ниже.values():
        assert "hypothesis" in r and "origin" in r
        if r["hypothesis"]:
            assert r["hypothesis"]["source"] == hypotheses.SOURCE
    for e in res["excluded"]:
        assert e.get("hypothesis") in (None, True)
