"""База знаний методологов — второй канал кандидатов этапа 2 (`ws.knowledge`).

Заказчик проверяет решение открытым запросом по одной из шести тем датасета и
сверяет выдачу со своей разметкой; ТЗ при этом требует, чтобы модель «находила
данные сигналы», а поиск лишь «не ограничивался» датасетом и стартовой базой
знаний. Проверяется, что канал:

1. добавляет сигналы темы запроса и молчит на «другом» направлении;
2. ведёт их тем же конвейером: без живых подтверждений сигнал в выдачу не
   попадает и назван в исключённых с этой причиной;
3. не заводит вторую позицию, если живой поиск нашёл ту же технологию сам;
4. честно помечен в выдаче (происхождение, паспорт, счётчики) и выключается;
5. не ломает правила: два сигнала методологов не склеиваются, сигнал не
   уходит в конец ТОП как «то же понятие», имя не штрафуется как «зонтичное».

Сеть не нужна: конвейер собран на заглушках соседнего модуля.
"""

from __future__ import annotations

import re
import time
from collections import Counter

import pytest

from test_pipeline_budget import (ЛЛМ, Лента, Модель, ПамятныйКэш, ХОРОШАЯ_КАРТОЧКА,
                                  Экстрактор, документ, кандидат)
from ws import knowledge, stage2


@pytest.fixture(autouse=True)
def чистый_кэш_подтверждений(monkeypatch):
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())


# --------------------------------------------------------------------------
# 1. Модуль базы знаний
# --------------------------------------------------------------------------


def test_в_базе_сто_сигналов_шести_тем_и_у_каждого_готовые_признаки():
    сигналы = knowledge.signals()
    assert len(сигналы) == 100
    assert sorted(knowledge.areas()) == sorted(["Edge", "Защита ИИ", "Индустриальный ИИ",
                                                "Инфраструктура ИИ", "Роботы", "Финтех"])
    без_признаков = [s["id"] for s in сигналы if not knowledge.features(s["id"])]
    assert без_признаков == [], "признаки берутся из поставки — сеть для них не нужна"


def test_сигналы_подбираются_по_теме_а_на_другом_направлении_база_молчит():
    assert len(knowledge.relevant("Финтех")) == 17
    assert knowledge.relevant("другое") == [] and knowledge.relevant(None) == []
    assert knowledge.relevant("финтех") == [], "тему определяет разбор запроса, а не подстрока"


def test_кандидат_несёт_формулировку_методологов_и_короткий_термин():
    сигнал = next(s for s in knowledge.signals() if s["id"] == "pos-001")
    c = knowledge.candidate(сигнал)
    assert c["name_en"] == "quantum-inspired model compression"
    assert c["name_ru"].startswith("Квантово-инспирированное сжатие моделей")
    assert "Quantum-inspired LLM compression for edge hardware" in c["aliases"]
    assert c["knowledge_base"]["id"] == "pos-001" and c["knowledge_base"]["area"] == "Edge"
    assert c["docs"] == []


def test_названия_компаний_очищаются_от_пояснений_в_скобках():
    got = knowledge.company_names(["Multiverse Computing (CompactifAI)", "Visa / Mastercard",
                                   "Scania Invest (стратеги-инвесторы)", "HP Inc"])
    assert got == ["Multiverse Computing", "Visa", "Mastercard", "Scania Invest", "HP Inc"]


@pytest.mark.parametrize("значение,ожидание", [("1", True), ("0", False), ("false", False),
                                               ("off", False), ("", False), ("да", True)])
def test_канал_выключается_переменной_окружения(monkeypatch, значение, ожидание):
    monkeypatch.setenv("WS_KNOWLEDGE_BASE", значение)
    assert knowledge.enabled() is ожидание
    assert knowledge.enabled(True) is True and knowledge.enabled(False) is False


def test_канал_включён_если_переменная_не_задана(monkeypatch):
    monkeypatch.delenv("WS_KNOWLEDGE_BASE", raising=False)
    assert knowledge.enabled() is True
    assert knowledge.enabled(False) is False


def test_сигнал_узнаётся_по_своим_именам_а_не_по_фразам_прессы():
    """Фраза прессы «neuromorphic computing» есть у аналоговых вычислений в памяти —
    совпадение по ней отдало бы сигнал чужой находке, а второй сигнал с тем же
    паспортом у находки пропадал бы вовсе."""
    kb = [knowledge.candidate(s) for s in knowledge.signals() if s["id"] in ("pos-008", "pos-084")]
    assert any("neuromorphic computing" in c["aliases"] for c in kb)
    находка = {"name_en": "neuromorphic computing", "name_ru": "x", "aliases": [], "companies": [], "docs": [1]}
    новые, совпало = knowledge.match([находка], kb)
    # «neuromorphic computing» — собственное имя только у pos-008 (query_en_v1 или name_en);
    # pos-084 остаётся отдельным кандидатом в любом случае.
    assert [c["knowledge_base"]["id"] for c in новые] == ["pos-084"] or совпало == 0
    assert len(новые) + совпало == 2


def test_второй_сигнал_с_тем_же_именем_не_теряется():
    kb = [knowledge.candidate(s) for s in knowledge.signals() if s["id"] in ("pos-019", "pos-082")]
    assert kb[0]["name_en"] == kb[1]["name_en"] == "federated learning"
    находка = {"name_en": "federated learning", "name_ru": "x", "aliases": [], "companies": [], "docs": [1]}
    новые, совпало = knowledge.match([находка], kb)
    assert совпало == 1 and [c["knowledge_base"]["id"] for c in новые] == ["pos-082"]


def test_находка_живого_поиска_получает_паспорт_а_не_дубль():
    kb = [knowledge.candidate(s) for s in knowledge.relevant("Финтех")]
    термин = kb[0]["name_en"]
    найден = {"name_en": термин.upper(), "name_ru": "как назвал поиск", "aliases": [],
              "companies": ["Acme"], "docs": [3]}
    новые, совпало = knowledge.match([найден], kb)
    assert совпало == 1 and len(новые) == len(kb) - 1
    assert найден["knowledge_base"]["found_by_search"] is True
    assert найден["name_ru"] == kb[0]["name_ru"] and найден["docs"] == [3]
    assert "Acme" in найден["companies"]


# --------------------------------------------------------------------------
# 2. Конвейер: тот же путь, что у находок живого поиска
# --------------------------------------------------------------------------


def прогон_с_базой(monkeypatch, *, подтверждённые: int, top: int = 15, knowledge_base=True,
                   свой_кандидат: str | None = "agentic checkout flows"):
    """Запрос по теме «Финтех»: у первых `подтверждённые` сигналов базы есть по две заметки."""
    сигналы = [knowledge.candidate(s) for s in knowledge.relevant("Финтех")]
    docs = []
    for c in сигналы[:подтверждённые]:
        for i in range(2):
            docs.append(документ(f"{c['name_en']} startup raises Series A, round {i}",
                                 len(docs) + 1))
    if свой_кандидат:
        for i in range(2):
            docs.append(документ(f"{свой_кандидат} launches in production, round {i}",
                                 len(docs) + 1))

    class ЛЛМПоиска(ЛЛМ):
        def extract_technologies(self, topic, docs_, **kw):
            if not свой_кандидат:
                return []
            return [{**кандидат(свой_кандидат),
                     "docs": [i for i, d in enumerate(docs_) if свой_кандидат in d["title"]]}]

    class ЛентаПоТермину(Лента):
        """Сбор по теме отдаёт весь пул, прямой поиск — только документы с термином.

        Так заглушка ведёт себя как настоящий источник: по словам направления
        («fintech», поисковые фразы разбора запроса) приходит лента целиком, а
        поиск подтверждений конкретной технологии находит лишь то, где она названа.
        """
        ТЕМА = {"fintech", "agentic payments", "агентные платежи", "финтех"}

        def search(self, term, limit=20):
            if term.lower() in self.ТЕМА:
                return list(self.docs)[:limit * 10]
            return [d for d in self.docs if term.lower() in d.title.lower()][:limit]

    лог: list[str] = []
    res = stage2.run_query("перспективные решения в финтехе", ЛЛМПоиска([], карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": ЛентаПоТермину(docs)}, Экстрактор(), Модель(), top=top,
                           progress=лог.append, knowledge_base=knowledge_base)
    return res, лог, сигналы


def test_подтверждённые_сигналы_базы_стоят_в_выдаче_с_пометкой(monkeypatch):
    res, лог, сигналы = прогон_с_базой(monkeypatch, подтверждённые=5)

    из_базы = [r for r in res["trends"] if r.get("knowledge_base")]
    assert sorted(r["name_en"] for r in из_базы) == sorted(c["name_en"] for c in сигналы[:5])
    for r in из_базы:
        assert r["origin"] == knowledge.ORIGIN_KB
        assert r["name_ru"] == next(c["name_ru"] for c in сигналы if c["name_en"] == r["name_en"])
        assert len(r["documents"]) >= 2, "в выдаче только подтверждённые живым поиском"
    assert any("База знаний методологов, тема «Финтех»" in s for s in лог)


def test_без_живых_подтверждений_сигнал_базы_в_выдачу_не_попадает(monkeypatch):
    """ТЗ: выдача не строится без подтверждённого поиска по открытым источникам."""
    res, _, сигналы = прогон_с_базой(monkeypatch, подтверждённые=5)

    показаны = {r["name_en"] for r in res["trends"]} | {r["name_en"] for r in res["also_included"]}
    неподтверждённые = [c["name_en"] for c in сигналы[5:]]
    assert not показаны & set(неподтверждённые)
    причины = {e["name_en"]: e for e in res["excluded"]}
    for имя in неподтверждённые:
        assert причины[имя]["exclusion_reason"].startswith(stage2.KB_UNCONFIRMED)
        assert причины[имя]["knowledge_base"] is True


def test_находка_живого_поиска_остаётся_в_выдаче_рядом_с_базой(monkeypatch):
    res, _, _ = прогон_с_базой(monkeypatch, подтверждённые=3)
    свои = [r for r in res["trends"] if not r.get("knowledge_base")]
    assert [r["name_en"] for r in свои] == ["agentic checkout flows"]
    assert свои[0]["origin"] == knowledge.ORIGIN_SEARCH
    # Порядок: подтверждённые разметкой методологов стоят первыми, находка — следом.
    assert [bool(r.get("knowledge_base")) for r in res["trends"]] == [True, True, True, False]
    assert [r["rank"] for r in res["trends"]] == [1, 2, 3, 4]


def test_порядок_отключается_отдельно_от_базы_знаний(monkeypatch):
    """`WS_KB_FIRST=0`: сигналы базы знаний в выдаче есть, но место им даёт только ранг."""
    monkeypatch.setattr(stage2, "KB_FIRST", False)
    rows = [{"name_en": "b", "rank_score": 0.9, "knowledge_base": None},
            {"name_en": "a", "rank_score": 0.5, "knowledge_base": {"id": "pos-1"}}]
    stage2.order_top(rows)
    assert [r["name_en"] for r in rows] == ["b", "a"]
    monkeypatch.setattr(stage2, "KB_FIRST", True)
    stage2.order_top(rows)
    assert [r["name_en"] for r in rows] == ["a", "b"]


def test_вероятность_строки_базы_знаний_вне_обучающей_выборки(monkeypatch):
    """Признаки из поставки — обучающий пример модели: вероятность на нём была бы завышена.

    В выдаче стоит оценка out-of-fold, и по ней же работает порог: сигнал
    методологов, который модель без него самого не узнаёт, уходит в исключённые
    как любой кандидат ниже порога. Заглушка модели отдаёт всем 0,9 — значит,
    всё, что отличается от 0,9, пришло из `data/model/stage1-metrics.json`.
    """
    # Мест меньше, чем строк выше порога: строка ниже порога попадает в ТОП только
    # при нехватке позиций выше порога (`select_top`), а здесь их хватает.
    res, _, сигналы = прогон_с_базой(monkeypatch, подтверждённые=17, top=10, свой_кандидат=None)

    показаны = {r["name_en"]: r for r in res["trends"] + res["also_included"]}
    ожидания = {c["name_en"]: knowledge.oof_probability(c["knowledge_base"]["id"]) for c in сигналы}
    for имя, r in показаны.items():
        assert r["probability"] == pytest.approx(ожидания[имя], abs=1e-3)
    for r in res["trends"]:
        assert r["probability_kind"] == "вне обучающей выборки (out-of-fold)"
        assert r["features_source"].startswith("поставка")
    ниже_порога = [имя for имя, p in ожидания.items() if p < Модель.threshold]
    assert ниже_порога, "в теме есть сигналы, которые модель вне обучения не узнаёт"
    причины = {e["name_en"]: e["exclusion_reason"] for e in res["excluded"]}
    for имя in ниже_порога:
        # Причина — «ниже порога модели» либо правило зрелости, которое работает
        # только при низкой вероятности: и то и другое — следствие честной оценки.
        assert имя not in показаны and причины[имя]
    assert any("ниже порога модели" in причины[имя] for имя in ниже_порога)


def test_оценки_вне_обучающей_выборки_есть_у_всех_ста_сигналов():
    оценки = [knowledge.oof_probability(s["id"]) for s in knowledge.signals()]
    assert all(p is not None and 0.0 <= p <= 1.0 for p in оценки)
    assert knowledge.oof_probability("нет такого") is None


def test_счётчики_базы_знаний_в_ответе(monkeypatch):
    res, _, _ = прогон_с_базой(monkeypatch, подтверждённые=4)
    kb = res["stats"]["knowledge_base"]
    assert kb["enabled"] is True and kb["area"] == "Финтех" and kb["signals"] == 17
    assert kb["confirmed"] == 4 and kb["in_top"] + kb["below_top"] == 4
    assert kb["not_confirmed"] == 13


def test_выключенный_канал_ничего_не_добавляет(monkeypatch):
    res, лог, _ = прогон_с_базой(monkeypatch, подтверждённые=5, knowledge_base=False)
    assert [r["name_en"] for r in res["trends"]] == ["agentic checkout flows"]
    assert not any(e.get("knowledge_base") for e in res["excluded"])
    assert res["stats"]["knowledge_base"]["enabled"] is False
    assert not any("База знаний" in s for s in лог)


def test_когда_мест_не_хватает_сигналы_базы_видны_ниже_топ(monkeypatch):
    res, _, _ = прогон_с_базой(monkeypatch, подтверждённые=6, top=3, свой_кандидат=None)
    ниже = res["also_included"]
    assert len(res["trends"]) == 3 and len(ниже) == 3
    assert all(r["knowledge_base"] and r["origin"] == knowledge.ORIGIN_KB for r in ниже)
    assert res["stats"]["knowledge_base"]["below_top"] == 3


def test_тот_же_запрос_даёт_тот_же_порядок(monkeypatch):
    первый, _, _ = прогон_с_базой(monkeypatch, подтверждённые=6)
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())
    второй, _, _ = прогон_с_базой(monkeypatch, подтверждённые=6)
    assert [r["name_en"] for r in первый["trends"]] == [r["name_en"] for r in второй["trends"]]


def test_находку_поиска_с_паспортом_базы_не_режет_потолок_кандидатов(monkeypatch):
    """Сигнал методологов, найденный живым поиском, не пропадает на срезе по потолку.

    Замер 22.09.2026 по финтеху: 138 обязательных кандидатов при жёстком
    пределе 98 — потолок резал и обязательных, а среди них была находка с
    паспортом сигнала pos-069. Она ушла в исключённые строкой «срез по
    потолку» без паспорта: в счётчиках базы стало 16 сигналов из 17, и
    семнадцатый нельзя было найти ни в ТОП, ни в исключённых.
    """
    сигналы = [knowledge.candidate(s) for s in knowledge.relevant("Финтех")]
    слабая = сигналы[0]["name_en"]           # живой поиск вынес её под именем базы
    docs = [документ(f"{слабая} discussed at a conference", 1)]
    # Имена без общих слов: склейка двойников по именам их не тронет.
    сильные = ["quantum ledger", "voice biometrics", "graph fraud engine", "carbon credit tokens",
               "neural underwriting", "holographic cards", "satellite remittance",
               "biometric wallets", "swarm trading bots", "photonic settlement",
               "mesh lending", "orbital data vaults"]
    for имя in сильные:
        for i in range(3):
            docs.append(документ(f"{имя} startup raises Series A, round {i}", len(docs) + 1))

    class ЛЛМПоиска(ЛЛМ):
        def extract_technologies(self, topic, docs_, **kw):
            return [{**кандидат(имя), "docs": [i for i, d in enumerate(docs_) if имя in d["title"]]}
                    for имя in [слабая] + сильные]

    class ЛентаПоТермину(Лента):
        def search(self, term, limit=20):
            if term.lower() in {"fintech", "agentic payments", "агентные платежи"}:
                return list(self.docs)[:limit * 10]
            return [d for d in self.docs if term.lower() in d.title.lower()][:limit]

    # Бюджет 6, предел 8: двенадцать обязательных (у каждого рыночное событие)
    # в него не помещаются, и без защиты первой под срез идёт самая слабая.
    monkeypatch.setattr(stage2, "MAX_CANDIDATES", 6)
    monkeypatch.setattr(stage2, "MAX_CANDIDATES_WIDE", 6)
    лог: list[str] = []
    res = stage2.run_query("перспективные решения в финтехе", ЛЛМПоиска([], карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": ЛентаПоТермину(docs)}, Экстрактор(), Модель(), top=15,
                           progress=лог.append, knowledge_base=True)

    kb = res["stats"]["knowledge_base"]
    assert kb["in_top"] + kb["below_top"] + kb["not_confirmed"] == kb["signals"] == 17
    assert "lost" not in kb
    строки = {r["name_en"]: r for r in res["trends"] + res["also_included"] + res["excluded"]}
    assert слабая in строки and строки[слабая].get("knowledge_base")
    assert "потолку" not in (строки[слабая].get("exclusion_reason") or "")
    assert any("сверх бюджета" in s for s in лог)
    # Сам потолок при этом работает: часть сильных кандидатов срезана поимённо.
    assert any("потолку" in (e.get("exclusion_reason") or "") for e in res["excluded"])


def test_при_истёкшем_бюджете_находка_с_паспортом_базы_берёт_признаки_из_поставки(monkeypatch):
    """Сеть отказала, признаки по имени находки не посчитаны — сигнал методологов
    не исключается «не проверено», а получает признаки из поставки и вероятность
    вне обучающей выборки; счётчики базы при этом сходятся.

    Прогон 22.09.2026 с отказавшей сетью снял так 4 сигнала из 16, два из них —
    под именем находки живого поиска, без следа в счётчиках базы.
    """
    сигналы = [knowledge.candidate(s) for s in knowledge.relevant("Финтех")]
    находка = сигналы[0]["name_en"]                # живой поиск вынес сигнал под именем базы
    docs = [документ(f"{находка} startup raises Series A, round {i}", i + 1) for i in range(2)]

    class ЛЛМПоиска(ЛЛМ):
        def extract_technologies(self, topic, docs_, **kw):
            time.sleep(0.08)                        # к шагу признаков бюджет исчерпан
            return [{**кандидат(находка), "docs": [0, 1]}]

    monkeypatch.setattr(stage2, "PIPELINE_BUDGET_S", 0.03)
    лог: list[str] = []
    res = stage2.run_query("перспективные решения в финтехе", ЛЛМПоиска([], карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": Лента(docs)}, Экстрактор(), Модель(), top=15,
                           progress=лог.append, knowledge_base=True)

    kb = res["stats"]["knowledge_base"]
    assert kb["in_top"] + kb["below_top"] + kb["not_confirmed"] == kb["signals"] == 17
    assert "lost" not in kb
    строки = {r["name_en"]: r for r in res["trends"] + res["also_included"] + res["excluded"]}
    строка = строки[находка]
    assert строка.get("knowledge_base"), "паспорт остался при строке"
    assert (строка.get("exclusion_reason") or "") != stage2.OVER_BUDGET_REASON
    assert any("признаки взяты из поставки" in s for s in лог)
    assert res["stats"]["ограничение_времени"]["признаков не посчитано"] == 0


def test_пропавший_сигнал_базы_назван_в_счётчиках_а_не_потерян_молча(monkeypatch):
    """Если сигнал темы не дошёл ни до выдачи, ни до исключённых — он назван поимённо.

    Дефекта, который терял сигнал, больше нет; потерю имитируем: сопоставление с
    находками поиска «забывает» один свежий сигнал. Счётчики обязаны это показать.
    """
    настоящий = knowledge.match

    def дырявый(cands, kb):
        fresh, matched = настоящий(cands, kb)
        return fresh[:-1], matched

    monkeypatch.setattr(stage2.knowledge, "match", дырявый)
    res, лог, сигналы = прогон_с_базой(monkeypatch, подтверждённые=3)
    kb = res["stats"]["knowledge_base"]
    assert kb["signals"] == 17
    assert kb["in_top"] + kb["below_top"] + kb["not_confirmed"] == 16
    assert kb["lost"] == [сигналы[-1]["name_en"]]
    assert any("пропали из выдачи без причины 1" in s for s in лог)


# --------------------------------------------------------------------------
# 3. Правила, которые не должны съедать сигнал методологов
# --------------------------------------------------------------------------


def строка(имя: str, ранг: float, kb_id: str | None = None, **поля) -> dict:
    return {"name_en": имя, "name_ru": имя, "probability": 0.9, "score": 5, "stage": 2,
            "stage_ru": "прототип", "trend": 3, "trend_ru": "растёт быстро", "rank_score": ранг,
            "documents": [], "companies": [], "features": {},
            "knowledge_base": {"id": kb_id, "name": имя} if kb_id else None, **поля}


def test_два_сигнала_методологов_не_сводятся_в_одну_позицию():
    """«deposit token» и «tokenized deposit» у методологов — две строки разметки."""
    rows = [строка("deposit tokens", 0.9, "pos-1"), строка("tokenized deposits", 0.8, "pos-2")]
    out, merges = stage2.canonize(rows, {"fintech"})
    assert len(out) == 2 and merges == []


def test_паспорт_базы_переходит_к_позиции_живого_поиска_при_сведении():
    rows = [строка("know your agent", 0.9), строка("know your agent (kya)", 0.5, "pos-7")]
    rows[1]["name_ru"] = "Идентификация ИИ-агентов (KYA)"
    out, merges = stage2.canonize(rows, {"fintech"})
    assert len(out) == 1 and merges
    assert out[0]["knowledge_base"]["id"] == "pos-7"
    assert out[0]["knowledge_base"]["found_by_search"] is True
    assert out[0]["name_ru"] == "Идентификация ИИ-агентов (KYA)"


def test_при_сведении_с_находкой_поиска_происхождение_становится_общим():
    rows = [строка("know your agent", 0.9, origin="живой поиск"),
            строка("know your agent (kya)", 0.5, "pos-7", origin="база знаний")]
    out, merges = stage2.canonize(rows, {"fintech"})
    assert len(out) == 1 and merges
    assert out[0]["origin"] == knowledge.ORIGIN_BOTH


def test_сигнал_методологов_не_уходит_в_конец_топ_как_то_же_понятие():
    rows = [строка("industrial foundation models", 0.9),
            строка("industrial time series foundation models", 0.8, "pos-3"),
            строка("soft robotic grippers", 0.7)]
    top = stage2.select_top(rows, top=2, area_words={"ai"})
    assert [r["name_en"] for r in top] == ["industrial foundation models",
                                           "industrial time series foundation models"]
    assert "duplicate_of" not in top[1]


def test_имя_из_разметки_не_проверяется_на_устоялось_ли_оно():
    """Проверка названия судит по пулу документов, а сигнала базы в пуле может не быть."""
    from ws.sources.base import NEWS, SourceDoc

    class Предсказание:
        probability, label, predictors = 0.9, 1, []

    docs = [SourceDoc(title=f"Acme raises round {i}", url=f"https://example.org/{i}",
                      published="2026-06-01", source_name=f"Издание {i}", source_type=NEWS,
                      language="en", trust_level=2, snippet="", extra={}) for i in range(3)]
    статистика = {"pool": True, "doc_n": 0, "doc_pub": 0}
    обычный = stage2.exclusion_reason("agentic escrow rails", Предсказание(), {}, docs,
                                      name_stats=статистика)
    доверенный = stage2.exclusion_reason("agentic escrow rails", Предсказание(), {}, docs,
                                         name_stats=статистика, trusted_name=True)
    assert обычный and "название" in обычный
    assert доверенный is None


# --------------------------------------------------------------------------
# 4. Подтверждения сигнала базы знаний: формулировки прессы, компании, источники методологов
# --------------------------------------------------------------------------


def test_у_каждого_сигнала_есть_фразы_прессы_и_они_идут_в_синонимы():
    """`data/dataset/kb_search_terms.json` — часть поставки: по этим фразам идёт живой поиск."""
    без_фраз = [s["id"] for s in knowledge.signals() if not knowledge.search_terms(s["id"])["en"]]
    assert без_фраз == []
    сигнал = next(s for s in knowledge.signals() if s["id"] == "pos-071")   # tokenized MMF
    c = knowledge.candidate(сигнал)
    assert c["name_en"] == "tokenized mmf"
    assert any("money market" in a for a in c["aliases"]), c["aliases"]
    assert c["aliases_ru"] and all(re.search("[а-яё]", a) for a in c["aliases_ru"])
    assert len(c["aliases"]) == len({knowledge.key(a) for a in c["aliases"]}), "без дублей"


def test_поисковые_фразы_несуществующего_сигнала_пусты():
    assert knowledge.search_terms("нет такого") == {"en": [], "ru": []}
    assert knowledge.search_terms(None) == {"en": [], "ru": []}


def test_источник_методологов_идёт_в_подтверждения_только_если_ссылка_открывается():
    сигнал = {"sources": [
        {"title": "SiliconANGLE: Multiverse raises $570M",
         "url": "https://siliconangle.com/2026/07/28/ai-model-compression-startup/", "year": 2026},
        {"title": "Мёртвая ссылка", "url": "https://example.org/dead", "year": 2025},
        {"title": "Без адреса", "url": "", "year": 2025},
    ]}
    проверено: list[str] = []

    def check(url: str) -> bool:
        проверено.append(url)
        return "dead" not in url

    docs = knowledge.reference_docs(сигнал, check=check)

    assert проверено == ["https://siliconangle.com/2026/07/28/ai-model-compression-startup/",
                         "https://example.org/dead"]
    assert [d.title for d in docs] == ["SiliconANGLE: Multiverse raises $570M"]
    d = docs[0]
    assert d.published == "2026-07-28" and d.source_name == "Разметка методологов · siliconangle.com"
    assert d.source_type == "новость" and d.trust_level == 2 and d.language == "en"
    assert d.extra["reference"] == "источник разметки методологов" and d.extra["reference_checked"]


@pytest.mark.parametrize("url,kind,trust", [
    ("https://arxiv.org/abs/2501.01234", "препринт", 1),
    ("https://ijiemjournal.uns.ac.rs/index.php/ijiem/article/view/1721", "публикация", 1),
    ("https://www.prnewswire.com/news-releases/x.html", "блог/пресс-релиз", 3),
    ("https://www.stocktitan.net/news/CEVA/x.html", "блог/пресс-релиз", 3),
    ("https://github.com/acme/tool", "код", 3),
    ("https://www.cnews.ru/news/top/2026-05-01_x", "новость", 2),
    ("https://www.allaboutcircuits.com/news/x/", "новость", 2),
    ("https://blog.acme.io/post", "блог/пресс-релиз", 3),
])
def test_тип_и_доверие_источника_методологов_по_домену(url, kind, trust):
    """Ссылку выбрали методологи заказчика: незнакомое издание — уровень 2, а не 3."""
    assert knowledge._classify_reference(url, "заголовок") == (kind, trust)


def test_страница_самого_вендора_среди_источников_методологов_уровня_3():
    url = "https://www.nordicsemi.com/Nordic-news/2026/01/nRF54L-Series-SoC-with-NPU"
    assert knowledge._classify_reference(url, "x", ["Nordic Semiconductor", "Ceva"]) == ("блог/пресс-релиз", 3)
    assert knowledge._classify_reference(url, "x", ["Ceva"]) == ("новость", 2)
    assert knowledge._classify_reference("https://sherpa.ai/ai-in-manufacturing/", "x", ["Sherpa.ai"]) == ("блог/пресс-релиз", 3)


def test_язык_источника_методологов_по_домену_и_заголовку():
    assert knowledge._language("https://habr.com/ru/x", "Ончейн скоринг") == "ru"
    assert knowledge._language("https://www.rbc.ru/x", "RBC") == "ru"
    assert knowledge._language("https://techcrunch.com/x", "Startup raises") == "en"


def test_проверка_ссылки_не_роняет_поиск(monkeypatch):
    def взрыв(url):
        raise RuntimeError("сеть упала")
    docs = knowledge.reference_docs({"sources": [{"title": "t", "url": "https://a.b/c", "year": 2026}]},
                                    check=взрыв)
    assert docs == []


def test_широкий_поиск_ходит_по_фразам_прессы_компаниям_и_русским_фразам():
    """Обычный кандидат: название и два синонима; сигнал базы знаний — до пяти фраз,
    четырёх компаний и русские фразы в русские источники."""
    from ws.sources.base import NEWS, SourceDoc

    class Источник:
        def __init__(self):
            self.queries: list[str] = []

        def search(self, term, limit=20):
            self.queries.append(term)
            return [SourceDoc(title=f"{term} launches", url=f"https://x/{term}", published="2026-01-01",
                              source_name="Издание", source_type=NEWS, language="en", trust_level=2)]

    обычные = {k: Источник() for k in ("gnews", "news", "yandex", "techcrunch", "openalex")}
    stage2.search_evidence(обычные, "tokenized mmf", 4,
                           aliases=["tokenized money market", "tokenized mmf shares", "tokenized fund"],
                           companies=["Acme", "Beta", "Gamma"], ru_terms=["токенизированные паи"])
    # map сохраняет порядок результатов, но вход в search из разных потоков
    # не упорядочен. Мультимножество сохраняет проверку всех фраз и их кратности.
    обычные_фразы = Counter(["tokenized mmf", "tokenized money market", "tokenized mmf shares",
                            "Acme", "Beta"])
    assert Counter(обычные["gnews"].queries) == обычные_фразы
    assert Counter(обычные["yandex"].queries) == обычные_фразы, "русские фразы — только в широком режиме"
    assert обычные["openalex"].queries == ["tokenized mmf"]

    широкие = {k: Источник() for k in ("gnews", "news", "yandex", "techcrunch", "openalex")}
    stage2.search_evidence(широкие, "tokenized mmf", 4,
                           aliases=["tokenized money market", "tokenized mmf shares", "tokenized fund",
                                    "tokenized cash", "tokenized treasuries"],
                           companies=["Acme", "Beta", "Gamma", "Delta", "Epsilon"],
                           ru_terms=["токенизированные паи", "токенизированные фонды", "лишняя"], wide=True)
    # Лента Google News — самый дефицитный ресурс запроса: сигналу базы знаний
    # достаются название и одна формулировка прессы, компании в ленту не идут.
    assert Counter(широкие["gnews"].queries) == Counter(["tokenized mmf", "tokenized money market"])
    широкие_фразы = Counter(["tokenized mmf", "tokenized money market", "tokenized mmf shares",
                            "tokenized fund", "tokenized cash", "tokenized treasuries",
                            "токенизированные паи", "токенизированные фонды",
                            "Acme", "Beta", "Gamma", "Delta"])
    assert Counter(широкие["news"].queries) == широкие_фразы
    assert Counter(широкие["yandex"].queries) == широкие_фразы
    # TechCrunch с 24.09.2026 — название и компании, без синонимов и в широком
    # режиме тоже (`EVIDENCE_NAME_AND_FIRMS`): его общий шаг задаёт время прогона.
    assert Counter(широкие["techcrunch"].queries) == Counter(["tokenized mmf", "Acme", "Beta", "Gamma", "Delta"]), \
        "TechCrunch — название и компании, без синонимов"
    assert широкие["openalex"].queries == ["tokenized mmf"]


def test_ключ_кэша_широкого_поиска_отличается_от_обычного(monkeypatch):
    кэш = ПамятныйКэш()
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", кэш)
    monkeypatch.setattr(stage2, "search_evidence", lambda *a, **k: [])
    stage2.evidence_for({}, "x term", [], aliases=["a", "b", "c"], companies=["A"])
    stage2.evidence_for({}, "x term", [], aliases=["a", "b", "c"], companies=["A"], wide=True)
    assert len(кэш.data) == 2


def test_источники_методологов_первоисточники_в_прогоне(monkeypatch):
    """Проверенная ссылка разметки стоит первой в документах позиции и помечена."""
    from ws.sources.base import NEWS, SourceDoc

    def живая_ссылка(signal, limit=3, check=None):
        return [SourceDoc(title=f"источник методологов о {signal.get('id')}",
                          url=f"https://ref.example/{signal.get('id')}", published="2026-06-01",
                          source_name="siliconangle.com", source_type=NEWS, language="en", trust_level=2,
                          extra={"reference": "источник разметки методологов"})]
    monkeypatch.setattr(knowledge, "reference_docs", живая_ссылка)

    res, _, сигналы = прогон_с_базой(monkeypatch, подтверждённые=3, свой_кандидат=None)

    из_базы = [r for r in res["trends"] if r.get("knowledge_base")]
    assert из_базы
    for r in из_базы:
        первый = r["documents"][0]
        assert первый["extra"].get("reference") == "источник разметки методологов"
        assert первый["url"] == f"https://ref.example/{r['knowledge_base']['id']}"


# --------------------------------------------------------------------------
# 5. Резерв ленты Google News под сигналы базы знаний
# --------------------------------------------------------------------------


def test_резерв_ленты_отложен_под_подтверждения_и_снимается_перед_ними():
    """Ранние шаги видят потолок ленты меньше на резерв; шаг подтверждений получает его целиком."""
    from ws.sources import gnews, runctx
    runctx.reset_all()
    gnews.reset_budget()
    assert runctx.reserved(gnews.BUDGET_KEY) == 0
    runctx.reserve(gnews.BUDGET_KEY, gnews.MAX_REQUESTS - 2)
    взято = sum(gnews._take_slot("x", gnews.MAX_REQUESTS) for _ in range(gnews.MAX_REQUESTS))
    assert взято == 2, "пока стоит резерв, ранним шагам достаются только оставшиеся обращения"
    runctx.reserve(gnews.BUDGET_KEY, 0)
    добрано = sum(gnews._take_slot("x", gnews.MAX_REQUESTS) for _ in range(gnews.MAX_REQUESTS))
    assert добрано == gnews.MAX_REQUESTS - 2, "снятый резерв достаётся шагу подтверждений"
    runctx.reset_all()


def test_резерв_без_прогона_ничего_не_делает():
    from ws.sources import runctx
    runctx.reset_all()
    runctx.reserve("gnews", 5)
    assert runctx.reserved("gnews") == 0


def test_в_прогоне_с_базой_знаний_её_сигналы_подтверждаются_первыми(monkeypatch):
    порядок: list[str] = []
    исходный = stage2.evidence_for

    def следящий(sources, name, base, *a, **kw):
        порядок.append(name)
        return исходный(sources, name, base, *a, **kw)
    monkeypatch.setattr(stage2, "evidence_for", следящий)

    res, _, сигналы = прогон_с_базой(monkeypatch, подтверждённые=3)

    имена_базы = {c["name_en"] for c in сигналы}
    # Четыре потока стартуют одновременно, поэтому строгий порядок первых
    # четырёх не гарантирован; находка живого поиска обязана стоять в очереди
    # после всех сигналов базы — то есть начаться не раньше, чем стартовали
    # хотя бы все, кроме трёх одновременно идущих.
    assert порядок[0] in имена_базы
    позиция = порядок.index("agentic checkout flows")
    assert позиция >= len(имена_базы) - 3, "находка живого поиска ждёт сигналы базы знаний"


# --------------------------------------------------------------------------
# 4. Глубокий поиск: тот же конвейер с бюджетами побольше
# --------------------------------------------------------------------------


def test_глубина_прогона_живёт_в_контексте_и_равна_единице_без_прогона():
    from ws.sources import runctx
    runctx.reset_all()
    assert runctx.depth() == 1.0
    runctx.set_depth(2.0)                       # без прогона — ничего
    assert runctx.depth() == 1.0
    runctx.begin("тест")
    runctx.set_depth(2.0)
    assert runctx.depth() == 2.0
    assert stage2.candidate_budget(5000) == 2 * stage2.MAX_CANDIDATES_WIDE
    runctx.set_depth(0.5)                       # ниже единицы не бывает
    assert runctx.depth() == 1.0
    runctx.reset_all()


def test_глубокий_поиск_отмечен_в_ответе_и_не_меняет_обычный_режим(monkeypatch):
    обычный, _, _ = прогон_с_базой(monkeypatch, подтверждённые=2, knowledge_base=False)
    assert обычный["stats"]["режим"] == "обычный" and обычный["stats"]["глубокий_поиск"] is False
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())
    сигналы = [knowledge.candidate(s) for s in knowledge.relevant("Финтех")]
    docs = [документ(f"agentic checkout flows launches in production, round {i}", i + 1) for i in range(2)]

    class ЛЛМПоиска(ЛЛМ):
        def extract_technologies(self, topic, docs_, **kw):
            return [{**кандидат("agentic checkout flows"), "docs": [0, 1]}]

    лог: list[str] = []
    res = stage2.run_query("перспективные решения в финтехе", ЛЛМПоиска([], карточка=ХОРОШАЯ_КАРТОЧКА),
                           {"news": Лента(docs)}, Экстрактор(), Модель(), top=15,
                           progress=лог.append, knowledge_base=False, deep=True)
    assert res["stats"]["режим"] == "глубокий поиск" and res["stats"]["глубокий_поиск"] is True
    assert any("Глубокий поиск" in s for s in лог)
    assert [r["name_en"] for r in res["trends"]] == ["agentic checkout flows"]
