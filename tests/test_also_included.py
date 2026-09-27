"""Раздел «Также признаны слабыми сигналами»: включённые, которым не хватило мест.

Замер открытым запросом 21.09.2026 показал, что 14 сигналов методологов из 100
были включены правилами отбора, но стояли ниже пятнадцатого места и нигде не
показывались: в «исключённых» их нет (никто их не исключал), в ТОП — тоже.
Проверяется четыре вещи:

1. в раздел попадают ровно те, кто включён, не взят в ТОП и не стоит ниже
   порога модели; нумерация продолжает ТОП, порядок детерминирован;
2. у каждой позиции — проверяемые поля и до трёх документов с метаданными
   источника, которых требует ТЗ;
3. счётчики сходятся: «кандидатов = признано + исключено», а строки ниже
   порога не считаются дважды;
4. раздел сохраняется в базу вместе с ТОП и исключёнными.

Сеть не нужна: конвейер собран на заглушках соседнего модуля.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, select

from test_pipeline_budget import (ИМЕНА, ЛЛМ, ПамятныйКэш, ХОРОШАЯ_КАРТОЧКА, кандидат,
                                  прогон)
from ws import db, stage2


@pytest.fixture(autouse=True)
def чистый_кэш_подтверждений(monkeypatch):
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())


def полный_прогон(monkeypatch, имена, top):
    """`прогон` соседнего модуля, но «свои» документы кандидата ищутся по заголовку.

    Сбор вправе переупорядочить документы, и тогда номера «своих» документов,
    которые заранее расставляет `прогон`, перестают совпадать: кандидата
    снимает бесплатный фильтр «название не подтверждено текстом документов».
    Сослаться на весь пул тоже нельзя — общие документы склеивают кандидатов
    в одну позицию. Поэтому номера берутся из того пула, который реально
    пришёл на извлечение: заметки, в заголовке которых стоит имя кандидата.
    """
    class ЛЛМСоСвоимиДокументами(ЛЛМ):
        def extract_technologies(self, topic, docs, **kw):
            return [{**c, "docs": [i for i, d in enumerate(docs) if c["name_en"] in d["title"]]}
                    for c in self.кандидаты]

    llm = ЛЛМСоСвоимиДокументами([кандидат(имя) for имя in имена], карточка=ХОРОШАЯ_КАРТОЧКА)
    res, лог = прогон(monkeypatch, llm, имена, top=top)
    return res, лог, llm


def строка(имя: str, ранг: float, **поля) -> dict:
    return {"name_en": имя, "name_ru": имя.title(), "probability": 0.9, "score": 5,
            "stage": 2, "stage_ru": "прототип", "trend": 3, "trend_ru": "растёт быстро",
            "rank_score": ранг, "documents": [], **поля}


def документ(title: str, trust: int, published: str, url: str | None = None) -> dict:
    return {"title": title, "url": url if url is not None else f"https://example.org/{title}",
            "published": published, "source_type": "новость", "source_name": "RSS · Издание",
            "language": "en", "trust_level": trust, "snippet": "", "extra": {}}


# --------------------------------------------------------------------------
# 1. Кто попадает в раздел и в каком порядке
# --------------------------------------------------------------------------


def test_в_раздел_идут_включённые_вне_топ_и_нумерация_продолжает_топ():
    rows = [строка("a", 0.9), строка("b", 0.8), строка("c", 0.7), строка("d", 0.6)]
    top = rows[:2]

    also = stage2.also_included_rows(rows, top)

    assert [r["name_en"] for r in also] == ["c", "d"]
    assert [r["rank"] for r in also] == [3, 4]


def test_строки_ниже_порога_модели_в_раздел_не_попадают():
    """Их место — «исключённые» с причиной: бинарное решение принимает модель."""
    rows = [строка("a", 0.9), строка("ниже порога", 0.8, below_threshold=True),
            строка("c", 0.7)]

    also = stage2.also_included_rows(rows, rows[:1])

    assert [r["name_en"] for r in also] == ["c"]


def test_порядок_как_у_топ_уточнения_в_конце_затем_ранг_затем_имя():
    rows = [строка("top", 0.99),
            строка("уточнение", 0.95, duplicate_of="top",
                   rank_penalty="то же понятие, что «top», только уже"),
            строка("б", 0.5), строка("а", 0.5), строка("в", 0.7)]

    also = stage2.also_included_rows(rows, rows[:1])

    assert [r["name_en"] for r in also] == ["в", "а", "б", "уточнение"]
    assert also[-1]["duplicate_of"] == "top"
    assert "то же понятие" in also[-1]["rank_penalty"]


def test_порядок_не_зависит_от_порядка_входа():
    rows = [строка(n, r) for n, r in (("x", 0.4), ("y", 0.6), ("z", 0.6), ("w", 0.5))]
    прямой = stage2.also_included_rows(rows, [])
    обратный = stage2.also_included_rows(list(reversed(rows)), [])
    assert [r["name_en"] for r in прямой] == [r["name_en"] for r in обратный] == ["y", "z", "w", "x"]


# --------------------------------------------------------------------------
# 2. Поля позиции и документы
# --------------------------------------------------------------------------


def test_документы_сначала_первичные_внутри_уровня_свежие_и_не_больше_трёх():
    docs = [документ("блог", 4, "2026-09-01"), документ("старая новость", 2, "2025-01-10"),
            документ("свежая новость", 2, "2026-08-30"), документ("отчёт", 1, "2024-03-03"),
            документ("агрегатор", 3, "2026-09-10")]
    also = stage2.also_included_rows([строка("a", 0.5, documents=docs)], [])

    sources = also[0]["sources"]
    assert [s["title"] for s in sources] == ["отчёт", "свежая новость", "старая новость"]
    assert len(sources) == stage2.ALSO_SOURCES_N


def test_у_документа_все_метаданные_которых_требует_тз():
    """Название, ссылка, дата, тип, язык, уровень доверия — по каждому источнику."""
    also = stage2.also_included_rows(
        [строка("a", 0.5, documents=[документ("заметка", 2, "2026-05-01")])], [])

    s = also[0]["sources"][0]
    assert s == {"title": "заметка", "url": "https://example.org/заметка", "date": "2026-05-01",
                 "source_type": "новость", "source_name": "RSS · Издание", "language": "en",
                 "trust": 2}


def test_документ_без_ссылки_и_названия_не_показывается():
    docs = [{"title": "", "url": "", "published": "2026-01-01", "trust_level": 1},
            документ("есть название", 3, "2026-01-02", url="")]
    also = stage2.also_included_rows([строка("a", 0.5, documents=docs)], [])
    assert [s["title"] for s in also[0]["sources"]] == ["есть название"]


def test_позиция_без_документов_и_без_понижений_не_ломает_раздел():
    also = stage2.also_included_rows([строка("a", 0.5)], [])
    assert also[0]["sources"] == [] and also[0]["rank_penalty"] is None
    assert also[0]["name_ru"] == "A" and also[0]["probability"] == 0.9
    assert also[0]["stage_ru"] == "прототип" and also[0]["trend_ru"] == "растёт быстро"
    assert "merged_names" not in also[0]


def test_сведённые_имена_видны_и_ниже_топ():
    """Канонизация свела два имени в одно — ниже ТОП второе имя тоже не пропадает."""
    rows = [строка("know your agent", 0.5, merged_names=["kya framework"],
                   merged_reason="«kya framework» — раскрытие аббревиатуры")]
    also = stage2.also_included_rows(rows, [])
    assert also[0]["merged_names"] == ["kya framework"]
    assert "аббревиатуры" in also[0]["merged_reason"]


# --------------------------------------------------------------------------
# 3. Конвейер целиком: раздел, счётчики, карточки
# --------------------------------------------------------------------------


def test_прогон_отдаёт_раздел_и_счётчики_сходятся(monkeypatch):
    res, лог, _ = полный_прогон(monkeypatch, ИМЕНА, top=2)

    топ = [r["name_en"] for r in res["trends"]]
    ниже = [r["name_en"] for r in res["also_included"]]
    снятые = [r["name_en"] for r in res["excluded"]]
    assert len(топ) == 2 and ниже, "при шести включённых и двух местах раздел не пуст"
    assert not set(топ) & set(ниже) and not set(ниже) & set(снятые)
    assert [r["rank"] for r in res["also_included"]] == list(range(3, 3 + len(ниже)))
    stats = res["stats"]
    assert stats["also_included"] == len(ниже)
    assert stats["included"] == len(топ) + len(ниже)
    assert stats["candidates"] == len(res["excluded"]) + stats["included"]
    assert any("Также признаны слабыми сигналами" in s for s in лог)


def test_карточки_пишутся_для_топ_и_ограниченного_резерва(monkeypatch):
    """Резерв ограничен: не пишем карточки для всех включённых кандидатов."""
    res, _, llm = полный_прогон(monkeypatch, ИМЕНА, top=2)

    assert res["also_included"], "проверка имеет смысл, только когда раздел не пуст"
    assert {r["name_en"] for r in res["trends"]} <= set(llm.написано)
    assert len(llm.написано) == stage2.card_candidate_budget(2, len(ИМЕНА))
    assert len(llm.написано) < len(ИМЕНА)
    assert res["stats"]["качество_карточек"]["проверено"] == len(llm.написано)
    assert all("card" not in r for r in res["also_included"])


def test_когда_всем_хватило_мест_раздел_пуст(monkeypatch):
    res, лог, _ = полный_прогон(monkeypatch, ИМЕНА[:2], top=15)

    assert res["also_included"] == [] and res["stats"]["also_included"] == 0
    assert not any("Также признаны" in s for s in лог)


def test_тот_же_запрос_даёт_тот_же_раздел(monkeypatch):
    первый, _, _ = полный_прогон(monkeypatch, ИМЕНА, top=2)
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())
    второй, _, _ = полный_прогон(monkeypatch, ИМЕНА, top=2)
    assert первый["also_included"] and первый["also_included"] == второй["also_included"]


# --------------------------------------------------------------------------
# 4. База: раздел хранится рядом с ТОП и исключёнными
# --------------------------------------------------------------------------


def test_раздел_сохраняется_в_базу_со_статусом_и_документами(monkeypatch):
    res, _, _ = полный_прогон(monkeypatch, ИМЕНА, top=2)
    assert res["also_included"], "проверка имеет смысл, только когда раздел не пуст"
    factory = db.init_db(create_engine("sqlite://"))

    qid = db.persist_result(factory, res)

    with factory() as s:
        ниже = s.scalars(select(db.Candidate).where(db.Candidate.query_id == qid,
                                                    db.Candidate.status == "ниже ТОП")).all()
        assert sorted(c.name_en for c in ниже) == sorted(r["name_en"] for r in res["also_included"])
        assert sorted(c.rank for c in ниже) == [r["rank"] for r in res["also_included"]]
        документы = s.scalars(select(db.Document).where(
            db.Document.candidate_id.in_([c.id for c in ниже]))).all()
        assert len(документы) == sum(len(r["sources"]) for r in res["also_included"])
        assert all(d.url and d.trust_level in (1, 2, 3, 4) for d in документы)


def test_старый_ответ_без_раздела_сохраняется_как_раньше():
    factory = db.init_db(create_engine("sqlite://"))
    qid = db.persist_result(factory, {"query": "q", "trends": [], "excluded": [], "model_log": []})
    with factory() as s:
        assert s.scalars(select(db.Candidate).where(db.Candidate.query_id == qid)).all() == []
