"""Конвейер: ответ жюри ограничен сверху и честен в том, чего в нём нет.

Экспертиза идёт две недели без присмотра, запросы произвольные, а к времени
ответа есть требование. Поэтому проверяется не «быстро», а три вещи:

1. ни одно из пяти полей карточки не может остаться пустой строкой — при
   отказе модели там стоит явный текст и предупреждение, и позиция НЕ
   получает понижение «кейс без организации-исполнителя» (причина была бы
   названа неверная);
2. у шага карточек и у всего прогона есть бюджет времени: что не успели —
   названо поимённо, а не потеряно молча и не превращено в «ошибку по
   таймауту»;
3. шаг подтверждений пишет прогресс: в прогоне 20.09 между «признаки: 40/40»
   и следующей строкой прошло 739 секунд тишины;
4. числа, которые читает жюри, считаются одной формулой: в причине по
   Википедии стояла своя, и число публикаций в ней расходилось с числом
   в соседней причине для того же кандидата.

Сеть не нужна: источники, модель и экстрактор — заглушки.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field

import pytest

from ws import stage2
from ws.sources.base import NEWS, SourceDoc

# --------------------------------------------------------------------------
# Заглушки конвейера
# --------------------------------------------------------------------------


@dataclass
class Предсказание:
    probability: float = 0.9
    label: int = 1
    predictors: list[dict] = field(default_factory=list)


class Модель:
    """Двойник `ws.model.Stage1Model`: у всех кандидатов одна вероятность."""

    threshold = 0.5

    def predict(self, feats):
        return Предсказание()


class Экстрактор:
    """Двойник `ws.features.FeatureExtractor`.

    `pause` — сколько «считается» один термин: так проверяется бюджет.
    """

    sources: dict = {}
    years = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

    def __init__(self, feats: dict | None = None, pause: float = 0.0):
        self.feats = feats if feats is not None else {"github_total": 1.0, "breadth": 2.0}
        self.pause = pause
        self.calls: list[list[str]] = []

    def extract_many(self, terms, workers=4, progress=None):
        self.calls.append(list(terms))
        out = {}
        for t in terms:
            if self.pause:
                time.sleep(self.pause)
            out[t] = dict(self.feats)
            if progress:
                progress(f"признаки: {len(out)}/{len(terms)} — {t}")
        return out


class Лента:
    """Источник-заглушка: отдаёт свои документы на любой запрос."""

    def __init__(self, docs):
        self.docs = list(docs)
        self.queries: list[str] = []

    def search(self, term, limit=20):
        self.queries.append(term)
        return list(self.docs)[:limit]


class ЛЛМ:
    """Двойник `ws.llm.LLM` в объёме, который нужен `run_query`."""

    available = False        # ключей нет: канонизацию и классификатор не зовём
    model = "yandexgpt-5.1"
    model_name = "YandexGPT 5.1 Pro"

    def __init__(self, кандидаты, карточка=None, пауза_карточки: float = 0.0,
                 пауза_извлечения: float = 0.0):
        self.кандидаты = кандидаты
        self.карточка = карточка
        self.пауза_карточки = пауза_карточки
        self.пауза_извлечения = пауза_извлечения
        self.calls: list = []
        self.extract_stats = {"пакетов": 1, "не разобрано пакетов": 0, "документов потеряно": 0}
        self.написано: list[str] = []

    def parse_query(self, text):
        return {"area": "Финтех", "topic_ru": "финтех", "topic_en": "fintech",
                "terms_en": ["agentic payments"], "terms_wide": ["agentic payments"],
                "terms_ru": ["агентные платежи"], "terms_ru_wide": ["агентные платежи"],
                "terms_probe": {}, "seed_terms_used": False}

    def extract_technologies(self, topic, docs, **kw):
        # Пауза нужна там, где проверяется общий бюджет прогона: к шагу
        # признаков он должен быть заведомо исчерпан, а не «как повезёт».
        if self.пауза_извлечения:
            time.sleep(self.пауза_извлечения)
        return [dict(c) for c in self.кандидаты]

    def write_card(self, name_en, name_ru, docs, facts, stage_ru="", trend_ru="", trend=None):
        if self.пауза_карточки:
            time.sleep(self.пауза_карточки)
        self.написано.append(name_en)
        if self.карточка is None:
            raise RuntimeError("LLM недоступна на шаге «карточка»")
        got = self.карточка(name_en) if callable(self.карточка) else self.карточка
        if got is None:
            raise RuntimeError("LLM недоступна на шаге «карточка»")
        return dict(got)


def документ(title: str, n: int, language: str = "en") -> SourceDoc:
    return SourceDoc(title=title, url=f"https://example.org/{n}", published="2026-05-01",
                     source_name="RSS · Тестовое СМИ", source_type=NEWS, language=language,
                     trust_level=2, snippet=title, extra={})


ХОРОШАЯ_КАРТОЧКА = {
    "description": "Описание технологии по документам.",
    "advantage": "Преимущество для банка.",
    "case": "Компания Acme внедрила решение [1].",
    "explanation": "Почему это слабый сигнал.",
    "reports_assessment": "",
    "card_warnings": [],
    "sources_ru": ["сводка документа"],
}


def прогон(monkeypatch, llm, имена, *, extractor=None, top=2, docs_per_name=2, **env):
    """Собрать и выполнить `run_query` на заглушках."""
    for k, v in env.items():
        monkeypatch.setattr(stage2, k, v)
    docs = []
    for имя in имена:
        свои = []
        for i in range(docs_per_name):
            свои.append(len(docs))
            docs.append(документ(f"{имя} launches in production, round {i}", len(docs) + 1))
        # Кандидат обязан ссылаться на документы, из которых он «извлечён»:
        # иначе его снимает бесплатный фильтр «название не подтверждено».
        for c in getattr(llm, "кандидаты", []):
            if c["name_en"] == имя:
                c["docs"] = свои
    sources = {"news": Лента(docs)}
    лог: list[str] = []
    res = stage2.run_query("перспективный финтех", llm, sources,
                           extractor or Экстрактор(), Модель(), top=top,
                           progress=лог.append)
    return res, лог


def кандидат(имя: str) -> dict:
    return {"name_en": имя, "name_ru": имя, "docs": [], "aliases": [], "companies": []}


@pytest.fixture
def два_кандидата():
    return [кандидат("agentic payments"), кандидат("stablecoin rails")]


class ПамятныйКэш:
    """Кэш подтверждений в памяти — свой у каждого теста.

    Настоящий `EVIDENCE_CACHE` лежит на диске и живёт сутки, поэтому без
    подмены один тест отдавал бы подтверждения следующему: прогон, который
    должен показать «прямой поиск пропущен», получал бы ответ из кэша и писал
    бы «(из кэша)». Проверка становилась бы зависимой от порядка тестов.
    """

    def __init__(self):
        self.data: dict[str, list[dict]] = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value


@pytest.fixture(autouse=True)
def чистый_кэш_подтверждений(monkeypatch):
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())


# --------------------------------------------------------------------------
# 1. Признаки с общим бюджетом
# --------------------------------------------------------------------------


def test_признаки_считаются_по_одному_и_доходят_до_конца():
    """Термины идут по одному: дедлайн проверяется перед каждым, а не между
    пачками по двенадцать (пачка ждала самый медленный термин — 521 с после
    дедлайна на холодном прогоне 24.09.2026)."""
    ex = Экстрактор()
    лог: list[str] = []
    имена = [f"term {i}" for i in range(7)]

    feats, не_успели = stage2.features_within(ex, имена, лог.append, None, workers=2)

    assert set(feats) == set(имена) and не_успели == []
    assert sorted(len(c) for c in ex.calls) == [1] * 7, "каждый термин — своё задание"


def test_счётчик_прогресса_сквозной_а_не_внутри_пачки():
    """Жюри видит «признаки: 6/7», а не «признаки: 2/3» в середине прогона."""
    лог: list[str] = []
    имена = [f"term {i}" for i in range(7)]

    stage2.features_within(Экстрактор(), имена, лог.append, None, workers=2)

    номера = [s.split(":")[1].split("—")[0].strip() for s in лог if s.startswith("признаки:")]
    assert номера == [f"{i}/7" for i in range(1, 8)]


def test_после_дедлайна_признаки_не_считаются():
    """Бюджет исчерпан — оставшиеся кандидаты возвращаются непосчитанными."""
    ex = Экстрактор(pause=0.02)
    имена = [f"term {i}" for i in range(12)]

    feats, не_успели = stage2.features_within(ex, имена, lambda m: None,
                                              time.time() + 0.08, workers=2, grace=0.03)

    assert не_успели, "бюджет не сработал"
    assert feats, "до мягкого дедлайна термины считаются"
    assert set(feats) | set(не_успели) == set(имена)
    assert set(feats).isdisjoint(не_успели)


def test_дедлайн_признаков_жёсткий_начатое_бросается_в_срок():
    """Термин, который считается дольше запаса, не задерживает фазу: в
    дедлайн он объявляется непосчитанным, а его поток доканчивает в фоне."""
    ex = Экстрактор(pause=0.6)
    имена = [f"term {i}" for i in range(4)]
    t0 = time.time()

    feats, не_успели = stage2.features_within(ex, имена, lambda m: None,
                                              time.time() + 0.3, workers=2, grace=0.1)

    assert time.time() - t0 < 0.5, "фаза вышла за жёсткий дедлайн"
    assert feats == {} and sorted(не_успели) == имена


def test_очередь_признаков_ставит_вставленное_в_голову_и_ждёт_вставок():
    """Гипотеза, под которую поиск нашёл документы, считается следующей, а
    не после всех живых кандидатов; пустая незапечатанная очередь ждёт."""
    ex = Экстрактор(pause=0.02)
    очередь = stage2.FeatureQueue([f"term {i}" for i in range(6)])
    порядок: list[str] = []

    def вставка():
        time.sleep(0.03)
        очередь.prepend(["hypothesis a", "hypothesis b"])
        time.sleep(0.08)
        очередь.seal()

    threading.Thread(target=вставка).start()
    feats, не_успели = stage2.features_within(ex, очередь, порядок.append, None, workers=1)

    имена = [s.split("— ")[1] for s in порядок]
    assert не_успели == [] and set(feats) == set(имена) and len(имена) == 8
    a, b = имена.index("hypothesis a"), имена.index("hypothesis b")
    assert a < b < 6, "вставленные считаются раньше хвоста очереди"
    assert очередь.prepend(["hypothesis a"]) == 0, "повторная вставка не дублирует термин"


def test_без_дедлайна_ничего_не_пропускается():
    ex = Экстрактор(pause=0.001)
    имена = [f"term {i}" for i in range(6)]
    feats, не_успели = stage2.features_within(ex, имена, lambda m: None, None, workers=3)
    assert не_успели == [] and len(feats) == 6


def test_счётчик_прогресса_растёт_вместе_с_очередью():
    """Вставка гипотез увеличивает знаменатель: «признаки: 3/8», а не «3/6»."""
    очередь = stage2.FeatureQueue(["a", "b"], sealed=False)
    очередь.prepend(["c"])
    очередь.seal()
    лог: list[str] = []
    stage2.features_within(Экстрактор(), очередь, лог.append, None, workers=1)
    assert [s.split(":")[1].split("—")[0].strip() for s in лог] == ["1/3", "2/3", "3/3"]
    assert лог[0].endswith("— c"), "вставленное — в голове очереди"


# --------------------------------------------------------------------------
# 2. Карточка, которую модель не написала
# --------------------------------------------------------------------------


def test_при_отказе_модели_карточка_собирается_по_данным(monkeypatch, два_кандидата):
    """Пустая строка недопустима ни в одном из обязательных полей, а позиция
    ТОП без единого слова о технологии для жюри выглядит как брак: поля
    собираются из документов, стадии, тренда и фактов — с пометкой."""
    res, лог = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=None),
                      [c["name_en"] for c in два_кандидата])

    assert res["trends"], "позиции обязаны остаться в ТОП"
    for r in res["trends"]:
        card = r["card"]
        for поле in stage2.CARD_REQUIRED + ("case",):
            assert card[поле].strip() and card[поле] != stage2.CARD_NOT_WRITTEN, поле
        assert r["name_en"] in card["description"] and r["stage_ru"] in card["description"]
        assert "RSS" in card["description"], "издания-подтверждения названы"
        assert "launches in production" in card["case"], "кейс — свежее подтверждение"
        assert any("собрана по данным" in w for w in card["card_warnings"])
        assert r["card_failed"] is True and not stage2.card_is_written(r)
    assert any("Карточек моделью не написано" in s for s in лог)
    assert res["stats"]["ограничение_времени"]["карточек не написано"] == 2


def test_позиция_без_карточки_не_получает_чужого_понижения(monkeypatch, два_кандидата):
    """«Кейс без организации-исполнителя» — неверная причина, когда кейса нет
    потому, что модель вообще не ответила."""
    res, лог = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=None),
                      [c["name_en"] for c in два_кандидата])

    for r in res["trends"]:
        assert "кейс без организации" not in (r.get("rank_penalty") or ""), r.get("rank_penalty")
        assert r.get("case_missing") != "none"
    assert not any("Кейсов без организации-исполнителя" in s for s in лог)
    assert not any("Позиций без проверяемого кейса" in s for s in лог)


def test_написанная_карточка_ведёт_себя_как_раньше(monkeypatch, два_кандидата):
    res, _ = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА),
                    [c["name_en"] for c in два_кандидата])

    r = res["trends"][0]
    assert r["card"]["description"] == ХОРОШАЯ_КАРТОЧКА["description"]
    assert r["card"]["reports_assessment"] == "", "пустое поле отчётов — законно"
    assert not r.get("card_failed")


def test_отказ_одной_карточки_не_трогает_соседнюю(monkeypatch, два_кандидата):
    имена = [c["name_en"] for c in два_кандидата]
    llm = ЛЛМ(два_кандидата,
              карточка=lambda name: None if name == имена[0] else ХОРОШАЯ_КАРТОЧКА)

    res, _ = прогон(monkeypatch, llm, имена)

    по_имени = {r["name_en"]: r for r in res["trends"]}
    assert по_имени[имена[0]]["card_failed"] and имена[0] in по_имени[имена[0]]["card"]["description"]
    assert по_имени[имена[1]]["card"]["description"] == ХОРОШАЯ_КАРТОЧКА["description"]
    assert not по_имени[имена[1]].get("card_failed")


def test_пустое_обязательное_поле_написанной_карточки_заполняется(monkeypatch, два_кандидата):
    """Модель вернула разбираемый JSON, но без «преимущества» и «объяснения».

    Пустая строка в интерфейсе означает отсутствующий блок: жюри видит
    карточку без обязательного раздела и без объяснения, почему его нет.
    """
    куцая = dict(ХОРОШАЯ_КАРТОЧКА, advantage="", explanation="   ")
    res, лог = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=куцая),
                      [c["name_en"] for c in два_кандидата])

    r = res["trends"][0]
    assert r["card"]["advantage"] == stage2.CARD_FIELD_EMPTY
    assert r["card"]["explanation"] == stage2.CARD_FIELD_EMPTY
    assert r["card"]["description"] == ХОРОШАЯ_КАРТОЧКА["description"], "чужое поле не трогаем"
    предупреждения = " ".join(r["card"]["card_warnings"])
    assert "потенциальное преимущество" in предупреждения
    assert "почему это слабый сигнал" in предупреждения
    assert not r.get("card_failed"), "карточка написана, просто небрежно"
    assert any("Пустых обязательных полей" in s for s in лог)


def test_пустая_оценка_по_отчётам_остаётся_пустой(monkeypatch, два_кандидата):
    """Отчётов среди подтверждений нет — поле пусто законно, а не по ошибке."""
    res, _ = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА),
                    [c["name_en"] for c in два_кандидата])

    assert res["trends"][0]["card"]["reports_assessment"] == ""


def test_отказ_карточки_не_выдаёт_оригинал_за_перевод(monkeypatch):
    """Язык оригинала не доказывает, что русское резюме было получено."""
    к = [кандидат("agentic payments")]
    res, _ = прогон(monkeypatch, ЛЛМ(к, карточка=None), ["agentic payments"])

    документы = res["trends"][0]["documents"]
    assert документы and all(d["auto_translated"] is False for d in документы)
    assert all(d["translation_missing"] is True for d in документы)
    assert any("русское резюме не получено" in w
               for w in res["trends"][0]["card"]["card_warnings"])


# --------------------------------------------------------------------------
# 3. Бюджет шага карточек
# --------------------------------------------------------------------------


def test_шаг_карточек_ограничен_сверху(monkeypatch, два_кандидата):
    """Шесть обрывов соединения не имеют права стоить полутора часов."""
    llm = ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА, пауза_карточки=5.0)
    t0 = time.time()

    res, лог = прогон(monkeypatch, llm, [c["name_en"] for c in два_кандидата],
                      CARD_BUDGET_S=0.2)

    assert time.time() - t0 < 4, "шаг не уложился в бюджет"
    assert any("Бюджет шага карточек исчерпан" in s for s in лог)
    for r in res["trends"]:
        assert r["card_failed"] and r["name_en"] in r["card"]["description"]
        assert any("бюджет" in w for w in r["card"]["card_warnings"])
    assert res["stats"]["ограничение_времени"]["карточек не написано"] == len(res["trends"])


def test_карточка_дописанная_на_границе_бюджета_не_теряется(monkeypatch, два_кандидата):
    """Успела за миг до дедлайна — значит, написана.

    Между последней выдачей `as_completed` и подсчётом неуспевших поток может
    закончить работу. Такая карточка уже `done()`, то есть в «неуспевшие» не
    попадёт, — и без отдельного сбора готовых её текст никто бы не прочитал:
    жюри увидело бы «карточка не сформирована» там, где модель ответила.

    Момент этот микросекундный, поэтому ловим его не паузами, а подменой
    `as_completed`: она дожидается всех карточек и ровно тогда объявляет
    бюджет исчерпанным.
    """
    def бюджет_истёк_когда_всё_готово(futures, timeout=None):
        for f in list(futures):
            f.result()
        raise FuturesTimeout

    res, лог = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА),
                      [c["name_en"] for c in два_кандидата],
                      as_completed=бюджет_истёк_когда_всё_готово)

    assert any("Бюджет шага карточек исчерпан" in s for s in лог)
    for r in res["trends"]:
        assert r["card"]["description"] == ХОРОШАЯ_КАРТОЧКА["description"]
        assert not r.get("card_failed")
    assert not any("Карточек не написано" in s for s in лог)
    assert "ограничение_времени" not in res["stats"]


# --------------------------------------------------------------------------
# 4. Общий бюджет прогона
# --------------------------------------------------------------------------


ИМЕНА = ["agentic payments", "stablecoin rails", "optical circuit switching",
         "solid state battery", "graph neural fraud", "on device inference"]


def test_кандидаты_без_признаков_уходят_в_исключённые_с_честной_причиной(monkeypatch):
    """Не «зрелая технология», а «не проверено»: это разные утверждения."""
    к = [кандидат(имя) for имя in ИМЕНА]
    # Извлечение «думает» дольше бюджета: к шагу признаков он исчерпан.
    llm = ЛЛМ(к, карточка=ХОРОШАЯ_КАРТОЧКА, пауза_извлечения=0.08)

    res, лог = прогон(monkeypatch, llm, ИМЕНА, PIPELINE_BUDGET_S=0.03)

    причины = [e["exclusion_reason"] for e in res["excluded"]]
    assert stage2.OVER_BUDGET_REASON in причины
    assert any("истёк общий бюджет" in s for s in лог)
    assert res["stats"]["ограничение_времени"]["признаков не посчитано"] > 0
    # Баланс сходится: никто не исчез молча.
    assert res["stats"]["candidates"] == len(res["excluded"]) + res["stats"]["included"]


def test_бюджет_не_ломает_обычный_прогон(monkeypatch, два_кандидата):
    res, _ = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА),
                    [c["name_en"] for c in два_кандидата])

    assert "ограничение_времени" not in res["stats"]
    assert len(res["trends"]) == 2


def test_провал_извлечения_виден_в_отчёте(monkeypatch, два_кандидата):
    """Документ, не дошедший до извлечения, — потенциально не найденный сигнал.

    Рекурсия деления пакета останавливается на трёх документах и возвращает
    пустой список, поэтому без этой строки следов в отчёте не остаётся вовсе.
    """
    llm = ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА)
    llm.extract_stats = {"пакетов": 5, "не разобрано пакетов": 1, "документов потеряно": 3}

    res, _ = прогон(monkeypatch, llm, [c["name_en"] for c in два_кандидата])

    assert res["stats"]["извлечение"]["документов потеряно"] == 3


def test_без_провалов_строки_извлечения_в_отчёте_нет(monkeypatch, два_кандидата):
    res, _ = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА),
                    [c["name_en"] for c in два_кандидата])
    assert "извлечение" not in res["stats"]


def test_русские_формулировки_передаются_в_сбор(monkeypatch, два_кандидата):
    """Сбор не должен выводить их сам: общий на процесс кэш вытесняется соседним
    запросом, и русские источники молча получают английские фразы."""
    захвачено: dict[str, object] = {}
    настоящий = stage2.harvest

    def перехват(sources, terms, min_year, progress=None, **kw):
        захвачено.update(kw)
        return настоящий(sources, terms, min_year, progress, **kw)

    monkeypatch.setattr(stage2, "harvest", перехват)
    прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА),
           [c["name_en"] for c in два_кандидата])

    assert захвачено["terms_ru"] == ["агентные платежи"]


# --------------------------------------------------------------------------
# 5. Прогресс шага подтверждений
# --------------------------------------------------------------------------


def test_подтверждения_пишут_прогресс_по_кандидатам(monkeypatch, два_кандидата):
    res, лог = прогон(monkeypatch, ЛЛМ(два_кандидата, карточка=ХОРОШАЯ_КАРТОЧКА),
                      [c["name_en"] for c in два_кандидата])

    строки = [s for s in лог if s.startswith("подтверждения:")]
    assert len(строки) == 2
    assert строки[-1].startswith("подтверждения: 2/2")


def test_evidence_for_пишет_строку_прогресса(monkeypatch):
    лог: list[str] = []
    источник = Лента([документ("agentic payments для банков", 1)])

    stage2.evidence_for({"news": источник}, "agentic payments", [],
                        use_cache=False, progress=лог.append)

    assert лог and "agentic payments" in лог[0]


def test_после_дедлайна_прямой_поиск_подтверждений_пропускается(monkeypatch):
    """В сеть не идём, но первоисточники кандидата остаются при нём.

    Иначе позиция выглядела бы как «недостаточно подтверждений» — причина в
    выдаче была бы неверная, а не просто неполная.
    """
    к = [кандидат("agentic payments")]
    llm = ЛЛМ(к, карточка=ХОРОШАЯ_КАРТОЧКА, пауза_извлечения=0.08)

    res, лог = прогон(monkeypatch, llm, ["agentic payments"], PIPELINE_BUDGET_S=0.03)

    assert any("прямой поиск пропущен" in s for s in лог), лог


def test_подтверждения_без_поиска_сохраняют_первоисточники(monkeypatch):
    """Прямой поиск выключен — документы кандидата всё равно при нём."""
    источник = Лента([документ("agentic payments в проде", 1)])
    свои = [документ("agentic payments запущены в банке", 2)]

    got = stage2.evidence_for({"news": источник}, "agentic payments", свои,
                              use_cache=False, search=False)

    assert [d.url for d in got] == [свои[0].url]
    assert источник.queries == [], "в сеть ходить было нельзя"


# --------------------------------------------------------------------------
# 6. Числа в причинах исключения
# --------------------------------------------------------------------------


@pytest.mark.parametrize("total", [6.0, 7.5, 9.2])
def test_число_публикаций_одинаково_во_всех_причинах(total):
    """`*_total` — это `log1p(N)`, значит обратное к нему ровно одно: `expm1`.

    Проверяем на строке фактов (её читает модель при написании карточки) и на
    причине по Википедии: раньше вторая считала `2.718 ** total` без вычитания
    единицы, и при total = 6 в одной строке стояло 403 публикации, а в
    соседней — 407.
    """
    import math

    факты = stage2.facts_line({"openalex_total": total, "openalex_growth": 0.0,
                               "openalex_first_age": 3})
    ждём = int(round(math.expm1(total)))

    assert f"около {ждём} за 8 лет" in факты

    подтверждения = [документ("agentic payments в проде", i) for i in range(1, 4)]
    причина = stage2.exclusion_reason(
        "agentic payments", Предсказание(probability=0.1, label=0),
        {"openalex_total": total, "wiki_age": 9.0, "wiki_exists_en": 1.0,
         "openalex_older_share": 0.0, "openalex_growth": 1.0},
        подтверждения, name_stats={"doc_n": 3, "doc_pub": 3})

    assert причина and "Википедии" in причина, причина
    assert f"публикаций около {ждём}" in причина


# --------------------------------------------------------------------------
# Порог модели этапа 1 в отборе ТОП (правка 21.09.2026)
#
# Ворота правил зрелости (`LOW_CONFIDENCE`, 0,31) стоят НИЖЕ порога модели
# (0,38): пограничную строку правила намеренно оставляют в выдаче с её
# честной вероятностью. Но место в ТОП — это утверждение, а не показ, и
# по ТЗ бинарное решение принимает интерпретируемый классификатор. Поэтому
# такая строка идёт в ТОП только тогда, когда выше порога мест не набралось,
# а иначе её видно в исключённых — с числом, по которому решение проверяется.
# --------------------------------------------------------------------------


class МодельПоПризнаку:
    """Двойник модели: вероятность берётся из признака `p` самого кандидата."""

    threshold = 0.38

    def predict(self, feats):
        p = float(feats.get("p", 0.9))
        return Предсказание(probability=p, label=int(p >= self.threshold))


class ЭкстракторПоИменам:
    """Двойник экстрактора: у каждого имени свои признаки."""

    sources: dict = {}
    years = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

    def __init__(self, по_именам: dict[str, dict]):
        self.по_именам = по_именам

    def extract_many(self, terms, workers=4, progress=None):
        return {t: dict(self.по_именам.get(t, {})) | {"github_total": 1.0, "breadth": 2.0}
                for t in terms}


def _прогон_с_порогом(monkeypatch, имена, вероятности, top):
    llm = ЛЛМ([кандидат(и) for и in имена], карточка=ХОРОШАЯ_КАРТОЧКА)
    ex = ЭкстракторПоИменам({и: {"p": p} for и, p in вероятности.items()})
    docs = []
    for имя in имена:
        свои = []
        for i in range(2):
            свои.append(len(docs))
            docs.append(документ(f"{имя} launches in production, round {i}", len(docs) + 1))
        for c in llm.кандидаты:
            if c["name_en"] == имя:
                c["docs"] = свои
    sources = {"news": Лента(docs)}
    лог: list[str] = []
    return stage2.run_query("перспективный финтех", llm, sources, ex, МодельПоПризнаку(),
                            top=top, progress=лог.append), лог


def test_позиция_ниже_порога_модели_не_занимает_место_в_топ(monkeypatch):
    """Есть строки выше порога — строка ниже порога в ТОП не идёт."""
    res, _ = _прогон_с_порогом(monkeypatch, ["agentic payments", "stablecoin rails"],
                               {"agentic payments": 0.32, "stablecoin rails": 0.91}, top=1)
    assert [t["name_en"] for t in res["trends"]] == ["stablecoin rails"]
    снятые = {e["name_en"]: e["exclusion_reason"] for e in res["excluded"]}
    assert "ниже порога модели" in снятые["agentic payments"]
    assert "0.32" in снятые["agentic payments"] and "0.38" in снятые["agentic payments"]


def test_позиция_ниже_порога_берётся_когда_заменить_её_нечем(monkeypatch):
    """Мест выше порога не хватило — строка идёт в ТОП, но с причиной в выдаче."""
    res, _ = _прогон_с_порогом(monkeypatch, ["agentic payments", "stablecoin rails"],
                               {"agentic payments": 0.32, "stablecoin rails": 0.91}, top=2)
    имена = [t["name_en"] for t in res["trends"]]
    assert set(имена) == {"agentic payments", "stablecoin rails"}
    слабая = next(t for t in res["trends"] if t["name_en"] == "agentic payments")
    assert "ниже порога модели" in (слабая.get("rank_penalty") or "")
    # И в исключённых её при этом нет: она показана, а не снята.
    assert "agentic payments" not in {e["name_en"] for e in res["excluded"]}
