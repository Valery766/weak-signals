"""Жёсткий дедлайн конвейера и порядок фаз (правки 25.09.2026).

Что показал холодный глубокий прогон 24.09 по робототехнике: 1553 с при
обещанных 20 минутах. Фаза «признаки и подтверждения» закончилась на 400 с
позже дедлайна (пачка признаков ждала самый медленный термин), гипотезы
аналитика стояли второй фазой и до них не дошло (51 из 56 «не проверено по
времени»), конвейер 182 с ждал третий срез генерации, а после обрыва
соединения с моделью все пятнадцать позиций ТОП остались без карточки.

Здесь проверяется, что жюри этого больше не увидит:

1. после отметки дедлайна (`runctx.stop_after`) сетевой слой и очередь
   GitHub в сеть не ходят, и это не считается отказом источника;
2. фаза признаков заканчивается к дедлайну, что бы ни делали источники, а
   непосчитанные названы поимённо;
3. гипотезы аналитика подтверждаются ПЕРВОЙ фазой со своим потолком; срез
   по времени касается их только если сама фаза не уложилась в потолок;
4. гипотеза без документов снимается до расчёта признаков, а с документами —
   получает признаки раньше хвоста живых кандидатов;
5. ожидание генерации гипотез ограничено: успевшие срезы берутся, опоздавший
   нет;
6. обрыв соединения на шаге карточки ведёт к запасной модели сразу, отметка
   отмены одного вызова не трогает соседние, а потолок извлечения не теряет
   документов.

Сеть не нужна нигде: источники, модель и экстрактор — заглушки.
"""

from __future__ import annotations

import threading
import time

import httpx
import pytest

from test_hypotheses import ГИПОТЕЗЫ, прогон_с_гипотезами
from test_pipeline_budget import (ЛЛМ, ПамятныйКэш, ХОРОШАЯ_КАРТОЧКА, Экстрактор,
                                  кандидат, прогон)
from ws import hypotheses, stage2
from ws import llm as llm_mod
from ws.sources import _http, health, http, ratelimit, runctx


@pytest.fixture(autouse=True)
def чистый_прогон(monkeypatch):
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", ПамятныйКэш())
    runctx.reset_all()
    ratelimit.reset()
    yield
    runctx.reset_all()
    ratelimit.reset()


# --------------------------------------------------------------------------
# 1. Отметка дедлайна: в сеть не ходим, отказом это не считаем
# --------------------------------------------------------------------------


def test_отметка_дедлайна_живёт_на_прогоне_и_не_переживает_его():
    assert not runctx.stopped(), "без прогона отметки нет"
    runctx.begin("тест")
    runctx.stop_after(time.time() + 5)
    assert not runctx.stopped() and runctx.stopped(margin=10), "запас учитывает длину ожидания"
    runctx.stop_after(time.time() - 1)
    assert runctx.stopped()
    assert runctx.stop_logged_once() and not runctx.stop_logged_once(), "в лог — одной строкой"
    runctx.begin("следующий запрос")
    assert not runctx.stopped(), "новый прогон начинается без отметки"


def test_после_отметки_сетевой_слой_отвечает_отказом_без_сети(monkeypatch):
    вызовов = {"n": 0}

    class Клиент:
        def get(self, *a, **k):
            вызовов["n"] += 1
            raise AssertionError("после дедлайна в сеть ходить нельзя")

        post = get

    monkeypatch.setattr(http, "client", lambda headers=None: Клиент())
    monkeypatch.setattr(_http, "client", lambda: Клиент())
    runctx.begin("тест")
    runctx.stop_after(time.time() - 1)
    источник = health.tracker("тестовый", "Тестовый")
    было = источник.snapshot() if hasattr(источник, "snapshot") else None

    assert http.request("https://example.org/api", health=источник) is None
    assert _http.get("https://example.org/api", health=источник) is None
    assert _http.post("https://example.org/api", {"q": 1}, health=источник) is None
    assert вызовов["n"] == 0
    if было is not None:
        assert источник.snapshot() == было, "отказ по времени — не отказ источника"


def test_очередь_github_после_отметки_не_ждёт(monkeypatch):
    lim = ratelimit.limiter("github-тест", 0.5)
    runctx.begin("тест")
    assert lim.wait(), "первый запрос идёт сразу"
    runctx.stop_after(time.time() + 0.2)
    t0 = time.time()
    assert not lim.wait(), "ожидание закончилось бы за отметкой — не начинаем"
    assert time.time() - t0 < 0.1
    assert lim.skipped == 1


# --------------------------------------------------------------------------
# 2. Фаза признаков заканчивается к дедлайну
# --------------------------------------------------------------------------


# Двенадцать РАЗНЫХ имён: склейка двойников смотрит на ядро имени, и
# «candidate 01» … «candidate 12» слились бы в одно.
ИМЕНА = ["agentic payments", "stablecoin rails", "optical circuit switching",
         "solid state battery", "graph neural fraud", "on device inference",
         "tokenized deposits", "quantum key distribution", "liquid cooling plates",
         "humanoid actuators", "photonic interconnects", "sodium ion cells"]


def test_прогон_заканчивает_фазу_признаков_к_дедлайну_и_называет_непосчитанных(monkeypatch):
    """Медленный источник (0,4 с на термин) при дедлайне 0,9 с: фаза не
    выходит за дедлайн, посчитанные — в выдаче, остальные — в исключённых с
    причиной «не проверено», и баланс сходится."""
    class ЛЛМПоТексту(ЛЛМ):
        """Кандидат ссылается на документы, где стоит его имя, — по тексту
        пула, а не по номерам списка до сбора (сбор переставляет документы)."""

        def extract_technologies(self, topic, docs_, **kw):
            return [{**кандидат(имя), "docs": [i for i, d in enumerate(docs_) if имя in d["title"]]}
                    for имя in ИМЕНА]

    llm = ЛЛМПоТексту([], карточка=ХОРОШАЯ_КАРТОЧКА)
    t0 = time.time()
    # По одному документу на имя: лента-заглушка отдаёт не больше двадцати.
    res, лог = прогон(monkeypatch, llm, ИМЕНА, extractor=Экстрактор(pause=0.4), docs_per_name=1,
                      PIPELINE_BUDGET_S=0.9, PHASE_GRACE_S=0.3, FEATURE_WORKERS=2, top=15)

    фаза = res["stats"]["timings"]["признаки и подтверждения"]
    # Без жёсткого дедлайна фаза шла бы 12 × 0,4 / 2 = 2,4 с; с ним — к
    # дедлайну (0,9 с от старта) плюс мелочь на закрытие очередей. Пороги
    # с запасом: полный прогон тестов нагружает машину.
    assert time.time() - t0 < 4.0 and фаза <= 1.5, (фаза, лог[-5:])
    причины = [e["exclusion_reason"] for e in res["excluded"]]
    по_времени = причины.count(stage2.OVER_BUDGET_REASON)
    assert 4 <= по_времени <= 12, причины
    assert res["stats"]["ограничение_времени"]["признаков не посчитано"] == по_времени
    # Посчитанные до дедлайна дошли до правил: их судьба названа не временем.
    посчитаны = len(res["trends"]) + len(res["also_included"]) + (len(причины) - по_времени)
    assert посчитаны == len(ИМЕНА) - по_времени >= 2
    assert res["stats"]["candidates"] == len(res["excluded"]) + res["stats"]["included"]
    assert any("Признаки не посчитаны" in s for s in лог)


def test_в_дедлайн_ставится_отметка_прогона(monkeypatch):
    """Коннекторы узнают о дедлайне через отметку — она обязана стоять."""
    отметки: list[float | None] = []
    настоящая = runctx.stop_after

    def запись(when):
        отметки.append(when)
        настоящая(when)

    monkeypatch.setattr(stage2.runctx, "stop_after", запись)
    прогон(monkeypatch, ЛЛМ([кандидат("agentic payments")], карточка=ХОРОШАЯ_КАРТОЧКА),
           ["agentic payments"], PIPELINE_BUDGET_S=30.0)
    assert отметки and отметки[0] is not None and отметки[0] > time.time() + 20


# --------------------------------------------------------------------------
# 3–4. Гипотезы — первой фазой, со своим потолком
# --------------------------------------------------------------------------


def test_подтверждения_гипотез_идут_раньше_живых_кандидатов(monkeypatch):
    # Живой кандидат без паспорта гипотезы: документы 2–3 пула упоминают
    # «pilot» (мягкий фильтр названия), с гипотезами имя не совпадает.
    живой_кандидат = {**кандидат("bank pilot programme"), "docs": [2, 3]}
    _, _, _, лента = прогон_с_гипотезами(monkeypatch, лишние_кандидаты=[живой_кандидат])
    q = [t.lower() for t in лента.queries]
    гипотеза = next(i for i, t in enumerate(q) if t == "purpose bound money")
    живой = next(i for i, t in enumerate(q) if t == "bank pilot programme")
    assert гипотеза < живой, "гипотезы аналитика — первая фаза подтверждений"


def test_гипотеза_без_документов_снимается_до_признаков_а_с_документами_считается(monkeypatch):
    res, лог, _, _ = прогон_с_гипотезами(monkeypatch)
    h = res["stats"]["hypotheses"]
    assert h["confirmed"] == 2 and h["not_confirmed"] == 1 and h["cut_by_deadline"] == 0
    строки = [s for s in лог if s.startswith("признаки:")]
    посчитаны = {s.split("— ")[1] for s in строки}
    assert "tokenized money market funds" not in посчитаны, "без документов признаки не считаются"
    assert {"purpose bound money", "onchain credit scoring"} <= посчитаны
    assert any("Гипотез аналитика без документов: 1" in s for s in лог)
    причина = next(e["exclusion_reason"] for e in res["excluded"]
                   if e["name_en"] == "tokenized money market funds")
    assert причина.startswith(hypotheses.UNCONFIRMED) and "недостаточно подтверждений" in причина


def test_потолок_фазы_гипотез_режет_только_гипотезы_и_только_по_своему_потолку(monkeypatch):
    """Семь гипотез (одна совпала с находкой), поиск по каждой — 0,3 с,
    потолок фазы 0,05 с при четырёх потоках: четыре начатые дописываются,
    три неначатые — «не проверено по времени»; живой кандидат при этом
    проверен и стоит в выдаче, «признаков не посчитано» нет."""
    настоящий = stage2.evidence_for

    def медленный(sources, name, base, **kw):
        if kw.get("web_terms") is not None:        # путь гипотезы
            time.sleep(0.3)
        return настоящий(sources, name, base, **kw)

    monkeypatch.setattr(stage2, "evidence_for", медленный)
    monkeypatch.setattr(stage2, "HYP_PHASE_NORMAL_S", 0.05)
    шесть = [dict(h) for h in ГИПОТЕЗЫ] + [
        {"name_en": f"extra hypothesis {i}", "name_ru": f"Гипотеза {i}", "aliases": [],
         "companies": [], "where": "", "why": ""} for i in range(3)]
    res, лог, _, _ = прогон_с_гипотезами(monkeypatch, гипотезы=шесть)
    h = res["stats"]["hypotheses"]
    assert h["cut_by_deadline"] == 3, h
    assert h["checked"] == (h["merged"] + h["in_top"] + h["below_top"] + h["not_confirmed"]
                            + h["filtered"] + h["rejected"] + h["cut_by_deadline"])
    assert "agentic checkout flows" in {r["name_en"] for r in res["trends"] + res["also_included"]}
    assert res["stats"]["ограничение_времени"]["гипотез не проверено"] == 3
    assert "признаков не посчитано" not in res["stats"]["ограничение_времени"]


# --------------------------------------------------------------------------
# 5. Ожидание генерации ограничено
# --------------------------------------------------------------------------


def test_конвейер_берёт_успевшие_срезы_и_не_ждёт_опоздавший(monkeypatch):
    """Два среза ответили, третий пишется дольше `HYP_WAIT_S`: конвейер идёт
    дальше с тем, что есть, и говорит об этом в счётчиках."""
    monkeypatch.setattr(stage2, "HYP_WAIT_S", 0.2)
    отпусти = threading.Event()

    def генерация(llm_, topic_ru, topic_en, text, limit=60, sink=None):
        sink.put(0, [{"name_en": "purpose bound money", "name_ru": "Целевые деньги", "aliases": []}])
        sink.put(1, [{"name_en": "onchain credit scoring", "name_ru": "Ончейн-скоринг", "aliases": []}])
        отпусти.wait(5)                                   # третий срез опаздывает
        sink.put(2, [{"name_en": "late hypothesis name", "name_ru": "Опоздавшая", "aliases": []}])
        return hypotheses.finish(sink, topic_en, text)

    try:
        res, лог, _, _ = прогон_с_гипотезами(monkeypatch, генерация=генерация)
    finally:
        отпусти.set()
    h = res["stats"]["hypotheses"]
    assert h["generated"] == 2 and h["lenses_late"] == 1
    assert res["stats"]["ограничение_времени"]["срезов гипотез не дождались"] == 1
    assert any("ответили 2 срезов из 3" in s for s in лог)
    assert "late hypothesis name" not in {r["name_en"] for r in res["excluded"] + res["trends"]}


def test_копилка_срезов_отдаёт_вперемежку_и_считает_отказы():
    sink = hypotheses.Partial()
    sink.put(2, [{"name_en": "c one"}, {"name_en": "c two"}])
    sink.put(0, [{"name_en": "a one"}])
    sink.put(1, None)
    assert [h["name_en"] for h in sink.items()] == ["a one", "c one", "c two"]
    assert sink.answered == 2 and sink.failed == 1


# --------------------------------------------------------------------------
# 6. Модель: обрыв соединения на карточке, отметка одного вызова, потолок извлечения
# --------------------------------------------------------------------------


class _Ответ:
    """Ответ каталога в формате того эндпоинта, куда пришёл запрос."""

    def __init__(self, text: str, url: str = ""):
        self._text = text
        self._openai = url == llm_mod.ENDPOINT_OPENAI

    def raise_for_status(self):
        return None

    def json(self):
        if self._openai:
            return {"id": "1", "model": "m",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": self._text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        return {"result": {"alternatives": [{"message": {"text": self._text}}],
                           "usage": {"inputTextTokens": "1", "completionTokens": "1"}}}


def _модель(monkeypatch, tmp_path, post):
    class Клиент:
        is_closed = False

        def __init__(self, *a, **k):
            pass

        def post(self, url, json=None, headers=None, **kw):
            return post(url, json)

        def close(self):
            self.is_closed = True

    monkeypatch.setattr(llm_mod.httpx, "Client", Клиент)
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path / "llm_cache")
    monkeypatch.setattr(llm_mod, "RETRY_SLEEP_S", 0.0)
    monkeypatch.delenv("WS_LLM_CACHE", raising=False)
    llm_mod.reset_client()
    return llm_mod.LLM(api_key="k", folder="f")


def test_обрыв_соединения_на_карточке_ведёт_к_запасной_модели_сразу(monkeypatch, tmp_path):
    модели: list[str] = []

    def post(url, body):
        mid = (body.get("modelUri") or body.get("model") or "")
        mid = mid.rsplit("/", 2)[-2] if mid.count("/") >= 2 else mid
        модели.append(mid)
        if mid.startswith("qwen"):
            raise httpx.ConnectError("Connection reset by peer")
        return _Ответ('{"ok": 1}', url)

    llm = _модель(monkeypatch, tmp_path, post)
    assert llm.complete("карточка", "система", "текст", use_cache=False, retry_transport=False) == '{"ok": 1}'
    assert [m.startswith("qwen") for m in модели] == [True, False], "один обрыв — сразу запасная"
    модели.clear()
    llm.complete("извлечение технологий", "система", "текст", use_cache=False)
    assert [m.startswith("qwen") for m in модели] == [True] * llm_mod.RETRIES + [False], \
        "у остальных шагов повтор остаётся"


def test_отметка_отмены_одного_вызова_не_трогает_соседние(monkeypatch, tmp_path):
    llm = _модель(monkeypatch, tmp_path, lambda url, body: _Ответ("ok", url))
    with pytest.raises(llm_mod.StepCancelled):
        llm.complete("извлечение технологий", "система", "текст", use_cache=False,
                     cancel_at=time.time() - 1)
    assert llm.complete("гипотезы аналитика", "система", "текст", use_cache=False) == "ok"
    assert llm.cancel_after is None


def test_потолок_извлечения_не_теряет_документы_а_считает_их(monkeypatch, tmp_path):
    """Пакеты, не начатые к потолку, в модель не идут; их документы остаются
    в пуле и названы в статистике шага — не в «потеряно»."""
    def post(url, body):
        time.sleep(0.15)
        return _Ответ('[{"name_en": "co packaged optics", "name_ru": "Оптика", "docs": [1]}]', url)

    llm = _модель(monkeypatch, tmp_path, post)
    docs = [{"title": f"документ {i}", "snippet": "co packaged optics"} for i in range(8)]
    found = llm.extract_technologies("тема", docs, batch=2, workers=1, deadline=time.time() + 0.2)
    st = llm.extract_stats
    assert found and found[0]["name_en"] == "co packaged optics"
    assert st["документов потеряно"] == 0
    assert 2 <= st["документов не извлечено по времени"] <= 6, st
    assert st["пакетов"] == 4


def test_отчёт_прогона_называет_документы_не_извлечённые_по_времени(monkeypatch, два=None):
    llm = ЛЛМ([кандидат("agentic payments")], карточка=ХОРОШАЯ_КАРТОЧКА)
    llm.extract_stats = {"пакетов": 5, "не разобрано пакетов": 0, "документов потеряно": 0,
                         "документов не извлечено по времени": 40}
    res, _ = прогон(monkeypatch, llm, ["agentic payments"])
    assert res["stats"]["извлечение"]["документов не извлечено по времени"] == 40
    assert res["stats"]["ограничение_времени"]["документов не извлечено"] == 40


# --------------------------------------------------------------------------
# 7. Арифметика обещания «до 20 минут» с жёстким дедлайном
# --------------------------------------------------------------------------


def test_бюджеты_фаз_сходятся_с_пределом_задания():
    import app as appmod

    худший = stage2.DEEP_PIPELINE_S + 60 + stage2.CARD_BUDGET_S + 10
    assert худший == 1160 and худший < appmod.QUERY_TIMEOUT_S
    assert stage2.PHASE_GRACE_S < stage2.HYP_PHASE_NORMAL_S <= stage2.HYP_PHASE_S
    # Сбор (с потолком) и запас перед дедлайном оставляют фазе признаков время.
    assert stage2.DEEP_HARVEST_S + stage2.PHASE_GRACE_S < stage2.DEEP_PIPELINE_S
    assert stage2.CARD_BUDGET_S >= 2 * llm_mod.TIMEOUT_S, "карточка: обрыв основной + ответ запасной"
