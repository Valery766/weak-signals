"""Конвейер: кэши, которые не имеют права запоминать сбой.

Ревизия 21.09.2026 нашла три места, где неудача сохранялась как данные и
делала сбой вечным:

* ответ модели, не разбираемый как JSON (отказ «Я не могу обсуждать эту
  тему…»), попадал в дисковый кэш на 30 суток — на шаге извлечения это молча
  теряло до трёх документов на каждый такой пакет, а на разборе запроса
  сделало бы формулировку запроса мёртвой;
* `data/classify_cache.json` перезаписывался целиком, без замка и без
  атомарной замены: при двух запросах один затирал вердикты другого, а
  читатель мог поймать половину файла и молча отбросить весь кэш;
* общий на процесс словарь русских формулировок чистился целиком, унося
  формулировки запроса, который ещё не дошёл до сбора документов.

Сеть не нужна: обе двери (`httpx.Client` и модульные функции) закрыты
`conftest`, а заглушки отдают ответ в формате Yandex AI Studio.
"""

from __future__ import annotations

import json
import json as _json      # внутри заглушек параметр метода называется `json`
import threading
import time

import pytest

from ws import classifier as clf_mod
from ws import llm as llm_mod
from ws.classifier import Classifier
from ws.llm import LLM, is_json_answer, json_of, purge_unparsable_cache

REFUSAL = "Я не могу обсуждать эту тему. Давайте поговорим о чём-нибудь ещё."


class _Response:
    def __init__(self, payload: dict, status: int = 200):
        self._payload, self.status_code = payload, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class Studio:
    """Заглушка каталога: помнит, какой модели какой запрос ушёл.

    `answers` — очередь ответов (последний повторяется, когда очередь
    кончилась), `models` — идентификаторы моделей в порядке обращений.
    """

    def __init__(self, *answers: str):
        self.answers = list(answers) or ['{"ok": 1}']
        self.requests: list[dict] = []
        self.models: list[str] = []

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _next(self) -> str:
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def post(self, url, json=None, headers=None, timeout=None):
        self.requests.append({"url": url, "payload": json})
        uri = str((json or {}).get("modelUri") or (json or {}).get("model") or "")
        self.models.append(uri.rsplit("/", 2)[-2] if "/" in uri else uri)
        text = self._next()
        if "v1/chat/completions" in url:
            return _Response({"choices": [{"message": {"role": "assistant", "content": text}}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 4}})
        return _Response({"result": {
            "alternatives": [{"message": {"text": text}}],
            "usage": {"inputTextTokens": "10", "completionTokens": "4"},
            "modelVersion": "23.10.2025"}})


@pytest.fixture
def cache_dir(monkeypatch, tmp_path):
    """Свой каталог кэша LLM на время теста."""
    path = tmp_path / "llm_cache"
    monkeypatch.setattr(llm_mod, "CACHE_DIR", path)
    monkeypatch.delenv("WS_LLM_CACHE", raising=False)
    return path


@pytest.fixture
def studio(monkeypatch):
    def make(*answers: str) -> Studio:
        fake = Studio(*answers)
        monkeypatch.setattr(llm_mod.httpx, "Client", fake)
        return fake
    return make


def модель(**kw) -> LLM:
    """LLM с закреплённой моделью (без перехода на запасную), если не сказано иначе."""
    kw.setdefault("model", "yandexgpt")
    return LLM(api_key="test-key", folder="test-folder", **kw)


# --------------------------------------------------------------------------
# 1. Нечитаемый ответ не становится данными
# --------------------------------------------------------------------------


def test_отказ_модели_не_попадает_в_кэш(cache_dir, studio):
    """Отказ модели прошёл HTTP-проверку, но данными не является."""
    fake = studio(REFUSAL)
    api = модель()

    with pytest.raises(ValueError):
        api.complete_json("извлечение технологий", "система", "документы")

    assert list(cache_dir.glob("*.json")) == [], "негодный ответ записан в кэш"


def test_годный_ответ_в_кэш_попадает(cache_dir, studio):
    """Проверка не мешает обычному пути: разобранный ответ кэшируется."""
    fake = studio('[{"name_en": "co-packaged optics"}]')
    api = модель()

    first = api.complete_json("извлечение технологий", "система", "документы")
    second = api.complete_json("извлечение технологий", "система", "документы")

    assert first == second == [{"name_en": "co-packaged optics"}]
    assert len(fake.requests) == 1, "второй вызов обязан прийти из кэша"


def test_негодная_запись_в_кэше_убирается_и_модель_спрашивается_заново(cache_dir, studio):
    """Кэш стенда уже содержит отказы — сервис обязан лечиться сам.

    Одиннадцать таких записей нашлись на шаге извлечения в рабочем кэше
    21.09.2026. Скрипт уборки их убрал, но полагаться только на него нельзя:
    на стенде кэш свой, и туда мы не ходим.
    """
    key = llm_mod.cache_key("yandexgpt", "извлечение технологий", "система", "документы",
                            3000, 0.0)
    llm_mod.cache_write(key, {"text": REFUSAL, "model": "yandexgpt",
                              "step": "извлечение технологий"})
    assert (cache_dir / f"{key}.json").exists()

    fake = studio('[{"name_en": "optical switching"}]')
    got = модель().complete_json("извлечение технологий", "система", "документы")

    assert got == [{"name_en": "optical switching"}]
    assert len(fake.requests) == 1, "негодная запись обязана была отправить нас в модель"
    assert json.loads((cache_dir / f"{key}.json").read_text())["text"] != REFUSAL


def test_нечитаемый_ответ_уводит_на_запасную_модель_без_лишних_повторов(cache_dir, studio):
    """Та же модель при temperature=0 ответит так же — повторять её бессмысленно.

    Поэтому негодный ответ переводит цепочку на запасную модель сразу, а не
    после трёх одинаковых отказов.
    """
    # Второй ответ достаётся ЗАПАСНОЙ модели: если бы повторялась основная,
    # он ушёл бы ей, и в `fake.models` стояло бы два одинаковых имени.
    fake = studio(REFUSAL, '{"terms_en": ["agentic payments"]}')
    api = LLM(api_key="k", folder="f", model="qwen3.6-35b-a3b", fallback="yandexgpt-5.1")

    got = api.complete_json("извлечение технологий", "система", "документы")

    assert got == {"terms_en": ["agentic payments"]}
    assert fake.models == ["qwen3.6-35b-a3b", "yandexgpt-5.1"], fake.models


def test_если_негодны_все_модели_цепочки_ошибка_называет_текст(cache_dir, studio):
    """Жюри и лог должны видеть, ЧТО именно ответила модель."""
    studio(REFUSAL)
    api = LLM(api_key="k", folder="f", model="qwen3.6-35b-a3b", fallback="yandexgpt-5.1")

    with pytest.raises(ValueError) as e:
        api.complete_json("извлечение технологий", "система", "документы")

    assert "Я не могу обсуждать" in str(e.value)
    assert list(cache_dir.glob("*.json")) == []


def test_обычный_complete_проверку_не_включает(cache_dir, studio):
    """Шаги без JSON (их в сервисе нет, но метод общий) работают как раньше."""
    studio("просто текст")
    assert модель().complete("шаг", "система", "запрос") == "просто текст"
    assert len(list(cache_dir.glob("*.json"))) == 1


# --------------------------------------------------------------------------
# 2. Уборка уже накопленного
# --------------------------------------------------------------------------


def test_уборка_кэша_убирает_только_неразбираемое(cache_dir):
    cache_dir.mkdir(parents=True)
    хорошая = llm_mod.cache_key("yandexgpt", "извлечение технологий", "s", "u1", 10, 0.0)
    плохая = llm_mod.cache_key("yandexgpt", "извлечение технологий", "s", "u2", 10, 0.0)
    чужая = llm_mod.cache_key("yandexgpt", "карточка", "s", "u3", 10, 0.0)
    llm_mod.cache_write(хорошая, {"text": '[{"name_en": "x"}]', "step": "извлечение технологий"})
    llm_mod.cache_write(плохая, {"text": REFUSAL, "step": "извлечение технологий"})
    llm_mod.cache_write(чужая, {"text": REFUSAL, "step": "карточка"})

    убрано = purge_unparsable_cache(step_prefix="извлечение технологий")

    assert убрано == [f"{плохая}.json"]
    assert (cache_dir / f"{хорошая}.json").exists()
    assert (cache_dir / f"{чужая}.json").exists(), "шаг не тот — не наше дело"


def test_уборка_умеет_считать_не_удаляя(cache_dir):
    cache_dir.mkdir(parents=True)
    плохая = llm_mod.cache_key("yandexgpt", "карточка", "s", "u", 10, 0.0)
    llm_mod.cache_write(плохая, {"text": REFUSAL, "step": "карточка"})

    assert purge_unparsable_cache(dry_run=True) == [f"{плохая}.json"]
    assert (cache_dir / f"{плохая}.json").exists()


def test_уборка_не_падает_на_пустом_каталоге(cache_dir):
    assert purge_unparsable_cache() == []


@pytest.mark.parametrize("текст,годен", [
    ('[{"a": 1}]', True),
    ('пояснение {"a": 1} хвост', True),
    ('{"a": 1}', True),          # неразрывный пробел
    (REFUSAL, False),
    ("", False),
    ('{"a": ', False),                # обрыв по лимиту токенов
])
def test_годность_ответа(текст, годен):
    assert is_json_answer(текст) is годен


def test_json_of_снимает_неразрывный_пробел():
    assert json_of('{"a": 1}') == {"a": 1}


# --------------------------------------------------------------------------
# 3. Временный файл кэша — по потоку, а не по процессу
# --------------------------------------------------------------------------


def test_два_потока_на_одном_ключе_не_портят_кэш(cache_dir):
    """Один и тот же ключ пишут два потока одного процесса.

    До правки имя временного файла складывалось из ключа и PID, то есть было
    ОБЩИМ для потоков: второй обрезал файл ровно тогда, когда первый делал
    `replace`, и в кэш попадала половина JSON.
    """
    key = llm_mod.cache_key("yandexgpt", "карточка", "s", "u", 10, 0.0)
    большой = {"text": json.dumps({"описание": "т" * 20000}, ensure_ascii=False),
               "step": "карточка"}
    старт = threading.Barrier(8)
    сбои: list[str] = []

    def писать():
        старт.wait()
        for _ in range(20):
            llm_mod.cache_write(key, большой)
            got = llm_mod.cache_read(key)
            if got is None or got.get("text") != большой["text"]:
                сбои.append("кэш прочитан битым")

    потоки = [threading.Thread(target=писать) for _ in range(8)]
    for t in потоки:
        t.start()
    for t in потоки:
        t.join(timeout=30)

    assert сбои == []
    assert list(cache_dir.glob("*.tmp")) == [], "временные файлы не убраны"


# --------------------------------------------------------------------------
# 4. Русские формулировки: вытеснение вместо очистки
# --------------------------------------------------------------------------


def test_переполнение_не_стирает_формулировки_идущего_запроса(monkeypatch):
    """Прежний `clear()` на пороге уносил фразы соседнего запроса целиком."""
    monkeypatch.setattr(llm_mod, "_ru_forms", {})
    monkeypatch.setattr(llm_mod, "RU_FORMS_MAX", 10)

    llm_mod.remember_ru("agentic payments", "агентные платежи")
    for i in range(9):
        llm_mod.remember_ru(f"phrase {i}", f"фраза {i}")

    # Порог достигнут; ещё одна фраза вытесняет САМУЮ СТАРУЮ, а не всё сразу.
    llm_mod.remember_ru("stablecoin rails", "стейблкоин-рельсы")

    assert llm_mod.ru_form("stablecoin rails") == "стейблкоин-рельсы"
    assert llm_mod.ru_form("phrase 8") == "фраза 8"
    assert len(llm_mod._ru_forms) == 10


def test_обновление_формулировки_делает_её_свежей(monkeypatch):
    monkeypatch.setattr(llm_mod, "_ru_forms", {})
    monkeypatch.setattr(llm_mod, "RU_FORMS_MAX", 3)

    llm_mod.remember_ru("a", "а")
    llm_mod.remember_ru("b", "б")
    llm_mod.remember_ru("a", "а-2")          # обновление
    llm_mod.remember_ru("c", "в")
    llm_mod.remember_ru("d", "г")            # вытеснит «b», а не «a»

    assert llm_mod.ru_form("a") == "а-2"
    assert llm_mod.ru_form("b") == ""


# --------------------------------------------------------------------------
# 5. Кэш классификации: замок и атомарная замена
# --------------------------------------------------------------------------


class ClassifierStudio:
    """Каталог для классификатора: отвечает вердиктом «технология» на всё."""

    def __init__(self, ответ=None, падать: int = 0):
        self.ответ = ответ
        self.падать = падать
        self.запросы: list[list[str]] = []
        self.одновременно = 0
        self.пик = 0
        self._guard = threading.Lock()

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None, timeout=None):
        сообщение = ((json or {}).get("messages") or [{}, {}])[1]
        terms = _json.loads(сообщение.get("text") or сообщение.get("content") or "[]")
        with self._guard:
            self.запросы.append(terms)
            self.одновременно += 1
            self.пик = max(self.пик, self.одновременно)
        try:
            if self.падать > 0:
                with self._guard:
                    self.падать -= 1
                return _Response({}, status=429)
            текст = self.ответ if self.ответ is not None else _json.dumps(
                [{"t": t, "c": "технология"} for t in terms], ensure_ascii=False)
            time.sleep(0.01)          # чтобы параллельность была видна счётчику
            return _Response({"result": {
                "alternatives": [{"message": {"text": текст}}],
                "usage": {"inputTextTokens": "10", "completionTokens": "4"},
                "modelVersion": "yagpt-5.1"}})
        finally:
            with self._guard:
                self.одновременно -= 1



@pytest.fixture
def каталог(monkeypatch):
    def make(**kw) -> ClassifierStudio:
        fake = ClassifierStudio(**kw)
        monkeypatch.setattr(clf_mod.httpx, "Client", fake)
        return fake
    return make


def клф(**kw) -> Classifier:
    return Classifier(api_key="k", folder="f", model="yandexgpt-5.1", **kw)


def test_вердикты_соседнего_запроса_не_затираются(каталог, tmp_path):
    """Два запроса пишут один файл: оплаченные токены выбрасывать нельзя."""
    каталог()
    cache = tmp_path / "classify_cache.json"
    клф().classify("fintech", ["agentic payments"], cache)
    # Соседний запрос дописал свой вердикт, пока наш считал.
    было = json.loads(cache.read_text())
    было["чужой|ключ"] = "технология"
    cache.write_text(json.dumps(было, ensure_ascii=False))

    клф().classify("fintech", ["tokenized deposits"], cache)

    стало = json.loads(cache.read_text())
    assert стало["чужой|ключ"] == "технология", "вердикт соседнего запроса потерян"
    assert len(стало) == 3


def test_битый_файл_кэша_не_роняет_шаг(каталог, tmp_path):
    каталог()
    cache = tmp_path / "classify_cache.json"
    cache.write_text('{"оборван')

    got = клф().classify("fintech", ["agentic payments"], cache)

    assert got["agentic payments"] == "технология"
    assert json.loads(cache.read_text())            # файл заменён целым


def test_частичный_ответ_не_кэширует_пустые_вердикты(каталог, tmp_path):
    """Термин, которого в ответе нет, спросим заново, а не запомним пустым.

    Пустой вердикт означает «фильтр не сработал»: кандидат едет в выдачу без
    проверки. Записанный в кэш, он никогда больше не пересчитается.
    """
    каталог(ответ=json.dumps([{"t": "agentic payments", "c": "технология"}],
                             ensure_ascii=False))
    cache = tmp_path / "classify_cache.json"

    got = клф().classify("fintech", ["agentic payments", "забытый термин"], cache)

    assert got["agentic payments"] == "технология"
    assert got["забытый термин"] == ""            # в этом прогоне вердикта нет
    записи = json.loads(cache.read_text())
    assert len(записи) == 1, "пустой вердикт попал в кэш"


def test_повтор_спасает_пакет_от_одиночного_отказа(каталог, tmp_path):
    """Один 429 не имеет права оставить 25 кандидатов без фильтра."""
    fake = каталог(падать=1)
    c = клф()

    got = c.classify("fintech", ["agentic payments"], tmp_path / "cache.json")

    assert got["agentic payments"] == "технология"
    assert c.failed_batches == 0
    assert c.calls == 2, "первая попытка и повтор"


def test_пакеты_идут_параллельно(каталог, tmp_path, monkeypatch):
    """5–6 пакетов подряд — это секунды ответа жюри на пустом месте."""
    monkeypatch.setattr(clf_mod, "WORKERS", 3)
    fake = каталог()
    термины = [f"term {i}" for i in range(9)]

    клф(batch=3).classify("fintech", термины, tmp_path / "cache.json")

    assert len(fake.запросы) == 3
    assert fake.пик > 1, "пакеты ушли по очереди"


# --------------------------------------------------------------------------
# 6. Провал пакета извлечения считается, а не теряется молча
# --------------------------------------------------------------------------


def test_провал_пакета_извлечения_попадает_в_счётчик(cache_dir, studio):
    """Рекурсия деления останавливается на трёх документах и возвращает [].

    До правки это было полностью молчаливой потерей: пакет из трёх документов
    исчезал, а порядок документов детерминирован — значит, на повторе того же
    запроса выпадут ровно те же три.
    """
    studio(REFUSAL)
    api = модель()
    docs = [{"title": f"doc {i}", "snippet": "текст"} for i in range(3)]

    got = api.extract_technologies("финтех", docs, batch=3, workers=1)

    assert got == []
    assert api.extract_stats == {"пакетов": 1, "не разобрано пакетов": 1,
                                 "документов потеряно": 3}


def test_успешное_извлечение_ничего_не_теряет(cache_dir, studio):
    studio('[{"name_en": "agentic payments", "docs": [1]}]')
    api = модель()
    docs = [{"title": f"doc {i}", "snippet": "текст"} for i in range(4)]

    got = api.extract_technologies("финтех", docs, batch=2, workers=2)

    assert [c["name_en"] for c in got] == ["agentic payments"]
    assert api.extract_stats["документов потеряно"] == 0


def test_деление_пакета_пополам_теряет_только_неразобранное(cache_dir, monkeypatch):
    """Отказ на большом пакете не стоит всех его документов — и потеря названа.

    Модель отказывается ровно на тех документах, где упомянут восьмой: пакет
    делится, первая половина разбирается, а неразобранными остаются только
    документы 7–8. Раньше и эта пара исчезала бесследно.
    """
    class Половинчатый(Studio):
        def post(self, url, json=None, headers=None, timeout=None):
            сообщение = ((json or {}).get("messages") or [{}, {}])[1]
            запрос = сообщение.get("text") or сообщение.get("content") or ""
            self.requests.append({"url": url, "payload": json})
            плохой = "8. [" in запрос          # документ номер восемь в пакете
            return _Response({"result": {
                "alternatives": [{"message": {
                    "text": REFUSAL if плохой else '[{"name_en": "x", "docs": [1]}]'}}],
                "usage": {"inputTextTokens": "1", "completionTokens": "1"},
                "modelVersion": "v"}})

    fake = Половинчатый()
    monkeypatch.setattr(llm_mod.httpx, "Client", fake)
    api = модель()
    docs = [{"title": f"doc {i}", "snippet": "текст"} for i in range(8)]

    got = api.extract_technologies("финтех", docs, batch=8, workers=1)

    assert [c["name_en"] for c in got] == ["x"], "первая половина обязана была разобраться"
    assert api.extract_stats == {"пакетов": 1, "не разобрано пакетов": 1,
                                 "документов потеряно": 2}
