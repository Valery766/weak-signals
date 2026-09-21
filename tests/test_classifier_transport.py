"""Шаг «технология или нет»: оба транспорта каталога, кэш и деградация.

Сеть не нужна: `httpx.Client` подменён заглушкой, которая различает старый
эндпоинт Yandex AI Studio и OpenAI-совместимый и отвечает в их форматах.

Что здесь защищено. (1) Шаг классификации работал только по старому
эндпоинту, и из-за этого базовая модель сервиса была заперта на YandexGPT;
теперь модель шага выбирается замером, а не транспортом, и обе дороги должны
оставаться рабочими. (2) Вердикты лежат в дисковом кэше — в его ключ обязана
входить модель, иначе после смены модели вернулись бы чужие вердикты, а
сравнение моделей сравнивало бы кэш сам с собой. (3) Отказ пакета не роняет
запрос, но и не становится данными: пустой вердикт пропускает кандидата
дальше, а в кэш не пишется.
"""

from __future__ import annotations

import json

import pytest

from ws import classifier as clf_mod
from ws.classifier import (ENDPOINT, ENDPOINT_OPENAI, MAX_TOKENS, Classifier, GENERIC,
                           OFFTOPIC, TECH)

TERMS = ["agentic payments", "edge computing", "systematic review"]
ANSWER = [{"t": "agentic payments", "c": TECH},
          {"t": "edge computing", "c": GENERIC},
          {"t": "systematic review", "c": "метод_исследования"}]


class _Response:
    def __init__(self, payload: dict, status: int = 200):
        self._payload, self.status_code = payload, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class FakeStudio:
    """Заглушка обоих эндпоинтов каталога.

    `text` — что отвечает модель, `fail` — сколько первых пакетов «падают»
    (так проверяется деградация), `reasoning` — блок рассуждений Qwen.
    """

    def __init__(self, text: str | None = None):
        self.text = json.dumps(ANSWER, ensure_ascii=False) if text is None else text
        self.requests: list[dict] = []
        self.fail = 0
        self.reasoning = ""

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None, timeout=None):
        self.requests.append({"url": url, "payload": json, "timeout": timeout,
                              "headers": headers})
        if self.fail > 0:
            self.fail -= 1
            return _Response({"error": {"message": "429 Too Many Requests"}}, status=429)
        if url == ENDPOINT:
            return _Response({"result": {
                "alternatives": [{"message": {"text": self.text}}],
                "usage": {"inputTextTokens": "40", "completionTokens": "12"},
                "modelVersion": "yagpt-5.1-2025-08"}})
        message = {"role": "assistant", "content": self.text}
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        return _Response({"choices": [{"message": message, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 55, "completion_tokens": 9}})


@pytest.fixture
def studio(monkeypatch):
    fake = FakeStudio()
    monkeypatch.setattr(clf_mod.httpx, "Client", fake)
    return fake


def run(model: str, tmp_path, terms=TERMS, **kw) -> tuple[Classifier, dict[str, str]]:
    c = Classifier(api_key="k", folder="test-folder", model=model, **kw)
    got = c.classify("fintech", terms, tmp_path / "classify_cache.json",
                     topic_ru="финтех", search_terms=["agentic payments"])
    return c, got


# --------------------------------------------------------------------------
# 1. Два транспорта
# --------------------------------------------------------------------------


def test_yandexgpt_goes_to_the_old_endpoint(studio, tmp_path):
    c, got = run("yandexgpt-5.1", tmp_path)
    req = studio.requests[0]
    assert req["url"] == ENDPOINT
    assert req["payload"]["modelUri"] == "gpt://test-folder/yandexgpt-5.1/latest"
    assert req["payload"]["completionOptions"] == {"temperature": 0, "maxTokens": MAX_TOKENS}
    assert req["payload"]["messages"][1] == {"role": "user",
                                             "text": json.dumps(TERMS, ensure_ascii=False)}
    # Полей OpenAI-формата на старом транспорте быть не должно.
    assert "max_tokens" not in req["payload"] and "chat_template_kwargs" not in req["payload"]
    assert got["agentic payments"] == TECH and got["edge computing"] == GENERIC
    assert c.version == "yagpt-5.1-2025-08"


def test_qwen_goes_to_the_openai_endpoint(studio, tmp_path):
    """Раньше здесь был HTTP 400 «use HTTP OpenAI API instead» — и шаг молча пустел."""
    c, got = run("qwen3.6-35b-a3b", tmp_path)
    req = studio.requests[0]
    assert req["url"] == ENDPOINT_OPENAI
    assert req["payload"]["model"] == "gpt://test-folder/qwen3.6-35b-a3b/latest"
    assert req["payload"]["max_tokens"] == MAX_TOKENS and req["payload"]["temperature"] == 0
    assert req["payload"]["messages"][0]["content"].startswith("Ты эксперт")
    # Без выключенных рассуждений Qwen кладёт ответ в reasoning_content,
    # content остаётся пустым, и ни один кандидат не был бы отфильтрован.
    assert req["payload"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert got["agentic payments"] == TECH
    # Версию OpenAI-совместимый эндпоинт не сообщает — выдумывать её нельзя.
    assert c.version == ""


def test_transport_prefix_is_honoured_and_stripped(studio, tmp_path):
    """`openai:<модель>` уводит на новый эндпоинт, а в URI префикс не попадает."""
    run("openai:yandexgpt-5.1", tmp_path)
    req = studio.requests[0]
    assert req["url"] == ENDPOINT_OPENAI
    assert req["payload"]["model"] == "gpt://test-folder/yandexgpt-5.1/latest"


def test_tokens_are_counted_on_both_transports(studio, tmp_path):
    """Расход модели попадает в `model_log`, значит считать надо на обоих транспортах."""
    old, _ = run("yandexgpt-5.1", tmp_path)
    new, _ = run("qwen3.6-35b-a3b", tmp_path)
    assert old.tokens == 52 and new.tokens == 64
    assert old.calls == 1 and new.calls == 1


def test_reasoning_block_does_not_break_the_verdicts(studio, tmp_path):
    """Рассуждения Qwen в тексте ответа обязаны срезаться до разбора JSON."""
    studio.text = "<think>Подумаю…</think>\n" + json.dumps(ANSWER, ensure_ascii=False)
    _, got = run("qwen3.6-35b-a3b", tmp_path)
    assert got["edge computing"] == GENERIC


def test_timeout_is_passed_to_the_request(studio, tmp_path):
    """Крупные модели отвечают дольше: таймаут пакета должен быть настраиваемым."""
    run("qwen3-235b-a22b-fp8", tmp_path, timeout=120)
    assert studio.requests[0]["timeout"] == 120


# --------------------------------------------------------------------------
# 2. Кэш вердиктов
# --------------------------------------------------------------------------


def test_cache_key_separates_models(studio, tmp_path):
    """Вердикты одной модели не выдаются за вердикты другой.

    Без модели в ключе замер «какую модель ставить на классификацию» читал бы
    из кэша ответы предыдущей — и сравнивал бы кэш сам с собой.
    """
    run("yandexgpt-5.1", tmp_path)
    studio.text = json.dumps([{"t": t, "c": OFFTOPIC} for t in TERMS], ensure_ascii=False)
    _, got = run("qwen3.6-35b-a3b", tmp_path)
    assert len(studio.requests) == 2, "вторая модель обязана спросить заново"
    # Вердикт читаем по термину, которого не касается правило относимости:
    # «agentic payments» стоит в списке подобластей запроса, и «не по
    # направлению» на нём снимается (см. test_classifier_relevance.py) —
    # это про правило, а не про кэш, который проверяется здесь.
    assert got["systematic review"] == OFFTOPIC

    # А та же модель второй раз в сеть не идёт.
    studio.text = "[]"
    _, again = run("yandexgpt-5.1", tmp_path)
    assert len(studio.requests) == 2 and again["agentic payments"] == TECH


def test_cache_key_separates_transport_prefix_from_nothing(studio, tmp_path):
    """`openai:qwen…` и `qwen…` — одна модель, значит одна ячейка кэша."""
    run("qwen3.6-35b-a3b", tmp_path)
    run("openai:qwen3.6-35b-a3b", tmp_path)
    assert len(studio.requests) == 1


# --------------------------------------------------------------------------
# 3. Деградация: отказ пакета
# --------------------------------------------------------------------------


def test_failed_batch_does_not_break_the_query(studio, tmp_path):
    """429 на пакете — не исключение наружу: кандидаты едут дальше без вердикта.

    Пустой вердикт `ws.stage2` трактует как «оставить кандидата»: лучше лишний
    кандидат под остальными правилами, чем пустая выдача.

    Падают ВСЕ попытки: с 21.09.2026 у пакета есть повторы (`RETRIES`), и
    одиночный 429 больше не оставляет кандидатов без фильтра — деградация
    наступает только тогда, когда не ответила ни одна попытка.
    """
    studio.fail = clf_mod.RETRIES
    said: list[str] = []
    c = Classifier(api_key="k", folder="f", model="yandexgpt-5.1")
    got = c.classify("fintech", TERMS, tmp_path / "cache.json", progress=said.append)
    assert got == {t: "" for t in TERMS}
    assert c.failed_batches == 1
    assert any("ошибка пакета" in s for s in said)


def test_failed_batch_is_not_cached(studio, tmp_path):
    """Отказ не становится данными: следующий прогон спрашивает заново.

    Раньше пустой вердикт упавшего пакета попадал в кэш навсегда, и эти
    кандидаты больше никогда не проходили фильтр «технология или нет».
    """
    cache = tmp_path / "cache.json"
    studio.fail = clf_mod.RETRIES
    first = Classifier(api_key="k", folder="f", model="yandexgpt-5.1")
    assert first.classify("fintech", TERMS, cache) == {t: "" for t in TERMS}
    # Кэшировать нечего, поэтому файл и не создаётся (раньше на его месте
    # оказывался пустой словарь): «нет записи» — то же самое, что «нет
    # вердикта», и следующий прогон спросит модель заново.
    assert not cache.exists() or json.loads(cache.read_text()) == {}

    second = Classifier(api_key="k", folder="f", model="yandexgpt-5.1")
    got = second.classify("fintech", TERMS, cache)
    assert got["agentic payments"] == TECH and second.failed_batches == 0


def test_batches_are_split_by_size(studio, tmp_path):
    """Пакетность прежняя: термины уходят порциями по `batch`."""
    terms = [f"term {i}" for i in range(7)]
    studio.text = "[]"
    c, _ = run("yandexgpt-5.1", tmp_path, terms=terms, batch=3)
    assert c.calls == 3
    sizes = [len(json.loads(r["payload"]["messages"][1]["text"])) for r in studio.requests]
    # Порядок пакетов не проверяем: с 21.09.2026 они уходят параллельно
    # (`WORKERS`), и кто придёт первым — дело планировщика. На результат это
    # не влияет: вердикты складываются по терминам, а не по порядку пакетов.
    assert sorted(sizes) == [1, 3, 3]


def test_without_keys_nothing_goes_to_the_network(tmp_path, monkeypatch):
    """Нет ключей — нет вызовов: сервис обязан подниматься и без модели."""
    # Пустая строка в конструкторе означает «взять из окружения», поэтому
    # ключи снимаем явно: иначе тест зависит от того, что оставил соседний.
    for var in ("YC_API_KEY", "YC_FOLDER_ID"):
        monkeypatch.delenv(var, raising=False)
    c = Classifier(api_key="", folder="", model="qwen3.6-35b-a3b")
    assert not c.available
    assert c.classify("fintech", TERMS, tmp_path / "cache.json") == {t: "" for t in TERMS}
