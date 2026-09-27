"""Модели по шагам, второй транспорт и переход на запасную модель.

Сеть не нужна: `httpx.Client` подменён заглушкой, которая различает два
эндпоинта Yandex AI Studio и отвечает в их форматах. Проверяется то, на чём
держится требование ТЗ «раскрывать выбор модели в каждом ответе» и
повторяемость демо: какая модель работает на каком шаге, что ответ
OpenAI-совместимого эндпоинта разобран правильно, что блок рассуждений не
попадает в карточку, что ключ кэша различает модели и шаги и что отказ одной
модели не роняет запрос.
"""

from __future__ import annotations

import json

import pytest

from ws import llm as llm_mod
from ws.llm import (ENDPOINT, ENDPOINT_OPENAI, LLM, MODELS, ROLE_CARD, ROLE_CLASSIFY,
                    ROLE_EXTRACT, ROLE_HYP, ROLE_PARSE, ROLE_TERMS, TRANSPORT_OPENAI, TRANSPORT_YANDEX,
                    cache_key, display_name, model_id, read_answer, step_role,
                    strip_thinking, transport_of)

MODEL_ENV = ("WS_LLM_MODEL", "WS_LLM_MODEL_PARSE", "WS_LLM_MODEL_TERMS", "WS_LLM_MODEL_EXTRACT",
             "WS_LLM_MODEL_CLASSIFY", "WS_LLM_MODEL_CARD", "WS_LLM_MODEL_HYP",
             "WS_LLM_FALLBACK", "YC_MODEL")


class _Response:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class FakeStudio:
    """Заглушка обоих эндпоинтов Yandex AI Studio.

    Ответ на старом эндпоинте — формата `result.alternatives[0].message.text`,
    на новом — формата OpenAI `choices[0].message.content`. `fail` перечисляет
    идентификаторы моделей, которые «недоступны»: так проверяется переход на
    запасную модель.
    """

    def __init__(self, text: str = '{"ok": 1}'):
        self.text = text
        self.requests: list[dict] = []
        self.fail: set[str] = set()
        self.reasoning: str = ""

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def models(self) -> list[str]:
        """Идентификаторы моделей в порядке запросов — без каталога в URI."""
        out = []
        for r in self.requests:
            uri = r["payload"].get("modelUri") or r["payload"].get("model") or ""
            out.append(uri.rsplit("/", 2)[-2] if uri.count("/") >= 2 else uri)
        return out

    def post(self, url, json=None, headers=None):
        self.requests.append({"url": url, "payload": json, "headers": headers})
        uri = json.get("modelUri") or json.get("model") or ""
        mid = uri.rsplit("/", 2)[-2] if uri.count("/") >= 2 else uri
        if mid in self.fail:
            return _Response({"error": {"message": "Model is not available"}}, status=400)
        if url == ENDPOINT:
            return _Response({"result": {
                "alternatives": [{"message": {"text": self.text}}],
                "usage": {"inputTextTokens": "11", "completionTokens": "5"},
                "modelVersion": "23.10.2025",
            }})
        message = {"role": "assistant", "content": self.text}
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        return _Response({
            "id": "chatcmpl-1", "object": "chat.completion", "model": uri,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 7, "total_tokens": 38},
        })


@pytest.fixture
def studio(monkeypatch, tmp_path):
    fake = FakeStudio()
    monkeypatch.setattr(llm_mod.httpx, "Client", fake)
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path / "llm_cache")
    monkeypatch.setattr(llm_mod, "RETRY_SLEEP_S", 0.0)   # тесты не ждут сеть
    monkeypatch.delenv("WS_LLM_CACHE", raising=False)
    for var in MODEL_ENV:
        monkeypatch.delenv(var, raising=False)
    return fake


@pytest.fixture
def api(studio):
    return LLM(api_key="k", folder="test-folder")


# --------------------------------------------------------------------------
# 1. Модель на каждом шаге
# --------------------------------------------------------------------------


def test_default_models_by_step(api):
    """Все умолчания; гипотезы заменены ради совместимости без живого A/B."""
    assert api.model_for("разбор запроса") == "yandexgpt-5.1"
    assert api.model_for("поисковые термины") == "qwen3.6-35b-a3b"
    assert api.model_for("извлечение технологий") == "qwen3.6-35b-a3b"
    assert api.model_for("классификация кандидатов") == "yandexgpt-5.1"
    assert api.model_for("карточка") == "qwen3.6-35b-a3b"
    assert api.model_for("гипотезы аналитика") == "qwen3.6-35b-a3b"
    assert api.fallback == "yandexgpt-5.1"
    # Шаг классификации забирает stage2 через llm.model для ws.classifier.
    assert api.model == "yandexgpt-5.1"
    # Шаг без своей роли (перевод названий этапа 1) идёт на базовой модели.
    assert api.model_for("перевод названий") == "yandexgpt-5.1"


def test_step_role_covers_repeat_calls():
    """Повторный вызов карточки — та же роль, значит та же модель."""
    assert step_role("карточка (повтор)") == ROLE_CARD
    assert step_role("извлечение технологий") == ROLE_EXTRACT
    assert step_role("разбор запроса") == ROLE_PARSE
    assert step_role("поисковые термины") == ROLE_TERMS
    assert step_role("фильтр «технология или нет»") == ROLE_CLASSIFY
    assert step_role("гипотезы аналитика") == ROLE_HYP
    assert step_role("перевод названий") == ""


def test_one_variable_returns_everything_to_yandexgpt(studio, monkeypatch):
    """`WS_LLM_MODEL` — один рычаг: все шаги обратно на YandexGPT."""
    monkeypatch.setenv("WS_LLM_MODEL", "yandexgpt-5.1")
    llm = LLM(api_key="k", folder="f")
    assert {llm.model_for(s) for s in (*llm_mod.ROLES, "перевод названий")} == {"yandexgpt-5.1"}
    assert llm.model == "yandexgpt-5.1"


@pytest.mark.parametrize("role", llm_mod.ROLES)
def test_per_step_variable_wins_over_common(studio, monkeypatch, role):
    """Override каждой роли, включая прежнюю модель гипотез, сильнее общей."""
    monkeypatch.setenv("WS_LLM_MODEL", "yandexgpt-5.1")
    monkeypatch.setenv(llm_mod.ROLE_ENV[role], " qwen3-235b-a22b-fp8 ")
    llm = LLM(api_key="k", folder="f")
    assert llm.model_for(role) == "qwen3-235b-a22b-fp8"
    assert {llm.model_for(r) for r in llm_mod.ROLES if r != role} == {"yandexgpt-5.1"}


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_model_overrides_use_defaults(studio, monkeypatch, value):
    """Пустые переменные окружения сохраняют defaults всех ролей и fallback."""
    for var in MODEL_ENV:
        monkeypatch.setenv(var, value)
    llm = LLM(api_key="k", folder="f")
    assert llm.step_models == llm_mod.ROLE_DEFAULTS
    assert llm.model == llm.fallback == "yandexgpt-5.1"


def test_explicit_model_pins_all_steps(studio, monkeypatch):
    """Модель, переданная в конструктор, закрепляется за всеми шагами."""
    for var in MODEL_ENV:
        monkeypatch.setenv(var, "qwen3-235b-a22b-fp8")
    llm = LLM(api_key="k", folder="f", model="yandexgpt")
    assert {llm.model_for(s) for s in (*llm_mod.ROLES, "перевод названий")} == {"yandexgpt"}
    assert llm.fallback == "yandexgpt"


def test_classification_accepts_an_openai_only_model(studio, monkeypatch):
    """На шаг классификации можно поставить любую модель каталога.

    До 20.09.2026 `base_model()` молча откатывал сюда `yandexgpt-5.1`:
    `ws.classifier` умел только старый эндпоинт. Теперь он ходит по обоим,
    и модель этого шага выбирается замером, а не транспортом. Если откат
    вернётся, замер снова станет невозможен — этот тест его ловит.
    """
    monkeypatch.setenv("WS_LLM_MODEL", "qwen3.6-35b-a3b")
    llm = LLM(api_key="k", folder="f")
    assert llm.model == "qwen3.6-35b-a3b"                  # то, что получит Classifier
    assert llm.model_for("извлечение технологий") == "qwen3.6-35b-a3b"

    # Точечная переменная шага сильнее общей и тоже не ограничена семейством.
    monkeypatch.setenv("WS_LLM_MODEL_CLASSIFY", "qwen3-235b-a22b-fp8")
    assert LLM(api_key="k", folder="f").model == "qwen3-235b-a22b-fp8"


def test_yc_model_still_sets_base_model(studio, monkeypatch):
    """Старая переменная `YC_MODEL` продолжает задавать базовую модель."""
    monkeypatch.setenv("YC_MODEL", "yandexgpt")
    llm = LLM(api_key="k", folder="f")
    assert llm.model == "yandexgpt" and llm.model_for("перевод названий") == "yandexgpt"
    # Шаги со своей моделью её не наследуют.
    assert llm.step_models == llm_mod.ROLE_DEFAULTS


# --------------------------------------------------------------------------
# 2. Выбор транспорта
# --------------------------------------------------------------------------


def test_transport_by_model_id():
    assert transport_of("yandexgpt") == TRANSPORT_YANDEX
    assert transport_of("yandexgpt-5.1") == TRANSPORT_YANDEX
    assert transport_of("qwen3.6-35b-a3b") == TRANSPORT_OPENAI
    assert transport_of("qwen3-235b-a22b-fp8") == TRANSPORT_OPENAI
    # Незнакомая модель: семейство YandexGPT — старый транспорт, остальное — новый.
    assert transport_of("yandexgpt-9") == TRANSPORT_YANDEX
    assert transport_of("совсем-новая-модель") == TRANSPORT_OPENAI


def test_transport_prefix_overrides_and_is_stripped():
    """Префикс `openai:`/`yandex:` задаёт транспорт явно и в URI не попадает."""
    assert transport_of("openai:yandexgpt-5.1") == TRANSPORT_OPENAI
    assert transport_of("yandex:qwen3.6-35b-a3b") == TRANSPORT_YANDEX
    assert model_id("openai:yandexgpt-5.1") == "yandexgpt-5.1"
    assert model_id("qwen3.6-35b-a3b") == "qwen3.6-35b-a3b"


def test_request_goes_to_the_right_endpoint(api, studio):
    """Разбор запроса — на старый эндпоинт, извлечение — на OpenAI-совместимый."""
    api.complete("разбор запроса", "система", "финтех")
    api.complete("извлечение технологий", "система", "документы")

    old, new = studio.requests
    assert old["url"] == ENDPOINT
    assert old["payload"]["modelUri"] == "gpt://test-folder/yandexgpt-5.1/latest"
    assert old["payload"]["messages"][0] == {"role": "system", "text": "система"}
    assert old["payload"]["completionOptions"] == {"temperature": 0.0, "maxTokens": 3000}

    assert new["url"] == ENDPOINT_OPENAI
    assert new["payload"]["model"] == "gpt://test-folder/qwen3.6-35b-a3b/latest"
    assert new["payload"]["messages"] == [{"role": "system", "content": "система"},
                                          {"role": "user", "content": "документы"}]
    assert new["payload"]["max_tokens"] == 3000 and new["payload"]["temperature"] == 0.0
    # Без этого Qwen кладёт ответ в reasoning_content и упирается в лимит токенов.
    assert new["payload"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_yandex_payload_has_no_openai_fields(api, studio):
    """Старый транспорт не получает полей OpenAI и наоборот."""
    api.complete("разбор запроса", "система", "финтех")
    payload = studio.requests[0]["payload"]
    assert "max_tokens" not in payload and "chat_template_kwargs" not in payload


# --------------------------------------------------------------------------
# 3. Разбор ответа OpenAI-формата и обрезка рассуждений
# --------------------------------------------------------------------------


def test_read_answer_openai_format():
    """Поля usage и content у OpenAI-ответа называются иначе — берём правильные."""
    data = {"model": "gpt://каталог/qwen3.6-35b-a3b/latest",
            "choices": [{"message": {"role": "assistant", "content": '{"ok": 1}'},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 34, "total_tokens": 154}}
    text, tin, tout, version = read_answer(TRANSPORT_OPENAI, data)
    assert text == '{"ok": 1}' and (tin, tout) == (120, 34)
    # Идентификатор каталога в ответ API попадать не должен.
    assert version == "" and "каталог" not in version


def test_read_answer_yandex_format_unchanged():
    data = {"result": {"alternatives": [{"message": {"text": "ответ"}}],
                       "usage": {"inputTextTokens": "11", "completionTokens": "5"},
                       "modelVersion": "23.10.2025"}}
    assert read_answer(TRANSPORT_YANDEX, data) == ("ответ", 11, 5, "23.10.2025")


def test_strip_thinking_cuts_reasoning_block():
    assert strip_thinking('<think>Подумаю…</think>\n{"ok": 1}') == '{"ok": 1}'
    assert strip_thinking('<think>a</think>{"x":1}<think>b</think>') == '{"x":1}'
    # Незакрытый тег — ответ обрезан по лимиту, полезной части в нём нет.
    assert strip_thinking('{"ok": 1}\n<think>рассуждаю и не закон') == '{"ok": 1}'
    assert strip_thinking("обычный текст") == "обычный текст"


def test_reasoning_is_cut_before_json_parsing(api, studio):
    """Рассуждения в тексте не должны попасть ни в карточку, ни в JSON-разбор."""
    studio.text = '<think>Сначала посмотрю документы…</think>\n[{"name_en": "agentic payments"}]'
    data = api.complete_json("извлечение технологий", "система", "документы")
    assert data == [{"name_en": "agentic payments"}]


def test_only_reasoning_is_an_error_not_an_empty_card(studio):
    """content пуст, рассуждения есть — это обрыв по лимиту, а не ответ."""
    data = {"choices": [{"message": {"content": None, "reasoning_content": "Думаю…"}}],
            "usage": {}}
    with pytest.raises(ValueError, match="рассужден"):
        read_answer(TRANSPORT_OPENAI, data)


# --------------------------------------------------------------------------
# 4. Ключ кэша: модель и шаг
# --------------------------------------------------------------------------


def test_cache_key_depends_on_model_and_step():
    args = ("система", "запрос", 3000, 0.0)
    base = cache_key("qwen3.6-35b-a3b", "извлечение технологий", *args)
    assert base != cache_key("qwen3-235b-a22b-fp8", "извлечение технологий", *args)
    assert base != cache_key("qwen3.6-35b-a3b", "карточка", *args)
    assert base == cache_key("qwen3.6-35b-a3b", "извлечение технологий", *args)
    # Тот же идентификатор с явным префиксом транспорта — тот же ключ.
    assert base == cache_key("openai:qwen3.6-35b-a3b", "извлечение технологий", *args)


def test_same_prompt_on_two_steps_does_not_share_cache(api, studio):
    """Один текст на разных шагах идёт в разные модели — и в разные ячейки кэша."""
    api.complete("разбор запроса", "система", "один и тот же текст")
    api.complete("извлечение технологий", "система", "один и тот же текст")
    assert len(studio.requests) == 2
    assert studio.models == ["yandexgpt-5.1", "qwen3.6-35b-a3b"]


def test_cached_run_repeats_the_answer_and_the_model(api, studio):
    """Повторный прогон из кэша даёт тот же текст и ту же модель в логе."""
    studio.text = '{"name_en": "agentic payments"}'
    first = api.complete("карточка", "система", "документы")
    assert studio.models == ["qwen3.6-35b-a3b"]

    second = LLM(api_key="k", folder="test-folder")
    assert second.complete("карточка", "система", "документы") == first
    assert len(studio.requests) == 1, "второй прогон обязан обслуживаться кэшем"
    assert second.calls[0].step == "карточка (кэш)"
    assert second.calls[0].model == "Qwen3.6-35B-A3B"
    assert (second.calls[0].tokens_in, second.calls[0].tokens_out) == (0, 0)


def test_cache_of_another_model_is_not_reused(api, studio, monkeypatch):
    """Сменили модель шага — ответ старой модели из кэша не берётся."""
    api.complete("карточка", "система", "документы")
    monkeypatch.setenv("WS_LLM_MODEL_CARD", "yandexgpt-5.1")
    LLM(api_key="k", folder="test-folder").complete("карточка", "система", "документы")
    assert studio.models == ["qwen3.6-35b-a3b", "yandexgpt-5.1"]


# --------------------------------------------------------------------------
# 5. Запасная модель
# --------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["извлечение технологий", ROLE_HYP])
def test_falls_back_to_spare_model(api, studio, caplog, step):
    """Основная модель шага недоступна — запрос доживает на запасной."""
    studio.fail = {"qwen3.6-35b-a3b"}
    with caplog.at_level("WARNING"):
        text = api.complete(step, "система", "документы")

    assert text == studio.text
    # Все попытки на основной модели, затем запасная. Число попыток берём из
    # модуля: с 21.09.2026 их две, а не три (`RETRIES`, ограничение худшего
    # случая по времени), и тест не должен помнить старое число.
    assert studio.models == ["qwen3.6-35b-a3b"] * llm_mod.RETRIES + ["yandexgpt-5.1"]
    assert studio.requests[-1]["url"] == ENDPOINT
    assert api.calls[-1].model.startswith("YandexGPT 5.1 Pro"), "в model_log — та модель, что ответила"
    assert api.calls[-1].step == step
    assert "запасную" in caplog.text


def test_fallback_answer_does_not_poison_the_cache_of_the_main_model(api, studio):
    """Ответ запасной модели лежит под своим ключом: основную он не закрывает."""
    studio.fail = {"qwen3.6-35b-a3b"}
    api.complete("извлечение технологий", "система", "документы")
    studio.fail = set()
    studio.requests.clear()

    LLM(api_key="k", folder="test-folder").complete("извлечение технологий", "система", "документы")
    assert studio.models == ["qwen3.6-35b-a3b"], "основная модель снова в работе"


def test_all_models_down_raises_with_step_name(api, studio):
    studio.fail = {"qwen3.6-35b-a3b", "yandexgpt-5.1"}
    with pytest.raises(RuntimeError, match="извлечение технологий"):
        api.complete("извлечение технологий", "система", "документы")


def test_pinned_model_never_silently_switches(studio):
    """Замер одной модели не должен подменяться другой: закреплённая — без запасной."""
    studio.fail = {"qwen3.6-35b-a3b"}
    llm = LLM(api_key="k", folder="f", model="qwen3.6-35b-a3b")
    with pytest.raises(RuntimeError):
        llm.complete("извлечение технологий", "система", "документы")
    assert set(studio.models) == {"qwen3.6-35b-a3b"}


@pytest.mark.parametrize("step", ["извлечение технологий", ROLE_HYP])
def test_spare_model_is_configurable(studio, monkeypatch, step):
    monkeypatch.setenv("WS_LLM_FALLBACK", "yandexgpt")
    studio.fail = {"qwen3.6-35b-a3b"}
    llm = LLM(api_key="k", folder="f")
    llm.complete(step, "система", "документы")
    assert studio.models[-1] == "yandexgpt"


# --------------------------------------------------------------------------
# 6. Лог модели: шаг и модель на каждый вызов
# --------------------------------------------------------------------------


def test_model_log_names_the_model_of_every_step(api, studio):
    """ТЗ требует раскрывать выбор модели: у каждой строки лога свой шаг и своя модель."""
    api.complete("разбор запроса", "система", "финтех")
    api.complete("извлечение технологий", "система", "документы")
    api.complete("карточка", "система", "документы")

    assert [(c.step, c.model) for c in api.calls] == [
        ("разбор запроса", "YandexGPT 5.1 Pro 23.10.2025"),
        ("извлечение технологий", "Qwen3.6-35B-A3B"),
        ("карточка", "Qwen3.6-35B-A3B"),
    ]
    assert [c.tokens_in for c in api.calls] == [11, 31, 31]
    assert [c.tokens_out for c in api.calls] == [5, 7, 7]


def test_display_name_has_no_raw_identifiers():
    """Сырой идентификатор в интерфейс не попадает ни у одной модели каталога."""
    for mid, card in MODELS.items():
        assert display_name(mid) == card["name"]
    assert display_name("yandexgpt", "23.10.2025") == "YandexGPT Pro 23.10.2025"
    # Незнакомая модель показывается как есть — лучше идентификатор, чем пусто.
    assert display_name("новая-модель") == "новая-модель"


def test_model_plan_lists_step_and_model(api):
    """План «шаг → модель» читается человеком: его показываем жюри."""
    assert dict(api.model_plan()) == {
        ROLE_PARSE: "YandexGPT 5.1 Pro",
        ROLE_TERMS: "Qwen3.6-35B-A3B",
        ROLE_EXTRACT: "Qwen3.6-35B-A3B",
        ROLE_CLASSIFY: "YandexGPT 5.1 Pro",
        ROLE_CARD: "Qwen3.6-35B-A3B",
        ROLE_HYP: "Qwen3.6-35B-A3B",
    }


def test_version_of_openai_model_does_not_leak_folder(api, studio):
    """В логе не должно быть идентификатора каталога из URI ответа."""
    api.complete("карточка", "система", "документы")
    assert "test-folder" not in api.calls[0].model
    assert api.calls[0].model == "Qwen3.6-35B-A3B"


def test_write_card_uses_card_model(api, studio):
    """Карточка целиком идёт на модель шага «карточка» — и основной вызов, и повтор.

    Ответ-заглушка проверку текста не проходит (утверждения без ссылок), поэтому
    здесь же видно, что повтор не уезжает на другую модель и не меняет транспорт.
    """
    studio.text = json.dumps({"description": "о", "advantage": "п", "case": "к",
                              "explanation": "э", "reports_assessment": "",
                              "sources_ru": ["резюме"]}, ensure_ascii=False)
    card = api.write_card("agentic payments", "агентские платежи",
                          [{"title": "t", "snippet": "s", "source_name": "Google News"}], "факты")
    assert card["description"] == "о" and card["sources_ru"] == ["резюме"]
    assert studio.models == ["qwen3.6-35b-a3b"] * 2
    assert {r["url"] for r in studio.requests} == {ENDPOINT_OPENAI}
    assert [c.step for c in api.calls] == ["карточка", "карточка (повтор)"]
