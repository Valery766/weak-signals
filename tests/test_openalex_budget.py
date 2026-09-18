"""Кончился бюджет OpenAlex — источник недоступен, и это видно.

17.09.2026 клиент при `429 Insufficient budget` переходил в анонимный пул.
С сентября 2026 пул отвечает тем же 429, то есть откат только маскировал
отказ: запрос «успешно» возвращал пустой ряд, и в признаки молча уходили нули,
а вместе с ними обнулялись публикации OpenAlex и препринты arXiv (ряд arXiv
идёт через индекс OpenAlex) — два самых сильных положительных предиктора.
Теперь отказ честный: `OpenAlexUnavailable`, предупреждение в лог, следующие
запросы не идут в сеть вовсе, нули в кэш не пишутся.

Тесты сети не требуют: `httpx` подменён (conftest.no_network), а ответы
сервера задаёт заглушка.
"""

import logging

import httpx
import pytest

from ws import openalex
from ws.sources.openalex_src import OpenAlexSource

YEARS = [2025, 2026]


class _Resp:
    def __init__(self, status, headers, payload=None, text=""):
        self.status_code = status
        self.headers = headers
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        raise httpx.HTTPStatusError("err", request=None, response=None)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(openalex, "ANON_PAUSE_S", 0)
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    return openalex.OpenAlex(api_key="secret", mailto="t@example.com")


def test_no_budget_is_a_refusal_not_a_switch_to_anonymous_pool(client, monkeypatch, caplog):
    """Отката в анонимный пул нет: ключ остаётся, вызывающий получает отказ."""
    seen = []

    def fake_get(url, params=None):
        seen.append(params.get("api_key"))
        return _Resp(429, {"x-ratelimit-remaining-usd": "0",
                           "x-ratelimit-prepaid-remaining-usd": "0",
                           "x-ratelimit-reset": "3600"})

    monkeypatch.setattr(client.client, "get", fake_get)
    with caplog.at_level(logging.WARNING, logger="ws.openalex"):
        with pytest.raises(openalex.OpenAlexUnavailable) as exc:
            client._get("/works", {"per_page": 1})

    assert seen == ["secret"], "второго запроса без ключа быть не должно"
    assert client.api_key == "secret"
    assert "Insufficient budget" in str(exc.value) and "не ответил" in str(exc.value)
    assert client.unavailable and "429" in client.unavailable
    assert any("OpenAlex недоступен" in r.getMessage() for r in caplog.records)


def test_refusal_without_headers_is_read_from_the_body(monkeypatch):
    """Анонимный пул заголовков может не дать — «Insufficient budget» видно в теле."""
    monkeypatch.setattr(openalex, "ANON_PAUSE_S", 0)
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    # Ключи снимает conftest, но соседний тест мог подгрузить .env разработчика
    # (scripts/predict_stage1.py читает его на импорте) — клиент без ключа
    # должен остаться без ключа.
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    anon = openalex.OpenAlex(api_key="", mailto="t@example.com")
    monkeypatch.setattr(anon.client, "get", lambda url, params=None: _Resp(
        429, {}, text="Insufficient budget. This request costs $0.001 but you only have $0 remaining"))

    with pytest.raises(openalex.OpenAlexUnavailable):
        anon._get("/works", {"per_page": 1})
    assert "анонимного пула" in anon.unavailable


def test_second_request_does_not_go_to_the_network(client, monkeypatch):
    """Бюджет кончился — кончился на весь прогон: 100 терминов не молотят 429 по кругу."""
    calls = {"n": 0}

    def fake_get(url, params=None):
        calls["n"] += 1
        return _Resp(429, {"x-ratelimit-remaining-usd": "0"})

    monkeypatch.setattr(client.client, "get", fake_get)
    for _ in range(3):
        with pytest.raises(openalex.OpenAlexUnavailable):
            client._get("/works", {"per_page": 1})
    assert calls["n"] == 1


def test_rate_429_keeps_key_and_retries(client, monkeypatch):
    """429 из-за частоты (бюджет есть) — это не отказ источника: ждём и повторяем."""
    calls = {"n": 0}

    def fake_get(url, params=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp(429, {"x-ratelimit-remaining-usd": "0.5",
                               "x-ratelimit-prepaid-remaining-usd": "0"})
        return _Resp(200, {}, {"meta": {"count": 1}})

    monkeypatch.setattr(client.client, "get", fake_get)
    assert client._get("/works", {})["meta"]["count"] == 1
    assert client.api_key == "secret" and not client.unavailable


def test_zero_series_is_not_written_to_cache(client, monkeypatch, tmp_path):
    """Отказ не должен закрепиться нулями в дисковом кэше рядов.

    Иначе следующий прогон — уже с оплаченным ключом — молча прочитал бы
    нули из кэша и дал бы те же заниженные вероятности.
    """
    monkeypatch.setattr(client.client, "get",
                        lambda url, params=None: _Resp(429, {"x-ratelimit-remaining-usd": "0"}))
    src = OpenAlexSource(client=client)
    monkeypatch.setattr(src.cache, "dir", tmp_path)

    assert src.year_counts("agentic payments", YEARS) == {}
    assert src.bag_total("agentic payments", YEARS) == 0
    assert src.search("agentic payments") == []
    assert not list(tmp_path.iterdir()), "в кэш попали данные отказавшего источника"


def test_refusal_message_names_the_source_for_the_run_warning(client, monkeypatch, caplog):
    """Предупреждение прогона ищет в логе «OpenAlex» и «429» — они обязаны там быть."""
    monkeypatch.setattr(client.client, "get",
                        lambda url, params=None: _Resp(429, {"x-ratelimit-remaining-usd": "0"}))
    src = OpenAlexSource(client=client)
    with caplog.at_level(logging.WARNING, logger="ws"):
        src.year_counts("agentic payments", YEARS)

    msgs = [r.getMessage() for r in caplog.records]
    assert any("OpenAlex" in m and "429" in m for m in msgs), msgs
