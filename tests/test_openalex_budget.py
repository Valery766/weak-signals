"""Клиент OpenAlex при исчерпании бюджета ключа переходит в анонимный пул.

17.09.2026: предоплаченные кредиты кончаются посреди пересчёта признаков;
раньше запрос падал, источник возвращал пустой ряд, и в признаки молча
попадали нули.
"""

import httpx

from ws import openalex


class _Resp:
    def __init__(self, status, headers, payload=None):
        self.status_code = status
        self.headers = headers
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        raise httpx.HTTPStatusError("err", request=None, response=None)


def test_switches_to_anonymous_when_budget_exhausted(monkeypatch):
    monkeypatch.setattr(openalex, "ANON_PAUSE_S", 0)
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    client = openalex.OpenAlex(api_key="secret", mailto="t@example.com")
    seen = []

    def fake_get(url, params=None):
        seen.append(params.get("api_key"))
        if params.get("api_key"):
            return _Resp(429, {"x-ratelimit-remaining-usd": "0", "x-ratelimit-prepaid-remaining-usd": "0"})
        return _Resp(200, {}, {"results": [], "meta": {"count": 7}})

    monkeypatch.setattr(client.client, "get", fake_get)
    data = client._get("/works", {"per_page": 1})
    assert data["meta"]["count"] == 7
    assert seen == ["secret", None]
    assert client.api_key == ""


def test_rate_429_keeps_key(monkeypatch):
    """429 из-за частоты (бюджет есть) не выключает ключ, а ждёт и повторяет."""
    monkeypatch.setattr(openalex, "ANON_PAUSE_S", 0)
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    client = openalex.OpenAlex(api_key="secret", mailto="t@example.com")
    calls = {"n": 0}

    def fake_get(url, params=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp(429, {"x-ratelimit-remaining-usd": "0.5", "x-ratelimit-prepaid-remaining-usd": "0"})
        return _Resp(200, {}, {"meta": {"count": 1}})

    monkeypatch.setattr(client.client, "get", fake_get)
    assert client._get("/works", {})["meta"]["count"] == 1
    assert client.api_key == "secret"
