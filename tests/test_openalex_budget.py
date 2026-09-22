"""Кончился бюджет OpenAlex — сначала запасной пул, потом честный отказ.

Требование неизменно с 17.09.2026: молча отдавать пустые ряды нельзя. Пустой
ряд неотличим от «о технологии никто не пишет», в признаки уходят нули, а
вместе с ними обнуляются публикации OpenAlex и препринты arXiv (ряд arXiv
идёт через индекс OpenAlex) — два самых сильных положительных предиктора.

Изменился способ его соблюсти (21.09.2026). Тогда откат в анонимный пул
убрали, считая, что пул отвечает тем же 429. Замер заголовков в один момент
времени показал другое: бюджеты РАЗНЫЕ ($1.00 у ключа, $0.10 у пула,
сбрасываются одновременно в полночь UTC), и 17.09 просто кончились оба.
Поэтому теперь при исчерпанном ключе тот же запрос повторяется без ключа —
громко, с предупреждением и отметкой в `/api/health`; маскировка — это
молчание, а не работающий запасной путь. Отказал и пул — `OpenAlexUnavailable`,
следующие запросы не идут в сеть вовсе, нули в кэш не пишутся.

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


def test_exhausted_key_falls_back_to_the_anonymous_pool(client, monkeypatch, caplog):
    """Бюджет ключа кончился — тот же запрос уходит без ключа и получает ответ."""
    seen = []

    def fake_get(url, params=None):
        seen.append(params.get("api_key"))
        if params.get("api_key"):
            return _Resp(429, {"x-ratelimit-remaining-usd": "0",
                               "x-ratelimit-prepaid-remaining-usd": "0",
                               "x-ratelimit-reset": "3600"})
        return _Resp(200, {"x-ratelimit-remaining-usd": "0.09"}, {"meta": {"count": 7}})

    monkeypatch.setattr(client.client, "get", fake_get)
    with caplog.at_level(logging.WARNING, logger="ws.openalex"):
        assert client._get("/works", {"per_page": 1})["meta"]["count"] == 7

    assert seen == ["secret", None], "второй запрос обязан уйти без ключа"
    assert client.api_key == "secret", "ключ нужен следующему прогону — стирать его нельзя"
    assert client.anonymous and client.degraded and not client.unavailable
    msgs = [r.getMessage() for r in caplog.records]
    assert any("анонимный пул" in m for m in msgs), msgs


def test_fallback_is_announced_as_degradation_not_as_normal_work(client, monkeypatch, caplog):
    """Переход не молчаливый: в предупреждении названы и причина, и цена."""
    monkeypatch.setattr(client.client, "get", lambda url, params=None: (
        _Resp(429, {"x-ratelimit-remaining-usd": "0", "x-ratelimit-reset": "3600"})
        if params.get("api_key") else _Resp(200, {}, {"meta": {}})))
    with caplog.at_level(logging.WARNING, logger="ws.openalex"):
        client._get("/works", {"per_page": 1})
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "OPENALEX_API_KEY" in msg and "исчерпан" in msg
    assert "0.10" in msg and "1.00" in msg, "цена деградации должна быть названа"
    assert "3600" in msg, "срок сброса бюджета должен быть виден"


def test_after_the_switch_the_key_is_not_sent_again(client, monkeypatch):
    """Откат одноразовый: остальные запросы прогона сразу идут анонимно."""
    seen = []

    def fake_get(url, params=None):
        seen.append(params.get("api_key"))
        if params.get("api_key"):
            return _Resp(429, {"x-ratelimit-remaining-usd": "0"})
        return _Resp(200, {}, {"meta": {"count": 1}})

    monkeypatch.setattr(client.client, "get", fake_get)
    for _ in range(3):
        client._get("/works", {"per_page": 1})
    assert seen == ["secret", None, None, None], seen


def test_pool_refusal_after_the_switch_is_final(client, monkeypatch, caplog):
    """Кончились оба бюджета — отказ, и он называет пул, а не только ключ."""
    monkeypatch.setattr(client.client, "get", lambda url, params=None: _Resp(
        429, {"x-ratelimit-remaining-usd": "0", "x-ratelimit-prepaid-remaining-usd": "0"}))
    with caplog.at_level(logging.WARNING, logger="ws.openalex"):
        with pytest.raises(openalex.OpenAlexUnavailable) as exc:
            client._get("/works", {"per_page": 1})
    assert "Insufficient budget" in str(exc.value) and "не ответил" in str(exc.value)
    assert client.unavailable and "429" in client.unavailable
    assert "анонимного пула" in client.unavailable
    assert any("OpenAlex недоступен" in r.getMessage() for r in caplog.records)


def test_fallback_can_be_switched_off(client, monkeypatch, caplog):
    """OPENALEX_ANON_FALLBACK=0 — прежнее поведение: отказ без запасного пути."""
    monkeypatch.setenv("OPENALEX_ANON_FALLBACK", "0")
    seen = []

    def fake_get(url, params=None):
        seen.append(params.get("api_key"))
        return _Resp(429, {"x-ratelimit-remaining-usd": "0"})

    monkeypatch.setattr(client.client, "get", fake_get)
    with pytest.raises(openalex.OpenAlexUnavailable):
        client._get("/works", {"per_page": 1})
    assert seen == ["secret"], "с выключенным откатом второго запроса быть не должно"
    assert "ключа OPENALEX_API_KEY" in client.unavailable


def test_the_switch_does_not_spend_a_retry(client, monkeypatch):
    """Смена режима — не неудачная попытка: четыре попытки остаются четырьмя."""
    calls = {"n": 0}

    def fake_get(url, params=None):
        calls["n"] += 1
        if params.get("api_key"):
            return _Resp(429, {"x-ratelimit-remaining-usd": "0"})
        # Пул отвечает 429 по ЧАСТОТЕ (бюджет есть) — это повод повторить.
        if calls["n"] < 5:
            return _Resp(429, {"x-ratelimit-remaining-usd": "0.05"})
        return _Resp(200, {}, {"meta": {"count": 3}})

    monkeypatch.setattr(client.client, "get", fake_get)
    assert client._get("/works", {"per_page": 1})["meta"]["count"] == 3
    assert calls["n"] == 5, "запрос с ключом + четыре анонимные попытки"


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
    """Бюджет кончился — кончился на весь прогон: 100 терминов не молотят 429 по кругу.

    Обращений ровно два: спросили с ключом, переспросили анонимно. Дальше
    источник помечен недоступным, и в сеть не идёт ни один запрос.
    """
    calls = {"n": 0}

    def fake_get(url, params=None):
        calls["n"] += 1
        return _Resp(429, {"x-ratelimit-remaining-usd": "0"})

    monkeypatch.setattr(client.client, "get", fake_get)
    for _ in range(3):
        with pytest.raises(openalex.OpenAlexUnavailable):
            client._get("/works", {"per_page": 1})
    assert calls["n"] == 2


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

    # None, а не {}: «источник не ответил» с 21.09.2026 отличается от
    # «источник ответил, публикаций нет» — иначе признаки получают нули и
    # отказ становится неотличим от пустого ряда (ревизия 1, п. 4).
    assert src.year_counts("agentic payments", YEARS) is None
    # И-объём отвечает тем же: ноль означал бы «по словам названия нет вообще
    # ничего», то есть самое сильное утверждение — по факту отказа сети. На
    # нём стоит `phrase_share_openalex`, вход рабочей модели.
    assert src.bag_total("agentic payments", YEARS) is None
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


# --- общий на процесс признак «ключ исчерпан» -----------------------------
#
# В OpenAlex ходит не только клиент этого модуля: коннектор arXiv берёт ряд
# препринтов через индекс OpenAlex тем же ключом и напрямую. Пока они не знали
# друг о друге, кончившийся бюджет выглядел так: клиент перешёл на анонимный
# пул и считает ряды, а arXiv продолжает получать 429 и молча отдаёт пустоту
# по двум самым сильным положительным признакам модели.


def test_client_switch_is_visible_to_the_arxiv_connector(client, monkeypatch):
    """Клиент перешёл на пул — коннектор arXiv тоже идёт без ключа."""
    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    monkeypatch.setattr(client.client, "get", lambda url, params=None: (
        _Resp(429, {"x-ratelimit-remaining-usd": "0"}) if params.get("api_key")
        else _Resp(200, {}, {"meta": {}})))
    assert "api_key" in openalex.credentials({})
    client._get("/works", {})
    assert openalex.key_exhausted()
    assert "api_key" not in openalex.credentials({}), "ключ исчерпан — прикладывать его нельзя"


def test_arxiv_connector_discovers_the_dead_key_and_says_so(monkeypatch, caplog):
    """Коннектор наткнулся первым: переспросил без ключа и объявил это всем."""
    from ws.sources import arxiv as arxiv_mod

    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    seen = []

    class _R:
        def json(self):
            return {"group_by": [{"key": "2026", "count": 4}]}

    def fake_get(url, params=None, **kw):
        seen.append(params.get("api_key"))
        return None if params.get("api_key") else _R()

    monkeypatch.setattr(arxiv_mod._http, "get", fake_get)
    src = arxiv_mod.ArxivSource()
    monkeypatch.setattr(src.cache, "get", lambda k: None)
    monkeypatch.setattr(src.cache, "set", lambda k, v: None)

    with caplog.at_level(logging.WARNING, logger="ws.sources.arxiv"):
        assert src._openalex_years("agentic payments", [2026]) == {2026: 4}

    assert seen == ["secret", None], "после отказа с ключом обязан быть запрос без ключа"
    assert openalex.key_exhausted(), "факт исчерпания ключа должен стать общим"
    assert any("бюджет" in r.getMessage() for r in caplog.records)


def test_arxiv_connector_does_not_probe_twice(monkeypatch):
    """Признак общий: второй запрос сразу идёт анонимно, лишней проверки нет."""
    from ws.sources import arxiv as arxiv_mod

    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    seen = []

    class _R:
        def json(self):
            return {"group_by": []}

    def fake_get(url, params=None, **kw):
        seen.append(params.get("api_key"))
        return None if params.get("api_key") else _R()

    monkeypatch.setattr(arxiv_mod._http, "get", fake_get)
    src = arxiv_mod.ArxivSource()
    monkeypatch.setattr(src.cache, "get", lambda k: None)
    monkeypatch.setattr(src.cache, "set", lambda k, v: None)

    src._openalex_years("agentic payments", [2026])
    src._openalex_years("tokenized deposits", [2026])
    assert seen == ["secret", None, None], seen


def test_network_failure_without_a_key_is_not_called_a_budget_problem(monkeypatch):
    """Сеть легла — это не повод объявлять ключ исчерпанным."""
    from ws.sources import arxiv as arxiv_mod

    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    monkeypatch.setattr(arxiv_mod._http, "get", lambda url, params=None, **kw: None)
    src = arxiv_mod.ArxivSource()
    monkeypatch.setattr(src.cache, "get", lambda k: None)

    # None — ряда выяснить не вышло; нулями его подменять нельзя.
    assert src._openalex_years("agentic payments", [2026]) is None
    assert not openalex.key_exhausted(), "оба запроса отказали — вины ключа не доказано"


def test_disabled_fallback_keeps_the_key_everywhere(monkeypatch):
    """OPENALEX_ANON_FALLBACK=0 — ключ прикладывается даже после отметки."""
    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    monkeypatch.setenv("OPENALEX_ANON_FALLBACK", "0")
    openalex.note_key_exhausted("проверка")
    assert openalex.credentials({}).get("api_key") == "secret"
