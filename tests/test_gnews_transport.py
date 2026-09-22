"""Транспорт Google News и реестр состояния источников. Без сети.

Проверяется то, из-за чего источник почти пропал со стенда 20.09.2026
(1 130 отказов за час на ВМ Yandex Cloud): коннектор открывал новое соединение
на каждый запрос, а Google ограничивает с адресов дата-центра именно установку
соединений. Замер с ВМ: 14/30 успешных на новых соединениях против 100/100 по
одному keep-alive. Поэтому тесты стерегут три вещи:

* соединение переиспользуется (а не создаётся заново на каждый термин);
* обрыв рукопожатия переживается повторами, а не превращается в пустую выдачу;
* если источник всё-таки отказал, об этом узнают снаружи — через
  `sources.health` (его читает `/api/health`), а не только из логов.

Сеть заглушена глобально (`conftest.no_network`); здесь вместо клиента httpx
подставляется двойник, который считает запросы и отдаёт заданные ответы.
"""

from __future__ import annotations

import httpx
import pytest

from ws.sources import gnews, health

FEED = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>test</title>
<item>
  <title>Startup Acme raised $20M for agentic payments - Reuters</title>
  <link>https://news.google.com/rss/articles/abc</link>
  <pubDate>Mon, 15 Sep 2026 10:00:00 GMT</pubDate>
  <description>&lt;a href="x"&gt;Acme raised a round&lt;/a&gt; Reuters</description>
  <source url="https://reuters.com">Reuters</source>
</item>
<item>
  <title>Another note - Some Blog</title>
  <link>https://news.google.com/rss/articles/def</link>
  <pubDate>Tue, 16 Sep 2026 10:00:00 GMT</pubDate>
  <description>text</description>
  <source url="https://blog.example">Some Blog</source>
</item>
</channel></rss>"""


class _Response:
    def __init__(self, status_code: int, content: bytes = b""):
        self.status_code = status_code
        self.content = content


class FakeClient:
    """Двойник `httpx.Client`: отдаёт заготовленные ответы и считает запросы.

    Элемент `answers` — либо ответ, либо исключение (его бросаем). Когда
    заготовки кончились, повторяем последнюю: так тесту не нужно считать,
    сколько повторов сделает коннектор.
    """

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls: list[str] = []
        self.is_closed = False
        self._last = self.answers[-1] if self.answers else _Response(200, FEED)

    def get(self, url: str):
        self.calls.append(url)
        answer = self.answers.pop(0) if self.answers else self._last
        if isinstance(answer, Exception):
            raise answer
        return answer

    def close(self):
        self.is_closed = True


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """Чистый реестр, свой кэш и никаких настоящих пауз в каждом тесте."""
    health.reset()
    gnews.reset_client()
    gnews.reset_budget()       # счётчик обращений общий на процесс
    monkeypatch.setattr(gnews.time, "sleep", lambda _s: None)
    monkeypatch.setattr(gnews, "_pace", lambda: None)
    monkeypatch.setattr(gnews.DiskCache, "dir", tmp_path, raising=False)
    yield
    gnews.reset_client()
    gnews.reset_budget()
    health.reset()


def install(monkeypatch, answers) -> FakeClient:
    """Подставить двойник клиента так, чтобы его же получил и `reset_client`."""
    fake = FakeClient(answers)
    monkeypatch.setattr(gnews, "_new_client", lambda: fake)
    gnews.reset_client()
    return fake


def source(tmp_path, ttl_hours: float = 12) -> gnews.GoogleNews:
    src = gnews.GoogleNews(ttl_hours=ttl_hours, languages=("en",))
    src.cache.dir = tmp_path
    src.stale_cache.dir = tmp_path
    return src


# --- переиспользование соединения ----------------------------------------

def test_client_is_reused_between_calls(monkeypatch):
    """Один клиент на процесс: именно этого не хватало на стенде."""
    install(monkeypatch, [_Response(200, FEED)])
    assert gnews.client() is gnews.client()


def test_many_terms_go_through_one_connection(monkeypatch, tmp_path):
    """Десять терминов — один клиент, десять запросов по нему."""
    fake = install(monkeypatch, [_Response(200, FEED)])
    src = source(tmp_path)
    for i in range(10):
        assert src._fetch(f"term {i}", "en")
    assert len(fake.calls) == 10
    assert gnews.client() is fake          # пул не пересоздавался
    assert src.health.failures == 0
    assert src.health.attempts == 10


def test_reset_client_closes_pool(monkeypatch):
    fake = install(monkeypatch, [_Response(200, FEED)])
    gnews.client()
    gnews.reset_client()
    assert fake.is_closed


# --- повторы ---------------------------------------------------------------

def test_handshake_break_is_retried(monkeypatch, tmp_path):
    """Обрыв TLS-рукопожатия — ровно тот отказ, что заливал логи стенда."""
    broken = httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred")
    fake = install(monkeypatch, [broken, broken, _Response(200, FEED)])
    src = source(tmp_path)

    items = src._fetch("agentic payments", "en")

    assert len(items) == 2
    assert len(fake.calls) == 3                 # два отказа и успех
    assert src.health.failures == 0             # успех после повторов отказом не считаем
    assert src.health.unavailable == ""


def test_503_is_retried(monkeypatch, tmp_path):
    fake = install(monkeypatch, [_Response(503), _Response(200, FEED)])
    assert source(tmp_path)._fetch("edge ai", "en")
    assert len(fake.calls) == 2


def test_retries_are_bounded(monkeypatch, tmp_path):
    """Повторы не бесконечны: прогон не должен вставать из-за одного термина."""
    fake = install(monkeypatch, [httpx.ConnectError("boom")])
    assert source(tmp_path)._fetch("edge ai", "en") == []
    assert len(fake.calls) == gnews.RETRIES


def test_unexpected_status_is_not_retried(monkeypatch, tmp_path):
    """404 повторять бессмысленно — уходим сразу."""
    fake = install(monkeypatch, [_Response(404)])
    assert source(tmp_path)._fetch("edge ai", "en") == []
    assert len(fake.calls) == 1


def test_одиночный_отказ_не_рушит_общий_пул(monkeypatch, tmp_path):
    """Регрессия: один неудачник не имеет права закрывать пул соседним потокам.

    Этап 2 ходит в источник в шесть потоков по общему пулу. Пока пул
    сбрасывался после каждой неудачной серии, один отказ обрывал исправные
    соединения остальных, те тоже считали себя неудачниками и сбрасывали пул
    снова — в прогоне на стенде 20.09 это дало 13 отказов при 278 успешных
    запросах и ложную отметку «источник недоступен».
    """
    fake = install(monkeypatch, [httpx.ConnectError("boom")])
    src = source(tmp_path)
    src._fetch("edge ai", "en")

    assert not fake.is_closed
    assert gnews.client() is fake            # соседи продолжают работать по нему


def test_пул_сбрасывается_когда_источник_отказал(monkeypatch, tmp_path):
    """А вот при настоящей аварии пул обновляем: уходим в паузу с чистого листа."""
    fake = install(monkeypatch, [httpx.ConnectError("boom")])
    src = source(tmp_path)
    for i in range(health.FAIL_THRESHOLD):
        src._fetch(f"term {i}", "en")

    assert src.health.unavailable
    assert fake.is_closed


# --- кэш -------------------------------------------------------------------

def test_cache_hit_does_not_touch_network(monkeypatch, tmp_path):
    fake = install(monkeypatch, [_Response(200, FEED)])
    src = source(tmp_path)
    src._fetch("edge ai", "en")
    src._fetch("edge ai", "en")
    assert len(fake.calls) == 1
    assert src.health.attempts == 1            # попадание в кэш — не обращение в сеть


def test_stale_cache_answers_when_source_is_down(monkeypatch, tmp_path):
    """Просроченный кэш лучше пустого раздела — но ответ помечается несвежим."""
    src = source(tmp_path)
    install(monkeypatch, [_Response(200, FEED)])
    src._fetch("edge ai", "en")                       # наполнили кэш

    src.cache.ttl = 1e-9                              # запись протухла
    install(monkeypatch, [httpx.ConnectError("boom")])

    items = src._fetch("edge ai", "en")
    assert len(items) == 2                            # отдали старое
    assert src.health.stale_answers == 1
    assert src.health.failures == 1
    assert src.health.snapshot()["ответов_из_старого_кэша"] == 1


def test_no_stale_cache_gives_empty_result(monkeypatch, tmp_path):
    install(monkeypatch, [httpx.ConnectError("boom")])
    assert source(tmp_path)._fetch("никогда не искали", "en") == []


# --- разбор ленты ----------------------------------------------------------

def test_parse_strips_outlet_from_title(monkeypatch, tmp_path):
    install(monkeypatch, [_Response(200, FEED)])
    docs = source(tmp_path).search("agentic payments", limit=10)
    assert docs[0].title == "Another note"
    assert [d.source_name for d in docs] == ["Google News · Some Blog", "Google News · Reuters"]
    reuters = [d for d in docs if "Reuters" in d.source_name][0]
    assert reuters.title == "Startup Acme raised $20M for agentic payments"
    assert reuters.trust_level == 2                 # деловое СМИ
    assert reuters.published == "2026-09-15"


def test_search_survives_dead_source(monkeypatch, tmp_path):
    """Отказ источника не бросает исключение наверх — этап 2 продолжается."""
    install(monkeypatch, [httpx.ConnectError("boom")])
    assert source(tmp_path).search("agentic payments", limit=10) == []


# --- реестр состояния ------------------------------------------------------

def test_source_marked_unavailable_after_streak(monkeypatch, tmp_path):
    """Пять отказов подряд — источник объявлен отказавшим, и это видно снаружи."""
    install(monkeypatch, [httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING]")])
    src = source(tmp_path)
    for i in range(health.FAIL_THRESHOLD):
        src._fetch(f"term {i}", "en")

    assert src.health.state == "отказал"
    assert "UNEXPECTED_EOF" in src.health.unavailable
    assert health.snapshot()["gnews"]["доступен"] is False
    assert any("Google News недоступен" in w for w in health.warnings())


def _fail_until_down(src, monkeypatch):
    """Довести источник до состояния «отказал»."""
    install(monkeypatch, [httpx.ConnectError("boom")])
    for i in range(health.FAIL_THRESHOLD):
        src._fetch(f"term {i}", "en")
    assert src.health.unavailable


def _expire_cooldown(src):
    """Отмотать время так, будто пауза после отказов уже вышла."""
    src.health.last_fail_at -= gnews.COOLDOWN_S + 1


def test_success_clears_the_streak(monkeypatch, tmp_path):
    """Источник ожил — снимаем аварию, но историю отказов не прячем."""
    src = source(tmp_path)
    _fail_until_down(src, monkeypatch)
    _expire_cooldown(src)

    install(monkeypatch, [_Response(200, FEED)])
    src._fetch("живой термин", "en")

    assert src.health.unavailable == ""
    assert src.health.state == "частично"           # отказы были и остаются в счётчиках
    assert src.health.worst_streak == health.FAIL_THRESHOLD


# --- пауза после отказов ---------------------------------------------------

def test_отказавший_источник_уходит_в_паузу(monkeypatch, tmp_path):
    """Прогон не должен вставать на повторах, когда источника нет."""
    src = source(tmp_path)
    _fail_until_down(src, monkeypatch)

    fake = install(monkeypatch, [httpx.ConnectError("boom")])
    for i in range(20):
        assert src._fetch(f"ещё {i}", "en") == []

    assert fake.calls == []                          # в сеть не ходили ни разу
    assert src.health.attempts == health.FAIL_THRESHOLD


def test_пауза_не_мешает_отдать_старый_кэш(monkeypatch, tmp_path):
    """В паузе всё равно отвечаем тем, что есть, а не пустотой."""
    src = source(tmp_path)
    install(monkeypatch, [_Response(200, FEED)])
    src._fetch("edge ai", "en")
    src.cache.ttl = 1e-9

    _fail_until_down(src, monkeypatch)
    fake = install(monkeypatch, [httpx.ConnectError("boom")])

    assert len(src._fetch("edge ai", "en")) == 2
    assert fake.calls == []                          # отдали из кэша, не из сети


def test_после_паузы_идёт_проба(monkeypatch, tmp_path):
    """Пауза вышла — один запрос идёт как проба и снимает аварию."""
    src = source(tmp_path)
    _fail_until_down(src, monkeypatch)
    _expire_cooldown(src)

    fake = install(monkeypatch, [_Response(200, FEED)])
    assert src._fetch("проба", "en")

    assert len(fake.calls) == 1
    assert src.health.unavailable == ""


def test_degraded_source_is_reported(monkeypatch, tmp_path):
    """Отказ через раз — предупреждение есть, аварии нет."""
    src = source(tmp_path)
    for i in range(4):
        install(monkeypatch, [httpx.ConnectError("boom")])
        src._fetch(f"bad {i}", "en")
        install(monkeypatch, [_Response(200, FEED)])
        src._fetch(f"good {i}", "en")

    assert src.health.state == "частично"
    assert src.health.fail_share == 0.5
    assert any("отвечает через раз" in w for w in health.warnings())


def test_healthy_source_is_quiet():
    """Пока всё хорошо, раздел предупреждений пуст."""
    h = health.tracker("gnews", "Google News")
    for _ in range(10):
        h.ok()
    assert health.warnings() == []
    assert health.snapshot()["gnews"]["состояние"] == "ok"


def test_untouched_sources_are_not_listed():
    """Источник, который ни разу не ходил в сеть, в отчёте не появляется."""
    health.tracker("techcrunch", "TechCrunch")
    assert "techcrunch" not in health.snapshot()


def test_tracker_is_idempotent():
    assert health.tracker("gnews", "Google News") is health.tracker("gnews")


# --- /api/health -----------------------------------------------------------

def _sources_section():
    """Раздел «источники» здоровья стенда, без поднятия HTTP-сервера."""
    import app as appmod
    return appmod._sources_health()


def test_health_показывает_отказавший_источник(monkeypatch, tmp_path):
    """Главное, чего не хватало 20.09: отказ Google News виден снаружи.

    Раньше раздел «источники» знал только про OpenAlex, и стенд с молчащим
    поставщиком новостей выглядел совершенно здоровым.
    """
    install(monkeypatch, [httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING]")])
    src = source(tmp_path)
    for i in range(health.FAIL_THRESHOLD):
        src._fetch(f"term {i}", "en")

    section = _sources_section()

    assert section["gnews"]["название"] == "Google News"
    assert section["gnews"]["доступен"] is False
    assert section["gnews"]["отказов"] == health.FAIL_THRESHOLD
    assert any("Google News недоступен" in w for w in section["предупреждения"])


def test_health_молчит_пока_источники_живы(monkeypatch, tmp_path):
    install(monkeypatch, [_Response(200, FEED)])
    source(tmp_path)._fetch("edge ai", "en")

    section = _sources_section()

    assert section["gnews"]["доступен"] is True
    assert "предупреждения" not in section


# --- окно прогона ----------------------------------------------------------

def test_окно_считает_только_свой_прогон(monkeypatch, tmp_path):
    """В отчёт о запросе идёт «что было за этот прогон», а не с запуска стенда."""
    src = source(tmp_path)
    install(monkeypatch, [httpx.ConnectError("boom")])
    src._fetch("старый отказ", "en")                 # было до окна

    window = health.Window()
    install(monkeypatch, [_Response(200, FEED)])
    src._fetch("свежий термин", "en")

    row = window.snapshot()["gnews"]
    assert row["обращений"] == 1
    assert row["отказов"] == 0                       # прошлый отказ не приписан прогону
    assert window.warnings() == []


def test_окно_показывает_отказ_прогона(monkeypatch, tmp_path):
    window = health.Window()
    install(monkeypatch, [httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING]")])
    src = source(tmp_path)
    for i in range(health.FAIL_THRESHOLD):
        src._fetch(f"term {i}", "en")

    row = window.snapshot()["gnews"]
    assert row["обращений"] == health.FAIL_THRESHOLD
    assert row["доступен"] is False
    assert any("Google News — нет доступа" in w for w in window.warnings())


def test_окно_молчит_про_источники_из_кэша(monkeypatch, tmp_path):
    """Всё пришло из кэша — источник в срезе прогона не появляется."""
    src = source(tmp_path)
    install(monkeypatch, [_Response(200, FEED)])
    src._fetch("edge ai", "en")

    window = health.Window()
    src._fetch("edge ai", "en")                      # попадание в кэш

    assert window.snapshot() == {}


def test_окно_сообщает_про_старый_кэш(monkeypatch, tmp_path):
    """Ответ из просроченного кэша — повод сказать об этом в отчёте."""
    src = source(tmp_path)
    install(monkeypatch, [_Response(200, FEED)])
    src._fetch("edge ai", "en")
    src.cache.ttl = 1e-9

    window = health.Window()
    install(monkeypatch, [httpx.ConnectError("boom")])
    src._fetch("edge ai", "en")

    assert window.snapshot()["gnews"]["ответов_из_старого_кэша"] == 1
    assert any("просроченного кэша" in w for w in window.warnings())


# --- холодный старт в несколько потоков ------------------------------------

def test_холодный_пул_греется_одним_потоком(monkeypatch, tmp_path):
    """Регрессия: шесть потоков не должны открывать соединения разом.

    На стенде 20.09 прогон этапа 2 в шесть потоков по холодному пулу дал
    10 запросов, 10 отказов и ноль документов — Google отказывал всем
    рукопожатиям сразу, хотя последовательный прогон по тем же терминам
    проходил полностью. Теперь первый запрос идёт в одиночку, и только после
    него потоки расходятся по живому соединению.
    """
    import threading

    inside = []          # сколько потоков одновременно были в сети до прогрева
    peak = 0
    guard = threading.Lock()
    released = threading.Event()

    class SlowClient(FakeClient):
        def get(self, url: str):
            nonlocal peak
            with guard:
                inside.append(1)
                peak = max(peak, len(inside))
            released.wait(0.05)             # держим «соединение» открытым
            with guard:
                inside.pop()
            return super().get(url)

    fake = SlowClient([_Response(200, FEED)])
    monkeypatch.setattr(gnews, "_new_client", lambda: fake)
    gnews.reset_client()

    src = source(tmp_path)
    threads = [threading.Thread(target=src._fetch, args=(f"term {i}", "en")) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert peak == 1                        # в холодную — строго по одному
    assert src.health.failures == 0
    assert len(fake.calls) == 6


def test_после_прогрева_потоки_идут_параллельно(monkeypatch, tmp_path):
    """Прогрелись — замок снят, потоки больше друг друга не ждут."""
    install(monkeypatch, [_Response(200, FEED)])
    src = source(tmp_path)
    src._fetch("прогрев", "en")

    assert gnews._warm.is_set()

    gnews.reset_client()
    assert not gnews._warm.is_set()         # новый пул снова холодный


# --- бан адреса («Sorry...») ----------------------------------------------

SORRY = (b"<html><head><title>Sorry...</title></head><body><h1>We're sorry...</h1>"
         b"<p>... but your computer or network may be sending automated queries.</p>"
         b'<a href="https://support.google.com/websearch/answer/86640">Google Help</a>'
         b"</body></html>")


@pytest.fixture(autouse=True)
def _clear_ban():
    gnews._banned_until = 0.0
    yield
    gnews._banned_until = 0.0


def test_страница_sorry_распознаётся_как_бан(monkeypatch, tmp_path):
    """503 с «automated queries» — это бан адреса, а не сбой сервера."""
    fake = install(monkeypatch, [_Response(503, SORRY)])
    src = source(tmp_path)

    assert src._fetch("edge ai", "en") == []

    assert len(fake.calls) == 1                  # повторов нет: они продлевают бан
    assert "Sorry" in src.health.last_error
    assert gnews._banned_until > 0


def test_обычный_503_остаётся_сбоем(monkeypatch, tmp_path):
    """Пустой 503 без страницы «Sorry» — обычный сбой, его повторяем."""
    fake = install(monkeypatch, [_Response(503), _Response(200, FEED)])
    src = source(tmp_path)

    assert src._fetch("edge ai", "en")
    assert len(fake.calls) == 2
    assert gnews._banned_until == 0


def test_в_бане_в_сеть_не_ходим(monkeypatch, tmp_path):
    """После бана молчим целиком: каждый стук держит блокировку открытой."""
    install(monkeypatch, [_Response(503, SORRY)])
    src = source(tmp_path)
    src._fetch("первый", "en")

    fake = install(monkeypatch, [_Response(200, FEED)])
    for i in range(10):
        src._fetch(f"ещё {i}", "en")

    assert fake.calls == []


def test_бан_не_мешает_отдать_старый_кэш(monkeypatch, tmp_path):
    """Выдача не пустеет: пока адрес остывает, отвечаем из кэша с пометкой."""
    src = source(tmp_path)
    install(monkeypatch, [_Response(200, FEED)])
    src._fetch("edge ai", "en")
    src.cache.ttl = 1e-9

    install(monkeypatch, [_Response(503, SORRY)])
    src._fetch("другой термин", "en")             # ловим бан

    assert len(src._fetch("edge ai", "en")) == 2
    assert src.health.stale_answers == 1


def test_после_паузы_бан_отпускает(monkeypatch, tmp_path):
    """Пауза вышла — снова пробуем, один запрос как проба.

    Отматываем обе паузы: и бан адреса (15 минут), и общую паузу после отказов
    (60 секунд). В жизни они истекают вместе — вторая втрое короче первой.
    """
    install(monkeypatch, [_Response(503, SORRY)])
    src = source(tmp_path)
    src._fetch("первый", "en")
    assert src.health.state == "отказал"           # бан виден сразу, без серии

    gnews._banned_until = 0.0
    src.health.last_fail_at -= gnews.BAN_COOLDOWN_S

    fake = install(monkeypatch, [_Response(200, FEED)])
    assert src._fetch("проба", "en")
    assert len(fake.calls) == 1
    assert src.health.unavailable == ""             # ответил — авария снята


def test_бан_виден_в_health(monkeypatch, tmp_path):
    """Причина в /api/health должна объяснять, что это бан, а не поломка."""
    install(monkeypatch, [_Response(503, SORRY)])
    src = source(tmp_path)
    for i in range(health.FAIL_THRESHOLD):
        gnews._banned_until = 0.0                 # каждый раз даём дойти до сети
        src._fetch(f"term {i}", "en")

    assert src.health.state == "отказал"
    assert "автоматические запросы" in src.health.unavailable
    assert any("Google News недоступен" in w for w in health.warnings())


def test_бан_объявляет_аварию_сразу(monkeypatch, tmp_path):
    """Регрессия: бан не набирает серию отказов, поэтому объявляется напрямую.

    В паузе коннектор в сеть не ходит, новых отказов не набирается — без
    прямого объявления источник снаружи выглядел бы «частично работающим»
    после единственного отказа, то есть ровно той слепотой, ради устранения
    которой реестр и заведён.
    """
    install(monkeypatch, [_Response(503, SORRY)])
    src = source(tmp_path)
    src._fetch("первый", "en")

    assert src.health.failures == 1                 # отказ всего один
    assert src.health.state == "отказал"            # но источник объявлен недоступным
    assert any("Google News недоступен" in w for w in health.warnings())


def test_в_бане_счётчик_отказов_не_растёт(monkeypatch, tmp_path):
    """Одна авария не должна размножаться в сотню отказов в отчёте."""
    install(monkeypatch, [_Response(503, SORRY)])
    src = source(tmp_path)
    src._fetch("первый", "en")

    fake = install(monkeypatch, [_Response(200, FEED)])
    for i in range(20):
        src._fetch(f"ещё {i}", "en")

    assert fake.calls == []                         # в сеть не ходили
    assert src.health.failures == 1                 # и отказов не приписали


# --- срок годности кэша ----------------------------------------------------

def test_срок_годности_по_умолчанию_12_часов(monkeypatch, tmp_path):
    monkeypatch.delenv("WS_GNEWS_TTL_HOURS", raising=False)
    assert gnews.GoogleNews().cache.ttl == 12 * 3600


def test_оператор_может_продлить_срок_годности(monkeypatch, tmp_path):
    """Сценарий экспертизы: кэш собран с чистого адреса и привезён seed-архивом.

    Адрес ВМ у Google в бане, живых запросов нет — но привезённые новости
    должны считаться свежими столько, сколько решит оператор.
    """
    monkeypatch.setenv("WS_GNEWS_TTL_HOURS", "72")
    assert gnews.GoogleNews().cache.ttl == 72 * 3600


def test_мусор_в_переменной_не_ломает_источник(monkeypatch):
    """Опечатка в .env не должна ронять сбор — откатываемся на значение по умолчанию."""
    monkeypatch.setenv("WS_GNEWS_TTL_HOURS", "очень долго")
    assert gnews.GoogleNews().cache.ttl == 12 * 3600


def test_явный_срок_сильнее_переменной(monkeypatch):
    monkeypatch.setenv("WS_GNEWS_TTL_HOURS", "72")
    assert gnews.GoogleNews(ttl_hours=1).cache.ttl == 3600


def test_привезённый_кэш_читается_как_свой(monkeypatch, tmp_path):
    """Ключи кэша не зависят от машины: собранное на ноутбуке читается на стенде.

    Это и есть запасной путь из ТЗ-обсуждения — собрать новости с чистого
    адреса и привезти seed-архивом. Проверяем сам контракт: запись, сделанная
    «на другой машине», находится по тому же ключу и в сеть за ней не идут.
    """
    collector = source(tmp_path)                 # «ноутбук»
    install(monkeypatch, [_Response(200, FEED)])
    collected = collector._fetch("edge ai", "en")
    assert collected

    stand = source(tmp_path)                     # «стенд», тот же каталог кэша
    fake = install(monkeypatch, [httpx.ConnectError("адрес в бане")])

    assert stand._fetch("edge ai", "en") == collected
    assert fake.calls == []                      # в сеть не ходили вовсе
