"""Конвейер: что идёт одновременно и чей бюджет при этом тратится.

Две темы, обе из ревизии времени ответа (21.09.2026).

**1. Разбор запроса перестал быть цепочкой.** Шаг состоял из четырёх-пяти
кругов ожидания подряд: проверка фраз по индексам (сеть, до сорока проб) →
первый заход широкого списка → второй заход → пресс-формулировки. Два из них
друг от друга не зависят: проверка по индексам только ПЕРЕСТАВЛЯЕТ пул фраз,
не меняя его состава, а пресс-шаг спрашивает не «какие есть соседние
подобласти», а «какими словами об области пишут издания». Теперь проверка
идёт вместе с первым заходом, а пресс-шаг — вместе с оставшимися.

Проверяется это не секундомером (он на загруженной машине врёт), а встречей:
обе стороны ждут друг друга на барьере с потолком ожидания. Пошли по
очереди — барьер не сойдётся, и тест скажет об этом прямо.

**2. Потоки конвейера считают расход источников на свой запрос.** Счётчики
источников живут в контексте прогона (`ws.sources.runctx`), а
`ThreadPoolExecutor` контекст не наследует: без явной привязки задачи пулов
сбора и подтверждений — а это большая часть обращений за запрос — списывались
бы с общего процессного бюджета вместо счётчика своего запроса.

Сети здесь нет: источники и шаги модели подменены.
"""

from __future__ import annotations

import threading

import pytest

from ws import llm as llm_mod
from ws import stage2
from ws.llm import LLM
from ws.sources import runctx
from ws.sources.base import NEWS, SourceDoc

ОЖИДАНИЕ_С = 5.0      # потолок встречи: столько ждать нечего даже на загруженной машине


class Встреча:
    """Барьер на две стороны, который умеет сказать, сошёлся ли он.

    `threading.BrokenBarrierError` внутри шага конвейера был бы проглочен его
    собственным `except Exception` (заходы широкого списка и пресс-шаг
    необязательны), поэтому результат запоминаем сами.
    """

    def __init__(self, имя: str):
        self.имя = имя
        self._barrier = threading.Barrier(2, timeout=ОЖИДАНИЕ_С)
        self.сошлась = False

    def отметиться(self) -> None:
        try:
            self._barrier.wait()
        except threading.BrokenBarrierError:
            return
        self.сошлась = True


def фразы(*names):
    return [{"phrase": n, "phrase_ru": f"{n} по-русски"} for n in names]


РАЗБОР = {"area": "Финтех", "topic_en": "fintech", "topic_ru": "финтех",
          "terms_en": ["agentic payments"]}


class Модель(LLM):
    """LLM, у которой ответы всех четырёх шагов заранее известны.

    `на_широком` зовётся на каждом заходе широкого списка (с номером захода,
    начиная с первого), `на_прессе` — на пресс-шаге. Через них тесты и ставят
    встречи.
    """

    def __init__(self, more: list[list] | None = None, press: list | None = None,
                 на_широком=None, на_прессе=None):
        super().__init__(api_key="k", folder="f", model="yandexgpt-5.1")
        self._more = list(more or [])
        self._press = list(press or [])
        self.на_широком = на_широком
        self.на_прессе = на_прессе
        self.широких = 0
        self._lock = threading.Lock()
        self.шаги: list[str] = []

    def complete_json(self, step, system, user, **kw):
        if system is self.PARSE_SYSTEM:
            return dict(РАЗБОР)
        if system is self.TERMS_SYSTEM:
            return {"terms_en": фразы("agentic payments", "tokenized deposits")}
        if system is self.TERMS_MORE_SYSTEM:
            with self._lock:
                self.широких += 1
                номер = self.широких
            if self.на_широком:
                self.на_широком(номер)
            with self._lock:
                self.шаги.append(f"широкий {номер}")
            return {"terms_en": self._more.pop(0) if self._more else []}
        if system is self.PRESS_SYSTEM:
            if self.на_прессе:
                self.на_прессе()
            with self._lock:
                self.шаги.append("пресса")
            return {"terms_en": list(self._press)}
        raise AssertionError(f"неожиданный шаг: {step}")


@pytest.fixture(autouse=True)
def без_бюджетов(monkeypatch):
    """Открытие бюджетов источников — не предмет этих тестов."""
    monkeypatch.setattr(llm_mod, "reset_news_budget", lambda: None)
    monkeypatch.setattr(llm_mod, "reset_science_budget", lambda: None)
    runctx.reset_all()
    yield
    runctx.reset_all()


# --------------------------------------------------------------------------
# 1. Разбор запроса: что теперь идёт одновременно
# --------------------------------------------------------------------------


def test_проверка_по_индексам_идёт_вместе_с_первым_заходом_широкого_списка(monkeypatch):
    """Сеть и модель ждут друг друга, а не стоят в очереди.

    Проверка по индексам — до сорока проб по OpenAlex и ленте новостей; на
    одной из шести областей замера она заняла 150 секунд. Состав пула фраз
    она не меняет, поэтому первый заход широкого списка можно начинать, не
    дожидаясь её.
    """
    встреча = Встреча("индексы ↔ первый заход")

    def проверка(pool, probe=None):
        встреча.отметиться()
        return [{"term": t, "hits": 1, "indexes": ["openalex"]} for t in pool]

    monkeypatch.setattr(llm_mod, "verify_terms", проверка)
    llm = Модель(more=[фразы("stablecoin settlement rails")],
                 на_широком=lambda номер: номер == 1 and встреча.отметиться())

    llm.parse_query("перспективные решения в финтехе", probe=lambda t: {"openalex": 1})

    assert встреча.сошлась, ("проверка по индексам и первый заход широкого списка "
                             "пошли по очереди, а не одновременно")


def test_пресс_шаг_идёт_вместе_с_оставшимися_заходами(monkeypatch):
    """Пресс-шаг спрашивает другое, поэтому ждать заходов ему незачем."""
    monkeypatch.setattr(llm_mod, "probe_enabled", lambda: False)
    встреча = Встреча("пресса ↔ второй заход")
    llm = Модель(more=[фразы("stablecoin settlement rails"), фразы("tokenized deposits")],
                 press=фразы("deepfake detection"),
                 на_широком=lambda номер: номер == 2 and встреча.отметиться(),
                 на_прессе=встреча.отметиться)

    llm.parse_query("перспективные решения в финтехе")

    assert встреча.сошлась, "пресс-шаг и второй заход широкого списка пошли по очереди"


def test_выдача_не_зависит_от_того_что_шаги_шли_параллельно(monkeypatch):
    """Состав и порядок списков — прежние: узкий, потом пресса, потом заходы.

    Параллельность не имеет права переставлять фразы: по началу широкого
    списка берут фразы источники с ограничением их числа.
    """
    monkeypatch.setattr(llm_mod, "probe_enabled", lambda: False)
    llm = Модель(more=[фразы("stablecoin settlement rails")],
                 press=фразы("deepfake detection"))

    data = llm.parse_query("перспективные решения в финтехе")

    n = len(data["terms_en"])
    assert data["terms_wide"][:n] == data["terms_en"]
    # пресс-формулировка стоит после узких фраз и широких стартовых фраз области
    from ws.llm import SEED_TERMS_WIDE
    хвост = data["terms_wide"][n:]
    assert "deepfake detection" in хвост
    assert хвост.index("deepfake detection") <= len(SEED_TERMS_WIDE.get(data.get("area"), []))
    assert "stablecoin settlement rails" in data["terms_wide"]
    assert data["terms_press"] == ["deepfake detection"]


def test_отказ_первого_захода_не_роняет_разбор(monkeypatch):
    """Первый заход теперь идёт в отдельном потоке — его отказ надо ловить там же."""
    monkeypatch.setattr(llm_mod, "probe_enabled", lambda: False)

    def падать(номер):
        if номер == 1:
            raise RuntimeError("модель не ответила")

    llm = Модель(more=[фразы("stablecoin settlement rails")],
                 press=фразы("deepfake detection"), на_широком=падать)

    data = llm.parse_query("перспективные решения в финтехе")

    # Разбор дожил до конца: узкий список на месте, пресс-шаг отработал.
    assert data["terms_en"][:2] == ["agentic payments", "tokenized deposits"]
    assert "deepfake detection" in data["terms_wide"]


def test_отказ_проверки_по_индексам_не_оставляет_поток_захода_висеть(monkeypatch):
    """Если сеть упала, ждать первый заход всё равно надо — и дождаться."""
    def проверка(pool, probe=None):
        raise RuntimeError("индексы недоступны")

    monkeypatch.setattr(llm_mod, "verify_terms", проверка)
    llm = Модель(more=[фразы("stablecoin settlement rails")])

    with pytest.raises(RuntimeError):
        llm.parse_query("финтех", probe=lambda t: {"openalex": 1})

    # Отправленный в пул заход обязан завершиться до выхода из шага: иначе на
    # стенде брошенные потоки копились бы от запроса к запросу и продолжали
    # тратить токены уже после того, как запрос снят.
    assert llm.шаги == ["широкий 1"]


# --------------------------------------------------------------------------
# 2. Потоки конвейера считают расход на свой запрос
# --------------------------------------------------------------------------


def документ(title: str, n: int) -> SourceDoc:
    return SourceDoc(title=title, url=f"https://example.org/{n}", published="2026-05-01",
                     source_name="RSS · Тестовое СМИ", source_type=NEWS, language="en",
                     trust_level=2, snippet=title, extra={})


class Лента:
    """Источник-заглушка: запоминает, чьим прогоном его позвали."""

    def __init__(self, docs):
        self.docs = list(docs)
        self.прогоны: list[str | None] = []

    def search(self, term, limit=20):
        run = runctx.current_run()
        self.прогоны.append(run.name if run else None)
        return list(self.docs)[:limit]


def test_сбор_документов_считает_расход_на_свой_запрос():
    """Потоки сбора идут через `runctx.bind`, иначе расход уходит в общий счёт."""
    источник = Лента([документ("agentic payments launch", 1)])
    runctx.begin("запрос жюри")

    stage2.harvest({"news": источник}, ["agentic payments"], 2025, None,
                   topic="fintech", terms_wide=["agentic payments"])

    assert источник.прогоны, "источник не спросили ни разу"
    assert set(источник.прогоны) == {"запрос жюри"}


def test_подтверждения_считают_расход_на_свой_запрос(monkeypatch):
    источник = Лента([документ("agentic payments in production", 2)])
    monkeypatch.setattr(stage2, "EVIDENCE_CACHE", _ПамятныйКэш())
    runctx.begin("запрос жюри")

    stage2.search_evidence({"news": источник}, "agentic payments")

    assert источник.прогоны, "источник не спросили ни разу"
    assert set(источник.прогоны) == {"запрос жюри"}


def test_без_прогона_ничего_не_ломается():
    """Офлайновые скрипты зовут сбор без прогона — это по-прежнему законно."""
    источник = Лента([документ("agentic payments launch", 3)])
    runctx.reset_all()

    docs = stage2.harvest({"news": источник}, ["agentic payments"], 2025, None,
                          topic="fintech", terms_wide=["agentic payments"])

    assert docs
    assert set(источник.прогоны) == {None}


class _ПамятныйКэш:
    """Кэш подтверждений в памяти: тест не должен зависеть от диска."""

    def __init__(self):
        self.data: dict[str, list[dict]] = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value
