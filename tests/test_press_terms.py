"""Пресс-формулировки поисковых фраз: как об области пишут издания.

Почему этот шаг появился. Замер 21.09.2026 на финтехе (655 собранных
документов, 17 сигналов заказчика): в корпусе присутствовали 9 сигналов, а у
СЕМИ из восьми отсутствующих в нём не было ни названия концепта, ни единого
упоминания компаний-исполнителей. Потолок был в сборе, а не в извлечении.

Причина — в том, КАК мы спрашиваем. И узкий, и широкий списки модель пишет
тематически («onboarding protection», «voice AI agents», «onchain scoring»),
а пресса пишет принятыми в отрасли названиями ниш («deepfake detection»,
«liveness check», «liability insurance for AI», «core banking»). Прямая
проверка в ленте новостей: по тематической формулировке тех же сигналов не
находится ничего, по пресс-формулировке — заметки отраслевых изданий.

Отсюда отдельный шаг `press_terms`: вопрос к модели другой — не «какие ещё
подобласти есть», а «какими словами об этом пишут заголовки за последний год
и какие продуктовые категории появились недавно».

Главное ограничение, которое здесь же и проверяется: пресс-фразы живут
ТОЛЬКО в широком списке и не удлиняют его. Узкий список (`terms_en`) не
меняется вовсе — а именно он уходит в Google News, в Яндекс.Поиск и в
венчурную прессу, где число фраз ограничено (`stage2.HARVEST_TERM_LIMIT`).

Сети и ключей здесь нет: шаги модели подменены.
"""

from __future__ import annotations

import pytest

from ws import llm as llm_mod
from ws import stage2
from ws.llm import (CATEGORY_TAIL, LLM, PRESS_TERMS, RUBRIC_TAIL, WIDE_TERMS,
                    is_rubric, ru_form)


class Модель(LLM):
    """LLM, у которой ответы всех четырёх шагов заранее известны."""

    def __init__(self, parse: dict | None = None, terms: list | None = None,
                 more: list[list] | None = None, press: list | None = None):
        super().__init__(api_key="k", folder="f", model="yandexgpt-5.1")
        self._parse = parse or {}
        self._terms = terms or []
        self._more = list(more or [])
        self._press = press or []
        self.шаги: list[str] = []
        self.вопросы: list[str] = []

    def complete_json(self, step, system, user, **kw):
        self.вопросы.append(user)
        if system is self.PARSE_SYSTEM:
            self.шаги.append("разбор")
            return dict(self._parse)
        if system is self.TERMS_SYSTEM:
            self.шаги.append("узкие")
            return {"terms_en": list(self._terms)}
        if system is self.TERMS_MORE_SYSTEM:
            self.шаги.append("широкие")
            return {"terms_en": self._more.pop(0) if self._more else []}
        if system is self.PRESS_SYSTEM:
            self.шаги.append("пресса")
            return {"terms_en": list(self._press)}
        raise AssertionError(f"неожиданный шаг: {step}")


@pytest.fixture(autouse=True)
def без_проверки_по_индексам(monkeypatch):
    """Проверка фраз по индексам — отдельная история и своя сеть."""
    monkeypatch.setattr(llm_mod, "probe_enabled", lambda: False)
    monkeypatch.setattr(llm_mod, "reset_news_budget", lambda: None)


def фразы(*names):
    return [{"phrase": n, "phrase_ru": f"{n} по-русски"} for n in names]


def разбор(**kw):
    """Разбор запроса без заготовленного списка области.

    Область «другое» взята намеренно: у шести известных областей в узкий
    список подмешиваются заготовки (`SEED_TERMS`), и по номерам мест в списке
    тогда ничего не видно. Отдельный тест ниже проверяет, что с заготовками
    порядок тот же.
    """
    return {"area": "энергетика", "topic_en": "fintech", "topic_ru": "финтех",
            "terms_en": [], **kw}


# --- сам шаг ---------------------------------------------------------------

def test_шаг_отдаёт_фразы_и_запоминает_русские_формулировки():
    """Русская формулировка нужна ниже по течению — в русских источниках."""
    llm = Модель(press=фразы("deepfake detection", "core banking"))

    press = llm.press_terms("финтех", "fintech", "перспективный финтех")

    assert press == ["deepfake detection", "core banking"]
    assert ru_form("core banking") == "core banking по-русски"


def test_уже_взятые_фразы_показывают_модели():
    """Иначе шаг пересказывает тематический список теми же словами."""
    llm = Модель(press=фразы("deepfake detection"))

    llm.press_terms("финтех", "fintech", "финтех", taken=["onboarding protection"])

    assert "onboarding protection" in llm.вопросы[0]


def test_шаг_обрезается_своим_потолком():
    """Ширину списка задаёт WIDE_TERMS; пресс-шаг не может занять его весь."""
    llm = Модель(press=фразы(*[f"фраза {i}" for i in range(40)]))

    assert len(llm.press_terms("финтех", "fintech", "финтех")) == PRESS_TERMS
    assert len(llm.press_terms("финтех", "fintech", "финтех", limit=5)) == 5


def test_выключенный_шаг_не_ходит_к_модели():
    """WS_PRESS_TERMS=0 — рычаг на случай, если замер придётся повторить."""
    llm = Модель(press=фразы("deepfake detection"))

    assert llm.press_terms("финтех", "fintech", "финтех", limit=0) == []
    assert llm.шаги == []


def test_дубли_внутри_ответа_не_занимают_мест():
    llm = Модель(press=фразы("deepfake detection", "Deepfake Detection", "core banking"))

    assert llm.press_terms("финтех", "fintech", "финтех") == ["deepfake detection",
                                                              "core banking"]


# --- встраивание в разбор запроса -----------------------------------------

def test_пресс_формулировки_попадают_в_широкий_список():
    llm = Модель(разбор(), фразы("agentic payments"),
                 [фразы("stablecoin settlement rails")],
                 фразы("deepfake detection", "core banking"))

    data = llm.parse_query("перспективные решения в финтехе")

    assert "deepfake detection" in data["terms_wide"]
    assert "core banking" in data["terms_wide"]
    assert data["terms_press"] == ["deepfake detection", "core banking"]


def test_широкий_список_начинается_с_узкого_а_пресс_фразы_идут_следом():
    """Источники с ограничением по числу фраз берут начало списка."""
    llm = Модель(разбор(), фразы("agentic payments"),
                 [фразы("stablecoin settlement rails")],
                 фразы("deepfake detection"))

    data = llm.parse_query("финтех")

    n = len(data["terms_en"])
    assert data["terms_en"] == ["agentic payments"]
    assert data["terms_wide"][:n] == data["terms_en"]
    # пресс-формулировка стоит после узких фраз и широких стартовых фраз области
    from ws.llm import SEED_TERMS_WIDE
    хвост = data["terms_wide"][n:]
    assert "deepfake detection" in хвост
    assert хвост.index("deepfake detection") <= len(SEED_TERMS_WIDE.get(data.get("area"), []))
    assert data["terms_wide"].index("deepfake detection") < \
        data["terms_wide"].index("stablecoin settlement rails")


def test_с_заготовками_области_порядок_тот_же():
    """У шести известных областей узкий список длиннее — из него и заготовки."""
    llm = Модель({"area": "Финтех", "topic_en": "fintech", "topic_ru": "финтех",
                  "terms_en": []},
                 фразы("agentic payments"), [], фразы("deepfake detection"))

    data = llm.parse_query("финтех")

    n = len(data["terms_en"])
    assert n > 1                                   # заготовки области на месте
    assert data["terms_wide"][:n] == data["terms_en"]
    # пресс-формулировка стоит после узких фраз и широких стартовых фраз области
    from ws.llm import SEED_TERMS_WIDE
    хвост = data["terms_wide"][n:]
    assert "deepfake detection" in хвост
    assert хвост.index("deepfake detection") <= len(SEED_TERMS_WIDE.get(data.get("area"), []))


def test_пресс_фразы_виден_в_отчёте_о_прогоне():
    """Жюри должно видеть, о чём именно мы спрашивали источники."""
    llm = Модель(разбор(), фразы("agentic payments"), [], фразы("deepfake detection"))

    data = llm.parse_query("финтех")

    assert data["terms_probe"]["пресс-формулировки"] == ["deepfake detection"]


def test_шаг_вызывается_ровно_один_раз_на_запрос():
    """Стоимость правки — один вызов модели, и это видно в тесте."""
    llm = Модель(разбор(), фразы("agentic payments"),
                 [фразы("stablecoin settlement rails"), фразы("tokenized deposits")],
                 фразы("deepfake detection"))

    llm.parse_query("финтех")

    assert llm.шаги.count("пресса") == 1


def test_отказ_шага_не_роняет_разбор():
    class Падающая(Модель):
        def complete_json(self, step, system, user, **kw):
            if system is self.PRESS_SYSTEM:
                raise RuntimeError("модель недоступна")
            return super().complete_json(step, system, user, **kw)

    llm = Падающая(разбор(), фразы("agentic payments"),
                   [фразы("stablecoin settlement rails")], [])

    data = llm.parse_query("финтех")

    assert data["terms_en"] and data["terms_wide"]
    assert data["terms_press"] == []
    assert "stablecoin settlement rails" in data["terms_wide"]


def test_рубрики_из_пресс_шага_в_поиск_не_идут():
    """Рубрика стоит запрос и приносит обзоры рынка, а не решения."""
    llm = Модель(разбор(), фразы("agentic payments"), [],
                 фразы("fintech solutions", "deepfake detection"))

    data = llm.parse_query("финтех")

    assert "fintech solutions" not in data["terms_wide"]
    assert "deepfake detection" in data["terms_wide"]


# --- стоимость: платные и ограниченные источники ---------------------------

def test_узкий_список_и_русские_формулировки_от_пресс_шага_не_меняются():
    """Узкий список уходит в Google News, Яндекс.Поиск и венчурную прессу.

    Пресс-шаг не имеет права его тронуть: иначе правка оплачивалась бы
    дневным запасом обращений ленты и рублями за веб-поиск.
    """
    аргументы = (разбор(), фразы("agentic payments", "tokenized deposits"),
                 [фразы("stablecoin settlement rails")])
    без = Модель(*аргументы, [])
    с_прессой = Модель(*аргументы, фразы("deepfake detection", "core banking"))

    было = без.parse_query("финтех")
    стало = с_прессой.parse_query("финтех")

    assert стало["terms_en"] == было["terms_en"]
    assert стало["terms_ru"] == было["terms_ru"]


def test_пресс_фразы_вытесняют_хвост_тематических_а_список_не_растёт():
    """Потолок широкого списка прежний — бесплатные индексы не грузим сильнее."""
    тематические = фразы(*[f"тематическая {i}" for i in range(WIDE_TERMS + 10)])
    пресса = фразы(*[f"пресс-фраза {i}" for i in range(PRESS_TERMS)])

    без = Модель(разбор(), фразы("agentic payments"), [list(тематические)], [])
    с_прессой = Модель(разбор(), фразы("agentic payments"), [list(тематические)],
                       list(пресса))

    было = без.parse_query("финтех")
    стало = с_прессой.parse_query("финтех")

    assert len(было["terms_wide"]) == len(стало["terms_wide"]) == WIDE_TERMS
    assert len(стало["terms_press"]) == PRESS_TERMS
    # Вытеснен именно хвост тематического списка, а не его начало.
    n = len(стало["terms_en"])
    assert стало["terms_wide"][n:n + PRESS_TERMS] == [p["phrase"] for p in пресса]
    assert стало["terms_wide"][n + PRESS_TERMS] == было["terms_wide"][n]


class Recorder:
    """Источник-заглушка: запоминает запросы, отдаёт по документу на запрос."""

    def __init__(self, doc, name):
        self.doc = doc
        self.name = name
        self.queries: list[str] = []

    def search(self, term, limit=20):
        self.queries.append(term)
        slug = "".join(ch if ch.isalnum() else "-" for ch in term)
        return [self.doc(f"{self.name}: {term}", url=f"https://{self.name}.test/{slug}")]


def test_ограниченные_источники_пресс_фраз_не_получают(doc, monkeypatch):
    """Проверка того же ограничения на самом сборе, а не на списках.

    Узкий список длиннее, чем потолок фраз у Яндекс.Поиска и у венчурной
    прессы, поэтому пресс-фразы до них физически не доходят: они стоят в
    широком списке после узкого, а эти два источника берут начало списка.
    """
    monkeypatch.setattr(stage2, "WAVE2", {})
    monkeypatch.setattr(stage2, "HARVEST_TERM_LIMIT", {"gnews": 0, "yandex": 2, "press": 2})
    источники = {k: Recorder(doc, k) for k in ("yandex", "press", "techcrunch")}
    узкие = ["узкая одна", "узкая две"]
    широкие = узкие + ["пресс-фраза", "тематическая"]

    stage2.harvest(источники, узкие, 2025, terms_ru=[], terms_wide=широкие)

    assert set(источники["yandex"].queries) == set(узкие)
    assert set(источники["press"].queries) == set(узкие)
    # Бесплатному архиву лишняя фраза стоит одного быстрого запроса.
    assert set(источники["techcrunch"].queries) == set(широкие)


# --- фильтр рубрик: продуктовые категории прессы ---------------------------

def test_продуктовая_категория_прессы_не_считается_рубрикой():
    """«spend management» — категория, под которой работают компании.

    До правки фильтр снимал любую короткую фразу с хвостом-обёрткой, то есть
    выбрасывал ровно те формулировки, ради которых заведён пресс-шаг.
    """
    assert not is_rubric("spend management", categories=True)
    assert not is_rubric("KYC automation", categories=True)
    assert not is_rubric("warehouse automation", categories=True)
    assert not is_rubric("AI spend management", categories=True)


def test_в_узком_списке_снисхождения_нет():
    """Там каждая оставленная фраза оплачивается проверкой по индексам.

    Узкий список — единственный, который уходит в Google News, Яндекс.Поиск
    и венчурную прессу, поэтому пул его кандидатов не имеет права расти.
    """
    assert is_rubric("spend management")
    assert is_rubric("KYC automation")


def test_рубрику_с_тем_же_хвостом_фильтр_по_прежнему_снимает():
    """Отличие — есть ли в голове фразы что-то своё."""
    assert is_rubric("data management", categories=True)     # «data» — общее слово
    assert is_rubric("cloud automation", categories=True)    # «cloud» — общее слово
    assert is_rubric("ai powered automation", categories=True)
    assert is_rubric("payment analytics", ("payment", "fintech"), categories=True)


def test_прежние_рубрики_снимаются_как_и_раньше():
    for categories in (False, True):
        assert is_rubric("energy storage solutions", ("energy",), categories)
        assert is_rubric("smart grid technologies", (), categories)
        assert is_rubric("metamaterials applications", (), categories)
        assert is_rubric("robotics solutions", ("robotics",), categories)
        assert not is_rubric("robot fleet orchestration software", (), categories)


def test_список_категорийных_хвостов_внутри_списка_обёрток():
    """Слово, которого нет в RUBRIC_TAIL, фильтр и так не снимает."""
    assert CATEGORY_TAIL <= RUBRIC_TAIL
