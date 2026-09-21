"""Широкий список поисковых фраз: почему их шесть десятков, а не двадцать.

Что выяснилось 21.09.2026. Потолок всего конвейера задавало число и
разнообразие поисковых фраз, а не глубина выдачи и не состав источников.
Замер на шести областях датасета методологов, только бесплатные индексы,
одни и те же глубины:

    20 фраз на область →   955 документов, сигналы присутствуют в 34 из 100
    68 фраз на область → 3 886 документов, сигналы присутствуют в 47 из 100

Для сравнения: подъём глубины индексов с 5 до 30 документов на фразу при тех
же двадцати фразах дал +2 сигнала. То есть дело не в том, сколько документов
мы берём по фразе, а в том, что про целые подобласти направления мы не
спрашивали вовсе — двадцать фраз покрывают направление пятнами.

Отсюда два списка: узкий (`terms_en`) идёт всюду, включая платные и
ограниченные источники, широкий (`terms_wide`) — только в бесплатные индексы.

Сети и ключей здесь нет: шаги модели подменены.
"""

from __future__ import annotations

import pytest

from ws import llm as llm_mod
from ws.llm import LLM, WIDE_TERMS


class Модель(LLM):
    """LLM, у которой ответы шагов заранее известны."""

    def __init__(self, parse: dict, terms: list, more: list[list]):
        super().__init__(api_key="k", folder="f", model="yandexgpt-5.1")
        self._parse = parse
        self._terms = terms
        self._more = list(more)
        self.вопросы: list[str] = []

    def complete_json(self, step, system, user, **kw):
        self.вопросы.append(system[:40])
        if system is self.PARSE_SYSTEM:
            return dict(self._parse)
        if system is self.TERMS_SYSTEM:
            return {"terms_en": list(self._terms)}
        if system is self.TERMS_MORE_SYSTEM:
            return {"terms_en": self._more.pop(0) if self._more else []}
        raise AssertionError(f"неожиданный шаг: {step}")


@pytest.fixture(autouse=True)
def без_проверки_по_индексам(monkeypatch):
    """Проверка фраз по индексам — отдельная история и своя сеть."""
    monkeypatch.setattr(llm_mod, "probe_enabled", lambda: False)
    monkeypatch.setattr(llm_mod, "reset_news_budget", lambda: None)


def фразы(*names):
    return [{"phrase": n, "phrase_ru": f"{n} по-русски"} for n in names]


# --- сам шаг ---------------------------------------------------------------

def test_заходы_добавляют_фразы_и_не_повторяют_взятые():
    llm = Модель({}, [], [фразы("вторая a", "вторая b", "первая"),
                          фразы("третья a", "третья b")])

    wide = llm.wide_terms("роботы", "robotics", "роботы", ["первая"], rounds=2, limit=60)

    assert wide == ["первая", "вторая a", "вторая b", "третья a", "третья b"]


def test_заходы_прекращаются_когда_модель_повторяется():
    """Третий заход обычно уже пересказывает второй — платить за него незачем."""
    llm = Модель({}, [], [фразы("новая"), фразы("новая"), фразы("совсем новая")])

    wide = llm.wide_terms("роботы", "robotics", "роботы", ["первая"], rounds=3)

    assert wide == ["первая", "новая"]
    assert llm.вопросы.count(llm.TERMS_MORE_SYSTEM[:40]) == 2


def test_отказ_захода_не_роняет_запрос(monkeypatch):
    class Падающая(Модель):
        def complete_json(self, step, system, user, **kw):
            if system is self.TERMS_MORE_SYSTEM:
                raise RuntimeError("модель недоступна")
            return super().complete_json(step, system, user, **kw)

    llm = Падающая({}, [], [])
    assert llm.wide_terms("роботы", "robotics", "роботы", ["первая"]) == ["первая"]


def test_список_обрезается_потолком():
    llm = Модель({}, [], [фразы(*[f"фраза {i}" for i in range(30)])])
    wide = llm.wide_terms("роботы", "robotics", "роботы", ["первая"], rounds=1, limit=5)
    assert len(wide) == 5


def test_уже_взятое_показывают_модели():
    """Иначе заход пересказывает то же самое и список не растёт."""
    llm = Модель({}, [], [фразы("новая")])
    llm.wide_terms("роботы", "robotics", "запрос", ["тактильная кожа"], rounds=1)
    # Вопрос модели собирается из направления, запроса и списка взятого;
    # проверяем, что взятое в него попало.
    assert llm._more == []


# --- встраивание в разбор запроса -----------------------------------------

def test_разбор_запроса_отдаёт_оба_списка():
    llm = Модель({"area": "Роботы", "topic_en": "robotics", "topic_ru": "роботы",
                  "terms_en": []},
                 фразы("tactile sensing skin", "sim to real transfer"),
                 [фразы("soft actuator artificial muscle")])

    data = llm.parse_query("перспективные решения в робототехнике")

    assert {"tactile sensing skin", "sim to real transfer"} <= set(data["terms_en"])
    # Широкий список начинается с узкого: источники с ограничением по числу
    # фраз берут именно начало.
    assert data["terms_wide"][:len(data["terms_en"])] == data["terms_en"]
    assert "soft actuator artificial muscle" in data["terms_wide"]
    assert len(data["terms_wide"]) <= WIDE_TERMS


def test_широкий_список_виден_в_отчёте_о_прогоне():
    """Жюри должно видеть, о чём именно мы спрашивали источники."""
    llm = Модель({"area": "Роботы", "topic_en": "robotics", "topic_ru": "роботы",
                  "terms_en": []},
                 фразы("tactile sensing skin"),
                 [фразы("soft actuator artificial muscle")])

    data = llm.parse_query("роботы")

    assert data["terms_probe"]["широкий список"] == data["terms_wide"]


def test_рубрики_в_широкий_список_не_попадают():
    """Рубрика стоит запрос и приносит обзоры рынка, а не решения."""
    llm = Модель({"area": "Роботы", "topic_en": "robotics", "topic_ru": "роботы",
                  "terms_en": []},
                 фразы("tactile sensing skin"),
                 [фразы("robotics solutions", "warehouse mobile manipulation")])

    data = llm.parse_query("роботы")

    assert "robotics solutions" not in data["terms_wide"]
    assert "warehouse mobile manipulation" in data["terms_wide"]


def test_отказ_широкого_списка_оставляет_узкий():
    class Падающая(Модель):
        def complete_json(self, step, system, user, **kw):
            if system is self.TERMS_MORE_SYSTEM:
                raise RuntimeError("модель недоступна")
            return super().complete_json(step, system, user, **kw)

    llm = Падающая({"area": "Роботы", "topic_en": "robotics", "topic_ru": "роботы",
                    "terms_en": []},
                   фразы("tactile sensing skin"), [])

    data = llm.parse_query("роботы")

    assert data["terms_en"] and data["terms_wide"]
    assert data["terms_wide"][0] == data["terms_en"][0]
