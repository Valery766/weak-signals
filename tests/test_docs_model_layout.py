"""Раскладка «шаг → модель» одинакова в коде и в документах.

Правило проекта: выбор модели раскрывается жюри, поэтому таблица шагов в
`docs/methodology.md`, подсказки в `.env.example` и таблица переменных в
README обязаны называть ровно те модели, которые стоят в `ROLE_DEFAULTS`.
Разойтись это может незаметно: умолчание меняется в одной строке кода, а
документ продолжает называть прежнюю модель — так 20.09.2026 и случилось с
шагом карточек, где документы ещё называли Qwen3 235B после перехода на
Qwen3.6-35B. Тест ловит именно это, без сети и без ключей.

Числа замера (точность, секунды, рубли) тест не проверяет: их источник —
`docs/notes/2026-09-18-model-ab.md` и сырые файлы прогона, а не код.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ws.llm import (MODELS, ROLE_CARD, ROLE_CLASSIFY, ROLE_DEFAULTS, ROLE_ENV,
                    ROLE_EXTRACT, ROLE_HYP, ROLE_PARSE, ROLE_TERMS, ROLES, display_name)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

# Как шаг назван в таблице раскладки docs/methodology.md.
STEP_ROW = {
    ROLE_PARSE: "разбор запроса",
    ROLE_TERMS: "поисковые термины",
    ROLE_EXTRACT: "извлечение технологий",
    ROLE_CLASSIFY: "классификация кандидатов",
    ROLE_CARD: "карточки",
    ROLE_HYP: "гипотезы аналитика",
}
# Модель снимается 30.09.2026: с 27.09 она не используется по умолчанию.
# Явный override остаётся доступен; живое A/B на гипотезах не проводилось.
HEAVY = "qwen3-235b-a22b-fp8"
HEAVY_ROLES = set()


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def methodology() -> str:
    return text(DOCS / "methodology.md")


@pytest.fixture(scope="module")
def env_example() -> str:
    return text(ROOT / ".env.example")


@pytest.fixture(scope="module")
def readme() -> str:
    return text(ROOT / "README.md")


def table_row(body: str, name: str) -> list[str]:
    """Ячейки строки markdown-таблицы, начинающейся с `| <name> |`."""
    for line in body.splitlines():
        if line.startswith(f"| {name} |"):
            return [c.strip() for c in line.strip().strip("|").split("|")]
    raise AssertionError(f"в документе нет строки таблицы «{name}»")


def test_у_каждого_шага_есть_умолчание_из_каталога():
    """Умолчание шага — известная модель, иначе в лог уйдёт сырой идентификатор."""
    assert set(ROLE_DEFAULTS) == set(ROLES)
    for role, model in ROLE_DEFAULTS.items():
        assert model in MODELS, f"{role}: модель {model} не описана в MODELS"


def test_таблица_методики_называет_те_же_модели(methodology):
    """docs/methodology.md §6.1: «шаг → модель» — то же, что в ROLE_DEFAULTS."""
    for role, name in STEP_ROW.items():
        ожидаемо = display_name(ROLE_DEFAULTS[role])
        assert table_row(methodology, name)[1] == ожидаемо, (
            f"методика: на шаге «{name}» названа не {ожидаемо}")


def test_env_example_называет_те_же_модели(env_example):
    """Подсказки в `.env.example` не должны расходиться с умолчаниями кода."""
    for role, var in ROLE_ENV.items():
        строка = f"# {var}={ROLE_DEFAULTS[role]}"
        assert строка in env_example, f".env.example: нет строки «{строка}»"


def test_readme_называет_те_же_модели(readme):
    """Таблица переменных README: те же шаги в том же порядке и те же модели."""
    строки = [s for s in readme.splitlines() if "`WS_LLM_MODEL_PARSE`" in s]
    assert len(строки) == 1, "README: строка с переменными шагов должна быть одна"
    строка = строки[0]
    переменные, умолчания = строка.split("Умолчания:")
    умолчания = умолчания.split(". Первые пять", 1)[0]
    порядок = [ROLE_ENV[r] for r in ROLES]
    assert re.findall(r"`(WS_LLM_MODEL_[A-Z]+)`", переменные) == порядок
    assert re.findall(r"`([a-z0-9.\-]+)`", умолчания) == [ROLE_DEFAULTS[r] for r in ROLES]


def test_крупная_модель_не_используется_по_умолчанию(methodology, env_example, readme):
    """Retiring 235B упоминается в README только как override или замер таймаута."""
    assert {r for r, m in ROLE_DEFAULTS.items() if m == HEAVY} == HEAVY_ROLES
    for role, name in STEP_ROW.items():
        стоит = display_name(HEAVY) == table_row(methodology, name)[1]
        assert стоит == (role in HEAVY_ROLES), f"методика: «{name}» — {table_row(methodology, name)[1]}"
    for строка in env_example.splitlines():
        голая = строка.strip()
        if голая.startswith("#") or "=" not in голая:
            continue
        assert HEAVY not in голая, f".env.example: {голая} включает крупную модель"
    for строка in readme.splitlines():
        if "Qwen3 235B" in строка or HEAVY in строка:
            assert ("WS_LLM_TIMEOUT_S" in строка or "снимается 30.09.2026" in строка
                    or "идентификатор" in строка), f"README: {строка[:60]}…"


def test_readme_раскрывает_замену_без_живого_ab(readme):
    """Замена модели гипотез не должна описываться как измеренная победа."""
    assert "Умолчания — победители замера:" not in readme
    assert "гипотезы — замена ради совместимости" in readme
    assert "живое A/B на этом шаге не проводилось" in readme
    assert "30.09–14.10.2026" in readme
