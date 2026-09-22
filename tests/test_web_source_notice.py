"""Деградация источников должна быть видна жюри, а не только в логах.

Отказ источника выдачу не роняет: конвейер собирает ответ по остальным, и
внешне результат выглядит обычным — просто беднее. На стенде 20.09.2026 так
почти пропал Google News: за час 1 130 отказов, видных только в логах
контейнера. Жюри увидело бы подборку, собранную в основном по научным
источникам, и не узнало бы, почему она такая.

Поэтому в выдаче и в печатном отчёте есть плашка «Не все источники ответили».
Проверять её в браузере автотестами нечем (интерфейс собирается Vite, pytest
про TSX ничего не знает), поэтому тест, как и `test_web_report.py`, работает с
исходниками `web/` как с текстом — и отдельно стережёт **контракт**: имена
полей, которые кладёт Python, должны совпадать с теми, что читает TypeScript.
Именно на таком стыке ошибка и была бы незаметной — плашка просто молчала бы.

Сеть не нужна.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ws.sources import gnews, health

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "src"

# Ключи в ответе сервиса (их кладёт stage2 из ws.sources.health.Window).
WARNINGS_KEY = "предупреждения_источников"
SOURCES_KEY = "источники"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def notice() -> str:
    return read(WEB / "components" / "SourceNotice.tsx")


# --- контракт Python → TypeScript -----------------------------------------

def test_интерфейс_читает_то_же_поле_что_кладёт_питон(notice: str):
    """Плашка обязана смотреть ровно в тот ключ, который заполняет конвейер."""
    assert WARNINGS_KEY in notice


def test_типы_объявляют_оба_ключа():
    types = read(WEB / "types.ts")
    assert WARNINGS_KEY in types
    assert SOURCES_KEY in types


def test_все_поля_среза_объявлены_в_типах(tmp_path, monkeypatch):
    """Срез прогона и интерфейс не должны разъезжаться по именам полей.

    Здесь считается настоящий срез `Window.snapshot()` — со всеми полями,
    включая необязательные («причина», «ответов_из_старого_кэша»), — и каждое
    его имя ищется в `types.ts`.
    """
    health.reset()
    monkeypatch.setattr(gnews.time, "sleep", lambda _s: None)
    monkeypatch.setattr(gnews, "_pace", lambda: None)
    try:
        src = gnews.GoogleNews(languages=("en",))
        src.cache.dir = tmp_path
        src.stale_cache.dir = tmp_path

        window = health.Window()
        # Успех, затем отказ с откатом на просроченный кэш — так в срезе
        # появляются сразу все поля.
        src.health.ok()
        src.health.fail("HTTP 503")
        src.health.stale()

        row = window.snapshot()["gnews"]
        types = read(WEB / "types.ts")
        missing = [key for key in row if key not in types]
        assert not missing, f"в types.ts нет полей среза: {missing}"
    finally:
        health.reset()


def test_предупреждения_приходят_строками(tmp_path, monkeypatch):
    """Интерфейс печатает предупреждения как есть — значит это строки."""
    health.reset()
    try:
        window = health.Window()
        h = health.tracker("gnews", "Google News")
        for _ in range(health.FAIL_THRESHOLD):
            h.fail("HTTP 503")

        warnings = window.warnings()
        assert warnings
        assert all(isinstance(w, str) for w in warnings)
    finally:
        health.reset()


# --- где плашка показывается ----------------------------------------------

@pytest.mark.parametrize("page", ["pages/SearchPage.tsx", "pages/ReportPage.tsx"])
def test_плашка_есть_на_обеих_страницах(page: str):
    """И в живой выдаче, и в печатном отчёте — жюри смотрит и то и другое."""
    text = read(WEB / page)
    assert "SourceNotice" in text
    assert "components/SourceNotice" in text


def test_плашка_молчит_когда_всё_в_порядке(notice: str):
    """Пустой список предупреждений не должен рисовать пустую рамку."""
    assert "length === 0" in notice
    assert "return null" in notice


def test_плашка_переживает_печать():
    """В PDF-версии отчёта плашка обязана остаться: это часть честности выдачи."""
    css = read(WEB / "styles.css")
    assert ".source-notice" in css
    block = css[css.index("@media print"):]
    assert ".source-notice" in block


def test_плашка_объясняет_последствия(notice: str):
    """Жюри должно понять, что выдача не сломана, а собрана по остальным."""
    assert "по остальным источникам" in notice


# --- штатное отдельно от отказов ------------------------------------------

def routine_rx(notice: str) -> re.Pattern[str]:
    """Правило, по которому интерфейс отделяет штатные пометки от отказов."""
    m = re.search(r"const ROUTINE = /(.+?)/;", notice)
    assert m, "в SourceNotice.tsx не найдено правило отбора штатных пометок"
    return re.compile(m.group(1))


def test_штатное_не_красится_в_жёлтое(notice: str):
    """Выбранный бюджет обращений — не отказ, и тревожной плашки он не заслуживает.

    Бюджет Google News на пользовательский запрос выбирается почти всегда:
    он затем и задан, чтобы один вопрос жюри не закрыл адрес стенда до конца
    экспертизы. Пока эта строка шла жёлтым вместе с настоящими отказами,
    плашка «не все источники ответили» горела на каждом запросе и читалась
    как поломка сервиса. Слова берём те же, что пишет `health.warnings()`.
    """
    health.reset()
    try:
        window = health.Window()
        h = health.tracker("gnews", "Google News")
        h.ok()
        h.limited("бюджет запроса")
        h.stale()

        warnings = window.warnings()
        assert warnings, "штатная пометка должна попадать в предупреждения прогона"
        rx = routine_rx(notice)
        assert all(rx.search(w) for w in warnings), (
            f"интерфейс не признал штатными строки: {warnings}"
        )
    finally:
        health.reset()


def test_настоящий_отказ_остаётся_жёлтым(notice: str):
    """А вот молчащий источник обязан быть виден тревожной плашкой."""
    health.reset()
    try:
        window = health.Window()
        h = health.tracker("crossref", "Crossref")
        for _ in range(health.FAIL_THRESHOLD):
            h.fail("HTTP 503")

        warnings = window.warnings()
        rx = routine_rx(notice)
        assert warnings and not any(rx.search(w) for w in warnings), (
            f"отказ источника принят за штатную работу: {warnings}"
        )
    finally:
        health.reset()


def test_заголовки_обеих_плашек_на_месте(notice: str):
    """Жёлтая говорит об ошибках, серая — просто сведения; обе с пояснением."""
    assert "Часть источников отвечала с ошибками" in notice
    assert "Сведения об источниках" in notice
    assert "source-notice--info" in notice, "у спокойной плашки должен быть свой вид"


def test_спокойная_плашка_не_жёлтая():
    """Серый вид — это отдельное правило в стилях, а не оттенок жёлтого."""
    css = read(WEB / "styles.css")
    assert ".source-notice--info" in css
