"""Страница-отчёт и её печатная версия.

ТЗ требует, чтобы страница-инсайт читалась как документ-отчёт и печаталась в
PDF, поэтому у неё есть обязательный состав: шапка с запросом, датой, моделями
и счётчиками; таблица ТОП с баллом и стадией; по каждому сигналу — описание,
преимущество, кейс, объяснение, оценки из аналитических отчётов и источники
с датой, типом, языком, уровнем доверия и пометкой «автоперевод»; отдельный
блок исключённых с причинами; блок «как считалась оценка».

Проверять это в браузере в автотестах нечем (интерфейс собирается Vite, а
pytest про TSX ничего не знает), поэтому тест работает с исходниками `web/`
как с текстом и с реальным ответом сервиса как с контрактом:
`tests/data/report_stage2.json` — выдержка из боевого прогона
`~/weak-signals-data/results3/run1.json`, на котором отчёт и проверялся глазами.
Сеть не нужна ни на одном шаге.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "src"
FIXTURE = Path(__file__).resolve().parent / "data" / "report_stage2.json"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def report() -> str:
    return read(WEB / "pages" / "ReportPage.tsx")


@pytest.fixture(scope="module")
def styles() -> str:
    return read(WEB / "styles.css")


@pytest.fixture(scope="module")
def print_css(styles: str) -> str:
    """Только то, что внутри `@media print { … }` — остальное к печати не относится."""
    start = styles.index("@media print")
    depth = 0
    for i in range(styles.index("{", start), len(styles)):
        if styles[i] == "{":
            depth += 1
        elif styles[i] == "}":
            depth -= 1
            if depth == 0:
                return styles[start:i + 1]
    raise AssertionError("блок @media print не закрыт")


def css_rules(css: str) -> list[tuple[list[str], str]]:
    """CSS → список правил: (селекторы, тело). Комментарии выброшены."""
    css = re.sub(r"/\*.*?\*/", " ", css, flags=re.S)
    out: list[tuple[list[str], str]] = []
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        selectors = [s.strip() for s in match.group(1).split(",")]
        selectors = [s for s in selectors if s and not s.startswith("@")]
        if selectors:
            out.append((selectors, match.group(2)))
    return out


def declarations(css: str, selector: str) -> str:
    """Объявления всех правил ровно для этого селектора (а не для похожего)."""
    return " ".join(body for selectors, body in css_rules(css) if selector in selectors)


def test_long_merged_names_wrap_at_desktop_width(styles: str):
    screen = styles.split("@media (max-width:")[0]
    # The desktop rule must not depend on a mobile breakpoint.
    rule = next(body for selectors, body in css_rules(styles)
                if ".report-facts .pill" in selectors and "max-width: 100%" in body)
    assert "white-space: normal" in rule
    assert "overflow-wrap: anywhere" in rule
    assert styles.index(rule) < styles.index("@media print")


@pytest.fixture(scope="module")
def result() -> dict:
    return json.loads(read(FIXTURE))


@pytest.fixture(scope="module")
def web_sources() -> str:
    """Все исходники интерфейса одной строкой: состав блоков собран из компонентов."""
    return "\n".join(read(p) for p in sorted(WEB.rglob("*.tsx")) + sorted(WEB.rglob("*.ts")))


# --------------------------------------------------------------------------
# 1. Состав документа
# --------------------------------------------------------------------------


@pytest.mark.parametrize("heading", [
    "Сводка запроса",
    "ТОП-",
    "Исключённые кандидаты",
    "Как считалась оценка",
])
def test_отчёт_состоит_из_разделов_документа(report: str, heading: str):
    assert heading in report, f"в отчёте нет раздела «{heading}»"


@pytest.mark.parametrize("field", [
    "Дата формирования",
    "Номер задания",
    "Модель карточек",
    "Модели в работе",
    "Классификатор",
    "Время поиска",
    "Адрес отчёта",
])
def test_шапка_содержит_реквизиты_запроса(report: str, field: str):
    """ТЗ: шапка с запросом, датой, моделями и счётчиками."""
    assert field in report, f"в шапке отчёта нет реквизита «{field}»"


@pytest.mark.parametrize("label", [
    "документов обработано",
    "источников",
    "кандидатов",
    "признано сигналами",
    "исключено с причиной",
    "с уверенностью > 75 %",
    "время поиска",
])
def test_шапка_содержит_счётчики(report: str, label: str):
    assert label in report, f"в шапке отчёта нет счётчика «{label}»"


def test_счётчик_признанных_не_называется_длиной_топ(report: str, web_sources: str):
    """«Признано сигналами» — это ТОП плюс раздел ниже ТОП, а не длина ТОП.

    До 21.09.2026 счётчик назывался «включено в ТОП» и показывал число
    кандидатов, прошедших правила: при 24 прошедших и 15 местах жюри читало
    «включено в ТОП: 24» над пятнадцатью карточками.
    """
    assert "включено в ТОП" not in web_sources


@pytest.mark.parametrize("часть", ["alsoRows(", "AlsoIncludedTable", "alsoHeading("])
def test_отчёт_показывает_раздел_ниже_топ(report: str, часть: str):
    """Позиции 16–N стоят в документе-отчёте той же таблицей, что на странице поиска."""
    assert часть in report, f"в отчёте нет части раздела ниже ТОП: {часть}"


def test_раздел_ниже_топ_объясняет_почему_нет_карточек(web_sources: str):
    assert "Также признаны слабыми сигналами" in web_sources
    assert "ТЗ требует карточку только для ТОП-15" in web_sources


def test_мок_согласован_со_счётчиками():
    """Мок — образец ответа для разработки интерфейса: числа в нём обязаны сходиться."""
    мок = json.loads(read(WEB.parent / "mock" / "result.json"))
    stats, ниже = мок["stats"], мок.get("also_included") or []
    assert ниже, "в моке должен быть раздел ниже ТОП — по нему верстается интерфейс"
    assert stats["included"] == len(мок["trends"]) + len(ниже)
    assert stats.get("also_included") == len(ниже)


@pytest.mark.parametrize("column", ["Балл", "Стадия", "Тренд", "Вероятность"])
def test_таблица_топ_показывает_балл_и_стадию(column: str):
    """ТЗ: таблица ТОП с баллом и стадией."""
    top = read(WEB / "components" / "ReportTopTable.tsx")
    assert f"<th>{column}</th>" in top or f'className="num">{column}</th>' in top, column


@pytest.mark.parametrize("block", [
    "Описание",
    "Потенциальное преимущество",
    "Кейс",
    "Почему это слабый сигнал",
    "Оценки в аналитических отчётах",
])
def test_у_сигнала_есть_все_текстовые_блоки_тз(block: str):
    cards = read(WEB / "components" / "CardBlocks.tsx")
    assert f"'{block}'" in cards or f">{block}<" in cards or f"{block}</h4>" in cards, block


@pytest.mark.parametrize("column", ["Название", "Дата", "Тип", "Источник", "Язык", "Доверие"])
def test_таблица_источников_содержит_метаданные_тз(column: str):
    """У каждого источника: название, ссылка, дата, тип, язык, уровень доверия."""
    docs = read(WEB / "components" / "DocumentsTable.tsx")
    assert f"<th>{column}</th>" in docs, f"в таблице источников нет колонки «{column}»"


def test_иностранные_документы_помечаются_автопереводом():
    docs = read(WEB / "components" / "DocumentsTable.tsx")
    cards = read(WEB / "components" / "CardBlocks.tsx")
    assert "auto_translated" in docs and "tag-auto" in docs
    assert "автоперевод" in cards


def test_исключённые_показываются_с_причиной(report: str):
    assert "ExcludedTable" in report
    excluded = read(WEB / "components" / "ExcludedTable.tsx")
    assert "Причина исключения" in excluded


@pytest.mark.parametrize("fragment", [
    "стадия (1–4) + тренд (1–3)",   # из чего складывается балл
    "Порог",                         # порог классификатора
    "Уровни доверия источников",     # шкала 1–4
    "Почему кандидаты отсеиваются",  # правила исключения
])
def test_блок_как_считалась_оценка_объясняет_числа(fragment: str):
    method = read(WEB / "components" / "ScoreMethod.tsx")
    assert fragment in method, f"в блоке «как считалась оценка» нет пункта «{fragment}»"


# --------------------------------------------------------------------------
# 2. Контракт с ответом сервиса
# --------------------------------------------------------------------------


def test_оговорки_карточки_читаются_из_ответа_сервиса(result: dict, web_sources: str):
    """Регресс: сервис кладёт оговорки ВНУТРЬ card, а не на сам сигнал.

    До 20.09 интерфейс читал только `trend.card_warnings`, которого в ответе
    нет, и все оговорки терялись — в отчёте для жюри это прямая потеря
    честности. Читать нужно оба места.
    """
    trend = result["trends"][0]
    assert trend["card"]["card_warnings"], "фикстура должна содержать оговорки внутри card"
    assert "card_warnings" not in trend, "в ответе сервиса оговорок на сигнале нет"
    assert "trend.card?.card_warnings" in web_sources
    assert "trend.card_warnings" in web_sources


def test_оговорки_попадают_в_отчёт_отдельным_блоком(report: str):
    cards = read(WEB / "components" / "CardBlocks.tsx")
    assert "CardWarningsBlock" in report
    assert "Оговорки сервиса к тексту" in cards


def test_все_поля_карточки_разбираются_интерфейсом(result: dict):
    """Каждое непустое поле карточки из боевого ответа должно быть показано.

    Появится в карточке новое поле — тест упадёт, и отчёт придётся дополнить,
    а не молча его потерять. Подписи блоков проверяет отдельный тест выше.
    """
    cards = read(WEB / "components" / "CardBlocks.tsx")
    for trend in result["trends"]:
        for key, value in trend["card"].items():
            if not value:
                continue
            used = f"'{key}'" in cards or f".{key}" in cards
            assert used, f"поле карточки «{key}» интерфейс не показывает"


def test_метаданные_документов_из_ответа_показаны(result: dict, web_sources: str):
    docs = read(WEB / "components" / "DocumentsTable.tsx")
    required = {"title", "url", "published", "source_type", "source_name", "language", "trust_level"}
    present = {k for t in result["trends"] for d in t["documents"] for k in d}
    assert required <= present, "в ответе сервиса не хватает метаданных источника"
    for key in required:
        assert f"doc.{key}" in docs, f"колонка «{key}» в таблице источников не выводится"
    assert "summary_ru" in docs or "summary_ru" in web_sources


def test_счётчики_отчёта_берутся_из_stats(result: dict, report: str):
    for key in ("documents", "sources_used", "candidates", "included", "excluded", "confident_75"):
        assert key in result["stats"], f"в stats нет {key}"
        assert f"stats?.{key}" in report, f"счётчик {key} в отчёте не выводится"


def test_тайминги_шагов_показываются_если_пришли(result: dict):
    assert result["stats"]["timings"], "фикстура должна содержать тайминги шагов"
    method = read(WEB / "components" / "ScoreMethod.tsx")
    assert "timings" in method and "Сколько заняли шаги" in method


def test_журнал_моделей_сворачивается_по_моделям(result: dict):
    """ТЗ: выбор модели раскрывается и логируется — в отчёте это отдельная таблица."""
    models = {e["model"] for e in result["model_log"]}
    assert len(models) >= 2, "в боевом прогоне участвует больше одной модели"
    method = read(WEB / "components" / "ScoreMethod.tsx")
    assert "modelsUsed" in method and "Какие модели участвовали" in method


# --------------------------------------------------------------------------
# 3. Печать в PDF
# --------------------------------------------------------------------------


def test_печать_задаёт_лист_и_поля(styles: str):
    page = re.search(r"@page\s*\{([^}]*)\}", styles)
    assert page, "правило @page не задано — PDF получится с браузерными полями"
    body = page.group(1)
    assert "A4" in body and "margin" in body


@pytest.mark.parametrize("selector", [".nav", ".report__actions", ".no-print", ".disclosure"])
def test_печать_убирает_элементы_интерфейса(print_css: str, selector: str):
    hidden = print_css[:print_css.index("}")]
    assert selector in hidden, f"{selector} остаётся в распечатке"
    assert "display: none !important" in print_css


def test_печать_задаёт_читаемый_кегль(print_css: str):
    size = re.search(r"body\s*\{[^}]*font-size:\s*([\d.]+)pt", print_css)
    assert size, "кегль печати не задан в пунктах"
    assert 9.5 <= float(size.group(1)) <= 12, f"кегль {size.group(1)}pt читается плохо"
    assert "line-height" in print_css


@pytest.mark.parametrize("selector", [
    ".report-signal__top",
    ".block",
    "table.grid tr",
])
def test_печать_не_рвёт_карточки(print_css: str, selector: str):
    """Карточка, блок текста и строка таблицы не должны разрываться между листами."""
    body = declarations(print_css, selector)
    assert body, f"для {selector} нет правила печати"
    assert "break-inside: avoid" in body, selector


def test_печать_повторяет_шапку_таблицы(print_css: str):
    assert "display: table-header-group" in print_css


def test_печать_показывает_адреса_ссылок(print_css: str):
    assert "a[href^='http']::after" in print_css
    assert "attr(href)" in print_css
    # Якоря внутри документа адрес не печатают — иначе таблица ТОП зарастёт «#signal-1».
    assert "a[href^='#']::after" in print_css


def test_колонтитул_печати_с_адресом_сервиса_и_номером_задания(report: str):
    footer = read(WEB / "components" / "PrintFooter.tsx")
    assert "PrintFooter" in report, "колонтитул не подключён к отчёту"
    assert "jobId" in footer, "в колонтитуле нет номера задания"
    assert "SERVICE_URL" in footer or "SERVICE_HOST" in footer


def test_колонтитул_повторяется_листом_а_не_перекрывает_текст(print_css: str, report: str):
    """Регресс: `position: fixed` повторяет колонтитул, но места под него не оставляет.

    На боевом прогоне run1 (13 сигналов, 48 листов) последние строки листов 1,
    4, 40 и 45 уходили под колонтитул. Документ завёрнут в таблицу-лист, а
    колонтитул лежит в её `tfoot`: браузер повторяет `tfoot` на каждом листе и
    резервирует под него место.
    """
    assert "PrintSheet" in report, "тело отчёта не завёрнуто в лист с колонтитулом"
    sheet = read(WEB / "components" / "PrintFooter.tsx")
    assert "<tfoot>" in sheet and "<tbody>" in sheet, "колонтитул должен лежать в tfoot листа"
    assert "display: table-footer-group" in declarations(print_css, ".sheet > tfoot")
    assert "display: table-row-group" in declarations(print_css, ".sheet > tbody")
    assert "position: fixed" not in declarations(print_css, ".print-footer"), (
        "колонтитул на position: fixed перекрывает текст внизу листа"
    )


def test_колонтитул_скрыт_на_экране(styles: str):
    screen = styles[:styles.index("@media print")]
    assert "display: none" in declarations(screen, ".print-footer")


def test_лист_не_меняет_вёрстку_экрана(styles: str):
    """На экране таблица-обёртка разложена блоками — страница выглядит как раньше."""
    screen = styles[:styles.index("@media print")]
    rules = [sel for sel, body in css_rules(screen) if "display: block" in body]
    assert any(".sheet" in " ".join(sel) for sel in rules), (
        "на экране .sheet должна вести себя как обычный блок"
    )


def test_печать_разрешает_переносить_таблицу_источников(print_css: str):
    """Таблица источников длиннее листа: запрет разрыва гнал её целиком дальше.

    Из-за общего правила «.block не рвать» перед длинными списками источников
    оставалась пустая треть листа (run1: листы 4 и 12 до правки). Строки
    таблицы по-прежнему неразрывны, а шапка повторяется.
    """
    body = declarations(print_css, ".block--docs")
    assert "break-inside: auto" in body, "таблица источников должна переноситься между листами"
    assert "break-inside: avoid" in declarations(print_css, "table.grid tr")


def test_адрес_сервиса_совпадает_с_доменом_стенда():
    """Колонтитул обязан вести на тот же стенд, который развёрнут для жюри."""
    config = read(WEB / "config.ts")
    host = re.search(r"SERVICE_HOST\s*=\s*'([^']+)'", config)
    assert host, "в config.ts не задан адрес сервиса"
    caddy = read(ROOT / "deploy" / "Caddyfile")
    assert host.group(1) in caddy, f"{host.group(1)} не совпадает с доменом из deploy/Caddyfile"


def test_модель_карточек_одна_и_та_же_на_странице_поиска_и_в_отчёте(report: str):
    """«Модель карточек» берётся из лога вызовов в обоих местах, а не из `result.model`.

    До 22.09.2026 отчёт уже показывал модель, писавшую карточки (Qwen по логу),
    а плашка на странице поиска — базовую модель сервиса (YandexGPT): одна и та
    же выдача называла две разные модели карточек.
    """
    search = read(WEB / "pages" / "SearchPage.tsx")
    helper = read(WEB / "components" / "ScoreMethod.tsx")
    assert "export function cardModelOf(" in helper
    assert "startsWith('карточк')" in helper, "модель карточек — та, чьи шаги начинаются с «карточк»"
    assert "cardModelOf(result.model_log, result.model)" in report
    assert "model={cardModelOf(result.model_log, result.model)}" in search
    assert "model={result.model}" not in search
