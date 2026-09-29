"""Числа в документации совпадают с метриками моделей.

Правило проекта: метрики в README, `docs/methodology.md`, `docs/tz-compliance.md`
и `docs/api.md` должны совпадать с `data/model/*-metrics.json`. При
переобучении их легко забыть, и жюри увидит в документе одно число, а в
`/api/model` другое. Тест ловит именно это — без сети и без ключей.

Проверяются те числа, которые вынесены в тексты как утверждения: порог обеих
моделей, число признаков на входе, вложенные точности, recall на 100 сигналах
организаторов, доля ложных сигналов, устойчивость к свежей новости и число
нарушений знака.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def metrics(name: str) -> dict:
    return json.loads((ROOT / "data" / "model" / f"{name}-metrics.json").read_text())


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def ru(x: float, digits: int = 2) -> str:
    """Число в том виде, в каком оно написано в русском тексте: 0,38."""
    return f"{x:.{digits}f}".replace(".", ",")


@pytest.fixture(scope="module")
def m1() -> dict:
    return metrics("stage1")


@pytest.fixture(scope="module")
def m2() -> dict:
    return metrics("stage2")


def test_порог_рабочей_модели_везде_одинаков(m1):
    порог = ru(round(m1["threshold"], 2))
    for path in (ROOT / "README.md", DOCS / "methodology.md", DOCS / "tz-compliance.md"):
        assert порог in text(path), f"{path.name}: нет порога {порог}"
    # В api.md пороги написаны как в JSON-ответе: 0.38.
    assert f'{round(m1["threshold"], 2)}' in text(DOCS / "api.md")


def test_старый_порог_не_остался_в_текстах(m1):
    """0,48 — порог до 18.09.2026; он не должен встречаться как текущий."""
    assert round(m1["threshold"], 2) != 0.48
    rx = re.compile(r"(?<![\d,.])0[.,]48(?![\d])")
    for path in (ROOT / "README.md", DOCS / "methodology.md", DOCS / "tz-compliance.md",
                 DOCS / "api.md"):
        assert not rx.search(text(path)), path.name


def test_число_признаков_на_входе(m1, m2):
    assert m1["n_features"] == m2["n_features"]
    n = str(m1["n_features"])
    assert f"{n} признак" in text(DOCS / "methodology.md")
    assert f"{n} признак" in text(DOCS / "tz-compliance.md")


def test_recall_на_100_сигналах(m1):
    """96 из 100 — число проверки организаторов; оно есть и в README, и в ТЗ-таблице."""
    распознано = int(round(m1["recall_on_100_signals"] * 100))
    assert f"{распознано} из 100" in text(ROOT / "README.md")
    assert f"{распознано} из 100" in text(DOCS / "tz-compliance.md")
    assert f"{распознано} из 100" in text(DOCS / "notes" / "2026-09-18-stage2-quality.md")


def test_вложенные_точности_в_методологии(m1, m2):
    body = text(DOCS / "methodology.md")
    assert ru(round(m1["nested_cv"]["mean"]["accuracy"], 3), 3) in body
    assert ru(round(m2["nested_cv"]["mean"]["accuracy"], 3), 3) in body
    assert ru(round(m1["nested_loao"]["mean"]["accuracy"], 3), 3) in body


def test_худшая_область_вложенного_loao(m1, m2):
    body = text(DOCS / "methodology.md")
    for m in (m1, m2):
        worst = min(v["accuracy"] for v in m["nested_loao"]["areas"].values())
        assert ru(round(worst, 3), 3) in body


def test_вложенная_точность_в_tz(m1):
    body = text(DOCS / "tz-compliance.md")
    assert ru(round(m1["nested_cv"]["mean"]["accuracy"], 3), 3) in body
    assert ru(round(m1["nested_loao"]["mean"]["accuracy"], 3), 3) in body


def test_устойчивость_к_свежей_новости(m1):
    """Во всех трёх сценариях теряется 0 сигналов — так и написано в документации."""
    check = m1["fresh_document_check"]["сценарии"]
    assert all(v["потеряно"] == 0 for v in check.values())
    всего = m1["fresh_document_check"]["выше_порога"]
    body = text(DOCS / "tz-compliance.md")
    assert f"ни один из {всего}" in body
    assert f"0 из {всего}" in text(DOCS / "notes" / "2026-09-18-stage2-quality.md")


def test_потеря_прежнего_варианта_совпадает_с_таблицей(m1):
    """«45 из 99» в методологии — строка «как было» из таблицы вариантов."""
    было = m1["variants"]["как было: с новостными признаками"]["устойчивость"]["одна свежая новость"]
    rx = re.compile(rf"{было['потеряно']}\s+(?:сигнал\w+\s+)?из\s+{было['из']}")
    for path in (DOCS / "methodology.md", ROOT / "README.md",
                 DOCS / "notes" / "2026-09-18-stage2-quality.md"):
        assert rx.search(text(path)), path.name


def test_нарушений_знака_у_рабочей_модели_нет(m1, m2):
    assert m1["sign_violations"] == []
    assert len(m2["sign_violations"]) == 5
    body = text(DOCS / "methodology.md")
    assert "таких пять" in body                       # про альтернативную модель
    assert "| Признаков со знаком против смысла | 0 | 5 |" in body


def test_проверка_на_данных_организаторов_воспроизводится(m1):
    """Сама проверка, а не только её число: модель из репозитория на признаках
    из репозитория даёт 96 сигналов из 100 и 23 ложных из 156. Сети не нужно."""
    from ws.model import Stage1Model

    model = Stage1Model.load(str(ROOT / "data" / "model" / "stage1.joblib"))
    rows = [json.loads(line) for line in
            (ROOT / "data" / "features" / "stage1.jsonl").read_text().splitlines() if line.strip()]
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    assert (len(pos), len(neg)) == (100, 156)
    сигналов = sum(1 for r in pos if model.predict(r["features"]).probability >= model.threshold)
    ложных = sum(1 for r in neg if model.predict(r["features"]).probability >= model.threshold)
    assert сигналов == int(round(m1["recall_on_100_signals"] * 100)) == 96
    assert ложных == 23

    доля = ru(round(ложных / len(neg), 3), 3)
    for path in (ROOT / "README.md", DOCS / "tz-compliance.md",
                 DOCS / "notes" / "2026-09-18-stage2-quality.md"):
        assert f"{ложных} ({доля})" in text(path), path.name


def test_порог_альтернативной_модели(m2):
    порог = ru(round(m2["threshold"], 2))
    assert порог in text(DOCS / "methodology.md")
    assert порог in text(DOCS / "tz-compliance.md")


def test_пороги_правил_зрелости_совпадают_с_кодом():
    """Числа правил зрелости в методологии — те же, что константы в stage2.py."""
    from ws import stage2
    body = text(DOCS / "methodology.md")
    assert ru(stage2.MATURE_OA_TOTAL, 1) in body
    assert ru(stage2.MATURE_W_OLDER, 2) in body
    assert str(stage2.MATURE_BREADTH) in body
    assert ru(stage2.NAME_SOLO_RANK, 2) in body


def test_ссылки_на_файлы_из_документации_существуют():
    """Пути вида `docs/...md` и `tests/...py` в документации должны вести к файлам."""
    rx = re.compile(r"`((?:docs|tests|scripts|tools|data)/[A-Za-z0-9_./-]+\.(?:md|py|json|jsonl))`")
    пропало: list[str] = []
    for path in (ROOT / "README.md", DOCS / "methodology.md", DOCS / "tz-compliance.md",
                 DOCS / "api.md", DOCS / "SOURCES.md", DOCS / "architecture.md",
                 DOCS / "quickstart-jury.md", DOCS / "stand.md", DOCS / "ci-cd.md",
                 DOCS / "notes" / "2026-09-18-stage2-quality.md"):
        for ref in set(rx.findall(text(path))):
            if not (ROOT / ref).exists():
                пропало.append(f"{path.name} → {ref}")
    assert not пропало, "ссылки на несуществующие файлы: " + "; ".join(sorted(пропало))


def test_абляция_контекста_совпадает_с_отчётом():
    """Числа абляции И-объёма в методологии и SOURCES берутся из отчёта модели."""
    report = text(DOCS / "model-report.md")
    строка = next(l for l in report.splitlines() if l.startswith("| контекст И-объёма"))
    полная = next(l for l in report.splitlines() if l.startswith("| – (полный набор)"))
    без_acc, без_auc = строка.split("|")[2].strip(), строка.split("|")[6].strip()
    с_acc, с_auc = полная.split("|")[2].strip(), полная.split("|")[6].strip()
    ожидаем = (f"accuracy {без_acc.replace('.', ',')} и ROC-AUC {без_auc.replace('.', ',')}",
               f"{с_acc.replace('.', ',')} и {с_auc.replace('.', ',')}")
    for path in (DOCS / "methodology.md", DOCS / "SOURCES.md"):
        body = text(path)
        for фрагмент in ожидаем:
            assert фрагмент in body, f"{path.name}: нет «{фрагмент}»"


def test_база_всё_сигнал_в_отчёте_о_метриках(m1):
    """Строка-база «всё сигнал» в отчёте о метриках считается из состава разметки.

    Тривиальный ответ «всё сигнал» на 100 положительных и 156 отрицательных даёт
    accuracy = precision = 100/256, recall 1,0 и F1 2p/(1+p); читатель должен
    видеть эту точку отсчёта рядом с честными 0,819/0,800 — и числа в строке
    обязаны сходиться с разметкой в репозитории, а не быть вписанными от руки.
    """
    rows = [json.loads(line) for line in
            (ROOT / "data" / "features" / "stage1.jsonl").read_text().splitlines() if line.strip()]
    pos = sum(1 for r in rows if r["label"] == 1)
    neg = sum(1 for r in rows if r["label"] == 0)
    assert (pos, neg) == (100, 156) and pos + neg == m1["n"]
    p = pos / (pos + neg)
    f1 = 2 * p / (1 + p)
    line = next(ln for ln in text(DOCS / "metrics-report.md").splitlines() if "«всё сигнал»" in ln and ln.startswith("|"))
    assert f"{pos} положительных и {neg} отрицательных" in line
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[1:] == [ru(round(p, 3), 3), ru(round(p, 3), 3), "1,000", ru(round(f1, 3), 3), "0,500"]
    # Та же база названа и в тексте под таблицей, тем же числом.
    assert f"F1 {ru(round(f1, 3), 3)}" in text(DOCS / "metrics-report.md")


def test_множитель_и_потолок_гипотез_совпадают_с_кодом():
    """Множитель ранга чистой гипотезы и потолок гипотез в ТОП — одни и те же числа
    в методологии, описании API, README и `.env.example`, что и в `stage2`."""
    from ws import stage2
    meth, api = text(DOCS / "methodology.md"), text(DOCS / "api.md")
    readme, env = text(ROOT / "README.md"), text(ROOT / ".env.example")
    assert f"`HYP_RANK` = {ru(stage2.HYP_RANK, 2)}" in meth
    assert f"`HYP_TOP_CAP` = {stage2.HYP_TOP_CAP}" in meth
    # Пометка в текстах переносится по строкам — сравниваем без переносов.
    гладко = lambda body: re.sub(r"\s+", " ", body)   # noqa: E731
    assert stage2.HYP_RANK_NOTE in гладко(meth) and stage2.HYP_RANK_NOTE in гладко(api)
    assert f"×{ru(stage2.HYP_RANK, 2)}, `WS_HYP_RANK`" in api
    assert f"`WS_HYP_TOP_CAP` = {stage2.HYP_TOP_CAP}" in api
    assert "`deferred_by_cap`" in api
    assert f"×{ru(stage2.HYP_RANK, 2)}, `WS_HYP_RANK`" in readme and "`WS_HYP_TOP_CAP`" in readme
    assert f"# WS_HYP_RANK={stage2.HYP_RANK}" in env
    assert f"# WS_HYP_TOP_CAP={stage2.HYP_TOP_CAP}" in env


# --- число RSS-лент -------------------------------------------------------
# Лент 45, и это число вписано руками в документы и в две строки интерфейса.
# К 29.09.2026 интерфейс разошёлся с кодом: в подсказке уровня доверия и в
# списке шагов конвейера стояло 49 — число вместе с уже снятыми мёртвыми
# лентами, — а в демо-данных источник назывался «RSS-новости (34 ленты)».
# Жюри видит эти строки на одном экране, поэтому расхождение ловим тестом.

#: где число лент вписано текстом. Только интерфейс и демо-данные: в
#: документации то же число встречается и как исторический замер («и это все
#: 34 RSS-ленты» про опрос 15.09), а это не утверждение о сегодняшнем составе.
FEED_TEXTS = [
    ROOT / "web" / "src" / "api.ts",
    ROOT / "web" / "src" / "format.ts",
    ROOT / "web" / "mock" / "sources.json",
]


def test_число_rss_лент_совпадает_с_кодом():
    """Интерфейс и демо-данные называют столько лент, сколько есть в коде."""
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from ws.sources import feeds

    live = len(feeds.FEEDS)
    for path in FEED_TEXTS:
        if not path.exists():
            continue
        body = text(path)
        # «45 RSS-лент», «RSS-новости (45 лент)», «лент 45» — любое написание
        found = {int(n) for n in re.findall(r"(\d+)\s+RSS-лент", body)}
        found |= {int(n) for n in re.findall(r"RSS,\s*(\d+)\s+лент", body)}
        wrong = found - {live}
        assert not wrong, (
            f"{path.relative_to(ROOT)}: число лент {sorted(wrong)}, "
            f"а в ws.sources.feeds.FEEDS их {live}"
        )
