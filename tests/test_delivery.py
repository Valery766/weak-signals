"""Качество поставки: образ, страница быстрого старта, архитектура.

Три вещи, которые ломаются молча и видны только чужому человеку — жюри:

1. файл поставки не попал в образ API (проверка организаторов внутри
   контейнера тогда уходит в источники и требует оплаченного ключа OpenAlex);
2. в `docs/quickstart-jury.md` написана команда или ссылка, которой нет;
3. `docs/architecture.md` описывает прошлую версию кода — другое число
   источников, признаков или таблиц.

Тесты идут без сети и без ключей: всё сверяется с кодом и файлами репозитория.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
QUICKSTART = DOCS / "quickstart-jury.md"
ARCH = DOCS / "architecture.md"

# Файлы, без которых поставка неполная: на них держится обещание «проверка
# 100 названий организаторов идёт без ключей и без сети». Список повторяет
# REQUIRED из tools/ci/smoke_test.py — дымовой тест проверяет их наличие
# в репозитории, этот тест — попадание в образ.
DELIVERY = (
    "data/model/stage1.joblib", "data/model/stage2.joblib",
    "data/model/stage1-metrics.json", "data/model/stage2-metrics.json",
    "data/model/translate_prompt.txt", "data/dataset/query_terms.json",
    "data/dataset/positives.jsonl", "data/dataset/negatives.jsonl",
    "data/features/stage1.jsonl", "data/features/stage2.jsonl",
    "scripts/predict_stage1.py", "app.py", "src/ws/model.py",
)


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def ru(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def dockerfile_copies() -> list[tuple[str, str]]:
    """Пары (что копируем, куда) из COPY-строк Dockerfile."""
    out = []
    for line in text(ROOT / "Dockerfile").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "COPY" and not parts[1].startswith("--"):
            out.append((parts[1], parts[2]))
    return out


def test_файлы_поставки_есть_в_репозитории():
    пропало = [f for f in DELIVERY if not (ROOT / f).exists()]
    assert not пропало, f"нет файлов поставки: {', '.join(пропало)}"


def test_образ_api_везёт_всю_поставку():
    """Каталог data/ едет в образ по частям, и забыть COPY легко.

    Пропажа проявляется не ошибкой, а тихим уходом в источники: predict_stage1
    не находит data/features и считает признаки по сети.
    """
    copies = dockerfile_copies()
    sources = [src for src, _ in copies]
    пропало = [f for f in DELIVERY
               if not any(f == c or f.startswith(c.rstrip("/") + "/") for c in sources)]
    assert not пропало, ("в образ API не попадут файлы поставки: "
                         f"{', '.join(пропало)} — добавьте COPY в Dockerfile")


def test_образ_кладёт_файлы_по_тем_же_путям():
    """Скрипты ищут data/features рядом с собой, поэтому путь в образе
    обязан совпадать с путём в репозитории."""
    for src, dst in dockerfile_copies():
        assert dst in (".", f"./{src}", src), f"COPY {src} {dst}: путь в образе не тот же"


def test_быстрый_старт_ссылается_на_существующие_файлы():
    rx = re.compile(r"`((?:docs|tests|scripts|tools|data|deploy)/[A-Za-z0-9_./-]+"
                    r"\.(?:md|py|sh|json|jsonl|yaml|yml))`")
    пропало = [ref for ref in sorted(set(rx.findall(text(QUICKSTART))))
               if not (ROOT / ref).exists()]
    assert not пропало, "быстрый старт ссылается на несуществующее: " + "; ".join(пропало)


def test_команды_быстрого_старта_существуют():
    """Каждая команда страницы должна вести к файлу, который есть в репозитории."""
    body = text(QUICKSTART)
    for cmd in ("scripts/predict_stage1.py", "tools/ci/smoke_test.py",
                "tools/seed/restore_seed.sh", "requirements.txt", "docker-compose.yml"):
        # docker-compose.yml упомянут через команду docker compose — проверяем файл
        if cmd == "docker-compose.yml":
            assert "docker compose up --build" in body
        else:
            assert cmd in body, f"в быстром старте нет команды с {cmd}"
        assert (ROOT / cmd).exists(), f"{cmd} нет в репозитории"


def test_адрес_стенда_совпадает_с_документацией_стенда():
    rx = re.compile(r"https://[a-z0-9.-]+\.tech")
    адреса = set(rx.findall(text(QUICKSTART)))
    assert адреса, "в быстром старте нет адреса стенда"
    assert адреса <= set(rx.findall(text(DOCS / "stand.md"))), (
        f"адрес стенда в быстром старте не совпадает с docs/stand.md: {адреса}")


def test_числа_быстрого_старта_совпадают_с_метриками():
    m = json.loads((ROOT / "data" / "model" / "stage1-metrics.json").read_text())
    body = text(QUICKSTART)
    assert ru(round(m["threshold"], 2)) in body, "нет порога рабочей модели"
    assert f'{m["n_features"]} признак' in body, "нет числа признаков на входе модели"
    распознано = int(round(m["recall_on_100_signals"] * 100))
    assert f"{распознано} из 100" in body, "нет результата проверки организаторов"


def test_архитектура_совпадает_с_кодом_по_источникам_и_признакам():
    from ws import features

    body = text(ARCH)
    assert len(features.COUNT_SOURCES) == 8, "изменилось число источников с рядами"
    assert "восемь источников" in body, "в архитектуре не то число источников"
    assert f"идут **{len(features.MODEL_FEATURES)}**" in body, "не то число признаков на входе"
    assert f"{len(features.NOT_IN_MODEL)} названы" in body, "не то число отключённых признаков"

    rows = (ROOT / "data" / "features" / "stage1.jsonl").read_text().splitlines()
    всего = len(json.loads(rows[0])["features"])
    assert f"{всего} числовых показателей" in body, f"в файле признаков {всего} показателей"


def test_архитектура_перечисляет_все_таблицы():
    from ws.db import Base
    from ws.sources.news import NewsItem

    body = text(ARCH)
    таблицы = set(Base.metadata.tables) | {NewsItem.__tablename__}
    пропало = [t for t in sorted(таблицы) if f"`{t}`" not in body]
    assert not пропало, f"в архитектуре не описаны таблицы: {', '.join(пропало)}"


def test_в_архитектуре_нет_прошлых_чисел():
    """107 признаков и «девять источников» — прошлая версия модели."""
    body = text(ARCH)
    assert "107 числовых признаков" not in body
    assert "девять источников" not in body


@pytest.mark.parametrize("path", [QUICKSTART, ARCH])
def test_документы_на_русском_и_без_служебных_пометок(path: Path):
    body = text(path)
    assert body.startswith("# "), f"{path.name}: нет заголовка"
    assert re.search(r"[а-яА-Я]", body), f"{path.name}: нет русского текста"
    for служебное in ("TODO", "FIXME", "XXX", "ЗАГЛУШКА"):
        assert служебное not in body, f"{path.name}: осталась пометка {служебное}"


def test_архитектура_называет_понижение_и_потолок_гипотез():
    """Множитель ранга чистой гипотезы и потолок гипотез в ТОП в архитектуре — из кода."""
    from ws import stage2
    body = text(ARCH)
    assert f"`HYP_RANK` = {ru(stage2.HYP_RANK, 2)}" in body
    assert f"`HYP_TOP_CAP` = {stage2.HYP_TOP_CAP}" in body
