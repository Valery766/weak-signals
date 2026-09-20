"""Репозиторий открыт: в нём не должно быть следов рабочей машины и мусора.

Проверки идут по списку файлов git, а не по каталогу: то, что лежит рядом
и скрыто `.gitignore` (кэши источников, node_modules, сборка интерфейса),
жюри не увидит, а вот попавший в индекс временный файл или абсолютный путь
с ноутбука — увидит.

Сети и ключей тесту не нужно; без git проверки пропускаются.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Бинарные и «сырые» форматы читать построчно незачем.
ПРОПУСК = {".joblib", ".gz", ".png", ".jpg", ".jpeg", ".pdf", ".ico", ".woff", ".woff2", ".xlsx"}


@pytest.fixture(scope="module")
def файлы() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):          # pragma: no cover
        pytest.skip("git недоступен")
    if out.returncode != 0:                                # pragma: no cover
        pytest.skip("каталог не под git")
    список = [f for f in out.stdout.splitlines() if f.strip()]
    assert список, "git ls-files ничего не вернул"
    return список


def тексты(файлы: list[str]):
    for имя in файлы:
        путь = ROOT / имя
        if путь.suffix.lower() in ПРОПУСК or not путь.is_file():
            continue
        try:
            yield имя, путь.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def test_нет_путей_с_рабочей_машины(файлы):
    """`/Users/имя-пользователя/…` в открытом репозитории — след чужого ноутбука.

    Так уже уезжал абсолютный путь к признакам в `data/model/stage1-metrics.json`
    (его пишет `scripts/train_stage1.py`) и домашние каталоги в отчётах прогонов.
    Заполнители с кириллическим «имя» правилу не мешают.
    """
    rx = re.compile(r"/(?:Users|home)/[A-Za-z][\w.-]*/")
    найдено = [f"{имя}: {rx.search(тело).group(0)}" for имя, тело in тексты(файлы) if rx.search(тело)]
    assert not найдено, "в репозитории остались пути с рабочей машины: " + "; ".join(sorted(найдено))


def test_нет_временных_и_служебных_файлов(файлы):
    """Файлы-черновики и мусор macOS в индекс попадать не должны."""
    подозрительные = [f for f in файлы
                      if Path(f).name.startswith(("_tmp", "tmp-", "~$"))
                      or Path(f).name in (".DS_Store", "Thumbs.db")
                      or Path(f).suffix in (".orig", ".rej", ".bak", ".swp")
                      or ".predictions.csv" in f]
    assert not подозрительные, "в репозитории временные файлы: " + ", ".join(sorted(подозрительные))


def test_нет_ключей_и_секретов(файлы):
    """Грубая проверка на ключи: сам `.env` в git не входит, но копипаста бывает."""
    rx = re.compile(r"\b(AQVN[A-Za-z0-9_-]{10,}|t1\.9euel[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{20,}|"
                    r"github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{32,}|AIza[A-Za-z0-9_-]{30,})")
    найдено = [имя for имя, тело in тексты(файлы) if rx.search(тело)]
    assert not найдено, "похоже на ключи в файлах: " + ", ".join(sorted(найдено))
    assert ".env" not in файлы, ".env попал в git — в нём ключи Yandex AI Studio и OpenAlex"


def test_env_файл_закрыт_gitignore():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in [l.strip() for l in ignore], ".env не закрыт .gitignore"


def test_каталоги_версии_один_не_в_поставке(файлы):
    """`core/`, `cache/` и `out/` — артефакты библиометрической версии v1.

    Они закрыты `.gitignore` и лежат только на рабочей машине; если такой путь
    появится в индексе, жюри получит мёртвый код вместе с решением.
    """
    лишние = [f for f in файлы if f.split("/")[0] in ("core", "cache", "out")]
    assert not лишние, "артефакты v1 попали в репозиторий: " + ", ".join(sorted(лишние)[:10])
