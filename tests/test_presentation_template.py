"""Обязательные слайды презентации совпадают с шаблоном организаторов.

Требование организаторов («ВАЖНО! ТЗ и датасеты»): слайды 7–11 шаблона
строго обязательны и должны быть сохранены именно в том дизайне и структуре,
в которых представлены в шаблоне. У нас это слайды 1–5 собранного дека.

Тест сверяет геометрию каждой фигуры и следит за тем, чтобы кегль на этих
слайдах не ужимался автоподбором: подогнать текст шрифтом — значит изменить
дизайн. Не влезает — сокращается текст.

Шаблон лежит вне репозитория (каталог организаторов), путь задаётся
переменной окружения WS_TEMPLATE. Без него тест пропускается.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pptx")
from pptx import Presentation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMU = 914400
TOL = 9144                      # 0,01 дюйма
A = "http://schemas.openxmlformats.org/drawingml/2006/main"

#: рамки лишних участников: мест в макете пять, в команде бывает меньше
MEMBER_SPARE = {59, 60, 61, 62, 63, 64, 65, 66, 67, 4, 5, 6}


def template_path() -> Path | None:
    env = os.environ.get("WS_TEMPLATE")
    if env and Path(env).exists():
        return Path(env)
    name = "ЛЦТ2026 Шаблон презентации.pptx"
    for p in (ROOT.parent / "ВАЖНО - ТЗ и материалы от организаторов" / name,
              ROOT.parent / "04-ОРГАНИЗАЦИОННЫЕ-МАТЕРИАЛЫ" / "Оригиналы-организаторов" / name,
              ROOT.parent / name):
        if p.exists():
            return p
    return None


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path | None:
    tpl = template_path()
    if tpl is None:
        return None
    out = tmp_path_factory.mktemp("deck") / "deck.pptx"
    team = ROOT.parent / "02-РАБОЧИЕ-ФАЙЛЫ" / "Частные-материалы-команды" / "КОМАНДА.md"
    cmd = [sys.executable, str(ROOT / "scripts" / "build_presentation.py"),
           str(ROOT / "docs" / "presentation.json"),
           "--template", str(tpl), "--out", str(out)]
    if team.exists():
        cmd += ["--team", str(team)]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    return out


def shapes_of(slide) -> dict[int, dict]:
    return {sh.shape_id: {"name": sh.name, "l": sh.left, "t": sh.top,
                          "w": sh.width, "h": sh.height}
            for sh in slide.shapes}


def test_обязательные_слайды_совпадают_с_шаблоном(built):
    if built is None:
        pytest.skip("шаблон организаторов недоступен (задайте WS_TEMPLATE)")
    tpl = Presentation(template_path())
    deck = Presentation(built)
    problems: list[str] = []
    for n, (ti, di) in enumerate(zip(range(6, 11), range(0, 5)), 1):
        ts, ds = shapes_of(tpl.slides[ti]), shapes_of(deck.slides[di])
        added = [ds[i] for i in sorted(set(ds) - set(ts))]
        for sid, tv in ts.items():
            dv = ds.get(sid)
            if dv is None:
                # рамку-заполнитель могла занять картинка: она обязана стоять
                # ровно в её прямоугольнике либо внутри него
                inside = [a for a in added
                          if a["l"] >= tv["l"] - TOL and a["t"] >= tv["t"] - TOL
                          and a["l"] + a["w"] <= tv["l"] + tv["w"] + TOL
                          and a["t"] + a["h"] <= tv["t"] + tv["h"] + TOL]
                if inside:
                    added.remove(inside[0])
                    continue
                if n == 3 and sid in MEMBER_SPARE:
                    continue
                problems.append(f"слайд {n}: удалена фигура {sid} «{tv['name']}»")
                continue
            for key, label in (("l", "левый край"), ("t", "верх"),
                               ("w", "ширина"), ("h", "высота")):
                if abs(tv[key] - dv[key]) > TOL:
                    problems.append(
                        f"слайд {n}: {label} фигуры {sid} «{tv['name']}» "
                        f"{tv[key] / EMU:.3f}″ вместо {dv[key] / EMU:.3f}″")
        for a in added:
            problems.append(f"слайд {n}: добавлена фигура «{a['name']}» вне рамок шаблона")
    assert not problems, "обязательные слайды разошлись с шаблоном:\n" + "\n".join(problems)


def test_на_обязательных_слайдах_кегль_не_ужимается(built):
    if built is None:
        pytest.skip("шаблон организаторов недоступен (задайте WS_TEMPLATE)")
    deck = Presentation(built)
    shrunk: list[str] = []
    for i in range(5):
        for sh in deck.slides[i].shapes:
            if not sh.has_text_frame:
                continue
            for body in sh.text_frame._txBody.iter(f"{{{A}}}bodyPr"):
                auto = body.find(f"{{{A}}}normAutofit")
                if auto is not None and auto.get("fontScale"):
                    scale = int(auto.get("fontScale")) / 1000
                    shrunk.append(f"слайд {i + 1} «{sh.name}»: автоподбор сжал кегль до {scale:.0f} %")
    assert not shrunk, ("на обязательных слайдах включился автоподбор кегля — "
                        "сокращайте текст, а не шрифт:\n" + "\n".join(shrunk))
