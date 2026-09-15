"""Сборка презентации из шаблона организаторов.

Слайды 7–11 шаблона обязательны и сохраняются в исходном дизайне — скрипт
только подставляет в них текст. Остальные слайды решения строятся на
макетах того же шаблона. Итог — не более 15 слайдов.

    .venv/bin/python scripts/build_presentation.py docs/presentation.json --out "unecon.tech — Слабые сигналы.pptx"

Формат JSON: см. docs/presentation.example.json (создаётся этим же скриптом
при запуске с --example).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (ROOT.parent / "ВАЖНО - ТЗ и материалы от организаторов" / "ЛЦТ2026 Шаблон презентации.pptx")

EXAMPLE = {
    "team": "unecon.tech",
    "task": "Газпромбанк.Тех — Сервис для автоматизированного сбора и анализа слабых сигналов",
    "captain": "Имя Фамилия, специальность",
    "members_count": 2,
    "team_short": "как образовалась команда, место работы/учёбы участников",
    "city": "Санкт-Петербург, Ленинградская область",
    "solution_short": "в чём суть решения",
    "uniqueness": "что делает решение уникальным",
    "members": [
        {"name": "Имя Фамилия", "role": "Роль в команде", "nick": "@ник", "phone": "+7 …", "work": "Место работы/учёбы"},
        {"name": "Имя Фамилия", "role": "Роль в команде", "nick": "@ник", "phone": "+7 …", "work": "Место работы/учёбы"},
    ],
    "story": "краткая история команды",
    "why_task": "почему выбрали эту задачу",
    "challenges": "сложности и как справились",
    "tech_essence": "техническая суть решения",
    "marketing_essence": "маркетинговая суть и планы развития",
    "solution_slides": [
        {"title": "Архитектура", "bullets": ["…"]},
        {"title": "Методология", "bullets": ["…"]},
        {"title": "Качество модели", "bullets": ["…"]},
        {"title": "Демо", "bullets": ["…"]},
    ],
}


def set_text(shape, text: str, size: int | None = None) -> None:
    """Заменить текст фигуры, сохранив форматирование первого абзаца."""
    tf = shape.text_frame
    first = tf.paragraphs[0]
    font_ref = first.runs[0].font if first.runs else None
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for r in list(first.runs)[1:]:
        r._r.getparent().remove(r._r)
    lines = text.split("\n")
    if first.runs:
        first.runs[0].text = lines[0]
    else:
        first.text = lines[0]
    for line in lines[1:]:
        p = tf.add_paragraph()
        run = p.add_run()
        run.text = line
        if font_ref is not None:
            run.font.size = font_ref.size
            run.font.name = font_ref.name
            run.font.bold = font_ref.bold
    if size:
        for p in tf.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size)


def by_id(slide, shape_id: int):
    for sh in slide.shapes:
        if sh.shape_id == shape_id:
            return sh
    raise KeyError(shape_id)


def delete_slide(prs: Presentation, index: int) -> None:
    sld_ids = prs.slides._sldIdLst
    sld = list(sld_ids)[index]
    prs.part.drop_rel(sld.rId)
    sld_ids.remove(sld)


def move_slide(prs: Presentation, old: int, new: int) -> None:
    sld_ids = prs.slides._sldIdLst
    items = list(sld_ids)
    el = items[old]
    sld_ids.remove(el)
    sld_ids.insert(new, el)


def fill_mandatory(prs: Presentation, d: dict) -> None:
    """Слайды 7–11 шаблона (индексы 6–10)."""
    s7 = prs.slides[6]
    set_text(by_id(s7, 3), d["team"])
    set_text(by_id(s7, 5), d["task"])

    s8 = prs.slides[7]
    set_text(by_id(s8, 14), f"Капитан: {d['captain']}\nКол-во участников: {d['members_count']} человек\n"
                            f"Краткое описание: {d['team_short']}\nГород и регион: {d['city']}")
    set_text(by_id(s8, 5), d["solution_short"])
    set_text(by_id(s8, 8), d["uniqueness"])

    s9 = prs.slides[8]
    cards = [(15, 9), (58, 57), (61, 60), (64, 63), (67, 66)]      # (имя, описание) по колонкам
    frames = [17, 56, 59, 62, 65]
    pics = [2, 3, 4, 5, 6]
    members = d["members"]
    for i, (name_id, text_id) in enumerate(cards):
        if i < len(members):
            m = members[i]
            set_text(by_id(s9, name_id), m["name"])
            set_text(by_id(s9, text_id), f"{m['role']}\n{m['nick']}\n{m['phone']}\n{m['work']}")
        else:
            for sid in (name_id, text_id, frames[i], pics[i]):
                sh = by_id(s9, sid)
                sh._element.getparent().remove(sh._element)

    s10 = prs.slides[9]
    set_text(by_id(s10, 37), d["story"])
    set_text(by_id(s10, 43), d["why_task"])
    set_text(by_id(s10, 40), d["challenges"])

    s11 = prs.slides[10]
    set_text(by_id(s11, 3), d["tech_essence"])
    set_text(by_id(s11, 7), d["marketing_essence"])


def add_solution_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    layout = next(l for l in prs.slide_layouts if l.name == "Заголовок и объект")
    s = prs.slides.add_slide(layout)
    s.shapes.title.text = title
    body = next(ph for ph in s.placeholders if ph.placeholder_format.idx != 0)
    tf = body.text_frame
    tf.text = bullets[0] if bullets else ""
    for b in bullets[1:]:
        p = tf.add_paragraph()
        p.text = b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("content", nargs="?", default="docs/presentation.json")
    ap.add_argument("--out", default="Презентация unecon.tech.pptx")
    ap.add_argument("--example", action="store_true", help="записать пример JSON и выйти")
    args = ap.parse_args()

    if args.example:
        p = ROOT / "docs" / "presentation.example.json"
        p.write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=2))
        print("пример:", p)
        return

    d = json.loads(Path(args.content).read_text())
    prs = Presentation(TEMPLATE)
    fill_mandatory(prs, d)

    # Сначала добавляем слайды решения (они встают в конец), и только потом
    # удаляем лишние слайды шаблона: если удалить раньше, python-pptx выдаёт
    # новым слайдам имена удалённых частей и файл получается битым.
    n_template = len(prs.slides)
    for sl in d.get("solution_slides", []):
        add_solution_slide(prs, sl["title"], sl.get("bullets", []))

    # Оставляем обязательные 7–11 (индексы 6..10) и всё добавленное; идём с конца.
    for i in range(n_template - 1, -1, -1):
        if not 6 <= i <= 10:
            delete_slide(prs, i)

    total = len(prs.slides)
    if total > 15:
        sys.exit(f"слайдов {total} — больше 15, сократите solution_slides")
    prs.save(args.out)
    print(f"готово: {args.out} ({total} слайдов)")


if __name__ == "__main__":
    main()
