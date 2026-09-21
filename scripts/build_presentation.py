"""Сборка презентации из шаблона организаторов.

Слайды 7–11 шаблона обязательны и сохраняются в исходном дизайне — скрипт
только подставляет в них текст. Остальные слайды решения строятся на
макетах того же шаблона. Итог — не более 15 слайдов.

    .venv/bin/python scripts/build_presentation.py docs/presentation.json --out "unecon.tech — Слабые сигналы.pptx"

Формат JSON: см. docs/presentation.example.json (создаётся этим же скриптом
при запуске с --example).

Контакты участников (ник, телефон, место работы/учёбы) в JSON не хранятся —
репозиторий публичный. Они подмешиваются при сборке из КОМАНДА.md
(каталог выше репозитория, вне git); путь меняется ключом --team.
Чего в КОМАНДА.md нет, то попадает на слайд явной заглушкой, а скрипт
печатает список недостающего.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (ROOT.parent / "ВАЖНО - ТЗ и материалы от организаторов" / "ЛЦТ2026 Шаблон презентации.pptx")
TEAM_FILE = ROOT.parent / "КОМАНДА.md"

#: чем заменяется отсутствующий в КОМАНДА.md контакт — видно и на слайде, и в отчёте
MISSING = "— заполнить"

#: собирается при сборке: (участник, поле) без данных
missing_contacts: list[tuple[str, str]] = []
#: собирается при сборке: (слайд, фигура, кегль, сколько строк не влезло)
overflow: list[str] = []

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
        {"name": "Имя Фамилия", "role": "Роль в команде"},
        {"name": "Имя Фамилия", "role": "Роль в команде"},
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


# ---------------------------------------------------------------- контакты

#: как называются строки таблицы КОМАНДА.md (нормализованно) → ключ участника
TEAM_FIELDS = {
    "имя фамилия": "name",
    "роль в команде": "role",
    "ник в мессенджере": "nick",
    "телефон": "phone",
    "номер телефона": "phone",
    "место работы / учёбы": "work",
    "место работы/учёбы": "work",
    "место работы / учебы": "work",
    "место работы/учебы": "work",
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _empty(value: str) -> bool:
    """«—», «— (нужен)», пусто — данных нет."""
    v = value.strip()
    return not v or v.lstrip("—–-").strip() == "" or v.lstrip("—–-").strip().startswith("(")


def read_team_contacts(path: Path) -> dict[str, dict[str, str]]:
    """Прочитать КОМАНДА.md → {имя участника: {nick, phone, work, role}}.

    Таблица в файле транспонирована: строки — поля, колонки — участники.
    """
    if not path.exists():
        print(f"ВНИМАНИЕ: {path} не найден — контакты участников не подставлены", file=sys.stderr)
        return {}
    rows: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):       # разделитель шапки
            continue
        rows.append(cells)
    if not rows:
        return {}

    ncols = max(len(r) for r in rows)
    fields: dict[str, list[str]] = {}
    for cells in rows:
        key = TEAM_FIELDS.get(_norm(cells[0]))
        if key and key not in fields:
            fields[key] = [(cells[i] if i < len(cells) else "") for i in range(1, ncols)]

    names = fields.get("name") or []
    people: dict[str, dict[str, str]] = {}
    for i, name in enumerate(names):
        name = name.strip()
        if not name:
            continue
        people[name] = {
            k: (vals[i] if i < len(vals) else "")
            for k, vals in fields.items() if k != "name"
        }
    return people


def member_contacts(member: dict, people: dict[str, dict[str, str]]) -> dict[str, str]:
    """Дополнить участника из JSON контактами из КОМАНДА.md; пробелы — заглушкой."""
    name = member.get("name", "").strip()
    src = people.get(name, {})
    out = {"name": name or MISSING, "role": member.get("role") or src.get("role") or MISSING}
    for key, label in (("nick", "ник в мессенджере"), ("phone", "номер телефона"),
                       ("work", "место работы/учёбы")):
        value = (member.get(key) or src.get(key) or "").strip()
        if _empty(value):
            missing_contacts.append((name or "участник без имени", label))
            value = MISSING
        out[key] = value
    return out


# ------------------------------------------------------------------ текст

#: средняя ширина знака в долях кегля (Montserrat — широкая геометрическая
#: антиква, кириллица; с запасом, чтобы текст не вылез при реальном рендере)
CHAR_W = 0.62
LINE_H = 1.22          # межстрочный интервал в долях кегля
INSET_W = 0.2          # поля текстовой рамки по горизонтали, дюймы
INSET_H = 0.12         # поля по вертикали, дюймы


def plural_people(n: int) -> str:
    """«2 человека», «5 человек» — шаблон просит «__ человек»."""
    if 11 <= n % 100 <= 14:
        return "человек"
    return {1: "человек", 2: "человека", 3: "человека", 4: "человека"}.get(n % 10, "человек")


def _lines_at(text: str, width_in: float, pt: float) -> int:
    """Сколько строк займёт текст в рамке шириной width_in при кегле pt."""
    char_in = pt * CHAR_W / 72
    per_line = max(1, int((width_in - INSET_W) / char_in))
    total = 0
    for para in text.split("\n"):
        words, cur = para.split(), 0
        n = 1
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur + add > per_line and cur:
                n += 1
                cur = len(w)
            else:
                cur += add
        total += n
    return total


def fits(text: str, width_in: float, height_in: float, pt: float) -> bool:
    return _lines_at(text, width_in, pt) * pt * LINE_H / 72 <= height_in - INSET_H


def fit_size(text: str, width_in: float, height_in: float, max_pt: float, min_pt: float) -> float:
    """Наибольший кегль из [min_pt, max_pt] с шагом 0,5, при котором текст влезает."""
    pt = max_pt
    while pt > min_pt and not fits(text, width_in, height_in, pt):
        pt -= 0.5
    return pt


def set_text(shape, text: str, size: float | None = None,
             fit: tuple[float, float] | None = None, where: str = "",
             box: tuple[float, float] | None = None) -> None:
    """Заменить текст фигуры, сохранив форматирование первого абзаца.

    ``fit=(max_pt, min_pt)`` — подобрать кегль под размер рамки. Если не
    влезает даже на min_pt, фигура попадает в отчёт ``overflow``.
    ``box=(ширина, высота)`` в дюймах — считать по этой рамке, а не по
    габаритам фигуры (нужно для заголовков: их рамка объявлена в одну
    строку, а места под ними больше).
    """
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

    if fit:
        w, h = box or (shape.width / 914400, shape.height / 914400)
        size = fit_size(text, w, h, fit[0], fit[1])
        if not fits(text, w, h, size):
            need = _lines_at(text, w, size) * size * LINE_H / 72
            overflow.append(f"{where or shape.name}: {size:g} пт, нужно {need:.2f}″ при {h:.2f}″")
    if size:
        # снимаем stale-масштаб автоподбора шаблона, иначе PowerPoint наложит его
        # поверх выставленного кегля
        for tag in tf._txBody.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/main}normAutofit"):
            tag.attrib.pop("fontScale", None)
            tag.attrib.pop("lnSpcReduction", None)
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


def fill_mandatory(prs: Presentation, d: dict, people: dict[str, dict[str, str]]) -> None:
    """Слайды 7–11 шаблона (индексы 6–10)."""
    s7 = prs.slides[6]
    set_text(by_id(s7, 3), d["team"], fit=(48, 28), where="7/название команды")
    set_text(by_id(s7, 5), d["task"], fit=(18, 12), where="7/название задачи")

    s8 = prs.slides[7]
    set_text(by_id(s8, 14),
             f"Капитан: {d['captain']}\n"
             f"Кол-во участников: {d['members_count']} {plural_people(d['members_count'])}\n"
             f"Краткое описание: {d['team_short']}\nГород и регион: {d['city']}",
             fit=(14, 9), where="8/о команде")
    set_text(by_id(s8, 5), d["solution_short"], fit=(14, 9), where="8/суть решения")
    set_text(by_id(s8, 8), d["uniqueness"], fit=(14, 9), where="8/уникальность")

    s9 = prs.slides[8]
    cards = [(15, 9), (58, 57), (61, 60), (64, 63), (67, 66)]      # (имя, описание) по колонкам
    frames = [17, 56, 59, 62, 65]
    pics = [2, 3, 4, 5, 6]
    members = [member_contacts(m, people) for m in d["members"]]
    # один кегль на все карточки: иначе колонки выглядят разнокалиберно
    card_w, card_h = 2.07, 1.78
    body_pt = min(
        (fit_size(f"{m['role']}\n{m['nick']}\n{m['phone']}\n{m['work']}", card_w, card_h, 12, 7)
         for m in members), default=12)
    for i, (name_id, text_id) in enumerate(cards):
        if i < len(members):
            m = members[i]
            set_text(by_id(s9, name_id), m["name"], fit=(16, 11), where=f"9/имя {i + 1}")
            set_text(by_id(s9, text_id), f"{m['role']}\n{m['nick']}\n{m['phone']}\n{m['work']}",
                     size=body_pt, where=f"9/карточка {i + 1}")
        else:
            for sid in (name_id, text_id, frames[i], pics[i]):
                sh = by_id(s9, sid)
                sh._element.getparent().remove(sh._element)

    s10 = prs.slides[9]
    set_text(by_id(s10, 37), d["story"], fit=(14, 9), where="10/история команды")
    set_text(by_id(s10, 43), d["why_task"], fit=(14, 9), where="10/почему эта задача")
    set_text(by_id(s10, 40), d["challenges"], fit=(14, 9), where="10/сложности")

    s11 = prs.slides[10]
    # две колонки рядом — один кегль на обе
    col_pt = min(fit_size(d[key], by_id(s11, sid).width / 914400,
                          by_id(s11, sid).height / 914400, 14, 9)
                 for key, sid in (("tech_essence", 3), ("marketing_essence", 7)))
    set_text(by_id(s11, 3), d["tech_essence"], size=col_pt, where="11/техническая суть")
    set_text(by_id(s11, 7), d["marketing_essence"], size=col_pt, where="11/маркетинговая суть")


def add_solution_slide(prs: Presentation, title: str, bullets: list[str], no: int) -> None:
    layout = next(l for l in prs.slide_layouts if l.name == "Заголовок и объект")
    s = prs.slides.add_slide(layout)
    # рамка заголовка объявлена в одну строку (0,41″), но до текста ниже — 0,65″
    set_text(s.shapes.title, title, fit=(20, 14), where=f"{no}/заголовок", box=(10.79, 0.62))
    body = next(ph for ph in s.placeholders if ph.placeholder_format.idx != 0)
    tf = body.text_frame
    tf.word_wrap = True
    tf.text = bullets[0] if bullets else ""
    for b in bullets[1:]:
        p = tf.add_paragraph()
        p.text = b
    text = "\n".join(bullets)
    w, h = body.width / 914400, body.height / 914400
    # у списка есть межабзацный отступ: считаем каждый пункт как строку с запасом
    pt = fit_size(text + "\n" * len(bullets), w, h, 14.5, 9)
    if not fits(text + "\n" * len(bullets), w, h, pt):
        overflow.append(f"{no}/текст: {pt:g} пт не хватает при {h:.2f}″")
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size = Pt(pt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("content", nargs="?", default="docs/presentation.json")
    ap.add_argument("--out", default="Презентация unecon.tech.pptx")
    ap.add_argument("--team", default=str(TEAM_FILE),
                    help="файл с контактами участников (вне репозитория)")
    ap.add_argument("--example", action="store_true", help="записать пример JSON и выйти")
    args = ap.parse_args()

    if args.example:
        p = ROOT / "docs" / "presentation.example.json"
        p.write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=2))
        print("пример:", p)
        return

    d = json.loads(Path(args.content).read_text())
    people = read_team_contacts(Path(args.team))
    prs = Presentation(TEMPLATE)
    fill_mandatory(prs, d, people)

    # Сначала добавляем слайды решения (они встают в конец), и только потом
    # удаляем лишние слайды шаблона: если удалить раньше, python-pptx выдаёт
    # новым слайдам имена удалённых частей и файл получается битым.
    n_template = len(prs.slides)
    for i, sl in enumerate(d.get("solution_slides", []), start=12):
        add_solution_slide(prs, sl["title"], sl.get("bullets", []), i)

    # Оставляем обязательные 7–11 (индексы 6..10) и всё добавленное; идём с конца.
    for i in range(n_template - 1, -1, -1):
        if not 6 <= i <= 10:
            delete_slide(prs, i)

    total = len(prs.slides)
    if total > 15:
        sys.exit(f"слайдов {total} — больше 15, сократите solution_slides")
    prs.save(args.out)
    print(f"готово: {args.out} ({total} слайдов)")

    if missing_contacts:
        print("\nНЕ ХВАТАЕТ ДАННЫХ (на слайде стоит заглушка «%s»):" % MISSING)
        for name, field in missing_contacts:
            print(f"  — {name}: {field}")
    if overflow:
        print("\nТЕКСТ НЕ ВЛЕЗАЕТ В РАМКУ (оценка по ширине знака Montserrat):")
        for line in overflow:
            print(f"  — {line}")


if __name__ == "__main__":
    main()
