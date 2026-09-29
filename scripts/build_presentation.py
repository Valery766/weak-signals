"""Сборка презентации из шаблона организаторов.

Слайды 7–11 шаблона обязательны и сохраняются в исходном дизайне — скрипт
только подставляет в них текст. Слайды решения не строятся с нуля: скрипт
берёт слайды-примеры того же шаблона (12–29), заполняет их фигуры текстом
и картинками и переставляет в нужном порядке, а неиспользованное удаляет.
Так сохраняются фон, рамки, иконки и типографика оригинала.

    .venv/bin/python scripts/build_presentation.py docs/presentation.json \
        --out "unecon.tech — Слабые сигналы.pptx"

Формат JSON: см. docs/presentation.example.json (создаётся этим же скриптом
при запуске с --example). Слайд решения описывается так:

    {"layout": "photo", "title": "…", "bullets": ["…"], "figure": "stages.png"}

Ключ ``layout`` выбирает макет из RECIPES; без него слайд собирается
по-старому — заголовок и маркированный список на «Заголовке и объекте».
Картинки ищутся в docs/presentation-figures/ (их делает
scripts/presentation_figures.py) либо по абсолютному пути.

Контакты участников (ник, телефон, место работы/учёбы) в JSON не хранятся —
репозиторий публичный. Они подмешиваются при сборке из КОМАНДА.md
(каталог выше репозитория, вне git); путь меняется ключом --team.
Чего в КОМАНДА.md нет, то попадает на слайд явной заглушкой, а скрипт
печатает список недостающего.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path

from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Pt

ROOT = Path(__file__).resolve().parents[1]
#: где обычно лежит шаблон организаторов. Путь задаётся ключом --template;
#: без него шаблон ищется в соседних каталогах проекта.
TEMPLATE_NAME = "ЛЦТ2026 Шаблон презентации.pptx"
TEMPLATE_HINTS = (
    ROOT.parent / "ВАЖНО - ТЗ и материалы от организаторов" / TEMPLATE_NAME,
    ROOT.parent / "04-ОРГАНИЗАЦИОННЫЕ-МАТЕРИАЛЫ" / "Оригиналы-организаторов" / TEMPLATE_NAME,
    ROOT.parent / TEMPLATE_NAME,
)
TEMPLATE = next((p for p in TEMPLATE_HINTS if p.exists()), TEMPLATE_HINTS[0])
TEAM_FILE = ROOT.parent / "КОМАНДА.md"
FIGURES = ROOT / "docs" / "presentation-figures"
#: портреты участников: файл называется именем участника из presentation.json.
#: Это персональные данные, поэтому по умолчанию они лежат рядом с КОМАНДА.md,
#: вне репозитория (репозиторий публичный). Путь задаётся ключом --photos.
PHOTO_DIR = TEAM_FILE.parent / "photos"
EMU = 914400
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"

# Палитра слайда «Оформление» шаблона. Нужна там, где в слайде-примере текст
# набран «образцом» — светло-серым по светлому фону.
INK = "1C1D22"          # базовый тёмный
DEEP = "310F53"         # акцент: тёмно-фиолетовый
CRIMSON = "FF0053"      # акцент: основной

#: правее этой отметки идёт полоса логотипов организаторов — плашку
#: заголовка туда пускать нельзя
LOGOS_LEFT_IN = 7.30

#: чем заменяется отсутствующий в КОМАНДА.md контакт — видно и на слайде, и в отчёте
MISSING = "– заполнить"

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
        {"layout": "photo", "title": "Заголовок-утверждение",
         "bullets": ["…"], "figure": "stages.png"},
        {"layout": "points", "title": "…", "figure": "pipeline.png",
         "steps": ["…"]},
        {"layout": "stats-donut", "title": "…", "figure": "features.png",
         "cards": [{"title": "0,819", "text": "…"}]},
        {"title": "Без layout — как раньше: заголовок и список",
         "bullets": ["…"]},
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
             box: tuple[float, float] | None = None,
             color: str | None = None) -> None:
    """Заменить текст фигуры, сохранив форматирование первого абзаца.

    ``fit=(max_pt, min_pt)`` — подобрать кегль под размер рамки. Если не
    влезает даже на min_pt, фигура попадает в отчёт ``overflow``.
    ``box=(ширина, высота)`` в дюймах — считать по этой рамке, а не по
    габаритам фигуры (нужно для заголовков: их рамка объявлена в одну
    строку, а места под ними больше).

    ``color`` — шестнадцатеричный цвет. В слайдах-примерах шаблона текст
    задуман как «образец» и набран очень светлым; на настоящем содержании
    это нечитаемо, поэтому цвет выставляется явно — из палитры шаблона.
    """
    tf = shape.text_frame
    first = tf.paragraphs[0]
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for r in list(first.runs)[1:]:
        r._r.getparent().remove(r._r)
    # Разрыв строки внутри абзаца шаблона (Shift+Enter после текста-образца)
    # при копировании абзаца размножался: между пунктами вставала пустая
    # строка. Абзацы у нас разделяются переводом строки, разрывы не нужны.
    for br in first._p.findall(f"{{{A_NS}}}br"):
        first._p.remove(br)
    lines = [typo(line) for line in text.split("\n")]
    was_empty = not first.runs
    if first.runs:
        first.runs[0].text = lines[0]
    else:
        first.text = lines[0]
        # В пустой рамке шаблона оформление будущего текста записано в
        # свойствах конца абзаца (endParaRPr): кегль, цвет темы, гарнитура.
        # Так текст ложится, когда его набирают в PowerPoint; переносим эти
        # свойства в созданный прогон, а не оставляем умолчание мастера.
        end = first._p.find(f"{{{A_NS}}}endParaRPr")
        if was_empty and end is not None and first.runs:
            r = first.runs[0]._r
            old = r.find(f"{{{A_NS}}}rPr")
            if old is not None:
                r.remove(old)
            new = copy.deepcopy(end)
            new.tag = f"{{{A_NS}}}rPr"
            new.attrib.pop("dirty", None)
            r.insert(0, new)
    # Остальные абзацы — копии первого: так к ним переходят и свойства
    # абзаца (маркер, отступ), и свойства прогона (кегль, цвет). Если
    # создавать абзац с нуля, он берёт умолчание плейсхолдера, а в этом
    # шаблоне умолчание светлое — «под образец» — и текст теряется.
    body = first._p.getparent()
    for line in lines[1:]:
        el = copy.deepcopy(first._p)
        runs = el.findall(f"{{{A_NS}}}r")
        for extra in runs[1:]:
            el.remove(extra)
        if runs:
            t = runs[0].find(f"{{{A_NS}}}t")
            t.text = line
        body.append(el)

    if fit:
        w, h = box or (shape.width / 914400, shape.height / 914400)
        size = fit_size(text, w, h, fit[0], fit[1])
        if not fits(text, w, h, size):
            need = _lines_at(text, w, size) * size * LINE_H / 72
            overflow.append(f"{where or shape.name}: {size:g} пт, нужно {need:.2f}″ при {h:.2f}″")
    if size:
        # снимаем stale-масштаб автоподбора шаблона, иначе PowerPoint наложит его
        # поверх выставленного кегля
        for tag in tf._txBody.findall(f".//{{{A_NS}}}normAutofit"):
            tag.attrib.pop("fontScale", None)
            tag.attrib.pop("lnSpcReduction", None)
        for p in tf.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size)
    if color:
        for p in tf.paragraphs:
            for r in p.runs:
                r.font.color.rgb = RGBColor.from_string(color)


#: предлоги, союзы и частицы, после которых перенос строки читается как ошибка
_SHORT_WORD = re.compile(
    r"(?<![\wА-Яа-яЁё])"
    r"([АаВвИиКкОоСсУуЯяЖж]|[Дд]о|[Нн]а|[Пп]о|[Зз]а|[Ии]з|[Оо]т|[Нн]е|[Нн]о|"
    r"[Тт]о|[Жж]е|[Лл]и|[Бб]ы|[Пп]ри|[Дд]ля|[Кк]ак|[Ии]ли) ")


def typo(text: str) -> str:
    """Неразрывные пробелы там, где перенос выглядит ошибкой набора.

    Однобуквенные и короткие служебные слова не остаются в конце строки
    («сигналов с / описанием»), тире не начинает строку, число не отрывается
    от единицы («112 / ₽ в сутки»). Меняются только пробелы – не буквы и не
    оформление, поэтому правило применяется и к обязательным слайдам.
    """
    text = text.replace(" – ", "\u00a0– ")
    prev = None
    while prev != text:
        prev = text
        text = _SHORT_WORD.sub("\\1\u00a0", text)
    text = re.sub(r"(\d) (%|₽|мин|с|ч|лет|года|год|раз|шт)(?=[\s.,;:)]|$)", "\\1\u00a0\\2", text)
    return text


def fill_runs(shape, rows: list[list[str]], where: str = "") -> None:
    """Вписать значения в абзацы и прогоны рамки шаблона на их места.

    В отличие от set_text абзацы не копируются с первого: каждый сохраняет
    своё оформление из шаблона – жирная подпись и обычное значение, курсивный
    подпункт с маркером, отбивку перед первым пунктом. Лишние прогоны
    удаляются; недостающий прогон (значение после подписи) копируется с
    последнего и набирается без жирного.
    """
    paras = shape.text_frame.paragraphs
    if len(rows) != len(paras):
        overflow.append(f"{where}: в рамке шаблона {len(paras)} абзацев, значений {len(rows)}")
    for p, texts in zip(paras, rows):
        runs = list(p.runs)
        for br in p._p.findall(f"{{{A_NS}}}br"):
            p._p.remove(br)
        for i, r in enumerate(runs):
            if i < len(texts) and texts[i] != "":
                r.text = typo(texts[i])
            else:
                r._r.getparent().remove(r._r)
        for extra in texts[len(runs):]:
            if not runs or not extra:
                continue
            el = copy.deepcopy(runs[-1]._r)
            rpr = el.find(f"{{{A_NS}}}rPr")
            if rpr is not None:
                rpr.attrib.pop("b", None)
            el.find(f"{{{A_NS}}}t").text = typo(extra)
            runs[-1]._r.addnext(el)


def by_id(slide, shape_id: int):
    for sh in slide.shapes:
        if sh.shape_id == shape_id:
            return sh
    raise KeyError(shape_id)


def drop(slide, *shape_ids: int) -> None:
    for sid in shape_ids:
        sh = by_id(slide, sid)
        sh._element.getparent().remove(sh._element)


#: адрес стенда — его же видит жюри; в шаблоне в адресной строке рамки
#: браузера стоит «www.lider.com»
STAND_URL = "signals.digital-projects.tech"


def retype_address_bars(slide, url: str = STAND_URL) -> None:
    """Подставить адрес стенда в адресные строки рамок браузера.

    Текстовые поля лежат внутри групп-рамок макета «Демо», поэтому обходим
    дерево фигур рекурсивно и ищем по содержимому.
    """
    def scale_of(group) -> float:
        """Во сколько раз координаты внутри группы мельче слайдовых."""
        xfrm = group._element.find(f"{{{P_NS}}}grpSpPr").find(f"{{{A_NS}}}xfrm")
        ext = xfrm.find(f"{{{A_NS}}}ext")
        ch = xfrm.find(f"{{{A_NS}}}chExt")
        if ext is None or ch is None or not int(ch.get("cx")):
            return 1.0
        return int(ext.get("cx")) / int(ch.get("cx"))

    def walk(shapes, scale=1.0):
        for sh in shapes:
            if sh.shape_type is not None and str(sh.shape_type).startswith("GROUP"):
                walk(sh.shapes, scale * scale_of(sh))
            elif sh.has_text_frame and "lider" in sh.text_frame.text.lower():
                # адрес длиннее шаблонного «www.lider.com», поэтому кегль
                # подбираем под ширину строки (внутри группы она в своём
                # масштабе — иначе получится втрое крупнее и текст обрежется)
                # адрес — одно «слово», переносить его некуда, поэтому
                # кегль считаем прямо по ширине, а не через fit_size
                w = sh.width / EMU * scale - INSET_W
                sh.text_frame.word_wrap = False
                sh.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
                set_text(sh, url, size=round(min(9.0, w * 72 / (len(url) * CHAR_W)), 1),
                         where="адресная строка")
    walk(slide.shapes)


# ------------------------------------------------------- заголовок и плашка

def set_pill(slide, pill_id: int, title: str, pt: float) -> None:
    """Подогнать ширину цветной плашки под длину заголовка.

    В шаблоне плашка рассчитана на короткое слово («ДЕМО»), а заголовки у
    нас — утверждения. Растягиваем её по тексту, но не шире поля слайда.
    """
    pill = by_id(slide, pill_id)
    width_in = max(len(line) for line in title.split("\n")) * pt * CHAR_W / 72
    left_in = pill.left / EMU
    pill.width = int(min(LOGOS_LEFT_IN - left_in, width_in + 0.58) * EMU)


#: заголовок не должен залезать под логотипы, поэтому меряем его по узкой
#: рамке
TITLE_BOX = (6.45, 0.55)

# Одна шкала кеглей на все слайды решения. Раньше кегль подбирался под длину
# каждого текста отдельно, и на девяти слайдах выходило девять разных
# размеров заголовка (от 12,5 до 18 pt) и текст карточек от 9,5 до 12,5 pt:
# при листании всё «прыгало». Теперь размеры одни; не влезает — сокращается
# текст, и сборка об этом сообщает.
SOL_TITLE_PT = 16          # заголовок слайда
SOL_HEAD_PT = 14           # заголовок карточки
SOL_BODY_PT = 12           # текст карточки, пункт схемы, подпись к кадру
SOL_LIST_PT = 14           # большой текстовый блок – как тело обязательных слайдов

#: плашка заголовка: одна геометрия и один цвет на всех слайдах решения
PLAQUE = dict(left=0.38, top=0.35, width=6.85, height=0.68)


def put_title(slide, spec: dict, title_id: int, where: str, *,
              pill: int | None = None, box: tuple[float, float] | None = None,
              fit: tuple[float, float] | None = None,
              color: str | None = None) -> None:
    """Заголовок слайда решения: один кегль и одна плашка на весь дек.

    ``fit`` оставлен ради старых вызовов и не используется: кегль заголовка
    один — SOL_TITLE_PT.
    """
    title = spec["title"]
    shape = by_id(slide, title_id)
    if pill is not None:
        # в слайдах-примерах рамка заголовка бывает шириной в одно слово
        # («ДЕМО»), и утверждение в ней переносится и вылезает вверх
        shape.width = int((LOGOS_LEFT_IN - shape.left / EMU - 0.05) * EMU)
        # Плашки в слайдах-примерах разного цвета (фиолетовые и малиновые) и
        # разной ширины. Приводим к одной: малиновая, как на обязательных
        # слайдах, одного размера и в одном месте.
        plaque = by_id(slide, pill)
        plaque.left, plaque.top = int(PLAQUE["left"] * EMU), int(PLAQUE["top"] * EMU)
        plaque.width, plaque.height = int(PLAQUE["width"] * EMU), int(PLAQUE["height"] * EMU)
        plaque.fill.solid()
        plaque.fill.fore_color.rgb = RGBColor.from_string(CRIMSON)
        color = color or "FFFFFF"
    w, h = box or TITLE_BOX
    set_text(shape, title, size=SOL_TITLE_PT, where=where, box=(w, h), color=color)


# --------------------------------------------------------------- картинки

def figure_path(name: str) -> Path:
    p = Path(name)
    if not p.is_absolute():
        p = FIGURES / name
    if not p.exists():
        sys.exit(f"нет картинки {p} — сначала запустите scripts/presentation_figures.py")
    return p


def put_picture(slide, rect: tuple[int, int, int, int], name: str):
    """Вписать картинку в прямоугольник (EMU) с сохранением пропорций."""
    path = figure_path(name)
    left, top, w, h = rect
    iw, ih = PILImage.open(path).size
    k = min(w / iw, h / ih)
    nw, nh = int(iw * k), int(ih * k)
    return slide.shapes.add_picture(str(path), left + (w - nw) // 2,
                                    top + (h - nh) // 2, nw, nh)


def monogram(name: str, w_px: int, h_px: int, out: Path) -> Path:
    """Заглушка портрета: инициалы белым на фирменном фиолетовом.

    Рамки под фото стоят в обязательном макете, и пустыми они читаются как
    незаполненный шаблон: белая дыра на карточке участника. Пока фотографии
    нет, в рамку встаёт монограмма в цвете шаблона – это выглядит намеренно.
    Появится файл в photos/ – он встанет вместо монограммы без правок кода.
    """
    from PIL import ImageDraw, ImageFont

    parts = [w for w in name.split() if w]
    initials = "".join(w[0].upper() for w in parts[:2]) or "?"
    img = PILImage.new("RGB", (w_px, h_px), "#310F53")
    draw = ImageDraw.Draw(img)
    draw.ellipse((-w_px * 0.25, -h_px * 0.45, w_px * 0.85, h_px * 0.75), fill="#3E1566")
    size = int(min(w_px, h_px) * 0.42)
    # Шрифт обязан знать кириллицу: встроенный шрифт PIL её не знает, и
    # инициалы выходили пустыми квадратами.
    font = None
    for path in (sorted(Path.home().glob("Library/Fonts/Montserrat-Bold*"))
                 + sorted(Path.home().glob("Library/Fonts/Montserrat-*"))
                 + [Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
                    Path("/System/Library/Fonts/Helvetica.ttc")]):
        try:
            trial = ImageFont.truetype(str(path), size)
        except OSError:
            continue
        if trial.getmask(initials).size[0] > 0:
            font = trial
            break
    if font is None:
        font = ImageFont.load_default(size)
    b = draw.textbbox((0, 0), initials, font=font)
    draw.text(((w_px - b[2] + b[0]) / 2, (h_px - b[3] + b[1]) / 2 - b[1]),
              initials, font=font, fill="#FFFFFF")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


_photo_dir: Path | None = None


def photo_dir() -> Path:
    """Каталог портретов: ключ --photos, иначе рядом с файлом команды."""
    return _photo_dir or PHOTO_DIR


def member_photo(name: str) -> Path | None:
    """Файл портрета участника или None, если его не положили."""
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        path = photo_dir() / (name + ext)
        if path.exists():
            return path
    return None


def team_collage(paths: list[Path], w_in: float, h_in: float, out: Path) -> Path:
    """«Фото команды» из портретов участников: портреты рядом, по высоте рамки.

    На слайде 8 шаблона рамка подписана «Фото команды». Общего снимка у нас
    нет, поэтому рамку заполняют портреты участников, поставленные рядом. Лица
    держатся в верхней трети: у паспортного портрета снизу режется плечо, а не
    макушка. Файл пишется рядом с портретами – вне репозитория.
    """
    H = 1200
    W = int(H * w_in / h_in)
    gap = int(H * 0.012)
    n = len(paths)
    cell = (W - gap * (n - 1)) // n
    canvas = PILImage.new("RGB", (W, H), "#FFFFFF")
    for i, path in enumerate(paths):
        with PILImage.open(path) as im:
            im = im.convert("RGB")
            # Портрет целиком по высоте рамки: при обрезке до ширины ячейки
            # срезалась макушка. Фон у паспортных портретов белый, поэтому
            # поля по бокам ячейки белые и сливаются с фоном снимка.
            nw = int(im.width * H / im.height)
            im = im.resize((nw, H), PILImage.LANCZOS)
            if nw > cell:
                im = im.crop(((nw - cell) // 2, 0, (nw - cell) // 2 + cell, H))
                nw = cell
        canvas.paste(im, (i * (cell + gap) + (cell - nw) // 2, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    return out


def crop_into(slide, holder_id: int, path: Path, top_bias: float = 0.5):
    """Вписать файл в рамку макета, обрезав лишнее, а не растянув.

    Геометрия рамки не меняется: портрет встаёт ровно туда, где шаблон
    оставил под него место. ``top_bias`` – какая доля лишней высоты режется
    сверху; у портрета важнее верх, поэтому по умолчанию для лиц берут 0,25.
    """
    holder = by_id(slide, holder_id)
    left, top, w, h = rect_of(holder)
    drop(slide, holder_id)
    iw, ih = PILImage.open(path).size
    k = max(w / iw, h / ih)
    nw, nh = int(iw * k), int(ih * k)
    pic = slide.shapes.add_picture(str(path), left, top, nw, nh)
    if nw > w:
        c = (nw - w) / nw / 2
        pic.crop_left = pic.crop_right = c
    if nh > h:
        c = (nh - h) / nh
        pic.crop_top, pic.crop_bottom = c * top_bias, c * (1 - top_bias)
    pic.left, pic.top, pic.width, pic.height = left, top, w, h
    return pic


def rect_of(shape, pad_in: float = 0.0) -> tuple[int, int, int, int]:
    pad = int(pad_in * EMU)
    return (shape.left + pad, shape.top + pad,
            shape.width - 2 * pad, shape.height - 2 * pad)


def replace_with_picture(slide, holder_id: int, name: str, pad_in: float = 0.0):
    """Заменить фигуру-заглушку (плейсхолдер картинки, диаграмму) картинкой."""
    holder = by_id(slide, holder_id)
    rect = rect_of(holder, pad_in)
    drop(slide, holder_id)
    return put_picture(slide, rect, name)


def fill_picture(slide, holder_id: int, name: str):
    """Залить прямоугольник картинкой целиком, обрезав лишнее по краям.

    Нужно для полосных рамок макета «Фотографии»: пустые поля рядом с
    фиолетовым фоном выглядели бы заплаткой.
    """
    holder = by_id(slide, holder_id)
    left, top, w, h = rect_of(holder)
    drop(slide, holder_id)
    path = figure_path(name)
    iw, ih = PILImage.open(path).size
    k = max(w / iw, h / ih)
    nw, nh = int(iw * k), int(ih * k)
    pic = slide.shapes.add_picture(str(path), left, top, nw, nh)
    # обрезаем выступающее, а не растягиваем картинку
    if nw > w:
        c = (nw - w) / nw / 2
        pic.crop_left = pic.crop_right = c
    if nh > h:
        c = (nh - h) / nh / 2
        pic.crop_top = pic.crop_bottom = c
    pic.left, pic.top, pic.width, pic.height = left, top, w, h
    return pic


# ------------------------------------------------------------ блоки текста

def put_block(slide, spec_items: list[dict], pairs: list[tuple[int, int]],
              no: int, *, head_fit=(15, 9), body_fit=(12, 7.5),
              numbers: list[int] | None = None,
              head_color: str = DEEP, body_color: str = INK,
              number_color: str = CRIMSON, body_pt: float | None = None) -> None:
    """Заполнить пары «заголовок карточки / текст карточки».

    Кегль один на весь дек (SOL_HEAD_PT и SOL_BODY_PT), а не подбирается по
    слайду: иначе на одном слайде карточки набраны 12 pt, на соседнем 9,5.
    ``head_fit`` и ``body_fit`` оставлены ради старых вызовов. Лишние пары (и
    их номера) удаляются со слайда.
    """
    head_pt, body_pt = SOL_HEAD_PT, body_pt or SOL_BODY_PT
    for i, (hid, bid) in enumerate(pairs):
        if i < len(spec_items):
            it = spec_items[i]
            set_text(by_id(slide, hid), it.get("title", ""), size=head_pt,
                     where=f"{no}/карточка {i + 1} заголовок", color=head_color)
            set_text(by_id(slide, bid), it.get("text", ""), size=body_pt,
                     where=f"{no}/карточка {i + 1}", color=body_color)
            if numbers and i < len(numbers):
                # в шаблоне номера лежат в макете, а в слайде-примере пусты
                set_text(by_id(slide, numbers[i]), f"{i + 1:02d}",
                         where=f"{no}/номер {i + 1}", color=number_color)
        else:
            drop(slide, hid, bid)
            if numbers and i < len(numbers):
                drop(slide, numbers[i])


def align_grid(slide, rows: list[list[int]], cols: list[list[int]]) -> None:
    """Свести фигуры одного ряда к общему верху, одной колонки – к общему левому краю.

    В слайдах-примерах шаблона соседние заголовки карточек стоят со сдвигом
    на 0,02–0,04″ (2,56″ и 2,60″ в одном ряду): глаз ловит это как «прыжок».
    Берём значение первой фигуры ряда или колонки.
    """
    present = {sh.shape_id for sh in slide.shapes}
    for ids in rows:
        ids = [i for i in ids if i in present]
        if ids:
            top = by_id(slide, ids[0]).top
            for i in ids[1:]:
                by_id(slide, i).top = top
    for ids in cols:
        ids = [i for i in ids if i in present]
        if ids:
            left = by_id(slide, ids[0]).left
            for i in ids[1:]:
                by_id(slide, i).left = left


def _wh(slide, shape_id: int) -> tuple[float, float]:
    sh = by_id(slide, shape_id)
    return sh.width / EMU, sh.height / EMU


def put_list(slide, shape_id: int, lines: list[str], no: int, where: str,
             fit=None, color: str = INK) -> None:
    text = "\n".join(lines)
    w, h = _wh(slide, shape_id)
    # Большой текстовый блок набирается кеглем тела обязательных слайдов
    # шаблона (14 pt): мельче он оставлял пустой половину своей карточки.
    # У списка есть межабзацный отступ: считаем каждый пункт с запасом.
    pt = SOL_LIST_PT
    if not fits(text + "\n" * len(lines), w, h, pt):
        overflow.append(f"{no}/{where}: {pt:g} пт не хватает при {h:.2f}″")
    set_text(by_id(slide, shape_id), text, size=pt, where=f"{no}/{where}",
             color=color)
    # Отбивка между пунктами: без неё пункты слипались в один абзац, а низ
    # карточки оставался пустым.
    for para in by_id(slide, shape_id).text_frame.paragraphs:
        para.space_after = Pt(9)


# ------------------------------------------------------------------ макеты
#
# Каждый макет — слайд-пример шаблона (индекс с нуля) и функция, которая
# раскладывает по его фигурам содержимое из JSON. Номера фигур взяты из
# самого шаблона, поэтому оформление остаётся оригинальным.

def _photo(slide, sl, no):                                   # шаблон, слайд 14
    """Белая карточка с текстом слева, картинка во всю высоту справа."""
    put_title(slide, sl, 3, f"{no}/заголовок", box=(5.15, 0.70), fit=(17, 11),
              color=DEEP)
    put_list(slide, 7, sl.get("bullets", []), no, "текст", fit=(12.5, 8))
    fill_picture(slide, 4, sl["figure"])


def _points(slide, sl, no):                                  # шаблон, слайд 20
    """Схема в белой карточке слева, пять плашек-пунктов справа."""
    put_title(slide, sl, 14, f"{no}/заголовок", pill=2)
    card = by_id(slide, 15)
    drop(slide, 4)
    put_picture(slide, rect_of(card, 0.22), sl["figure"])
    steps = sl.get("steps", [])
    ids = [5, 6, 7, 8, 9]
    pills = [17, 18, 19, 23, 24]
    pt = SOL_BODY_PT
    # Текст пункта стоял у верха своей плашки, нижняя половина пустовала:
    # рамку текста совмещаем с плашкой и ставим текст по середине.
    for sid, pill in zip(ids, pills):
        present = {sh.shape_id for sh in slide.shapes}
        if sid in present and pill in present:
            t, pl = by_id(slide, sid), by_id(slide, pill)
            left, width = t.left, t.width
            t.left, t.top, t.width, t.height = left, pl.top, width, pl.height
            t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, sid in enumerate(ids):
        if i < len(steps):
            set_text(by_id(slide, sid), steps[i], size=pt,
                     where=f"{no}/пункт {i + 1}", color=INK)
        else:
            drop(slide, sid, pills[i])


def _stats_donut(slide, sl, no):                             # шаблон, слайд 23
    """График слева, четыре подписи справа (светлый фон)."""
    put_title(slide, sl, 14, f"{no}/заголовок", pill=2)
    replace_with_picture(slide, 12, sl["figure"])
    put_block(slide, sl.get("cards", []), [(3, 4), (5, 6), (7, 8), (9, 10)], no,
              head_fit=(14, 9), body_fit=(10.5, 7.5), head_color=CRIMSON)


def _stats_bars(slide, sl, no):                              # шаблон, слайд 22
    """То же, но график шире: под график по темам."""
    put_title(slide, sl, 15, f"{no}/заголовок", pill=2)
    replace_with_picture(slide, 12, sl["figure"])
    put_block(slide, sl.get("cards", []), [(3, 4), (5, 6), (7, 8), (9, 10)], no,
              head_fit=(14, 9), body_fit=(10.5, 7.5), head_color=CRIMSON)


def _photos(slide, sl, no):                                  # шаблон, слайд 19
    """Текстовый блок слева-сверху, широкий кадр под ним и высокий справа.

    В шаблоне справа две рамки друг над другом. Если кадров всего два,
    верхняя правая растягивается на всю высоту столбца, а нижняя убирается:
    два крупных кадра читаются, три мелких — нет.
    """
    put_title(slide, sl, 10, f"{no}/заголовок", pill=2)
    # Верх содержимого – на 0,37″ ниже плашки заголовка, как на соседних
    # слайдах: в примере шаблона текстовый блок почти касался плашки.
    content_top = int((PLAQUE["top"] + PLAQUE["height"] + 0.37) * EMU)
    for hid in (6, 3):
        holder = by_id(slide, hid)
        # у рамки, унаследованной из макета, своих координат нет: задаём все
        # четыре, иначе python-pptx запишет левый край и ширину нулями
        left, top, width, height = holder.left, holder.top, holder.width, holder.height
        delta = content_top - top
        if delta > 0:
            holder.left, holder.top = left, top + delta
            holder.width, holder.height = width, height - delta
    put_list(slide, 6, sl.get("bullets", []), no, "текст", fit=(13, 8.5))
    figs = sl.get("figures", [])
    tall, strip = by_id(slide, 3), by_id(slide, 4)
    if len(figs) < 3:
        # у унаследованного плейсхолдера координаты берутся из макета;
        # выставляем все четыре, иначе python-pptx запишет смещение 0,0
        left, top, width = tall.left, tall.top, tall.width
        bottom = strip.top + strip.height
        tall.left, tall.top, tall.width = left, top, width
        tall.height = bottom - top
        drop(slide, 4)
    for i, hid in enumerate((5, 3, 4)):                      # широкий, высокий, полоса
        if i < len(figs):
            replace_with_picture(slide, hid, figs[i])
        elif i < 2:
            drop(slide, hid)


def _wide(slide, sl, no):                                    # шаблон, слайд 13
    """Одна белая карточка во весь слайд: одна широкая схема или две рядом."""
    # В этом примере шаблона заголовок стоит без плашки – единственный на
    # весь дек. Кладём под него ту же малиновую плашку, что на остальных
    # слайдах решения, и ставим текст на её место: иначе при листании
    # заголовок «прыгает».
    title = by_id(slide, 2)
    plaque = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                    int(PLAQUE["left"] * EMU), int(PLAQUE["top"] * EMU),
                                    int(PLAQUE["width"] * EMU), int(PLAQUE["height"] * EMU))
    plaque.adjustments[0] = 0.28
    plaque.fill.solid()
    plaque.fill.fore_color.rgb = RGBColor.from_string(CRIMSON)
    plaque.line.fill.background()
    plaque.shadow.inherit = False
    title._element.addprevious(plaque._element)          # плашка под текстом
    # верх на 0,05″ выше, чем у рамок остальных примеров: у этой рамки другой
    # внутренний отступ, и базовая линия иначе садилась ниже соседних слайдов
    title.left, title.top = int(0.58 * EMU), int(0.41 * EMU)
    title.width, title.height = int(6.67 * EMU), int(0.46 * EMU)
    put_title(slide, sl, 2, f"{no}/заголовок", color="FFFFFF")
    card = by_id(slide, 4)
    drop(slide, 3)
    figs = sl.get("figures") or [sl["figure"]]
    left, top, w, h = rect_of(card, 0.22)
    step = w // len(figs)
    for i, name in enumerate(figs):
        put_picture(slide, (left + i * step, top, step, h), name)


def _demo1(slide, sl, no):                                   # шаблон, слайд 26
    """Кадр в рамке планшета по центру, три подписи снизу."""
    put_title(slide, sl, 9, f"{no}/заголовок", pill=3)
    retype_address_bars(slide)
    replace_with_picture(slide, 2, sl["figure"])
    caps = sl.get("captions", [])
    ids = [4, 5, 6]
    pt = SOL_BODY_PT
    for i, sid in enumerate(ids):
        if i < len(caps):
            set_text(by_id(slide, sid), caps[i], size=pt,
                     where=f"{no}/подпись {i + 1}", color=INK)
        else:
            drop(slide, sid)


def _demo2(slide, sl, no):                                   # шаблон, слайд 27
    """Два кадра в рамках браузера, под каждым подпись."""
    put_title(slide, sl, 55, f"{no}/заголовок", pill=2)
    retype_address_bars(slide)
    figs = sl.get("figures", [])
    for i, hid in enumerate((5, 6)):
        if i < len(figs):
            replace_with_picture(slide, hid, figs[i])
    caps = sl.get("captions", [])
    pt = SOL_BODY_PT
    for i, sid in enumerate((3, 4)):
        set_text(by_id(slide, sid), caps[i] if i < len(caps) else "",
                 size=pt, where=f"{no}/подпись {i + 1}", color=INK)


def _grid6(slide, sl, no):                                   # шаблон, слайд 18
    """Шесть нумерованных блоков в две колонки."""
    put_title(slide, sl, 14, f"{no}/заголовок", pill=23)
    for bid in (3, 5, 7, 9, 11, 13):
        # в шаблоне под описание отведена одна строка, между блоками 1,7″
        # свободных: растягиваем рамку, чтобы текст шёл нормальным кеглем
        by_id(slide, bid).height = int(1.30 * EMU)
    put_block(slide, sl.get("cards", []),
              [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)], no,
              head_fit=(13.5, 9), body_fit=(12, 8),
              numbers=[15, 16, 17, 18, 19, 20])
    # две колонки по три блока: блоки 1–3 слева, 4–6 справа
    align_grid(slide,
               rows=[[2, 8], [3, 9], [15, 18], [4, 10], [5, 11], [16, 19],
                     [6, 12], [7, 13], [17, 20]],
               cols=[[2, 4, 6], [3, 5, 7], [8, 10, 12], [9, 11, 13],
                     [15, 16, 17], [18, 19, 20]])


def _cols4(slide, sl, no):                                   # шаблон, слайд 16
    """Четыре колонки-карточки с номерами."""
    put_title(slide, sl, 14, f"{no}/заголовок", pill=10)
    # Карточки высокие: текст набирается кеглем больших блоков, иначе он
    # занимал верхнюю треть карточки, а низ оставался пустым.
    put_block(slide, sl.get("cards", []), [(2, 3), (4, 5), (6, 7), (8, 9)], no,
              numbers=[15, 16, 17, 18], body_pt=SOL_LIST_PT)
    align_grid(slide, rows=[[2, 4, 6, 8], [3, 5, 7, 9], [15, 16, 17, 18]], cols=[])
    # Текст карточки стоит в шаблоне на 0,6″ ниже заголовка: между «Кому» и
    # его текстом зияла пустая полоса. Подтягиваем текст к заголовку.
    present = {sh.shape_id for sh in slide.shapes}
    for head, body in ((2, 3), (4, 5), (6, 7), (8, 9)):
        if head in present and body in present:
            by_id(slide, body).top = by_id(slide, head).top + int(0.50 * EMU)


#: имя макета в JSON → (индекс слайда-примера в шаблоне, функция заполнения)
RECIPES = {
    "photo": (13, _photo),
    "points": (19, _points),
    "stats-donut": (22, _stats_donut),
    "stats-bars": (21, _stats_bars),
    "wide": (12, _wide),
    "photos": (18, _photos),
    "demo1": (25, _demo1),
    "demo2": (26, _demo2),
    "grid6": (17, _grid6),
    "cols4": (15, _cols4),
}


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


#: колонтитулы макета (дата, подвал, номер слайда) — их не трогаем
FOOTER_PLACEHOLDERS = {2, 3, 4}


def clear_layout_samples(prs: Presentation) -> None:
    """Стереть «Образец текста» из макетов, оставшихся в презентации.

    PowerPoint текст плейсхолдеров макета не показывает, а LibreOffice при
    экспорте в PDF рисует его под содержимым слайда — на слайде появляются
    призраки «Образец текста» и «ОБРАЗЕЦ ЗАГОЛОВКА». PDF мы отдаём жюри,
    поэтому чистим; на дизайн это не влияет — весь видимый текст лежит
    в самих слайдах.
    """
    seen: set[int] = set()
    for slide in prs.slides:
        layout = slide.slide_layout
        if id(layout._element) in seen:
            continue
        seen.add(id(layout._element))
        for sh in layout.shapes:
            if not (sh.is_placeholder and sh.has_text_frame):
                continue
            if sh.placeholder_format.idx in FOOTER_PLACEHOLDERS:
                continue
            sh.text_frame.clear()


def finish_slide_numbers(prs: Presentation, first_solution: int) -> None:
    """Номер слайда на слайдах решения: одно место и поверх картинок.

    Слайды решения собраны из разных примеров шаблона, и номер у одного из
    них стоял на 0,24″ правее остальных. Кроме того, картинка, вставленная
    после номера, закрывала его. Обязательные слайды не трогаем.
    """
    ref = None
    for slide in list(prs.slides)[:first_solution]:
        for sh in slide.shapes:
            if sh.is_placeholder and "SLIDE_NUMBER" in str(sh.placeholder_format.type):
                ref = (sh.left, sh.top, sh.width, sh.height)
                break
        if ref:
            break
    for slide in list(prs.slides)[first_solution:]:
        for sh in slide.shapes:
            if sh.is_placeholder and "SLIDE_NUMBER" in str(sh.placeholder_format.type):
                if ref:
                    sh.left, sh.top, sh.width, sh.height = ref
                tree = sh._element.getparent()
                tree.remove(sh._element)
                tree.append(sh._element)


def set_properties(prs: Presentation, d: dict) -> None:
    """Свойства файла: в шаблоне остались «Презентация PowerPoint» и автор
    шаблона. Название видно во вкладке браузера, когда PDF открывают по ссылке."""
    cp = prs.core_properties
    cp.title = f"{d['team']} – ЛЦТ 2026 – Слабые сигналы"
    cp.subject = d.get("task", "").replace("\n", " ")
    cp.author = d["team"]
    cp.last_modified_by = d["team"]
    cp.keywords = "ЛЦТ 2026; Газпромбанк.Тех; слабые сигналы"


def reorder(prs: Presentation, keep: list[int]) -> None:
    """Оставить слайды с индексами keep в указанном порядке, прочие удалить."""
    lst = prs.slides._sldIdLst
    items = list(lst)
    for el in items:
        lst.remove(el)
    for i in keep:
        lst.append(items[i])
    for i, el in enumerate(items):
        if i not in keep:
            prs.part.drop_rel(el.rId)


def fill_mandatory(prs: Presentation, d: dict, people: dict[str, dict[str, str]]) -> None:
    """Слайды 7–11 шаблона (индексы 6–10)."""
    s7 = prs.slides[6]
    # Кегли обязательных слайдов взяты из шаблона и не подбираются: организаторы
    # требуют сохранить дизайн слайдов 7–11, а подбор ужимал текст до 9–11,5 pt
    # там, где шаблон набран 12–16. Не влезает — сокращаем текст, а не шрифт;
    # о таком тексте сборка сообщает в отчёте ниже.
    set_text(by_id(s7, 3), d["team"], size=48, where="7/название команды")
    # Два абзаца, а не перенос: у рамки шаблона отступ первой строки, и при
    # переносе вторая строка уходила к самому краю слайда. Параметры абзаца
    # не меняются – каждая строка просто становится своим абзацем.
    set_text(by_id(s7, 5), d["task"], size=18, where="7/название задачи")
    # Рамка «Логотип/логотипы постановщика задачи» шаблона: макет титула
    # называет её обязательной, а она оставалась пустой. Знак взят из титула ТЗ
    # (белый на прозрачном) и вписывается ровно в эту рамку — её положение и
    # размер шаблонные и не меняются. Организаторы требуют сохранить дизайн и
    # структуру слайдов 7–11, поэтому ничего, кроме содержимого, тут не двигаем.
    logo = d.get("logo", "logo-gazprombank-tech.png")
    if logo and (FIGURES / logo).exists():
        replace_with_picture(s7, 4, logo)
    else:
        print(f"  логотип постановщика не найден ({logo}) — рамка на титуле пуста",
              file=sys.stderr)

    # Заголовки слайдов 8–10 в шаблоне пустые: макет подсказывает формулу
    # «КОМАНДА «НАЗВАНИЕ»», но текста в слайде нет, и малиновая плашка выходит
    # пустой полосой. Заполняем той же формулой.
    # Заголовки слайдов 8–10 в шаблоне пустые, макет подсказывает формулу
    # «КОМАНДА «НАЗВАНИЕ»». Организаторы: «менять сетку, расположение блоков
    # или форматирование нельзя», поэтому кегль и цвет не задаём.
    team_head = d.get("members_title") or f"КОМАНДА «{d['team'].upper()}»"
    for idx in (7, 8, 9):
        slide = prs.slides[idx]
        head = next((sh for sh in slide.shapes
                     if sh.is_placeholder and sh.placeholder_format.idx == 0
                     and sh.has_text_frame and not sh.text_frame.text.strip()), None)
        if head is None:
            continue
        on_plaque = any(sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE
                        and abs(sh.top - head.top) < int(0.3 * EMU)
                        and sh.left <= head.left and sh.width < head.width
                        for sh in slide.shapes)
        text = team_head
        if on_plaque:
            # плашка шаблона 4,32″: длинное название с кавычками выходит за неё,
            # без внутренних кавычек садится с равными полями слева и справа
            text = d.get("members_title_short") or f"КОМАНДА {d['team'].upper()}"
        # Оформление берётся из рамки шаблона (свойства конца абзаца): на
        # слайде 8 это 24 pt и цвет темы accent5, на слайдах 9–10 – стиль
        # мастера. Так текст ложится при наборе в PowerPoint.
        set_text(head, text, where=f"{idx + 1}/заголовок")

    s8 = prs.slides[7]
    # Рамка «Фото команды» (шаблон, слайд 8): заполняется портретами
    # участников. Геометрия рамки шаблонная и не меняется. Нет портретов –
    # рамка остаётся пустой, как в примере организаторов.
    faces = [member_photo(m["name"]) for m in d["members"]]
    if faces and all(faces):
        frame = by_id(s8, 2)
        collage = team_collage(faces, frame.width / EMU, frame.height / EMU,
                               photo_dir() / "team-collage.jpg")
        crop_into(s8, 2, collage)
    # Блок «О команде» заполняется по абзацам шаблона: подписи жирные,
    # значения обычные, а два курсивных подпункта под «Краткое описание»
    # («как образовалась команда?», «место работы/учебы участников?») получают
    # ответы на свои места. Раньше блок собирался одной жирной строкой.
    formed, _, work = d["team_short"].partition(";")
    fill_runs(by_id(s8, 14), [
        ["Капитан: ", d["captain"]],
        ["Кол-во участников: ", f"{d['members_count']} {plural_people(d['members_count'])}"],
        ["Краткое описание: "],
        [d.get("team_formed") or formed.strip()],
        [d.get("team_work") or work.strip()],
        ["Город и регион:", " " + d["city"]],
    ], where="8/о команде")
    set_text(by_id(s8, 5), d["solution_short"], size=14, where="8/суть решения")
    set_text(by_id(s8, 8), d["uniqueness"], size=14, where="8/уникальность")

    s9 = prs.slides[8]
    cards = [(15, 9), (58, 57), (61, 60), (64, 63), (67, 66)]      # (имя, описание) по колонкам
    frames = [17, 56, 59, 62, 65]
    pics = [2, 3, 4, 5, 6]
    members = [member_contacts(m, people) for m in d["members"]]
    # Карточки участников остаются там, где их поставил шаблон: организаторы
    # требуют сохранить дизайн и структуру обязательных слайдов, поэтому
    # заполняется только содержимое.

    # Портреты: файл ищется по имени участника в docs/presentation-figures/photos/.
    # Рамки под фото стоят в обязательном макете, и пустыми они читаются как
    # незаполненный шаблон.
    for i, m in enumerate(members):
        if i >= len(pics):
            break
        path = member_photo(m["name"])
        if path is None:
            frame = by_id(s9, pics[i])
            path = monogram(m["name"],
                            max(300, int(frame.width / EMU * 300)),
                            max(300, int(frame.height / EMU * 300)),
                            photo_dir() / f"monogram-{i + 1}.png")
            print(f"  портрет «{m['name']}» не найден — поставлена монограмма; "
                  f"положите «{m['name']}.jpg» в {photo_dir()}/",
                  file=sys.stderr)
        crop_into(s9, pics[i], path, top_bias=0.25)

    for i, (name_id, text_id) in enumerate(cards):
        if i < len(members):
            m = members[i]
            set_text(by_id(s9, name_id), m["name"], fit=(16, 11), where=f"9/имя {i + 1}")
            # По абзацам шаблона: отбивка 6 pt только перед первым пунктом,
            # как в шаблоне (раньше она копировалась во все пункты).
            fill_runs(by_id(s9, text_id), [[m["role"]], [m["nick"]], [m["phone"]], [m["work"]]],
                      where=f"9/карточка {i + 1}")
        else:
            for sid in (name_id, text_id, frames[i], pics[i]):
                sh = by_id(s9, sid)
                sh._element.getparent().remove(sh._element)

    s10 = prs.slides[9]
    # Один кегль на три блока: при подборе по каждому блоку отдельно третий
    # ответ выходил заметно мельче первых двух, и слайд читался разнокалиберно.
    blocks = ((37, "story", "10/история команды"),
              (43, "why_task", "10/почему эта задача"),
              (40, "challenges", "10/сложности"))
    for sid, key, where in blocks:
        set_text(by_id(s10, sid), d[key], size=14, where=where)

    s11 = prs.slides[10]
    # Обе колонки набраны шаблонными 14 pt, как в самом шаблоне.
    set_text(by_id(s11, 3), d["tech_essence"], size=14, where="11/техническая суть")
    set_text(by_id(s11, 7), d["marketing_essence"], size=14, where="11/маркетинговая суть")


def fill_solution_slide(prs: Presentation, sl: dict, no: int) -> int:
    """Заполнить слайд-пример шаблона содержимым JSON; вернуть его индекс."""
    idx, fn = RECIPES[sl["layout"]]
    fn(prs.slides[idx], sl, no)
    return idx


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


# ------------------------------------------------------------------- PDF

SOFFICE = Path("/opt/homebrew/bin/soffice")
#: каталоги со шрифтами: системные плюс те, куда установлен Montserrat
FONT_DIRS = [Path.home() / "Library" / "Fonts", Path("/Library/Fonts"),
             Path("/System/Library/Fonts")]


def export_pdf(pptx: Path) -> Path | None:
    """Сконвертировать презентацию в PDF рядом с ней.

    LibreOffice в консольном режиме не видит шрифты macOS и молча
    подставляет свою антикву вместо Montserrat, поэтому передаём ему
    собственный fontconfig со списком каталогов. Профиль тоже отдельный:
    иначе кэш шрифтов из прошлого запуска переживает исправление.
    """
    import subprocess
    import tempfile

    if not SOFFICE.exists():
        print(f"\nPDF не собран: нет {SOFFICE}", file=sys.stderr)
        return None
    tmp = Path(tempfile.mkdtemp(prefix="ws-pdf-"))
    conf = tmp / "fonts.conf"
    dirs = "\n".join(f"  <dir>{d}</dir>" for d in FONT_DIRS if d.exists())
    conf.write_text(
        '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
        f"<fontconfig>\n{dirs}\n  <cachedir>{tmp / 'fc'}</cachedir>\n</fontconfig>\n")
    out = pptx.with_suffix(".pdf")
    res = subprocess.run(
        [str(SOFFICE), f"-env:UserInstallation=file://{tmp / 'profile'}",
         "--headless", "--convert-to", "pdf", "--outdir", str(pptx.parent), str(pptx)],
        env={**os.environ, "FONTCONFIG_FILE": str(conf)},
        capture_output=True, text=True)
    if res.returncode != 0 or not out.exists():
        print(f"\nPDF не собран: {res.stderr.strip()[:200]}", file=sys.stderr)
        return None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("content", nargs="?", default="docs/presentation.json")
    ap.add_argument("--out", default="Презентация unecon.tech.pptx")
    ap.add_argument("--team", default=str(TEAM_FILE),
                    help="файл с контактами участников (вне репозитория)")
    ap.add_argument("--photos", default=None,
                    help="каталог портретов участников (по умолчанию – рядом с КОМАНДА.md)")
    ap.add_argument("--template", default=str(TEMPLATE),
                    help="шаблон презентации организаторов (.pptx)")
    ap.add_argument("--pdf", action="store_true",
                    help="сразу сконвертировать в PDF рядом (LibreOffice)")
    ap.add_argument("--example", action="store_true", help="записать пример JSON и выйти")
    args = ap.parse_args()

    if args.example:
        p = ROOT / "docs" / "presentation.example.json"
        p.write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=2))
        print("пример:", p)
        return

    d = json.loads(Path(args.content).read_text())
    people = read_team_contacts(Path(args.team))
    global _photo_dir
    _photo_dir = Path(args.photos) if args.photos else Path(args.team).parent / "photos"
    template = Path(args.template)
    if not template.exists():
        sys.exit(f"шаблон организаторов не найден: {template}\n"
                 f"укажите путь ключом --template")
    prs = Presentation(template)
    fill_mandatory(prs, d, people)

    # Слайды решения: те, у кого есть layout, заполняются прямо в слайдах-
    # примерах шаблона (порядок наводим потом); остальные — как раньше,
    # добавляются в конец на макете «Заголовок и объект».
    n_template = len(prs.slides)
    order: list[int] = [6, 7, 8, 9, 10]                 # обязательные 7–11
    used: set[int] = set()
    extra = 0
    for i, sl in enumerate(d.get("solution_slides", []), start=12):
        if sl.get("layout"):
            if sl["layout"] not in RECIPES:
                sys.exit(f"слайд {i}: неизвестный layout {sl['layout']!r}")
            idx = fill_solution_slide(prs, sl, i)
            if idx in used:
                sys.exit(f"слайд {i}: макет {sl['layout']!r} уже занят другим слайдом")
            used.add(idx)
            order.append(idx)
        else:
            add_solution_slide(prs, sl["title"], sl.get("bullets", []), i)
            order.append(n_template + extra)
            extra += 1

    # Ставим слайды в порядке JSON и выбрасываем всё неиспользованное.
    # Удаляем после наполнения: если удалить раньше, python-pptx выдаёт новым
    # слайдам имена удалённых частей и файл получается битым.
    reorder(prs, order)
    clear_layout_samples(prs)
    finish_slide_numbers(prs, first_solution=5)
    set_properties(prs, d)

    total = len(prs.slides)
    if total > 15:
        sys.exit(f"слайдов {total} — больше 15, сократите solution_slides")
    prs.save(args.out)
    print(f"готово: {args.out} ({total} слайдов)")
    if args.pdf:
        pdf = export_pdf(Path(args.out))
        if pdf:
            print(f"готово: {pdf}")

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
