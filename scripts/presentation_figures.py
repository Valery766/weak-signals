"""Схемы и графики для презентации – PNG 300 dpi в docs/presentation-figures/.

    .venv/bin/python scripts/presentation_figures.py

Все числа берутся из файлов репозитория (`data/model/stage1-metrics.json`,
`docs/metrics-report.md` §7, `docs/SOURCES.md`, `docs/demo-script.md` §0) и
продублированы здесь константами с указанием источника – чтобы расхождение
было видно глазами, а не пряталось в коде.

Палитра и шрифт – из слайда «Оформление» шаблона организаторов:
Montserrat, акценты #FF0053 / #FC3777 / #8A83D1 / #520978 / #310F53.

Кадры интерфейса снимает tools/screenshots/shots-deck.js прямо со стенда.
Ключ --shots включает запасную нарезку из готовых снимков 1366×768 (мельче,
зато без сети); каталог задаётся ключом --shots-dir.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation-figures"
METRICS = ROOT / "data" / "model" / "stage1-metrics.json"
SHOTS_DEFAULT = Path.home() / "Desktop" / "ЛЦТ 2026" / "Кадры для презентации 23.09"

# ------------------------------------------------------------------ палитра
CRIMSON = "#FF0053"        # акцент 1
PINK = "#FC3777"           # акцент 2
ROSE = "#FFD6E4"           # акцент 3 (светлый)
LAVENDER = "#8A83D1"       # акцент 4
PURPLE = "#520978"         # акцент 5
DEEP = "#310F53"           # акцент 6 (тёмный фон)
INK = "#1C1D22"            # базовый тёмный
WHITE = "#FFFFFF"
MUTED = "#6B6B76"          # производный серый для подписей
LINE = "#D8D5E0"           # производный светлый для рамок

DPI = 300


#: Montserrat из brew – переменный шрифт; matplotlib берёт из него самое
#: тонкое начертание, поэтому один раз нарезаем статические 400 и 700.
VAR_FONT = Path.home() / "Library" / "Fonts" / "Montserrat[wght].ttf"
FONT_CACHE = Path(tempfile.gettempdir()) / "ws-montserrat-static"


def ensure_font() -> str:
    """Зарегистрировать Montserrat Regular/Bold; вернуть имя семейства."""
    if not VAR_FONT.exists():
        # Переменного файла рядом нет (например, каталог перенесли) – ищем
        # статические начертания, установленные в систему. Без Montserrat
        # matplotlib берёт запасной шрифт, он шире, и подписи вылезают из
        # плашек схем.
        static = [p for d in (Path.home() / "Library" / "Fonts", Path("/Library/Fonts"),
                              Path.home() / ".local" / "share" / "fonts")
                  for p in sorted(d.glob("Montserrat-*.ttf")) if d.exists()]
        if static:
            for path in static:
                fm.fontManager.addfont(str(path))
            return "Montserrat"
        print("ВНИМАНИЕ: Montserrat не найден, схемы будут набраны шрифтом по умолчанию")
        return "DejaVu Sans"
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    try:
        from fontTools import ttLib
        from fontTools.varLib import instancer
    except ImportError:
        fm.fontManager.addfont(str(VAR_FONT))
        return "Montserrat"
    for weight, style in ((400, "Regular"), (700, "Bold")):
        path = FONT_CACHE / f"Montserrat-{style}.ttf"
        if not path.exists():
            font = ttLib.TTFont(VAR_FONT)
            instancer.instantiateVariableFont(font, {"wght": weight}, inplace=True)
            font.save(path)
        fm.fontManager.addfont(str(path))
    return "Montserrat"


def plural(n: int, one: str, few: str, many: str) -> str:
    """Форма слова после числа: «из 71 признака», «из 70 признаков»."""
    n = abs(n) % 100
    if 11 <= n <= 14:
        return many
    return {1: one, 2: few, 3: few, 4: few}.get(n % 10, many)


def setup() -> None:
    family = ensure_font()
    plt.rcParams.update({
        # в Montserrat нет знака минус U+2212: деления оси рисуем дефисом
        "axes.unicode_minus": False,
        "font.family": family,
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": LINE,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
    })


def canvas(w: float, h: float, bg: str = WHITE):
    """Пустое полотно w×h дюймов в координатах 0..100 по обеим осям."""
    fig = plt.figure(figsize=(w, h), facecolor=bg)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_facecolor(bg)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, *, fill=WHITE, edge=LINE, lw=1.1, r=1.6, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z,
        mutation_aspect=0.55))


def label(ax, x, y, text, *, size=9, color=INK, weight="normal",
          ha="center", va="center", z=5, **kw):
    ax.text(x, y, text, size=size, color=color, weight=weight,
            ha=ha, va=va, zorder=z, **kw)


def arrow(ax, p1, p2, *, color=CRIMSON, lw=1.6, z=3, style="-|>", ms=9):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle=f"{style},head_width={ms / 3:.1f},head_length={ms / 2:.1f}",
        color=color, linewidth=lw, zorder=z, shrinkA=0, shrinkB=0,
        mutation_scale=1))


def save(fig, name: str, *, transparent: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor(),
                transparent=transparent)
    plt.close(fig)
    print("  ", path.relative_to(ROOT))


# ------------------------------------------------------ 1. два этапа по ТЗ

def fig_stages() -> None:
    """Вертикальная схема «этап 1 ↔ этап 2» на фиолетовом фоне шаблона.

    Ставится в полноразмерную рамку макета «Фотографии» (6,67 × 7,50″),
    поэтому фон совпадает с фоном слайда, а текст белый.
    """
    fig, ax = canvas(6.67, 7.5, bg="#54107A")
    ax.add_patch(FancyBboxPatch((-5, -5), 110, 110, boxstyle="square,pad=0",
                                facecolor="#54107A", edgecolor="none", zorder=0))

    def stage(y0, h, tag, title, rows, note):
        box(ax, 5, y0, 90, h, fill="#FFFFFF", edge="none", r=2.0, z=2)
        box(ax, 5, y0 + h - 7.2, 90, 7.2, fill=DEEP, edge="none", r=2.0, z=3)
        label(ax, 9, y0 + h - 3.6, tag, size=9.5, color=ROSE,
              weight="bold", ha="left")
        label(ax, 30, y0 + h - 3.6, title, size=10.5, color=WHITE,
              weight="bold", ha="left")
        step = (h - 15.0) / len(rows)
        for i, (big, small) in enumerate(rows):
            yy = y0 + h - 10.0 - step * (i + 0.5)
            ax.add_patch(FancyBboxPatch(
                (8.6, yy - 0.35), 1.1, 0.7, boxstyle="round,pad=0,rounding_size=0.55",
                facecolor=CRIMSON, edgecolor="none", zorder=5, mutation_aspect=0.55))
            label(ax, 12.5, yy + 1.5, big, size=9.6, color=INK,
                  weight="bold", ha="left")
            label(ax, 12.5, yy - 1.6, small, size=8.2, color=MUTED, ha="left")
        box(ax, 5, y0, 90, 5.4, fill="#F6F0FA", edge="none", r=2.0, z=3)
        label(ax, 50, y0 + 2.7, note, size=8.6, color=PURPLE, weight="bold", z=4)

    stage(
        56, 41, "ЭТАП 1", "Модель на датасете методологов",
        [("100 сигналов + 156 наших негативов",
          "негативный класс собран по описанной методике и открыт целиком"),
         ("71 признак динамики по названию",
          "объём ряда, рост, год первого упоминания, наклон, зрелость"),
         ("логистическая регрессия, порог 0,38",
          "вклад признака = коэффициент × значение – считается точно")],
        "accuracy 0,819 при планке ТЗ 75–80 %   ·   96 сигналов из 100 на файле организаторов")

    stage(
        5, 41, "ЭТАП 2", "Живой поиск по открытым источникам",
        [("свободный запрос → 13 источников",
          "около 1 100 документов и около 300 кандидатов за один глубокий прогон"),
         ("названия извлекаются из документов",
          "не из памяти языковой модели: без документа позиции нет"),
         ("правила исключения → ТОП-15",
          "зрелые, стандарты, хайп, шум – каждый с причиной в таблице")],
        "29 сигналов заказчика из 100 в ТОП-15   ·   ещё 27 – сразу ниже ТОП")

    # связка между этапами
    arrow(ax, (50, 55.4), (50, 47.6), color=ROSE, lw=2.2, ms=12)
    # Плашка связки по ширине этапов: в узкой (66 % ширины) фраза выходила
    # за её края с обеих сторон.
    box(ax, 5, 48.2, 90, 6.2, fill="#54107A", edge=ROSE, r=1.6, z=6)
    label(ax, 50, 51.3, "вердикт «слабый сигнал» на обоих этапах выносит одна модель",
          size=8.8, color=WHITE, weight="bold", z=7)

    label(ax, 50, 2.0,
          "датасет методологов – учебный материал модели и правил; во время запроса сервис к нему не обращается",
          size=8.0, color=ROSE)
    save(fig, "stages.png")


# ------------------------------------------------------ 2. архитектура

def fig_pipeline() -> None:
    """Контейнеры и потоки: парсинг, инференс и интерфейс разделены (ТЗ §3.2)."""
    fig, ax = canvas(5.45, 4.9)

    def node(x, y, w, h, title, sub, *, fill=WHITE, edge=LAVENDER, tc=INK):
        box(ax, x, y, w, h, fill=fill, edge=edge, lw=1.3, r=1.8)
        label(ax, x + w / 2, y + h / 2 + (2.0 if sub else 0), title,
              size=9.2, color=tc, weight="bold")
        if sub:
            label(ax, x + w / 2, y + h / 2 - 2.6, sub, size=7.4, color=MUTED)

    node(27, 89, 46, 9.5, "Браузер эксперта", "signals.digital-projects.tech",
         fill="#F4F1F8", edge=LINE)
    node(27, 74, 46, 9.5, "caddy · HTTPS", "сертификат, ограничение темпа",
         edge=LAVENDER)
    node(27, 59, 46, 9.5, "web · React + nginx", "интерфейс, отчёт, печать в PDF",
         edge=LAVENDER)
    node(14, 41, 72, 12, "api · FastAPI + модель",
         "разбор запроса, признаки, инференс, правила, ранг",
         fill="#FFEFF4", edge=CRIMSON)
    node(0, 22, 47, 11, "db · PostgreSQL 16", "прогоны, документы, лог моделей",
         edge=LAVENDER)
    node(53, 22, 47, 11, "13 коннекторов · Yandex AI Studio",
         "таймауты, до 3 повторов, дисковый кэш", edge=LAVENDER)
    node(0, 5, 47, 11, "worker · парсинг лент", "45 RSS-лент по расписанию",
         edge=LAVENDER)

    for y0, y1 in ((89, 84.3), (74, 69.3), (59, 53.5)):
        arrow(ax, (50, y0), (50, y1), color=LAVENDER, lw=1.5, ms=8)
    arrow(ax, (38, 41), (28, 33.5), color=LAVENDER, lw=1.5, ms=8)
    arrow(ax, (62, 41), (72, 33.5), color=LAVENDER, lw=1.5, ms=8)
    arrow(ax, (23.5, 16), (23.5, 21.5), color=LAVENDER, lw=1.5, ms=8)

    box(ax, 53, 5, 47, 11, fill="#F6F0FA", edge="none", r=1.8)
    # подпись в две строки внутри плашки: третья строка выпадала под неё
    label(ax, 76.5, 12.6, "парсинг · инференс · интерфейс", size=8.6,
          color=PURPLE, weight="bold")
    label(ax, 76.5, 8.4, "разнесены по контейнерам, как требует ТЗ",
          size=7.6, color=MUTED)
    save(fig, "pipeline.png")


# --------------------------------------------- 3. вклад признаков модели

#: длинные русские подписи признаков из метрик слишком велики для слайда
SHORT = {
    "bag_techcrunch_volume": "объём TechCrunch по словам названия",
    "hype_growth": "рост при большой базе: разогрев зрелой темы",
    "wiki_exists_ru": "есть статья в русской Википедии",
    "arxiv_total": "препринты arXiv за 8 лет",
    "n_old": "источников, знающих технологию 6+ лет",
    "huggingface_present": "технология найдена на Hugging Face",
    "venture_density": "венчурная плотность: стартапы против статей",
    "phrase_share_openalex": "название уже устоялось как термин",
    "arxiv_last2": "препринты arXiv за последние 2 года",
    "bag_github_volume": "объём GitHub по словам названия",
    "openalex_active_years": "число активных лет в публикациях",
    "github_active_years": "число активных лет на GitHub",
    "birth_growth": "рост при малой базе: рождение термина",
    "w_first_age": "возраст технологии по источникам",
}


def fig_features(top: int = 10) -> None:
    d = json.loads(METRICS.read_text())
    coefs = d["top_coefficients"][:top]
    names = [SHORT.get(c["feature"], c["ru"].split(":")[0]) for c in coefs]
    vals = [c["coef"] for c in coefs]

    fig, ax = plt.subplots(figsize=(5.61, 4.8))
    fig.subplots_adjust(left=0.52, right=0.985, top=0.855, bottom=0.115)
    ys = range(len(vals))
    ax.barh(list(ys), vals, height=0.62,
            color=[CRIMSON if v > 0 else PURPLE for v in vals])
    ax.set_yticks(list(ys))
    ax.set_yticklabels(names, size=8.2)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_xlim(-0.46, 0.46)
    ax.set_xlabel("вклад в вердикт: коэффициент модели", size=8.2, color=MUTED)
    ax.tick_params(axis="x", labelsize=7.6)
    # десятичная запятая на оси – как на подписях столбцов («-0,382»)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.grid(axis="x", color=LINE, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for i, v in enumerate(vals):
        ax.text(v - 0.012 if v > 0 else v + 0.012, i, f"{v:+.3f}".replace(".", ","),
                va="center", ha="right" if v > 0 else "left", size=7.6,
                color=WHITE, weight="bold")
    ax.text(0.02, -0.85, "→ в пользу сигнала", size=8.2, color=CRIMSON,
            weight="bold", ha="left", va="center")
    ax.text(-0.02, -0.85, "против сигнала ←", size=8.2, color=PURPLE,
            weight="bold", ha="right", va="center")
    fig.text(0.02, 0.972,
             f"десять самых сильных из {d['n_features']} "
             f"{plural(d['n_features'], 'признака', 'признаков', 'признаков')} модели",
             size=8.4, color=MUTED, ha="left", va="top")
    save(fig, "features.png")


# ------------------------------------------------------ 4. воронка этапа 2

#: глубокие прогоны 23.09.2026 на стенде – docs/demo-script.md §0
DEEP_RUNS = {"docs": (1018, 1334), "cands": (194, 433), "included": (49, 85)}


def _rng(lo: int, hi: int) -> str:
    """«1 018 – 1 334»: тысячи с тонким пробелом, как в тексте слайдов."""
    return f"{lo:,} – {hi:,}".replace(",", " ")


def fig_funnel() -> None:
    fig, ax = canvas(5.9, 4.95)

    steps = [
        ("запрос эксперта в свободной форме", "«перспективные решения в финтехе»", 100),
        ("до 90 поисковых фраз по механизмам", "разбор запроса языковой моделью", 88),
        ("13 источников опрашиваются параллельно", "публикации, препринты, патенты, код, стартапы, пресса", 76),
        (f"{_rng(*DEEP_RUNS['docs'])} документов", "шесть глубоких прогонов 23.09 на стенде", 64),
        (f"{_rng(*DEEP_RUNS['cands'])} кандидата", "названия извлечены из самих документов", 50),
        ("проверка названия и правила исключения", "зрелые · стандарты · хайп · шум – с причиной", 36),
        (f"{_rng(*DEEP_RUNS['included'])} признано сигналами", "модель, балл «стадия + тренд», ранг", 24),
        ("ТОП-15 с карточками", "описание · преимущество · кейс · источники", 14),
    ]
    colors = [ROSE, "#F5B9CD", LAVENDER, "#7A72C7", PINK, "#F62568", CRIMSON, "#E00049"]
    top, bottom = 98.0, 2.0
    hstep = (top - bottom) / len(steps)
    cx, scale = 15.0, 0.30          # воронка слева, подписи справа от неё
    for i, ((big, small, w), col) in enumerate(zip(steps, colors)):
        y1 = top - hstep * i
        y0 = y1 - hstep + 0.9
        w2 = (steps[i + 1][2] if i + 1 < len(steps) else steps[-1][2] - 2) * scale
        ax.add_patch(Polygon(
            [(cx - w * scale / 2, y1), (cx + w * scale / 2, y1),
             (cx + w2 / 2, y0), (cx - w2 / 2, y0)],
            closed=True, facecolor=col, edgecolor="none", zorder=2))
        label(ax, 34, (y0 + y1) / 2 + 1.9, big, size=9.2, color=INK,
              weight="bold", ha="left", z=4)
        label(ax, 34, (y0 + y1) / 2 - 2.0, small, size=7.8, color=MUTED,
              ha="left", z=4)
    save(fig, "funnel.png")


# -------------------------------------------------- 5. источники и доверие

LEVELS = [
    (1, "рецензируемое, патенты, регуляторы", CRIMSON,
     "OpenAlex · arXiv · Crossref · патенты EPO · аналитические отчёты"),
    (2, "деловые и профильные СМИ", PINK,
     "TechCrunch · венчурная пресса, 16 изданий · новости, 45 RSS-лент"),
    (3, "код, вендоры, стартапы", LAVENDER,
     "GitHub · Hugging Face · Y Combinator · Google News · Яндекс.Поиск"),
    (4, "соцсети и агрегаторы", "#B9B4D8",
     "используются как первичный индикатор, но не как единственное основание"),
]


def fig_sources() -> None:
    fig, ax = canvas(5.9, 4.95)
    y, h = 98.0, 14.6
    for lvl, title, col, items in LEVELS:
        y -= h
        box(ax, 0, y, 100, h - 1.8, fill="#FBFAFD", edge=LINE, lw=1.0, r=1.6)
        box(ax, 2.0, y + h - 10.6, 6.6, 6.6, fill=col, edge="none", r=1.5, z=3)
        # на светлой заливке уровня 4 белая цифра не читалась – там она тёмная
        light = col.upper() in ("#B9B4D8", ROSE.upper())
        label(ax, 5.3, y + h - 7.3, str(lvl), size=11.5, color=DEEP if light else WHITE,
              weight="bold", z=4)
        label(ax, 11.5, y + h - 7.3, f"уровень {lvl} – {title}", size=8.9,
              color=INK, weight="bold", ha="left")
        label(ax, 11.5, y + h - 13.0, items, size=8.1, color=MUTED, ha="left")
        y -= 1.6

    top = y - 2.0
    box(ax, 0, 1.0, 100, top - 1.0, fill="#FFF0F5", edge=CRIMSON, lw=1.2, r=1.6)
    label(ax, 50, top - 4.6,
          "допуск кандидата в ранжирование: не меньше двух документов,",
          size=8.6, color=INK, weight="bold")
    label(ax, 50, top - 9.2,
          "из них хотя бы один уровня 1–2, либо не меньше трёх уровней 3–4",
          size=8.6, color=INK, weight="bold")
    label(ax, 50, top - 13.6,
          "у каждого документа: название, ссылка, дата, тип, язык и уровень доверия;\n"
          "иноязычный получает русское резюме с пометкой «автоперевод»;\n"
          "Википедия стоит отдельно – она работает как индикатор зрелости",
          size=7.8, color=MUTED, linespacing=1.7, va="top")
    save(fig, "sources.png")


# ------------------------------------- 6. проверка процедурой заказчика

#: docs/metrics-report.md §7.1 – глубокий поиск, стенд 23.09.2026
THEMES = [
    ("Edge", 7, 4, 5),
    ("Финтех", 7, 3, 7),
    ("Защита ИИ", 6, 4, 6),
    ("Индустриальный ИИ", 4, 4, 9),
    ("Роботы", 3, 3, 11),
    ("Инфраструктура ИИ", 2, 9, 6),
]
#: docs/metrics-report.md §7.2 – судьи и режимы разные, сравнимы по порядку
DYNAMICS = [("20.09", 19), ("21.09", 31), ("22.09", 25), ("23.09", 29)]


def fig_themes() -> None:
    fig = plt.figure(figsize=(6.29, 4.81), facecolor=WHITE)
    gs = fig.add_gridspec(2, 1, height_ratios=(2.45, 1.0),
                          left=0.27, right=0.985, top=0.855, bottom=0.10, hspace=0.72)

    ax = fig.add_subplot(gs[0])
    names = [t[0] for t in THEMES]
    ys = range(len(THEMES))
    a = [t[1] for t in THEMES]
    b = [t[2] for t in THEMES]
    c = [t[3] for t in THEMES]
    ax.barh(list(ys), a, color=CRIMSON, height=0.62, label="в ТОП-15")
    ax.barh(list(ys), b, left=a, color=LAVENDER, height=0.62, label="сразу ниже ТОП")
    ax.barh(list(ys), c, left=[x + y for x, y in zip(a, b)], color="#E8E5EF",
            height=0.62, label="не найдено")
    ax.set_yticks(list(ys))
    ax.set_yticklabels(names, size=8.4)
    ax.invert_yaxis()
    # запас справа под подписи «из 17» и целые деления: у счётной величины
    # дробные деления (2.5, 7.5) не нужны, а крайнее «20.0» обрезалось
    ax.set_xlim(0, 20.6)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="x", labelsize=7.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    for i, (n, x1, x2, x3) in enumerate(THEMES):
        ax.text(x1 / 2, i, str(x1), ha="center", va="center", size=8.2,
                color=WHITE, weight="bold")
        ax.text(x1 + x2 / 2, i, str(x2), ha="center", va="center", size=8.0,
                color=WHITE, weight="bold")
        ax.text(x1 + x2 + x3 + 0.35, i, f"из {x1 + x2 + x3}", ha="left",
                va="center", size=7.6, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.16), ncols=3,
              frameon=False, fontsize=8.2, handlelength=1.0, columnspacing=1.4)
    fig.text(0.02, 0.975,
             "сигналы заказчика в нашей выдаче – живой поиск, глубокий режим, стенд 23.09.2026",
             size=8.2, color=MUTED, ha="left", va="top")

    ax2 = fig.add_subplot(gs[1])
    xs = list(range(len(DYNAMICS)))
    vals = [v for _, v in DYNAMICS]
    ax2.plot(xs, vals, color=CRIMSON, lw=2.0, marker="o", ms=5,
             markerfacecolor=WHITE, markeredgewidth=1.8)
    for x, v in zip(xs, vals):
        ax2.text(x, v + 2.6, str(v), ha="center", size=8.2, color=CRIMSON,
                 weight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([d for d, _ in DYNAMICS], size=7.8)
    ax2.set_ylim(10, 40)
    ax2.set_yticks([])
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.spines["bottom"].set_color(LINE)
    ax2.set_title("сигналов в ТОП-15 по дням: 21.09 – ручная сверка, 22–23.09 – судья-модель,\n"
                  "22.09 – обычный режим, 23.09 – глубокий: сравнимы по порядку величины",
                  size=7.4, color=MUTED, loc="left", pad=6, linespacing=1.6)
    save(fig, "themes.png")


# ------------------------------------------------------ кадры интерфейса

#: Запасной путь, если стенд недоступен: те же кадры нарезаются из готовых
#: снимков 1366×768. Основной путь – tools/screenshots/shots-deck.js: он
#: снимает со стенда в окне 1100×700 (текст крупнее) и режет ровно от
#: заголовка раздела. Пропорции – рамки макетов «1_Демо_1» и «Фотографии».
#: (файл снимка, имя результата, доли кадра по горизонтали, нижняя граница,
#:  целевая пропорция)
SHOTS = [
    ("07-исключённые.png", "shot-excluded.png", (0.155, 0.845), 1.00, 4.51 / 2.50),
    ("06-ниже-топ.png", "shot-below-top.png", (0.155, 0.845), 1.00, 4.51 / 2.50),
    ("04-топ-15.png", "shot-top15.png", (0.155, 0.845), 1.00, 7.44 / 3.26),
    ("08-карточка-1.png", "shot-card.png", (0.155, 0.845), 1.00, 4.82 / 5.67),
]


def crop_shots(src_dir: Path) -> None:
    from PIL import Image
    for name, out, (fx0, fx1), fy1, ratio in SHOTS:
        path = src_dir / name
        if not path.exists():
            print(f"   пропуск: нет {path}")
            continue
        im = Image.open(path).convert("RGB")
        W, H = im.size
        x0, x1 = int(fx0 * W), int(fx1 * W)
        y1 = int(fy1 * H)
        h = int((x1 - x0) / ratio)
        y0 = max(0, y1 - h)
        if y1 - y0 < h:                      # кадр ниже нужного – режем по бокам
            nw = int((y1 - y0) * ratio)
            x0 += (x1 - x0 - nw) // 2
            x1 = x0 + nw
        OUT.mkdir(parents=True, exist_ok=True)
        im.crop((x0, y0, x1, y1)).save(OUT / out)
        print("  ", (OUT / out).relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots-dir", default=str(SHOTS_DEFAULT),
                    help="каталог с кадрами интерфейса стенда")
    ap.add_argument("--only", nargs="*", help="строить только эти схемы")
    ap.add_argument("--shots", action="store_true",
                    help="нарезать кадры интерфейса из готовых снимков; "
                         "по умолчанию их снимает tools/screenshots/shots-deck.js "
                         "прямо со стенда – крупнее и точнее, и перезаписывать "
                         "их запасной нарезкой не нужно")
    args = ap.parse_args()

    setup()
    builders = {
        "stages": fig_stages,
        "pipeline": fig_pipeline,
        "features": fig_features,
        "funnel": fig_funnel,
        "sources": fig_sources,
        "themes": fig_themes,
    }
    names = args.only or list(builders)
    print("схемы:")
    for n in names:
        if n in builders:
            builders[n]()
    if args.shots:
        print("кадры интерфейса (запасная нарезка):")
        crop_shots(Path(args.shots_dir))


if __name__ == "__main__":
    main()
