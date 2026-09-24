"""Архитектурный документ и страница для эксперта совпадают с кодом.

`tests/test_docs_numbers.py` сторожит метрики моделей. Здесь сторожим второе,
на чём документация расходится с кодом тише всего: состав источников и их
роли, число признаков, контейнеры, таблицы, шаги языковой модели и команды,
которые мы обещаем жюри в `docs/quickstart-jury.md`.

Расхождения такого рода не ломают ни одного прогона — их видно только глазами
проверяющего, который открыл схему и пошёл искать в коде. Поэтому каждое
утверждение документа здесь привязано к константе или к файлу.

Сети и ключей тесту не нужно.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import yaml


class ComposeLoader(yaml.SafeLoader):
    """SafeLoader, терпящий теги compose: продовый файл гасит порты через `!reset []`."""


ComposeLoader.add_multi_constructor(
    "!", lambda loader, suffix, node: (
        loader.construct_sequence(node) if isinstance(node, yaml.SequenceNode)
        else loader.construct_mapping(node) if isinstance(node, yaml.MappingNode)
        else loader.construct_scalar(node)))


def compose(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=ComposeLoader)


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ARCH = DOCS / "architecture.md"
QUICK = DOCS / "quickstart-jury.md"


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def arch() -> str:
    return text(ARCH)


@pytest.fixture(scope="module")
def quick() -> str:
    return text(QUICK)


# ── Источники и их роли ──────────────────────────────────────────────────────

def test_число_источников_с_рядами(arch):
    """«Восемь источников с рядами по годам» — это len(COUNT_SOURCES)."""
    from ws import features

    словами = {8: "Восемь", 9: "Девять", 10: "Десять", 7: "Семь"}
    n = len(features.COUNT_SOURCES)
    assert словами.get(n), f"источников стало {n} — добавьте слово в тест и в схему"
    assert f"{словами[n]} источников с рядами по годам" in arch, (
        f"в architecture.md не сказано «{словами[n]} источников с рядами по годам»")


# Как источник из реестра подписан на схеме §1 (идентификатор plantuml) и
# в диаграмме §3 (текст в строке сбора документов). Роль источника берётся
# из кода, а не отсюда: здесь только подписи.
НА_СХЕМЕ = {"gnews": ("gn", "Google News"), "press": ("press", "венчурная пресса"),
            "news": ("rss", "RSS"),
            "techcrunch": ("tc", "TechCrunch"), "yandex": ("ya", "Яндекс.Поиск"),
            "yc": ("yc", "YC"), "github": ("gh", "GitHub"), "huggingface": ("hf", "HF"),
            "epo": ("epo", "EPO"), "arxiv": ("ax", "arXiv"), "openalex": ("oa", "OpenAlex"),
            "reports": ("rep", "Аналитические отчёты"), "crossref": (None, "Crossref")}


def test_все_источники_реестра_подписаны_на_схеме():
    """Новый коннектор не должен появиться молча: у схемы нет для него подписи."""
    import inspect

    from ws.sources import registry

    ключи = set(re.findall(r'^\s{8}"([a-z_]+)":', inspect.getsource(registry.build_sources), re.M))
    assert ключи, "не удалось прочитать состав реестра источников"
    assert ключи == set(НА_СХЕМЕ), (
        "реестр и подписи схемы разошлись: " + ", ".join(sorted(ключи ^ set(НА_СХЕМЕ))))


def test_стрелки_кандидатов_на_схеме_совпадают_с_harvest(arch):
    """`X --> cand` на схеме §1 стоит ровно у источников из ws.stage2.HARVEST.

    Состав сбора кандидатов за проект менялся не раз (последний — Яндекс.Поиск),
    и схема каждый раз отставала. Здесь ожидание берётся из кода.
    """
    from ws import stage2

    for ключ, (ident, _) in НА_СХЕМЕ.items():
        if ident is None:
            continue
        стрелка = f"{ident} --> cand"
        if ключ in stage2.HARVEST:
            assert стрелка in arch, f"на схеме §1 нет стрелки «{ключ} → кандидаты»"
        else:
            assert стрелка not in arch, (
                f"на схеме §1 есть стрелка «{ключ} → кандидаты», а в HARVEST его нет")


def test_состав_сбора_кандидатов_совпадает_с_диаграммой(arch):
    """Строка «параллельный сбор» в диаграмме §3 перечисляет ровно HARVEST."""
    from ws import stage2

    строка = next((l for l in arch.splitlines() if "параллельный сбор свежих документов" in l), "")
    assert строка, "в диаграмме §3 нет шага сбора документов"
    for ключ, (_, подпись) in НА_СХЕМЕ.items():
        if ключ in stage2.HARVEST:
            assert подпись in строка, f"в сборе документов не назван {ключ} ({подпись})"
        else:
            assert подпись not in строка, (
                f"в сборе документов назван {ключ} ({подпись}), а в HARVEST его нет")


def test_подтверждения_отмечены_на_схеме(arch):
    """У источников без ряда по годам единственная роль — подтверждения; стрелка нужна."""
    from ws import features, stage2

    без_ряда = [k for k in stage2.EVIDENCE if k not in features.COUNT_SOURCES]
    assert без_ряда, "все источники подтверждений считают ряды — сверьте схему"
    for ключ in без_ряда:
        ident = НА_СХЕМЕ[ключ][0]
        assert f"{ident} --> score" in arch, f"на схеме §1 нет стрелки «{ключ} → подтверждения»"


def test_коннекторов_столько_же_сколько_в_реестре(quick):
    """«12 коннекторов» на странице /sources — это реестр источников."""
    import inspect

    from ws.sources import registry

    n = len(re.findall(r'^\s{8}"[a-z_]+":', inspect.getsource(registry.build_sources), re.M))
    assert n, "не удалось посчитать коннекторы реестра"
    assert f"{n} коннектор" in quick, f"в quickstart не {n} коннекторов"


def test_число_rss_лент(arch, quick):
    from ws.sources.feeds import FEEDS

    assert f"RSS-ленты ({len(FEEDS)})" in arch, f"в схеме не {len(FEEDS)} RSS-лент"
    # На странице эксперта это число стоит в обещании времени первого запуска.
    if "RSS-лент" in quick:
        assert f"{len(FEEDS)} RSS-лент" in quick, f"в quickstart не {len(FEEDS)} RSS-лент"


def test_каталог_отчётов(arch):
    """25 записей каталога = 24 публичных отчёта + форсайт заказчика (kind: local)."""
    каталог = json.loads((ROOT / "data" / "reports" / "catalog.json").read_text())["reports"]
    локальных = sum(1 for r in каталог if r.get("kind") == "local")
    assert локальных == 1, f"записей kind=local {локальных}, а текст говорит про одну"
    assert f"{len(каталог)} документов — {len(каталог) - локальных} публичных отчёта" in arch, (
        f"в architecture.md не сказано, что в каталоге {len(каталог)} документов, "
        f"из них {len(каталог) - локальных} публичных")
    # Тот же счёт стоял в трёх местах и везде был на единицу больше: форсайт
    # заказчика лежит внутри каталога, а не рядом с ним.
    for путь, шаблон in ((DOCS / "SOURCES.md", "{n} документов"),
                         (ROOT / "src" / "ws" / "sources" / "reports.py", "{n} документов")):
        тело = text(путь)
        assert шаблон.format(n=len(каталог)) in тело, f"{путь.name}: каталог не на {len(каталог)} документов"
        assert f"{len(каталог)} публичных" not in тело, (
            f"{путь.name}: {len(каталог)} документов названы публичными, "
            f"а публичных {len(каталог) - локальных}")


# ── Признаки и модели ────────────────────────────────────────────────────────

def test_разбивка_признаков(arch):
    """137 = 71 в модели + 36 исключённых + 30 сырых рядов."""
    from ws import features

    строка = next(l for l in (ROOT / "data" / "features" / "stage1.jsonl").read_text().splitlines()
                  if l.strip())
    всего = len(json.loads(строка)["features"])
    в_модели, исключено = len(features.MODEL_FEATURES), len(features.NOT_IN_MODEL)
    сырых = всего - в_модели - исключено
    assert f"{всего} числовых показателей" in arch
    assert f"**{в_модели}** из них" in arch
    assert f"{исключено} названы в `ws.features.NOT_IN_MODEL`" in arch
    assert f"ещё {сырых} — сырые ряды" in arch


def test_пороги_обеих_моделей_в_архитектуре(arch):
    from ws.model import Stage1Model

    for файл, фраза in (("stage1.joblib", "Рабочий порог —\n0,38"),
                        ("stage2.joblib", "у альтернативной модели — 0,36")):
        порог = round(Stage1Model.load(str(ROOT / "data" / "model" / файл)).threshold, 2)
        assert f"{порог:.2f}".replace(".", ",") in arch, f"{файл}: нет порога в architecture.md"
        assert фраза in arch, f"{файл}: порог написан не там, где его ищут"


# ── Балл ─────────────────────────────────────────────────────────────────────

def test_диапазон_балла(arch):
    """Балл = стадия (1–4) + тренд (1–3), то есть 2–7 — как подписана колонка csv."""
    assert "балл 2–7" in arch, "в диаграмме §3 диапазон балла не 2–7"
    assert "3–7" not in arch, "в architecture.md остался прежний диапазон балла 3–7"
    заголовки = (ROOT / "scripts" / "predict_stage1.py").read_text(encoding="utf-8")
    assert '"Балл (2–7)"' in заголовки, "колонка csv называется иначе — сверьте диапазон"


# ── Языковые модели по шагам ─────────────────────────────────────────────────

def test_все_шаги_llm_названы_в_архитектуре(arch):
    """Все роли ws.llm.ROLES — и каждая названа в документе."""
    from ws import llm

    словом = {4: "четыре", 5: "пять", 6: "шесть", 7: "семь"}
    число = словом.get(len(llm.ROLES), str(len(llm.ROLES)))
    assert f"Шагов с языковой моделью {число}" in arch, (
        f"ролей стало {len(llm.ROLES)} — поправьте §3 architecture.md")
    for роль in llm.ROLES:
        assert f"«{роль}»" in arch, f"в architecture.md не назван шаг «{роль}»"


def test_снятый_довод_про_temperature_не_вернулся(arch):
    """Замер 20.09 показал, что воспроизводимость держит кэш, а не temperature = 0."""
    assert "temperature = 0" not in arch, (
        "в architecture.md вернулся довод про воспроизводимость при temperature = 0; "
        "он снят замером, см. шапку src/ws/llm.py")


def test_модели_из_документов_есть_в_каталоге():
    """Любая модель, названная в документации, должна быть в ws.llm.MODELS."""
    from ws import llm

    известные = {c["name"] for c in llm.MODELS.values()}
    rx = re.compile(r"\b(YandexGPT[\w .-]*?(?:Pro|Lite)?(?: \d[\d.]*)?|Qwen3[\w.-]*|GPT-OSS \d+B|"
                    r"DeepSeek[\w .-]*)\b")
    неизвестные: list[str] = []
    for path in (ARCH, QUICK):
        for имя in set(rx.findall(text(path))):
            имя = имя.strip()
            if имя in ("YandexGPT", "Qwen3"):        # родовое упоминание семейства
                continue
            if not any(имя in k or k in имя for k in известные):
                неизвестные.append(f"{path.name}: {имя}")
    assert not неизвестные, "в документах названы модели вне ws.llm.MODELS: " + "; ".join(неизвестные)


# ── Контейнеры, таблицы, хранилище ───────────────────────────────────────────

def test_контейнеры_совпадают_с_compose(arch):
    базовый = compose(ROOT / "docker-compose.yml")["services"]
    прод = compose(ROOT / "deploy" / "docker-compose.prod.yml")["services"]
    assert set(базовый) == {"db", "api", "web", "worker"}, f"состав сервисов изменился: {set(базовый)}"
    for имя in базовый:
        assert f"`{имя}`" in arch, f"контейнер {имя} не назван в architecture.md"
    только_в_проде = set(прод) - set(базовый)
    assert только_в_проде == {"caddy"}, f"в продовом compose появилось новое: {только_в_проде}"
    assert "пятый контейнер `caddy`" in arch


def test_таблицы_базы_перечислены(arch):
    """Все таблицы SQLAlchemy названы в §4 — включая ленту из ws.sources.news."""
    import ws.db as db
    import ws.sources.news as news

    таблицы = set(re.findall(r'__tablename__ = "([a-z_]+)"',
                             (ROOT / "src" / "ws" / "db.py").read_text(encoding="utf-8")))
    таблицы |= set(re.findall(r'__tablename__ = "([a-z_]+)"',
                              (ROOT / "src" / "ws" / "sources" / "news.py").read_text(encoding="utf-8")))
    assert db and news                                   # импорт как проверка, что модули живы
    пропало = sorted(t for t in таблицы if f"`{t}`" not in arch)
    assert not пропало, f"в §4 architecture.md нет таблиц: {', '.join(пропало)}"


# ── Обещания страницы для эксперта ───────────────────────────────────────────

def test_команды_quickstart_ведут_к_существующим_файлам(quick):
    """Каждый путь, который жюри наберёт со страницы, должен быть в поставке."""
    rx = re.compile(r"(?<![\w./-])((?:docs|tests|scripts|tools|data|src|deploy|web)"
                    r"/[A-Za-z0-9_./-]+\.(?:jsonl|json|md|py|yaml|yml|sh|txt|tsx|ts))(?![\w/-])")
    пропало = sorted({m for m in rx.findall(quick) if not (ROOT / m).exists()})
    assert not пропало, "quickstart ссылается на несуществующие файлы: " + ", ".join(пропало)
    for файл in ("requirements.txt", "requirements-dev.txt", ".env.example", "docker-compose.yml"):
        if файл in quick:
            assert (ROOT / файл).exists(), f"quickstart зовёт {файл}, а его нет"


def test_порты_из_quickstart_открыты_в_compose(quick):
    """localhost:3000 и localhost:8000 со страницы — это порты docker-compose.yml."""
    сервисы = compose(ROOT / "docker-compose.yml")["services"]
    опубликованы = {p.split(":")[0] for s in сервисы.values() for p in s.get("ports", [])}
    for порт in set(re.findall(r"localhost:(\d{4})", quick)):
        assert порт in опубликованы, (
            f"quickstart обещает localhost:{порт}, а compose такой порт не публикует "
            f"(открыты: {', '.join(sorted(опубликованы))})")


def test_quickstart_обещает_только_существующие_эндпоинты(quick):
    """Каждый /api/... со страницы объявлен в app.py."""
    приложение = (ROOT / "app.py").read_text(encoding="utf-8")
    маршруты = set(re.findall(r'@app\.(?:get|post)\("(/api/[a-z_/{}]+)"', приложение))
    шаблоны = {re.sub(r"\{[a-z_]+\}", "*", m) for m in маршруты}
    for путь in set(re.findall(r"(/api/[a-z_]+)", quick)):
        assert путь in маршруты or f"{путь}/*" in шаблоны, f"в app.py нет эндпоинта {путь}"


def test_офлайн_способ_описан_честно(quick):
    """Проверка организаторов обещана без сети — и признаки для неё лежат в репозитории."""
    словарь = json.loads((ROOT / "data" / "dataset" / "query_terms.json").read_text())
    признаки = {json.loads(l)["id"] for l
                in (ROOT / "data" / "features" / "stage1.jsonl").read_text().splitlines() if l.strip()}
    нет = sorted(i for i in (словарь.get("ids") or {}).values() if i not in признаки)
    assert not нет, f"обещание «без интернета» не держится: нет признаков для {len(нет)} названий"
    assert "0 сетевых запросов, 0 вызовов языковой модели" in quick


def test_quickstart_помещается_на_экран():
    """Страница для эксперта — вход, а не ещё один большой документ."""
    строк = len(text(QUICK).splitlines())
    assert строк <= 120, f"quickstart разросся до {строк} строк — он должен читаться за минуту"
