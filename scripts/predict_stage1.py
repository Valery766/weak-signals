"""Предсказания этапа 1 для файла методологов (скрытая валидация).

Принимает xlsx / csv / jsonl с названиями технологий (на русском или
английском) и, если есть, областью; возвращает csv с вероятностью «слабый
сигнал», меткой, баллом «стадия + тренд» и ключевыми предикторами.

    .venv/bin/python scripts/predict_stage1.py входной_файл [--out результат.csv]
                                                [--name-col Технология] [--area-col Область]
                                                [--model data/model/stage1.joblib]
                                                [--prompt data/model/translate_prompt.txt]
                                                [--no-terms-cache] [--no-evidence]
                                                [--recompute-features]

Признаки берутся так:

1. **Из репозитория** (`data/features/stage1.jsonl`), если название есть в
   словаре `data/dataset/query_terms.json`: у словаря рядом с терминами лежат
   идентификаторы строк датасета (`ids`), и по ним находится ровно тот вектор
   признаков, на котором обучена модель. Для 100 названий организаторов это
   значит, что проверка идёт без сети и без ключей и повторяется до третьего
   знака в любой день, чей бы ни был бюджет OpenAlex.
2. **Расчётом по источникам** — для всего остального. `--recompute-features`
   заставляет считать по источникам даже известные названия (так проверяется,
   что репозиторные признаки всё ещё воспроизводятся живыми источниками).

Источник признаков каждой строки пишется в колонку «Источник признаков»
(«репозиторий» / «расчёт»), чтобы по csv было видно, что именно проверялось.

Модель признаков не понимает русского описания: признаки — ряды упоминаний
по английскому поисковому термину. Термин берётся так:

1. **Словарь** `data/dataset/query_terms.json` (нормализованное название →
   термин): 100 названий организаторов и 156 наших негативов. Это ровно те
   термины, на которых обучена модель, поэтому на файле организаторов модель
   видит вход того же вида, что и в обучении. `--no-terms-cache` отключает
   словарь.
2. **YandexGPT Pro** (разрешена ТЗ) — для названий вне словаря, пакетами по
   25, с системным промптом `data/model/translate_prompt.txt`. Модель и промпт
   хранятся парой рядом: модель обучена на терминах этого промпта, с другим
   промптом стиль терминов и качество меняются (FPR 0,41 со старым промптом,
   docs/notes/2026-09-17-terms-retrain.md). Ответ сопоставляется
   с названием по позиции в пакете; эхо названия — только проверка.
3. Для позиций, где термина нет, — один повторный пакетный вызов.
4. Откат — английское название (`name_en` во входном файле или само название,
   если оно английское). Русское описание целиком в поиск не уходит никогда:
   такая строка получает пустой термин и вердикт «не определён».

Источник термина пишется в колонку «Источник термина», сам термин — в
«Поисковый термин», чтобы перевод можно было проверить глазами. Сам
классификатор LLM не использует.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# Потолок расхода OpenAlex — «на пользовательский запрос» (см. ws.openalex):
# здесь считается партия из сотен терминов, а не один вопрос жюри.
# Снимаем до импорта ws.*, где потолок читается.
os.environ.setdefault("WS_OPENALEX_MAX", "0")

from ws.llm import LLM  # noqa: E402
from ws.model import Stage1Model  # noqa: E402

# Промпт перевода лежит рядом с моделью: модель обучена на терминах, которые
# YandexGPT строит именно по нему (вариант inference_v3). Канонический путь —
# data/model/translate_prompt.txt, байт в байт совпадает с сохранённой копией
# data/model/checks/translate_prompt_v3.txt; в запрос уходит после .strip(),
# как при построении обучающих терминов, иначе не совпадёт ключ кэша LLM.
PROMPT_PATH = ROOT / "data" / "model" / "translate_prompt.txt"
# Промпт разведения совпавших терминов: работает после перевода, когда два
# разных названия получили один и тот же поисковый запрос (см. split_collisions).
SPLIT_PROMPT_PATH = ROOT / "data" / "model" / "disambiguate_prompt.txt"
DICTIONARY_PATH = ROOT / "data" / "dataset" / "query_terms.json"
# Признаки обучающей выборки: те же векторы, на которых обучена модель.
FEATURES_PATH = ROOT / "data" / "features" / "stage1.jsonl"
BATCH = 25
MAX_TOKENS = 2500

SOURCE_DICTIONARY = "словарь"
SOURCE_LLM = "YandexGPT"
SOURCE_LLM_RETRY = "YandexGPT (повтор)"
SOURCE_LLM_SPLIT = "YandexGPT (разведение)"
SOURCE_NAME_EN = "откат: английское название"
SOURCE_NONE = "термин не получен"

# Откуда взялись признаки строки — колонка «Источник признаков».
FEATURES_REPO = "репозиторий"
FEATURES_LIVE = "расчёт"
FEATURES_LIVE_DEGRADED = "расчёт (OpenAlex недоступен)"


def load_prompt(path: Path | str | None = None) -> str:
    """Системный промпт перевода из файла (по умолчанию — пара к модели).

    Промпт — часть поставки наравне с моделью: без него термины строятся
    другим стилем, и модель на них не работает. Поэтому отсутствие файла —
    это понятная ошибка, а не трассировка FileNotFoundError на импорте.
    """
    f = Path(path or PROMPT_PATH)
    try:
        return f.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise SystemExit(
            f"нет файла промпта перевода {f}: {exc}. Он идёт в поставке парой к модели "
            f"(копия — data/model/checks/translate_prompt_v3.txt); без него термины будут "
            f"другого стиля, и вердикты недостоверны."
        ) from exc


def prompt_sha256(system: str) -> str:
    return hashlib.sha256(system.encode("utf-8")).hexdigest()


TRANSLATE_SYSTEM = load_prompt()
SPLIT_SYSTEM = load_prompt(SPLIT_PROMPT_PATH)

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {**dict.fromkeys(map(ord, "«»„“”‟″"), '"'), **dict.fromkeys(map(ord, "‘’‚‛′"), "'")}
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def normalize_name(name: str) -> str:
    """Ключ словаря: регистр, «ё», виды дефисов и кавычек, пробелы не различаются."""
    s = unicodedata.normalize("NFKC", str(name or ""))
    s = s.lower().replace("ё", "е").translate(_DASHES).translate(_QUOTES)
    return " ".join(s.split()).strip(" .;")


def has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC.search(text or ""))


def load_dictionary(path: Path | str = DICTIONARY_PATH) -> tuple[dict[str, str], dict]:
    """Словарь терминов → ({нормализованное название: термин}, метаданные).

    Формат файла — {"terms": {...}, ...метаданные}; плоский {название: термин}
    тоже принимается. Ключи нормализуются заново при чтении.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    body = raw.get("terms") if isinstance(raw.get("terms"), dict) else raw
    meta = {k: v for k, v in raw.items() if k != "terms"} if body is not raw else {}
    terms = {normalize_name(k): str(v).strip() for k, v in body.items()
             if isinstance(v, str) and v.strip()}
    return terms, meta


def load_dictionary_ids(meta: dict) -> dict[str, str]:
    """Метаданные словаря → {нормализованное название: id строки датасета}.

    Словарь терминов и признаки обучающей выборки — две половины одной
    поставки: `ids` связывает название с `id` строки `data/features/stage1.jsonl`.
    """
    ids = meta.get("ids")
    if not isinstance(ids, dict):
        return {}
    return {normalize_name(k): str(v) for k, v in ids.items() if isinstance(v, str) and v.strip()}


def load_repo_features(path: Path | str = FEATURES_PATH) -> dict[str, dict]:
    """Готовые признаки обучающей выборки: {id: {признак: значение}}.

    Файла нет или он битый — возвращаем пусто: признаки просто посчитаются по
    источникам, как раньше. Ронять проверку из-за этого нельзя.
    """
    out: dict[str, dict] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid, feats = row.get("id"), row.get("features")
        if isinstance(rid, str) and isinstance(feats, dict) and feats:
            out[rid] = {k: float(v) for k, v in feats.items() if isinstance(v, (int, float))}
    return out


def read_rows(path: Path, name_col: str | None, area_col: str | None) -> list[dict]:
    """Читает таблицу любого поддерживаемого формата в список {name, area, name_en}."""
    rows: list[dict] = []
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl
        ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
        header_row, header = None, []
        for i, r in enumerate(ws.iter_rows(values_only=True), 1):
            cells = [str(c).strip() if c is not None else "" for c in r]
            # Строка заголовков — та, где кроме «Технология» есть и другие
            # столбцы. В xlsx организаторов над ней стоит строка-название
            # («100 слабых технологических сигналов…») из одной ячейки: раньше
            # она принималась за заголовок, и вместо названий читались номера.
            if sum(bool(c) for c in cells) < 2:
                continue
            if any("технолог" in c.lower() or "name" in c.lower() for c in cells):
                header_row, header = i, cells
                break
        if header_row is None:
            raise SystemExit("не нашёл строку заголовков со столбцом «Технология»")
        ni = next(i for i, c in enumerate(header) if (name_col or "технолог").lower() in c.lower())
        ai = next((i for i, c in enumerate(header) if (area_col or "област").lower() in c.lower()), None)
        ei = next((i for i, c in enumerate(header) if c.lower() in ("name_en", "english", "англ. название")), None)
        for r in ws.iter_rows(min_row=header_row + 1, values_only=True):
            if r[ni]:
                rows.append({"name": str(r[ni]).strip(),
                             "area": str(r[ai]).strip() if ai is not None and r[ai] else "",
                             "name_en": str(r[ei]).strip() if ei is not None and r[ei] else ""})
    elif path.suffix.lower() == ".jsonl":
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                rows.append({"name": d.get(name_col or "name") or d.get("name_en") or d.get("query_en"),
                             "area": d.get(area_col or "area", ""),
                             "name_en": d.get("name_en") or ""})
    else:
        with path.open(newline="") as fh:
            for d in csv.DictReader(fh):
                key = name_col or next(k for k in d if "технолог" in k.lower() or "name" in k.lower())
                rows.append({"name": d[key], "area": d.get(area_col or "Область", ""),
                             "name_en": d.get("name_en") or ""})
    return rows


# --- названия → поисковые термины -------------------------------------------

@dataclass
class QueryTerm:
    term: str        # "" — термин получить не удалось
    source: str      # SOURCE_*


def _term_of(item) -> str:
    """Английский термин из элемента ответа или "" (нет поля, пусто, кириллица)."""
    if not isinstance(item, dict):
        return ""
    t = item.get("query_en")
    if not isinstance(t, str) or not t.strip() or has_cyrillic(t):
        return ""
    return t.strip()


def _items(arr) -> list:
    """Массив ответа; {"items": [...]} и одиночный объект тоже разворачиваются."""
    if isinstance(arr, list):
        return arr
    if isinstance(arr, dict):
        lists = [v for v in arr.values() if isinstance(v, list)]
        return lists[0] if len(lists) == 1 else [arr]
    return []


def match_batch(chunk: list[str], arr, log: Callable[[str], None] = print) -> dict[str, str]:
    """Ответ модели на пакет → {название: термин}.

    Длина совпала — сопоставление по позиции: i-й ответ относится к i-му
    названию, даже если модель переписала эхо («Агентские браузеры» вместо
    «Агентные браузеры»; раньше такая строка уходила в поиск русским
    описанием). Расхождение эха логируется. Единственное исключение — эхо
    всех позиций точно совпадает с названиями пакета, но в другом порядке:
    это перестановка, и сопоставление идёт по эху.
    Длина не совпала — позиции сдвинуты, поэтому берутся только ответы
    с точным (после нормализации) эхом; остальные названия считаются
    недостающими и уходят в повторный вызов.
    """
    items = _items(arr)
    keys = [normalize_name(n) for n in chunk]
    echoes = [normalize_name(str(it.get("name", ""))) if isinstance(it, dict) else "" for it in items]
    out: dict[str, str] = {}
    if len(items) == len(chunk):
        if echoes != keys and sorted(echoes) == sorted(keys) and len(set(keys)) == len(keys):
            log(f"  перевод: ответы пакета переставлены — сопоставляю по эху ({len(chunk)} назв.)")
            by_key = dict(zip(echoes, items))
            pairs = [(n, by_key[k]) for n, k in zip(chunk, keys)]
        else:
            pairs = list(zip(chunk, items))
            for i, (n, k, e) in enumerate(zip(chunk, keys, echoes), 1):
                if e != k:
                    echo = items[i - 1].get("name") if isinstance(items[i - 1], dict) else items[i - 1]
                    log(f"  перевод: эхо не совпало на позиции {i}: «{n}» ← «{echo}»; термин взят по позиции")
        for n, it in pairs:
            t = _term_of(it)
            if t:
                out[n] = t
        return out
    log(f"  перевод: в пакете {len(chunk)} назв., в ответе {len(items)} — сопоставляю только по точному эху")
    by_key = {k: n for n, k in zip(chunk, keys)}
    for it, e in zip(items, echoes):
        n = by_key.get(e)
        t = _term_of(it)
        if n and t and n not in out:
            out[n] = t
    return out


def _translate(llm: LLM, names: list[str], system: str, log: Callable[[str], None],
               step: str, no_cache_users: set[str] | None = None,
               sent_users: set[str] | None = None) -> dict[str, str]:
    """Пакеты по BATCH названий → {название: термин} для тех, где термин есть."""
    out: dict[str, str] = {}
    for start in range(0, len(names), BATCH):
        chunk = names[start:start + BATCH]
        user = json.dumps(chunk, ensure_ascii=False)
        if sent_users is not None:
            sent_users.add(user)
        # Повтор того же текста пакета из кэша вернул бы тот же негодный ответ.
        use_cache = not (no_cache_users and user in no_cache_users)
        try:
            arr = llm.complete_json(step, system, user, MAX_TOKENS, use_cache=use_cache)
        except Exception as exc:  # noqa: BLE001 — сбой пакета не рушит файл: будет повтор и откат
            log(f"  {step}: пакет с {start + 1} ({len(chunk)} назв.) без ответа: {str(exc)[:160]}")
            continue
        got = match_batch(chunk, arr, log)
        for n in chunk:
            if n not in got:
                log(f"  {step}: нет термина для «{n}»")
        out.update(got)
    return out


def term_key(term: str) -> str:
    """Ключ сравнения терминов: регистр и пробелы не различаются."""
    return " ".join(str(term or "").lower().split())


def collisions(terms: dict[str, str]) -> dict[str, list[str]]:
    """{термин: названия} для терминов, которые достались больше чем одному названию."""
    by_term: dict[str, list[str]] = {}
    for name, term in terms.items():
        if term_key(term):
            by_term.setdefault(term_key(term), []).append(name)
    return {t: ns for t, ns in by_term.items() if len(ns) > 1}


def split_collisions(llm: LLM | None, out: dict[str, QueryTerm],
                     log: Callable[[str], None] = print,
                     system: str | None = None) -> int:
    """Развести названия, которым достался один и тот же поисковый термин.

    Два разных названия с одним термином — это один и тот же ряд источников,
    один и тот же вектор признаков и, значит, один и тот же вердикт. В
    обучающей выборке так сошлись «Федеративное обучение как инфраструктура
    суверенного приватного развёртывания» (сигнал), «Федеративное обучение
    между площадками предприятий» (сигнал) и «Федеративное обучение в
    клавиатуре смартфона (Gboard)» (не сигнал): все три сжимались промптом до
    «federated learning», и никакая модель не могла ответить на них по-разному.

    Шаг детерминирован по составу запроса: совпадения ищутся среди уже
    полученных терминов, и только для них делается один вызов модели по
    промпту `data/model/disambiguate_prompt.txt`. Термин, взятый из словаря,
    считается опорным и не меняется — иначе живой расчёт разошёлся бы с тем,
    на чём обучена модель.

    Возвращает число изменённых терминов.
    """
    dup = collisions({n: q.term for n, q in out.items()})
    if not dup:
        return 0
    groups, to_fix = [], []
    for term, names in sorted(dup.items()):
        free = [n for n in names if out[n].source != SOURCE_DICTIONARY]
        if not free:
            log(f"  разведение: «{term}» достался {len(names)} названиям, все из словаря — оставляю как есть")
            continue
        groups.append({"query_en": out[names[0]].term, "names": names})
        to_fix.extend(free)
    if not groups or llm is None or not llm.available:
        if groups:
            log(f"  разведение: совпавших терминов {len(groups)}, языковая модель недоступна — оставляю как есть")
        return 0

    log(f"  разведение: один термин у нескольких названий — {len(groups)} шт., "
        f"переспрашиваю {len(to_fix)} назв.")
    order = [n for g in groups for n in g["names"]]
    try:
        arr = llm.complete_json("разведение терминов", system or SPLIT_SYSTEM,
                                json.dumps(groups, ensure_ascii=False), MAX_TOKENS)
    except Exception as exc:  # noqa: BLE001 — сбой шага не рушит расчёт: термины остаются прежними
        log(f"  разведение: без ответа ({str(exc)[:160]}) — термины остались прежними")
        return 0

    got = match_batch(order, arr, log)
    taken = {term_key(q.term) for n, q in out.items() if n not in to_fix}
    changed = 0
    for name in to_fix:
        term = got.get(name, "")
        if not term or term_key(term) == term_key(out[name].term):
            continue
        if term_key(term) in taken:
            log(f"  разведение: «{name}» → «{term}» совпал бы с чужим термином — оставляю «{out[name].term}»")
            continue
        taken.add(term_key(term))
        log(f"  разведение: «{name}»: «{out[name].term}» → «{term}»")
        out[name] = QueryTerm(term, SOURCE_LLM_SPLIT)
        changed += 1
    left = collisions({n: q.term for n, q in out.items()})
    if left:
        log(f"  разведение: совпадения остались у {len(left)} терминов: "
            + ", ".join(sorted(left)[:5]))
    return changed


def resolve_queries(llm: LLM | None, names: list[str], system: str | None = None,
                    dictionary: dict[str, str] | None = None,
                    fallback_en: dict[str, str] | None = None,
                    log: Callable[[str], None] = print) -> dict[str, QueryTerm]:
    """Названия → поисковые термины с источником: словарь → YandexGPT → повтор → откат.

    dictionary — {нормализованное название: термин} (None — не смотреть);
    fallback_en — {название: английское название} для отката;
    system — системный промпт (по умолчанию TRANSLATE_SYSTEM).
    Пакеты для YandexGPT режутся по порядку названий, которых нет в словаре:
    без словаря это те же пакеты, что при построении обучающих терминов
    (scripts/build_terms_inference.py), и ответы берутся из кэша LLM.
    """
    system = system or TRANSLATE_SYSTEM
    out: dict[str, QueryTerm] = {}
    pending: list[str] = []
    for n in dict.fromkeys(names):
        t = dictionary.get(normalize_name(n)) if dictionary else None
        if t:
            out[n] = QueryTerm(t, SOURCE_DICTIONARY)
        else:
            pending.append(n)

    if pending and llm is not None and llm.available:
        sent: set[str] = set()
        got = _translate(llm, pending, system, log, "перевод названий", sent_users=sent)
        out.update({n: QueryTerm(t, SOURCE_LLM) for n, t in got.items()})
        missing = [n for n in pending if n not in got]
        if missing:
            log(f"  перевод: без термина {len(missing)} назв. — один повторный пакетный вызов")
            got2 = _translate(llm, missing, system, log, "перевод названий (повтор)", no_cache_users=sent)
            out.update({n: QueryTerm(t, SOURCE_LLM_RETRY) for n, t in got2.items()})

    for n in pending:
        if n in out:
            continue
        en = ((fallback_en or {}).get(n) or "").strip()
        if en and not has_cyrillic(en):
            out[n] = QueryTerm(en, SOURCE_NAME_EN)
        elif str(n).strip() and not has_cyrillic(n):
            out[n] = QueryTerm(str(n).strip(), SOURCE_NAME_EN)
        else:
            out[n] = QueryTerm("", SOURCE_NONE)
            log(f"  термин не получен: «{n}» — русское описание в поиск не отправляется")

    # Разные названия не должны получить один поисковый запрос: иначе у них
    # один ряд источников и один вердикт (см. split_collisions).
    split_collisions(llm, out, log)
    return out


def to_queries(llm: LLM | None, names: list[str], system: str | None = None,
               dictionary: dict[str, str] | None = None, fallback_en: dict[str, str] | None = None,
               log: Callable[[str], None] = print) -> dict[str, str]:
    """Названия → поисковые термины ({название: термин}, "" — термина нет).

    Порядок: словарь (если передан) → YandexGPT пакетами по 25 → один повтор
    для недостающих → английское название. Подробности — resolve_queries.
    """
    return {n: q.term for n, q in resolve_queries(llm, names, system, dictionary, fallback_en, log).items()}


class RefusalWatch(logging.Handler):
    """Считает отказы OpenAlex во время расчёта признаков.

    Ряд arXiv по умолчанию идёт через индекс OpenAlex, поэтому отказ OpenAlex
    обнуляет сразу две группы признаков — а `arxiv_last2` и `arxiv_total` —
    два самых сильных положительных предиктора модели. Молча это выглядит как
    «технология нигде не встречается», и сигнал получает вердикт «не слабый».
    Ответы из дискового кэша отказов не порождают, поэтому ложных тревог на
    прогретой машине нет.

    Ищем без учёта регистра: коннектор arXiv ходит в индекс OpenAlex по
    прямому адресу, и в логе остаётся «https://api.openalex.org/works не
    ответил (HTTP 429)» — раньше такой отказ не считался вовсе. Штатное
    сообщение о запасном пути arXiv тревогой не считается: в нём нет ни
    «не ответил», ни кода ошибки.
    """

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.count = 0
        self.last = ""

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        low = msg.lower()
        if "openalex" in low and ("не ответил" in low or "429" in low or "недоступен" in low):
            self.count += 1
            self.last = msg[:200]


def _stage_from_features(f: dict) -> int:
    """Прежний запасной путь стадии по признакам (в предсказаниях не используется).

    Компании (Y Combinator) и поток новостей — признаки пилота и внедрения;
    код, модели и патенты — прототипа; одни публикации — концепции. Оставлен
    для scripts/eval_scoring.py: там это «путь до калибровки», с которым
    сравнивают откалиброванное правило stage2.estimate_stage.
    """
    if f.get("yc_total", 0) > 0 and f.get("news_365d", 0) >= 1.0:
        return 4
    if f.get("yc_total", 0) > 0 or f.get("news_365d", 0) >= 1.4:
        return 3
    if f.get("github_total", 0) > 0 or f.get("huggingface_total", 0) > 0 or f.get("epo_total", 0) > 0:
        return 2
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="")
    ap.add_argument("--name-col")
    ap.add_argument("--area-col")
    ap.add_argument("--model", default="", help="путь к модели (по умолчанию data/model/stage1.joblib)")
    ap.add_argument("--prompt", default="",
                    help="файл с системным промптом перевода (по умолчанию data/model/translate_prompt.txt — "
                         "пара к модели)")
    ap.add_argument("--no-terms-cache", action="store_true",
                    help="не брать термины из словаря data/dataset/query_terms.json: все названия переводит "
                         "YandexGPT (ответы при этом могут прийти из кэша LLM; WS_LLM_CACHE=0 — мимо кэша)")
    ap.add_argument("--no-evidence", action="store_true",
                    help="не искать документы-подтверждения (быстрее; колонка «Подтверждений» останется "
                         "пустой, стадия от этого не меняется — правило откалибровано на константу)")
    ap.add_argument("--recompute-features", action="store_true",
                    help="считать признаки по источникам даже для названий из словаря "
                         "(по умолчанию для них берутся готовые признаки data/features/stage1.jsonl — "
                         "те же, на которых обучена модель: проверка идёт без сети и без ключей)")
    args = ap.parse_args()

    from ws.sources.registry import build_extractor
    from ws.stage2 import STAGE_RU, TREND_RU, estimate_stage, estimate_trend, evidence_for

    src = Path(args.input)
    rows = read_rows(src, args.name_col, args.area_col)
    print(f"строк: {len(rows)}")

    system = load_prompt(args.prompt) if args.prompt else TRANSLATE_SYSTEM
    sha = prompt_sha256(system)
    print(f"промпт перевода: {args.prompt or PROMPT_PATH.relative_to(ROOT)} (sha256 {sha[:12]})")

    dictionary: dict[str, str] | None = None
    known_ids: dict[str, str] = {}
    if args.no_terms_cache:
        print("словарь терминов отключён (--no-terms-cache)")
    elif DICTIONARY_PATH.exists():
        dictionary, meta = load_dictionary(DICTIONARY_PATH)
        if meta.get("prompt_sha256") and meta["prompt_sha256"] != sha:
            print("словарь терминов построен по другому промпту — не используется")
            dictionary = None
        else:
            known_ids = load_dictionary_ids(meta)
            print(f"словарь терминов: {DICTIONARY_PATH.relative_to(ROOT)} ({len(dictionary)} назв.)")

    llm = LLM()
    names = [r["name"] for r in rows]
    fallback_en = {r["name"]: r.get("name_en", "") for r in rows if r.get("name_en")}
    resolved = resolve_queries(llm, names, system, dictionary, fallback_en)
    by_source: dict[str, int] = {}
    for n in dict.fromkeys(names):
        by_source[resolved[n].source] = by_source.get(resolved[n].source, 0) + 1
    print("источник терминов: " + ", ".join(f"{k} {v}" for k, v in by_source.items()))
    if llm.calls:
        cached = sum(c.step.endswith("(кэш)") for c in llm.calls)
        print(f"перевод названий: {llm.model_name}, вызовов {len(llm.calls)} (из кэша LLM {cached})")
    elif not llm.available and any(q.source != SOURCE_DICTIONARY for q in resolved.values()):
        print("ключа LLM нет — названия вне словаря не переведены")

    model = Stage1Model.load(Path(args.model)) if args.model else Stage1Model.load()
    print(f"модель: {args.model or 'data/model/stage1.joblib'} (порог {model.threshold:.2f})")

    # Признаки известных названий берём из поставки: это ровно те векторы, на
    # которых обучена модель, поэтому проверка воспроизводится в любой день,
    # без ключей и без интернета. Пересчёт по источникам — --recompute-features.
    repo_features = {} if args.recompute_features else load_repo_features()
    from_repo: dict[str, dict] = {}
    if repo_features and known_ids:
        for n in dict.fromkeys(names):
            # Признаки подставляются только к термину из словаря: у термина от
            # YandexGPT или отката ряды считались бы по другой строке.
            if resolved[n].source != SOURCE_DICTIONARY:
                continue
            feats_row = repo_features.get(known_ids.get(normalize_name(n), ""))
            if feats_row:
                from_repo[n] = feats_row
    if args.recompute_features:
        print("признаки: пересчёт по источникам для всех строк (--recompute-features)")
    elif from_repo:
        print(f"признаки из репозитория: {len(from_repo)} назв. "
              f"({FEATURES_PATH.relative_to(ROOT)}) — этим строкам не нужны ни ключи, ни интернет")

    # Считаем по источникам только то, чего нет в поставке.
    terms = list(dict.fromkeys(q.term for n, q in resolved.items() if q.term and n not in from_repo))
    feats: dict[str, dict] = {}
    watch = RefusalWatch()
    if terms:
        print(f"считаю признаки по источникам: {len(terms)} терминов")
        ex = build_extractor()
        # Пустой научный ряд сам по себе — не улика: у 31 % позитивов обучающей
        # выборки публикаций действительно нет, а прогретый кэш отдаёт ряды и при
        # мёртвом источнике. Улика — именно отказ запроса во время этого прогона.
        ws_log = logging.getLogger("ws")
        ws_log.addHandler(watch)
        try:
            feats = ex.extract_many(terms, workers=3, progress=lambda m: print("  " + m))
        finally:
            ws_log.removeHandler(watch)
    else:
        ex = None
        print("сеть не нужна: признаки всех строк взяты из репозитория")
    if watch.count:
        print(f"ВНИМАНИЕ: OpenAlex отказал {watch.count} раз ({watch.last}). Ряд arXiv по умолчанию "
              "тоже идёт через индекс OpenAlex, поэтому у затронутых строк обнулились обе группы "
              "научных признаков — а это два самых сильных положительных предиктора модели: "
              "вероятность занижается, и сигнал получает вердикт «не слабый». Чаще всего это "
              "исчерпанный бюджет ключа OPENALEX_API_KEY (HTTP 429 «Insufficient budget»); "
              "проверьте ключ и повторите прогон — из кэша он пройдёт за секунды. "
              f"В csv такие строки помечены: «{FEATURES_LIVE_DEGRADED}».")

    # Стадия по методике организаторов считается по составу подтверждений
    # (новости о запуске/раунде, компании, код, патенты) — как в этапе 2.
    # Балл = стадия + тренд: организаторы подтвердили на Q&A 16.09, что
    # именно так считается балл в датасете.
    # Подтверждения ищутся только для строк, которые и так считаются по сети:
    # у строк с признаками из репозитория колонка «Подтверждений» пустая —
    # «не искали». Стадию это не меняет (правило откалибровано на константу),
    # а проверка остаётся полностью офлайновой.
    evidence: dict[str, list] = {}
    if terms and not args.no_evidence and ex is not None:
        print("  ищу подтверждения для оценки стадии")
        from concurrent.futures import ThreadPoolExecutor

        def ev(q: str):
            try:
                return q, evidence_for(ex.sources, q, [], aliases=None, companies=None)
            except Exception as exc:  # noqa: BLE001 — один сбой не рушит файл
                print(f"    подтверждения «{q}»: {exc}")
                return q, []

        with ThreadPoolExecutor(max_workers=3) as pool:
            evidence = dict(pool.map(ev, terms))

    out = Path(args.out) if args.out else src.with_suffix(".predictions.csv")
    no_term = 0
    live_source = FEATURES_LIVE_DEGRADED if watch.count else FEATURES_LIVE
    with out.open("w", newline="", encoding="utf-8-sig") as fh:   # BOM: Excel читает кириллицу
        w = csv.writer(fh)
        w.writerow(["Технология", "Область", "Поисковый термин", "Источник термина", "Источник признаков",
                    "P(слабый сигнал)", "Вердикт", "Стадия (1–4)", "Стадия", "Тренд (1–3)", "Тренд",
                    "Балл (2–7)", "Подтверждений", "Ключевые предикторы"])
        for r in rows:
            q = resolved[r["name"]]
            if not q.term:
                no_term += 1
                w.writerow([r["name"], r["area"], "", q.source, "", "",
                            "не определён (нет поискового термина)", "", "", "", "", "", "", ""])
                continue
            repo_f = from_repo.get(r["name"])
            f = repo_f if repo_f is not None else feats.get(q.term, {})
            p = model.predict(f)
            if not p.assessed:
                w.writerow([r["name"], r["area"], q.term, q.source,
                            FEATURES_REPO if repo_f is not None else live_source, "",
                            "не проверено: источники не дали признаков", "", "", "", "", "", "", ""])
                continue
            docs = evidence.get(q.term, [])
            # Стадию всегда считает откалиброванное правило: у строки без
            # подтверждений (на чистой машине это больше половины строк —
            # кэш подтверждений пуст, Google News часто отвечает 503) прежний
            # запасной путь по признакам занижал стадию на 1–2 и портил балл
            # (MAE 1,47 против 1,00 на 15 строках организаторов).
            stage = estimate_stage(docs, f)
            trend = estimate_trend(f)
            preds = "; ".join(f"{x['ru']} = {x['value']} ({x['contribution']:+.2f})" for x in p.predictors[:5])
            w.writerow([r["name"], r["area"], q.term, q.source,
                        FEATURES_REPO if repo_f is not None else live_source,
                        f"{p.probability:.3f}",
                        "слабый сигнал" if p.label else "не слабый сигнал",
                        stage, STAGE_RU[stage], trend, TREND_RU[trend], stage + trend,
                        len(docs) if q.term in evidence else "", preds])
    if no_term:
        print(f"ВНИМАНИЕ: без поискового термина {no_term} строк — вердикт «не определён»")
    print(f"готово: {out}")


if __name__ == "__main__":
    main()
