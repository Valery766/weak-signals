"""Проверка кандидата по Википедии: «это вообще существующая сущность?»

Зачем. Лексические фильтры не отличают «prompt engineering» от «educational
landscape»: обе — грамотные именные группы. Но у технологии почти всегда есть
статья в Википедии, а у дискурсивного оборота её нет. Признак дешёвый (API
бесплатный, без ключа, работает из РФ), объяснимый жюри и не требует ручного
словаря.

Дополнительно вытаскиваем краткое описание — оно идёт прямо в поле «мотивация»
карточки тренда, которое требует ТЗ.

Имя кандидата редко совпадает с заголовком статьи дословно, поэтому проверяем
не только само имя, но и его ядро — без скобочной вставки и слов-обёрток в
конце («anti money laundering (aml) frameworks» → «anti money laundering»).
Ядро считается там же, где его считает коннектор источника
(`sources/wikipedia.py`), чтобы оба этапа видели Википедию одинаково.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from .sources.base import phrase_forms
from .sources.wikipedia import name_forms

API = "https://en.wikipedia.org/w/api.php"
BAD_TYPES = ("disambiguation",)
# Сколько заголовков API принимает за один запрос: больше 50 молча отбрасывает.
MAX_TITLES = 50
# Сколько форм проверяем на один термин: имя, ядро и их формы числа.
MAX_FORMS = 5


def check_batch(titles: list[str], client: httpx.Client) -> dict[str, dict]:
    """До 50 заголовков за один запрос. Возвращает найденные статьи с описанием."""
    out: dict[str, dict] = {}
    if not titles:
        return out
    r = client.get(API, params={
        "action": "query",
        "format": "json",
        "prop": "extracts|pageprops",
        "exintro": 1,
        "explaintext": 1,
        "exsentences": 2,
        "redirects": 1,
        "titles": "|".join(titles),
    }, timeout=40)
    r.raise_for_status()
    data = r.json().get("query", {})

    # normalized/redirects возвращают соответствие «наш запрос -> заголовок статьи»
    alias: dict[str, str] = {}
    for k in ("normalized", "redirects"):
        for item in data.get(k, []) or []:
            alias[item["from"]] = item["to"]

    pages = {}
    for _, p in (data.get("pages") or {}).items():
        if "missing" in p:
            continue
        props = p.get("pageprops") or {}
        if any(b in props for b in BAD_TYPES):
            continue
        pages[p["title"]] = {
            "title": p["title"],
            "extract": (p.get("extract") or "").strip(),
            "wikibase": props.get("wikibase_item"),
        }

    for t in titles:
        resolved = alias.get(t, t)
        resolved = alias.get(resolved, resolved)
        if resolved in pages:
            out[t] = pages[resolved]
    return out


def variants(term: str) -> list[str]:
    """Формы имени для проверки: само имя, его ядро и формы числа.

    «anti money laundering (aml) frameworks» → само имя, «anti money
    laundering frameworks», «anti money laundering» и их единственное/
    множественное число. Порядок — приоритет: если статья нашлась у более
    точной формы, менее точные уже не смотрим.
    """
    forms = name_forms(term)
    out = list(forms)                       # сначала все формы имени, потом число
    for form in forms:
        for v in (f.strip() for f in phrase_forms(form)):
            if v and v not in out:
                out.append(v)
    return out[:MAX_FORMS]


def annotate(terms: list[str], cache_file: Path,
             batch: int = 50, progress=None) -> dict[str, dict]:
    """Проверяет список терминов, кэшируя результат на диск."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text())
        except Exception:
            cache = {}

    todo = [t for t in terms if t not in cache]
    if todo:
        # Пакет считаем по заголовкам, а не по терминам: у термина несколько
        # форм, а в запрос их влезает 50. Раньше пакет считался по терминам,
        # и лишние формы API молча отбрасывал вместе с ответом «статьи нет».
        probe: list[str] = []
        back: dict[str, str] = {}
        for t in todo:
            for v in variants(t):
                if v not in back:
                    probe.append(v)
                    back[v] = t
        step = max(1, min(batch, MAX_TITLES))
        found: dict[str, dict] = {}
        with httpx.Client(headers={"User-Agent": "weak-signals/0.1 (https://digital-projects.tech; valeracerevko766@gmail.com)"}) as c:
            for i in range(0, len(probe), step):
                chunk = probe[i:i + step]
                try:
                    found_raw = check_batch(chunk, c)
                except Exception as exc:
                    if progress:
                        progress(f"    Википедия: ошибка пакета — {exc}")
                    found_raw = {}
                for v in chunk:                     # порядок форм = приоритет
                    if v in found_raw:
                        found.setdefault(back[v], found_raw[v])
                if progress:
                    progress(f"    Википедия: проверено {min(i + step, len(probe))}/"
                             f"{len(probe)} заголовков")
        for t in todo:
            cache[t] = found.get(t) or {}
        cache_file.write_text(json.dumps(cache, ensure_ascii=False))

    return {t: cache.get(t) or {} for t in terms}
