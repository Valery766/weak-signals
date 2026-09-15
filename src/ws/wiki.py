"""Проверка кандидата по Википедии: «это вообще существующая сущность?»

Зачем. Лексические фильтры не отличают «prompt engineering» от «educational
landscape»: обе — грамотные именные группы. Но у технологии почти всегда есть
статья в Википедии, а у дискурсивного оборота её нет. Признак дешёвый (API
бесплатный, без ключа, работает из РФ), объяснимый жюри и не требует ручного
словаря.

Дополнительно вытаскиваем краткое описание — оно идёт прямо в поле «мотивация»
карточки тренда, которое требует ТЗ.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

API = "https://en.wikipedia.org/w/api.php"
BAD_TYPES = ("disambiguation",)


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

    def variants(t: str) -> list[str]:
        """Формы для проверки: как есть и единственное число последнего слова."""
        v = [t]
        w = t.split()
        if w and w[-1].endswith("s") and not w[-1].endswith(("ss", "us", "is")):
            v.append(" ".join(w[:-1] + [w[-1][:-1]]))
        return v

    todo = [t for t in terms if t not in cache]
    if todo:
        with httpx.Client(headers={"User-Agent": "weak-signals/0.1 (https://digital-projects.tech; valeracerevko766@gmail.com)"}) as c:
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                probe = []
                back = {}
                for t in chunk:
                    for v in variants(t):
                        probe.append(v)
                        back.setdefault(v, t)
                try:
                    found_raw = check_batch(probe, c)
                    found = {}
                    for v, data in found_raw.items():
                        found.setdefault(back.get(v, v), data)
                except Exception as exc:
                    if progress:
                        progress(f"    Википедия: ошибка пакета — {exc}")
                    found = {}
                for t in chunk:
                    cache[t] = found.get(t) or {}
                if progress:
                    progress(f"    Википедия: проверено {min(i + batch, len(todo))}/{len(todo)}")
        cache_file.write_text(json.dumps(cache, ensure_ascii=False))

    return {t: cache.get(t) or {} for t in terms}
