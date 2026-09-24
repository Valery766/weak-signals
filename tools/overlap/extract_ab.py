"""A/B извлечения технологий на слепке пула: редакции промпта (и модели) на одних документах.

    .venv/bin/python tools/overlap/extract_ab.py --pool ~/lct/measure/pool-edge-3.jsonl --area Edge \\
        --topic-ru "технологии периферийных вычислений" \\
        --variants qwen3.6-35b-a3b:v1 qwen3.6-35b-a3b:v1.5 --workers 4 --out ~/lct/measure/ab-extract/
    .venv/bin/python tools/overlap/extract_ab.py --out ~/lct/measure/ab-extract/ --area Edge --report-only

Зачем. Разбор пропавших сигналов датасета (24.09.2026, `notes/improve-24.09/llm.md`
§2, `recall.md` §5.5) показал, что часть сигналов теряется на извлечении:
документ называет механизм, модель выписывает класс. Менять промпт вслепую
нельзя — живой прогон стоит ~200 ₽ и колеблется на ±3 сигнала, а разница
промптов тонет в шуме источников. Здесь пул зафиксирован (слепок `WS_DUMP_POOL`
живого прогона), `temperature=0`, и единственная разница между вариантами —
текст промпта или модель.

Что измеряется по каждому варианту:
* форма имён — сколько имён из ≥ 2 слов, сколько односложных и зонтичных
  (`stage2.umbrella_name`), у скольких ≥ 2 документов, у скольких имя или
  синоним встречается в собственных документах;
* время и деньги — секунды фазы при заданном числе потоков, токены, ₽ по
  тарифам из `docs/methodology.md`, не разобранные пакеты;
* сигналы датасета темы, найденные по смыслу, — тем же судьёй-моделью, что в
  `judge.py` (кандидаты вместо позиций выдачи). Это ЕДИНСТВЕННОЕ место, где
  читается разметка (`data/dataset/positives.jsonl`), и это замер, а не
  сервис: в конвейер датасет не попадает.

Критерий внедрения новой редакции (план 24.09, п. 8): имён из ≥ 2 слов не
меньше, зонтиков не больше, найденных сигналов не меньше, время фазы выросло
не более чем на `TIME_GROWTH_MAX`. Итог — `<out>/<тема>-<вариант>.json` с сырыми
ответами и `<out>/<тема>-report.md`.

Кэш ответов модели по умолчанию выключен (`--use-cache` включает): иначе
вариант, уже спрошенный раньше, отвечал бы из кэша за ноль секунд, и время
сравнивать было бы нельзя. Сырые ответы сохраняются, `--report-only`
пересчитывает отчёт без единого обращения к модели.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Сколько времени фаза может прибавить, чтобы редакция всё ещё считалась
# внедряемой: извлечение — 24–51 с из бюджета глубокого прогона, треть — это
# ещё не минута.
TIME_GROWTH_MAX = 0.30
# Столько кандидатов (по убыванию числа документов) показывается судье: длиннее
# список — ниже внимание модели, а всё, что за третьей сотней, держится на
# одном документе.
JUDGE_MAX = 300
# ₽ за 1 000 токенов (вход, выход) — `docs/methodology.md`, тарифы Yandex AI Studio.
PRICE_RUB = {
    "qwen3.6-35b-a3b": (0.2, 0.3),
    "qwen3-235b-a22b-fp8": (0.5, 0.5),
    "yandexgpt-5.1": (0.8, 0.8),
    "yandexgpt-5": (1.2, 1.2),
}
# Тип документа по названию источника — для слепков, где поле `type` пустое.
SOURCE_TYPES = (
    ("arxiv", "препринт"), ("openalex", "публикация"), ("github", "код"), ("epo", "патент"),
    ("google news", "новость"), ("techcrunch", "новость"), ("яндекс", "новость"),
    ("венчурная пресса", "новость"), ("y combinator", "блог/пресс-релиз"),
)
STOP_WORDS = {"the", "and", "for", "with", "via", "from", "into", "over", "based", "using", "of", "in",
              "on", "to", "a", "an", "ai", "ml"}

# Редакция промпта извлечения до 24.09.2026 — как в `ws.llm.LLM.EXTRACT_SYSTEM`
# на коммите 7753819. Хранится здесь целиком, чтобы A/B не зависел от того,
# какая редакция сейчас в сервисе.
PROMPT_V1 = """Ты аналитик технологического скаутинга: ищешь слабые
сигналы — технологии и классы решений, которые только зарождаются. Тебе дают
пронумерованный список документов (новости о стартапах и раундах, описания
компаний, репозитории, препринты, патенты) по направлению «{topic}».
Выпиши из них названия КОНКРЕТНЫХ технологий или классов решений, которые
в документах предстают новыми, экспериментальными или только выходящими
на рынок.

Правила:
- если документ — новость о стартапе, раунде, запуске или описание компании,
  назови класс технологии или решения, которое эта компания создаёт (по
  описанию в документе), а не саму компанию: "Ramp raises $750M for AI
  spend management" → "AI-native spend management";
- технология или класс решений, а не компания, бренд, отрасль, общее понятие
  и не само направление поиска («fintech», «neobanks», «blockchain» — не
  ответ); название — так, как его называют в отрасли, 2–5 слов по-английски
  ("optical circuit switching", "agentic payment protocols");
- узкие названия из заголовков научных статей и имена конкретных систем
  («ForensicNet», «hybrid CNN with angular margin supervision») не выписывай —
  обобщай до класса решений, если он виден в документах, иначе пропускай;
- только то, что реально упомянуто в документах; ничего не добавляй из памяти;
- только технологии, относящиеся к направлению «{topic}»; посторонние
  (даже если они интересные) не выписывай;
- одинаковые технологии под разными названиями объединяй;
- для каждой укажи номера документов, где она упомянута (не менее одного),
  1–3 альтернативных английских формулировки для поиска (синонимы, как
  это называют в прессе) и названия компаний или проектов из документов,
  которые её делают (если есть).

Верни ТОЛЬКО JSON-массив:
[{{"name_en": "...", "name_ru": "русское название", "docs": [номера],
  "aliases": ["...", "..."], "companies": ["..."]}}, ...]"""

# Редакция v1.5 (24.09.2026): механизм отдельной строкой рядом с классом, все
# названные технологии документа, точная фраза `term_in_doc` первым синонимом.
# Отбор по направлению сохранён (иначе на темах вне датасета — чужаки).
PROMPT_V15 = """Ты аналитик технологического скаутинга: ищешь слабые
сигналы — технологии и классы решений, которые только зарождаются. Тебе дают
пронумерованный список документов (новости о стартапах и раундах, описания
компаний, репозитории, препринты, патенты) по направлению «{topic}».
Выпиши из них названия КОНКРЕТНЫХ технологий или классов решений, которые
в документах предстают новыми, экспериментальными или только выходящими
на рынок.

Правила:
- если документ — новость о стартапе, раунде, запуске или описание компании,
  назови класс технологии или решения, которое эта компания создаёт (по
  описанию в документе), а не саму компанию: "Ramp raises $750M for AI
  spend management" → "AI-native spend management";
- технология или класс решений, а не компания, бренд, отрасль, общее понятие
  и не само направление поиска («fintech», «neobanks», «blockchain» — не
  ответ); название — так, как его называют в отрасли, 2–5 слов по-английски
  ("optical circuit switching", "agentic payment protocols");
- узкие названия из заголовков научных статей и имена конкретных систем
  («ForensicNet», «hybrid CNN with angular margin supervision») не выписывай —
  обобщай до класса решений, если он виден в документах, иначе пропускай;
- но если документ называет конкретный механизм или продуктовую категорию —
  так, как её называют пресса и инвесторы, — выпиши её ОТДЕЛЬНОЙ строкой
  рядом с классом, а не растворяй в нём: не только "battery materials", но и
  "sodium-ion cathodes"; не только "gene editing", но и "base editing";
- из одного документа выпиши ВСЕ названные в нём технологии (обычно 1–3),
  а не одну общую;
- только то, что реально упомянуто в документах; ничего не добавляй из памяти;
- только технологии, относящиеся к направлению «{topic}»; посторонние
  (даже если они интересные) не выписывай;
- одинаковые технологии под разными названиями объединяй;
- для каждой укажи номера документов, где она упомянута (не менее одного),
  term_in_doc — точную фразу из 2–6 слов, которой технология названа в самом
  документе, 1–3 альтернативных английских формулировки для поиска
  (синонимы, как это называют в прессе) и названия компаний или проектов из
  документов, которые её делают (если есть).

Верни ТОЛЬКО JSON-массив:
[{{"name_en": "...", "name_ru": "русское название", "term_in_doc": "...",
  "docs": [номера], "aliases": ["...", "..."], "companies": ["..."]}}, ...]"""

PROMPTS = {"v1": PROMPT_V1, "v1.5": PROMPT_V15}


def current_prompt_name() -> str:
    """Какая редакция сейчас стоит в сервисе (или «другая», если текст разошёлся)."""
    from ws.llm import LLM
    for name, text in PROMPTS.items():
        if text == LLM.EXTRACT_SYSTEM:
            return name
    return "другая"


# --- пул ------------------------------------------------------------------

def source_type(row: dict) -> str:
    """Тип документа для строки пакета: поле слепка, иначе по названию источника."""
    kind = str(row.get("type") or "").strip()
    if kind:
        return kind
    src = str(row.get("source") or "").lower()
    for needle, kind in SOURCE_TYPES:
        if needle in src:
            return kind
    return "новость"


def load_pool(path: Path, limit: int = 0) -> list[dict]:
    """Слепок пула (`WS_DUMP_POOL`, по документу на строку) → документы для извлечения.

    Дубли по адресу снимаются; порядок слепка сохраняется — пакеты извлечения
    должны совпадать между вариантами.
    """
    docs: list[dict] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        url = str(row.get("url") or "").strip()
        if url and url in seen:
            continue
        if url:
            seen.add(url)
        docs.append({"title": str(row.get("title") or ""), "snippet": str(row.get("snippet") or ""),
                     "source_type": source_type(row), "url": url})
        if limit and len(docs) >= limit:
            break
    return docs


# --- метрики формы --------------------------------------------------------

def _words(name: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9]+", name.lower().replace("-", " "))


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("-", " ")))


def mentioned(cand: dict, docs: list[dict]) -> bool:
    """Имя или синоним кандидата встречается в его собственных документах (буквально, без обёрток)."""
    own = [docs[i] for i in cand.get("docs") or [] if 0 <= i < len(docs)]
    texts = [_norm((d.get("title") or "") + " " + (d.get("snippet") or "")) for d in own]
    phrases = [cand.get("name_en") or ""] + list(cand.get("aliases") or [])
    for ph in phrases:
        n = _norm(ph)
        if n and any(f" {n} " in f" {t} " for t in texts):
            return True
    return False


def form_metrics(cands: list[dict], docs: list[dict], area_words: set[str]) -> dict:
    from ws import stage2
    n = len(cands)
    lengths = [len(_words(c["name_en"])) for c in cands]
    out = {
        "имён": n,
        "имён_из_2_и_более_слов": sum(1 for k in lengths if k >= 2),
        "односложных": sum(1 for k in lengths if k <= 1),
        "зонтичных": sum(1 for c in cands if stage2.umbrella_name(c["name_en"], area_words)),
        "родовых": sum(1 for c in cands if stage2.is_generic_name(c["name_en"], area_words)),
        "с_2_и_более_документами": sum(1 for c in cands if len(c.get("docs") or []) >= 2),
        "имя_или_синоним_в_своих_документах": sum(1 for c in cands if mentioned(c, docs)),
        "длина": {str(k): sum(1 for x in lengths if x == k) for k in range(1, 5)} | {
            "5+": sum(1 for x in lengths if x >= 5)},
        "медиана_слов": sorted(lengths)[n // 2] if n else 0,
        "средне_синонимов": round(sum(len(c.get("aliases") or []) for c in cands) / n, 2) if n else 0,
    }
    return out


def cost_rub(model: str, tokens_in: int, tokens_out: int) -> float:
    key = next((k for k in PRICE_RUB if model.lower().startswith(k)), "")
    pin, pout = PRICE_RUB.get(key, (0.0, 0.0))
    return round((tokens_in * pin + tokens_out * pout) / 1000, 2)


# --- судья --------------------------------------------------------------

CANDIDATE_NOTE = """

Здесь позиции — кандидаты, извлечённые из документов до отбора и ранжирования,
а не выдача: ТОП нет, число документов и синонимы даны для справки."""


def judge_candidates(llm, area: str, signals: list[dict], cands: list[dict], cache: Path,
                     force: bool = False) -> dict:
    """{id сигнала: номер кандидата | None} — тем же промптом, что `judge.py`."""
    import judge as judge_mod
    rows = sorted(cands, key=lambda c: (-len(c.get("docs") or []), c["name_en"]))[:JUDGE_MAX]
    payload = {"mode": "extract_ab", "area": area,
               "signals": [{"id": s["id"], "term": s.get("query_en"), "name": s.get("name"),
                            "name_en": s.get("name_en"), "why": (s.get("why") or "")[:220]} for s in signals],
               "positions": [{"n": i, "name_en": c["name_en"], "name_ru": c.get("name_ru") or "",
                              "docs": len(c.get("docs") or []), "aliases": list(c.get("aliases") or [])[:3]}
                             for i, c in enumerate(rows, 1)]}
    key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    store = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if key in store and not force:
        return {"verdict": store[key], "rows": rows, "cached": True}
    user = ("Тема: " + area + "\n\nСигналы реестра:\n"
            + "\n".join(f"- {s['id']}: {s['term']} — {s['name']} ({s['name_en']}). Почему сигнал: {s['why']}"
                        for s in payload["signals"])
            + "\n\nКандидаты (номер — кандидат; в скобках число документов и синонимы):\n"
            + "\n".join(f"{p['n']}. {p['name_ru']} ({p['name_en']}) [{p['docs']} док."
                        f"{('; ' + ', '.join(p['aliases'])) if p['aliases'] else ''}]"
                        for p in payload["positions"]))
    got = llm.complete_json("сверка по смыслу", judge_mod.SYSTEM + CANDIDATE_NOTE, user,
                            max_tokens=1200, use_cache=False)
    if not isinstance(got, dict):
        raise ValueError("ответ судьи не объект")
    valid = {p["n"] for p in payload["positions"]}
    verdict: dict[str, int | None] = {}
    for s in payload["signals"]:
        v = got.get(s["id"])
        try:
            n = int(v) if v is not None else None
        except (TypeError, ValueError):
            n = None
        verdict[s["id"]] = n if n in valid else None
    store[key] = verdict
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(store, ensure_ascii=False, indent=0), encoding="utf-8")
    return {"verdict": verdict, "rows": rows, "cached": False}


def keyword_hits(signal: dict, docs: list[dict]) -> int:
    """Сколько документов пула содержат все содержательные слова термина сигнала.

    Грубый контроль «есть ли что извлекать»: отличает «не извлёк» от «в пуле
    нечего было извлекать». Слова обрезаются до шести букв — множественное
    число и «-ing» не мешают.
    """
    words = [w[:6] for w in _words(signal.get("query_en") or "") if w not in STOP_WORDS and len(w) > 2]
    if not words:
        return 0
    n = 0
    for d in docs:
        text = _norm((d.get("title") or "") + " " + (d.get("snippet") or ""))
        if all(w in text for w in words):
            n += 1
    return n


# --- прогон варианта ------------------------------------------------------

def run_variant(variant: str, docs: list[dict], topic_ru: str, area_words: set[str],
                batch: int, workers: int) -> dict:
    """Извлечение одним вариантом `модель:промпт` на всём пуле; сырые ответы и метрики."""
    from ws import stage2
    from ws.llm import LLM
    model, _, prompt = variant.partition(":")
    prompt = prompt or "v1"
    if prompt not in PROMPTS:
        raise SystemExit(f"неизвестная редакция промпта «{prompt}»; есть: {', '.join(PROMPTS)}")
    llm = LLM(model=model)               # закреплена за всеми шагами, без запасной
    if not llm.available:
        raise SystemExit("нет ключа Yandex AI Studio в .env")
    # Атрибут экземпляра перекрывает атрибут класса: `extract_technologies`
    # читает промпт через `self`, правка репозитория для варианта не нужна.
    llm.EXTRACT_SYSTEM = PROMPTS[prompt]
    t0 = time.time()
    raw = llm.extract_technologies(topic_ru, [{"title": d["title"], "snippet": d["snippet"],
                                              "source_type": d["source_type"]} for d in docs],
                                   batch=batch, workers=workers)
    wall = round(time.time() - t0, 1)
    merged = stage2.merge_similar(copy.deepcopy(raw), area_words)
    calls = [{"step": c.step, "model": c.model, "tokens_in": c.tokens_in, "tokens_out": c.tokens_out,
              "latency_ms": c.latency_ms} for c in llm.calls]
    tokens_in = sum(c["tokens_in"] for c in calls)
    tokens_out = sum(c["tokens_out"] for c in calls)
    return {
        "variant": variant, "model": model, "prompt": prompt, "documents": len(docs),
        "batch": batch, "workers": workers,
        "время_с": wall, "обращений": len(calls),
        "из_кэша": sum(1 for c in calls if c["step"].endswith("(кэш)")),
        "токены": {"вход": tokens_in, "выход": tokens_out,
                   "макс_выход_на_вызов": max((c["tokens_out"] for c in calls), default=0)},
        "рубли": cost_rub(model, tokens_in, tokens_out),
        "извлечение": dict(llm.extract_stats),
        "сырых": form_metrics(raw, docs, area_words),
        "склеенных": form_metrics(merged, docs, area_words),
        "raw": raw, "merged": merged, "calls": calls,
    }


def compare(base: dict, new: dict) -> dict:
    """Критерий внедрения: новая редакция против базовой, по склеенным именам."""
    b, n = base["склеенных"], new["склеенных"]
    growth = (new["время_с"] - base["время_с"]) / base["время_с"] if base["время_с"] else 0.0
    checks = {
        "имён_из_2_и_более_слов_не_меньше": n["имён_из_2_и_более_слов"] >= b["имён_из_2_и_более_слов"],
        "зонтичных_не_больше": n["зонтичных"] <= b["зонтичных"],
        "односложных_не_больше": n["односложных"] <= b["односложных"],
        "сигналов_найдено_не_меньше": len(new.get("найдено") or {}) >= len(base.get("найдено") or {}),
        "время_выросло_не_более_чем_на_30%": growth <= TIME_GROWTH_MAX,
    }
    return {"рост_времени": round(growth, 3), "проверки": checks, "внедрять": all(checks.values())}


def report(area: str, results: list[dict], signals: list[dict], docs: list[dict]) -> str:
    lines = [f"# A/B извлечения — {area}", "",
             f"Документов в слепке: {len(docs)}; сигналов разметки темы: {len(signals)}; "
             f"судья — тот же, что в `judge.py` (кандидаты вместо позиций, до {JUDGE_MAX}).", "",
             "| вариант | время, с | обращений | токены вход/выход | ₽ | не разобрано пакетов | "
             "сырых | склеенных | ≥ 2 слов | односложных | зонтичных (доля) | ≥ 2 док. | имя в своих док. | "
             "сигналов найдено |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        m = r["склеенных"]
        share = round(100 * m["зонтичных"] / m["имён"]) if m["имён"] else 0
        lines.append(f"| {r['variant']} | {r['время_с']} | {r['обращений']}"
                     f"{(' (из кэша ' + str(r['из_кэша']) + ')') if r.get('из_кэша') else ''} | "
                     f"{r['токены']['вход']}/{r['токены']['выход']} | {r['рубли']} | "
                     f"{r['извлечение'].get('не разобрано пакетов', 0)} | {r['сырых']['имён']} | {m['имён']} | "
                     f"{m['имён_из_2_и_более_слов']} | {m['односложных']} | {m['зонтичных']} ({share} %) | "
                     f"{m['с_2_и_более_документами']} | {m['имя_или_синоним_в_своих_документах']} | "
                     f"{len(r.get('найдено') or {})} из {len(signals)} |")
    lines += ["", "## Сигналы разметки: кем найдены", "",
              "«док. по словам» — документов слепка со всеми словами термина (есть ли что извлекать).", "",
              "| сигнал | термин | док. по словам | " + " | ".join(r["variant"] for r in results) + " |",
              "|---|---|---:|" + "---|" * len(results)]
    for s in signals:
        cells = []
        for r in results:
            found = (r.get("найдено") or {}).get(s["id"])
            cells.append(f"{found['name_en']} ({found['docs']} док.)" if found else "—")
        lines.append(f"| `{s['id']}` | {s.get('query_en')} | {keyword_hits(s, docs)} | " + " | ".join(cells) + " |")
    if len(results) >= 2:
        base, new = results[0], results[-1]
        cmp_ = compare(base, new)
        gained = sorted(set(new.get("найдено") or {}) - set(base.get("найдено") or {}))
        lost = sorted(set(base.get("найдено") or {}) - set(new.get("найдено") or {}))
        lines += ["", f"## Критерий внедрения: {new['variant']} против {base['variant']}", "",
                  f"Рост времени фазы: {round(100 * cmp_['рост_времени'])} % (допустимо {round(100 * TIME_GROWTH_MAX)} %).", ""]
        for k, v in cmp_["проверки"].items():
            lines.append(f"- {k.replace('_', ' ')}: {'да' if v else 'НЕТ'}")
        lines += ["", f"Сигналов прибавилось: {len(gained)}{(' (' + ', '.join(gained) + ')') if gained else ''}; "
                      f"пропало: {len(lost)}{(' (' + ', '.join(lost) + ')') if lost else ''}.",
                  "", f"**Итог: {'внедрять' if cmp_['внедрять'] else 'НЕ внедрять'}.**"]
    return "\n".join(lines) + "\n"


def attach_findings(r: dict, judged: dict) -> None:
    """Вердикт судьи → `найдено`: {id сигнала: {name_en, docs}}."""
    rows = judged["rows"]
    r["судья"] = {"verdict": judged["verdict"], "из_кэша": judged["cached"], "кандидатов": len(rows)}
    r["найдено"] = {sid: {"name_en": rows[n - 1]["name_en"], "docs": len(rows[n - 1].get("docs") or [])}
                    for sid, n in judged["verdict"].items() if n is not None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", help="слепок пула (.jsonl, `WS_DUMP_POOL`)")
    ap.add_argument("--area", required=True, help="тема датасета для судьи, например Edge")
    ap.add_argument("--topic-ru", default="", help="направление, как его видит извлечение (`parsed.topic_ru`)")
    ap.add_argument("--topic-en", default="", help="английский тег направления (`parsed.topic_en`) — слова направления для склейки")
    ap.add_argument("--variants", nargs="*", default=["qwen3.6-35b-a3b:v1", "qwen3.6-35b-a3b:v1.5"],
                    help="варианты `модель:промпт`; первый — база сравнения, последний — новая редакция")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="взять первые N документов (дымовой прогон)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-cache", action="store_true", help="разрешить кэш ответов модели (время тогда не сравнимо)")
    ap.add_argument("--no-judge", action="store_true", help="без сверки с разметкой")
    ap.add_argument("--report-only", action="store_true", help="только отчёт по сохранённым JSON")
    ap.add_argument("--force-judge", action="store_true", help="спросить судью заново")
    args = ap.parse_args(argv)
    if not args.use_cache:
        os.environ["WS_LLM_CACHE"] = "0"
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from ws import knowledge
    from ws.llm import LLM

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"в сервисе сейчас редакция промпта: {current_prompt_name()}")
    results: list[dict] = []
    if args.report_only:
        for v in args.variants:
            path = out / f"{args.area}-{v.replace(':', '-')}.json"
            if not path.exists():
                raise SystemExit(f"нет сохранённого прогона {path.name}")
            results.append(json.loads(path.read_text(encoding="utf-8")))
        docs = results[0].get("docs") or []
    else:
        if not args.pool:
            raise SystemExit("--pool обязателен без --report-only")
        docs = load_pool(Path(args.pool).expanduser(), args.limit)
        topic_ru = args.topic_ru or args.area
        area_words = set(re.findall(r"[a-z0-9]+", (args.topic_en + " " + args.area).lower()))
        print(f"документов: {len(docs)}; варианты: {', '.join(args.variants)}; потоков {args.workers}")
        for v in args.variants:
            r = run_variant(v, docs, topic_ru, area_words, args.batch, args.workers)
            r["docs"] = docs
            r["area_words"] = sorted(area_words)
            print(f"{v}: {r['время_с']} с, {r['обращений']} обращений, {r['рубли']} ₽, "
                  f"сырых {r['сырых']['имён']}, склеенных {r['склеенных']['имён']}, "
                  f"не разобрано пакетов {r['извлечение'].get('не разобрано пакетов', 0)}")
            results.append(r)
    # Единственное чтение разметки — здесь, для судьи (замер, не сервис).
    signals = [s for s in knowledge.signals() if s.get("area") == args.area]
    if not args.no_judge and signals:
        judge_llm = LLM()
        if not judge_llm.available:
            raise SystemExit("нет ключа Yandex AI Studio в .env для судьи")
        cache = out / "judge_cache.json"
        for r in results:
            judged = judge_candidates(judge_llm, args.area, signals, r["merged"], cache, args.force_judge)
            attach_findings(r, judged)
            print(f"{r['variant']}: судья нашёл {len(r['найдено'])} из {len(signals)}"
                  f"{' (из кэша)' if judged['cached'] else ''}")
        spent = sum(c.tokens_in + c.tokens_out for c in judge_llm.calls)
        if spent:
            print(f"судья: токенов {spent} (≈ {cost_rub(judge_llm.model, spent, 0)} ₽)")
    for r in results:
        (out / f"{args.area}-{r['variant'].replace(':', '-')}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report(args.area, results, signals, docs)
    (out / f"{args.area}-report.md").write_text(text, encoding="utf-8")
    print(text.split("\n## ")[0])
    if len(results) >= 2:
        cmp_ = compare(results[0], results[-1])
        print("Критерий внедрения:", "внедрять" if cmp_["внедрять"] else "НЕ внедрять",
              json.dumps(cmp_, ensure_ascii=False))
    print(f"→ {out / (args.area + '-report.md')}")


if __name__ == "__main__":
    main()
