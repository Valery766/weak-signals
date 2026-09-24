"""Сверка выдачи с разметкой методологов ПО СМЫСЛУ — как это делает заказчик.

    .venv/bin/python tools/overlap/judge.py ~/lct/measure/live-1 [--areas Финтех Edge] [--force]
    .venv/bin/python tools/overlap/judge.py ~/lct/measure/deep-final --mode plain   # только старый режим

`measure.py` сверяет имена буквально (`query_en`, `name_en`, `query_en_v1`), и
без базы знаний это сильно недосчитывает: заказчик сказал на сессии
вопросов и ответов 16.09.2026, что «совпадение считают по смыслу, не по
буквам», а на ответах 22.09 — что жюри оценивает только живой поиск. Здесь
судьёй выступает языковая модель: ей дают сигналы разметки темы (название,
термин, почему сигнал) и наши позиции (ТОП и ниже ТОП с русским названием и
первой фразой описания) и просят для каждого сигнала назвать позицию, которая
его покрывает, — ту же технологию или её ближайший класс, который её явно
включает, — либо «нет». Соседство по направлению совпадением не считается.

Две цифры. У позиции, кроме имени, есть сведённые имена (`merged_names`) —
названия, которые склейка двойников и канонизация признали той же
технологией; интерфейс показывает их при позиции строкой «те же названия: …»
(`web/src/components/CardBlocks.tsx`, `AlsoIncluded.tsx`), то есть жюри их
видит. До 24.09 судья видел только имя позиции и поглощённое имя сигнала не
находил. Теперь сверка идёт в двух режимах — без сведённых имён (прежний
счёт, нижняя оценка) и с ними (как в интерфейсе), — и в `judge.md`/`judge.json`
попадают ОБЕ цифры: эксперт может и не читать строку «те же названия», поэтому
ни одна из них не выдаётся за единственную.

Ответы кэшируются по содержимому (тот же список позиций и сигналов — тот же
вердикт), чтобы повторный расчёт сводки ничего не стоил; режимы в кэше не
смешиваются — у запроса со сведёнными именами свой ключ. Итог — `judge.md`
и `judge.json` рядом с ответами; в сводке отдельно ТОП-15 и ниже ТОП.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ws import knowledge  # noqa: E402
from ws.llm import LLM  # noqa: E402

SYSTEM = """Ты — эксперт-методолог, который сверяет выдачу сервиса слабых сигналов
со своим реестром. Тебе дают сигналы реестра по одной теме и список позиций
выдачи. Для КАЖДОГО сигнала реестра назови номер позиции, которая его
покрывает, либо null.

Считается совпадением:
- та же технология под другим названием, синонимом или уточнением
  («zk-KYC» и «zero-knowledge KYC»; «orbital edge computing» и «satellite edge
  computing constellations»);
- ближайший класс технологии, который явно включает сигнал как частный случай
  («vision-language-action models» покрывает «VLA for humanoids»).

НЕ считается совпадением:
- просто соседняя технология того же направления;
- общее понятие или рынок («AI security», «edge computing»), не называющее
  механизм;
- позиция, покрывающая сигнал только косвенно, через отрасль применения.

Одна позиция может покрыть не больше одного сигнала: если подходят несколько,
выбери самый точный. Ответ — только JSON: {"pos-001": 3, "pos-002": null, ...}."""

# Дополнение к промпту в режиме со сведёнными именами. Отдельной строкой, а
# не правкой SYSTEM: текст прежнего режима не меняется, и его вердикты в
# кэше остаются действительными.
MERGED_NOTE = """

У части позиций после описания стоит «те же названия: …» — это названия,
которые сервис признал той же технологией и показывает при позиции в
интерфейсе. Считай их частью позиции: если сигнал реестра совпадает с одним
из них, позиция его покрывает."""

# Судья — базовая модель (YandexGPT 5.1 Pro): 0,8 ₽ за 1 000 токенов входа и
# выхода (`docs/methodology.md`, тарифы). Нужен только для строки «сколько
# стоил замер» в выводе.
JUDGE_PRICE_RUB = 0.8

MODE_PLAIN = "plain"        # только имя позиции — прежний счёт
MODE_MERGED = "merged"      # имя плюс сведённые имена — как видит жюри
MODES = (MODE_PLAIN, MODE_MERGED)
MODE_TITLES = {MODE_PLAIN: "без сведённых имён", MODE_MERGED: "со сведёнными именами"}


def positions(res: dict, merged: bool = False) -> list[dict]:
    """Позиции выдачи для судьи: ТОП и ниже ТОП.

    `merged=True` — к позиции прикладываются её сведённые имена (`merged_names`),
    как их показывает интерфейс; иначе поле пустое, и судья видит ровно то,
    что видел до 24.09.
    """
    rows = []
    for r in res.get("trends") or []:
        card = r.get("card") or {}
        desc = (card.get("description") or "").split(".")[0][:160]
        rows.append({"n": int(r.get("rank") or len(rows) + 1), "name_en": r.get("name_en"),
                     "name_ru": r.get("name_ru"), "desc": desc, "top": True,
                     "merged": _merged_names(r) if merged else []})
    for r in res.get("also_included") or []:
        rows.append({"n": int(r.get("rank") or len(rows) + 1), "name_en": r.get("name_en"),
                     "name_ru": r.get("name_ru"), "desc": "", "top": False,
                     "merged": _merged_names(r) if merged else []})
    return rows


def _merged_names(row: dict) -> list[str]:
    seen: list[str] = []
    for n in row.get("merged_names") or []:
        s = str(n or "").strip()
        if s and s != row.get("name_en") and s not in seen:
            seen.append(s)
    return seen


def ask(llm: LLM, area: str, signals: list[dict], rows: list[dict], cache: Path, force: bool,
        merged: bool = False) -> dict:
    """Вердикт судьи для темы: {id сигнала: номер позиции | None}.

    В прежнем режиме содержимое запроса (и, значит, ключ кэша) не меняется —
    старые вердикты действительны. В режиме со сведёнными именами у позиций
    есть поле `merged` и у запроса поле `mode`: ключ другой, режимы в кэше не
    смешиваются, даже если у всех позиций темы сведённых имён нет.
    """
    payload = {"area": area,
               "signals": [{"id": s["id"], "term": s.get("query_en"), "name": s.get("name"),
                            "name_en": s.get("name_en"), "why": (s.get("why") or "")[:220]} for s in signals],
               "positions": [{"n": r["n"], "name_en": r["name_en"], "name_ru": r["name_ru"],
                              "desc": r["desc"], **({"merged": list(r.get("merged") or [])} if merged else {})}
                             for r in rows]}
    if merged:
        payload["mode"] = "merged_names"
    key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    store = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if key in store and not force:
        return store[key]

    def line(p: dict) -> str:
        s = f"{p['n']}. {p['name_ru']} ({p['name_en']}){(' — ' + p['desc']) if p['desc'] else ''}"
        if p.get("merged"):
            s += "; те же названия: " + ", ".join(p["merged"])
        return s

    user = ("Тема: " + area + "\n\nСигналы реестра:\n"
            + "\n".join(f"- {s['id']}: {s['term']} — {s['name']} ({s['name_en']}). Почему сигнал: {s['why']}"
                        for s in payload["signals"])
            + "\n\nПозиции выдачи (номер — позиция; первые 15 — ТОП):\n"
            + "\n".join(line(p) for p in payload["positions"]))
    system = SYSTEM + MERGED_NOTE if merged else SYSTEM
    got = llm.complete_json("сверка по смыслу", system, user, max_tokens=1200, use_cache=False)
    if not isinstance(got, dict):
        raise ValueError("ответ не объект")
    verdict: dict[str, int | None] = {}
    valid = {p["n"] for p in payload["positions"]}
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
    return verdict


def tally(signals: list[dict], rows: list[dict], verdict: dict) -> dict:
    """Разложить вердикт на «в ТОП», «ниже ТОП», «нет» с парами сигнал → позиция."""
    by_n = {r["n"]: r for r in rows}
    in_top = [s for s in signals if verdict.get(s["id"]) is not None and by_n[verdict[s["id"]]]["top"]]
    below = [s for s in signals if verdict.get(s["id"]) is not None and not by_n[verdict[s["id"]]]["top"]]
    missing = [s for s in signals if verdict.get(s["id"]) is None]
    return {"in_top": len(in_top), "below_top": len(below),
            "pairs": {s["id"]: by_n[verdict[s["id"]]]["name_en"] for s in in_top + below},
            "missing": [s["id"] for s in missing],
            "_top": in_top, "_below": below, "_missing": missing, "_by_n": by_n}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="каталог с ответами measure.py (<тема>.json)")
    ap.add_argument("--areas", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="спросить модель заново")
    ap.add_argument("--mode", choices=("both",) + MODES, default="both",
                    help="both — обе цифры (по умолчанию); plain — только имя позиции; "
                         "merged — имя со сведёнными именами, как в интерфейсе")
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache" / "judge_cache.json"),
                    help="файл кэша вердиктов")
    args = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    out = Path(args.dir).expanduser()
    llm = LLM()
    if not llm.available:
        raise SystemExit("нет ключа Yandex AI Studio в .env")
    cache = Path(args.cache).expanduser()
    cache.parent.mkdir(parents=True, exist_ok=True)
    modes = list(MODES) if args.mode == "both" else [args.mode]
    areas = args.areas or sorted(knowledge.areas())
    summary = []
    head = "| тема | сигналов |"
    sep = "|---|---:|"
    for m in modes:
        t = MODE_TITLES[m]
        head += f" в ТОП-15 ({t}) | доля мест ТОП | ниже ТОП | не найдено |"
        sep += "---:|---:|---:|---:|"
    lines = ["# Сверка по смыслу (судья — языковая модель)", "",
             "Две цифры: «без сведённых имён» — судья видит только имя позиции (прежний счёт, нижняя "
             "оценка); «со сведёнными именами» — при позиции показаны и поглощённые склейкой имена "
             "(строка «те же названия» в интерфейсе, как её видит жюри).", "",
             head, sep]
    details = []
    for area in areas:
        path = out / f"{area}.json"
        if not path.exists():
            print(f"{area}: нет ответа ({path.name})", file=sys.stderr)
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        signals = [s for s in knowledge.signals() if s.get("area") == area]
        top_n = len(res.get("trends") or [])
        per_mode: dict[str, dict] = {}
        for m in modes:
            rows = positions(res, merged=(m == MODE_MERGED))
            verdict = ask(llm, area, signals, rows, cache, args.force, merged=(m == MODE_MERGED))
            per_mode[m] = dict(tally(signals, rows, verdict), verdict=verdict, rows=rows)
        # Основные поля сводки — прежний режим (его читают rank_sim.py и
        # отчёты); счёт со сведёнными именами — рядом, отдельным полем.
        base = per_mode.get(MODE_PLAIN) or per_mode[modes[0]]
        entry = {"area": area, "signals": len(signals), "top_size": top_n,
                 "in_top": base["in_top"], "below_top": base["below_top"],
                 "pairs": base["pairs"], "missing": base["missing"],
                 "mode": MODE_PLAIN if MODE_PLAIN in per_mode else modes[0]}
        if MODE_MERGED in per_mode and MODE_PLAIN in per_mode:
            mg, pl = per_mode[MODE_MERGED], per_mode[MODE_PLAIN]
            top_pl = {s["id"] for s in pl["_top"]}
            top_mg = {s["id"] for s in mg["_top"]}
            entry["merged"] = {"in_top": mg["in_top"], "below_top": mg["below_top"],
                               "pairs": mg["pairs"], "missing": mg["missing"],
                               "gained_top": sorted(top_mg - top_pl), "lost_top": sorted(top_pl - top_mg)}
        elif MODE_MERGED in per_mode:
            mg = per_mode[MODE_MERGED]
            entry["merged"] = {"in_top": mg["in_top"], "below_top": mg["below_top"],
                               "pairs": mg["pairs"], "missing": mg["missing"]}
        summary.append(entry)
        row = f"| {area} | {len(signals)} |"
        for m in modes:
            t = per_mode[m]
            row += (f" {t['in_top']} из {top_n} | {round(100 * t['in_top'] / max(top_n, 1))}% | "
                    f"{t['below_top']} | {len(t['missing'])} |")
        lines.append(row)
        details.append(f"\n## {area}\n")
        for m in modes:
            t = per_mode[m]
            if len(modes) > 1:
                details.append(f"\n### {MODE_TITLES[m].capitalize()}\n")
            for s in t["_top"]:
                details.append(f"- ТОП: `{s['id']}` {s.get('query_en')} ← №{t['verdict'][s['id']]} "
                               f"{t['_by_n'][t['verdict'][s['id']]]['name_en']}{_via(t, s)}")
            for s in t["_below"]:
                details.append(f"- ниже: `{s['id']}` {s.get('query_en')} ← №{t['verdict'][s['id']]} "
                               f"{t['_by_n'][t['verdict'][s['id']]]['name_en']}{_via(t, s)}")
            for s in t["_missing"]:
                details.append(f"- нет: `{s['id']}` {s.get('query_en')}")
        if "merged" in entry and "gained_top" in entry["merged"]:
            g, l_ = entry["merged"]["gained_top"], entry["merged"]["lost_top"]
            details.append(f"\nСо сведёнными именами: в ТОП прибавилось {len(g)}"
                           f"{(' (' + ', '.join(g) + ')') if g else ''}, убыло {len(l_)}"
                           f"{(' (' + ', '.join(l_) + ')') if l_ else ''}.")
        print(f"{area}: " + "; ".join(
            f"{MODE_TITLES[m]} — в ТОП {per_mode[m]['in_top']} из {top_n}, ниже ТОП "
            f"{per_mode[m]['below_top']}, нет {len(per_mode[m]['missing'])}" for m in modes))
    total_signals = sum(s["signals"] for s in summary)
    total_places = sum(s["top_size"] for s in summary)
    row = f"| **всего** | **{total_signals}** |"
    totals: dict[str, tuple[int, int, int]] = {}
    for m in modes:
        src = [(s["merged"] if m == MODE_MERGED else s) for s in summary]
        top = sum(x["in_top"] for x in src)
        totals[m] = (top, sum(x["below_top"] for x in src), sum(len(x["missing"]) for x in src))
        row += (f" **{top} из {total_places}** | **{round(100 * top / max(total_places, 1))}%** | "
                f"**{totals[m][1]}** | **{totals[m][2]}** |")
    lines.append(row)
    text = "\n".join(lines + details) + "\n"
    (out / "judge.md").write_text(text, encoding="utf-8")
    (out / "judge.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in modes:
        top, below, missing = totals[m]
        print(f"\nИтого в ТОП-15 ({MODE_TITLES[m]}): {top} из {total_signals} "
              f"({top} из {total_places} мест), ниже ТОП {below}, нет {missing}")
    # Сколько стоил замер: вердикты из кэша токенов не тратят, и по этой
    # строке видно, что именно было спрошено заново.
    tokens_in = sum(c.tokens_in for c in llm.calls)
    tokens_out = sum(c.tokens_out for c in llm.calls)
    live = sum(1 for c in llm.calls if not c.step.endswith("(кэш)"))
    print(f"Обращений к модели: {live}, токенов {tokens_in}/{tokens_out} "
          f"(≈ {JUDGE_PRICE_RUB * (tokens_in + tokens_out) / 1000:.1f} ₽ при тарифе "
          f"{JUDGE_PRICE_RUB} ₽ за 1 000 токенов)")
    print(f"→ {out / 'judge.md'}")


def _via(t: dict, s: dict) -> str:
    """Пометка «через сведённое имя», если позиция несёт сведённые имена."""
    row = t["_by_n"][t["verdict"][s["id"]]]
    return f" (те же названия: {', '.join(row['merged'])})" if row.get("merged") else ""


if __name__ == "__main__":
    main()
