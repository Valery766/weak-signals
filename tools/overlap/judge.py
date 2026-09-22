"""Сверка выдачи с разметкой методологов ПО СМЫСЛУ — как это делает заказчик.

    .venv/bin/python tools/overlap/judge.py ~/lct/measure/live-1 [--areas Финтех Edge] [--force]

`measure.py` сверяет имена буквально (`query_en`, `name_en`, `query_en_v1`), и
без базы знаний это сильно недосчитывает: заказчик сказал на сессии
вопросов и ответов 16.09.2026, что «совпадение считают по смыслу, не по
буквам», а на ответах 22.09 — что жюри оценивает только живой поиск. Здесь
судьёй выступает языковая модель: ей дают сигналы разметки темы (название,
термин, почему сигнал) и наши позиции (ТОП и ниже ТОП с русским названием и
первой фразой описания) и просят для каждого сигнала назвать позицию, которая
его покрывает, — ту же технологию или её ближайший класс, который её явно
включает, — либо «нет». Соседство по направлению совпадением не считается.

Ответы кэшируются по содержимому (тот же список позиций и сигналов — тот же
вердикт), чтобы повторный расчёт сводки ничего не стоил. Итог — `judge.md`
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

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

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


def positions(res: dict) -> list[dict]:
    rows = []
    for r in res.get("trends") or []:
        card = r.get("card") or {}
        desc = (card.get("description") or "").split(".")[0][:160]
        rows.append({"n": int(r.get("rank") or len(rows) + 1), "name_en": r.get("name_en"),
                     "name_ru": r.get("name_ru"), "desc": desc, "top": True})
    for r in res.get("also_included") or []:
        rows.append({"n": int(r.get("rank") or len(rows) + 1), "name_en": r.get("name_en"),
                     "name_ru": r.get("name_ru"), "desc": "", "top": False})
    return rows


def ask(llm: LLM, area: str, signals: list[dict], rows: list[dict], cache: Path, force: bool) -> dict:
    payload = {"area": area,
               "signals": [{"id": s["id"], "term": s.get("query_en"), "name": s.get("name"),
                            "name_en": s.get("name_en"), "why": (s.get("why") or "")[:220]} for s in signals],
               "positions": [{"n": r["n"], "name_en": r["name_en"], "name_ru": r["name_ru"],
                              "desc": r["desc"]} for r in rows]}
    key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    store = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if key in store and not force:
        return store[key]
    user = ("Тема: " + area + "\n\nСигналы реестра:\n"
            + "\n".join(f"- {s['id']}: {s['term']} — {s['name']} ({s['name_en']}). Почему сигнал: {s['why']}"
                        for s in payload["signals"])
            + "\n\nПозиции выдачи (номер — позиция; первые 15 — ТОП):\n"
            + "\n".join(f"{p['n']}. {p['name_ru']} ({p['name_en']}){(' — ' + p['desc']) if p['desc'] else ''}"
                        for p in payload["positions"]))
    got = llm.complete_json("сверка по смыслу", SYSTEM, user, max_tokens=1200, use_cache=False)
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
    cache.write_text(json.dumps(store, ensure_ascii=False, indent=0), encoding="utf-8")
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="каталог с ответами measure.py (<тема>.json)")
    ap.add_argument("--areas", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="спросить модель заново")
    args = ap.parse_args()
    out = Path(args.dir).expanduser()
    llm = LLM()
    if not llm.available:
        raise SystemExit("нет ключа Yandex AI Studio в .env")
    cache = ROOT / "data" / "cache" / "judge_cache.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    areas = args.areas or sorted(knowledge.areas())
    summary = []
    lines = ["# Сверка по смыслу (судья — языковая модель)", "",
             "| тема | сигналов | в ТОП-15 | доля мест ТОП | ниже ТОП | не найдено |",
             "|---|---:|---:|---:|---:|---:|"]
    details = []
    for area in areas:
        path = out / f"{area}.json"
        if not path.exists():
            print(f"{area}: нет ответа ({path.name})", file=sys.stderr)
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        signals = [s for s in knowledge.signals() if s.get("area") == area]
        rows = positions(res)
        top_n = len(res.get("trends") or [])
        verdict = ask(llm, area, signals, rows, cache, args.force)
        by_n = {r["n"]: r for r in rows}
        in_top = [s for s in signals if verdict.get(s["id"]) is not None and by_n[verdict[s["id"]]]["top"]]
        below = [s for s in signals if verdict.get(s["id"]) is not None and not by_n[verdict[s["id"]]]["top"]]
        missing = [s for s in signals if verdict.get(s["id"]) is None]
        summary.append({"area": area, "signals": len(signals), "top_size": top_n,
                        "in_top": len(in_top), "below_top": len(below),
                        "pairs": {s["id"]: by_n[verdict[s["id"]]]["name_en"] for s in in_top + below},
                        "missing": [s["id"] for s in missing]})
        lines.append(f"| {area} | {len(signals)} | {len(in_top)} из {top_n} | "
                     f"{round(100 * len(in_top) / max(top_n, 1))}% | {len(below)} | {len(missing)} |")
        details.append(f"\n## {area}\n")
        for s in in_top:
            details.append(f"- ТОП: `{s['id']}` {s.get('query_en')} ← №{verdict[s['id']]} {by_n[verdict[s['id']]]['name_en']}")
        for s in below:
            details.append(f"- ниже: `{s['id']}` {s.get('query_en')} ← №{verdict[s['id']]} {by_n[verdict[s['id']]]['name_en']}")
        for s in missing:
            details.append(f"- нет: `{s['id']}` {s.get('query_en')}")
        print(f"{area}: в ТОП {len(in_top)} из {top_n}, ниже ТОП {len(below)}, нет {len(missing)}")
    total_top = sum(s["in_top"] for s in summary)
    total_signals = sum(s["signals"] for s in summary)
    total_places = sum(s["top_size"] for s in summary)
    lines.append(f"| **всего** | **{total_signals}** | **{total_top} из {total_places}** | "
                 f"**{round(100 * total_top / max(total_places, 1))}%** | "
                 f"**{sum(s['below_top'] for s in summary)}** | **{sum(len(s['missing']) for s in summary)}** |")
    text = "\n".join(lines + details) + "\n"
    (out / "judge.md").write_text(text, encoding="utf-8")
    (out / "judge.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nИтого в ТОП-15: {total_top} из {total_signals} ({total_top} из {total_places} мест) → {out / 'judge.md'}")


if __name__ == "__main__":
    main()
