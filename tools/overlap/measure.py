"""Замер главной метрики: сколько сигналов методологов стоит в выдаче по шести темам.

Заказчик проверяет решение открытым запросом по теме датасета и сверяет первые
пятнадцать позиций со своей разметкой (сессия вопросов и ответов 16.09.2026:
«75 процентов будут считаться от первых 15»). Скрипт делает то же самое: шесть
запросов, у каждого — сколько из пятнадцати мест заняты сигналами методологов,
сколько стоит ниже ТОП и сколько не подтверждено живым поиском — поимённо.

Два режима и две цифры, обе идут в docs/metrics-report.md:

* с базой знаний (`--kb on`, как на стенде) — совпадение точное, по `id` строки
  датасета в паспорте позиции;
* только живой поиск (`--kb off`) — что сервис находит сам. Здесь совпадение
  считается по имени и синонимам (нижняя оценка: смысловые совпадения под
  другим именем этим способом не ловятся, их досматривают глазами по
  `<тема>.json`).

Запуск (стоит денег — живые источники и LLM; одна тема ≈ 40 ₽ и ≈ $0,15 OpenAlex):

    .venv/bin/python tools/overlap/measure.py --out ~/ws-measure/kb-on --kb on
    .venv/bin/python tools/overlap/measure.py --out ~/ws-measure/kb-off --kb off --areas Финтех Роботы
    .venv/bin/python tools/overlap/measure.py --out ~/ws-measure/kb-on --report-only   # пересчитать сводку

Готовые ответы не пересчитываются: повторный запуск продолжает с той темы, на
которой остановился предыдущий (ключ `--force` считает заново).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# Те же шесть формулировок, которыми стенд прогревается каждую ночь
# (tools/stand_loadtest.py: QUERIES) — по одной на тему датасета.
QUERIES = {
    "Защита ИИ": "защита систем искусственного интеллекта от атак",
    "Edge": "технологии периферийных вычислений (edge)",
    "Индустриальный ИИ": "индустриальный искусственный интеллект",
    "Инфраструктура ИИ": "инфраструктура для искусственного интеллекта",
    "Роботы": "перспективные технологии в робототехнике",
    "Финтех": "перспективные решения в финтехе",
}
TOP = 15


def run_area(area: str, query: str, kb: bool, out: Path, force: bool) -> dict:
    target = out / f"{area}.json"
    if target.exists() and not force:
        return json.loads(target.read_text(encoding="utf-8"))
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from ws import stage2
    from ws.llm import LLM
    from ws.model import MODEL_CARDS, STAGE1_MODEL_PATH, Stage1Model
    from ws.sources.registry import build_extractor

    llm = LLM()
    if not llm.available:
        raise SystemExit("нет ключа Yandex AI Studio в .env (YC_API_KEY, YC_FOLDER_ID)")
    model = Stage1Model.load(STAGE1_MODEL_PATH)
    ex = build_extractor()
    t0 = time.time()
    log_path = out / f"{area}.log"
    with log_path.open("w", encoding="utf-8") as log:
        def say(msg: str) -> None:
            log.write(f"[{time.time() - t0:7.1f} c] {msg}\n")
            log.flush()
        res = stage2.run_query(query, llm, ex.sources, ex, model, top=TOP, progress=say,
                               model_info=dict(MODEL_CARDS["stage1"]), knowledge_base=kb)
    target.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def score(area: str, res: dict) -> dict:
    """Сверка ответа с разметкой темы: точно по `id`, без базы знаний — по именам."""
    from ws import knowledge
    signals = [s for s in knowledge.signals() if s.get("area") == area]
    by_id = {s["id"]: s for s in signals}
    names = {}
    for s in signals:
        for v in (s.get("query_en"), s.get("name_en"), s.get("query_en_v1")):
            if v:
                names[knowledge.key(str(v))] = s["id"]

    def ids(rows: list[dict]) -> list[str]:
        found = []
        for r in rows:
            sid = (r.get("knowledge_base") or {}).get("id") if isinstance(r.get("knowledge_base"), dict) else None
            if not sid:
                variants = [r.get("name_en")] + list(r.get("merged_names") or [])
                sid = next((names[knowledge.key(str(v))] for v in variants
                            if v and knowledge.key(str(v)) in names), None)
            if sid and sid in by_id and sid not in found:
                found.append(sid)
        return found

    top = ids(res.get("trends") or [])
    below = [i for i in ids(res.get("also_included") or []) if i not in top]
    excluded = {}
    for e in res.get("excluded") or []:
        sid = names.get(knowledge.key(str(e.get("name_en") or "")))
        if sid and sid not in top and sid not in below:
            excluded[sid] = e.get("exclusion_reason") or ""
    missing = [s["id"] for s in signals if s["id"] not in top and s["id"] not in below
               and s["id"] not in excluded]
    stats = res.get("stats") or {}
    return {
        "area": area, "signals": len(signals), "top_size": len(res.get("trends") or []),
        "in_top": len(top), "below_top": len(below),
        "precision_top": round(len(top) / max(len(res.get("trends") or []), 1), 3),
        "excluded": {i: excluded[i] for i in excluded}, "missing": missing,
        "names": {i: by_id[i].get("query_en") for i in by_id},
        "seconds": stats.get("seconds"), "documents": stats.get("documents"),
        "spend": stats.get("расход"),
    }


def report(rows: list[dict], kb: bool) -> str:
    out = [f"# Сверка выдачи с разметкой методологов — {'с базой знаний' if kb else 'только живой поиск'}",
           "", "| тема | сигналов в разметке | в ТОП-15 | доля ТОП-15 | ниже ТОП | исключено | не встретилось | время, с |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['area']} | {r['signals']} | {r['in_top']} из {r['top_size']} | "
                   f"{r['precision_top']:.0%} | {r['below_top']} | {len(r['excluded'])} | "
                   f"{len(r['missing'])} | {r['seconds']} |")
    n_top = sum(r["in_top"] for r in rows)
    n_all = sum(r["signals"] for r in rows)
    places = sum(r["top_size"] for r in rows)
    out += ["", f"**Итого:** в ТОП-15 — {n_top} сигналов из {n_all} размеченных "
                f"({n_top} из {places} мест ТОП, {n_top / max(places, 1):.0%}); "
                f"ниже ТОП — {sum(r['below_top'] for r in rows)}.", ""]
    for r in rows:
        if r["excluded"] or r["missing"]:
            out.append(f"## {r['area']}: что не попало в выдачу")
            for sid, why in r["excluded"].items():
                out.append(f"- `{sid}` {r['names'].get(sid)} — исключён: {why}")
            for sid in r["missing"]:
                out.append(f"- `{sid}` {r['names'].get(sid)} — в ответе не встречается")
            out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="каталог для ответов и сводки")
    ap.add_argument("--kb", choices=("on", "off"), default="on")
    ap.add_argument("--areas", nargs="*", default=list(QUERIES), help="темы датасета (по умолчанию все шесть)")
    ap.add_argument("--force", action="store_true", help="считать заново, даже если ответ уже лежит")
    ap.add_argument("--report-only", action="store_true", help="только пересчитать сводку по готовым ответам")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    kb = args.kb == "on"
    rows = []
    for area in args.areas:
        if area not in QUERIES:
            raise SystemExit(f"нет такой темы: {area}; есть: {', '.join(QUERIES)}")
        target = out / f"{area}.json"
        if args.report_only and not target.exists():
            continue
        res = (json.loads(target.read_text(encoding="utf-8")) if args.report_only
               else run_area(area, QUERIES[area], kb, out, args.force))
        row = score(area, res)
        rows.append(row)
        print(f"{area}: в ТОП-15 {row['in_top']} из {row['top_size']}, ниже ТОП {row['below_top']}, "
              f"исключено {len(row['excluded'])}, не встретилось {len(row['missing'])}, {row['seconds']} с",
              flush=True)
    text = report(rows, kb)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nСводка: {out / 'report.md'}")


if __name__ == "__main__":
    main()
