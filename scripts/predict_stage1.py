"""Предсказания этапа 1 для файла методологов (скрытая валидация).

Принимает xlsx / csv / jsonl с названиями технологий (на русском или
английском) и, если есть, областью; возвращает csv с вероятностью «слабый
сигнал», меткой, баллом «стадия + тренд» и ключевыми предикторами.

    .venv/bin/python scripts/predict_stage1.py входной_файл [--out результат.csv]
                                                [--name-col Технология] [--area-col Область]

Русские названия переводятся в английский поисковый термин моделью
YandexGPT Pro (разрешена ТЗ); перевод пишется в результат, чтобы его можно
было проверить глазами. Сам классификатор LLM не использует.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from ws.llm import LLM  # noqa: E402
from ws.model import Stage1Model  # noqa: E402
from ws.sources.registry import build_extractor  # noqa: E402
from ws.stage2 import estimate_trend  # noqa: E402


def read_rows(path: Path, name_col: str | None, area_col: str | None) -> list[dict]:
    """Читает таблицу любого поддерживаемого формата в список {name, area}."""
    rows: list[dict] = []
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl
        ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
        header_row, header = None, []
        for i, r in enumerate(ws.iter_rows(values_only=True), 1):
            cells = [str(c).strip() if c is not None else "" for c in r]
            if any("технолог" in c.lower() or "name" in c.lower() for c in cells):
                header_row, header = i, cells
                break
        if header_row is None:
            raise SystemExit("не нашёл строку заголовков со столбцом «Технология»")
        ni = next(i for i, c in enumerate(header) if (name_col or "технолог").lower() in c.lower())
        ai = next((i for i, c in enumerate(header) if (area_col or "област").lower() in c.lower()), None)
        for r in ws.iter_rows(min_row=header_row + 1, values_only=True):
            if r[ni]:
                rows.append({"name": str(r[ni]).strip(), "area": str(r[ai]).strip() if ai is not None and r[ai] else ""})
    elif path.suffix.lower() == ".jsonl":
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                rows.append({"name": d.get(name_col or "name") or d.get("name_en") or d.get("query_en"),
                             "area": d.get(area_col or "area", "")})
    else:
        with path.open(newline="") as fh:
            for d in csv.DictReader(fh):
                key = name_col or next(k for k in d if "технолог" in k.lower() or "name" in k.lower())
                rows.append({"name": d[key], "area": d.get(area_col or "Область", "")})
    return rows


TRANSLATE_SYSTEM = """Для каждого названия технологии дай короткий английский
поисковый термин (2–4 слова), которым эту технологию называют в TechCrunch,
arXiv и GitHub. Верни ТОЛЬКО JSON-массив в том же порядке:
[{"name": "...", "query_en": "..."}, ...]"""


def to_queries(llm: LLM, names: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for start in range(0, len(names), 25):
        chunk = names[start:start + 25]
        arr = llm.complete_json("перевод названий", TRANSLATE_SYSTEM, json.dumps(chunk, ensure_ascii=False), 2500)
        for item in arr if isinstance(arr, list) else []:
            if isinstance(item, dict) and item.get("name") in chunk and item.get("query_en"):
                out[item["name"]] = str(item["query_en"]).strip()
    return {n: out.get(n) or n for n in names}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="")
    ap.add_argument("--name-col")
    ap.add_argument("--area-col")
    args = ap.parse_args()

    src = Path(args.input)
    rows = read_rows(src, args.name_col, args.area_col)
    print(f"строк: {len(rows)}")

    llm = LLM()
    names = [r["name"] for r in rows]
    if llm.available:
        queries = to_queries(llm, names)
        print(f"перевод названий: {llm.model_name}, вызовов {len(llm.calls)}")
    else:
        queries = {n: n for n in names}
        print("ключа LLM нет — названия используются как есть")

    model = Stage1Model.load()
    ex = build_extractor()
    feats = ex.extract_many([queries[n] for n in names], workers=3,
                            progress=lambda m: print("  " + m))

    out = Path(args.out) if args.out else src.with_suffix(".predictions.csv")
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Технология", "Область", "Поисковый термин", "P(слабый сигнал)", "Вердикт",
                    "Тренд (1–3)", "Ключевые предикторы"])
        for r in rows:
            f = feats.get(queries[r["name"]], {})
            p = model.predict(f)
            preds = "; ".join(f"{x['ru']} = {x['value']} ({x['contribution']:+.2f})" for x in p.predictors[:5])
            w.writerow([r["name"], r["area"], queries[r["name"]], f"{p.probability:.3f}",
                        "слабый сигнал" if p.label else "не слабый сигнал", estimate_trend(f), preds])
    print(f"готово: {out}")


if __name__ == "__main__":
    main()
