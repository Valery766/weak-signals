"""Предсказания этапа 1 для файла методологов (скрытая валидация).

Принимает xlsx / csv / jsonl с названиями технологий (на русском или
английском) и, если есть, областью; возвращает csv с вероятностью «слабый
сигнал», меткой, баллом «стадия + тренд» и ключевыми предикторами.

    .venv/bin/python scripts/predict_stage1.py входной_файл [--out результат.csv]
                                                [--name-col Технология] [--area-col Область]
                                                [--model data/model/stage1_expert.joblib]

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
from ws.stage2 import STAGE_RU, TREND_RU, estimate_stage, estimate_trend, evidence_for  # noqa: E402


def read_rows(path: Path, name_col: str | None, area_col: str | None) -> list[dict]:
    """Читает таблицу любого поддерживаемого формата в список {name, area}."""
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


def _stage_from_features(f: dict) -> int:
    """Стадия без документов-подтверждений: только по признакам источников.

    Компании (Y Combinator) и поток новостей — признаки пилота и внедрения;
    код, модели и патенты — прототипа; одни публикации — концепции.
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
    ap.add_argument("--no-evidence", action="store_true",
                    help="не искать документы-подтверждения (быстрее; стадия только по признакам)")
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

    model = Stage1Model.load(Path(args.model)) if args.model else Stage1Model.load()
    print(f"модель: {args.model or 'data/model/stage1.joblib'} (порог {model.threshold:.2f})")
    ex = build_extractor()
    feats = ex.extract_many([queries[n] for n in names], workers=3,
                            progress=lambda m: print("  " + m))

    # Стадия по методике организаторов считается по составу подтверждений
    # (новости о запуске/раунде, компании, код, патенты) — как в этапе 2.
    # Балл = стадия + тренд: организаторы подтвердили на Q&A 16.09, что
    # именно так считается балл в датасете.
    evidence: dict[str, list] = {}
    if not args.no_evidence:
        print("  ищу подтверждения для оценки стадии")
        from concurrent.futures import ThreadPoolExecutor

        def ev(q: str):
            try:
                return q, evidence_for(ex.sources, q, [], aliases=None, companies=None)
            except Exception as exc:  # noqa: BLE001 — один сбой не рушит файл
                print(f"    подтверждения «{q}»: {exc}")
                return q, []

        with ThreadPoolExecutor(max_workers=3) as pool:
            evidence = dict(pool.map(ev, dict.fromkeys(queries[n] for n in names)))

    out = Path(args.out) if args.out else src.with_suffix(".predictions.csv")
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Технология", "Область", "Поисковый термин", "P(слабый сигнал)", "Вердикт",
                    "Стадия (1–4)", "Стадия", "Тренд (1–3)", "Тренд", "Балл (2–7)",
                    "Подтверждений", "Ключевые предикторы"])
        for r in rows:
            q = queries[r["name"]]
            f = feats.get(q, {})
            p = model.predict(f)
            docs = evidence.get(q, [])
            stage = estimate_stage(docs, f) if docs else _stage_from_features(f)
            trend = estimate_trend(f)
            preds = "; ".join(f"{x['ru']} = {x['value']} ({x['contribution']:+.2f})" for x in p.predictors[:5])
            w.writerow([r["name"], r["area"], q, f"{p.probability:.3f}",
                        "слабый сигнал" if p.label else "не слабый сигнал",
                        stage, STAGE_RU[stage], trend, TREND_RU[trend], stage + trend,
                        len(docs), preds])
    print(f"готово: {out}")


if __name__ == "__main__":
    main()
