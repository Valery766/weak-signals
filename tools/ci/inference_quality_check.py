"""Офлайн-переигровка вероятностей сохранённых выдач; не вызывает источники/LLM.

Это проверка обработки неполных данных, НЕ новый замер recall живого поиска.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ws.model import Stage1Model  # noqa: E402


def inspect_results(directory: Path) -> dict:
    model = Stage1Model.load(ROOT / "data/model/stage1.joblib")
    items = []
    for file in sorted(directory.glob("*.json")):
        payload = json.loads(file.read_text())
        result = payload.get("result") or payload
        for row in result.get("trends") or []:
            feats = row.get("features") or {}
            pred = model.predict(feats)
            old_x = [[float(feats.get(k, 0.0)) for k in model.names]]
            previous = float(model.pipeline.predict_proba(old_x)[0, 1])
            items.append({
                "file": file.name, "rank": row.get("rank"), "name_en": row.get("name_en"),
                "old_zero_fill_probability": round(previous, 6),
                "new_probability": round(pred.probability, 6) if pred.assessed else None,
                "assessed": pred.assessed, "data_quality": pred.data_quality,
            })
    return {
        "purpose": "офлайн-проверка обработки неполных данных; не метрика живого поиска",
        "model_fingerprint": model.fingerprint(), "rows": len(items),
        "unassessed": sum(not r["assessed"] for r in items),
        "partial": sum(r["data_quality"]["status"] == "partial" for r in items),
        "network_calls": 0, "items": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error("нет каталога сохранённых выдач")
    report = inspect_results(args.results_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
