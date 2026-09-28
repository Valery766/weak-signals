"""Save completed, live-only stand jobs for a reproducible semantic comparison.

Usage: python tools/overlap/fetch_stand.py --out /path/to/results Финтех=2008eee4e7be
The output is accepted by ``tools/overlap/judge.py``. This command never
starts a search and refuses to save a result seeded from the organizer data.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import requests

from measure import QUERIES

HOST = "https://signals.digital-projects.tech"
JOB_ID = re.compile(r"[0-9a-f]{12}\Z")


def fetch(area: str, job_id: str) -> dict:
    if area not in QUERIES or not JOB_ID.fullmatch(job_id):
        raise ValueError(f"ожидается одна из шести тем и 12-символьный job_id: {area}={job_id}")
    response = requests.get(f"{HOST}/api/job/{job_id}", timeout=30)
    response.raise_for_status()
    job = response.json()
    if job.get("status") != "done" or not isinstance(job.get("result"), dict):
        raise ValueError(f"{area}: задание {job_id} ещё не завершено ({job.get('status')})")
    result = job["result"]
    kb = (result.get("stats") or {}).get("knowledge_base") or {}
    if kb.get("enabled") is not False:
        raise ValueError(f"{area}: сверка с датасетом не выключена; это не замер живого поиска")
    if job.get("query") != QUERIES[area]:
        raise ValueError(f"{area}: формулировка задания отличается от протокола шести тем")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("jobs", nargs="+", help="Тема=job_id")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for pair in args.jobs:
        area, sep, job_id = pair.partition("=")
        if not sep:
            parser.error(f"нет знака '=': {pair}")
        result = fetch(area, job_id)
        target = args.out / f"{area}.json"
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{area}: {len(result.get('trends') or [])} позиций, {target}")


if __name__ == "__main__":
    main()
