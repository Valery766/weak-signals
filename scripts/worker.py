"""Фоновый воркер: раз в час обновляет новостные ленты в хранилище.

Отдельный контейнер `worker` в docker-compose — парсинг отделён от инференса
и интерфейса, как требует ТЗ. Локально: .venv/bin/python scripts/worker.py --once
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from ws.sources.feeds import FEEDS  # noqa: E402
from ws.sources.news import NewsStore, fetch_all  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("worker")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=3600)
    args = ap.parse_args()
    store = NewsStore()
    while True:
        t0 = time.time()
        try:
            res = fetch_all(FEEDS, store)
            log.info("ленты обновлены: новых записей %s, всего %s, %.0f с",
                     res.get("новых"), res.get("всего_в_базе"), time.time() - t0)
        except Exception as e:  # noqa: BLE001
            log.warning("обновление лент не удалось: %s", e)
        if args.once:
            break
        time.sleep(max(args.interval - (time.time() - t0), 60))


if __name__ == "__main__":
    main()
