"""Поисковые фразы для сигналов базы знаний методологов (`ws.knowledge`).

    .venv/bin/python scripts/build_kb_search_terms.py [--only pos-015 pos-068] [--force]

Короткий термин датасета (`query_en`, по нему посчитаны признаки модели) — не
то, как о технологии пишет пресса: «tokenized mmf» в новостях — «tokenized
money market funds», «onchain scoring» — «on-chain credit scoring», «kya agent
verification» — «know your agent». Прямой поиск подтверждений по одному такому
термину находил 0–1 документ у восьми сигналов финтеха из семнадцати (прогон
21.09.2026), и сигналы уходили в исключённые как неподтверждённые.

Скрипт один раз просит языковую модель написать, как о каждом сигнале пишут
в новостях — по-английски и по-русски, — и кладёт фразы в поставку:
`data/dataset/kb_search_terms.json`. Файл лежит в репозитории и воспроизводится
этим скриптом; при повторном запуске готовые строки не пересчитываются
(`--force` — пересчитать). По этим фразам конвейер ищет подтверждения сигнала
в открытых источниках в реальном времени (`stage2.search_evidence`); сами фразы
подтверждением не являются и в выдачу не попадают.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from ws import knowledge  # noqa: E402
from ws.llm import LLM  # noqa: E402

OUT = ROOT / "data" / "dataset" / "kb_search_terms.json"

SYSTEM = """Ты редактор технологических новостей. Тебе дают описание зарождающейся
технологии из реестра аналитиков. Напиши, какими КОРОТКИМИ фразами о ней
пишут в новостях, пресс-релизах и отраслевых изданиях, — так, чтобы по этим
фразам её можно было найти поиском по заголовкам.

Правила:
- "en": 4 фразы по-английски, по 2–4 слова, в нижнем регистре, без названий
  компаний, без кавычек; разные формулировки одного и того же (полная форма
  аббревиатуры, синоним, дефисное/слитное написание, более общее название
  класса, если сама технология названа очень узко);
- "ru": 2 фразы по-русски, по 2–4 слова, как пишут CNews, Хабр, РБК;
- не повторяй исходный термин слово в слово;
- ответ — только JSON вида {"en": [...], "ru": [...]}, без пояснений."""


def ask(llm: LLM, signal: dict) -> dict:
    user = (f"Название по-русски: {signal.get('name')}\n"
            f"Название по-английски: {signal.get('name_en')}\n"
            f"Исходный термин: {signal.get('query_en')}\n"
            f"Почему это слабый сигнал: {signal.get('why')}\n"
            f"Компании: {', '.join(knowledge.company_names(signal.get('companies')))}")
    got = llm.complete_json("поисковые термины базы знаний", SYSTEM, user, max_tokens=400)
    if not isinstance(got, dict):
        raise ValueError("ответ не объект")
    en = [str(x).strip().lower() for x in (got.get("en") or []) if str(x).strip()]
    ru = [str(x).strip() for x in (got.get("ru") or []) if str(x).strip()]
    en = [x for x in dict.fromkeys(en) if 2 <= len(x.split()) <= 6][:4]
    ru = [x for x in dict.fromkeys(ru) if 1 <= len(x.split()) <= 6][:2]
    if not en:
        raise ValueError(f"нет английских фраз: {got}")
    return {"en": en, "ru": ru}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="только эти id сигналов")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    llm = LLM()
    if not llm.available:
        raise SystemExit("нет ключа Yandex AI Studio в .env (YC_API_KEY, YC_FOLDER_ID)")
    data: dict[str, dict] = {}
    if OUT.exists():
        data = json.loads(OUT.read_text(encoding="utf-8"))
    signals = [s for s in knowledge.signals() if not args.only or s["id"] in args.only]
    done = failed = 0
    for s in signals:
        if s["id"] in data and not args.force:
            continue
        try:
            data[s["id"]] = ask(llm, s)
            done += 1
            print(f"{s['id']} {s.get('query_en')!r}: {data[s['id']]['en']} | {data[s['id']]['ru']}")
        except Exception as exc:  # noqa: BLE001 — одна строка не должна ронять остальные
            failed += 1
            print(f"{s['id']}: не получилось — {exc}", file=sys.stderr)
        OUT.write_text(json.dumps(dict(sorted(data.items())), ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8")
    print(f"готово: новых {done}, не получилось {failed}, всего в файле {len(data)} → {OUT}")


if __name__ == "__main__":
    main()
