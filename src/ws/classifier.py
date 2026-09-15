"""LLM-классификатор кандидатов: технология или нет.

Зачем. Лексические фильтры (морфология, стоп-слова, заголовки, специфичность,
Википедия) снимают по одному классу мусора каждый, но не отличают название
технологии от грамотного оборота: «prompt engineering» и «educational practices»
для них одинаковы. Модель отличает.

Заодно это закрывает требование ТЗ «ИТ-сервис на базе ML»: классификация
кандидатов — не декорация, а шаг пайплайна, без которого выдача негодная.

Модель: Yandex AI Studio (грант). Пакет по 25 терминов, ответ строгим JSON.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx

ENDPOINT = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

# Категории. В выдачу пускаем только TECH.
TECH = "технология"
METHOD = "метод_исследования"
FIELD = "область_применения"
GENERIC = "общее_понятие"
OFFTOPIC = "не_по_направлению"

SYSTEM = """Ты эксперт по технологическому скаутингу. Тебе дают список терминов,
извлечённых из научных статей по направлению «{area}».

Для каждого термина определи категорию:
- "технология" — название конкретной технологии, метода её реализации, класса
  технических решений или инструмента. Примеры: federated learning, digital twin,
  perovskite solar cell, retrieval augmented generation, CRISPR, solid-state battery.
- "метод_исследования" — научный метод или дизайн исследования, не технология.
  Примеры: quasi-experimental, systematic review, meta-analysis, cohort study.
- "область_применения" — отрасль, сфера или предметная область, а не технология.
  Примеры: precision agriculture, healthcare, financial institutions, education.
- "общее_понятие" — общее слово, обрывок фразы или абстракция.
  Примеры: teaching practices, student learning, in-service, low-resource, human agency.
- "не_по_направлению" — это технология, но она не относится к направлению
  «{area}» (например, space solar arrays в запросе про индустриальный ИИ).

Отвечай ТОЛЬКО JSON-массивом без пояснений, в том же порядке, что и вход:
[{{"t":"термин","c":"категория"}}, ...]"""


class Classifier:
    def __init__(self, api_key: str | None = None, folder: str | None = None,
                 model: str = "yandexgpt", batch: int = 25):
        self.api_key = api_key or os.getenv("YC_API_KEY") or ""
        self.folder = folder or os.getenv("YC_FOLDER_ID") or ""
        self.model = model
        self.batch = batch
        self.calls = 0
        self.tokens = 0

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.folder)

    def _ask(self, area: str, terms: list[str], client: httpx.Client) -> dict[str, str]:
        payload = {
            "modelUri": f"gpt://{self.folder}/{self.model}/latest",
            "completionOptions": {"temperature": 0, "maxTokens": 2000},
            "messages": [
                {"role": "system", "text": SYSTEM.format(area=area)},
                {"role": "user", "text": json.dumps(terms, ensure_ascii=False)},
            ],
        }
        r = client.post(ENDPOINT, json=payload, timeout=90,
                        headers={"Authorization": f"Api-Key {self.api_key}"})
        self.calls += 1
        r.raise_for_status()
        data = r.json()["result"]
        self.tokens += int(data.get("usage", {}).get("totalTokens", 0))
        text = data["alternatives"][0]["message"]["text"]

        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            return {}
        try:
            arr = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}
        out = {}
        for item in arr:
            if isinstance(item, dict) and "t" in item and "c" in item:
                out[str(item["t"]).strip().lower()] = str(item["c"]).strip()
        return out

    def classify(self, area: str, terms: list[str], cache_file: Path,
                 progress=None) -> dict[str, str]:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache: dict[str, str] = {}
        if cache_file.exists():
            try:
                cache = json.loads(cache_file.read_text())
            except Exception:
                cache = {}

        ckey = lambda t: f"{area}||{t}"  # noqa: E731
        todo = [t for t in terms if ckey(t) not in cache]

        if todo and self.available:
            with httpx.Client() as c:
                for i in range(0, len(todo), self.batch):
                    chunk = todo[i:i + self.batch]
                    try:
                        got = self._ask(area, chunk, c)
                    except Exception as exc:
                        if progress:
                            progress(f"    классификатор: ошибка пакета — {exc}")
                        got = {}
                    for t in chunk:
                        cache[ckey(t)] = got.get(t.lower(), "")
                    if progress:
                        progress(f"    классификация: {min(i + self.batch, len(todo))}/{len(todo)}")
            cache_file.write_text(json.dumps(cache, ensure_ascii=False))

        return {t: cache.get(ckey(t), "") for t in terms}
