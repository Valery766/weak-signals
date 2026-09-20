"""LLM-классификатор кандидатов: технология или нет.

Зачем. Лексические фильтры (морфология, стоп-слова, заголовки, специфичность,
Википедия) снимают по одному классу мусора каждый, но не отличают название
технологии от грамотного оборота: «prompt engineering» и «educational practices»
для них одинаковы. Модель отличает.

Заодно это закрывает требование ТЗ «ИТ-сервис на базе ML»: классификация
кандидатов — не декорация, а шаг пайплайна, без которого выдача негодная.

Модель — любая из каталога Yandex AI Studio (грант): пакет по 25 терминов,
ответ строгим JSON. Транспортов у каталога два — старый
`foundationModels/v1/completion` (только семейство YandexGPT) и
OpenAI-совместимый `/v1/chat/completions` (Qwen и остальной каталог), —
и этот шаг ходит по обоим. Раньше он умел только старый, и из-за этого
базовая модель сервиса была принудительно заперта на YandexGPT даже тогда,
когда на классификации выигрывала другая. Выбор транспорта, форма тела
запроса и разбор ответа берутся из `ws.llm`: правило живёт в одном месте,
и шаг классификации не расходится с остальными шагами этапа 2.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import httpx

from .llm import (ENDPOINT, ENDPOINT_OPENAI, MODELS, TRANSPORT_YANDEX, model_id,
                  read_answer, transport_of)

__all__ = ["Classifier", "ENDPOINT", "ENDPOINT_OPENAI", "MAX_TOKENS", "TIMEOUT_S",
           "TECH", "METHOD", "FIELD", "GENERIC", "OFFTOPIC"]

# Категории. В выдачу пускаем только TECH.
TECH = "технология"
METHOD = "метод_исследования"
FIELD = "область_применения"
GENERIC = "общее_понятие"
OFFTOPIC = "не_по_направлению"

SYSTEM = """Ты эксперт по технологическому скаутингу. Тебе дают список терминов,
извлечённых из документов по направлению «{area}».

ОПИСАНИЕ НАПРАВЛЕНИЯ (по нему решается вопрос «по направлению или нет»):
- английский тег направления: {area}
- русское название направления: {topic_ru}
- подобласти и классы решений, которые в это направление входят:
{terms}

Для каждого термина определи категорию:
- "технология" — название конкретной технологии, метода её реализации, класса
  технических решений или инструмента, И ПРИ ЭТОМ относящееся к направлению.
  Примеры: federated learning, digital twin, perovskite solar cell,
  retrieval augmented generation, CRISPR, solid-state battery.
- "метод_исследования" — научный метод или дизайн исследования, не технология.
  Примеры: quasi-experimental, systematic review, meta-analysis, cohort study.
- "область_применения" — отрасль, сфера или предметная область, а не технология.
  Примеры: precision agriculture, healthcare, financial institutions, education.
- "общее_понятие" — общее слово, обрывок фразы или абстракция.
  Примеры: teaching practices, student learning, in-service, low-resource, human agency.
- "не_по_направлению" — это технология, но её задача из другой отрасли:
  она не относится ни к одной из перечисленных выше подобластей и не решает
  задач направления «{topic_ru}». Проверяй буквально по списку подобластей,
  а не по общему ощущению «тоже про ИИ» или «тоже про железо»: соседство
  технологий в новостной ленте не делает их одним направлением.
  Примеры: «drone swarm defence» и «humanoid robot platform» в запросе про
  индустриальный ИИ (это оборона и сервисная робототехника, а не производство);
  «space solar arrays» в запросе про финтех; «protein folding» в запросе
  про периферийные вычисления.
  Если сомневаешься, относится термин к направлению или нет, — ставь
  "не_по_направлению": лишний кандидат в выдаче дороже пропущенного.

Отвечай ТОЛЬКО JSON-массивом без пояснений, в том же порядке, что и вход:
[{{"t":"термин","c":"категория"}}, ...]"""


# Потолок ответа: 25 терминов в формате {"t":…,"c":…} — это около 600 токенов,
# двух тысяч хватает с запасом любой модели каталога.
MAX_TOKENS = 2000
# Таймаут одного пакета. Переменная общая с остальным LLM-слоем, а умолчание
# своё и меньше: пакет классификации короче карточки (замер 20.09 — 1,2 с у
# Qwen3.6-35B, 2,3 с у YandexGPT 5.1, 9,6 с у Qwen3 235B), а отказ этого шага
# не фатален, поэтому ждать его три минуты незачем.
TIMEOUT_S = float(os.getenv("WS_LLM_TIMEOUT_S") or 90)


class Classifier:
    """Пакетная классификация кандидатов моделью каталога Yandex AI Studio.

    `model` — идентификатор модели любого транспорта (`yandexgpt-5.1`,
    `qwen3.6-35b-a3b`, `openai:<модель>`): нужный эндпоинт и форма тела
    запроса выбираются по нему сами.
    """

    def __init__(self, api_key: str | None = None, folder: str | None = None,
                 model: str = "yandexgpt", batch: int = 25,
                 timeout: float | None = None):
        self.api_key = api_key or os.getenv("YC_API_KEY") or ""
        self.folder = folder or os.getenv("YC_FOLDER_ID") or ""
        self.model = model
        self.batch = batch
        self.timeout = TIMEOUT_S if timeout is None else float(timeout)
        self.calls = 0
        self.tokens = 0
        # Версия модели, как её сообщил сервис (старый транспорт её отдаёт,
        # OpenAI-совместимый — нет): нужна для `model_log`.
        self.version = ""
        # Пакеты, на которых модель не ответила: по ним видно, что фильтр
        # деградировал, а не что все кандидаты оказались технологиями.
        self.failed_batches = 0

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.folder)

    def _system(self, area: str, topic_ru: str = "", search_terms: list[str] | None = None) -> str:
        """Промпт с описанием направления: без него «не_по_направлению» почти не срабатывает."""
        lines = "\n".join(f"  - {t}" for t in (search_terms or [])[:20]) or "  - (не заданы)"
        return SYSTEM.format(area=area, topic_ru=topic_ru or area, terms=lines)

    def _payload(self, system: str, terms: list[str]) -> tuple[str, dict]:
        """(эндпоинт, тело запроса) для транспорта выбранной модели.

        Транспорты различаются всем: именем поля модели, формой сообщений,
        именем лимита токенов. Qwen вдобавок по умолчанию рассуждает и
        оставляет `content` пустым — рассуждения выключаем, иначе пакет
        вернулся бы пустым и кандидаты ушли бы в выдачу неотфильтрованными.
        """
        mid = model_id(self.model)
        uri = f"gpt://{self.folder}/{mid}/latest"
        user = json.dumps(terms, ensure_ascii=False)
        if transport_of(self.model) == TRANSPORT_YANDEX:
            return ENDPOINT, {
                "modelUri": uri,
                "completionOptions": {"temperature": 0, "maxTokens": MAX_TOKENS},
                "messages": [
                    {"role": "system", "text": system},
                    {"role": "user", "text": user},
                ],
            }
        body: dict = {
            "model": uri,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "stream": False,
        }
        if MODELS.get(mid.lower(), {}).get("no_thinking") or mid.lower().startswith("qwen"):
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return ENDPOINT_OPENAI, body

    def _ask(self, system: str, terms: list[str], client: httpx.Client) -> dict[str, str]:
        url, payload = self._payload(system, terms)
        r = client.post(url, json=payload, timeout=self.timeout,
                        headers={"Authorization": f"Api-Key {self.api_key}"})
        self.calls += 1
        r.raise_for_status()
        # Разбор ответа (включая снятие блока рассуждений Qwen) — общий с `ws.llm`.
        text, tokens_in, tokens_out, version = read_answer(transport_of(self.model), r.json())
        self.tokens += tokens_in + tokens_out
        if version:
            self.version = version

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
                 progress=None, topic_ru: str = "", search_terms: list[str] | None = None) -> dict[str, str]:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache: dict[str, str] = {}
        if cache_file.exists():
            try:
                cache = json.loads(cache_file.read_text())
            except Exception:
                cache = {}

        system = self._system(area, topic_ru, search_terms)
        # В ключ кэша входят отпечаток промпта и модель. Промпт — иначе после
        # правки описания направления вернулись бы старые вердикты, снятые по
        # старому тексту. Модель — иначе после её смены на этом шаге вернулись
        # бы вердикты другой модели, и замер моделей сравнивал бы кэш сам
        # с собой. Ключи прежнего формата (модель не указана) после этой
        # правки не читаются: вердикты пересчитываются один раз.
        stamp = hashlib.sha1(system.encode("utf-8")).hexdigest()[:8]
        mid = model_id(self.model).lower()
        ckey = lambda t: f"{area}|{stamp}|{mid}|{t}"  # noqa: E731
        todo = [t for t in terms if ckey(t) not in cache]

        if todo and self.available:
            with httpx.Client() as c:
                for i in range(0, len(todo), self.batch):
                    chunk = todo[i:i + self.batch]
                    try:
                        got = self._ask(system, chunk, c)
                    except Exception as exc:
                        if progress:
                            progress(f"    классификатор: ошибка пакета — {exc}")
                        got = {}
                    if got:
                        for t in chunk:
                            cache[ckey(t)] = got.get(t.lower(), "")
                    else:
                        # Отказ пакета (429, таймаут, нечитаемый ответ) — не
                        # данные: в кэш он не идёт, иначе один сбой навсегда
                        # оставил бы эти кандидаты без фильтра. Запрос при этом
                        # не падает — деградация прежняя: пустой вердикт,
                        # кандидат едет дальше и попадёт под остальные правила.
                        self.failed_batches += 1
                    if progress:
                        progress(f"    классификация: {min(i + self.batch, len(todo))}/{len(todo)}")
            cache_file.write_text(json.dumps(cache, ensure_ascii=False))

        return {t: cache.get(ckey(t), "") for t in terms}
