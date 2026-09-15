"""LLM-слой этапа 2: разбор запроса, извлечение технологий, русские карточки.

Модель — YandexGPT Pro через Yandex AI Studio (в разрешённом списке ТЗ).
Принципы, продиктованные ТЗ:
  * модель ничего не «вспоминает»: технологии извлекаются только из
    найденных документов, карточки пишутся только по ним;
  * каждый вызов логируется (модель, версия, токены, время) — ТЗ требует
    раскрывать выбор модели в каждом ответе;
  * ответы строго JSON, температура 0, повтор при сбое разбора.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

import httpx

log = logging.getLogger(__name__)

ENDPOINT = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

AREAS = ["Edge", "Защита ИИ", "Индустриальный ИИ", "Инфраструктура ИИ", "Роботы", "Финтех"]


@dataclass
class CallLog:
    step: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: int


@dataclass
class LLM:
    api_key: str = field(default_factory=lambda: os.getenv("YC_API_KEY", ""))
    folder: str = field(default_factory=lambda: os.getenv("YC_FOLDER_ID", ""))
    model: str = field(default_factory=lambda: os.getenv("YC_MODEL", "yandexgpt"))
    calls: list[CallLog] = field(default_factory=list)
    model_version: str = ""

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.folder)

    @property
    def model_name(self) -> str:
        """Человекочитаемое имя для интерфейса и лога."""
        base = {"yandexgpt": "YandexGPT Pro", "yandexgpt-lite": "YandexGPT Lite"}.get(self.model, self.model)
        return f"{base} {self.model_version}".strip()

    # --- низкий уровень ----------------------------------------------------
    def complete(self, step: str, system: str, user: str, max_tokens: int = 3000,
                 temperature: float = 0.0) -> str:
        payload = {
            "modelUri": f"gpt://{self.folder}/{self.model}/latest",
            "completionOptions": {"temperature": temperature, "maxTokens": max_tokens},
            "messages": [{"role": "system", "text": system}, {"role": "user", "text": user}],
        }
        t0 = time.time()
        last = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=120) as c:
                    r = c.post(ENDPOINT, json=payload,
                               headers={"Authorization": f"Api-Key {self.api_key}"})
                r.raise_for_status()
                res = r.json()["result"]
                usage = res.get("usage", {})
                self.model_version = res.get("modelVersion", self.model_version)
                self.calls.append(CallLog(
                    step=step, model=self.model_name,
                    tokens_in=int(usage.get("inputTextTokens", 0)),
                    tokens_out=int(usage.get("completionTokens", 0)),
                    latency_ms=int((time.time() - t0) * 1000)))
                return res["alternatives"][0]["message"]["text"]
            except Exception as e:  # сеть, 429, 5xx
                last = e
                log.warning("LLM «%s», попытка %d: %s", step, attempt + 1, e)
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM недоступна на шаге «{step}»: {last}")

    def complete_json(self, step: str, system: str, user: str, max_tokens: int = 3000):
        text = self.complete(step, system, user, max_tokens)
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if not m:
            raise ValueError(f"LLM не вернула JSON на шаге «{step}»: {text[:200]}")
        cleaned = m.group(0).replace(" ", " ")
        return json.loads(cleaned)

    # --- 1. разбор запроса --------------------------------------------------
    PARSE_SYSTEM = """Ты аналитик технологического скаутинга. Пользователь вводит
свободный запрос на русском о технологическом направлении. Преобразуй его
в параметры поиска по англоязычным открытым источникам.

Верни ТОЛЬКО JSON:
{"area": одна из [%s] или "другое",
 "topic_ru": короткое русское название направления,
 "topic_en": английский тег направления из 1–2 слов, как в новостях
   ("fintech", "edge AI", "industrial robotics", "AI security"),
 "terms_en": 10–14 английских поисковых фраз (2–4 слова) — конкретные
   подобласти и классы решений внутри направления, где в 2025–2026 годах
   появляются новые стартапы, препринты, репозитории и патенты; чем уже
   и свежее формулировка, тем лучше ("agentic payments", "stablecoin
   settlement rails", "on-device fraud models"); избегай зрелых массовых тем
   и общих слов вроде "technology", "innovation", "digital payments"}""" % ", ".join(f'"{a}"' for a in AREAS)

    def parse_query(self, text: str) -> dict:
        data = self.complete_json("разбор запроса", self.PARSE_SYSTEM, text, max_tokens=800)
        data.setdefault("terms_en", [])
        data["terms_en"] = [str(t).strip() for t in data["terms_en"] if str(t).strip()][:14]
        if data.get("area") not in AREAS:
            data["area"] = "другое"
        return data

    # --- 2. извлечение технологий из документов -----------------------------
    EXTRACT_SYSTEM = """Ты аналитик технологического скаутинга: ищешь слабые
сигналы — технологии и классы решений, которые только зарождаются. Тебе дают
пронумерованный список документов (новости о стартапах и раундах, описания
компаний, репозитории, препринты, патенты) по направлению «{topic}».
Выпиши из них названия КОНКРЕТНЫХ технологий или классов решений, которые
в документах предстают новыми, экспериментальными или только выходящими
на рынок.

Правила:
- если документ — новость о стартапе, раунде, запуске или описание компании,
  назови класс технологии или решения, которое эта компания создаёт (по
  описанию в документе), а не саму компанию: "Ramp raises $750M for AI
  spend management" → "AI-native spend management";
- технология или класс решений, а не компания, бренд, отрасль, общее понятие
  и не само направление поиска («fintech», «neobanks», «blockchain» — не
  ответ); название — так, как его называют в отрасли, 2–5 слов по-английски
  ("optical circuit switching", "agentic payment protocols");
- узкие названия из заголовков научных статей и имена конкретных систем
  («ForensicNet», «hybrid CNN with angular margin supervision») не выписывай —
  обобщай до класса решений, если он виден в документах, иначе пропускай;
- только то, что реально упомянуто в документах; ничего не добавляй из памяти;
- только технологии, относящиеся к направлению «{topic}»; посторонние
  (даже если они интересные) не выписывай;
- одинаковые технологии под разными названиями объединяй;
- для каждой укажи номера документов, где она упомянута (не менее одного),
  1–3 альтернативных английских формулировки для поиска (синонимы, как
  это называют в прессе) и названия компаний или проектов из документов,
  которые её делают (если есть).

Верни ТОЛЬКО JSON-массив:
[{{"name_en": "...", "name_ru": "русское название", "docs": [номера],
  "aliases": ["...", "..."], "companies": ["..."]}}, ...]"""

    def extract_technologies(self, topic: str, docs: list[dict], batch: int = 20,
                             workers: int = 4) -> list[dict]:
        """docs: [{title, snippet}] — возвращает [{name_en, name_ru, docs:[индексы]}].

        Пакеты независимы, поэтому уходят в модель параллельно: десять пакетов
        по восемь секунд превращаются в двадцать секунд вместо восьмидесяти.
        """
        found: dict[str, dict] = {}
        starts = list(range(0, len(docs), batch))

        def one(start: int):
            chunk = docs[start:start + batch]
            lines = []
            for i, d in enumerate(chunk, start + 1):
                snippet = (d.get("snippet") or "")[:700].replace("\n", " ")
                kind = d.get("source_type") or ""
                lines.append(f"{i}. [{kind}] {d.get('title', '')[:200]}\n   {snippet}")
            try:
                return self.complete_json("извлечение технологий",
                                          self.EXTRACT_SYSTEM.format(topic=topic),
                                          "\n".join(lines), max_tokens=3000)
            except Exception as e:
                log.warning("извлечение технологий, пакет %d: %s", start // batch + 1, e)
                return []

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(one, starts))
        for arr in results:
            for item in arr if isinstance(arr, list) else []:
                if not isinstance(item, dict) or not item.get("name_en"):
                    continue
                # «co-packaged optics» и «co packaged optics» — одна технология.
                key = re.sub(r"[\s\-–_/]+", " ", str(item["name_en"]).strip().lower()).strip()
                idx = [int(n) - 1 for n in item.get("docs", []) if str(n).isdigit()]
                idx = [i for i in idx if 0 <= i < len(docs)]
                cur = found.setdefault(key, {"name_en": key, "name_ru": str(item.get("name_ru", "")).strip(),
                                             "docs": [], "aliases": [], "companies": []})
                cur["docs"] = sorted(set(cur["docs"]) | set(idx))
                if not cur["name_ru"] and item.get("name_ru"):
                    cur["name_ru"] = str(item["name_ru"]).strip()
                for fld in ("aliases", "companies"):
                    vals = [str(v).strip() for v in (item.get(fld) or []) if str(v).strip()]
                    cur[fld] = list(dict.fromkeys(cur[fld] + vals))[:4]
        return list(found.values())

    # --- 3. русская карточка ------------------------------------------------
    CARD_SYSTEM = """Ты аналитик Департамента аналитики и внедрения технологий
банка. Напиши карточку слабого технологического сигнала на русском языке
СТРОГО по приведённым документам: ничего не добавляй из собственных знаний,
каждое утверждение опирается на документ, ссылайся на документы номерами
в квадратных скобках, например [2].

Верни ТОЛЬКО JSON:
{"description": 2–3 предложения — что это за технология и что в ней нового,
 "advantage": 1–2 предложения — потенциальное преимущество для бизнеса/банка,
 "case": 1–2 предложения — конкретный кейс, компания или проект из документов,
 "explanation": 1–2 предложения — почему это именно слабый сигнал (стадия, кто обсуждает, динамика),
 "sources_ru": [для каждого документа краткое русское резюме в одном предложении, в порядке номеров]}"""

    def write_card(self, name_en: str, name_ru: str, docs: list[dict], facts: str) -> dict:
        """docs: [{title, snippet, source_name, published, language}]; facts — числовые факты о динамике."""
        lines = []
        for i, d in enumerate(docs, 1):
            lines.append(f"[{i}] {d.get('source_name', '')}, {d.get('published') or 'дата неизвестна'}, "
                         f"язык {d.get('language', '?')}: {d.get('title', '')[:200]}\n"
                         f"    {(d.get('snippet') or '')[:500]}")
        user = (f"Технология: {name_en} ({name_ru})\n"
                f"Факты о динамике по источникам: {facts}\n\nДокументы:\n" + "\n".join(lines))
        data = self.complete_json("карточка", self.CARD_SYSTEM, user, max_tokens=1500)
        for k in ("description", "advantage", "case", "explanation"):
            data[k] = str(data.get(k, "")).strip()
        srcs = data.get("sources_ru") or []
        data["sources_ru"] = [str(s) for s in srcs][:len(docs)]
        return data

    # --- 4. перевод названий пачкой ---------------------------------------
    NAME_SYSTEM = """Переведи названия технологий на русский так, как их называют
в отраслевой аналитике (короткий термин, без пояснений). Верни ТОЛЬКО JSON:
[{"en": "...", "ru": "..."}, ...] в том же порядке."""

    def translate_names(self, names: list[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for start in range(0, len(names), 40):
            chunk = names[start:start + 40]
            try:
                arr = self.complete_json("перевод названий", self.NAME_SYSTEM,
                                         json.dumps(chunk, ensure_ascii=False), max_tokens=2000)
                for item in arr if isinstance(arr, list) else []:
                    if isinstance(item, dict) and item.get("en"):
                        out[str(item["en"]).strip().lower()] = str(item.get("ru", "")).strip()
            except Exception as e:
                log.warning("перевод названий: %s", e)
        return {n: out.get(n.lower(), "") for n in names}
