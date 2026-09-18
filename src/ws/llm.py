"""LLM-слой этапа 2: разбор запроса, извлечение технологий, русские карточки.

Модели — из каталога Yandex AI Studio (все в разрешённом списке ТЗ), и у
каждого шага она своя: сравнение пяти конфигураций на наших документах
(docs/methodology.md, раздел 6) показало, что одна модель не выигрывает
на всех шагах сразу.

Принципы, продиктованные ТЗ:
  * модель ничего не «вспоминает»: технологии извлекаются только из
    найденных документов, карточки пишутся только по ним;
  * каждый вызов логируется (шаг, модель, версия, токены, время) — ТЗ
    требует раскрывать выбор модели в каждом ответе, поэтому в `model_log`
    видно, какая модель отвечала на каком шаге;
  * ответы строго JSON, температура 0, повтор при сбое, при упорном отказе
    модели — переход на запасную;
  * каждый ответ кладётся в дисковый кэш: живое демо обязано быть
    повторяемым (тот же запрос — тот же ТОП), а платный расход модели
    не должен расти от каждого повторного прогона.

Два транспорта. Старый эндпоинт Yandex AI Studio отдаёт только модели
семейства YandexGPT; Qwen на нём отвечает «Model is not available via gRPC
API. Please use HTTP OpenAI API instead». Поэтому здесь два транспорта:
`yandex` (foundationModels/v1/completion) и `openai`
(/v1/chat/completions, формат OpenAI). Транспорт выбирается по
идентификатору модели, его можно задать и явно префиксом: `openai:<модель>`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .sources.base import DATA, REPORT

log = logging.getLogger(__name__)

# Старый эндпоинт: только YandexGPT (и другие модели с gRPC-совместимым API).
ENDPOINT = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
# OpenAI-совместимый эндпоинт: через него доступны Qwen и остальной каталог.
ENDPOINT_OPENAI = "https://llm.api.cloud.yandex.net/v1/chat/completions"

TRANSPORT_YANDEX = "yandex"
TRANSPORT_OPENAI = "openai"

# Таймаут одного вызова. Qwen3 235B на карточке отвечает 20–40 секунд,
# поэтому прежних 120 секунд мало с запасом на повтор.
TIMEOUT_S = float(os.getenv("WS_LLM_TIMEOUT_S") or 180)
# Пауза между попытками (attempt+1 умножается на неё). Вынесена в модуль,
# чтобы тесты не ждали сеть по-настоящему.
RETRY_SLEEP_S = 2.0
RETRIES = 3

AREAS = ["Edge", "Защита ИИ", "Индустриальный ИИ", "Инфраструктура ИИ", "Роботы", "Финтех"]

# --- каталог моделей ------------------------------------------------------
# Зачем список. (1) В `model_log` и в интерфейс должно попадать читаемое имя,
# а не сырой идентификатор — ТЗ требует раскрывать выбор модели. (2) По
# идентификатору выбирается транспорт. (3) Qwen по умолчанию рассуждает и
# кладёт рассуждения в `reasoning_content`, оставляя `content` пустым, —
# для него передаётся `chat_template_kwargs: {"enable_thinking": false}`.
MODELS: dict[str, dict] = {
    "yandexgpt":           {"name": "YandexGPT Pro", "transport": TRANSPORT_YANDEX},
    "yandexgpt-5-pro":     {"name": "YandexGPT 5 Pro", "transport": TRANSPORT_YANDEX},
    "yandexgpt-lite":      {"name": "YandexGPT Lite", "transport": TRANSPORT_YANDEX},
    "yandexgpt-5-lite":    {"name": "YandexGPT 5 Lite", "transport": TRANSPORT_YANDEX},
    "yandexgpt-5.1":       {"name": "YandexGPT 5.1 Pro", "transport": TRANSPORT_YANDEX},
    "qwen3.6-35b-a3b":     {"name": "Qwen3.6-35B-A3B", "transport": TRANSPORT_OPENAI, "no_thinking": True},
    "qwen3-235b-a22b-fp8": {"name": "Qwen3 235B A22B FP8", "transport": TRANSPORT_OPENAI, "no_thinking": True},
    # Ниже — модели каталога вне списка ТЗ: по умолчанию не используются,
    # включаются только явной переменной окружения. Имена нужны, чтобы
    # в `model_log` не попал сырой идентификатор.
    "gpt-oss-120b":        {"name": "GPT-OSS 120B", "transport": TRANSPORT_OPENAI},
    "gpt-oss-20b":         {"name": "GPT-OSS 20B", "transport": TRANSPORT_OPENAI},
    "deepseek-v4-flash":   {"name": "DeepSeek V4 Flash", "transport": TRANSPORT_OPENAI},
}

# --- модели по шагам ------------------------------------------------------
# Роль шага, переменная окружения и модель по умолчанию. Умолчания —
# победители сравнения на наших данных (docs/methodology.md, раздел 6):
# извлечение — Qwen3.6-35B-A3B (2 % мусора против 28 % у YandexGPT 5 Pro),
# карточки — Qwen3 235B (единственная стабильно заполняет оценку по
# аналитическим отчётам). Разбор запроса и классификация оставлены на
# YandexGPT: они задают поисковые термины и отсев кандидатов, а YandexGPT
# при temperature=0 воспроизводима, Qwen — нет.
ROLE_PARSE = "разбор запроса"
ROLE_EXTRACT = "извлечение"
ROLE_CLASSIFY = "классификация"
ROLE_CARD = "карточка"
ROLES = (ROLE_PARSE, ROLE_EXTRACT, ROLE_CLASSIFY, ROLE_CARD)

ROLE_ENV = {
    ROLE_PARSE: "WS_LLM_MODEL_PARSE",
    ROLE_EXTRACT: "WS_LLM_MODEL_EXTRACT",
    ROLE_CLASSIFY: "WS_LLM_MODEL_CLASSIFY",
    ROLE_CARD: "WS_LLM_MODEL_CARD",
}
# Пустая строка — «как базовая модель» (см. base_model).
ROLE_DEFAULTS = {
    ROLE_PARSE: "yandexgpt-5.1",
    ROLE_EXTRACT: "qwen3.6-35b-a3b",
    ROLE_CLASSIFY: "",
    ROLE_CARD: "qwen3-235b-a22b-fp8",
}
# Базовая модель: шаг классификации (его забирает ws.classifier) и все шаги
# без своей роли — например перевод названий этапа 1.
BASE_DEFAULT = "yandexgpt-5.1"
# Запасная модель: на неё переходим, когда основная не ответила.
FALLBACK_DEFAULT = "yandexgpt-5.1"

# По каким началам строки шага определяется роль. Повторные вызовы
# («карточка (повтор)») попадают в ту же роль, что и основной.
_STEP_ROLES: tuple[tuple[str, str], ...] = (
    ("разбор запроса", ROLE_PARSE),
    ("извлечение", ROLE_EXTRACT),
    ("карточка", ROLE_CARD),
    ("классификация", ROLE_CLASSIFY),
    ("фильтр «технология или нет»", ROLE_CLASSIFY),
)


def _env(name: str) -> str:
    return (os.getenv(name) or "").strip()


def model_id(model: str) -> str:
    """Идентификатор модели без префикса транспорта: `openai:qwen…` → `qwen…`."""
    raw = (model or "").strip()
    prefix, sep, rest = raw.partition(":")
    if sep and prefix.lower() in (TRANSPORT_YANDEX, TRANSPORT_OPENAI):
        return rest.strip()
    return raw


def transport_of(model: str) -> str:
    """Транспорт модели: явный префикс, затем каталог, затем правило по имени."""
    raw = (model or "").strip()
    prefix, sep, _ = raw.partition(":")
    if sep and prefix.lower() in (TRANSPORT_YANDEX, TRANSPORT_OPENAI):
        return prefix.lower()
    mid = raw.lower()
    known = MODELS.get(mid)
    if known:
        return known["transport"]
    # Незнакомая модель: семейство YandexGPT живёт на старом эндпоинте,
    # всё остальное в каталоге — на OpenAI-совместимом.
    return TRANSPORT_YANDEX if mid.startswith(("yandexgpt", "llama")) else TRANSPORT_OPENAI


def display_name(model: str, version: str = "") -> str:
    """Человекочитаемое имя для `model_log` и интерфейса."""
    mid = model_id(model)
    base = MODELS.get(mid.lower(), {}).get("name", mid)
    return f"{base} {version}".strip()


def base_model() -> str:
    """Базовая модель: шаг классификации и шаги без своей роли.

    `WS_LLM_MODEL` — один рычаг на все шаги этапа 2 (например, вернуть всё
    на YandexGPT). `YC_MODEL` оставлен для совместимости со старыми `.env`.
    Классификатор (`ws.classifier`) умеет только старый транспорт, поэтому
    модель, доступную лишь по OpenAI-совместимому эндпоинту, сюда не пускаем:
    иначе каждый пакет классификации молча падал бы, а шум шёл бы в выдачу.
    """
    chosen = _env(ROLE_ENV[ROLE_CLASSIFY]) or _env("WS_LLM_MODEL") or _env("YC_MODEL") or BASE_DEFAULT
    if transport_of(chosen) != TRANSPORT_YANDEX:
        log.warning("модель «%s» доступна только по OpenAI-совместимому транспорту, а шаг "
                    "«классификация» его не поддерживает: беру «%s»", chosen, BASE_DEFAULT)
        return BASE_DEFAULT
    return chosen


def model_for_role(role: str, base: str) -> str:
    """Модель шага: точечная переменная → общая `WS_LLM_MODEL` → умолчание."""
    return _env(ROLE_ENV.get(role, "")) or _env("WS_LLM_MODEL") or ROLE_DEFAULTS.get(role) or base


def step_role(step: str) -> str:
    """Роль шага по его названию; пусто — у шага своей модели нет."""
    s = (step or "").strip().lower()
    for prefix, role in _STEP_ROLES:
        if s.startswith(prefix):
            return role
    return ""


# --- дисковый кэш ответов -------------------------------------------------
# Ключ — sha256 от (транспорт, модель, шаг, system, user, max_tokens,
# temperature): ответ зависит ровно от этих вещей. Модель и шаг в ключе
# обязательны — иначе после смены модели на одном шаге вернулись бы ответы
# другой модели. Один JSON-файл на ключ, срок жизни 30 суток. Отключается
# переменной окружения WS_LLM_CACHE=0.
CACHE_DIR: Path = DATA / "llm_cache"
CACHE_TTL_SECONDS = 30 * 24 * 3600


def cache_enabled() -> bool:
    return (os.getenv("WS_LLM_CACHE") or "1").strip().lower() not in ("0", "false", "no", "off")


def cache_key(model: str, step: str, system: str, user: str,
              max_tokens: int, temperature: float) -> str:
    raw = "\x00".join([f"{transport_of(model)}:{model_id(model)}", step or "", system, user,
                       str(int(max_tokens)), f"{float(temperature):.4f}"])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cache_read(key: str) -> dict | None:
    path = CACHE_DIR / f"{key}.json"
    try:
        if time.time() - path.stat().st_mtime > CACHE_TTL_SECONDS:
            return None
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("text"), str) else None


def cache_write(key: str, value: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Пишем через временный файл: карточки идут в шесть потоков, читатель
        # не должен наткнуться на половину JSON.
        tmp = CACHE_DIR / f"{key}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(CACHE_DIR / f"{key}.json")
    except OSError as e:
        log.warning("кэш LLM не записан: %s", e)


# --- разбор ответа --------------------------------------------------------
_THINK_RX = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN_RX = re.compile(r"<think>.*$", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Убирает блок рассуждений из ответа.

    Рассуждающие модели каталога отдают его либо отдельным полем
    `reasoning_content`, либо прямо в тексте тегами `<think>…</think>`.
    Незакрытый тег означает, что ответ обрезан по лимиту токенов, — тогда
    от полезной части всё равно ничего не осталось.
    """
    out = _THINK_RX.sub("", text or "")
    if "<think>" in out.lower():
        out = _THINK_OPEN_RX.sub("", out)
    return out.strip()


def read_answer(transport: str, data: dict) -> tuple[str, int, int, str]:
    """Ответ любого транспорта → (текст, токенов на входе, на выходе, версия)."""
    if transport == TRANSPORT_YANDEX:
        res = data["result"]
        usage = res.get("usage") or {}
        return (res["alternatives"][0]["message"]["text"],
                int(usage.get("inputTextTokens") or 0),
                int(usage.get("completionTokens") or 0),
                str(res.get("modelVersion") or ""))

    choices = data.get("choices") or []
    if not choices:
        raise ValueError("OpenAI-ответ без choices")
    msg = (choices[0] or {}).get("message") or {}
    text = strip_thinking(str(msg.get("content") or ""))
    if not text:
        if str(msg.get("reasoning_content") or "").strip():
            raise ValueError("модель вернула только рассуждения: ответ обрезан по лимиту "
                             "токенов либо не выключены рассуждения (chat_template_kwargs)")
        raise ValueError("OpenAI-ответ с пустым content")
    usage = data.get("usage") or {}
    # Версию этот эндпоинт не сообщает — в поле `model` он возвращает тот же
    # URI, что мы прислали, а в нём идентификатор каталога, которому в ответе
    # API не место.
    return (text,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            "")


# --- проверки текста карточки --------------------------------------------
# Зачем это здесь. ТЗ требует, чтобы карточка писалась только по найденным
# документам и у каждого утверждения была номерная ссылка. Разбор 52 карточек
# двух прогонов показал, что одним промптом это не держится: 14 объяснений из
# 26 шли без ссылки (11 из них — с «[по данным источников]» в КВАДРАТНЫХ
# скобках, что в интерфейсе неотличимо от ссылки на документ), 5 кейсов были
# пересказом документа без имени исполнителя, 11 объяснений называли динамику
# слабой при тренде «растёт», 4 карточки оставляли пустой оценку по
# аналитическим отчётам при наличии отчётов, а 2 заполняли её по новостному
# агрегатору. Поэтому ответ модели проверяется здесь же: сначала претензии
# (`card_problems`) уходят в ОДИН повторный запрос, затем `finalize_card`
# приводит карточку в честный вид и складывает оставшиеся сомнения в
# `card_warnings` — молча портить выдачу нельзя.

CARD_FIELDS = ("description", "advantage", "case", "explanation", "reports_assessment")
FIELD_RU = {
    "description": "описание",
    "advantage": "преимущество",
    "case": "кейс",
    "explanation": "почему слабый сигнал",
    "reports_assessment": "оценка в аналитических отчётах",
}
# Как в карточке разрешено ссылаться на строку фактов о динамике: словами и
# без квадратных скобок (строка фактов — не документ). Промпт просит ровно
# «по данным источников», но модель пишет и «согласно данным источников» —
# это та же опора, а не утверждение без источника.
FACTS_REF = "по данным источников"
FACTS_REF_RX = re.compile(r"данны\w*\s+источник\w*", re.I)

_BRACKET_RX = re.compile(r"\[([^\[\]]*)\]")
_ONLY_NUMS_RX = re.compile(r"[\d,;\s]+")
_REF_RX = re.compile(r"\[(\d+)\]")
_SENT_RX = re.compile(r"(?<=[.!?])\s+")

# Кейс без исполнителя: начинается с пересказа документа.
CASE_VAGUE_RX = re.compile(
    r"^\s*(в\s+(статье|документе|одной|публикации|источник\w*|отчёте|новости|материале)"
    r"|согласно\b|рассматривается|описывается|обсуждается|сообщается|упоминается|приводится)", re.I)
# Имя исполнителя: латинское название либо русское после слова-указателя.
PROPER_RX = re.compile(
    r"[A-Z][A-Za-z0-9&.\-]{2,}"
    r"|(?:Компания|Компании|Проект|Проекта|Университет|Университета|Лаборатория|Лаборатории"
    r"|Институт|Института|Консорциум|Консорциума|Стартап|Стартапа|Армия|Банк|Банка)\s+[А-ЯЁA-Z]")

# Шаблонные обороты, годные для любой технологии, и утечка формулировки
# промпта «для бизнеса/банка» прямо в текст карточки.
STOP_RX: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"повыс\w*\s+эффективност\w*|повышени\w*\s+эффективност\w*", re.I), "повысить эффективность"),
    (re.compile(r"сниз\w*\s+затрат\w*|снижени\w*\s+затрат\w*", re.I), "снизить затраты"),
    (re.compile(r"оптимиз\w*\s+процесс\w*", re.I), "оптимизировать процессы"),
    (re.compile(r"улучш\w*\s+качеств\w*\s+обслуживани\w*", re.I), "улучшить качество обслуживания"),
    (re.compile(r"открыва\w*\s+нов\w*\s+возможност\w*", re.I), "открывает новые возможности"),
    (re.compile(r"заключа\w*ся\s+в\s+возможност\w*", re.I), "заключается в возможности"),
    (re.compile(r"бизнес\w*\s*/\s*банк\w*", re.I), "бизнеса/банка"),
)
# Объяснение, которое называет динамику слабой.
FLAT_RX = re.compile(
    r"низк\w*\s+динамик|динамик\w*\s+(?:\S+\s+){0,2}низк|медленн\w*\s+рост|незначительн\w*\s+рост"
    r"|слаб\w*\s+рост|мало\s+упоминан|упоминан\w*\s+мало|не\s+явля\w*ся\s+взрывн"
    r"|(?:ограниченн|небольш|малое?)\w*\s+количество\s+упоминан", re.I)
# «Отчёты оценки не содержат, но…» — формально непустое поле, по сути пустое.
# Отдельная ветка «не оценивает»: отчёт, который эту технологию не оценивает,
# в поле «оценка в аналитических отчётах» не отчёт, а видимость оценки.
NO_REPORTS_RX = re.compile(
    r"не\s+оцен\w+|напрямую\s+не\s+"
    r"|(?:не\s+содерж\w*|отсутств\w+|не\s+дают|не\s+приводят|не\s+упомина\w+|нет)"
    r"[^.]{0,80}(?:оценк|аналитическ\w+\s+отчёт)", re.I)
# Банковский контекст в самих документах: без него польза «для банка» —
# ответ из знаний модели, а он запрещён ТЗ.
BANK_DOC_RX = re.compile(r"банк|bank|financial institution|lender|платёж|payment", re.I)
BANK_TEXT_RX = re.compile(r"банк", re.I)
# Рост за два года из строки фактов (`ws.stage2.facts_line`).
GROWTH_RX = re.compile(r"рост за 2 года\s*([+-]?\d+(?:[.,]\d+)?)")
TREND_WORDS = {1: "без заметного роста", 2: "растёт", 3: "растёт быстро"}


def normalize_refs(text: str, n: int, where: str = "") -> str:
    """Приводит ссылки к единому виду [2][5] и снимает поддельные скобки.

    Модель пишет ссылки как попало: `[1][2]`, `[1, 2, 3]`, `[1], [2]`, а строку
    фактов оформляет как `[по данным источников]` — визуально это ссылка на
    документ, которого нет. Числа вне диапазона 1..n выбрасываются (это ссылка
    в никуда) и попадают в лог: молча терять их нельзя, иначе регресс не
    заметить.
    """
    def fix(m: re.Match) -> str:
        inner = (m.group(1) or "").strip()
        if not inner:
            return ""
        if _ONLY_NUMS_RX.fullmatch(inner):
            good: list[int] = []
            bad: list[str] = []
            for x in re.findall(r"\d+", inner):
                (good.append(int(x)) if 1 <= int(x) <= n else bad.append(x))
            if bad:
                log.warning("карточка%s: ссылки вне диапазона 1–%d отброшены: %s",
                            f" «{where}»" if where else "", n, ", ".join(bad))
            return "".join(f"[{i}]" for i in dict.fromkeys(good))
        # В скобках не номер документа («[по данным источников]») — скобки
        # снимаем, текст оставляем: ссылкой это притворяться не должно.
        return inner

    out = _BRACKET_RX.sub(fix, text or "")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    return out.strip()


def has_ref(text: str) -> bool:
    """Есть ли у утверждения опора: номер документа или строка фактов."""
    t = text or ""
    return bool(_REF_RX.search(t)) or bool(FACTS_REF_RX.search(t))


def refs_in(text: str) -> list[int]:
    """Номера документов, на которые ссылается поле."""
    return [int(x) for x in _REF_RX.findall(text or "")]


def report_indexes(docs: list[dict]) -> list[int]:
    """Номера (с единицы) документов-аналитических отчётов."""
    return [i for i, d in enumerate(docs, 1) if (d.get("source_type") or "") == REPORT]


def docs_mention_bank(docs: list[dict]) -> bool:
    """Есть ли в документах банковский или платёжный контекст."""
    return any(BANK_DOC_RX.search(f"{d.get('title', '')} {d.get('snippet', '')}") for d in docs)


def trend_from_facts(facts: str) -> int:
    """Тренд по строке фактов: 1 — без роста, 2 — растёт, 3 — растёт быстро.

    Нужен, когда вердикт методики в карточку не передан: проверять объяснение
    всё равно есть чем — модели разрешено говорить о динамике только то, что
    написано в строке фактов.
    """
    vals = [float(v.replace(",", ".")) for v in GROWTH_RX.findall(facts or "")]
    if not vals:
        return 1
    top = max(vals)
    return 3 if top >= 1.5 else (2 if top > 0 else 1)


def _meaningful_rest(text: str, name: str) -> str:
    """Что останется от текста без шаблонных оборотов, названия и ссылок."""
    t = (text or "").lower()
    for rx, _ in STOP_RX:
        t = rx.sub(" ", t)
    for w in re.findall(r"[\w\-]{4,}", (name or "").lower()):
        t = t.replace(w, " ")
    t = _REF_RX.sub(" ", t)
    return re.sub(r"[^\w]+", "", t)


def clean_card(data, docs: list[dict], where: str = "") -> dict:
    """Ответ модели → карточка со строковыми полями и нормальными ссылками."""
    src = data if isinstance(data, dict) else {}
    out = dict(src)
    for k in CARD_FIELDS:
        out[k] = normalize_refs(str(src.get(k) or "").strip(), len(docs), where)
    out["sources_ru"] = [str(s).strip() for s in (src.get("sources_ru") or [])][:len(docs)]
    return out


def card_problems(data: dict, docs: list[dict], trend: int, name: str = "") -> list[str]:
    """Претензии к карточке на русском — их текст уходит в повторный запрос."""
    out: list[str] = []
    case = data.get("case", "")
    if case and CASE_VAGUE_RX.match(case):
        out.append("поле case пересказывает документ вместо кейса: назови исполнителя "
                   "(компанию, проект, лабораторию, университет) по имени и что именно он сделал, "
                   "либо верни пустую строку")
    elif case and not PROPER_RX.search(case):
        out.append("в поле case нет названия компании, проекта или организации: назови исполнителя "
                   "по имени либо верни пустую строку")

    for f in CARD_FIELDS:
        if data.get(f) and not has_ref(data[f]):
            out.append(f"поле {f} ({FIELD_RU[f]}) без ссылки на документ: поставь номер "
                       f"в квадратных скобках, например [2]")

    bad = sorted({label for f in ("description", "advantage", "case", "explanation")
                  for rx, label in STOP_RX if rx.search(data.get(f, ""))})
    if bad:
        out.append("шаблонные обороты, годные для любой технологии: "
                   + ", ".join(f"«{b}»" for b in bad)
                   + "; замени их конкретным эффектом из документа")

    adv = data.get("advantage", "")
    if adv and len(_meaningful_rest(adv, name)) < 25:
        out.append("поле advantage состоит из общих слов: напиши, что именно становится возможным, "
                   "быстрее или дешевле, с деталью или числом из документа")

    if trend >= 2 and FLAT_RX.search(data.get("explanation", "")):
        out.append(f"объяснение противоречит вердикту методики (тренд — «{TREND_WORDS[trend]}»): "
                   "не называй динамику низкой, медленной или незначительной")

    if BANK_TEXT_RX.search(adv) and not docs_mention_bank(docs):
        out.append("в поле advantage упомянут банк, но в документах нет банковского контекста: "
                   "напиши о пользе для той отрасли, которая описана в документах")

    rep = report_indexes(docs)
    if rep and not data.get("reports_assessment"):
        out.append("среди документов есть аналитические отчёты ("
                   + ", ".join(f"[{i}]" for i in rep)
                   + "): заполни reports_assessment по ним — издатель, год, суть оценки и номер; "
                     "если отчёт говорит о другой технологии, так и оставь поле пустым")
    return out


def finalize_card(data: dict, docs: list[dict], trend: int, name: str = "") -> dict:
    """Жёсткие правки и список `card_warnings` — что система сама считает неподтверждённым."""
    warn: list[str] = []
    rep = report_indexes(docs)

    # 1. Оценка по аналитическим отчётам заполняется только по отчётам.
    ra = data.get("reports_assessment", "")
    if ra and not rep:
        data["reports_assessment"] = ""
        warn.append("оценка в аналитических отчётах удалена: среди документов нет ни одного отчёта")
    elif ra and NO_REPORTS_RX.search(ra):
        data["reports_assessment"] = ""
        warn.append("оценка в аналитических отчётах удалена: отчёты эту технологию не оценивают")
    elif ra:
        cited = refs_in(ra)
        if cited and not set(cited) & set(rep):
            data["reports_assessment"] = ""
            warn.append("оценка в аналитических отчётах удалена: поле ссылалось на документы, "
                        "которые отчётами не являются")
    if rep and not data.get("reports_assessment"):
        warn.append("аналитические отчёты среди документов есть, но оценка по ним не заполнена")

    # 2. Кейс без названного исполнителя — честнее пустого поля с пересказом.
    case = data.get("case", "")
    if case and (CASE_VAGUE_RX.match(case) or not PROPER_RX.search(case)):
        data["case"] = ""
        warn.append("кейс без названного исполнителя — поле очищено")
    elif case:
        cited = [i for i in refs_in(case) if 1 <= i <= len(docs)]
        if cited and all(int(docs[i - 1].get("trust_level") or 4) >= 3 for i in cited):
            warn.append("кейс подтверждён только агрегаторами и пресс-релизами")

    # 3. Противоречие вердикту: вырезаем предложение, а не всю карточку.
    expl = data.get("explanation", "")
    if trend >= 2 and expl and FLAT_RX.search(expl):
        kept = [s for s in _SENT_RX.split(expl) if s.strip() and not FLAT_RX.search(s)]
        if kept:
            data["explanation"] = " ".join(kept).strip()
            warn.append("из объяснения убрано утверждение о слабой динамике: "
                        f"оно противоречит тренду «{TREND_WORDS[trend]}»")
        else:
            warn.append(f"объяснение противоречит тренду «{TREND_WORDS[trend]}»")

    # 4. Шаблонные обороты и «банк из воздуха» — не вырезаем, но помечаем.
    for rx, label in STOP_RX:
        if any(rx.search(data.get(f, "")) for f in CARD_FIELDS):
            warn.append(f"шаблонный оборот «{label}» остался в тексте")
    adv = data.get("advantage", "")
    if adv and BANK_TEXT_RX.search(adv) and not docs_mention_bank(docs):
        warn.append("выгода для банка не следует из документов")
    if adv and len(_meaningful_rest(adv, name)) < 25:
        warn.append("преимущество сформулировано общими словами")

    # 5. Ссылки проверяем последними: поля выше могли измениться.
    for f in CARD_FIELDS:
        if data.get(f) and not has_ref(data[f]):
            warn.append(f"{FIELD_RU[f]}: утверждение без ссылки на документ")

    data["card_warnings"] = warn
    return data


# Узкие поисковые фразы по шести областям датасета методологов.
# Зачем. LLM по свободному запросу выдаёт общие термины («digital payments»,
# «insurtech applications»), а слабые сигналы живут в узких формулировках,
# вокруг которых в 2025–2026 годах появляются стартапы и препринты. Эти
# списки — отраслевой минимум, который добавляется к терминам модели; сами
# кандидаты по-прежнему извлекаются только из найденных документов.
SEED_TERMS: dict[str, list[str]] = {
    "Edge": [
        "on-device inference runtime", "tinyML microcontroller inference",
        "edge model distillation", "confidential computing at the edge",
        "far edge micro data center", "edge native orchestration",
        "WebAssembly edge runtime", "5G network slicing for edge",
        "private 5G industrial edge", "edge inference accelerator chip",
        "sensor fusion at the edge", "satellite edge computing",
    ],
    "Защита ИИ": [
        "prompt injection defence", "AI red teaming automation",
        "model watermarking provenance", "machine unlearning",
        "AI agent sandboxing runtime", "AI bill of materials",
        "guardrail models for agents", "adversarial robustness certification",
        "training data poisoning detection", "confidential inference enclave",
        "AI model supply chain security", "deepfake liveness detection",
    ],
    "Индустриальный ИИ": [
        "industrial foundation model", "physics informed neural surrogate",
        "acoustic predictive maintenance", "reinforcement learning process control",
        "vision language model defect detection", "closed loop digital twin control",
        "self optimizing production scheduling", "few shot visual anomaly detection",
        "generative design for manufacturing", "AI controller on PLC",
        "industrial energy optimization AI", "robotic foundation model assembly",
    ],
    "Инфраструктура ИИ": [
        "co-packaged optics AI cluster", "optical circuit switching datacenter",
        "KV cache offloading inference", "liquid cooling AI rack",
        "chiplet interconnect for inference", "GPU disaggregation over fabric",
        "sovereign AI cloud", "speculative decoding serving",
        "photonic compute accelerator", "power capping AI datacenter",
        "distributed training over wide area", "inference scheduling scheduler",
    ],
    "Роботы": [
        "vision language action model", "robot foundation model",
        "tactile sensing skin", "dexterous manipulation learning",
        "sim to real transfer robotics", "teleoperation data collection",
        "soft actuator artificial muscle", "warehouse mobile manipulation",
        "robot fleet orchestration software", "legged robot inspection",
        "surgical microrobotics", "humanoid whole body control",
    ],
    "Финтех": [
        "agentic payments", "stablecoin settlement rails",
        "know your agent", "proof of reserves attestation",
        "embedded lending infrastructure", "real-time payment fraud models",
        "tokenized deposits", "on-device transaction risk",
        "programmable money", "open finance APIs",
        "AI underwriting for SME credit", "agent to agent payment protocol",
    ],
}
# Сколько терминов самой модели оставляем, когда у области есть свой список:
# иначе четырнадцать общих фраз вытесняют узкие и смысл списка теряется.
LLM_TERMS_WITH_SEEDS = 10
MAX_TERMS = 16


@dataclass
class CallLog:
    step: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: int


@dataclass
class LLM:
    """Доступ к моделям Yandex AI Studio с разными моделями на разных шагах.

    `model` — базовая модель: шаг классификации (её забирает `ws.stage2` для
    `ws.classifier`) и все шаги, у которых своей роли нет. Если передать
    `model` явно, она закрепляется за всеми шагами и перехода на запасную
    не будет — так работают тесты и замеры, которым нужна ровно одна модель
    на весь прогон.
    """

    api_key: str = field(default_factory=lambda: os.getenv("YC_API_KEY", ""))
    folder: str = field(default_factory=lambda: os.getenv("YC_FOLDER_ID", ""))
    model: str = ""
    calls: list[CallLog] = field(default_factory=list)
    step_models: dict[str, str] = field(default_factory=dict)
    fallback: str = ""
    model_versions: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pinned = bool(self.model)
        if not self.model:
            self.model = base_model()
        if not self.step_models:
            self.step_models = ({r: self.model for r in ROLES} if pinned
                                else {r: model_for_role(r, self.model) for r in ROLES})
        if not self.fallback:
            self.fallback = self.model if pinned else (_env("WS_LLM_FALLBACK") or FALLBACK_DEFAULT)

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.folder)

    @property
    def model_version(self) -> str:
        """Версия базовой модели, как её сообщил сервис."""
        return self.model_versions.get(model_id(self.model), "")

    @property
    def model_name(self) -> str:
        """Человекочитаемое имя базовой модели для интерфейса и лога."""
        return display_name(self.model, self.model_version)

    def model_for(self, step: str) -> str:
        """Какая модель отвечает на этом шаге."""
        return self.step_models.get(step_role(step)) or self.model

    def model_plan(self) -> list[tuple[str, str]]:
        """[(шаг, читаемое имя модели)] — что на каком шаге работает."""
        return [(r, display_name(self.step_models.get(r) or self.model)) for r in ROLES]

    # --- низкий уровень ----------------------------------------------------
    def _request(self, model: str, system: str, user: str,
                 max_tokens: int, temperature: float) -> tuple[str, dict]:
        """(эндпоинт, тело запроса) для нужного транспорта."""
        mid = model_id(model)
        uri = f"gpt://{self.folder}/{mid}/latest"
        if transport_of(model) == TRANSPORT_YANDEX:
            return ENDPOINT, {
                "modelUri": uri,
                "completionOptions": {"temperature": temperature, "maxTokens": max_tokens},
                "messages": [{"role": "system", "text": system},
                             {"role": "user", "text": user}],
            }
        body: dict = {
            "model": uri,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if MODELS.get(mid.lower(), {}).get("no_thinking") or mid.lower().startswith("qwen"):
            # Без этого Qwen кладёт всё в reasoning_content, оставляет content
            # пустым и упирается в лимит токенов, а в конвейере это пустая карточка.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return ENDPOINT_OPENAI, body

    def complete(self, step: str, system: str, user: str, max_tokens: int = 3000,
                 temperature: float = 0.0, use_cache: bool = True) -> str:
        model = self.model_for(step)
        t0 = time.time()
        cached = use_cache and cache_enabled()
        key = cache_key(model, step, system, user, max_tokens, temperature) if cached else ""
        if cached:
            hit = cache_read(key)
            if hit is not None:
                # Лог модели остаётся честным: видно, что ответ взят из кэша,
                # и что токены за него не списаны.
                hit_model = str(hit.get("model") or model)
                hit_version = str(hit.get("model_version") or "")
                if hit_version:
                    self.model_versions.setdefault(model_id(hit_model), hit_version)
                self.calls.append(CallLog(
                    step=step + " (кэш)", model=display_name(hit_model, hit_version),
                    tokens_in=0, tokens_out=0, latency_ms=int((time.time() - t0) * 1000)))
                return hit["text"]

        # Основная модель шага, затем запасная: отказ одной модели не должен
        # ронять запрос целиком (ТЗ требует ответа, а не пустого экрана).
        chain = [model]
        if self.fallback and model_id(self.fallback) != model_id(model):
            chain.append(self.fallback)
        last: Exception | None = None
        for n, current in enumerate(chain):
            if n:
                log.warning("шаг «%s»: модель %s не ответила (%s) — перехожу на запасную %s",
                            step, model_id(model), str(last)[:120], model_id(current))
            url, body = self._request(current, system, user, max_tokens, temperature)
            for attempt in range(RETRIES):
                try:
                    with httpx.Client(timeout=TIMEOUT_S) as c:
                        r = c.post(url, json=body,
                                   headers={"Authorization": f"Api-Key {self.api_key}"})
                    r.raise_for_status()
                    text, tin, tout, version = read_answer(transport_of(current), r.json())
                    if version:
                        self.model_versions[model_id(current)] = version
                    self.calls.append(CallLog(
                        step=step, model=display_name(current, version),
                        tokens_in=tin, tokens_out=tout,
                        latency_ms=int((time.time() - t0) * 1000)))
                    if cached:
                        # Ключ — по той модели, которая реально ответила: иначе
                        # ответ запасной модели закрыл бы кэш основной навсегда.
                        own = key if n == 0 else cache_key(current, step, system, user,
                                                           max_tokens, temperature)
                        cache_write(own, {"text": text, "model_version": version,
                                          "model": model_id(current), "step": step})
                    return text
                except Exception as e:  # сеть, 429, 5xx, пустой ответ
                    last = e
                    log.warning("LLM «%s» (%s), попытка %d: %s",
                                step, model_id(current), attempt + 1, e)
                    if attempt + 1 < RETRIES:
                        time.sleep(RETRY_SLEEP_S * (attempt + 1))
        raise RuntimeError(f"LLM недоступна на шаге «{step}»: {last}")

    def complete_json(self, step: str, system: str, user: str, max_tokens: int = 3000,
                      use_cache: bool = True):
        text = self.complete(step, system, user, max_tokens, use_cache=use_cache)
        m = re.search(r"[\[{].*[\]}]", text, re.S)
        if not m:
            raise ValueError(f"LLM не вернула JSON на шаге «{step}»: {text[:200]}")
        cleaned = m.group(0).replace("\u00a0", " ")   # неразрывный пробел ломает json.loads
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
        terms = [str(t).strip() for t in data["terms_en"] if str(t).strip()][:14]
        if data.get("area") not in AREAS:
            data["area"] = "другое"
        seeds = SEED_TERMS.get(data["area"], [])
        if seeds:
            # Термины модели идут первыми (она видела формулировку запроса),
            # отраслевой список добавляется следом — без дублей, с учётом
            # регистра и лишних пробелов.
            terms = terms[:LLM_TERMS_WITH_SEEDS] + seeds
        seen: set[str] = set()
        merged: list[str] = []
        for t in terms:
            k = " ".join(t.lower().split())
            if k and k not in seen:
                seen.add(k)
                merged.append(t)
        data["terms_en"] = merged[:MAX_TERMS]
        data["seed_terms_used"] = bool(seeds)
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

        def extract(start: int, size: int):
            """Один пакет документов [start, start+size) → список технологий.

            Если модель отказалась отвечать или не вернула JSON (так бывает на
            пакетах про мошенничество и криптоактивы: «Я не могу обсуждать…»),
            пакет делится пополам и обе половины уходят отдельно — так теряется
            не 20 документов, а в худшем случае 2–3.
            """
            chunk = docs[start:start + size]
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
                if len(chunk) > 3:
                    half = len(chunk) // 2
                    log.warning("извлечение технологий, пакет с %d (%d док.): %s — делю пополам",
                                start + 1, len(chunk), str(e)[:80])
                    return (extract(start, half) or []) + (extract(start + half, len(chunk) - half) or [])
                log.warning("извлечение технологий, документы %d–%d: %s", start + 1, start + len(chunk), e)
                return []

        def one(start: int):
            return extract(start, batch)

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
СТРОГО по приведённым документам: ничего не добавляй из собственных знаний.

Общие правила:
- каждое утверждение опирается на документ и заканчивается номером в квадратных
  скобках: [2] или [2][5];
- формат ссылки один — [2][5]; не пиши [2, 5] и не ставь в квадратные скобки
  ничего, кроме номеров документов;
- строка «Факты о динамике по источникам» — не документ; ссылайся на неё
  словами «по данным источников» БЕЗ квадратных скобок;
- вердикт методики (стадия и тренд) — данность: противоречить ему нельзя;
- у каждого документа указан уровень доверия: 1 — рецензируемые публикации,
  патенты и аналитические отчёты, 4 — блоги и агрегаторы. Если утверждение
  опирается только на документы уровня 3–4, пиши осторожно («сообщается»,
  «по сообщению издания») и называй издание по имени; «Google News» —
  агрегатор, а не источник;
- ни одно поле не должно подходить любой другой технологии: если предложение
  останется верным после замены названия технологии на любое другое, перепиши
  его конкретнее или сократи;
- запрещённые обороты: «повысить эффективность», «снизить затраты»,
  «оптимизировать процессы», «улучшить качество обслуживания», «открывает новые
  возможности», «заключается в возможности», «бизнеса/банка»; вместо них —
  конкретный эффект из документа: что именно сокращается, ускоряется или
  становится возможным, с числом или деталью, если она есть в документе;
- пиши по-русски целиком, без английских слов внутри русских фраз (кроме
  названий технологий, компаний и продуктов).

Верни ТОЛЬКО JSON:
{"description": 2–3 предложения — что это за технология и что в ней нового
   ИМЕННО по документам (конкретный механизм, компонент или приём), а не
   «это технология, которая позволяет…»; не повторяй название технологии
   в качестве объяснения,
 "advantage": 1–2 предложения — потенциальное преимущество; назови сторону,
   которая его получает, по документу (банк, страховщик, производство,
   лаборатория, оператор связи); если ни один документ не даёт оснований
   говорить о пользе для банка, пиши о пользе для отрасли из документов, а банк
   не упоминай; переносить выгоду на банк по аналогии запрещено,
 "case": 1–2 предложения — конкретный кейс: НАЗВАНИЕ компании, проекта,
   лаборатории или университета из документа и что именно они сделали
   (запустили, внедрили, испытали, привлекли раунд), где и когда, если это
   есть в документе; начинать с «В статье…», «В документе…», «В одной из
   публикаций…», «Рассматривается…», «Обсуждается…» запрещено; название
   издания (The Financial Brand, Reuters) исполнителем не является; если ни
   в одном документе нет названного исполнителя и его действия — верни пустую
   строку "",
 "explanation": 1–2 предложения — почему это именно слабый сигнал: стадия из
   вердикта методики, кто обсуждает (стартапы, исследователи, вендоры,
   регулятор) и динамика; про динамику пиши ТОЛЬКО то, что есть в строке
   фактов, и не противоречь вердикту: если тренд «растёт» или «растёт быстро»,
   запрещено писать «динамика низкая», «медленный рост», «незначительный
   рост», «упоминаний мало», «рост не взрывной»; если по источнику меньше трёх
   упоминаний, это не доказательство сигнала, а отсутствие данных — не
   ссылайся на такой источник; не объясняй слабость сигнала тем, что
   технология не применяется в банке,
 "reports_assessment": 1–2 предложения — как технологию оценивают аналитические
   отчёты; бери ТОЛЬКО документы, помеченные «(аналитический отчёт)»: назови
   издателя и год, суть оценки и номер ссылки; если такого документа нет ИЛИ он
   говорит о другой технологии — верни пустую строку "" и ничего не придумывай;
   обороты вида «отчёты не содержат оценки, но упоминают…» запрещены;
   новостные агрегаторы и издания (Google News, Statista, Yahoo Finance)
   аналитическими отчётами не являются,
 "sources_ru": [для каждого документа краткое русское резюме в одном предложении, в порядке номеров]}"""

    def _card_user(self, name_en: str, name_ru: str, docs: list[dict], facts: str,
                   stage_ru: str, trend_ru: str, trend: int) -> str:
        """Текст запроса карточки.

        В строке документа есть уровень доверия и пометка «(аналитический
        отчёт)»: без них модель не может выполнить два правила ТЗ — осторожно
        писать по агрегаторам и заполнять оценку только по отчётам.
        """
        lines = []
        for i, d in enumerate(docs, 1):
            mark = "(аналитический отчёт) " if (d.get("source_type") or "") == REPORT else ""
            lines.append(f"[{i}] {mark}{d.get('source_name', '')}, "
                         f"доверие {d.get('trust_level', '?')}/4, "
                         f"{d.get('published') or 'дата неизвестна'}, "
                         f"язык {d.get('language', '?')}: {d.get('title', '')[:200]}\n"
                         f"    {(d.get('snippet') or '')[:500]}")
        # Вердикт методики передаётся как данность; если вызывающий код его не
        # прислал, берём тренд из строки фактов — говорить о динамике модели
        # разрешено только по ней.
        verdict = (f"Вердикт методики: стадия — {stage_ru or 'не определена'}; "
                   f"тренд — {trend_ru}. Это данность, противоречить ей нельзя."
                   if trend_ru else
                   f"Динамика по строке фактов: {TREND_WORDS[trend]}. "
                   f"Противоречить ей нельзя.")
        rep = report_indexes(docs)
        reports_line = ("Документы-отчёты: " + ", ".join(f"[{i}]" for i in rep) + "."
                        if rep else
                        "Документов-отчётов нет — поле reports_assessment должно быть пустой строкой.")
        return (f"Технология: {name_en} ({name_ru})\n"
                f"Факты о динамике по источникам: {facts}\n"
                f"{verdict}\n{reports_line}\n\nДокументы:\n" + "\n".join(lines))

    def write_card(self, name_en: str, name_ru: str, docs: list[dict], facts: str,
                   stage_ru: str = "", trend_ru: str = "", trend: int | None = None) -> dict:
        """docs: [{title, snippet, source_name, source_type, published, language, trust_level}].

        `facts` — числовые факты о динамике (`ws.stage2.facts_line`), `stage_ru`
        и `trend_ru` — вердикт методики: он уходит в промпт как данность, чтобы
        объяснение ему не противоречило. Если вердикт не передан, тренд берётся
        из строки фактов.

        Ответ модели проверяется (`card_problems`): при претензиях идёт ОДИН
        повторный запрос с их перечнем. Повтор — отдельный шаг «карточка
        (повтор)» с изменённым текстом запроса, поэтому он кэшируется своим
        ключом и повторный прогон того же запроса лишних токенов не тратит.
        Что не исправилось, `finalize_card` либо вычищает, либо записывает
        в `card_warnings`: тихой деградации в выдаче быть не должно.
        """
        trend = trend_from_facts(facts) if trend is None else int(trend)
        name = f"{name_en} {name_ru}".strip()
        user = self._card_user(name_en, name_ru, docs, facts, stage_ru, trend_ru, trend)
        data = clean_card(self.complete_json("карточка", self.CARD_SYSTEM, user, max_tokens=1500),
                          docs, name_en)
        problems = card_problems(data, docs, trend, name)
        if problems:
            log.info("карточка «%s»: повтор, претензии: %s", name_en, "; ".join(problems))
            try:
                again = clean_card(self.complete_json(
                    "карточка (повтор)", self.CARD_SYSTEM,
                    user + "\n\nВ предыдущем ответе были ошибки:\n- " + "\n- ".join(problems)
                         + "\nПерепиши карточку целиком, устранив их.",
                    max_tokens=1500), docs, name_en)
            except Exception as e:
                # Отказ повтора не должен стоить карточки: остаётся первый ответ,
                # а его дефекты попадут в card_warnings.
                log.warning("карточка «%s»: повтор не удался (%s) — оставляю первый ответ",
                            name_en, e)
            else:
                # Второй ответ берём, только если он не хуже первого: иначе
                # повтор может увести карточку в сторону.
                if len(card_problems(again, docs, trend, name)) <= len(problems):
                    data = again
        return finalize_card(data, docs, trend, name)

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
