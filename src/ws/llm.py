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
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from html import unescape
from pathlib import Path

import httpx

from .sources import runctx
from .sources.base import DATA, REPORT, has_phrase, normalize, phrase_forms
from .case_evidence import research_case_supported

log = logging.getLogger(__name__)

# Старый эндпоинт: только YandexGPT (и другие модели с gRPC-совместимым API).
ENDPOINT = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
# OpenAI-совместимый эндпоинт: через него доступны Qwen и остальной каталог.
ENDPOINT_OPENAI = "https://llm.api.cloud.yandex.net/v1/chat/completions"

TRANSPORT_YANDEX = "yandex"
TRANSPORT_OPENAI = "openai"

# Таймаут одного вызова. Qwen3 235B на карточке отвечает 20–40 секунд, то есть
# 60 секунд — это уже двойной запас на медленный ответ.
#
# Почему не 180, как было до 21.09.2026. Худший случай ОДНОГО вызова считается
# как «модели в цепочке × (попытки × таймаут + паузы)»: при 180 с и трёх
# попытках это 2 × (3 × 180 + 2 + 4) = 1092 с, а у карточки вызова два
# (основной и повтор) — 2184 с на одну карточку. Замер это подтвердил:
# `~/weak-signals-data/overlap/cap/robots.log` — шесть обрывов соединения на
# шаге карточек и 5945 секунд вместо обычных 10–24. При 60 с и двух попытках
# тот же худший случай — 2 × (2 × 60 + 2) = 244 с, то есть ответ жюри
# ограничен сверху. Медленный ответ при этом не теряется: 60 с втрое больше
# наблюдаемого максимума.
TIMEOUT_S = float(os.getenv("WS_LLM_TIMEOUT_S") or 60)
# Таймаут УСТАНОВКИ соединения — отдельно и короче: рукопожатие TLS с
# каталогом занимает 150–300 мс, и если оно не состоялось за десять секунд,
# ждать оставшиеся пятьдесят бессмысленно. На холодном глубоком прогоне
# 24.09.2026 «The handshake operation timed out» на шаге карточек стоил по
# 60 с на попытку — и карточки не уложились в бюджет шага.
CONNECT_TIMEOUT_S = float(os.getenv("WS_LLM_CONNECT_TIMEOUT_S") or 10)
# Пауза между попытками (attempt+1 умножается на неё). Вынесена в модуль,
# чтобы тесты не ждали сеть по-настоящему.
RETRY_SLEEP_S = 2.0
RETRIES = int(os.getenv("WS_LLM_RETRIES") or 2)

# Потоков на шаге извлечения технологий. Верхняя граница — квота каталога на
# одновременные сессии генерации: 10 на все модели сразу при двух воркерах
# стенда (`WS_QUERY_WORKERS` = 2). Восемь потоков одного запроса были у края:
# два глубоких прогона рядом давали 8 + 8 сессий, ответы 429 и повторы с
# паузами (см. `complete`), а потерянный пакет извлечения — это потерянные
# кандидаты. Пять × два прогона = 10 ровно; цена — +10–15 с на извлечении
# (51–67 пакетов глубокого прогона в пять волн вместо четырёх).
EXTRACT_WORKERS = int(os.getenv("WS_EXTRACT_WORKERS") or 5)


# --- общий HTTP-клиент на процесс ------------------------------------------
# Раньше `complete` открывал `httpx.Client` на КАЖДЫЙ вызов модели. На холодном
# запросе вызовов 65–80 (разбор 1, термины 1, широкий список 2, пресс 1,
# извлечение ~45 пакетов, канонизация 1, карточки 15–30), и каждый платил новым
# TLS-рукопожатием к llm.api.cloud.yandex.net: при 150–300 мс на соединение это
# 10–25 секунд ответа жюри на ровном месте. Клиент `httpx` потокобезопасен и
# держит пул соединений, поэтому он здесь один на процесс — так же, как в
# `ws.classifier`, где это уже сделано.
#
# Клиент пересоздаётся сам в двух случаях: его закрыли (`reset_client`) и
# подменили сам транспорт (`httpx.Client`) — вторым пользуются замеры и тесты,
# которым нужен свой двойник вместо сети.
_CLIENT: httpx.Client | None = None
_CLIENT_MADE_BY = None
_CLIENT_LOCK = threading.Lock()


def client() -> httpx.Client:
    """Общий клиент к API моделей; создаётся лениво, живёт до `reset_client`."""
    global _CLIENT, _CLIENT_MADE_BY
    with _CLIENT_LOCK:
        c = _CLIENT
        if c is None or _CLIENT_MADE_BY is not httpx.Client or getattr(c, "is_closed", False):
            c = httpx.Client(timeout=httpx.Timeout(TIMEOUT_S, connect=CONNECT_TIMEOUT_S))
            _CLIENT, _CLIENT_MADE_BY = c, httpx.Client
        return c


def reset_client(reason: str = "") -> None:
    """Выбросить клиент: соединения могли протухнуть, следующий вызов поднимет свои.

    Зовётся на ошибках транспорта (обрыв, таймаут чтения, закрытый пул): без
    этого одно сломанное соединение из пула повторяло бы ту же ошибку до конца
    жизни процесса.
    """
    global _CLIENT, _CLIENT_MADE_BY
    with _CLIENT_LOCK:
        c, _CLIENT, _CLIENT_MADE_BY = _CLIENT, None, None
    if c is not None:
        if reason:
            log.warning("клиент модели переустанавливается: %s", reason)
        try:
            c.close()
        except Exception:      # noqa: BLE001 — закрытие клиента не важнее ответа
            pass


def as_list(value) -> list:
    """Список из того, что прислала модель; всё остальное — пустой список.

    Промпт просит массив, но модель вправе вернуть объект («{"technologies":
    [...]}»), число или строку, и это не ошибка сети, а обычная жизнь: на пути
    деления пакета такой ответ складывался с соседним (`dict + dict`), а
    скалярное поле `docs` разбиралось как итерируемое — оба случая роняли не
    пакет, а весь запрос жюри. Нормализуем на входе: непонятный ответ стоит
    ровно одного пустого пакета, а не всей выдачи.
    """
    return value if isinstance(value, list) else []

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
# Роль шага, переменная окружения и модель по умолчанию. Для шагов ниже
# выбор основан на замере на наших данных (docs/notes/2026-09-18-model-ab.md,
# docs/methodology.md §6.1); гипотезы заменены ради совместимости (см. ниже):
# с 20.09.2026 шаг классификации тоже ходит по обоим эндпоинтам каталога.
#   разбор запроса — YandexGPT 5.1 Pro: область запроса угадана 9/9, а от неё
#     зависит отраслевой список терминов; пересечение списков двух холодных
#     прогонов 0,88/0,78/0,33 против 0,33/1,00/0,23 у Qwen3.6 и 0,23/0,28/0,45
#     у Qwen3 235B — обе Qwen вдобавок относят энергетику к чужой области;
#   извлечение — Qwen3.6-35B-A3B: 97 % имён проходят фильтр «технология или
#     нет» против 88 % у YandexGPT 5.1, и 8 с против 19,4 и 111,6 с;
#   классификация — YandexGPT 5.1 Pro: на 255 размеченных кандидатах точность
#     0,64 и F1 0,74 против 0,60/0,72 у Qwen3.6 и 0,62/0,70 у Qwen3 235B;
#   карточки — Qwen3.6-35B-A3B: 0 непоправленных претензий проверки из 14
#     карточек (у YandexGPT 5.1 — 3, у Qwen3 235B — 1), 5/5 заполненных
#     оценок по аналитическим отчётам и 13 с на все карточки против 79 с.
ROLE_PARSE = "разбор запроса"
ROLE_TERMS = "поисковые термины"
ROLE_EXTRACT = "извлечение"
ROLE_CLASSIFY = "классификация"
ROLE_CARD = "карточка"
# Гипотезы аналитика (`ws.hypotheses`): по названию темы модель называет узкие
# технологии, которые затем проверяются живым поиском. Модель шага задаётся
# отдельно через WS_LLM_MODEL_HYP (см. ROLE_DEFAULTS).
ROLE_HYP = "гипотезы аналитика"
ROLES = (ROLE_PARSE, ROLE_TERMS, ROLE_EXTRACT, ROLE_CLASSIFY, ROLE_CARD, ROLE_HYP)

ROLE_ENV = {
    ROLE_PARSE: "WS_LLM_MODEL_PARSE",
    ROLE_TERMS: "WS_LLM_MODEL_TERMS",
    ROLE_EXTRACT: "WS_LLM_MODEL_EXTRACT",
    ROLE_CLASSIFY: "WS_LLM_MODEL_CLASSIFY",
    ROLE_CARD: "WS_LLM_MODEL_CARD",
    ROLE_HYP: "WS_LLM_MODEL_HYP",
}
# Пустая строка — «как базовая модель» (см. base_model).
# Шаг «поисковые термины» отдан той же модели, что извлекает технологии из
# документов: сравнение 20.09.2026 на трёх незнакомых областях (энергетика,
# новые материалы, биотех) показало, что YandexGPT 5.1 на этом шаге отвечает
# рубриками («smart grid technology», «CRISPR gene editing», «graphene
# composites»), а Qwen3.6-35B — узкими фразами («grid forming inverters»,
# «prime editing in mammalian cells», «MXene 2D material synthesis»).
# Разбор запроса остаётся на YandexGPT: он задаёт область и русское название,
# от которых зависит и отраслевой список терминов, и классификация. Прежний
# довод «YandexGPT при temperature=0 воспроизводима, Qwen — нет» замером
# 20.09 не подтвердился: два холодных прогона одного запроса дают полностью
# одинаковый список у YandexGPT 5.1 в 0 случаях из 3, у Qwen3.6 — в 1 из 3.
# Повторяемость демо держит кэш ответов, а не модель.
# Карточки пишутся в шесть потоков, поэтому у этого шага есть третий
# критерий помимо качества и времени — поведение под параллельной нагрузкой.
# Квота каталога — 10 одновременных сессий генерации на все модели сразу
# («ai.textGenerationCompletionSessionsCount… allowed 10»), и держит сессию
# не модель, а её ответ: у Qwen3 235B это 22–50 с, у Qwen3.6-35B — 2–4 с.
# При двух параллельных запросах сервиса (WS_QUERY_WORKERS=2) шесть потоков
# карточек с крупной моделью почти гарантированно перекрываются — отсюда
# «429 Too Many Requests» в прогоне 18.09.
# Гипотезы аналитика — Qwen3.6-35B-A3B: замена ради совместимости на период
# экспертизы 30.09–14.10.2026, поскольку Qwen3 235B снимается 30.09.2026.
# Живое A/B на гипотезах не проводилось; превосходство новой модели не измерено.
# Явные переменные модели и переход на запасную сохраняются.
ROLE_DEFAULTS = {
    ROLE_PARSE: "yandexgpt-5.1",
    ROLE_TERMS: "qwen3.6-35b-a3b",
    ROLE_EXTRACT: "qwen3.6-35b-a3b",
    ROLE_CLASSIFY: "yandexgpt-5.1",
    ROLE_CARD: "qwen3.6-35b-a3b",
    ROLE_HYP: "qwen3.6-35b-a3b",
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
    ("поисковые термины", ROLE_TERMS),
    ("извлечение", ROLE_EXTRACT),
    ("карточка", ROLE_CARD),
    ("классификация", ROLE_CLASSIFY),
    ("фильтр «технология или нет»", ROLE_CLASSIFY),
    ("гипотезы аналитика", ROLE_HYP),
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
    С 20.09.2026 `ws.classifier` ходит по обоим транспортам каталога, поэтому
    прежнего ограничения «сюда только семейство YandexGPT» здесь нет: на шаг
    классификации становится любая модель каталога, и умолчание этого шага
    (`ROLE_DEFAULTS`) выбрано замером, а не доступностью транспорта.
    """
    return (_env(ROLE_ENV[ROLE_CLASSIFY]) or _env("WS_LLM_MODEL") or _env("YC_MODEL")
            or ROLE_DEFAULTS.get(ROLE_CLASSIFY) or BASE_DEFAULT)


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


def cache_drop(key: str) -> None:
    """Убрать запись кэша: ответ оказался негодным (см. `complete`)."""
    try:
        (CACHE_DIR / f"{key}.json").unlink(missing_ok=True)
    except OSError as e:
        log.warning("кэш LLM не очищен: %s", e)


def cache_write(key: str, value: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Пишем через временный файл: карточки идут в шесть потоков, читатель
        # не должен наткнуться на половину JSON. Имя временного файла — по
        # ПОТОКУ, а не по процессу: два потока одного процесса с одинаковым
        # ключом (одна и та же технология в двух заданиях) делили бы один
        # `key.PID.tmp`, и второй обрезал бы файл ровно тогда, когда первый
        # уже делает `replace`, — в кэш попадала бы половина JSON.
        tmp = CACHE_DIR / f"{key}.{os.getpid()}.{threading.get_ident()}.tmp"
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


# --- разбор JSON-ответа ---------------------------------------------------
# Вынесено из `complete_json` в модуль, потому что этим же разбором проверяется
# ответ ДО записи в кэш (`LLM.complete`) и уборка негодных записей
# (`purge_unparsable_cache`). Правило одно и живёт в одном месте.


def json_of(text: str):
    """Текст ответа → разобранный JSON. `ValueError`, если JSON не виден.

    Модель кладёт JSON внутрь текста (иногда с пояснением вокруг), поэтому
    берём первую скобочную группу. Неразрывный пробел ломает `json.loads`,
    поэтому заменяется.
    """
    m = re.search(r"[\[{].*[\]}]", text or "", re.S)
    if not m:
        raise ValueError("ответ не содержит JSON")
    return json.loads(m.group(0).replace("\u00a0", " "))


def is_json_answer(text: str) -> bool:
    """Разбирается ли ответ как JSON. Отказ модели («Я не могу обсуждать эту
    тему…»), обрыв по лимиту токенов и проза вокруг дают False."""
    try:
        json_of(text)
    except (ValueError, TypeError):
        return False
    return True


def purge_unparsable_cache(step_prefix: str = "", dry_run: bool = False) -> list[str]:
    """Убрать из дискового кэша ответы, которые не разбираются как JSON.

    Зачем. До 21.09.2026 `complete` писала в кэш ЛЮБОЙ ответ, прошедший
    HTTP-проверку, — в том числе отказ модели. Такая запись живёт 30 суток и
    делает сбой вечным: на шаге извлечения это молча теряло до трёх документов
    на каждый отказавший пакет, а на разборе запроса сделало бы формулировку
    запроса мёртвой до истечения TTL. Запись предотвращена (см. `complete`),
    но записи, уже лежащие на диске, надо убрать — и на рабочей машине, и на
    стенде.

    `step_prefix` — ограничить уборку одним шагом («извлечение технологий»).
    `dry_run` — только посчитать. Возвращает имена убранных файлов.
    """
    removed: list[str] = []
    if not CACHE_DIR.exists():
        return removed
    for path in sorted(CACHE_DIR.glob("*.json")):
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(value, dict) or not isinstance(value.get("text"), str):
            continue
        if step_prefix and not str(value.get("step") or "").startswith(step_prefix):
            continue
        # Проверка ровно та же, что у `complete`: уборка не должна убирать
        # записи, которые сервис считает годными.
        if is_json_answer(value["text"]):
            continue
        removed.append(path.name)
        if not dry_run:
            try:
                path.unlink(missing_ok=True)
            except OSError as e:      # noqa: PERF203 — сообщить и идти дальше
                log.warning("кэш LLM: %s не удалён (%s)", path.name, e)
    return removed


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

# Узкие строковые сторожа: это признаки риска, а не проверка семантического
# следования. Не определяем по заголовку ни стадию, ни факт внедрения.
_CARD_DEPLOYED_RX = re.compile(
    r"\b(?:внедрил\w*|внедр[её]н\w*|запустил\w*|развернул\w*|разв[её]рнут\w*"
    r"|deployed|implemented|launched)\b", re.I)
_CARD_NONASSERTIVE_RX = re.compile(
    r"\b(?:не|not|never)\s+(?:\w+\s+){0,2}$"
    r"|\b(?:может|могут|планиру\w*|will|may|might|could|plans?)\b[^.!?]{0,60}$", re.I)
_CARD_AGENT_RX = re.compile(r"\bagent(?:s|ic)?\b|\bагент\w*", re.I)
_CARD_IDENTITY_RX = re.compile(
    r"\b(?:identity|verification|interoperability)\b|agentic commerce"
    r"|идентификац\w*|верификац\w*|интероперабельност\w*|агентн\w*\s+коммерц\w*", re.I)
_CARD_PENTEST_RX = re.compile(r"reconnaissance|pentest\w*|пентест\w*|разведывательн\w*", re.I)


def _card_headline_only(doc: dict) -> bool:
    """Нет аннотации содержательнее заголовка (включая повторы с HTML-пробелами)."""
    title = normalize(unescape(doc.get("title") or "")).strip()
    snippet = normalize(unescape(doc.get("snippet") or "")).strip()
    return bool(title) and (not snippet or snippet == title)


def _card_agent_context(doc: dict) -> str:
    """Только явные маркеры двух контекстов; неоднозначный документ не классифицируем."""
    text = f"{doc.get('title', '')} {doc.get('snippet', '')}"
    if not _CARD_AGENT_RX.search(text):
        return ""
    identity = bool(_CARD_IDENTITY_RX.search(text))
    pentest = bool(_CARD_PENTEST_RX.search(text))
    return ("identity" if identity else "pentesting") if identity != pentest else ""


def _card_grounding_issues(data: dict, docs: list[dict], name: str) -> list[tuple[str, str, str]]:
    """Поле, фрагмент, причина риска — только по указанным в тексте документам.

    Не проверяет организации, все варианты модальности, отрицания и кванторов.
    Смешанный контекст очищаем целиком, не угадывая нужное значение аббревиатуры.
    """
    issues: list[tuple[str, str, str]] = []
    for field in CARD_FIELDS:
        text = data.get(field, "")
        cited = [docs[i - 1] for i in refs_in(text) if 1 <= i <= len(docs)]
        contexts = {_card_agent_context(d) for d in cited} if _CARD_AGENT_RX.search(name) else set()
        if {"identity", "pentesting"} <= contexts:
            issues.append((field, text, "риск смешения разных смыслов названия агентов: "
                           "identity/верификация и reconnaissance/pentesting; выбери один контекст"))
            continue
        for sentence in _SENT_RX.split(text):
            cited = [docs[i - 1] for i in refs_in(sentence) if 1 <= i <= len(docs)]
            completed = any(not _CARD_NONASSERTIVE_RX.search(sentence[:m.start()])
                            for m in _CARD_DEPLOYED_RX.finditer(sentence))
            if completed and cited and all(_card_headline_only(d) for d in cited):
                issues.append((field, sentence, "завершённое внедрение опирается только на заголовки; "
                               "сохрани статус анонса/плана либо убери утверждение"))
    return issues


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


# --- отчёт называет технологию или говорит о чём-то своём -------------------
# Поиск по каталогу отчётов (`sources/reports.py`) находит абзац по ДОЛЕ слов
# названия: два слова — оба, больше — не меньше двух третей. Для поиска это
# верно, для подтверждения — нет. «Islanding detection methods» совпадает с
# абзацем Stanford AI Index по словам «detection» и «methods», «solid state
# transformer» — с абзацем про «General Physics Transformer», «embedded
# lending» — с абзацем про постквантовое шифрование. На семи сохранённых
# прогонах (105 позиций ТОП) такие «подтверждения» составляли 195 мест в
# карточках, и лишь в 11 из них абзац действительно называл технологию.
#
# Правило: подтверждением отчёт считается, только если в абзаце стоит ТОЧНАЯ
# фраза названия или его ядра. Иначе отчёт остаётся в выдаче как оценка
# аналитиков по смежной теме, но первичным документом (`stage2.is_primary_doc`)
# не является и оценку в карточке собой не оправдывает.
#
# Ядро — непрерывный кусок названия без обёрток, которые в прозе отчёта стоять
# не обязаны: головные модификаторы («ai credit scoring» → «credit scoring»)
# и хвостовое слово-рубрика («islanding detection methods» → «islanding
# detection»). Список короче, чем `stage2.RUBRIC_TAIL`, и отвечает на другой
# вопрос: не «что спросить у индекса», а «какая фраза обязана стоять в абзаце».
TOPIC_HEAD = {"ai", "ml", "powered", "driven", "based", "enabled", "native", "augmented",
              "assisted", "advanced", "innovative", "modern", "new", "next", "generation",
              "novel", "emerging", "automated", "integrated"}
TOPIC_TAIL = {"solution", "solutions", "technology", "technologies", "platform", "platforms",
              "system", "systems", "framework", "frameworks", "method", "methods",
              "methodology", "technique", "techniques", "approach", "approaches",
              "tool", "tools", "application", "applications", "architecture", "architectures",
              "infrastructure", "stack", "ecosystem", "capability", "capabilities",
              "service", "services", "product", "products", "trend", "trends"}
_PARENS_RX = re.compile(r"\([^)]*\)")
_WORD_RX = re.compile(r"[A-Za-zА-Яа-яЁё0-9&/'.\-]+")


def topic_phrases(name: str) -> list[str]:
    """Фразы, любая из которых доказывает, что абзац говорит о технологии.

    Само название без скобочной аббревиатуры плюс его ядро: без головных
    модификаторов и без хвостового слова-рубрики. Ядро короче двух слов не
    берём — «SIEM platform» → «SIEM» уже не отличить от общего слова.
    """
    plain = _PARENS_RX.sub(" ", name or "").strip()
    words = _WORD_RX.findall(plain)
    if not words:
        return []
    low = [re.sub(r"[^a-zа-я0-9]", "", w.lower()) for w in words]
    out = [" ".join(words)]
    j = len(words)
    if j > 2 and low[j - 1] in TOPIC_TAIL:          # хвост-рубрика
        j -= 1
    i = 0
    while i < j and low[i] in TOPIC_HEAD:           # головные модификаторы
        i += 1
    if j - i >= 2 and (i or j < len(words)):
        out.append(" ".join(words[i:j]))
    return list(dict.fromkeys(p for p in out if p.strip()))


def report_names_topic(name: str, doc: dict) -> bool:
    """Абзац отчёта называет технологию точной фразой названия или его ядра.

    Без названия (`name` пуст) правило молчит и отчёт остаётся подтверждением:
    вызов без имени — это старое поведение, а не разрешение на догадку.
    """
    if not (name or "").strip():
        return True
    text = f"{doc.get('title', '')} {doc.get('snippet', '')}"
    return any(has_phrase(text, phrase_forms(p)) for p in topic_phrases(name))


def report_indexes(docs: list[dict], name: str = "") -> list[int]:
    """Номера (с единицы) отчётов, которые НАЗЫВАЮТ технологию.

    По ним и только по ним заполняется поле «оценки в аналитических отчётах»:
    абзац, где названия нет, оценкой этой технологии не является.
    """
    return [i for i, d in enumerate(docs, 1)
            if (d.get("source_type") or "") == REPORT and report_names_topic(name, d)]


def offtopic_report_indexes(docs: list[dict], name: str = "") -> list[int]:
    """Номера отчётов, попавших в подтверждения по общим словам направления."""
    return [i for i, d in enumerate(docs, 1)
            if (d.get("source_type") or "") == REPORT and not report_names_topic(name, d)]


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


def card_problems(data: dict, docs: list[dict], trend: int, name: str = "",
                  name_en: str = "", *, require_complete: bool = False) -> list[str]:
    """Претензии к карточке на русском — их текст уходит в повторный запрос.

    `name` — «англ. + рус.» для проверки общих слов, `name_en` — только
    английское название: по нему правило отчётов ищет точную фразу в абзаце
    (`report_names_topic`), и русский перевод в этой фразе только мешал бы.
    Без `name_en` правило молчит — старое поведение сохраняется.
    """
    out: list[str] = []
    out.extend(f"поле {field}: {reason}"
               for field, _, reason in _card_grounding_issues(data, docs, f"{name_en} {name}"))
    case = data.get("case", "")
    research_case = research_case_supported(case, docs)
    if case and not research_case and CASE_VAGUE_RX.match(case):
        out.append("поле case пересказывает документ вместо кейса: назови исполнителя "
                   "(компанию, проект, лабораторию, университет) по имени только из документа "
                   "и сохрани статус его действия (анонс, план или результат), "
                   "либо верни пустую строку")
    elif case and not research_case and not PROPER_RX.search(case):
        out.append("в поле case нет названия компании, проекта или организации: назови исполнителя "
                   "по имени только из документа, не придумывай организацию, либо верни пустую строку")

    # Проверяем обязательные поля ДО повтора. Раньше пустой advantage не
    # считался ошибкой, а вырезанное finalize_card утверждение оставляло
    # заглушку навсегда. Неподтверждённое не требуется выдумывать: при отсутствии
    # данных поле остаётся пустым и позицию не допускает финальная приёмка.
    for field in (("description", "advantage", "explanation") if require_complete else ()):
        if not str(data.get(field) or "").strip():
            out.append(f"обязательное поле {field} пусто: заполни только по документам; "
                       "если подтверждений нет, оставь пустым, не придумывай утверждение")
    if require_complete and not case:
        out.append("поле case пусто: допустим конкретный исследовательский пример, "
                   "а не только внедрение у компании. Если научный документ есть, "
                   "назови его ТОЧНОЕ оригинальное название, номер [n] и статус "
                   "«исследование» или «прототип»; не приписывай промышленное внедрение")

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

    # Оценку спрашиваем только по отчётам, которые НАЗЫВАЮТ технологию.
    # Прежде претензия шла по любому отчёту среди документов, и модель, честно
    # ответившая пустым полем на абзац про соседнюю тему, получала повторный
    # запрос «заполни» — так и появлялись оценки, собранные из общих слов.
    rep = report_indexes(docs, name_en)
    if rep and not data.get("reports_assessment"):
        out.append("среди документов есть аналитические отчёты ("
                   + ", ".join(f"[{i}]" for i in rep)
                   + "): заполни reports_assessment по ним — издатель, год, суть оценки и номер; "
                     "если отчёт говорит о другой технологии, так и оставь поле пустым")
    off = offtopic_report_indexes(docs, name_en)
    if off and set(refs_in(data.get("reports_assessment", ""))) & set(off):
        out.append("оценка в аналитических отчётах ссылается на отчёт ("
                   + ", ".join(f"[{i}]" for i in off)
                   + "), в абзаце которого название технологии не встречается: "
                     "такой абзац оценкой этой технологии не является — убери ссылку "
                     "или верни пустую строку")
    return out


def finalize_card(data: dict, docs: list[dict], trend: int, name: str = "",
                  name_en: str = "") -> dict:
    """Жёсткие правки и список `card_warnings` — что система сама считает неподтверждённым.

    `name_en` — английское название для правила отчётов (см. `card_problems`).
    """
    warn: list[str] = []
    for field, fragment, reason in _card_grounding_issues(data, docs, f"{name_en} {name}"):
        data[field] = data[field].replace(fragment, "").strip()
        warn.append(f"{FIELD_RU[field]}: {reason} — фрагмент удалён строковым сторожем")
    rep = report_indexes(docs, name_en)               # отчёты, называющие технологию
    off = offtopic_report_indexes(docs, name_en)      # отчёты по смежной теме

    # 1. Оценка по аналитическим отчётам заполняется только по отчётам, и только
    # по тем, в абзаце которых название технологии действительно стоит.
    ra = data.get("reports_assessment", "")
    if ra and not rep and not off:
        data["reports_assessment"] = ""
        warn.append("оценка в аналитических отчётах удалена: среди документов нет ни одного отчёта")
    elif ra and not rep:
        data["reports_assessment"] = ""
        warn.append("оценка в аналитических отчётах удалена: отчёты среди подтверждений есть, "
                    "но ни в одном абзаце название технологии не названо")
    elif ra and NO_REPORTS_RX.search(ra):
        data["reports_assessment"] = ""
        warn.append("оценка в аналитических отчётах удалена: отчёты эту технологию не оценивают")
    elif ra:
        cited = refs_in(ra)
        if cited and not set(cited) & set(rep):
            data["reports_assessment"] = ""
            warn.append("оценка в аналитических отчётах удалена: поле ссылалось на документы, "
                        "которые отчётами этой технологии не являются")
    if rep and not data.get("reports_assessment"):
        warn.append("аналитические отчёты среди документов есть, но оценка по ним не заполнена")
    if off and not rep:
        warn.append(f"аналитические отчёты среди подтверждений ({len(off)}) "
                    f"названия технологии не содержат: это оценки по смежной теме, "
                    f"первичным подтверждением они не считаются")

    # 2. Кейс без названного исполнителя — честнее пустого поля с пересказом.
    case = data.get("case", "")
    if (case and not research_case_supported(case, docs)
            and (CASE_VAGUE_RX.match(case) or not PROPER_RX.search(case))):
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


# --- поисковые термины ----------------------------------------------------
# Зачем это здесь. Термины решают, какие документы вообще увидит конвейер.
# Модель по свободному запросу охотно отвечает рубриками («digital payments»,
# «smart grid technologies», «CRISPR gene editing»), а слабые сигналы живут в
# узких формулировках, которые называют сам механизм («agentic payments»,
# «grid forming inverters», «prime editing in mammalian cells»). По рубрике
# источники возвращают обзоры рынка — и дальше весь конвейер работает по
# обзорам: так выглядел прогон по энергетике 18.09.2026, где в ТОП вышли
# «технологии умных сетей» и «интеграция ВИЭ».
#
# Поэтому термины строятся на лету для ЛЮБОЙ области, в три шага:
#   1) отдельный шаг LLM предлагает 18–24 узкие фразы (`search_terms`);
#   2) локальный фильтр снимает рубрики (`is_rubric`): фразу, которая без
#      слова-обёртки теряет смысл, искать бесполезно;
#   3) каждая оставшаяся фраза проверяется по индексам (`verify_terms`):
#      точная фраза обязана встречаться в научном индексе (OpenAlex) или в
#      новостном (Google News). Не встретилась — в поиск не идёт.
#
# Что это НЕ делает: ни один из трёх шагов не добавляет технологию в выдачу.
# Это расширение поискового запроса — слова, по которым мы идём в источники.
# Названия технологий по-прежнему извлекаются только из найденных документов
# (`extract_technologies`), и карточка пишется только по ним; «знание» модели
# о том, что бывает в отрасли, не может ни попасть в ТОП, ни поднять ранг.
#
# Списки ниже — подсказка для шести областей датасета методологов: они дают
# образец нужной узости в промпте и добавляются в тот же пул кандидатов, где
# проходят ту же проверку по индексам, что и фразы, придуманные на лету.
# Без них путь работает полностью (области «другое» — энергетика, новые
# материалы, биотех — проверены 20.09.2026, см. docs/methodology.md).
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
# Широкие стартовые фразы шести направлений — второй ярус подсказки. Они не
# проверяются по индексам и не идут в платные источники: место им в широком
# списке (`terms_wide`), которым спрашиваются только бесплатные индексы и
# ленты, — ровно как у фраз, которые модель придумывает на лету. Смысл тот
# же, что у `SEED_TERMS`: направление поиска, а не его результат. Замер
# 22.09.2026 (Edge, слепок пула из 804 документов): фразы модели описывали
# направление рубриками уровня «edge device management platform», и в пуле
# не было ни одного документа о спекулятивном декодировании, событийных
# камерах или NPU в микроконтроллерах — темах, о которых пишут препринты и
# стартапы 2025–2026 годов. Списки составлены по механизмам, а не по
# рубрикам; в выдачу любая из этих тем попадает только если её нашли в
# документах, назвали при извлечении и пропустили все правила.
SEED_TERMS_WIDE: dict[str, list[str]] = {
    "Edge": [
        "speculative decoding on device", "small language model on device runtime",
        "event-based vision sensor", "neuromorphic edge processor", "in-sensor computing",
        "analog in-memory computing chip", "NPU in microcontroller", "compute-in-memory SRAM macro",
        "hybrid edge cloud inference routing", "LoRA adapter on-device personalization",
        "on-device AI agent workflow", "edge AI workload orchestration", "confidential edge enclave",
        "photonic inference chip", "orbital edge computing", "quantum-inspired model compression",
        "edge federated fine-tuning", "KV cache compression edge inference", "mixture of experts on device",
        "spiking neural network chip", "always-on low power vision chip", "4-bit quantization edge model",
        "on-device speech language model", "edge AI compiler", "energy harvesting sensor node",
        "6G edge intelligence", "edge inference caching", "RISC-V vector AI extension",
    ],
    "Защита ИИ": [
        "prompt injection detection", "indirect prompt injection defence", "MCP server security",
        "AI agent identity and access", "agent authorization protocol", "LLM firewall gateway",
        "guardrail model for LLM", "AI red teaming automation", "jailbreak detection classifier",
        "model watermarking text", "AI-generated content provenance", "machine unlearning method",
        "backdoor detection in models", "training data poisoning detection", "model extraction defence",
        "membership inference defence", "differential privacy fine-tuning", "differentially private synthetic data",
        "confidential inference enclave", "TEE for LLM inference", "chain-of-thought monitoring",
        "interpretability-based safety", "agent memory poisoning", "RAG poisoning defence",
        "AI supply chain SBOM", "model signing and provenance", "AI governance automation",
        "AI compliance as code", "deepfake detection audio video", "adversarial robustness certification",
    ],
    "Индустриальный ИИ": [
        "industrial foundation model", "time series foundation model", "vision foundation model for inspection",
        "physics informed neural surrogate", "AI process control loop", "autonomous welding adaptive control",
        "robotic geology exploration", "AI virtual power plant", "predictive thermal management data center",
        "agentic procurement automation", "LLM code generation for PLC", "agent-based documentation generation",
        "digital twin closed loop", "few shot visual anomaly detection", "acoustic anomaly detection",
        "reinforcement learning scheduling factory", "generative design manufacturing", "AI copilot for operators",
        "industrial LLM agent", "edge AI quality inspection", "synthetic data for defect detection",
        "AI energy optimization plant", "multimodal maintenance assistant", "autonomous lab experimentation",
        "self-driving laboratory", "AI for materials discovery", "industrial humanoid deployment",
        "warehouse autonomous mobile robots", "AI-driven supply chain planning",
    ],
    "Инфраструктура ИИ": [
        "co-packaged optics", "optical circuit switching", "KV cache tiering", "KV cache offloading",
        "speculative decoding serving", "disaggregated prefill decode", "CXL memory pooling",
        "3D stacked memory", "wafer-scale integration", "wafer-scale chip", "chiplet interconnect",
        "photonic interconnect", "neuromorphic chip", "AI compiler stack", "inference scheduler",
        "GPU disaggregation", "liquid cooling rack", "immersion cooling data center",
        "small modular reactor data center", "orbital data center", "superconducting computing",
        "sovereign AI cloud", "sparse mixture of experts training", "FP4 training", "low-precision training",
        "distributed training over WAN", "AI datacenter power capping", "in-network aggregation",
        "RDMA over converged ethernet AI", "test-time compute scaling",
    ],
    "Роботы": [
        "vision language action model", "robot foundation model", "humanoid whole body control",
        "dexterous manipulation learning", "tactile sensing skin", "teleoperation data collection",
        "egocentric video for robot learning", "sim to real transfer", "simulation-first robot learning",
        "world model for robots", "robot app store", "robot skills marketplace", "quadruped inspection robot",
        "swarm robotics", "autonomous underwater vehicle", "soft robotics actuator", "electrohydraulic actuator",
        "biohybrid actuator", "artificial muscle", "self-healing material robot", "magnetic microrobot",
        "surgical microrobotics", "robot insurance", "robot safety certification", "physical AI security",
        "robot fleet orchestration", "mobile manipulation warehouse", "legged robot locomotion learning",
        "robot learning from human video", "cross-embodiment policy",
    ],
    "Финтех": [
        "agentic payments", "agent payment protocol", "HTTP 402 payments", "machine to machine payments",
        "know your agent", "agent identity verification", "AI agent liability insurance",
        "stablecoin settlement", "stablecoin in local currency", "tokenized deposits", "deposit token",
        "purpose-bound money", "programmable money", "tokenized money market fund", "tokenized treasuries",
        "onchain credit scoring", "zero-knowledge KYC", "privacy-preserving KYC", "federated learning AML",
        "post-quantum cryptography banking", "voice AI agent banking", "browser-native AI agent",
        "AI-native core banking", "LLM trading benchmark", "AI trading agents evaluation",
        "onboarding fraud protection", "deepfake KYC attack", "real-time payment fraud model",
        "embedded lending", "open finance API",
    ],
}
# Русские формулировки тех же фраз. Зачем они здесь: Яндекс.Поиск и русские
# RSS-ленты (CNews, TAdviser, Хабр, vc.ru) стоят в сборе с самого начала, но
# спрашивали мы их английскими фразами — а русский индекс по «co-packaged
# optics» отдаёт те же англоязычные страницы, что и остальные источники.
# Отечественный материал в пул не попадал вовсе. Это перевод уже имеющихся
# фраз, а не новые темы: список тем не меняется, меняется язык запроса.
SEED_TERMS_RU: dict[str, str] = {
    "on-device inference runtime": "среда исполнения моделей на устройстве",
    "tinyML microcontroller inference": "вывод нейросети на микроконтроллере",
    "edge model distillation": "дистилляция моделей для периферийных устройств",
    "confidential computing at the edge": "конфиденциальные вычисления на периферии",
    "far edge micro data center": "микро-ЦОД на дальней периферии",
    "edge native orchestration": "оркестрация периферийных вычислений",
    "WebAssembly edge runtime": "среда исполнения WebAssembly на периферии",
    "5G network slicing for edge": "сетевые срезы 5G для периферийных вычислений",
    "private 5G industrial edge": "приватные сети 5G на производстве",
    "edge inference accelerator chip": "чип-ускоритель вывода на устройстве",
    "sensor fusion at the edge": "слияние данных датчиков на устройстве",
    "satellite edge computing": "периферийные вычисления на спутниках",
    "prompt injection defence": "защита от инъекции промптов",
    "AI red teaming automation": "автоматическое тестирование ИИ на атаки",
    "model watermarking provenance": "водяные знаки и происхождение моделей",
    "machine unlearning": "машинное разобучение",
    "AI agent sandboxing runtime": "песочница для ИИ-агентов",
    "AI bill of materials": "состав компонентов ИИ-системы",
    "guardrail models for agents": "модели-ограничители для ИИ-агентов",
    "adversarial robustness certification": "сертификация устойчивости к состязательным атакам",
    "training data poisoning detection": "обнаружение отравления обучающих данных",
    "confidential inference enclave": "конфиденциальный вывод в доверенной среде",
    "AI model supply chain security": "безопасность цепочки поставок ИИ-моделей",
    "deepfake liveness detection": "проверка живости против дипфейков",
    "industrial foundation model": "промышленная фундаментальная модель",
    "physics informed neural surrogate": "физически информированная суррогатная модель",
    "acoustic predictive maintenance": "акустическая диагностика оборудования",
    "reinforcement learning process control": "управление техпроцессом обучением с подкреплением",
    "vision language model defect detection": "поиск дефектов визуально-языковой моделью",
    "closed loop digital twin control": "управление по цифровому двойнику в замкнутом контуре",
    "self optimizing production scheduling": "самооптимизирующееся планирование производства",
    "few shot visual anomaly detection": "поиск аномалий по нескольким примерам",
    "generative design for manufacturing": "генеративное проектирование для производства",
    "AI controller on PLC": "ИИ-регулятор на программируемом контроллере",
    "industrial energy optimization AI": "оптимизация энергопотребления предприятия",
    "robotic foundation model assembly": "фундаментальная модель робота для сборки",
    "co-packaged optics AI cluster": "оптика в одном корпусе с коммутатором",
    "optical circuit switching datacenter": "оптическая коммутация каналов в дата-центре",
    "KV cache offloading inference": "выгрузка KV-кэша при инференсе",
    "liquid cooling AI rack": "жидкостное охлаждение стоек ИИ",
    "chiplet interconnect for inference": "чиплетный интерконнект для инференса",
    "GPU disaggregation over fabric": "дезагрегация графических ускорителей",
    "sovereign AI cloud": "суверенное ИИ-облако",
    "speculative decoding serving": "спекулятивное декодирование при инференсе",
    "photonic compute accelerator": "фотонный вычислительный ускоритель",
    "power capping AI datacenter": "ограничение мощности дата-центра ИИ",
    "distributed training over wide area": "распределённое обучение между дата-центрами",
    "inference scheduling scheduler": "планировщик инференса",
    "vision language action model": "визуально-языковая модель действия",
    "robot foundation model": "фундаментальная модель робота",
    "tactile sensing skin": "тактильная сенсорная кожа робота",
    "dexterous manipulation learning": "обучение ловкой манипуляции",
    "sim to real transfer robotics": "перенос обучения из симуляции в реальность",
    "teleoperation data collection": "сбор данных телеуправлением робота",
    "soft actuator artificial muscle": "мягкий привод искусственная мышца",
    "warehouse mobile manipulation": "мобильная манипуляция на складе",
    "robot fleet orchestration software": "управление парком роботов",
    "legged robot inspection": "шагающий робот для обхода и инспекции",
    "surgical microrobotics": "хирургическая микроробототехника",
    "humanoid whole body control": "управление всем телом гуманоида",
    "agentic payments": "агентные платежи",
    "stablecoin settlement rails": "расчёты на стейблкоинах",
    "know your agent": "знай своего агента",
    "proof of reserves attestation": "подтверждение резервов",
    "embedded lending infrastructure": "встроенное кредитование",
    "real-time payment fraud models": "антифрод платежей в реальном времени",
    "tokenized deposits": "токенизированные депозиты",
    "on-device transaction risk": "оценка риска операции на устройстве",
    "programmable money": "программируемые деньги",
    "open finance APIs": "открытые финансовые интерфейсы",
    "AI underwriting for SME credit": "ИИ-андеррайтинг кредитов малому бизнесу",
    "agent to agent payment protocol": "протокол платежей между ИИ-агентами",
}
# Сколько терминов самой модели оставляем, когда у области есть свой список:
# иначе четырнадцать общих фраз вытесняют узкие и смысл списка теряется.
LLM_TERMS_WITH_SEEDS = 12
MAX_TERMS = 20

# --- широкий список фраз ---------------------------------------------------
# Что выяснилось 21.09.2026. Потолок всего конвейера — не глубина выдачи и не
# состав источников, а ЧИСЛО И РАЗНООБРАЗИЕ поисковых фраз. Замер на шести
# областях датасета методологов, только бесплатные индексы (OpenAlex, arXiv,
# TechCrunch, RSS, Y Combinator, EPO), одни и те же глубины, менялся лишь
# список фраз:
#
#   20 фраз на область →   955 документов, сигналы присутствуют в 34 из 100
#   68 фраз на область → 3 886 документов, сигналы присутствуют в 47 из 100
#
# Для сравнения, поднятие глубины индексов с 5 до 30 документов на фразу при
# тех же двадцати фразах дало +2 сигнала. То есть дело не в том, сколько
# документов мы берём по фразе, а в том, что про целые подобласти направления
# мы не спрашиваем вовсе: двадцать фраз покрывают направление пятнами.
#
# Почему нельзя просто поднять MAX_TERMS. Фразы стоят разного. Бесплатным
# индексам лишняя фраза стоит один быстрый запрос; Google News — обращение из
# дневного запаса адреса (см. `sources/gnews.MAX_REQUESTS`), Яндекс.Поиску —
# 0,49 ₽. Поэтому список двухуровневый: узкий (`terms_en`, MAX_TERMS) идёт
# всюду, включая платные и ограниченные источники, широкий (`terms_wide`) —
# только в бесплатные индексы (`stage2.HARVEST_TERM_LIMIT`).
#
# Проверку по индексам широкие фразы не проходят намеренно: проверка стоит по
# запросу на фразу, а неподтверждённая фраза в бесплатном индексе стоит ровно
# один такой же запрос и просто ничего не находит. Платить дважды не за что.
WIDE_TERMS = int(os.getenv("WS_WIDE_TERMS") or 90)
# Сколько дополнительных заходов к модели делаем за фразами. Один заход даёт
# ~24 фразы; два доводят список до шести десятков. Четыре захода дают 75–98
# фраз, но отдача уже мала: частичный замер 21.09.2026 (финтех, роботы) дал
# +1 сигнал к двум заходам при вдвое большем времени сбора, поэтому по
# умолчанию их два. Переменная оставлена: на стенде с прогретым кэшем ширину
# можно поднять, не трогая код.
WIDE_ROUNDS = int(os.getenv("WS_WIDE_ROUNDS") or 2)

# --- пресс-формулировки ----------------------------------------------------
# Чего не хватало широкому списку. Замер 21.09.2026 (финтех, 655 собранных
# документов): из 17 сигналов заказчика в корпусе присутствовали 9, а у семи
# из восьми отсутствующих в нём не было НИ названия концепта, НИ единого
# упоминания компаний-исполнителей. То есть потолок был не в извлечении,
# а в сборе — таких документов мы просто не приносили.
#
# Почему. И узкий, и широкий списки строятся одним способом: модель называет
# подобласти направления своими словами («onboarding protection», «voice AI
# agents», «onchain scoring»). Пресса пишет иначе — событиями и принятыми
# в отрасли названиями ниш: «deepfake detection», «liveness check», «AI
# liability insurance», «core banking». Прямая проверка тех же семи сигналов
# в ленте новостей: по тематической формулировке не находится ничего, по
# пресс-формулировке — заметки отраслевых изданий с первой страницы.
#
# Отсюда отдельный шаг: у модели спрашивают не «термины по теме», а как об
# этой области ПИШУТ — заголовки отраслевых изданий за последний год, названия
# недавно появившихся продуктовых категорий и ниш, отраслевой жаргон. Вопрос
# другой — и ответ другой: на роботах тематические заходы дали «robotic
# gripper adaptive grasp» и «robotic arm kinematic calibration», пресс-шаг на
# том же запросе — «humanoid general purpose», «robotic safety certification»,
# «robotic fleet management».
#
# Что это дало (замер 21.09.2026, docs/methodology.md §6.3.1). На сохранённых
# корпусах шести областей широкий список стал находить 615 документов вместо
# 574, присутствие сигналов заказчика — 32 из ста вместо 30 по строгому
# критерию (40 вместо 37 по мягкому). На живом сборе теми источниками, куда
# широкий список доходит, документов стало 210 вместо 183.
#
# Сколько это стоит. Ровно один дополнительный вызов модели на запрос.
# В источники не уходит ни одного лишнего обращения: пресс-фразы живут
# только в широком списке, его потолок прежний (WIDE_TERMS), узкий список
# (`terms_en`, MAX_TERMS) не меняется вовсе — а именно он идёт в Google News,
# в Яндекс.Поиск и в венчурную прессу, у которых число фраз ограничено
# (`stage2.HARVEST_TERM_LIMIT`). Меняется СОСТАВ широкого списка: место
# занимают пресс-формулировки вместо хвоста тематических фраз.
# Проверку по индексам пресс-фразы не проходят по той же причине, что и
# остальной широкий список: проверка стоит обращение к индексу, а
# неподтверждённая фраза в бесплатном индексе стоит такое же обращение и
# просто ничего не находит.
PRESS_TERMS = int(os.getenv("WS_PRESS_TERMS") or 18)
# Сколько фраз просим у модели и сколько максимум проверяем по индексам:
# проверка стоит один запрос к индексу публикаций на фразу (и ещё один к
# новостям, если наука молчит), поэтому пул кандидатов ограничен.
TERM_CANDIDATES = 28
PROBE_LIMIT = 40
# Сколько новостей смотрим, когда ищем фразу в новостном индексе. Лента отдаёт
# до сотни заметок за один и тот же запрос, поэтому читать десять было
# самоограничением без выигрыша: сетевых обращений столько же, а рыночные
# фразы («co-packaged optics AI cluster») в первую десятку заголовков
# попадают редко и объявлялись несуществующими.
PROBE_NEWS_LIMIT = 30
# Сколько обращений к новостной ленте разрешено самой проверке фраз. Лента
# спрашивается только о фразах, которых не знает индекс публикаций, и таких
# на область единицы; потолок защищает от случая, когда молчит уже OpenAlex
# и в ленту уходит весь список. Часть общего потолка `sources/gnews`.
PROBE_NEWS_MAX = int(os.getenv("WS_PROBE_NEWS_MAX") or 8)
# Сколько неподтверждённых фраз доверяем платному веб-индексу (Яндекс.Поиск).
# Он третий и последний: к нему попадают только фразы, которых не знают ни
# индекс публикаций, ни новостная лента. Ограничение живёт в самом
# коннекторе (max_requests), поэтому расход предсказуем: 0,49 ₽ за фразу.
PROBE_WEB_MAX = 10
# Глубина окна для индекса публикаций — та же, что у признаков.
PROBE_YEARS = 8
# Меньше этого числа подтверждённых фраз — считаем, что проверка не
# состоялась (чаще всего это значит, что индекс не ответил): искать по
# непроверенным терминам модели лучше, чем не искать вовсе.
MIN_VERIFIED_TERMS = 4

# Слова-обёртки. RUBRIC_TAIL — хвост рубрики: слово, которое само по себе
# ничего не называет и превращает фразу в заголовок раздела обзора рынка.
# TERM_GENERIC — общие определения и оценки, из которых фраза состоять не
# может. Списки намеренно короткие: фильтр должен снимать очевидные рубрики,
# а не спорить с отраслевой терминологией.
RUBRIC_TAIL = {
    "technology", "technologies", "tech", "solution", "solutions", "system", "systems",
    "application", "applications", "platform", "platforms", "infrastructure", "software",
    "service", "services", "tool", "tools", "market", "markets", "industry", "industries",
    "sector", "sectors", "ecosystem", "landscape", "innovation", "innovations", "trend",
    "trends", "transformation", "modernization", "modernisation", "management",
    "integration", "optimization", "optimisation", "efficiency", "development",
    "research", "analytics", "automation", "digitalization", "digitalisation",
    "approach", "approaches", "framework", "frameworks", "architecture", "architectures",
    "strategy", "strategies", "initiative", "initiatives", "resources", "algorithms",
    "capabilities", "techniques", "products", "offerings", "use", "cases",
}
TERM_GENERIC = {
    "advanced", "smart", "intelligent", "modern", "new", "next", "generation", "digital",
    "green", "clean", "sustainable", "innovative", "emerging", "future", "high", "low",
    "based", "driven", "powered", "enabled", "native", "augmented", "assisted", "automated",
    "integrated", "scalable", "secure", "efficient", "effective", "improved", "enhanced",
    "ai", "ml", "artificial", "intelligence", "machine", "learning", "deep", "neural",
    "generative", "cloud", "big", "data", "for", "of", "in", "and", "the", "with", "to",
}

# Хвосты, которыми отрасль называет ПРОДУКТОВЫЕ КАТЕГОРИИ, а не разделы
# обзора рынка. Разница видна на паре «energy storage solutions» (раздел) и
# «spend management» (категория, под которой работают конкретные компании):
# «management», «automation», «analytics» в заголовке отраслевого издания
# стоят рядом с предметом («spend», «KYC», «warehouse»), а не вместо него.
# Поэтому фраза с таким хвостом снимается только тогда, когда в её голове
# нет ничего своего: «data management», «cloud automation», «AI analytics».
# Без этого исключения фильтр рубрик выбрасывал ровно те формулировки, ради
# которых заведён шаг пресс-фраз (`press_terms`).
# Список — подмножество RUBRIC_TAIL: слова, которых в RUBRIC_TAIL нет
# («detection», «orchestration», «monitoring»), фильтр и так не снимает.
# Применяется только к широкому списку (`is_rubric(..., categories=True)`):
# там фраза стоит один быстрый запрос к бесплатному индексу, а в узком она
# оплачивалась бы проверкой по индексам.
CATEGORY_TAIL = {
    "management", "automation", "analytics", "optimization", "optimisation",
    "integration",
}

_PAREN_RX = re.compile(r"\s*\([^()]*\)")


def clean_phrase(term: str) -> str:
    """Фраза в том виде, в каком её можно искать дословно.

    Скобочные расшифровки («high-voltage direct current (HVDC) transmission»)
    ломают поиск по точной фразе — в документах пишут либо одно, либо другое,
    но не вместе со скобками. Остальное — обычная нормализация пробелов и
    кавычек; регистр сохраняем, он нужен в интерфейсе.
    """
    out = _PAREN_RX.sub(" ", str(term or ""))
    return " ".join(out.replace('"', " ").replace("«", " ").replace("»", " ").split()).strip(" ,.;:-")


def is_rubric(term: str, topic_words: tuple[str, ...] = (),
              categories: bool = False) -> bool:
    """Рубрика ли это — раздел обзора рынка, а не название технологии.

    Достаточно любого из трёх признаков:
      * одно слово или больше шести — по такой фразе не ищут: одно слово
        вернёт всю отрасль, шесть и больше — это уже предложение;
      * все слова — обёртки и слова самого направления («ai powered
        solutions», «energy tech»);
      * короткая фраза (2–3 слова) кончается хвостом рубрики, а перед ним
        стоит либо ничего значащего, либо слово направления: «energy storage
        solutions», «smart grid technologies», «metamaterials applications».
        Длинные фразы так не отсекаем: там обёртка обычно уточняет реальный
        предмет — «robot fleet orchestration software».

    `categories` — снисхождение к продуктовым категориям прессы: хвосты из
    CATEGORY_TAIL («spend management», «KYC automation») снимаются только
    тогда, когда в голове фразы нет ничего своего («data management»,
    «cloud automation»). Включается ТОЛЬКО для широкого списка, который
    уходит в бесплатные индексы. В пуле кандидатов узкого списка оно стоило
    бы денег: каждая оставленная там фраза проверяется по индексам, то есть
    тратит кредиты OpenAlex, а при их молчании — обращение к Google News или
    рубль за веб-поиск.
    """
    words = normalize(clean_phrase(term)).split()
    if len(words) < 2 or len(words) > 6:
        return True
    filler = TERM_GENERIC | RUBRIC_TAIL | {w for t in topic_words for w in normalize(t).split()}
    if all(w in filler for w in words):
        return True
    if len(words) > 3 or words[-1] not in RUBRIC_TAIL:
        return False
    head = words[:-1]
    if categories and words[-1] in CATEGORY_TAIL:
        return all(w in filler for w in head)
    return len(words) == 2 or any(w in filler for w in head)


# --- проверка фраз по индексам --------------------------------------------
# «Точная фраза должна встречаться»: фразы, которой нет ни в научном, ни в
# новостном индексе, в отрасли не существует — искать по ней нечего, а в
# выдачу она всё равно не попадёт (технологии извлекаются из документов).
# Проверка идёт в два захода, чтобы не тратить лишние запросы: сначала
# OpenAlex (один запрос на фразу, фразовый фильтр, ответ ложится в тот же
# дисковый кэш, из которого потом берутся признаки), и только если наука
# молчит — Google News: «stablecoin settlement rails» или «liquid cooling AI
# rack» живут в новостях, а не в статьях. Ответ агрегатора перепроверяем
# локально (`has_phrase`): он часто игнорирует кавычки и отдаёт заметки, где
# есть отдельные слова, но нет самой фразы.

INDEX_SCIENCE = "OpenAlex"
INDEX_MARKET = "Google News"
INDEX_WEB = "Яндекс.Поиск"

_probe_sources: dict | None = None


def probe_sources() -> dict:
    """Коннекторы для проверки фраз; создаются один раз на процесс."""
    global _probe_sources
    if _probe_sources is None:
        out: dict = {}
        try:
            from .sources.openalex_src import OpenAlexSource
            out[INDEX_SCIENCE] = OpenAlexSource()
        except Exception as e:      # noqa: BLE001 — без индекса проверка просто не состоится
            log.warning("индекс публикаций недоступен для проверки фраз: %s", e)
        try:
            # Только английская лента: термины английские, русская лента к ним
            # добавляет второй запрос и ничего не подтверждает.
            from .sources.gnews import GoogleNews
            # Свой маленький подбюджет: проверка фраз идёт ПЕРЕД сбором, и без
            # него сорок непроверенных фраз выбрали бы весь дневной запас
            # адреса, а собирать документы и подтверждать кандидатов было бы
            # уже нечем. Общий потолок источника при этом действует всегда.
            out[INDEX_MARKET] = GoogleNews(languages=("en",), max_requests=PROBE_NEWS_MAX)
        except Exception as e:      # noqa: BLE001
            log.warning("новостной индекс недоступен для проверки фраз: %s", e)
        try:
            # Третий индекс — русский веб-поиск, и он здесь не ради русского
            # языка, а ради самого факта существования фразы. Индекс публикаций
            # знает академические обороты, новостная лента — заголовки; узкая
            # рыночная фраза, о которой написали два отраслевых блога, не
            # попадает ни туда, ни туда и объявлялась выдумкой. Обращения
            # платные (0,49 ₽), поэтому коннектор создаётся со своим потолком
            # PROBE_WEB_MAX и сам молчит, когда потолок исчерпан.
            from .sources.yandex_search import YandexSearch
            web = YandexSearch(max_requests=PROBE_WEB_MAX)
            if web.enabled:
                out[INDEX_WEB] = web
        except Exception as e:      # noqa: BLE001
            log.warning("веб-индекс недоступен для проверки фраз: %s", e)
        _probe_sources = out
    return _probe_sources


def reset_news_budget() -> None:
    """Открыть заново потолок обращений к новостной ленте — на каждый запрос.

    Коннектор считает обращения в окне в четверть часа (на случай, если его
    зовут мимо разбора запроса), а нам нужен потолок НА ПОЛЬЗОВАТЕЛЬСКИЙ
    ЗАПРОС: сервис живёт неделями, и без сброса второй запрос жюри остался бы
    вовсе без живых новостей. Сам потолок при этом не меняется, поэтому расход
    на один запрос предсказуем и адрес защищён.
    """
    try:
        from .sources.gnews import reset_budget
        reset_budget()
    except Exception as e:      # noqa: BLE001 — счётчик не должен ронять запрос
        log.warning("бюджет новостной ленты не сброшен: %s", e)


def reset_science_budget() -> None:
    """Открыть заново потолок кредитов OpenAlex — на каждый запрос.

    Тот же смысл, что у новостной ленты, только бережём не репутацию адреса,
    а кошелёк: в ночь на 21.09.2026 прогоны выбрали и дневной лимит ключа
    (10 000 кредитов), и предоплату в 10 $. Счётчик общий на процесс — через
    индекс OpenAlex ходят и клиент публикаций, и коннектор arXiv, и эта самая
    проверка фраз.
    """
    try:
        from .openalex import reset_budget
        reset_budget()
    except Exception as e:      # noqa: BLE001 — счётчик не должен ронять запрос
        log.warning("бюджет OpenAlex не сброшен: %s", e)


def reset_web_probe() -> None:
    """Открыть потолок платного веб-индекса заново — на каждый разбор запроса.

    Коннектор считает обращения в окне в четверть часа, а нам нужен потолок
    НА ЗАПРОС: сервис живёт долго, и без этого второй запрос подряд остался бы
    без третьего индекса. Потолок (PROBE_WEB_MAX) при этом не меняется, поэтому
    расход на один пользовательский запрос по-прежнему предсказуем.
    """
    web = probe_sources().get(INDEX_WEB)
    reset = getattr(web, "reset", None)
    if callable(reset):
        try:
            reset()
        except Exception as e:      # noqa: BLE001 — счётчик не должен ронять запрос
            log.warning("счётчик веб-индекса не сброшен: %s", e)


def probe_enabled() -> bool:
    """WS_TERMS_PROBE=0 выключает проверку: офлайн-прогоны и тесты без сети."""
    return (os.getenv("WS_TERMS_PROBE") or "1").strip().lower() not in ("0", "false", "no", "off")


def probe_years(end_year: int | None = None) -> list[int]:
    end = end_year or date.today().year
    return list(range(end - PROBE_YEARS + 1, end + 1))


# Служебные слова фразы: по ним совпадение не проверяется, потому что в
# заголовке их переставляют и выбрасывают («co-packaged optics FOR AI
# clusters»). Список намеренно короткий — только предлоги и артикли.
PHRASE_GLUE = {"a", "an", "the", "of", "for", "in", "on", "to", "and", "or", "with", "at",
               "from", "by", "as", "into", "over", "under", "via", "using", "based"}


def phrase_words(term: str) -> list[str]:
    """Содержательные слова фразы — без предлогов и артиклей."""
    return [w for w in normalize(term).split() if w not in PHRASE_GLUE]


def mentions_phrase(text: str, term: str) -> bool:
    """Говорит ли документ об этой фразе.

    Две меры, и обе нужны. Точная фраза — сильная: так пишут, когда термин
    уже устоялся. Но рыночная фраза в заголовке почти всегда разорвана
    («liquid cooling for AI racks», «co-packaged optics in AI clusters»), и
    требование дословности объявляло такие фразы несуществующими — то есть
    отсеивало ровно те формулировки, ради которых этот шаг и нужен. Поэтому
    второй мерой считаем присутствие ВСЕХ содержательных слов фразы в одном
    документе, в любом порядке. Она заметно мягче дословной, но не мягкая:
    выдуманная фраза («quantum grid teleportation») всеми словами сразу в
    одном заголовке не встречается. Фразу из одного содержательного слова
    проверяем только дословно — иначе проверка вырождается.
    """
    if has_phrase(text, phrase_forms(term)):
        return True
    need = phrase_words(term)
    if len(need) < 2:
        return False
    return all(has_phrase(text, phrase_forms(w)) for w in need)


def index_hits(term: str, sources: dict | None = None) -> dict[str, int]:
    """Сколько документов с этой фразой нашли индексы: {индекс: документов}.

    Индексы опрашиваются по очереди и только до первого ответа: подтверждения
    хватает одного, а каждое лишнее обращение — это либо лимит новостной
    ленты, либо рубль за веб-поиск.
    """
    term = clean_phrase(term)
    if len(term) < 3:
        return {}
    src = probe_sources() if sources is None else sources
    hits: dict[str, int] = {}
    science = src.get(INDEX_SCIENCE)
    if science is not None:
        try:
            n = sum(int(v) for v in science.year_counts(term, probe_years()).values())
        except Exception as e:      # noqa: BLE001 — недоступный индекс не должен ронять запрос
            log.warning("проверка фразы «%s» по индексу публикаций: %s", term, e)
            n = 0
        if n > 0:
            hits[INDEX_SCIENCE] = n
    market = src.get(INDEX_MARKET)
    if not hits and market is not None:
        try:
            docs = market.search(term, PROBE_NEWS_LIMIT)
        except Exception as e:      # noqa: BLE001
            log.warning("проверка фразы «%s» по новостному индексу: %s", term, e)
            docs = []
        n = sum(1 for d in docs if mentions_phrase(f"{d.title} {d.snippet}", term))
        if n > 0:
            hits[INDEX_MARKET] = n
    web = src.get(INDEX_WEB)
    if not hits and web is not None:
        # Веб-поиск спрашиваем русской формулировкой, если она уже известна:
        # именно ею мы потом пойдём в этот индекс за документами, и проверять
        # надо тот запрос, который будет задан.
        query = ru_form(term) or term
        try:
            docs = web.search(query, PROBE_NEWS_LIMIT)
        except Exception as e:      # noqa: BLE001
            log.warning("проверка фразы «%s» по веб-индексу: %s", term, e)
            docs = []
        # Само число ответов здесь ничего не значит: веб-поиск на любой, даже
        # бессмысленный запрос отдаёт полную страницу («quantum grid
        # teleportation» → восемь ссылок про квантовую телепортацию и про
        # релейную защиту сети). Поэтому страницы проверяются так же, как
        # заголовки новостной ленты: документ засчитывается, только если в нём
        # есть сама фраза или все её содержательные слова.
        n = sum(1 for d in docs if mentions_phrase(f"{d.title} {d.snippet}", query))
        if n > 0:
            hits[INDEX_WEB] = n
    return hits


def frequent_words(terms: list[str], share: float = 0.3, least: int = 3) -> tuple[str, ...]:
    """Слова, повторяющиеся у трети фраз, — это слова самого направления.

    Тег направления («energy tech») не перечисляет всех его слов, а рубрику
    узнают именно по ним: «energy storage solutions», «payment processing
    systems». Слово считается словом области, если встречается не меньше чем
    у `least` фраз и не меньше чем у `share` от их числа.
    """
    if len(terms) < least:
        return ()
    counts: dict[str, int] = {}
    for t in terms:
        for w in set(normalize(t).split()):
            counts[w] = counts.get(w, 0) + 1
    need = max(least, int(len(terms) * share))
    return tuple(sorted(w for w, n in counts.items() if n >= need and w not in TERM_GENERIC))


def phrases(items) -> list[str]:
    """Список фраз из ответа модели: строки или объекты {"phrase", "kind"}.

    Поле `kind` («метод», «устройство», «протокол»…) в промпте есть не ради
    ответа, а ради самой модели: назвать носителя для рубрики нечем, и это
    заметно сокращает число рубрик в ответе. Нам из объекта нужна только фраза.
    """
    out: list[str] = []
    for it in items if isinstance(items, list) else []:
        raw = (it.get("phrase") or it.get("term") or "") if isinstance(it, dict) else it
        phrase = clean_phrase(raw) if isinstance(raw, str) else ""
        if phrase:
            out.append(phrase)
    return out


def phrase_pairs(items) -> list[tuple[str, str]]:
    """Пары «английская фраза — русская формулировка» из ответа модели.

    Модель отвечает объектами {"phrase", "phrase_ru", "kind"}; строку без
    перевода принимаем как пару с пустой русской частью, иначе старый формат
    ответа (и заглушки тестов) ронял бы шаг целиком.
    """
    out: list[tuple[str, str]] = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            raw = it.get("phrase") or it.get("term") or ""
            ru = it.get("phrase_ru") or it.get("ru") or ""
        else:
            raw, ru = it, ""
        phrase = clean_phrase(raw) if isinstance(raw, str) else ""
        if phrase:
            out.append((phrase, clean_phrase(ru) if isinstance(ru, str) else ""))
    return out


# --- русские формулировки фраз --------------------------------------------
# Зачем нужен общий словарь. Русскую формулировку придумывает шаг «поисковые
# термины» (тем же запросом, без лишнего обращения к модели), а нужна она
# ниже по течению — в сборе документов, где по-русски спрашивают Яндекс.Поиск
# и русские RSS-ленты. Разбор запроса и сбор разделены слоями, поэтому пары
# живут здесь как обычный кэш: ключ — сама английская фраза, значение — её
# русская формулировка. Ключ уникален сам по себе, поэтому параллельные
# запросы друг другу не мешают: одинаковая фраза получает одинаковый перевод.
RU_FORMS_MAX = 2000
_ru_forms: dict[str, str] = {}
_ru_lock = threading.Lock()


def remember_ru(term: str, ru: str) -> None:
    """Запомнить русскую формулировку фразы (пустую — не запоминаем).

    При переполнении вытесняем САМЫЕ СТАРЫЕ записи, а не чистим словарь
    целиком. Прежний `clear()` на пороге стирал формулировки ИДУЩЕГО запроса:
    при двух воркерах запрос B, дойдя до порога на шаге «поисковые термины»,
    оставлял запрос A, ещё не дошедший до сбора документов, без русских фраз —
    Яндекс.Поиск и русские ленты получали английские, отечественный материал
    в пул не попадал, и в логе об этом не было ни слова. При ~60–70 фразах на
    запрос порог достигается примерно каждые 30 запросов, то есть за две
    недели экспертизы — не раз.
    """
    key, value = _key(term), clean_phrase(ru)
    if not key or not value or not has_cyrillic(value):
        return
    with _ru_lock:
        # Обновление формулировки не делает её «свежей» по порядку вставки,
        # поэтому сначала убираем старую позицию ключа.
        _ru_forms.pop(key, None)
        _ru_forms[key] = value
        while len(_ru_forms) > RU_FORMS_MAX:
            _ru_forms.pop(next(iter(_ru_forms)))


def ru_form(term: str) -> str:
    """Русская формулировка фразы: от модели или из заготовки области."""
    key = _key(term)
    if not key:
        return ""
    with _ru_lock:
        known = _ru_forms.get(key)
    if known:
        return known
    for seed, ru in SEED_TERMS_RU.items():
        if _key(seed) == key:
            return ru
    return ""


def ru_forms(terms) -> list[str]:
    """Русские формулировки списка фраз, без дублей и пустых."""
    out: list[str] = []
    seen: set[str] = set()
    for t in terms or []:
        ru = ru_form(t)
        k = _key(ru)
        if ru and k not in seen:
            seen.add(k)
            out.append(ru)
    return out


def has_cyrillic(text: str) -> bool:
    """Есть ли в строке кириллица — по этому признаку выбирается индекс."""
    return bool(_CYRILLIC_RX.search(str(text or "")))


_CYRILLIC_RX = re.compile(r"[\u0400-\u04FF]")


def _key(term: str) -> str:
    """Ключ сравнения фраз: регистр и лишние пробелы не создают дублей."""
    return " ".join(str(term or "").lower().split())


def _unique(terms) -> list[str]:
    """Фразы без дублей, в исходном порядке; пустые выброшены."""
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        phrase = clean_phrase(t)
        k = _key(phrase)
        if k and k not in seen:
            seen.add(k)
            out.append(phrase)
    return out


def verify_terms(terms: list[str], probe=None, workers: int = 8) -> list[dict]:
    """[{term, hits, indexes}] в исходном порядке; hits = 0 — фраза не подтверждена.

    Порядок сохраняем: он определяет, какие фразы попадут в поиск при
    обрезке по MAX_TERMS, а выдача обязана быть воспроизводимой.
    """
    check = probe or index_hits
    if not terms:
        return []

    def one(term: str) -> dict:
        try:
            hits = check(term) or {}
        except Exception as e:      # noqa: BLE001
            log.warning("проверка фразы «%s» не удалась: %s", term, e)
            hits = {}
        return {"term": term, "hits": sum(int(v) for v in hits.values()),
                "indexes": sorted(k for k, v in hits.items() if int(v) > 0)}

    from concurrent.futures import ThreadPoolExecutor
    # Привязка к прогону обязательна. `index_hits` ходит в OpenAlex, Google News
    # и ПЛАТНЫЙ Яндекс.Поиск, а `contextvars` в потоки пула не наследуются, и
    # без `bind` расход проверки фраз списывался с процессного счётчика: в
    # бюджет запроса он не попадал, потолки его не видели, а в `stats["расход"]`,
    # который читает жюри, стояло «Яндекс.Поиск: 0 обращений» при фактических
    # десяти (≈4,9 ₽ за запрос).
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(terms)))) as ex:
        return list(ex.map(runctx.bind(one), terms))


class StepCancelled(RuntimeError):
    """Шаг отменён по времени (`LLM.cancel_after` или `cancel_at` вызова):
    новых обращений к модели не делаем. Отдельный тип — вызывающий обязан
    отличать «модель не ответила» от «мы не стали спрашивать»."""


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
    # Время (`time.time()`), после которого новых вызовов модели не делаем.
    # Это кооперативная отмена шага: `Future.cancel()` не останавливает уже
    # запущенный поток, и брошенные после бюджета карточки продолжали ходить
    # в модель — по коду `complete` до ~490 с на карточку в шесть потоков.
    # Цена этого не в токенах, а в квоте каталога (10 одновременных сессий
    # генерации): шесть брошенных потоков на минуты закрывали её СЛЕДУЮЩЕМУ
    # запросу жюри, и тот получал 429 на всех шагах. Отметка снимается не
    # концом шага, а концом запроса: брошенный поток обязан увидеть её и
    # после того, как ответ уже отдан.
    cancel_after: float | None = None

    def __post_init__(self) -> None:
        # Счётчик провалов шага извлечения: сколько пакетов документов модель
        # не разобрала и сколько документов из-за этого не участвовали в
        # извлечении кандидатов. Раньше это терялось молча (рекурсия деления
        # пакета останавливается на трёх документах и возвращает пустой
        # список) — а документ, не дошедший до извлечения, это потенциально
        # не найденный сигнал. Отчёт о прогоне обязан это показывать.
        self.extract_stats: dict[str, int] = {"пакетов": 0, "не разобрано пакетов": 0,
                                              "документов потеряно": 0}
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
                 temperature: float = 0.0, use_cache: bool = True,
                 valid=None, timeout: float | None = None,
                 cancel_at: float | None = None, retry_transport: bool = True) -> str:
        """Один вызов модели с кэшем, повторами и переходом на запасную модель.

        `timeout` — предел ожидания ответа на ЭТОМ шаге вместо общего
        `WS_LLM_TIMEOUT_S`: шагу гипотез аналитика крупная модель отвечает
        несколькими тысячами токенов, и минутного предела карточек ему мало.

        `cancel_at` — отметка отмены ЭТОГО вызова (`time.time()`), в дополнение
        к общей `cancel_after`: после неё ни повтора, ни перехода на запасную
        модель не будет (`StepCancelled`). Нужна шагу извлечения, который идёт
        параллельно генерации гипотез и общей отметкой пользоваться не может.

        `retry_transport` — повторять ли ту же модель после ошибки транспорта
        (обрыв соединения, таймаут рукопожатия или чтения). По умолчанию да:
        обычно это протухшее соединение из пула, и повтор по новому соединению
        помогает. Шаг карточек ставит False: у него бюджет времени, а обрыв
        на холодном прогоне 24.09.2026 («Connection reset by peer», «handshake
        timed out») повторялся и на второй попытке — переход на запасную
        модель сразу дешевле повтора, который стоит до `WS_LLM_TIMEOUT_S`.

        `valid` — проверка полезности ответа (`текст → bool`). Нужна, чтобы
        НЕГОДНЫЙ ответ не попадал в кэш и не брался из него: ответ, прошедший
        HTTP-проверку, но не разбираемый как JSON (отказ модели «Я не могу
        обсуждать эту тему…», обрыв по лимиту токенов, проза вокруг), — это
        не данные. Пролежав в кэше 30 суток, он делает сбой вечным, а на шаге
        извлечения ещё и молча теряет до трёх документов на каждый такой
        пакет. Поэтому: негодный ответ не пишется в кэш, негодная запись,
        найденная в кэше, удаляется, и повтор идёт СРАЗУ на запасную модель —
        при `temperature=0` та же модель на тот же текст ответит так же,
        и повторять её бессмысленно.
        """
        model = self.model_for(step)
        t0 = time.time()
        cached = use_cache and cache_enabled()
        key = cache_key(model, step, system, user, max_tokens, temperature) if cached else ""
        if cached:
            hit = cache_read(key)
            if hit is not None and valid is not None and not valid(hit["text"]):
                # Запись прошлых версий сервиса (до проверки перед записью)
                # или порченый файл: убираем и спрашиваем модель заново.
                log.warning("шаг «%s»: в кэше негодный ответ — убираю запись", step)
                cache_drop(key)
                hit = None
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
        junk = ""                    # последний ответ, не прошедший `valid`
        for n, current in enumerate(chain):
            if n:
                log.warning("шаг «%s»: модель %s не ответила (%s) — перехожу на запасную %s",
                            step, model_id(model), str(last)[:120], model_id(current))
            url, body = self._request(current, system, user, max_tokens, temperature)
            for attempt in range(RETRIES):
                # Проверка стоит перед КАЖДЫМ обращением, а не один раз на
                # вызов: отменённый шаг не должен ни повторять попытку, ни
                # переходить на запасную модель. Кэш при этом читается и после
                # отмены (он выше и стоит миллисекунды, а не сессию каталога).
                marks = [m for m in (self.cancel_after, cancel_at) if m is not None]
                if marks and time.time() >= min(marks):
                    raise StepCancelled(f"шаг «{step}» отменён: бюджет времени шага исчерпан")
                try:
                    r = client().post(url, json=body,
                                      headers={"Authorization": f"Api-Key {self.api_key}"},
                                      **({"timeout": float(timeout)} if timeout else {}))
                    r.raise_for_status()
                    text, tin, tout, version = read_answer(transport_of(current), r.json())
                    if version:
                        self.model_versions[model_id(current)] = version
                    # Вызов состоялся и токены списаны — в логе он обязан быть
                    # даже тогда, когда ответ оказался негодным.
                    self.calls.append(CallLog(
                        step=step, model=display_name(current, version),
                        tokens_in=tin, tokens_out=tout,
                        latency_ms=int((time.time() - t0) * 1000)))
                    if valid is not None and not valid(text):
                        junk = text
                        last = ValueError("ответ не разбирается")
                        log.warning("LLM «%s» (%s): ответ не разбирается (%s) — в кэш не кладу",
                                    step, model_id(current), strip_thinking(text)[:80])
                        break        # та же модель при temperature=0 ответит так же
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
                    # Ошибка транспорта — это, как правило, протухшее соединение
                    # из общего пула: клиент переустанавливаем, чтобы повтор шёл
                    # по новому соединению, а не повторял ту же ошибку. Ответ
                    # сервиса (429, 5xx) клиента не портит и его не трогает.
                    if isinstance(e, (httpx.TransportError, RuntimeError)):
                        reset_client(str(e)[:80])
                    if isinstance(e, httpx.TransportError) and not retry_transport:
                        # Обрыв соединения на шаге с бюджетом времени: не
                        # повторяем, а сразу идём к следующей модели цепочки.
                        break
                    if attempt + 1 < RETRIES:
                        time.sleep(RETRY_SLEEP_S * (attempt + 1))
        if junk:
            # Все модели цепочки ответили негодным: отдаём последний текст —
            # вызывающий (`complete_json`) сообщит, что именно пришло. В кэш
            # он не попал, поэтому повтор запроса спросит модель заново.
            return junk
        raise RuntimeError(f"LLM недоступна на шаге «{step}»: {last}")

    def complete_json(self, step: str, system: str, user: str, max_tokens: int = 3000,
                      use_cache: bool = True, valid=None, timeout: float | None = None,
                      cancel_at: float | None = None, retry_transport: bool = True):
        """Ответ модели, разобранный как JSON.

        Проверка разбора передаётся в `complete`: негодный ответ не должен ни
        попасть в кэш, ни быть взятым из него (см. `complete`). `valid` —
        дополнительная проверка поверх разбора (например, «список не пуст»):
        ответ, прошедший JSON, но бесполезный по содержанию, — тоже не данные.
        """
        def годен(text: str) -> bool:
            return is_json_answer(text) and (valid is None or bool(valid(text)))

        text = self.complete(step, system, user, max_tokens, use_cache=use_cache,
                             valid=годен, timeout=timeout, cancel_at=cancel_at,
                             retry_transport=retry_transport)
        try:
            return json_of(text)
        except ValueError as e:
            raise ValueError(f"LLM не вернула JSON на шаге «{step}»: {text[:200]}") from e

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

    TERMS_SYSTEM = """Ты аналитик технологического скаутинга. Тебе называют
технологическое направление; предложи английские ПОИСКОВЫЕ ФРАЗЫ, по которым
в открытых источниках находят зарождающиеся технологии этого направления.

Нужны не рубрики направления, а узкие названия конкретных технических
решений. У каждой фразы обязан быть носитель: метод, устройство, протокол,
материал, архитектура или класс продукта, который кто-то сделал и описал.

Проверь каждую фразу двумя вопросами и выброси её, если ответ «нет»:
1) Можно ли под этой фразой представить одну конкретную статью, патент или
   стартап, а не раздел обзора рынка? «smart grid technology», «digital
   payments», «robotics solutions», «precision medicine» — это разделы
   обзора, такие фразы запрещены.
2) Есть ли в фразе слово, называющее сам механизм — что именно устроено
   по-новому? «energy storage systems» — нет (область плюс обёртка),
   «solid state sodium battery» — да; «AI-driven fraud detection» — нет,
   «graph neural network for card fraud» — да.

Ещё правила:
- 18–24 фразы по 2–5 английских слов;
- примерно половина — как пишут в заголовках препринтов и патентов,
  половина — как пишут в новостях о раундах стартапов;
- фраза должна существовать в отрасли: каждую мы проверяем по индексу
  публикаций, по новостной ленте и по веб-поиску, и фразы, которой там нет,
  в поиск не попадут;
- не используй слова-обёртки: technology, technologies, solutions, systems,
  applications, platform, infrastructure, market, industry, innovation,
  trends, management, development, tools;
- не повторяй само направление и его синонимы;
- не бери зрелые массовые темы, которым больше десяти лет;
- к каждой фразе добавь phrase_ru — как об этом написали бы по-русски
  в отраслевом издании или в блоге (не побуквенный перевод, а принятая
  формулировка: «liquid cooling AI rack» → «жидкостное охлаждение стоек ИИ»).
  Этой фразой мы пойдём в русский поиск, поэтому она должна быть такой,
  какую реально набирают, а не калькой с английского.

Верни ТОЛЬКО JSON:
{"terms_en": [{"phrase": "английская фраза",
               "phrase_ru": "русская формулировка той же вещи",
               "kind": "метод|устройство|протокол|материал|архитектура|класс продукта"}]}"""

    def search_terms(self, topic_ru: str, topic_en: str, text: str,
                     hint: list[str] | tuple[str, ...] = ()) -> list[str]:
        """Узкие английские фразы для поиска — отдельный шаг со своей моделью.

        Шаг вынесен из разбора запроса по двум причинам. Во-первых, у него
        другая модель: разбор определяет область и русское название (их берёт
        классификатор, и ответ обязан быть воспроизводимым), а фразы лучше
        предлагает та же модель, что извлекает технологии из документов.
        Во-вторых, его отказ не должен ронять запрос: вызывающий код ловит
        исключение и остаётся с терминами разбора.

        `hint` — заготовленный список области, если она из шести известных:
        он идёт в промпт образцом нужной узости (и отдельно добавляется в
        пул кандидатов уже в `parse_query`).
        """
        lines = [f"Направление: {topic_ru}" + (f" ({topic_en})" if topic_en else ""),
                 f"Запрос пользователя: «{text}»."]
        if hint:
            lines.append("Образец нужной узости для этой области (не повторяй их, "
                         "предложи другие): " + "; ".join(hint[:8]) + ".")
        data = self.complete_json("поисковые термины", self.TERMS_SYSTEM,
                                  "\n".join(lines), max_tokens=2600)
        items = data.get("terms_en", data) if isinstance(data, dict) else data
        pairs = phrase_pairs(items)
        # Русские формулировки запоминаем здесь, а нужны они в сборе
        # документов: по-русски спрашиваются Яндекс.Поиск и русские ленты.
        for en, ru in pairs:
            remember_ru(en, ru)
        return [en for en, _ in pairs]

    TERMS_MORE_SYSTEM = """Ты аналитик технологического скаутинга. Тебе называют
направление и СПИСОК УЖЕ ВЗЯТЫХ поисковых фраз. Предложи ДРУГИЕ узкие английские
фразы — про те подобласти направления, которых в списке нет вовсе.

Правила те же: 2–5 английских слов; у фразы есть носитель (метод, устройство,
протокол, материал, архитектура, класс продукта); никаких рубрик и слов-обёрток
(technology, technologies, solutions, systems, applications, platform,
infrastructure, market, industry, innovation, trends, management, tools);
не повторяй само направление и его синонимы.

Главное требование — НЕПОХОЖЕСТЬ на уже взятое. Если взятая фраза про оптику
в дата-центре, новая не должна быть про оптику: иди в соседние слои
направления — материалы, чипы, протоколы, средства разработки, эксплуатация
и обслуживание, безопасность, отраслевые применения, экономика владения,
измерения и метрики, стандарты и сертификация.

Дай 24 фразы. К каждой добавь phrase_ru — как об этом написали бы по-русски
в отраслевом издании.

Верни ТОЛЬКО JSON:
{"terms_en": [{"phrase": "английская фраза",
               "phrase_ru": "русская формулировка той же вещи"}]}"""

    def wide_terms(self, topic_ru: str, topic_en: str, text: str,
                   taken: list[str], rounds: int = WIDE_ROUNDS,
                   limit: int = WIDE_TERMS) -> list[str]:
        """Широкий список фраз: к уже взятым добавляем соседние подобласти.

        Заходы идут по очереди, и каждый следующий видит ВСЁ, что набрано:
        только так модель перестаёт кружить вокруг одних и тех же подобластей.
        Параллельно их не пустить — тогда оба захода исключают одно и то же
        и повторяют друг друга.

        Отказ любого захода не роняет запрос: остаёмся с тем, что уже есть.
        """
        wide = _unique(taken)
        for step in range(max(0, int(rounds))):
            if len(wide) >= limit:
                break
            lines = [f"Направление: {topic_ru}" + (f" ({topic_en})" if topic_en else ""),
                     f"Запрос пользователя: «{text}».",
                     f"Уже взято ({len(wide)}): " + "; ".join(wide) + "."]
            try:
                data = self.complete_json("поисковые термины", self.TERMS_MORE_SYSTEM,
                                          "\n".join(lines), max_tokens=2600)
            except Exception as e:      # noqa: BLE001 — заход необязательный
                log.warning("широкий список фраз, заход %d, не удался: %s", step + 1, e)
                break
            items = data.get("terms_en", data) if isinstance(data, dict) else data
            pairs = phrase_pairs(items)
            for en, ru in pairs:
                remember_ru(en, ru)
            before = len(wide)
            wide = _unique(wide + [en for en, _ in pairs])
            if len(wide) == before:
                break                   # модель повторилась — дальше смысла нет
        return wide[:limit]

    # Примеры в промпте взяты из логистики и энергетики намеренно: направления
    # запроса они не касаются, поэтому показывают ФОРМУ ответа («короткое имя
    # ниши»), а не подсказывают содержание. Пример из той же области, что и
    # запрос, модель просто повторяет — и список сужается до подсказанного.
    PRESS_SYSTEM = """Ты редактор отраслевого издания, которое пишет об этом
направлении. Тебе называют направление и список уже взятых поисковых фраз —
их составлял аналитик, и написаны они обобщённо, «по теме». Нужны другие
фразы: те, которыми об этой области пишут САМИ ИЗДАНИЯ.

Ответь себе на два вопроса и собери фразы из ответов:
1) какими словами выходили заголовки отраслевых новостей этого направления
   за последний год — про запуски, раунды, партнёрства, новые продукты?
   Бери из заголовка не событие («raises», «launches», «partners»), а то,
   ЧТО делает компания: в логистике это было бы «cold chain monitoring»,
   в энергетике — «grid balancing services»;
2) какие продуктовые категории и ниши в этой области появились за последние
   год-два и уже получили собственное название — то, которым их называют
   инвесторы, отраслевые каталоги и сами компании на своих сайтах.

Правила:
- 2–4 английских слова; фраза должна быть узнаваемым названием ниши,
  продуктовой категории или отраслевым жаргоном, а не описанием предмета;
- пиши так, как стоит в заголовке, а не как в названии статьи или патента:
  короткое имя ниши, а не предложение с уточнениями;
- каждая фраза — про ДРУГУЮ нишу; однотипный ряд, где меняется одно слово
  («X automation», «Y automation», «Z automation»), не годится;
- не бери зрелые массовые категории, о которых пишут десятый год подряд:
  нужны те, что появились недавно и ещё не стали общим местом;
- не используй слова-обёртки (technology, technologies, solutions, systems,
  applications, platform, infrastructure, market, industry, innovation,
  trends, tools) и не повторяй само направление и его синонимы;
- не повторяй уже взятые фразы и не пересказывай их другими словами —
  нужна ДРУГАЯ формулировка того, о чём пишет пресса, а не перевод старых;
- к каждой фразе добавь phrase_ru — как эту нишу называют в русских
  отраслевых изданиях.

Дай 20 фраз. Верни ТОЛЬКО JSON:
{"terms_en": [{"phrase": "английская фраза",
               "phrase_ru": "русская формулировка той же ниши",
               "kind": "заголовок|продуктовая категория|жаргон"}]}"""

    def press_terms(self, topic_ru: str, topic_en: str, text: str,
                    taken: list[str] | tuple[str, ...] = (),
                    limit: int = PRESS_TERMS) -> list[str]:
        """Пресс-формулировки направления: как о нём пишут отраслевые издания.

        Шаг отдельный, а не ещё один заход `wide_terms`, потому что у него
        другой вопрос. Заходы широкого списка просят у модели СОСЕДНИЕ
        ПОДОБЛАСТИ — и получают такие же тематические связки, только про
        другие углы направления. Здесь спрашивают, какими словами об области
        пишут: заголовки, названия ниш, продуктовые категории, жаргон.
        Один вызов модели; отказ шага не роняет запрос (ловит вызывающий).

        `taken` — уже набранные фразы: их показывают модели, чтобы она не
        пересказывала тематический список теми же словами.
        """
        if limit <= 0:
            return []
        taken = _unique(taken)
        lines = [f"Направление: {topic_ru}" + (f" ({topic_en})" if topic_en else ""),
                 f"Запрос пользователя: «{text}»."]
        if taken:
            lines.append(f"Уже взято ({len(taken)}): " + "; ".join(taken) + ".")
        data = self.complete_json("поисковые термины", self.PRESS_SYSTEM,
                                  "\n".join(lines), max_tokens=2600)
        items = data.get("terms_en", data) if isinstance(data, dict) else data
        pairs = phrase_pairs(items)
        # Русские формулировки запоминаем так же, как у остальных шагов: по
        # ним спрашивают русские ленты, если фраза дойдёт до них.
        for en, ru in pairs:
            remember_ru(en, ru)
        return _unique([en for en, _ in pairs])[:limit]

    def parse_query(self, text: str, probe=None) -> dict:
        """Разбор запроса и поисковые термины: область, тема, проверенные фразы.

        `probe` — проверка фразы по индексам (фраза → {индекс: документов}).
        По умолчанию берётся `index_hits` (OpenAlex и Google News); тесты и
        офлайн-прогоны подставляют свою или выключают проверку переменной
        WS_TERMS_PROBE=0.
        """
        # Разбор запроса — первый шаг любого пользовательского запроса, поэтому
        # здесь же открываются заново бюджеты источников, которые считаются
        # «на запрос»: платный веб-индекс (ниже), новостная лента Google, у
        # которой потолок бережёт адрес стенда от блокировки, и кредиты
        # OpenAlex, которыми оплачены и публикации, и препринты arXiv.
        reset_news_budget()
        reset_science_budget()
        data = self.complete_json("разбор запроса", self.PARSE_SYSTEM, text, max_tokens=800)
        data.setdefault("terms_en", [])
        if data.get("area") not in AREAS:
            data["area"] = "другое"
        seeds = SEED_TERMS.get(data["area"], [])
        topic_words = tuple(w for w in (str(data.get("topic_en") or ""), str(data.get("area") or ""))
                            if w and w != "другое")

        # 1. Кандидаты. Основной поставщик — отдельный шаг «поисковые
        # термины»; термины разбора запроса остаются запасным вариантом на
        # случай, когда шаг не ответил или ответил слишком коротко.
        backup = phrases(data["terms_en"])[:14]
        try:
            generated = self.search_terms(data.get("topic_ru") or text,
                                          str(data.get("topic_en") or ""), text, hint=seeds)
        except Exception as e:      # noqa: BLE001 — отказ шага не роняет запрос
            log.warning("шаг «поисковые термины» не ответил (%s): беру термины разбора запроса", e)
            generated = []
        source = "шаг «поисковые термины»" if len(generated) >= 5 else "разбор запроса"
        candidates = _unique(generated if len(generated) >= 5 else generated + backup)

        # 2. Фильтр рубрик — до обращения к индексам: рубрика в индексе есть
        # всегда, проверка её не снимет, а место в поиске она займёт. Слова
        # направления берём не только из тега: слово, которое повторяется у
        # трети кандидатов, и есть слово области («energy» в энергетике,
        # «payment» в финтехе), а «energy storage solutions» — её рубрика.
        topic_words += frequent_words(candidates)
        narrow = [t for t in candidates if not is_rubric(t, topic_words)]
        rubric = [t for t in candidates if t not in narrow]
        note = ""
        if not narrow:
            # Модель ответила одними рубриками: искать по ним лучше, чем не
            # искать вовсе, но отчёт обязан это показать.
            narrow, rubric = candidates, []
            note = "все фразы модели оказались рубриками — ищем по ним"
        pool = _unique(narrow[:TERM_CANDIDATES] + list(seeds))[:PROBE_LIMIT]

        # 3. Проверка по индексам (сеть) и первый заход широкого списка
        # (модель) — две независимые задачи, и идут они одновременно.
        #
        # Почему они независимы. Широкий список строится от «уже взятого», а
        # «уже взятое» после проверки — это тот же `pool`, только переставленный:
        # подтверждённые фразы встают вперёд, но СОСТАВ не меняется (в `chosen`
        # и в хвост неподтверждённых попадают фразы из того же пула). Модели в
        # промпте важен состав, а не порядок, — значит, первый заход можно
        # начинать, не дожидаясь индексов. Это 8–20 секунд ответа жюри на шаге,
        # который целиком состоит из ожидания сети и модели.
        from concurrent.futures import ThreadPoolExecutor

        topic_ru_text = data.get("topic_ru") or text
        topic_en_text = str(data.get("topic_en") or "")

        def wide_round_one() -> list[str]:
            """Первый заход широкого списка — от пула кандидатов."""
            try:
                return self.wide_terms(topic_ru_text, topic_en_text, text, list(pool), rounds=1)
            except Exception as e:      # noqa: BLE001 — широкий список необязателен
                log.warning("широкий список фраз, первый заход, не удался (%s)", e)
                return list(pool)

        with ThreadPoolExecutor(max_workers=2) as ex:
            wide_future = ex.submit(wide_round_one)
            if probe is not None or probe_enabled():
                if probe is None:
                    reset_web_probe()
                checked = verify_terms(pool, probe)
                verified = [r["term"] for r in checked if r["hits"] > 0]
                missing = [r["term"] for r in checked if not r["hits"]]
                status = "фразы проверены по индексам"
            else:
                checked, verified, missing = [], list(pool), []
                status = "проверка по индексам выключена (WS_TERMS_PROBE=0)"
            wide_first = wide_future.result()
        if note:
            status = f"{note}; {status}"

        # 4. Отбор. Когда у области есть заготовленный список, терминов самой
        # модели оставляем не больше LLM_TERMS_WITH_SEEDS: иначе они вытеснят
        # подсказку целиком (и наоборот — подсказка не вытесняет модель).
        seed_keys = {_key(t) for t in seeds}
        own = [t for t in verified if _key(t) not in seed_keys]
        seeded = [t for t in verified if _key(t) in seed_keys]
        chosen = (own[:LLM_TERMS_WITH_SEEDS] + seeded) if seeded else own
        chosen = chosen[:MAX_TERMS]
        if len(chosen) < MIN_VERIFIED_TERMS:
            # Столько фраз не подтвердилось только если индекс не ответил:
            # пустой список терминов означал бы пустую выдачу.
            status = "индексы подтвердили мало фраз — в поиск идут непроверенные термины модели"
            chosen = _unique(chosen + pool)[:MAX_TERMS]

        # 5. Незанятые места отдаём неподтверждённым фразам — проверка решает
        # ПОРЯДОК, а не состав. Почему так.
        #
        # Три индекса отвечают на вопрос «существует ли фраза в отрасли»
        # по-разному: индекс публикаций знает академические обороты,
        # новостная лента — заголовки, а платный веб-индекс спрашивается не
        # больше PROBE_WEB_MAX раз за процесс. В шести прогонах 20.09.2026
        # (финтех, роботы, Edge, защита ИИ, промышленный ИИ, инфраструктура)
        # ВСЕ подтверждённые фразы пришли из одного OpenAlex, а снятыми
        # оказались ровно рыночные формулировки: «liquid cooling AI rack»,
        # «sovereign AI cloud», «GPU disaggregation over fabric»,
        # «co-packaged optics AI cluster», «edge inference accelerator chip».
        # То есть проверка работала не как фильтр выдумок, а как фильтр
        # «ненаучного»: поиск сужался до академических тем, тогда как сигналы
        # заказчика рождаются в венчурных новостях. Когда лента и веб-индекс
        # отвечают (после починки Google News те же пять фраз подтверждаются),
        # проблема уходит — но зависеть от доступности индекса состав поиска
        # не должен.
        #
        # Расход при этом не растёт: число поисковых фраз по-прежнему
        # ограничено MAX_TERMS, меняется лишь то, чем заполняются места,
        # оставшиеся пустыми после проверки. Подтверждённые фразы идут
        # первыми, и в отчёте о прогоне видно, какие из фраз в поиске
        # индексами не подтверждены.
        unverified = [t for t in missing if _key(t) not in {_key(c) for c in chosen}]
        if len(chosen) < MAX_TERMS and unverified:
            chosen = _unique(chosen + unverified)[:MAX_TERMS]

        data["terms_en"] = chosen

        # 6 и 7. Остальные заходы широкого списка и пресс-формулировки — тоже
        # одновременно. Широкий список добирает СОСЕДНИЕ ПОДОБЛАСТИ и каждым
        # заходом видит всё, что набрано (иначе заходы кружат вокруг одного и
        # того же), а пресс-шаг спрашивает ДРУГОЕ: какими словами об области
        # пишут издания. Ему хватает того, что набрано к этому моменту:
        # выбранные фразы плюс первый заход. Единственная плата — пресс-шаг
        # видит на один заход меньше «уже взятого», то есть может повторить
        # одну-две фразы; повторы снимает `_unique` ниже.
        seed_for_both = _unique(chosen + wide_first)

        def press_step() -> list[str]:
            try:
                return self.press_terms(topic_ru_text, topic_en_text, text, taken=seed_for_both)
            except Exception as e:  # noqa: BLE001 — шаг необязательный
                log.warning("пресс-формулировки не собраны (%s): ищем по тематическим фразам", e)
                return []

        with ThreadPoolExecutor(max_workers=2) as ex:
            press_future = ex.submit(press_step)
            try:
                wide = self.wide_terms(topic_ru_text, topic_en_text, text, seed_for_both,
                                       rounds=max(0, WIDE_ROUNDS - 1))
            except Exception as e:  # noqa: BLE001 — широкий список необязателен
                log.warning("широкий список фраз не собран (%s): ищем по узкому", e)
                wide = seed_for_both
            press = press_future.result()
        wide = [t for t in wide if not is_rubric(t, topic_words, categories=True)]
        press = [t for t in press if not is_rubric(t, topic_words, categories=True)]

        # Узкие фразы обязаны остаться в широком списке и стоять первыми:
        # источники с ограничением по числу фраз берут начало списка. Дальше
        # идут пресс-формулировки, и только потом хвост тематических фраз:
        # потолок списка прежний, поэтому при обрезке по WIDE_TERMS место
        # достаётся тем фразам, которых в списке раньше не было вовсе.
        # Широкие стартовые фразы направления (`SEED_TERMS_WIDE`) стоят сразу
        # за узкими: научные индексы берут начало широкого списка
        # (`stage2.OPENALEX_TERMS`), и именно эти фразы — по механизмам, а не
        # по рубрикам — должны до них дойти. Пресс-формулировки и хвост фраз,
        # придуманных на лету, идут следом: источники с потолком по числу фраз
        # (Яндекс 8, GitHub 20, пресса 4) до них не доходят в любом порядке.
        seeds_wide = list(SEED_TERMS_WIDE.get(data["area"], []))
        data["terms_wide"] = _unique(chosen + seeds_wide + press + wide)[:WIDE_TERMS]
        data["terms_press"] = [t for t in press if _key(t) in {_key(w) for w in data["terms_wide"]}]

        # Русские формулировки. Отдельным полем, а не внутри terms_en:
        # английский список читают классификатор и отчёт о прогоне, и
        # подмешивать в него русские строки нельзя.
        #
        # Списка два, потому что русских источника два и спрашиваются они
        # по-разному (`ws.stage2.harvest`): платный Яндекс.Поиск получает
        # ровно по одному запросу на фразу и берёт НАЧАЛО списка, бесплатные
        # RSS-ленты получают оба языка на весь широкий список. `terms_ru` —
        # формулировки узкого списка (он же идёт в платные и ограниченные
        # источники), `terms_ru_wide` — всё, по чему реально ходят русские
        # ленты, в том же порядке, в каком сбор строит свой широкий список.
        #
        # Почему они считаются ЗДЕСЬ, а не выводятся в сборе. До 21.09.2026
        # `harvest` не получал готовых формулировок и выводил их сам через
        # общий на процесс кэш `ru_form`. Кэш переполняется примерно каждые
        # 30 запросов, и соседний запрос мог стереть формулировки идущего
        # (см. `remember_ru`): русские источники молча получали английские
        # фразы. Плюс отчёт о прогоне показывал узкий список там, где сбор
        # ходил по широкому, — жюри видело не то, что было на самом деле.
        data["terms_ru"] = ru_forms(chosen)
        data["terms_ru_wide"] = ru_forms([str(data.get("topic_en") or "")] + data["terms_wide"])
        data["seed_terms_used"] = bool(seeds)
        data["terms_probe"] = {
            "источник фраз": source,
            "кандидатов": len(pool),
            "подтверждены": [{"фраза": r["term"], "документов": r["hits"], "индексы": r["indexes"]}
                             for r in checked if r["hits"]],
            "нет в индексах": missing,
            "в поиске без подтверждения": [t for t in chosen if _key(t) in {_key(m) for m in missing}],
            "сняты как рубрики": rubric,
            "русские формулировки": data["terms_ru"],
            "русские формулировки (широкий список)": data["terms_ru_wide"],
            "широкий список": data["terms_wide"],
            "пресс-формулировки": data["terms_press"],
            "статус": status,
        }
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
    # Редакция v1.5 («механизм отдельной строкой рядом с классом», «все
    # технологии документа», поле `term_in_doc`) хранится и сравнивается в
    # `tools/overlap/extract_ab.py`. A/B 24.09.2026 на слепке пула Edge (869
    # документов, та же модель): имён +20 %, время +15 %, сигналов датасета
    # найдено столько же, но зонтичных имён 52 против 39 (19 % против 17 %) —
    # по критерию плана не внедрена. Поле `term_in_doc`, если модель его
    # вернула, постобработка ниже понимает — редакцию можно включить одним
    # текстом промпта.

    # Точная фраза из документа (`term_in_doc`) годится в синонимы, если это
    # фраза, а не абзац: модель иногда кладёт туда заголовок целиком.
    TERM_IN_DOC_MAX_WORDS = 8

    def extract_technologies(self, topic: str, docs: list[dict], batch: int = 20,
                             workers: int = EXTRACT_WORKERS,
                             deadline: float | None = None) -> list[dict]:
        """docs: [{title, snippet}] — возвращает [{name_en, name_ru, docs:[индексы]}].

        Пакеты независимы, поэтому уходят в модель параллельно: десять пакетов
        по восемь секунд превращаются в двадцать секунд вместо восьмидесяти.
        При нынешнем пуле (~650 документов) пакетов 33, и восемь потоков дают
        пять волн вместо девяти — это 20–30 секунд ответа жюри.

        Потоков не больше `EXTRACT_WORKERS`: у каталога квота на одновременные
        сессии генерации (10 на каталог), а воркеров стенда два, и превышение
        квоты возвращается как 429 на всех попытках сразу.

        `deadline` — потолок времени шага (`time.time()`): после него пакеты,
        которые ещё не начались, в модель не идут, начатым не даётся ни
        повтора, ни запасной модели (`cancel_at`), а самих их ждём не дольше
        одного таймаута вызова. Документы непрочитанных пакетов не теряются:
        они остаются в пуле и участвуют в подтверждениях и проверке названий,
        а их число видно в `extract_stats["документов не извлечено по времени"]`.
        Это предохранитель, а не рабочий режим: штатное извлечение занимает
        30–50 с (`stage2.EXTRACT_BUDGET_S`).
        """
        found: dict[str, dict] = {}
        starts = list(range(0, len(docs), batch))
        lost: list[int] = []         # документы, не дошедшие до извлечения
        skipped: list[int] = []      # документы пакетов, не начатых по времени
        lost_lock = threading.Lock()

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
                # Отметка отмены передаётся только при потолке: без него вызов
                # прежний (замеры и двойники модели знают старую сигнатуру).
                answer = self.complete_json("извлечение технологий",
                                            self.EXTRACT_SYSTEM.format(topic=topic),
                                            "\n".join(lines), max_tokens=3000,
                                            **({"cancel_at": deadline} if deadline is not None else {}))
            except StepCancelled:
                # Потолок времени шага: пакет не прочитан, но и не потерян —
                # документы остаются в пуле (см. docstring).
                with lost_lock:
                    skipped.extend(range(start, start + len(chunk)))
                return []
            except Exception as e:
                if len(chunk) > 3:
                    half = len(chunk) // 2
                    log.warning("извлечение технологий, пакет с %d (%d док.): %s — делю пополам",
                                start + 1, len(chunk), str(e)[:80])
                    # Половины нормализуем ДО сложения: на этот путь мы попадаем
                    # ровно тогда, когда что-то уже пошло не так (429, отказ,
                    # обрыв), и объект вместо массива в ответе одной из половин
                    # давал `dict + dict` — TypeError наружу, мимо всех
                    # обработчиков, вместо выдачи жюри.
                    return as_list(extract(start, half)) + as_list(extract(start + half, len(chunk) - half))
                log.warning("извлечение технологий, документы %d–%d: %s", start + 1, start + len(chunk), e)
                with lost_lock:
                    lost.extend(range(start, start + len(chunk)))
                return []
            if not isinstance(answer, list):
                log.warning("извлечение технологий, пакет с %d: модель вернула %s вместо массива",
                            start + 1, type(answer).__name__)
            return as_list(answer)

        def one(start: int):
            # Пакеты независимы, и отказ одного из них не повод терять весь
            # запрос: `ex.map` пробрасывает первое же исключение наружу, то есть
            # мимо `run_query`, у которого вокруг извлечения обработчика нет.
            try:
                return extract(start, batch)
            except Exception as e:      # noqa: BLE001 — пакет не важнее ответа
                log.warning("извлечение технологий, пакет с %d: %s", start + 1, e)
                with lost_lock:
                    lost.extend(range(start, min(start + batch, len(docs))))
                return []

        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        ex = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        results: list = []
        try:
            futures = {ex.submit(one, start): start for start in starts}
            pending = set(futures)
            while pending:
                left = None if deadline is None else max(0.0, deadline - time.time())
                done, pending = wait(pending, timeout=left, return_when=FIRST_COMPLETED)
                for f in done:
                    results.append(f.result())
                if deadline is not None and not done and pending:
                    # Потолок вышел: не начатые пакеты снимаем, начатым даём
                    # один таймаут вызова — дальше их ответ никому не нужен.
                    running = [f for f in pending if not f.cancel()]
                    with lost_lock:
                        for f in pending:
                            if f.cancelled():
                                s = futures[f]
                                skipped.extend(range(s, min(s + batch, len(docs))))
                    done, late = wait(running, timeout=TIMEOUT_S)
                    for f in done:
                        results.append(f.result())
                    with lost_lock:
                        for f in late:
                            s = futures[f]
                            skipped.extend(range(s, min(s + batch, len(docs))))
                    pending = set()
        finally:
            ex.shutdown(wait=False)
        self.extract_stats = {
            "пакетов": len(starts),
            # Провалом считается не всякое деление пакета пополам, а только
            # тот случай, когда документы так и остались неразобранными.
            "не разобрано пакетов": len({i // batch for i in lost}),
            "документов потеряно": len(set(lost)),
        }
        if skipped:
            self.extract_stats["документов не извлечено по времени"] = len(set(skipped))
            log.warning("извлечение технологий: потолок времени шага — %d документов из %d "
                        "не извлечены (остаются в пуле для подтверждений)",
                        len(set(skipped)), len(docs))
        if lost:
            log.warning("извлечение технологий: не разобрано %d документов из %d",
                        len(set(lost)), len(docs))
        terms: dict[str, str] = {}   # имя → точная фраза из документа (`term_in_doc`)
        for arr in results:
            for item in arr if isinstance(arr, list) else []:
                if not isinstance(item, dict) or not item.get("name_en"):
                    continue
                # «co-packaged optics» и «co packaged optics» — одна технология.
                key = re.sub(r"[\s\-–_/]+", " ", str(item["name_en"]).strip().lower()).strip()
                # `"docs": 3` вместо `"docs": [3]` — обычная вольность модели, и
                # разбор скаляра как списка ронял весь запрос («'int' object is
                # not iterable»). Скаляр не угадываем: номер документа без
                # списка — не данные, а недоразумение.
                idx = [int(n) - 1 for n in as_list(item.get("docs")) if str(n).isdigit()]
                idx = [i for i in idx if 0 <= i < len(docs)]
                cur = found.setdefault(key, {"name_en": key, "name_ru": str(item.get("name_ru", "")).strip(),
                                             "docs": [], "aliases": [], "companies": []})
                cur["docs"] = sorted(set(cur["docs"]) | set(idx))
                if not cur["name_ru"] and item.get("name_ru"):
                    cur["name_ru"] = str(item["name_ru"]).strip()
                for fld in ("aliases", "companies"):
                    # Строка вместо списка разбиралась по буквам («foo» → ['f',
                    # 'o']) и уходила в поиск синонимов как три отдельные фразы.
                    vals = [str(v).strip() for v in as_list(item.get(fld)) if str(v).strip()]
                    cur[fld] = list(dict.fromkeys(cur[fld] + vals))[:4]
                # Точная фраза из документа запоминается один раз на имя: первый
                # пакет, где имя встретилось, ближе к документам, чем повтор.
                term = re.sub(r"\s+", " ", str(item.get("term_in_doc") or "")).strip()
                if (term and key not in terms
                        and len(term.split()) <= self.TERM_IN_DOC_MAX_WORDS
                        and re.sub(r"[\s\-–_/]+", " ", term.lower()).strip() != key):
                    terms[key] = term
        # `term_in_doc` идёт ПЕРВЫМ синонимом: по синонимам ищутся подтверждения
        # (`evidence_for`), а фраза, которой технологию назвал сам документ, —
        # самая надёжная из них, и за потолок в четыре синонима она вылетать
        # не должна. Фраза, равная имени, синонимом не считается.
        for key, cur in found.items():
            term = terms.get(key)
            if term:
                cur["aliases"] = ([term] + [a for a in cur["aliases"] if a.lower() != term.lower()])[:4]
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
  стадия технологии не доказывает внедрение у конкретной организации;
- различай анонс, план, испытание и завершённое внедрение по тексту источника.
  Не усиливай модальность: «может» не означает «обеспечивает», «планирует» не
  означает «внедрила». Сохраняй отрицание и квантор: «не используется» нельзя
  превращать в «используется», «некоторые» — во «все», «не все» — в «никто»;
- один заголовок анонса (announces, brings, to develop) или его повтор в
  аннотации не подтверждает завершённое внедрение. Пиши об анонсе/плане только
  если такой статус прямо указан; иначе укажи, что статус не подтверждён,
  или оставь поле пустым. Не достраивай механизм по одному заголовку;
- названия организаций и их действия бери из того же цитируемого документа.
  Не сочиняй организацию, не подставляй её из другого источника и не принимай
  издателя за исполнителя; наличие имени и ссылки само по себе не доказательство;
- совпадение названия или аббревиатуры в разных областях не связывает технологии.
  Выбери один подтверждённый смысл и используй только документы этого контекста.
  В частности, Know Your Agent (KYA) как identity/верификация финансовых агентов
  и reconnaissance/pentesting ИИ-агентов — разные смыслы: не объединяй их
  механизмы, преимущества и кейсы; если смысл неясен, сократи текст или верни
  пустое поле. Те же правила относятся к резюме sources_ru каждого документа;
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
   лаборатории или университета из документа и действие с исходным статусом
   (анонсировали, планируют, испытали, внедрили), где и когда, если это
   есть в документе; начинать с «В статье…», «В документе…», «В одной из
   публикаций…», «Рассматривается…», «Обсуждается…» запрещено; название
   издания (The Financial Brand, Reuters) исполнителем не является.
   ТЗ также допускает исследовательский пример: по цитируемой научной
   публикации или препринту назови ТОЧНОЕ оригинальное название исследования
   в кавычках, конкретный механизм/эксперимент из документа и номер [n].
   Явно напиши «Исследовательский пример» или «прототип», не утверждай
   промышленное внедрение и не придумывай организацию. Для такого примера
   имя компании не требуется. Патент, общая обзорная заметка и рекламный
   заголовок сами по себе экспериментом не являются. Если ни компания,
   ни конкретный исследовательский пример документами не подтверждены — "",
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

        Отчёт, в абзаце которого названия технологии нет, помечен отдельно:
        поиск по каталогу находит такие абзацы по доле общих слов, и без
        пометки модель принимала абзац про соседнюю тему за оценку этой
        технологии (см. `report_names_topic`).
        """
        off = set(offtopic_report_indexes(docs, name_en))
        lines = []
        for i, d in enumerate(docs, 1):
            mark = ""
            if (d.get("source_type") or "") == REPORT:
                mark = ("(аналитический отчёт; названия технологии в абзаце нет — "
                        "оценкой этой технологии он не является) " if i in off
                        else "(аналитический отчёт) ")
            if _card_headline_only(d):
                mark += "(только заголовок; статус внедрения не подтверждён) "
            context = _card_agent_context(d) if _CARD_AGENT_RX.search(f"{name_en} {name_ru}") else ""
            if context:
                mark += f"(строковый маркер контекста агентов: {context}; не смешивай разные смыслы) "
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
        rep = report_indexes(docs, name_en)
        reports_line = ("Документы-отчёты, называющие технологию: "
                        + ", ".join(f"[{i}]" for i in rep) + "."
                        if rep else
                        ("Отчётов, называющих технологию, нет — поле reports_assessment "
                         "должно быть пустой строкой."))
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
        # `retry_transport=False`: у шага бюджет времени (`stage2.CARD_BUDGET_S`),
        # обрыв соединения с основной моделью — сразу запасная, без повтора.
        data = clean_card(self.complete_json("карточка", self.CARD_SYSTEM, user, max_tokens=1500,
                                             retry_transport=False),
                          docs, name_en)
        problems = card_problems(data, docs, trend, name, name_en, require_complete=True)
        if problems:
            log.info("карточка «%s»: повтор, претензии: %s", name_en, "; ".join(problems))
            try:
                again = clean_card(self.complete_json(
                    "карточка (повтор)", self.CARD_SYSTEM,
                    user + "\n\nВ предыдущем ответе были ошибки:\n- " + "\n- ".join(problems)
                         + "\nПерепиши карточку целиком, устранив их.",
                    max_tokens=1500, retry_transport=False), docs, name_en)
            except Exception as e:
                # Отказ повтора не должен стоить карточки: остаётся первый ответ,
                # а его дефекты попадут в card_warnings.
                log.warning("карточка «%s»: повтор не удался (%s) — оставляю первый ответ",
                            name_en, e)
            else:
                # Второй ответ берём, только если он не хуже первого: иначе
                # повтор может увести карточку в сторону.
                if len(card_problems(again, docs, trend, name, name_en, require_complete=True)) <= len(problems):
                    data = again
        final = finalize_card(dict(data), docs, trend, name, name_en)
        missing = [f for f in ("description", "advantage", "explanation") if not final.get(f)]
        # Один ограниченный ремонт только потерянных обязательных полей;
        # остальные тексты и номера источников остаются прежними. Проверка
        # повторяется после ремонта, поэтому сторож внедрения не ослабляется.
        if missing:
            try:
                patch = self.complete_json(
                    "карточка (пустые поля)", self.CARD_SYSTEM,
                    user + "\n\nВерни JSON ТОЛЬКО с полями " + ", ".join(missing)
                    + ". Предыдущий ответ не подтвердил их. Опиши потенциальный "
                      "эффект по тексту документов, не заявляй о завершённом внедрении. "
                      "Ставь [n]. Если данных нет — пустая строка.",
                    max_tokens=700, retry_transport=False)
                if isinstance(patch, dict):
                    repaired = dict(final)
                    for f in missing:
                        repaired[f] = normalize_refs(str(patch.get(f) or "").strip(), len(docs), name_en)
                    previous_warnings = list(final.get("card_warnings") or [])
                    final = finalize_card(repaired, docs, trend, name, name_en)
                    # Повторная финализация не должна стирать сведения об
                    # удалённых фрагментах неизменённых полей, например кейса.
                    final["card_warnings"] = list(dict.fromkeys(
                        previous_warnings + list(final.get("card_warnings") or [])))
            except Exception as e:
                log.warning("карточка «%s»: ремонт пустых полей не удался (%s)", name_en, e)
        return final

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
