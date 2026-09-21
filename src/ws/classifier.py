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
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from .llm import (ENDPOINT, ENDPOINT_OPENAI, MODELS, TRANSPORT_YANDEX, model_id,
                  read_answer, transport_of)

__all__ = ["Classifier", "ENDPOINT", "ENDPOINT_OPENAI", "MAX_TOKENS", "TIMEOUT_S",
           "TECH", "METHOD", "FIELD", "GENERIC", "OFFTOPIC",
           "PROMPT_TERMS", "PEER_WORDS_MIN", "WRAPPER_WORDS",
           "industry_roots", "topic_vocabulary", "offtopic_overruled"]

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

log = logging.getLogger(__name__)

# Пакеты классификации независимы друг от друга, поэтому идут параллельно:
# 5–6 пакетов подряд — это 6–12 секунд ответа жюри на шаге, где в это время
# больше ничего не происходит. Потоков немного: у каталога квота на
# одновременные сессии генерации, а воркеров стенда два.
WORKERS = int(os.getenv("WS_CLASSIFY_WORKERS") or 3)
# Повторы на пакет. До 21.09.2026 повторов не было вовсе: один сетевой сбой
# оставлял 25 кандидатов без фильтра, и они уезжали в выдачу непроверенными.
RETRIES = int(os.getenv("WS_CLASSIFY_RETRIES") or 2)
RETRY_SLEEP_S = 1.0

# Кэш вердиктов — один файл на сервис, а запросов на стенде два одновременно
# (`WS_QUERY_WORKERS=2`). Замок на процесс плюс атомарная замена файла: без
# них один запрос затирал вердикты другого (оплаченные токены на выброс), а
# читатель мог попасть на середину записи и, поймав `JSONDecodeError`, молча
# отбросить ВЕСЬ кэш классификации.
_CACHE_LOCK = threading.Lock()


def _read_cache(path: Path) -> dict[str, str]:
    """Вердикты с диска; нечитаемый файл — пустой кэш (пересчитаем)."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _merge_cache(path: Path, fresh: dict[str, str]) -> None:
    """Дописать новые вердикты в файл, ничего не потеряв.

    Под замком: перечитываем файл (там могли появиться вердикты соседнего
    запроса), накладываем свои и заменяем файл целиком через временный —
    `os.replace` атомарен, поэтому читатель видит либо старый файл, либо
    новый, но никогда не половину.
    """
    if not fresh:
        return
    with _CACHE_LOCK:
        merged = _read_cache(path)
        merged.update(fresh)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(merged, ensure_ascii=False))
            tmp.replace(path)
        except OSError as e:
            log.warning("кэш классификации не записан: %s", e)
            tmp.unlink(missing_ok=True)


# Сколько подобластей направления показывается модели в промпте. Правило
# относимости ниже сверяется ровно с этим списком: спорить с моделью можно
# только тем, что ей самой было показано.
PROMPT_TERMS = 20
# Сколько значимых слов имени должны встретиться в уже принятых технологиях
# направления, чтобы это считалось доводом. Одного слова мало: «billing»
# в «ai hospital billing» совпадает со словом принятого платёжного термина,
# но больничный биллинг от этого финтехом не становится. Два слова — это
# уже не случайное совпадение, а имя, написанное языком направления.
PEER_WORDS_MIN = 2

# Слова-обёртки: по ним нельзя судить, из какой отрасли задача. Список свой,
# а не общий с `ws.stage2`: там он отвечает на вопрос «осталось ли в имени
# хоть одно конкретное слово», здесь — на вопрос «называет ли это слово
# отрасль». Поэтому сюда добавлены служебные слова и приставки-уточнения
# («zero», «post», «cross», «real», «time»), которые в `stage2` конкретными
# считаются законно.
WRAPPER_WORDS = {
    "ai", "ml", "powered", "driven", "native", "enabled", "based", "augmented", "assisted",
    "platform", "platforms", "solution", "solutions", "infrastructure", "framework", "frameworks",
    "architecture", "architectures", "system", "systems", "application", "applications", "app",
    "apps", "tool", "tools", "innovation", "innovations", "technology", "technologies", "tech",
    "software", "stack", "service", "services", "scalable", "secure", "security", "smart",
    "intelligent", "advanced", "generative", "digital", "cloud", "data", "model", "models",
    "engine", "engines", "approach", "approaches", "method", "methods", "new", "next",
    "generation", "modern", "automation", "automated", "integration", "integrated",
    "management", "optimization", "optimisation", "analytics", "insight", "insights",
    "artificial", "intelligence", "machine", "learning", "deep", "neural", "network", "networks",
    "computing", "operations", "process", "processes", "industry", "industrial", "enterprise",
    "high", "performance", "power", "development", "toolkit", "suite", "capabilities",
    "capability", "products", "product", "general", "purpose", "large", "scale",
    "for", "and", "with", "the", "of", "in", "on", "to", "via", "from", "using", "at", "by",
    "or", "an", "a", "into", "over", "under", "across", "between", "per", "your",
    "zero", "post", "pre", "non", "multi", "cross", "self", "auto", "semi", "sub", "super",
    "micro", "macro", "mini", "meta", "real", "time", "low", "fast", "first", "end", "full",
    "half", "near", "long", "short", "small", "open", "hybrid", "novel", "emerging",
}
# Составные теги направлений («fintech», «biotech», «insurtech») несут корень
# отрасли в первой половине слова. Хвост отрезаем, чтобы «fintech» узнавал
# «financial» и «finance»: иначе правило ниже видит в них разные слова.
COMPOUND_TAILS = ("tech",)
# Корень короче этого в приставке бессмыслен («edtech» → «ed»), а совпадение
# по нему задевало бы половину словаря.
ROOT_MIN = 3
# Слово должно быть длиннее корня хотя бы на столько: «fin» обязан узнавать
# «finance» и «financial», но не «fine» и не «final».
ROOT_EXTRA = 3


def _stem(w: str) -> str:
    """Грубая основа слова: «payments» → «payme», «financial» → «finan».

    Та же грубость, что и при склейке имён в `ws.stage2`: правилу нужна
    устойчивость к словоформам, а не морфологическая точность.
    """
    if len(w) > 6:
        return w[:5]
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _key_words(text: str) -> list[str]:
    """Значимые латинские слова: без обёрток, служебных слов и огрызков."""
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 2 and w not in WRAPPER_WORDS]


def _key_stems(text: str) -> set[str]:
    return {_stem(w) for w in _key_words(text)}


def industry_roots(area: str) -> set[str]:
    """Отраслевые корни составного тега направления: «fintech» → «fin»."""
    roots = set()
    for w in re.findall(r"[a-z]+", str(area).lower()):
        for tail in COMPOUND_TAILS:
            if w.endswith(tail) and len(w) - len(tail) >= ROOT_MIN:
                roots.add(w[:-len(tail)])
    return roots


def topic_vocabulary(area: str, search_terms: list[str] | None = None) -> set[str]:
    """Основы слов, которыми направление описано само: тег плюс подобласти.

    Подобласти берутся ровно те, что показаны модели в промпте, — не шире:
    правило снимает вердикт модели только её же собственным условием
    «проверяй буквально по списку подобластей».
    """
    voc = _key_stems(area)
    for t in (search_terms or [])[:PROMPT_TERMS]:
        voc |= _key_stems(t)
    return voc


def offtopic_overruled(name: str, area: str, vocabulary: set[str],
                       peer_stems: set[str] | None = None) -> str:
    """Почему вердикт «не по направлению» не может стоять на этом имени; «» — стоит.

    Зачем правило. Промпт велит модели при сомнении ставить
    «не_по_направлению» («лишний кандидат в выдаче дороже пропущенного»), и
    она это делает щедро: в сохранённых прогонах по финтеху подряд снимались
    «financial operations ai agents», «ai private credit matching»,
    «cross border remittance infrastructure», «credential verification for
    ai agents» — настоящие финтех-кандидаты, причём тот же концепт в соседнем
    прогоне та же модель относила к технологиям направления. ТЗ требует
    показывать таблицу исключённых, и жюри читает в ней, что финансовый
    ИИ-агент «не относится к финтеху». Такая строка стоит дороже лишнего
    кандидата.

    Что считается доводом против вердикта (любого одного достаточно):
    1. в имени стоит слово самого направления;
    2. в имени стоит отраслевой корень составного тега («fintech» → «fin»:
       «financial», «finance»);
    3. в имени стоит слово одной из подобластей, показанных модели, — то
       есть ровно того списка, по которому ей было велено проверять;
    4. `PEER_WORDS_MIN` и больше значимых слов имени встречаются в именах,
       которые эта же модель в этом же прогоне отнесла к технологиям
       направления. Это не наше мнение против её мнения, а её собственное
       противоречие: слова, которыми она только что описала технологии
       направления, не могут одновременно быть словами чужой отрасли.

    Доводов НЕТ — вердикт остаётся: «memecoin launchpad» и «ai hospital
    billing automation» по запросу о финтехе так и уходят в исключённые.
    """
    words = _key_words(name)
    if not words:
        return ""
    for root in industry_roots(area):
        if any(w.startswith(root) and len(w) >= len(root) + ROOT_EXTRA for w in words):
            return "отраслевой корень направления"
    stems = {_stem(w) for w in words}
    if stems & vocabulary:
        return "слово направления или его подобласти"
    if len(stems & (peer_stems or set())) >= PEER_WORDS_MIN:
        return "слова технологий, уже принятых моделью по этому направлению"
    return ""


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
        # Сколько вердиктов «не по направлению» сняло правило относимости.
        # Число кладётся в `stats`: правило спорит с моделью, и жюри должно
        # видеть, как часто, а не узнавать об этом из кода.
        self.overruled = 0
        self.overruled_terms: list[str] = []
        # Счётчики правит несколько потоков (пакеты идут параллельно):
        # `self.calls += 1` — чтение, сложение и запись, а не одна операция.
        self._counter_lock = threading.Lock()

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.folder)

    def _system(self, area: str, topic_ru: str = "", search_terms: list[str] | None = None) -> str:
        """Промпт с описанием направления: без него «не_по_направлению» почти не срабатывает."""
        lines = ("\n".join(f"  - {t}" for t in (search_terms or [])[:PROMPT_TERMS])
                 or "  - (не заданы)")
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
        with self._counter_lock:
            self.calls += 1
        r.raise_for_status()
        # Разбор ответа (включая снятие блока рассуждений Qwen) — общий с `ws.llm`.
        text, tokens_in, tokens_out, version = read_answer(transport_of(self.model), r.json())
        with self._counter_lock:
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
        with _CACHE_LOCK:
            cache = _read_cache(cache_file)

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
            chunks = [todo[i:i + self.batch] for i in range(0, len(todo), self.batch)]
            fresh: dict[str, str] = {}          # что добавилось в кэш этим запросом
            done = 0
            guard = threading.Lock()

            def ask_chunk(chunk: list[str], c: httpx.Client) -> dict[str, str]:
                """Один пакет с повторами на СЕТЕВОЙ сбой.

                Повторы нужны потому, что отказ пакета стоит дорого: 25
                кандидатов уезжают в выдачу вообще без фильтра «технология
                или нет». До 21.09.2026 повтора не было ни одного, и один
                429 оставлял без проверки четверть кандидатов.

                Повторяется только сбой обращения (429, таймаут, 5xx).
                Разобранный, но пустой ответ не повторяется: модель ответила,
                и при `temperature=0` второй такой же запрос даст то же
                самое — это были бы выброшенные токены и лишнее время.
                """
                for attempt in range(max(1, RETRIES)):
                    try:
                        return self._ask(system, chunk, c)
                    except Exception as exc:    # noqa: BLE001 — сеть, 429, 5xx
                        log.warning("классификация, пакет из %d, попытка %d: %s",
                                    len(chunk), attempt + 1, exc)
                        if attempt + 1 < RETRIES:
                            time.sleep(RETRY_SLEEP_S * (attempt + 1))
                        elif progress:
                            progress(f"    классификатор: ошибка пакета — {exc}")
                return {}

            def one(job) -> None:
                nonlocal done
                chunk, c = job
                got = ask_chunk(chunk, c)
                with guard:
                    done += len(chunk)
                    if got:
                        for t in chunk:
                            verdict = got.get(t.lower(), "")
                            # Термин, которого в ответе нет, — НЕ вердикт
                            # «пусто»: пустая строка означала бы «фильтр не
                            # сработал», кандидат уехал бы дальше без проверки,
                            # и в кэше это осталось бы навсегда. Такой термин
                            # просто не кэшируем — спросим в следующий раз.
                            if verdict:
                                cache[ckey(t)] = verdict
                                fresh[ckey(t)] = verdict
                    else:
                        # Отказ пакета (429, таймаут, нечитаемый ответ) — не
                        # данные: в кэш он не идёт, иначе один сбой навсегда
                        # оставил бы эти кандидаты без фильтра. Запрос при этом
                        # не падает — деградация прежняя: пустой вердикт,
                        # кандидат едет дальше и попадёт под остальные правила.
                        self.failed_batches += 1
                    if progress:
                        progress(f"    классификация: {min(done, len(todo))}/{len(todo)}")

            with httpx.Client() as c:
                if len(chunks) == 1 or WORKERS <= 1:
                    for chunk in chunks:
                        one((chunk, c))
                else:
                    with ThreadPoolExecutor(max_workers=min(WORKERS, len(chunks))) as ex:
                        list(ex.map(one, [(chunk, c) for chunk in chunks]))
            _merge_cache(cache_file, fresh)

        verdicts = {t: cache.get(ckey(t), "") for t in terms}
        return self._apply_relevance(area, verdicts, search_terms, progress)

    def _apply_relevance(self, area: str, verdicts: dict[str, str],
                         search_terms: list[str] | None, progress=None) -> dict[str, str]:
        """Снимает вердикты «не по направлению», которые не выдерживают проверки.

        Правило — `offtopic_overruled`. Здесь только то, что нужно, чтобы оно
        считалось одинаково на любом прогоне:

        * словарь принятых технологий собирается ДО единой правки и больше не
          меняется — снятый вердикт не расширяет словарь и не тянет за собой
          следующий. Иначе результат зависел бы от порядка обхода, а два
          прогона на одних и тех же вердиктах расходились бы;
        * в кэш правка не пишется. В кэше лежит сырой ответ модели; правило —
          наш слой поверх него, и его изменение не должно требовать повторного
          обращения к модели.
        """
        vocabulary = topic_vocabulary(area, search_terms)
        peers: set[str] = set()
        for t, cat in verdicts.items():
            if cat == TECH:
                peers |= _key_stems(t)
        fixed = dict(verdicts)
        for t, cat in verdicts.items():
            if cat != OFFTOPIC:
                continue
            why = offtopic_overruled(t, area, vocabulary, peers)
            if not why:
                continue
            fixed[t] = TECH
            self.overruled += 1
            self.overruled_terms.append(t)
            if progress:
                progress(f"    относимость: «{t}» — вердикт «не по направлению» снят "
                         f"({why})")
        return fixed
