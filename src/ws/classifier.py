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
           "PROMPT_TERMS", "VOCAB_TERMS", "PEER_WORDS_MIN", "WRAPPER_WORDS",
           "DOUBT_DROP", "DOUBT_KEEP",
           "industry_roots", "topic_vocabulary", "offtopic_overruled", "method_overruled"]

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
  {doubt}

Отвечай ТОЛЬКО JSON-массивом без пояснений, в том же порядке, что и вход:
[{{"t":"термин","c":"категория"}}, ...]"""

# Правило сомнения — две редакции, по одной на пакет. Строгая — для имён,
# которые пул сбора пишет не больше чем в одном документе: там лишний
# кандидат действительно дороже пропущенного. Мягкая — для имён, которые пул
# повторяет в нескольких документах, собранных по направлению: аудит
# финальных прогонов 23.09.2026 — модель ставила «не по направлению» 218
# именам на шесть тем, среди них кандидаты шести сигналов методологов
# («orbital data centers» в теме об инфраструктуре ИИ), и треть таких
# вердиктов снимало правило относимости. Для метрики жюри (ТОП-15 против
# разметки) пропущенный сигнал дороже лишнего кандидата: лишнего снимут
# правила зрелости и ранг, пропущенного не вернёт ничто.
DOUBT_DROP = ("Если сомневаешься, относится термин к направлению или нет, — ставь "
              "\"не_по_направлению\": лишний кандидат в выдаче дороже пропущенного.")
DOUBT_KEEP = ("Каждый термин этого списка встречается в нескольких документах, собранных "
              "по направлению. Если сомневаешься, относится термин к направлению или "
              "нет, — ставь \"технология\": пропущенный сигнал дороже лишнего кандидата, "
              "лишнего отсеют следующие проверки.")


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


# Сколько подобластей направления показывается модели в промпте: узкий список
# запроса и за ним широкий (`terms_wide`, в нём стартовые фразы направления по
# механизмам — SMR, orbital, MCP, speculative decoding). При двадцати фразах
# модель не видела фраз-механизмов и считала их чужой отраслью. Шестьдесят
# фраз — это около 500 токенов на пакет, при 8–10 пакетах на прогон — 5 тыс.
# токенов, единицы рублей.
PROMPT_TERMS = 60
# Сколько первых фраз из показанных модели образуют словарь правила
# относимости по ОДНОМУ слову (`topic_vocabulary`): только узкий список.
# Спорить с моделью можно лишь тем, что ей самой было показано, — и это
# выполнено (узкий список стоит в промпте первым); но брать в словарь весь
# широкий список нельзя: по одному общему слову с девяноста фразами вердикт
# снимался бы у 49 из 218 «не по направлению», включая настоящих чужаков.
# Широкий список сверяется по двум словам — `ws.stage2.shares_query_phrase`.
VOCAB_TERMS = 20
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

    Подобласти берутся из показанных модели в промпте, — не шире, и только
    первые `VOCAB_TERMS` (узкий список): правило снимает вердикт модели
    только её же собственным условием «проверяй буквально по списку
    подобластей», а по одному слову широкого списка спорить нельзя.
    """
    voc = _key_stems(area)
    for t in (search_terms or [])[:VOCAB_TERMS]:
        voc |= _key_stems(t)
    return voc


def _phrase_key(text: str) -> str:
    """Фраза для сравнения имени с фразой запроса: буквы и цифры, единственное
    число, дефис — пробел. «Teleoperation data-collection» и «teleoperation
    data collection» — одна фраза."""
    words = re.findall(r"[a-z0-9]+", str(text).lower().replace("-", " "))
    return " ".join(_stem(w) for w in words)


def method_overruled(name: str, search_terms: list[str] | None) -> bool:
    """Вердикт «метод исследования» не может стоять на фразе самого запроса.

    Аудит финального прогона по роботам 23.09.2026: «teleoperation data
    collection» — фраза узкого списка запроса (по ней шёл сбор), а модель
    отнесла имя «vr teleoperation data collection» к методам исследования;
    сигнал методологов pos-014 остался без кандидата. Совпадением считается
    фраза запроса целиком внутри имени (имя равно ей или уточняет её), а не
    общее слово: «physical ai data collection» словом «collection» с фразой
    запроса совпадает, но фразой запроса не является — вердикт остаётся.
    Фраза из одного слова не считается: одно слово уточняет что угодно.
    """
    own = _phrase_key(name).split()
    if not own:
        return False
    for t in search_terms or []:
        phrase = _phrase_key(t).split()
        n = len(phrase)
        if n < 2 or n > len(own):
            continue
        if any(own[i:i + n] == phrase for i in range(len(own) - n + 1)):
            return True
    return False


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
        # Сколько вердиктов «метод исследования» снято у фраз самого запроса.
        self.method_overruled = 0
        # Счётчики правит несколько потоков (пакеты идут параллельно):
        # `self.calls += 1` — чтение, сложение и запись, а не одна операция.
        self._counter_lock = threading.Lock()

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.folder)

    def _system(self, area: str, topic_ru: str = "", search_terms: list[str] | None = None,
                wide_terms: list[str] | None = None, doubt_keep: bool = False) -> str:
        """Промпт с описанием направления: без него «не_по_направлению» почти не срабатывает.

        Узкий список (`search_terms`) стоит первым, широкий (`wide_terms`) —
        за ним, вместе не больше `PROMPT_TERMS`. `doubt_keep` — редакция
        правила сомнения для пакета имён, поддержанных пулом (`DOUBT_KEEP`).
        """
        shown = list(dict.fromkeys(list(search_terms or []) + list(wide_terms or [])))[:PROMPT_TERMS]
        lines = "\n".join(f"  - {t}" for t in shown) or "  - (не заданы)"
        return SYSTEM.format(area=area, topic_ru=topic_ru or area, terms=lines,
                             doubt=DOUBT_KEEP if doubt_keep else DOUBT_DROP)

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
                 progress=None, topic_ru: str = "", search_terms: list[str] | None = None,
                 wide_terms: list[str] | None = None,
                 supported: set[str] | None = None) -> dict[str, str]:
        """Вердикты по именам: из кэша, недостающие — у модели.

        `search_terms` — узкий список запроса (словарь правила относимости и
        первые строки промпта), `wide_terms` — широкий список, показывается
        модели следом. `supported` — имена, которые пул сбора пишет в
        нескольких документах: они идут отдельными пакетами с мягким правилом
        сомнения (`DOUBT_KEEP`), остальные — со строгим (`DOUBT_DROP`). У двух
        редакций промпта разные отпечатки, поэтому и в кэше их вердикты не
        смешиваются.
        """
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with _CACHE_LOCK:
            cache = _read_cache(cache_file)

        # В ключ кэша входят отпечаток промпта и модель. Промпт — иначе после
        # правки описания направления вернулись бы старые вердикты, снятые по
        # старому тексту. Модель — иначе после её смены на этом шаге вернулись
        # бы вердикты другой модели, и замер моделей сравнивал бы кэш сам
        # с собой. Ключи прежнего формата (модель не указана) после этой
        # правки не читаются: вердикты пересчитываются один раз.
        mid = model_id(self.model).lower()
        supported = set(supported or ())
        groups: list[tuple[str, list[str]]] = []      # (промпт, имена этой редакции)
        for keep in (False, True):
            names = [t for t in terms if (t in supported) == keep]
            if names:
                groups.append((self._system(area, topic_ru, search_terms, wide_terms, keep), names))
        ckeys: dict[str, str] = {}
        for system, names in groups:
            stamp = hashlib.sha1(system.encode("utf-8")).hexdigest()[:8]
            for t in names:
                ckeys[t] = f"{area}|{stamp}|{mid}|{t}"
        todo = [(system, [t for t in names if ckeys[t] not in cache]) for system, names in groups]
        n_todo = sum(len(names) for _, names in todo)

        if n_todo and self.available:
            chunks = [(system, names[i:i + self.batch])
                      for system, names in todo for i in range(0, len(names), self.batch)]
            fresh: dict[str, str] = {}          # что добавилось в кэш этим запросом
            done = 0
            guard = threading.Lock()

            def ask_chunk(system: str, chunk: list[str], c: httpx.Client) -> dict[str, str]:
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
                system, chunk, c = job
                got = ask_chunk(system, chunk, c)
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
                                cache[ckeys[t]] = verdict
                                fresh[ckeys[t]] = verdict
                    else:
                        # Отказ пакета (429, таймаут, нечитаемый ответ) — не
                        # данные: в кэш он не идёт, иначе один сбой навсегда
                        # оставил бы эти кандидаты без фильтра. Запрос при этом
                        # не падает — деградация прежняя: пустой вердикт,
                        # кандидат едет дальше и попадёт под остальные правила.
                        self.failed_batches += 1
                    if progress:
                        progress(f"    классификация: {min(done, n_todo)}/{n_todo}")

            with httpx.Client() as c:
                if len(chunks) == 1 or WORKERS <= 1:
                    for system, chunk in chunks:
                        one((system, chunk, c))
                else:
                    with ThreadPoolExecutor(max_workers=min(WORKERS, len(chunks))) as ex:
                        list(ex.map(one, [(system, chunk, c) for system, chunk in chunks]))
            _merge_cache(cache_file, fresh)

        verdicts = {t: cache.get(ckeys[t], "") for t in terms}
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
            # Фраза самого запроса — технология по определению запроса, а не
            # метод исследования (`method_overruled`); правило одно и то же
            # на любом прогоне и в кэш, как и относимость, не пишется.
            if cat == METHOD and method_overruled(t, search_terms):
                fixed[t] = TECH
                self.method_overruled += 1
                if progress:
                    progress(f"    относимость: «{t}» — вердикт «метод исследования» снят "
                             f"(фраза запроса)")
                continue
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
