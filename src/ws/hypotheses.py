"""Гипотезы аналитика — третий канал кандидатов этапа 2.

Зачем он есть. Кандидаты живого поиска извлекаются из документов, которые
удалось собрать по поисковым фразам темы. Настоящий слабый сигнал живёт в
одной-двух заметках вендорского блога или узкой ленты, и в пул сбора он
попадает не всегда: в замере 23.09.2026 у 19 сигналов методологов из 44
пропавших в собранном пуле не было ни одного документа — извлекать было не из
чего. Аналитик в такой ситуации не ждёт, пока тема сама всплывёт в ленте: он
записывает, какие узкие технологии ожидает увидеть в направлении, и проверяет
каждую по источникам. Так же устроен и этот канал.

Как это работает. Языковая модель из списка ТЗ (Qwen3 235B — самая широкая
память в каталоге, роль `ws.llm.ROLE_HYP`) по НАЗВАНИЮ тематики называет
узкие технологии-механизмы: имя, как его пишет отрасль, один-два синонима,
компании, если уверена, и одну фразу «где об этом пишут». Каждая гипотеза
проверяется живым поиском тем же кодом, что и строка реестра методологов
(`ws.knowledge`): подтверждения ищутся в открытых источниках в момент
запроса, признаки считаются по имени из сети, дальше — модель этапа 1,
правила зрелости и ранг без каких-либо преимуществ.

Граница честности, одна на код, документы и презентацию: **гипотеза — вход
поиска, не выдача; без документа позиции нет.** Что из этого следует:

* модели не показывают ни датасет, ни его формулировки, ни стартовые
  списки фраз `SEED_TERMS`/`SEED_TERMS_WIDE` (они составлены по механизмам
  датасета): вход промпта — только русское и английское название темы и
  текст запроса. Этот модуль не импортирует `ws.knowledge` вовсе, а тест
  `tests/test_hypotheses.py` проверяет, что на пути генерации ни датасет,
  ни стартовые списки не читаются;
* гипотеза без двух независимых документов, найденных живым поиском, в
  выдачу не попадает — она названа в исключённых с причиной «гипотеза
  аналитика: не подтверждена документами — …»;
* имя гипотезы НЕ считается проверенным (в отличие от реестра методологов):
  правило «устоялось ли название» работает, но по объединению пула сбора и
  найденных подтверждений — в пуле сбора гипотезы обычно нет;
* компании, названные моделью, — только поисковые запросы: новость о компании
  засчитывается лишь при упоминании технологии, а в паспорте они помечены
  «подсказка модели, не подтверждение»;
* никаких `KB_FIRST` и обходов правил: происхождение видно, порядок — по рангу.

Гипотеза, которую живой поиск вынес и сам (совпало имя или синоним), второй
строки не заводит: находка получает паспорт гипотезы и её синонимы для поиска
подтверждений, происхождение — «живой поиск и гипотеза аналитика».

Канал включён по умолчанию и выключается переменной `WS_HYPOTHESES=0` или
полем запроса `hypotheses=false`. Счётчики — `stats.hypotheses` в ответе,
с тождеством: предложено = проверено + срезано бюджетом, а проверено =
слилось с живыми + в ТОП + ниже ТОП + не подтверждено + снято фильтром +
снято правилами + не проверено по времени.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .llm import RUBRIC_TAIL, TERM_GENERIC, clean_phrase, display_name, is_rubric, json_of
from .sources.base import normalize

log = logging.getLogger(__name__)

# Как канал называется в выдаче: одна формулировка на интерфейс, отчёт и причины.
TITLE = "гипотезы аналитика"
SOURCE = "гипотеза аналитика"
ORIGIN_HYP = "гипотеза аналитика, подтверждена поиском"
ORIGIN_BOTH = "живой поиск и гипотеза аналитика"
# Название шага для лога модели; по его началу `ws.llm.step_role` выбирает роль.
STEP = "гипотезы аналитика"

# Сколько гипотез берём в проверку: глубокий поиск — 60, обычный — 30. Каждая
# стоит признаков по сети и подтверждений (≈ 1,3 ₽ и 2–3 с в нынешней
# параллельности), поэтому бюджет свой и от бюджета живых кандидатов не зависит.
HYP_MAX = int(os.getenv("WS_HYP_MAX") or 60)
HYP_MAX_NORMAL = int(os.getenv("WS_HYP_MAX_NORMAL") or 30)
# Сколько обращений к платному веб-поиску получает одна гипотеза в шаге
# подтверждений: имя, русская формулировка или синоним — не шесть фраз, как
# у строки реестра с готовыми формулировками прессы (0,49 ₽ за обращение).
HYP_YANDEX_TERMS = 2
# И одно обращение к ленте Google News — её потолок на запрос самый маленький.
HYP_GNEWS_TERMS = 1
# Резервы новостных бюджетов под подтверждения гипотез — по образцу
# `stage2.KB_GNEWS_RESERVE`: сбор и вторая волна видят потолок меньше на
# резерв, а шаг подтверждений гипотез получает его целиком. Яндекс — в
# обращениях на обычный прогон; глубокий умножает на свою глубину.
HYP_GNEWS_RESERVE = int(os.getenv("WS_GNEWS_HYP_RESERVE") or 10)
HYP_YANDEX_RESERVE = int(os.getenv("WS_YANDEX_HYP_RESERVE") or 16)
# Генерация идёт не одним ответом, а тремя заходами-«срезами» параллельно:
# каждому срезу — своя группа подобластей и треть списка. Причин две. Первая
# — надёжность: на OpenAI-совместимом эндпоинте каталога Qwen3 235B ответ на
# 60 гипотез (3–4 тыс. токенов) обрывался «Server disconnected» и уходил на
# запасную модель (замер 25.09.2026), тогда как ответы на ~1 тыс. токенов
# (карточки) у той же модели идут штатно. Вторая — разнообразие: один
# список сползает в однотипный ряд, а три среза покрывают направление
# слоями, как это делает `wide_terms` для поисковых фраз.
# Первый срез оговаривает «если у направления есть физический слой»: в
# дымовом прогоне по финтеху (25.09.2026) без оговорки модель выдумала
# «photonic payment authentication chip», «nanomagnetic transaction tag»,
# «graphene-based secure element» — ни одна не нашла ни документа.
LENSES = (
    "физический слой, если он есть у направления (оборудование, материалы, чипы, сенсоры), "
    "иначе — протоколы, форматы данных и инфраструктурные механизмы",
    "алгоритмы, модели, протоколы, форматы данных и средства разработки",
    "эксплуатация, безопасность, отраслевые применения, экономика, измерения и стандарты",
)
HYP_LENS_WORKERS = 3
# Ответ одного среза — 20–25 гипотез с синонимами, ≈ 1–1,5 тыс. токенов.
HYP_MAX_TOKENS = 2500
# Предел ожидания ответа модели на один срез. Общий `WS_LLM_TIMEOUT_S` = 60 с
# подобран под карточки; крупная модель пишет тысячу токенов дольше. Шаг идёт
# параллельно сбору документов, поэтому минуты здесь не стоят времени ответа.
HYP_TIMEOUT_S = float(os.getenv("WS_HYP_TIMEOUT_S") or 180)
# Сколько просить сверх бюджета: часть снимет фильтр рубрик и повторов.
HYP_ASK_EXTRA = 6
# Меньше этого — ответ негоден: модель ответила пустым списком (Qwen3 235B на
# первой версии промпта отвечал `{"hypotheses": []}` за секунду), и класть такой
# ответ в кэш на 30 суток нельзя — вопрос жюри по этой теме остался бы без
# канала навсегда. Негодный ответ не кэшируется, и вызов уходит на запасную модель.
HYP_MIN_ANSWER = 3
MAX_ALIASES = 3
MAX_COMPANIES = 3
MIN_WORDS, MAX_WORDS = 2, 5

# Причины исключения. Префиксы — по ним считаются счётчики канала и по ним же
# жюри отличает «не подтверждена документами» от «снята правилом зрелости».
UNCONFIRMED = "гипотеза аналитика: не подтверждена документами — "
FILTERED = "гипотеза аналитика снята фильтром «технология или нет»: "
UNCHECKED = ("гипотеза аналитика не проверена: истёк общий бюджет времени запроса, "
             "подтверждения и признаки по ней не считались")


def enabled(flag: bool | None = None) -> bool:
    """Включён ли канал: явный флаг запроса важнее переменной окружения.

    По умолчанию ВКЛЮЧЁН (в отличие от реестра методологов): датасет в
    генерации не участвует, а каждая позиция всё равно стоит только на
    документах, найденных живым поиском в момент запроса.
    """
    if flag is not None:
        return bool(flag)
    return (os.getenv("WS_HYPOTHESES") or "1").strip().lower() not in ("0", "false", "no", "off", "нет")


def limit(deep: bool = False) -> int:
    """Сколько гипотез берём в проверку в этом режиме."""
    return max(int(HYP_MAX if deep else HYP_MAX_NORMAL), 0)


def key(name: str) -> str:
    """Имя для сопоставления: нижний регистр, только буквы и цифры."""
    return " ".join(re.findall(r"[a-z0-9а-яё]+", (name or "").lower()))


HYP_SYSTEM = """Ты аналитик технологического скаутинга. Тебе называют
технологическое направление. Запиши гипотезы: какие УЗКИЕ технологии-механизмы
этого направления сейчас на ранней стадии — о них уже есть препринты,
репозитории, стартапы на seed/Series A или первые пилоты, но массового рынка
ещё нет. Опирайся на всё, что знаешь об отрасли; каждую гипотезу мы сами
проверим по открытым источникам, поэтому назвать спорную узкую технологию
лучше, чем пропустить. Пустой или короткий список бесполезен.

Правила для каждой гипотезы:
- name_en — 2–5 английских слов так, как пишет отрасль в заголовках
  препринтов, репозиториев и новостей о раундах; у фразы обязан быть
  носитель: метод, устройство, протокол, материал, архитектура, продуктовая
  категория. «Какой именно механизм устроен по-новому» — это и есть имя;
- не рубрики и не зонтики: «energy storage solutions», «smart grid technology»,
  «precision medicine» запрещены; нужны «grid forming inverter control»,
  «solid state sodium battery», «microbial electrosynthesis reactor»
  (примеры нарочно из чужих отраслей — образец узости, а не подсказка);
- слова-обёртки запрещены: technology, technologies, solutions, systems,
  applications, platform, infrastructure, market, industry, innovation,
  trends, management, development, tools;
- не повторяй само направление и его синонимы;
- не называй зрелые массовые технологии (старше десяти лет, стандарты,
  продукты с массовым рынком);
- разные подобласти направления, а не однотипный ряд: материалы, чипы,
  протоколы, средства разработки, эксплуатация, безопасность, отраслевые
  применения, экономика, измерения, стандарты;
- name_ru — как об этом написали бы по-русски в отраслевом издании
  (принятая формулировка, не побуквенный перевод);
- aliases — 1–2 синонима, как ещё называют то же самое в прессе и статьях
  (аббревиатура, другой порядок слов, соседняя формулировка);
- companies — 0–2 компании или проекта, если уверен; иначе пусто;
- where — где об этом пишут, не длиннее шести слов (тип источника,
  сообщество, конференция, лента).

Отвечай кратко, без пояснений вокруг. Верни ТОЛЬКО JSON:
{"hypotheses": [{"name_en": "...", "name_ru": "...", "aliases": ["..."],
                 "companies": ["..."], "where": "..."}]}"""


def _user(topic_ru: str, topic_en: str, text: str, n: int, lens: str = "") -> str:
    """Вход промпта — название темы, текст запроса и подобласти среза. Больше ничего."""
    lines = [f"Направление: {topic_ru or text}" + (f" ({topic_en})" if topic_en else ""),
             f"Запрос пользователя: «{text}»."]
    if lens:
        lines.append(f"Подобласти этого захода: {lens}.")
    lines.append(f"Дай {n} гипотез.")
    return "\n".join(lines)


def _topic_words(topic_en: str, text: str) -> tuple[str, ...]:
    return tuple(w for w in re.findall(r"[a-zA-Z0-9]+", f"{topic_en} {text}".lower()) if len(w) > 2)


def _words(name: str) -> list[str]:
    return normalize(name).split()


# Служебные слова, которые не считаются содержательными при проверке зонтика.
_FUNCTION_WORDS = {"for", "of", "in", "on", "and", "the", "with", "to", "via", "from", "using",
                   "at", "by", "or", "an", "a", "into", "over", "under", "as", "per"}


def is_umbrella(name: str, topic_words: tuple[str, ...] = ()) -> bool:
    """Зонтик вместо механизма — стро́же, чем `is_rubric` у поисковых фраз.

    `is_rubric` снимает хвост-рубрику только у коротких фраз: у длинной
    обёртка обычно уточняет предмет («robot fleet orchestration software»).
    Для гипотез это не так: запасная модель на первой версии промпта отвечала
    списком вида «ai security incident response systems», «ai security threat
    hunting tools» — четыре-пять слов, из которых содержательных нет. Два
    признака зонтика: последнее слово — рубрика (tools, frameworks, systems,
    platforms, solutions, techniques, …) при любой длине; содержательных слов
    (не тема, не общие определения, не рубрики, не служебные) меньше двух.
    Настоящие имена механизмов это проходят: «ai model watermarking»,
    «homomorphic encryption for ai», «privacy-preserving ai training».
    """
    words = _words(name)
    if not words:
        return True
    if words[-1] in RUBRIC_TAIL:
        return True
    topic = {w for t in topic_words for w in _words(t)}
    filler = TERM_GENERIC | RUBRIC_TAIL | _FUNCTION_WORDS | topic
    content = [w for w in words if w not in filler and len(w) > 1]
    return len(content) < 2


def clean(items, topic_words: tuple[str, ...] = (), topic_en: str = "") -> list[dict]:
    """Ответ модели → список гипотез в форме, пригодной для поиска.

    Снимаем рубрики и обёртки (`ws.llm.is_rubric`, те же правила, что у
    поисковых фраз), имена короче двух и длиннее пяти слов, повторы по ключу
    имени и имя, совпавшее с самим направлением. Синонимы и компании
    чистятся так же; порядок модели сохраняется — он и есть порядок проверки.
    """
    out: list[dict] = []
    seen: set[str] = set()
    topic_key = key(topic_en)
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        name = clean_phrase(str(it.get("name_en") or it.get("name") or "")).lower()
        words = _words(name)
        if (not (MIN_WORDS <= len(words) <= MAX_WORDS) or is_rubric(name, topic_words)
                or is_umbrella(name, topic_words)):
            continue
        k = key(name)
        if not k or k in seen or k == topic_key:
            continue
        aliases: list[str] = []
        for a in it.get("aliases") or []:
            alias = clean_phrase(str(a or "")).lower()
            ak = key(alias)
            if (len(alias) >= 3 and ak and ak != k and ak not in {key(x) for x in aliases}
                    and len(_words(alias)) <= 6):
                aliases.append(alias)
        companies = []
        for c in it.get("companies") or []:
            firm = str(c or "").strip(" .·—-")
            if 2 <= len(firm) <= 60 and firm not in companies:
                companies.append(firm)
        seen.add(k)
        out.append({
            "name_en": name,
            "name_ru": str(it.get("name_ru") or "").strip() or name,
            "aliases": aliases[:MAX_ALIASES],
            "companies": companies[:MAX_COMPANIES],
            "where": str(it.get("where") or "").strip()[:200],
            "why": str(it.get("why") or "").strip()[:200],
        })
    return out


def _items(data) -> list:
    return data.get("hypotheses", data) if isinstance(data, dict) else data


def answer_is_useful(text: str) -> bool:
    """Годен ли ответ модели: JSON с непустым списком гипотез (см. `HYP_MIN_ANSWER`)."""
    try:
        items = _items(json_of(text))
    except (ValueError, TypeError):
        return False
    return isinstance(items, list) and len(items) >= HYP_MIN_ANSWER


def _round_robin(lists: list[list]) -> list:
    """Списки срезов вперемежку: срез бюджета не должен отрезать целый срез."""
    out: list = []
    for i in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if i < len(lst):
                out.append(lst[i])
    return out


def generate(llm, topic_ru: str, topic_en: str, text: str, limit: int = HYP_MAX) -> list[dict]:
    """Гипотезы по названию темы: три параллельных вызова модели роли `ROLE_HYP`.

    Каждый вызов — свой срез подобластей (`LENSES`) и треть списка; ответы
    сливаются вперемежку и чистятся. Просим с запасом (часть снимет фильтр
    рубрик и зонтиков), отдаём весь очищенный список — сколько из него взять
    в проверку, решает вызывающий по своему бюджету, и разница между
    предложенным и взятым видна в счётчиках. Без ключа модели канал молчит;
    ответ кэшируется по (модель, шаг, вход), поэтому повтор той же темы даёт
    те же гипотезы — демо повторяемо. Пустой ответ среза негоден: в кэш не
    идёт, вызов уходит на запасную модель. Отказ одного среза не роняет шаг;
    отказ всех — исключение, которое конвейер превращает в `stats.hypotheses.error`.
    """
    if not getattr(llm, "available", False):
        return []
    ask = min(80, int(limit) + HYP_ASK_EXTRA)
    per = -(-ask // len(LENSES))
    failures: list[str] = []

    def one(lens: str) -> list | None:
        try:
            data = llm.complete_json(STEP, HYP_SYSTEM, _user(topic_ru, topic_en, text, per, lens),
                                     max_tokens=HYP_MAX_TOKENS, valid=answer_is_useful,
                                     timeout=HYP_TIMEOUT_S)
            items = _items(data)
            return items if isinstance(items, list) else []
        except Exception as exc:      # noqa: BLE001 — отказ среза не важнее остальных
            log.warning("гипотезы аналитика, срез «%s…»: %s", lens[:28], exc)
            failures.append(str(exc)[:160])
            return None

    with ThreadPoolExecutor(max_workers=HYP_LENS_WORKERS) as ex:
        answers = list(ex.map(one, LENSES))
    if all(a is None for a in answers):
        raise RuntimeError("модель не ответила ни по одному срезу: " + "; ".join(failures))
    return clean(_round_robin([a or [] for a in answers]), _topic_words(topic_en, text), topic_en)


def model_name(llm) -> str:
    """Читаемое имя модели шага — в паспорт гипотезы и в счётчики."""
    picker = getattr(llm, "model_for", None)
    return display_name(picker(STEP)) if callable(picker) else ""


def passport(h: dict, model: str = "") -> dict:
    """Что показываем в выдаче о происхождении позиции из гипотезы."""
    return {
        "source": SOURCE,
        "model": model,
        "name_en": h["name_en"],
        "why": h.get("why") or "",
        "where": h.get("where") or "",
        "aliases": list(h.get("aliases") or []),
        # Компании из памяти модели — подсказка для поиска, не подтверждение.
        "companies_hint": list(h.get("companies") or []),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def candidate(h: dict, model: str = "") -> dict:
    """Кандидат конвейера из гипотезы — та же форма, что у `knowledge.candidate`.

    `identity` — имя И синонимы: у гипотезы синонимы тоже её имена, по ним
    находка живого поиска узнаётся как та же технология. Русская
    формулировка идёт в русскоязычные источники.
    """
    name = h["name_en"]
    aliases = [a for a in (h.get("aliases") or []) if key(a) != key(name)]
    name_ru = str(h.get("name_ru") or name)
    return {
        "name_en": name,
        "name_ru": name_ru,
        "aliases": aliases,
        "aliases_ru": [name_ru] if re.search("[а-яё]", name_ru.lower()) else [],
        "identity": [v for v in dict.fromkeys(key(x) for x in [name] + aliases) if v],
        "companies": list(h.get("companies") or []),
        "docs": [],
        "hypothesis": passport(h, model),
    }


def match(cands: list[dict], hyps: list[dict]) -> tuple[list[dict], list[str]]:
    """Свести гипотезы с тем, что живой поиск уже нашёл сам.

    Совпало имя или синоним — отдельной строки не заводим: находка получает
    паспорт гипотезы (с отметкой `found_by_search`), её синонимы и компании
    для поиска подтверждений, а её собственные документы остаются при ней.
    Находка, уже несущая паспорт реестра методологов или другой гипотезы,
    вторую подсказку не берёт — гипотеза просто считается совпавшей.
    Возвращает гипотезы, которых в потоке ещё нет, и имена совпавших.
    """
    index: dict[str, dict] = {}
    for c in cands:
        # Поглощённые склейкой имена (`merged_from`) — тоже имена находки:
        # синонимы у неё обрезаны до четырёх, а поглощённых бывает больше, и
        # гипотеза, равная поглощённому имени, заводила бы вторую строку.
        for v in ([c.get("name_en")] + list(c.get("aliases") or [])
                  + list(c.get("merged_from") or [])):
            k = key(str(v or ""))
            if k:
                index.setdefault(k, c)
    fresh: list[dict] = []
    matched: list[str] = []
    for h in hyps:
        variants = list(h.get("identity") or [key(h["name_en"])])
        found = next((index[v] for v in variants if v in index), None)
        if found is None:
            fresh.append(h)
            continue
        matched.append(h["name_en"])
        if found.get("knowledge_base") or found.get("hypothesis"):
            continue
        found["hypothesis"] = dict(h["hypothesis"], found_by_search=True)
        found["companies"] = list(dict.fromkeys(list(found.get("companies") or [])
                                                + list(h.get("companies") or [])))[:4]
        found["aliases"] = list(dict.fromkeys(list(found.get("aliases") or [])
                                              + [h["name_en"]] + list(h.get("aliases") or [])))[:6]
        found["aliases_ru"] = list(dict.fromkeys(list(found.get("aliases_ru") or [])
                                                 + list(h.get("aliases_ru") or [])))
    return fresh, matched


def _passport_name(row: dict) -> str | None:
    p = row.get("hypothesis")
    return p.get("name_en") if isinstance(p, dict) else None


def ledger(checked: list[str], matched: list[str], top_rows: list[dict],
           also_rows: list[dict], excluded: list[dict],
           over_budget_reason: str) -> dict:
    """Счётчики канала по итогам прогона — с тождеством.

    Каждая взятая в проверку гипотеза учитывается ровно один раз: слилась
    с находкой живого поиска или другой позицией (`merged`), стоит в ТОП,
    ниже ТОП, не подтверждена документами, снята фильтром «технология или
    нет», снята правилами или моделью, не проверена по времени. Что не
    нашлось нигде — `lost`: это признак дефекта, а не режим, и молчать о
    нём нельзя (замер реестра 22.09.2026 нашёл именно такую потерю).
    """
    names = {n for n in checked}
    placed: dict[str, str] = {}

    def put(name: str | None, where: str) -> None:
        if name in names and name not in placed:
            placed[name] = where

    # Сначала — строки с паспортом гипотезы: это самое сильное свидетельство
    # о её судьбе. Совпадения по именам (`matched`, `merged_names`) идут после:
    # имя гипотезы может совпасть с именем, поглощённым склейкой у ДРУГОЙ
    # строки, и тогда без этого порядка гипотеза из ТОП считалась бы «слившейся».
    for r in top_rows + also_rows:
        p = r.get("hypothesis") or {}
        put(_passport_name(r), "merged" if p.get("found_by_search") else
            ("in_top" if r in top_rows else "below_top"))
    for r in excluded:
        p = r.get("hypothesis") or {}
        reason = str(r.get("exclusion_reason") or "")
        if p.get("found_by_search"):
            put(_passport_name(r), "merged")
        elif reason.startswith(UNCONFIRMED):
            put(_passport_name(r), "not_confirmed")
        elif reason.startswith(FILTERED):
            put(_passport_name(r), "filtered")
        elif reason == over_budget_reason or reason.startswith(UNCHECKED):
            put(_passport_name(r), "cut_by_deadline")
        else:
            put(_passport_name(r), "rejected")
    for n in matched:
        put(n, "merged")
    for r in top_rows + also_rows + excluded:
        for n in r.get("merged_names") or []:
            put(n, "merged")
    out = {k: 0 for k in ("merged", "in_top", "below_top", "not_confirmed",
                          "filtered", "rejected", "cut_by_deadline")}
    for where in placed.values():
        out[where] += 1
    out["confirmed"] = out["in_top"] + out["below_top"]
    lost = [n for n in checked if n not in placed]
    if lost:
        out["lost"] = lost
    return out
