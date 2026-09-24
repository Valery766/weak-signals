"""Клиент OpenAlex.

Тарифы (проверено 9 сентября 2026 на help.openalex.org/access/example-costs):
  без ключа            $0.10 в день
  с бесплатным ключом  $1.00 в день  (~10 000 вызовов list/filter)
  list + filter        $0.10 за 1000 вызовов
  полнотекстовый поиск $1.00 за 1000 вызовов
  получение одной сущности — бесплатно
Отсюда стратегия: скачиваем корпус области ОДИН раз постранично по 200 записей,
все временные ряды по терминам считаем локально, без запроса на каждый термин.

Кончился бюджет — источник НЕ замолкает молча. Молчаливый отказ опаснее
ошибки: пустой ряд неотличим от «о технологии никто не пишет», в признаки
уходят нули, а ряд arXiv по умолчанию идёт через индекс OpenAlex —
обнуляются сразу два самых сильных положительных предиктора модели.

Порядок действий при `429 Insufficient budget` (правка 21.09.2026):

1. **Ключ исчерпан — пробуем анонимный пул.** У пула СВОЙ дневной бюджет,
   и это не предположение, а замер заголовков в один и тот же момент
   (21.09.2026, 04:30 МСК): с ключом `x-ratelimit-limit-usd: 1`,
   `remaining-usd: 0` → 429; без ключа `limit-usd: 0.1`,
   `remaining-usd: 0.0979` → 200. Запись 17.09.2026 «пул отвечает тем же
   429» описывала день, когда кончились ОБА бюджета (они сбрасываются
   в полночь UTC одновременно), и была ошибочно обобщена в правило.
2. **Откат громкий, а не тихий.** Переход печатается предупреждением и
   виден в `/api/health` (`режим: анонимный пул`): бюджет там в десять раз
   меньше ($0.10 против $1.00 в день), это режим доживания прогона, а не
   штатная работа. Так исходное требование «не маскировать отказ»
   соблюдено: маскировка — это молчание, а не работающий запасной путь.
3. **Отказал и пул — источник недоступен.** `OpenAlexUnavailable`,
   предупреждение в лог и запрет на дальнейшие запросы в этом прогоне
   (нули в кэш при этом не попадают: коннекторы кэшируют только успешные
   ответы, см. `ws.sources.openalex_src`).

Откат выключается `OPENALEX_ANON_FALLBACK=0` — на случай, когда анонимный
пул нужно беречь для другой задачи на том же адресе.

## Потолок кредитов на пользовательский запрос (21.09.2026)

Откат в анонимный пул — лечение симптома: он помогает, когда бюджет уже
кончился. Причину показал замер расхода на один запрос жюри по финтеху
(холодный кэш, настоящий код планирования обращений, 59 широких фраз,
70 кандидатов):

| шаг | поисков | рядов | кредитов |
|---|---|---|---|
| проверка поисковых фраз | 0 | 40 | 40 |
| сбор документов (OpenAlex + arXiv) | 118 | 0 | 1 180 |
| признаки кандидатов | 0 | 209 | 209 |
| подтверждения кандидатов | 414 | 0 | 4 140 |
| проверка терминности | 0 | 12 | 12 |
| **итого** | **532** | **261** | **5 581** (0,56 $) |

Дневной лимит ключа — 10 000 кредитов (1,00 $), то есть двух вопросов жюри
хватало, чтобы закрыть источник на сутки. Поэтому у источника теперь есть
жёсткий потолок расхода НА ПОЛЬЗОВАТЕЛЬСКИЙ ЗАПРОС (`MAX_CREDITS`,
`WS_OPENALEX_MAX`) — ровно как `MAX_REQUESTS` у Google News, только бережём
не репутацию адреса, а кошелёк.

Три правила потолка:

* **счётчик общий на процесс.** В OpenAlex ходят клиент этого модуля,
  коннектор arXiv (ряд препринтов идёт через индекс OpenAlex) и проверка
  поисковых фраз. Кошелёк у них один, значит и счётчик один;
* **приоритет у дешёвого.** Ряд по годам стоит 1 кредит и идёт в признаки
  модели — это самый ценный кредит из потраченных; поиск документов стоит
  10 и всего лишь пополняет пул. Поэтому поискам достаётся
  `MAX_CREDITS - SERIES_RESERVE`, а последние `SERIES_RESERVE` кредитов
  может занять только ряд. Так исчерпание бюджета не обнуляет признаки
  кандидатов — а именно публикации OpenAlex и препринты arXiv два самых
  сильных положительных предиктора модели;
* **исчерпание — не отказ.** Источник исправен, это мы решили больше его не
  тревожить. Счётчики отказов не трогаем, но в реестре здоровья появляется
  честная отметка «ограничен», её видно в `/api/health`, в сводке расхода и
  в отчёте о прогоне.

`WS_OPENALEX_MAX=0` снимает потолок — так ходят офлайновые пересчёты
датасета (`scripts/compute_features.py` и соседи), где счёт идёт на десятки
тысяч терминов и потолок «на запрос» бессмысленен.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Iterator

import httpx

from .sources import health, runctx

log = logging.getLogger(__name__)
BASE = "https://api.openalex.org"

WORK_FIELDS = ",".join([
    "id",
    "title",
    "publication_year",
    "type",
    "cited_by_count",
    "primary_topic",
    "topics",
    "keywords",
    "authorships",
    "primary_location",
    "abstract_inverted_index",
])


# Пауза между успешными запросами без ключа: вежливый темп для анонимного пула.
ANON_PAUSE_S = float(os.getenv("OPENALEX_ANON_PAUSE_S", "0.15"))


# --- бюджет кредитов на пользовательский запрос ----------------------------
# Тариф замерен командой 21.09.2026 по заголовку `x-ratelimit-cost-usd`:
# поиск документов (полнотекстовый фильтр `title_and_abstract.search`) —
# 10 кредитов, ряд по годам (тот же фильтр, но `group_by`) — 1 кредит.
# Кредит стоит 0,0001 $: дневной лимит бесплатного ключа 1,00 $ = 10 000
# кредитов (help.openalex.org/access/example-costs).
SEARCH_COST = int(os.getenv("WS_OPENALEX_SEARCH_COST") or 10)
SERIES_COST = int(os.getenv("WS_OPENALEX_SERIES_COST") or 1)
# Проверка готовности (`OpenAlex.remaining`) — это `/works?per_page=1` БЕЗ
# полнотекстового фильтра, то есть цена такая же, как у ряда: один кредит.
PROBE_COST = int(os.getenv("WS_OPENALEX_PROBE_COST") or SERIES_COST)
CREDIT_USD = 1.0 / 10_000

# Потолок расхода на один пользовательский запрос. 3 000 кредитов = 0,30 $.
# Было 1 500 (2 500 на стенде): глубокий сбор науки по 90 фразам съедает
# ~1 800 кредитов, и у финальных прогонов 23.09.2026 по роботам пропущено 425
# научных поисков подтверждений, по инфраструктуре ИИ — 1 364; сигналы научных
# ниш уходили в «недостаточно подтверждений». С 25.09 глубокий режим — режим
# по умолчанию, поэтому потолок под него: при пятнадцати вопросах жюри за день
# это 45 000 кредитов (`DAY_CREDITS`), расход закрывается предоплатой ключа,
# а не исчезновением источника на сутки. Ноль (или минус) снимает потолок:
# так ходят офлайновые пересчёты датасета.
MAX_CREDITS = int(os.getenv("WS_OPENALEX_MAX") or 3000)
# Сколько кредитов потолка может занять ТОЛЬКО ряд по годам. Признаки 70
# кандидатов стоят около 210 кредитов, проверка фраз — 40, проверка
# терминности — 12; 400 покрывает их все с запасом, и даже выбрав весь
# остаток на поиск документов, конвейер досчитает признаки до конца.
SERIES_RESERVE = int(os.getenv("WS_OPENALEX_SERIES_RESERVE") or 400)
# Суточный потолок кредитов на процесс — предохранитель от потока запросов, а
# не от длинного запроса. Замер по кэшу стенда: холодный запрос стоит 1 400–
# 1 500 кредитов, день экспертизы из двадцати запросов — около 30 000. 45 000
# (4,5 $) — полуторный запас к этому дню: штатной работе потолок не мешает, а
# зацикленному клиенту не даёт сжечь предоплату за час. Ноль снимает его
# совсем — так ходят офлайновые пересчёты датасета.
DAY_CREDITS = int(os.getenv("WS_OPENALEX_DAY_MAX") or 45000)
# Бюджет открывается заново через столько секунд после первого обращения
# окна: коннекторы живут одним экземпляром на весь процесс (`app.runtime`),
# и без окна источник замолчал бы навсегда после первого запроса жюри.
# Явный `reset_budget()` в разборе запроса делает то же самое сразу.
BUDGET_WINDOW_S = float(os.getenv("WS_OPENALEX_WINDOW_S") or 900)
# Через сколько секунд пробуем источник снова после «Insufficient budget».
# Отметка о недоступности жила до конца ПРОЦЕССА, а контейнер `api` живёт
# неделями: один ответ «денег нет» выключал OpenAlex (а вместе с ним и arXiv,
# который ходит тем же индексом) до перезапуска — и после полуночи UTC, когда
# дневной бюджет уже восстановился, источник всё равно молчал. Пауза длиннее
# самого прогона, поэтому внутри одного запроса поведение прежнее: кончился
# бюджет — дальше отвечаем из кэша, а не долбимся в 429.
UNAVAILABLE_TTL_S = float(os.getenv("WS_OPENALEX_DOWN_TTL_S") or 900)

# Ключ счётчика в контексте прогона. Счётчик больше НЕ модульный глобал:
# при `WS_QUERY_WORKERS=2` разбор запроса соседа обнулял счётчик живого
# прогона, и потолок «на запрос» переставал действовать ровно под нагрузкой
# (ревизия 1, п. 5; ревизия 3, §4). Подробности механики — в
# `ws.sources.runctx`.
BUDGET_KEY = "openalex"


def reset_budget() -> None:
    """Открыть бюджет кредитов заново — в начале пользовательского запроса.

    Интерфейс прежний, смысл другой: обнуляется счётчик ЭТОГО прогона, а не
    общий на процесс. Соседний запрос своего расхода при этом не теряет и
    чужого не открывает.
    """
    runctx.reset(BUDGET_KEY, MAX_CREDITS, BUDGET_WINDOW_S, name="запрос")
    health.tracker("openalex", "OpenAlex").unlimit()
    # Отметка «ключ исчерпан» общая на процесс и снималась только вручную:
    # после паузы её надо забыть, иначе `credentials()` перестаёт прикладывать
    # ключ даже тогда, когда его дневной бюджет давно восстановился.
    if _KEY_STATE.get("до") and time.time() >= float(_KEY_STATE["до"]):
        reset_key_state()


def spent_credits() -> int:
    """Сколько кредитов израсходовано в текущем окне.

    Имя не случайное: сводку расхода стенда (`app._raw_spend`) интересует
    именно счётчик источника — он знает цену вызова точнее заголовков,
    которых анонимный пул не всегда отдаёт. Из потока своего прогона отвечает
    расходом этого прогона, из постороннего (поток HTTP стенда) — расходом
    всего процесса.
    """
    return runctx.spent(BUDGET_KEY)


def process_credits() -> int:
    """Расход всех прогонов процесса в текущем окне."""
    return runctx.process_spent(BUDGET_KEY)


def note_spent(cost: int) -> None:
    """Записать расход, не спрашивая разрешения.

    Нужно там, где отказать нельзя: проверка готовности стенда
    (`OpenAlex.remaining`) обязана ответить остатком, даже когда потолок
    выбран, иначе оператор не узнает, чем всё кончилось.
    """
    runctx.note(BUDGET_KEY, cost, window_s=BUDGET_WINDOW_S)


def take(cost: int, what: str) -> bool:
    """Занять кредиты под один вызов. False — потолок исчерпан, в сеть не идём.

    `what` — что именно спрашивали (фраза или путь), попадает в лог: по нему
    видно, на чём кончился бюджет.
    """
    cost = max(int(cost), 0)
    if MAX_CREDITS <= 0:
        # Потолки сняты целиком — так ходят офлайновые пересчёты датасета
        # (`scripts/compute_features.py`), где терминов десятки тысяч.
        note_spent(cost)
        return True
    # Суточный предохранитель — до потолка на запрос и независимо от него.
    # Потолок на запрос ограничивает 0,15 $ на вопрос жюри, а поток вопросов
    # не ограничивает ничто: 432 запроса в сутки — это около 100 $, то есть
    # предоплата ключа кончается в первый же день, и дальше источник живёт на
    # дневном лимите, а потом не живёт вовсе.
    # Дешёвому вызову доступен весь потолок, дорогому — потолок без
    # заповедника: ряды признаков важнее широкого поиска документов.
    # Суточный предохранитель проверяется ПОСЛЕ потолка прогона: иначе
    # отказанные прогоном обращения списывались бы с суток (аудит 23.09.2026).
    limit = MAX_CREDITS if cost <= SERIES_COST else max(MAX_CREDITS - SERIES_RESERVE, 0)
    if runctx.take(BUDGET_KEY, cost, run_limit=limit, cap=MAX_CREDITS,
                   window_s=BUDGET_WINDOW_S):
        if not runctx.day_take(BUDGET_KEY, cost, DAY_CREDITS):
            if runctx.mark_logged(f"сутки:{BUDGET_KEY}"):
                log.warning("OpenAlex: суточный потолок %d кредитов (%.2f $) выбран — "
                            "дальше отвечаем из кэша", DAY_CREDITS, DAY_CREDITS * CREDIT_USD)
            health.tracker("openalex", "OpenAlex").limited(
                f"выбран суточный потолок {DAY_CREDITS} кредитов "
                f"({DAY_CREDITS * CREDIT_USD:.2f} $)")
            return False
        return True
    reason = (f"исчерпан бюджет {MAX_CREDITS} кредитов на запрос"
              + (f" (поиску документов отведены первые {limit})"
                 if limit != MAX_CREDITS else ""))
    if runctx.mark_logged(BUDGET_KEY):
        log.warning("OpenAlex: %s; израсходовано %d, «%s» пропущен — "
                    "дальше отвечаем из кэша", reason, runctx.spent(BUDGET_KEY), what)
    health.tracker("openalex", "OpenAlex").limited(reason)
    return False


class OpenAlexBudgetSpent(RuntimeError):
    """Потолок кредитов на запрос выбран — в сеть по этому вызову не идём.

    Отдельный тип, а НЕ `OpenAlexUnavailable`: источник исправен и завтра
    ответит, поэтому объявлять его недоступным (и замолкать до конца прогона)
    нельзя. Вызывающий обязан обойтись кэшем и не писать нули в кэш — ровно
    как при отказе.
    """


# Состояние ключа на весь процесс. В OpenAlex ходит не только клиент этого
# модуля: коннектор arXiv берёт свой ряд через индекс OpenAlex тем же ключом,
# напрямую. Без общего состояния получается худшее из двух — один уже перешёл
# на анонимный пул и считает ряды, а второй продолжает получать 429 с
# исчерпанным ключом и молча отдаёт пустоту по самым сильным признакам модели.
_KEY_STATE: dict[str, str] = {}


def key_exhausted() -> str:
    """Причина, если бюджет ключа кончился в этом процессе; иначе пустая строка."""
    return _KEY_STATE.get("причина", "")


def note_key_exhausted(reason: str) -> None:
    """Отметить исчерпание ключа для всех, кто ходит в OpenAlex в этом процессе.

    Отметка не вечная: рядом кладётся время, после которого её снимет
    `reset_budget()` в начале очередного запроса. Бюджет ключа восстанавливается
    в полночь UTC, а контейнер живёт неделями, — вечная отметка означала бы, что
    один неудачный час стоит недели работы с ключом.
    """
    if not _KEY_STATE.get("причина"):
        _KEY_STATE["причина"] = reason
        _KEY_STATE["до"] = str(time.time() + UNAVAILABLE_TTL_S)


def reset_key_state() -> None:
    """Забыть отметку (нужно автотестам и длинным процессам после полуночи UTC)."""
    _KEY_STATE.clear()


def credentials(params: dict) -> dict:
    """Дописать к параметрам запроса контакт и — пока бюджет жив — ключ.

    Единственное место, где решается «идти с ключом или без»: им пользуются
    и клиент этого модуля, и коннектор arXiv.
    """
    p = dict(params)
    p.setdefault("mailto", os.getenv("OPENALEX_MAILTO") or "")
    if not p.get("mailto"):
        p.pop("mailto", None)
    key = os.getenv("OPENALEX_API_KEY") or ""
    if key and not (key_exhausted() and _anon_fallback_on()):
        p["api_key"] = key
    return p


def _anon_fallback_on() -> bool:
    """Разрешён ли откат с исчерпанного ключа на анонимный пул.

    Читается при каждом обращении, а не один раз на импорте: прогоны
    запускаются из одного процесса с разными настройками окружения.
    """
    return os.getenv("OPENALEX_ANON_FALLBACK", "1").strip().lower() not in {"0", "нет", "no", "false"}


def call_cost(params: dict) -> int:
    """Во сколько кредитов обойдётся вызов с такими параметрами.

    Правило замерено, а не выведено из тарифной таблицы: тот же фразовый
    фильтр `title_and_abstract.search` стоит 10 кредитов, когда мы просим
    документы, и 1 кредит, когда просим `group_by` по годам. Отсюда и вся
    экономия ниже по течению: сначала спросить ряд за 1 кредит, а поиск за 10
    делать только там, где ряд сказал «работы есть».
    """
    return SERIES_COST if (params or {}).get("group_by") else SEARCH_COST


class OpenAlexUnavailable(RuntimeError):
    """Источник не ответил: запросы платные, а бюджета нет.

    Отдельный тип нужен, чтобы вызывающий отличал два разных факта:
    «OpenAlex ответил, публикаций нет» (пустой ряд — это результат) и
    «OpenAlex не ответил» (ряда нет вовсе, и нули писать нельзя ни в
    признаки, ни в кэш).
    """


def _budget_exhausted(headers) -> bool:
    """429 из-за денег, а не из-за частоты: не осталось ни дневного,
    ни предоплаченного бюджета (заголовки OpenAlex x-ratelimit-*-usd)."""
    def num(name: str) -> float:
        try:
            return float(headers.get(name, "") or "nan")
        except ValueError:
            return float("nan")
    daily, prepaid = num("x-ratelimit-remaining-usd"), num("x-ratelimit-prepaid-remaining-usd")
    known = [v for v in (daily, prepaid) if v == v]      # без NaN
    return bool(known) and all(v <= 0 for v in known)


def _no_budget(resp) -> bool:
    """Тот самый отказ «денег нет»: по заголовкам или по тексту ответа.

    Анонимный пул заголовки x-ratelimit-*-usd отдаёт не всегда, но в теле
    пишет «Insufficient budget. This request costs $0.001 but you only have
    $0 remaining», поэтому смотрим и туда.
    """
    if _budget_exhausted(getattr(resp, "headers", {}) or {}):
        return True
    try:
        return "insufficient budget" in (resp.text or "").lower()
    except Exception:  # noqa: BLE001 — тело может быть нечитаемым, это не повод падать
        return False


class OpenAlex:
    def __init__(self, api_key: str | None = None, mailto: str | None = None,
                 timeout: float = 60.0):
        self.api_key = api_key or os.getenv("OPENALEX_API_KEY") or ""
        self.mailto = mailto or os.getenv("OPENALEX_MAILTO") or ""
        self.client = httpx.Client(timeout=timeout, headers={
            "User-Agent": f"weak-signals/0.1 (mailto:{self.mailto})"
        })
        self.calls = 0
        self.cost_usd = 0.0
        # Пусто — источник рабочий; иначе здесь причина недоступности на
        # русском, и она же уходит в лог, в предупреждение прогона и в CSV.
        self.unavailable = ""
        # До какого момента держится отметка о недоступности (`time.time()`).
        self._down_until = 0.0
        # Пусто — работаем штатно; иначе причина перехода на анонимный пул.
        # Ключ при этом НЕ стирается: он понадобится в следующем прогоне,
        # после полуночи UTC, и по нему видно, что откат был именно с ключа.
        self.degraded = ""
        self._anon_mode = False

    @property
    def anonymous(self) -> bool:
        """Идут ли запросы без ключа — потому что его нет или он исчерпан."""
        return self._anon_mode or not self.api_key or bool(key_exhausted() and _anon_fallback_on())

    def _params(self, extra: dict) -> dict:
        p = dict(extra)
        if self.api_key and not self.anonymous:
            p["api_key"] = self.api_key
        if self.mailto:
            p["mailto"] = self.mailto
        return p

    def _go_anonymous(self, reason: str) -> None:
        """Перейти на анонимный пул и сказать об этом вслух — и всем в процессе."""
        self._anon_mode = True
        self.degraded = reason
        note_key_exhausted(reason)
        log.warning("OpenAlex: %s", reason)

    def _mark_unavailable(self, reason: str) -> None:
        """Пометить источник недоступным НА ПАУЗУ и сказать об этом вслух.

        Пауза, а не «навсегда»: отметка снимается сама через
        `UNAVAILABLE_TTL_S`. Клиент собирается один раз на процесс
        (`app.runtime`), контейнер живёт неделями, а дневной бюджет OpenAlex
        восстанавливается в полночь UTC — вечная отметка означала, что один
        ответ «Insufficient budget» выключает два самых сильных положительных
        предиктора модели (OpenAlex и работающий через него arXiv) до
        перезапуска контейнера.
        """
        if not self.unavailable:
            log.warning("OpenAlex недоступен на %d с: %s", int(UNAVAILABLE_TTL_S), reason)
        self.unavailable = reason
        self._down_until = time.time() + UNAVAILABLE_TTL_S

    def _revive_if_due(self) -> None:
        """Пауза после исчерпания бюджета вышла — пробуем снова."""
        if self.unavailable and time.time() >= self._down_until:
            self.unavailable = ""
            self.degraded = ""
            self._anon_mode = False
            self._down_until = 0.0
            reset_key_state()
            log.info("OpenAlex: пауза после исчерпания бюджета вышла, пробуем снова")

    def _get(self, path: str, params: dict, retries: int = 4) -> dict:
        # Бюджет кончился один раз — кончился до конца паузы. Без этого
        # 100 терминов × десяток запросов упираются в один и тот же 429 с
        # паузами, а результат всё равно один: источника нет.
        self._revive_if_due()
        if self.unavailable:
            raise OpenAlexUnavailable(f"OpenAlex {path} не ответил: {self.unavailable}")
        if runctx.stopped():
            # Прогон вышел за жёсткий дедлайн (`runctx.stop_after`). Тип — как у
            # исчерпанного бюджета: источник исправен, нули писать нельзя,
            # недоступным его не объявляем.
            if runctx.stop_logged_once():
                log.warning("OpenAlex: прогон вышел за жёсткий дедлайн — обращения не делались")
            raise OpenAlexBudgetSpent(f"OpenAlex {path}: прогон вышел за жёсткий дедлайн, "
                                      "обращение не делалось")
        last = None
        # Счётчик попыток ведём вручную: смена режима на анонимный пул —
        # это не неудачная попытка, а другой способ задать тот же вопрос,
        # и тратить на неё одну из четырёх попыток нельзя.
        attempt = 0
        while attempt < retries:
            # Потолок расхода проверяется ПЕРЕД КАЖДЫМ обращением, а не один
            # раз на вызов. OpenAlex тарифицирует каждый запрос, а цикл делает
            # до четырёх (плюс повтор без ключа при переходе на анонимный пул),
            # то есть фактический расход мог вчетверо превышать учтённый — и
            # потолок «на запрос» переставал что-либо ограничивать ровно тогда,
            # когда источник отвечает плохо. Проверка идёт ПОСЛЕ кэша
            # коннектора: повторный вопрос кредитов не стоит.
            if not take(call_cost(params), params.get("filter") or params.get("search") or path):
                raise OpenAlexBudgetSpent(
                    f"OpenAlex {path}: потолок {MAX_CREDITS} кредитов на запрос исчерпан "
                    f"(израсходовано {spent_credits()})")
            try:
                r = self.client.get(BASE + path, params=self._params(params))
                self.calls += 1
                cost = r.headers.get("x-ratelimit-cost-usd")
                if cost:
                    try:
                        self.cost_usd += float(cost)
                    except ValueError:
                        pass
                if r.status_code == 200:
                    if self.anonymous and ANON_PAUSE_S:
                        time.sleep(ANON_PAUSE_S)
                    return r.json()
                if r.status_code == 429 and _no_budget(r) and not self._anon_mode \
                        and self.api_key and _anon_fallback_on():
                    # Бюджет ключа кончился, но у анонимного пула он свой.
                    # Повторяем ТОТ ЖЕ запрос без ключа: научные признаки
                    # важнее того, что дальше прогон пойдёт на меньшем лимите.
                    self._go_anonymous(
                        "бюджет ключа OPENALEX_API_KEY исчерпан"
                        f" (сброс через {r.headers.get('x-ratelimit-reset', '?')} с)"
                        " — продолжаю через анонимный пул: у него свой дневной"
                        " бюджет, вдесятеро меньше ($0.10 против $1.00), то есть"
                        " режим доживания прогона, а не штатная работа")
                    continue
                if r.status_code == 429 and _no_budget(r):
                    # Денег нет ни у ключа, ни у пула. Отката больше нет —
                    # честно помечаем источник недоступным.
                    where = ("анонимного пула (бюджет ключа кончился раньше)" if self._anon_mode
                             else "ключа OPENALEX_API_KEY" if self.api_key
                             else "анонимного пула (ключ не задан)")
                    self._mark_unavailable(
                        f"HTTP 429 «Insufficient budget» — исчерпан бюджет {where}"
                        f" (сброс через {r.headers.get('x-ratelimit-reset', '?')} с)."
                        " Пополните бюджет ключа и повторите прогон: научные признаки"
                        " (публикации OpenAlex и препринты arXiv) без него не считаются")
                    raise OpenAlexUnavailable(f"OpenAlex {path} не ответил: {self.unavailable}")
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    last = f"HTTP {r.status_code}"
                    attempt += 1
                    continue
                r.raise_for_status()
                attempt += 1
            except httpx.RequestError as exc:
                last = str(exc)
                time.sleep(2 ** attempt)
                attempt += 1
        raise RuntimeError(f"OpenAlex {path} не ответил: {last}")

    def remaining(self) -> dict:
        """Остаток дневного лимита (по заголовкам последнего ответа).

        Этой командой проверяют готовность стенда перед прогоном, поэтому она
        отвечает не только цифрами: `доступен: False` и причина — когда денег
        уже нет, `режим: анонимный пул` — когда кончился ключ, но прогон
        продолжится на меньшем бюджете. Проверка готовности обязана показывать
        остаток того пула, которым СЕЙЧАС пользуется клиент, поэтому при
        исчерпанном ключе она переспрашивает анонимно — как это сделает и
        любой рабочий запрос.
        """
        # Проверка готовности идёт мимо потолка (`note_spent`, а не `take`):
        # отказать здесь — значит оставить оператора стенда без ответа про
        # остаток именно тогда, когда остаток и интересен. Цена — один кредит,
        # а не десять: десять стоит ПОЛНОТЕКСТОВЫЙ фильтр, а здесь его нет
        # (`/works?per_page=1`). Учтённая десятка искажала сводку расхода.
        note_spent(PROBE_COST)
        r = self.client.get(BASE + "/works", params=self._params({"per_page": 1}))
        self.calls += 1
        if r.status_code == 429 and _no_budget(r) and not self._anon_mode \
                and self.api_key and _anon_fallback_on():
            self._go_anonymous(
                "бюджет ключа OPENALEX_API_KEY исчерпан"
                f" (сброс через {r.headers.get('x-ratelimit-reset', '?')} с)"
                " — продолжаю через анонимный пул: у него свой дневной бюджет,"
                " вдесятеро меньше ($0.10 против $1.00)")
            # Второй вызов тоже оплачен сервисом — значит, тоже учтён.
            note_spent(PROBE_COST)
            r = self.client.get(BASE + "/works", params=self._params({"per_page": 1}))
            self.calls += 1
        h = r.headers
        if r.status_code == 429 and _no_budget(r):
            where = ("анонимного пула (бюджет ключа кончился раньше)" if self._anon_mode
                     else "ключа" if self.api_key else "анонимного пула")
            self._mark_unavailable(f"HTTP 429 «Insufficient budget» — бюджет {where} исчерпан")
        return {
            "limit": h.get("x-ratelimit-limit"),
            "remaining": h.get("x-ratelimit-remaining"),
            "remaining_usd": h.get("x-ratelimit-remaining-usd"),
            "доступен": not self.unavailable,
            "причина": self.unavailable or None,
            "режим": "анонимный пул" if self.anonymous else "ключ",
            "деградация": self.degraded or None,
        }

    def year_counts(self, search: str, field: str = "title_and_abstract.search") -> dict[int, int]:
        """Годовой ряд для поискового выражения. Один вызов."""
        data = self._get("/works", {
            "filter": f"{field}:{search}",
            "group_by": "publication_year",
            "per_page": 200,
        })
        out = {}
        for g in data.get("group_by", []):
            if str(g["key"]).isdigit():
                out[int(g["key"])] = g["count"]
        return out

    def topics_search(self, query: str, per_page: int = 10) -> list[dict]:
        """Поиск тем OpenAlex по свободному запросу пользователя."""
        data = self._get("/topics", {"search": query, "per_page": per_page})
        return data.get("results", [])

    def iter_works(self, filters: str, per_page: int = 200,
                   max_records: int | None = None,
                   select: str = WORK_FIELDS) -> Iterator[dict]:
        """Постраничная выгрузка работ курсором. per_page=200 — максимум OpenAlex."""
        cursor = "*"
        fetched = 0
        while cursor:
            data = self._get("/works", {
                "filter": filters,
                "per_page": per_page,
                "cursor": cursor,
                "select": select,
            })
            results = data.get("results", [])
            if not results:
                return
            for w in results:
                yield w
                fetched += 1
                if max_records and fetched >= max_records:
                    return
            cursor = data.get("meta", {}).get("next_cursor")

    def count(self, filters: str) -> int:
        data = self._get("/works", {"filter": filters, "per_page": 1})
        return data.get("meta", {}).get("count", 0)


def abstract_text(inverted: dict | None) -> str:
    """Восстановление текста аннотации из inverted index OpenAlex."""
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)
