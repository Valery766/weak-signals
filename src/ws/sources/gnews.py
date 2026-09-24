"""Google News RSS — свежие новости по любому запросу из сотен изданий.

Один запрос — до 100 заметок за последние недели с названием издания,
датой и ссылкой; работает и для русскоязычной ленты (hl=ru). Это главный
поставщик венчурно-новостных подтверждений: именно в таких новостях
(«стартап X привлёк раунд на Y») рождаются сигналы из датасета методологов.

Google News — агрегатор, поэтому уровень доверия ставим по изданию:
деловые и профильные СМИ — 2, остальное — 3, а тип документа — «новость».
Ряд по годам агрегатор не даёт (только свежее окно), поэтому в признаки
источник не входит — только в сбор кандидатов и подтверждения.

## Почему здесь свой транспорт, а не `_http.get`

20.09.2026 на стенде (ВМ Yandex Cloud) источник почти полностью отказывал:
за час работы 1 130 предупреждений, поровну по en и ru, наполовину
`503 Service Unavailable`, наполовину `[SSL: UNEXPECTED_EOF_WHILE_READING]`.
С ноутбука тот же запрос отвечал 200.

Разбор показал ДВА независимых ограничения, и путать их нельзя.

### 1. Установка соединений (чинится кодом)

Замеры с самой ВМ, «на холодную», в пределах дневного лимита адреса:

| как ходим | успех |
|---|---|
| новое соединение на каждый запрос (как было) | 14/30 |
| то же + браузерный User-Agent | 14/30 |
| одно keep-alive соединение, наш User-Agent | 28/30 |
| одно keep-alive соединение, 100 запросов подряд | 100/100 |
| три холодных процесса подряд, по 40 запросов | 120/120 |

Google придирчив к **установке соединений** с адреса дата-центра: по живому
соединению отдаёт свободно, а новое TLS-рукопожатие часто обрывает — отсюда и
`SSL: UNEXPECTED_EOF` (обрыв на рукопожатии), и часть `503`. Этот коннектор был
единственным, кто звал `httpx.get()` напрямую, то есть открывал новое
соединение на каждый термин; остальные источники ходят через общий клиент с
keep-alive и потому страдали меньше.

Отсюда правила: одно соединение на процесс (`POOL` = 2 — больше не нужно,
общая пауза `_pace` и так пропускает не больше 2,5 запроса в секунду);
на холодном пуле первый запрос делается в одиночку (`_cold_start`), иначе шесть
потоков этапа 2 кидаются открывать соединения разом и Google отказывает всем
(замер: 10 запросов — 10 отказов, ноль документов); терпеливые повторы на
`ConnectError`, потому что остаточные отказы приходятся именно на холодный пул.

### 2. Репутация адреса (кодом НЕ чинится)

У адреса есть дневной запас автоматических запросов. Когда он исчерпан, Google
отдаёт на любой запрос страницу «Sorry... your computer or network may be
sending automated queries» — `503` с HTML вместо ленты, одинаково по всем
соединениям, и keep-alive тут уже не помогает. Проверено прямо: после
нескольких сотен запросов за час с ВМ страница «Sorry» пришла и на
последовательный запрос, и на keep-alive.

Это важно для эксплуатации: **один пользовательский запрос этапа 2 делает около
290 обращений к Google News** (кандидаты + подтверждения × два языка). Несколько
таких запросов подряд исчерпывают запас адреса, и источник выключается целиком
— не из-за кода, а из-за объёма.

Поэтому код обязан бан УЗНАВАТЬ, а не долбиться в него: повторы блокировку
только продлевают. `_is_ban` распознаёт страницу «Sorry», после неё коннектор
молчит `BAN_COOLDOWN_S` (15 минут), отвечает из кэша и честно пишет причину в
`sources.health` — её видно в `/api/health` и в отчёте о прогоне.

Поэтому с 21.09.2026 у источника есть **жёсткий потолок обращений на
пользовательский запрос** (`MAX_REQUESTS`, по умолчанию 30 — как `MAX_REQUESTS`
у Яндекс.Поиска, только бережём не кошелёк, а репутацию адреса). Счётчик общий
на процесс: адрес у всех коннекторов, потоков и шагов один, и запас у него
тоже один. Когда потолок исчерпан, коннектор в сеть не идёт вовсе — отдаёт
кэш (в том числе просроченный) и отмечается в `sources.health` как
ограниченный: `пропущено_по_лимиту` и причина видны в `/api/health` и в отчёте
о прогоне. Это не отказ, и в долю отказов такие пропуски не попадают.

Потолок делится на подбюджеты: у проверки поисковых фраз (`ws.llm`) свой
маленький, у сбора и подтверждений — общий остаток. Так один шаг не съедает
весь запас у соседнего.

Остальное лечение объёма — выше по течению: меньше обращений на запрос (кэш,
дедупликация терминов, венчурные хвосты только к главным фразам) и опора на
Яндекс.Поиск и RSS-ленты для новостей. Транспорт лишь выжимает максимум из
того запаса, что есть.

Если живой запрос не удался, а в кэше есть просроченная запись — отдаём её и
помечаем ответ как несвежий: на экспертизе лучше показать новости недельной
давности с честной пометкой, чем пустой раздел.
"""

from __future__ import annotations

import contextlib
import html
import logging
import os
import re
import threading
import time
from datetime import datetime
from urllib.parse import quote_plus

import feedparser
import httpx

from . import health, runctx
from .base import NEWS, DiskCache, SourceDoc, clean_term
from .http import cache_set

log = logging.getLogger("ws.sources.gnews")

# User-Agent — тот же вежливый компромисс, что и в `_http.BROWSER_UA`: форма
# браузерной строки (иначе часть эндпоинтов Google режет «не-браузерные» UA),
# но с настоящим именем проекта и контактом. Замер на стенде: с этой строкой
# 28/30 успешных против 30/30 с полностью браузерной — разницу добирают
# повторы, маскироваться ради двух запросов из тридцати смысла нет.
UA = ("Mozilla/5.0 (compatible; weak-signals/0.1; "
      "+https://digital-projects.tech; valeracerevko766@gmail.com)")
RSS = "https://news.google.com/rss/search?q={q}&hl={hl}&gl={gl}&ceid={ceid}"

TIMEOUT = 20.0
# Пауза между запросами. Ограничение у Google на установку соединений, а не на
# их частоту, поэтому паузу держим небольшой — на замере 100 запросов подряд с
# шагом 0,4 с прошли без единого отказа.
GAP_S = 0.4
# Сколько держать соединение открытым без запросов. Между терминами проходят
# секунды, между запросами жюри — минуты; 5 минут покрывают и то и другое, а
# за ними соединение всё равно закроет сам Google.
KEEPALIVE_S = 300.0
# Сколько соединений держим. Два, а не по одному на поток: этап 2 ходит в
# источник в шесть потоков, но все они всё равно стоят в общей очереди `_pace`.
POOL = 2
RETRIES = 5
# Паузы перед повторами. Первая пара — обычный сетевой сбой, дальше — терпение
# на холодный пул: если Google не пускает нас установить соединение, помогает
# только подождать. Замер на стенде: единственный отказ за прогон из 40
# запросов приходился на самый первый запрос процесса и укладывался в 11 с
# ожидания — поэтому последняя пауза длинная.
BACKOFF_S = (1.0, 3.0, 7.0, 15.0)
RETRY_CODES = (403, 408, 429, 500, 502, 503, 504)

# --- бюджет обращений на пользовательский запрос ---------------------------
# Зачем. Запас автоматических запросов у адреса дневной и общий: его тратят и
# сбор документов, и проверка фраз, и подтверждения кандидатов. Замер на ВМ
# 20.09.2026: один запрос этапа 2 делал 291 обращение, после чего Google
# закрывал адрес целиком и источник выключался до конца экспертизы. Никакой
# транспорт этого не лечит — лечит только счётчик.
#
# Потолок намеренно маленький: Google News здесь не основной поставщик
# новостей, а дополнение к RSS-лентам и Яндекс.Поиску. Тридцать обращений —
# это венчурные запросы направления плюс главные фразы, то есть то, чего
# больше нигде не взять.
MAX_REQUESTS = int(os.getenv("WS_GNEWS_MAX") or 30)
# Бюджет открывается заново через столько секунд после первого обращения окна:
# коннекторы живут одним экземпляром на весь процесс (`app.runtime`), и без
# окна источник замолчал бы навсегда после первого же запроса пользователя.
# Явный `reset_budget()` делает то же самое сразу.
BUDGET_WINDOW_S = float(os.getenv("WS_GNEWS_WINDOW_S") or 900)

# Ключ счётчика в контексте прогона. Раньше это был модульный глобал, и
# `reset_budget()` соседнего запроса обнулял счётчик живого — потолок «30
# обращений на запрос» превращался в «30 на каждый разбор запроса», то есть
# защита адреса от бана Google не работала ровно при двух воркерах
# (ревизия 1, п. 5). Механика — в `ws.sources.runctx`.
BUDGET_KEY = "gnews"


def reset_budget() -> None:
    """Открыть бюджет обращений заново — в начале пользовательского запроса.

    Интерфейс прежний; обнуляется счётчик ЭТОГО прогона, а не общий на
    процесс.
    """
    runctx.reset(BUDGET_KEY, MAX_REQUESTS, BUDGET_WINDOW_S, name="запрос")
    health.tracker("gnews", "Google News").unlimit()


def spent_requests() -> int:
    """Сколько обращений израсходовано в текущем окне — для отчёта и тестов.

    Из потока своего прогона — расход этого прогона; из постороннего (поток
    HTTP, сводка расхода стенда) — расход всего процесса.
    """
    return runctx.spent(BUDGET_KEY)


def process_requests() -> int:
    """Расход всех прогонов процесса в текущем окне."""
    return runctx.process_spent(BUDGET_KEY)


def _take_slot(term: str, cap: int) -> int:
    """Занять обращение: 1, если можно идти в сеть, или 0, если бюджет исчерпан.

    `cap` — подбюджет конкретного экземпляра коннектора; общий потолок
    `MAX_REQUESTS` при этом действует всегда, потому что запас у адреса один
    на всех.
    """
    # Резерв прогона (`runctx.reserve`) — обращения, отложенные под поздний шаг:
    # ранние шаги видят потолок меньше на эту величину. Резерв считается от
    # ОБЩЕГО потолка, а не от подбюджета экземпляра: у проверки фраз свой
    # маленький коннектор (`llm.PROBE_NEWS_MAX` = 8), и вычитание резерва в 12
    # обращений из него обнулило бы проверку фраз целиком.
    limit = max(min(cap, MAX_REQUESTS, MAX_REQUESTS - runctx.reserved(BUDGET_KEY)), 0)
    if runctx.take(BUDGET_KEY, 1, run_limit=limit, cap=MAX_REQUESTS,
                   window_s=BUDGET_WINDOW_S):
        return 1
    if runctx.mark_logged(BUDGET_KEY):
        log.warning("Google News: бюджет %d обращений на запрос исчерпан, "
                    "дальше отвечаем из кэша; «%s» пропущен", limit, term)
    return 0


# Признаки страницы «Sorry...» — Google объявил адрес источником автоматических
# запросов и временно закрыл доступ всему адресу. Приходит как 503 с HTML.
BAN_MARKS = (b"automated queries", b"/sorry/", b"support.google.com/websearch/answer/86640")
# Сколько молчать после такой страницы. Повторы бан только продлевают, поэтому
# пауза длинная: на экспертизе выгоднее отдать новости из кэша и дать адресу
# остыть, чем стучаться и держать блокировку открытой.
BAN_COOLDOWN_S = 900.0

# Если источник объявлен отказавшим, столько секунд не ходим в сеть вовсе:
# отдаём просроченный кэш и идём дальше. Иначе прогон из сотен терминов
# встанет на повторах (26 с ожидания × сотня запросов), а результат всё равно
# будет один — источника нет. По истечении паузы один запрос идёт как проба:
# ответил — авария снята, не ответил — ждём ещё столько же.
COOLDOWN_S = 60.0

# Сколько часов считать запись кэша свежей. По умолчанию 12 часов —
# новости и должны быть новостями. Но на экспертизе есть отдельный сценарий:
# адрес ВМ у Google в бане, а кэш собран с чистого адреса (ноутбук) и привезён
# seed-архивом (`tools/seed/make_seed.sh`). Тогда оператор осознанно продлевает
# срок годности: `WS_GNEWS_TTL_HOURS=72`. Всё, что старше, продолжает
# отдаваться, но уже с пометкой «из просроченного кэша» — см. `_stale`.
def _default_ttl() -> float:
    try:
        return max(float(os.getenv("WS_GNEWS_TTL_HOURS") or 0), 0.0) or 12.0
    except ValueError:
        return 12.0

# Издания, которым ставим доверие 2 (деловые и профильные). Всё остальное — 3.
TRUSTED = ("reuters", "bloomberg", "financial times", "ft.com", "wall street journal", "wsj",
           "techcrunch", "the verge", "wired", "mit technology review", "nature", "science",
           "ieee spectrum", "the register", "venturebeat", "siliconangle", "the information",
           "cnbc", "forbes", "the economist", "коммерсант", "ведомости", "рбк", "интерфакс",
           "тасс", "cnews", "tadviser", "хабр", "habr", "forbes.ru", "banki.ru", "frank media")

_client: httpx.Client | None = None
_client_lock = threading.Lock()
_pace_lock = threading.Lock()
_last_call = 0.0
# Прошёл ли хоть один запрос с момента создания пула (см. `_cold_start`).
_warm = threading.Event()
_warm_lock = threading.Lock()
# До какого момента Google держит адрес в бане (см. `BAN_MARKS`).
_banned_until = 0.0


def _new_client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT,
        follow_redirects=True,
        headers={
            "User-Agent": UA,
            "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
            "Accept-Encoding": "gzip",
        },
        # Соединений мало намеренно. Ограничение у Google — на их установку,
        # поэтому чем меньше соединений, тем лучше; на пропускную способность
        # это не влияет: общая пауза `_pace` и так держит не больше одного
        # запроса в 0,4 с, сколько бы потоков ни пришло.
        limits=httpx.Limits(max_keepalive_connections=POOL, max_connections=POOL,
                            keepalive_expiry=KEEPALIVE_S),
    )


def client() -> httpx.Client:
    """Общий клиент с keep-alive. Создаётся лениво, живёт до конца процесса."""
    global _client
    with _client_lock:
        if _client is None or _client.is_closed:
            _client = _new_client()
        return _client


def reset_client() -> None:
    """Закрыть пул: следующий запрос начнёт с чистого соединения.

    Зовём РЕДКО — только когда источник объявлен отказавшим. Раньше пул
    сбрасывался после каждой неудачной серии, и на живом стенде это било
    рикошетом: этап 2 ходит в источник в шесть потоков, один неудачник
    закрывал общий пул, у остальных обрывались их собственные исправные
    соединения, те тоже считали себя неудачниками и закрывали пул снова.
    Получалась лавина отказов на ровном месте (13 отказов подряд в прогоне
    20.09 при том, что 278 запросов из 291 прошли). Битое соединение httpx
    выбрасывает из пула сам — специально помогать ему не нужно.
    """
    global _client
    with _client_lock:
        if _client is not None and not _client.is_closed:
            try:
                _client.close()
            except Exception:  # noqa: BLE001 — закрытие пула не должно ничего ронять
                pass
        _client = None
    # Новый пул снова холодный: первое соединение опять греем в одиночку.
    _warm.clear()


@contextlib.contextmanager
def _cold_start():
    """На холодном пуле пускаем к сети по одному потоку.

    Этап 2 ходит в источник в шесть потоков. Пока в пуле нет ни одного живого
    соединения, все шесть кидаются открывать свои одновременно — и Google
    отказывает всем разом: замер на стенде дал 10 запросов, 10 отказов и ноль
    документов, хотя последовательный прогон по тем же терминам проходил
    полностью. Поэтому первый запрос делается в одиночку; как только он прошёл,
    в пуле есть соединение, и остальные потоки идут по нему без рукопожатий.

    Если первый поток так и не пробился, замок достаётся следующему — пробовать
    по одному всё равно лучше, чем всем сразу.
    """
    if _warm.is_set():
        yield
        return
    with _warm_lock:
        yield


def _pace() -> None:
    """Выдержать паузу между запросами (общую на все потоки)."""
    global _last_call
    with _pace_lock:
        gap = GAP_S - (time.monotonic() - _last_call)
        if gap > 0:
            time.sleep(gap)
        _last_call = time.monotonic()


def _is_ban(resp) -> bool:
    """Ответ — страница «Sorry...», то есть бан адреса, а не обычный сбой."""
    if resp.status_code not in (429, 503):
        return False
    body = resp.content or b""
    return any(mark in body for mark in BAN_MARKS)


def _trust(outlet: str) -> int:
    o = outlet.lower()
    return 2 if any(t in o for t in TRUSTED) else 3


def _date(entry) -> str | None:
    tp = entry.get("published_parsed")
    if tp:
        return datetime(*tp[:3]).strftime("%Y-%m-%d")
    return None


def _parse(content: bytes, lang: str) -> list[dict]:
    """Разобрать ленту в наши записи (без сети — так же зовут тесты)."""
    items: list[dict] = []
    for e in feedparser.parse(content).entries:
        title = html.unescape(e.get("title", ""))
        outlet = ((e.get("source") or {}).get("title")) or ""
        if outlet and title.endswith(" - " + outlet):
            title = title[: -len(outlet) - 3]
        # Сначала теги, потом сущности: иначе `&lt;script&gt;` станет тегом и
        # будет вырезан. В кэше стенда сущности стояли в 100 % аннотаций
        # Google News (`&nbsp;` — 194 302 раза), и они уходили в промпт
        # карточки и в текст документа, который читает жюри.
        summary = re.sub(r"<[^>]+>", " ", e.get("summary", "") or "")
        summary = " ".join(html.unescape(summary).split())
        if outlet and summary.endswith(outlet):
            summary = summary[: -len(outlet)].rstrip(" -–—")
        items.append({"title": title.strip(), "url": e.get("link", ""), "published": _date(e),
                      "outlet": outlet, "summary": summary[:600], "language": lang})
    return items


class GoogleNews:
    name = "Google News"
    source_type = NEWS
    trust_level = 3

    def __init__(self, ttl_hours: float | None = None, languages: tuple[str, ...] = ("en",),
                 max_requests: int | None = None):
        """`languages` — языки ленты, `max_requests` — подбюджет экземпляра.

        Почему по умолчанию одна английская лента. Раньше каждый поиск шёл в
        две — английскую и русскую, — то есть стоил ДВА обращения к адресу,
        запас которого и так дневной. Русская лента при этом почти ничего не
        добавляла: поисковые фразы у нас английские, и русский индекс Google
        по «co-packaged optics» отдаёт те же англоязычные заметки. Русскую
        часть картины дают Яндекс.Поиск и русские RSS-ленты — они для того и
        заведены. Кому нужны обе ленты, передаёт `languages` явно.
        """
        self.cache = DiskCache("gnews", _default_ttl() if ttl_hours is None else ttl_hours)
        # Тот же каталог, но без срока годности: читаем просроченные записи,
        # когда живой запрос не удался (DiskCache с ttl=0 не протухает).
        self.stale_cache = DiskCache("gnews", 0)
        self.languages = languages
        self.max_requests = MAX_REQUESTS if max_requests is None else int(max_requests)
        self.health = health.tracker("gnews", self.name)

    def _url(self, term: str, lang: str) -> str:
        hl, gl, ceid = ("ru", "RU", "RU:ru") if lang == "ru" else ("en-US", "US", "US:en")
        return RSS.format(q=quote_plus(f'"{term}"' if " " in term else term),
                          hl=hl, gl=gl, ceid=ceid)

    def _request(self, url: str) -> tuple[bytes | None, str]:
        """Забрать ленту, повторяя при отказе. Возвращает (тело, причина отказа)."""
        global _banned_until
        reason = ""
        for attempt in range(RETRIES):
            if time.time() < _banned_until:
                return None, ""          # пустая причина — «не ходили», а не «отказ»
            _pace()
            try:
                with _cold_start():
                    # Пока ждали очереди на холодном пуле, сосед мог поймать бан:
                    # шесть потоков входят в сбор одновременно и успевают
                    # проверить паузу раньше, чем первый из них её объявит.
                    if time.time() < _banned_until:
                        return None, ""
                    r = client().get(url)
                if r.status_code == 200:
                    _warm.set()
                    return r.content, ""
                if _is_ban(r):
                    # Это не сбой, а бан адреса. Повторять нельзя: каждый
                    # следующий запрос продлевает блокировку.
                    _banned_until = time.time() + BAN_COOLDOWN_S
                    return None, ("Google закрыл доступ адресу ВМ: страница «Sorry» "
                                  "про автоматические запросы (HTTP 503). "
                                  f"Молчим {int(BAN_COOLDOWN_S / 60)} мин, "
                                  "чтобы адрес остыл")
                reason = f"HTTP {r.status_code}"
                if r.status_code not in RETRY_CODES:
                    break
            except httpx.HTTPError as exc:
                # Обрыв рукопожатия — ровно тот отказ, ради которого здесь
                # повторы: соединение не дали установить, надо подождать.
                reason = f"{type(exc).__name__}: {exc}"
            if attempt < RETRIES - 1:
                time.sleep(BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)])
        return None, reason or "источник не ответил"

    def _cooling_down(self) -> bool:
        """Источник отказал и пауза ещё не вышла — в сеть не идём."""
        if time.time() < _banned_until:
            return True
        if not self.health.unavailable:
            return False
        last = self.health.last_fail_at
        return last is not None and (time.time() - last) < COOLDOWN_S

    def _fetch(self, term: str, lang: str) -> list[dict]:
        key = f"{lang}|{term}"
        hit = self.cache.get(key)
        if hit is not None:
            return hit

        if self._cooling_down():
            return self._stale(key, term, lang, "источник в паузе после отказов")
        if runctx.stopped():
            # Прогон вышел за жёсткий дедлайн: ни в сеть, ни в бюджет, ни в
            # реестр здоровья — просроченный кэш тоже не трогаем, чтобы не
            # плодить предупреждений о несвежих ответах.
            if runctx.stop_logged_once():
                log.warning("Google News: прогон вышел за жёсткий дедлайн — обращения не делались")
            return []

        # Бюджет проверяем ПОСЛЕ кэша и ДО сети: повтор уже заданного вопроса
        # адрес не тревожит и обращением не считается.
        if not _take_slot(term, self.max_requests):
            reason = (f"исчерпан бюджет {min(self.max_requests, MAX_REQUESTS)} обращений "
                      f"на запрос: бережём адрес от блокировки Google")
            self.health.limited(reason)
            return self._stale(key, term, lang, reason)

        content, reason = self._request(self._url(term, lang))
        if content is not None:
            items = _parse(content, lang)
            self.health.ok()
            # Через `cache_set`, а не `cache.set`: каталог кэша может исчезнуть
            # между вызовами (его чистят и система, и соседние скрипты).
            cache_set(self.cache, key, items)
            return items

        if not reason:
            # В сеть не ходили: источник в паузе. Это не новый отказ, счётчики
            # трогать незачем — иначе одна авария размножается в сотню.
            return self._stale(key, term, lang, "источник в паузе после отказов")

        # Живой запрос не удался. Пул при этом не трогаем: соседние потоки
        # работают по своим исправным соединениям (см. `reset_client`).
        self.health.fail(reason)
        if time.time() < _banned_until:
            # Бан адреса виден с первого ответа и касается всего источника,
            # а не этого запроса: объявляем аварию сразу, не набирая серию.
            self.health.down(reason)
        log.warning("Google News «%s» (%s): %s", term, lang, reason)
        if self.health.unavailable:
            # Источник объявлен отказавшим — вот теперь пул точно пора
            # обновить: уходим в паузу и вернёмся с чистым соединением.
            reset_client()

        return self._stale(key, term, lang, reason)

    def _stale(self, key: str, term: str, lang: str, reason: str) -> list[dict]:
        """Просроченный кэш вместо пустоты — с отметкой, что ответ несвежий."""
        stale = self.stale_cache.get(key)
        if stale is not None:
            self.health.stale()
            log.warning("Google News «%s» (%s): отдаём просроченный кэш (%d заметок, %s)",
                        term, lang, len(stale), reason)
            return stale
        return []

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Только свежее окно агрегатора — в признаки не идёт, но сгодится как справка."""
        out = {y: 0 for y in years}
        for it in self._fetch(clean_term(term), "en"):
            y = int((it.get("published") or "0000")[:4] or 0)
            if y in out:
                out[y] += 1
        return out

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        term = clean_term(term)
        if len(term) < 3:
            return []
        docs: list[SourceDoc] = []
        seen: set[str] = set()
        per_lang = max(limit // len(self.languages), 5)
        for lang in self.languages:
            for it in self._fetch(term, lang)[:per_lang]:
                if not it["url"] or it["title"] in seen:
                    continue
                seen.add(it["title"])
                docs.append(SourceDoc(
                    title=it["title"], url=it["url"], published=it["published"],
                    source_name=f"Google News · {it['outlet']}" if it["outlet"] else "Google News",
                    source_type=NEWS, language=lang, trust_level=_trust(it["outlet"]),
                    snippet=it["summary"] or it["title"], extra={"outlet": it["outlet"]}))
        docs.sort(key=lambda d: d.published or "", reverse=True)
        return docs[:limit]
