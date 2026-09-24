"""Яндекс.Поиск (Yandex Cloud Search API v2) — русскоязычный веб-поиск.

Зачем источник нужен. Все остальные коннекторы смотрят на англоязычный мир:
OpenAlex, arXiv, EPO, GitHub, Hugging Face, Y Combinator и TechCrunch по-русски
не отвечают вовсе, а русские RSS-ленты (`news.py`) показывают только последние
20–250 записей каждой ленты, то есть почти ничего до накопления базы. Из-за
этого российская часть картины — пилоты банков, отраслевые обзоры, публикации
НИУ и регуляторов — в выдачу почти не попадала. Яндекс.Поиск закрывает именно
её: один запрос возвращает до восьми страниц из русского индекса с датой,
доменом и подсвеченным фрагментом текста.

Как устроен запрос. POST на `/v2/web/search` с заголовком `Api-Key`, ответ —
JSON с единственным полем `rawData`: base64 от XML Яндекс.Поиска. Внутри XML
у каждого `<doc>` есть `<url>`, `<domain>`, `<title>`, `<modtime>`, иногда
`<headline>`, а также `<passage>` с подсветкой `<hlword>` — из них и собирается
`SourceDoc` общего контракта (`base.Source`).

Уровень доверия ставим по домену, шкала из `base.py`: 1 — наука и регуляторы,
2 — деловые и профильные СМИ, 3 — блоги и корпоративные площадки (habr, vc.ru,
сайты вендоров и банков), 4 — агрегаторы и соцсети. Незнакомый домен получает 3
и тип «блог/пресс-релиз»: это сознательно осторожная оценка — такой документ
не может стать единственным неакадемическим подтверждением сигнала (список
`stage2.PRACTICAL_KINDS`), как и требует ТЗ от блогов и агрегаторов.

Деньги. Запрос стоит 0,49 ₽, поэтому у источника есть жёсткий лимит обращений
(`WS_YANDEX_SEARCH_MAX`, по умолчанию 60 — с 24.09.2026, было 40 по числу
кандидатов этапа 2; около 30 ₽ на запрос, в глубоком поиске потолок ×2) и
счётчик расхода в логе. Повторы берутся из дискового кэша и не стоят
ничего. Без ключа (`YC_API_KEY`,
`YC_FOLDER_ID`) и при любой ошибке источник молчит: пишет предупреждение и
возвращает пустой список, пайплайн от этого не падает.

Чего источник не умеет. Ряда упоминаний по годам у веб-поиска нет: `modtime` —
дата последнего изменения страницы, а не публикации, и выдача ограничена
первыми восемью группами. Поэтому в признаки модели (`features.COUNT_SOURCES`)
источник не входит — только в сбор кандидатов и подтверждения; `year_counts`
оставлен ради контракта и считает лишь то, что уже лежит в кэше.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime

import httpx

from . import _http, health, runctx
from ._http import PAUSE, RETRIES, RETRY_CODES, TIMEOUT, USER_AGENT
from .base import (BLOG, CODE, ENCYCLOPEDIA, NEWS, PREPRINT, PUBLICATION, SOCIAL,
                   DiskCache, SourceDoc, clean_term)
from .http import cache_set

log = logging.getLogger("ws.sources.yandex")

ENDPOINT = "https://searchapi.api.cloud.yandex.net/v2/web/search"

# Цена одного обращения к Search API v2 (веб-поиск, рублей с НДС).
PRICE_RUB = 0.49
# Сколько обращений разрешено на один пользовательский запрос. 40 → 60 с
# 24.09.2026 (решение капитана): в глубоком режиме потолок ×2 = 120 обращений
# (58,8 ₽), из них 60 % отложены под шаг подтверждений
# (`stage2.YANDEX_EVIDENCE_SHARE`) — раньше сбор выбирал весь потолок, и
# подтверждения по сотне кандидатов шли без единственного источника русских
# веб-страниц. Цена — около +20 ₽ на глубокий прогон.
MAX_REQUESTS = int(os.getenv("WS_YANDEX_SEARCH_MAX") or 60)
# Бюджет открывается заново, если с первого обращения окна прошло столько
# секунд: сервис держит коннекторы одним экземпляром на весь процесс
# (`app.runtime`), и без окна источник замолчал бы после первого же запроса
# пользователя. Явный `reset()` делает то же самое сразу.
BUDGET_WINDOW_S = float(os.getenv("WS_YANDEX_SEARCH_WINDOW_S") or 900)
# Суточный потолок обращений на процесс — предохранитель от зацикленного
# клиента. Потолок «на запрос» ограничивает 19,6 ₽ на вопрос жюри, но при двух
# воркерах и медиане 400 с стенд успевает 432 вопроса в сутки, то есть 8 500 ₽
# — весь остаток гранта за неполный рабочий день. 1 200 обращений (≈588 ₽) —
# это полуторный запас к наблюдаемому дню экспертизы (около 800 обращений при
# двадцати запросах), то есть штатной работе потолок не мешает. Ноль снимает
# его совсем (офлайновые скрипты и замеры).
DAY_MAX = int(os.getenv("WS_YANDEX_DAY_MAX") or 1200)
# Групп на странице (одна группа = один домен, один документ в группе).
GROUPS = int(os.getenv("WS_YANDEX_SEARCH_GROUPS") or 8)

# Ключ счётчика обращений в контексте прогона.
BUDGET_KEY = "yandex"


def reset_budget() -> None:
    """Открыть бюджет обращений заново — в начале пользовательского запроса.

    Того же вида, что `gnews.reset_budget` и `openalex.reset_budget`; зовётся
    оттуда же (разбор запроса), потому что у Яндекс.Поиска сброса не звал
    никто и потолок «на запрос» работал как «на четверть часа».
    """
    runctx.reset(BUDGET_KEY, MAX_REQUESTS, BUDGET_WINDOW_S, name="запрос")
    health.tracker(BUDGET_KEY, "Яндекс.Поиск").unlimit()


def spent_requests() -> int:
    """Обращений израсходовано в текущем окне (прогоном или всем процессом)."""
    return runctx.spent(BUDGET_KEY)


# Подписка на начало пользовательского запроса. Разбор запроса зовёт сбросы
# Google News и OpenAlex; веб-поиск подписывается сам, потому что его `reset()`
# не звал никто — и потолок «40 обращений на запрос» работал как «40 на
# четверть часа» (ревизия 3, §4).
runctx.on_request_start(reset_budget)

# --- уровни доверия и типы документов по домену ---------------------------
# Ключ — домен; совпадением считается он сам или любой его поддомен
# («secrets.tbank.ru» → «tbank.ru»). Порядок групп = порядок проверки.

SCIENCE = ("cyberleninka.ru", "elibrary.ru", "nature.com", "science.org", "sciencedirect.com",
           "springer.com", "link.springer.com", "ieee.org", "ieeexplore.ieee.org", "acm.org",
           "dl.acm.org", "mdpi.com", "pubmed.ncbi.nlm.nih.gov", "doi.org", "scopus.com",
           "hse.ru", "msu.ru", "spbu.ru", "itmo.ru", "skoltech.ru", "mipt.ru", "unecon.ru")
PREPRINTS = ("arxiv.org", "biorxiv.org", "medrxiv.org")
# Регуляторы, министерства и ведомства: первоисточник, но не «аналитический
# отчёт» — тип REPORT намеренно не ставим, иначе такие страницы попадут в поле
# карточки «оценки в аналитических отчётах», где им не место.
OFFICIAL = ("cbr.ru", "government.ru", "kremlin.ru", "gov.ru", "minfin.gov.ru",
            "economy.gov.ru", "digital.gov.ru", "minobrnauki.gov.ru", "nalog.gov.ru",
            "fips.ru", "rospatent.gov.ru", "gost.ru", "eaeunion.org")
MEDIA = ("rbc.ru", "kommersant.ru", "vedomosti.ru", "tass.ru", "ria.ru", "interfax.ru",
         "forbes.ru", "iz.ru", "lenta.ru", "gazeta.ru", "rg.ru", "expert.ru",
         "cnews.ru", "tadviser.ru", "comnews.ru", "osp.ru", "itweek.ru", "3dnews.ru",
         "ixbt.com", "nplus1.ru", "hightech.fm", "naked-science.ru", "scientificrussia.ru",
         "poisknews.ru", "incrussia.ru", "rb.ru", "banki.ru", "frankmedia.ru",
         "plusworld.ru", "futurebanking.ru", "bosfera.ru", "profile.ru",
         "reuters.com", "bloomberg.com", "ft.com", "wsj.com", "cnbc.com", "economist.com",
         "techcrunch.com", "wired.com", "technologyreview.com", "spectrum.ieee.org",
         "theregister.com", "venturebeat.com", "theverge.com")
ENCYC = ("wikipedia.org", "ruwiki.ru", "bigenc.ru", "wikimedia.org")
CODE_HOSTS = ("github.com", "gitlab.com", "huggingface.co", "gitverse.ru", "sourcecraft.dev")
BLOGS = ("habr.com", "vc.ru", "medium.com", "dev.to", "telegra.ph", "livejournal.com",
         "blogspot.com", "wordpress.com", "substack.com", "tproger.ru", "dou.ua")
AGGREGATORS = ("dzen.ru", "zen.yandex.ru", "news.mail.ru", "mail.ru", "rambler.ru",
               "news.yandex.ru", "t.me", "vk.com", "ok.ru", "x.com", "twitter.com",
               "facebook.com", "instagram.com", "linkedin.com", "youtube.com", "rutube.ru",
               "reddit.com", "pikabu.ru", "quora.com", "tiktok.com", "otzovik.com", "vk.ru",
               "irecommend.ru", "smart-lab.ru", "yaplakal.com")

# Домен → (уровень доверия, тип документа). Первое совпадение выигрывает.
DOMAIN_RULES: tuple[tuple[tuple[str, ...], int, str], ...] = (
    (PREPRINTS, 1, PREPRINT),
    (SCIENCE, 1, PUBLICATION),
    (OFFICIAL, 1, PUBLICATION),
    (ENCYC, 2, ENCYCLOPEDIA),
    (MEDIA, 2, NEWS),
    (CODE_HOSTS, 3, CODE),
    (AGGREGATORS, 4, SOCIAL),
    (BLOGS, 3, BLOG),
)
# Незнакомый домен: осторожная оценка, а не «новость».
DEFAULT_TRUST, DEFAULT_TYPE = 3, BLOG



# Служебные страницы самого поисковика: «Картинки по запросу …», выдача,
# видео, карты. Индекс отдаёт их как обычные результаты, а в таблице
# источников у позиции они выглядят подтверждением с датой и доверием —
# проверка «как жюри» 22.09.2026 нашла такую ссылку у позиции ТОП. Это не
# документы: ни автора, ни текста, ни даты публикации.
_JUNK_PAGE = re.compile(
    r"^https?://(?:[a-z0-9.-]*\.)?(?:yandex\.[a-z]+|ya\.ru|google\.[a-z.]+|bing\.com|duckduckgo\.com)"
    r"/(?:images|search|video|maps|pogoda|market|q|shopping)(?:[/?#]|$)", re.I)
# Страницы, которые подтверждением технологии быть не могут: переводчик,
# видеохостинг, каталоги товаров, вакансии, словарные глоссарии терминов.
# Проверка «как жюри» 23.09.2026 нашла их у позиций ТОП после того, как
# выдача поисковика была отсеяна: мусор сменил класс, а не исчез.
_JUNK_HOST = re.compile(
    r"^https?://(?:[a-z0-9.-]*\.)?(?:translate\.(?:yandex|google)\.[a-z]+|tr-page\.yandex\.[a-z]+|"
    r"youtube\.com|youtu\.be|rutube\.ru|made-in-china\.com|alibaba\.com|aliexpress\.[a-z]+|"
    r"hh\.ru|indeed\.com|linkedin\.com/jobs)(?:[/?#]|$)", re.I)
_JUNK_PATH = re.compile(r"/(?:glossary|glossaries|slovar|vacanc\w*|vacancies|jobs|careers|career)(?:[/?#.]|$)", re.I)


def junk_page(url: str) -> bool:
    """Страница выдачи поисковика, переводчик, видео, каталог товаров, вакансия
    или глоссарий — не документ, подтверждающий технологию."""
    u = str(url or "")
    return bool(_JUNK_PAGE.match(u) or _JUNK_HOST.match(u) or _JUNK_PATH.search(u.split("?")[0]))


def domain_profile(domain: str) -> tuple[int, str]:
    """Уровень доверия и тип документа по домену страницы."""
    d = (domain or "").strip().lower().rstrip(".")
    if d.startswith("www."):
        d = d[4:]
    if not d:
        return DEFAULT_TRUST, DEFAULT_TYPE
    for hosts, trust, kind in DOMAIN_RULES:
        for host in hosts:
            if d == host or d.endswith("." + host):
                return trust, kind
    # Университеты и ведомства узнаём и по зоне, а не только по списку.
    if d.endswith((".gov.ru", ".gov", ".edu", ".edu.ru", ".ac.ru")):
        return 1, PUBLICATION
    return DEFAULT_TRUST, DEFAULT_TYPE


def _text(node: ET.Element | None) -> str:
    """Текст узла вместе с подсветкой `<hlword>`, в одну строку."""
    if node is None:
        return ""
    return " ".join("".join(node.itertext()).split())


def _date(modtime: str | None) -> str | None:
    """`20260624T170540` → `2026-06-24`; мусор и абсурдные годы — None."""
    raw = (modtime or "").strip()
    if len(raw) < 8:
        return None
    try:
        d = datetime.strptime(raw[:8], "%Y%m%d")
    except ValueError:
        return None
    if not 1990 <= d.year <= datetime.now().year + 1:
        return None
    return d.strftime("%Y-%m-%d")


def parse_xml(xml: str) -> list[dict]:
    """Документы из XML Яндекс.Поиска. Ошибка разбора — пустой список."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        log.warning("Яндекс.Поиск: XML не разобран (%s)", e)
        return []
    err = root.find("./response/error")
    if err is not None:
        log.warning("Яндекс.Поиск: ответ с ошибкой %s «%s»",
                    err.get("code", "?"), (err.text or "").strip())
        return []
    out: list[dict] = []
    for doc in root.findall(".//doc"):
        url = (doc.findtext("url") or "").strip()
        if not url:
            continue
        title = _text(doc.find("title"))
        passages = [p for p in (_text(p) for p in doc.findall(".//passage")) if p]
        # `headline` есть не всегда, `extended-text` — тоже; порядок от самого
        # точного к самому общему, чтобы фрагмент не оказался пустым.
        snippet = " ".join(passages[:2]) or _text(doc.find("headline")) \
            or _text(doc.find("properties/extended-text")) or title
        lang = (doc.findtext("properties/lang") or "").strip().lower()[:5]
        out.append({
            "title": title or url,
            "url": url,
            "domain": (doc.findtext("domain") or "").strip().lower(),
            "published": _date(doc.findtext("modtime")),
            "snippet": snippet[:600],
            # Язык страницы по ответу поиска; запрос идёт по русскому индексу,
            # поэтому по умолчанию ru (в русской выдаче попадаются и en-страницы).
            "language": lang or "ru",
        })
    return out


class YandexSearch:
    """Коннектор к Яндекс.Поиску по общему контракту `base.Source`."""

    name = "Яндекс.Поиск"
    source_type = NEWS
    trust_level = DEFAULT_TRUST

    def __init__(self, api_key: str | None = None, folder_id: str | None = None,
                 ttl_hours: float = 12, max_requests: int | None = None,
                 groups: int | None = None, timeout: float = TIMEOUT):
        self.api_key = api_key if api_key is not None else (os.getenv("YC_API_KEY") or "")
        self.folder_id = folder_id if folder_id is not None else (os.getenv("YC_FOLDER_ID") or "")
        self.cache = DiskCache("yandex", ttl_hours)
        self.max_requests = MAX_REQUESTS if max_requests is None else int(max_requests)
        self.groups = GROUPS if groups is None else int(groups)
        self.timeout = timeout
        self.enabled = bool(self.api_key and self.folder_id)
        self._lock = threading.Lock()
        self.health = health.tracker(BUDGET_KEY, self.name)
        if not self.enabled:
            log.info("Яндекс.Поиск выключен: нет YC_API_KEY или YC_FOLDER_ID")

    # --- расход ----------------------------------------------------------
    #
    # Счётчик обращений лежит не в объекте коннектора, а в контексте прогона
    # (`ws.sources.runctx`), и по двум причинам сразу.
    #
    # 1. Коннектор живёт одним экземпляром на весь процесс (`app.runtime`),
    #    поэтому «его» счётчик был общим на все запросы жюри разом.
    # 2. `reset()` был определён, но его **не звал никто** — проверено grep по
    #    `src/` и `app.py` (ревизия 3, §4). Первый вопрос жюри выбирал 40
    #    обращений, и следующие 15 минут веб-поиска не было вовсе: а это
    #    единственный источник русских веб-страниц помимо RSS-лент. Теперь
    #    сброс делает `reset_budget()` модуля, и его зовёт разбор запроса
    #    вместе со сбросами Google News и OpenAlex.
    @property
    def requests_made(self) -> int:
        """Сетевых обращений в текущем окне бюджета."""
        return spent_requests()

    @property
    def spent_rub(self) -> float:
        """Потрачено рублей в текущем окне бюджета."""
        return round(self.requests_made * PRICE_RUB, 2)

    def reset(self) -> None:
        """Открыть бюджет заново. Оставлен ради прежнего интерфейса."""
        reset_budget()

    def _take_slot(self, term: str) -> int:
        """Занять оплачиваемое обращение: 1, если можно, или 0, если бюджет исчерпан."""
        # Суточный предохранитель — до потолка на запрос: он защищает не от
        # длинного запроса, а от потока запросов. Потолок на запрос
        # ограничивает 19,6 ₽ на вопрос жюри, а стенд успевает 432 вопроса в
        # сутки — это 8 500 ₽ и весь остаток гранта за неполный день.
        # Порядок важен: сначала потолок ПРОГОНА, и только когда он разрешил —
        # суточный. Аудит 23.09.2026: суточная единица списывалась до проверки
        # потолка прогона, то есть за сотни отказанных обращений, которых в
        # сети не было, — и источник молчал сутки после нескольких вопросов.
        # Глубокий поиск получает потолок прогона побольше (`runctx.depth`).
        run_limit = int(round(self.max_requests * runctx.depth()))
        # Резерв прогона (`runctx.reserve`, ставит `stage2.reserve_news_for_evidence`)
        # — обращения, отложенные под поздний шаг: подтверждения вообще и
        # подтверждения гипотез аналитика в частности. Ранние шаги — сбор,
        # вторая волна, подтверждения живых кандидатов — видят потолок ПРОГОНА
        # меньше на эту величину, как у Google News. Считается от полного
        # потолка, а не от подбюджета экземпляра: у проверки фраз свой маленький
        # коннектор (`llm.PROBE_WEB_MAX`), и вычитание резерва из него обнулило
        # бы проверку.
        full = int(round(MAX_REQUESTS * runctx.depth()))
        limit = min(run_limit, max(full - runctx.reserved(BUDGET_KEY), 0))
        if not runctx.take(BUDGET_KEY, 1, run_limit=limit, cap=max(MAX_REQUESTS, run_limit),
                           window_s=BUDGET_WINDOW_S):
            pass
        elif not runctx.day_take(BUDGET_KEY, 1, DAY_MAX):
            if runctx.mark_logged(f"сутки:{BUDGET_KEY}"):
                log.warning("Яндекс.Поиск: суточный потолок %d обращений выбран "
                            "(%.2f ₽) — дальше отвечаем из кэша", DAY_MAX,
                            DAY_MAX * PRICE_RUB)
            self.health.limited(f"выбран суточный потолок {DAY_MAX} обращений "
                                f"({DAY_MAX * PRICE_RUB:.0f} ₽)")
            return 0
        else:
            return 1
        if runctx.mark_logged(BUDGET_KEY):
            # Называем действующий потолок с учётом резерва, а не полный.
            отложено = runctx.reserved(BUDGET_KEY)
            log.warning("Яндекс.Поиск: лимит %d обращений на запрос исчерпан "
                        "(потрачено %.2f ₽%s), дальше молчим; «%s» пропущен",
                        limit, self.spent_rub,
                        f", ещё {отложено} отложено под подтверждения" if отложено else "",
                        term)
        self.health.limited(f"исчерпан лимит {self.max_requests} обращений на запрос "
                            f"(оплачиваемый поиск, {PRICE_RUB} ₽ за обращение)")
        return 0

    # --- сеть ------------------------------------------------------------
    def _post(self, body: dict) -> dict | None:
        """POST с повторами по правилам `_http`: таймаут, до трёх попыток.

        Клиент общий на процесс (`_http.client()`), а не модульный
        `httpx.post`: тот на каждый из сорока вызовов за запрос ставил
        соединение и делал рукопожатие TLS заново — ровно то, что уже
        починено у Google News и у остального слоя источников.

        Повтор — это ВТОРОЕ оплаченное обращение, поэтому слот занимается
        перед каждой попыткой. Обращение, обработанное сервером и потерянное
        по таймауту чтения, оплачено и будет повторено — раньше такой повтор
        шёл мимо бюджета.
        """
        last = ""
        # Фраза нужна только для лога исчерпанного бюджета — берём её из тела
        # запроса, чтобы у метода остался прежний интерфейс.
        term = str(((body or {}).get("query") or {}).get("queryText") or "")
        for attempt in range(RETRIES):
            if attempt and not self._take_slot(term):
                break
            try:
                r = _http.client().post(
                    ENDPOINT, json=body, timeout=self.timeout,
                    headers={"Authorization": f"Api-Key {self.api_key}",
                             "User-Agent": USER_AGENT,
                             "Content-Type": "application/json"})
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in RETRY_CODES:
                    break
            except Exception as e:  # noqa: BLE001 — сеть: любой отказ терпим
                last = f"{type(e).__name__}: {e}"
            if attempt < RETRIES - 1:
                time.sleep(PAUSE * (attempt + 1))
        log.warning("Яндекс.Поиск не ответил (%s)", last)
        return None

    def _fetch(self, term: str) -> list[dict]:
        """Документы по термину: кэш → бюджет → сеть → разбор XML."""
        key = f"v2|ru|{self.groups}|{term}"
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if not self.enabled:
            return []
        if runctx.stopped():
            # Прогон вышел за жёсткий дедлайн: оплачиваемый слот не занимаем,
            # отказом источника это не считаем.
            if runctx.stop_logged_once():
                log.warning("Яндекс.Поиск: прогон вышел за жёсткий дедлайн — обращения не делались")
            return []
        slot = self._take_slot(term)
        if not slot:
            return []
        # Составной термин ищем фразой: иначе поиск подмешивает страницы, где
        # слова названия встречаются порознь («агентные» + «платежи»).
        query = f'"{term}"' if " " in term else term
        body = {"query": {"searchType": "SEARCH_TYPE_RU", "queryText": query},
                "folderId": self.folder_id,
                "responseFormat": "FORMAT_XML",
                "groupSpec": {"groupMode": "GROUP_MODE_DEEP",
                              "groupsOnPage": str(self.groups), "docsInGroup": "1"}}
        # Отметки в реестре здоровья. Раньше их не было вовсе: обращение
        # оплачено, ответ не разобран — и нигде ни следа, ни в `/api/health`,
        # ни в `stats["источники"]` прогона.
        data = self._post(body)
        if data is None:
            self.health.fail("источник не ответил")
            return []
        raw = (data or {}).get("rawData")
        if not raw:
            self.health.fail("в ответе нет rawData")
            log.warning("Яндекс.Поиск: в ответе нет rawData («%s»)", term)
            return []
        try:
            xml = base64.b64decode(raw).decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            self.health.fail(f"rawData не раскодирован: {e}")
            log.warning("Яндекс.Поиск: rawData не раскодирован («%s»): %s", term, e)
            return []
        items = parse_xml(xml)
        self.health.ok()
        log.info("Яндекс.Поиск «%s»: %d документов, обращение %d из %d, %.2f ₽ (всего %.2f ₽)",
                 term, len(items), slot, self.max_requests, PRICE_RUB, self.spent_rub)
        # Обращение уже оплачено — отказ диска не имеет права стоить нам
        # результата (`cache_set` гасит ошибку ввода-вывода в предупреждение).
        cache_set(self.cache, key, items)
        return items

    # --- контракт источника ----------------------------------------------
    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Страницы русского индекса по термину, в порядке релевантности."""
        term = clean_term(term)
        if len(term) < 3:
            return []
        docs: list[SourceDoc] = []
        seen: set[str] = set()
        for it in self._fetch(term):
            if it["url"] in seen or junk_page(it["url"]):
                continue
            seen.add(it["url"])
            trust, kind = domain_profile(it["domain"])
            docs.append(SourceDoc(
                title=it["title"], url=it["url"], published=it["published"],
                source_name=f"Яндекс.Поиск · {it['domain']}" if it["domain"] else self.name,
                source_type=kind, language=it["language"], trust_level=trust,
                snippet=it["snippet"] or it["title"],
                extra={"domain": it["domain"], "engine": "yandex-search-api-v2"}))
            if len(docs) >= limit:
                break
        return docs

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряда по годам у веб-поиска нет — считаем только по уже собранному.

        В признаки модели (`features.COUNT_SOURCES`) источник не входит:
        `modtime` — дата изменения страницы, а не публикации, и выдача
        ограничена первой страницей. Метод оставлен ради общего контракта и
        новых обращений не оплачивает: берёт то, что лежит в дисковом кэше.
        """
        out = {y: 0 for y in years}
        key = f"v2|ru|{self.groups}|{clean_term(term)}"
        for it in (self.cache.get(key) or []):
            y = int((it.get("published") or "0000")[:4] or 0)
            if y in out:
                out[y] += 1
        return out
