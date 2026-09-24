"""Профильная венчурная пресса через WordPress REST: архив, а не лента.

Зачем источник заведён (21.09.2026). Слабые сигналы рождаются в новостях
о раундах, выходах из стелса и первых внедрениях, и до сих пор весь этот
поток держал на себе один Google News. Это оказалось и узким местом качества,
и угрозой стенду:

* **качество.** Замер на шести областях датасета методологов: из ста сигналов
  организаторов 19 не находились НИ ОДНИМ источником, даже если спросить их
  собственной формулировкой. Разбор доменов, на которые ссылаются методологи,
  показал почему: это профильные отраслевые издания — обзоры ИИ-инфраструктуры,
  трекеры раундов, робототехнические и edge-издания. В научных индексах их
  нет по определению, в RSS-лентах видно только последние два десятка заметок,
  а лента агрегатора отдаёт лишь свежее окно;
* **стенд.** Адрес боевой ВМ выдерживает около одного обращения в минуту к
  Google News, после чего Google закрывает его целиком (см. `gnews.py`).
  Строить сбор новостей на источнике, который умирает от объёма, нельзя.

WordPress REST решает обе задачи сразу. У площадок на WordPress открыт
`/wp-json/wp/v2/posts` с полнотекстовым поиском по всему архиву, без ключа и
без лимитов такого рода: один запрос отдаёт до ста статей за всю историю
издания, а не «за последние сутки». Проверено из этой сети 21.09.2026 —
`X-WP-Total` по слову «ai»:

    siliconangle.com                 77 416 статей
    pulse2.com                       42 674
    semiengineering.com              18 331
    techstartups.com                 16 990
    theaiinsider.tech                 8 773
    edge-ai-vision.com                7 620

Площадки выбраны по трём признакам, а не по конкретным названиям технологий:
открытый архив WordPress REST; профиль — венчурные раунды и отраслевые
внедрения (то есть тот самый жанр, из которого берутся слабые сигналы);
вместе они покрывают все шесть направлений датасета — ИИ-инфраструктуру,
защиту ИИ, промышленный ИИ, роботов, Edge и финтех. Добавить площадку —
одна строка в `SITES`.

Уровень доверия 2 («деловое и профильное издание») и тип NEWS: это редакции
со штатом и правкой, а не блоги. Для ТЗ важно, что агрегатором они не
являются — значит, могут быть первичным подтверждением сигнала.

Чего источник не умеет: ряда упоминаний по годам он не считает, поэтому в
признаки модели (`features.COUNT_SOURCES`) не входит — только в сбор
документов и в подтверждения. Фразового поиска у WP REST нет (поиск идёт по И
со стеммингом), поэтому все слова фразы проверяются локально по заголовку и
лиду — ровно как в коннекторе TechCrunch.
"""

from __future__ import annotations

import html
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import health
from . import runctx
from ._http import USER_AGENT
from .base import NEWS, DiskCache, SourceDoc, clean_term
from .http import cache_set

log = logging.getLogger("ws.sources.press")

# Площадка: адрес WordPress REST, имя для карточки и уровень доверия.
# Список отобран по профилю редакции, а не по названиям технологий: каждая из
# шести областей датасета обязана иметь хотя бы две профильные редакции, иначе
# событийный обход этой области приносит пустоту. Проверка 21.09.2026 «сколько
# событийных документов площадка отдаёт по каждой из шести областей» —
# `docs/SOURCES.md`.
SITES: tuple[dict, ...] = (
    # --- венчур и корпоративные ИТ вообще: все шесть областей ---------------
    # SiliconANGLE отвечает 429 при паузе 0,35 с между обращениями (стенд 22.09.2026),
    # хотя документов даёт больше всех: пауза для него — секунда.
    {"api": "https://siliconangle.com/wp-json/wp/v2/posts",
     "name": "SiliconANGLE", "trust": 2, "gap": 1.0},
    {"api": "https://pulse2.com/wp-json/wp/v2/posts",
     "name": "Pulse 2.0", "trust": 3},
    {"api": "https://techstartups.com/wp-json/wp/v2/posts",
     "name": "Tech Startups", "trust": 3},
    # --- искусственный интеллект: инфраструктура и промышленные внедрения ---
    {"api": "https://theaiinsider.tech/wp-json/wp/v2/posts",
     "name": "The AI Insider", "trust": 3},
    {"api": "https://www.artificialintelligence-news.com/wp-json/wp/v2/posts",
     "name": "AI News", "trust": 3},
    # --- железо, Edge и телеком --------------------------------------------
    {"api": "https://semiengineering.com/wp-json/wp/v2/posts",
     "name": "Semiconductor Engineering", "trust": 2},
    {"api": "https://www.edge-ai-vision.com/wp-json/wp/v2/posts",
     "name": "Edge AI and Vision Alliance", "trust": 3},
    {"api": "https://www.rcrwireless.com/wp-json/wp/v2/posts",
     "name": "RCR Wireless News", "trust": 2},
    # --- финансовые технологии и платежи -----------------------------------
    # Поиск PYMNTS отвечает 9–20 с: при общем таймауте площадка отказывала
    # девять раз подряд и молчала, не дав ни одного документа. Ждём её дольше.
    {"api": "https://www.pymnts.com/wp-json/wp/v2/posts",
     "name": "PYMNTS", "trust": 2, "timeout": 35.0},
    {"api": "https://thefintechtimes.com/wp-json/wp/v2/posts",
     "name": "The Fintech Times", "trust": 3},
    # Цифровые активы и ончейн-финансы — отдельный профиль редакции, а не
    # оттенок финтеха: половина финансовых сигналов датасета (стейблкоины,
    # токенизированные депозиты, ончейн-скоринг, программируемые деньги)
    # живёт в изданиях про блокчейн, и в деловой прессе этих событий нет.
    {"api": "https://crypto.news/wp-json/wp/v2/posts",
     "name": "crypto.news", "trust": 3},
    {"api": "https://bitcoinist.com/wp-json/wp/v2/posts",
     "name": "Bitcoinist", "trust": 3},
    # --- защита ИИ, безопасность и цифровая личность ------------------------
    {"api": "https://www.helpnetsecurity.com/wp-json/wp/v2/posts",
     "name": "Help Net Security", "trust": 2},
    {"api": "https://www.mobileidworld.com/wp-json/wp/v2/posts",
     "name": "Mobile ID World", "trust": 3},
    # --- роботы и промышленная автоматизация --------------------------------
    {"api": "https://robohub.org/wp-json/wp/v2/posts",
     "name": "Robohub", "trust": 3},
    {"api": "https://www.iiot-world.com/wp-json/wp/v2/posts",
     "name": "IIoT World", "trust": 3},
)
# Площадки, которые пришлось отклонить при отборе 21.09.2026, чтобы их не
# проверяли заново. Не отдают JSON по `/wp-json` вовсе (403/404/401):
# therobotreport.com, automate.org, securityweek.com, darkreading.com,
# eu-startups.com, sifted.eu, finextra.com, fintechfutures.com,
# crowdfundinsider.com, ibsintelligence.com, biometricupdate.com,
# findbiometrics.com, datacenterdynamics.com, hpcwire.com, aibusiness.com,
# geekwire.com, venturebeat.com, techfundingnews.com, finsmes.com, tech.eu.
# Отвечают 429 на первый же запрос нашего темпа: cryptobriefing.com.
# Отдают HTML вместо JSON (защита от неизвестных клиентов): fintechglobal.com,
# thepaypers.com, ffnews.com, altfi.com, iotworldtoday.com, nextplatform.com,
# datacenterfrontier.com, startupticker.ch, uktech.news.
# Отдельные случаи: roboticsandautomationnews.com отдаёт неполную цепочку
# TLS-сертификатов (httpx её не проверяет, а отключать проверку ради одной
# редакции нельзя); eetimes.eu игнорирует параметры запроса и на любую фразу
# возвращает последние статьи; electronicsweekly.com и themanufacturer.com
# держат `/wp-json` открытым, но поиск по нему ничего не находит.

# Пауза между запросами к ОДНОЙ площадке и сколько запросов к ней держим
# одновременно. Значения те же, что у TechCrunch: там 24 запроса в три потока
# с шагом 0,3 с прошли без единого 403, а в один поток время съедала сеть.
GAP_S = 0.35
PER_SITE_WORKERS = 3
# Площадки опрашиваются параллельно: серверы разные, и ждать их по очереди
# значит удлинить сбор во столько раз, сколько у нас редакций, без всякой
# причины. Потолок совпадает с числом площадок: каждая держит собственную
# паузу и собственный предохранитель, так что общий поток от этого не растёт.
SITE_WORKERS = len(SITES)
# Сколько статей просим у площадки. Поиск у WP REST идёт по И со стеммингом,
# поэтому часть ответа отсеется локальной проверкой слов; запас втрое.
OVERSAMPLE = 3
MAX_PER_PAGE = 100

# --- вторая механика сбора: обход венчурных СОБЫТИЙ области ----------------
# Замер 21.09.2026 на финтехе: из семнадцати сигналов методологов в собранном
# корпусе присутствовали девять, а у семи из восьми отсутствующих в корпусе не
# было ни названия концепта, ни единого упоминания компаний-исполнителей.
# То есть упирались мы не в извлечение, а в СБОР — документов просто не было.
#
# Почему их не было, видно, если сравнить, чем спрашиваем мы и чем пишет
# пресса. Мы спрашиваем тематическими фразами, которые придумала модель:
# «onboarding protection», «voice AI agents», «onchain scoring». Пресса пишет
# событиями и своими словами: «Armilla AI raises capacity to $25m»,
# «Corsound AI, IngenID partnership unites biometric voice intelligence
# offerings». Ни одного слова нашей фразы в таком заголовке нет, и первый же
# прямой поиск по ленте новостей находит эти заметки мгновенно. Датасет
# методологов собран ровно из этой популяции — из недавних венчурных событий
# области, — поэтому рядом с тематическим поиском нужен второй механизм: не
# «принеси документы по фразе X», а «принеси недавние события финансирования,
# запусков и партнёрств в этой области».
#
# Механизм общий и не знает ни одного названия из датасета: областью служит
# тег направления из разбора запроса («fintech», «edge AI», «robotics»), а
# событием — грамматика венчурного заголовка. Отсюда и запрос: тег области
# плюс слово события. WP REST ищет по И со стеммингом по всему тексту статьи,
# то есть «fintech raises» — это «статьи про финтех, где говорится о
# привлечении», а сортировка по дате делает выдачу лентой недавних событий.
#
# Список событийных слов покрывает три жанра, названных в ТЗ и в датасете:
# деньги (раунд, посевная, серия, выход из стелса), запуск продукта и
# партнёрство с внедрением. Сравнение 21.09.2026 на шести областях — в
# `docs/SOURCES.md`.
EVENT_WORDS: tuple[str, ...] = (
    "raises", "funding round", "seed round", "launches", "partnership",
    "emerges from stealth",
)
# Сколько статей просим у площадки на одно событийное слово. Меньше, чем в
# тематическом поиске: там тройной запас уходил на локальную проверку всех
# слов фразы, а здесь проверка мягче и запас не нужен.
EVENT_PER_PAGE = 50
# Сколько ЯКОРЕЙ ПОДОБЛАСТИ берём сверх тега направления и сколькими словами
# события их спрашиваем.
#
# Зачем они. Тег направления — это одно слово («fintech»), и поиск по И
# требует, чтобы оно стояло в тексте статьи. Половина изданий про область так
# не пишет: заметка профильного блокчейн-издания о запуске локального
# стейблкоина слова «финтех» не содержит ни разу, хотя это в точности событие
# нашей области. Поэтому кроме тега событиями спрашивается собственный
# словарь области — самые частые содержательные слова её же поисковых фраз
# («payment», «credit», «settlement», «inference», «robotic»). Словарь берётся
# из разбора запроса, а не из справочника: механизм не знает ни одной области
# заранее.
#
# Почему по два слова события на якорь, а не по шесть. Якорей несколько, и
# каждый стоит запроса к КАЖДОЙ площадке; замер 21.09.2026 показал, что
# первые два слова («raises», «launches») дают почти весь вклад якоря, а
# остальные четыре повторяют уже найденное.
EVENT_ANCHORS = 2
EVENT_ANCHOR_WORDS: tuple[str, ...] = ("raises", "launches")
# И ещё одно различие между тегом и словарём: чем площадка сортирует ответ.
# Тегу нужна ЛЕНТА — последние события направления, поэтому сортировка по
# дате. Словарю нужен АРХИВ — «самые подходящие статьи издания за всю
# историю», поэтому порядок задаёт сама площадка своей оценкой
# релевантности. Замер 21.09.2026: по запросу «credit raises» лента
# профильных изданий не доставала до заметки о раунде двухмесячной давности,
# а архив отдавал её первой.
# Слова словаря области короче этого — служебные, а не содержательные.
ANCHOR_MIN_LEN = 4
# Сколько заданий событийного обхода держим в полёте. Заданий тут площадки ×
# слова события, а темп к каждой редакции всё равно держит она сама (пауза
# `GAP_S` и семафор `PER_SITE_WORKERS`), поэтому общий поток задаётся числом
# площадок, а не числом заданий.
EVENT_WORKERS = len(SITES) * PER_SITE_WORKERS
# Срок на весь обход. Замер 21.09.2026: одна крупная редакция отвечала на
# полнотекстовый поиск по своему двухсоттысячному архиву десятками секунд, и
# без срока событийный обход в одиночку съедал бюджет времени всего сбора.
# Задания, до которых очередь дошла позже срока, пропускаются: обход — это
# дополнение к остальным источникам, а не то, ради чего жюри ждёт.
EVENT_DEADLINE_S = float(os.getenv("WS_PRESS_EVENT_DEADLINE_S") or 20.0)
# Служебные слова тега направления. Тег приходит от разбора запроса и бывает
# многословным («robotics innovations», «advanced manufacturing solutions»);
# слова-пустышки в поиске по И только сужают выдачу, ничего не уточняя.
TAG_FILLER = frozenset("""
innovation innovations solution solutions technology technologies tech
system systems platform platforms product products service services tool tools
new novel modern advanced next generation emerging future trend trends
market markets industry industries sector sectors area areas domain field
approach approaches method methods and or of for in on to the a an with
""".split())
# Больше двух слов в теге не берём: поиск идёт по И, и каждое лишнее слово
# режет выдачу, а событийное слово там и так уже третье.
TAG_WORDS_MAX = 2
# Признаки события в заголовке или лиде. Это корни, а не слова целиком:
# издание пишет и «raises», и «raised», и «raising», и «fundraise». Список —
# грамматика новостного заголовка о венчурном событии, он одинаков для любой
# области и не содержит ни одного отраслевого слова.
EVENT_STEMS: tuple[str, ...] = (
    # деньги
    "rais", "fund", "round", "seed", "series a", "series b", "invest", "backer",
    "valuation", "million", "billion", "$", "€", "£",
    # запуск продукта
    "launch", "unveil", "debut", "introduc", "rollout", "rolls out", "releas",
    "stealth", "spin-out", "spinout",
    # партнёрство и сделка
    "partner", "acqui", "merger", "deal", "teams up", "joins forces",
    # первое внедрение — тот же жанр слабого сигнала, что и раунд: кто-то
    # первым поставил технологию себе. Без этих корней из выдачи выпадали
    # заголовки вида «Банк внедряет распознавание X», а это ровно тот
    # документ, по которому сигнал и виден.
    "pilot", "deploy", "customer", "contract", "implement", "adopt",
    "integrat", "selects", "taps ", "goes live", "rolls in",
)
_TAG_RX = re.compile(r"[0-9A-Za-zА-Яа-яЁё][0-9A-Za-zА-Яа-яЁё\-]*")


def event_tag(topic: str) -> str:
    """Тег направления, пригодный для событийного запроса, — или пустая строка.

    Из «robotics innovations» получается «robotics», из «edge AI» — «edge AI»:
    служебные слова выкинуты, длина ограничена. Пустую строку возвращаем,
    когда от тега ничего не осталось: событийный обход без области — это
    «принеси все раунды мира», и в пул он натащил бы чужую отрасль.
    """
    words = [w for w in _TAG_RX.findall(clean_term(topic or ""))
             if w.lower() not in TAG_FILLER and len(w) > 1]
    return " ".join(words[:TAG_WORDS_MAX])


def area_anchors(tag: str, terms: list[str] | None, limit: int = EVENT_ANCHORS) -> list[str]:
    """Собственный словарь области: самые частые слова её же поисковых фраз.

    Считаем слова по всему списку фраз, выкидываем служебные и те, что уже
    есть в теге, и берём самые частые. Порядок при равной частоте —
    алфавитный: сбор обязан быть повторяемым, иначе один и тот же запрос
    даёт разный пул.
    """
    в_теге = {w.lower() for w in tag.split()}
    счёт: dict[str, int] = {}
    for t in terms or []:
        for w in _TAG_RX.findall(str(t).lower()):
            if len(w) < ANCHOR_MIN_LEN or w in TAG_FILLER or w in в_теге:
                continue
            счёт[w] = счёт.get(w, 0) + 1
    порядок = sorted(счёт.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in порядок[:limit]]


def looks_like_event(blob: str) -> bool:
    """Похож ли заголовок с лидом на венчурное событие, а не на обзор."""
    low = blob.lower()
    return any(stem in low for stem in EVENT_STEMS)


# --- как площадка не может задержать запрос жюри --------------------------
# Что случилось при первом же замере 21.09.2026: одна площадка перестала
# отвечать, общий `http.request` терпеливо ждал 20 с и повторял трижды, и
# тридцать фраз превратились в десятки минут ожидания. Для источника, который
# обязан быть дополнением к остальным, это недопустимо: лучше собрать меньше,
# чем задержать ответ.
#
# Отсюда три ограничения. Свой клиент с коротким таймаутом; ни одного
# повтора (площадок много, материал упавшей приносит соседняя); и
# предохранитель — площадка, отказавшая `SITE_FAILS` раз подряд, выключается
# на `SITE_COOLDOWN_S` и в сеть не идёт вовсе. Худший случай на площадку —
# SITE_FAILS × TIMEOUT_S, то есть меньше полуминуты, сколько бы фраз мы ни
# задали.
# Таймаут короче прежнего: площадок стало семнадцать, и цена ожидания
# изменилась. Замер 21.09.2026: медленная редакция отвечала то за полсекунды,
# то за восемь, и каждый её ответ на грани таймаута стоил сбору больше, чем
# всё, что она приносит. Шесть секунд — это «успела или не успела»: успевшие
# отвечают вдвое быстрее, а не успевшая быстро выбирает свой лимит отказов и
# молчит до конца прогона.
TIMEOUT_S = float(os.getenv("WS_PRESS_TIMEOUT_S") or 6.0)
SITE_FAILS = 3
# И отдельно — потолок отказов ВСЕГО, без требования «подряд». Замер
# 21.09.2026: крупная редакция отвечала на полнотекстовый поиск по своему
# двухсоттысячному архиву то за полсекунды, то за пределом таймаута, и подряд
# три раза не отказывала ни разу — то есть предохранитель не срабатывал, а
# времени она съела больше всех остальных вместе. Площадка, которая отказывает
# через раз, стоит нам ровно столько же, сколько та, что молчит совсем.
SITE_FAILS_TOTAL = 5
SITE_COOLDOWN_S = 300.0

_client: httpx.Client | None = None
_client_lock = threading.Lock()


def client() -> httpx.Client:
    """Один клиент с keep-alive на весь процесс — площадок шесть, а не одна."""
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(timeout=TIMEOUT_S, follow_redirects=True,
                                   headers={"User-Agent": USER_AGENT,
                                            "Accept": "application/json"},
                                   limits=httpx.Limits(max_keepalive_connections=12,
                                                       max_connections=24))
        return _client


def reset_client() -> None:
    """Закрыть пул (нужно тестам и после долгой паузы)."""
    global _client
    with _client_lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:  # noqa: BLE001 — закрытие пула ничего не роняет
                pass
        _client = None


def _strip_html(text: str) -> str:
    """Убрать разметку и сущности, которые WordPress отдаёт в `rendered`.

    Сущности снимает `html.unescape`, а не список из десяти штук: коротким
    списком нельзя закрыть числовые ссылки вида `&#8230;`, а они попадают в
    заголовок карточки сигнала. Порядок важен: сначала теги, потом сущности,
    иначе `&lt;script&gt;` станет тегом и будет вырезан.
    """
    out, tag = [], False
    for ch in text or "":
        if ch == "<":
            tag = True
        elif ch == ">":
            tag = False
        elif not tag:
            out.append(ch)
    return " ".join(html.unescape("".join(out)).split())


class _Site:
    """Одна площадка: свой кэш, своя пауза, свой счётчик состояния."""

    def __init__(self, api: str, name: str, trust: int, ttl_hours: float,
                 gap: float = GAP_S, timeout: float | None = None):
        self.api = api
        self.name = name
        self.trust = trust
        self.gap = gap                # пауза между обращениями к этой площадке
        self.timeout = timeout        # None — общий таймаут сетевого слоя
        self.cache = DiskCache("press", ttl_hours)
        self._sem = threading.Semaphore(PER_SITE_WORKERS)
        self._lock = threading.Lock()
        self._last = 0.0
        self._fails = 0              # отказов подряд
        self._fails_total = 0        # отказов всего за жизнь процесса
        self._off_until = 0.0        # до какого момента площадка выключена

    @property
    def off(self) -> bool:
        """Площадка отказала подряд столько раз, что в сеть к ней не идём."""
        if self._off_until and time.monotonic() >= self._off_until:
            # Пауза кончилась — площадке даётся чистый счёт. Раньше
            # `_fails_total` копился всю жизнь процесса, и после пятого отказа
            # площадка выключалась от каждого следующего отказа (аудит 23.09.2026).
            with self._lock:
                if self._off_until and time.monotonic() >= self._off_until:
                    self._off_until = 0.0
                    self._fails = 0
                    self._fails_total = 0
        return time.monotonic() < self._off_until

    def _trip(self, reason: str) -> None:
        """Сосчитать отказ и, если их накопилось, выключить площадку."""
        with self._lock:
            self._fails += 1
            self._fails_total += 1
            if self._fails >= SITE_FAILS:
                self._off_until = time.monotonic() + SITE_COOLDOWN_S
                log.warning("%s: %d отказа подряд (%s), молчим %d мин",
                            self.name, self._fails, reason, int(SITE_COOLDOWN_S / 60))
            elif self._fails_total >= SITE_FAILS_TOTAL:
                self._off_until = time.monotonic() + SITE_COOLDOWN_S
                log.warning("%s: %d отказов всего (%s), молчим %d мин",
                            self.name, self._fails_total, reason, int(SITE_COOLDOWN_S / 60))

    def _get(self, params: dict):
        """Один запрос без повторов: ждать площадку долго нельзя.

        Повтор здесь был, пока площадок было шесть. Теперь их вдвое больше, и
        цена повтора изменилась: медленная редакция отвечает у нас на грани
        таймаута, повтор удваивает её вклад в ожидание, а материал, который
        она не отдала, почти всегда приносит соседняя. Дешевле обойтись без
        неё — тем более что предохранитель `SITE_FAILS` всё равно выключит
        площадку, если она отказывает подряд.
        """
        try:
            resp = (client().get(self.api, params=params, timeout=self.timeout)
                    if self.timeout else client().get(self.api, params=params))
        except Exception as exc:  # noqa: BLE001 — сеть: любой отказ терпим
            log.warning("%s: %s", self.name, type(exc).__name__)
            return None
        if resp.status_code < 300:
            return resp
        log.warning("%s: HTTP %s", self.name, resp.status_code)
        return None

    def fetch(self, term: str, per_page: int, by_date: bool = True) -> list[dict] | None:
        """Статьи площадки по термину. None — площадка не ответила.

        `by_date` выбирает, чем площадка сортирует ответ: свежестью или
        собственной оценкой релевантности. Разница принципиальная. По дате
        получается ЛЕНТА — «последние раунды направления», ровно то, чем
        занят событийный обход. По релевантности получается АРХИВ — «самые
        подходящие статьи за всю историю издания», и туда попадает заметка
        двухмесячной давности, до которой лента не достаёт.
        """
        key = f"{self.api}|{per_page}|{'d' if by_date else 'r'}|{term}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if self.off:
            return None
        if runctx.stopped():
            # Прогон вышел за жёсткий дедлайн. Пустой список, а не None:
            # None — «площадка не ответила», и серия таких ответов выключила
            # бы площадку (`SITE_FAILS`) для всех следующих запросов процесса.
            if runctx.stop_logged_once():
                log.warning("венчурная пресса: прогон вышел за жёсткий дедлайн — обращения не делались")
            return []
        params = {"search": term, "per_page": per_page,
                  "_fields": "id,date,link,title,excerpt"}
        if by_date:
            params |= {"orderby": "date", "order": "desc"}
        with self._sem:
            with self._lock:
                gap = self.gap - (time.monotonic() - self._last)
                if gap > 0:
                    time.sleep(gap)
                self._last = time.monotonic()
            resp = self._get(params)
        if resp is None:
            self._trip("нет ответа")
            return None
        try:
            items = resp.json()
        except Exception as exc:  # noqa: BLE001 — чужой сервер, любой ответ терпим
            log.warning("%s: не разобрали JSON: %s", self.name, exc)
            self._trip("ответ не JSON")
            return None
        if not isinstance(items, list):
            log.warning("%s: ответ не список статей", self.name)
            self._trip("ответ не список статей")
            return None
        with self._lock:
            self._fails = 0          # площадка жива — счётчик отказов сброшен
        cache_set(self.cache, key, items)
        return items

    def doc(self, post: dict, source_name: str) -> tuple[SourceDoc, str]:
        """Документ из статьи WordPress и её заголовок с лидом одной строкой.

        Строку возвращаем вместе с документом, потому что оба механизма сбора
        проверяют по ней своё: тематический — что в статье есть все слова
        фразы, событийный — что статья вообще про событие.
        """
        title = _strip_html((post.get("title") or {}).get("rendered", ""))
        excerpt = _strip_html((post.get("excerpt") or {}).get("rendered", ""))
        doc = SourceDoc(
            title=title,
            url=post.get("link", "") or "",
            published=(post.get("date") or "")[:10] or None,
            source_name=f"{source_name} · {self.name}",
            source_type=NEWS,
            language="en",
            trust_level=self.trust,
            snippet=excerpt[:400] or title,
            extra={"outlet": self.name, "wp_id": post.get("id")},
        )
        return doc, f"{title} {excerpt}"


def _mix(by_site: list[list[SourceDoc]], limit: int) -> list[SourceDoc]:
    """Склеить несколько выдач по кругу, без дублей и с обрезкой по бюджету.

    По кругу, а не «сначала всё из первой», потому что выдачи несопоставимы:
    у платёжного издания под двести тысяч статей, у робототехнического —
    шесть тысяч, и простая склейка отдала бы весь бюджет одной редакции.
    Круговая раздача даёт каждой выдаче равный шанс, а та, у которой
    документов мало, свою долю просто не выбирает.
    """
    out: list[SourceDoc] = []
    seen: set[str] = set()
    for i in range(max((len(part) for part in by_site), default=0)):
        for part in by_site:
            if i >= len(part):
                continue
            d = part[i]
            if not d.url or d.url in seen:
                continue
            seen.add(d.url)
            out.append(d)
            if limit and len(out) >= limit:
                return out
    return out


class VenturePress:
    """Поиск по архивам профильных изданий сразу на всех площадках."""

    name = "Венчурная пресса"
    source_type = NEWS
    trust_level = 2

    def __init__(self, ttl_hours: float = 24 * 7, sites: tuple[dict, ...] = SITES):
        self.sites = [_Site(s["api"], s["name"], int(s.get("trust", 3)), ttl_hours,
                            gap=float(s.get("gap", GAP_S)), timeout=s.get("timeout"))
                      for s in sites]
        self.health = health.tracker("press", self.name)

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Статьи со ВСЕМИ словами фразы, свежие сверху — тематический механизм.

        Площадка, которая не ответила, отмечается в реестре состояния и просто
        не даёт документов: одна упавшая редакция не должна ронять запрос.
        """
        t = clean_term(term)
        if len(t) < 3:
            return []
        words = [w.lower() for w in t.split() if len(w) > 1]
        per_page = min(max(limit * OVERSAMPLE, 10), MAX_PER_PAGE)

        def one(site: _Site) -> list[SourceDoc]:
            if site.off:
                # Площадка выключена после отказов: в сеть не идём и второй
                # раз отказом не считаем — иначе одна молчащая редакция
                # давала «отказ» на каждом термине (72–84 из 306 на стенде 22.09).
                return []
            items = site.fetch(t, per_page)
            if items is None:
                self.health.fail(f"{site.name} не ответил")
                return []
            self.health.ok()
            out: list[SourceDoc] = []
            for p in items:
                doc, blob = site.doc(p, self.name)
                # У WP REST нет фразового режима: он ищет по И со стеммингом,
                # поэтому все слова фразы проверяем сами.
                if words and not all(w in blob.lower() for w in words):
                    continue
                out.append(doc)
            return out

        docs: list[SourceDoc] = []
        # `runctx.bind`: потоки пула не наследуют контекст, и без обёртки
        # потолки источников считались бы не на этот запрос, а в общий
        # процессный счётчик (`ws.sources.runctx`).
        with ThreadPoolExecutor(max_workers=min(SITE_WORKERS, len(self.sites) or 1)) as ex:
            for part in ex.map(runctx.bind(one), self.sites):
                docs.extend(part)
        # Порядок детерминирован: свежие сверху, при равной дате — по ссылке.
        # Иначе один и тот же запрос давал бы разный пул в зависимости от того,
        # какая площадка ответила раньше.
        docs.sort(key=lambda d: (d.published or "", d.url), reverse=True)
        seen: set[str] = set()
        unique: list[SourceDoc] = []
        for d in docs:
            if not d.url or d.url in seen:
                continue
            seen.add(d.url)
            unique.append(d)
            if len(unique) >= limit:
                break
        return unique

    def events(self, topic: str, limit: int = 0,
               terms: list[str] | None = None) -> list[SourceDoc]:
        """Венчурные события области: раунды, запуски, партнёрства, внедрения.

        Тематический поиск (`search`) спрашивает издание фразой, которую
        придумала модель. Здесь мы спрашиваем его тем, чем оно само пишет:
        «область + раунд», «область + запуск», «область + партнёрство». Это
        ровно та популяция, из которой методологи набирали датасет, и
        достаётся она без единого обращения к новостной ленте.

        Спрашиваем двумя способами, и они дополняют друг друга.

        * **Лента направления.** Тег области из разбора запроса («fintech»,
          «edge AI») × все `EVENT_WORDS`, сортировка по дате: последние
          события направления.
        * **Архив по словарю области.** `terms` — поисковые фразы этого же
          запроса; их самые частые содержательные слова (`area_anchors`)
          × `EVENT_ANCHOR_WORDS`, порядок задаёт сама площадка своей оценкой
          релевантности. Словарь нужен потому, что профильное издание часто
          пишет о событии области, НЕ НАЗЫВАЯ саму область: заметка
          блокчейн-издания о запуске локального стейблкоина слова «финтех» не
          содержит ни разу, а поиск у WP REST идёт по И.

        Локальное условие одно: заголовок с лидом должен выглядеть событием
        (`looks_like_event`). Поиск идёт по всему тексту статьи, и без этого
        условия «fintech launches» приводит ещё и обзоры рынка, где слово
        нашлось где-то в середине.

        Возвращаем не «всё подряд», а склейку по кругу между парами
        «площадка + запрос», причём ленте направления места достаются
        первыми: иначе редакция с самым большим архивом займёт бюджет
        целиком, а словарь области отнимет глубину у самого направления.
        """
        tag = event_tag(topic)
        if not tag:
            return []
        if not self.sites:
            return []
        # Словарь области спрашивается ПОСЛЕ тега и на отдельные места в
        # бюджете: замер 21.09.2026 показал, что если смешать всё в общий
        # круг, запросы по самому направлению теряют глубину (двести с
        # лишним пар вместо сотни — по два документа на пару вместо пяти), и
        # сбор в целом проигрывает.
        anchors = area_anchors(tag, terms)
        main = [f"{tag} {word}" for word in EVENT_WORDS]
        extra = [q for q in (f"{a} {word}" for a in anchors for word in EVENT_ANCHOR_WORDS)
                 if q not in main]
        jobs = [(site, q, q in main) for site in self.sites for q in main + extra]
        deadline = time.monotonic() + EVENT_DEADLINE_S

        def one(job: tuple[_Site, str, bool]) -> tuple[bool, list[SourceDoc]]:
            site, q, главный = job
            # Задания, до которых очередь дошла уже после срока, просто не
            # выполняем: событийный обход — дополнение, и задерживать из-за
            # него ответ жюри нельзя. Кэш при этом уже прогрет теми, что
            # успели, поэтому следующий такой же запрос будет полным.
            if time.monotonic() > deadline or site.off:
                return главный, []
            items = site.fetch(q, EVENT_PER_PAGE, by_date=главный)
            if items is None:
                self.health.fail(f"{site.name} не ответил")
                return главный, []
            self.health.ok()
            out: list[SourceDoc] = []
            for p in items:
                doc, blob = site.doc(p, self.name)
                if looks_like_event(blob):
                    out.append(doc)
            return главный, out

        # Заданий здесь много (площадки × запросы), и раскладывать их по
        # площадкам последовательно нельзя: медленная редакция тогда
        # задерживает весь обход на сумму своих ответов. Поэтому в поток
        # уходит плоский список, а темп к КАЖДОЙ площадке держит она сама —
        # её пауза и её семафор (`_Site.fetch`).
        #
        # Места в бюджете тоже делим не между ПЛОЩАДКАМИ, а между парами
        # «площадка + запрос». Разница существенная: у крупной редакции шесть
        # запросов дают триста заголовков, и доля площадки целиком уходила бы
        # самым свежим из них — то есть одному-двум словам события, а
        # остальные четыре пропадали бы. При дележе по парам в пул попадает
        # верхушка КАЖДОГО запроса к КАЖДОЙ редакции, то есть «последние
        # раунды», «последние запуски» и «последние партнёрства» области
        # сразу, а не что-то одно.
        лента: list[list[SourceDoc]] = []
        архив: list[list[SourceDoc]] = []
        with ThreadPoolExecutor(max_workers=min(EVENT_WORKERS, len(jobs))) as ex:
            for главный, docs in ex.map(runctx.bind(one), jobs):
                if главный:
                    # Запросы по направлению — это лента: свежие сверху.
                    docs.sort(key=lambda d: (d.published or "", d.url), reverse=True)
                    лента.append(docs)
                else:
                    # Запросы по словарю области — это архив, и порядок в нём
                    # задаёт сама площадка: её оценка релевантности точнее
                    # любой нашей. Пересортировать его по дате значило бы
                    # выбросить ровно тот смысл, ради которого архив и
                    # спрашивался.
                    архив.append(docs)
        взято = _mix(лента, limit)
        остаток = (limit - len(взято)) if limit else 0
        if not limit or остаток > 0:
            уже = {d.url for d in взято}
            хвост = [[d for d in part if d.url not in уже] for part in архив]
            взято += _mix(хвост, остаток)
        return взято

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряда по годам у источника нет — в признаки модели он не входит."""
        return {y: 0 for y in years}
