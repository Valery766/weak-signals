"""Этап 2: свободный запрос → ТОП-15 слабых сигналов с источниками.

Шаги (см. docs/architecture.md, диаграмма последовательности):
  1. LLM разбирает запрос в область и английские поисковые термины;
  2. параллельный сбор свежих документов из всех источников;
  3. LLM выписывает названия технологий только из найденных документов;
  4. для каждого кандидата — документы-подтверждения, признаки, модель этапа 1;
  5. балл по методике организаторов (стадия + тренд), исключение зрелых
     и шумовых кандидатов с указанием причины;
  6. русские карточки для ТОП-15 — строго по документам, с пометкой «автоперевод».

Правила отбора и их цена (замеры 18.09.2026)
--------------------------------------------
Каждое правило проверено на трёх наборах: 100 слабых сигналов организаторов и
156 негативов (`data/features/stage2.jsonl`, канонические термины
`terms_expert.json`) и 406 строк ТОП 38 прогонов (`~/weak-signals-data/results2`).
Жёстким — то есть работающим при любой вероятности модели — сделано только то,
что не снимает ни одного сигнала организаторов.

  правило зрелости                          сигналы  негативы  строки ТОП
  «давно в науке и не растёт» (MATURE_OA_*)       0        21           3
  «зрелая» по доле старых (MATURE_W_*)            0         6           2
  «массовая» по охвату (MATURE_BREADTH_*)         0        21           2
  «по Википедии» (осталось под воротами)          4        78           2

Правило по Википедии оставлено под воротами вероятности сознательно: у пяти
сигналов организаторов статья старше шести лет (swarm robotics — 22 года,
photonic computing — 21), и любой его порог, снимающий хоть что-то из выдачи,
снимает и их сигналы. Перекалибровка первых трёх правил заменила прежние
пороги, которые на реальных признаках не срабатывали ни разу: `breadth>=8` при
фактическом максимуме 6 и `older_share>=0.5 & growth<=0` — 0 строк из 406.

Проверка названия (`name_check`): на 100 канонических названиях организаторов
штраф признаков заголовка ≥2 не получает ни одно, жёстко отбрасываются 3 и
только в пессимистичном допущении «пула документов нет вовсе» (neuromorphic IP,
neuromorphic microcontroller, confidential edge AI — единственные три, у которых
точной фразы нет ни в одном из восьми индексов); на 156 негативах — 0. На
406 строках ТОП уходит 67 строк (48 имён), и это верхняя оценка: в сохранённых
прогонах пул — только подтверждения строк, в бою он в 3–5 раз больше.

Суммарно на 406 строках новые правила снимают 82 строки (20 %) и не теряют ни
одного имени, которое организаторы считают слабым сигналом.

Терминность названия (`rubric_check`, замер 20.09.2026)
-------------------------------------------------------
Прогон по незнакомой области (энергетика) показал, что в ТОП проходят
маркетинговые рубрики поставщиков. Признак измерим: у «grid resilience
solutions» точной фразы нет ни в одном из восьми индексов, а у ядра «grid
resilience» — 2 591 работа в OpenAlex; у «advanced energy storage solutions» —
180 против 250 996 у «energy storage». Правило снимает кандидата, если ядро
названия (без хвостовых слов-рубрик и головных модификаторов) встречается в
индексе не меньше 500 раз и минимум в 50 раз чаще полной фразы.

  набор                                        задето  из
  100 канонических терминов организаторов           0  100   (хвоста-рубрики нет ни у одного)
  100 длинных названий организаторов                0  100   (у семи есть хвост, но ядро — 0–1 работа)
  156 негативов                                     1  156   («industrial IoT platform»)
  32 строки ТОП трёх свежих прогонов                5   32   (в энергетике — места 1, 2, 3, 4 и 9)

Название заменять на ядро не стали: замена требует второй волны расчёта
признаков (≈60 с к прогону в 7 минут), а ядра оказываются либо зрелыми
(«energy storage», «smart grid»), либо вообще не технологиями («energy
consumption»), — то есть после пересчёта те же кандидаты уходят как зрелые,
но с именем, которого в документах как названия технологии нет.

Качество подтверждений (замер 20.09.2026 на трёх прогонах results3)
-------------------------------------------------------------------
ТЗ запрещает делать соцсети, блоги, агрегаторы, рекламные публикации и
пресс-релизы единственным основанием сигнала и даёт два выхода: подтвердить
независимыми источниками ЛИБО пометить пониженной доверенностью. До 19.09
требование выполнялось формально — правило «мало подтверждений» пропускало
любые три документа. Что сделано (подробности и цена — docs/methodology.md,
раздел «Качество подтверждений»):

  правило                                   эффект на 32 строках ТОП results3
  страница вендора — не подтверждение       0 (таких страниц в прогонах нет)
  нет первичного документа И меньше трёх    0 исключено
    независимых редакций → исключение
  нет первичного документа, но редакции     3 помечено и понижено: robot
    есть → отметка пониженной доверенности    foundation models 1→3, agentic
                                              payments 3→8, know your agent 4→10
  любительский репозиторий больше не        2 понижено: private proof of
    считается практическим подтверждением     reserves 1→11, microgrid
                                              management systems 10→11
  кейс обязан называть организацию          4 кейса очищено (ники GitHub)
  склейка одной истории по общим документам  по сохранённым прогонам не измерить:
                                            наборы docs кандидатов в JSON не
                                            попадают, число выведено в
                                            stats.merged_by_docs
  места под аналитические отчёты            отчёт доезжает до карточки и когда
    забронированы                             прочих подтверждений уже восемь

Ни один сигнал при этом не потерян, и это важно: robot foundation models и
agentic payments соответствуют сигналам самих организаторов (pos-026,
pos-069), то есть жёсткое исключение здесь стоило бы прямых попаданий.
Отметку они получили потому, что sources/gnews.py ставит доверие 2 только по
списку TRUSTED, а профильных изданий (The Robot Report, diginomica, TechNode,
The Next Web) в нём нет; по шкале ТЗ это уровень 2, и чинить надо там.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from .classifier import Classifier, OFFTOPIC, TECH
from .features import FEATURE_RU, FeatureExtractor
from .llm import LLM, CallLog
from .model import Stage1Model
from .sources import health
from .sources.base import (BLOG, CODE, COMPANY, DATA, ENCYCLOPEDIA, MODEL, NEWS, PATENT,
                           PREPRINT, PUBLICATION, REPORT, SourceDoc)

log = logging.getLogger(__name__)

# Из каких источников собираем документы для извлечения кандидатов и сколько
# брать. Порядок важен: сигналы методологов рождаются в новостях о стартапах,
# раундах и релизах, поэтому венчурно-новостные источники идут первыми и
# получают больше мест, а научные — меньше (иначе выдачу заполняют
# названия из заголовков отдельных статей).
HARVEST = {"gnews": 30, "news": 20, "techcrunch": 20, "yandex": 8, "yc": 12, "github": 8,
           "huggingface": 4, "epo": 5, "arxiv": 5, "openalex": 5}
# Яндекс.Поиск в сборе кандидатов, а не только в подтверждениях: без него русские
# формулировки не уходят в поиск вовсе и в выдаче остаётся один русский документ
# на полсотни. Его собственный лимит обращений на запрос (WS_YANDEX_SEARCH_MAX)
# ограничивает расход: 0,49 ₽ за обращение.
# Репозитории «сырых» препринтов и дубликатов — не источник, а шум.
JUNK_VENUES = ("zenodo", "ssrn", "researchgate", "preprints.org", "authorea")
# GitHub здесь намеренно нет: его лимит (10 запросов/мин без токена) —
# главный тормоз живого демо, а ряд по годам GitHub и так входит в признаки.
# Аналитические отчёты (McKinsey, WEF, MIT TR, Банк России…) — подтверждения
# уровня доверия 1 и материал для поля «оценки в аналитических отчётах».
# «yandex» — поиск Яндекса: русскоязычные подтверждения, которых нет в
# англоязычных лентах. Реестр источников пропускает недоступные ключи
# (`if k in sources`), поэтому строка безопасна и до подключения коннектора.
EVIDENCE = ("gnews", "news", "techcrunch", "yandex", "arxiv", "openalex", "epo", "reports")
NEWSY = ("gnews", "news", "techcrunch", "yandex", "yc")
MAX_CANDIDATES = int(os.getenv("WS_MAX_CANDIDATES", "40"))
# Потолок кандидатов, которым считаются признаки. 25 было мало: после проверки
# названия и правил зрелости в ТОП оставалось 8–13 позиций вместо 15 по ТЗ.
# На прогретом кэше каждый дополнительный кандидат стоит доли секунды, на
# холодном — секунды лимитов API, поэтому значение вынесено в переменную.
EVIDENCE_LIMIT = 8             # подтверждений на кандидата: по ним пишется карточка
MAX_REPORT_DOCS = 2            # из них мест, забронированных под аналитические отчёты
# Ворота правил зрелости: ниже них модель уверенно относит кандидата к зрелым,
# и мягкие правила («по Википедии», «тренд прошёл пик», «хайп») получают право
# голоса. Значение подобрано по данным — 100 сигналов организаторов и 156 наших
# негативов, out-of-fold вероятности рабочей модели (docs/methodology.md, §5.1):
# на отрезке 0,25…0,31 число снятых сигналов организаторов не меняется (8 из 100
# на всех пяти сидах разбиения), а негативов правила снимают на 8 больше
# (107 → 116 из 156). С 0,32 сигналы начинают теряться, поэтому 0,31 — последняя
# точка «бесплатного» ужесточения. Прежнее значение 0,25 осталось от порога
# модели 0,48; после переобучения порог стал 0,38, и ворота отстали от него.
LOW_CONFIDENCE = 0.31

# --- пороги правил зрелости -----------------------------------------------
# Пороги подобраны так, чтобы правило не сняло НИ ОДНОГО из 100 сигналов
# организаторов (data/features/stage2.jsonl, канонические термины
# terms_expert.json). Для каждого правила в скобках — максимум по сигналам
# организаторов, то есть запас порога.
MATURE_OA_TOTAL = 8.5          # ln(1+публикаций); максимум у сигналов 7,93 (swarm robotics)
MATURE_OA_OLDER = 0.30         # доля упоминаний старше 4 лет
MATURE_OA_GROWTH = 0.7         # рост за 2 года: 0,7 ≈ удвоение
MATURE_W_OLDER = 0.45          # взвешенная доля старых упоминаний; максимум у сигналов 0,39
MATURE_W_VOLUME = 12.0         # суммарный объём по всем источникам (лог.)
MATURE_W_OLD_SRC = 3           # источников, знающих технологию 6+ лет
MATURE_BREADTH = 5             # источников, где технология найдена
MATURE_BREADTH_OA = 9.0        # ln(1+публикаций); максимум у сигналов 7,93
MATURE_BREADTH_GROWTH = 1.0

# --- смягчение правила «единичная научная работа» --------------------------
# Свежий научный вал при высокой вероятности — не «тема статьи», а ранняя
# стадия: сенсорные кожи и тактильные скины живут в публикациях за год-полтора
# до первых новостей. Ослабляем правило только при обоих условиях сразу.
FRESH_PAPER_MONTHS = 18
FRESH_PAPER_MIN = 3            # разных работ и разных издателей: одна работа остаётся одной
FRESH_PAPER_PROB = 0.75

# --- проверка названия кандидата ------------------------------------------
# Отвечает на вопрос, на который не отвечает ни модель, ни классификатор:
# «это устоявшееся имя технологии или кусок шапки одной статьи». Пороги
# проверены на 100 канонических названиях организаторов и 156 негативах.
NAME_DOC_N = 2                 # документов пула с точной фразой имени
NAME_DOC_PUB = 2               # независимых издателей среди них
NAME_IDX_MIN = 2               # упоминаний точной фразы в индексе источника
NAME_IDX_STRONG = 5            # «сильный» индексный след
NAME_IDX_STRONG_SRC = 2        # в скольких индексах одновременно
NAME_HEADLINE_REJECT = 2       # штраф признаков заголовка, с которого имя подозрительно
NAME_SOLO_RANK = 0.75          # множитель ранга для имени из шапки одного документа
# Индексы с фразовыми рядами: {источник}_total — логарифм числа документов
# с ТОЧНОЙ фразой за 8 лет (см. features.COUNT_SOURCES).
INDEX_SOURCES = ("openalex", "arxiv", "epo", "github", "huggingface", "yc", "news", "techcrunch")

# --- требование практических подтверждений (критерий банковского жюри) -----
# Позиция ТОП, собранная только из научных статей и абзацев отчётов, для
# банка бесполезна: нет ни продукта, ни компании, ни кода, ни патента.
NO_PRACTICE_RANK = 0.5         # множитель ранга, гарантирующий уход из головы списка
PAPER_SHARE_PENALTY = 0.5      # было 0,4; при доле научных 1,0 ранг падает вдвое
# Модификаторы для новостного поиска: венчурные новости — родина сигналов.
VENTURE_SUFFIXES = (" startup", " launches")
STAGE_RU = {1: "концепция/исследование", 2: "прототип/PoC", 3: "пилот", 4: "раннее внедрение"}
TREND_RU = {1: "стабильный", 2: "растёт", 3: "растёт быстро"}
# Неакадемические подтверждения: без хотя бы одного из них кандидат — статья,
# а не сигнал рынка. Блоги и пресс-релизы сюда намеренно не входят: ТЗ прямо
# запрещает опираться на них как на единственное основание.
PRACTICAL_KINDS = (NEWS, CODE, COMPANY, PATENT, MODEL, REPORT)

# --- первичное подтверждение (ТЗ: агрегатор не может быть единственным) ----
# Что случилось. Позиция «robot foundation models» прошла все правила, имея
# восемь подтверждений из одного агрегатора: семь заметок Google News и один
# репозиторий на 58 звёзд. Формально правило «мало подтверждений» пропускает
# любые три документа, а репозиторий закрывал требование практического
# подтверждения. Но восемь пересказов в ленте агрегатора плюс любительский
# репозиторий — это ровно то, что ТЗ запрещает считать основанием сигнала.
#
# Что требуем. Хотя бы один ПЕРВИЧНЫЙ документ: публикация, препринт, патент,
# аналитический отчёт или новость делового/профильного издания — всё это
# уровень доверия 1–2 по шкале `sources/base.py`. Репозиторий кода и карточка
# модели первичным документом не считаются, пока это не заметный инженерный
# артефакт: «мало звёзд» и «учебный» — про любителя, а не про технологию.
#
# Две ступени, потому что ровно так написано в ТЗ: «Социальные сети, личные
# блоги, агрегаторы, анонимные ресурсы, рекламные публикации и пресс-релизы
# могут использоваться как первичный индикатор, но не должны быть единственным
# основанием для включения технологии в итоговую выдачу. Такие сведения должны
# быть подтверждены независимыми источниками ЛИБО сопровождаться отметкой о
# пониженной доверенности». То есть исключение — не единственный допустимый
# ответ: позиция, за которой стоят несколько независимых изданий, может остаться
# в выдаче с честной отметкой. Исключаем только то, за чем не стоит ни первичный
# документ, ни независимые издания.
PRIMARY_TRUST = 2              # уровень доверия, с которого документ первичный
PRIMARY_KINDS = (PUBLICATION, PREPRINT, PATENT, REPORT)
PRESS_KINDS = (NEWS, COMPANY, ENCYCLOPEDIA)   # издания: решает уровень доверия
CODE_PRIMARY_STARS = 200       # ниже — любительский репозиторий
AGGREGATOR_MIN_PUBS = 3        # независимых изданий, заменяющих первичный документ
NO_PRIMARY_RANK = 0.6          # отметка о пониженной доверенности в ранге
# Ленты пресс-релизов: ТЗ называет пресс-релизы прямо, и независимым изданием
# лента не является — один и тот же релиз расходится по всем сразу.
PRESS_RELEASE_WIRES = ("pr newswire", "prnewswire", "business wire", "businesswire",
                       "globenewswire", "globe newswire", "openpr", "ein presswire",
                       "accesswire", "newswire", "prweb", "интерфакс-пресс-релиз")
# Учебный репозиторий первичным не считается ни при каких звёздах: «awesome-…»
# и курсовые наборы собирают тысячи звёзд, не будучи ничьей разработкой.
AMATEUR_REPO_RX = re.compile(
    r"\b(tutorial|tutorials|course|courses|homework|assignment|exercise|exercises|"
    r"example|examples|demo|playground|boilerplate|starter|awesome|cheatsheet|"
    r"roadmap|interview|учебн\w*|курсов\w*|практикум)\b", re.I)

# --- собственная страница вендора -----------------------------------------
# Страница на сайте самой компании в разделе «products/solutions» — это её
# реклама, а не подтверждение. ТЗ прямо запрещает делать блоги и пресс-релизы
# единственным основанием, и страница вендора — тот же случай: нужен хотя бы
# один документ, написанный не самим вендором.
VENDOR_TYPES = (BLOG, COMPANY)          # корпоративный сайт, а не СМИ и не наука
VENDOR_SECTION_RX = re.compile(
    r"/(products?|solutions?|platform|services?|offerings?|use-?cases?|technolog\w*)(/|$|[?#])", re.I)
VENDOR_LABEL_MIN = 4                    # короткий домен («ai.com») брендом не считаем

# --- склейка одной истории по общим документам ----------------------------
# Извлечение выписывает из одного и того же новостного сюжета несколько имён:
# «agentic payments» и «know your agent» пришли из одних заметок об Ant
# International, Visa и Mastercard и заняли в ТОП-15 два места вместо одного.
# Ядра имён у них разные, поэтому `merge_similar` их не видит; видно другое —
# кандидаты выписаны из одних документов. Порог: общих документов не меньше
# половины меньшего набора и не меньше двух (один общий документ — это просто
# обзорная заметка, в которой названы обе технологии).
MERGE_DOC_SHARE = 0.5
MERGE_DOC_MIN = 2
# И третье условие — сопоставимость опоры: набор поменьше должен быть не
# меньше половины набора побольше. Без него широкий кандидат поглощал бы
# узкий: «post-quantum cryptography» из восьми документов съела бы «quantum
# key distribution», названную в двух из тех же восьми. Это та же логика, по
# которой `merge_similar` не даёт зонтичному термину съесть настоящий сигнал.
MERGE_DOC_BALANCE = 0.5

# --- кейс без организации-исполнителя -------------------------------------
# Кейс в карточке обязан называть исполнителя: компанию, лабораторию или
# университет. Если единственная опора кейса — репозиторий, «исполнителем»
# становится ник владельца («Разработчик ushi86 запустил…»), а это не кейс
# внедрения. Такое поле чистим, а позиция теряет ранг.
CASE_DOC_TYPES = (CODE, MODEL)          # документы, в которых исполнитель — ник
NO_CASE_RANK = 0.85                     # множитель ранга позиции без кейса
# Слова-обёртки: имя, составленное только из них (плюс слова самого
# направления), — не технология, а общее понятие: «ai-powered robots»,
# «edge ai infrastructure», «ai security framework».
GENERIC_WORDS = {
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
}


def is_generic_name(name: str, area_words: set[str]) -> bool:
    """Ни одного конкретного слова — только обёртки и слова направления."""
    words = re.findall(r"[a-z0-9][a-z0-9]+", name.lower().replace("-", " "))
    specific = [w for w in words if w not in GENERIC_WORDS and w not in area_words and len(w) > 2]
    return len(specific) == 0


# Класс серийных изделий: если кандидат назван бытовым или коммерческим
# продуктом, рынок уже сформирован — газонокосилка-робот продаётся в
# гипермаркете, это не зарождающаяся технология. Список намеренно узкий:
# ложное исключение стоит дороже, чем пропущенный зрелый продукт.
APPLIANCE_WORDS = {
    "mower", "mowers", "lawnmower", "lawnmowers", "vacuum", "vacuums",
    "appliance", "appliances", "dishwasher", "dishwashers", "refrigerator",
    "refrigerators", "smartphone", "smartphones", "handset", "handsets",
    "tablet", "tablets", "laptop", "laptops", "smartwatch", "smartwatches",
    "headset", "headsets", "printer", "printers", "scooter", "scooters",
    "toy", "toys",
}
# «Рыночные» слова работают только в паре со словом-изделием: «consumer
# devices», «commercial products» — класс товаров, а не технология.
MARKET_WORDS = {"commercial", "consumer", "retail", "household", "domestic", "mainstream", "shelf"}
PRODUCT_WORDS = {"product", "products", "goods", "devices", "gadgets", "lineup"}


def mass_product_name(name: str) -> bool:
    """Имя кандидата — класс серийных продуктов, а не технология."""
    words = set(re.findall(r"[a-z]+", name.lower()))
    if words & APPLIANCE_WORDS:
        return True
    return bool(words & MARKET_WORDS and words & PRODUCT_WORDS)


# --------------------------------------------------------------------------
# Качество подтверждений: первичный документ и собственная страница вендора
# --------------------------------------------------------------------------

_URL_RX = re.compile(r"https?://([^/?#]+)([^?#]*)")


def _doc_get(doc, field: str, default=None):
    """Поле документа и у `SourceDoc`, и у его словаря из ответа API.

    Правила подтверждений работают в двух местах: до карточек — по
    `SourceDoc`, в ранжировании — уже по словарям строки ответа. Один
    аксессор вместо двух копий каждого правила.
    """
    if isinstance(doc, dict):
        return doc.get(field, default)
    return getattr(doc, field, default)


def _url_parts(url: str) -> tuple[str, str]:
    """Домен и путь ссылки без обращения к urllib: («visa.com», «/products/x»)."""
    m = _URL_RX.match((url or "").strip())
    if not m:
        return "", ""
    host = m.group(1).lower().removeprefix("www.")
    return host, m.group(2) or ""


def _domain_label(url: str) -> str:
    """Имя бренда в домене: «www.visa.com/…» → «visa», «tbank.ru» → «tbank».

    Берём метку второго уровня, пропуская технические поддомены и
    составные зоны («co.uk», «com.br», «gov.ru»).
    """
    host, _ = _url_parts(url)
    parts = [p for p in host.split(".") if p]
    if len(parts) < 2:
        return ""
    zone = {"co", "com", "net", "org", "gov", "edu", "ac"}
    label = parts[-2]
    if label in zone and len(parts) >= 3:
        label = parts[-3]
    return label


def _brand_forms(text: str) -> set[str]:
    """Как название компании могло превратиться в домен: слова и их пары.

    «Ant International» → {ant, international, antinternational};
    «T-Bank» → {bank, tbank}. Сравнивать домен со словами как есть мало:
    компании склеивают слова («thefinancialbrand», «weforum»).
    """
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    forms = {w for w in words if len(w) >= VENDOR_LABEL_MIN}
    forms |= {a + b for a, b in zip(words, words[1:])}
    return forms


def vendor_own_page(doc, companies: list[str] | None = None) -> bool:
    """Документ — собственная страница вендора, а не независимое подтверждение.

    Три признака сразу, как в требовании: корпоративный сайт (не СМИ, не наука,
    не код), домен совпадает с названием компании, о которой сам документ и
    говорит, и это раздел продуктов или решений (либо главная страница).
    Новость стороннего издания о той же компании сюда не попадает: у неё другой
    тип документа и другой домен.
    """
    if _doc_get(doc, "source_type") not in VENDOR_TYPES:
        return False
    url = _doc_get(doc, "url", "") or ""
    label = _domain_label(url)
    if len(label) < VENDOR_LABEL_MIN:
        return False
    own = _brand_forms(f"{_doc_get(doc, 'title', '')} {_doc_get(doc, 'snippet', '')}")
    own |= {f for c in (companies or []) for f in _brand_forms(str(c))}
    if label not in own:
        return False
    _, path = _url_parts(url)
    return bool(VENDOR_SECTION_RX.search(path) or path.strip("/") == "")


def amateur_repo(doc) -> bool:
    """Репозиторий или карточка модели, которые нельзя считать первичными.

    Мало звёзд — значит, кода никто не взял; учебное название — значит, это
    чужой материал, а не разработка. Звёзды Hugging Face зовутся «likes».
    """
    if _doc_get(doc, "source_type") not in (CODE, MODEL):
        return False
    extra = _doc_get(doc, "extra") or {}
    try:
        stars = int(extra.get("stars") or extra.get("likes") or 0)
    except (TypeError, ValueError, AttributeError):
        stars = 0
    if stars < CODE_PRIMARY_STARS:
        return True
    return bool(AMATEUR_REPO_RX.search(f"{_doc_get(doc, 'title', '')} {_doc_get(doc, 'snippet', '')}"))


def is_primary_doc(doc) -> bool:
    """Первичный документ: на него можно опереть сигнал в одиночку.

    Публикация, препринт, патент, отчёт и новость делового или профильного
    издания — уровень доверия 1–2. Пересказ в агрегаторе (доверие 3–4), блог,
    пресс-релиз и любительский репозиторий первичными не считаются.
    """
    kind = _doc_get(doc, "source_type")
    if kind in (CODE, MODEL):
        return not amateur_repo(doc)
    if kind in PRIMARY_KINDS or kind in PRESS_KINDS:
        try:
            return int(_doc_get(doc, "trust_level", 4)) <= PRIMARY_TRUST
        except (TypeError, ValueError):
            return False
    return False


def primary_docs(docs: list) -> list:
    """Первичные документы среди подтверждений кандидата."""
    return [d for d in docs if is_primary_doc(d)]


def _is_wire(publisher: str) -> bool:
    """Издатель — лента пресс-релизов, а не редакция."""
    low = (publisher or "").lower()
    return any(w in low for w in PRESS_RELEASE_WIRES)


def independent_publishers(docs: list) -> int:
    """Сколько за подтверждениями стоит РАЗНЫХ редакций.

    Именно это ТЗ называет «подтверждены независимыми источниками»: агрегатор
    прозрачен, отвечает издание за ним. Ленты пресс-релизов не считаются —
    один и тот же релиз расходится по всем сразу, независимости в этом нет,
    и ТЗ называет пресс-релизы среди ограниченных источников.
    """
    pubs = set()
    for d in docs:
        if amateur_repo(d):          # владелец любительского репозитория — не редакция
            continue
        pub = publisher_of(d)
        if pub and not _is_wire(pub):
            pubs.add(pub)
    return len(pubs)


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _area_stems(area_words: set[str]) -> set[str]:
    """Слова направления в той же грубой основе, что и слова имени.

    Сравнивать их с именем как есть нельзя: в запросе про робототехнику
    направление зовётся «robotics», а кандидаты — «robot swarms» и «swarm
    robotics». Без общей основы «robotics» отбрасывалось, а «robot» —
    оставалось, и одно понятие расходилось на два ядра: ('swarm',) и
    ('robot', 'swarm'). Ровно так «swarm robotics» и «robot swarms» заняли
    два места в ТОП одного прогона.
    """
    return {_stem(w) for w in area_words if len(w) > 2}


def _core_words(name: str, area_words: set[str]) -> tuple[str, ...]:
    """Смысловое ядро имени: значимые слова без обёрток и слов направления,
    в единственном числе. «ai powered agents in finance» и «ai agents in
    finance» → ('agent', 'finance'); «agentic payments» и «ai agentic
    payments» → ('agentic', 'payment')."""
    # Аббревиатура в скобках — синоним, а не часть смысла: «know your agent (kya)»
    # и «know your agent» — одно и то же.
    plain = re.sub(r"\([^)]*\)", " ", name.lower())
    words = re.findall(r"[a-z0-9][a-z0-9]+", plain.replace("-", " "))
    area = _area_stems(area_words)
    core = []
    for w in words:
        if w in MERGE_DROP or len(w) <= 2:
            continue
        s = _stem(w)
        if s in area:
            continue
        core.append(s)
    return tuple(sorted(set(core)))


# Для склейки отбрасываем только обёртки-прилагательные и служебные слова;
# существительные («model», «platform», «runtime») остаются — по ним и видно,
# что «foundation model» и «inference runtime» — разные вещи.
MERGE_DROP = {
    "ai", "ml", "powered", "driven", "native", "enabled", "based", "augmented", "assisted",
    "new", "next", "generation", "modern", "advanced", "smart", "intelligent", "generative",
    "digital", "novel", "emerging",
    "for", "and", "with", "the", "of", "in", "on", "to", "via", "from", "using", "at", "by",
    "or", "an", "a", "into", "over", "under",
}


def _stem(w: str) -> str:
    """Грубая основа слова для сравнения имён: «robotic», «robots», «robot» →
    «robot»; «payments» → «payme»; «foundation» → «found». Для склейки двойников
    точность не нужна, нужна устойчивость к словоформам."""
    if len(w) > 6:
        return w[:5]
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def merge_similar(cands: list[dict], area_words: set[str]) -> list[dict]:
    """Склейка кандидатов с одинаковым смысловым ядром имени.

    Извлечение идёт пакетами документов, и одно понятие выходит из разных
    пакетов под разными обёртками: «ai agents in finance», «ai powered agents
    in finance», «ai agentic payments» / «agentic payments». В выдаче это
    двойники, которые занимают места в ТОП-15 и делят между собой
    подтверждения. Имя оставляем самое короткое (обёртки — шум), документы,
    синонимы и компании объединяем; длинные варианты идут в синонимы.
    """
    groups: dict[tuple[str, ...], dict] = {}
    order: list[tuple[str, ...]] = []

    def find_group(key: tuple[str, ...]) -> tuple[str, ...] | None:
        """Точное совпадение ядра или вложение: «agentic payments» ⊂ «agentic
        payments for apis» — один сигнал. Двухсловное ядро допускает одно лишнее
        слово, трёхсловное и длиннее — два: «know your agent» ⊂ «know your agent
        identity verification» — уточнение того же класса решений.

        Односложное ядро сюда намеренно не входит: после отбрасывания слова
        направления к одному слову сжимаются и зонтичные термины, и «stablecoins»
        поглотили бы «stablecoin settlement rails» — зрелое имя вытеснило бы
        настоящий сигнал. Уточнения зрелых понятий разбираются позже, по
        документам: `mature_children` в run_query.
        """
        if key in groups:
            return key
        ks = set(key)
        for k in order:
            gs = set(k)
            small, big = (ks, gs) if len(ks) <= len(gs) else (gs, ks)
            extra = len(big) - len(small)
            if small <= big and ((len(small) == 2 and extra <= 1) or (len(small) >= 3 and extra <= 2)):
                return k
        return None

    for c in cands:
        key = _core_words(c["name_en"], area_words)
        if not key:                       # только обёртки — решит is_generic_name
            key = (c["name_en"],)
        gkey = find_group(key)
        cur = groups.get(gkey) if gkey else None
        if cur is None:
            groups[key] = dict(c, aliases=list(c.get("aliases") or []),
                               companies=list(c.get("companies") or []), docs=list(c.get("docs") or []))
            order.append(key)
            continue
        short, long_ = sorted([cur["name_en"], c["name_en"]], key=lambda n: (len(n.split()), len(n)))
        if long_ not in cur["aliases"] and long_ != short:
            cur["aliases"].append(long_)
        if short != cur["name_en"]:
            cur["name_en"], cur["name_ru"] = short, c.get("name_ru") or cur.get("name_ru")
        cur["docs"] = sorted(set(cur["docs"]) | set(c.get("docs") or []))
        for fld in ("aliases", "companies"):
            cur[fld] = list(dict.fromkeys(cur[fld] + [str(v) for v in (c.get(fld) or [])]))[:4]
    return [groups[k] for k in order]


def _merge_name_key(name: str, docs_n: int) -> tuple:
    """Кто из двух имён станет общим: тот, за кем больше документов; при равенстве —
    более короткое имя, при равной длине — по алфавиту (порядок обязан повторяться)."""
    return (-docs_n, len(name.split()), len(name), name)


def merge_by_docs(cands: list[dict]) -> list[dict]:
    """Склейка кандидатов, выписанных из одних и тех же документов.

    `merge_similar` ловит двойников по имени, но одна новостная история рождает
    и разные имена: из заметок об Ant International, Visa и Mastercard
    извлечение выписало «agentic payments» и «know your agent», и в ТОП-15 они
    заняли два места, поделив между собой подтверждения. Ядра имён у них общего
    ничего не имеют — общее у них документы.

    Склеиваем при трёх условиях сразу: общих документов не меньше половины
    меньшего набора, не меньше `MERGE_DOC_MIN`, и сами наборы сопоставимы —
    меньший не меньше половины большего. Каждое условие закрывает свой способ
    склеить разное: без доли склеились бы кандидаты с двумя общими документами
    из полусотни, без минимума — любые два кандидата, названные в одной
    обзорной заметке, без сопоставимости — широкий кандидат поглотил бы узкий,
    упомянутый в паре тех же документов. Кандидат с одним документом в склейку
    не идёт вовсе: у него нет «множества документов», есть одна публикация.

    Общее имя — у кого больше собственных документов, остальные уходят в
    синонимы (по ним тоже ищутся подтверждения, `search_evidence`), документы и
    компании суммируются.
    """
    groups: list[dict] = []
    pools: list[set] = []            # объединение документов группы
    leaders: list[tuple] = []        # ключ имени-лидера группы

    for c in cands:
        own = {d for d in (c.get("docs") or [])}
        name = c["name_en"]
        target = None
        if len(own) >= MERGE_DOC_MIN:
            for i, pool in enumerate(pools):
                small, big = min(len(own), len(pool)), max(len(own), len(pool))
                if small < MERGE_DOC_MIN or small < MERGE_DOC_BALANCE * big:
                    continue
                need = max(MERGE_DOC_MIN, math.ceil(MERGE_DOC_SHARE * small))
                if len(own & pool) >= need:
                    target = i
                    break
        if target is None:
            groups.append(dict(c, aliases=list(c.get("aliases") or []),
                               companies=list(c.get("companies") or []), docs=sorted(own)))
            pools.append(set(own))
            leaders.append(_merge_name_key(name, len(own)))
            continue
        g = groups[target]
        key = _merge_name_key(name, len(own))
        loser = name
        if key < leaders[target]:                 # новый кандидат становится лидером
            loser, g["name_en"] = g["name_en"], name
            g["name_ru"] = c.get("name_ru") or g.get("name_ru")
            leaders[target] = key
        if loser and loser != g["name_en"] and loser not in g["aliases"]:
            g["aliases"].append(loser)
        pools[target] |= own
        g["docs"] = sorted(pools[target])
        for fld in ("aliases", "companies"):
            g[fld] = list(dict.fromkeys(g[fld] + [str(v) for v in (c.get(fld) or [])]))[:4]
    return groups


STANDARD_RX = re.compile(r"\b(iso|iec|ieee|rfc|etsi|3gpp|itu|gost|гост|pci dss|swift|iso/iec)\b", re.I)


def _recent(doc: SourceDoc, min_year: int) -> bool:
    return not doc.published or doc.published[:4] >= str(min_year)


def _title_key(doc: SourceDoc) -> str:
    """Ключ дубликата: нормализованное название (Zenodo и arXiv любят версии)."""
    return re.sub(r"[^a-zа-я0-9]+", " ", doc.title.lower()).strip()[:120]


def _junk(doc: SourceDoc) -> bool:
    return any(j in doc.source_name.lower() for j in JUNK_VENUES)


def unique_works(docs: list[SourceDoc]) -> list[SourceDoc]:
    """Препринт и журнальная версия одной работы — одна публикация.

    arXiv, OpenAlex и Crossref возвращают один и тот же текст трижды: как
    препринт, как публикацию и как запись о ней. Считать это «тремя
    независимыми подтверждениями» — самый частый способ выдать за слабый
    сигнал заголовок одной статьи. Сравниваем нормализованное название
    целиком и общее начало (журнальная версия любит дописывать подзаголовок:
    «…for data fusion in IoMT» → «…for data fusion in IoMT: a survey»).
    Сравниваем не больше 60 символов и не меньше 30: на тридцати символах
    случайных совпадений у научных заголовков уже не бывает.
    """
    kept: list[str] = []
    out: list[SourceDoc] = []
    for d in docs:
        key = _title_key(d)
        if key and any(k == key or (min(len(k), len(key), 60) >= 30
                                    and k[:min(len(k), len(key), 60)] == key[:min(len(k), len(key), 60)])
                       for k in kept):
            continue
        kept.append(key)
        out.append(d)
    return out


# --------------------------------------------------------------------------
# Проверка названия кандидата: имя технологии или кусок шапки одной статьи
# --------------------------------------------------------------------------
# Извлечение выписывает названия из документов, и в выдачу попадают заголовки
# отдельных статей и описания одиночных репозиториев: «ai driven algorithmic
# engine» — шапка одной статьи OpenAlex, «cloud native embedded finance
# platform» — описание одного репозитория. Модель их не отличает: у куска
# заголовка ряды такие же разреженные, как у настоящего раннего сигнала.
# Отличает три независимых теста, которым не нужны ни сеть, ни LLM:
#   ДОК   — точная фраза найдена минимум в двух документах пула от двух
#           независимых издателей;
#   H     — штрафы за признаки газетной шапки (длина, союзы, разделители,
#           глаголы-действия, артикль, год, хвост-рубрика);
#   ИНД   — точная фраза встречается в индексах источников (фразовые ряды
#           признаков), СЛОВ — есть статья в Википедии.
# Решают правила A и B (жёсткое исключение) и C (штраф ранга).

# Глаголы и обороты газетного заголовка. «driven», «powered», «enabled» и
# «shape» сюда намеренно не входят: они уже в GENERIC_WORDS и давали ложные
# срабатывания на «shape-shifting robot» и «mqtt enabled iot architecture».
HEADLINE_VERBS = {
    "transforming", "enhancing", "leveraging", "unlocking", "revolutionizing", "revolutionising",
    "harnessing", "reshaping", "empowering", "raises", "raising", "launches", "unveils",
    "announcing", "introducing", "exploring", "boosting", "accelerating", "improving", "bridging",
}
HEADLINE_QUESTIONS = {"how", "why", "what", "whether", "toward", "towards", "beyond", "inside"}
HEADLINE_START = {"the", "a", "an", "this", "our", "its", "their"}
# Хвост-рубрика: слово, которым газета заканчивает заголовок обзора.
HEADLINE_TAIL = {
    "innovations", "trends", "landscape", "revolution", "future", "era", "outlook", "insights",
    "opportunities", "challenges", "roadmap", "guide", "report", "review", "survey", "ecosystem",
    "transformation", "adoption", "strategy", "perspectives", "study", "analysis", "practices",
    "wave", "frontier", "paradigm", "playbook",
}
SEPARATOR_RX = re.compile(r"[,:;|—.]")
AMPERSAND_RX = re.compile(r"\s&\s")
YEAR_RX = re.compile(r"\b(19|20)\d{2}\b")


def _strip_parens(name: str) -> str:
    """Скобочная аббревиатура — синоним, а не часть фразы."""
    return re.sub(r"\([^)]*\)", " ", name)


def _singular(word: str) -> str:
    """Грубое единственное число для сравнения фраз: «swarms» → «swarm»."""
    if len(word) > 3 and word.endswith("es") and word[-3:] not in ("ses", "zes"):
        return word[:-2] if word[-3] in "xshc" else word[:-1]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def phrase_tokens(text: str) -> list[str]:
    """Текст в токенах для поиска точной фразы: дефис и слэш — разделители,
    «&» — то же, что «and», множественное число приведено к единственному."""
    low = text.lower().replace("&", " and ")
    return [_singular(w) for w in re.findall(r"[a-zа-я0-9]+", low)]


def _contains_phrase(haystack: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    if not n or len(haystack) < n:
        return False
    return any(haystack[i:i + n] == phrase for i in range(len(haystack) - n + 1))


def publisher_of(doc) -> str:
    """Издатель документа — то, что делает подтверждения независимыми.

    В `source_name` издатель стоит после «·» («Google News · Forbes»). У
    GitHub и Hugging Face издатель — владелец репозитория или модели: без
    этого шесть разных репозиториев схлопнулись бы в один «github.com», и
    настоящий сигнал выглядел бы как одиночная находка.
    """
    name = (_doc_get(doc, "source_name", "") or "").strip()
    if " · " in name:
        return name.split(" · ", 1)[1].strip().lower()
    low = name.lower()
    m = re.search(r"https?://([^/]+)(?:/([^/?#]+))?", _doc_get(doc, "url", "") or "")
    if low.startswith(("github", "hugging")) and m and m.group(2):
        return f"{low.split()[0]}:{m.group(2).lower()}"
    if m:
        return m.group(1).lower().removeprefix("www.")
    return low


def pool_index(docs: list[SourceDoc]) -> list[tuple[str, list[str], list[str], str]]:
    """Пул документов, разобранный на токены один раз на прогон.

    Имена проверяются по всему пулу (200–500 документов), кандидатов —
    несколько десятков; без общей подготовки токенов это десятки тысяч
    повторных разборов одного и того же текста.
    Элемент: (ключ дубликата, токены заголовка, токены аннотации, издатель).
    """
    return [(_title_key(d)[:60], phrase_tokens(d.title), phrase_tokens(d.snippet), publisher_of(d))
            for d in docs]


def name_evidence(name: str, docs: list[SourceDoc] | None = None,
                  index: list[tuple[str, list[str], list[str], str]] | None = None) -> dict:
    """Сколько документов пула содержат ТОЧНУЮ фразу имени.

    Считается по всему собранному пулу, а не по восьми подтверждениям
    кандидата: вопрос «устоявшееся ли это имя» решается всей выборкой.
    Дубликаты снимаются по нормализованному заголовку, как в `unique_works`.
    """
    idx = index if index is not None else pool_index(docs or [])
    phrase = phrase_tokens(_strip_parens(name))
    out = {"doc_n": 0, "doc_pub": 0, "solo_head": False, "pool": len(idx)}
    if not phrase:
        return out
    seen: set[str] = set()
    pubs: set[str] = set()
    head_only = True
    for key, title, snippet, pub in idx:
        if key and key in seen:
            continue
        if not _contains_phrase(title + snippet, phrase):
            continue
        seen.add(key)
        pubs.add(pub)
        out["doc_n"] += 1
        if out["doc_n"] == 1:
            # Имя стоит в самом начале заголовка или аннотации — признак того,
            # что оно вырезано из шапки, а не названо как термин.
            head_only = (title[:len(phrase)] == phrase or snippet[:len(phrase)] == phrase)
    out["doc_pub"] = len(pubs)
    out["solo_head"] = bool(out["doc_n"] == 1 and head_only)
    return out


def belongs_to_topic(name: str, topic_words: set[str]) -> bool:
    """Имя содержит слово самого направления, поэтому «не по направлению» — ошибка.

    Классификатор отправлял «humanoid robots» в «не относится к запрошенному
    направлению» по запросу о робототехнике: в его промпте гуманоидные
    платформы приведены примером чужой отрасли для промышленного ИИ. Жюри
    видит робота, исключённого из робототехники, и перестаёт верить всему
    блоку исключений. Слова-обёртки («technologies», «solutions») в расчёт
    не идут — иначе вердикт снимался бы у всех подряд.
    """
    stems = {_stem(w) for w in topic_words if w not in GENERIC_WORDS and len(w) > 2}
    if not stems:
        return False
    words = {_stem(w) for w in re.findall(r"[a-z0-9][a-z0-9]+", name.lower().replace("-", " "))}
    return bool(stems & words)


def headline_penalty(name: str) -> int:
    """Штраф за признаки газетной шапки. 0 — нормальный термин, ≥2 — подозрение.

    Проверено на 100 канонических названиях организаторов: штраф 0 у 98,
    1 у двух («zero-shot sim-to-real» и «P&ID generation»), ≥2 — ни у одного.
    Аббревиатуры, записанные заглавными, считаются конкретными словами:
    иначе «P&ID generation» получил бы штраф «только слова-обёртки».
    """
    raw = _strip_parens(name).strip()
    words = re.findall(r"[A-Za-z0-9&/-]+", raw)
    low = [w.lower() for w in words]
    h = 0
    if len(words) >= 6:
        h += 2
    elif len(words) == 5:
        h += 1
    if AMPERSAND_RX.search(raw):          # « & » как отдельный союз, но не «P&ID»
        h += 2
    if {"and", "or"} & set(low):
        h += 2
    if SEPARATOR_RX.search(raw):
        h += 2
    if (set(low) & HEADLINE_VERBS) or (low and low[0] in HEADLINE_QUESTIONS):
        h += 2
    if low and low[0] in HEADLINE_START:
        h += 2
    if YEAR_RX.search(raw):
        h += 2
    if low and low[-1] in HEADLINE_TAIL:
        h += 2
    # Аббревиатура заглавными («P&ID», «RAG») — конкретное слово, а не обёртка.
    specific = [w for w in words
                if (w.isupper() and len(w) > 1)
                or (w.lower() not in GENERIC_WORDS and w.lower() not in MERGE_DROP and len(w) > 2)]
    if not specific:
        h += 3
    elif len(words) >= 4 and len(specific) * 3 <= len(words):
        h += 1
    return h


def index_support(feats: dict) -> tuple[float, int]:
    """Терминность по индексам: (максимум упоминаний точной фразы, число индексов).

    `{источник}_total` — логарифм числа документов с точной фразой за 8 лет,
    поэтому обратное преобразование даёт сами упоминания.
    """
    counts = [math.expm1(float(feats.get(f"{k}_total", 0.0) or 0.0)) for k in INDEX_SOURCES]
    idx_max = max(counts) if counts else 0.0
    idx_src = sum(1 for c in counts if c >= NAME_IDX_MIN)
    return idx_max, idx_src


def name_check(name: str, stats: dict, feats: dict) -> tuple[str | None, bool]:
    """Решающее правило проверки названия: (причина исключения, штраф ранга).

    A — имя встречается не больше чем в одном документе и ни в одном индексе;
    B — имя похоже на заголовок, и независимого подтверждения нет;
    C — имя вырезано из шапки единственного документа (только штраф ранга).
    Любое из двух подтверждений — два независимых документа или статья
    в Википедии — отменяет исключение.
    """
    stats = stats or {}
    doc_n = int(stats.get("doc_n", 0))
    doc_pub = int(stats.get("doc_pub", 0))
    idx_max, idx_src = index_support(feats)
    doc_ok = doc_n >= NAME_DOC_N and doc_pub >= NAME_DOC_PUB
    idx_ok = idx_max >= NAME_IDX_MIN and idx_src >= 1
    idx_strong = idx_max >= NAME_IDX_STRONG and idx_src >= NAME_IDX_STRONG_SRC
    in_wiki = bool(feats.get("wiki_exists_en") or feats.get("wiki_exists_ru"))

    # A. Правило работает только при непустом пуле: при офлайн-расчёте без
    # документов оно сняло бы три настоящих сигнала организаторов.
    if stats.get("pool") and doc_n <= 1 and not idx_ok and not in_wiki:
        return ("название встречается только в одном документе и ни в одном индексе источников — "
                "это заголовок публикации, а не устоявшееся название технологии"), False
    if headline_penalty(name) >= NAME_HEADLINE_REJECT and not (doc_ok or idx_strong):
        return ("похоже на заголовок статьи, а не на название технологии: "
                "независимого подтверждения имени нет"), False
    return None, bool(doc_n == 1 and stats.get("solo_head") and not in_wiki)


# --- название-рубрика вместо названия технологии ---------------------------
# Разбор выдачи по незнакомой области (энергетика, прогон run3) показал главный
# дефект ТОП: места занимают маркетинговые рубрики поставщиков — «grid
# resilience solutions», «advanced energy storage solutions», «ai driven energy
# consumption optimization». Дефект измерим: точной фразы в индексах почти нет,
# а её ядро («grid resilience», «energy storage», «energy consumption») живёт
# в них тысячами работ. Значит, устоявшийся термин — ядро, а полная фраза —
# товарная рубрика вокруг него, и в карточке сигнала ей не место.
#
# Замер 20.09.2026, три набора:
#   100 канонических терминов организаторов — хвоста-рубрики нет ни у одного,
#       правило до них не доходит в принципе;
#   100 длинных названий организаторов — хвост-рубрики у семи, но ядро каждого
#       набирает 0–1 работу в OpenAlex, то есть далеко ниже RUBRIC_CORE_MIN;
#   156 негативов — снимается один («industrial IoT platform», ядро
#       «industrial IoT» — 6 756 работ против 82 у фразы);
#   32 строки ТОП трёх свежих прогонов — снимается пять, все пять рубрики
#       (в энергетике это места 1, 2, 3, 4 и 9).
RUBRIC_CORE_MIN = 500      # работ у ядра за окно наблюдения: ядро действительно устоялось
RUBRIC_RATIO = 50          # во столько раз ядро должно встречаться чаще полной фразы
# Хвостовые слова-рубрики: существительное, которым вендор превращает термин
# в товарную категорию. «model», «generation», «computing», «learning»,
# «control», «detection» сюда намеренно НЕ входят: ими кончаются настоящие
# термины организаторов («robot foundation model», «P&ID generation»,
# «PLC code generation», «photonic computing», «AI process control»).
# Список пересекается с HEADLINE_TAIL и это осознанно: там он служит признаком
# газетной шапки, здесь — признаком рубрики, и подтверждения у правил разные.
RUBRIC_TAIL = {
    "solution", "solutions", "technology", "technologies", "platform", "platforms",
    "system", "systems", "framework", "frameworks", "innovation", "innovations",
    "application", "applications", "tool", "tools", "toolkit", "suite",
    "service", "services", "capability", "capabilities", "offering", "offerings",
    "product", "products", "optimization", "optimisation", "management",
    "infrastructure", "architecture", "architectures", "approach", "approaches",
    "method", "methods", "methodology", "stack", "ecosystem", "landscape",
    "advancement", "advancements", "advance", "advances", "initiative", "initiatives",
    "strategy", "strategies", "practice", "practices", "deployment", "deployments",
    "implementation", "implementations", "integration", "integrations",
    "improvement", "improvements", "enhancement", "enhancements",
    "technique", "techniques", "trend", "trends",
}
# Головные слова-модификаторы: сами термина не образуют, поэтому их можно
# снять и проверить, не живёт ли в индексах то, что осталось. «smart»,
# «digital», «generative» сюда НЕ входят: «smart grid», «smart metering»,
# «digital twin» — устоявшиеся термины, и снимать у них первое слово нельзя.
RUBRIC_HEAD = {
    "ai", "ml", "powered", "driven", "based", "enabled", "native", "augmented",
    "assisted", "advanced", "innovative", "modern", "new", "next", "generation",
    "novel", "emerging", "leading", "comprehensive", "scalable", "robust",
    "efficient", "automated", "integrated", "state", "art", "cutting",
}
# Служебные слова на краю: «robotics as a service» после снятия «service»
# кончается на «as a» — запрашивать такое ядро бессмысленно.
RUBRIC_FUNC = {"as", "a", "an", "the", "of", "for", "in", "on", "to", "with", "and",
               "or", "by", "from", "into", "over", "under", "at", "its", "their"}


def _plain_word(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def rubric_cores(name: str) -> list[str]:
    """Кандидаты в смысловое ядро названия-рубрики, от длинного к короткому.

    Ядро — всегда непрерывный кусок названия: его можно запросить у индекса
    как фразу. Сначала снимаем хвост из слов-рубрик (и служебные слова, что
    оказались на краю), потом — головные модификаторы:
        «grid resilience solutions»                 → ['grid resilience']
        «advanced energy storage solutions»         → ['advanced energy storage',
                                                       'energy storage']
        «ai driven smart grid optimization»         → ['ai driven smart grid', 'smart grid']
    Пустой список означает «правило неприменимо»: либо хвоста-рубрики нет
    («stablecoin settlement rails», «AI mineral exploration» — ни одного слова
    из RUBRIC_TAIL на конце), либо от названия остаётся меньше двух слов
    («SIEM platform» → «SIEM»), и такое ядро уже не отличить от общего слова.
    """
    words = re.findall(r"[A-Za-z0-9&/'.\-]+", _strip_parens(name))
    low = [_plain_word(w) for w in words]
    j, cut = len(words), False
    while j > 0:
        if low[j - 1] in RUBRIC_TAIL:
            j, cut = j - 1, True
        elif cut and low[j - 1] in RUBRIC_FUNC:
            j -= 1
        else:
            break
    if not cut or j < 2:
        return []
    out = [" ".join(words[:j])]
    i = 0
    while i < j and (low[i] in RUBRIC_HEAD or low[i] in RUBRIC_FUNC):
        i += 1
    if 2 <= j - i < j:
        out.append(" ".join(words[i:j]))
    return out


def _thousands(n: float) -> str:
    """Число с неразрывным пробелом между разрядами — для текста причины."""
    return f"{int(round(n)):,}".replace(",", "\u00a0")


def rubric_check(name: str, feats: dict, core: dict | None) -> str | None:
    """Причина исключения, если название — рубрика вокруг устоявшегося ядра.

    `core` — результат `rubric_core_stats`: ядро, его индексный след и
    максимум по фразовым рядам самого названия. Без него (источник молчит,
    офлайн-расчёт) правило молчит тоже: исключать кандидата по непроверенному
    предположению нельзя.
    """
    if not core or not core.get("core"):
        return None
    core_n = float(core.get("core_n") or 0.0)
    phrase = float(core.get("phrase_max") or 0.0)
    if core_n < RUBRIC_CORE_MIN or core_n < RUBRIC_RATIO * (phrase + 1.0):
        return None
    works = _ru_plural(int(round(core_n)), "работа", "работы", "работ")
    if phrase < 1.0:
        return (f"название не является устоявшимся термином: точной фразы нет ни в одном "
                f"индексе источников, а её ядро «{core['core']}» — {_thousands(core_n)} {works}")
    times = int(core_n // (phrase + 1.0))
    return (f"название не является устоявшимся термином: устоялось ядро «{core['core']}» "
            f"({_thousands(core_n)} {works}), а полная фраза встречается в {_thousands(times)} "
            f"{_ru_plural(times, 'раз', 'раза', 'раз')} реже — {_thousands(phrase)}")


def rubric_core_stats(sources: dict, names: list[str], feats_all: dict,
                      years: list[int], workers: int = 4) -> dict[str, dict]:
    """Индексный след ядра для названий с хвостом-рубрикой.

    Цена правила: один запрос к OpenAlex на вариант ядра (фразовый ряд по годам
    — это один вызов API, ответ ложится в дисковый кэш коннектора), и только
    для названий с хвостом-рубрикой. В прогоне по энергетике это 9 имён из 33
    и 14 запросов — секунды на фоне четырёх минут расчёта признаков.
    Замена названия на ядро стоила бы второй волны `extract_many` (≈60 с на
    прогон) и давала бы имена вроде «energy consumption», которых нет в
    документах как названий технологий, — поэтому кандидат именно исключается.

    Источник недоступен или отказал — имя в ответ не попадает, и правило по
    нему молчит: отказ источника не должен снимать кандидата.
    """
    src = sources.get("openalex")
    if src is None:
        return {}
    plan = {n: rubric_cores(n) for n in names}
    plan = {n: cs for n, cs in plan.items() if cs and feats_all.get(n)}
    if not plan:
        return {}

    def total(core: str) -> tuple[str, int]:
        try:
            return core, sum((src.year_counts(core, years) or {}).values())
        except Exception as e:                 # отказ источника — не приговор кандидату
            log.warning("индексный след ядра «%s»: %s", core, e)
            return core, -1

    uniq = sorted({c for cs in plan.values() for c in cs})
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(uniq)))) as ex:
        counts = dict(ex.map(total, uniq))
    out: dict[str, dict] = {}
    for n, cs in plan.items():
        best = max(cs, key=lambda c: counts.get(c, -1))
        if counts.get(best, -1) < 0:
            continue
        feats = feats_all[n]
        out[n] = {"core": best, "core_n": counts[best],
                  "phrase_max": round(max(math.expm1(float(feats.get(f"{k}_total", 0.0) or 0.0))
                                          for k in INDEX_SOURCES), 1)}
    return out


class EvidenceCache:
    """Дисковый кэш подтверждений: один JSON на кандидата, срок жизни сутки.

    Подтверждения стоят 6–10 сетевых запросов на кандидата (новости, arXiv,
    OpenAlex, EPO) — это половина времени живого демо. В пределах суток
    ответы источников по одному и тому же названию не меняются.
    """

    def __init__(self, ttl_hours: float = 24.0):
        self.dir: Path = DATA / "evidence_cache"
        self.ttl = ttl_hours * 3600

    def _path(self, key: str) -> Path:
        return self.dir / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:20] + ".json")

    def get(self, key: str) -> list[dict] | None:
        path = self._path(key)
        try:
            if time.time() - path.stat().st_mtime > self.ttl:
                return None
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, list) else None

    def set(self, key: str, value: list[dict]) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self._path(key).with_suffix(".tmp")
            tmp.write_text(json.dumps(value, ensure_ascii=False))
            tmp.replace(self._path(key))
        except OSError as e:
            log.warning("кэш подтверждений не записан: %s", e)


EVIDENCE_CACHE = EvidenceCache()


def harvest(sources: dict, terms: list[str], min_year: int, progress=None) -> list[SourceDoc]:
    """Параллельный сбор документов по всем терминам и источникам, без дублей."""
    jobs = [(k, t) for k in HARVEST if k in sources for t in terms]
    if "gnews" in sources:
        jobs += [("gnews", t + suf) for t in terms for suf in VENTURE_SUFFIXES]

    def one(job):
        key, term = job
        try:
            return sources[key].search(term, HARVEST[key])
        except Exception as e:
            log.warning("сбор %s «%s»: %s", key, term, e)
            return []

    seen: set[str] = set()
    out: list[SourceDoc] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for docs in ex.map(one, jobs):
            for d in docs:
                tk = _title_key(d)
                if d.url and d.url not in seen and tk not in seen and _recent(d, min_year) and not _junk(d):
                    seen.add(d.url)
                    seen.add(tk)
                    out.append(d)
    # Порядок HARVEST сохраняем: новости и стартапы — в начале списка для LLM.
    # Внутри источника сортируем по ссылке и названию: иначе порядок зависит
    # от того, какой поток раньше вернулся, пакеты для извлечения каждый раз
    # разные и один и тот же запрос даёт разный ТОП. Живому демо нужна
    # повторяемость, а кэш ответов LLM без стабильного порядка бесполезен.
    order = {k: i for i, k in enumerate(HARVEST)}
    out.sort(key=lambda d: (order.get(_source_key(d), 99), d.url, d.title))
    if progress:
        progress(f"собрано документов: {len(out)} из {len(jobs)} запросов к источникам")
    return out


def _source_key(doc: SourceDoc) -> str:
    name = doc.source_name.lower()
    if name.startswith("google news"):
        return "gnews"
    if name.startswith("techcrunch"):
        return "techcrunch"
    if name.startswith("openalex"):
        return "openalex"
    for k in ("arxiv", "github", "hugging", "y combinator", "epo"):
        if name.startswith(k):
            return {"hugging": "huggingface", "y combinator": "yc"}.get(k, k)
    return "news"


def search_evidence(sources: dict, name: str, limit: int = 4,
                    aliases: list[str] | None = None,
                    companies: list[str] | None = None) -> list[SourceDoc]:
    """Прямой поиск подтверждений по названию, синонимам и компаниям.

    Ищем не только по названию, но и по синонимам и по компаниям из документов —
    так делает аналитик: новость о раунде стартапа подтверждает технологию,
    даже если в заголовке её название не звучит.
    """
    # Пустой или односложный запрос вернул бы просто «самое свежее» из источника.
    terms = [q.strip() for q in [name] + (aliases or [])[:2] if len(q.strip()) >= 4]
    firms = [q.strip() for q in (companies or [])[:2] if len(q.strip()) >= 4]

    def one(job):
        key, q, is_firm = job
        try:
            return [(q, is_firm, d) for d in sources[key].search(q, limit)]
        except Exception as e:
            log.warning("подтверждения %s «%s»: %s", key, q, e)
            return []

    # Названия компаний ищем только в новостях и среди стартапов: в патентах
    # и статьях «Ramp» или «Scoop» — это пандус и совок, а не финтех.
    jobs = [(k, q, False) for k in EVIDENCE if k in sources for q in dict.fromkeys(terms)]
    jobs += [(k, q, True) for k in NEWSY if k in sources for q in dict.fromkeys(firms)]
    seen: set[str] = set()
    found: list[SourceDoc] = []
    with ThreadPoolExecutor(max_workers=min(len(jobs), 8) or 1) as ex:
        for triples in ex.map(one, jobs):
            for q, is_firm, d in triples:
                tk = _title_key(d)
                # Новость о компании засчитываем, только если в ней есть и слова
                # самой технологии: «Scoop» бывает и стартапом, и ложкой чили.
                ok = (_names_firm(d, q) and _mentions(d, name, loose=True)) if is_firm else _mentions(d, q)
                if d.url and d.url not in seen and tk not in seen and not _junk(d) and ok:
                    seen.add(d.url)
                    seen.add(tk)
                    found.append(d)
    # Надёжные и свежие — вперёд.
    found.sort(key=lambda d: (d.trust_level, -(int((d.published or "0000")[:4]) if d.published else 0)))
    return found


def evidence_for(sources: dict, name: str, base: list[SourceDoc], limit: int = 4,
                 aliases: list[str] | None = None, companies: list[str] | None = None,
                 use_cache: bool = True) -> list[SourceDoc]:
    """Документы-подтверждения кандидата: из общей выборки плюс прямой поиск.

    Результат прямого поиска кэшируется на сутки по ключу «название +
    синонимы + компании»: при повторе того же запроса подтверждения берутся
    с диска, а не из десяти сетевых вызовов. Документы-первоисточники (base)
    в кэш не попадают — они зависят от текущей выборки.
    """
    key = json.dumps([name, sorted((aliases or [])[:2]), sorted((companies or [])[:2]), limit],
                     ensure_ascii=False)
    found: list[SourceDoc] | None = None
    if use_cache:
        raw = EVIDENCE_CACHE.get(key)
        if raw is not None:
            try:
                found = [SourceDoc(**d) for d in raw]
            except TypeError:      # формат кэша поменялся — перезапросим
                found = None
    if found is None:
        found = search_evidence(sources, name, limit, aliases, companies)
        if use_cache:
            EVIDENCE_CACHE.set(key, [d.to_dict() for d in found])

    # Документы, из которых кандидат извлечён, идут первыми — это его
    # первоисточники; дубликаты найденного отсекаем уже здесь. Цитаты из
    # аналитических отчётов — не больше двух и после остальных: абзац отчёта
    # совпадает по общим словам почти с любым кандидатом направления, и без
    # ограничения отчёты вытесняют новости, код и патенты из восьми мест.
    #
    # Места под отчёты ЗАБРОНИРОВАНЫ, а не дописаны в хвост. Прежняя строка
    # `(out + reports[:2])[:8]` дописывала отчёты последними и тут же срезала
    # список до восьми: у кандидата с восемью новостями отчёт не доезжал
    # никогда. На трёх прогонах 18.09 это видно по числам — отчёты попали
    # только к тем позициям, у которых прочих подтверждений было меньше
    # восьми (в робототехнике — ни к одной), а поле карточки «оценки в
    # аналитических отчётах» осталось пустым у 20 позиций из 32.
    seen = {d.url for d in base} | {_title_key(d) for d in base}
    out = list(base)
    reports: list[SourceDoc] = []
    for d in found:
        tk = _title_key(d)
        if d.url and d.url not in seen and tk not in seen:
            seen.add(d.url)
            seen.add(tk)
            (reports if d.source_type == REPORT else out).append(d)
    keep_reports = reports[:MAX_REPORT_DOCS]
    return out[:EVIDENCE_LIMIT - len(keep_reports)] + keep_reports


def _names_firm(doc: SourceDoc, firm: str) -> bool:
    """Компания названа именно так (с учётом регистра) в названии или тексте."""
    return firm in doc.title or firm in doc.snippet


def _mentions(doc: SourceDoc, query: str, loose: bool = False) -> bool:
    """Документ действительно про запрос: в названии или аннотации есть его слова.

    Строгий режим: два значимых слова — оба, больше — не меньше двух третей.
    Мягкий (для новостей о компании): хотя бы одно значимое слово технологии.
    """
    text = (doc.title + " " + doc.snippet).lower()
    words = [w for w in re.findall(r"[a-zа-я0-9][a-zа-я0-9\-]+", query.lower())
             if len(w) >= 4 and w not in ("with", "based", "driven", "native", "using", "systems", "system")]
    if not words:
        return query.lower() in text
    hits = sum(1 for w in words if w[:6] in text)
    if loose:
        return hits >= 1
    need = len(words) if len(words) <= 2 else -(-2 * len(words) // 3)
    return hits >= need


# --------------------------------------------------------------------------
# Стадия и тренд: балл по методике организаторов = стадия (1–4) + тренд (1–3)
# --------------------------------------------------------------------------
# Правила откалиброваны на разметке организаторов (100 сигналов датасета,
# поля stage/trend/score) скриптом scripts/eval_scoring.py: семейство правил
# задано заранее по словесным основаниям организаторов (поля why, stage_raw,
# trend_raw), пороги выбраны вложенной кросс-валидацией 5×3 и проверены
# leave-one-area-out. Метрики до и после, риски —
# docs/agent-reports/2026-09-17-scoring-calibration.md.

# Новость о деньгах: раунд, оценка, инвесторы, поглощение.
FUNDING_RX = re.compile(
    r"\b(raises?|raised|raising|funding|funded|pre-seed|seed round|seed funding|series [a-f]|valuation|"
    r"investors?|investment|invests?|backed|venture|unicorn|ipo|acquires?|acquired|acquisition|"
    r"привл[её]к\w*|раунд\w*|инвестиц\w*|инвестор\w*|поглощ\w*)\b", re.I)
# Новость об опытной эксплуатации: пилот, испытания, PoC, песочница, контракт.
PILOT_RX = re.compile(
    r"\b(pilots?|piloting|trials?|proof[- ]of[- ]concept|poc|testbed|sandbox|prototypes?|demos?|"
    r"demonstrat\w+|beta|preview|early access|contracts?|partnership|partners? with|"
    r"пилот\w*|прототип\w*|испытан\w*|тестирова\w*|песочниц\w*|контракт\w*|партн[её]рств\w*)\b", re.I)
# Новость о внедрении: запуск продукта, клиенты, серийное производство, развёртывание.
DEPLOY_RX = re.compile(
    r"\b(launch(?:es|ed)?|unveil(?:s|ed)?|rolls? out|rollout|generally available|general availability|"
    r"now available|customers?|clients?|deploy(?:s|ed|ment|ments)?|in production|mass production|"
    r"commerciali[sz]\w*|commercially|ships|shipping|adopt(?:s|ed|ion)|"
    r"запуст\w*|запуск\w*|внедр\w*|клиент\w*|коммерческ\w*|серийн\w*)\b", re.I)

# Правило стадии — «балльная» лестница вокруг базовой стадии. Базовая стадия —
# то, что ставится, когда подтверждения ни о чём не говорят: у организаторов
# стадия распределена 8 / 30 / 23 / 39 % (концепция … внедрение), и отсутствие
# найденных документов — это провал поиска, а не «концепция». Поправки:
#   up_companies  — +1, если в выборке или в счётчике YC есть стартап;
#   up_market     — +1, если новостей о запуске/клиентах/раунде не меньше N;
#   down_patents  — −1, если есть патенты, а рыночных подтверждений нет;
#   down_papers   — −1, если публикаций не меньше N, а новостей нет;
#   concept       — 1, если подтверждают только публикации (нет ни новостей,
#                   ни кода, ни компаний, ни патентов).
# None / False — поправка выключена. Значения выбраны вложенной CV (см. отчёт);
# поправки, которые не пережили отбор, выключены.
STAGE_RULE = {"base": 3, "up_companies": False, "up_market": None, "down_patents": False,
              "down_papers": None, "concept": False}


def stage_signals(docs: list[SourceDoc], feats: dict) -> dict[str, int]:
    """Счётчики, из которых складывается стадия: что именно подтверждает технологию."""
    news = [d for d in docs if d.source_type in (NEWS, BLOG)]
    texts = [d.title + " " + d.snippet for d in news]
    funding = [bool(FUNDING_RX.search(t)) for t in texts]
    pilot = [bool(PILOT_RX.search(t)) for t in texts]
    deploy = [bool(DEPLOY_RX.search(t)) for t in texts]
    types = Counter(d.source_type for d in docs)
    return {
        "news": len(news),
        "funding": sum(funding),
        "pilot": sum(pilot),
        "deploy": sum(deploy),
        "deploy_or_funding": sum(1 for f, d in zip(funding, deploy) if f or d),
        "business": sum(1 for f, p, d in zip(funding, pilot, deploy) if f or p or d),
        "papers": len(unique_works([d for d in docs if d.source_type in (PUBLICATION, PREPRINT)])),
        "patents": types[PATENT],
        "code": types[CODE] + types[MODEL],
        "companies": types[COMPANY],
        # Те же сущности по счётчикам источников: они есть и у predict_stage1,
        # где подтверждения ищутся без выборки этапа 2 (стартапов и кода в них нет).
        "f_companies": int(feats.get("yc_total", 0.0) > 0),
        "f_code": int(feats.get("github_total", 0.0) > 0 or feats.get("huggingface_total", 0.0) > 0),
        "f_patents": int(feats.get("epo_total", 0.0) > 0),
    }


def stage_by_rule(sig: dict[str, int], rule: dict) -> int:
    """Базовая стадия плюс поправки по подтверждениям, в пределах 1–4."""
    companies = sig["companies"] + sig["f_companies"]
    patents = sig["patents"] + sig["f_patents"]
    practical = sig["news"] + sig["code"] + sig["f_code"] + companies + patents
    if rule["concept"] and sig["papers"] and not practical:
        return 1
    stage = rule["base"]
    if (rule["up_companies"] and companies) or (
            rule["up_market"] is not None and sig["deploy_or_funding"] >= rule["up_market"]):
        stage += 1
    if not sig["business"] and not companies:
        if rule["down_patents"] and patents:
            stage -= 1
        if rule["down_papers"] is not None and sig["papers"] >= rule["down_papers"] and not sig["news"]:
            stage -= 1
    return max(1, min(4, stage))


def estimate_stage(docs: list[SourceDoc], feats: dict) -> int:
    """Стадия по составу подтверждений: методика организаторов, формализованная.

    Базовая стадия и поправки — `STAGE_RULE`: стартапы и новости о запуске
    поднимают стадию, патенты и публикации без рынка — опускают, одни
    публикации дают «концепцию». Какие поправки включены, решила калибровка
    на разметке организаторов (scripts/eval_scoring.py).

    Сейчас включённых поправок нет: ни один признак подтверждений не
    воспроизвёл стадию организаторов на отложенных фолдах, и функция
    возвращает базовую стадию «пилот». Это не заглушка, а результат
    калибровки — подробности и условия, при которых поправки стоит включить,
    в docs/agent-reports/2026-09-17-scoring-calibration.md.
    """
    return stage_by_rule(stage_signals(docs, feats), STAGE_RULE)


# Источники тренда. «Рыночные» — где видно движение денег и разработчиков
# (GitHub, Hugging Face, TechCrunch, новости, стартапы YC), «научные» — arXiv
# и OpenAlex, «все» — оба набора.
TREND_SOURCES = {
    "market": ("github", "huggingface", "techcrunch", "news", "yc"),
    "science": ("arxiv", "openalex"),
    "all": ("github", "huggingface", "techcrunch", "news", "yc", "arxiv", "openalex"),
}
# Правило тренда по фразовым рядам: growth = ln((last2 + 1) / (prev2 + 1)) —
# последние 2 года против 2 предыдущих; 0,7 ≈ рост вдвое, 1,1 — втрое, 1,5 —
# в 4,5 раза, 2,0 — в 7,4 раза.
#   sources   — какие ряды смотреть;
#   min_last2 — минимальный объём за 2 года, чтобы рост не был шумом 0 → 1;
#   fast      — рост, с которого тренд «растёт быстро» (None — никогда);
#   n_fast    — в скольких источниках одновременно;
#   flat      — рост не выше этого во всех найденных рядах → «стабильный»
#               (None — не ставится: у организаторов он 1 случай из 100).
TREND_RULE = {"sources": "science", "min_last2": 0, "fast": 1.5, "n_fast": 2, "flat": None}


def trend_signals(feats: dict) -> dict[str, tuple[float, float]]:
    """Рост и объём за 2 года по каждому найденному ряду: {источник: (growth, last2)}."""
    out = {}
    for key in TREND_SOURCES["all"]:
        if feats.get(f"{key}_total", 0.0) > 0:
            out[key] = (float(feats.get(f"{key}_growth", 0.0)), math.expm1(float(feats.get(f"{key}_last2", 0.0))))
    return out


def trend_by_rule(sig: dict[str, tuple[float, float]], rule: dict) -> int:
    series = [sig[k] for k in TREND_SOURCES[rule["sources"]] if k in sig]
    if rule["fast"] is not None:
        fast = sum(1 for g, last2 in series if last2 >= rule["min_last2"] and g >= rule["fast"])
        if fast >= rule["n_fast"]:
            return 3
    if rule["flat"] is not None and series and all(g <= rule["flat"] for g, _ in series):
        return 1
    return 2


def estimate_trend(feats: dict) -> int:
    """Тренд по росту фразовых рядов за 2 года; по умолчанию «растёт».

    «Растёт быстро» — рост не меньше `fast` сразу в `n_fast` рядах из
    `sources`; «стабильный» — только если калибровка включила `flat`.
    """
    return trend_by_rule(trend_signals(feats), TREND_RULE)


def _fresh_papers(papers: list[SourceDoc], feats: dict, today: date) -> bool:
    """Научный вал ранней стадии, а не «тема одной статьи».

    Три условия сразу, и каждое закрывает свой способ обмануться:
      * не меньше FRESH_PAPER_MIN разных работ от FRESH_PAPER_MIN независимых
        издателей — иначе одна статья, выложенная на Zenodo пять раз на двух
        языках, читается как пять подтверждений;
      * все вышли за последние FRESH_PAPER_MONTHS месяцев;
      * точная фраза либо вообще не встречается в индексе публикаций, либо
        появилась там не раньше двух лет назад — иначе смягчение возвращает
        в выдачу зрелые темы вроде «facial biometrics in mfa», у которых
        свежи только результаты поиска, а сам термин науке известен шесть лет.
    """
    if len(papers) < FRESH_PAPER_MIN or len({publisher_of(d) for d in papers}) < FRESH_PAPER_MIN:
        return False
    oa_total = float(feats.get("openalex_total", 0.0) or 0.0)
    if oa_total > 0 and float(feats.get("openalex_first_age", 0.0) or 0.0) > 2:
        return False
    edge = today.toordinal() - int(FRESH_PAPER_MONTHS * 30.44)
    for d in papers:
        iso = (d.published or "")[:10]
        try:
            y, m, day = (int(x) for x in iso.split("-"))
            if date(y, m, day).toordinal() < edge:
                return False
        except ValueError:                     # дата неизвестна — свежесть не доказана
            return False
    return True


# Причины, по которым кандидат снят именно как зрелый. По ним работает
# наследование зрелости: потомок зрелого понятия не занимает место в ТОП.
MATURE_PREFIXES = ("зрелая технология", "массовый продукт", "тренд прошёл пик",
                   "массовая технология", "давно в науке")


def exclusion_reason(name: str, pred, feats: dict, docs: list[SourceDoc],
                     name_stats: dict | None = None, today: date | None = None,
                     core_stats: dict | None = None,
                     companies: list[str] | None = None) -> str | None:
    """Почему кандидат не слабый сигнал — формулировка для интерфейса.

    Правила до проверки вероятности модели — жёсткие: они снимают мусор,
    которому модель как раз даёт высокую вероятность (у заголовка одной
    статьи и у нишевого серийного продукта признаки одинаково разрежены).
    Жёсткими сделаны и три правила зрелости из четырёх: их пороги подобраны
    так, чтобы на разметке организаторов не снялось ни одного слабого
    сигнала (см. константы MATURE_*). Четвёртое, «по Википедии», осталось
    под воротами вероятности: на тех же данных любой его порог, снимающий
    хоть что-то из выдачи, снимает и сигналы организаторов — они считают
    слабым сигналом и swarm robotics со статьёй 2004 года.
    """
    solid = [d for d in docs if d.trust_level <= 2]
    if len(docs) < 2 or (not solid and len(docs) < 3):
        return "недостаточно подтверждений: нет двух независимых источников (соцсети и блоги не считаются)"
    # Абзац отчёта совпадает по общим словам направления; сигнал должен быть
    # виден и в первичных источниках — новостях, коде, статьях, патентах.
    if all(d.source_type == REPORT for d in docs):
        return "недостаточно подтверждений: только цитаты из аналитических отчётов, нет первичных источников"

    # 0а. Независимость подтверждений: страница самого вендора в разделе
    # продуктов — это его реклама. Нужен хотя бы один документ, написанный
    # не вендором: публикация, патент, отчёт или новость стороннего издания.
    vendor = [d for d in docs if vendor_own_page(d, companies)]
    if vendor and len(vendor) == len(docs):
        sites = ", ".join(dict.fromkeys(_domain_label(d.url) for d in vendor))
        return (f"подтверждение только со страниц самого вендора ({sites}): раздел продуктов или "
                f"решений на его же сайте — реклама, а не подтверждение; "
                f"нужен хотя бы один независимый документ")

    # 0б. Первичное подтверждение (ТЗ: агрегатор, блог и пресс-релиз не могут
    # быть единственным основанием). Восемь пересказов в ленте агрегатора плюс
    # репозиторий на полсотни звёзд — не основание. ТЗ даёт два выхода:
    # «подтверждены независимыми источниками ЛИБО сопровождаться отметкой
    # о пониженной доверенности». Исключаем только когда нет ни того, ни
    # другого: ни первичного документа, ни трёх независимых редакций.
    # Если редакции есть — позиция остаётся, но получает отметку и понижение
    # ранга (`rank_included`, «подтверждено только пересказами в агрегаторе»).
    if not primary_docs(docs):
        pubs = independent_publishers(docs)
        if pubs < AGGREGATOR_MIN_PUBS:
            repos = [d for d in docs if d.source_type in (CODE, MODEL)]
            tail = (" — любительский репозиторий первичным документом не считается"
                    if repos else "")
            return (f"нет первичного подтверждения: все {len(docs)} документов — пересказы "
                    f"в агрегаторе, блоги или пресс-релизы, ни одного уровня доверия 1–2 "
                    f"(публикация, препринт, патент, отчёт, профильное издание), и независимых "
                    f"редакций за ними {pubs} — меньше {AGGREGATOR_MIN_PUBS}{tail}")

    # 1. Название: имя технологии или кусок шапки одной статьи. Проверка
    # свободна от сети и от LLM и стоит раньше всех содержательных правил:
    # если имя не имя, обсуждать его зрелость бессмысленно.
    name_reason, _ = name_check(name, name_stats or {}, feats)
    if name_reason:
        return name_reason

    # 1б. Терминность названия: имя технологии или товарная рубрика вокруг
    # устоявшегося ядра («grid resilience solutions» вокруг «grid resilience»).
    # Стоит рядом с проверкой имени и до правил зрелости по той же причине:
    # у рубрики зрелость считать не от чего — признаки посчитаны по фразе,
    # которой в индексах нет.
    rubric_reason = rubric_check(name, feats, core_stats)
    if rubric_reason:
        return rubric_reason

    # 2. Академический мусор. Препринт и журнальная версия одной работы —
    # одна публикация; если вне науки кандидат не подтверждён ничем, это
    # тема статьи, а не сигнал рынка — исключаем при любой вероятности.
    # Исключение из исключения: две и больше свежих работ при высокой
    # вероятности — это ранняя стадия, а не «тема статьи»: сенсорные кожи
    # и тактильные скины год-полтора живут только в публикациях. Такой
    # кандидат остаётся в выдаче, но ранг ему понижает правило
    # «нет практических подтверждений» (см. run_query).
    papers_raw = [d for d in docs if d.source_type in (PUBLICATION, PREPRINT)]
    papers = unique_works(papers_raw)
    practical = [d for d in docs if d.source_type in PRACTICAL_KINDS]
    if papers and not practical:
        n = len(papers)
        early = (pred.probability >= FRESH_PAPER_PROB
                 and _fresh_papers(papers, feats, today or date.today()))
        if not early:
            merged = (f"; препринт и журнальная версия считаются одной работой "
                      f"({len(papers_raw)} документа → {n})") if len(papers_raw) > n else ""
            return (f"единичная научная работа: {n} {_ru_plural(n, 'публикация', 'публикации', 'публикаций')} "
                    f"и ни одного подтверждения вне науки — нет ни новостей, ни кода, "
                    f"ни компаний, ни патентов{merged}")

    if STANDARD_RX.search(name):
        return "стандарт или протокол, а не зарождающаяся технология"

    # 3. Зрелость. «Commercial robotic mowers» модель оценивает в 0,94:
    # узкое название редко встречается в счётчиках источников, признаки
    # выглядят «свежими». Рынок при этом сформирован — решаем по названию
    # и по паре «много новостей за год + давняя статья в Википедии».
    wiki_age = feats.get("wiki_age", 0)
    total_papers = feats.get("openalex_total", 0)
    # news_365d — логарифм числа новостей за год: 1,4 ≈ 3, 2,0 ≈ 6, 3,0 ≈ 19.
    news_year = feats.get("news_365d", 0.0)
    if mass_product_name(name):
        return ("массовый продукт: сформированный рынок серийных изделий, "
                "а не зарождающаяся технология")
    if news_year >= 2.0 and feats.get("wiki_exists_en") and wiki_age > 5:
        return (f"массовый продукт: сформированный рынок — статья в Википедии "
                f"{int(wiki_age)} лет, новостей за год около "
                f"{int(round(2.718281828 ** news_year - 1))}")

    # 4. Зрелость по счётчикам — независимо от вероятности модели. Пороги
    # проверены по отдельности на 100 сигналах организаторов (снимают 0)
    # и на 156 негативах (снимают 21, 6 и 21 соответственно).
    oa_older = feats.get("openalex_older_share", 0.0)
    oa_growth = feats.get("openalex_growth", 0.0)
    if (total_papers >= MATURE_OA_TOTAL and oa_older >= MATURE_OA_OLDER
            and oa_growth <= MATURE_OA_GROWTH):
        return (f"давно в науке и не растёт: публикаций около "
                f"{int(round(2.718281828 ** total_papers - 1))}, "
                f"{int(round(oa_older * 100))} % упоминаний старше четырёх лет, "
                f"рост за два года {oa_growth:+.1f}")
    if (feats.get("w_older_share", 0.0) >= MATURE_W_OLDER
            and feats.get("total_volume", 0.0) >= MATURE_W_VOLUME
            and feats.get("n_old", 0.0) >= MATURE_W_OLD_SRC):
        return (f"зрелая технология: {int(round(feats.get('w_older_share', 0.0) * 100))} % упоминаний "
                f"старше четырёх лет, {int(feats.get('n_old', 0))} источника знают её дольше шести лет")
    if (feats.get("breadth", 0.0) >= MATURE_BREADTH and total_papers >= MATURE_BREADTH_OA
            and oa_growth <= MATURE_BREADTH_GROWTH):
        return (f"массовая технология: найдена в {int(feats.get('breadth', 0))} источниках, "
                f"публикаций около {int(round(2.718281828 ** total_papers - 1))}, "
                f"рост за два года {oa_growth:+.1f}")

    # Явно зрелые (низкая вероятность) исключаем с причиной; пограничные
    # оставляем в выдаче с честной уверенностью — жюри видит вероятность.
    if pred.label == 1 or pred.probability >= LOW_CONFIDENCE:
        return None
    # Правило по Википедии остаётся здесь: у организаторов статья старше
    # шести лет есть у пяти слабых сигналов из ста (swarm robotics — 22 года,
    # photonic computing — 21), поэтому жёстким оно стоило бы 4 их сигналов.
    if wiki_age >= 6 and total_papers >= 6:
        return (f"зрелая технология: статья в Википедии {int(wiki_age)} лет, "
                f"публикаций около {int(round(2.718 ** total_papers))}")
    if oa_older >= 0.5 and oa_growth <= 0:
        return "тренд прошёл пик: больше половины упоминаний старше четырёх лет, роста нет"
    if news_year >= 2.0 and total_papers < 1.5 and feats.get("github_total", 0) < 1.5:
        return "хайп: много новостей, но нет ни публикаций, ни кода, ни патентов"
    # Называем фактор, который сильнее всего тянет к «зрелым» (отрицательный вклад).
    neg = [p for p in pred.predictors if p["contribution"] < 0]
    if neg:
        top = min(neg, key=lambda p: p["contribution"])
        return f"модель отнесла к зрелым: главный фактор — {top['ru']} ({top['value']})"
    return "модель отнесла к зрелым технологиям"


def rank_included(included: list[dict], name_stats: dict[str, dict]) -> None:
    """Ранг позиции и понижения к нему; проставляет `rank_score` и `rank_penalty`.

    Ранг — вероятность модели, балл по методике организаторов и разнообразие
    подтверждений (сколько типов источников подтверждают сигнал). Понижения
    отвечают на три претензии к прежней выдаче: имя из шапки одного документа,
    позиция без единого практического подтверждения и «бумажный» кандидат.
    """
    for r in included:
        kinds = {d["source_type"] for d in r["documents"]}
        r["evidence_kinds"] = len(kinds)
        r["rank_score"] = round(r["probability"] * 0.5 + r["score"] / 7 * 0.3 + min(len(kinds), 4) / 4 * 0.2, 4)
        notes: list[str] = []
        # Имя, вырезанное из шапки единственного документа (правило C проверки
        # названия): исключать рано — на полном пуле оно ещё может набрать
        # подтверждения, но и головы списка занимать не должно.
        if name_check(r["name_en"], name_stats.get(r["name_en"], {}), r.get("features") or {})[1]:
            r["rank_score"] = round(r["rank_score"] * NAME_SOLO_RANK, 4)
            notes.append("имя встречается только в шапке одного документа")
        # Требование банковского жюри: позиция ТОП не может опираться только на
        # научные статьи. Практическое подтверждение — новость, код, компания,
        # патент или модель; абзац аналитического отчёта им не считается: он
        # совпадает по общим словам почти с любым кандидатом направления.
        # На 406 строках прежних прогонов таких позиций 17, и это ровно те
        # имена, что вызывали вопросы у жюри («mqtt enabled iot architecture»,
        # «edge computing based mathematical model»).
        # Любительский репозиторий практическим подтверждением не считается:
        # именно он закрывал это требование у позиции «robot foundation models»,
        # у которой всё остальное было пересказом в ленте агрегатора.
        hands_on = [d for d in r["documents"]
                    if d["source_type"] in PRACTICAL_KINDS and d["source_type"] != REPORT
                    and not amateur_repo(d)]
        if not hands_on:
            r["rank_score"] = round(r["rank_score"] * NO_PRACTICE_RANK, 4)
            notes.append("нет практических подтверждений: только научные статьи и отчёты")
        # Отметка о пониженной доверенности — второй выход, который даёт ТЗ
        # источникам-агрегаторам. Позиция остаётся в выдаче (за ней независимые
        # редакции, иначе её снял бы `exclusion_reason`), но в голову списка
        # не идёт, и жюри читает причину прямо в выдаче.
        if not primary_docs(r["documents"]):
            r["rank_score"] = round(r["rank_score"] * NO_PRIMARY_RANK, 4)
            notes.append(f"пониженная доверенность: ни одного источника уровня 1–2, "
                         f"только пересказы в агрегаторе "
                         f"({independent_publishers(r['documents'])} независимых редакций)")
        # Понижение для «бумажных» кандидатов: чем больше доля публикаций
        # и препринтов среди подтверждений, тем ниже ранг. Академический вал
        # сам по себе не делает технологию слабым сигналом (см. §5
        # методологии); при доле 1,0 балл падает вдвое, при 0,5 — на четверть.
        papers = sum(1 for d in r["documents"] if d["source_type"] in (PUBLICATION, PREPRINT))
        share = papers / max(len(r["documents"]), 1)
        if share >= 0.5:
            r["paper_share"] = round(share, 2)
            notes.append("подтверждения преимущественно научные")
            r["rank_score"] = round(r["rank_score"] * (1.0 - PAPER_SHARE_PENALTY * share), 4)
        if notes:
            r["rank_penalty"] = "; ".join(notes)


def _add_penalty(row: dict, note: str) -> None:
    """Добавить понижение к уже проставленным, не затирая их."""
    row["rank_penalty"] = f"{row['rank_penalty']}; {note}" if row.get("rank_penalty") else note


def case_without_organization(case: str, docs: list[dict]) -> bool:
    """Кейс не называет организацию-исполнителя, а значит, кейсом не является.

    ТЗ требует в карточке пример применения: кто и что сделал. «Кто» — это
    компания, лаборатория или университет. Если единственная опора кейса —
    репозиторий или карточка модели, «исполнителем» становится ник владельца
    («Разработчик ushi86 запустил…», «Команда разработчиков Ryan-Blade
    реализовала…»): проверить такое утверждение нельзя и показывать жюри
    нечего. Ссылки нет вовсе — тот же случай: подтвердить исполнителя нечем.

    На трёх прогонах 18.09 правило срабатывает на четырёх кейсах из 32 —
    ровно на тех, где в тексте стоял логин GitHub.
    """
    if not (case or "").strip():
        return False
    refs = [int(m) for m in re.findall(r"\[(\d+)\]", case)]
    refs = [i for i in refs if 1 <= i <= len(docs)]
    if not refs:
        return True
    return all((docs[i - 1] or {}).get("source_type") in CASE_DOC_TYPES for i in refs)


def drop_nameless_cases(rows: list[dict]) -> int:
    """Очистить кейсы без организации-исполнителя и понизить их позиции.

    Карточки пишутся уже для выбранного ТОП, поэтому понижение применяется
    к `rank_score` после них, и ТОП пересортировывается: позиция без кейса
    не должна стоять выше позиции с проверяемым кейсом при прочих равных.
    Возвращает число очищенных кейсов.
    """
    n = 0
    for r in rows:
        card = r.get("card") or {}
        if not case_without_organization(card.get("case", ""), r.get("documents") or []):
            continue
        card["case"] = ""
        card.setdefault("card_warnings", [])
        card["card_warnings"].append(
            "кейс убран: исполнителем назван владелец репозитория, а не компания, "
            "лаборатория или университет")
        r["rank_score"] = round(float(r.get("rank_score", 0.0)) * NO_CASE_RANK, 4)
        _add_penalty(r, "кейс без организации-исполнителя")
        n += 1
    return n


def order_top(rows: list[dict]) -> None:
    """Окончательный порядок ТОП и номера мест — после всех понижений.

    Понижения, которые видны только по написанной карточке (кейс без
    организации-исполнителя), меняют ранг уже после `select_top`, поэтому
    список пересортировывается здесь. Три правила порядка:
    уточнения уже взятых понятий (`duplicate_of`) остаются в конце — их место
    определяет разнообразие выдачи, а не ранг; дальше по убыванию ранга;
    при равном ранге — по названию, чтобы тот же запрос давал тот же ТОП.
    """
    rows.sort(key=lambda r: (bool(r.get("duplicate_of")), -float(r.get("rank_score", 0.0)),
                             r["name_en"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i


def inherit_maturity(rows: list[dict], name_stats: dict[str, dict], area_words: set[str]) -> int:
    """Наследование зрелости: уточнение снятого зрелого понятия не идёт в ТОП.

    В одном ответе жюри видело «agricultural robotics — зрелая технология,
    статья в Википедии 19 лет» среди исключённых и «agricultural swarm
    robotics» в ТОП: одно и то же понятие по обе стороны решения. Если более
    короткое родительское имя снято в этом же прогоне как зрелое, потомок
    остаётся только с собственным основанием — его имя должно быть
    подтверждено двумя независимыми документами.

    Основание именно документное, а не «потомок моложе по счётчикам»:
    у организаторов уточнения зрелых понятий — настоящие слабые сигналы
    (deposit token, tokenized collateral, local currency stablecoin), и по
    признакам новизны они от «agricultural swarm robotics» не отличаются.
    Отличает их то, что о них пишут отдельно.
    Возвращает число снятых строк; причины проставляет на месте.
    """
    mature: list[tuple[set[str], str]] = []
    for r in rows:
        if r.get("exclusion_reason", "") and str(r["exclusion_reason"]).startswith(MATURE_PREFIXES):
            core = set(_core_words(r["name_en"], area_words))
            if core:
                mature.append((core, r["name_en"]))
    if not mature:
        return 0
    n = 0
    for r in rows:
        if r.get("exclusion_reason"):
            continue
        st = name_stats.get(r["name_en"], {})
        if st.get("doc_n", 0) >= NAME_DOC_N and st.get("doc_pub", 0) >= NAME_DOC_PUB:
            continue                              # своё основание есть — оставляем
        core = set(_core_words(r["name_en"], area_words))
        for parent_core, parent in mature:
            if parent_core < core and len(parent.split()) < len(r["name_en"].split()):
                r["exclusion_reason"] = (
                    f"уточнение зрелой технологии «{parent}», снятой в этом же ответе: "
                    f"отдельного подтверждения у названия нет — оно встречается "
                    f"меньше чем в двух независимых документах")
                n += 1
                break
    return n


def select_top(included: list[dict], top: int, area_words: set[str]) -> list[dict]:
    """ТОП без двойников одного понятия.

    Склейка `merge_similar` работает по именам кандидатов и до расчёта
    признаков; уточнения одного понятия она намеренно не трогает, иначе
    зонтичный термин съел бы настоящий сигнал. Но занимать в ТОП-15 три места
    одним концептом (swarm robotics — agricultural swarm robotics — robot
    swarms) тоже нельзя: для жюри это выглядит как отсутствие разнообразия.
    Поэтому уточнение, чьё ядро — надмножество уже взятой позиции, уходит в
    конец списка и попадает в ТОП только если мест не хватило.
    """
    chosen: list[tuple[set[str], str]] = []
    picked: list[dict] = []
    deferred: list[dict] = []
    for r in included:
        core = set(_core_words(r["name_en"], area_words))
        parent = next((n for c, n in chosen if c < core and len(core - c) <= 2), None) if core else None
        if parent is not None:
            r["duplicate_of"] = parent
            note = f"то же понятие, что «{parent}», только уже"
            r["rank_penalty"] = f"{r['rank_penalty']}; {note}" if r.get("rank_penalty") else note
            deferred.append(r)
            continue
        if core:                      # пустое ядро — надмножество любого, в сравнение не берём
            chosen.append((core, r["name_en"]))
        picked.append(r)
        if len(picked) >= top:
            break
    return (picked + deferred)[:top]


def facts_line(feats: dict) -> str:
    """Числовые факты для карточки — чтобы LLM опиралась на данные, а не на память."""
    parts = []
    for key, ru in (("github", "GitHub"), ("arxiv", "arXiv"), ("openalex", "публикации"), ("epo", "патенты EPO"),
                    ("techcrunch", "TechCrunch"), ("news", "новости RSS")):
        total = feats.get(f"{key}_total", 0)
        if total > 0:
            n = int(round(2.718281828 ** total - 1))
            parts.append(f"{ru}: около {n} за 8 лет, рост за 2 года {feats.get(f'{key}_growth', 0):+.1f}, "
                         f"первое упоминание {int(feats.get(f'{key}_first_age', 0))} лет назад")
    if feats.get("wiki_exists_en"):
        parts.append(f"статья в Википедии есть, возраст {int(feats.get('wiki_age', 0))} лет")
    else:
        parts.append("статьи в Википедии нет")
    return "; ".join(parts) or "числовых данных мало"


def run_query(text: str, llm: LLM, sources: dict, extractor: FeatureExtractor,
              model: Stage1Model, top: int = 15, end_year: int | None = None,
              progress=None, model_info: dict | None = None) -> dict:
    """Главная функция этапа 2. Возвращает словарь для API и интерфейса.

    model — классификатор кандидатов (для этапа 2 — data/model/stage2.joblib,
    обученный на коротких канонических английских терминах). model_info —
    его паспорт (ws.model.MODEL_CARDS): имя, файл, стиль терминов; попадает в
    stats["classifier"] и строкой в model_log, чтобы было видно, какая модель
    классифицировала кандидатов.
    """
    t0 = time.time()
    end_year = end_year or date.today().year
    say = progress or (lambda m: None)

    timings: dict[str, float] = {}
    say("Разбираю запрос")
    q = llm.parse_query(text)
    timings["разбор запроса"] = round(time.time() - t0, 1)
    terms = [q.get("topic_en", "")] + list(q.get("terms_en", []))
    terms = [t for t in dict.fromkeys(t for t in terms if t)]
    say(f"Область: {q['area']}; термины: {', '.join(terms)}")

    say("Собираю свежие документы из источников")
    # Окно состояния источников: что молчало или отвечало через раз именно
    # в этом прогоне. В /api/health счётчики копятся с запуска контейнера —
    # для отчёта о запросе нужна разница за прогон.
    sources_window = health.Window()
    docs = harvest(sources, terms, end_year - 1, say)
    timings["сбор документов"] = round(time.time() - t0 - sum(timings.values()), 1)
    if not docs:
        return {"query": text, "parsed": q, "trends": [], "excluded": [], "stats": {"documents": 0},
                "error": "источники не вернули документов"}

    say(f"Извлекаю названия технологий из {len(docs)} документов")
    llm_docs = [{"title": d.title, "snippet": d.snippet, "source_type": d.source_type} for d in docs]
    cands = llm.extract_technologies(q.get("topic_ru") or text, llm_docs)
    # Двойники одного понятия из разных пакетов извлечения склеиваем сразу:
    # слова направления и обёртки в имени не считаются.
    area_words_early = set(re.findall(r"[a-z0-9]+", (q.get("topic_en", "") + " " + q.get("area", "") + " " + text).lower()))
    before = len(cands)
    cands = merge_similar(cands, area_words_early)
    merged_by_name = before - len(cands)
    if merged_by_name:
        say(f"Склеено двойников: {merged_by_name}")
    # Вторая склейка — по общим документам: одна новостная история выходит из
    # извлечения под разными именами («agentic payments» и «know your agent»),
    # и в ТОП-15 они занимают два места вместо одного. Делаем это здесь, до
    # потолка кандидатов и до расчёта признаков: освободившееся место достаётся
    # следующему кандидату, а не пропадает.
    before = len(cands)
    cands = merge_by_docs(cands)
    merged_by_docs = before - len(cands)
    if merged_by_docs:
        say(f"Склеено по общим документам: {merged_by_docs}")
    noise: list[dict] = []

    # Первый фильтр — бесплатный: имя кандидата должно встречаться в тех
    # документах, из которых оно якобы извлечено. Извлечение изредка сочиняет
    # красивый термин («tokenized storytelling»), которого нет ни в одном
    # документе; такой кандидат — не сигнал, а фантазия модели. Правило
    # мягкое (_mentions loose): достаточно одного значимого слова имени или
    # синонима. Делаем это до классификатора, чтобы не тратить на выдумки токены.
    backed: list[dict] = []
    for c in cands:
        own = [docs[i] for i in c["docs"] if 0 <= i < len(docs)]
        variants = [c["name_en"]] + [str(a) for a in (c.get("aliases") or [])]
        variants = [v for v in variants if len(v.strip()) >= 3]
        if own and any(_mentions(d, v, loose=True) for d in own for v in variants):
            backed.append(c)
        else:
            noise.append({"name_en": c["name_en"], "name_ru": c.get("name_ru") or c["name_en"],
                          "probability": 0.0, "score": 0,
                          "exclusion_reason": "название не подтверждено текстом документов"})
    if len(backed) < len(cands):
        say(f"Без подтверждения названия в документах: {len(cands) - len(backed)}")
    cands = backed

    # Второй фильтр — «технология или нет»: извлечение иногда пропускает
    # области («generative AI», «embedded finance») и общие понятия; они
    # уходят в исключённые с причиной «шум», не тратя лимиты на признаки.
    # Классификатору передаём описание направления (русское название и
    # список поисковых терминов) — без него категория «не_по_направлению»
    # почти не срабатывает и в «индустриальный ИИ» попадают боевые дроны.
    clf = Classifier(model=llm.model)
    if clf.available and cands:
        cats = clf.classify(q.get("topic_en") or text, [c["name_en"] for c in cands],
                            DATA / "classify_cache.json",
                            topic_ru=q.get("topic_ru") or text, search_terms=terms)
        # Слова направления — только из тега и самого запроса, не из всех поисковых
        # терминов: иначе «open banking» или «biometric authentication» становятся
        # «пустыми» именами, а зрелые они или нет — решает модель, не фильтр.
        area_words = set(re.findall(r"[a-z0-9]+", (q.get("topic_en", "") + " " + q.get("area", "") + " " + text).lower()))
        topic_words = set(re.findall(r"[a-z0-9]+", (q.get("topic_en", "") or "").lower()))
        kept = []
        for c in cands:
            cat = cats.get(c["name_en"], "")
            # Вердикт «не по направлению» снимаем, если в имени стоит слово
            # самого направления: «humanoid robots» в запросе о робототехнике.
            if cat == OFFTOPIC and belongs_to_topic(c["name_en"], topic_words):
                cat = TECH
            if cat == OFFTOPIC:
                reason = "не относится к запрошенному направлению"
            elif cat and cat != TECH:
                reason = f"шум: не технология, а {cat.replace('_', ' ')}"
            elif is_generic_name(c["name_en"], area_words):
                reason = "шум: общее понятие без конкретной технологии (только слова-обёртки)"
            else:
                kept.append(c)
                continue
            noise.append({"name_en": c["name_en"], "name_ru": c.get("name_ru") or c["name_en"],
                          "probability": 0.0, "score": 0, "exclusion_reason": reason})
        cands = kept
        llm.calls.append(CallLog(step="фильтр «технология или нет»", model=llm.model_name,
                                 tokens_in=clf.tokens, tokens_out=0, latency_ms=0))

    timings["извлечение и фильтр"] = round(time.time() - t0 - sum(timings.values()), 1)

    # Сначала кандидаты с наибольшей поддержкой в документах: их подтверждения
    # уже на руках, а признаки по каждому стоят десятки секунд лимитов API.
    # При равной поддержке — по алфавиту: сортировка обязана быть
    # воспроизводимой, иначе на границе MAX_CANDIDATES состав ТОП «плавает».
    cands.sort(key=lambda c: (-len(c["docs"]), c["name_en"]))
    if len(cands) > MAX_CANDIDATES:
        say(f"Кандидатов: {len(cands)}, в расчёт берём {MAX_CANDIDATES} с наибольшей поддержкой")
        cands = cands[:MAX_CANDIDATES]
    else:
        say(f"Кандидатов: {len(cands)}")

    say("Собираю подтверждения и считаю признаки")
    names = [c["name_en"] for c in cands]
    def ev(c):
        base = [docs[i] for i in c["docs"] if 0 <= i < len(docs)]
        return c["name_en"], evidence_for(sources, c["name_en"], base,
                                          aliases=c.get("aliases"), companies=c.get("companies"))

    # Признаки и подтверждения — независимые сетевые задачи; считаем их
    # одновременно, а не друг за другом.
    evidence: dict[str, list[SourceDoc]] = {}
    with ThreadPoolExecutor(max_workers=1) as bg:
        def all_evidence():
            with ThreadPoolExecutor(max_workers=4) as pool:
                return dict(pool.map(ev, cands))

        ev_future = bg.submit(all_evidence)
        # Шесть потоков вместо четырёх: лимиты держат сами коннекторы
        # (GitHub — общий замок на 30 запросов/мин с токеном), а на тёплом
        # кэше потоки почти не ходят в сеть.
        feats_all = extractor.extract_many(names, workers=6, progress=say)
        evidence = ev_future.result()

    timings["признаки и подтверждения"] = round(time.time() - t0 - sum(timings.values()), 1)

    # Проверка названия идёт по ВСЕМУ пулу собранных документов, а не по восьми
    # подтверждениям кандидата: вопрос «устоявшееся ли это имя» решается
    # выборкой целиком. Пул разбирается на токены один раз.
    index = pool_index(docs)
    name_stats = {c["name_en"]: name_evidence(c["name_en"], index=index) for c in cands}

    # Терминность названия: у имён с хвостом-рубрикой спрашиваем индекс, не
    # устоялось ли вместо полной фразы её ядро. Один запрос к OpenAlex на
    # вариант ядра и только для таких имён — секунды на фоне расчёта признаков.
    say("Проверяю терминность названий")
    core_stats = rubric_core_stats(sources, names, feats_all, extractor.years)
    timings["терминность названий"] = round(time.time() - t0 - sum(timings.values()), 1)

    rows = []
    t_clf = time.time()
    n_signal = 0
    today = date.today()
    for c in cands:
        name = c["name_en"]
        feats = feats_all.get(name, {})
        pred = model.predict(feats)
        n_signal += pred.label
        ed = evidence.get(name, [])
        stats_name = name_stats.get(name, {})
        reason = exclusion_reason(name, pred, feats, ed, name_stats=stats_name, today=today,
                                  core_stats=core_stats.get(name),
                                  companies=c.get("companies"))
        stage = estimate_stage(ed, feats)
        trend = estimate_trend(feats)
        rows.append({
            "name_en": name, "name_ru": c.get("name_ru") or name,
            "probability": round(pred.probability, 3),
            "predictors": pred.predictors[:6],
            "stage": stage, "stage_ru": STAGE_RU[stage],
            "trend": trend, "trend_ru": TREND_RU[trend],
            "score": stage + trend,
            "exclusion_reason": reason,
            "documents": [d.to_dict() for d in ed],
            "features": feats,
            # Сколько подтверждений первичные (доверие 1–2, не агрегатор и не
            # любительский репозиторий) — число, по которому жюри видит, на чём
            # позиция стоит; правило «нет первичного подтверждения» смотрит туда же.
            "primary_sources": len(primary_docs(ed)),
            "name_evidence": {"documents": stats_name.get("doc_n", 0),
                              "publishers": stats_name.get("doc_pub", 0)},
        })

    inherited = inherit_maturity(rows, name_stats, area_words_early)
    if inherited:
        say(f"Снято как уточнения зрелых технологий: {inherited}")

    info = dict(model_info or {})
    classifier = {
        "name": info.get("name") or "логистическая регрессия (модель не указана)",
        "file": info.get("file", ""),
        "variant": info.get("variant", ""),
        "terms_style": info.get("terms_style", ""),
        "threshold": round(float(model.threshold), 4),
        "fallback": bool(info.get("fallback")),
        "scored": len(rows),
        "labelled_signal": n_signal,
    }
    # Классификатор — не LLM, токенов у него нет; строка в логе нужна, чтобы
    # раскрыть, какая модель и с каким порогом решала судьбу кандидатов.
    llm.calls.append(CallLog(step="классификатор «слабый сигнал»", model=classifier["name"][:64],
                             tokens_in=0, tokens_out=0,
                             latency_ms=int((time.time() - t_clf) * 1000)))

    included = [r for r in rows if not r["exclusion_reason"]]
    excluded = [r for r in rows if r["exclusion_reason"]] + noise
    # Ранг: вероятность модели, балл по методике и разнообразие подтверждений
    # (сколько типов источников подтверждают сигнал — новости, код, патенты…).
    rank_included(included, name_stats)
    # При равном ранге — по названию: тот же запрос обязан давать тот же ТОП.
    included.sort(key=lambda r: (-r["rank_score"], r["name_en"]))
    top_rows = select_top(included, top, area_words_early)
    if len(top_rows) < top:
        # ТЗ требует ТОП-15. Если позиций меньше, узкое место — не правила
        # ранга, а поток кандидатов: сколько имён извлечено и сколько снято
        # с причиной. Говорим это вслух, чтобы на демо было видно, где чинить.
        say(f"Позиций в ТОП {len(top_rows)} из {top}: кандидатов дошло до признаков "
            f"{len(cands)}, снято с причиной {len(rows) - len(included)}, "
            f"отсеяно до признаков {len(noise)}")

    say(f"Пишу карточки для {len(top_rows)} сигналов")
    def card(r):
        try:
            # Стадию и тренд отдаём в промпт как данность: объяснение в карточке
            # не должно противоречить вердикту методики.
            return r["name_en"], llm.write_card(r["name_en"], r["name_ru"], r["documents"],
                                                facts_line(r["features"]),
                                                r["stage_ru"], r["trend_ru"], r["trend"])
        except Exception as e:
            log.warning("карточка «%s»: %s", r["name_en"], e)
            return r["name_en"], {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        cards = dict(ex.map(card, top_rows))
    for r in top_rows:
        c = cards.get(r["name_en"]) or {}
        r["card"] = {k: c.get(k, "") for k in ("description", "advantage", "case", "explanation",
                                               "reports_assessment")}
        # Что система сама считает неподтверждённым в тексте карточки: пусть это
        # видит и жюри, а не только лог.
        r["card"]["card_warnings"] = list(c.get("card_warnings") or [])
        r["report_sources"] = sum(1 for d in r["documents"] if d.get("source_type") == REPORT)
        for d, s in zip(r["documents"], c.get("sources_ru") or []):
            d["summary_ru"] = s
            d["auto_translated"] = d.get("language") != "ru"

    # Кейс без организации-исполнителя чистим уже по написанной карточке и
    # понижаем позицию: ранг обязан отражать то, что в карточке осталось.
    nameless = drop_nameless_cases(top_rows)
    if nameless:
        say(f"Кейсов без организации-исполнителя: {nameless}")
    order_top(top_rows)

    timings["карточки"] = round(time.time() - t0 - sum(timings.values()), 1)
    stats = {
        "timings": timings,
        "documents": len(docs),
        "sources_used": sorted({d.source_name.split(" · ")[0] for d in docs}),
        "candidates": len(cands) + len(noise),
        "included": len(included),
        "excluded": len(excluded),
        # Склейки: сколько мест в ТОП освободили двойники по имени и одна
        # история, вышедшая из извлечения под разными именами.
        "merged_by_name": merged_by_name,
        "merged_by_docs": merged_by_docs,
        # Сколько позиций реально набралось против запрошенных: если меньше,
        # дело не в правилах ранга, а в том, сколько кандидатов дожило до
        # признаков, — это видно рядом в `candidates` и `excluded`.
        "top": len(top_rows),
        "top_requested": top,
        # Кто из источников молчал или отвечал через раз именно в этом прогоне:
        # жюри должно видеть, что выдача собрана при отказе части источников.
        "источники": sources_window.snapshot(),
        "confident_75": sum(1 for r in included if r["probability"] >= 0.75),
        "seconds": round(time.time() - t0, 1),
        "classifier": classifier,
    }
    model_log = [{"step": c.step, "model": c.model, "tokens_in": c.tokens_in,
                  "tokens_out": c.tokens_out, "latency_ms": c.latency_ms} for c in llm.calls]
    # Если источник молчал или отвечал через раз, это должно быть видно в ответе,
    # а не только в логе: выдача, собранная при отказе части источников, честно
    # помечается.
    warn = sources_window.warnings()
    if warn:
        stats["предупреждения_источников"] = warn
    say("готово")
    return {
        "query": text, "parsed": q, "model": llm.model_name, "model_log": model_log,
        "stats": stats, "trends": top_rows,
        "excluded": [{k: r[k] for k in ("name_en", "name_ru", "probability", "exclusion_reason", "score")}
                     for r in excluded],
        "feature_names_ru": FEATURE_RU,
    }
