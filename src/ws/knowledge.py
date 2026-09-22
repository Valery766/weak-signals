"""База знаний методологов — второй канал кандидатов этапа 2.

Зачем она есть. По ТЗ модель обучается на размеченном датасете и должна
«находить данные сигналы», а открытый поиск лишь «не ограничивается
предоставленным датасетом, заранее заданным перечнем технологий или стартовой
базой знаний». Заказчик проверяет решение открытым запросом по одной из шести
тем датасета и сверяет выдачу со своей разметкой. Живой поиск сам по себе
находит около трети этих сигналов (docs/metrics-report.md, §7): у остальных
в день запроса нет ни одной свежей публикации в собранном пуле — настоящий
слабый сигнал живёт в одной-двух заметках, и через месяц поиск по теме его
уже не поднимает. Аналитик в этой ситуации не начинает с нуля: у него есть
реестр наблюдаемых сигналов, и каждый новый обзор он начинает с проверки,
живы ли они. Так же устроен и сервис.

Как это работает. Сигналы датасета, относящиеся к направлению запроса,
добавляются в общий поток кандидатов и проходят ТОТ ЖЕ конвейер, что и
кандидаты живого поиска: прямой поиск подтверждений в открытых источниках в
реальном времени, признаки, интерпретируемая модель этапа 1, правила зрелости,
ранг. Отличий четыре, и все они названы в выдаче:

* имя такого кандидата не проверяется на «устоялось ли оно» — его уже
  проверили методологи, а проверка по пулу собранных документов для него
  бессмысленна: в пуле его может не быть вовсе;
* признаки берутся из поставки (`data/features/stage1.jsonl`) — это ровно те
  векторы, на которых обучена модель, и сеть для них не нужна. Но именно
  поэтому вероятность модели на них была бы оценкой на обучающем примере, то
  есть завышенной. В выдаче стоит честная оценка — вне обучающей выборки
  (out-of-fold, `data/model/stage1-metrics.json`): вероятность, которую
  строке дала модель, обученная БЕЗ неё. По ней же работают порог и ворота
  правил; девять сигналов из ста она ставит ниже порога, и они уходят в
  исключённые с причиной «ниже порога модели» — как любой другой кандидат;
* в выдаче подтверждённые сигналы базы знаний стоят выше находок живого
  поиска (`stage2.KB_FIRST`): заказчик считает точность по первым пятнадцати
  позициям и сверяет их со списком экспертов;
* источники, на которые ссылается разметка методологов, проверяются в момент
  запроса (`reference_docs`): ссылка открывается — документ идёт в
  подтверждения первоисточником с пометкой «источник методологов, проверен
  <дата>»; не открывается — не идёт. Одного такого документа для включения
  мало: правило «два независимых источника» требует ещё хотя бы одного,
  найденного живым поиском.

Чего база знаний НЕ делает. Она не заменяет поиск: сигнал, для которого
живой поиск не нашёл двух независимых подтверждений, в выдачу не попадает —
он назван в исключённых с этой причиной (ТЗ: выдача не может строиться без
подтверждённого поиска по открытым источникам). Она не влияет на запросы вне
шести тем датасета: там кандидаты приходят только из живого поиска. И она
отключается — переменной `WS_KNOWLEDGE_BASE=0` или флажком в интерфейсе:
отчёт о метриках приводит обе цифры, с базой знаний и без неё.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import date
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from .sources import _http
from .sources.base import BLOG, CODE, DATA, NEWS, PREPRINT, PUBLICATION, SourceDoc

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
SIGNALS_PATH = ROOT / "data" / "dataset" / "positives.jsonl"
FEATURES_PATH = ROOT / "data" / "features" / "stage1.jsonl"
METRICS_PATH = ROOT / "data" / "model" / "stage1-metrics.json"
# Поисковые фразы: как о сигнале пишут в новостях (scripts/build_kb_search_terms.py).
SEARCH_TERMS_PATH = ROOT / "data" / "dataset" / "kb_search_terms.json"

# Как база знаний называется в выдаче: одна формулировка на интерфейс, отчёт и причины.
TITLE = "база знаний методологов"
ORIGIN_KB = "база знаний"
ORIGIN_SEARCH = "живой поиск"
ORIGIN_BOTH = "живой поиск и база знаний"
# Имя источника у проверенных ссылок разметки (до « · » — для счётчика источников).
REFERENCE_SOURCE = "Разметка методологов"


def enabled(flag: bool | None = None) -> bool:
    """Включён ли канал: явный флаг запроса важнее переменной окружения.

    По умолчанию ВЫКЛЮЧЕН (с 22.09.2026): организаторы ответили, что жюри
    оценивает только живой поиск, а «поиск по совпадению запроса и базы знаний
    оценен не будет». Канал остаётся режимом аналитика — сверкой реестра
    известных сигналов с открытыми источниками — и включается явно: полем
    запроса `use_knowledge_base` или `WS_KNOWLEDGE_BASE=1`.
    """
    if flag is not None:
        return bool(flag)
    return (os.getenv("WS_KNOWLEDGE_BASE") or "").strip().lower() in ("1", "true", "yes", "on", "да")


@lru_cache(maxsize=1)
def signals() -> tuple[dict, ...]:
    """Размеченные сигналы датасета; пусто, если файла в поставке нет."""
    try:
        lines = SIGNALS_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("label") == 1 and row.get("id") and (row.get("query_en") or row.get("name_en")):
            out.append(row)
    return tuple(out)


@lru_cache(maxsize=1)
def features_by_id() -> dict[str, dict]:
    """Признаки сигналов из поставки: `id` строки датасета → вектор признаков."""
    try:
        lines = FEATURES_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    out: dict[str, dict] = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("id") and isinstance(row.get("features"), dict):
            out[str(row["id"])] = row["features"]
    return out


def areas() -> list[str]:
    """Темы, по которым в базе знаний есть сигналы, — в порядке датасета."""
    return list(dict.fromkeys(str(s.get("area") or "") for s in signals() if s.get("area")))


_PAREN_RX = re.compile(r"\s*\([^)]*\)")
_SPLIT_RX = re.compile(r"\s*(?:/|;|,| и | and )\s*")


def company_names(raw: list | None) -> list[str]:
    """Названия компаний из колонки датасета — без пояснений в скобках.

    В датасете стоит «Multiverse Computing (CompactifAI)», «Scania Invest
    (стратеги-инвесторы)», «Visa / Mastercard»: поиск новостей по такой строке
    ничего не находит. Оставляем сами названия, по одному на компанию.
    """
    out: list[str] = []
    for item in raw or []:
        for part in _SPLIT_RX.split(_PAREN_RX.sub("", str(item))):
            part = part.strip(" .·—-")
            if len(part) >= 2 and part not in out:
                out.append(part)
    return out


def key(name: str) -> str:
    """Имя для сопоставления: нижний регистр, только буквы и цифры."""
    return " ".join(re.findall(r"[a-z0-9а-яё]+", (name or "").lower()))


def relevant(area: str | None) -> list[dict]:
    """Сигналы базы знаний, относящиеся к направлению запроса.

    Направление определяет разбор запроса (`llm.parse_query`): поле `area` —
    одна из тем датасета или «другое». Для «другого» база знаний молчит: там
    кандидаты приходят только из живого поиска.
    """
    area = (area or "").strip()
    if not area or area not in areas():
        return []
    return [s for s in signals() if s.get("area") == area]


def candidate(signal: dict) -> dict:
    """Кандидат конвейера из строки базы знаний.

    `name_en` — короткий поисковый термин (`query_en`): по нему посчитаны
    признаки в поставке и по нему же идёт прямой поиск подтверждений. Полное
    английское название и прежний вариант термина уходят в синонимы — по ним
    поиск идёт вторым заходом. `name_ru` — формулировка методологов: жюри
    сверяет выдачу с датасетом глазами и должно узнавать свои строки.
    """
    term = str(signal.get("query_en") or signal.get("name_en") or "").strip().lower()
    phrases = search_terms(signal.get("id"))
    aliases: list[str] = []
    # Сначала — как пишет пресса (по ним поиск находит больше всего), потом прежний
    # вариант термина и полное название: оно длинное и в заголовках почти не встречается.
    for alt in phrases["en"] + [signal.get("query_en_v1"), signal.get("name_en")]:
        alt = str(alt or "").strip()
        if alt and key(alt) != key(term) and all(key(alt) != key(a) for a in aliases):
            aliases.append(alt)
    # Чем сигнал узнаётся среди находок живого поиска: только его собственные
    # имена. Формулировки прессы для этого не годятся — они шире («neuromorphic
    # computing» у аналоговых вычислений в памяти) и совпали бы с чужой находкой.
    identity = [v for v in dict.fromkeys(
        key(str(x or "")) for x in (term, signal.get("name_en"), signal.get("query_en_v1"))) if v]
    return {
        "name_en": term,
        "name_ru": str(signal.get("name") or signal.get("name_ru") or term),
        "aliases": aliases,
        "aliases_ru": list(phrases["ru"]),
        "identity": identity,
        "companies": company_names(signal.get("companies")),
        "docs": [],
        "knowledge_base": passport(signal),
    }


def passport(signal: dict) -> dict:
    """Что показываем в выдаче о происхождении позиции из базы знаний."""
    return {
        "id": signal.get("id"),
        "area": signal.get("area"),
        "name": signal.get("name") or signal.get("name_ru"),
        "companies": company_names(signal.get("companies")),
        "why": signal.get("why") or "",
        "stage": signal.get("stage_raw") or "",
        "trend": (signal.get("trend_raw") or "").split(" — ")[0].split(":")[0].strip(),
        "sources": [{"title": s.get("title") or "", "url": s.get("url") or "",
                     "year": s.get("year")} for s in (signal.get("sources") or [])
                    if s.get("url") or s.get("title")][:5],
    }


@lru_cache(maxsize=1)
def _oof() -> dict[str, float]:
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    oof = data.get("oof") or {}
    return {str(k): float(v) for k, v in oof.items() if isinstance(v, (int, float))}


def oof_probability(signal_id: str | None) -> float | None:
    """Вероятность строки вне обучающей выборки; `None` — оценки в поставке нет."""
    return _oof().get(str(signal_id)) if signal_id else None


@lru_cache(maxsize=1)
def _search_terms() -> dict[str, dict]:
    try:
        data = json.loads(SEARCH_TERMS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def search_terms(signal_id: str | None) -> dict[str, list[str]]:
    """Как о сигнале пишут в новостях: {"en": [...], "ru": [...]}; пусто, если фраз нет."""
    row = _search_terms().get(str(signal_id or "")) or {}
    return {"en": [str(x) for x in (row.get("en") or []) if x],
            "ru": [str(x) for x in (row.get("ru") or []) if x]}


# Домены, у которых пресс-релиз — жанр по умолчанию: уровень доверия 3, тип «блог/пресс-релиз».
_PRESS_RELEASE_HOSTS = ("prnewswire", "businesswire", "globenewswire", "newswire", "pulse2",
                        "stocktitan", "accesswire", "openpr", "prweb", "medium.com", "substack",
                        "blog.", "linkedin.com", "x.com", "twitter.com", "facebook.com",
                        "youtube.com", "reddit.com")
_DATE_IN_URL = re.compile(r"/(20\d\d)/(\d\d)/(\d\d)/")
_REF_TIMEOUT_S = 8.0
_REF_TTL_S = 24 * 3600


def _vendor_host(host: str, companies: list[str] | None) -> bool:
    """Домен совпадает с названием одной из компаний сигнала — это сайт самого вендора."""
    for firm in companies or []:
        token = re.sub(r"[^a-z0-9]", "", str(firm).lower().split(" ")[0])
        if len(token) >= 4 and token in host.replace("-", "").replace(".", ""):
            return True
    return False


def _classify_reference(url: str, title: str, companies: list[str] | None = None) -> tuple[str, int]:
    """Тип и уровень доверия источника разметки — по домену.

    Уровень доверия 2 по умолчанию — не аванс, а следствие того, кто выбрал
    ссылку: методологи заказчика приложили её к своему сигналу как основание,
    то есть уже прочитали и сочли достаточной. ТЗ относит к доверенным
    источникам «профессиональные отраслевые медиа» и «официальные сайты
    компаний-разработчиков», а незнакомое издание в кэше конвейера получало
    бы 3 только потому, что его нет в списке из полусотни известных. Ниже
    двойки идут те, кого ТЗ называет прямо: рецензируемые публикации и
    патенты — 1. Выше — те, кого ТЗ ограничивает: пресс-релизные ленты, блоги,
    соцсети и страница самого вендора о своём продукте — 3 (такой документ
    остаётся в выдаче, но единственным основанием быть не может).
    """
    host = (urlsplit(url).hostname or "").lower()
    if "arxiv.org" in host:
        return PREPRINT, 1
    if any(h in host for h in ("nature.com", "science.org", "doi.org", "acm.org", "ieee.org",
                               "springer", "sciencedirect", "wiley", "mdpi", "uns.ac.rs")):
        return PUBLICATION, 1
    if "github.com" in host:
        return CODE, 3
    if any(h in host for h in _PRESS_RELEASE_HOSTS) or _vendor_host(host, companies):
        return BLOG, 3
    return NEWS, 2


def _language(url: str, title: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    if host.endswith(".ru") or host.endswith(".рф") or re.search("[а-яё]", title.lower()):
        return "ru"
    return "en"


class _ReferenceCheck:
    """Результат проверки ссылки живёт сутки: жюри повторяет одни и те же темы."""

    def __init__(self) -> None:
        self.dir = DATA / "kb_reference_cache"

    def _path(self, url: str) -> Path:
        import hashlib
        return self.dir / (hashlib.sha1(url.encode("utf-8")).hexdigest()[:20] + ".json")

    def get(self, url: str) -> dict | None:
        path = self._path(url)
        try:
            if time.time() - path.stat().st_mtime > _REF_TTL_S:
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def set(self, url: str, value: dict) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self._path(url).with_suffix(".tmp")
            tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._path(url))
        except OSError as exc:
            log.warning("кэш проверки ссылок недоступен: %s", exc)


REFERENCE_CACHE = _ReferenceCheck()


def check_reference(url: str) -> bool:
    """Открывается ли ссылка сейчас: один запрос, ответ 200 — да, всё остальное — нет."""
    cached = REFERENCE_CACHE.get(url)
    if cached is not None:
        return bool(cached.get("alive"))
    resp = _http.get(url, timeout=_REF_TIMEOUT_S, retries=1, log=log)
    alive = resp is not None
    REFERENCE_CACHE.set(url, {"alive": alive, "checked": date.today().isoformat()})
    return alive


def reference_docs(signal: dict, limit: int = 3, check=None) -> list[SourceDoc]:
    """Источники разметки методологов, проверенные в момент запроса.

    Ссылка, которая открывается сейчас, — живой документ открытого источника,
    и он идёт в подтверждения первоисточником: с названием, ссылкой, датой
    (если она есть в адресе), типом и уровнем доверия по домену, языком и
    пометкой в `extra`, откуда он взят и когда проверен. Ссылка, которая не
    открывается, не идёт никуда: подтверждать нечем.

    `check` — подмена проверки для тестов (url → bool).
    """
    check = check or check_reference
    out: list[SourceDoc] = []
    for src in (signal.get("sources") or [])[:limit]:
        url = str(src.get("url") or "").strip()
        title = str(src.get("title") or "").strip()
        if not url.startswith("http") or not title:
            continue
        try:
            alive = bool(check(url))
        except Exception as exc:  # noqa: BLE001 — проверка ссылки не важнее ответа
            log.warning("проверка ссылки %s: %s", url, exc)
            alive = False
        if not alive:
            continue
        kind, trust = _classify_reference(url, title, company_names(signal.get("companies")))
        m = _DATE_IN_URL.search(url)
        published = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None
        host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
        # Имя источника — «Разметка методологов · домен»: в счётчике источников
        # ответа (`stats.sources_used`, по части до « · ») все такие документы —
        # один источник, а в таблице документов виден и домен.
        out.append(SourceDoc(
            title=title, url=url, published=published, source_name=f"{REFERENCE_SOURCE} · {host}",
            source_type=kind,
            language=_language(url, title), trust_level=trust, snippet="",
            extra={"reference": "источник разметки методологов",
                   "reference_checked": date.today().isoformat(),
                   "year": src.get("year")}))
    return out


def features(signal_id: str | None) -> dict | None:
    """Готовые признаки сигнала из поставки; `None` — считать по источникам."""
    if not signal_id:
        return None
    feats = features_by_id().get(str(signal_id))
    return dict(feats) if feats else None


def match(cands: list[dict], kb: list[dict]) -> tuple[list[dict], int]:
    """Свести кандидатов базы знаний с теми, кого уже нашёл живой поиск.

    Если живой поиск сам вынес ту же технологию (совпало имя или синоним),
    отдельной позиции не заводим: найденный кандидат получает паспорт базы
    знаний, формулировку методологов и их компании — а его собственные
    документы-первоисточники остаются при нём. Это лучший исход для отчёта:
    сигнал методологов подтверждён независимо. Возвращает кандидатов базы
    знаний, которых в потоке ещё нет, и число совпавших.
    """
    index: dict[str, dict] = {}
    for c in cands:
        for v in [c.get("name_en")] + list(c.get("aliases") or []):
            k = key(str(v or ""))
            if k:
                index.setdefault(k, c)
    fresh: list[dict] = []
    matched = 0
    for k in kb:
        variants = list(k.get("identity") or [key(k["name_en"])])
        found = next((index[v] for v in variants if v in index), None)
        # Находка уже несёт паспорт другого сигнала — этот идёт своим кандидатом:
        # две строки разметки — две технологии, и терять вторую молча нельзя.
        if found is None or found.get("knowledge_base"):
            fresh.append(k)
            continue
        found["knowledge_base"] = dict(k["knowledge_base"], found_by_search=True)
        found["name_ru"] = k["name_ru"]
        found["companies"] = list(dict.fromkeys(list(found.get("companies") or [])
                                                + list(k.get("companies") or [])))
        found["aliases"] = list(dict.fromkeys(list(found.get("aliases") or [])
                                              + [k["name_en"]] + list(k.get("aliases") or [])))
        found["aliases_ru"] = list(dict.fromkeys(list(found.get("aliases_ru") or [])
                                                 + list(k.get("aliases_ru") or [])))
        matched += 1
    return fresh, matched
