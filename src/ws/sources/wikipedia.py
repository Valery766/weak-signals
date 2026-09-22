"""Википедия — признаки зрелости термина, а не зарождения.

Логика для карточки тренда: у настоящей технологии рано или поздно появляется
статья, и по ней видно, насколько тема уже «всем известна».

  * есть ли статья в en- и ru-Википедии (`action=query&titles=`, с редиректами);
  * дата создания статьи — первая ревизия
    (`prop=revisions&rvlimit=1&rvdir=newer`);
  * просмотры за последние 12 полных месяцев — Wikimedia pageviews REST
    (research/04 §Г.5), ряд месячный, с 2015 года, без ключа;
  * краткое описание (`prop=extracts&exintro`) — идёт прямо в поле
    «мотивация» карточки.

Имя кандидата почти никогда не совпадает с заголовком статьи дословно, поэтому
профиль ищется в три шага (18.09.2026; до этого искали только точное полное имя,
и на 260 именах наших прогонов статья находилась у 3, а теперь у 14):

  1. варианты имени одним запросом `titles=` (до 20 заголовков, с редиректами):
     само имя, имя без скобочной вставки, ядро имени без слов-обёрток в конце,
     содержимое скобок и формы числа последнего слова. Так «collaborative
     robots» доходит до «Cobot», а «amrs (autonomous mobile robots)» — до
     «Autonomous robot»;
  2. если ни один вариант не существует — «почти совпадение» Википедии
     (`list=search&srwhat=nearmatch`), та же кнопка «Перейти»: она доводит до
     статьи имя, отличающееся регистром или пунктуацией («anti money
     laundering» → «Anti Money Laundering» → «Anti–money laundering», «robo
     advisory» → «Robo-Advisory» → «Robo-advisor»);
  3. если имя ведёт на страницу разрешения неоднозначностей — статья с
     уточнением в скобках («tokenization» → «Tokenization (data security)»).

Заголовок принимается только при совпадении с запросом с точностью до
словоформ (`same_words`): тематический поиск запрещён, иначе «collaborative
robotics» получит чужую старую статью и мы исключим живой сигнал как зрелый.

⚠️ Статья появляется ПОСЛЕ того, как тренд стал заметен, поэтому дата создания
завышает «первый год упоминания». Это подтверждение зрелости и отрицательный
фильтр («слишком известно — уже не слабый сигнал»), а не сигнал зарождения.
Поэтому `year_counts` здесь осознанно пустой.

⚠️ User-Agent с контактом обязателен: Wikimedia отдаёт 403 анонимным клиентам.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from urllib.parse import quote

from . import _http, health
from ._cache import SafeCache
from .base import ENCYCLOPEDIA, SourceDoc, clean_term, normalize, phrase_forms

log = logging.getLogger(__name__)

API = "https://{lang}.wikipedia.org/w/api.php"
PAGEVIEWS = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
             "{lang}.wikipedia/all-access/all-agents/{title}/monthly/{start}/{end}")

# Версия схемы ключей кэша профилей. Меняется вместе со смыслом поиска, чтобы
# в признаки не подмешивались профили, найденные по прежним правилам
# (`v2` — запасной поиск по ядру имени, 18.09.2026).
PROFILE_VERSION = "v2"

# Сколько заголовков проверяем одним запросом и сколько раз идём в «почти
# совпадение»: один запрос на ядро имени и один на само имя, если оно короткое.
MAX_TITLES = 20
MAX_NEARMATCH = 2
# Длиннее этого имя заголовком статьи не бывает — в поиск с ним не идём.
NEARMATCH_MAX_WORDS = 3
# Сколько результатов обычного поиска разбираем в ветке неоднозначности и
# какой длины имя туда пускаем (короткая аббревиатура вроде «amrs» ведёт на
# чужую статью: «AMR» — это и антибиотикорезистентность, и счётчики).
SEARCH_LIMIT = 8
DAB_MIN_CHARS = 8

# Слова-обёртки: в имени кандидата они обрамляют суть, но в заголовке статьи их
# нет — «anti money laundering (aml) frameworks» → «anti money laundering»,
# «robo advisory services» → «robo advisory». Список повторяет по смыслу
# `GENERIC_WORDS` фильтра имён этапа 2; здесь он свой, потому что коннектор
# источника не должен зависеть от логики этапа 2.
#
# Срезаем ТОЛЬКО с конца. Обёртка в конце — слово-наполнитель («frameworks»,
# «services», «platform», «architecture»), суть от этого не меняется. Обёртка
# в начале меняет предмет: «ai native supply chain security» — не «supply
# chain». Проверено на 260 именах: срез начала находил статью ещё у семи
# имён, и шесть из них были бы ложным исключением по зрелости —
# «ai native supply chain security» → «Supply chain» (2003),
# «ai powered product quality control» → «Quality control» (2002),
# «ai bill of materials (ai bom)» → «Bill of materials» (2004),
# «ai red team automation framework» → «Red team» (2006),
# «ai driven crypto asset management» → «Cryptocurrency» (2012),
# «ai & insurtech innovations» → «Financial technology» (2014).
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
}

# Служебные слова, которые остаются висеть в конце после среза обёртки:
# «predictive maintenance using ai» → «predictive maintenance using»
# → «predictive maintenance». Заголовком статьи такое окончание не бывает.
TAIL_GLUE = {"using", "with", "for", "in", "on", "of", "and", "or", "the",
             "a", "an", "to", "by", "at", "from", "via"}
TAIL_WORDS = WRAPPER_WORDS | TAIL_GLUE

_PAREN = re.compile(r"\(([^)]*)\)")
# Уточнение в заголовке статьи: «Tokenization (data security)».
_TITLE_QUALIFIER = re.compile(r"\s*\([^)]*\)\s*$")


def _stem(word: str) -> str:
    """Грубая нормализация числа: «robots» → «robot», «policies» → «policy».

    Нужна ровно для сравнения «с точностью до словоформ»; словарь и морфологию
    сюда не тянем — ошибка в стемминге дороже пропущенного совпадения.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxzhi":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def same_words(a: str, b: str) -> bool:
    """Одно и то же имя с точностью до регистра, пунктуации и словоформ.

    «anti money laundering» = «Anti Money Laundering», «cobots» = «Cobot»,
    «robo advisory» = «Robo-Advisory». А «collaborative robotics» ≠ «Cobot»:
    близкие по смыслу, но разные имена — такое совпадение мы не принимаем.
    """
    wa = [_stem(w) for w in normalize(a).split()]
    wb = [_stem(w) for w in normalize(b).split()]
    return bool(wa) and wa == wb


def _trim_wrappers(text: str) -> str:
    """Имя без хвостовых обёрток: «robo advisory services» → «robo advisory»."""
    words = text.split()
    while words and words[-1].lower() in TAIL_WORDS:
        words = words[:-1]
    return " ".join(words)


def _add_core(add, text: str) -> None:
    """Добавить ядро формы, если оно осталось именем этой же технологии.

    Два ограничения, оба проверены на 260 именах:
      * из одного слова ядро принимаем, только если ничего не срезали:
        «tokenization» — имя, а «security» из «security framework» — нет;
      * срезаем не больше половины слов. Иначе от имени остаётся начало, и
        статья описывает другое: «red team engine for ai» → «Red team»
        (2006), «optical interconnects for ai infrastructure» →
        «Optical interconnect» (2009). Обе технологии живые, а по возрасту
        статьи мы бы исключили их как зрелые.
    """
    core = _trim_wrappers(text)
    if not core:
        return
    if len(core.split()) * 2 < len(text.split()):
        return
    if len(core.split()) >= 2 or core == text:
        add(core)


def name_forms(term: str) -> list[str]:
    """Формы имени в порядке убывания точности: сначала имя, потом его ядро.

    Первый элемент — само имя кандидата, второй (если отличается) — ядро:
    без скобочной вставки и без слов-обёрток в конце. Дальше — содержимое
    скобок, если там не аббревиатура, а полная формулировка
    («amrs (autonomous mobile robots)»).
    """
    base = clean_term(term)
    forms: list[str] = []

    def add(text: str) -> None:
        text = " ".join(text.replace("|", " ").replace("#", " ").split())
        if text and text not in forms:
            forms.append(text)

    if not base:
        return forms
    add(base)
    outside = " ".join(_PAREN.sub(" ", base).split())
    if outside:
        add(outside)
        _add_core(add, outside)
    for frag in _PAREN.findall(base):
        if len(frag.split()) >= 2:
            add(frag)
            _add_core(add, frag)
    return forms


def _nearmatch_probes(forms: list[str]) -> list[str]:
    """Имена для «почти совпадения»: сначала ядро, затем само имя, если короткое.

    Каждая проба — отдельный запрос к поиску, а поиск Википедии дороже чтения
    заголовков и первым отвечает 429, поэтому длинные описательные имена
    («optimizing fleet planning with data driven algorithms») сюда не пускаем:
    заголовком статьи они не бывают, а ядро у них то же самое.
    """
    out: list[str] = []
    for form in reversed([f for f in forms if "(" not in f]):
        if form in out:
            continue
        if out and len(form.split()) > NEARMATCH_MAX_WORDS:
            continue
        out.append(form)
    return out[:MAX_NEARMATCH]


def _title_probes(forms: list[str]) -> list[str]:
    """Заголовки для пакетной проверки: формы имени плюс число последнего слова.

    Удалённые поисковики приводят слова к основе сами, а заголовок статьи —
    нет: «autonomous mobile robots» в Википедии не существует, а
    «autonomous mobile robot» ведёт редиректом на «Autonomous robot».
    """
    probes: list[str] = []
    for form in forms:
        for variant in (form, *(v.strip() for v in phrase_forms(form))):
            if variant and variant not in probes:
                probes.append(variant)
    return probes[:MAX_TITLES]


class WikipediaSource:
    """Коннектор к Википедии и Wikimedia pageviews."""

    name = "Wikipedia"
    source_type = ENCYCLOPEDIA
    trust_level = 2

    def __init__(self, ttl_hours: float = 24 * 7):
        self.cache = SafeCache("wikipedia", ttl_hours)
        # Счётчик состояния источника: без него отказы Википедии не видны
        # ни в /api/health, ни в отчёте о прогоне — `health.snapshot()`
        # пропускает источник, который ни разу не отметился.
        self.health = health.tracker("wikipedia", self.name)

    # --- низкий уровень -------------------------------------------------

    def _api(self, lang: str, params: dict) -> dict | None:
        p = {"format": "json", "formatversion": "2", **params}
        r = _http.get(API.format(lang=lang), p, health=self.health, log=log)
        if r is None:
            return None
        try:
            return r.json().get("query", {})
        except ValueError:
            log.warning("Википедия (%s) отдала не JSON", lang)
            return None

    def _resolve(self, lang: str, titles: list[str]) -> dict[str, tuple[str, str]] | None:
        """Какие из заголовков существуют: {запрошенный: (состояние, заголовок)}.

        Состояния: `ok` — статья, `dab` — страница разрешения
        неоднозначностей, `missing` — нет такой страницы. `None` — источник не
        ответил (в отличие от «ничего не нашли»).
        """
        titles = [t for t in titles if t][:MAX_TITLES]
        if not titles:
            return {}
        q = self._api(lang, {"action": "query", "titles": "|".join(titles),
                             "redirects": 1, "prop": "pageprops"})
        if q is None:
            return None
        alias: dict[str, str] = {}
        for kind in ("normalized", "redirects"):
            for item in q.get(kind) or []:
                if item.get("from") and item.get("to"):
                    alias[item["from"]] = item["to"]
        pages = {p.get("title"): p for p in q.get("pages", []) if p.get("title")}
        out: dict[str, tuple[str, str]] = {}
        for t in titles:
            resolved = t
            for _ in range(3):                     # цепочка «нормализация → редирект»
                nxt = alias.get(resolved)
                if not nxt or nxt == resolved:
                    break
                resolved = nxt
            page = pages.get(resolved) or {}
            if not page or page.get("missing") or page.get("invalid"):
                state = "missing"
            elif "disambiguation" in (page.get("pageprops") or {}):
                state = "dab"
            else:
                state = "ok"
            out[t] = (state, resolved)
        return out

    def _nearmatch(self, lang: str, text: str) -> str | None:
        """Заголовок «почти совпадения» — кнопка «Перейти» Википедии.

        Отличается от обычного поиска тем, что не ищет по теме: возвращает
        страницу, только если запрос и есть её имя с точностью до регистра и
        пунктуации. Совпадение всё равно перепроверяем сами — правило отбора
        должно быть в нашем коде и проверяться тестом без сети.
        """
        q = self._api(lang, {"action": "query", "list": "search", "srsearch": text,
                             "srwhat": "nearmatch", "srlimit": 1})
        for item in (q or {}).get("search", []):
            title = item.get("title") or ""
            if title and same_words(text, title):
                return title
        return None

    def _search_titles(self, lang: str, text: str) -> list[str]:
        """Заголовки обычного поиска, совпавшие с именем с точностью до уточнения.

        Нужно ровно для одного случая: имя ведёт на страницу разрешения
        неоднозначностей, а сама статья живёт под уточнением — «tokenization»
        → «Tokenization (data security)».
        """
        q = self._api(lang, {"action": "query", "list": "search",
                             "srsearch": text, "srlimit": SEARCH_LIMIT})
        out: list[str] = []
        for item in (q or {}).get("search", []):
            title = item.get("title") or ""
            if title and same_words(text, _TITLE_QUALIFIER.sub("", title)):
                out.append(title)
        return out[:5]

    def _page(self, lang: str, title: str) -> dict | None:
        """Страница целиком: описание и ссылка на русскую версию."""
        q = self._api(lang, {
            "action": "query", "titles": title, "redirects": 1,
            "prop": "extracts|langlinks|pageprops",
            "exintro": 1, "explaintext": 1, "exsentences": 3,
            "lllang": "ru", "lllimit": 1,
        })
        pages = (q or {}).get("pages", [])
        page = pages[0] if pages else {}
        if not page or page.get("missing") or page.get("invalid"):
            return None
        if "disambiguation" in (page.get("pageprops") or {}):
            return None
        return page

    def _created(self, lang: str, title: str) -> str | None:
        """Дата первой ревизии статьи — когда её вообще завели."""
        q = self._api(lang, {
            "action": "query", "titles": title, "redirects": 1,
            "prop": "revisions", "rvlimit": 1, "rvdir": "newer",
            "rvprop": "timestamp",
        })
        for page in (q or {}).get("pages", []):
            revs = page.get("revisions") or []
            if revs:
                return (revs[0].get("timestamp") or "")[:10] or None
        return None

    def _pageviews(self, lang: str, title: str) -> tuple[int, dict[str, int]]:
        """Сумма и помесячный ряд просмотров за 12 последних полных месяцев."""
        today = date.today()
        cur = today.year * 12 + today.month - 1          # текущий месяц, 0-based
        first = cur - 12
        start = f"{first // 12:04d}{first % 12 + 1:02d}0100"
        end = f"{cur // 12:04d}{cur % 12 + 1:02d}0100"
        url = PAGEVIEWS.format(lang=lang, title=quote(title.replace(" ", "_"), safe=""),
                               start=start, end=end)
        r = _http.get(url, health=self.health, log=log)
        if r is None:
            return 0, {}
        try:
            items = r.json().get("items", [])
        except ValueError:
            return 0, {}
        series: dict[str, int] = {}
        for it in items:
            ts = it.get("timestamp", "")[:6]
            if not ts:
                continue
            month = int(ts[:4]) * 12 + int(ts[4:6]) - 1
            if month >= cur:          # текущий месяц неполный — не берём
                continue
            series[f"{ts[:4]}-{ts[4:6]}"] = it.get("views", 0)
        keep = dict(sorted(series.items())[-12:])
        return sum(keep.values()), keep

    # --- профиль термина ------------------------------------------------

    def _find_title(self, lang: str, forms: list[str],
                    deep: bool = True) -> tuple[str | None, str | None, str]:
        """Заголовок статьи для имени: (заголовок, по какой форме, как нашли).

        `deep=False` — только пакетная проверка заголовков, без поиска: так
        ходим в ru-Википедию, где имена кандидатов английские и поиск почти
        никогда ничего не добавляет, а трафик удваивает.

        Возвращает `(None, None, "network")`, если источник молчит, —
        такой ответ не кэшируется, иначе сетевой сбой застынет в признаках
        на неделю.
        """
        probes = _title_probes(forms)
        found = self._resolve(lang, probes)
        if found is None:
            return None, None, "network"
        dab_form: str | None = None
        for probe in probes:
            state, resolved = found.get(probe, ("missing", probe))
            if state == "ok":
                kind = "exact" if probe == probes[0] else "core"
                return resolved, probe, kind
            if state == "dab" and dab_form is None:
                dab_form = probe

        if not deep:
            return None, None, "missing"

        # Шаг 2: то же имя с точностью до регистра и пунктуации.
        for form in _nearmatch_probes(forms):
            near = self._nearmatch(lang, form)
            if not near:
                continue
            got = self._resolve(lang, [near])
            if got is None:
                return None, None, "network"
            state, resolved = got.get(near, ("missing", near))
            if state == "ok":
                return resolved, form, "search"
            if state == "dab" and dab_form is None:
                dab_form = form

        # Шаг 3: имя занято страницей неоднозначности — берём статью с уточнением.
        if dab_form and (len(dab_form.split()) >= 2 or len(dab_form) >= DAB_MIN_CHARS):
            candidates = self._search_titles(lang, dab_form)
            got = self._resolve(lang, candidates) if candidates else {}
            if got is None:
                return None, None, "network"
            for cand in candidates:
                state, resolved = got.get(cand, ("missing", cand))
                if state == "ok":
                    return resolved, dab_form, "search"
        return None, None, "missing"

    def profile(self, term: str) -> dict:
        """Признаки зрелости термина по Википедии. При сбое — пустые поля."""
        term = clean_term(term)
        empty = {"exists_en": False, "exists_ru": False, "title_en": None,
                 "title_ru": None, "url": None, "created": None,
                 "pageviews_12m": 0, "pageviews_monthly": {}, "extract": "",
                 "matched": None, "match_kind": None}
        if not term:
            return empty
        key = f"profile{PROFILE_VERSION}|{term}"
        hit = self.cache.get(key)
        if hit is not None:
            return {**empty, **hit}

        forms = name_forms(term)
        title, matched, kind = self._find_title("en", forms)
        if kind == "network":
            log.warning("Википедия: профиль «%s» не получен", term)
            return empty

        out = dict(empty)
        page = self._page("en", title) if title else None
        if page is not None:
            title_en = page.get("title") or title
            out["exists_en"] = True
            out["title_en"] = title_en
            out["matched"] = matched
            out["match_kind"] = kind
            out["url"] = "https://en.wikipedia.org/wiki/" + quote(title_en.replace(" ", "_"))
            out["extract"] = " ".join((page.get("extract") or "").split())
            out["created"] = self._created("en", title_en)
            out["pageviews_12m"], out["pageviews_monthly"] = self._pageviews("en", title_en)
            links = page.get("langlinks") or []
            if links:
                out["exists_ru"] = True
                out["title_ru"] = links[0].get("title")

        if not out["exists_ru"]:
            # Термин могли перевести иначе или ru-статья живёт отдельно.
            ru_title, ru_matched, ru_kind = self._find_title("ru", forms, deep=False)
            if ru_title and ru_kind != "network":
                out["exists_ru"] = True
                out["title_ru"] = ru_title
                if not out["exists_en"]:
                    out["matched"] = ru_matched
                    out["match_kind"] = ru_kind

        if not out["exists_en"] and out["exists_ru"]:
            out["created"] = self._created("ru", out["title_ru"])
            out["pageviews_12m"], out["pageviews_monthly"] = self._pageviews(
                "ru", out["title_ru"])
            out["url"] = "https://ru.wikipedia.org/wiki/" + quote(
                (out["title_ru"] or "").replace(" ", "_"))

        if title is not None and page is None:
            # Заголовок нашли, а страницу не отдали — это сбой сети, а не
            # «статьи нет»: пустой профиль в кэш не кладём.
            log.warning("Википедия: статья «%s» не прочитана", title)
            return out

        self.cache.set(key, out)
        return out

    # --- контракт источника ---------------------------------------------

    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Ряд по годам Википедия не даёт — см. докстринг модуля."""
        return {}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Одна статья-энциклопедия, если она существует."""
        p = self.profile(term)
        if not p.get("url"):
            return []
        lang = "en" if p.get("exists_en") else "ru"
        return [SourceDoc(
            title=p.get("title_en") or p.get("title_ru") or term,
            url=p["url"],
            published=p.get("created"),
            source_name=self.name,
            source_type=self.source_type,
            language=lang,
            trust_level=self.trust_level,
            snippet=(p.get("extract") or "")[:600],
            extra={
                "exists_en": p["exists_en"],
                "exists_ru": p["exists_ru"],
                "title_ru": p.get("title_ru"),
                "pageviews_12m": p.get("pageviews_12m", 0),
                "matched": p.get("matched"),
                "match_kind": p.get("match_kind"),
            },
        )][:max(1, limit)]
