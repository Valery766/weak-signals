"""TechCrunch через WordPress REST — единственный из проверенных СМИ,
который отдаёт архивный ряд по годам без ключа.

Проверено из этой сети 15.09.2026:
    GET https://techcrunch.com/wp-json/wp/v2/posts?search=...&after=...&per_page=1
    -> HTTP 200, заголовок `X-WP-Total` = число статей, попавших под фильтр.

Фразового режима у WP REST нет — проверено 17.09.2026 на «agentic payments»
за 2019 год: `search=agentic payments`, `search="agentic payments"`,
`search_semantics=exact`, `sentence=1`, `exact=1`, `search_columns=post_title`
дают один и тот же `X-WP-Total` = 51. Поиск идёт по И со стеммингом
(«agentic» → 284 статьи за 2019, «payments» → 985, вместе → 51, а
«zzzqq payments» → 0), то есть 51 статья 2019 года — это «agents» и
«payments» по отдельности.

Поэтому ряд считается так: по каждому году забираем сами статьи (страницами
по 100, поля id/date/title/excerpt) и фильтруем фразу локально по заголовку и
лиду. Если статей с мешком слов не больше 300 — просмотрены все, счёт точный;
если больше, счёт масштабируется по доле фразовых попаданий в просмотренных.
Замер по «agentic payments»: 2019 — 51 статья по словам и 0 по фразе,
2026 — 47 и 1.
"""

from __future__ import annotations

import html
import logging
import threading

from . import health, ratelimit
from .base import (NEWS, SERIES_VERSION, DiskCache, SourceDoc, clean_term,
                   has_phrase, phrase_forms)
from .http import cache_set, request

log = logging.getLogger("ws.sources.techcrunch")

API = "https://techcrunch.com/wp-json/wp/v2/posts"

# Сколько страниц по 100 статей просматриваем в одном году, прежде чем
# перейти к оценке по доле. Триста статей в год хватает: даже у самых
# «прессуемых» терминов («open banking» — 678 статей за 2022 год по
# мешку слов) фразовых попаданий единицы.
MAX_PAGES = 3

# Сколько статей одного окна мы готовы просмотреть целиком, чтобы разложить
# фразу по годам локально. Ровно `MAX_PAGES * 100`: больше страниц у одного
# запроса мы и так не берём.
WINDOW_LIMIT = MAX_PAGES * 100


class TechCrunch:
    """Коннектор к архиву TechCrunch."""

    name = "TechCrunch"
    source_type = NEWS
    trust_level = 2

    def __init__(self, ttl_hours: float = 24 * 7, workers: int = 3, gap: float = 0.35):
        self.cache = DiskCache("techcrunch", ttl_hours)
        # WordPress REST у TechCrunch отвечает 403 на плотную очередь запросов.
        # Замер 17.09.2026: 24 запроса в три потока с шагом 0,3 с — все 200,
        # 0,30 с на запрос (в один поток выходило 0,90 с — время съедала сеть,
        # а не сервер).
        #
        # Шаг держит ОБЩИЙ ограничитель (`ratelimit`), а не собственный замок:
        # прежний `with self._lock: time.sleep(gap)` спал под замком ровно так
        # же, как разобранный в ревизии 1 (п. 3) ограничитель GitHub, то есть
        # держал в очереди и те потоки, которым идти было можно. Заодно у
        # шага появился бюджет ожидания на запрос и общий счётчик «сколько
        # секунд прогон простоял в очереди к TechCrunch» — его не было вовсе
        # (ревизия 3, §8 п. 3).
        self._sem = threading.Semaphore(workers)
        self.limiter = ratelimit.limiter("techcrunch", gap, self.name)
        self.health = health.tracker("techcrunch", self.name)

    def _get(self, params: dict, key_prefix: str = ""):
        """Запрос с кэшированием тела ответа (нужен `search`)."""
        key = key_prefix + "|".join(f"{k}={v}" for k, v in sorted(params.items()))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        out = self._fetch(params, key)
        if out is not None:
            cache_set(self.cache, key, out)
        return out

    def _fetch(self, params: dict, key: str = ""):
        """Один вызов API без кэша: возвращает {"total", "items"} или None."""
        with self._sem:
            if not self.limiter.wait():
                # Не отказ: отметку «ограничен» поставил сам ограничитель.
                log.info("TechCrunch: %s пропущен — очередь дороже бюджета запроса", key)
                return None
            resp = request(API, params=params)
        if resp is None:
            self.health.fail("источник не ответил")
            log.warning("TechCrunch: нет ответа на %s", key)
            return None
        try:
            body = resp.json()
        except Exception as exc:  # noqa: BLE001
            self.health.fail(f"не разобрали ответ: {exc}")
            log.warning("TechCrunch: не разобрали JSON: %s", exc)
            return None
        self.health.ok()
        return {"total": int(resp.headers.get("X-WP-Total", 0) or 0), "items": body}

    def _year_phrase_count(self, term: str, year: int, forms: tuple[str, ...]) -> int | None:
        """Статей с фразой за один год. None — источник не ответил.

        Забираем статьи страницами по 100 (поля id/date/title/excerpt) и
        проверяем фразу локально. Если статей по мешку слов не больше
        `MAX_PAGES * 100`, мы видим все — счёт точный. Если больше (у зрелых
        тем бывает 400–700 за год), доля фразовых попаданий в просмотренных
        300 статьях переносится на весь год; выборка берётся внутри одного
        года, поэтому перекоса «только свежие годы» не возникает.
        """
        seen = hits = 0
        total = None
        for page in range(1, MAX_PAGES + 1):
            data = self._fetch({
                "search": term,
                "after": f"{year}-01-01T00:00:00",
                "before": f"{year}-12-31T23:59:59",
                "per_page": 100,
                "page": page,
                "orderby": "date",
                "order": "desc",
                "_fields": "id,date,title,excerpt",
            })
            if data is None:
                return None if total is None else self._scale(total, hits, seen)
            items = data.get("items") or []
            total = int(data.get("total") or 0)
            hits += sum(1 for p in items if has_phrase(_blob(p), forms))
            seen += len(items)
            if seen >= total or len(items) < 100:
                return hits                   # просмотрены все статьи года
        return self._scale(total or 0, hits, seen)

    @staticmethod
    def _scale(total: int, hits: int, seen: int) -> int:
        """Перенос доли фразовых попаданий из выборки на весь год."""
        if not seen or not total:
            return 0
        return hits if total <= seen else int(round(total * hits / seen))

    # --- ряд по годам ------------------------------------------------------

    def _bag_params(self, t: str, years: list[int]) -> dict:
        """Параметры дешёвого вопроса «сколько всего статей в окне» (И-объём)."""
        return {"search": t, "after": f"{years[0]}-01-01T00:00:00",
                "before": f"{years[-1]}-12-31T23:59:59",
                "per_page": 1, "_fields": "id"}

    @staticmethod
    def _key(params: dict, prefix: str = "") -> str:
        return prefix + "|".join(f"{k}={v}" for k, v in sorted(params.items()))

    def _window_counts(self, t: str, years: list[int],
                       forms: tuple[str, ...]) -> tuple[str, dict[int, int]]:
        """Ряд по годам ОДНИМ оконным запросом (1–3 страницы вместо 8–24).

        Возвращает («ok», ряд) — просмотрены все статьи окна, счёт точный;
        («много», {}) — статей в окне больше, чем мы готовы просмотреть, нужен
        прежний погодовой путь; («нет», {}) — источник не ответил.
        """
        out = {y: 0 for y in years}
        seen = 0
        total = None
        for page in range(1, MAX_PAGES + 1):
            data = self._fetch({
                "search": t,
                "after": f"{years[0]}-01-01T00:00:00",
                "before": f"{years[-1]}-12-31T23:59:59",
                "per_page": 100,
                "page": page,
                "orderby": "date",
                "order": "desc",
                "_fields": "id,date,title,excerpt",
            }, key=f"окно {t} {years[0]}-{years[-1]} стр. {page}")
            if data is None:
                return ("нет", {})
            items = data.get("items") or []
            if total is None:
                total = int(data.get("total") or 0)
                # Тот же ответ знает И-объём окна — кладём его в кэш под ключом
                # дешёвого вопроса, и `bag_total` за него уже не платит.
                cache_set(self.cache, self._key(self._bag_params(t, years)),
                          {"total": total, "items": []})
                if total > WINDOW_LIMIT:
                    return ("много", {})
            for post in items:
                if not has_phrase(_blob(post), forms):
                    continue
                y = int((post.get("date") or "0000")[:4] or 0)
                if y in out:
                    out[y] += 1
            seen += len(items)
            if seen >= (total or 0) or len(items) < 100:
                return ("ok", out)
        return ("ok", out) if seen >= (total or 0) else ("много", {})

    def _per_year_counts(self, t: str, years: list[int],
                         forms: tuple[str, ...]) -> dict[int, int] | None:
        """Прежний путь: по одному вопросу на год. Нужен зрелым темам.

        Оконный запрос покрывает только те фразы, у которых в окне не больше
        `WINDOW_LIMIT` статей по мешку слов. У «open banking» их 678 за один
        2022 год — там окно не спасает, и год приходится считать отдельно, с
        переносом доли фразовых попаданий из выборки.
        """
        out = {y: 0 for y in years}
        got = 0
        отказов = 0
        for y in years:
            # В кэш ложится только посчитанное число: сотня статей на каждый
            # год каждого термина раздула бы каталог кэша до сотен мегабайт.
            key = f"{SERIES_VERSION}|count{MAX_PAGES}|{t}|{y}"
            hit = self.cache.get(key)
            if hit is not None:
                out[y] = int(hit)
                got += 1
                continue
            n = self._year_phrase_count(t, y, forms)
            if n is None:
                отказов += 1                  # источник не ответил на этом годе
                continue
            out[y] = n
            got += 1
            cache_set(self.cache, key, n)
        # Частичный ряд — это не ряд. Раньше отказ на отдельном годе оставлял
        # в ряду ноль, и при любом успешном годе ряд отдавался как полный —
        # а отказывают обычно СВЕЖИЕ годы (их ещё нет в погодовом кэше), то
        # есть модель читала «технология мертва»: рост ноль, доля свежего
        # ноль, возраст первого упоминания максимальный. Хуже того, такой ряд
        # ложился в кэш на семь суток (`year_counts`). Пусть лучше источник
        # честно скажет «не знаю»: отличать это признаки умеют.
        return out if got and not отказов else None

    def year_counts(self, term: str, years: list[int]) -> dict[int, int] | None:
        """Ряд по годам: статьи с точной фразой в заголовке или лиде. None — не выяснили.

        Правка 21.09.2026 (ревизия 3, §6 п. 1). Раньше ряд считался по одному
        вопросу на КАЖДЫЙ год окна (`WINDOW_YEARS = 8`), и каждый год мог
        потребовать до `MAX_PAGES` страниц — 8–24 запроса на кандидата при
        общем шаге очереди 0,35 с. На сорока кандидатах это 140–364 секунды
        чистого ожидания и главная часть самого дорогого шага прогона.

        Теперь ряд берётся **одним оконным запросом** с локальной раскладкой
        по годам — ровно так, как это давно сделано у GitHub
        (`github.py`, `year_counts`). Счёт остаётся точным: пока статей в
        окне не больше `WINDOW_LIMIT`, мы видим их все и раскладываем по
        полю `date`. Тема, у которой статей больше, честно уходит на прежний
        погодовой путь — там счёт масштабируется по доле, как и раньше.
        Качество ряда не меняется ни для одной фразы, меняется только цена.

        В кэш ложится посчитанный ряд, поэтому повторные прогоны бесплатны.
        """
        t = clean_term(term)
        out = {y: 0 for y in years}
        forms = phrase_forms(t)
        if not forms:
            return out

        win_key = f"{SERIES_VERSION}|win{MAX_PAGES}|{t}|{years[0]}-{years[-1]}"
        hit = self.cache.get(win_key)
        if isinstance(hit, dict):
            for y in years:
                out[y] = int(hit.get(str(y), 0))
            return out

        # Погодовой кэш прошлых прогонов дороже нового запроса: если все годы
        # окна уже посчитаны, в сеть не идём вовсе.
        warm = {y: self.cache.get(f"{SERIES_VERSION}|count{MAX_PAGES}|{t}|{y}") for y in years}
        if all(v is not None for v in warm.values()):
            out = {y: int(v) for y, v in warm.items()}
            cache_set(self.cache, win_key, {str(y): n for y, n in out.items()})
            return out

        status, counts = self._window_counts(t, years, forms)
        if status == "ok":
            cache_set(self.cache, win_key, {str(y): n for y, n in counts.items()})
            return counts
        if status == "нет":
            return None                       # источник не ответил — ряда нет, и кэша тоже
        counts = self._per_year_counts(t, years, forms)
        if counts is None:
            return None
        cache_set(self.cache, win_key, {str(y): n for y, n in counts.items()})
        return counts

    def bag_total(self, term: str, years: list[int]) -> int | None:
        """Контекстный объём: статьи по мешку слов за переданные годы, один запрос.

        Тот самый счётчик, который раньше служил рядом по годам. Как ряд он
        негоден (66 статей 2019 года про «agentic payments» — это «agents» и
        «payments» по отдельности), но как контекст полезен: показывает, есть
        ли вообще пресса вокруг слов названия и насколько она свежая.

        Экстрактор зовёт метод дважды — на всё окно и на последние два года, —
        но объём ВСЕГО окна уже знает `year_counts`: он кладёт его в кэш под
        этим же ключом. Так из двух запросов остаётся один.

        `None` — источник не ответил. Ноль означал бы «прессы вокруг слов
        названия нет», а это сильное утверждение: на нём стоит `phrase_share`,
        то есть ответ на вопрос «фразы нет, потому что о предмете не пишут,
        или потому что пишут другими словами».
        """
        t = clean_term(term)
        if not t:
            return 0
        data = self._get(self._bag_params(t, years))
        return int(data.get("total") or 0) if data else None

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Свежие статьи по термину; оставляем только те, где есть все слова."""
        t = clean_term(term)
        words = [w.lower() for w in t.split() if len(w) > 1]
        data = self._get({
            "search": t,
            "per_page": min(max(limit * 3, 10), 100),
            "orderby": "date",
            "order": "desc",
            "_fields": "id,date,link,title,excerpt",
        })
        if not data:
            return []
        docs = []
        for p in data["items"]:
            title = _strip_html((p.get("title") or {}).get("rendered", ""))
            excerpt = _strip_html((p.get("excerpt") or {}).get("rendered", ""))
            blob = f"{title} {excerpt}".lower()
            if words and not all(w in blob for w in words):
                continue
            docs.append(SourceDoc(
                title=title,
                url=p.get("link", ""),
                published=(p.get("date") or "")[:10] or None,
                source_name=self.name,
                source_type=self.source_type,
                language="en",
                trust_level=self.trust_level,
                snippet=excerpt[:400],
                extra={"wp_id": p.get("id")},
            ))
            if len(docs) >= limit:
                break
        return docs


def _blob(post: dict) -> str:
    """Заголовок и лид статьи — то, по чему проверяется фраза."""
    return (_strip_html((post.get("title") or {}).get("rendered", "")) + " "
            + _strip_html((post.get("excerpt") or {}).get("rendered", "")))


def _strip_html(text: str) -> str:
    """Убираем разметку и HTML-сущности, которые WordPress отдаёт в rendered.

    Сущности снимает `html.unescape`, а не список из восьми штук: в кэше
    стенда 2 724 заголовка TechCrunch из 11 331 (24 %) содержали сущности,
    и `&#039;`, `&#038;`, `&#8230;` в прежний список не входили — они уходили
    в карточку сигнала как есть («The 18 most interesting startups from
    YC&#8217;s Demo Day»).

    Порядок важен: сначала снимаем теги, потом сущности. Наоборот
    `&lt;script&gt;` превратился бы в тег и был бы вырезан.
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
