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
С ноутбука тот же запрос отвечал 200. Напрашивался вывод «Google блокирует
адреса Yandex Cloud», но замеры с самой ВМ показали другое:

| как ходим | успех |
|---|---|
| новое соединение на каждый запрос (как было) | 14/30 |
| одно keep-alive соединение, тот же User-Agent | 28/30 |
| одно keep-alive соединение, 100 запросов подряд | 100/100 |
| то же в 3 и 6 потоков | 28/30, 27/30 |

Google ограничивает не запросы, а **установку соединений** с адреса дата-центра:
по живому соединению он отдаёт сколько угодно, а новое TLS-рукопожатие с
заметной вероятностью обрывает — отсюда и `SSL: UNEXPECTED_EOF` (обрыв на
рукопожатии), и `503` (обрыв чуть позже). Этот коннектор был единственным, кто
звал `httpx.get()` напрямую, то есть открывал новое соединение на каждый
термин; остальные источники ходят через общий клиент с keep-alive и потому
на стенде не страдали.

Отсюда три правила транспорта:

1. **Одно соединение на весь процесс.** Общий `httpx.Client` с пулом
   keep-alive; соединение живёт между терминами и между запросами воркеров.
2. **Терпение на установке соединения, а не на запросе.** Оставшиеся отказы
   приходятся на холодный пул (первые два запроса серии). Поэтому на
   `ConnectError` пауза растёт медленно и повторов больше: ждём, пока Google
   пустит нас в первый раз, — дальше соединение работает.
3. **Отказ виден снаружи.** Каждый запрос отмечается в `sources.health`,
   и `/api/health` показывает состояние источника; раньше это было видно
   только в логах контейнера.

Если живой запрос всё же не удался, а в кэше есть просроченная запись —
отдаём её и помечаем ответ как несвежий: на экспертизе лучше показать
новости недельной давности с честной пометкой, чем пустой раздел.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from datetime import datetime
from urllib.parse import quote_plus

import feedparser
import httpx

from . import health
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
RETRIES = 5
# Паузы перед повторами. Первая пара — обычный сетевой сбой, дальше — терпение
# на холодный пул: если Google не пускает нас установить соединение, помогает
# только подождать. Замер на стенде: единственный отказ за прогон из 40
# запросов приходился на самый первый запрос процесса и укладывался в 11 с
# ожидания — поэтому последняя пауза длинная.
BACKOFF_S = (1.0, 3.0, 7.0, 15.0)
RETRY_CODES = (403, 408, 429, 500, 502, 503, 504)

# Если источник объявлен отказавшим, столько секунд не ходим в сеть вовсе:
# отдаём просроченный кэш и идём дальше. Иначе прогон из сотен терминов
# встанет на повторах (26 с ожидания × сотня запросов), а результат всё равно
# будет один — источника нет. По истечении паузы один запрос идёт как проба:
# ответил — авария снята, не ответил — ждём ещё столько же.
COOLDOWN_S = 60.0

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


def _new_client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT,
        follow_redirects=True,
        headers={
            "User-Agent": UA,
            "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
            "Accept-Encoding": "gzip",
        },
        # Пул маленький: смысл именно в том, чтобы переиспользовать одни и те
        # же соединения, а не открывать новое под каждый поток воркеров.
        limits=httpx.Limits(max_keepalive_connections=4, max_connections=4,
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

    Зовём, когда серия повторов провалилась целиком, — в пуле могло остаться
    соединение, которое Google уже оборвал со своей стороны.
    """
    global _client
    with _client_lock:
        if _client is not None and not _client.is_closed:
            try:
                _client.close()
            except Exception:  # noqa: BLE001 — закрытие пула не должно ничего ронять
                pass
        _client = None


def _pace() -> None:
    """Выдержать паузу между запросами (общую на все потоки)."""
    global _last_call
    with _pace_lock:
        gap = GAP_S - (time.monotonic() - _last_call)
        if gap > 0:
            time.sleep(gap)
        _last_call = time.monotonic()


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
        title = e.get("title", "")
        outlet = ((e.get("source") or {}).get("title")) or ""
        if outlet and title.endswith(" - " + outlet):
            title = title[: -len(outlet) - 3]
        summary = re.sub(r"<[^>]+>", " ", e.get("summary", "") or "")
        summary = " ".join(summary.split())
        if outlet and summary.endswith(outlet):
            summary = summary[: -len(outlet)].rstrip(" -–—")
        items.append({"title": title.strip(), "url": e.get("link", ""), "published": _date(e),
                      "outlet": outlet, "summary": summary[:600], "language": lang})
    return items


class GoogleNews:
    name = "Google News"
    source_type = NEWS
    trust_level = 3

    def __init__(self, ttl_hours: float = 12, languages: tuple[str, ...] = ("en", "ru")):
        self.cache = DiskCache("gnews", ttl_hours)
        # Тот же каталог, но без срока годности: читаем просроченные записи,
        # когда живой запрос не удался (DiskCache с ttl=0 не протухает).
        self.stale_cache = DiskCache("gnews", 0)
        self.languages = languages
        self.health = health.tracker("gnews", self.name)

    def _url(self, term: str, lang: str) -> str:
        hl, gl, ceid = ("ru", "RU", "RU:ru") if lang == "ru" else ("en-US", "US", "US:en")
        return RSS.format(q=quote_plus(f'"{term}"' if " " in term else term),
                          hl=hl, gl=gl, ceid=ceid)

    def _request(self, url: str) -> tuple[bytes | None, str]:
        """Забрать ленту, повторяя при отказе. Возвращает (тело, причина отказа)."""
        reason = ""
        for attempt in range(RETRIES):
            _pace()
            try:
                r = client().get(url)
                if r.status_code == 200:
                    return r.content, ""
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

        content, reason = self._request(self._url(term, lang))
        if content is not None:
            items = _parse(content, lang)
            self.health.ok()
            # Через `cache_set`, а не `cache.set`: каталог кэша может исчезнуть
            # между вызовами (его чистят и система, и соседние скрипты).
            cache_set(self.cache, key, items)
            return items

        # Живой запрос не удался. Соединение в пуле могло умереть — следующий
        # термин начнёт с чистого.
        self.health.fail(reason)
        reset_client()
        log.warning("Google News «%s» (%s): %s", term, lang, reason)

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
