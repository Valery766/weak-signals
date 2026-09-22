"""Аналитические отчёты — то, что ТЗ называет «оценки в аналитических отчётах».

ТЗ (раздел про источники) прямо относит аналитические отчёты к доверенным
источникам, а страница инсайта обязана показывать «оценки в аналитических
отчётах». Ни один из остальных коннекторов этого не даёт: публикации и патенты
говорят, что технология существует, новости — что о ней пишут, а отчёт
McKinsey/WEF/MIT TR/Банка России говорит, **что о ней думают аналитики** —
с горизонтом, рынком и оговорками. Поэтому уровень доверия здесь 1.

Как устроено:

1. Каталог `data/reports/catalog.json` — 25 документов 2024–2026 гг.: 24 публичных
   и один локальный (форсайт-2040 Газпромбанка). Поля: `title`, `url`,
   `publisher`, `published`, `language`, `kind` (`html` | `pdf` | `local`).
2. При первом обращении каждый документ качается (HTML — парсером из stdlib,
   PDF — через `pypdf`), режется на абзацы 300–1200 символов и кладётся в
   `DiskCache` (`WS_DATA_DIR/sources/reports`, TTL 30 дней) — по одному файлу
   на документ, чтобы отказ одного отчёта не обесценивал остальные.
3. `search(term, limit)` ищет по абзацам в памяти: совпадение по значимым
   словам запроса (как `_mentions` в stage2: два слова — оба, больше — не
   меньше двух третей), дефис и пробел считаются одним и тем же. В `snippet`
   уходит сам абзац — это и есть цитата из отчёта для карточки инсайта.

Отказоустойчивость: недоступный отчёт пропускается с предупреждением, индекс
строится из того, что скачалось; отсутствие `pypdf` отключает только PDF.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from . import health
from ._cache import SafeCache
from ._http import BROWSER_UA, USER_AGENT, get
from .base import REPORT, SourceDoc

log = logging.getLogger("ws.sources.reports")

# Корень репозитория: src/ws/sources/reports.py -> parents[3].
ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "data" / "reports" / "catalog.json"

# Версия разборщика: входит в ключ кэша, поэтому правка парсера автоматически
# заставляет пересобрать индекс, а не тянуть старые абзацы 30 дней.
INDEX_VERSION = 2

# Абзац-цитата: короче 300 символов — обрывок без контекста, длиннее 1200 —
# уже не цитата, а страница текста.
MIN_CHARS = 300
MAX_CHARS = 1200

# Служебные слова: встречаются в любом отчёте и ничего не значат для поиска.
STOP_WORDS = {
    "with", "based", "driven", "native", "using", "systems", "system",
    "technology", "technologies", "report", "trends",
    "для", "при", "как", "что", "это", "также", "технология", "технологии",
}


# --------------------------------------------------------------------------
# Нормализация и разбор запроса
# --------------------------------------------------------------------------

def _norm(text: str) -> str:
    """Нижний регистр, дефис = пробел, «ё» = «е», схлопнутые пробелы.

    Именно здесь решается требование «синонимы через дефис/пробел»:
    «co-packaged optics» и «co packaged optics» после нормализации совпадают.
    """
    t = (text or "").lower().replace("ё", "е")
    t = re.sub(r"[‐-―\-–—_/]+", " ", t)
    return " ".join(t.split())


def _key(word: str) -> str:
    """Ключ слова: обрезанная основа, терпимая к словоформам.

    «robots» → «robot» (найдётся и «robot», и «robotics»), «stablecoin» →
    «stableco» (найдётся «stablecoins»), «cryptography» → «cryptograp»
    (найдётся «cryptographic»). Обрезаем не до фиксированных 6 символов, как
    в stage2, а до `len-2`, иначе «stablecoin» выродился бы в «stable» и
    ловил бы «stable diffusion».
    """
    w = word[:-1] if word.endswith("s") and len(word) > 4 else word
    return w[: max(6, len(w) - 2)]


class Query:
    """Разобранный поисковый запрос: ключи слов, порог и точная фраза."""

    def __init__(self, term: str):
        self.raw = term or ""
        self.phrase = _norm(term)
        words = [w for w in re.findall(r"[a-zа-я0-9]+", self.phrase)
                 if len(w) >= 4 and w not in STOP_WORDS]
        if not words:                         # «AI», «6G» — одни короткие слова
            words = [w for w in self.phrase.split() if w]
        self.words = words
        self.keys = [_key(w) for w in words]
        # Порог как в stage2._mentions: два слова — оба, больше — две трети.
        # Проверено 17.09: требование всех трёх слов теряет уместные отчёты
        # («stablecoin settlement rails» → ARK, BIS, a16z пишут про стейблкоины,
        # но не про «rails»); лишнюю цитату модель сама помечает как не по теме.
        n = len(self.keys)
        self.need = n if n <= 2 else -(-2 * n // 3)
        # Склеенный вариант для терминов с дефисом: «post-quantum» ↔ «postquantum».
        self.glued = _key("".join(words)) if re.search(r"[‐-―\-]", self.raw) else ""

    def hits(self, text: str) -> int:
        """Сколько значимых слов запроса есть в нормализованном тексте."""
        n = sum(1 for k in self.keys if k in text)
        if n < self.need and self.glued and self.glued in text.replace(" ", ""):
            n = self.need
        return n

    def score(self, text: str) -> float:
        """Релевантность абзаца: 0 — не подходит, иначе чем больше, тем лучше."""
        n = self.hits(text)
        if n < self.need:
            return 0.0
        s = float(n)
        if self.phrase and self.phrase in text:   # точная фраза — лучшее совпадение
            s += 3.0
        # Частота: второе и последующие упоминания дают немного, но отделяют
        # абзац «про технологию» от абзаца, где она названа мимоходом.
        s += min(text.count(self.keys[0]), 4) * 0.25
        return s


# --------------------------------------------------------------------------
# HTML → блоки текста
# --------------------------------------------------------------------------

class _HTMLBlocks(HTMLParser):
    """Минимальный парсер: выдаёт список (вид, текст), вид = 'h' | 'p'.

    Тяжёлых зависимостей (bs4, lxml, trafilatura) сознательно не берём —
    в проекте и так 15 пакетов, а для абзацев хватает html.parser из stdlib.
    """

    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer",
            "header", "aside", "form", "button", "select", "option",
            "template", "iframe", "figure", "picture", "video", "audio"}
    HEAD = {"h1", "h2", "h3", "h4"}
    BLOCK = {"p", "div", "li", "tr", "td", "section", "article", "blockquote",
             "dd", "dt", "figcaption", "pre", "br", "main"} | HEAD

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []
        self._buf: list[str] = []
        self._skip = 0
        self._head = 0

    def _flush(self, kind: str = "p") -> None:
        text = " ".join(" ".join(self._buf).split())
        self._buf.clear()
        if text:
            self.blocks.append((kind, text))

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
            return
        if tag in self.BLOCK:
            self._flush("h" if self._head else "p")
        if tag in self.HEAD:
            self._head += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(self._skip - 1, 0)
            return
        if tag in self.HEAD:
            self._flush("h")
            self._head = max(self._head - 1, 0)
            return
        if tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self._skip == 0 and data and data.strip():
            self._buf.append(data)

    def close(self):
        super().close()
        self._flush()


def html_blocks(html: str) -> list[tuple[str, str, int]]:
    """HTML → [(вид, текст, страница=0)]; вид 'h' — заголовок раздела."""
    p = _HTMLBlocks()
    try:
        p.feed(html)
        p.close()
    except Exception as exc:  # noqa: BLE001 — кривой HTML не должен ронять источник
        log.warning("HTML разобран частично: %s", exc)
    return [(k, t, 0) for k, t in p.blocks]


# --------------------------------------------------------------------------
# PDF и локальный текст → блоки
# --------------------------------------------------------------------------

def _lines_to_blocks(lines: list[str], page: int) -> list[tuple[str, str, int]]:
    """Строки одной страницы → блоки: пустая строка разделяет абзацы.

    Заголовки разделов здесь намеренно не выделяем: в PDF извлечённый текст
    идёт колонками вперемешку с подписями к графикам, и «короткая строка без
    точки» на проверке давала заголовки вида «GPT-3 175B (davinci)». Для
    ссылки на первоисточник хватает номера страницы, а раздел берём только
    из настоящих <h1>-<h4> в HTML.
    """
    out: list[tuple[str, str, int]] = []
    buf: list[str] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            if buf:
                out.append(("p", " ".join(buf), page))
                buf = []
            continue
        buf.append(s)
    if buf:
        out.append(("p", " ".join(buf), page))
    return out


def pdf_blocks(data: bytes) -> list[tuple[str, str, int]]:
    """PDF → блоки текста постранично (номер страницы пригодится для ссылки)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        log.warning("pypdf не установлен — PDF-отчёты пропускаются "
                    "(pip install pypdf)")
        return []
    import io

    # pypdf на каждой странице с нестандартным шрифтом сыплет предупреждениями
    # про fontTools — на извлечение текста это не влияет, а лог забивает.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        log.warning("PDF не открылся: %s", exc)
        return []
    out: list[tuple[str, str, int]] = []
    for i, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 — битая страница не рушит отчёт
            log.warning("страница %d не разобрана: %s", i, exc)
            continue
        out.extend(_lines_to_blocks(text.splitlines(), i))
    return out


def text_blocks(text: str) -> list[tuple[str, str, int]]:
    """Готовый текст (локальный .txt) → блоки; «===== PAGE n =====» = страница."""
    out: list[tuple[str, str, int]] = []
    page, buf = 0, []
    for line in text.splitlines():
        m = re.match(r"^=+\s*(?:PAGE|СТРАНИЦА)\s*(\d+)\s*=+$", line.strip(), re.I)
        if m:
            out.extend(_lines_to_blocks(buf, page))
            buf = []
            page = int(m.group(1))
            continue
        buf.append(line)
    out.extend(_lines_to_blocks(buf, page))
    return out


# --------------------------------------------------------------------------
# Блоки → абзацы 300–1200 символов
# --------------------------------------------------------------------------

def _clean(text: str) -> str:
    """Схлопнутые пробелы без «мусорных» символов.

    pypdf на некоторых PDF (AI Index 2026) отдаёт одиночные суррогаты — такую
    строку нельзя записать в JSON-кэш (`UnicodeEncodeError`), поэтому чистим
    сразу на входе, а заодно убираем управляющие символы и мягкие переносы.
    """
    s = (text or "").encode("utf-8", "ignore").decode("utf-8", "ignore")
    s = s.replace("\xad", "").replace("﻿", "")
    s = "".join(ch for ch in s if ch >= " " or ch in "\t\n")
    return " ".join(s.split())


# Разделы, которые никогда не дают цитату по существу.
JUNK_SECTIONS = ("endnote", "reference", "bibliograph", "acknowledg", "contents",
                 "footnote", "источник", "литератур", "содержание", "сноск")

_YEARS_RX = re.compile(r"(?:19|20)\d\d")
_REF_START_RX = re.compile(r"^\s*(?:\[\d+\]|\d{1,3}\.\s+[A-ZА-Я])")


def _is_junk(text: str, section: str) -> bool:
    """Абзац — не цитата, а таблица чисел, оглавление или список литературы.

    Проверено на прогоне 16.09.2026: без этого фильтра по «post-quantum
    cryptography» первым выходил список источников FIPS 203, а по «agentic AI»
    — колонка чисел со страницы 208 AI Index.
    """
    if any(k in section.lower() for k in JUNK_SECTIONS):
        return True
    n = len(text)
    letters = sum(1 for ch in text if ch.isalpha())
    digits = sum(1 for ch in text if ch.isdigit())
    if letters < 0.55 * n or digits > 0.20 * n:
        return True                                  # таблица, график, оглавление
    if _REF_START_RX.match(text):
        return True                                  # «[4] Avanzi R, Bos J…»
    quotes = text.count("\u201c") + text.count("\u201d") + text.count('"')
    if quotes >= 4 or len(_YEARS_RX.findall(text)) >= 5 or text.count("www.") >= 3:
        return True                                  # библиография
    return False


def _split_long(text: str) -> list[str]:
    """Слишком длинный блок режем по границам предложений."""
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if not sent:
            continue
        if len(cur) + len(sent) + 1 > MAX_CHARS and cur:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
        while len(cur) > MAX_CHARS:            # предложение-монстр без точек
            parts.append(cur[:MAX_CHARS])
            cur = cur[MAX_CHARS:]
    if cur:
        parts.append(cur)
    return parts


def paragraphs(blocks: list[tuple[str, str, int]]) -> list[dict]:
    """Блоки → абзацы с привязкой к разделу и странице, без дублей."""
    out: list[dict] = []
    section, page = "", 0
    buf, buf_page = "", 0
    seen: set[str] = set()

    def flush() -> None:
        nonlocal buf, buf_page
        text = buf.strip()
        buf = ""
        if len(text) < 120:                    # обрывок меню или подпись
            return
        if _is_junk(text, section):
            return
        fp = text[:120]
        if fp in seen:                         # шапка/подвал повторяются на всех страницах
            return
        seen.add(fp)
        out.append({"text": text, "section": section, "page": buf_page})

    for kind, text, pg in blocks:
        text = _clean(text)
        if not text or not any(ch.isalpha() for ch in text):
            continue
        page = pg or page
        if kind == "h":
            flush()
            section = text[:160]
            continue
        if len(text) < 25:                     # «Читать далее», «Поделиться»
            continue
        for piece in (_split_long(text) if len(text) > MAX_CHARS else [text]):
            if not buf:
                buf, buf_page = piece, page
            elif len(buf) + len(piece) + 1 <= MAX_CHARS:
                buf = f"{buf} {piece}"
            else:
                flush()
                buf, buf_page = piece, page
            if len(buf) >= MIN_CHARS:
                flush()
    flush()
    return out


# --------------------------------------------------------------------------
# Коннектор
# --------------------------------------------------------------------------

class Reports:
    """Поиск цитат по каталогу аналитических отчётов."""

    name = "Аналитические отчёты"
    source_type = REPORT
    trust_level = 1

    def __init__(self, catalog: str | Path | None = None,
                 ttl_hours: float = 24 * 30):
        self.catalog_path = Path(catalog) if catalog else CATALOG
        self.cache = SafeCache("reports", ttl_hours)
        # Счётчик состояния источника: отчёты — единственный источник уровня
        # доверия 1 среди подтверждений, и пока индекс строится, `search()`
        # честно возвращает пусто. Снаружи это неотличимо от «в отчётах не
        # упоминается», а после перезапуска контейнера (сторож стенда их
        # перезапускает) так проходят первые минуты.
        self.health = health.tracker("reports", self.name)
        self._lock = threading.Lock()
        # Когда два документа лежат на одном хосте (два PDF Банка России),
        # очередь из запросов подряд ловит 403 — держим паузу между ними.
        self._last_host: dict[str, float] = {}
        self._chunks: list[dict] | None = None   # плоский индекс абзацев
        self._docs: dict[str, dict] = {}         # id -> карточка отчёта
        self._status: list[dict] = []            # отчёт о загрузке для CI
        # Индекс строится в фоне: первая загрузка 25 документов идёт минуты,
        # а живой запрос ждать не должен — пока индекс не готов, search()
        # честно возвращает пусто. WS_REPORTS_LAZY=1 отключает фоновый старт
        # (тесты и скрипты, которым отчёты не нужны).
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        if os.getenv("WS_REPORTS_LAZY", "").strip() != "1":
            self.warm()

    # --- каталог ---------------------------------------------------------
    def catalog(self) -> list[dict]:
        """Список отчётов из `data/reports/catalog.json`."""
        try:
            data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("каталог отчётов %s не прочитан: %s", self.catalog_path, exc)
            return []
        items = data.get("reports") if isinstance(data, dict) else data
        return [r for r in (items or []) if r.get("id") and r.get("url")]

    def _polite(self, url: str, gap: float = 2.0) -> None:
        """Не бить по одному хосту чаще раза в `gap` секунд."""
        host = url.split("/")[2] if "//" in url else url
        host = host.removeprefix("www.")
        wait = gap - (time.monotonic() - self._last_host.get(host, 0.0))
        if 0 < wait <= gap:
            time.sleep(wait)
        self._last_host[host] = time.monotonic()

    # --- загрузка одного отчёта -----------------------------------------
    def _fetch(self, rec: dict) -> list[dict]:
        """Скачать и разобрать один отчёт. Пустой список = отчёт недоступен."""
        kind = (rec.get("kind") or "html").lower()
        if kind == "local":
            raw = rec.get("path") or ""
            p = Path(raw)
            if not p.is_absolute():
                p = (ROOT / raw).resolve()
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                log.warning("локальный отчёт %s недоступен: %s", p, exc)
                return []
            blocks = pdf_blocks(p.read_bytes()) if p.suffix.lower() == ".pdf" \
                else text_blocks(text)
        else:
            self._polite(rec["url"])
            # Часть издателей (Nature, CB Insights) капризна к User-Agent —
            # вторая попытка идёт с браузерной строкой, контакт в ней сохранён.
            resp = get(rec["url"], headers={"Accept": "*/*"},
                       user_agents=(USER_AGENT, BROWSER_UA), log=log)
            if resp is None:
                return []
            ctype = (resp.headers.get("Content-Type") or "").lower()
            body = resp.content
            is_pdf = "pdf" in ctype or body[:5] == b"%PDF-"
            if kind == "pdf" and not is_pdf:
                log.warning("%s: ждали PDF, получили %s — пропускаем",
                            rec["id"], ctype or "?")
                return []
            blocks = pdf_blocks(body) if is_pdf else html_blocks(resp.text)
        return paragraphs(blocks)

    # --- построение индекса ---------------------------------------------
    def build(self, force: bool = False) -> list[dict]:
        """Собрать индекс абзацев; вернуть статус по каждому отчёту.

        Кэш поабзацный и по-документный: один недоступный отчёт не мешает
        остальным и будет повторно запрошен при следующем прогоне (в кэш
        пустой результат не пишем).
        """
        chunks: list[dict] = []
        status: list[dict] = []
        self._docs = {}
        if force:
            self._ready.clear()
        for rec in self.catalog():
            rid = rec["id"]
            self._docs[rid] = rec
            # Ссылка и версия разборщика входят в ключ: правка каталога или
            # парсера сама сбрасывает кэш отчёта.
            key = f"doc:{INDEX_VERSION}:{rid}:{rec.get('url')}"
            t0 = time.monotonic()
            got = None if force else self.cache.get(key)
            source = "кэш"
            if not got:
                got = self._fetch(rec)
                source = "сеть"
                if got:
                    self.cache.set(key, got)
            if not got:
                log.warning("отчёт %s недоступен — пропускаем", rid)
                status.append({"id": rid, "ok": False, "chunks": 0,
                               "chars": 0, "source": source, "sec": 0.0})
                continue
            norm_cache: list[dict] = []
            for c in got:
                text = c.get("text") or ""
                norm_cache.append({"text": text, "norm": _norm(text),
                                   "section": c.get("section") or "",
                                   "page": int(c.get("page") or 0), "id": rid})
            chunks.extend(norm_cache)
            status.append({"id": rid, "ok": True, "chunks": len(norm_cache),
                           "chars": sum(len(c["text"]) for c in norm_cache),
                           "source": source, "sec": time.monotonic() - t0})
        self._chunks = chunks
        self._status = status
        self._ready.set()
        ok = sum(1 for s in status if s["ok"])
        log.info("индекс отчётов: %d из %d документов, %d абзацев",
                 ok, len(status), len(chunks))
        return status

    def warm(self) -> None:
        """Запустить сборку индекса в фоновом потоке (если ещё не идёт)."""
        if self._ready.is_set() or (self._thread and self._thread.is_alive()):
            return
        self._thread = threading.Thread(target=self._index, kwargs={"block": True},
                                        name="reports-index", daemon=True)
        self._thread.start()

    def _index(self, block: bool = False) -> list[dict]:
        """Индекс абзацев. block=True — дождаться сборки; иначе пусто, пока строится."""
        if self._ready.is_set():
            return self._chunks or []
        if not block:
            self.warm()
            return []
        with self._lock:
            if not self._ready.is_set():
                try:
                    self.build()
                finally:
                    self._ready.set()
        return self._chunks or []

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def status(self) -> list[dict]:
        """Статус последней сборки индекса (для tools/ci/reports_check.py); ждёт сборку."""
        self._index(block=True)
        return self._status

    # --- контракт Source -------------------------------------------------
    def year_counts(self, term: str, years: list[int]) -> dict[int, int]:
        """Сколько отчётов каждого года упоминают технологию.

        Ряд намеренно НЕ входит в признаки модели (`features.COUNT_SOURCES`):
        каталог — это 25 документов за 3 года, то есть максимум единицы в год
        при окне в 8 лет. Такой ряд не несёт динамики, зато полезен в карточке
        («в отчётах 2026 года упоминается 4 раза против 1 в 2024»).
        """
        q = Query(term)
        if not q.keys:
            return {y: 0 for y in years}
        hit_ids = {c["id"] for c in self._index() if q.hits(c["norm"]) >= q.need}
        hist = Counter()
        for rid in hit_ids:
            year = str(self._docs.get(rid, {}).get("published") or "")[:4]
            if year.isdigit():
                hist[int(year)] += 1
        return {y: hist.get(y, 0) for y in years}

    def search(self, term: str, limit: int = 20) -> list[SourceDoc]:
        """Абзацы-цитаты из отчётов: по одному лучшему абзацу на отчёт."""
        q = Query(term)
        if not q.keys:
            return []
        # `_index()` заодно запускает фоновую сборку, если она ещё не шла, —
        # поэтому зовём её до проверки готовности, а не вместо неё.
        chunks = self._index()
        if not self._ready.is_set():
            self.health.limited("индекс отчётов ещё строится")
            return []
        best: dict[str, tuple[float, dict]] = {}
        for c in chunks:
            s = q.score(c["norm"])
            if s <= 0:
                continue
            cur = best.get(c["id"])
            if cur is None or s > cur[0]:
                best[c["id"]] = (s, c)

        def order(item: tuple[str, tuple[float, dict]]):
            rid, (s, _c) = item
            year = str(self._docs.get(rid, {}).get("published") or "")[:4]
            return (-s, -(int(year) if year.isdigit() else 0))

        self.health.ok()
        docs: list[SourceDoc] = []
        for rid, (score, chunk) in sorted(best.items(), key=order)[:limit]:
            rec = self._docs.get(rid, {})
            section = chunk["section"]
            title = rec.get("title") or rid
            if section and _norm(section) not in _norm(title):
                title = f"{title} — {section}"
            docs.append(SourceDoc(
                title=title[:220],
                url=rec.get("url") or "",
                published=rec.get("published") or None,
                # Издателя выносим в имя через « · » — так же, как у Google News;
                # stage2 режет по этому разделителю, собирая список источников.
                source_name=f"{self.name} · {rec.get('publisher') or ''}".strip(" ·"),
                source_type=self.source_type,
                language=rec.get("language") or "en",
                trust_level=self.trust_level,
                snippet=chunk["text"][:1000],
                extra={
                    "report_id": rid,
                    "publisher": rec.get("publisher"),
                    "section": section,
                    "page": chunk["page"] or None,
                    "kind": rec.get("kind"),
                    "score": round(score, 2),
                    "local": rec.get("kind") == "local",
                },
            ))
        return docs

    def mentions(self, term: str) -> dict[str, int]:
        """Сколько абзацев в каждом отчёте упоминают технологию (для отчётов CI)."""
        q = Query(term)
        hist = Counter()
        if not q.keys:
            return {}
        for c in self._index():
            if q.hits(c["norm"]) >= q.need:
                hist[c["id"]] += 1
        return dict(hist)
