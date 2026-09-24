"""Снимок ленты в памяти: те же ответы, что давала база, без нагрузки на неё.

Замер на стенде 25.09.2026 во время глубокого прогона: ВМ 2 vCPU, load
average 13, контейнер `db` — 190 % CPU (восемь процессов postgres), `api` — 5 %.
Источник — поиск по ленте `lower(title) LIKE '%слово%'` на каждое слово
каждого кандидата без индекса, из восьми потоков сразу. Из-за этого у стенда
рвались новые TLS/SSH-соединения, и жюри, открывшее сайт во время чужого
прогона, увидело бы то же самое.

Здесь закреплено четыре вещи. Снимок отвечает ТОЖДЕСТВЕННО запасному
SQL-пути: те же документы, тот же порядок, те же ряды по годам и окна
30/90/365 — на терминах с дефисами, подчёркиваниями, слэшами, процентами,
HTML в тексте, формами числа и русскими прописными. Снимок видит строки,
дописанные воркером из другого процесса, и дочитывает только их. Несколько
потоков сразу получают один и тот же ответ, в том числе на холодном старте
и во время дописывания. При отказе базы снимок отвечает, а без снимка
коннектор, как прежде, говорит «хранилище не ответило».

Сети и PostgreSQL не нужно: база — SQLite во временном каталоге.
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ws.sources import health
from ws.sources.news import News, NewsCache, NewsItem, NewsStore

YEARS = list(range(2019, 2027))

# Заголовки и тексты нарочно с ловушками: теги, сущности, дефисы, слэши,
# подчёркивания, проценты, форма числа, прописные в кириллице, «agentic».
TITLES = [
    "Digital twins in factories", "Digital twin of the grid", "Co-packaged optics ship",
    "Co packaged optics roadmap", "State_of_the_art AI/ML pipelines", "C++ compilers get faster",
    "Agentic workflows for banks", "The agent economy", "Квантовые Компьютеры в России",
    "Цифровой двойник завода", "Rates up 50% growth_rate", "Rates up 50 growth rate",
    "Prediction markets", "Prediction market platform", "Edge AI accelerators",
    "Робот-курьер вышел на улицы", "LLM agents", "Nothing to see",
]
BODIES = [
    "<p>state_of_the_art AI/ML &amp; digital twin &mdash; <a href=\"https://x.test/twin\">link</a></p>",
    "Plain text about co-packaged optics and 50% growth_rate of shipments.",
    "<div class=\"lead\">Квантовые компьютеры &laquo;догоняют&raquo; классику</div>",
    "цифровые двойники, роботы и Edge AI: обзор рынка",
    "agentic systems are not agents; prediction markets thrive",
    "<img src=\"a.png\"> C++ and Rust; digital twins everywhere",
    "",
    "Short.",
]

TERMS = [
    "digital twins", "digital twin", "co-packaged optics", "co packaged optics",
    "state_of_the_art", "AI/ML", "c++", "agent", "agents", "agentic workflows",
    "квантовые компьютеры", "Квантовые", "50% growth_rate", "50 growth rate",
    "цифровой двойник", "link", "amp", "href", "twin factories", "prediction markets",
    "prediction market", "edge ai", "робот", "x", "", '"digital twins"', "nothing to see",
]


def _rows(n: int, seed: int = 7, start: datetime | None = None) -> list[dict]:
    rnd = random.Random(seed)
    start = start or datetime(2019, 1, 1)
    out = []
    for i in range(n):
        if i % 17 == 0:
            published = None                                   # без даты
        elif i % 23 == 0:
            published = datetime(2026, 9, 26) + timedelta(days=2)   # «из будущего»
        elif i % 5 == 0:
            published = datetime(2026, 9, 1, 12, 0, 0)          # одна и та же дата — ничья
        else:
            published = start + timedelta(hours=rnd.randrange(0, 8 * 365 * 24))
        out.append({
            "title": rnd.choice(TITLES),
            "url": f"https://news.test/{seed}/{i}",
            "published": published,
            "source_name": rnd.choice(("CNews", "TechCrunch", "Habr")),
            "source_url": "https://feed.test/rss",
            "language": rnd.choice(("ru", "en")),
            "trust_level": rnd.choice((1, 2, 3)),
            "summary": rnd.choice(BODIES),
        })
    return out


@pytest.fixture
def store(tmp_path):
    """Своя база на каждый тест, 400 синтетических новостей."""
    s = NewsStore(f"sqlite:///{tmp_path / 'news.db'}")
    assert s.add_many(_rows(400)) == 400
    yield s
    s.engine.dispose()


def _answers(news: News, terms=TERMS, limit: int = 20) -> dict:
    return {t: ([d.to_dict() for d in news.search(t, limit=limit)],
                news.year_counts(t, YEARS), news.recent_counts(t))
            for t in terms}


# --------------------------------------------------------------------------
# 1. Тождество снимка и SQL
# --------------------------------------------------------------------------


def test_снимок_отвечает_как_база(store):
    """Те же документы, тот же порядок, те же ряды и окна — на всех ловушках."""
    via_sql = _answers(News(store, use_cache=False))
    via_cache = _answers(News(store, use_cache=True))
    assert via_cache == via_sql
    # Проверка не пустая: часть терминов обязана находиться, часть — нет.
    assert via_sql["digital twins"][0], "тест ничего не проверил — нет попаданий"
    assert not via_sql["twin factories"][0], "слова есть, фразы нет — документов быть не должно"
    assert not via_sql["x"][0] and not via_sql[""][0]


def test_порядок_при_равной_дате_и_без_даты(store):
    """Ничья по дате — новее по id; без даты — в конце. Одинаково на обоих путях."""
    sql = [d.url for d in News(store, use_cache=False).search("digital twins", limit=400)]
    cache = [d.url for d in News(store, use_cache=True).search("digital twins", limit=400)]
    assert cache == sql
    dated = [d for d in News(store, use_cache=True).search("digital twins", limit=400)]
    assert dated[-1].published is None, "строки без даты обязаны стоять последними"
    assert any(d.published is None for d in dated) and dated[0].published is not None


def test_лимит_режет_одинаково(store):
    for limit in (1, 3, 7):
        sql = _answers(News(store, use_cache=False), ["digital twins", "agent"], limit)
        cache = _answers(News(store, use_cache=True), ["digital twins", "agent"], limit)
        assert cache == sql
        assert len(sql["digital twins"][0]) == limit


def test_проценты_и_подчёркивания_буквальны_в_снимке(store):
    """«50% growth_rate» — буквальная подстрока, а не «любые символы»."""
    news = News(store, use_cache=True)
    hits = news.search("50% growth_rate", limit=400)
    assert hits
    for d in hits:
        assert "50% growth_rate" in (d.title + " " + d.snippet).lower()
    # Заголовок «Rates up 50 growth rate» подстроке «50% growth_rate» не отвечает.
    assert all("50 growth rate" not in d.title.lower() or "50% growth_rate" in d.snippet
               for d in hits)


def test_прописные_в_кириллице_находятся_на_sqlite(store):
    """`lower()` SQLite не складывал кириллицу: «Квантовые» не находилось по «квантовые»."""
    for use_cache in (False, True):
        hits = News(store, use_cache=use_cache).search("квантовые компьютеры", limit=400)
        assert hits, f"use_cache={use_cache}: русские прописные не нашлись"
        assert all("квантовые компьютеры" in (d.title + " " + d.snippet).lower() for d in hits)


# --------------------------------------------------------------------------
# 2. Обновление снимка
# --------------------------------------------------------------------------


def test_снимок_видит_строки_из_другого_процесса(store, tmp_path):
    """Воркер пишет из своего контейнера: снимок дочитывает новое по TTL."""
    news = News(store, use_cache=True)
    before = news.search("nothing to see", limit=400)
    assert store.cache.loads == 1

    другой_процесс = NewsStore(f"sqlite:///{tmp_path / 'news.db'}")
    assert другой_процесс.add_many(_rows(30, seed=99, start=datetime(2026, 9, 20))) == 30

    # TTL не вышел — снимок прежний, базу не трогаем.
    assert news.search("nothing to see", limit=400) == before
    assert store.cache.checks == 1

    store.cache.invalidate()
    after = news.search("nothing to see", limit=400)
    assert len(after) > len(before)
    assert store.cache.merges == 1 and store.cache.loads == 1, "новые строки дочитаны, не перечитаны"
    assert _answers(news) == _answers(News(store, use_cache=False))
    другой_процесс.engine.dispose()


def test_сверка_без_новых_строк_не_перечитывает(store):
    news = News(store, use_cache=True)
    news.search("agent")
    store.cache.invalidate()
    news.search("agent")
    assert store.cache.checks == 2 and store.cache.loads == 1 and store.cache.merges == 0


def test_нулевой_ttl_сверяет_каждый_раз(store):
    store.cache.ttl = 0
    news = News(store, use_cache=True)
    news.search("agent")
    news.search("agent")
    assert store.cache.checks >= 2 and store.cache.loads == 1


def test_удаление_строк_перечитывает_всё(store):
    news = News(store, use_cache=True)
    было = {d.url for d in news.search("digital twins", limit=400)}
    жертва = next(iter(было))
    with Session(store.engine) as s:
        s.execute(delete(NewsItem).where(NewsItem.url == жертва))
        s.commit()
    store.cache.invalidate()
    стало = {d.url for d in news.search("digital twins", limit=400)}
    assert жертва not in стало and стало == было - {жертва}
    assert store.cache.loads == 2, "после удаления снимок обязан перечитаться целиком"


def test_собственная_запись_видна_сразу(store):
    news = News(store, use_cache=True)
    assert not news.search("совсем новая фраза")
    store.add_many([{"title": "Совсем новая фраза", "url": "https://news.test/new",
                     "published": datetime(2026, 9, 25), "source_name": "CNews",
                     "source_url": "f", "language": "ru", "trust_level": 2, "summary": ""}])
    assert [d.url for d in news.search("совсем новая фраза")] == ["https://news.test/new"]


def test_потолок_оставляет_самые_свежие(store):
    cache = NewsCache(store, max_rows=5)
    rows = cache.rows()
    assert len(rows) == 5
    with Session(store.engine) as s:
        newest = s.execute(select(NewsItem.url)
                           .order_by(NewsItem.published.desc().nulls_last(), NewsItem.id.desc())
                           .limit(5)).scalars().all()
    assert [r.url for r in rows] == newest
    # Дописали ещё свежее — потолок держится, новое вошло, старое вышло.
    store.add_many([{"title": "Newest", "url": "https://news.test/newest",
                     "published": datetime(2027, 1, 1), "source_name": "CNews",
                     "source_url": "f", "language": "en", "trust_level": 2, "summary": ""}])
    cache.invalidate()                    # свой кэш, не store.cache — сверяем вручную
    rows = cache.rows()
    assert len(rows) == 5 and rows[0].url == "https://news.test/newest"
    assert cache.stats()["в_базе"] == 401


# --------------------------------------------------------------------------
# 3. Потоки
# --------------------------------------------------------------------------


def test_холодный_старт_из_многих_потоков(store):
    """Шестнадцать потоков сразу: одна загрузка, у всех один ответ."""
    news = News(store, use_cache=True)
    эталон = _answers(News(store, use_cache=False), TERMS[:8])
    barrier = threading.Barrier(16)

    def worker(_):
        barrier.wait()
        return _answers(news, TERMS[:8])

    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(worker, range(16)))
    assert all(r == эталон for r in results)
    assert store.cache.loads == 1


def test_поиск_во_время_дописывания(store, tmp_path):
    """Дописывание из другого процесса при нулевом TTL: ни ошибок, ни рваных ответов."""
    store.cache.ttl = 0
    news = News(store, use_cache=True)
    другой_процесс = NewsStore(f"sqlite:///{tmp_path / 'news.db'}")
    stop = threading.Event()
    ошибки: list[BaseException] = []
    ответы: dict[int, list[int]] = {k: [] for k in range(6)}

    def reader(k: int):
        try:
            while not stop.is_set():
                ответы[k].append(len(news.search("nothing to see", limit=1000)))
                news.year_counts("digital twins", YEARS)
        except BaseException as exc:  # noqa: BLE001
            ошибки.append(exc)

    threads = [threading.Thread(target=reader, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for k in range(5):
        другой_процесс.add_many(_rows(20, seed=100 + k, start=datetime(2026, 9, 1)))
    stop.set()
    for t in threads:
        t.join(timeout=30)
    assert not ошибки, ошибки[:1]
    # Снимок только прирастает: у каждого потока число попаданий не убывает.
    for k, seq in ответы.items():
        assert seq == sorted(seq), f"поток {k}: ответы обязаны только расти: {seq}"
    assert any(len(set(seq)) > 1 for seq in ответы.values()), "дописывание не было замечено"
    assert _answers(news) == _answers(News(store, use_cache=False))
    другой_процесс.engine.dispose()


# --------------------------------------------------------------------------
# 4. Отказ базы
# --------------------------------------------------------------------------


def test_при_отказе_базы_отвечает_снимок(store):
    health.reset()
    news = News(store, use_cache=True)
    было = news.year_counts("digital twins", YEARS)
    NewsItem.__table__.drop(store.engine)
    store.cache.invalidate()
    assert news.year_counts("digital twins", YEARS) == было
    assert store.cache.degraded and store.cache.stale_answers == 1
    assert news.search("digital twins")
    assert health.tracker("news").stale_answers >= 1


def test_без_снимка_отказ_базы_это_none(store):
    health.reset()
    NewsItem.__table__.drop(store.engine)
    news = News(store, use_cache=True)
    assert news.year_counts("digital twins", YEARS) is None
    assert news.search("digital twins") == []
    assert news.recent_counts("digital twins") == {30: 0, 90: 0, 365: 0}
    assert health.tracker("news").failures >= 1
