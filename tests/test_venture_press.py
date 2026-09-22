"""Венчурная пресса: архив профильных изданий через WordPress REST. Без сети.

Зачем источник нужен. Замер 21.09.2026 на шести областях датасета методологов:
из ста сигналов организаторов 19 не находились ни одним источником, даже если
спросить их собственной формулировкой. Причина видна по доменам, на которые
ссылаются сами методологи: это профильные отраслевые издания. В научных
индексах их нет, в RSS-лентах видно последние два десятка заметок, а лента
агрегатора отдаёт только свежее окно — и живёт на дневном запасе адреса,
который стенд теряет от объёма (см. `sources/gnews.py`).

WordPress REST даёт то, чего не даёт ни лента, ни RSS: полнотекстовый поиск по
ВСЕМУ архиву издания, бесплатно и без ключа.

Здесь стережём четыре свойства:

* поиск идёт сразу по всем площадкам и склеивается без дублей;
* WP REST не умеет фразовый поиск (ищет по И со стеммингом), поэтому все слова
  фразы проверяются локально — иначе в пул попадут статьи «про что-то другое»;
* упавшая площадка не роняет запрос, но видна в реестре состояния;
* порядок документов повторяем — иначе один и тот же запрос даёт разный пул.
"""

from __future__ import annotations

import pytest

from ws.sources import health, venture_press
from ws.sources.venture_press import VenturePress, _strip_html, event_tag, looks_like_event


ПЛОЩАДКИ = (
    {"api": "https://one.test/wp-json/wp/v2/posts", "name": "Первое", "trust": 2},
    {"api": "https://two.test/wp-json/wp/v2/posts", "name": "Второе", "trust": 3},
)


def пост(wp_id: int, date: str, title: str, excerpt: str = "", link: str = ""):
    return {"id": wp_id, "date": f"{date}T10:00:00",
            "link": link or f"https://x.test/{wp_id}",
            "title": {"rendered": title}, "excerpt": {"rendered": f"<p>{excerpt or title}</p>"}}


class Ответ:
    status_code = 200

    def __init__(self, items):
        self._items = items

    def json(self):
        return self._items


@pytest.fixture(autouse=True)
def _чисто(monkeypatch, tmp_path):
    health.reset()
    monkeypatch.setattr(venture_press.time, "sleep", lambda _s: None)
    monkeypatch.setattr(venture_press.DiskCache, "dir", tmp_path, raising=False)
    yield
    health.reset()


def источник(tmp_path, ответы: dict, sites=ПЛОЩАДКИ, **kw) -> VenturePress:
    """`ответы` — {адрес: список постов или None (площадка молчит)}."""
    src = VenturePress(sites=sites, **kw)
    спрошено: list[tuple[str, str]] = []

    def fake_get(self, params):
        спрошено.append((self.api, (params or {}).get("search", "")))
        items = ответы.get(self.api)
        return None if items is None else Ответ(items)

    for site in src.sites:
        site.cache.dir = tmp_path
    type(src.sites[0])._get = fake_get             # заменяем сетевой слой
    src.спрошено = спрошено
    return src


@pytest.fixture(autouse=True)
def _вернуть_сеть():
    настоящий = venture_press._Site._get
    yield
    venture_press._Site._get = настоящий


# --- склейка площадок ------------------------------------------------------

def test_ищем_сразу_по_всем_площадкам(tmp_path):
    src = источник(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Ayar Labs raises for co-packaged optics")],
        ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-08-01", "Co-packaged optics startup launches")],
    })

    docs = src.search("co-packaged optics", 10)

    assert [d.title for d in docs] == ["Ayar Labs raises for co-packaged optics",
                                       "Co-packaged optics startup launches"]
    assert {d.extra["outlet"] for d in docs} == {"Первое", "Второе"}


def test_одна_и_та_же_статья_не_дублируется(tmp_path):
    общая = пост(1, "2026-09-10", "Co-packaged optics ramps", link="https://x.test/one")
    src = источник(tmp_path, {ПЛОЩАДКИ[0]["api"]: [общая], ПЛОЩАДКИ[1]["api"]: [общая]})

    assert len(src.search("co-packaged optics", 10)) == 1


def test_уровень_доверия_берётся_у_площадки(tmp_path):
    src = источник(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Co-packaged optics ramps")],
        ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-09-09", "Co-packaged optics again")],
    })
    docs = src.search("co-packaged optics", 10)
    assert [d.trust_level for d in docs] == [2, 3]


# --- фразовый поиск делаем сами -------------------------------------------

def test_статья_без_всех_слов_фразы_отброшена(tmp_path):
    """WP REST ищет по И со стеммингом и отдаёт «оптику» без «co-packaged»."""
    src = источник(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Optics market grows", "nothing about packaging"),
                             пост(2, "2026-09-09", "Co-packaged optics in AI clusters")],
        ПЛОЩАДКИ[1]["api"]: [],
    })

    docs = src.search("co-packaged optics", 10)

    assert [d.title for d in docs] == ["Co-packaged optics in AI clusters"]


def test_слово_из_лида_тоже_засчитывается(tmp_path):
    src = источник(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Ayar Labs raises $150M",
                                   "the co-packaged optics startup closed a round")],
        ПЛОЩАДКИ[1]["api"]: [],
    })
    assert len(src.search("co-packaged optics", 10)) == 1


def test_слишком_короткий_запрос_в_сеть_не_идёт(tmp_path):
    src = источник(tmp_path, {})
    assert src.search("ai", 10) == []
    assert src.спрошено == []


# --- отказы и повторяемость ------------------------------------------------

def test_упавшая_площадка_не_роняет_запрос_и_видна_в_реестре(tmp_path):
    src = источник(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: None,                       # молчит
        ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-09-09", "Co-packaged optics again")],
    })

    docs = src.search("co-packaged optics", 10)

    assert len(docs) == 1
    assert src.health.failures == 1 and src.health.attempts == 2
    assert src.health.state == "частично"


def test_ответ_не_списком_считается_отказом(tmp_path):
    """Площадка может отдать страницу ошибки с кодом 200 — это не статьи."""
    src = источник(tmp_path, {ПЛОЩАДКИ[0]["api"]: {"code": "rest_no_route"},
                              ПЛОЩАДКИ[1]["api"]: []})
    assert src.search("co-packaged optics", 10) == []
    assert src.health.failures == 1


def test_порядок_документов_повторяем(tmp_path):
    ответы = {ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Co-packaged optics one"),
                                    пост(3, "2026-09-10", "Co-packaged optics three")],
              ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-09-10", "Co-packaged optics two")]}
    первый = [d.url for d in источник(tmp_path, ответы).search("co-packaged optics", 10)]
    второй = [d.url for d in источник(tmp_path, ответы).search("co-packaged optics", 10)]
    assert первый == второй


def test_повтор_запроса_берётся_из_кэша(tmp_path):
    src = источник(tmp_path, {ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Co-packaged optics one")],
                              ПЛОЩАДКИ[1]["api"]: []})
    src.search("co-packaged optics", 10)
    было = len(src.спрошено)
    src.search("co-packaged optics", 10)
    assert len(src.спрошено) == было


# --- мелочи ----------------------------------------------------------------

def test_разметка_и_сущности_убираются():
    assert _strip_html("<p>Ayar&#8217;s optics &amp; more</p>") == "Ayar’s optics & more"


def test_ряда_по_годам_у_источника_нет(tmp_path):
    """Он и не должен его давать: в признаки модели источник не входит."""
    src = источник(tmp_path, {})
    assert src.year_counts("co-packaged optics", [2025, 2026]) == {2025: 0, 2026: 0}


# --- предохранитель: медленная площадка не задерживает запрос --------------
#
# Что случилось при первом замере 21.09.2026: одна площадка перестала отвечать,
# общий сетевой помощник терпеливо ждал двадцать секунд и повторял трижды, и
# тридцать поисковых фраз превратились в десятки минут ожидания. Для источника,
# который задуман как ДОПОЛНЕНИЕ к остальным, это недопустимо: лучше собрать
# меньше, чем задержать ответ жюри.


def test_площадка_после_серии_отказов_выключается(tmp_path, monkeypatch):
    monkeypatch.setattr(venture_press, "SITE_FAILS", 2)
    src = источник(tmp_path, {ПЛОЩАДКИ[0]["api"]: None, ПЛОЩАДКИ[1]["api"]: None})

    for i in range(6):
        src.search(f"фраза номер {i}", 10)

    # По два отказа на площадку — дальше в сеть не ходим вовсе.
    assert len(src.спрошено) == 4
    assert all(site.off for site in src.sites)


def test_ожившая_площадка_снова_в_строю(tmp_path, monkeypatch):
    """Счётчик отказов сбрасывается ответом, иначе редкие сбои копятся годами."""
    monkeypatch.setattr(venture_press, "SITE_FAILS", 2)
    ответы = {ПЛОЩАДКИ[0]["api"]: None, ПЛОЩАДКИ[1]["api"]: []}
    src = источник(tmp_path, ответы)

    src.search("первая фраза", 10)                 # первая площадка отказала
    ответы[ПЛОЩАДКИ[0]["api"]] = [пост(1, "2026-09-10", "Co-packaged optics one")]
    src.search("co-packaged optics", 10)           # и тут же ответила

    assert not src.sites[0].off and src.sites[0]._fails == 0


def test_выключенная_площадка_не_мешает_остальным(tmp_path, monkeypatch):
    monkeypatch.setattr(venture_press, "SITE_FAILS", 1)
    src = источник(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: None,
        ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-09-09", "Co-packaged optics again")]})

    src.search("первая фраза", 10)
    docs = src.search("co-packaged optics", 10)

    assert src.sites[0].off
    assert [d.title for d in docs] == ["Co-packaged optics again"]


# --------------------------------------------------------------------------
# Событийный обход: второй механизм сбора рядом с тематическим
#
# Зачем он появился. Замер 21.09.2026 на финтехе: из семнадцати сигналов
# методологов в собранном корпусе присутствовали девять, а у семи из восьми
# отсутствующих не было ни названия концепта, ни единого упоминания
# компаний-исполнителей. При этом в прессе они есть, и находятся мгновенно:
# «Armilla AI raises capacity to $25m», «Corsound AI, IngenID partnership
# unites biometric voice intelligence offerings». Разница в том, ЧЕМ мы
# спрашиваем. Мы спрашиваем тематическими фразами, которые придумала модель
# («onboarding protection», «onchain scoring»), а пресса пишет событиями и
# своими словами («raises», «launches», «partnership»). Датасет методологов
# собран ровно из этой популяции — из недавних венчурных событий области.
#
# Отсюда второй механизм: не «принеси документы по фразе X», а «принеси
# недавние раунды, запуски и партнёрства в этой области». Здесь стережём,
# что он остаётся общим (знает грамматику заголовка, а не отрасль), не
# приносит вместо событий обзоры и не даёт одной редакции занять весь пул.


def события(tmp_path, ответы: dict, **kw):
    """Как `источник`, но запоминает ещё и полный набор заданных запросов."""
    return источник(tmp_path, ответы, **kw)


# --- чем именно спрашиваем -------------------------------------------------

def test_спрашиваем_область_плюс_событие(tmp_path):
    """Запрос событийного обхода — «область + слово события», а не фраза."""
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: [], ПЛОЩАДКИ[1]["api"]: []})

    src.events("fintech", 50)

    спрошено = sorted({q for _api, q in src.спрошено})
    assert спрошено == sorted(f"fintech {w}" for w in venture_press.EVENT_WORDS)
    # Каждая площадка получает весь набор: редакции разные, архивы тоже.
    assert len(src.спрошено) == len(venture_press.EVENT_WORDS) * len(ПЛОЩАДКИ)


def test_слова_события_описывают_три_жанра_а_не_отрасль():
    """Список общий для любой области: деньги, запуск, партнёрство."""
    слова = " ".join(venture_press.EVENT_WORDS)
    assert "raises" in слова and "funding" in слова and "stealth" in слова
    assert "launches" in слова
    assert "partnership" in слова
    # Ни одного отраслевого слова: иначе механизм работал бы для одной области.
    for отрасль in ("fintech", "robot", "bank", "payment", "biometric", "edge"):
        assert отрасль not in слова


@pytest.mark.parametrize("тег, ожидаем", [
    ("fintech", "fintech"),
    ("edge AI", "edge AI"),
    ("robotics innovations", "robotics"),        # «innovations» ничего не уточняет
    ("industrial AI solutions", "industrial AI"),
    ("computer vision quality control", "computer vision"),   # длиннее двух слов
])
def test_тег_области_чистится_и_укорачивается(тег, ожидаем):
    """Поиск идёт по И: каждое лишнее слово режет выдачу, ничего не уточняя."""
    assert event_tag(тег) == ожидаем


def test_без_области_событийный_обход_в_сеть_не_идёт(tmp_path):
    """«Принеси все раунды мира» натащило бы в пул чужую отрасль."""
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: [], ПЛОЩАДКИ[1]["api"]: []})
    assert src.events("solutions and technologies", 50) == []
    assert src.events("", 50) == []
    assert src.спрошено == []


# --- что приносим ----------------------------------------------------------

def test_событие_без_слов_нашей_фразы_всё_равно_берём(tmp_path):
    """Ради этого всё и затевалось.

    В заголовке «Armilla AI raises capacity to $25m» нет ни одного слова из
    наших тематических фраз — тематический поиск такую заметку отбрасывает,
    а это ровно тот документ, которого не хватало.
    """
    src = события(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Armilla AI raises capacity to $25m")],
        ПЛОЩАДКИ[1]["api"]: [],
    })

    assert [d.title for d in src.events("fintech", 50)] == ["Armilla AI raises capacity to $25m"]


def test_обзор_вместо_события_отброшен(tmp_path):
    """Поиск идёт по всему тексту статьи, и обзор рынка тоже «про запуски»."""
    src = события(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "What is fintech and why it matters",
                                   "a long read about the industry"),
                             пост(2, "2026-09-09", "Mento launches local currency stablecoin")],
        ПЛОЩАДКИ[1]["api"]: [],
    })

    assert [d.title for d in src.events("fintech", 50)] == ["Mento launches local currency stablecoin"]


@pytest.mark.parametrize("заголовок", [
    "Credora raised $8.5M in a seed round",          # другая форма глагола
    "Startup emerges from stealth with $12M",
    "Flagright announces partnership with a Nordic bank",
    "Catena unveils AI-native core banking",
    "Rekord acquires a payments licence",
])
def test_событие_узнаётся_в_любой_грамматической_форме(заголовок):
    """Издание пишет и «raises», и «raised»: стережём корни, а не словоформы."""
    assert looks_like_event(заголовок)


def test_заголовок_без_признаков_события_не_считается_событием():
    assert not looks_like_event("Why open banking still has no winners")
    assert not looks_like_event("Five questions about agentic commerce")


# --- как делим места между редакциями --------------------------------------

def test_большой_архив_не_занимает_весь_бюджет(tmp_path):
    """У платёжного издания под двести тысяч статей, у робототехнического — шесть.

    Простая склейка отдала бы весь бюджет пула одной редакции, и событийный
    обход области, где сильна маленькая редакция, вернул бы чужие заметки.
    """
    большая = [пост(i, "2026-09-10", f"Big outlet raises story {i}",
                     link=f"https://big.test/{i}") for i in range(20)]
    маленькая = [пост(100 + i, "2026-09-09", f"Small outlet raises story {i}",
                       link=f"https://small.test/{i}") for i in range(3)]
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: большая, ПЛОЩАДКИ[1]["api"]: маленькая})

    docs = src.events("fintech", 8)

    outlets = [d.extra["outlet"] for d in docs]
    assert len(docs) == 8
    assert outlets.count("Второе") == 3          # маленькая выбрала всё, что имела
    assert outlets[:2] == ["Первое", "Второе"]   # и делили мы по кругу, а не подряд


def test_событийный_обход_обрезается_по_бюджету(tmp_path):
    посты = [пост(i, "2026-09-10", f"Outlet raises story {i}", link=f"https://x.test/{i}")
             for i in range(30)]
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: посты, ПЛОЩАДКИ[1]["api"]: []})
    assert len(src.events("fintech", 5)) == 5


def test_внутри_площадки_свежие_сверху(tmp_path):
    """Событийный обход тем и ценен, что приносит недавнее."""
    src = события(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: [пост(1, "2024-01-10", "Old outlet raises story", link="https://x.test/old"),
                             пост(2, "2026-09-10", "New outlet raises story", link="https://x.test/new")],
        ПЛОЩАДКИ[1]["api"]: [],
    })
    assert [d.published for d in src.events("fintech", 50)] == ["2026-09-10", "2024-01-10"]


def test_одна_и_та_же_статья_в_событиях_не_дублируется(tmp_path):
    """Одно событие находится сразу по нескольким словам — и на двух площадках."""
    общая = пост(1, "2026-09-10", "Mento raises and launches", link="https://x.test/one")
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: [общая], ПЛОЩАДКИ[1]["api"]: [общая]})
    assert len(src.events("fintech", 50)) == 1


def test_порядок_событий_повторяем(tmp_path):
    ответы = {ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "One raises money", link="https://x.test/1"),
                                    пост(3, "2026-09-10", "Three raises money", link="https://x.test/3")],
              ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-09-10", "Two raises money", link="https://x.test/2")]}
    первый = [d.url for d in события(tmp_path, ответы).events("fintech", 50)]
    второй = [d.url for d in события(tmp_path, ответы).events("fintech", 50)]
    assert первый == второй


# --- отказы ----------------------------------------------------------------

def test_упавшая_площадка_не_роняет_событийный_обход(tmp_path):
    src = события(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: None,                       # молчит
        ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-09-09", "Mento raises seed round")],
    })

    docs = src.events("fintech", 50)

    assert [d.title for d in docs] == ["Mento raises seed round"]
    assert src.health.failures and src.health.state == "частично"


def test_события_и_фразы_кэшируются_раздельно(tmp_path):
    """Ключи разные, иначе событийный обход подменял бы тематический поиск."""
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Mento raises seed round")],
                             ПЛОЩАДКИ[1]["api"]: []})
    src.events("fintech", 50)
    было = len(src.спрошено)
    src.search("fintech", 10)
    assert len(src.спрошено) > было


def test_обход_прекращается_по_сроку(tmp_path, monkeypatch):
    """Медленная редакция не имеет права съесть бюджет времени всего сбора.

    Замер 21.09.2026: одна крупная площадка отвечала на полнотекстовый поиск
    по своему двухсоттысячному архиву десятками секунд. Задания, до которых
    очередь дошла позже срока, пропускаются — обход дополняет остальные
    источники, а не заменяет их.
    """
    часы = iter([0.0] + [100.0] * 500)          # первое чтение — старт, дальше «поздно»
    monkeypatch.setattr(venture_press, "EVENT_DEADLINE_S", 1.0)
    monkeypatch.setattr(venture_press.time, "monotonic", lambda: next(часы))
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: [пост(1, "2026-09-10", "Mento raises seed round")],
                             ПЛОЩАДКИ[1]["api"]: []})

    assert src.events("fintech", 50) == []
    assert src.спрошено == []


# --- словарь области: событие ищут не только тегом направления --------------
#
# Тег направления — одно слово, и поиск по И требует, чтобы оно стояло в
# тексте статьи. Половина профильных изданий так не пишет: заметка
# блокчейн-издания о запуске локального стейблкоина слова «финтех» не
# содержит ни разу, хотя это в точности событие нашей области. Поэтому кроме
# тега событиями спрашивается собственный словарь области — самые частые
# содержательные слова её же поисковых фраз.


def test_словарь_области_берётся_из_поисковых_фраз():
    фразы = ["stablecoin settlement rails", "tokenized deposits",
             "stablecoin yield", "settlement finality", "agentic payments"]
    assert venture_press.area_anchors("fintech", фразы, 2) == ["settlement", "stablecoin"]


def test_словарь_не_повторяет_тег_и_служебные_слова():
    фразы = ["edge AI inference platforms", "edge AI inference solutions",
             "new edge technologies", "edge AI chiplets"]
    # «edge» и «AI» — уже в теге, «platforms», «solutions», «technologies»,
    # «new» — служебные: в запрос по И они добавляют слово, но не смысл.
    assert venture_press.area_anchors("edge AI", фразы, 3) == ["inference", "chiplets"]


def test_словарь_повторяем_при_равной_частоте():
    фразы = ["alpha beta", "beta alpha", "gamma delta", "delta gamma"]
    assert (venture_press.area_anchors("x", фразы, 4)
            == venture_press.area_anchors("x", фразы, 4)
            == ["alpha", "beta", "delta", "gamma"])


def test_без_фраз_спрашиваем_только_тегом(tmp_path):
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: [], ПЛОЩАДКИ[1]["api"]: []})
    src.events("fintech", 50)
    assert sorted({q for _a, q in src.спрошено}) == sorted(f"fintech {w}"
                                                           for w in venture_press.EVENT_WORDS)


def test_якоря_спрашиваются_словами_события(tmp_path, monkeypatch):
    monkeypatch.setattr(venture_press, "EVENT_ANCHORS", 2)
    src = события(tmp_path, {ПЛОЩАДКИ[0]["api"]: [], ПЛОЩАДКИ[1]["api"]: []})

    src.events("fintech", 50, terms=["stablecoin settlement rails", "stablecoin yield",
                                     "settlement finality"])

    спрошено = {q for _a, q in src.спрошено}
    for anchor in ("settlement", "stablecoin"):
        for word in venture_press.EVENT_ANCHOR_WORDS:
            assert f"{anchor} {word}" in спрошено


def test_первое_внедрение_тоже_событие():
    """«Банк внедряет распознавание X» — тот же жанр сигнала, что и раунд."""
    assert looks_like_event("UnionDigital Bank Implements iProov Liveness Detection")
    assert looks_like_event("Nordic lender adopts on-device risk scoring")


def test_словарь_получает_места_после_тега(tmp_path, monkeypatch):
    """Запросы по самому направлению не должны терять глубину из-за словаря.

    Замер 21.09.2026: когда места в бюджете делились между всеми запросами
    поровну, пар становилось вдвое больше, на пару приходилось по два
    документа вместо пяти, и сбор в целом проигрывал. Поэтому сначала
    набираем по тегу, а словарём добираем остаток.
    """
    monkeypatch.setattr(venture_press, "EVENT_ANCHORS", 1)
    по_тегу = [пост(i, "2026-09-10", f"Fintech raises story {i}", link=f"https://t.test/{i}")
               for i in range(10)]
    по_словарю = [пост(100 + i, "2026-09-11", f"Payment launches story {i}",
                       link=f"https://a.test/{i}") for i in range(10)]

    def ответ(self, params):
        q = (params or {}).get("search", "")
        src.спрошено.append((self.api, q))
        return Ответ(по_тегу if q.startswith("fintech ") else по_словарю)

    src = источник(tmp_path, {})
    type(src.sites[0])._get = ответ

    docs = src.events("fintech", 12, terms=["payment rails", "payment fraud"])

    # Свежее у словаря, но первые места всё равно за тегом направления.
    assert [d.url.split("/")[2] for d in docs][:10] == ["t.test"] * 10
    assert len(docs) == 12


def test_площадка_отказывающая_через_раз_тоже_выключается(tmp_path, monkeypatch):
    """Подряд она не отказывает ни разу, а времени съедает больше всех.

    Замер 21.09.2026: крупная редакция отвечала на полнотекстовый поиск по
    своему двухсоттысячному архиву то за полсекунды, то за пределом таймаута.
    Предохранитель «три отказа ПОДРЯД» на ней не срабатывал никогда.
    """
    monkeypatch.setattr(venture_press, "SITE_FAILS", 3)
    monkeypatch.setattr(venture_press, "SITE_FAILS_TOTAL", 3)
    очередь = iter([None, [пост(1, "2026-09-10", "Ok raises money")]] * 6)
    src = источник(tmp_path, {}, sites=(ПЛОЩАДКИ[0],))

    def через_раз(self, params):
        src.спрошено.append((self.api, (params or {}).get("search", "")))
        items = next(очередь)
        return None if items is None else Ответ(items)

    type(src.sites[0])._get = через_раз

    for i in range(6):
        src.search(f"фраза номер {i}", 10)

    assert src.sites[0]._fails < venture_press.SITE_FAILS      # подряд не набралось
    assert src.sites[0].off                                    # а всего — набралось


def test_тег_спрашивает_ленту_а_словарь_архив(tmp_path, monkeypatch):
    """Запросу по направлению нужны свежие события, запросу по словарю — архив.

    Замер 21.09.2026: по запросу «credit raises» лента профильных изданий не
    доставала до заметки о раунде двухмесячной давности, а архив отдавал её
    первой — и это был как раз недостающий сигнал.
    """
    monkeypatch.setattr(venture_press, "EVENT_ANCHORS", 1)
    порядок: list[tuple[str, str]] = []
    src = источник(tmp_path, {}, sites=(ПЛОЩАДКИ[0],))

    def запомнить(self, params):
        порядок.append(((params or {}).get("search", ""), (params or {}).get("orderby", "—")))
        return Ответ([])

    type(src.sites[0])._get = запомнить
    src.events("fintech", 50, terms=["payment rails", "payment fraud"])

    по_тегу = {o for q, o in порядок if q.startswith("fintech ")}
    по_словарю = {o for q, o in порядок if q.startswith("payment ")}
    assert по_тегу == {"date"}
    assert по_словарю == {"—"}          # порядок задаёт сама площадка


def test_лента_и_архив_кэшируются_раздельно(tmp_path):
    """Один и тот же запрос с разной сортировкой — разные ответы."""
    src = источник(tmp_path, {ПЛОЩАДКИ[0]["api"]: [], ПЛОЩАДКИ[1]["api"]: []})
    site = src.sites[0]
    site.fetch("fintech raises", 50, by_date=True)
    было = len(src.спрошено)
    site.fetch("fintech raises", 50, by_date=False)
    assert len(src.спрошено) == было + 1


def test_без_бюджета_события_не_дублируются(tmp_path, monkeypatch):
    """Без потолка берём всё — но лента и архив пересекаются, и это один пул."""
    monkeypatch.setattr(venture_press, "EVENT_ANCHORS", 1)
    общая = пост(1, "2026-09-10", "Payment startup raises seed round",
                 link="https://x.test/one")
    src = источник(tmp_path, {ПЛОЩАДКИ[0]["api"]: [общая], ПЛОЩАДКИ[1]["api"]: [общая]})

    docs = src.events("fintech", 0, terms=["payment rails", "payment fraud"])

    assert [d.url for d in docs] == ["https://x.test/one"]


def test_выключенная_площадка_не_считается_отказавшей_на_каждом_термине(tmp_path, monkeypatch):
    """Площадка в паузе после отказов — не новый отказ в реестре состояния.

    На стенде 22.09.2026 три молчащие редакции давали «отказов 72–84 из 306»:
    каждая выключенная площадка засчитывалась отказавшей на каждом термине,
    и жюри читало жёлтое предупреждение при любом запросе.
    """
    monkeypatch.setattr(venture_press, "SITE_FAILS", 1)
    src = источник(tmp_path, {
        ПЛОЩАДКИ[0]["api"]: None,
        ПЛОЩАДКИ[1]["api"]: [пост(2, "2026-09-09", "Co-packaged optics again")]})
    src.search("первая фраза", 10)
    assert src.sites[0].off
    было = src.health.failures
    src.search("вторая фраза", 10)
    src.search("третья фраза", 10)
    assert src.health.failures == было, "выключенная площадка не добавляет отказов"


def test_у_площадки_свои_пауза_и_таймаут():
    src = venture_press.VenturePress(sites=(
        {"api": "https://a.example/wp-json/wp/v2/posts", "name": "A", "trust": 2, "gap": 1.0, "timeout": 35.0},
        {"api": "https://b.example/wp-json/wp/v2/posts", "name": "B", "trust": 3}))
    assert src.sites[0].gap == 1.0 and src.sites[0].timeout == 35.0
    assert src.sites[1].gap == venture_press.GAP_S and src.sites[1].timeout is None
