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
from ws.sources.venture_press import VenturePress, _strip_html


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


def источник(tmp_path, ответы: dict, **kw) -> VenturePress:
    """`ответы` — {адрес: список постов или None (площадка молчит)}."""
    src = VenturePress(sites=ПЛОЩАДКИ, **kw)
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
