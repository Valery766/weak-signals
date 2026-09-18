"""Запасной поиск статьи по ядру имени кандидата (`sources/wikipedia.py`).

Профиль искался по точному полному имени, поэтому статья находилась у 3 имён
из 260 и правило зрелости «статья в Википедии старше 6 лет» почти не работало:
«anti money laundering (aml) frameworks» в Википедии нет, а «anti money
laundering» есть с 2005 года.

Тесты закрывают обе стороны правила: зрелые имена должны доходить до статьи, а
похожие по смыслу, но другие имена («collaborative robotics» → «Cobot») — не
должны, иначе живой сигнал уйдёт в исключённые как зрелый. Сеть не нужна:
подменяется `_http.get`, то есть единственная дверь коннектора наружу.
"""

from __future__ import annotations

import pytest

from ws.sources import wikipedia
from ws.sources.wikipedia import WikipediaSource, name_forms, same_words


# --- ядро имени и сравнение словоформ (без сети и без заглушек) -----------

@pytest.mark.parametrize("term, expected", [
    # скобочная аббревиатура и слово-обёртка в конце
    ("anti money laundering (aml) frameworks", "anti money laundering"),
    ("robo advisory services", "robo advisory"),
    ("adaptive control architecture", "adaptive control"),
    # висячее служебное слово после среза обёртки
    ("predictive maintenance using ai", "predictive maintenance"),
    # полная формулировка из скобок — тоже форма имени
    ("amrs (autonomous mobile robots)", "autonomous mobile robots"),
])
def test_core_form_is_offered(term, expected):
    assert expected in name_forms(term)


@pytest.mark.parametrize("term, forbidden", [
    # обёртка в начале меняет предмет: это не статья про цепочки поставок
    ("ai native supply chain security", "supply chain"),
    ("ai powered product quality control", "quality control"),
    # срезать больше половины имени нельзя: останется другая технология
    ("red team engine for ai", "red team"),
    ("optical interconnects for ai infrastructure", "optical interconnects"),
    # одно слово, оставшееся от обёрток, именем технологии не считается
    ("ai security framework", "security"),
])
def test_core_form_does_not_broaden_name(term, forbidden):
    assert forbidden not in name_forms(term)


def test_first_form_is_the_name_itself():
    assert name_forms("Open Banking")[0] == "Open Banking"


@pytest.mark.parametrize("a, b, ok", [
    ("anti money laundering", "Anti Money Laundering", True),   # регистр
    ("robo advisory", "Robo-Advisory", True),                   # дефис
    ("cobots", "Cobot", True),                                  # число
    ("collaborative robotics", "Cobot", False),                 # близко, но не то
    ("tokenization", "Payment tokenization", False),            # лишнее слово
])
def test_same_words(a, b, ok):
    assert same_words(a, b) is ok


# --- заглушка Википедии ---------------------------------------------------

class FakeWiki:
    """Википедия из словаря: заголовок → (состояние, статья).

    Состояния: `ok` — статья, `dab` — страница неоднозначностей, `redirect`
    ведёт на другой заголовок. Заглушка отвечает на четыре вида запросов
    коннектора (заголовки, «почти совпадение», обычный поиск, первая ревизия)
    и считает их — так видно, сколько запросов стоит правило.
    """

    def __init__(self, pages: dict, search: dict | None = None):
        self.pages = pages
        self.search = search or {}
        self.calls: list[str] = []

    def _resolve(self, title: str):
        # Википедия приводит первую букву заголовка к верхнему регистру сама
        # (ответ `normalized`), остальное — как есть.
        if title not in self.pages and title[:1].upper() + title[1:] in self.pages:
            title = title[:1].upper() + title[1:]
        seen = set()
        while title in self.pages and self.pages[title][0] == "redirect":
            if title in seen:
                break
            seen.add(title)
            title = self.pages[title][1]
        return title, self.pages.get(title)

    def get(self, url, params=None, **kw):
        if params is None:                      # pageviews REST — не проверяем
            self.calls.append("pageviews")
            return None
        if params.get("list") == "search":
            kind = "nearmatch" if params.get("srwhat") == "nearmatch" else "search"
            self.calls.append(f"{kind}:{params['srsearch']}")
            hits = self.search.get((kind, params["srsearch"]), [])
            return _Resp({"query": {"search": [{"title": t} for t in hits]}})
        titles = params.get("titles", "").split("|")
        self.calls.append("titles:" + params.get("prop", ""))
        if params.get("prop") == "revisions":
            title, page = self._resolve(titles[0])
            created = (page or ("", {}))[1].get("created") if page else None
            revs = [{"timestamp": created + "T00:00:00Z"}] if created else []
            return _Resp({"query": {"pages": [{"title": title, "revisions": revs}]}})
        out, redirects = [], []
        for t in titles:
            title, page = self._resolve(t)
            if title != t:
                redirects.append({"from": t, "to": title})
            if page is None:
                out.append({"title": title, "missing": True})
            elif page[0] == "dab":
                out.append({"title": title, "pageprops": {"disambiguation": ""}})
            else:
                body = page[1]
                out.append({"title": title, "pageid": 1, "pageprops": {},
                            "extract": body.get("extract", ""),
                            "langlinks": body.get("langlinks", [])})
        return _Resp({"query": {"pages": out, "redirects": redirects}})


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


class MemCache(dict):
    """Кэш профиля в памяти: тест не должен зависеть от каталога WS_DATA_DIR.

    Дисковый кэш живёт неделю и переживает запуск pytest, поэтому со вторым
    прогоном тесты начали бы читать ответы первого вместо заглушки.
    """

    def get(self, key):
        return dict.get(self, key)

    def set(self, key, value):
        self[key] = value


@pytest.fixture
def wiki(monkeypatch):
    """Подменяет сеть коннектора и отдаёт пару (источник, заглушка)."""

    def make(pages, search=None):
        fake = FakeWiki(pages, search)
        monkeypatch.setattr(wikipedia._http, "get", fake.get)
        src = WikipediaSource()
        src.cache = MemCache()
        return src, fake

    return make


# --- поведение profile() --------------------------------------------------

def test_article_found_by_core_of_the_name(wiki):
    """«anti money laundering (aml) frameworks» → статья 2005 года."""
    src, fake = wiki(
        pages={"Anti Money Laundering": ("redirect", "Anti–money laundering"),
               "Anti–money laundering": ("ok", {"created": "2005-08-11",
                                                "extract": "AML — набор мер."})},
        search={("nearmatch", "anti money laundering"): ["Anti Money Laundering"]},
    )
    p = src.profile("anti money laundering (aml) frameworks")
    assert p["exists_en"] is True
    assert p["title_en"] == "Anti–money laundering"
    assert p["created"] == "2005-08-11"
    # в профиле видно, по какой форме имени нашлась статья — это идёт в причину
    assert p["matched"] == "anti money laundering"
    assert p["match_kind"] == "search"


def test_number_of_last_word_is_tried(wiki):
    """«autonomous mobile robots» доходит до статьи «Autonomous robot»."""
    src, _ = wiki(pages={"autonomous mobile robot": ("redirect", "Autonomous robot"),
                         "Autonomous robot": ("ok", {"created": "2002-02-24"})})
    p = src.profile("amrs (autonomous mobile robots)")
    assert p["title_en"] == "Autonomous robot"
    assert p["match_kind"] == "core"


def test_close_but_different_name_is_rejected(wiki):
    """«collaborative robotics» ≠ «Cobot»: чужую статью не берём.

    Иначе правило зрелости исключит кандидата по возрасту чужой статьи, а
    ложное исключение стоит дороже пропущенного зрелого.
    """
    src, _ = wiki(pages={"Cobot": ("ok", {"created": "2011-08-31"})},
                  search={("nearmatch", "collaborative robotics"): ["Cobot"]})
    p = src.profile("collaborative robotics")
    assert p["exists_en"] is False
    assert p["url"] is None


def test_disambiguation_leads_to_qualified_article(wiki):
    """«tokenization» — страница неоднозначностей, статья живёт с уточнением."""
    src, _ = wiki(
        pages={"Tokenization": ("dab", {}),
               "Tokenization (data security)": ("ok", {"created": "2002-07-11"})},
        search={("search", "tokenization"): ["Tokenization",
                                             "Tokenization (data security)",
                                             "Lexical analysis"]},
    )
    p = src.profile("tokenization")
    assert p["title_en"] == "Tokenization (data security)"


def test_short_abbreviation_does_not_take_a_stranger_article(wiki):
    """Короткая аббревиатура на странице неоднозначностей статью не получает.

    «amrs» → «AMR» — это и антибиотикорезистентность, и счётчики; принимать
    такое совпадение нельзя.
    """
    src, fake = wiki(pages={"amrs": ("redirect", "AMR"), "AMR": ("dab", {})},
                     search={("search", "amrs"): ["AMR (disambiguation)"]})
    p = src.profile("amrs")
    assert p["exists_en"] is False
    assert not [c for c in fake.calls if c.startswith("search:")]


def test_early_term_has_no_article(wiki):
    """У зарождающегося имени статьи нет — и выдумывать её нечем."""
    src, _ = wiki(pages={}, search={})
    p = src.profile("proof of reserves attestations")
    assert p["exists_en"] is False and p["exists_ru"] is False
    assert p["pageviews_12m"] == 0 and p["created"] is None


def test_network_failure_is_silent_and_not_cached(wiki, monkeypatch):
    """Отказ сети не роняет пайплайн и не застывает в кэше на неделю."""
    src, fake = wiki(pages={})
    monkeypatch.setattr(wikipedia._http, "get", lambda *a, **kw: None)
    p = src.profile("agentic payments")
    assert p["exists_en"] is False and p["title_en"] is None
    # повторный вызов снова идёт в сеть: пустышка не закэширована
    calls = {"n": 0}

    def count(*a, **kw):
        calls["n"] += 1
        return None

    monkeypatch.setattr(wikipedia._http, "get", count)
    src.profile("agentic payments")
    assert calls["n"] >= 1


def test_search_is_not_called_for_long_descriptive_names(wiki):
    """Длинное описательное имя в поиск не идёт: это лишние запросы к API."""
    src, fake = wiki(pages={})
    src.profile("optimizing fleet planning with data driven algorithms")
    nearmatch = [c for c in fake.calls if c.startswith("nearmatch:")]
    assert nearmatch == ["nearmatch:optimizing fleet planning with data driven algorithms"]


# --- этап 1: пакетная проверка списка терминов (`ws/wiki.py`) -------------

def test_annotate_asks_by_titles_not_by_terms(tmp_path, monkeypatch):
    """Пакет считается по заголовкам: 50 в запросе — предел API.

    Раньше пакет считался по терминам (50 терминов × 2 формы = 100
    заголовков), и лишние формы API молча отбрасывал вместе с ответом
    «статьи нет».
    """
    from ws import wiki

    chunks: list[list[str]] = []

    def fake_batch(titles, client):
        chunks.append(list(titles))
        return {t: {"title": "Anti–money laundering", "extract": "AML."}
                for t in titles if t == "anti money laundering"}

    monkeypatch.setattr(wiki, "check_batch", fake_batch)
    monkeypatch.setattr(wiki.httpx, "Client", lambda **kw: _NoClient())
    terms = ["anti money laundering (aml) frameworks"] + [f"term {i}" for i in range(60)]
    out = wiki.annotate(terms, tmp_path / "wiki.json")

    assert chunks and all(len(c) <= wiki.MAX_TITLES for c in chunks)
    # статья нашлась по ядру имени, а не по полному имени кандидата
    assert out["anti money laundering (aml) frameworks"]["title"] == "Anti–money laundering"
    assert out["term 3"] == {}
    # результат лёг в кэш: повторный вызов в сеть не идёт
    chunks.clear()
    wiki.annotate(terms, tmp_path / "wiki.json")
    assert chunks == []


class _NoClient:
    """Клиент-пустышка: сам запрос делает подменённый `check_batch`."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_unread_article_is_not_cached_as_absence(wiki, monkeypatch):
    """Заголовок нашёлся, а страницу сеть не отдала — «статьи нет» не пишем.

    Иначе один сбой посреди прогона закрепил бы за зрелым термином нулевой
    признак зрелости на неделю вперёд — ровно до истечения кэша.
    """
    src, fake = wiki(pages={"Open banking": ("ok", {"created": "2014-04-07"})})
    real = fake.get

    def half_broken(url, params=None, **kw):
        if params and "extracts" in (params.get("prop") or ""):
            return None
        return real(url, params, **kw)

    monkeypatch.setattr(wikipedia._http, "get", half_broken)
    assert src.profile("open banking")["exists_en"] is False
    assert not src.cache                      # пусто: в кэш ничего не легло
    monkeypatch.setattr(wikipedia._http, "get", real)
    assert src.profile("open banking")["title_en"] == "Open banking"
