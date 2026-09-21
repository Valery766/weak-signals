"""Покрытие сбора: русские формулировки, мягкая проверка фраз, вторая волна.

Почему эти правила вообще появились. Замер 20.09.2026 по шести областям
датасета методологов показал потолок конвейера: из ста сигналов организаторов
в собранных документах присутствовали 49. Разбор назвал три причины, и каждая
здесь закрыта тестом:

  * проверка фразы по индексам требовала ДОСЛОВНОГО совпадения и смотрела
    десять заголовков. Рыночные формулировки («co-packaged optics AI cluster»)
    в заголовке всегда разорваны предлогом, поэтому объявлялись несуществующими
    и в поиск не шли: из 159 предложенных фраз отсеялись 68, причём именно
    венчурных — оставались академические обороты;
  * Яндекс.Поиск и русские RSS-ленты стояли в сборе, но получали английский
    запрос, и отечественного материала в пуле не было;
  * искали только по фразам. Слабый сигнал живёт в истории компании, а имя
    компании из уже найденных заголовков — самый точный запрос к источнику.

Сети здесь нет: источники и индексы подменены списками.
"""

from __future__ import annotations

import pytest

from ws import llm as llm_mod
from ws import stage2
from ws.llm import (INDEX_MARKET, INDEX_SCIENCE, INDEX_WEB, SEED_TERMS_RU, index_hits,
                    mentions_phrase, phrase_pairs, phrase_words, remember_ru, ru_form, ru_forms)


# --------------------------------------------------------------------------
# 1. Проверка фразы по индексам: рыночная формулировка не обязана быть дословной


@pytest.mark.parametrize("text", [
    "Co-packaged optics AI cluster deployments double",      # дословно
    "Co-packaged optics ramp reshapes the AI cluster",       # порядок слов другой
    "AI cluster networking turns to co-packaged optics",     # фраза разорвана
])
def test_фраза_найдена_и_когда_слова_переставлены(text):
    assert mentions_phrase(text, "co-packaged optics AI cluster")


@pytest.mark.parametrize("text", [
    "Nvidia ships new switches for large clusters",          # нет «co-packaged optics»
    "Co-packaged optics enters volume production",           # нет «cluster»
])
def test_фраза_не_найдена_если_нет_хотя_бы_одного_слова(text):
    assert not mentions_phrase(text, "co-packaged optics AI cluster")


def test_выдуманная_фраза_не_подтверждается():
    """Смягчение не отменяет защиту: выдумка всеми словами сразу не встречается."""
    text = "Quantum computing meets the power grid in a new pilot"
    assert not mentions_phrase(text, "quantum grid teleportation")


def test_фраза_из_одного_слова_проверяется_только_дословно():
    """Иначе проверка вырождается: одно слово найдётся где угодно."""
    assert mentions_phrase("Machine unlearning goes to production", "machine unlearning")
    assert not mentions_phrase("Unlearning is discussed", "machine unlearning")


def test_служебные_слова_фразы_не_требуются():
    assert phrase_words("confidential computing at the edge") == ["confidential", "computing", "edge"]


class FakeYear:
    """Индекс публикаций: ряд по годам для известных фраз."""

    def __init__(self, known: dict[str, int]):
        self.known = known
        self.asked: list[str] = []

    def year_counts(self, term, years):
        self.asked.append(term)
        return {y: 0 for y in years} | {years[-1]: self.known.get(term.lower(), 0)}


class FakeIndex:
    """Новостной или веб-индекс: документы по запросу."""

    def __init__(self, docs_by_query: dict[str, list]):
        self.docs = docs_by_query
        self.asked: list[str] = []

    def search(self, term, limit=20):
        self.asked.append(term)
        return list(self.docs.get(term, []))[:limit]


def test_новостной_индекс_подтверждает_разорванную_фразу(doc):
    """Ради этого проверка и смягчена: в заголовке фраза стоит с предлогом."""
    science = FakeYear({})
    market = FakeIndex({"liquid cooling AI rack": [
        doc("Liquid cooling for AI racks goes mainstream"),
        doc("Data centre power bills climb"),
    ]})

    hits = index_hits("liquid cooling AI rack",
                      {INDEX_SCIENCE: science, INDEX_MARKET: market})

    assert hits == {INDEX_MARKET: 1}


def test_веб_индекс_спрашивают_последним_и_по_русски(doc):
    """Платный индекс получает тот запрос, которым мы потом пойдём за документами."""
    remember_ru("sovereign AI cloud", "суверенное ИИ-облако")
    science, market = FakeYear({}), FakeIndex({})
    web = FakeIndex({"суверенное ИИ-облако": [doc("Суверенное ИИ-облако для госсектора",
                                                  language="ru")]})

    hits = index_hits("sovereign AI cloud",
                      {INDEX_SCIENCE: science, INDEX_MARKET: market, INDEX_WEB: web})

    assert hits == {INDEX_WEB: 1}
    assert web.asked == ["суверенное ИИ-облако"]


def test_веб_индекс_не_верит_полной_странице_ответов(doc):
    """Веб-поиск отдаёт страницу ссылок на любой запрос, даже бессмысленный.

    Замер 20.09.2026: «quantum grid teleportation» вернул восемь ссылок — про
    квантовую телепортацию и про релейную защиту сети порознь. Считать такой
    ответ подтверждением — значит подтвердить что угодно, поэтому страницы
    проверяются так же, как заголовки ленты.
    """
    science, market = FakeYear({}), FakeIndex({})
    web = FakeIndex({"quantum grid teleportation": [
        doc("Quantum routing with teleportation"),
        doc("Adaptability analysis of transmission grid protection"),
    ]})

    hits = index_hits("quantum grid teleportation",
                      {INDEX_SCIENCE: science, INDEX_MARKET: market, INDEX_WEB: web})

    assert hits == {} and web.asked == ["quantum grid teleportation"]


def test_веб_индекс_не_трогаем_когда_фразу_уже_подтвердили(doc):
    """Каждое обращение к нему стоит денег, и лишним оно быть не должно."""
    science = FakeYear({"machine unlearning": 42})
    market, web = FakeIndex({}), FakeIndex({})

    hits = index_hits("machine unlearning",
                      {INDEX_SCIENCE: science, INDEX_MARKET: market, INDEX_WEB: web})

    assert hits == {INDEX_SCIENCE: 42}
    assert market.asked == [] and web.asked == []


# --------------------------------------------------------------------------
# 2. Русские формулировки фраз


def test_пары_фраз_разбираются_и_старый_формат_не_ломается():
    pairs = phrase_pairs([{"phrase": "agentic payments", "phrase_ru": "агентные платежи"},
                          "tokenized deposits"])
    assert pairs == [("agentic payments", "агентные платежи"), ("tokenized deposits", "")]


def test_русская_формулировка_запоминается_и_берётся_из_заготовки():
    remember_ru("optical circuit switching datacenter", "оптическая коммутация в ЦОД")
    assert ru_form("Optical circuit switching datacenter") == "оптическая коммутация в ЦОД"
    # Фраза из заготовки области переводится и без ответа модели.
    assert ru_form("machine unlearning") == SEED_TERMS_RU["machine unlearning"]
    assert ru_form("невиданная фраза") == ""


def test_перевод_без_кириллицы_не_запоминается():
    """Модель иногда отвечает эхом английской фразы — это не перевод."""
    remember_ru("kv cache offloading", "kv cache offloading")
    assert ru_form("kv cache offloading") == ""


def test_список_русских_формулировок_без_дублей_и_пустых():
    remember_ru("a b", "фраза"), remember_ru("c d", "фраза"), remember_ru("e f", "другая")
    assert ru_forms(["a b", "c d", "e f", "нет такой"]) == ["фраза", "другая"]


# --------------------------------------------------------------------------
# 3. Сбор документов: какой источник каким языком спрашивают


class Recorder:
    """Источник, который запоминает запросы и отдаёт по документу на запрос.

    Ссылка выводится из самого запроса, а не из счётчика обращений: иначе
    повторный сбор давал бы другие ссылки и проверить повторяемость порядка
    было бы нечем.
    """

    def __init__(self, doc, name):
        self.doc = doc
        self.name = name
        self.queries: list[str] = []

    def search(self, term, limit=20):
        self.queries.append(term)
        slug = "".join(ch if ch.isalnum() else "-" for ch in term)
        return [self.doc(f"{self.name}: {term}", url=f"https://{self.name}.test/{slug}")]


@pytest.fixture
def sources(doc):
    return {k: Recorder(doc, k) for k in ("gnews", "news", "techcrunch", "yandex", "openalex")}


def test_русские_источники_спрашивают_и_по_русски(sources, monkeypatch):
    """Русские источники получают русскую формулировку ДОПОЛНИТЕЛЬНО к английской.

    Сначала русский запрос ставили ВМЕСТО английского — чтобы не платить
    дважды. Замер 21.09.2026 показал, что это ошибка: присутствие сигналов
    организаторов в собранных документах без русских формулировок было ВЫШЕ
    (47 из 100 против 44). Причина простая — сигналы живут в англоязычных
    венчурных новостях, и русский индекс по-русски их не находит; зато
    Яндекс.Поиск по английской фразе находит профильные издания, которых нет
    ни в ленте, ни в индексах. Русская формулировка при этом нужна сама по
    себе: она приносит отечественный материал (CNews, TAdviser, Хабр, vc.ru),
    которого требует ТЗ. Поэтому спрашиваем обе, а не выбираем.

    В плане сбора английский запрос стоит первым: когда бюджет платного
    коннектора кончается, выполненными остаются те задания, что ушли в пул
    потоков раньше.
    """
    monkeypatch.setattr(llm_mod, "_ru_forms", {"grid forming inverter": "сетеобразующий инвертор"})

    stage2.harvest(sources, ["grid forming inverter", "solid state transformer"], 2025)

    # Порядок запросов задают потоки, поэтому сравниваем составы.
    assert sorted(sources["yandex"].queries) == sorted(["grid forming inverter",
                                                        "solid state transformer",
                                                        "сетеобразующий инвертор"])
    # Локальная база лент бесплатна — спрашиваем так же оба языка.
    assert sorted(sources["news"].queries) == sorted(["grid forming inverter",
                                                      "solid state transformer",
                                                      "сетеобразующий инвертор"])
    # Английские источники русского запроса не видят.
    assert sorted(sources["openalex"].queries) == sorted(["grid forming inverter",
                                                          "solid state transformer"])


def test_готовые_русские_формулировки_можно_передать_явно(sources):
    stage2.harvest(sources, ["grid forming inverter"], 2025, terms_ru=["сетеобразующий инвертор"])
    assert sorted(sources["yandex"].queries) == sorted(["grid forming inverter",
                                                        "сетеобразующий инвертор"])


def test_венчурные_хвосты_только_у_первых_терминов(sources, monkeypatch):
    """У Google News дневной запас обращений, и тратить его на хвосты нельзя."""
    monkeypatch.setattr(stage2, "VENTURE_TERMS", 2)
    monkeypatch.setattr(stage2, "WAVE2", {})

    stage2.harvest(sources, ["термин один", "термин два", "термин три"], 2025)

    хвосты = sorted(q for q in sources["gnews"].queries if q.endswith(stage2.VENTURE_SUFFIXES))
    assert хвосты == sorted(["термин один startup", "термин один launches",
                             "термин два startup", "термин два launches"])


def test_порядок_документов_повторяем_и_новости_впереди(sources):
    """Кэш ответов модели без стабильного порядка бесполезен, а демо — неповторяемо."""
    first = [d.title for d in stage2.harvest(sources, ["термин"], 2025)]
    second = [d.title for d in stage2.harvest(sources, ["термин"], 2025)]
    assert first == second
    assert first[0].startswith("gnews:") and first[-1].startswith("openalex:")


# --------------------------------------------------------------------------
# 4. Вторая волна: имена компаний из найденных заголовков


def test_имя_компании_берётся_из_венчурного_заголовка(doc):
    docs = [doc("Israeli startup Cyata emerges from stealth with $8.5M"),
            doc("Multiverse Computing raises $570M at $1.7B valuation")]
    assert stage2.harvest_names(docs) == ["Cyata", "Multiverse Computing"]


def test_заголовок_в_title_case_не_считается_именем(doc):
    """Заглавная буква ничего не доказывает — доказывает пул.

    Слово, которое где-нибудь встречается со строчной буквы, именем собственным
    не считается: иначе во вторую волну ушёл бы запрос «Liquid Cooling Startup».
    """
    docs = [doc("Liquid Cooling Startup Vertiv Raises $40M"),
            doc("liquid cooling for racks", snippet="a cooling startup explains")]
    assert stage2.harvest_names(docs) == ["Vertiv"]


def test_слова_самого_направления_именем_не_считаются(doc):
    docs = [doc("AI Infrastructure Launches Reshape The Market", snippet="ai infrastructure")]
    assert stage2.harvest_names(docs, ["AI infrastructure"]) == []


def test_часто_упоминаемое_имя_во_вторую_волну_не_идёт(doc, monkeypatch):
    """Крупный вендор — фон выдачи; слабый сигнал живёт у компании из двух заметок."""
    monkeypatch.setattr(stage2, "WAVE2_MAX_MENTIONS", 2)
    docs = [doc("Nvidia launches new switch"), doc("Cornelis raises $50M")]
    docs += [doc(f"Отчёт {i}", snippet="Nvidia everywhere") for i in range(3)]
    assert stage2.harvest_names(docs) == ["Cornelis"]


def test_заголовок_без_венчурного_глагола_имени_не_даёт(doc):
    assert stage2.harvest_names([doc("Why AI clusters need better networking")]) == []


def test_вторая_волна_ищет_найденные_имена_и_добавляет_документы(doc, monkeypatch):
    """Имя компании — самый точный запрос, какой можно задать источнику."""
    monkeypatch.setattr(stage2, "WAVE2", {"gnews": 5})

    class Wave(Recorder):
        def search(self, term, limit=20):
            self.queries.append(term)
            if term == "термин":
                return [self.doc("Cornelis raises $50M for AI fabric",
                                 url="https://n.test/1")]
            if term == "Cornelis":
                return [self.doc("Cornelis ships Omni-Path fabric", url="https://n.test/2")]
            return []

    src = {"gnews": Wave(doc, "gnews")}
    docs = stage2.harvest(src, ["термин"], 2025)

    assert "Cornelis" in src["gnews"].queries
    assert {d.title for d in docs} == {"Cornelis raises $50M for AI fabric",
                                       "Cornelis ships Omni-Path fabric"}


def test_потолок_платного_индекса_открывается_на_каждый_запрос(monkeypatch):
    """Сервис живёт долго, а потолок нужен на запрос, не на четверть часа."""
    class Web:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    web = Web()
    monkeypatch.setattr(llm_mod, "probe_sources", lambda: {INDEX_WEB: web})
    llm_mod.reset_web_probe()
    llm_mod.reset_web_probe()
    assert web.resets == 2


def test_отсутствие_платного_индекса_не_роняет_разбор(monkeypatch):
    monkeypatch.setattr(llm_mod, "probe_sources", dict)
    llm_mod.reset_web_probe()


# --------------------------------------------------------------------------
# 5. Широкий список фраз: кому какие вопросы задаём
#
# Замер 21.09.2026 на шести областях датасета методологов: на одних и тех же
# источниках и глубинах двадцать фраз дали присутствие 34 сигналов
# организаторов из ста, шестьдесят восемь — 47. То есть потолок конвейера
# задавала не глубина выдачи, а то, что про целые подобласти направления мы
# не спрашивали вовсе. Но фраза стоит разного: бесплатному индексу — один
# быстрый запрос, Google News — обращение из дневного запаса адреса,
# Яндекс.Поиску — 0,49 ₽. Отсюда два списка.


def test_широкий_список_идёт_только_в_бесплатные_индексы(sources, monkeypatch):
    monkeypatch.setattr(stage2, "WAVE2", {})
    monkeypatch.setattr(stage2, "HARVEST_TERM_LIMIT",
                        {"gnews": 0, "yandex": 1, "github": 1, "news": 1})
    узкие = ["термин один"]
    широкие = ["термин один", "термин два", "термин три"]

    stage2.harvest(sources, узкие, 2025, terms_ru=[], terms_wide=широкие)

    # Бесплатной ленте лишняя фраза стоит одного быстрого запроса — берёт всё.
    assert sorted(sources["techcrunch"].queries) == sorted(широкие)
    # Платный веб-поиск — только начало списка.
    assert sources["yandex"].queries == ["термин один"]
    # У ленты свой план (см. ниже), широкими фразами её не грузим.
    assert "термин три" not in sources["gnews"].queries


def test_научные_индексы_получают_узкий_список(sources, monkeypatch):
    """OpenAlex и arXiv в число бесплатных не входят: фраза стоит 10 кредитов.

    Замер вклада 21.09.2026: из ста сигналов организаторов на документах
    OpenAlex и arXiv держатся пятеро, и все пятеро получены прогонами, где у
    науки был ровно узкий список. Обратная проверка на финтехе, где широкий
    список у науки был: 59 фраз дали 312 научных документов вместо 99 у
    первых двадцати, а присутствие сигналов не изменилось (9 из 17 при любом
    срезе). Ширину списка окупают бесплатные источники, а не эти два —
    и 1 180 кредитов на запрос они не стоят.
    """
    monkeypatch.setattr(stage2, "WAVE2", {})
    monkeypatch.setattr(stage2, "OPENALEX_TERMS", 2)
    monkeypatch.setattr(stage2, "HARVEST_TERM_LIMIT",
                        dict(stage2.HARVEST_TERM_LIMIT) | {"openalex": 2, "arxiv": 2})
    sources["arxiv"] = sources["openalex"].__class__(sources["openalex"].doc, "arxiv")
    широкие = ["узкая одна", "узкая две", "широкая три", "широкая четыре"]

    stage2.harvest(sources, ["узкая одна", "узкая две"], 2025, terms_ru=[],
                   terms_wide=широкие)

    assert sorted(sources["openalex"].queries) == ["узкая две", "узкая одна"]
    assert sorted(sources["arxiv"].queries) == ["узкая две", "узкая одна"]


def test_узкие_фразы_всегда_в_начале_широкого_списка(sources, monkeypatch):
    """Источник с ограничением берёт начало списка, и там обязаны стоять
    фразы, проверенные по индексам, а не то, что модель придумала последним."""
    monkeypatch.setattr(stage2, "WAVE2", {})
    monkeypatch.setattr(stage2, "HARVEST_TERM_LIMIT", {"gnews": 0, "yandex": 2})

    stage2.harvest(sources, ["проверенная"], 2025, terms_ru=[],
                   terms_wide=["придуманная", "проверенная", "ещё одна"])

    # Порядок выполнения задают потоки, поэтому проверяем состав: в двух
    # местах платного источника оказалась проверенная фраза, а не хвост списка.
    assert set(sources["yandex"].queries) == {"проверенная", "придуманная"}


# --------------------------------------------------------------------------
# 6. План обращений к Google News
#
# Замер соседней сессии на боевой ВМ 20.09.2026: один пользовательский запрос
# делал 291 обращение к ленте, после чего Google закрывал адрес целиком.
# Поэтому список заданий ленте — это ПЛАН, обрезаемый по бюджету, а не «всё,
# что есть». Жёсткий потолок на все шаги сразу стоит в самом коннекторе.


def test_венчурный_поток_направления_идёт_в_ленту_первым():
    """Это единственное, чего не даёт никакой другой источник."""
    план = stage2.gnews_plan(["фраза один", "фраза два"], "финтех")
    assert план[:len(stage2.TOPIC_VENTURE)] == [f"финтех{suf}" for suf in stage2.TOPIC_VENTURE]


def test_план_ленты_обрезается_по_бюджету():
    план = stage2.gnews_plan([f"фраза {i}" for i in range(20)], "роботы", limit=7)
    assert len(план) == 7


def test_план_ленты_без_повторов_и_пустых():
    план = stage2.gnews_plan(["фраза", "фраза", "  "], "")
    assert план == ["фраза startup", "фраза launches", "фраза"] or план.count("фраза") == 1


def test_лента_получает_не_больше_бюджета_заданий(sources, monkeypatch):
    """Главное обещание правки: запас адреса на одном запросе не проедается."""
    monkeypatch.setattr(stage2, "HARVEST_GNEWS_JOBS", 6)
    monkeypatch.setattr(stage2, "WAVE2", {})

    stage2.harvest(sources, [f"фраза {i}" for i in range(20)], 2025, terms_ru=[],
                   terms_wide=[f"широкая {i}" for i in range(60)], topic="роботы")

    assert len(sources["gnews"].queries) == 6


def test_вторая_волна_отдаёт_ленте_только_самые_редкие_имена(doc, monkeypatch):
    """Остальные источники берут все имена: они бесплатны, лента — нет."""
    monkeypatch.setattr(stage2, "WAVE2", {"gnews": 5, "news": 5})
    monkeypatch.setattr(stage2, "WAVE2_GNEWS", 1)
    monkeypatch.setattr(stage2, "HARVEST_GNEWS_JOBS", 1)

    class Wave(Recorder):
        def search(self, term, limit=20):
            self.queries.append(term)
            if term.startswith("роботы"):
                return [self.doc("Cyata emerges from stealth with $8.5M",
                                 url="https://n.test/1"),
                        self.doc("Cornelis raises $50M for AI fabric",
                                 url="https://n.test/2")]
            return []

    src = {"gnews": Wave(doc, "gnews"), "news": Wave(doc, "news")}
    stage2.harvest(src, ["термин"], 2025, terms_ru=[], topic="роботы")

    имена_в_ленте = [q for q in src["gnews"].queries if q in ("Cyata", "Cornelis")]
    имена_в_лентах_rss = [q for q in src["news"].queries if q in ("Cyata", "Cornelis")]
    assert len(имена_в_ленте) == 1
    assert len(имена_в_лентах_rss) == 2


# --------------------------------------------------------------------------
# 7. Бюджет пула документов
#
# Широкий список фраз даёт полторы-две тысячи заголовков на область, а каждый
# из них — токены шага извлечения. Потолок держит обещание по времени ответа,
# но выбирать «лучшие» документы он не имеет права: оценку документа даёт
# модель, а не сбор.


def сделать(doc, key: str, n: int):
    return [(key, doc(f"{key} {i}", url=f"https://{key}.test/{i}")) for i in range(n)]


def test_бюджет_пула_раздаёт_места_по_кругу(doc):
    """Простая обрезка оставила бы один Google News и выбросила разнообразие
    подтверждений, за которое ТЗ ставит баллы."""
    pairs = сделать(doc, "gnews", 50) + сделать(doc, "openalex", 50) + сделать(doc, "epo", 4)
    kept = stage2.limit_pool(pairs, limit=20)

    по_источникам = {}
    for key, _ in kept:
        по_источникам[key] = по_источникам.get(key, 0) + 1
    assert len(kept) == 20
    assert по_источникам["epo"] == 4          # мало документов — взяли все
    assert по_источникам["gnews"] == по_источникам["openalex"] == 8


def test_бюджет_пула_ничего_не_трогает_когда_документов_мало(doc):
    pairs = сделать(doc, "gnews", 5)
    assert stage2.limit_pool(pairs, limit=900) == pairs


def test_бюджет_пула_даёт_повторяемый_порядок(doc):
    pairs = сделать(doc, "gnews", 30) + сделать(doc, "openalex", 30)
    assert stage2.limit_pool(pairs, limit=15) == stage2.limit_pool(pairs, limit=15)


# --------------------------------------------------------------------------
# 6. Событийный обход венчурной прессы: второй механизм сбора
#
# Замер 21.09.2026 на финтехе: из семнадцати сигналов методологов в собранном
# корпусе присутствовали девять, а у семи из восьми отсутствующих не было ни
# названия концепта, ни единого упоминания компаний-исполнителей. Упирались
# мы не в извлечение, а в СБОР. Причина — чем спрашиваем: мы ищем
# тематическими фразами, которые придумала модель, а пресса пишет событиями
# («raises», «launches», «partnership»). Датасет методологов набран ровно из
# этой популяции. Поэтому рядом с тематическим сбором стоит событийный обход,
# и здесь стережём, как он встроен: что его зовут, что он ничего не стоит
# новостной ленте и что найденные им компании уходят во вторую волну.


class Пресса:
    """Коннектор прессы с обоими механизмами: тематическим и событийным."""

    def __init__(self, doc, события: list | None = None):
        self.doc = doc
        self.фразы: list[str] = []
        self.области: list[str] = []
        self.события_лимит: int | None = None
        self._события = события or []

    def search(self, term, limit=20):
        self.фразы.append(term)
        return [self.doc(f"press: {term}", url=f"https://press.test/{abs(hash(term)) % 999}")]

    def events(self, topic, limit=0, terms=None):
        self.области.append(topic)
        self.события_лимит = limit
        self.фразы_обхода = list(terms or [])
        return list(self._события)[:limit or None]


def test_событийный_обход_зовут_тегом_направления(doc):
    пресса = Пресса(doc)
    stage2.harvest({"press": пресса}, ["voice AI agents"], 2025, topic="fintech")
    assert пресса.области == ["fintech"]


def test_без_тега_направления_обход_получает_главную_фразу(doc):
    """Разбор запроса тег не всегда даёт, а сбор всё равно должен работать."""
    пресса = Пресса(doc)
    stage2.harvest({"press": пресса}, ["voice AI agents"], 2025)
    assert пресса.области == ["voice AI agents"]


def test_события_попадают_в_пул(doc):
    пресса = Пресса(doc, события=[doc("Mento raises $10M for local stablecoins",
                                      url="https://press.test/mento")])
    docs = stage2.harvest({"press": пресса}, ["stablecoins"], 2025, topic="fintech")
    assert "Mento raises $10M for local stablecoins" in {d.title for d in docs}


def test_событийный_обход_не_стоит_ленте_ни_одного_обращения(doc):
    """Дневной запас обращений к ленте стенд теряет от объёма — растём не там.

    Событийный обход идёт только в прессу: план заданий ленты (`gnews_plan`)
    от него не меняется, а сверх плана лента получает лишь `WAVE2_GNEWS`
    самых редких имён второй волны — сколько бы компаний обход ни принёс.
    """
    пресса = Пресса(doc, события=[doc(f"Company{i} raises $10M", url=f"https://press.test/e{i}")
                                  for i in range(30)])
    лента = Recorder(doc, "gnews")

    stage2.harvest({"gnews": лента, "press": пресса}, ["stablecoins"], 2025, topic="fintech")

    план = stage2.gnews_plan(["stablecoins"], "fintech", stage2.HARVEST_GNEWS_JOBS)
    assert set(план) <= set(лента.queries)
    assert len(лента.queries) <= len(план) + stage2.WAVE2_GNEWS


def test_сколько_бы_событий_ни_нашли_лента_столько_же(doc):
    """Ровно то, что проверяет критерий приёмки: обращения к ленте не растут.

    Имена второй волны лента и так выбирает до потолка из собственной выдачи
    — так было и в замере, где ей досталось восемь имён. Событийный обход
    меняет, КАКИЕ имена уйдут в ленту, но не сколько.
    """
    class Венчурная(Recorder):
        """Лента, которая сама приносит достаточно венчурных заголовков."""

        def search(self, term, limit=20):
            self.queries.append(term)
            return [self.doc(f"Firm{i} raises a round", url=f"https://g.test/{i}")
                    for i in range(stage2.WAVE2_GNEWS + 2)]

    def обращений(события):
        лента = Венчурная(doc, "gnews")
        src = {"gnews": лента, "press": Пресса(doc, события=события)}
        stage2.harvest(src, ["stablecoins"], 2025, topic="fintech")
        return len(лента.queries)

    много = [doc(f"Company{i} raises $10M", url=f"https://press.test/e{i}") for i in range(30)]
    assert обращений(много) == обращений(много[:1]) == обращений([])


def test_компании_из_событий_уходят_во_вторую_волну(doc, monkeypatch):
    """Событийные заголовки — самый богатый источник имён для второй волны."""
    monkeypatch.setattr(stage2, "WAVE2", {"press": 5})
    пресса = Пресса(doc, события=[doc("Credora raises $8.5M for onchain ratings",
                                      url="https://press.test/credora")])

    stage2.harvest({"press": пресса}, ["термин"], 2025, topic="fintech")

    assert "Credora" in пресса.фразы


def test_коннектор_без_событийного_обхода_сбор_не_ломает(doc):
    """Реестр источников пропускает недоступные коннекторы — сбор обязан жить."""
    class Старая(Recorder):
        pass

    src = {"press": Старая(doc, "press")}
    assert stage2.harvest(src, ["термин"], 2025, topic="fintech")


def test_падение_событийного_обхода_не_роняет_запрос(doc):
    class Злая(Пресса):
        def events(self, topic, limit=0):
            raise RuntimeError("площадки молчат")

    src = {"press": Злая(doc)}
    assert stage2.harvest(src, ["термин"], 2025, topic="fintech")


def test_бюджет_событий_соблюдается(doc, monkeypatch):
    """Без потолка обход вытеснил бы из пула патенты, репозитории и русские страницы."""
    monkeypatch.setattr(stage2, "PRESS_EVENT_DOCS", 3)
    пресса = Пресса(doc, события=[doc(f"Company {i} raises money", url=f"https://press.test/e{i}")
                                  for i in range(20)])

    stage2.harvest({"press": пресса}, ["термин"], 2025, topic="fintech")

    assert пресса.события_лимит == 3


def test_вторая_волна_отдаёт_прессе_только_самые_редкие_имена(doc, monkeypatch):
    """Имя стоит прессе запроса к КАЖДОЙ площадке, а их полтора десятка.

    Ограничение не денежное, а по нагрузке на чужие редакции: восемь имён
    стоили бы больше сотни обращений сверх тематического поиска и событийного
    обхода, и мы упёрлись бы в их собственные ограничители.
    """
    monkeypatch.setattr(stage2, "WAVE2", {"press": 5})
    monkeypatch.setattr(stage2, "WAVE2_PRESS", 2)

    class Много(Пресса):
        def search(self, term, limit=20):
            self.фразы.append(term)
            if term != "термин":
                return []
            return [self.doc(f"Firm{i} raises a round", url=f"https://press.test/{i}")
                    for i in range(6)]

    пресса = Много(doc)
    stage2.harvest({"press": пресса}, ["термин"], 2025, topic="fintech")

    имена = [q for q in пресса.фразы if q != "термин"]
    assert len(имена) == 2


def test_событийному_обходу_отдают_поисковые_фразы(doc):
    """По ним он строит собственный словарь области — см. `area_anchors`."""
    пресса = Пресса(doc)
    stage2.harvest({"press": пресса}, ["stablecoin rails"], 2025, topic="fintech",
                   terms_wide=["stablecoin rails", "tokenized deposits"])
    assert пресса.фразы_обхода == ["stablecoin rails", "tokenized deposits"]
