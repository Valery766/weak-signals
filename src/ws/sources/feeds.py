"""34 проверенные RSS-ленты (research/04, §А.1).

Все 34 отдали 200, валидный XML (`bozo=False`) и 100 % распарсенных дат.
Один полный опрос — около 2 400 записей, из них примерно 1 800 русских.
Уровень доверия по шкале base.py: 2 — деловые и профильные СМИ,
3 — блоги, техсообщества и агрегаторы вроде Habr.
"""

from __future__ import annotations

FEEDS: list[dict] = [
    # --- Россия: ИТ-рынок и корпоративные новости ---
    {"url": "https://www.cnews.ru/inc/rss/news.xml",
     "name": "CNews", "language": "ru", "trust_level": 2, "category": "ИТ-рынок РФ"},
    {"url": "https://www.cnews.ru/inc/rss/news_top.xml",
     "name": "CNews (топ)", "language": "ru", "trust_level": 2, "category": "ИТ-рынок РФ"},
    {"url": "http://www.tadviser.ru/xml/tadviser.xml",
     "name": "TAdviser", "language": "ru", "trust_level": 2, "category": "корпоративное ИТ РФ"},
    {"url": "https://www.comnews.ru/rss",
     "name": "ComNews", "language": "ru", "trust_level": 2, "category": "телеком РФ"},
    {"url": "https://3dnews.ru/news/rss/",
     "name": "3DNews", "language": "ru", "trust_level": 2, "category": "железо/ИТ"},
    {"url": "https://www.ixbt.com/export/news.rss",
     "name": "iXBT", "language": "ru", "trust_level": 2, "category": "железо/ИТ"},

    # --- Россия: техсообщество ---
    {"url": "https://habr.com/ru/rss/articles/all/?fl=ru",
     "name": "Habr", "language": "ru", "trust_level": 3, "category": "техсообщество"},
    {"url": "https://habr.com/ru/rss/hubs/artificial_intelligence/articles/?fl=ru",
     "name": "Habr: ИИ", "language": "ru", "trust_level": 3, "category": "ИИ"},
    {"url": "https://habr.com/ru/rss/hubs/machine_learning/articles/?fl=ru",
     "name": "Habr: ML", "language": "ru", "trust_level": 3, "category": "ML"},

    # --- Россия: стартапы и бизнес ---
    {"url": "https://vc.ru/rss",
     "name": "vc.ru", "language": "ru", "trust_level": 3, "category": "стартапы/бизнес"},
    {"url": "https://rb.ru/feeds/all/",
     "name": "Rusbase", "language": "ru", "trust_level": 2, "category": "стартапы"},
    {"url": "https://incrussia.ru/feed/all/",
     "name": "Inc. Russia", "language": "ru", "trust_level": 2, "category": "стартапы"},
    {"url": "https://rssexport.rbc.ru/rbcnews/news/30/full.rss",
     "name": "РБК", "language": "ru", "trust_level": 2, "category": "деловые новости"},
    {"url": "https://www.kommersant.ru/RSS/news.xml",
     "name": "Коммерсантъ", "language": "ru", "trust_level": 2, "category": "деловые новости"},
    {"url": "https://www.kommersant.ru/RSS/section-telecom.xml",
     "name": "Коммерсантъ: телеком", "language": "ru", "trust_level": 2, "category": "телеком/ИТ"},
    {"url": "https://www.kommersant.ru/RSS/science.xml",
     "name": "Коммерсантъ: наука", "language": "ru", "trust_level": 2, "category": "наука"},

    # --- Россия: наука и научпоп ---
    {"url": "https://nplus1.ru/rss",
     "name": "N+1", "language": "ru", "trust_level": 2, "category": "научпоп"},
    {"url": "https://naked-science.ru/feed",
     "name": "Naked Science", "language": "ru", "trust_level": 3, "category": "научпоп"},
    {"url": "https://hightech.fm/feed",
     "name": "Хайтек", "language": "ru", "trust_level": 3, "category": "технологии"},
    {"url": "https://hi-news.ru/feed",
     "name": "Hi-News", "language": "ru", "trust_level": 3, "category": "научпоп"},
    {"url": "https://scientificrussia.ru/rss",
     "name": "Научная Россия", "language": "ru", "trust_level": 2, "category": "наука РФ"},
    {"url": "https://poisknews.ru/feed/",
     "name": "Поиск", "language": "ru", "trust_level": 2, "category": "наука/политика РФ"},
    {"url": "https://nauka.tass.ru/rss/v2.xml",
     "name": "ТАСС Наука", "language": "ru", "trust_level": 2, "category": "наука"},
    {"url": "https://tass.ru/rss/v2.xml",
     "name": "ТАСС", "language": "ru", "trust_level": 2, "category": "новости"},
    {"url": "https://ria.ru/export/rss2/index.xml",
     "name": "РИА Новости", "language": "ru", "trust_level": 2, "category": "новости"},

    # --- Зарубежные технологические и научные издания ---
    {"url": "https://techcrunch.com/feed/",
     "name": "TechCrunch", "language": "en", "trust_level": 2, "category": "стартапы US"},
    {"url": "https://www.technologyreview.com/feed/",
     "name": "MIT Technology Review", "language": "en", "trust_level": 2, "category": "технологии"},
    {"url": "https://www.technologyreview.com/topic/artificial-intelligence/feed",
     "name": "MIT TR: AI", "language": "en", "trust_level": 2, "category": "ИИ"},
    {"url": "https://spectrum.ieee.org/feeds/feed.rss",
     "name": "IEEE Spectrum", "language": "en", "trust_level": 2, "category": "инженерия"},
    {"url": "https://spectrum.ieee.org/feeds/topic/artificial-intelligence.rss",
     "name": "IEEE Spectrum: AI", "language": "en", "trust_level": 2, "category": "ИИ"},
    {"url": "https://www.nature.com/nature.rss",
     "name": "Nature News", "language": "en", "trust_level": 1, "category": "наука"},
    {"url": "https://www.sciencedaily.com/rss/all.xml",
     "name": "ScienceDaily", "language": "en", "trust_level": 2, "category": "наука"},
    {"url": "https://feeds.arstechnica.com/arstechnica/index",
     "name": "Ars Technica", "language": "en", "trust_level": 2, "category": "технологии"},
    {"url": "https://www.theregister.com/headlines.atom",
     "name": "The Register", "language": "en", "trust_level": 2, "category": "ИТ-индустрия"},
]

# Ленты, которые проверены и НЕ работают (research/04, §А.2) — чтобы их
# не пытались вернуть обратно: VentureBeat 429, Forbes.ru — капча,
# Индикатор — HTML-заглушка, РБК Тренды 403, РИА Наука 404, iot.ru 404.
BROKEN = {
    "https://venturebeat.com/feed/": "429 при любом UA",
    "https://www.forbes.ru/newrss.xml": "200, но тело — страница Captcha",
    "https://indicator.ru/rss": "200, но HTML-заглушка Auth-controller",
    "https://www.rbc.ru/v10/ajax/trends/rss": "403, HTML-заглушка",
    "https://ria.ru/export/rss2/science/index.xml": "404",
    "https://iot.ru/rss": "404",
}
