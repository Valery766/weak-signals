"""RSS-ленты новостного хранилища: 34 проверенные плюс 15 добавленных 22.09.2026.

Первые 34 проверены живьём (research/04, §А.1): все отдали 200, валидный XML
(`bozo=False`) и 100 % распарсенных дат. Один полный опрос — около 2 400
записей, из них примерно 1 800 русских. Уровень доверия по шкале base.py:
2 — деловые и профильные СМИ, 3 — блоги, техсообщества и агрегаторы.

Пятнадцать лент, добавленных 22.09.2026, закрывают области ТЗ, у которых
собственных лент не было (робототехника, защита ИИ, периферийные вычисления,
финтех, платежи). Их адреса канонические для этих изданий, но живьём НЕ
проверены — сети при добавлении не было. Проверка одной командой:

    .venv/bin/python scripts/worker.py --once

и посмотреть `по_лентам`: у живой ленты «ошибка» пустая и «записей» > 0.
Неживая лента пайплайн не ломает — `_parse_feed` отдаёт её ошибку в отчёт
опроса, — но и пользы не приносит, поэтому её надо либо починить, либо
перенести в `BROKEN` с причиной.

Важно для замеров: `news` входит в `features.COUNT_SOURCES`, то есть ряд
новостей — вход модели. Новые ленты меняют этот ряд, поэтому контрольный
замер попадания надо делать ПОСЛЕ того, как ленты отработали хотя бы сутки,
а не между замером и сдачей.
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

    # --- Добавлено 22.09.2026: покрытие областей ТЗ, которые лентами закрыты
    # хуже всего. Робототехника, защита ИИ, периферийные вычисления и финтех
    # держались на Google News и TechCrunch, а лента бесплатна, опрашивается
    # воркером раз в час и копится в базу — это самый дешёвый рычаг покрытия.
    # Адреса — канонические для этих изданий (WordPress `/feed/` там, где
    # издание на WordPress); живость проверяется выкладкой, см. docs/SOURCES.md.
    # Уровень доверия согласован с картой доменов Яндекс.Поиска и со списком
    # TRUSTED у Google News, чтобы один и тот же издатель не получал разный
    # уровень в зависимости от того, каким путём документ пришёл.
    {"url": "https://siliconangle.com/feed/",
     "name": "SiliconANGLE", "language": "en", "trust_level": 2, "category": "инфраструктура ИИ"},
    {"url": "https://www.therobotreport.com/feed/",
     "name": "The Robot Report", "language": "en", "trust_level": 2, "category": "робототехника"},
    {"url": "https://www.darkreading.com/rss.xml",
     "name": "Dark Reading", "language": "en", "trust_level": 2, "category": "защита ИИ/ИБ"},
    {"url": "https://www.eetimes.com/feed/",
     "name": "EE Times", "language": "en", "trust_level": 2, "category": "периферийные вычисления"},
    {"url": "https://sifted.eu/feed",
     "name": "Sifted", "language": "en", "trust_level": 2, "category": "венчур ЕС"},
    {"url": "https://www.fintechfutures.com/feed/",
     "name": "FinTech Futures", "language": "en", "trust_level": 2, "category": "финтех"},
    {"url": "https://www.hpcwire.com/feed/",
     "name": "HPCwire", "language": "en", "trust_level": 2, "category": "инфраструктура ИИ"},
    {"url": "https://www.nextplatform.com/feed/",
     "name": "The Next Platform", "language": "en", "trust_level": 2, "category": "инфраструктура ИИ"},

    # --- Россия: домены уже есть в карте доверия Яндекс.Поиска ---
    {"url": "https://www.vedomosti.ru/rss/news",
     "name": "Ведомости", "language": "ru", "trust_level": 2, "category": "деловые новости"},
    {"url": "https://iz.ru/xml/rss/all.xml",
     "name": "Известия", "language": "ru", "trust_level": 2, "category": "новости"},
    {"url": "https://plusworld.ru/feed/",
     "name": "PLUSworld", "language": "ru", "trust_level": 2, "category": "платежи РФ"},
    {"url": "https://frankmedia.ru/feed",
     "name": "Frank Media", "language": "ru", "trust_level": 2, "category": "банки РФ"},
    {"url": "https://www.securitylab.ru/informer/rss.php",
     "name": "SecurityLab", "language": "ru", "trust_level": 3, "category": "защита ИИ/ИБ"},
    # Хабы Хабра: адрес строится тем же шаблоном, что у уже работающих
    # хабов «artificial_intelligence» и «machine_learning».
    {"url": "https://habr.com/ru/rss/hubs/finance/articles/?fl=ru",
     "name": "Habr: финансы в ИТ", "language": "ru", "trust_level": 3, "category": "финтех"},
    {"url": "https://habr.com/ru/rss/hubs/robotics/articles/?fl=ru",
     "name": "Habr: робототехника", "language": "ru", "trust_level": 3, "category": "робототехника"},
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
