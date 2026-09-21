"""Сборка всех коннекторов в одном месте.

Ключи словаря совпадают с `features.COUNT_SOURCES`, чтобы экстрактор
признаков и генератор кандидатов видели один и тот же набор источников.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def build_sources(include: set[str] | None = None) -> dict:
    """Создать коннекторы; недоступный коннектор пропускается с предупреждением."""
    makers = {
        "openalex": lambda: __import__("ws.sources.openalex_src", fromlist=["OpenAlexSource"]).OpenAlexSource(),
        "arxiv": lambda: __import__("ws.sources.arxiv", fromlist=["ArxivSource"]).ArxivSource(),
        "crossref": lambda: __import__("ws.sources.crossref", fromlist=["CrossrefSource"]).CrossrefSource(),
        "epo": lambda: __import__("ws.sources.epo", fromlist=["EPOSource"]).EPOSource(),
        "github": lambda: __import__("ws.sources.github", fromlist=["GitHub"]).GitHub(token=os.getenv("GITHUB_TOKEN")),
        "huggingface": lambda: __import__("ws.sources.huggingface", fromlist=["HuggingFace"]).HuggingFace(),
        "yc": lambda: __import__("ws.sources.ycombinator", fromlist=["YCombinator"]).YCombinator(),
        "news": lambda: __import__("ws.sources.news", fromlist=["News"]).News(),
        "techcrunch": lambda: __import__("ws.sources.techcrunch", fromlist=["TechCrunch"]).TechCrunch(),
        "gnews": lambda: __import__("ws.sources.gnews", fromlist=["GoogleNews"]).GoogleNews(),
        # Профильная венчурная пресса через WordPress REST: архив изданий, а не
        # свежее окно ленты. В признаки не входит (ряда по годам у WP REST
        # нет), нужен для сбора кандидатов и подтверждений — и для того, чтобы
        # основной новостной поток не висел на одном Google News, адрес
        # которого стенд теряет от объёма (см. sources/gnews.py).
        "press": lambda: __import__("ws.sources.venture_press",
                                    fromlist=["VenturePress"]).VenturePress(),
        # Яндекс.Поиск: русскоязычный веб-поиск, единственный источник русских
        # страниц помимо RSS-лент. В признаки не входит (ряда по годам у
        # веб-поиска нет), нужен для сбора кандидатов и подтверждений. Без
        # YC_API_KEY/YC_FOLDER_ID создаётся выключенным и молчит.
        "yandex": lambda: __import__("ws.sources.yandex_search",
                                     fromlist=["YandexSearch"]).YandexSearch(),
        # Аналитические отчёты: в признаки не входят (ряд по годам слишком
        # короткий — см. reports.year_counts), нужны как подтверждения уровня
        # доверия 1 и как «оценки в аналитических отчётах» на карточке инсайта.
        "reports": lambda: __import__("ws.sources.reports", fromlist=["Reports"]).Reports(),
    }
    out = {}
    for key, make in makers.items():
        if include and key not in include:
            continue
        try:
            out[key] = make()
        except Exception as e:
            log.warning("коннектор %s не создан: %s", key, e)
    # Ряд препринтов arXiv идёт через индекс OpenAlex и тем же ключом, поэтому
    # перед дорогим поиском коннектор спрашивает дешёвые ворота «знает ли
    # индекс такую фразу вообще». Ворота обязаны читать ТОТ ЖЕ кэш рядов, что
    # заполняют признаки и проверка фраз, — иначе они не бесплатны, а платны.
    if "arxiv" in out and "openalex" in out:
        out["arxiv"].science = out["openalex"]
    return out


def build_wikipedia():
    from .wikipedia import WikipediaSource
    return WikipediaSource()


def build_extractor(end_year: int = 2026, include: set[str] | None = None):
    """Готовый экстрактор признаков со всеми источниками."""
    from ..features import FeatureExtractor
    sources = build_sources(include)
    return FeatureExtractor(sources=sources, wikipedia=build_wikipedia(),
                            news_store=sources.get("news"), end_year=end_year)
