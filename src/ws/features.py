"""Признаки технологии по открытым источникам.

Одна и та же функция обслуживает оба этапа ТЗ: на этапе 1 по признакам
обучается классификатор «слабый сигнал / нет», на этапе 2 те же признаки
считаются для кандидатов из свободного запроса. Вход — только название
технологии (английский поисковый термин), поэтому модель не зависит от
формата скрытой валидационной выборки и от стиля описаний в датасете.

Каждый признак имеет русское описание (RU) — интерфейс показывает их как
«ключевые предикторы», как требует ТЗ.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .sources.base import Source

log = logging.getLogger(__name__)

# Окно наблюдения: 8 лет достаточно, чтобы отличить «родилось вчера» от
# «живёт десятилетие», и вдвое дешевле по запросам, чем окно Porter в 10 лет.
WINDOW_YEARS = 8

# Источники со счётчиками по годам: ключ -> русское имя для описаний.
# Crossref намеренно не здесь: его поиск — «мешок слов», ряд по годам почти
# плоский и стоит 11 запросов (~20 с); как источник подтверждений он остаётся.
COUNT_SOURCES = {
    "openalex": "научные публикации (OpenAlex)",
    "arxiv": "препринты arXiv",
    "epo": "патентные заявки EPO",
    "github": "репозитории GitHub",
    "huggingface": "модели Hugging Face",
    "yc": "стартапы Y Combinator",
    "news": "новости из RSS-лент",
    "techcrunch": "статьи TechCrunch",
}


def _log1p(x: float) -> float:
    return math.log1p(max(x, 0.0))


def derived(f: dict[str, float]) -> dict[str, float]:
    """Сводные признаки по всем источникам, где технология найдена.

    Зрелость и зарождение — свойства технологии, а не одного источника:
    самое раннее упоминание где бы то ни было, максимальный рост, средняя
    доля «старых» упоминаний. На кросс-валидации это добавило ~2–3 п.п.
    """
    srcs = [k for k in COUNT_SOURCES if f.get(f"{k}_total", 0) > 0]
    if not srcs:
        return {"min_first_age": float(WINDOW_YEARS + 2), "max_growth": 0.0, "mean_growth": 0.0,
                "mean_older_share": 0.0, "mean_recent_share": 0.0, "n_growing": 0.0,
                "n_old": 0.0, "total_volume": 0.0}
    n = len(srcs)
    return {
        "min_first_age": min(f[f"{k}_first_age"] for k in srcs),
        "max_growth": max(f[f"{k}_growth"] for k in srcs),
        "mean_growth": sum(f[f"{k}_growth"] for k in srcs) / n,
        "mean_older_share": sum(f[f"{k}_older_share"] for k in srcs) / n,
        "mean_recent_share": sum(f[f"{k}_recent_share"] for k in srcs) / n,
        "n_growing": float(sum(1 for k in srcs if f[f"{k}_growth"] > 0.3)),
        "n_old": float(sum(1 for k in srcs if f[f"{k}_first_age"] >= 6)),
        "total_volume": sum(f[f"{k}_total"] for k in srcs),
    }


def series_features(prefix: str, counts: dict[int, int], years: list[int]) -> dict[str, float]:
    """Признаки одного временного ряда."""
    c = [counts.get(y, 0) for y in years]
    total = sum(c)
    last2 = sum(c[-2:])
    prev2 = sum(c[-4:-2])
    older = sum(c[:-4])
    active = [y for y, n in zip(years, c) if n > 0]
    first_age = (years[-1] - active[0]) if active else WINDOW_YEARS + 2
    # Наклон последних 4 лет относительно среднего уровня (аналог RecentTrend у Porter).
    tail = c[-4:]
    mean_tail = sum(tail) / 4 or 1.0
    slope = sum((i - 1.5) * v for i, v in enumerate(tail)) / (5.0 * mean_tail)
    return {
        f"{prefix}_total": _log1p(total),
        f"{prefix}_last2": _log1p(last2),
        f"{prefix}_recent_share": (last2 / total) if total else 0.0,
        f"{prefix}_growth": math.log((last2 + 1) / (prev2 + 1)),
        f"{prefix}_older_share": (older / total) if total else 0.0,
        f"{prefix}_first_age": float(first_age),
        f"{prefix}_active_years": float(len(active)),
        f"{prefix}_slope": slope,
    }


# Русские описания признаков — для интерфейса и отчёта.
FEATURE_RU: dict[str, str] = {}
for _k, _ru in COUNT_SOURCES.items():
    FEATURE_RU.update({
        f"{_k}_total": f"объём: {_ru} за {WINDOW_YEARS} лет (лог.)",
        f"{_k}_last2": f"объём: {_ru} за последние 2 года (лог.)",
        f"{_k}_recent_share": f"доля последних 2 лет: {_ru}",
        f"{_k}_growth": f"рост за 2 года: {_ru}",
        f"{_k}_older_share": f"доля «старых» упоминаний (старше 4 лет): {_ru}",
        f"{_k}_first_age": f"возраст первого упоминания, лет: {_ru}",
        f"{_k}_active_years": f"число активных лет: {_ru}",
        f"{_k}_slope": f"наклон последних 4 лет: {_ru}",
    })
FEATURE_RU.update({
    "min_first_age": "возраст самого раннего упоминания среди всех источников, лет",
    "max_growth": "максимальный рост за 2 года среди источников",
    "mean_growth": "средний рост за 2 года по источникам, где технология найдена",
    "mean_older_share": "средняя доля упоминаний старше 4 лет по источникам",
    "mean_recent_share": "средняя доля последних 2 лет по источникам",
    "n_growing": "число источников с заметным ростом",
    "n_old": "число источников, где технология известна 6+ лет",
    "total_volume": "суммарный объём упоминаний по всем источникам (лог.)",
    "wiki_exists_en": "есть статья в английской Википедии",
    "wiki_exists_ru": "есть статья в русской Википедии",
    "wiki_age": "возраст статьи в Википедии, лет",
    "wiki_pageviews": "просмотры статьи в Википедии за год (лог.)",
    "news_30d": "новостей за 30 дней (лог.)",
    "news_90d": "новостей за 90 дней (лог.)",
    "news_365d": "новостей за год (лог.)",
    "news_accel": "ускорение новостного потока (месяц к году)",
    "breadth": "число источников, где технология найдена",
    "academic_vs_news": "перевес науки над новостями",
    "code_vs_papers": "перевес кода над публикациями",
    "venture": "венчурная активность (стартапы + TechCrunch)",
})


@dataclass
class FeatureExtractor:
    """Считает вектор признаков по названию технологии."""
    sources: dict[str, Source]              # ключи из COUNT_SOURCES
    wikipedia: object | None = None         # объект с методом profile(term) -> dict
    news_store: object | None = None        # объект с методом recent_counts(term, days) -> dict
    end_year: int = 2026
    years: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.years:
            self.years = list(range(self.end_year - WINDOW_YEARS + 1, self.end_year + 1))

    # --- один термин -----------------------------------------------------
    def extract(self, term: str) -> dict[str, float]:
        f: dict[str, float] = {}
        totals: dict[str, float] = {}

        def one(key: str) -> tuple[str, dict[int, int]]:
            src = self.sources.get(key)
            if src is None:
                return key, {}
            try:
                return key, src.year_counts(term, self.years) or {}
            except Exception as e:  # источник не должен ронять расчёт
                log.warning("источник %s отказал на «%s»: %s", key, term, e)
                return key, {}

        # Источники независимы и у каждого свой лимит — опрашиваем параллельно.
        with ThreadPoolExecutor(max_workers=len(COUNT_SOURCES)) as ex:
            for key, counts in ex.map(one, COUNT_SOURCES):
                sf = series_features(key, counts, self.years)
                f.update(sf)
                totals[key] = sum(counts.get(y, 0) for y in self.years)

        # Википедия — прямой признак зрелости: у зарождающейся технологии
        # либо нет статьи, либо она свежая и малопосещаемая.
        prof = {}
        if self.wikipedia is not None:
            try:
                prof = self.wikipedia.profile(term) or {}
            except Exception as e:
                log.warning("википедия отказала на «%s»: %s", term, e)
        created = prof.get("created") or ""
        age = (self.end_year - int(created[:4])) if created[:4].isdigit() else 0
        f.update({
            "wiki_exists_en": 1.0 if prof.get("exists_en") else 0.0,
            "wiki_exists_ru": 1.0 if prof.get("exists_ru") else 0.0,
            "wiki_age": float(max(age, 0)),
            "wiki_pageviews": _log1p(prof.get("pageviews_12m") or 0),
        })

        # Новостная скорость по накопленному хранилищу лент.
        rc = {}
        if self.news_store is not None:
            try:
                rc = self.news_store.recent_counts(term, days=(30, 90, 365)) or {}
            except Exception as e:
                log.warning("новостное хранилище отказало на «%s»: %s", term, e)
        n30, n90, n365 = (rc.get(30, 0), rc.get(90, 0), rc.get(365, 0))
        f.update({
            "news_30d": _log1p(n30),
            "news_90d": _log1p(n90),
            "news_365d": _log1p(n365),
            "news_accel": math.log((n30 * 12 + 1) / (n365 + 1)),
        })

        f.update(derived(f))

        # Перекрёстные признаки: где технология «живёт».
        papers = totals.get("openalex", 0) + totals.get("arxiv", 0)
        newsy = totals.get("news", 0) + totals.get("techcrunch", 0) + n365
        code = totals.get("github", 0) + totals.get("huggingface", 0)
        f.update({
            "breadth": float(sum(1 for v in totals.values() if v > 0) + (1 if prof.get("exists_en") else 0)),
            "academic_vs_news": _log1p(papers) - _log1p(newsy),
            "code_vs_papers": _log1p(code) - _log1p(papers),
            "venture": _log1p(totals.get("yc", 0) + totals.get("techcrunch", 0)),
        })
        return f

    # --- много терминов --------------------------------------------------
    def extract_many(self, terms: list[str], workers: int = 4, progress=None) -> dict[str, dict[str, float]]:
        """Признаки для списка терминов; параллелизм умеренный, лимиты держат коннекторы."""
        out: dict[str, dict[str, float]] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for term, feats in zip(terms, ex.map(self.extract, terms)):
                out[term] = feats
                if progress:
                    progress(f"признаки: {len(out)}/{len(terms)} — {term}")
        return out


def feature_names() -> list[str]:
    """Стабильный порядок признаков для матрицы обучения."""
    return list(FEATURE_RU.keys())


def to_vector(feats: dict[str, float]) -> list[float]:
    return [float(feats.get(k, 0.0)) for k in feature_names()]
