"""Признаки технологии по открытым источникам.

Одна и та же функция обслуживает оба этапа ТЗ: на этапе 1 по признакам
обучается классификатор «слабый сигнал / нет», на этапе 2 те же признаки
считаются для кандидатов из свободного запроса. Вход — только название
технологии (английский поисковый термин), поэтому модель не зависит от
формата скрытой валидационной выборки и от стиля описаний в датасете.

Каждый признак имеет русское описание (RU) — интерфейс показывает их как
«ключевые предикторы», как требует ТЗ.

Словарь признаков шире входа модели: `series_features()` считает сырые
рядовые признаки (объём, рост, наклон, возраст первого упоминания),
`derived()` строит из них производные, а на вход классификатора идут только
ключи из `FEATURE_RU` (см. `feature_names()`). Сырые «рост» и «возраст
первого упоминания» в этот список не входят: в обучающей выборке они
смешивают динамику ряда с фактом «источник ничего не нашёл» — подробности
в docstring `derived()` и в `docs/methodology.md`, раздел 3.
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


def _sat(x: float, k: float = 2.0) -> float:
    """Насыщение роста: tanh(x/k) ∈ (−1; 1).

    Без насыщения лог-отношение растёт без границ, и один термин с «взрывным»
    рядом (arXiv-рост 3,5 при обучающем среднем 0,27) получает стандартизованное
    значение в 5σ — линейная модель экстраполирует его вклад до −1,8 и хоронит
    кандидата. Насыщение обрезает именно этот хвост, сохраняя порядок значений.
    """
    return math.tanh(x / k)


def _prev2(f: dict[str, float], key: str) -> float:
    """Объём источника за предыдущие 2 года, восстановленный из рядовых признаков.

    growth = log((last2 + 1) / (prev2 + 1)), поэтому prev2 считается точно —
    отдельный признак хранить не нужно. Нужен, чтобы отличить рождение
    (0 → 5 публикаций) от разогрева зрелой темы (500 → 900).
    """
    last2 = math.expm1(f.get(f"{key}_last2", 0.0))
    return max((last2 + 1.0) / math.exp(f.get(f"{key}_growth", 0.0)) - 1.0, 0.0)


def derived(f: dict[str, float]) -> dict[str, float]:
    """Производные признаки: считаются из рядовых, сети не требуют.

    Три группы.

    1. **Присутствие и новизна по источникам.** У 100 сигналов методологов
       большинство рядов пустые (arXiv — у 89 %, GitHub — у 75 %), а у негативов
       ряды есть. Пустой ряд даёт нули во всех рядовых признаках сразу
       (`growth`, `slope`, `recent_share`) — и модель читает «ноль роста» как
       «слабый сигнал», получая отрицательный коэффициент у роста. Явный
       признак `{источник}_present` забирает информацию о присутствии на себя,
       и знаки динамики выпрямляются.
    2. **Динамика, нормированная на присутствие.** Рост и падение считаются
       только по источникам, где ряд есть, приводятся к (0; 1) насыщением и
       агрегируются — по среднему и со взвешиванием по объёму. Отдельно
       разделяются рост при малой базе (`birth_growth` — рождение термина) и
       рост при большой базе (`hype_growth` — разогрев зрелой темы).
    3. **Зрелость.** Возраст самого раннего упоминания, взвешенные доли
       «старых» и «свежих» упоминаний, зрелость по Википедии.
    """
    out: dict[str, float] = {}

    # --- 1. присутствие, новизна и сглаженный наклон по каждому источнику ---
    for k in COUNT_SOURCES:
        present = 1.0 if f.get(f"{k}_total", 0.0) > 0 else 0.0
        first_age = f.get(f"{k}_first_age", float(WINDOW_YEARS + 2))
        out[f"{k}_present"] = present
        # 1 — источник впервые упомянул технологию в этом году, 0 — четыре и более лет назад.
        out[f"{k}_new"] = present * max(0.0, 1.0 - first_age / 4.0)
        out[f"{k}_slope_sat"] = math.tanh(f.get(f"{k}_slope", 0.0))

    # Зрелость по Википедии: 0 — статьи нет, растёт с возрастом статьи.
    # Раздельные «есть статья» и «возраст статьи» наказывали свежую статью
    # сильнее, чем её отсутствие (у всех 100 позитивов статьи нет, возраст 0).
    out["wiki_maturity"] = (1.0 if f.get("wiki_exists_en") else 0.0) * min(f.get("wiki_age", 0.0), 10.0) / 10.0

    srcs = [k for k in COUNT_SOURCES if f.get(f"{k}_total", 0.0) > 0]
    n = float(len(srcs))
    if not srcs:
        out.update({"min_first_age": float(WINDOW_YEARS + 2), "max_first_age": 0.0, "w_first_age": 0.0,
                    "max_growth": 0.0, "mean_growth": 0.0, "mean_older_share": 0.0, "mean_recent_share": 0.0,
                    "w_older_share": 0.0, "w_recent_share": 0.0, "mean_active_years": 0.0,
                    "mean_rise": 0.0, "mean_fall": 0.0, "rise_index": 0.0, "fall_index": 0.0,
                    "birth_growth": 0.0, "hype_growth": 0.0, "born_share": 0.0, "n_born_sources": 0.0,
                    "new_source_share": 0.0, "n_new_sources": 0.0, "n_growing": 0.0, "n_old": 0.0,
                    "total_volume": 0.0, "venture_density": 0.0})
        return out

    # Веса источников по объёму: «рост» РАН-масштаба и рост одного репозитория — не одно и то же.
    w = {k: math.expm1(f[f"{k}_total"]) for k in srcs}
    tw = sum(w.values()) or 1.0

    rise = {k: _sat(max(f[f"{k}_growth"], 0.0)) for k in srcs}
    fall = {k: _sat(max(-f[f"{k}_growth"], 0.0)) for k in srcs}
    # Рождение против разогрева: тот же рост весит по-разному в зависимости от базы.
    birth = sum(rise[k] / (1.0 + _prev2(f, k)) for k in srcs) / n
    hype = sum(rise[k] * _prev2(f, k) / (1.0 + _prev2(f, k)) for k in srcs) / n
    # «Источник родил термин»: весь объём пришёлся на последние 2 года.
    born = [k for k in srcs if _prev2(f, k) < 1.0 and math.expm1(f[f"{k}_last2"]) >= 1.0]
    fresh = [k for k in srcs if f[f"{k}_first_age"] <= 2]

    yc = math.expm1(f.get("yc_total", 0.0)) + math.expm1(f.get("techcrunch_total", 0.0))
    papers = math.expm1(f.get("openalex_total", 0.0)) + math.expm1(f.get("arxiv_total", 0.0))

    out.update({
        "min_first_age": min(f[f"{k}_first_age"] for k in srcs),
        "max_first_age": max(f[f"{k}_first_age"] for k in srcs),
        "w_first_age": sum(w[k] * f[f"{k}_first_age"] for k in srcs) / tw,
        "max_growth": max(f[f"{k}_growth"] for k in srcs),
        "mean_growth": sum(f[f"{k}_growth"] for k in srcs) / n,
        "mean_older_share": sum(f[f"{k}_older_share"] for k in srcs) / n,
        "mean_recent_share": sum(f[f"{k}_recent_share"] for k in srcs) / n,
        "w_older_share": sum(w[k] * f[f"{k}_older_share"] for k in srcs) / tw,
        "w_recent_share": sum(w[k] * f[f"{k}_recent_share"] for k in srcs) / tw,
        "mean_active_years": sum(f[f"{k}_active_years"] for k in srcs) / n,
        "mean_rise": sum(rise.values()) / n,
        "mean_fall": sum(fall.values()) / n,
        "rise_index": sum(w[k] * rise[k] for k in srcs) / tw,
        "fall_index": sum(w[k] * fall[k] for k in srcs) / tw,
        "birth_growth": birth,
        "hype_growth": hype,
        "born_share": len(born) / n,
        "n_born_sources": float(len(born)),
        "new_source_share": len(fresh) / n,
        "n_new_sources": float(len(fresh)),
        "n_growing": float(sum(1 for k in srcs if f[f"{k}_growth"] > 0.3)),
        "n_old": float(sum(1 for k in srcs if f[f"{k}_first_age"] >= 6)),
        "total_volume": sum(f[f"{k}_total"] for k in srcs),
        # Венчурная плотность: стартапы и деловые новости против научного объёма.
        "venture_density": _sat(_log1p(yc + math.expm1(f.get("news_365d", 0.0))) - _log1p(papers)),
    })
    return out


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


# Русские описания признаков — они же список входов модели (feature_names).
#
# Сырые `{источник}_growth`, `{источник}_first_age`, `{источник}_slope`,
# `wiki_exists_en`, `wiki_age`, `max_growth`, `mean_growth` по-прежнему
# считаются и лежат в словаре признаков (их читает этап 2 и текст объяснений),
# но на вход модели НЕ подаются: в датасете они смешивают «динамику» с
# «источник вообще ничего не нашёл» и получают знак, обратный физическому
# смыслу. Их роль играют производные признаки из derived().
FEATURE_RU: dict[str, str] = {}
for _k, _ru in COUNT_SOURCES.items():
    FEATURE_RU.update({
        f"{_k}_total": f"объём: {_ru} за {WINDOW_YEARS} лет (лог.)",
        f"{_k}_last2": f"объём: {_ru} за последние 2 года (лог.)",
        f"{_k}_present": f"источник нашёл технологию: {_ru}",
        f"{_k}_new": f"первое упоминание не старше 4 лет: {_ru}",
        f"{_k}_recent_share": f"доля последних 2 лет: {_ru}",
        f"{_k}_older_share": f"доля «старых» упоминаний (старше 4 лет): {_ru}",
        f"{_k}_active_years": f"число активных лет: {_ru}",
        f"{_k}_slope_sat": f"наклон последних 4 лет (сглаженный): {_ru}",
    })
# `mean_rise` и `mean_active_years` считаются, но на вход модели не подаются:
# mean_rise тождественно равен birth_growth + hype_growth (их разделение
# информативнее суммы), а mean_active_years линейно выражается через
# `{источник}_active_years`. Обе убраны как строго коллинеарные: без них
# accuracy 0,824 против 0,816, LOAO recall 0,851 против 0,841.
FEATURE_RU.update({
    # динамика, нормированная на присутствие
    "mean_fall": "среднее падение по источникам, где технология найдена (0–1)",
    "rise_index": "рост по источникам, взвешенный по объёму (0–1)",
    "fall_index": "падение по источникам, взвешенное по объёму (0–1)",
    "birth_growth": "рост при малой базе: рождение термина (0–1)",
    "hype_growth": "рост при большой базе: разогрев зрелой темы (0–1)",
    "born_share": "доля источников, где весь объём появился за последние 2 года",
    "n_born_sources": "число источников, где весь объём появился за последние 2 года",
    "new_source_share": "доля источников, где первое упоминание не старше 2 лет",
    "n_new_sources": "число источников, где первое упоминание не старше 2 лет",
    "n_growing": "число источников с заметным ростом",
    "news_accel": "ускорение новостного потока (месяц к году)",
    # зрелость
    "min_first_age": "возраст самого позднего «первого упоминания» среди источников, лет",
    "max_first_age": "возраст самого раннего упоминания среди источников, лет",
    "w_first_age": "возраст первого упоминания, взвешенный по объёму источников, лет",
    "mean_older_share": "средняя доля упоминаний старше 4 лет по источникам",
    "mean_recent_share": "средняя доля последних 2 лет по источникам",
    "w_older_share": "доля упоминаний старше 4 лет, взвешенная по объёму источников",
    "w_recent_share": "доля последних 2 лет, взвешенная по объёму источников",
    "n_old": "число источников, где технология известна 6+ лет",
    "wiki_maturity": "зрелость по Википедии: возраст статьи (0 — статьи нет)",
    "wiki_exists_ru": "есть статья в русской Википедии",
    "wiki_pageviews": "просмотры статьи в Википедии за год (лог.)",
    # объём и профиль внимания
    "news_30d": "новостей за 30 дней (лог.)",
    "news_90d": "новостей за 90 дней (лог.)",
    "news_365d": "новостей за год (лог.)",
    "total_volume": "суммарный объём упоминаний по всем источникам (лог.)",
    "breadth": "число источников, где технология найдена",
    "academic_vs_news": "перевес науки над новостями",
    "code_vs_papers": "перевес кода над публикациями",
    "venture": "венчурная активность (стартапы + TechCrunch)",
    "venture_density": "венчурная плотность: стартапы и деловые новости против публикаций",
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
