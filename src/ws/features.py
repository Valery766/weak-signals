"""Признаки технологии по открытым источникам.

Одна и та же функция обслуживает оба этапа ТЗ: на этапе 1 по признакам
обучается классификатор «слабый сигнал / нет», на этапе 2 те же признаки
считаются для кандидатов из свободного запроса. Вход — только название
технологии (английский поисковый термин), поэтому модель не зависит от
формата скрытой валидационной выборки и от стиля описаний в датасете.

Каждый признак имеет русское описание (RU) — интерфейс показывает их как
«ключевые предикторы», как требует ТЗ.

Словарь признаков шире входа модели: `series_features()` считает сырые
рядовые признаки (объём, рост, наклон, возраст ряда),
`derived()` строит из них производные, а на вход классификатора идёт
`feature_names()` = `MODEL_FEATURES`. Не подаются модели три группы:
сырые «рост» и «возраст ряда» (в обучающей выборке они смешивают динамику
ряда с фактом «источник ничего не нашёл»), новостные признаки (лента живая:
один свежий документ меняет их, и на чужой машине они другие) и признаки,
которые берут знак, противоречащий смыслу (см. `FEATURE_SIGN` и
`NOT_IN_MODEL`). Подробности — в docstring `derived()`, в
`docs/methodology.md`, раздел 3, и в `docs/model-report.md`.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .sources import runctx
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


# Контекстные источники «И-объёма»: сколько документов находит поиск по всем
# словам названия (мешок слов). Это не ряд технологии и в динамику не идёт —
# только масштаб темы и доля, которую занимает в ней точная фраза. Нужно,
# чтобы отличить «фразы нет, потому что о предмете никто не пишет» от «фразы
# нет, потому что у зрелой области другое устоявшееся название»: после
# перехода на фразовые ряды у 63 % позитивов и 18 % негативов обучающей
# выборки не нашлось ни одного источника, и без контекста они неразличимы
# (docs/notes/2026-09-17-phrase-series.md).
BAG_SOURCES = {
    "openalex": "научные публикации (OpenAlex)",
    "techcrunch": "статьи TechCrunch",
    "github": "репозитории GitHub",
}


# --- «источник ответил» против «источник ничего не нашёл» ------------------
#
# Ревизия 1, п. 4. `year_counts` любого коннектора мог вернуть пустоту и при
# отказе, и при честном «публикаций нет», а `series_features` превращал оба
# случая в одинаковые нули: `{источник}_total = 0`, `_recent_share = 0`,
# `_growth = log(1/1) = 0`. Для модели и для правил этапа 2 это два РАЗНЫХ
# утверждения, и смешивать их нельзя: на холодном запросе потолок кредитов
# OpenAlex выбирается примерно на середине шага признаков, и дальше все
# кандидаты получали `openalex_present = 0` — ломались и вероятность модели,
# и правила зрелости `MATURE_OA_*`, и проверка названия.
#
# Поэтому у каждого счётного источника есть признак `{источник}_known`:
#   1 — источник ответил (ряд есть, пусть и пустой);
#   0 — источник не ответил или был пропущен по потолку; рядовых признаков
#       по нему в словаре НЕТ ВОВСЕ — ни нулей, ни чего-либо ещё.
#
# В модель `_known` не подаётся: вход модели (`MODEL_FEATURES`) должен
# остаться прежним, обученный файл принимает ровно 71 признак. Отсутствующий
# признак `to_vector` заполняет нулём — численно всё как раньше, но
# потребитель теперь МОЖЕТ отличить одно от другого и обязан это делать.
KNOWN_SUFFIX = "_known"


def known(feats: dict, source: str) -> bool:
    """Ответил ли источник по этому термину.

    Значения по умолчанию нет смысла делать «неизвестно»: словари признаков
    из датасета (`data/features/*.jsonl`) посчитаны до этой правки и `_known`
    не содержат, а там все ряды получены, иначе строка бы не сохранилась.
    """
    return float(feats.get(f"{source}{KNOWN_SUFFIX}", 1.0)) >= 1.0


def unknown_sources(feats: dict) -> list[str]:
    """Ключи источников, которые по этому термину не ответили.

    Готовая строка для `stats` прогона и для карточки инсайта: этап 2 берёт
    русские названия из `COUNT_SOURCES`, например
    `", ".join(COUNT_SOURCES[k] for k in unknown_sources(feats))`.
    """
    return [k for k in COUNT_SOURCES if not known(feats, k)]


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
    3. **Зрелость.** Возраст ряда (год, к которому накопилось 10 % объёма),
       взвешенные доли «старых» и «свежих» упоминаний, зрелость по Википедии.
    """
    out: dict[str, float] = {}

    # --- 1. присутствие, новизна и сглаженный наклон по каждому источнику ---
    for k in COUNT_SOURCES:
        if not known(f, k):
            # Источник не ответил. Ни один производный признак по нему не
            # пишем: «ноль» здесь означал бы «источник ответил, ничего нет»,
            # а это другое утверждение (см. `{источник}_known` ниже).
            continue
        present = 1.0 if f.get(f"{k}_total", 0.0) > 0 else 0.0
        first_age = f.get(f"{k}_first_age", float(WINDOW_YEARS + 2))
        out[f"{k}_present"] = present
        # 1 — источник набрал первые 10 % объёма в этом году, 0 — четыре и более лет назад.
        out[f"{k}_new"] = present * max(0.0, 1.0 - first_age / 4.0)
        out[f"{k}_slope_sat"] = math.tanh(f.get(f"{k}_slope", 0.0))

    # Доля точной фразы в И-объёме: 0 — название термина и есть то, как о нём
    # пишут (устоявшийся термин); сильно отрицательное — слова названия
    # встречаются часто, а сама фраза почти нет (описательное название или
    # только зарождающийся термин). Оба слагаемых — логарифмы, поэтому
    # разность и есть логарифм доли.
    for k in BAG_SOURCES:
        # Нужны ОБА ответа: и фразовый ряд, и И-объём. Если И-объём не получен,
        # доля фразы в нём не считается вовсе — ноль здесь означал бы «фраза
        # и есть то, как об этом пишут», то есть вывод, сделанный по отказу.
        if not known(f, k) or not known(f, f"bag_{k}"):
            continue
        bag = f.get(f"bag_{k}_volume", 0.0)
        out[f"phrase_share_{k}"] = (f.get(f"{k}_total", 0.0) - bag) if bag > 0 else 0.0

    # Зрелость по Википедии: 0 — статьи нет, растёт с возрастом статьи.
    # Раздельные «есть статья» и «возраст статьи» наказывали свежую статью
    # сильнее, чем её отсутствие (у всех 100 позитивов статьи нет, возраст 0).
    out["wiki_maturity"] = (1.0 if f.get("wiki_exists_en") else 0.0) * min(f.get("wiki_age", 0.0), 10.0) / 10.0

    srcs = [k for k in COUNT_SOURCES if known(f, k) and f.get(f"{k}_total", 0.0) > 0]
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


def cross_features(f: dict[str, float]) -> dict[str, float]:
    """Перекрёстные признаки: где технология «живёт».

    Считаются из уже посчитанных объёмов, поэтому одинаковы и в живом расчёте
    (`FeatureExtractor.extract`), и при проверке устойчивости
    (`simulate_fresh_document`): формула одна, разойтись им негде.
    """
    tot = {k: math.expm1(f.get(f"{k}_total", 0.0)) for k in COUNT_SOURCES}
    n365 = math.expm1(f.get("news_365d", 0.0))
    papers = tot["openalex"] + tot["arxiv"]
    newsy = tot["news"] + tot["techcrunch"] + n365
    code = tot["github"] + tot["huggingface"]
    return {
        "breadth": float(sum(1 for v in tot.values() if v > 0) + (1.0 if f.get("wiki_exists_en") else 0.0)),
        "academic_vs_news": _log1p(papers) - _log1p(newsy),
        "code_vs_papers": _log1p(code) - _log1p(papers),
        "venture": _log1p(tot["yc"] + tot["techcrunch"]),
    }


def simulate_fresh_document(f: dict[str, float], source: str = "news", n: int = 1) -> dict[str, float]:
    """Признаки после появления n свежих документов в источнике (текущий год).

    Проверка устойчивости вердикта: лента живая, и между днём обучения и днём
    проверки у технологии может появиться одна заметка. Вердикт от этого
    переворачиваться не должен — правило записано тестом
    `tests/test_news_leak.py` и разделом отчёта «Устойчивость к свежей новости».

    Пересчитывает ряд источника (объём, доли, рост, возраст, наклон), для
    новостей — ещё и окна 30/90/365 дней с ускорением, затем производные и
    перекрёстные признаки. Сети не требует.
    """
    g = dict(f)
    total = math.expm1(f.get(f"{source}_total", 0.0)) + n
    last2 = math.expm1(f.get(f"{source}_last2", 0.0)) + n
    prev2 = _prev2(f, source)
    older = f.get(f"{source}_older_share", 0.0) * math.expm1(f.get(f"{source}_total", 0.0))
    was_empty = math.expm1(f.get(f"{source}_total", 0.0)) <= 0
    g[f"{source}_total"] = _log1p(total)
    g[f"{source}_last2"] = _log1p(last2)
    g[f"{source}_recent_share"] = last2 / total if total else 0.0
    g[f"{source}_older_share"] = older / total if total else 0.0
    g[f"{source}_growth"] = math.log((last2 + 1) / (prev2 + 1))
    g[f"{source}_first_age"] = 0.0 if was_empty else f.get(f"{source}_first_age", 0.0)
    g[f"{source}_active_years"] = f.get(f"{source}_active_years", 0.0) + (1.0 if was_empty else 0.0)
    # Наклон последних 4 лет: прибавка целиком приходится на последний год.
    g[f"{source}_slope"] = f.get(f"{source}_slope", 0.0) + n * 1.5 / (5.0 * max(last2 / 4.0, 1.0))
    if source == "news":
        n30 = math.expm1(f.get("news_30d", 0.0)) + n
        n90 = math.expm1(f.get("news_90d", 0.0)) + n
        n365 = math.expm1(f.get("news_365d", 0.0)) + n
        g["news_30d"], g["news_90d"], g["news_365d"] = _log1p(n30), _log1p(n90), _log1p(n365)
        g["news_accel"] = math.log((n30 * 12 + 1) / (n365 + 1))
    g.update(derived(g))
    g.update(cross_features(g))
    return g


# Доля объёма ряда, по накоплению которой считается «возраст» технологии
# в источнике. Год первого ненулевого значения для этого не годится: у
# «agentic payments» ряд GitHub 2, 0, 0, 0, 3, 3, 445, 446 — два случайных
# репозитория 2019 года давали возраст 7 лет и обнуляли признак новизны,
# хотя термин родился в 2025. Десятая часть объёма отсекает такие хвосты и
# при этом не сдвигает оценку у ровных рядов зрелых технологий.
FIRST_AGE_QUANTILE = 0.1


def first_age(counts: list[int], years: list[int]) -> float:
    """Возраст года, к которому накопилось 10 % объёма ряда.

    Пустой ряд — «нет данных»: WINDOW_YEARS + 2, то же значение, что и раньше.
    У ряда с единственным ненулевым годом результат совпадает с прежним
    «годом первого упоминания».
    """
    total = sum(counts)
    if total <= 0:
        return float(WINDOW_YEARS + 2)
    acc = 0
    for y, n in zip(years, counts):
        acc += n
        if acc >= total * FIRST_AGE_QUANTILE:
            return float(years[-1] - y)
    return 0.0


def series_features(prefix: str, counts: dict[int, int], years: list[int]) -> dict[str, float]:
    """Признаки одного временного ряда."""
    c = [counts.get(y, 0) for y in years]
    total = sum(c)
    last2 = sum(c[-2:])
    prev2 = sum(c[-4:-2])
    older = sum(c[:-4])
    active = [y for y, n in zip(years, c) if n > 0]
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
        f"{prefix}_first_age": first_age(c, years),
        f"{prefix}_active_years": float(len(active)),
        f"{prefix}_slope": slope,
    }


# Русские описания признаков. Это словарь ОПИСАНИЙ, а не список входов модели:
# вход модели — `feature_names()` (см. MODEL_FEATURES и NOT_IN_MODEL ниже).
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
        f"{_k}_new": f"технология моложе 4 лет (10 % объёма ряда): {_ru}",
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
    "min_first_age": "возраст самого свежего источника (10 % объёма ряда), лет",
    "max_first_age": "возраст самого давнего источника (10 % объёма ряда), лет",
    "w_first_age": "возраст технологии (10 % объёма ряда), взвешенный по объёму источников, лет",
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
# Контекст «И-объёма»: масштаб темы по словам названия и доля точной фразы в нём.
for _k, _ru in BAG_SOURCES.items():
    FEATURE_RU[f"bag_{_k}_volume"] = f"объём по всем словам названия (не по фразе): {_ru} (лог.)"
    FEATURE_RU[f"bag_{_k}_last2"] = f"тот же объём за последние 2 года: {_ru} (лог.)"
    FEATURE_RU[f"bag_{_k}_recent_share"] = f"доля последних 2 лет в объёме по всем словам названия: {_ru}"
    FEATURE_RU[f"phrase_share_{_k}"] = f"насколько название устоялось как термин: доля фразы в этом объёме, {_ru} (лог.)"


# --------------------------------------------------------------------------
# Знак коэффициента по смыслу признака
# --------------------------------------------------------------------------
# У части признаков направление задано методологией, а не данными: свежесть,
# рождение ряда и рост могут только повышать вероятность сигнала, а доля старых
# упоминаний, возраст ряда, зрелость по Википедии и «устоявшаяся фраза» —
# только понижать. Обратный знак означает, что признак работает не как замер
# стадии, а как метка класса нашей выборки, и объяснение вердикта на защите
# будет противоречить методологии («упоминание свежее — значит, не сигнал»).
#
# +1 — коэффициент обязан быть неотрицательным, −1 — неположительным.
# Признаки, которых здесь нет, знака не имеют (объём, присутствие, контекст).
# Проверку делает `scripts/train_stage1.py` после обучения; признак, который
# раз за разом берёт запрещённый знак, переносится в NOT_IN_MODEL.
FEATURE_SIGN: dict[str, int] = {}
for _k in COUNT_SOURCES:
    FEATURE_SIGN[f"{_k}_new"] = +1              # ряд родился недавно
    FEATURE_SIGN[f"{_k}_recent_share"] = +1     # объём пришёлся на последние 2 года
    FEATURE_SIGN[f"{_k}_slope_sat"] = +1        # ряд растёт
    FEATURE_SIGN[f"{_k}_older_share"] = -1      # упоминания старше 4 лет
FEATURE_SIGN.update({
    "birth_growth": +1, "rise_index": +1, "born_share": +1, "n_born_sources": +1,
    "new_source_share": +1, "n_new_sources": +1, "n_growing": +1,
    "mean_recent_share": +1, "w_recent_share": +1, "news_accel": +1,
    "mean_older_share": -1, "w_older_share": -1, "mean_fall": -1, "fall_index": -1,
    "hype_growth": -1, "min_first_age": -1, "max_first_age": -1, "w_first_age": -1,
    "n_old": -1, "wiki_maturity": -1,
})
for _k in BAG_SOURCES:
    FEATURE_SIGN[f"phrase_share_{_k}"] = -1     # чем устойчивее фраза, тем зрелее термин


# --------------------------------------------------------------------------
# Что считается, но на вход модели не подаётся
# --------------------------------------------------------------------------
# Две причины, обе измерены 18.09.2026 на data/features/stage1.jsonl
# (docs/model-report.md, раздел «Устойчивость к свежей новости»).
#
# 1. «живая лента» — признак меняется от одного свежего документа и на чужой
#    машине получается другим. Это все новостные признаки: ряд `news_*` и окна
#    `news_30d/90d/365d`. Ряд новостей собирается самим сервисом из RSS
#    (src/ws/sources/news.py), в базе 1 837 записей, из них 1 817 — за
#    последние две недели, то есть «ряда за 8 лет» у новостей нет. В обучающей
#    выборке новости нашлись у 1 позитива из 100 и у 36 негативов из 156,
#    поэтому модель читала их как метку класса: одно свежее попадание роняло
#    вероятность позитива в среднем на 0,40 и уводило под порог 50 сигналов
#    из 99, а на чистой машине с пустой базой лент «generative AI» получал
#    0,94 вместо 0,11 и «digital twin» 0,57 вместо 0,10.
# 2. «знак против смысла» — признак из FEATURE_SIGN, который на этой выборке
#    устойчиво берёт запрещённый знак (проверено отсевом: обучаем, убираем
#    нарушителей, повторяем, пока нарушений нет; тот же набор даёт обучение
#    логистической регрессии с ограничениями-границами L-BFGS-B). Причина
#    общая: у позитивов ряды чаще пустые, и «свежесть» подменяет собой
#    «источник вообще что-то нашёл» — роль присутствия уже играет
#    `{источник}_present`.
NOT_IN_MODEL: dict[str, str] = {}
NOT_IN_MODEL.update({f"news_{_s}": "живая лента"
                     for _s in ("total", "last2", "present", "new", "recent_share",
                                "older_share", "active_years", "slope_sat")})
NOT_IN_MODEL.update({_n: "живая лента" for _n in ("news_30d", "news_90d", "news_365d", "news_accel")})
NOT_IN_MODEL.update({_n: "знак против смысла" for _n in (
    "openalex_recent_share", "openalex_slope_sat",
    "arxiv_new", "arxiv_recent_share", "arxiv_older_share", "arxiv_slope_sat",
    "github_new", "github_recent_share", "github_slope_sat",
    "huggingface_new", "huggingface_recent_share", "huggingface_slope_sat",
    "techcrunch_slope_sat",
    "rise_index", "n_born_sources", "n_new_sources", "n_growing",
    "min_first_age", "mean_recent_share", "w_older_share", "w_recent_share",
    "wiki_maturity", "phrase_share_techcrunch", "phrase_share_github",
)})

# Вход модели: порядок из FEATURE_RU, без NOT_IN_MODEL.
MODEL_FEATURES: list[str] = [_n for _n in FEATURE_RU if _n not in NOT_IN_MODEL]


# Потолок потоков на расчёт признаков. Раньше потолка не было вовсе:
# `extract_many(names, workers=6)` запускал шесть потоков, и КАЖДЫЙ в
# `extract()` создавал свой `ThreadPoolExecutor(max_workers=len(COUNT_SOURCES))`
# — восемь потоков на термин, 48 живых потоков одновременно, и 448 созданий
# пула за запрос на 56 кандидатах (ревизия 1, п. 14). На ВМ 2 vCPU / 4 ГБ при
# двух воркерах это под 170 потоков вместе с подтверждениями.
#
# Теперь пул один на экстрактор и создаётся один раз. Размер: столько, чтобы
# восемь источников одного термина шли параллельно и при этом несколько
# терминов перекрывались (узкие места — GitHub и TechCrunch — всё равно
# держат свои общие ограничители темпа, поэтому больше потоков скорости не
# добавят, а память съедят).
POOL_SIZE = 16
# Сколько терминов считаем одновременно. Держится отдельным маленьким пулом:
# скорость шага задают общие ограничители темпа GitHub и TechCrunch, а не
# число терминов в работе.
TERM_LANES = 6


def _pool_size() -> int:
    try:
        n = int(os.getenv("WS_FEATURE_THREADS") or 0)
    except ValueError:
        n = 0
    return max(n or POOL_SIZE, 2)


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
        self._pool: ThreadPoolExecutor | None = None
        self._pool_lock = threading.Lock()

    # --- общий пул -------------------------------------------------------
    def pool(self) -> ThreadPoolExecutor:
        """Один пул на экстрактор: создаётся лениво, живёт до `close()`."""
        with self._pool_lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=_pool_size(),
                                                thread_name_prefix="ws-feat")
            return self._pool

    def close(self) -> None:
        """Отпустить потоки. Идемпотентно."""
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)

    # --- один термин -----------------------------------------------------
    def extract(self, term: str) -> dict[str, float]:
        f: dict[str, float] = {}

        def one(key: str) -> tuple[str, dict[int, int] | None]:
            """Ряд по годам. None — источник не ответил (не то же, что пустой ряд)."""
            src = self.sources.get(key)
            if src is None:
                return key, None
            try:
                return key, src.year_counts(term, self.years)
            except Exception as e:  # источник не должен ронять расчёт
                log.warning("источник %s отказал на «%s»: %s", key, term, e)
                return key, None

        def bag(key: str) -> tuple[str, tuple[int, int] | None]:
            """Контекстный И-объём: за всё окно и за последние два года.

            Если коннектор умеет отвечать обоими числами сразу (`bag_totals`),
            спрашиваем так: у GitHub это экономит целый поиск на кандидата
            при общей паузе 2,1 с (ревизия 3, §6 п. 2).

            `None` — источник не ответил. Раньше отказ возвращался парой нулей
            и был неотличим от честного «по словам названия ничего нет»: замер
            по рабочей модели показал, что расходится 10 входов модели из 71,
            медиана сдвига вероятности −0,093, а через порог 0,38 перескакивает
            18 % кандидатов — и `unknown_sources()` при этом молчит.
            """
            src = self.sources.get(key)
            if src is None:
                return key, None
            both = getattr(src, "bag_totals", None)
            try:
                if both is not None:
                    got = both(term, self.years)
                    if got is None:
                        return key, None
                    a, b = got
                    return key, (int(a or 0), int(b or 0))
                fn = getattr(src, "bag_total", None)
                if fn is None:
                    return key, None
                total = fn(term, self.years)
                if total is None:
                    return key, None
                last2 = fn(term, self.years[-2:])
                if last2 is None:
                    return key, None
                return key, (int(total), int(last2))
            except Exception as e:
                log.warning("И-объём %s отказал на «%s»: %s", key, term, e)
                return key, None

        def wiki() -> dict:
            if self.wikipedia is None:
                return {}
            try:
                return self.wikipedia.profile(term) or {}
            except Exception as e:
                log.warning("википедия отказала на «%s»: %s", term, e)
                return {}

        def news() -> dict:
            if self.news_store is None:
                return {}
            try:
                return self.news_store.recent_counts(term, days=(30, 90, 365)) or {}
            except Exception as e:
                log.warning("новостное хранилище отказало на «%s»: %s", term, e)
                return {}

        # Источники независимы и у каждого свой лимит — опрашиваем параллельно
        # в ОБЩЕМ пуле. `runctx.bind` переносит прогон в поток пула: иначе
        # потолки источников считались бы не на этот пользовательский запрос,
        # а в общий процессный счётчик (см. `ws.sources.runctx`).
        ex = self.pool()
        counts = list(ex.map(runctx.bind(one), COUNT_SOURCES))
        bags = list(ex.map(runctx.bind(bag), BAG_SOURCES))
        # Википедия и новостное хранилище шли последовательно ПОСЛЕ закрытия
        # пула — теперь в том же пуле, вместе с источниками.
        prof_future = ex.submit(runctx.bind(wiki))
        rc_future = ex.submit(runctx.bind(news))

        for key, series in counts:
            if series is None:
                # Источник не ответил: пишем только отметку, рядовых признаков
                # по нему нет вовсе. Ноль означал бы «ответил, ничего нет».
                f[f"{key}{KNOWN_SUFFIX}"] = 0.0
                continue
            f[f"{key}{KNOWN_SUFFIX}"] = 1.0
            f.update(series_features(key, series, self.years))
        for key, got in bags:
            # Отметка «источник И-объёма ответил» — такая же, как у рядов.
            # В модель она не подаётся: вход остаётся 71 признак, а сами
            # `bag_*` при отказе просто НЕ пишутся, и `to_vector` заполняет их
            # нулём — численно как раньше, но потребитель теперь может
            # отличить отказ от пустоты и обязан это делать.
            f[f"bag_{key}{KNOWN_SUFFIX}"] = 0.0 if got is None else 1.0
            if got is None:
                continue
            total, last2 = got
            f[f"bag_{key}_volume"] = _log1p(total)
            f[f"bag_{key}_last2"] = _log1p(last2)
            f[f"bag_{key}_recent_share"] = (last2 / total) if total else 0.0

        # Википедия — прямой признак зрелости: у зарождающейся технологии
        # либо нет статьи, либо она свежая и малопосещаемая.
        prof = prof_future.result()
        created = prof.get("created") or ""
        age = (self.end_year - int(created[:4])) if created[:4].isdigit() else 0
        f.update({
            "wiki_exists_en": 1.0 if prof.get("exists_en") else 0.0,
            "wiki_exists_ru": 1.0 if prof.get("exists_ru") else 0.0,
            "wiki_age": float(max(age, 0)),
            "wiki_pageviews": _log1p(prof.get("pageviews_12m") or 0),
        })

        # Новостная скорость по накопленному хранилищу лент.
        rc = rc_future.result()
        n30, n90, n365 = (rc.get(30, 0), rc.get(90, 0), rc.get(365, 0))
        f.update({
            "news_30d": _log1p(n30),
            "news_90d": _log1p(n90),
            "news_365d": _log1p(n365),
            "news_accel": math.log((n30 * 12 + 1) / (n365 + 1)),
        })

        f.update(derived(f))

        # Перекрёстные признаки: где технология «живёт».
        f.update(cross_features(f))
        return f

    # --- много терминов --------------------------------------------------
    def extract_many(self, terms: list[str], workers: int = 4, progress=None) -> dict[str, dict[str, float]]:
        """Признаки для списка терминов; параллелизм умеренный, лимиты держат коннекторы.

        Потоков на шаг теперь два уровня и оба с потолком: `workers` терминов
        одновременно (но не больше `TERM_LANES`) и общий пул источников на
        `POOL_SIZE` потоков, один на весь шаг. Пулы источников больше не
        создаются на каждый термин — на 56 кандидатах это было 448 созданий
        пула и до 48 живых потоков разом (ревизия 1, п. 14).

        Пулы РАЗНЫЕ намеренно: задачи-термины ждут задач-источников, и будь
        пул один, термины могли бы занять все потоки и ждать сами себя.
        """
        out: dict[str, dict[str, float]] = {}
        if not terms:
            return out
        lanes = max(1, min(int(workers) or 1, TERM_LANES))
        self.pool()                      # общий пул источников поднимаем заранее
        with ThreadPoolExecutor(max_workers=lanes, thread_name_prefix="ws-term") as ex:
            for term, feats in zip(terms, ex.map(runctx.bind(self._safe_extract), terms)):
                out[term] = feats
                if progress:
                    progress(f"признаки: {len(out)}/{len(terms)} — {term}")
        return out

    def extract_one(self, term: str) -> dict[str, float]:
        """Один термин для очереди конвейера (`stage2.features_within`).

        Та же защита от отказа, что у `_safe_extract`; отдельное имя — потому
        что это публичный вход: конвейер с 25.09.2026 подаёт термины по одному
        (очередь с жёстким дедлайном и приоритетной вставкой), а не пачками
        через `extract_many`, и двойники экстрактора в тестах реализуют его.
        """
        return self._safe_extract(term)

    def _safe_extract(self, term: str) -> dict[str, float]:
        """Один термин так, чтобы его отказ не ронял весь шаг признаков.

        Пустой словарь возвращать нельзя: `known()` при отсутствии
        `{источник}_known` отвечает «источник ответил» (умолчание сделано ради
        словарей из датасета, где отметок нет и все ряды получены). Поэтому
        кандидат с полностью провалившимся расчётом выглядел как «все восемь
        источников ответили, нигде ничего нет» — вероятность считалась по
        нулевому вектору, правила зрелости работали по нулям, а
        `unknown_sources()` молчал. Проставляем отметки явно: вход модели от
        этого не меняется (`_known` в `MODEL_FEATURES` нет), а потребитель
        видит правду.
        """
        try:
            return self.extract(term)
        except Exception as e:      # noqa: BLE001
            log.warning("признаки «%s» не посчитаны: %s", term, e)
            out = {f"{k}{KNOWN_SUFFIX}": 0.0 for k in COUNT_SOURCES}
            out.update({f"bag_{k}{KNOWN_SUFFIX}": 0.0 for k in BAG_SOURCES})
            return out


def feature_names() -> list[str]:
    """Стабильный порядок признаков на входе модели.

    Шире словаря признаков: `extract()` считает и то, что модели не подаётся
    (сырые ряды, новости, зрелость по Википедии) — это нужно этапу 2, правилам
    исключения и тексту объяснений. Список входов — MODEL_FEATURES.
    """
    return list(MODEL_FEATURES)


def to_vector(feats: dict[str, float]) -> list[float]:
    return [float(feats.get(k, 0.0)) for k in feature_names()]
