"""Метрики зарождения технологического тренда.

Ядро — Emergence Score из статьи:
Porter A.L., Garner J., Carley S.F., Newman N.C.
"Emergence scoring to identify frontier R&D topics and key players",
Technological Forecasting and Social Change, 2019, 146, 628-643.
Открытая версия: https://par.nsf.gov/servlets/purl/10076502

Формула воспроизведена дословно, см. research/01-методология-слабых-сигналов.md, раздел 2.2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

# Пороги Porter et al. (2019), раздел 2.2.3 статьи. Значения авторские.
MIN_YEARS = 3           # (a) термин встречается минимум в 3 разных годах
MIN_RECORDS = 7         # (b) минимум 7 записей с термином
MIN_ACTIVE_BASE = 2.0   # (c) активный/базовый период по числу записей >= 2:1
MAX_BASE_SHARE = 0.15   # (d) термин не более чем в 15% записей базового периода
ESCORE_THRESHOLD = 1.77 # порог отсечения, sqrt(pi)

BASE_YEARS = 3          # базовый период
ACTIVE_YEARS = 7        # активный период


@dataclass
class TermSeries:
    """Годовой ряд по термину внутри области поиска.

    term      — название кандидата
    counts    — {год: число записей области, содержащих термин}
    totals    — {год: общее число записей области в этом году}
    years     — отсортированное окно лет (базовый + активный период)
    """
    term: str
    counts: dict[int, int]
    totals: dict[int, int]
    years: list[int]

    def c(self, periods: list[int]) -> int:
        """Число записей с термином в указанных периодах активного окна (1-based)."""
        return sum(self.counts.get(self._year(p), 0) for p in periods)

    def n_sqrt_sum(self, periods: list[int]) -> float:
        """Сумма корней из общего числа записей в указанных периодах."""
        return sum(math.sqrt(self.totals.get(self._year(p), 0)) for p in periods)

    def _year(self, period: int) -> int:
        """Период активного окна (1..ACTIVE_YEARS) -> календарный год."""
        return self.years[BASE_YEARS + period - 1]

    @property
    def base_years(self) -> list[int]:
        return self.years[:BASE_YEARS]

    @property
    def active_years(self) -> list[int]:
        return self.years[BASE_YEARS:]


@dataclass
class Components:
    """Компоненты составного индекса, все приведены к 0..1 кроме escore."""
    escore: float = 0.0          # сырой Emergence Score (Porter)
    e: float = 0.0               # нормированный escore
    novelty: float = 0.0         # N: первый год упоминания
    acceleration: float = 0.0    # A: ускорение
    persistence: float = 0.0     # P: устойчивость
    diffusion: float = 0.0       # X: кросс-доменная диффузия
    technicality: float = 0.0    # T: доля работ в технических доменах
    notability: float = 0.0      # W: есть ли статья в Википедии
    lead: float = 0.0            # L: патенты/гранты/компании
    quality: float = 0.0         # Q: качество источников
    first_year: int | None = None
    total_records: int = 0
    passed_filters: bool = False
    reject_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# Веса составного индекса. Стартовые значения, финальные подбираются на бэктесте.
WEIGHTS = {
    "e": 0.40,          # Emergence Score (Porter) — основной сигнал
    "novelty": 0.10,    # первый год упоминания (назван в ТЗ)
    "acceleration": 0.08,
    "persistence": 0.06,
    "diffusion": 0.06,
    "technicality": 0.12,  # это технология, а не социальный концепт
    "notability": 0.10,    # существует ли такая сущность (Википедия)
    "lead": 0.04,          # патенты/гранты/компании
    "quality": 0.04,
}

# Вклад домена OpenAlex в «техничность» кандидата. Технологии живут в физических
# и науках о жизни; Social Sciences внутри запроса про ИИ дают не технологии,
# а рассуждения о них («human agency», «organizational readiness»).
DOMAIN_TECH_WEIGHT = {
    "Physical Sciences": 1.0,
    "Life Sciences": 0.9,
    "Health Sciences": 0.5,
    "Social Sciences": 0.0,
}


def technicality(domain_counts: dict[str, int]) -> float:
    """Взвешенная доля работ термина в технических доменах."""
    total = sum(domain_counts.values())
    if not total:
        return 0.5
    acc = sum(DOMAIN_TECH_WEIGHT.get(d, 0.5) * n for d, n in domain_counts.items())
    return acc / total


def escore(ts: TermSeries) -> float:
    """Emergence Score по Porter et al. (2019).

    EScore = 2 * ActivePeriodTrend + (RecentTrend + MidToLastSlope)

    ActivePeriodTrend = C(5,6,7)/sum(sqrt(N(5,6,7))) - C(1,2,3)/sum(sqrt(N(1,2,3)))
    RecentTrend       = 10 * [ C(6,7)/sum(sqrt(N(6,7))) - C(4,5)/sum(sqrt(N(4,5))) ]
    MidToLastSlope    = 10 * [ C(7)/sqrt(N(7)) - C(4)/sqrt(N(4)) ] / (7 - 4)

    Деление на корень из общего числа записей — нормировка на рост базы данных.
    """
    def ratio(periods: list[int]) -> float:
        denom = ts.n_sqrt_sum(periods)
        return ts.c(periods) / denom if denom > 0 else 0.0

    active_trend = ratio([5, 6, 7]) - ratio([1, 2, 3])
    recent_trend = 10.0 * (ratio([6, 7]) - ratio([4, 5]))
    mid_to_last = 10.0 * (ratio([7]) - ratio([4])) / (7 - 4)

    return 2.0 * active_trend + (recent_trend + mid_to_last)


def passes_porter_filters(ts: TermSeries) -> tuple[bool, str]:
    """Пять порогов отбора кандидатов из статьи Porter (раздел 2.2.3).

    Порог (e) про несколько независимых авторов считается отдельно на уровне
    корпуса, здесь проверяются (a)-(d).
    """
    years_present = [y for y in ts.years if ts.counts.get(y, 0) > 0]
    if len(years_present) < MIN_YEARS:
        return False, f"менее {MIN_YEARS} лет присутствия"

    total = sum(ts.counts.get(y, 0) for y in ts.years)
    if total < MIN_RECORDS:
        return False, f"менее {MIN_RECORDS} записей"

    base = sum(ts.counts.get(y, 0) for y in ts.base_years)
    active = sum(ts.counts.get(y, 0) for y in ts.active_years)
    if base > 0 and active / base < MIN_ACTIVE_BASE:
        return False, "рост активный/базовый менее 2:1"

    base_total = sum(ts.totals.get(y, 0) for y in ts.base_years)
    if base_total > 0 and base / base_total >= MAX_BASE_SHARE:
        return False, "общий термин области (>=15% базового периода)"

    return True, ""


def first_mention_year(ts: TermSeries, min_works: int = 3, max_gap: int = 1) -> int | None:
    """Первый год устойчивого упоминания — метрика, названная в ТЗ.

    Не «год первой статьи», а первый год, начиная с которого термин набирает
    min_works работ и дальше не пропадает более чем на max_gap лет подряд.
    Это отсекает случайные одиночные упоминания и опечатки.
    """
    years = sorted(ts.counts)
    for i, y in enumerate(years):
        if ts.counts.get(y, 0) < min_works:
            continue
        gap = 0
        ok = True
        for y2 in years[i + 1:]:
            if ts.counts.get(y2, 0) == 0:
                gap += 1
                if gap > max_gap:
                    ok = False
                    break
            else:
                gap = 0
        if ok:
            return y
    return None


def novelty(first_year: int | None, current_year: int,
            fresh_years: int = 2, horizon: int = 12) -> float:
    """N: возраст термина. До fresh_years лет — 1.0, старше fresh+horizon — 0.0."""
    if first_year is None:
        return 0.0
    age = current_year - first_year
    return max(0.0, min(1.0, 1.0 - (age - fresh_years) / horizon))


def acceleration(ts: TermSeries) -> float:
    """A: ускорение — растёт ли темп роста. Считается на долях, не на абсолютах."""
    ys = ts.years
    if len(ys) < 3:
        return 0.0

    def share(y: int) -> float:
        tot = ts.totals.get(y, 0)
        return ts.counts.get(y, 0) / tot if tot > 0 else 0.0

    y2, y1, y0 = ys[-1], ys[-2], ys[-3]
    s2, s1, s0 = share(y2), share(y1), share(y0)
    g_recent = s2 / s1 if s1 > 0 else (2.0 if s2 > 0 else 0.0)
    g_prev = s1 / s0 if s0 > 0 else (2.0 if s1 > 0 else 0.0)
    raw = g_recent - g_prev
    return max(0.0, min(1.0, raw / 2.0))


def persistence(ts: TermSeries) -> float:
    """P: доля лет активного окна с присутствием термина, со штрафом за провалы."""
    act = ts.active_years
    if not act:
        return 0.0
    present = [1 if ts.counts.get(y, 0) > 0 else 0 for y in act]
    coverage = sum(present) / len(present)
    gaps = sum(1 for i in range(1, len(present)) if present[i] == 0 and present[i - 1] == 1)
    return max(0.0, coverage - 0.1 * gaps)


def diffusion(subfields_early: set, subfields_late: set) -> float:
    """X: кросс-доменная диффузия — расширяется ли набор областей."""
    if not subfields_early:
        return 1.0 if subfields_late else 0.0
    growth = len(subfields_late) / len(subfields_early) - 1.0
    return max(0.0, min(1.0, growth))


def minmax(values: list[float]) -> list[float]:
    """Приведение к 0..1 по всем кандидатам запроса."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def rank_norm(values: list[float]) -> list[float]:
    """Нормировка по перцентильному рангу — устойчива к выбросам.

    Min-max здесь не годится: на первом прогоне один термин с EScore 69 прижал
    все настоящие технологии к нулю. Porter в статье решает ту же проблему
    корнем, но для ранжирования кандидатов перцентиль честнее.
    """
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    order = sorted(range(n), key=lambda i: values[i])
    out = [0.0] * n
    for rank, i in enumerate(order):
        out[i] = rank / (n - 1)
    return out


def composite(c: Components, weights: dict[str, float] | None = None) -> float:
    """Итоговый индекс зарождения — взвешенная сумма компонент."""
    w = weights or WEIGHTS
    return (
        w["e"] * c.e
        + w["novelty"] * c.novelty
        + w["acceleration"] * c.acceleration
        + w["persistence"] * c.persistence
        + w["diffusion"] * c.diffusion
        + w["technicality"] * c.technicality
        + w["notability"] * c.notability
        + w["lead"] * c.lead
        + w["quality"] * c.quality
    )
