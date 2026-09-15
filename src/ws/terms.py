"""Извлечение кандидатов в технологические тренды из текстов работ.

Главная проблема, ради которой написан модуль: готовые keywords OpenAlex содержат
мусор («Computer science», «Key (lock)», «Process (computing)») и слишком общие
слова. Поэтому кандидатов извлекаем сами из заголовков и аннотаций как n-граммы
с фильтрацией по стоп-словам, границам фразы и специфичности.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

# Общенаучные и служебные слова: n-грамма не может начинаться или кончаться на них.
BOUNDARY_STOP = {
    "a", "an", "the", "of", "in", "on", "for", "with", "and", "or", "to", "by",
    "from", "as", "at", "is", "are", "was", "were", "be", "been", "this", "that",
    "these", "those", "we", "our", "it", "its", "their", "which", "such", "can",
    "may", "also", "not", "no", "than", "then", "but", "if", "into", "over",
    "under", "between", "within", "using", "used", "use", "based", "via", "per",
    "new", "novel", "recent", "current", "present", "proposed", "different",
    "various", "several", "many", "more", "most", "high", "low", "large", "small",
    "first", "second", "one", "two", "three", "both", "all", "each", "other",
    "however", "thus", "here", "study", "paper", "article", "work", "research",
    "results", "result", "method", "methods", "approach", "approaches", "analysis",
    "review", "case", "data", "model", "models", "system", "systems", "problem",
    "problems", "application", "applications", "performance", "effect", "effects",
    "development", "design", "evaluation", "comparison", "framework", "process",
    "processes", "technique", "techniques", "algorithm", "algorithms", "based",
    "show", "shows", "shown", "propose", "proposed", "present", "presents",
    "paper", "conclusion", "conclusions", "introduction", "background", "purpose",
    "objective", "objectives", "aim", "aims", "methodology", "findings", "value",
}

# Слова, полностью запрещённые внутри кандидата: делают фразу неспецифичной.
HARD_STOP = {
    "et", "al", "e.g", "i.e", "fig", "table", "eq", "ref", "doi", "http", "https",
    "elsevier", "springer", "wiley", "ieee", "acm", "mdpi", "copyright", "rights",
    "reserved", "abstract", "keywords", "author", "authors", "university",
    "department", "institute", "college", "school", "journal", "conference",
    "proceedings", "chapter", "book", "editor", "editors", "press", "publication",
    # Общенаучная лексика, засорявшая выдачу на первом прогоне 9 сентября:
    "integration", "challenges", "challenge", "enhancing", "enhance", "enhanced",
    "cited", "citation", "minimal", "integrative", "generalizability", "epistemic",
    "stewardship", "likert", "benchmarks", "benchmark", "assessment", "outcomes",
    "outcome", "tools", "tool", "support", "quality", "improvement", "improving",
    "implementation", "adoption", "acceptance", "perception", "perceptions",
    "attitudes", "awareness", "knowledge", "education", "training", "practice",
    "management", "strategy", "strategies", "policy", "policies", "governance",
    "ethics", "ethical", "impact", "impacts", "influence", "role", "potential",
    "future", "trends", "overview", "perspective", "perspectives", "insights",
    "advances", "advancements", "progress", "state", "art", "survey", "scoping",
    "systematic", "narrative", "qualitative", "quantitative", "empirical",
    "experimental", "theoretical", "comparative", "cross-sectional", "longitudinal",
    "cohort", "randomized", "controlled", "trial", "patients", "participants",
    "students", "clinicians", "physicians", "nurses", "experts", "stakeholders",
    "users", "customers", "employees", "workers", "professionals", "researchers",
    "significant", "significantly", "accuracy", "precision", "recall", "sensitivity",
    "specificity", "efficiency", "effectiveness", "reliability", "validity",
    "feasibility", "usability", "satisfaction", "engagement", "experience",
    "context", "contexts", "domain", "domains", "field", "fields", "area", "areas",
    "sector", "sectors", "industry", "industries", "country", "countries",
    "region", "regions", "global", "international", "national", "local",
}

# Служебные и дискурсивные слова, запрещённые В ЛЮБОЙ ПОЗИЦИИ фразы.
# Без них в выдачу лезли обороты вида «should focus», «has transformed»,
# «met the inclusion», «technologies like», «through advanced».
FUNCTION_ANY = {
    "like", "unlike", "such", "should", "would", "could", "must", "shall", "will",
    "may", "might", "can", "has", "have", "had", "having", "does", "did", "doing",
    "is", "are", "was", "were", "being", "been", "be", "am",
    "how", "why", "what", "when", "where", "who", "whom", "whose", "which",
    "through", "throughout", "during", "before", "after", "while", "since",
    "because", "although", "though", "unless", "whether", "either", "neither",
    "however", "therefore", "moreover", "furthermore", "nevertheless", "hence",
    "thus", "also", "still", "yet", "already", "always", "often", "usually",
    "typically", "generally", "particularly", "especially", "mainly", "mostly",
    "highly", "very", "much", "less", "least", "well", "better", "best", "worse",
    "including", "included", "includes", "include", "excluding", "regarding",
    "concerning", "according", "respectively", "namely", "versus",
    "met", "meet", "meeting", "focus", "focused", "focuses", "focusing",
    "published", "publish", "reported", "report", "reports", "reporting",
    "identified", "identify", "found", "find", "revealed", "reveal", "observed",
    "demonstrated", "demonstrate", "suggest", "suggests", "suggested", "indicate",
    "indicates", "indicated", "conducted", "conduct", "performed", "perform",
    "applied", "apply", "applies", "obtained", "obtain", "achieved", "achieve",
    "provided", "provide", "provides", "aimed", "aim", "aims", "explored",
    "explore", "examined", "examine", "investigated", "investigate", "addressed",
    "address", "addresses", "developed", "develop", "develops", "transformed",
    "transform", "transforms", "highlight", "highlights", "highlighted",
    "criteria", "criterion", "inclusion", "exclusion", "literature", "comprehensive",
    "narrative", "scoping", "eligible", "eligibility", "screened",
    "articles", "publications", "papers", "records", "databases", "database",
    "search", "searches", "searched", "keywords", "terms", "term",
}

# Окончания, допустимые в конце технологического термина, даже если похожи на глагол.
TECH_ING_WHITELIST = {
    "learning", "computing", "modeling", "modelling", "imaging", "sensing",
    "printing", "manufacturing", "engineering", "processing", "monitoring",
    "sequencing", "editing", "mapping", "forecasting", "tracking", "routing",
    "scheduling", "clustering", "encoding", "decoding", "streaming", "caching",
    "prompting", "reasoning", "planning", "grounding", "tuning", "training",
    "harvesting", "charging", "cooling", "welding", "coating", "casting",
}

# Морфологические признаки технологического термина в одном слове.
TECH_SINGLE_SUFFIX = (
    "omics", "tronics", "onics", "istry", "genesis", "ography", "metry",
    "scopy", "therapy", "informatics", "computing", "chain", "net", "gan",
)

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9\-]{1,}")


def looks_like_technology(phrase: str) -> bool:
    """Грубый морфологический фильтр «это название технологии, а не общее слово».

    Технологии почти всегда называются словосочетанием («federated learning»,
    «solid-state battery») либо однословным термином с характерной морфологией
    («multi-omics», «neuromorphic», «blockchain»). Одиночные общие существительные
    отсекаются: именно они забивали выдачу на первом прогоне.

    Дополнительно отсекаются глагольные и дискурсивные обороты: они многословны
    и поэтому проходили бы проверку на словосочетание.
    """
    words = phrase.split()

    if any(w in FUNCTION_ANY for w in words):
        return False

    last = words[-1]
    if last.endswith("ing") and last not in TECH_ING_WHITELIST:
        return False
    if last.endswith("ed") and not last.endswith(("based", "aided", "assisted",
                                                  "guided", "enabled", "coupled",
                                                  "doped", "layered", "printed")):
        return False
    if last.endswith("ly"):
        return False

    if len(words) >= 2:
        return True
    w = words[0]
    if "-" in w and len(w) >= 7:
        return True
    if w.endswith(TECH_SINGLE_SUFFIX):
        return True
    return False


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def ngrams(tokens: list[str], n_min: int = 1, n_max: int = 3) -> list[str]:
    """n-граммы с отсечением по границам и внутренним стоп-словам."""
    out = []
    L = len(tokens)
    for n in range(n_min, n_max + 1):
        for i in range(L - n + 1):
            gram = tokens[i:i + n]
            if any(w in HARD_STOP for w in gram):
                continue
            if gram[0] in BOUNDARY_STOP or gram[-1] in BOUNDARY_STOP:
                continue
            if any(len(w) < 3 for w in gram):
                continue
            phrase = " ".join(gram)
            if len(phrase) < 5:
                continue
            if not looks_like_technology(phrase):
                continue
            out.append(phrase)
    return out


class TermIndex:
    """Счётчики термин x год по корпусу области.

    counts[term][year] — число РАБОТ года, содержащих термин (документная частота,
    не частота вхождений: так требует и Porter, и Yoon DoD).
    """

    def __init__(self, n_min: int = 1, n_max: int = 3):
        self.n_min = n_min
        self.n_max = n_max
        self.counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.totals: dict[int, int] = defaultdict(int)
        self.subfields: dict[str, dict[int, set]] = defaultdict(lambda: defaultdict(set))
        self.examples: dict[str, list[dict]] = defaultdict(list)
        self.title_counts: Counter = Counter()
        self.domains: dict[str, Counter] = defaultdict(Counter)
        self.institutions: dict[str, Counter] = defaultdict(Counter)
        self.countries: dict[str, Counter] = defaultdict(Counter)
        self.n_works = 0

    def add_work(self, year: int, text: str, subfield: str | None = None,
                 meta: dict | None = None,
                 institutions: list[str] | None = None,
                 countries: list[str] | None = None,
                 title: str | None = None,
                 domain: str | None = None) -> None:
        self.totals[year] += 1
        self.n_works += 1
        toks = tokenize(text)
        seen = set(ngrams(toks, self.n_min, self.n_max))

        # Термины, названные в заголовке: заголовки насыщены именными группами,
        # а дискурсивные обороты живут в аннотациях. Сильный дешёвый признак.
        if title:
            for t in set(ngrams(tokenize(title), self.n_min, self.n_max)):
                self.title_counts[t] += 1

        for term in seen:
            self.counts[term][year] += 1
            if subfield:
                self.subfields[term][year].add(subfield)
            if meta and len(self.examples[term]) < 5:
                self.examples[term].append(meta)
            if institutions:
                self.institutions[term].update(institutions)
            if countries:
                self.countries[term].update(countries)
            if domain:
                self.domains[term][domain] += 1

    def prune(self, min_total: int = 7, max_share: float = 0.30) -> None:
        """Удаляет редкий шум и слишком общие термины области."""
        drop = []
        for term, per_year in self.counts.items():
            total = sum(per_year.values())
            if total < min_total or total / max(self.n_works, 1) > max_share:
                drop.append(term)
        for term in drop:
            self.counts.pop(term, None)
            self.subfields.pop(term, None)
            self.examples.pop(term, None)
            self.institutions.pop(term, None)
            self.countries.pop(term, None)

    def prune_not_in_titles(self, min_title_hits: int = 2) -> int:
        """Оставляет только термины, которые кто-то вынес в заголовок работы."""
        drop = [t for t in list(self.counts) if self.title_counts.get(t, 0) < min_title_hits]
        for t in drop:
            self.counts.pop(t, None)
            self.subfields.pop(t, None)
            self.examples.pop(t, None)
            self.institutions.pop(t, None)
            self.countries.pop(t, None)
        return len(drop)

    def prune_unspecific(self, max_subfields: int = 12) -> int:
        """Убирает термины, размазанные по слишком многим тематическим областям.

        Технология живёт в нескольких смежных subfield; общее слово встречается
        везде. Признак измеримый и объяснимый жюри, в отличие от ручного стоп-листа.
        """
        drop = []
        for term, per_year in self.subfields.items():
            if term not in self.counts:
                continue
            allsf = set().union(*per_year.values()) if per_year else set()
            if len(allsf) > max_subfields:
                drop.append(term)
        for t in drop:
            self.counts.pop(t, None)
            self.subfields.pop(t, None)
            self.examples.pop(t, None)
            self.institutions.pop(t, None)
            self.countries.pop(t, None)
        return len(drop)

    @staticmethod
    def _singular(term: str) -> str:
        """Грубая нормализация числа для склейки «smart grid» и «smart grids»."""
        w = term.split()
        if w and w[-1].endswith("s") and not w[-1].endswith(("ss", "us", "is", "ics")):
            w[-1] = w[-1][:-1]
        return " ".join(w)

    def dedupe_plurals(self) -> int:
        """Оставляет одну форму термина: ту, что встречается чаще."""
        groups: dict[str, list[str]] = defaultdict(list)
        for t in list(self.counts):
            groups[self._singular(t)].append(t)
        dropped = 0
        for _, forms in groups.items():
            if len(forms) < 2:
                continue
            keep = max(forms, key=lambda t: sum(self.counts[t].values()))
            for t in forms:
                if t == keep:
                    continue
                for y, n in self.counts[t].items():
                    self.counts[keep][y] = self.counts[keep].get(y, 0)
                self.counts.pop(t, None)
                self.subfields.pop(t, None)
                self.examples.pop(t, None)
                self.institutions.pop(t, None)
                self.countries.pop(t, None)
                dropped += 1
        return dropped

    def dedupe_substrings(self, ratio: float = 0.85) -> None:
        """Убирает короткую n-грамму, если она почти всегда встречается внутри длинной.

        «diffusion» уходит, если 85% её работ содержат «diffusion model».
        """
        terms = sorted(self.counts, key=lambda t: (-len(t.split()), t))
        totals = {t: sum(self.counts[t].values()) for t in terms}
        drop = set()
        by_word: dict[str, list[str]] = defaultdict(list)
        for t in terms:
            for w in t.split():
                by_word[w].append(t)
        for short in terms:
            if short in drop:
                continue
            n_short = len(short.split())
            cands = set()
            for w in short.split():
                cands.update(by_word.get(w, []))
            for long in cands:
                if long == short or len(long.split()) <= n_short:
                    continue
                if f" {short} " not in f" {long} ":
                    continue
                if totals[short] > 0 and totals[long] / totals[short] >= ratio:
                    drop.add(short)
                    break
        for t in drop:
            self.counts.pop(t, None)
            self.subfields.pop(t, None)
            self.examples.pop(t, None)
