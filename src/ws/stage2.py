"""Этап 2: свободный запрос → ТОП-15 слабых сигналов с источниками.

Шаги (см. docs/architecture.md, диаграмма последовательности):
  1. LLM разбирает запрос в область и английские поисковые термины;
  2. параллельный сбор свежих документов из всех источников;
  3. LLM выписывает названия технологий только из найденных документов;
  4. для каждого кандидата — документы-подтверждения, признаки, модель этапа 1;
  5. балл по методике организаторов (стадия + тренд), исключение зрелых
     и шумовых кандидатов с указанием причины;
  6. русские карточки для ТОП-15 — строго по документам, с пометкой «автоперевод».
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from .classifier import Classifier, TECH
from .features import FEATURE_RU, FeatureExtractor
from .llm import LLM, CallLog
from .model import Stage1Model
from .sources.base import (BLOG, CODE, COMPANY, DATA, MODEL, NEWS, PATENT, PREPRINT,
                           PUBLICATION, SourceDoc)

log = logging.getLogger(__name__)

# Из каких источников собираем документы для извлечения кандидатов и сколько
# брать. Порядок важен: сигналы методологов рождаются в новостях о стартапах,
# раундах и релизах, поэтому венчурно-новостные источники идут первыми и
# получают больше мест, а научные — меньше (иначе выдачу заполняют
# названия из заголовков отдельных статей).
HARVEST = {"gnews": 30, "news": 20, "techcrunch": 20, "yc": 12, "github": 8, "huggingface": 4,
           "epo": 5, "arxiv": 5, "openalex": 5}
# Репозитории «сырых» препринтов и дубликатов — не источник, а шум.
JUNK_VENUES = ("zenodo", "ssrn", "researchgate", "preprints.org", "authorea")
# GitHub здесь намеренно нет: его лимит (10 запросов/мин без токена) —
# главный тормоз живого демо, а ряд по годам GitHub и так входит в признаки.
EVIDENCE = ("gnews", "news", "techcrunch", "arxiv", "openalex", "epo")
NEWSY = ("gnews", "news", "techcrunch", "yc")
MAX_CANDIDATES = 30
LOW_CONFIDENCE = 0.25          # ниже — модель уверенно относит к зрелым
# Модификаторы для новостного поиска: венчурные новости — родина сигналов.
VENTURE_SUFFIXES = (" startup", " launches")
STAGE_RU = {1: "концепция/исследование", 2: "прототип/PoC", 3: "пилот", 4: "раннее внедрение"}
TREND_RU = {1: "стабильный", 2: "растёт", 3: "растёт быстро"}
# Слова-обёртки: имя, составленное только из них (плюс слова самого
# направления), — не технология, а общее понятие: «ai-powered robots»,
# «edge ai infrastructure», «ai security framework».
GENERIC_WORDS = {
    "ai", "ml", "powered", "driven", "native", "enabled", "based", "augmented", "assisted",
    "platform", "platforms", "solution", "solutions", "infrastructure", "framework", "frameworks",
    "architecture", "architectures", "system", "systems", "application", "applications", "app",
    "apps", "tool", "tools", "innovation", "innovations", "technology", "technologies", "tech",
    "software", "stack", "service", "services", "scalable", "secure", "security", "smart",
    "intelligent", "advanced", "generative", "digital", "cloud", "data", "model", "models",
    "engine", "engines", "approach", "approaches", "method", "methods", "new", "next",
    "generation", "modern", "automation", "automated", "integration", "integrated",
    "management", "optimization", "optimisation", "analytics", "insight", "insights",
    "artificial", "intelligence", "machine", "learning", "deep", "neural", "network", "networks",
    "computing", "operations", "process", "processes", "industry", "industrial", "enterprise",
}


def is_generic_name(name: str, area_words: set[str]) -> bool:
    """Ни одного конкретного слова — только обёртки и слова направления."""
    words = re.findall(r"[a-z0-9][a-z0-9]+", name.lower().replace("-", " "))
    specific = [w for w in words if w not in GENERIC_WORDS and w not in area_words and len(w) > 2]
    return len(specific) == 0


STANDARD_RX = re.compile(r"\b(iso|iec|ieee|rfc|etsi|3gpp|itu|gost|гост|pci dss|swift|iso/iec)\b", re.I)
DEPLOY_RX = re.compile(r"\b(raises|raised|funding|series [abc]|launch|launches|deploy|deployed|pilot|"
                       r"customers|production|rollout|partnership|contract|acquire)\b", re.I)


def _recent(doc: SourceDoc, min_year: int) -> bool:
    return not doc.published or doc.published[:4] >= str(min_year)


def _title_key(doc: SourceDoc) -> str:
    """Ключ дубликата: нормализованное название (Zenodo и arXiv любят версии)."""
    return re.sub(r"[^a-zа-я0-9]+", " ", doc.title.lower()).strip()[:120]


def _junk(doc: SourceDoc) -> bool:
    return any(j in doc.source_name.lower() for j in JUNK_VENUES)


def harvest(sources: dict, terms: list[str], min_year: int, progress=None) -> list[SourceDoc]:
    """Параллельный сбор документов по всем терминам и источникам, без дублей."""
    jobs = [(k, t) for k in HARVEST if k in sources for t in terms]
    if "gnews" in sources:
        jobs += [("gnews", t + suf) for t in terms for suf in VENTURE_SUFFIXES]

    def one(job):
        key, term = job
        try:
            return sources[key].search(term, HARVEST[key])
        except Exception as e:
            log.warning("сбор %s «%s»: %s", key, term, e)
            return []

    seen: set[str] = set()
    out: list[SourceDoc] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for docs in ex.map(one, jobs):
            for d in docs:
                tk = _title_key(d)
                if d.url and d.url not in seen and tk not in seen and _recent(d, min_year) and not _junk(d):
                    seen.add(d.url)
                    seen.add(tk)
                    out.append(d)
    # Порядок HARVEST сохраняем: новости и стартапы — в начале списка для LLM.
    order = {k: i for i, k in enumerate(HARVEST)}
    out.sort(key=lambda d: order.get(_source_key(d), 99))
    if progress:
        progress(f"собрано документов: {len(out)} из {len(jobs)} запросов к источникам")
    return out


def _source_key(doc: SourceDoc) -> str:
    name = doc.source_name.lower()
    if name.startswith("google news"):
        return "gnews"
    if name.startswith("techcrunch"):
        return "techcrunch"
    if name.startswith("openalex"):
        return "openalex"
    for k in ("arxiv", "github", "hugging", "y combinator", "epo"):
        if name.startswith(k):
            return {"hugging": "huggingface", "y combinator": "yc"}.get(k, k)
    return "news"


def evidence_for(sources: dict, name: str, base: list[SourceDoc], limit: int = 4,
                 aliases: list[str] | None = None, companies: list[str] | None = None) -> list[SourceDoc]:
    """Документы-подтверждения кандидата: из общей выборки плюс прямой поиск.

    Ищем не только по названию, но и по синонимам и по компаниям из документов —
    так делает аналитик: новость о раунде стартапа подтверждает технологию,
    даже если в заголовке её название не звучит.
    """
    seen = {d.url for d in base} | {_title_key(d) for d in base}
    # Пустой или односложный запрос вернул бы просто «самое свежее» из источника.
    terms = [q.strip() for q in [name] + (aliases or [])[:2] if len(q.strip()) >= 4]
    firms = [q.strip() for q in (companies or [])[:2] if len(q.strip()) >= 4]

    def one(job):
        key, q, is_firm = job
        try:
            return [(q, is_firm, d) for d in sources[key].search(q, limit)]
        except Exception as e:
            log.warning("подтверждения %s «%s»: %s", key, q, e)
            return []

    # Названия компаний ищем только в новостях и среди стартапов: в патентах
    # и статьях «Ramp» или «Scoop» — это пандус и совок, а не финтех.
    jobs = [(k, q, False) for k in EVIDENCE if k in sources for q in dict.fromkeys(terms)]
    jobs += [(k, q, True) for k in NEWSY if k in sources for q in dict.fromkeys(firms)]
    found: list[SourceDoc] = []
    with ThreadPoolExecutor(max_workers=min(len(jobs), 8) or 1) as ex:
        for triples in ex.map(one, jobs):
            for q, is_firm, d in triples:
                tk = _title_key(d)
                # Новость о компании засчитываем, только если в ней есть и слова
                # самой технологии: «Scoop» бывает и стартапом, и ложкой чили.
                ok = (_names_firm(d, q) and _mentions(d, name, loose=True)) if is_firm else _mentions(d, q)
                if d.url and d.url not in seen and tk not in seen and not _junk(d) and ok:
                    seen.add(d.url)
                    seen.add(tk)
                    found.append(d)
    # Документы, из которых кандидат извлечён, идут первыми — это его
    # первоисточники; найденные подтверждения — надёжные и свежие вперёд.
    found.sort(key=lambda d: (d.trust_level, -(int((d.published or "0000")[:4]) if d.published else 0)))
    return (list(base) + found)[:8]


def _names_firm(doc: SourceDoc, firm: str) -> bool:
    """Компания названа именно так (с учётом регистра) в названии или тексте."""
    return firm in doc.title or firm in doc.snippet


def _mentions(doc: SourceDoc, query: str, loose: bool = False) -> bool:
    """Документ действительно про запрос: в названии или аннотации есть его слова.

    Строгий режим: два значимых слова — оба, больше — не меньше двух третей.
    Мягкий (для новостей о компании): хотя бы одно значимое слово технологии.
    """
    text = (doc.title + " " + doc.snippet).lower()
    words = [w for w in re.findall(r"[a-zа-я0-9][a-zа-я0-9\-]+", query.lower())
             if len(w) >= 4 and w not in ("with", "based", "driven", "native", "using", "systems", "system")]
    if not words:
        return query.lower() in text
    hits = sum(1 for w in words if w[:6] in text)
    if loose:
        return hits >= 1
    need = len(words) if len(words) <= 2 else -(-2 * len(words) // 3)
    return hits >= need


def estimate_stage(docs: list[SourceDoc], feats: dict) -> int:
    """Стадия по составу подтверждений: методика организаторов, формализованная."""
    types = Counter(d.source_type for d in docs)
    n_deploy = sum(1 for d in docs if d.source_type in (NEWS, BLOG)
                   and DEPLOY_RX.search(d.title + " " + d.snippet))
    if n_deploy >= 2 or (types[COMPANY] and n_deploy >= 1):
        return 4
    if n_deploy == 1 or types[COMPANY]:
        return 3
    if types[CODE] or types[MODEL] or types[PATENT]:
        return 2
    return 1


def estimate_trend(feats: dict) -> int:
    growth = max(feats.get(f"{k}_growth", 0.0) for k in ("github", "arxiv", "openalex", "news", "techcrunch"))
    accel = feats.get("news_accel", 0.0)
    if growth >= 1.0 or accel >= 1.0:
        return 3
    if growth >= 0.3 or accel >= 0.3:
        return 2
    return 1


def exclusion_reason(name: str, pred, feats: dict, docs: list[SourceDoc]) -> str | None:
    """Почему кандидат не слабый сигнал — формулировка для интерфейса."""
    solid = [d for d in docs if d.trust_level <= 2]
    if len(docs) < 2 or (not solid and len(docs) < 3):
        return "недостаточно подтверждений: нет двух независимых источников (соцсети и блоги не считаются)"
    kinds = {d.source_type for d in docs}
    venues = {d.source_name for d in docs}
    if kinds <= {PUBLICATION, PREPRINT} and (len(docs) < 3 or len(venues) < 2):
        return "единичная научная работа: нет подтверждений вне публикаций (новости, код, патенты, компании)"
    words = name.split()
    if len(words) == 1 and (re.search(r"[a-z][A-Z]", name) or name.isupper()):
        return "название конкретной системы или продукта, а не класс технологии"
    if STANDARD_RX.search(name):
        return "стандарт или протокол, а не зарождающаяся технология"
    # Явно зрелые (низкая вероятность) исключаем с причиной; пограничные
    # оставляем в выдаче с честной уверенностью — жюри видит вероятность.
    if pred.label == 1 or pred.probability >= LOW_CONFIDENCE:
        return None
    wiki_age = feats.get("wiki_age", 0)
    total_papers = feats.get("openalex_total", 0)
    if wiki_age >= 6 and total_papers >= 6:
        return (f"зрелая технология: статья в Википедии {int(wiki_age)} лет, "
                f"публикаций около {int(round(2.718 ** total_papers))}")
    if feats.get("openalex_older_share", 0) >= 0.5 and feats.get("openalex_growth", 0) <= 0:
        return "тренд прошёл пик: больше половины упоминаний старше четырёх лет, роста нет"
    if feats.get("news_365d", 0) >= 2.0 and total_papers < 1.5 and feats.get("github_total", 0) < 1.5:
        return "хайп: много новостей, но нет ни публикаций, ни кода, ни патентов"
    if feats.get("breadth", 0) >= 8 and feats.get("openalex_total", 0) >= 7:
        return "массовая технология: присутствует во всех типах источников с большим объёмом"
    # Называем фактор, который сильнее всего тянет к «зрелым» (отрицательный вклад).
    neg = [p for p in pred.predictors if p["contribution"] < 0]
    if neg:
        top = min(neg, key=lambda p: p["contribution"])
        return f"модель отнесла к зрелым: главный фактор — {top['ru']} ({top['value']})"
    return "модель отнесла к зрелым технологиям"


def facts_line(feats: dict) -> str:
    """Числовые факты для карточки — чтобы LLM опиралась на данные, а не на память."""
    parts = []
    for key, ru in (("github", "GitHub"), ("arxiv", "arXiv"), ("openalex", "публикации"), ("epo", "патенты EPO"),
                    ("techcrunch", "TechCrunch"), ("news", "новости RSS")):
        total = feats.get(f"{key}_total", 0)
        if total > 0:
            n = int(round(2.718281828 ** total - 1))
            parts.append(f"{ru}: около {n} за 8 лет, рост за 2 года {feats.get(f'{key}_growth', 0):+.1f}, "
                         f"первое упоминание {int(feats.get(f'{key}_first_age', 0))} лет назад")
    if feats.get("wiki_exists_en"):
        parts.append(f"статья в Википедии есть, возраст {int(feats.get('wiki_age', 0))} лет")
    else:
        parts.append("статьи в Википедии нет")
    return "; ".join(parts) or "числовых данных мало"


def run_query(text: str, llm: LLM, sources: dict, extractor: FeatureExtractor,
              model: Stage1Model, top: int = 15, end_year: int | None = None,
              progress=None) -> dict:
    """Главная функция этапа 2. Возвращает словарь для API и интерфейса."""
    t0 = time.time()
    end_year = end_year or date.today().year
    say = progress or (lambda m: None)

    timings: dict[str, float] = {}
    say("Разбираю запрос")
    q = llm.parse_query(text)
    timings["разбор запроса"] = round(time.time() - t0, 1)
    terms = [q.get("topic_en", "")] + list(q.get("terms_en", []))
    terms = [t for t in dict.fromkeys(t for t in terms if t)]
    say(f"Область: {q['area']}; термины: {', '.join(terms)}")

    say("Собираю свежие документы из источников")
    docs = harvest(sources, terms, end_year - 1, say)
    timings["сбор документов"] = round(time.time() - t0 - sum(timings.values()), 1)
    if not docs:
        return {"query": text, "parsed": q, "trends": [], "excluded": [], "stats": {"documents": 0},
                "error": "источники не вернули документов"}

    say(f"Извлекаю названия технологий из {len(docs)} документов")
    llm_docs = [{"title": d.title, "snippet": d.snippet, "source_type": d.source_type} for d in docs]
    cands = llm.extract_technologies(q.get("topic_ru") or text, llm_docs)
    # Второй фильтр — «технология или нет»: извлечение иногда пропускает
    # области («generative AI», «embedded finance») и общие понятия; они
    # уходят в исключённые с причиной «шум», не тратя лимиты на признаки.
    noise: list[dict] = []
    clf = Classifier(model=llm.model)
    if clf.available and cands:
        cats = clf.classify(q.get("topic_en") or text, [c["name_en"] for c in cands],
                            DATA / "classify_cache.json")
        # Слова направления — только из тега и самого запроса, не из всех поисковых
        # терминов: иначе «open banking» или «biometric authentication» становятся
        # «пустыми» именами, а зрелые они или нет — решает модель, не фильтр.
        area_words = set(re.findall(r"[a-z0-9]+", (q.get("topic_en", "") + " " + q.get("area", "") + " " + text).lower()))
        kept = []
        for c in cands:
            cat = cats.get(c["name_en"], "")
            if cat == "не_по_направлению":
                reason = "не относится к запрошенному направлению"
            elif cat and cat != TECH:
                reason = f"шум: не технология, а {cat.replace('_', ' ')}"
            elif is_generic_name(c["name_en"], area_words):
                reason = "шум: общее понятие без конкретной технологии (только слова-обёртки)"
            else:
                kept.append(c)
                continue
            noise.append({"name_en": c["name_en"], "name_ru": c.get("name_ru") or c["name_en"],
                          "probability": 0.0, "score": 0, "exclusion_reason": reason})
        cands = kept
        llm.calls.append(CallLog(step="фильтр «технология или нет»", model=llm.model_name,
                                 tokens_in=clf.tokens, tokens_out=0, latency_ms=0))

    timings["извлечение и фильтр"] = round(time.time() - t0 - sum(timings.values()), 1)

    # Сначала кандидаты с наибольшей поддержкой в документах: их подтверждения
    # уже на руках, а признаки по каждому стоят десятки секунд лимитов API.
    cands.sort(key=lambda c: -len(c["docs"]))
    if len(cands) > MAX_CANDIDATES:
        say(f"Кандидатов: {len(cands)}, в расчёт берём {MAX_CANDIDATES} с наибольшей поддержкой")
        cands = cands[:MAX_CANDIDATES]
    else:
        say(f"Кандидатов: {len(cands)}")

    say("Собираю подтверждения и считаю признаки")
    names = [c["name_en"] for c in cands]
    def ev(c):
        base = [docs[i] for i in c["docs"] if 0 <= i < len(docs)]
        return c["name_en"], evidence_for(sources, c["name_en"], base,
                                          aliases=c.get("aliases"), companies=c.get("companies"))

    # Признаки и подтверждения — независимые сетевые задачи; считаем их
    # одновременно, а не друг за другом.
    evidence: dict[str, list[SourceDoc]] = {}
    with ThreadPoolExecutor(max_workers=1) as bg:
        ev_future = bg.submit(lambda: dict(ThreadPoolExecutor(max_workers=4).map(ev, cands)))
        feats_all = extractor.extract_many(names, workers=4, progress=say)
        evidence = ev_future.result()

    timings["признаки и подтверждения"] = round(time.time() - t0 - sum(timings.values()), 1)

    rows = []
    for c in cands:
        name = c["name_en"]
        feats = feats_all.get(name, {})
        pred = model.predict(feats)
        ed = evidence.get(name, [])
        reason = exclusion_reason(name, pred, feats, ed)
        stage = estimate_stage(ed, feats)
        trend = estimate_trend(feats)
        rows.append({
            "name_en": name, "name_ru": c.get("name_ru") or name,
            "probability": round(pred.probability, 3),
            "predictors": pred.predictors[:6],
            "stage": stage, "stage_ru": STAGE_RU[stage],
            "trend": trend, "trend_ru": TREND_RU[trend],
            "score": stage + trend,
            "exclusion_reason": reason,
            "documents": [d.to_dict() for d in ed],
            "features": feats,
        })

    included = [r for r in rows if not r["exclusion_reason"]]
    excluded = [r for r in rows if r["exclusion_reason"]] + noise
    # Ранг: вероятность модели, балл по методике и разнообразие подтверждений
    # (сколько типов источников подтверждают сигнал — новости, код, патенты…).
    for r in included:
        kinds = {d["source_type"] for d in r["documents"]}
        r["evidence_kinds"] = len(kinds)
        r["rank_score"] = round(r["probability"] * 0.5 + r["score"] / 7 * 0.3 + min(len(kinds), 4) / 4 * 0.2, 4)
    included.sort(key=lambda r: r["rank_score"], reverse=True)
    top_rows = included[:top]

    say(f"Пишу карточки для {len(top_rows)} сигналов")
    def card(r):
        try:
            return r["name_en"], llm.write_card(r["name_en"], r["name_ru"], r["documents"], facts_line(r["features"]))
        except Exception as e:
            log.warning("карточка «%s»: %s", r["name_en"], e)
            return r["name_en"], {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        cards = dict(ex.map(card, top_rows))
    for i, r in enumerate(top_rows, 1):
        r["rank"] = i
        c = cards.get(r["name_en"]) or {}
        r["card"] = {k: c.get(k, "") for k in ("description", "advantage", "case", "explanation")}
        for d, s in zip(r["documents"], c.get("sources_ru") or []):
            d["summary_ru"] = s
            d["auto_translated"] = d.get("language") != "ru"

    timings["карточки"] = round(time.time() - t0 - sum(timings.values()), 1)
    stats = {
        "timings": timings,
        "documents": len(docs),
        "sources_used": sorted({d.source_name.split(" · ")[0] for d in docs}),
        "candidates": len(cands) + len(noise),
        "included": len(included),
        "excluded": len(excluded),
        "confident_75": sum(1 for r in included if r["probability"] >= 0.75),
        "seconds": round(time.time() - t0, 1),
    }
    model_log = [{"step": c.step, "model": c.model, "tokens_in": c.tokens_in,
                  "tokens_out": c.tokens_out, "latency_ms": c.latency_ms} for c in llm.calls]
    say("готово")
    return {
        "query": text, "parsed": q, "model": llm.model_name, "model_log": model_log,
        "stats": stats, "trends": top_rows,
        "excluded": [{k: r[k] for k in ("name_en", "name_ru", "probability", "exclusion_reason", "score")}
                     for r in excluded],
        "feature_names_ru": FEATURE_RU,
    }
