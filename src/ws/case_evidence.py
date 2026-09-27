"""Строгий строковый допуск кейса-исследования; не доказательство семантики."""

from __future__ import annotations

import re
from html import unescape
from urllib.parse import urlsplit

_REF = re.compile(r"\[([1-9][0-9]*)\]")
_RESEARCH = re.compile(
    r"\b(?:исследован\w*|эксперимент\w*|прототип\w*|research|study|experiment\w*|prototype\w*)\b", re.I)
_NONRESEARCH = re.compile(
    r"\bне\s+(?:\w+\s+){0,2}(?:исследован\w*|эксперимент\w*|прототип\w*)\b"
    r"|\bnot\s+(?:an?\s+)?(?:research|study|experiment\w*|prototype\w*)\b", re.I)
_INDUSTRIAL = re.compile(
    r"\b(?:внедр\w*|промышленн\w*|продакшен\w*|production|commercial\s+deployment)\b"
    r"|\b(?:deployed|launched)\s+(?:commercially|in\s+production|into\s+production)\b", re.I)
_ANNOUNCEMENT = re.compile(
    r"\b(?:announces?|unveils?|brings|press\s+release|to\s+launch)\b"
    r"|анонс\w*|пресс[\s-]*релиз|объявил\w*", re.I)
_ACTED = r"(?:пров[её]л\w*|разработал\w*|создал\w*|испытал\w*|conducted|developed|tested)"
_PUBLISHER_ACTOR = re.compile(
    rf"\b(?:журнал|издатель(?:ство)?|publisher|journal)\b[^.!?]{{0,80}}\b{_ACTED}\b", re.I)


def _text(value: str) -> str:
    return " ".join(unescape(value or "").casefold().split())


def _scientific(doc: dict) -> bool:
    """Тип научного документа или прямой адрес статьи, а не упоминание домена."""
    if _ANNOUNCEMENT.search(_text(doc.get("title", ""))):
        return False
    if doc.get("source_type") in {"публикация", "препринт"}:
        return True
    try:
        url = urlsplit(doc.get("url") or "")
        host = (url.hostname or "").lower()
    except ValueError:
        return False
    if url.scheme not in {"http", "https"}:
        return False
    if host in {"doi.org", "dx.doi.org"}:
        return bool(re.fullmatch(r"/10\.[0-9]{4,9}/[^\s]+", url.path))
    if host in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
        return bool(re.fullmatch(
            r"/(?:abs|pdf)/(?:[0-9]{4}\.[0-9]{4,5}|[a-z.-]+/[0-9]{7})(?:v[0-9]+)?(?:\.pdf)?",
            url.path, re.I))
    if host in {"nature.com", "www.nature.com"}:
        # /news, пресс-страницы и новостные материалы d41586 сюда не входят.
        return bool(re.fullmatch(
            r"/articles/(?:s[0-9]{5}-[0-9]{3}-[0-9]{5}-[a-z0-9]+|nature[0-9]+|ncomms[0-9]+)",
            url.path, re.I))
    return False


def research_case_supported(case: str, docs: list[dict]) -> bool:
    """Допуск по метаданным и буквальному названию, без сети и проверки entailment.

    Все ссылки должны быть валидны и вести на научные документы. Для каждого
    цитируемого документа требуются его полное название и исследовательский
    статус в том же предложении со ссылкой. Регистр, пробелы и HTML-сущности
    нормализуются; перевод, сокращение и нечёткое совпадение не допускаются.
    Прототип по одному snippet не допускается. Возможны пропуски и ложные
    допуски: достоверность метаданных и всю семантику эти правила не проверяют.
    """
    text = _text(case)
    refs = list(dict.fromkeys(int(n) for n in _REF.findall(text)))
    rest = _REF.sub("", text)
    if not refs or "[" in rest or "]" in rest or any(n > len(docs) for n in refs):
        return False
    publishers = []
    for n in refs:
        doc = docs[n - 1]
        title = _text(doc.get("title", ""))
        publisher = _text(doc.get("source_name", "").rsplit("·", 1)[-1])
        if not title or title == publisher or not _scientific(doc):
            return False
        exact = re.compile(rf"(?<!\w){re.escape(title)}(?!\w)")
        if not exact.search(text):
            return False
        # Защищаем точки внутри названия и не считаем слова из него статусом.
        text = exact.sub(f" research_title_{n} ", text)
        publishers.append(publisher)
    if _INDUSTRIAL.search(text) or _NONRESEARCH.search(text) or _PUBLISHER_ACTOR.search(text):
        return False
    for publisher in publishers:
        if publisher and re.search(rf"(?<!\w){re.escape(publisher)}\s+{_ACTED}\b", text):
            return False
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return all(any(f" research_title_{n} " in sentence and f"[{n}]" in sentence
                   and _RESEARCH.search(sentence)
                   for sentence in sentences) for n in refs)
