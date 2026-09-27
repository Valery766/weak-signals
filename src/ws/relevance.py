"""Консервативная проверка явного конфликта отрасли по самим документам.

Это не общий классификатор тем: отсутствие отраслевого слова само по себе
ничего не исключает. Правило касается финансового запроса и срабатывает
только при явном другом применении в подтверждениях без финансовой опоры.
Поисковые фразы и источник финансирования стартапа такой опорой не являются.
"""
from __future__ import annotations

import re

_FINANCE = re.compile(
    r"\b(?:fintech|insurtech|bank(?:s|ing)?|financial|finance|payment(?:s)?|"
    r"remittance(?:s)?|lending|lender(?:s)?|credit|insurance|insurer(?:s)?|"
    r"mortgage(?:s)?|kyc|aml|atm(?:s)?|settlement|stablecoin(?:s)?|"
    r"deposit(?:s)?|trading|securities|fraud|wallet(?:s)?)\b|"
    r"финтех\w*|финанс\w*|банк\w*|банков\w*|плат[её]ж\w*|кредит\w*|страхов\w*",
    re.I,
)
_OTHER_APPLICATION = re.compile(
    r"\b(?:arduino|microcontroller(?:s)?|iot|internet of things|"
    r"medical imaging|healthcare|clinical|medical|education|student(?:s)?|school(?:s)?|"
    r"protein folding|crop(?:s)?|agricultur\w*|"
    r"autonomous driving|vehicle perception|robot gripper(?:s)?)\b|"
    r"микроконтроллер\w*|интернет(?:а)? вещей|распознавани\w* опухол\w*|"
    r"сельскохозяйств\w*|св[её]ртывани\w* белк\w*|здравоохранени\w*|"
    r"медицин\w*|клиническ\w*|студент\w*|школьник\w*|образовани\w*",
    re.I,
)


def document_direction_conflict(topic: str, documents: list) -> str:
    """Причина явного несоответствия; пустая строка при недостатке сведений."""
    if not _FINANCE.search(str(topic)):
        return ""
    texts = []
    for doc in documents or []:
        if isinstance(doc, dict):
            title, snippet = doc.get("title", ""), doc.get("snippet", "")
        else:
            title, snippet = getattr(doc, "title", ""), getattr(doc, "snippet", "")
        texts.append(f"{title or ''} {snippet or ''}")
    # Финансовое применение названо хотя бы в одном подтверждении —
    # переносимая технология не снимается только из-за соседнего применения.
    if not texts or any(_FINANCE.search(text) for text in texts):
        return ""
    if any(_OTHER_APPLICATION.search(text) for text in texts):
        return ("не относится к запрошенному направлению: найденные подтверждения "
                "описывают применение вне финансовой отрасли; финансовое применение "
                "в заголовках и аннотациях не подтверждено")
    return ""


def card_documents_for_topic(topic: str, documents: list[dict]) -> list[dict]:
    """Не переносить пользу соседней отрасли в карточку финансового запроса.

    Общие технические источники сохраняются. Исключаем только документ с
    явным другим применением и без финансового контекста в нём самом.
    Список новый, исходные документы не меняются и не перенумеровываются
    после написания карточки: номера модели относятся к этому же списку.
    """
    if not _FINANCE.search(str(topic)):
        return list(documents)
    return [d for d in documents if not (
        _OTHER_APPLICATION.search(f"{d.get('title', '')} {d.get('snippet', '')}")
        and not _FINANCE.search(f"{d.get('title', '')} {d.get('snippet', '')}"))]


def card_direction_conflict(topic: str, card: dict) -> str:
    """Явное постороннее применение в кейсе или преимуществе, не классификатор."""
    if not _FINANCE.search(str(topic)):
        return ""
    for field in ("advantage", "case"):
        text = str(card.get(field) or "")
        if _OTHER_APPLICATION.search(text) and not _FINANCE.search(text):
            return ("карточка не относится к запрошенному направлению: кейс или "
                    "преимущество описывает другую отрасль без финансового применения")
    return ""
