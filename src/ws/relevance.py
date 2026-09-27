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
    r"medical imaging|protein folding|crop(?:s)?|agricultur\w*|"
    r"autonomous driving|vehicle perception|robot gripper(?:s)?)\b|"
    r"микроконтроллер\w*|интернет(?:а)? вещей|распознавани\w* опухол\w*|"
    r"сельскохозяйств\w*|св[её]ртывани\w* белк\w*",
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
