"""Заголовки защиты; хешируются только доверенные статические шаблоны, не ответ пользователя."""
from __future__ import annotations

import base64
import hashlib
import re

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}


def html_policy(trusted_html: str = "", *, documentation: bool = False) -> str:
    """Разрешить собственные ресурсы и точные блоки из шаблона без unsafe-*.

    Не передавать сюда отрисованный пользовательский текст: хеш не должен
    легализовать внедрённый скрипт. Для документации CDN ограничен точными доменами.
    """
    def hashes(tag: str) -> list[str]:
        blocks = re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}\s*>", trusted_html, re.I | re.S)
        return ["'sha256-" + base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() + "'"
                for b in blocks if b.strip()]
    script = ["'self'", *hashes("script")]
    style = ["'self'", *hashes("style")]
    font = ["'self'"]
    if documentation:
        script.append("https://cdn.jsdelivr.net")
        style.extend(["https://cdn.jsdelivr.net", "https://fonts.googleapis.com"])
        font.append("https://fonts.gstatic.com")
    return "; ".join([
        "default-src 'self'", "script-src " + " ".join(script),
        "style-src " + " ".join(style), "font-src " + " ".join(font),
        "img-src 'self' data:", "connect-src 'self'", "object-src 'none'",
        "base-uri 'none'", "frame-ancestors 'self'", "form-action 'self'",
    ])
