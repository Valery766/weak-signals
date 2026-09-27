import base64
import hashlib
import asyncio

import pytest
import httpx

import app
from ws.security import html_policy


def request(path, *, https=False, method="GET", headers=None):
    # ASGITransport не открывает сокет; глобальный запрет настоящей сети остаётся.
    async def call():
        transport = httpx.ASGITransport(app=app.app)
        async with httpx.AsyncClient(transport=transport, base_url=(
                "https://testserver" if https else "http://testserver")) as client:
            return await client.request(method, path, headers=headers)
    return asyncio.run(call())


@pytest.mark.parametrize("path", ["/", "/v1", "/api/model", "/api/ready", "/api/not-a-route"])
def test_headers_cover_pages_api_and_errors(path):
    response = request(path)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "SAMEORIGIN"
    assert "referrer-policy" in response.headers
    if response.headers.get("content-type", "").startswith("text/html"):
        policy = response.headers["content-security-policy"]
        assert "unsafe-inline" not in policy and "unsafe-eval" not in policy
        assert "frame-ancestors 'self'" in policy


def test_legacy_hash_is_the_exact_static_script():
    script = "\nconsole.log('trusted');\n"
    expected = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    policy = html_policy(f"<script>{script}</script>")
    assert f"'sha256-{expected}'" in policy
    assert "*" not in policy


def test_api_https_gets_hsts_without_lying_on_plain_http():
    assert "max-age" in request("/api/model", https=True).headers["strict-transport-security"]
    assert "strict-transport-security" not in request("/api/model").headers


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_documentation_has_restricted_cdn_policy(path):
    response = request(path)
    assert response.status_code == 200
    policy = response.headers["content-security-policy"]
    assert "https://cdn.jsdelivr.net" in policy
    assert "unsafe-inline" not in policy


def test_early_body_limit_response_is_protected():
    response = request("/api/query", method="POST", headers={
        "Content-Length": str(app.MAX_BODY_BYTES + 1)})
    assert response.status_code == 413
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "SAMEORIGIN"
