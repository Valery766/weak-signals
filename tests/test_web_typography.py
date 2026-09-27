"""Узкая исполняемая проверка типографики React-клиента через Node VM."""
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_model_terms_style_is_formatted_only_at_render():
    page = (ROOT / "web/src/pages/ModelPage.tsx").read_text()
    assert "displayText(card.terms_style)" in page


def test_web_typography_node_vm():
    node = shutil.which("node")
    if not node:
        pytest.skip("Проверка типографики требует Node.js")
    compiler = subprocess.run(
        [node, "-e", "require.resolve('typescript')"],
        cwd=ROOT / "web", capture_output=True, text=True, timeout=10,
    )
    if compiler.returncode:
        pytest.skip("Проверка типографики требует установленных web npm dependencies")
    result = subprocess.run(
        [node, "--test", str(ROOT / "tests/test_web_typography.cjs")],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
