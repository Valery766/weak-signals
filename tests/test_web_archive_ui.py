"""Регрессии первого экрана поиска и фильтра архива."""

from pathlib import Path


WEB = Path(__file__).resolve().parents[1] / "web" / "src"


def source(name: str) -> str:
    return (WEB / "pages" / name).read_text(encoding="utf-8")


def test_examples_are_collapsed_and_recent_queries_are_unique():
    page = source("SearchPage.tsx")
    assert '<details className="details details--examples">' in page
    assert '<summary>Примеры запросов</summary>' in page
    assert "seen.has(query)" in page
    assert "seen.add(query)" in page
    assert "Готовые результаты доступны в архиве" in page


def test_archive_defaults_to_done_but_preserves_error_history():
    page = source("ReportsPage.tsx")
    assert "useState<'done' | 'all'>('done')" in page
    assert "statusFilter === 'all' || j.status === 'done'" in page
    assert '<option value="all">Все статусы</option>' in page
    assert "j.status === 'error' && j.error" in page


def test_expanded_examples_are_aligned_and_responsive():
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    assert ".examples__grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr))" in css
    assert ".examples__grid { grid-template-columns: minmax(0, 1fr); }" in css
    assert ".archive__status" in css
