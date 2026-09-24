"""Общие фикстуры автотестов сервиса «Слабые сигналы».

Тесты работают без интернета и без ключей API: сетевой слой заглушён на
уровне `httpx`, а все дисковые кэши уведены во временный каталог.

Порядок в этом файле важен. `ws.sources.base.DATA` вычисляется ОДИН раз при
импорте модуля, а из него берутся `ws.llm.CACHE_DIR` (кэш ответов модели),
каталог кэша подтверждений этапа 2 и каталоги кэшей коннекторов. Поэтому
переменные окружения выставляются здесь, на уровне модуля: pytest импортирует
conftest.py раньше тестов, то есть раньше первого `import ws...`.

Запуск:

    pip install -r requirements-dev.txt
    WS_DATA_DIR=/tmp/ws-tests python -m pytest -q tests
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# 1. Кэши источников, LLM и подтверждений — во временный каталог, чтобы тесты
#    не читали и не портили рабочие данные разработчика. Значение из окружения
#    уважаем: так задаёт каталог CI (WS_DATA_DIR=/tmp/ws-ci).
os.environ.setdefault("WS_DATA_DIR", tempfile.mkdtemp(prefix="ws-tests-"))
Path(os.environ["WS_DATA_DIR"]).mkdir(parents=True, exist_ok=True)
# 2. Индекс аналитических отчётов в фоне не строим: это 25 документов из сети.
os.environ["WS_REPORTS_LAZY"] = "1"
# 2а. База знаний методологов по умолчанию выключена: тесты конвейера проверяют
#     правила живого поиска на своих заглушках, и семнадцать сигналов датасета,
#     добавленных к ним молча, меняли бы каждый счётчик. Тесты самой базы знаний
#     (tests/test_knowledge_base.py) включают её явно — параметром `run_query`.
os.environ["WS_KNOWLEDGE_BASE"] = "0"
# 3. Ключей нет: LLM и классификатор считаются недоступными, PostgreSQL не нужен.
for _var in ("YC_API_KEY", "YC_FOLDER_ID", "OPENALEX_API_KEY", "GITHUB_TOKEN", "DATABASE_URL"):
    os.environ.pop(_var, None)


@pytest.fixture(autouse=True)
def _forget_openalex_key_state():
    """Отметка «бюджет ключа кончился» живёт на процесс — между тестами её нет.

    Иначе тест про откат в анонимный пул менял бы поведение соседних тестов:
    они перестали бы прикладывать ключ.
    """
    from ws import openalex as _openalex
    _openalex.reset_key_state()
    yield
    _openalex.reset_key_state()

sys.path.insert(0, str(ROOT / "src"))

from ws.sources.base import NEWS, SourceDoc  # noqa: E402  (импорт после настройки окружения)


# --- ключей нет ни у одного теста --------------------------------------------

@pytest.fixture(autouse=True)
def no_real_keys():
    """Настоящие ключи не должны дожить ни до одного теста.

    `app.py` при импорте читает `.env` разработчика и кладёт ключи в окружение
    (`os.environ.setdefault`): после первого `import app` в прогоне тестов
    классификатор и модель считали себя доступными, и тесты конвейера
    (`Classifier(...)` внутри `run_query`) шли в сеть — упирались в запрет
    `no_network`, но тратили на это время и повторы и меняли состав
    кандидатов. Тест, которому нужен ключ, ставит его сам через `monkeypatch`.
    """
    keys = ("YC_API_KEY", "YC_FOLDER_ID", "OPENALEX_API_KEY", "GITHUB_TOKEN", "DATABASE_URL")
    for var in keys:
        os.environ.pop(var, None)
    yield
    for var in keys:
        os.environ.pop(var, None)


# --- запрет сети ----------------------------------------------------------

@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Ни один тест не имеет права выйти в интернет.

    Глушим обе двери: модульные `httpx.get/post` (ими ходит `sources/_http.py`)
    и `httpx.Client` (им ходит LLM), плюс `urlopen` из stdlib (feedparser).
    Тест, которому нужен «ответ сервера», подменяет свой кусок сам — его
    подмена ложится поверх этой и снимается вместе с ней.
    """
    import urllib.request

    import httpx

    def deny(*args, **kwargs):
        raise AssertionError("тест попытался выйти в сеть — автотесты работают без интернета")

    for attr in ("get", "post", "request", "stream"):
        monkeypatch.setattr(httpx, attr, deny, raising=False)
    monkeypatch.setattr(httpx.Client, "send", deny, raising=False)
    monkeypatch.setattr(httpx.Client, "request", deny, raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", deny, raising=False)


# --- синтетические документы ---------------------------------------------

@pytest.fixture
def doc():
    """Фабрика документов источника: `doc("заголовок", source_type=CODE, ...)`.

    Значения по умолчанию — «свежая новость делового СМИ»: уровень доверия 2,
    дата этого года, английский язык. Остальное тест задаёт явно, и в самом
    тесте видно ровно то, что для него существенно.
    """
    counter = {"n": 0}

    def make(title: str, *, url: str | None = None, source_type: str = NEWS,
             source_name: str = "RSS · Тестовое СМИ", trust_level: int = 2,
             published: str | None = "2026-05-01", language: str = "en",
             snippet: str = "", extra: dict | None = None) -> SourceDoc:
        counter["n"] += 1
        return SourceDoc(
            title=title,
            url=url or f"https://example.org/doc/{counter['n']}",
            published=published,
            source_name=source_name,
            source_type=source_type,
            language=language,
            trust_level=trust_level,
            snippet=snippet or title,
            extra=extra or {},
        )

    return make


# --- заглушка предсказания модели ----------------------------------------

@dataclass
class FakePrediction:
    """Минимальный двойник `ws.model.Prediction` для правил исключения.

    `exclusion_reason` читает у предсказания только три поля, и подменять ради
    них обученную модель (а с ней — sklearn и файл joblib) незачем: правила
    этапа 2 проверяются на чистых входах.
    """

    probability: float = 0.9
    label: int = 1
    predictors: list[dict] = field(default_factory=list)


@pytest.fixture
def prediction():
    """Фабрика заглушек предсказания: `prediction(0.1, label=0)`."""

    def make(probability: float = 0.9, label: int | None = None,
             predictors: list[dict] | None = None) -> FakePrediction:
        return FakePrediction(
            probability=probability,
            label=int(probability >= 0.5) if label is None else label,
            predictors=predictors or [],
        )

    return make


# --- источник-заглушка ----------------------------------------------------

class ListSource:
    """Коннектор-заглушка: на любой запрос отдаёт заранее заданные документы.

    От настоящего источника этапу 2 нужен один метод — `search(term, limit)`.
    Запомненные запросы (`self.queries`) показывают, ходил ли код в источник
    вообще: так проверяется кэш подтверждений.
    """

    def __init__(self, docs, name: str = "Заглушка"):
        self.docs = list(docs)
        self.name = name
        self.queries: list[tuple[str, int]] = []

    def search(self, term: str, limit: int = 20):
        self.queries.append((term, limit))
        return list(self.docs)[:limit]


@pytest.fixture
def list_source():
    """Фабрика источников-заглушек."""
    return ListSource
