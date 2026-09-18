"""Названия → поисковые термины в scripts/predict_stage1.py (без сети, LLM подменена).

Регрессии 17.09.2026:
  * ответ YandexGPT сопоставлялся с названием по эху поля name; модель
    переписывала эхо («Агентские браузеры» вместо «Агентные браузеры»), и в
    поиск уходило всё русское описание (hard-003, pos-046) — пустые ряды и
    ложный «сигнал»;
  * модель обучена на терминах промпта v3, а скрипт по умолчанию переводил
    старым промптом: FPR 0,41 на наших негативах.
Теперь: словарь терминов → YandexGPT по позиции в пакете → один повтор для
недостающих → английское название; русское описание в поиск не уходит.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import dotenv
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_predict():
    """Модуль скрипта без чтения .env: ключи API не должны попасть в окружение тестов."""
    spec = importlib.util.spec_from_file_location("predict_stage1_terms", ROOT / "scripts" / "predict_stage1.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # dataclass в модуле ищет его в sys.modules
    argv, load = sys.argv, dotenv.load_dotenv
    sys.argv = ["predict_stage1.py"]
    dotenv.load_dotenv = lambda *a, **k: False
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv, dotenv.load_dotenv = argv, load
    return mod


@pytest.fixture(scope="module")
def ps():
    return _load_predict()


class FakeLLM:
    """Двойник ws.llm.LLM: отдаёт заранее заданные ответы и запоминает пакеты."""

    model_name = "FakeGPT"

    def __init__(self, *responses, available: bool = True):
        self.responses = list(responses)
        self.available = available
        self.calls: list[SimpleNamespace] = []   # как CallLog: у записи есть .step

    def complete_json(self, step, system, user, max_tokens=3000, use_cache=True):
        names = json.loads(user)
        self.calls.append(SimpleNamespace(step=step, system=system, names=names,
                                          max_tokens=max_tokens, use_cache=use_cache))
        if not self.responses:
            raise AssertionError(f"лишний вызов LLM: {names}")
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r(names) if callable(r) else r


def echo(terms: dict[str, str]):
    """Ответ «как у модели»: эхо названий и термины из словаря теста."""
    return lambda names: [{"name": n, "query_en": terms[n]} for n in names]


# --- позиционное сопоставление ----------------------------------------------

def test_term_is_matched_by_position_when_echo_is_rewritten(ps):
    names = ["Co-packaged optics в коммутаторах ИИ-фабрик", "Агентные браузеры (Comet, Atlas)"]
    llm = FakeLLM([{"name": "Co-packaged optics в коммутаторах ИИ-фабрик", "query_en": "co-packaged optics"},
                   {"name": "Агентские браузеры (Comet, Atlas)", "query_en": "agent-based browsers"}])
    log: list[str] = []

    res = ps.resolve_queries(llm, names, dictionary=None, log=log.append)

    assert res[names[1]].term == "agent-based browsers"
    assert res[names[1]].source == ps.SOURCE_LLM
    assert len(llm.calls) == 1, "при полном ответе повтор не нужен"
    assert any("эхо не совпало на позиции 2" in m for m in log), "расхождение эха должно логироваться"


def test_permuted_answers_are_matched_by_echo(ps):
    names = ["Хранение данных в ДНК", "Модели мира для планирования"]
    llm = FakeLLM([{"name": "Модели мира для планирования", "query_en": "world model"},
                   {"name": "Хранение данных в ДНК", "query_en": "DNA data storage"}])

    q = ps.to_queries(llm, names, log=lambda m: None)

    assert q == {"Хранение данных в ДНК": "DNA data storage", "Модели мира для планирования": "world model"}


def test_batches_follow_input_order_by_25_with_default_prompt(ps):
    """Без словаря пакеты те же, что при построении обучающих терминов, — ключи кэша LLM совпадают."""
    names = [f"Технология номер {i}" for i in range(30)]
    terms = {n: f"technology {i}" for i, n in enumerate(names)}
    llm = FakeLLM(echo(terms), echo(terms))

    q = ps.to_queries(llm, names, log=lambda m: None)

    assert q == terms
    assert [c.names for c in llm.calls] == [names[:25], names[25:]]
    assert all(c.system == ps.TRANSLATE_SYSTEM and c.max_tokens == 2500 and c.use_cache
               for c in llm.calls)


# --- повтор для недостающих --------------------------------------------------

def test_missing_positions_get_one_retry_batch(ps):
    names = ["Диффузионные языковые модели", "Инференс в браузере на WebGPU", "Обучение моделей в FP8/FP4"]
    first = [{"name": names[0], "query_en": "diffusion language model"},
             {"name": names[1], "query_en": ""},                      # пустой термин
             {"name": names[2], "query_en": "обучение FP8"}]          # кириллица — не термин
    retry = [{"name": names[1], "query_en": "WebGPU inference"},
             {"name": names[2], "query_en": "FP8 training"}]
    llm = FakeLLM(first, retry)

    res = ps.resolve_queries(llm, names, log=lambda m: None)

    assert [c.names for c in llm.calls] == [names, names[1:]], "повтор — одним пакетом и только недостающие"
    assert {n: (r.term, r.source) for n, r in res.items()} == {
        names[0]: ("diffusion language model", ps.SOURCE_LLM),
        names[1]: ("WebGPU inference", ps.SOURCE_LLM_RETRY),
        names[2]: ("FP8 training", ps.SOURCE_LLM_RETRY),
    }


def test_short_answer_matches_only_exact_echo_and_retries_rest(ps):
    """Модель пропустила элемент: позиции сдвинуты, по позиции сопоставлять нельзя."""
    names = ["Первая технология", "Вторая технология", "Третья технология"]
    llm = FakeLLM([{"name": "Первая технология", "query_en": "first"},
                   {"name": "Третья технология", "query_en": "third"}],
                  [{"name": "Вторая технология", "query_en": "second"}])

    q = ps.to_queries(llm, names, log=lambda m: None)

    assert q == {"Первая технология": "first", "Вторая технология": "second", "Третья технология": "third"}
    assert llm.calls[1].names == ["Вторая технология"]


def test_retry_of_whole_failed_batch_bypasses_llm_cache(ps):
    """Пакет целиком не разобран: тот же текст пакета из кэша вернул бы тот же сбой."""
    names = ["Хранение данных в ДНК"]
    llm = FakeLLM(ValueError("LLM не вернула JSON"), [{"name": names[0], "query_en": "DNA data storage"}])

    res = ps.resolve_queries(llm, names, log=lambda m: None)

    assert res[names[0]].term == "DNA data storage"
    assert [c.use_cache for c in llm.calls] == [True, False]


# --- откат: никогда не русское описание --------------------------------------

def test_no_russian_description_goes_to_search(ps):
    names = ["Агентные браузеры (Comet, Atlas)", "Хранение данных в ДНК", "agentic payments"]
    llm = FakeLLM(RuntimeError("LLM недоступна"), RuntimeError("LLM недоступна"))
    log: list[str] = []

    res = ps.resolve_queries(llm, names, fallback_en={"Хранение данных в ДНК": "DNA data storage"},
                             log=log.append)

    assert len(llm.calls) == 2, "ровно один повтор"
    assert (res[names[0]].term, res[names[0]].source) == ("", ps.SOURCE_NONE)
    assert (res[names[1]].term, res[names[1]].source) == ("DNA data storage", ps.SOURCE_NAME_EN)
    assert (res[names[2]].term, res[names[2]].source) == ("agentic payments", ps.SOURCE_NAME_EN)
    assert not any(ps.has_cyrillic(r.term) for r in res.values())
    assert any("русское описание в поиск не отправляется" in m for m in log)


def test_without_llm_key_russian_names_stay_without_term(ps):
    res = ps.resolve_queries(FakeLLM(available=False), ["Сжатие контекста агентов"], log=lambda m: None)
    assert res["Сжатие контекста агентов"].term == ""


# --- словарь терминов --------------------------------------------------------

def test_dictionary_goes_before_llm_and_normalizes_names(ps):
    dictionary = {ps.normalize_name("Квантово-инспирированное сжатие моделей для LLM"): "quantum-inspired model compression"}
    names = ["  КВАНТОВО–ИНСПИРИРОВАННОЕ  сжатие моделей для LLM.", "Хранение данных в ДНК"]
    llm = FakeLLM([{"name": "Хранение данных в ДНК", "query_en": "DNA data storage"}])

    res = ps.resolve_queries(llm, names, dictionary=dictionary, log=lambda m: None)

    assert (res[names[0]].term, res[names[0]].source) == ("quantum-inspired model compression", ps.SOURCE_DICTIONARY)
    assert (res[names[1]].term, res[names[1]].source) == ("DNA data storage", ps.SOURCE_LLM)
    assert [c.names for c in llm.calls] == [["Хранение данных в ДНК"]], "в LLM уходят только названия вне словаря"


def test_normalize_name_ignores_case_yo_dashes_quotes_and_spaces(ps):
    assert ps.normalize_name("Ёмкостные «сенсоры» — edge ИИ ") == ps.normalize_name('емкостные "сенсоры" - EDGE ии')


def test_shipped_dictionary_covers_training_names_with_model_prompt(ps):
    """data/dataset/query_terms.json: 100 названий организаторов и 156 негативов, промпт — пара к модели."""
    terms, meta = ps.load_dictionary(ps.DICTIONARY_PATH)
    pos = [json.loads(line) for line in (ROOT / "data/dataset/positives.jsonl").read_text().splitlines() if line.strip()]
    neg = [json.loads(line) for line in (ROOT / "data/dataset/negatives.jsonl").read_text().splitlines() if line.strip()]

    assert len(pos) == 100 and len(neg) == 156 and len(terms) == 256
    assert meta["prompt_sha256"] == ps.prompt_sha256(ps.TRANSLATE_SYSTEM)
    for r in pos:
        assert terms[ps.normalize_name(r["name"])] == r["query_en"], r["id"]
    for r in neg:
        assert terms[ps.normalize_name(r.get("name_ru") or r["name_en"])] == r["query_en"], r["id"]
    assert not any(ps.has_cyrillic(t) for t in terms.values())

    llm = FakeLLM()   # любой вызов LLM — ошибка теста
    q = ps.to_queries(llm, [r["name"] for r in pos], dictionary=terms, log=lambda m: None)
    assert q == {r["name"]: r["query_en"] for r in pos} and not llm.calls


def test_model_prompt_is_prompt_v3_byte_for_byte(ps):
    shipped = ROOT / "data" / "model" / "translate_prompt.txt"
    v3 = ROOT / "data" / "model" / "checks" / "translate_prompt_v3.txt"
    assert ps.PROMPT_PATH == shipped
    if v3.exists():
        assert shipped.read_bytes() == v3.read_bytes()
    assert ps.TRANSLATE_SYSTEM == shipped.read_text(encoding="utf-8").strip()


# --- CSV: колонки «Источник термина» и «Источник признаков» -------------------

def _positives(n: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / "data/dataset/positives.jsonl").read_text().splitlines()
            if line.strip()]
    return rows[:n] if n else rows


def _write_input(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in rows) + "\n", encoding="utf-8")
    return path


class FakeExtractor:
    """Двойник экстрактора: запоминает термины, которые дошли до источников."""

    sources: dict = {}

    def __init__(self, feats: dict | None = None, warn: str = ""):
        self.terms: list[str] | None = None
        self.feats = feats or {}
        self.warn = warn      # сообщение, которое источник пишет в лог «ws»

    def extract_many(self, terms, workers=3, progress=None):
        import logging
        self.terms = list(terms)
        if self.warn:
            logging.getLogger("ws.sources.openalex_src").warning(self.warn)
        return {t: dict(self.feats) for t in terms}


def _run(ps, monkeypatch, inp: Path, out: Path, *flags, extractor=None, llm=None):
    """Прогон scripts/predict_stage1.py без сети; возвращает (строки csv, экстрактор)."""
    import ws.sources.registry as registry
    ex = extractor if extractor is not None else FakeExtractor()
    monkeypatch.setattr(registry, "build_extractor", lambda *a, **k: ex)
    monkeypatch.setattr(ps, "LLM", lambda: llm if llm is not None else FakeLLM(available=False))
    monkeypatch.setattr(sys, "argv", ["predict_stage1.py", str(inp), "--out", str(out), *flags])
    ps.main()
    with out.open(newline="") as fh:
        return list(csv.DictReader(fh)), ex


def test_predictions_csv_has_term_and_features_source_columns(ps, tmp_path, monkeypatch):
    pos = _positives(1)[0]
    inp = _write_input(tmp_path / "in.jsonl", [{"name": pos["name"], "area": pos["area"]},
                                               {"name": "Совсем новая технология без перевода", "area": "Edge"}])

    rows, ex = _run(ps, monkeypatch, inp, tmp_path / "out.csv", "--no-evidence")

    assert [r["Источник термина"] for r in rows] == [ps.SOURCE_DICTIONARY, ps.SOURCE_NONE]
    assert [r["Источник признаков"] for r in rows] == [ps.FEATURES_REPO, ""]
    assert rows[0]["Поисковый термин"] == pos["query_en"] and rows[0]["P(слабый сигнал)"]
    assert rows[1]["Поисковый термин"] == "" and rows[1]["Вердикт"].startswith("не определён")
    assert ex.terms is None, "известное название и строка без термина в источники не ходят"


def test_known_names_are_checked_without_network_and_keys(ps, tmp_path, monkeypatch):
    """Главное обещание README: проверка названий организаторов идёт офлайн.

    Признаки берутся из поставки (`data/features/stage1.jsonl`) по id, который
    словарь терминов хранит рядом с самим термином, поэтому вероятности
    совпадают с моделью до знака, а экстрактор не создаётся вовсе (сеть в
    тестах запрещена conftest.no_network — любой выход в неё покраснеет).
    """
    from ws.model import Stage1Model

    pos = _positives(20)
    inp = _write_input(tmp_path / "in.jsonl", [{"name": r["name"], "area": r["area"]} for r in pos])

    def no_extractor(*a, **k):
        raise AssertionError("экстрактор не должен строиться: все признаки есть в репозитории")

    import ws.sources.registry as registry
    monkeypatch.setattr(registry, "build_extractor", no_extractor)
    monkeypatch.setattr(ps, "LLM", lambda: FakeLLM(available=False))
    monkeypatch.setattr(sys, "argv", ["predict_stage1.py", str(inp), "--out", str(tmp_path / "o.csv"),
                                      "--no-evidence"])
    ps.main()

    with (tmp_path / "o.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    repo = ps.load_repo_features()
    model = Stage1Model.load()
    assert {r["Источник признаков"] for r in rows} == {ps.FEATURES_REPO}
    for row, r in zip(rows, pos):
        assert row["Поисковый термин"] == r["query_en"]
        assert row["P(слабый сигнал)"] == f"{model.predict(repo[r['id']]).probability:.3f}"
        assert row["Подтверждений"] == "", "подтверждения офлайн не ищутся — колонка пустая"


def test_offline_run_reproduces_the_organizers_check(ps, tmp_path, monkeypatch):
    """100 названий организаторов без сети и ключей: 96 «слабых сигналов».

    Это ровно то число, которое стоит в README и docs/model-report.md. Раньше
    оно держалось на прогретом кэше источников: на чистой машине без бюджета
    OpenAlex научные ряды обнулялись и вердикты переворачивались.

    Было 99 из 100 — до 18.09.2026, пока модели подавались новостные признаки.
    Они работали как метка класса (новости нашлись у 1 позитива из 100 и у 36
    негативов из 156), и одна свежая заметка уводила под порог половину
    сигналов; три сигнала — цена за то, что вердикт больше не зависит от ленты
    (`docs/model-report.md`, раздел «Устойчивость к свежей новости»).
    """
    pos = _positives()
    inp = _write_input(tmp_path / "in.jsonl", [{"name": r["name"], "area": r["area"]} for r in pos])

    import ws.sources.registry as registry
    monkeypatch.setattr(registry, "build_extractor",
                        lambda *a, **k: pytest.fail("прогон вышел за пределы репозитория"))
    monkeypatch.setattr(ps, "LLM", lambda: FakeLLM(available=False))
    monkeypatch.setattr(sys, "argv", ["predict_stage1.py", str(inp), "--out", str(tmp_path / "o.csv"),
                                      "--no-evidence"])
    ps.main()

    with (tmp_path / "o.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 100
    assert {r["Источник признаков"] for r in rows} == {ps.FEATURES_REPO}
    found = sum(r["Вердикт"] == "слабый сигнал" for r in rows)
    assert found >= 95, f"распознано {found} сигналов из 100 — ниже требования приёмки"
    assert found == 96, "число в README и docs/model-report.md должно совпадать с прогоном"


def test_recompute_features_goes_to_sources(ps, tmp_path, monkeypatch):
    """--recompute-features возвращает прежнее поведение: считаем по источникам."""
    pos = _positives(2)
    inp = _write_input(tmp_path / "in.jsonl", [{"name": r["name"], "area": r["area"]} for r in pos])

    rows, ex = _run(ps, monkeypatch, inp, tmp_path / "o.csv", "--no-evidence", "--recompute-features",
                    extractor=FakeExtractor())

    assert ex.terms == [r["query_en"] for r in pos]
    assert {r["Источник признаков"] for r in rows} == {ps.FEATURES_LIVE}


def test_name_outside_the_dictionary_is_computed(ps, tmp_path, monkeypatch):
    """Неизвестное название считается по источникам и так и помечено."""
    pos = _positives(1)[0]
    inp = _write_input(tmp_path / "in.jsonl", [{"name": pos["name"], "area": pos["area"]},
                                               {"name": "agentic payments", "area": "Финтех"}])

    rows, ex = _run(ps, monkeypatch, inp, tmp_path / "o.csv", "--no-evidence")

    assert ex.terms == ["agentic payments"], "в источники уходит только неизвестное название"
    assert [r["Источник признаков"] for r in rows] == [ps.FEATURES_REPO, ps.FEATURES_LIVE]


def test_computed_rows_are_marked_when_openalex_refused(ps, tmp_path, monkeypatch):
    """Отказ OpenAlex виден не только в логе, но и в csv — по каждой строке расчёта."""
    inp = _write_input(tmp_path / "in.jsonl", [{"name": "agentic payments", "area": "Финтех"}])
    ex = FakeExtractor(warn="OpenAlex ряд «agentic payments»: OpenAlex /works не ответил: "
                            "HTTP 429 «Insufficient budget» — исчерпан бюджет ключа")

    rows, _ = _run(ps, monkeypatch, inp, tmp_path / "o.csv", "--no-evidence", extractor=ex)

    assert rows[0]["Источник признаков"] == ps.FEATURES_LIVE_DEGRADED


def test_dictionary_off_means_features_are_computed_too(ps, tmp_path, monkeypatch):
    """--no-terms-cache отключает и словарь, и признаки из поставки: всё заново."""
    pos = _positives(1)[0]
    inp = _write_input(tmp_path / "in.jsonl", [{"name": pos["name"], "area": pos["area"]}])
    llm = FakeLLM([{"name": pos["name"], "query_en": pos["query_en"]}])

    rows, ex = _run(ps, monkeypatch, inp, tmp_path / "o.csv", "--no-evidence", "--no-terms-cache", llm=llm)

    assert ex.terms == [pos["query_en"]]
    assert rows[0]["Источник признаков"] == ps.FEATURES_LIVE


def test_repo_features_cover_every_dictionary_name(ps):
    """Словарь и признаки — одна поставка: у каждого названия есть свой вектор."""
    terms, meta = ps.load_dictionary(ps.DICTIONARY_PATH)
    ids = ps.load_dictionary_ids(meta)
    repo = ps.load_repo_features()

    assert len(ids) == len(terms) == 256
    assert all(rid in repo for rid in ids.values())
    model_features = len(__import__("ws.features", fromlist=["feature_names"]).feature_names())
    assert all(len(repo[rid]) >= model_features for rid in ids.values())


def test_dictionary_is_ignored_with_other_prompt(ps, tmp_path, monkeypatch):
    """Словарь построен промптом модели: с другим --prompt его термины не той формы — не используем."""
    pos = json.loads((ROOT / "data/dataset/positives.jsonl").read_text().splitlines()[0])
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"name": pos["name"], "area": pos["area"]}, ensure_ascii=False) + "\n")
    other = tmp_path / "prompt.txt"
    other.write_text("Переведи названия. Верни JSON [{\"name\": \"...\", \"query_en\": \"...\"}]\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    llm = FakeLLM([{"name": pos["name"], "query_en": "quantum model compression"}])

    class FakeExtractor:
        sources: dict = {}

        def extract_many(self, terms, workers=3, progress=None):
            return {t: {} for t in terms}

    import ws.sources.registry as registry
    monkeypatch.setattr(registry, "build_extractor", lambda *a, **k: FakeExtractor())
    monkeypatch.setattr(ps, "LLM", lambda: llm)
    monkeypatch.setattr(sys, "argv", ["predict_stage1.py", str(inp), "--out", str(out), "--no-evidence",
                                      "--prompt", str(other)])

    ps.main()

    with out.open(newline="") as fh:
        row = next(csv.DictReader(fh))
    assert (row["Поисковый термин"], row["Источник термина"]) == ("quantum model compression", ps.SOURCE_LLM)
    assert llm.calls[0].system == other.read_text(encoding="utf-8").strip()


# --- предупреждение об отказе OpenAlex ---------------------------------------

def _record(name: str, msg: str):
    import logging
    return logging.LogRecord(name, logging.WARNING, __file__, 1, msg, None, None)


def test_refusal_watch_counts_only_openalex_failures():
    """Считаются отказы запросов OpenAlex, а не любые упоминания источника.

    Отказ OpenAlex обнуляет и ряд arXiv (он идёт через индекс OpenAlex), то
    есть два самых сильных положительных предиктора модели, — поэтому прогон
    должен сказать об этом вслух. Ответ из кэша отказов не порождает, и
    штатное сообщение о запасном пути arXiv тревогой не считается.
    """
    ps = _load_predict()
    w = ps.RefusalWatch()
    w.emit(_record("ws.sources.openalex_src", "OpenAlex ряд «foo»: OpenAlex /works не ответил: HTTP 429"))
    w.emit(_record("ws.sources.arxiv", "arXiv: ряд по «foo» берём через OpenAlex"))
    w.emit(_record("ws.sources.gnews", "Google News «foo» (en): Server error '503 Service Unavailable'"))
    assert w.count == 1
    assert "не ответил" in w.last


def test_refusal_watch_hears_unavailability_and_direct_openalex_url():
    """Две записи, которые раньше проходили мимо счётчика.

    Коннектор arXiv ходит в индекс OpenAlex прямым адресом, и в логе остаётся
    строчная «api.openalex.org … не ответил», а клиент теперь вместо отката в
    анонимный пул пишет «OpenAlex недоступен» — оба случая означают, что
    научных рядов в этом прогоне нет.
    """
    ps = _load_predict()
    w = ps.RefusalWatch()
    w.emit(_record("ws.sources.arxiv", "https://api.openalex.org/works не ответил (HTTP 429)"))
    w.emit(_record("ws.openalex", "OpenAlex недоступен: HTTP 429 «Insufficient budget» — "
                                  "исчерпан бюджет ключа OPENALEX_API_KEY"))
    assert w.count == 2


def test_refusal_watch_hears_child_loggers():
    """Обработчик вешается на логгер «ws» — записи дочерних логгеров доходят."""
    import logging
    ps = _load_predict()
    w = ps.RefusalWatch()
    root = logging.getLogger("ws")
    root.addHandler(w)
    try:
        logging.getLogger("ws.sources.openalex_src").warning(
            "OpenAlex И-объём «%s»: OpenAlex /works не ответил: HTTP %s", "foo", 429)
    finally:
        root.removeHandler(w)
    assert w.count == 1
