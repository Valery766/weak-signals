"""Дымовой тест для CI SourceCraft и локального запуска — без сети и без .env.

Проверяет три вещи: пакет импортируется, обе модели (stage1 — рабочая, на
обоих этапах; stage2 — вариант expert, альтернатива) загружаются и
воспроизводят качество на признаках своей обучающей выборки (порог из модели,
точность не ниже 0,75 по ТЗ), API отвечает на служебные эндпоинты и
раскрывает обе модели, а кандидатов этапа 2 классифицирует stage1.

    WS_DATA_DIR=/tmp/ws-ci python tools/ci/smoke_test.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("WS_DATA_DIR", "/tmp/ws-ci")
os.environ.pop("DATABASE_URL", None)  # в CI нет PostgreSQL — локальная SQLite
os.environ.setdefault("WS_REPORTS_LAZY", "1")  # индекс отчётов в CI не качаем
Path(os.environ["WS_DATA_DIR"]).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))  # app.py лежит в корне


def step(title: str) -> None:
    print(f"== {title}", flush=True)


t0 = time.time()
step("импорт модулей")
from ws import features, stage2  # noqa: E402,F401
from ws.model import Stage1Model, load_matrix  # noqa: E402
from ws.sources import registry  # noqa: E402,F401

print(f"   ok, {time.time() - t0:.1f} с")

for key, model_file, features_file in (("stage1", "data/model/stage1.joblib", "data/features/stage1.jsonl"),
                                       ("stage2", "data/model/stage2.joblib", "data/features/stage2.jsonl")):
    step(f"модель {key} на признаках своей обучающей выборки")
    m = Stage1Model.load(ROOT / model_file)
    X, y, areas, rows = load_matrix(ROOT / features_file)
    assert X.shape[1] == len(m.names), (f"{key}: признаков в файле {X.shape[1]}, в модели {len(m.names)} — "
                                        "переобучите модель")
    proba = m.pipeline.predict_proba(X)[:, 1]
    yhat = (proba >= m.threshold).astype(int)
    acc = float((yhat == y).mean())
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f"   {model_file}: строк {len(y)}, признаков {X.shape[1]}, порог {m.threshold:.2f}: "
          f"accuracy {acc:.3f}, precision {prec:.3f}, recall {rec:.3f}, F1 {f1:.3f}")
    assert acc >= 0.75, f"{key}: точность на обучающей выборке {acc:.3f} ниже 0,75"
    pred = m.predict(rows[0]["features"])
    assert 0.0 <= pred.probability <= 1.0 and pred.predictors, "predict() не вернул объяснение"
    print(f"   пример: {rows[0]['name_en']!r} → P={pred.probability:.2f}, "
          f"главный предиктор {pred.predictors[0]['feature']}")

step("комплектность поставки")
# Эти файлы нужны организаторам, чтобы повторить проверку, и их легко забыть
# зафиксировать: они появились последними. Свежий клон должен падать здесь,
# а не на первом запуске predict_stage1.py.
REQUIRED = [
    "data/model/stage1.joblib", "data/model/stage2.joblib",
    "data/model/stage1-metrics.json", "data/model/stage2-metrics.json",
    "data/model/translate_prompt.txt", "data/dataset/query_terms.json",
    "data/dataset/positives.jsonl", "data/dataset/negatives.jsonl",
    "data/features/stage1.jsonl", "data/features/stage2.jsonl",
]
missing = [f for f in REQUIRED if not (ROOT / f).exists()]
assert not missing, f"нет файлов поставки: {', '.join(missing)}"
import hashlib  # noqa: E402

import json as _json  # noqa: E402

prompt = (ROOT / "data" / "model" / "translate_prompt.txt").read_text(encoding="utf-8").strip()
meta = _json.loads((ROOT / "data" / "dataset" / "query_terms.json").read_text())
sha = hashlib.sha256(prompt.encode()).hexdigest()
assert meta.get("prompt_sha256") == sha, ("словарь терминов построен другим промптом перевода: "
                                          f"{meta.get('prompt_sha256')} против {sha}")
print(f"   {len(REQUIRED)} файлов на месте; словарь терминов и промпт — одна пара (sha256 {sha[:12]})")

step("проверка организаторов без ключей и без интернета")
# Обещание README: 100 названий организаторов проверяются офлайн. Держится оно
# на том, что словарь терминов хранит id строки датасета, а признаки этой
# строки лежат в data/features/stage1.jsonl. Порвётся связь — здесь и увидим,
# а не на чужой машине без бюджета OpenAlex.
import csv as _csv  # noqa: E402
import importlib.util as _ilu  # noqa: E402
import tempfile as _tmp  # noqa: E402

feature_rows = [_json.loads(line) for line
                in (ROOT / "data" / "features" / "stage1.jsonl").read_text().splitlines() if line.strip()]
by_id = {r["id"]: r for r in feature_rows}
ids = meta.get("ids") or {}
assert ids, "в словаре терминов нет раздела ids — проверка организаторов пойдёт в сеть"
no_features = sorted({i for i in ids.values() if i not in by_id})
assert not no_features, f"нет признаков для {len(no_features)} названий словаря: {no_features[:5]}"

stage1 = Stage1Model.load(ROOT / "data" / "model" / "stage1.joblib")
positives = [_json.loads(line) for line
             in (ROOT / "data" / "dataset" / "positives.jsonl").read_text().splitlines() if line.strip()]
assert len(positives) == 100, f"позитивов в датасете {len(positives)}, ожидалось 100"

spec = _ilu.spec_from_file_location("ws_predict_stage1_smoke", ROOT / "scripts" / "predict_stage1.py")
predict = _ilu.module_from_spec(spec)
sys.modules[spec.name] = predict   # dataclass внутри скрипта ищет свой модуль в sys.modules
spec.loader.exec_module(predict)

import ws.sources.registry as _registry  # noqa: E402

_real_build = _registry.build_extractor


def _no_network(*a, **k):
    raise AssertionError("проверка организаторов полезла в источники: признаков в поставке не хватило")


_registry.build_extractor = _no_network
_argv = sys.argv
try:
    with _tmp.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "organizers.jsonl", Path(tmp) / "organizers.csv"
        inp.write_text("\n".join(_json.dumps({"name": r["name"], "area": r.get("area", "")},
                                             ensure_ascii=False) for r in positives) + "\n", encoding="utf-8")
        sys.argv = ["predict_stage1.py", str(inp), "--out", str(out), "--no-evidence"]
        predict.main()
        with out.open(newline="") as fh:
            csv_rows = list(_csv.DictReader(fh))
finally:
    _registry.build_extractor = _real_build
    sys.argv = _argv

sources = {r["Источник признаков"] for r in csv_rows}
signals = sum(r["Вердикт"] == "слабый сигнал" for r in csv_rows)
assert len(csv_rows) == 100, f"строк в csv {len(csv_rows)}, ожидалось 100"
assert sources == {predict.FEATURES_REPO}, f"признаки взяты не из репозитория: {sources}"
assert signals >= 96, (f"«слабых сигналов» {signals} из 100 — в README и docs/model-report.md стоит 96; "
                       "либо сломалась поставка признаков, либо модель переобучена и числа надо обновить")
print(f"   100 названий организаторов офлайн: «слабых сигналов» {signals}, "
      f"признаки — {predict.FEATURES_REPO}, порог {stage1.threshold:.2f}")

step("API без сети")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402

client = TestClient(appmod.app)
for path in ("/api/model", "/api/sources", "/"):
    r = client.get(path)
    assert r.status_code == 200, f"{path}: HTTP {r.status_code}"
    print(f"   {path}: 200, {len(r.content)} байт")
mi = client.get("/api/model").json()
for key in ("threshold", "coefficients", "models", "query_model", "classify_rule", "stage2_rule"):
    assert key in mi, f"/api/model: нет поля {key}"
# Жюри перепроверяет имя из ТОП через /api/classify: там обязана считать та же
# модель, что и кандидатов этапа 2, а правило перехода — быть названным вслух.
assert "route" in mi["stage2_rule"], "/api/model: stage2_rule не объясняет, как повторить число из ТОП"
for key in ("stage1", "stage2"):
    card = mi["models"][key]
    assert card["загружена"] and card["threshold"] is not None, f"/api/model: модель {key} не загружена"
    assert card["metrics"].get("вложенная_точность"), f"/api/model: у {key} нет вложенной точности"
assert mi["query_model"] == "stage1", f"/api/query классифицирует не stage1: {mi['query_model']}"
for key in ("stage1", "stage2"):
    card = mi["models"][key]
    assert card["metrics"]["вариант_подтверждён"], (
        f"/api/model: в {card['file']} лежит не вариант «{card['variant']}» "
        f"(отпечаток дал «{card['actual_variant']}»)")
print(f"   модели: stage1 порог {mi['models']['stage1']['threshold']}, "
      f"stage2 порог {mi['models']['stage2']['threshold']}, этап 2 → {mi['query_model']} "
      f"({mi['models'][mi['query_model']]['role']})")

step("здоровье сервиса")
# В CI нет ключа Yandex AI Studio и не поднят пул воркеров (lifespan не запускается),
# поэтому 503 «degraded» — штатный ответ; проверяем состав ответа, а не код.
r = client.get("/api/health")
assert r.status_code in (200, 503), f"/api/health: HTTP {r.status_code}"
h = r.json()
for key in ("status", "версия", "база", "модель", "источники", "llm", "задания", "настройки"):
    assert key in h, f"/api/health: нет поля {key}"
assert h["база"]["доступна"], f"база недоступна: {h['база']['ошибка']}"
assert h["модель"]["файл_есть"], "файла модели этапа 1 нет"
assert h["модель"]["этап2"]["файл_есть"], "файла модели-альтернативы (stage2.joblib) нет"
assert h["модель"]["для_запросов"] == "stage1", f"этап 2 классифицирует {h['модель']['для_запросов']}"
for w in h["модель"]["предупреждения"]:
    print(f"   предупреждение: {w}")
print(f"   /api/health: {r.status_code}, статус {h['status']}, версия {h['версия']}, "
      f"база {h['база']['движок']}, воркеров {h['задания']['воркеров']}")

step("валидация запроса")
assert client.post("/api/query", json={"text": "   "}).status_code == 400, "пустой запрос не отклонён"
assert client.post("/api/query", json={"text": "я" * 1000}).status_code == 400, "длинный запрос не отклонён"
print("   пустой и слишком длинный запрос → 400")

print(f"Готово за {time.time() - t0:.1f} с")
