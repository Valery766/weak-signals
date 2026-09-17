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

step("API без сети")
from fastapi.testclient import TestClient  # noqa: E402

import app as appmod  # noqa: E402

client = TestClient(appmod.app)
for path in ("/api/model", "/api/sources", "/"):
    r = client.get(path)
    assert r.status_code == 200, f"{path}: HTTP {r.status_code}"
    print(f"   {path}: 200, {len(r.content)} байт")
mi = client.get("/api/model").json()
for key in ("threshold", "coefficients", "models", "query_model"):
    assert key in mi, f"/api/model: нет поля {key}"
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
for key in ("status", "версия", "база", "модель", "llm", "задания", "настройки"):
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
