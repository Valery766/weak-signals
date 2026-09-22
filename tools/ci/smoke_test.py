"""Дымовой тест для CI SourceCraft и локального запуска — без сети и без .env.

Отвечает на вопрос «поставка работает целиком», по шагам:

1. пакет импортируется;
2. обе модели (stage1 — рабочая, на обоих этапах; stage2 — вариант expert,
   альтернатива) загружаются и воспроизводят качество на признаках своей
   обучающей выборки (порог из модели, точность не ниже 0,75 по ТЗ);
3. файлы поставки на месте, словарь терминов и промпт перевода — одна пара;
4. те же файлы попадут в образ API: есть COPY в `Dockerfile` и ни одно
   правило `.dockerignore` их не выбрасывает из контекста сборки;
5. 100 названий организаторов считаются офлайн, без ключей и без источников;
6. API отвечает на служебные эндпоинты, раскрывает обе модели и говорит, что
   кандидатов этапа 2 классифицирует stage1;
7. пустой и слишком длинный запрос отклоняются.

    WS_DATA_DIR=/tmp/ws-ci python tools/ci/smoke_test.py
"""

from __future__ import annotations

import os
import re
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

step("комплектность образа API")
# Те же файлы обязаны попасть в образ: проверка организаторов внутри контейнера
# должна идти офлайн. Забыть COPY легко — каталог data/ в образ едет по частям,
# и пропажа признаков проявляется не ошибкой, а тихим уходом в источники
# (и требованием оплаченного ключа OpenAlex) на чужой машине.
IN_IMAGE = REQUIRED + ["scripts/predict_stage1.py", "app.py", "src/ws/model.py"]
copied: list[str] = []
for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) >= 3 and parts[0] == "COPY" and not parts[1].startswith("--"):
        src, dst = parts[1], parts[2]
        # Путь в образе должен совпадать с путём в репозитории: иначе скрипты,
        # которые ищут data/features рядом с собой, файла не найдут.
        assert dst in (".", f"./{src}", src), f"Dockerfile: COPY {src} {dst} кладёт файлы не по тому пути"
        copied.append(src)
missing_in_image = [f for f in IN_IMAGE
                    if not any(f == c or f.startswith(c.rstrip("/") + "/") for c in copied)]
assert not missing_in_image, ("в образ API не попадут файлы поставки: "
                              f"{', '.join(missing_in_image)} — добавьте COPY в Dockerfile")
print(f"   Dockerfile копирует {len(copied)} путей; все {len(IN_IMAGE)} файлов поставки в образе")

# COPY в Dockerfile — только половина ответа: `.dockerignore` выкидывает пути
# из контекста сборки ещё до того, как COPY их увидит, и docker об этом молчит.
# Строка вроде `data/` или `*.jsonl`, добавленная ради веса контекста, оставит
# образ без признаков обучающей выборки — и офлайн-проверка организаторов внутри
# контейнера тихо уйдёт в источники. Поэтому сверяем поставку и с этим файлом.
ignore_file = ROOT / ".dockerignore"
patterns = [ln.strip() for ln in ignore_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")] if ignore_file.exists() else []


def _rx(rule: str) -> re.Pattern:
    """Правило .dockerignore как регулярное выражение.

    Правила разбирает Go (`filepath.Match`), а не shell: `*` и `?` не переходят
    через `/`, зато `**` — переходит. Питонов `fnmatch` этой разницы не знает
    и на `*.jsonl` отметил бы `data/features/stage1.jsonl`, которого docker
    из контекста не выбросит, — CI падал бы на безобидном правиле.
    """
    out, i = "", 0
    while i < len(rule):
        c = rule[i]
        if rule.startswith("**", i):
            out, i = out + ".*", i + 2
        elif c == "*":
            out, i = out + "[^/]*", i + 1
        elif c == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(c), i + 1
    return re.compile(f"^{out}$")


def excluded(path: str) -> str | None:
    """Правило .dockerignore, из-за которого файл не попадёт в контекст сборки."""
    hit = None
    parts = path.split("/")
    # Путь выпадает и тогда, когда под правило попал любой его каталог-предок.
    prefixes = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
    for pat in patterns:
        negate = pat.startswith("!")
        rx = _rx(pat.lstrip("!").rstrip("/"))
        if any(rx.match(p) for p in prefixes):
            hit = None if negate else pat
    return hit


dropped = [(f, excluded(f)) for f in IN_IMAGE if excluded(f)]
assert not dropped, (".dockerignore выбрасывает файлы поставки из контекста сборки: "
                     + "; ".join(f"{f} (правило «{rule}»)" for f, rule in dropped))
print(f"   .dockerignore: {len(patterns)} правил, ни одно не задевает поставку")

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
# В CI нет ключа Yandex AI Studio, поэтому 503 «degraded» — штатный ответ:
# проверяем состав ответа, а не код. А вот пустой пул воркеров штатным быть не
# может нигде: под TestClient lifespan не запускается, и раньше именно отсюда
# в дымовом тесте бралось «воркеров: 0». Теперь пул поднимает сам /api/health,
# и это состояние на стенде жюри увидеть не должно — проверяем.
r = client.get("/api/health")
assert r.status_code in (200, 503), f"/api/health: HTTP {r.status_code}"
h = r.json()
for key in ("status", "версия", "база", "модель", "источники", "расход", "llm", "задания",
            "настройки"):
    assert key in h, f"/api/health: нет поля {key}"
# Расход обязан быть виден снаружи: об исчерпании бюджета оператор стенда должен
# узнавать отсюда, а не из обеднённой выдачи (docs/stand.md, «Бюджеты источников»).
расход = h["расход"]
for key in ("окно", "источники", "итого", "курс_доллара"):
    assert key in расход, f"/api/health → расход: нет поля {key}"
for key in ("обращений", "кредитов", "рублей"):
    assert key in расход["итого"], f"/api/health → расход.итого: нет поля {key}"
jobs = h["задания"]
assert jobs["воркеров"] == h["настройки"]["воркеров"], (
    f"/api/health отдал воркеров {jobs['воркеров']} из {h['настройки']['воркеров']}: "
    f"пул не поднялся, ошибка пула — {jobs.get('ошибка_пула')}")
assert jobs.get("ошибка_пула") is None, f"пул не поднялся: {jobs['ошибка_пула']}"
# Единственная причина degraded в CI — отсутствие ключа LLM.
if h["status"] != "ok":
    assert not h["llm"]["ключ_есть"], (
        f"статус {h['status']} не объясняется отсутствием ключа LLM: {h}")
assert h["база"]["доступна"], f"база недоступна: {h['база']['ошибка']}"
assert h["модель"]["файл_есть"], "файла модели этапа 1 нет"
assert h["модель"]["этап2"]["файл_есть"], "файла модели-альтернативы (stage2.joblib) нет"
assert h["модель"]["для_запросов"] == "stage1", f"этап 2 классифицирует {h['модель']['для_запросов']}"
for w in h["модель"]["предупреждения"]:
    print(f"   предупреждение: {w}")
print(f"   /api/health: {r.status_code}, статус {h['status']}, версия {h['версия']}, "
      f"база {h['база']['движок']}, воркеров {h['задания']['воркеров']}")
итого = расход["итого"]
print(f"   расход ({расход['окно']}): обращений {итого['обращений']}, "
      f"кредитов OpenAlex {итого['кредитов']}, {итого['рублей']} ₽")

step("готовность отдельно от здоровья")
# Без ключей Yandex AI Studio /api/health честно отдаёт 503 — и пока на этот код
# был завязан healthcheck контейнера, эксперт, поднявший стек по README, видел
# `Up (unhealthy)` сразу после `docker compose up`. Готовность отвечает про
# другое: процесс жив, пул воркеров цел, база на связи.
r = client.get("/api/ready")
assert r.status_code == 200, f"/api/ready: HTTP {r.status_code} — контейнер будет unhealthy"
готовность = r.json()
for key in ("готов", "версия", "база", "воркеров"):
    assert key in готовность, f"/api/ready: нет поля {key}"
assert готовность["готов"] is True and готовность["база"]["доступна"] is True
assert готовность["воркеров"] == h["настройки"]["воркеров"], "пул не поднялся"
print(f"   /api/ready: 200, воркеров {готовность['воркеров']}, база на связи")

step("пример окружения не понижает настройки стенда")
# `docker compose` читает .env дважды: как env_file контейнера и как источник
# подстановок ${VAR:-умолчание}. Значение из примера сильнее умолчания compose,
# поэтому занижение здесь означает, что каждый, кто развернул стенд по README,
# получил другой стенд — ровно так TTL 1440 превращался в 360, а предел
# времени 1200 в 600.
пример: dict[str, str] = {}
for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        пример[k.strip()] = v.strip()
умолчания = dict(re.findall(r'_env_int\("(WS_\w+)",\s*(\d+)', (ROOT / "app.py").read_text()))
for имя in ("WS_QUERY_WORKERS", "WS_QUEUE_MAX", "WS_RESULT_TTL_MIN", "WS_RATE_PER_IP",
            "WS_RATE_WINDOW_MIN", "WS_MAX_QUERY_CHARS"):
    assert имя in пример, f".env.example: пропал {имя}"
    assert пример[имя] == умолчания[имя], (
        f".env.example: {имя}={пример[имя]}, а в app.py умолчание {умолчания[имя]}")
прод = (ROOT / "deploy" / "docker-compose.prod.yml").read_text(encoding="utf-8")
стендовый_таймаут = int(re.search(r"WS_QUERY_TIMEOUT_S:\s*\$\{WS_QUERY_TIMEOUT_S:-(\d+)\}",
                                  прод).group(1))
assert int(пример["WS_QUERY_TIMEOUT_S"]) >= стендовый_таймаут, (
    f".env.example понижает предел времени до {пример['WS_QUERY_TIMEOUT_S']} с "
    f"при стендовых {стендовый_таймаут}")
assert "POSTGRES_PASSWORD" in пример, ".env.example: нет POSTGRES_PASSWORD"
требование_прогрева = int(re.search(r"--require-ttl-min\s+(\d+)",
                                    (ROOT / "deploy" / "ws-warmup.service").read_text()).group(1))
assert int(пример["WS_RESULT_TTL_MIN"]) >= требование_прогрева, (
    "стенд, поднятый по .env.example, отказал бы собственному ночному прогреву")
print(f"   .env.example сходится с кодом; TTL {пример['WS_RESULT_TTL_MIN']} мин, "
      f"предел {пример['WS_QUERY_TIMEOUT_S']} с")

step("валидация запроса")
assert client.post("/api/query", json={"text": "   "}).status_code == 400, "пустой запрос не отклонён"
assert client.post("/api/query", json={"text": "я" * 1000}).status_code == 400, "длинный запрос не отклонён"
print("   пустой и слишком длинный запрос → 400")

print(f"Готово за {time.time() - t0:.1f} с")
