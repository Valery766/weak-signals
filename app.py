"""Веб-сервис поиска зарождающихся технологических трендов.

Запуск:
    .venv/bin/python app.py
    открыть http://127.0.0.1:8000

Что внутри:
    GET  /                     — интерфейс
    POST /api/analyze          — запустить анализ направления (фоновая задача)
    GET  /api/job/{id}         — статус и результат
    GET  /api/cached           — что уже посчитано
    GET  /api/methodology      — веса, пороги, формула (ТЗ требует прозрачности)
"""

from __future__ import annotations

import os
import sys
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Локально ключи берём из .env; в контейнере файла нет — переменные задаёт compose.
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import json  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from ws import pipeline, scoring  # noqa: E402

app = FastAPI(title="Слабые сигналы", version="0.1")

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()


class AnalyzeRequest(BaseModel):
    area: str
    end_year: int = 2025
    top: int = 15
    per_year: int = 1500
    max_candidates: int = 300
    use_cache: bool = True


def run_job(job_id: str, req: AnalyzeRequest) -> None:
    def progress(msg: str) -> None:
        with LOCK:
            JOBS[job_id]["log"].append(msg)
            JOBS[job_id]["stage"] = msg

    try:
        result = pipeline.analyze(
            area=req.area,
            end_year=req.end_year,
            per_year=req.per_year,
            max_candidates=req.max_candidates,
            top=req.top,
            use_cache=req.use_cache,
            progress=progress,
        )
        with LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["result"] = result
    except Exception as exc:  # noqa: BLE001
        with LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = f"{type(exc).__name__}: {exc}"


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    if not req.area.strip():
        raise HTTPException(400, "пустой запрос")
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {"status": "running", "stage": "старт", "log": [],
                        "area": req.area, "result": None}
    threading.Thread(target=run_job, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
def job(job_id: str) -> dict:
    with LOCK:
        j = JOBS.get(job_id)
        if not j:
            raise HTTPException(404, "нет такой задачи")
        return dict(j)


@app.get("/api/cached")
def cached() -> dict:
    out = []
    d = pipeline.DATA / "results"
    if d.exists():
        for f in sorted(d.glob("*.json")):
            try:
                r = json.loads(f.read_text())
                out.append({"area": r.get("area"), "end_year": r.get("end_year"),
                            "trends": len(r.get("trends", [])), "file": f.name})
            except Exception:
                continue
    return {"items": out}


@app.get("/api/result/{name}")
def result(name: str) -> dict:
    f = pipeline.DATA / "results" / name
    if not f.exists() or ".." in name:
        raise HTTPException(404, "нет такого результата")
    return json.loads(f.read_text())


@app.get("/api/methodology")
def methodology() -> dict:
    return {
        "источник_формулы": "Porter, Garner, Carley, Newman (2019), "
                            "Technological Forecasting and Social Change, 146, 628-643",
        "окно": {"базовый_период_лет": scoring.BASE_YEARS,
                 "активный_период_лет": scoring.ACTIVE_YEARS},
        "пороги_Porter": {
            "минимум_лет_присутствия": scoring.MIN_YEARS,
            "минимум_записей": scoring.MIN_RECORDS,
            "рост_активный_к_базовому": scoring.MIN_ACTIVE_BASE,
            "максимальная_доля_в_базовом_периоде": scoring.MAX_BASE_SHARE,
            "порог_EScore": scoring.ESCORE_THRESHOLD,
        },
        "формула_EScore": "EScore = 2*ActivePeriodTrend + (RecentTrend + MidToLastSlope); "
                          "каждая компонента нормирована на корень из общего числа "
                          "записей периода — поправка на рост базы данных",
        "веса_составного_индекса": scoring.WEIGHTS,
        "описание_компонент": {
            "e": "Emergence Score по Porter, перцентильный ранг среди кандидатов",
            "novelty": "первый год устойчивого упоминания (метрика названа в ТЗ)",
            "acceleration": "растёт ли темп роста, считается на долях",
            "persistence": "термин держится годами, а не однодневка",
            "diffusion": "расползание между тематическими областями",
            "technicality": "доля работ в технических доменах, а не в социальных",
            "notability": "существует ли статья в Википедии",
            "lead": "патенты, гранты, компании (в разработке)",
            "quality": "качество источников (в разработке)",
        },
    }


# ---------------------------------------------------------------------------
# Этап 2 (свободный запрос → ТОП-15) и этап 1 (классификация по названиям).
# Тяжёлые объекты создаются лениво: первый запрос прогревает коннекторы и модель.
# ---------------------------------------------------------------------------
from ws import db, stage2  # noqa: E402
from ws.llm import LLM  # noqa: E402
from ws.model import Stage1Model, MODEL_DIR  # noqa: E402
from ws.sources.registry import build_extractor  # noqa: E402

_RT: dict = {}


def runtime() -> dict:
    with LOCK:
        if not _RT:
            extractor = build_extractor()
            _RT["extractor"] = extractor
            _RT["sources"] = extractor.sources
            model_file = MODEL_DIR / "stage1.joblib"
            _RT["model"] = Stage1Model.load(model_file) if model_file.exists() else None
            _RT["db"] = db.init_db()
        return _RT


class QueryRequest(BaseModel):
    text: str
    top: int = 15


def run_query_job(job_id: str, req: QueryRequest) -> None:
    def progress(msg: str) -> None:
        with LOCK:
            JOBS[job_id]["log"].append(msg)
            JOBS[job_id]["stage"] = msg

    try:
        rt = runtime()
        if rt["model"] is None:
            raise RuntimeError("модель этапа 1 ещё не обучена: запустите scripts/train_stage1.py")
        llm = LLM()   # свой лог вызовов на каждый запрос
        if not llm.available:
            raise RuntimeError("нет ключа Yandex AI Studio (YC_API_KEY / YC_FOLDER_ID)")
        result = stage2.run_query(req.text, llm, rt["sources"], rt["extractor"], rt["model"],
                                  top=req.top, progress=progress)
        try:
            result["db_query_id"] = db.persist_result(rt["db"], result)
        except Exception as exc:  # noqa: BLE001 — база не должна ломать ответ
            progress(f"не удалось сохранить в базу: {exc}")
        with LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["result"] = result
    except Exception as exc:  # noqa: BLE001
        with LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = f"{type(exc).__name__}: {exc}"


@app.post("/api/query")
def query(req: QueryRequest) -> dict:
    """Этап 2: свободный запрос, ответ — ТОП-15 с источниками и причинами исключения."""
    if not req.text.strip():
        raise HTTPException(400, "пустой запрос")
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {"status": "running", "stage": "старт", "log": [],
                        "area": req.text, "result": None, "kind": "query"}
    threading.Thread(target=run_query_job, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id}


class ClassifyRequest(BaseModel):
    names: list[str]


@app.post("/api/classify")
def classify(req: ClassifyRequest) -> dict:
    """Этап 1: для списка названий технологий — вероятность «слабый сигнал» и предикторы."""
    rt = runtime()
    if rt["model"] is None:
        raise HTTPException(503, "модель этапа 1 ещё не обучена")
    names = [n.strip() for n in req.names if n.strip()][:50]
    feats = rt["extractor"].extract_many(names, workers=4)
    out = []
    for n in names:
        p = rt["model"].predict(feats.get(n, {}))
        out.append({"name": n, **p.to_dict()})
    return {"model": "логистическая регрессия на признаках открытых источников",
            "threshold": rt["model"].threshold, "items": out}


@app.get("/api/model")
def model_info() -> dict:
    rt = runtime()
    if rt["model"] is None:
        raise HTTPException(503, "модель этапа 1 ещё не обучена")
    report = ROOT / "docs" / "model-report.md"
    return {"threshold": rt["model"].threshold,
            "coefficients": rt["model"].coefficients()[:30],
            "report_md": report.read_text() if report.exists() else ""}


@app.get("/api/sources")
def sources_info() -> dict:
    rt = runtime()
    return {"sources": [{"key": k, "name": s.name, "type": s.source_type, "trust_level": s.trust_level}
                        for k, s in rt["sources"].items()]}


INDEX_HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
WEB_DIST = ROOT / "web" / "dist"


@app.get("/v1", response_class=HTMLResponse)
def index_v1() -> HTMLResponse:
    """Библиометрический интерфейс v1 — оставлен для сравнения."""
    return HTMLResponse(INDEX_HTML)


if (WEB_DIST / "index.html").exists():
    # Собранный React-интерфейс: статика плюс SPA-fallback на index.html.
    from fastapi.staticfiles import StaticFiles  # noqa: E402

    app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")
    SPA_HTML = (WEB_DIST / "index.html").read_text(encoding="utf-8")

    @app.get("/{path:path}")
    def spa(path: str):
        f = WEB_DIST / path
        if path and f.is_file() and ".." not in path:
            import mimetypes
            from fastapi.responses import Response
            return Response(f.read_bytes(), media_type=mimetypes.guess_type(path)[0] or "application/octet-stream")
        return HTMLResponse(SPA_HTML)
else:
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        """Пока React-сборки нет — старая страница строкой (FileResponse подвисал)."""
        return HTMLResponse(INDEX_HTML)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
