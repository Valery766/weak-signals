# REST API (FastAPI, `app.py`)

Все ответы — JSON, все тексты для пользователя — на русском.

## Этап 2 — свободный запрос

`POST /api/query` `{"text": "перспективные решения в финтехе", "top": 15}` → `{"job_id": "…"}`

`GET /api/job/{job_id}` → `{"status": "running|done|error", "stage": "текущий шаг", "log": ["…"], "result": {...}, "error": "…"}`

Поле `result` при `status = done`:

```json
{
  "query": "перспективные решения в финтехе",
  "parsed": {"area": "Финтех", "topic_ru": "…", "topic_en": "…", "terms_en": ["…"]},
  "model": "YandexGPT Pro 09.02.2025",
  "model_log": [{"step": "разбор запроса", "model": "…", "tokens_in": 187, "tokens_out": 99, "latency_ms": 2571}],
  "stats": {"documents": 240, "sources_used": ["OpenAlex", "TechCrunch", "GitHub", "…"],
            "candidates": 48, "included": 21, "excluded": 27, "confident_75": 12, "seconds": 143.2},
  "trends": [
    {
      "rank": 1,
      "name_en": "optical circuit switching",
      "name_ru": "Оптическая коммутация каналов",
      "probability": 0.91,
      "score": 7, "stage": 4, "stage_ru": "раннее внедрение", "trend": 3, "trend_ru": "растёт быстро",
      "predictors": [{"feature": "github_growth", "ru": "рост за 2 года: репозитории GitHub", "value": 1.6, "contribution": 0.82}],
      "card": {"description": "…", "advantage": "…", "case": "…", "explanation": "…"},
    "reports_assessment": "как технологию оценивают аналитические отчёты (пусто, если отчётов нет)",
      "documents": [
        {"title": "…", "url": "https://…", "published": "2026-04-14", "source_name": "TechCrunch",
         "source_type": "новость", "language": "en", "trust_level": 2, "snippet": "…",
         "summary_ru": "русское резюме", "auto_translated": true, "extra": {}}
      ],
      "features": {"github_total": 3.2, "…": 0}
    }
  ],
  "excluded": [
    {"name_en": "federated learning", "name_ru": "Федеративное обучение", "probability": 0.12, "score": 5,
     "exclusion_reason": "зрелая технология: статья в Википедии 9 лет, публикаций около 14000"}
  ],
  "feature_names_ru": {"github_total": "объём: репозитории GitHub за 8 лет (лог.)", "…": "…"}
}
```

Типы источников (`source_type`): публикация, препринт, патент, новость, блог/пресс-релиз, код, модель, компания, энциклопедия, отчёт, соцсеть/агрегатор. Уровни доверия `trust_level`: 1 (рецензируемое/патенты) … 4 (соцсети/агрегаторы).

## Этап 1 — классификация по названиям

`POST /api/classify` `{"names": ["optical circuit switching", "Kubernetes"]}` →

```json
{"model": "логистическая регрессия на признаках открытых источников", "threshold": 0.5,
 "items": [{"name": "optical circuit switching", "probability": 0.91, "label": 1,
            "predictors": [{"feature": "…", "ru": "…", "value": 1.6, "contribution": 0.82}]}]}
```

## Справочные

- `GET /api/model` → `{"threshold", "coefficients": [{"feature","ru","coef"}], "report_md"}` — коэффициенты модели и отчёт P/R/F1 в Markdown.
- `GET /api/sources` → `{"sources": [{"key","name","type","trust_level"}]}`.
- `GET /api/methodology` → параметры Emergence Score (библиометрический режим v1).
- `POST /api/analyze`, `GET /api/cached`, `GET /api/result/{name}` — библиометрический режим v1 (OpenAlex), сохранён для сравнения.
