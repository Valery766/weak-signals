# REST API (FastAPI, `app.py`)

Все ответы — JSON, все тексты для пользователя — на русском.

## Этап 2 — свободный запрос

`POST /api/query` `{"text": "перспективные решения в финтехе", "top": 15, "force": false}` →

```json
{"job_id": "af54fec88973", "status": "queued", "queue_position": 2, "deduplicated": false}
```

- `status` — `queued` (ждёт свободного воркера) или `running`; при дедупликации может быть сразу `done`.
- `queue_position` — место в очереди, 1 = следующее задание; `null`, если задание уже считается.
- `deduplicated: true` — такой же запрос уже выполняется или был выполнен за последние
  `WS_RESULT_TTL_MIN` минут (по умолчанию 360), отдан его `job_id`. Текст сравнивается
  нормализованным: регистр, лишние пробелы, `ё/е` и хвостовая пунктуация не считаются.
- `force: true` — считать заново, минуя дедупликацию.

Ошибки постановки задания:

| Код | Когда | Тело |
| --- | --- | --- |
| 400 | пустой запрос | `{"detail": "пустой запрос: опишите направление словами"}` |
| 400 | длиннее `WS_MAX_QUERY_CHARS` (300) символов | `{"detail": "слишком длинный запрос: 301 символов, максимум 300"}` |
| 429 | очередь заполнена (`WS_QUEUE_MAX`, 20) | `{"detail": "очередь заданий заполнена (20). …"}` |
| 429 | больше `WS_RATE_PER_IP` (10) заданий с одного IP за 10 минут | `{"detail": "слишком много запросов с одного адреса: …"}` |

Адрес клиента берётся из левого элемента `X-Forwarded-For` (за nginx и Caddy), иначе `X-Real-IP`,
иначе адрес соединения.

`GET /api/job/{job_id}` →

```json
{"job_id": "af54fec88973", "status": "queued|running|done|error", "stage": "текущий шаг",
 "log": ["…"], "result": {...}, "error": "…", "area": "исходный запрос", "query": "исходный запрос",
 "queue_position": 2, "queue_size": 5, "created_at": "2026-09-17T09:16:11+00:00",
 "finished_at": null, "seconds": null, "deduplicated": false}
```

Завершённые задания лежат в таблице `jobs` и отдаются после перезапуска сервиса — ссылка
на отчёт `/report/{job_id}` не протухает. Если задание не найдено ни в памяти, ни в базе — 404.
При остановке контейнера незавершённые задания помечаются ошибкой
«сервис был перезапущен во время выполнения запроса».

Если задание не уложилось в `WS_QUERY_TIMEOUT_S` (600 с), оно помечается ошибкой
«превышено время выполнения запроса…»; в `log` остаются пройденные шаги. Частичной выдачи
конвейер не поддерживает, но брошенный прогон не убивается: если он всё-таки дойдёт до конца,
задание становится `done` и результат отдаётся при следующем опросе.

`GET /api/jobs?limit=20` → последние запросы для блока «недавние» в интерфейсе:

```json
{"items": [{"job_id": "af54fec88973", "query": "перспективные решения в финтехе", "status": "done",
            "trends": 15, "seconds": 143.2, "created_at": "…", "finished_at": "…", "error": null}]}
```

`GET /api/health` → состояние стенда; 200 если всё в порядке, 503 если что-то деградировало:

```json
{"status": "ok", "версия": "b064678", "аптайм_с": 3612,
 "база": {"доступна": true, "движок": "postgresql", "ошибка": null},
 "модель": {"файл_есть": true, "загружена": true},
 "llm": {"ключ_есть": true, "модель": "yandexgpt", "заглушка": false},
 "задания": {"в_работе": 1, "в_очереди": 3, "воркеров": 2, "лимит_очереди": 20,
             "выполнено": 42, "ошибок": 1, "таймаутов": 0, "повторов_из_кэша": 17, "зависших": 0},
 "настройки": {"воркеров": 2, "таймаут_с": 600, "кэш_результата_мин": 360, "лимит_с_ip": 10,
               "окно_лимита_мин": 10, "максимум_символов": 300}}
```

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
- `POST /api/analyze`, `GET /api/cached`, `GET /api/result/{name}` — библиометрический режим v1 (OpenAlex), сохранён для сравнения. `POST /api/analyze` идёт через ту же очередь заданий, что и `/api/query`.

## Параметры надёжности

Все задаются переменными окружения, см. `.env.example` и `docs/stand.md`:
`WS_QUERY_WORKERS` (2), `WS_QUEUE_MAX` (20), `WS_QUERY_TIMEOUT_S` (600), `WS_RESULT_TTL_MIN` (360),
`WS_RATE_PER_IP` (10), `WS_RATE_WINDOW_MIN` (10), `WS_MAX_QUERY_CHARS` (300), `WS_LOG_LEVEL` (INFO),
`WS_VERSION`, `WS_FAKE_QUERY` (заглушка конвейера для нагрузочных проверок без расхода токенов).
