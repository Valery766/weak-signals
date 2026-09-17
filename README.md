# Слабые сигналы — сервис поиска зарождающихся технологий

Решение команды **unecon.tech** для задачи Газпромбанк.Тех на хакатоне
«Лидеры цифровой трансформации 2026»: автоматизированный сбор и анализ
слабых сигналов в научно-технологических отраслях.

Что делает сервис:

1. **Этап 1.** По названию технологии считает признаки в открытых
   источниках (публикации OpenAlex и Crossref, препринты arXiv, патенты EPO,
   новости RSS и Google News, код GitHub, модели Hugging Face, стартапы
   Y Combinator, TechCrunch, Википедия) и интерпретируемой моделью решает,
   слабый ли это сигнал —
   с ключевыми предикторами. Обучено на 100 сигналах методологов и 156
   негативах; отчёт Precision / Recall / F1 — `docs/model-report.md`.
2. **Этап 2.** По свободному запросу («перспективные решения в финтехе»)
   в реальном времени собирает документы из источников, извлекает названия
   технологий только из них, считает признаки, применяет модель, ставит балл
   по методике организаторов (стадия + тренд) и возвращает ТОП-15 с русскими
   карточками (описание, преимущество, кейс, объяснение, оценки в
   аналитических отчётах), источниками (название, ссылка, дата, тип, язык,
   уровень доверия) и списком исключённых кандидатов с причинами. Повторный
   запрос воспроизводит тот же ТОП: ответы модели и подтверждения кэшируются.

## Быстрый старт в Docker

```bash
cp .env.example .env        # вписать ключи Yandex AI Studio и OpenAlex
docker compose up --build   # PostgreSQL + API + воркер лент + интерфейс
```

Интерфейс (React): http://localhost:3000. API: http://localhost:8000, описан в `docs/api.md`.
Демо-стенд для жюри с HTTPS: `docs/stand.md` (`deploy/`).

Первый запуск воркера наполняет базу новостями из 34 RSS-лент (около минуты).

## Локальный запуск без Docker

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/python scripts/worker.py --once      # новости в локальную SQLite
.venv/bin/python app.py                        # http://127.0.0.1:8000
```

## Этап 1: воспроизвести модель и отчёт

```bash
.venv/bin/python scripts/build_dataset.py      # датасет организаторов + негативы → data/dataset/
.venv/bin/python scripts/compute_features.py   # признаки по источникам → data/features/stage1.jsonl
.venv/bin/python scripts/train_stage1.py       # кросс-валидация, модель, docs/model-report.md
.venv/bin/python scripts/predict_stage1.py файл_методологов.xlsx   # предсказания для скрытой выборки
```

## Переменные окружения (`.env`)

| Переменная | Назначение |
|---|---|
| `YC_API_KEY`, `YC_FOLDER_ID` | Yandex AI Studio (YandexGPT Pro — разбор запроса, извлечение технологий, карточки) |
| `YC_MODEL` | `yandexgpt` (Pro) или `yandexgpt-lite` |
| `OPENALEX_API_KEY`, `OPENALEX_MAILTO` | OpenAlex (публикации и индекс arXiv) |
| `GITHUB_TOKEN` | необязательно; поднимает лимит поиска GitHub с 10 до 30 запросов в минуту |
| `DATABASE_URL` | PostgreSQL (`postgresql+psycopg://…`); без него — локальная SQLite |
| `WS_DATA_DIR` | папка дискового кэша источников |

## Структура

```
app.py                  FastAPI: /api/query, /api/classify, /api/model, /api/sources
src/ws/sources/         коннекторы к источникам (общий контракт в base.py, сборка в registry.py)
src/ws/features.py      признаки по названию технологии
src/ws/model.py         модель этапа 1 и объяснения
src/ws/stage2.py        конвейер этапа 2: запрос → ТОП-15
src/ws/llm.py           YandexGPT: разбор запроса, извлечение технологий, карточки, лог вызовов
src/ws/db.py            схема PostgreSQL (запросы, кандидаты, документы, карточки, лог моделей)
scripts/                датасет, признаки, обучение, предсказания, воркер лент, пробы источников
data/dataset/           позитивы методологов, негативы, спорные случаи
data/reports/           каталог аналитических отчётов и текст форсайта заказчика
tests/                  автотесты pytest: правила этапа 2, кэш LLM, отчёты, модель
deploy/, tools/         стенд (compose + Caddy), CI-проверки, seed-кэш, снимки экранов
docs/                   архитектура (PlantUML), методология, источники, отчёт по модели, API, стенд
```

## Документация

- `docs/architecture.md` — компоненты и последовательность (PlantUML).
- `docs/methodology.md` — определение сигнала, признаки, ранжирование источников, скоринг, исключение.
- `docs/dataset-methodology.md` — построение негативного класса и протокол валидации.
- `docs/SOURCES.md` — источники: эндпоинты, лимиты, уровни доверия.
- `docs/model-report.md` — метрики модели этапа 1.
- `docs/tz-compliance.md` — требование ТЗ → где реализовано.
- `docs/stand.md` — демо-стенд, `docs/ci-cd.md` — CI/CD, `docs/demo-script.md` — сценарий демо.

## CI/CD

Репозиторий зеркалится на SourceCraft; конфигурация пайплайна — `.sourcecraft/ci.yaml`
(проверки бэкенда и сборка интерфейса на каждое изменение `main`, сборка Docker-образов
по изменениям docker-файлов и тегам `v*`). Дымовой тест без сети:
`WS_DATA_DIR=/tmp/ws-ci python tools/ci/smoke_test.py`.
Автотесты (без сети и ключей, зависимости — `requirements-dev.txt`):
`WS_DATA_DIR=/tmp/ws-tests python -m pytest -q tests`. Подробнее — `docs/ci-cd.md`.

## Тёплый кэш для первого запуска (seed)

Холодный запрос собирает данные из десятка API с лимитами и занимает 4–5 минут. Чтобы стенд и
проверяющие получали ответ за секунды, к релизу прикладывается архив прогретых кэшей по шести
областям датасета. Развернуть его в том данных после `docker compose up -d`:

```bash
tools/seed/restore_seed.sh weak-signals-seed-YYYYMMDD.tar.gz
```

Собрать свежий архив с рабочей машины: `tools/seed/make_seed.sh` (см. комментарии в скрипте).
