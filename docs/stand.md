# Демо-стенд для жюри

Адрес: https://signals.digital-projects.tech (поддомен домена команды, A-запись на ВМ
Yandex Cloud). Экспертиза 30.09–14.10 — стенд должен работать без участия команды.

## Где крутится

- Yandex Compute Cloud, ВМ `weak-signals-stand` (Ubuntu 24.04, Intel Ice Lake, 2 vCPU 100 %,
  4 ГБ RAM, SSD 30 ГБ, зона ru-central1-d), оплата из гранта хакатона (~112 ₽/день).
- Код: `/srv/weak-signals` (rsync рабочего дерева с Mac, см. `deploy/deploy.sh`).
- Данные и кэши источников: `/srv/ws-data` (bind-mount в контейнеры как `/data`);
  перед запуском туда копируются прогретые кэши по шести областям датасета.
- Контейнеры: `db` (PostgreSQL 16), `api` (FastAPI + модель), `worker` (ленты раз в час),
  `web` (nginx + React), `caddy` (HTTPS, сертификат Let's Encrypt автоматически).

## Развёртывание с нуля

1. Создать ВМ с ключом `~/.ssh/ws_stand_ed25519`, логин `ubuntu`.
2. На ВМ: `sudo bash stand-bootstrap.sh` (Docker, каталоги, файрвол 22/80/443, swap 2 ГБ).
3. DNS: A-запись `signals.digital-projects.tech` → публичный IP ВМ (ISPmanager хостинга Рег.ру).
4. С Mac из корня репозитория: `deploy/deploy.sh` — rsync кода и `.env`, сборка и запуск
   `docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build`.
5. Прогретые кэши: `rsync -az ~/weak-signals-data/{sources,corpus,series,features,news.db,classify_cache.json,wiki_cache.json} ubuntu@signals.digital-projects.tech:/srv/ws-data/`.

## Надёжность под самостоятельную работу жюри

Жюри пользуется стендом без нас две недели, поэтому API рассчитан на то, что запросы
будут идти одновременно и повторяться. Параметры — переменные окружения контейнера `api`
(значения по умолчанию прописаны в `docker-compose.yml` и `.env.example`).

| Переменная | По умолчанию | Что делает |
| --- | --- | --- |
| `WS_QUERY_WORKERS` | 2 | сколько запросов считается одновременно; на 2 vCPU больше ставить нельзя |
| `WS_QUEUE_MAX` | 20 | длина очереди; сверх неё — HTTP 429 с русским пояснением |
| `WS_QUERY_TIMEOUT_S` | 600 | жёсткий предел на задание; по истечении — ошибка «превышено время…» |
| `WS_RESULT_TTL_MIN` | 360 | окно дедупликации: тот же текст запроса отдаёт тот же результат |
| `WS_RATE_PER_IP` / `WS_RATE_WINDOW_MIN` | 10 / 10 | не больше 10 новых заданий с одного IP за 10 минут |
| `WS_MAX_QUERY_CHARS` | 300 | максимальная длина запроса |
| `WS_LOG_LEVEL` | INFO | уровень логов сервиса (`event=job_start`, `event=job_finished`, …) |
| `WS_VERSION` | — | версия кода в `/api/health`: в контейнере `git` недоступен, кладёт `deploy/deploy.sh` |

Как это работает на стенде:

- **Очередь.** Задания сверх пула ждут в статусе `queued`, интерфейс показывает «в очереди: N-й».
  Очередь общая для `/api/query` и `/api/analyze` — библиометрический режим не может занять ВМ.
- **Дедупликация.** Жюри вводит одну и ту же формулировку по несколько раз; повтор за
  `WS_RESULT_TTL_MIN` минут отдаёт готовый `job_id` без нового прогона (экономия токенов
  YandexGPT и обращений к источникам). Обойти — `{"force": true}` в теле запроса.
- **История.** Завершённые задания лежат в таблице `jobs` PostgreSQL: после `deploy.sh`
  ссылки `/report/{job_id}` продолжают открываться, а на главной остаётся блок
  «недавние запросы» (`GET /api/jobs?limit=20`).
- **Остановка.** При `docker compose down` незавершённые задания помечаются в базе ошибкой
  «сервис был перезапущен во время выполнения запроса», посчитанные результаты уже сохранены.
- **Мониторинг.** `curl -s https://signals.digital-projects.tech/api/health` — база, модель,
  ключ LLM, число заданий в работе и в очереди, версия кода. 200 — всё в порядке, 503 —
  что-то деградировало. У контейнера `api` тот же вызов стоит healthcheck'ом,
  состояние видно в `docker compose ps`.
- **Ключи.** Без `YC_API_KEY` и `YC_FOLDER_ID` (файл `/srv/weak-signals/.env` на ВМ)
  разбор запроса и карточки работать не могут: `/api/health` отдаёт 503 и `status: degraded`,
  а в поле `llm` будет `ключ_есть: false`. Ключи кладёт `deploy/deploy.sh` из локального `.env`;
  после ручной правки `.env` на ВМ нужен `sudo docker compose ... up -d` (перечитывает окружение).
  Ключи GitHub и OpenAlex необязательны: без них источники работают медленнее и с меньшими лимитами.
- **Нагрузочные проверки без расхода токенов.** `WS_FAKE_QUERY=1` подменяет конвейер
  заглушкой (спит `WS_FAKE_QUERY_SECONDS`, по умолчанию 5 с, и отдаёт минимальный ответ) —
  так проверяются очередь, таймауты и лимиты.

## Обновление

`deploy/deploy.sh` повторно: пересобирает только изменившиеся слои. Логи:
`docker compose logs -f api` на ВМ. Проверка: `curl -s https://signals.digital-projects.tech/api/model | head -c 200`.
