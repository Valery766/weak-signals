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

## Обновление

`deploy/deploy.sh` повторно: пересобирает только изменившиеся слои. Логи:
`docker compose logs -f api` на ВМ. Проверка: `curl -s https://signals.digital-projects.tech/api/model | head -c 200`.
