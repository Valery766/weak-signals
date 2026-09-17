#!/usr/bin/env bash
# Выкладка кода на стенд с Mac: rsync рабочего дерева (без venv, node_modules,
# кэшей) и пересборка контейнеров. Запуск из корня репозитория:
#   deploy/deploy.sh            (хост и ключ можно переопределить переменными)
set -euo pipefail
HOST="${STAND_HOST:-stand}"   # алиас из ~/.ssh/config (ubuntu@158.160.183.50)
KEY="${STAND_KEY:-$HOME/.ssh/ws_stand_ed25519}"
DEST=/srv/weak-signals
rsync -az --delete -e "ssh -i $KEY -o StrictHostKeyChecking=accept-new" \
  --exclude .venv --exclude web/node_modules --exclude web/dist --exclude '__pycache__' \
  --exclude cache --exclude out --exclude core --exclude '.git' --exclude 'tools/screenshots/node_modules' \
  ./ "$HOST:$DEST/"
scp -i "$KEY" -o StrictHostKeyChecking=accept-new .env "$HOST:$DEST/.env"
VERSION="$(git rev-parse --short HEAD)$(git diff --quiet || echo '-dirty')"
ssh -i "$KEY" "$HOST" "grep -v '^WS_VERSION=' $DEST/.env > /tmp/env && echo WS_VERSION=$VERSION >> /tmp/env && mv /tmp/env $DEST/.env"
ssh -i "$KEY" "$HOST" "cd $DEST && sudo docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build && sudo docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml ps"
