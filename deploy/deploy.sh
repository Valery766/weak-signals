#!/usr/bin/env bash
# Выкладка кода на стенд с Mac: rsync рабочего дерева (без venv, node_modules,
# кэшей) и пересборка контейнеров. Запуск из корня репозитория:
#   deploy/deploy.sh            (хост и ключ можно переопределить переменными)
set -euo pipefail
HOST="${STAND_HOST:-stand}"   # алиас из ~/.ssh/config (ubuntu@158.160.183.50)
KEY="${STAND_KEY:-$HOME/.ssh/ws_stand_ed25519}"
DEST=/srv/weak-signals
URL="${STAND_URL:-https://signals.digital-projects.tech}"
COMPOSE="docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml"

# Ключи Yandex AI Studio уезжают на стенд вместе с .env. Без них конвейер не
# работает, /api/health отдаёт 503 «degraded», и это видит жюри — а причина
# (пустой .env на Mac) обнаружилась бы только на стенде. Проверяем заранее.
for key in YC_API_KEY YC_FOLDER_ID; do
  grep -qE "^${key}=.+" .env || { echo "!!! в .env нет ${key} — стенд без него отдаёт 503"; exit 1; }
done

rsync -az --delete -e "ssh -i $KEY -o StrictHostKeyChecking=accept-new" \
  --exclude .venv --exclude web/node_modules --exclude web/dist --exclude '__pycache__' \
  --exclude cache --exclude out --exclude core --exclude '.git' --exclude 'tools/screenshots/node_modules' \
  ./ "$HOST:$DEST/"
# Секрет едет с правами 600 и не проезжает через общий /tmp (ревизия 2, п. 7).
# Раньше было: `scp` без -p (режим по umask, на ВМ получалось 664, то есть
# ключи Yandex и OpenAlex читал любой пользователь машины) и запись .env в
# предсказуемый путь /tmp/env с последующим `mv` вместе с его режимом.
scp -p -i "$KEY" -o StrictHostKeyChecking=accept-new .env "$HOST:$DEST/.env"
VERSION="$(git rev-parse --short HEAD)$(git diff --quiet || echo '-dirty')"
ssh -i "$KEY" "$HOST" "umask 077 && tmp=\$(mktemp '$DEST/.env.XXXXXX') && grep -v '^WS_VERSION=' $DEST/.env > \$tmp && echo WS_VERSION=$VERSION >> \$tmp && chmod 600 \$tmp && mv \$tmp $DEST/.env && chmod 600 $DEST/.env"
ssh -i "$KEY" "$HOST" "cd $DEST && sudo $COMPOSE up -d --build && sudo $COMPOSE ps"

# Таймеры ночного прогрева и сторожа здоровья: юниты лежат в репозитории, при
# каждой выкладке ставим заново — идемпотентно, зато не забудутся.
ssh -i "$KEY" "$HOST" "sudo bash $DEST/deploy/install-timers.sh" | tail -8

echo "--- проверка стенда ---"
for i in 1 2 3 4 5 6 7 8; do
  code="$(curl -s -o /tmp/ws-deploy-health.json -w '%{http_code}' -m 20 "$URL/api/health" || echo 000)"
  [ "$code" = "200" ] && break
  echo "  /api/health отдал $code, жду ($i/8)"; sleep 15
done
python3 - <<'PY' || true
import json
data = json.load(open("/tmp/ws-deploy-health.json"))
print(f"  статус {data['status']}, версия {data['версия']}, база {data['база']['движок']}, "
      f"модель для запросов {data['модель']['для_запросов']}, воркеров {data['задания']['воркеров']}, "
      f"ключ LLM {data['llm']['ключ_есть']}")
for w in data["модель"].get("предупреждения") or []:
    print(f"  предупреждение: {w}")
PY
[ "$code" = "200" ] || { echo "!!! стенд не отвечает 200 — смотреть 'ssh $HOST \"sudo $COMPOSE logs --tail 80 api\"'"; exit 1; }
echo "готово: $URL (версия $VERSION)"
