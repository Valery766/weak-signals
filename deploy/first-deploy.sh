#!/usr/bin/env bash
# Полностью автоматическое первое развёртывание стенда с Mac.
# Ждёт, пока ВМ станет доступна по SSH (например, пока пользователь выключит VPN),
# затем: первичная настройка ВМ, код (зафиксированное состояние main), .env,
# прогретые кэши, сборка и запуск контейнеров, проверка. Пишет лог в
# ~/weak-signals-data/deploy.log и в конце печатает DONE.
#   nohup deploy/first-deploy.sh &   затем: tail -f ~/weak-signals-data/deploy.log
set -uo pipefail
cd "$(dirname "$0")/.."
LOG="$HOME/weak-signals-data/deploy.log"
exec > >(tee -a "$LOG") 2>&1
DATA="${WS_DATA_DIR_LOCAL:-$HOME/weak-signals-data}"
COMPOSE="docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml"

echo "=== $(date '+%H:%M:%S') старт; жду доступности стенда по SSH (до 90 минут) ==="
ok=0
for i in $(seq 1 540); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 stand true 2>/dev/null; then ok=1; break; fi
  sleep 10
done
[ "$ok" = 1 ] || { echo "!!! стенд недоступен за 90 минут, выхожу"; exit 1; }
echo "=== $(date '+%H:%M:%S') стенд доступен ==="

echo "--- 1/5 первичная настройка ВМ (Docker, файрвол, swap) ---"
scp -q deploy/stand-bootstrap.sh stand:/tmp/ && ssh stand 'command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1 && echo "docker уже есть" || sudo bash /tmp/stand-bootstrap.sh'
echo "--- 2/5 код: зафиксированное состояние main ($(git rev-parse --short HEAD)) ---"
# Архив сначала в файл, потом scp: репозиторий лежит в iCloud-папке, часть
# объектов .git бывает выгружена в облако, и `git archive | ssh` зависал на
# минуты с обрывом потока («tar: Unexpected EOF»).
VERSION="$(git rev-parse --short HEAD)"
TMP="$(mktemp -t ws-code).tar"
git archive --format=tar -o "$TMP" HEAD || { echo "!!! git archive не удался"; exit 1; }
scp -q "$TMP" stand:/tmp/ws-code.tar && rm -f "$TMP"
ssh stand 'sudo rm -rf /srv/weak-signals && sudo mkdir -p /srv/weak-signals /srv/ws-data \
  && sudo chown ubuntu:ubuntu /srv/weak-signals /srv/ws-data \
  && tar -xf /tmp/ws-code.tar -C /srv/weak-signals && rm /tmp/ws-code.tar'
# Секрет едет с правами 600 и не проезжает через общий /tmp (ревизия 2, п. 7).
# Раньше было: `scp` без -p (режим по umask, на ВМ получалось 664, то есть
# ключи Yandex и OpenAlex читал любой пользователь машины) и запись .env в
# предсказуемый путь /tmp/env с последующим `mv` вместе с его режимом.
scp -q -p .env stand:/srv/weak-signals/.env
# Версия для /api/health: в контейнере нет git.
ssh stand "umask 077 && tmp=\$(mktemp '/srv/weak-signals/.env.XXXXXX') && grep -v '^WS_VERSION=' /srv/weak-signals/.env > \$tmp && echo WS_VERSION=$VERSION >> \$tmp && chmod 600 \$tmp && mv \$tmp /srv/weak-signals/.env && chmod 600 /srv/weak-signals/.env"
echo "код ($VERSION) и .env скопированы"

echo "--- 3/5 прогретые кэши источников ---"
ITEMS=()
for x in sources corpus series features llm_cache evidence_cache news.db classify_cache.json wiki_cache.json; do
  [ -e "$DATA/$x" ] && ITEMS+=("$DATA/$x")
done
# На macOS rsync — это openrsync: флага --info нет, используем --stats.
rsync -a --stats "${ITEMS[@]}" stand:/srv/ws-data/ | tail -4 && echo "кэши скопированы"

echo "--- 4/5 сборка и запуск контейнеров ---"
ssh stand "cd /srv/weak-signals && sudo $COMPOSE up -d --build 2>&1 | tail -25 && sudo $COMPOSE ps"

echo "--- 5/6 таймеры стенда (ночной прогрев, сторож здоровья) ---"
ssh stand 'sudo bash /srv/weak-signals/deploy/install-timers.sh' | tail -8

echo "--- 6/6 проверка ---"
# Наружу торчит только 80/443 (ports: !reset [] в прод-компоузе), поэтому
# проверяем через Caddy по домену, а не по localhost:8000 — так же, как жюри.
ssh stand 'for i in 1 2 3 4 5 6 7 8; do sleep 15; code=$(curl -s -o /tmp/h.json -w "%{http_code}" -m 20 https://signals.digital-projects.tech/api/health || echo 000); [ "$code" = 200 ] && break; echo "api ещё не готов ($i): $code"; done; python3 -c "
import json
d = json.load(open(\"/tmp/h.json\"))
print(\"health:\", d[\"status\"], \"версия\", d[\"версия\"], \"воркеров\", d[\"задания\"][\"воркеров\"], \"ключ LLM\", d[\"llm\"][\"ключ_есть\"])"; sudo ss -tlnp | grep -E ":80 |:443 " | head -3'
echo "=== $(date '+%H:%M:%S') DONE — можно включать VPN ==="
