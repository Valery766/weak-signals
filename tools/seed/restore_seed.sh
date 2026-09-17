#!/usr/bin/env bash
# Развернуть seed-архив в том данных docker compose (wsdata) или в каталог хоста.
#   tools/seed/restore_seed.sh weak-signals-seed-20260917.tar.gz            # в том wsdata
#   tools/seed/restore_seed.sh weak-signals-seed-20260917.tar.gz /srv/ws-data # в каталог
# После этого первый запрос идёт по тёплому кэшу (около минуты вместо 4–5).
set -euo pipefail
ARCHIVE="${1:?укажите архив}"
TARGET="${2:-}"
if [ -n "$TARGET" ]; then
  mkdir -p "$TARGET" && tar -xzf "$ARCHIVE" -C "$TARGET" && echo "распаковано в $TARGET"
else
  VOLUME="$(docker volume ls -q | grep -m1 'wsdata' || true)"
  [ -n "$VOLUME" ] || { echo "том wsdata не найден: сначала docker compose up -d"; exit 1; }
  docker run --rm -v "$VOLUME":/data -v "$(cd "$(dirname "$ARCHIVE")" && pwd)":/seed:ro alpine \
    sh -c "cd /data && tar -xzf /seed/$(basename "$ARCHIVE") && ls /data"
  echo "распаковано в том $VOLUME"
fi
