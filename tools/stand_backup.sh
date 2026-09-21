#!/usr/bin/env bash
# Суточная резервная копия базы стенда.
#
#   tools/stand_backup.sh                (запускается таймером ws-backup.timer)
#   KEEP=7 DEST=/srv/ws-data/backups tools/stand_backup.sh
#
# Зачем. В таблице `jobs` живут ВСЕ ссылки на отчёты, которые жюри сохранит за
# две недели экспертизы: `GET /api/job/{id}` при промахе по памяти читает
# задание именно оттуда. Потеря тома `pgdata` превращает каждую такую ссылку в
# 404, и восстановить их нечем — копий не было вообще (ревизия 2, п. 8).
#
# Копия делается `pg_dump` внутри контейнера db и кладётся на хост, в тот же
# каталог `/srv/ws-data`, который команда и так копирует к себе. База маленькая
# (20 МБ, 19 строк заданий на 21.09.2026), сжатая копия — сотни килобайт,
# поэтому семь суток истории стоят копейки места.
#
# Восстановление:
#   gunzip -c /srv/ws-data/backups/ws-2026-09-21.sql.gz \
#     | docker compose exec -T db psql -U signals -d signals
set -uo pipefail

ROOT="${WS_ROOT:-/srv/weak-signals}"
DATA="${WS_DATA:-/srv/ws-data}"
DEST="${DEST:-$DATA/backups}"
LOG="${LOG:-$DATA/backup.log}"
KEEP="${KEEP:-7}"
DB_USER="${DB_USER:-signals}"
DB_NAME="${DB_NAME:-signals}"
MIN_FREE_MB="${MIN_FREE_MB:-1024}"
COMPOSE=(docker compose -f "$ROOT/docker-compose.yml" -f "$ROOT/deploy/docker-compose.prod.yml" --project-directory "$ROOT")

mkdir -p "$DEST"
chmod 700 "$DEST"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S %z') $*" >> "$LOG"; echo "$*"; }

# Размер файла без GNU-расширений stat: скрипт гоняется и в тестах на macOS.
size_of() { wc -c < "$1" 2>/dev/null | tr -d ' ' || echo 0; }

# Лог копий тоже не должен расти бесконечно.
if [ -f "$LOG" ] && [ "$(size_of "$LOG")" -gt 1000000 ]; then
  tail -n 2000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi

free_mb="$(df -Pm "$DEST" | awk 'NR==2 {print $4}')"
if [ -n "$free_mb" ] && [ "$free_mb" -lt "$MIN_FREE_MB" ]; then
  say "копия не сделана: на диске свободно ${free_mb} МБ, порог ${MIN_FREE_MB} МБ"
  exit 1
fi

stamp="$(date -u '+%Y-%m-%d')"
target="$DEST/ws-$stamp.sql.gz"
# Шаблон обязан кончаться на X: BSD mktemp подставляет только хвост.
tmp="$(mktemp "$DEST/.ws-$stamp.XXXXXX")" || { say "копия не сделана: mktemp не отработал"; exit 1; }

# Копия пишется во временный файл и переименовывается в конце: прерванный
# дамп не должен выглядеть как готовая копия.
if "${COMPOSE[@]}" exec -T db pg_dump -U "$DB_USER" -d "$DB_NAME" 2>>"$LOG" | gzip -9 > "$tmp"; then
  size="$(size_of "$tmp")"
  if [ "$size" -lt 512 ]; then
    say "копия не сделана: дамп подозрительно мал ($size байт) — смотреть $LOG"
    rm -f "$tmp"
    exit 1
  fi
  chmod 600 "$tmp"
  mv "$tmp" "$target"
  say "копия готова: $target ($((size / 1024)) КБ)"
else
  say "копия не сделана: pg_dump вернул ошибку — смотреть $LOG"
  rm -f "$tmp"
  exit 1
fi

# Ротация: держим KEEP последних копий, остальное удаляем. Без mapfile —
# на macOS системный bash третьей версии, а скрипт проверяется автотестом.
removed=0
while IFS= read -r old; do
  [ -n "$old" ] || continue
  rm -f "$old" && removed=$((removed + 1))
done <<EOF
$(ls -1t "$DEST"/ws-*.sql.gz 2>/dev/null | tail -n +"$((KEEP + 1))")
EOF
if [ "$removed" -gt 0 ]; then
  say "удалено старых копий: $removed (храним $KEEP)"
fi
exit 0
