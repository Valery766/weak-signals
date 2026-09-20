#!/usr/bin/env bash
# Сторож стенда: раз в пять минут проверяет /api/health и чинит то, что можно
# починить перезапуском. Нужен потому, что docker compose сам не перезапускает
# контейнер, помеченный unhealthy: без сторожа стенд может простоять
# неработающим до следующего визита команды, а экспертиза идёт две недели.
#
#   tools/stand_watchdog.sh              (запускается таймером ws-watchdog.timer)
#   URL=... COOLDOWN_S=3600 tools/stand_watchdog.sh
#
# Логика: три неудачные проверки подряд → перезапуск контейнера api; если и
# после этого не отвечает — подъём всего стека (docker compose up -d). Между
# починками выдерживается пауза COOLDOWN_S, чтобы сторож не крутил перезапуски
# по кругу, пока причина снаружи (например, кончился грант на ВМ).
set -uo pipefail

URL="${URL:-https://signals.digital-projects.tech/api/health}"
ROOT="${WS_ROOT:-/srv/weak-signals}"
DATA="${WS_DATA:-/srv/ws-data}"
LOG="${LOG:-$DATA/watchdog.log}"
STATE="${STATE:-$DATA/watchdog.state}"
FAILS_BEFORE_FIX="${FAILS_BEFORE_FIX:-3}"
COOLDOWN_S="${COOLDOWN_S:-3600}"
COMPOSE=(docker compose -f "$ROOT/docker-compose.yml" -f "$ROOT/deploy/docker-compose.prod.yml" --project-directory "$ROOT")

mkdir -p "$DATA"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S %z') $*" >> "$LOG"; echo "$*"; }

# Лог не должен съесть диск за две недели.
if [ -f "$LOG" ] && [ "$(stat -c%s "$LOG" 2>/dev/null || echo 0)" -gt 2000000 ]; then
  tail -n 3000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi

fails=0; last_fix=0; last_ok=0; last_beat=0
if [ -f "$STATE" ]; then
  # shellcheck disable=SC1090
  . "$STATE"
fi
save_state() { printf 'fails=%s\nlast_fix=%s\nlast_ok=%s\nlast_beat=%s\n' "$1" "$2" "$3" "$4" > "$STATE"; }

now="$(date +%s)"
code="$(curl -s -o /tmp/ws-watchdog.json -w '%{http_code}' --max-time 25 "$URL" || echo 000)"
status="$(grep -o '"status":"[a-z]*"' /tmp/ws-watchdog.json 2>/dev/null | head -1 | cut -d'"' -f4)"

if [ "$code" = "200" ]; then
  if [ "$fails" -gt 0 ]; then
    say "стенд отвечает снова (после $fails неудачных проверок)"
    last_beat="$now"
  elif [ $((now - last_beat)) -ge "${BEAT_S:-21600}" ]; then
    # Отметка «сторож жив» раз в шесть часов: пустой лог не должен означать
    # «проверки не было» — по нему команда судит, что стенд смотрели.
    say "стенд отвечает 200, статус '${status:-нет}'"
    last_beat="$now"
  fi
  save_state 0 "$last_fix" "$now" "$last_beat"
  exit 0
fi

fails=$((fails + 1))
say "проверка не прошла ($fails подряд): HTTP $code, статус '${status:-нет}'"

if [ "$fails" -lt "$FAILS_BEFORE_FIX" ]; then
  save_state "$fails" "$last_fix" "$last_ok" "$last_beat"
  exit 1
fi
if [ $((now - last_fix)) -lt "$COOLDOWN_S" ]; then
  say "починка отложена: предыдущая была $(( (now - last_fix) / 60 )) мин назад, пауза ${COOLDOWN_S} с"
  save_state "$fails" "$last_fix" "$last_ok" "$last_beat"
  exit 1
fi

if [ "$fails" -ge $((FAILS_BEFORE_FIX * 2)) ]; then
  say "поднимаю весь стек: docker compose up -d"
  "${COMPOSE[@]}" up -d >> "$LOG" 2>&1
else
  say "перезапускаю контейнер api"
  "${COMPOSE[@]}" restart api >> "$LOG" 2>&1
fi

sleep 45
code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 25 "$URL" || echo 000)"
if [ "$code" = "200" ]; then
  say "после починки стенд отвечает 200"
  save_state 0 "$now" "$now" "$now"
  exit 0
fi
say "после починки стенд всё ещё отдаёт $code — нужен человек"
save_state "$fails" "$now" "$last_ok" "$now"
exit 1
