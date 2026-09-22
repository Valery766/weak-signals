#!/usr/bin/env bash
# Сторож стенда: раз в пять минут проверяет /api/ready и чинит то, что можно
# починить перезапуском. Нужен потому, что docker compose сам не перезапускает
# контейнер, помеченный unhealthy: без сторожа стенд может простоять
# неработающим до следующего визита команды, а экспертиза идёт две недели.
#
#   tools/stand_watchdog.sh              (запускается таймером ws-watchdog.timer)
#   URL=... COOLDOWN_S=3600 tools/stand_watchdog.sh
#
# Лестница починки (ревизия 2, п. 4). Раньше она умела только `restart api`, а
# на последней ступени делала `up -d`, который на уже запущенных контейнерах с
# неизменной конфигурацией не делает ничего. Значит, при зависшем nginx в
# контейнере web сторож две недели перезапускал бы не тот контейнер:
#
#   3 неудачи подряд  → перезапуск того, что само себя считает больным
#                       (docker compose ps, поля State и Health), а если больных
#                       не видно — api и web, как ближайших к жюри;
#   6 неудач подряд   → перезапуск всей пятёрки: api web caddy db worker;
#   9 неудач подряд   → up -d --force-recreate (пересоздание контейнеров).
#
# Между починками выдерживается пауза COOLDOWN_S, чтобы сторож не крутил
# перезапуски по кругу, пока причина снаружи (например, кончился грант на ВМ).
set -uo pipefail

# Проверяем готовность, а не здоровье. /api/health отдаёт 503 при ЛЮБОЙ
# деградации — например, когда у стенда нет ключа Yandex AI Studio, — и на
# этот код сторож реагировал перезапуском контейнеров: три подряд моргнувших
# проверки базы означали рестарт, возможно посреди запроса жюри. /api/ready
# отвечает 200, пока процесс жив, воркеры целы и база на связи; настоящее
# падение (контейнер не отвечает вовсе) он так же не пройдёт. Богатая картина
# со всеми деградациями по-прежнему в /api/health и в разделе «страж».
URL="${URL:-https://signals.digital-projects.tech/api/ready}"
ROOT="${WS_ROOT:-/srv/weak-signals}"
DATA="${WS_DATA:-/srv/ws-data}"
LOG="${LOG:-$DATA/watchdog.log}"
# Состояние сторожа лежит ВНЕ каталога, который смонтирован в контейнеры на
# запись. Раньше это был $DATA/watchdog.state, и сторож исполнял его как
# shell-код (`. "$STATE"`) от root каждые пять минут: любая запись
# произвольного файла из контейнера превращалась в выполнение кода на хосте
# (ревизия 2, п. 6). Теперь файл недосягаем для контейнеров, а читается он
# разбором, а не исполнением.
STATE="${STATE:-/run/ws-watchdog/state}"
FAILS_BEFORE_FIX="${FAILS_BEFORE_FIX:-3}"
COOLDOWN_S="${COOLDOWN_S:-3600}"
SERVICES="${SERVICES:-api web caddy db worker}"
COMPOSE=(docker compose -f "$ROOT/docker-compose.yml" -f "$ROOT/deploy/docker-compose.prod.yml" --project-directory "$ROOT")

mkdir -p "$DATA" "$(dirname "$STATE")"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S %z') $*" >> "$LOG"; echo "$*"; }

# Лог не должен съесть диск за две недели.
if [ -f "$LOG" ] && [ "$(stat -c%s "$LOG" 2>/dev/null || echo 0)" -gt 2000000 ]; then
  tail -n 3000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi

# Разбор состояния вместо исполнения: берём только известные ключи и только
# целые числа. Всё остальное — ноль.
read_state() {
  local key="$1" value=""
  [ -f "$STATE" ] || { echo 0; return; }
  value="$(grep -m1 -E "^${key}=[0-9]+$" "$STATE" 2>/dev/null | cut -d= -f2)"
  echo "${value:-0}"
}
fails="$(read_state fails)"
last_fix="$(read_state last_fix)"
last_ok="$(read_state last_ok)"
last_beat="$(read_state last_beat)"
save_state() {
  local tmp
  tmp="$(mktemp "${STATE}.XXXXXX")" || return 0
  printf 'fails=%s\nlast_fix=%s\nlast_ok=%s\nlast_beat=%s\n' "$1" "$2" "$3" "$4" > "$tmp"
  chmod 600 "$tmp" && mv "$tmp" "$STATE"
}

# Тело ответа кладём во временный файл со случайным именем: предсказуемый
# /tmp/ws-watchdog.json в общем каталоге мог быть кем угодно подменён.
BODY="$(mktemp -t ws-watchdog.XXXXXX)"
trap 'rm -f "$BODY"' EXIT

now="$(date +%s)"
code="$(curl -s -o "$BODY" -w '%{http_code}' --max-time 25 "$URL" || echo 000)"
status="$(grep -o '"status":"[a-z]*"' "$BODY" 2>/dev/null | head -1 | cut -d'"' -f4)"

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

# Кто именно болен: контейнер не запущен или его healthcheck говорит unhealthy.
# Без этого сторож чинил api даже тогда, когда завис web или caddy.
sick_services() {
  "${COMPOSE[@]}" ps --format '{{.Service}} {{.State}} {{.Health}}' 2>/dev/null \
    | awk '$2 != "running" || $3 == "unhealthy" { print $1 }' \
    | tr '\n' ' '
}

if [ "$fails" -ge $((FAILS_BEFORE_FIX * 3)) ]; then
  say "пересоздаю контейнеры: docker compose up -d --force-recreate"
  "${COMPOSE[@]}" up -d --force-recreate >> "$LOG" 2>&1
elif [ "$fails" -ge $((FAILS_BEFORE_FIX * 2)) ]; then
  say "перезапускаю весь стек: $SERVICES, затем up -d"
  # shellcheck disable=SC2086
  "${COMPOSE[@]}" restart $SERVICES >> "$LOG" 2>&1
  "${COMPOSE[@]}" up -d >> "$LOG" 2>&1
else
  sick="$(sick_services)"
  if [ -n "${sick// /}" ]; then
    say "перезапускаю больные контейнеры: $sick"
    # shellcheck disable=SC2086
    "${COMPOSE[@]}" restart $sick >> "$LOG" 2>&1
  else
    say "все контейнеры выглядят здоровыми, но стенд не отвечает — перезапускаю api и web"
    "${COMPOSE[@]}" restart api web >> "$LOG" 2>&1
  fi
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
