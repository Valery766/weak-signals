#!/usr/bin/env bash
# Установка таймеров стенда на ВМ: ночной прогрев кэшей и сторож здоровья.
# Запускать на самой ВМ из каталога кода:
#
#   ssh stand 'sudo bash /srv/weak-signals/deploy/install-timers.sh'
#
# Идемпотентно: повторный запуск обновляет файлы и перечитывает systemd.
# Снять: sudo bash deploy/install-timers.sh --remove
set -euo pipefail

ROOT="${WS_ROOT:-/srv/weak-signals}"
DATA="${WS_DATA:-/srv/ws-data}"
UNITS=(ws-warmup.service ws-warmup.timer ws-watchdog.service ws-watchdog.timer
       ws-budget.service ws-budget.timer)

if [ "${1:-}" = "--remove" ]; then
  systemctl disable --now ws-warmup.timer ws-watchdog.timer ws-budget.timer 2>/dev/null || true
  for unit in "${UNITS[@]}"; do rm -f "/etc/systemd/system/$unit"; done
  systemctl daemon-reload
  echo "таймеры сняты"
  exit 0
fi

test -f "$ROOT/tools/stand_warmup.py" || { echo "нет $ROOT/tools/stand_warmup.py — сначала выкладка кода (deploy/deploy.sh)"; exit 1; }
mkdir -p "$DATA"
chmod +x "$ROOT/tools/stand_watchdog.sh"

for unit in "${UNITS[@]}"; do
  install -m 0644 "$ROOT/deploy/$unit" "/etc/systemd/system/$unit"
done
systemctl daemon-reload
systemctl enable --now ws-warmup.timer ws-watchdog.timer ws-budget.timer
systemctl list-timers --all 'ws-*' --no-pager
echo
echo "лог прогрева: $DATA/warmup.log, сводка: $DATA/warmup-last.json"
echo "лог сторожа:  $DATA/watchdog.log"
echo "лог бюджетов: $DATA/budget.log, сводка: $DATA/budget-last.json"
echo "разовый прогрев прямо сейчас: systemctl start ws-warmup.service (смотреть journalctl -u ws-warmup -f)"
