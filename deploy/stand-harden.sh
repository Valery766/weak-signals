#!/usr/bin/env bash
# Разовая настройка ВМ стенда перед экспертизой. Запускать на самой ВМ:
#
#   ssh stand 'sudo bash /srv/weak-signals/deploy/stand-harden.sh'
#
# Идемпотентно: повторный запуск ничего не ломает. Снять: --remove.
#
# Что делает и почему (ревизия 2, п. 7 и 9):
#
# 1. Запрещает unattended-upgrades трогать docker. `docker.io` и `containerd`
#    живут в архиве noble-security, то есть попадают под автообновление по
#    безопасности. Обновление демона docker перезапускает ВСЕ контейнеры —
#    посреди запроса жюри это 502 в браузере и потерянное задание. Две недели
#    без нас цена такого обновления выше, чем цена отложенной заплатки: ВМ
#    наружу отдаёт только 22/443/80, docker-демон в интернет не смотрит.
#    После экспертизы снять: sudo bash deploy/stand-harden.sh --remove
#
# 2. Возвращает `.env` режим 600. На ВМ он оказывался 664 (ключи OpenAlex,
#    Yandex и GitHub читал любой пользователь машины) — причину чинит
#    deploy/deploy.sh, но уже выложенный файл надо поправить отдельно.
set -uo pipefail

ENV_FILE="${ENV_FILE:-/srv/weak-signals/.env}"
BLACKLIST=/etc/apt/apt.conf.d/52-ws-docker-blacklist
PACKAGES=(docker.io docker-compose-v2 docker-ce docker-ce-cli containerd containerd.io runc)

if [ "${1:-}" = "--remove" ]; then
  rm -f "$BLACKLIST"
  for pkg in "${PACKAGES[@]}"; do apt-mark unhold "$pkg" >/dev/null 2>&1 || true; done
  echo "запрет на обновление docker снят; обязательно обновите пакеты вручную"
  exit 0
fi

# --- 1. docker не обновляется сам ------------------------------------------
cat > "$BLACKLIST" <<'EOF'
// Слабые сигналы: на время экспертизы 30.09–14.10.2026 автообновление не
// трогает docker и containerd — их обновление перезапускает все контейнеры
// стенда, то есть роняет запрос жюри (ревизия 2, п. 9).
// Снять: sudo bash /srv/weak-signals/deploy/stand-harden.sh --remove
Unattended-Upgrade::Package-Blacklist {
    "docker.io";
    "docker-compose-v2";
    "docker-ce";
    "docker-ce-cli";
    "containerd";
    "containerd.io";
    "runc";
};
EOF
chmod 644 "$BLACKLIST"

held=()
for pkg in "${PACKAGES[@]}"; do
  if dpkg -s "$pkg" >/dev/null 2>&1; then
    apt-mark hold "$pkg" >/dev/null 2>&1 && held+=("$pkg")
  fi
done
echo "автообновление docker запрещено: $BLACKLIST"
echo "  apt-mark hold: ${held[*]:-(установленных пакетов docker не найдено)}"

# Проверка, что apt действительно прочитал запрет.
if command -v apt-config >/dev/null 2>&1; then
  echo "  список в рантайме: $(apt-config dump 'Unattended-Upgrade::Package-Blacklist' \
    | sed 's/Unattended-Upgrade::Package-Blacklist:: //' | tr -d '"' | tr '\n' ' ')"
fi

# --- 2. секреты не читает вся машина ---------------------------------------
if [ -f "$ENV_FILE" ]; then
  chmod 600 "$ENV_FILE"
  chown "$(stat -c '%U:%G' "$(dirname "$ENV_FILE")")" "$ENV_FILE" 2>/dev/null || true
  echo "права на $ENV_FILE: $(stat -c '%a %U:%G' "$ENV_FILE")"
else
  echo "внимание: $ENV_FILE не найден — стенд без него отдаёт 503"
fi

# --- 3. что осталось человеку ----------------------------------------------
if [ -e /var/run/reboot-required ]; then
  echo
  echo "ВНИМАНИЕ: висит требование перезагрузки (обновлено ядро)."
  echo "  Перезагрузить НАДО до 30.09, а не во время экспертизы:"
  echo "  sudo reboot   — после неё проверить: curl -s https://signals.digital-projects.tech/api/health"
fi
