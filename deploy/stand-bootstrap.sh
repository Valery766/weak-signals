#!/usr/bin/env bash
# Первичная настройка стенда на чистой Ubuntu 24.04 (Yandex Cloud): Docker из
# репозиториев Ubuntu, каталоги данных, файрвол. Запуск: sudo bash stand-bootstrap.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q docker.io docker-compose-v2 rsync git ufw
systemctl enable --now docker
usermod -aG docker ubuntu || true
mkdir -p /srv/ws-data /srv/weak-signals
chown -R ubuntu:ubuntu /srv/ws-data /srv/weak-signals
# Файрвол: только SSH и веб.
ufw allow OpenSSH >/dev/null
ufw allow 80/tcp >/dev/null
ufw allow 443/tcp >/dev/null
ufw --force enable >/dev/null
# Лёгкая защита от исчерпания памяти на 4 ГБ: swap 2 ГБ.
if ! swapon --show | grep -q swapfile; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
docker --version && docker compose version
echo "bootstrap done"
