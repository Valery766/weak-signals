#!/usr/bin/env bash
# Собрать архив прогретых кэшей источников («seed»), чтобы стенд и жюри
# получали ответ за секунды, а не за минуты холодного сбора с лимитами API.
# Что входит: ряды по годам и кэши источников, признаки, индекс аналитических
# отчётов, кэш ответов LLM и подтверждений, хранилище новостных лент.
# Запуск с Mac: tools/seed/make_seed.sh [каталог данных] [файл архива]
set -euo pipefail
DATA="${1:-${WS_DATA_DIR:-$HOME/weak-signals-data}}"
OUT="${2:-$PWD/weak-signals-seed-$(date +%Y%m%d).tar.gz}"
cd "$DATA"
ITEMS=()
for x in sources corpus series features llm_cache evidence_cache news.db classify_cache.json wiki_cache.json; do
  [ -e "$x" ] && ITEMS+=("$x")
done
tar -czf "$OUT" "${ITEMS[@]}"
ls -lh "$OUT"
echo "seed: ${ITEMS[*]}"
