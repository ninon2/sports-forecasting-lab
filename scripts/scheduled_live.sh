#!/usr/bin/env bash
# Tâche planifiée : prévision des matchs à venir (predict) ou notation des prévisions passées (score).
# Usage : scripts/scheduled_live.sh predict|score
# Journal : reports/live/scheduled.log — aucune mise réelle n'est jamais engagée.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/live
LOG=reports/live/scheduled.log
CMD="${1:?predict ou score}"
{
  echo "=== $(date -Is) — $CMD"
  # flock : empêche deux exécutions simultanées (ex. rattrapage après une veille)
  scripts/wait_network.sh www.football-data.co.uk &&
    flock -w 600 /tmp/sports-ai-lab-live.lock /usr/bin/python3 -u -m agents.live "$CMD" --config configs/live.yaml
  code=$?
  if [ "$code" -eq 0 ] && [ "$CMD" = predict ]; then /usr/bin/python3 -m agents.picks; code=$?; fi
  echo "=== fin (code $code) $(date -Is)"
  exit "$code"          # systemd doit voir l'échec pour réessayer
} >> "$LOG" 2>&1
