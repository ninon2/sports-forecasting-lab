#!/usr/bin/env bash
# Récupération quotidienne des compositions API-Football. Journal : reports/live/backfill.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/live
{ scripts/wait_network.sh v3.football.api-sports.io && /usr/bin/python3 -u scripts/backfill_api_football.py; } \
  >> reports/live/backfill.log 2>&1
