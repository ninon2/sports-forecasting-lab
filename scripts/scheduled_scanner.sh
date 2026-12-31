#!/usr/bin/env bash
# Tâche planifiée du détecteur d'écarts (suivi fictif, aucune mise) : tick toutes les 10 min,
# rapport une fois par jour. Journal : reports/scanner/scanner.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/scanner
CMD="${1:-tick}"
flock -n /tmp/sports-ai-lab-scanner.lock /usr/bin/python3 -u -m agents.odds_scanner "$CMD" >> reports/scanner/scanner.log 2>&1
