#!/usr/bin/env bash
# jeux à gratter : règlements et tickets en vente. Journal : reports/grattage/grattage.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/grattage
{ scripts/wait_network.sh www.fdj.fr && /usr/bin/python3 -u -m agents.grattage; } >> reports/grattage/grattage.log 2>&1
