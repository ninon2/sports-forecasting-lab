#!/usr/bin/env bash
# Loto Foot : grilles, conseils et suivi. Journal : reports/lotofoot/lotofoot.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/lotofoot
{ scripts/wait_network.sh www.pointdevente.parionssport.fdj.fr && /usr/bin/python3 -u -m agents.lotofoot; } >> reports/lotofoot/lotofoot.log 2>&1
