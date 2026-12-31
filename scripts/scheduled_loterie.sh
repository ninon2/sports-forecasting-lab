#!/usr/bin/env bash
# Archives FDJ et rapports loteries, EuroMillions et Keno, chaque jour. Journal : reports/loterie/loterie.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/loterie
{
  scripts/wait_network.sh www.sto.api.fdj.fr || exit 1
  rc=0
  for m in loterie euromillions keno; do /usr/bin/python3 -u -m "agents.$m" || rc=1; done
  exit $rc
} >> reports/loterie/loterie.log 2>&1
