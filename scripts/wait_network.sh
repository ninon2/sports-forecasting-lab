#!/usr/bin/env bash
# Attend le réseau (au démarrage de la machine, le DNS n'est pas encore prêt) : 5 minutes au plus.
# Usage : scripts/wait_network.sh <hôte>
for _ in $(seq 30); do
  getent hosts "${1:?hôte}" >/dev/null && exit 0
  sleep 10
done
echo "réseau indisponible : $1 introuvable"
exit 1
