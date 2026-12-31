#!/usr/bin/env bash
# Installe et active les tâches planifiées (systemd utilisateur) avec le chemin réel du projet.
#   scripts/install_timers.sh            # installe dans ~/.config/systemd/user et active les timers
#   DEST=/tmp/essai scripts/install_timers.sh --no-enable   # génère seulement les fichiers
set -euo pipefail
cd "$(dirname "$0")/.."
project="$(pwd -P)"
dest="${DEST:-$HOME/.config/systemd/user}"
mkdir -p "$dest"
for f in scripts/systemd/*.service scripts/systemd/*.timer; do
  sed "s#@PROJECT_DIR@#${project}#g" "$f" > "$dest/$(basename "$f")"
done
[ "${1:-}" = "--no-enable" ] && { echo "Fichiers générés dans $dest"; exit 0; }
systemctl --user daemon-reload
for t in scripts/systemd/*.timer; do systemctl --user enable --now "$(basename "$t")"; done
systemctl --user list-timers 'sports-ai-lab*' --no-pager
