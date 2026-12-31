#!/usr/bin/env bash
# Met à jour les prévisions puis ouvre le tableau de bord (http://localhost:8517).
cd "$(dirname "$0")"
scripts/scheduled_live.sh predict || echo "Mise à jour impossible (voir reports/live/scheduled.log) : affichage des dernières prévisions."
exec python3 -m streamlit run dashboard/app.py --server.address localhost --server.port 8517
