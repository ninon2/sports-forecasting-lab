"""Récupération progressive des compositions historiques API-Football (plan gratuit : 100 requêtes/jour).

- Données brutes immuables : data/raw/api_football/<ligue>/<saison>/fixtures.json et lineups/<fixture>.json
- Reprise automatique : un fichier déjà présent n'est jamais redemandé.
- Garde-fou : s'arrête quand le quota du jour atteint `--max-used` (laisse une marge).
- Les blessures NE sont PAS récupérées : le test du 14/11/2026 montre que l'historique a été corrigé
  après coup (aucun joueur « incertain » ne figure jamais dans la composition) → fuite temporelle.

    python scripts/backfill_api_football.py            # lancé chaque jour par le timer systemd
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_api_football import get  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.config import secret_file  # noqa: E402

RAW = ROOT / "data" / "raw" / "api_football"
KEY_FILE = secret_file("apisports.key")
# Football-Data -> API-Football (plan gratuit : saisons 2022 à 2024 seulement)
LEAGUES = {"E0": 39, "E1": 40}
SEASONS = [2022, 2023, 2024]


class QuotaReached(Exception):
    pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-used", type=int, default=95)
    a = ap.parse_args(argv)
    key = KEY_FILE.read_text().strip()
    used = get("status", key)["response"]["requests"]["current"]
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def call(path, **params):
        nonlocal used
        if used >= a.max_used:
            raise QuotaReached
        used += 1
        body = get(path, key, **params)
        if body.get("errors"):
            raise RuntimeError(f"{path} {params}: {body['errors']}")
        return body

    done = todo = 0
    try:
        for code, lid in LEAGUES.items():
            for season in SEASONS:
                d = RAW / code / str(season)
                fx_file = d / "fixtures.json"
                if not fx_file.exists():
                    body = call("fixtures", league=lid, season=season, status="FT")
                    d.mkdir(parents=True, exist_ok=True)
                    fx_file.write_text(json.dumps({"ingested_at": stamp, **body}))
                fixtures = json.loads(fx_file.read_text())["response"]
                (d / "lineups").mkdir(exist_ok=True)
                for f in fixtures:
                    fid = f["fixture"]["id"]
                    out = d / "lineups" / f"{fid}.json"
                    if out.exists():
                        done += 1
                        continue
                    todo += 1
                    body = call("fixtures/lineups", fixture=fid)
                    out.write_text(json.dumps({"ingested_at": stamp, **body}))
                    done += 1
                    todo -= 1
    except QuotaReached:
        pass
    total = sum(len(json.loads(p.read_text())["response"]) for p in RAW.glob("*/*/fixtures.json"))
    n = len(list(RAW.glob("*/*/lineups/*.json")))
    print(f"[{stamp}] compositions : {n}/{total} (requêtes du jour utilisées : {used})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
