"""Sonde API-Football : l'historique des compositions et des blessures est-il disponible et horodaté ?

Usage (clé gratuite créée sur le tableau de bord api-football, jamais écrite dans le dépôt) :
    python scripts/probe_api_football.py [--seasons 2019 2021 2023 2025]
La clé est lue dans APISPORTS_KEY, sinon dans $SPORTS_AI_LAB_SECRETS/apisports.key ou ~/.config/sports-ai-lab/apisports.key (hors dépôt).

Consomme environ 4 requêtes par saison testée + 1 (le plan gratuit en autorise 100 par jour).
Écrit un résumé dans reports/probe_api_football.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://v3.football.api-sports.io"
LEAGUES = {"Premier League": 39, "Championship": 40}
TIME_WORDS = ("time", "date", "update", "publish", "timestamp", "created")


def get(path: str, key: str, **params) -> dict:
    url = f"{BASE}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"x-apisports-key": key})
    with urllib.request.urlopen(req, timeout=30) as r:
        body = json.load(r)
    time.sleep(6.5)  # reste sous ~10 requêtes/minute
    return body


def time_fields(obj, prefix="") -> set[str]:
    """Liste les champs dont le nom évoque un horodatage, n'importe où dans la réponse."""
    found = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            if any(w in k.lower() for w in TIME_WORDS):
                found.add(p)
            found |= time_fields(v, p)
    elif isinstance(obj, list) and obj:
        found |= time_fields(obj[0], prefix + "[]")
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", default=[2019, 2021, 2023, 2025])
    ap.add_argument("--league", type=int, default=LEAGUES["Premier League"])
    args = ap.parse_args()
    key = os.environ.get("APISPORTS_KEY")
    base = os.environ.get("SPORTS_AI_LAB_SECRETS")
    key_file = (Path(base) if base else Path.home() / ".config" / "sports-ai-lab") / "apisports.key"
    if not key and key_file.exists():
        key = key_file.read_text().strip()
    if not key:
        print(f"Clé absente : la mettre dans {key_file} (chmod 600) ou dans APISPORTS_KEY.", file=sys.stderr)
        return 2

    out: dict = {"league": args.league, "seasons": {}}
    status = get("status", key)
    out["plan"] = status.get("response", {}).get("subscription")
    out["requests"] = status.get("response", {}).get("requests")
    print("Plan :", out["plan"], "| requêtes :", out["requests"])

    for season in args.seasons:
        s: dict = {}
        lg = get("leagues", key, id=args.league, season=season)
        s["errors"] = lg.get("errors")
        seasons = (lg.get("response") or [{}])[0].get("seasons", [])
        s["coverage"] = seasons[0].get("coverage") if seasons else None

        fx = get("fixtures", key, league=args.league, season=season, status="FT")
        fixtures = fx.get("response") or []
        s["n_fixtures"] = len(fixtures)
        if fx.get("errors"):
            s["fixtures_errors"] = fx["errors"]
        if fixtures:
            f = fixtures[len(fixtures) // 2]
            fid = f["fixture"]["id"]
            s["sample_fixture"] = {"id": fid, "date": f["fixture"]["date"],
                                   "match": f'{f["teams"]["home"]["name"]} - {f["teams"]["away"]["name"]}'}
            lu = get("fixtures/lineups", key, fixture=fid)
            lr = lu.get("response") or []
            s["lineups"] = {"teams": len(lr),
                            "starters": [len(t.get("startXI") or []) for t in lr],
                            "time_fields": sorted(time_fields(lr)),
                            "errors": lu.get("errors")}
            inj = get("injuries", key, fixture=fid)
            ir = inj.get("response") or []
            s["injuries"] = {"n": len(ir),
                             "types": sorted({(i.get("player") or {}).get("type") for i in ir} - {None}),
                             "time_fields": sorted(time_fields(ir)),
                             "errors": inj.get("errors")}
        out["seasons"][season] = s
        print(f"\n== Saison {season} ==")
        print(json.dumps(s, ensure_ascii=False, indent=1))

    dest = Path(__file__).resolve().parents[1] / "reports" / "probe_api_football.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\nRésumé écrit :", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
