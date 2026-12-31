"""Filtre « consensus des modèles » : parier seulement quand TOUS les modèles voient de la valeur.

Hypothèse testée (P1 bis, levier « filtre de désaccord ») : l'avantage, s'il existe, se cache dans les
matchs où les modèles indépendants du marché sont unanimes contre lui et peu en désaccord entre eux.

Protocole anti-surapprentissage :
1. DÉVELOPPEMENT : grille de seuils évaluée sur les saisons <= `dev_last_season` du run de référence ;
   la meilleure combinaison (ROI, avec au moins `min_dev_bets` paris) est figée.
2. TEST UNIQUE : la règle figée est appliquée une seule fois aux saisons suivantes du run de référence
   ET à un run indépendant (autres championnats). Décision : p-value sous l'hypothèse nulle
   (gain avec probabilité 1/cote), ≥ 300 paris, Bonferroni sur le nombre de jeux de test.

    python -m evaluation.consensus_filter --dev-run <run_ref> --extra-run <run_independant>
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import ROOT
from simulation.monte_carlo import null_roi_pvalue

BASE_MODELS = ["elo_logit", "dixon_coles", "logreg", "lgbm"]
OUT = "HDA"
EDGES = [0.0, 0.03, 0.06, 0.10, 0.15]
DISAGREEMENT_Q = [1.0, 0.5, 0.25]
ODDS_MAX = [3.0, 5.0, 100.0]


def tickets(df: pd.DataFrame, edge: float, dis_max: float, odds_max: float) -> pd.DataFrame:
    """Un ticket par (match, issue) retenue ; au plus une issue par match (la plus grande valeur)."""
    rows = []
    models = [m for m in BASE_MODELS if f"p_{m}_H" in df.columns]
    for o in OUT:
        odds = df[f"odds_pre_avg_{o}"].to_numpy(float)
        ev_ens = df[f"p_ensemble_cal_{o}"].to_numpy(float) * odds - 1
        unanimous = np.all([df[f"p_{m}_{o}"].to_numpy(float) * odds - 1 > 0 for m in models], axis=0)
        keep = unanimous & (ev_ens > edge) & (df["uncertainty_disagreement"].to_numpy(float) <= dis_max) \
            & (odds <= odds_max) & np.isfinite(odds)
        sub = df.loc[keep, ["match_id", "kickoff_utc", "league", "season", "y"]].copy()
        sub["outcome"], sub["odds"], sub["ev"] = o, odds[keep], ev_ens[keep]
        sub["odds_close"] = df.loc[keep, f"odds_close_{o}"].to_numpy(float)
        sub["won"] = (sub["y"] == OUT.index(o)).astype(int)
        rows.append(sub)
    t = pd.concat(rows).sort_values("ev", ascending=False).drop_duplicates("match_id")
    return t.sort_values("kickoff_utc")


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n_bets": 0}
    roi = float(np.where(t["won"] == 1, t["odds"] - 1, -1).mean())
    clv = (t["odds"] / t["odds_close"] - 1).replace([np.inf, -np.inf], np.nan).dropna()
    return {"n_bets": int(len(t)), "roi": roi, "hit_rate": float(t["won"].mean()),
            "mean_odds": float(t["odds"].mean()), "clv_mean": float(clv.mean()) if len(clv) else None,
            "clv_share_positive": float((clv > 0).mean()) if len(clv) else None}


def load(run: str) -> pd.DataFrame:
    p = Path(run)
    p = p if p.exists() else ROOT / "reports" / "runs" / run
    d = pd.read_parquet(p / "predictions.parquet")
    d = d[d["mkt_status"] == "available"].copy()
    q = d["uncertainty_disagreement"]
    d.attrs["run"] = p.name
    return d[np.isfinite(q)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-run", required=True)
    ap.add_argument("--extra-run", action="append", default=[])
    ap.add_argument("--dev-last-season", default="2324")
    ap.add_argument("--min-dev-bets", type=int, default=300)
    a = ap.parse_args(argv)

    ref = load(a.dev_run)
    dev = ref[ref["season"].astype(str) <= a.dev_last_season]
    qs = {q: float(dev["uncertainty_disagreement"].quantile(q)) for q in DISAGREEMENT_Q}

    grid = []
    for edge, q, om in itertools.product(EDGES, DISAGREEMENT_Q, ODDS_MAX):
        s = summary(tickets(dev, edge, qs[q], om))
        grid.append({"edge": edge, "disagreement_quantile": q, "odds_max": om, **s})
    grid = pd.DataFrame(grid)
    eligible = grid[grid["n_bets"] >= a.min_dev_bets]
    best = eligible.sort_values("roi", ascending=False).iloc[0]
    rule = {"edge": float(best["edge"]), "disagreement_max": qs[float(best["disagreement_quantile"])],
            "disagreement_quantile": float(best["disagreement_quantile"]), "odds_max": float(best["odds_max"])}

    tests = {f"{ref.attrs['run']} saisons > {a.dev_last_season}": ref[ref["season"].astype(str) > a.dev_last_season]}
    for r in a.extra_run:
        d = load(r)
        tests[f"{d.attrs['run']} (toutes saisons)"] = d
    alpha = 0.05 / len(tests)
    results = {}
    for name, d in tests.items():
        t = tickets(d, rule["edge"], rule["disagreement_max"], rule["odds_max"])
        s = summary(t)
        if len(t):
            s.update(null_roi_pvalue(t[["odds", "won"]]))
        s["significant"] = bool(len(t) >= 300 and s.get("p_value", 1) < alpha)
        results[name] = s

    out = {"rule_frozen_on_dev": rule, "dev_best": best.to_dict(), "alpha_bonferroni": alpha,
           "tests": results, "n_grid": int(len(grid)),
           "verdict": "avantage candidat" if any(r["significant"] for r in results.values())
           else "aucun avantage démontré"}
    dest = ROOT / "reports" / "consensus_filter"
    dest.mkdir(parents=True, exist_ok=True)
    grid.to_csv(dest / "dev_grid.csv", index=False)
    (dest / "result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print(grid.sort_values("roi", ascending=False).head(10).to_string(index=False))
    print(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
