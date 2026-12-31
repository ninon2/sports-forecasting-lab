"""Stratégie « cote de référence » : parier chez un bookmaker grand public quand il paie plus que la
probabilité juste estimée sur le bookmaker le plus efficient (Pinnacle, marge retirée).

Idée documentée (Kaunitz, Zhong & Kreiner 2017, « Beating the bookies with their own numbers ») :
on n'essaie pas de prévoir mieux que le marché ; on exploite les écarts ENTRE bookmakers.

Protocole (identique à evaluation/consensus_filter.py) :
- cotes au relevé pré-clôture de Football-Data (même instant pour tous les bookmakers) ;
- probabilité juste = cotes Pinnacle pré-clôture, marge retirée (normalisation proportionnelle) ;
- grille de seuils choisie sur les saisons <= dev_last_season, puis UN test sur les saisons suivantes ;
- décision : p-value sous l'hypothèse nulle « le ticket gagne avec probabilité 1/cote » ET sous
  l'hypothèse « Pinnacle a raison » ; CLV mesurée contre la clôture Pinnacle (PSC*).

    python -m evaluation.sharp_value
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import ROOT
from ingestion.historical_loader import read_raw_csv
from simulation.monte_carlo import null_roi_pvalue

OUT = "HDA"
BOOKS = {"B365": "Bet365", "BW": "Bwin", "WH": "William Hill"}
THRESHOLDS = [0.0, 0.02, 0.04, 0.06, 0.08]
ODDS_MAX = [3.0, 6.0, 100.0]
VARIANTS = ["one_book", "best_of_3"]


def load_raw(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(raw_dir.glob("*/*.csv")):
        d = read_raw_csv(f)
        need = {"PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA", "FTR"}
        if not need <= set(d.columns):
            continue
        d["season"] = f.parent.name
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[d["FTR"].isin(list(OUT)) & d["Div"].notna()].copy()
    d["y"] = d["FTR"].map({o: i for i, o in enumerate(OUT)})
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce", format="mixed")
    d["match_id"] = d["Div"].astype(str) + "_" + d["Date"].astype(str) + "_" + d["HomeTeam"].astype(str)
    d = d.drop_duplicates("match_id")
    ps = d[[f"PS{o}" for o in OUT]].apply(pd.to_numeric, errors="coerce").to_numpy()
    inv = 1 / ps
    fair = inv / inv.sum(axis=1, keepdims=True)
    for i, o in enumerate(OUT):
        d[f"fair_{o}"] = fair[:, i]
    return d[np.isfinite(fair).all(axis=1)]


def tickets(d: pd.DataFrame, variant: str, threshold: float, odds_max: float, book: str = "B365") -> pd.DataFrame:
    rows = []
    for i, o in enumerate(OUT):
        if variant == "best_of_3":
            odds = d[[f"{b}{o}" for b in BOOKS]].apply(pd.to_numeric, errors="coerce").max(axis=1).to_numpy()
        else:
            odds = pd.to_numeric(d[f"{book}{o}"], errors="coerce").to_numpy()
        p = d[f"fair_{o}"].to_numpy()
        ev = p * odds - 1
        keep = np.isfinite(ev) & (ev > threshold) & (odds <= odds_max)
        s = d.loc[keep, ["match_id", "date", "Div", "season", "y"]].copy()
        s["outcome"], s["odds"], s["p_fair"], s["ev"] = o, odds[keep], p[keep], ev[keep]
        s["odds_close_ps"] = pd.to_numeric(d.loc[keep, f"PSC{o}"], errors="coerce").to_numpy()
        s["won"] = (s["y"] == i).astype(int)
        rows.append(s)
    t = pd.concat(rows).sort_values("ev", ascending=False).drop_duplicates("match_id")
    return t.sort_values("date")


def fair_null_pvalue(t: pd.DataFrame, n_sims: int = 10000, seed: int = 1) -> float:
    """Hypothèse nulle plus stricte : chaque ticket gagne avec la probabilité Pinnacle (marge retirée)."""
    odds, p = t["odds"].to_numpy(float), t["p_fair"].to_numpy(float)
    obs = np.where(t["won"] == 1, odds - 1, -1).mean()
    rng = np.random.default_rng(seed)
    sims = np.where(rng.random((n_sims, len(odds))) < p, odds - 1, -1.0).mean(axis=1)
    # p-value unilatérale : le ROI observé dépasse-t-il ce qu'implique Pinnacle ?
    return float((np.sum(sims >= obs) + 1) / (n_sims + 1))


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n_bets": 0}
    pnl = np.where(t["won"] == 1, t["odds"] - 1, -1)
    clv = (t["odds"] / t["odds_close_ps"] - 1).replace([np.inf, -np.inf], np.nan).dropna()
    return {"n_bets": int(len(t)), "roi": float(pnl.mean()), "expected_roi_if_pinnacle_right": float(t["ev"].mean()),
            "hit_rate": float(t["won"].mean()), "mean_odds": float(t["odds"].mean()),
            "clv_vs_pinnacle_close": float(clv.mean()) if len(clv) else None,
            "clv_share_positive": float((clv > 0).mean()) if len(clv) else None,
            "bets_per_season": float(len(t) / t["season"].nunique())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "football_data"))
    ap.add_argument("--dev-last-season", default="2324")
    ap.add_argument("--min-dev-bets", type=int, default=300)
    a = ap.parse_args(argv)
    d = load_raw(Path(a.raw))
    dev, test = d[d["season"] <= a.dev_last_season], d[d["season"] > a.dev_last_season]

    grid = []
    for variant, thr, om in itertools.product(VARIANTS, THRESHOLDS, ODDS_MAX):
        grid.append({"variant": variant, "threshold": thr, "odds_max": om, **summary(tickets(dev, variant, thr, om))})
    grid = pd.DataFrame(grid)
    best = grid[grid["n_bets"] >= a.min_dev_bets].sort_values("roi", ascending=False).iloc[0]
    rule = {"variant": best["variant"], "threshold": float(best["threshold"]), "odds_max": float(best["odds_max"])}

    t = tickets(test, rule["variant"], rule["threshold"], rule["odds_max"])
    res = summary(t)
    if len(t):
        res.update(null_roi_pvalue(t[["odds", "won"]]))
        res["p_value_vs_pinnacle_fair"] = fair_null_pvalue(t)
    res["by_league"] = {k: summary(g) for k, g in t.groupby("Div")} if len(t) else {}
    res["by_season"] = {k: summary(g) for k, g in t.groupby("season")} if len(t) else {}
    res["significant"] = bool(len(t) >= 300 and res.get("p_value", 1) < 0.05)
    out = {"n_matches": int(len(d)), "leagues": sorted(d["Div"].unique().tolist()),
           "seasons": sorted(d["season"].unique().tolist()), "rule_frozen_on_dev": rule,
           "dev_best": best.to_dict(), "test": res,
           "verdict": "avantage candidat" if res["significant"] else "aucun avantage démontré"}
    dest = ROOT / "reports" / "sharp_value"
    dest.mkdir(parents=True, exist_ok=True)
    grid.to_csv(dest / "dev_grid.csv", index=False)
    t.to_csv(dest / "test_tickets.csv", index=False)
    (dest / "result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print(grid.sort_values("roi", ascending=False).head(12).to_string(index=False))
    print(json.dumps({k: v for k, v in out.items()}, indent=1, ensure_ascii=False, default=float)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
