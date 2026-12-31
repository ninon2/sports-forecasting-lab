"""Paris simples FICTIFS : sélection par valeur espérée et évaluation à mises fixes.

Aucun pari réel n'est exécuté ; aucun connecteur vers un opérateur n'existe dans ce dépôt.
Les cotes utilisées sont celles disponibles à l'horizon de prévision (pré-clôture).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.robustness import block_bootstrap_mean, week_blocks

OUT = ("H", "D", "A")


def odds_for_variant(preds: pd.DataFrame, o: str, variant: str, haircut: float) -> pd.Series:
    if variant == "avg":
        return preds[f"odds_pre_avg_{o}"]
    if variant == "avg_haircut":            # prix dégradé : glissement, limites, marge cachée
        return 1 + (preds[f"odds_pre_avg_{o}"] - 1) * (1 - haircut)
    if variant == "max":                    # meilleur prix du marché : borne optimiste, peu réaliste
        return preds[f"odds_pre_max_{o}"]
    raise ValueError(variant)


def select_singles(preds: pd.DataFrame, model: str, edge: float, min_odds: float, max_odds: float,
                   variant: str = "avg", haircut: float = 0.02) -> pd.DataFrame:
    avail = preds["mkt_status"] == "available"
    cands = []
    for o in OUT:
        odds = odds_for_variant(preds, o, variant, haircut)
        p = preds[f"p_{model}_{o}"]
        ev = p * odds - 1
        c = pd.DataFrame({"match_id": preds["match_id"], "kickoff_utc": preds["kickoff_utc"],
                          "league": preds["league"], "season": preds["season"], "outcome": o,
                          "p_model": p, "p_market": preds[f"p_market_open_{o}"], "odds": odds,
                          "close_odds": preds[f"odds_close_{o}"], "ev": ev,
                          "won": (preds["result"] == o).astype(int)})
        cands.append(c[avail & (ev > edge) & odds.between(min_odds, max_odds)])
    bets = pd.concat(cands)
    # Un seul pari par match : l'issue à la meilleure valeur espérée.
    bets = bets.sort_values("ev", ascending=False).drop_duplicates("match_id")
    bets["day"] = bets["kickoff_utc"].dt.tz_convert("Europe/London").dt.date
    return bets.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)


def max_drawdown(cum: np.ndarray, start: float = 0.0) -> float:
    path = np.concatenate([[start], cum])
    return float((np.maximum.accumulate(path) - path).max())


def longest_losing_streak(won: np.ndarray) -> int:
    best = cur = 0
    for w in won:
        cur = 0 if w else cur + 1
        best = max(best, cur)
    return best


def evaluate_flat(tickets: pd.DataFrame, stake: float = 1.0, n_boot: int = 2000) -> dict:
    """Rendement net de TOUTES les mises (les tickets perdants ne sont jamais masqués)."""
    if tickets.empty:
        return {"n_tickets": 0}
    profit = np.where(tickets["won"] == 1, stake * (tickets["odds"] - 1), -stake)
    roi_ci = block_bootstrap_mean(profit / stake, week_blocks(tickets), n_boot)
    cum = np.cumsum(profit)
    out = {
        "n_tickets": int(len(tickets)),
        "hit_rate": float(tickets["won"].mean()),
        "avg_odds": float(tickets["odds"].mean()),
        "expected_hit_rate_model": float(tickets["p_model"].mean()),
        "staked": float(stake * len(tickets)),
        "profit": float(profit.sum()),
        "roi": float(profit.sum() / (stake * len(tickets))),
        "roi_ci_low": roi_ci["ci_low"], "roi_ci_high": roi_ci["ci_high"],
        "roi_p_positive_bootstrap": roi_ci["p_positive"],
        "profit_volatility_per_ticket": float(np.std(profit)),
        "max_drawdown_units": max_drawdown(cum),
        "longest_losing_streak": longest_losing_streak(tickets["won"].to_numpy()),
    }
    if "close_odds" in tickets and tickets["close_odds"].notna().any():
        clv = np.log(tickets["odds"] / tickets["close_odds"])
        out["mean_clv_log"] = float(clv.mean())          # > 0 : prix obtenu meilleur que la clôture
        okc = clv.notna().to_numpy()
        ci = block_bootstrap_mean(clv.to_numpy()[okc], week_blocks(tickets[okc]), n_boot, 7)
        out["clv_ci_low"], out["clv_ci_high"] = ci["ci_low"], ci["ci_high"]
        out["share_beating_close"] = float((clv > 0).mean())
    return out
