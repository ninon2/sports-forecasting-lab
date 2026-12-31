"""Paris combinés FICTIFS.

Dépendances : deux sélections d'un même match ne sont pas indépendantes (ex. « victoire
domicile » et « plus de 2,5 buts »). Ce moteur INTERDIT donc les combinés intra-match et
n'associe que des matchs distincts ; la probabilité du ticket est alors le produit des
probabilités, hypothèse d'indépendance qui reste une approximation (même journée, même
championnat) et qui est signalée dans le rapport.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def build_multiples(singles: pd.DataFrame, legs: int = 2, max_per_day: int = 4) -> pd.DataFrame:
    tickets = []
    for day, g in singles.groupby("day"):
        top = g.sort_values("ev", ascending=False).head(max_per_day)
        for combo in combinations(top.index, legs):
            sel = top.loc[list(combo)]
            if sel["match_id"].nunique() < legs:
                raise AssertionError("Combiné intra-match interdit (sélections dépendantes)")
            p_model = float(np.prod(sel["p_model"]))
            odds = float(np.prod(sel["odds"]))
            tickets.append({
                "ticket_id": "|".join(sel["match_id"]), "day": day, "kickoff_utc": sel["kickoff_utc"].max(),
                "legs": legs, "p_model": p_model, "p_market": float(np.prod(sel["p_market"])),
                "odds": odds, "close_odds": float(np.prod(sel["close_odds"])),
                "ev": p_model * odds - 1, "won": int(sel["won"].all()),
                "same_league_legs": int(sel["league"].nunique() < legs),
                "independence_assumption": "distinct_matches_product",
            })
    return pd.DataFrame(tickets)
