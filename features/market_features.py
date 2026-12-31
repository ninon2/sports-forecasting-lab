"""Probabilités implicites des cotes, avec contrôle de disponibilité à l'horizon de prévision."""
from __future__ import annotations

import numpy as np
import pandas as pd


def implied_probabilities(odds: np.ndarray) -> np.ndarray:
    """Normalisation proportionnelle (retire la marge de l'opérateur). NaN si une cote manque."""
    odds = np.asarray(odds, dtype=float)
    inv = 1.0 / odds
    return inv / inv.sum(axis=1, keepdims=True)


def overround(odds: np.ndarray) -> np.ndarray:
    return (1.0 / np.asarray(odds, dtype=float)).sum(axis=1)


def market_columns(silver: pd.DataFrame, prediction_time: pd.Series) -> pd.DataFrame:
    """Colonnes de marché utilisables (pré-clôture) et colonnes de *benchmark* (clôture).

    Les cotes de clôture sont publiées au coup d'envoi, donc APRÈS l'horizon : elles ne servent
    jamais de variable, uniquement de référence d'évaluation (préfixe `bench_`).
    """
    out = pd.DataFrame(index=silver.index)
    pre = silver[[f"odds_pre_avg_{o}" for o in "HDA"]].to_numpy()
    available = (silver["odds_pre_published_at"] <= prediction_time) & (silver["odds_pre_status"] != "missing")
    p = implied_probabilities(pre)
    p[~available.to_numpy()] = np.nan
    for i, o in enumerate("HDA"):
        out[f"mkt_p_{o}"] = p[:, i]
    out["mkt_overround"] = np.where(available, overround(pre), np.nan)
    out["mkt_status"] = np.where(available, "available",
                                 np.where(silver["odds_pre_status"] == "missing", "missing",
                                          "published_after_horizon"))
    close = implied_probabilities(silver[[f"odds_close_{o}" for o in "HDA"]].to_numpy())
    for i, o in enumerate("HDA"):
        out[f"bench_close_p_{o}"] = close[:, i]
    ou = silver[["odds_pre_avg_over25", "odds_pre_avg_under25"]].to_numpy()
    out["mkt_p_over25"] = np.where(available, implied_probabilities(ou)[:, 0], np.nan)
    return out
