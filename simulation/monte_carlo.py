"""Monte-Carlo du capital FICTIF.

1. Bootstrap historique : rééchantillonnage de journées réellement observées.
2. Sensibilité aux hypothèses : on tire les issues des MÊMES paris selon différentes
   « vérités » (probabilités du modèle, du marché, ou mélange). Si le marché a raison, la
   stratégie perd en espérance : c'est le scénario de référence à garder en tête.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulation.bankroll import day_bounds_of, simulate_arrays


def _summ(finals, dds, ruins, initial: float) -> dict:
    finals, dds, ruins = map(np.asarray, (finals, dds, ruins))
    return {"final_p05": float(np.quantile(finals, 0.05)), "final_median": float(np.median(finals)),
            "final_p95": float(np.quantile(finals, 0.95)), "prob_loss": float((finals < initial).mean()),
            "prob_ruin": float(ruins.mean()), "max_drawdown_median": float(np.median(dds)),
            "max_drawdown_p95": float(np.quantile(dds, 0.95))}


def _dd(path: np.ndarray) -> float:
    peak = np.maximum.accumulate(path)
    return float(np.where(peak > 0, (peak - path) / peak, 1.0).max())


def _sorted(tickets: pd.DataFrame) -> pd.DataFrame:
    return tickets.sort_values(["day", "kickoff_utc"]).reset_index(drop=True)


def null_roi_pvalue(tickets: pd.DataFrame, n_sims: int = 10000, seed: int = 0) -> dict:
    """Test sous l'hypothèse nulle « aucun avantage » : chaque ticket gagne avec probabilité 1/cote
    (ROI espéré nul). p-value = part des simulations dont le ROI à mises fixes >= ROI observé."""
    odds = tickets["odds"].to_numpy(dtype=float)
    won = tickets["won"].to_numpy()
    observed = float(np.where(won == 1, odds - 1, -1).mean())
    rng = np.random.default_rng(seed)
    sims = np.where(rng.random((n_sims, len(odds))) < 1 / odds, odds - 1, -1.0).mean(axis=1)
    return {"observed_roi": observed, "p_value": float((np.sum(sims >= observed) + 1) / (n_sims + 1)),
            "n_bets": int(len(odds)), "n_sims": n_sims}


def bootstrap_days(tickets: pd.DataFrame, n_paths: int, seed: int, initial: float, staking: str, **kw) -> dict:
    t = _sorted(tickets)
    p, odds, won = t["p_model"].to_numpy(), t["odds"].to_numpy(), t["won"].to_numpy()
    bounds = day_bounds_of(t["day"].to_numpy())
    rng = np.random.default_rng(seed)
    finals, dds, ruins = [], [], []
    for _ in range(n_paths):
        pick = rng.integers(0, len(bounds), size=len(bounds))
        idx = np.concatenate([np.arange(*bounds[i]) for i in pick])
        lens = np.array([bounds[i][1] - bounds[i][0] for i in pick])
        ends = np.cumsum(lens)
        nb = list(zip(ends - lens, ends))
        path, ruined = simulate_arrays(nb, p[idx], odds[idx], won[idx], initial, staking, **kw)
        finals.append(path[-1]); dds.append(_dd(path)); ruins.append(ruined)
    return _summ(finals, dds, ruins, initial)


def assumption_sensitivity(tickets: pd.DataFrame, n_paths: int, seed: int, initial: float, staking: str,
                           **kw) -> dict:
    t = _sorted(tickets)
    bounds = day_bounds_of(t["day"].to_numpy())
    odds, pm, pk = t["odds"].to_numpy(), t["p_model"].to_numpy(), t["p_market"].to_numpy()
    scenarios = {"model_is_true": pm, "market_is_true": pk, "half_model_half_market": 0.5 * (pm + pk)}
    rng = np.random.default_rng(seed)
    out = {}
    for name, p_true in scenarios.items():
        if np.isnan(p_true).any():
            continue
        finals, dds, ruins = [], [], []
        for _ in range(n_paths):
            won = (rng.random(len(p_true)) < p_true).astype(int)
            path, ruined = simulate_arrays(bounds, pm, odds, won, initial, staking, **kw)
            finals.append(path[-1]); dds.append(_dd(path)); ruins.append(ruined)
        out[name] = {"expected_roi_flat": float((p_true * odds - 1).mean()), **_summ(finals, dds, ruins, initial)}
    return out
