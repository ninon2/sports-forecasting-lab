"""Évolution d'un capital FICTIF : mises fixes ou Kelly fractionnaire plafonné."""
from __future__ import annotations

import numpy as np
import pandas as pd


def kelly_fraction(p: np.ndarray, odds: np.ndarray, fraction: float, cap: float) -> np.ndarray:
    f = (p * odds - 1) / (odds - 1)
    return np.clip(f * fraction, 0.0, cap)


def simulate_arrays(day_bounds: list[tuple[int, int]], p: np.ndarray, odds: np.ndarray, won: np.ndarray,
                    initial: float, staking: str, flat_stake: float = 1.0, kelly_frac: float = 0.25,
                    kelly_cap: float = 0.02, ruin_threshold: float = 0.2) -> tuple[np.ndarray, bool]:
    """Les mises d'une journée sont calculées sur le capital du début de journée, puis réglées."""
    kf = kelly_fraction(p, odds, kelly_frac, kelly_cap)
    gain = np.where(won == 1, odds - 1, -1.0)
    bank, path, ruined = initial, [initial], False
    for s, e in day_bounds:
        if bank <= 0:
            path.append(bank)
            continue
        stakes = np.full(e - s, flat_stake) if staking == "flat" else kf[s:e] * bank
        stakes = np.minimum(stakes, bank / (e - s))
        bank += float((stakes * gain[s:e]).sum())
        path.append(bank)
        ruined |= bank < ruin_threshold * initial
    return np.array(path), ruined


def day_bounds_of(days: np.ndarray) -> list[tuple[int, int]]:
    """`days` doit être trié ; renvoie les intervalles [début, fin) de chaque journée."""
    change = np.flatnonzero(np.r_[True, days[1:] != days[:-1], True])
    return list(zip(change[:-1], change[1:]))


def run_bankroll(tickets: pd.DataFrame, initial: float, staking: str, **kw) -> dict:
    t = tickets.sort_values(["day", "kickoff_utc"]) if "kickoff_utc" in tickets else tickets.sort_values("day")
    path, ruined = simulate_arrays(day_bounds_of(t["day"].to_numpy()), t["p_model"].to_numpy(),
                                   t["odds"].to_numpy(), t["won"].to_numpy(), initial, staking, **kw)
    return summarize_path(path, ruined, initial, staking)


def summarize_path(path: np.ndarray, ruined: bool, initial: float, staking: str = "") -> dict:
    peak = np.maximum.accumulate(path)
    dd = np.where(peak > 0, (peak - path) / peak, 1.0)
    return {"staking": staking, "final_bankroll": float(path[-1]), "return_pct": float(path[-1] / initial - 1),
            "max_drawdown_pct": float(dd.max()), "ruined": bool(ruined), "n_days": int(len(path) - 1),
            "path": path.tolist()}
