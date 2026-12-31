"""Robustesse : bootstrap par blocs temporels, ventilations par saison/championnat, stress tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.probability_metrics import prob_matrix, row_logloss, row_rps, summarize


def block_bootstrap_mean(values: np.ndarray, blocks: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """IC à 95 % d'une moyenne en rééchantillonnant des blocs entiers (ex. semaines) : respecte la
    dépendance entre matchs d'une même journée/période."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"mean": float(values.mean()), "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)), "p_positive": float((boot > 0).mean()),
            "n": int(len(values)), "n_blocks": int(len(uniq))}


def week_blocks(df: pd.DataFrame) -> np.ndarray:
    return (df["kickoff_utc"].dt.tz_localize(None).dt.to_period("W").astype(str)).to_numpy()


def paired_comparison(df: pd.DataFrame, model: str, reference: str, n_boot: int, seed: int = 0) -> dict:
    """Différence de log loss et de RPS (modèle - référence) sur les matchs communs. Négatif = mieux."""
    pm, pr = prob_matrix(df, model), prob_matrix(df, reference)
    ok = ~(np.isnan(pm).any(axis=1) | np.isnan(pr).any(axis=1))
    d, y = df[ok], df.loc[ok, "y"].to_numpy().astype(int)
    dll = row_logloss(pm[ok], y) - row_logloss(pr[ok], y)
    drps = row_rps(pm[ok], y) - row_rps(pr[ok], y)
    blocks = week_blocks(d)
    return {"model": model, "reference": reference,
            "delta_log_loss": block_bootstrap_mean(dll, blocks, n_boot, seed),
            "delta_rps": block_bootstrap_mean(drps, blocks, n_boot, seed + 1)}


def breakdown(df: pd.DataFrame, models: list[str], by: str, bins: int = 10) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        y = g["y"].to_numpy().astype(int)
        for m in models:
            p = prob_matrix(g, m)
            ok = ~np.isnan(p).any(axis=1)
            if ok.sum() == 0:
                continue
            s = summarize(p[ok], y[ok], bins)
            rows.append({by: key, "model": m, **s})
    return pd.DataFrame(rows)


def with_missing_features(feats: list[str], frac: float, seed: int = 0):
    """Transformation de test : efface aléatoirement une fraction des valeurs de variables."""
    def transform(test: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        out = test.copy()
        mask = rng.random((len(out), len(feats))) < frac
        vals = out[feats].to_numpy(dtype=float)
        vals[mask] = np.nan
        out[feats] = vals
        return out
    return transform


def leave_league_out(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Filtre d'entraînement : exclut les championnats présents dans le bloc de test (transfert)."""
    return train[~train["league"].isin(test["league"].unique())]
