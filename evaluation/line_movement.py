"""Le modèle anticipe-t-il le mouvement des cotes entre le relevé pré-clôture et la clôture ?

Critère plus robuste que le rendement simulé : la cote de clôture concentre l'information
arrivée entre-temps. Si le désaccord du modèle avec le prix d'ouverture annonce la direction
dans laquelle le marché va bouger, le modèle contient une information que le marché n'avait
pas encore intégrée.

Trois mesures, toutes hors échantillon, avec IC par bootstrap de semaines :
  1. Pente β : mouvement (p_close - p_open) régressé sans constante sur le signal (p_model - p_open).
     β = part du désaccord du modèle que le marché « rattrape ». β > 0 significatif = anticipation.
  2. Taux de bonne direction : quand |signal domicile| > seuil, le marché bouge-t-il dans le sens du modèle ?
  3. Gain prédictif : un mélange log-linéaire ouverture + modèle (poids appris sur les blocs
     antérieurs uniquement) prédit-il mieux la distribution de clôture que l'ouverture seule ?
     Mesuré par l'entropie croisée vers p_close (= KL, à constante près). Négatif = mieux.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from evaluation.robustness import block_bootstrap_mean, week_blocks
from models.ensembles.ensemble import apply_market_blend

OUT = ("H", "D", "A")


def _p(df: pd.DataFrame, m: str) -> np.ndarray:
    return df[[f"p_{m}_{o}" for o in OUT]].to_numpy(dtype=float)


def _cross_entropy(target: np.ndarray, q: np.ndarray) -> np.ndarray:
    return -(target * np.log(np.clip(q, 1e-12, None))).sum(axis=1)


def _ratio_bootstrap(num: np.ndarray, den: np.ndarray, blocks: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(blocks, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sn[draws].sum(axis=1) / sd[draws].sum(axis=1)
    return {"mean": float(num.sum() / den.sum()), "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)), "n": int(len(num)), "n_blocks": int(len(uniq))}


def _walk_forward_weights(p_open, p_model, p_close, block_index, min_history: int) -> tuple[np.ndarray, list]:
    """Poids du modèle dans le mélange, ajusté pour chaque bloc sur les blocs antérieurs seulement."""
    w_row = np.zeros(len(block_index))
    log = []
    for b in np.unique(block_index):
        hist, cur = block_index < b, block_index == b
        w = 0.0
        if hist.sum() >= min_history:
            res = minimize_scalar(
                lambda x: _cross_entropy(p_close[hist], apply_market_blend(p_open[hist], p_model[hist], x)).mean(),
                bounds=(0.0, 1.0), method="bounded")
            w = float(res.x)
        w_row[cur] = w
        log.append({"block_index": int(b), "model_weight": w, "n_history": int(hist.sum())})
    return w_row, log


def analyze(rep: pd.DataFrame, models: list[str], n_boot: int, min_history: int, signal_threshold: float = 0.02,
            seed: int = 0) -> tuple[dict, pd.DataFrame]:
    ok = ~(np.isnan(_p(rep, "market_open")).any(axis=1) | np.isnan(_p(rep, "market_close")).any(axis=1))
    df = rep[ok].sort_values(["kickoff_utc", "match_id"])
    p_open, p_close = _p(df, "market_open"), _p(df, "market_close")
    move = p_close - p_open
    blocks = week_blocks(df)
    bidx = df["block_index"].to_numpy()
    results, detail = {}, []
    for k, m in enumerate(models):
        pm = _p(df, m)
        if np.isnan(pm).any():
            continue
        sig = pm - p_open
        beta = _ratio_bootstrap((sig * move).sum(axis=1), (sig ** 2).sum(axis=1), blocks, n_boot, seed + k)
        strong = np.abs(sig[:, 0]) > signal_threshold
        same = (np.sign(move[strong, 0]) == np.sign(sig[strong, 0])).astype(float)
        moved = move[strong, 0] != 0
        hit = block_bootstrap_mean(same[moved], blocks[strong][moved], n_boot, seed + 10 + k) if moved.any() else {}
        w_row, _ = _walk_forward_weights(p_open, pm, p_close, bidx, min_history)
        blend = _blend_rows(p_open, pm, w_row)
        dce = _cross_entropy(p_close, blend) - _cross_entropy(p_close, p_open)
        gain = block_bootstrap_mean(dce, blocks, n_boot, seed + 20 + k)
        results[m] = {
            "n_matches": int(len(df)),
            "mean_abs_signal_home": float(np.abs(sig[:, 0]).mean()),
            "mean_abs_move_home": float(np.abs(move[:, 0]).mean()),
            "beta": beta,
            "direction_hit_rate": {**hit, "threshold": signal_threshold, "n_strong_signals": int(strong.sum())},
            "delta_cross_entropy_to_close": gain,
            "mean_model_weight": float(w_row.mean()),
            "anticipates_market": bool(beta["ci_low"] > 0 and gain["ci_high"] < 0),
        }
        # Détail par tranche de signal (pour le dashboard) : mouvement moyen selon l'ampleur du désaccord.
        bins = pd.cut(sig[:, 0], [-1, -0.08, -0.04, -0.02, 0.02, 0.04, 0.08, 1])
        g = pd.DataFrame({"bin": bins.astype(str), "signal": sig[:, 0], "move": move[:, 0]}) \
            .groupby("bin", observed=True).agg(n=("move", "size"), mean_signal=("signal", "mean"),
                                               mean_move=("move", "mean")).reset_index()
        detail.append(g.assign(model=m))
    return results, pd.concat(detail) if detail else pd.DataFrame()


def _blend_rows(p_open: np.ndarray, p_model: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mélange log-linéaire avec un poids propre à chaque ligne (poids du bloc)."""
    lp = (1 - w[:, None]) * np.log(np.clip(p_open, 1e-12, None)) + w[:, None] * np.log(np.clip(p_model, 1e-12, None))
    q = np.exp(lp)
    return q / q.sum(axis=1, keepdims=True)
