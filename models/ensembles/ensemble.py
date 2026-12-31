"""Ensembles probabilistes : moyenne pondérée (pool linéaire) et mélange log-linéaire avec le marché."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from models.base import normalize


def _logloss(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))


def fit_linear_pool(stack: np.ndarray, y: np.ndarray) -> np.ndarray:
    """stack : (n_modèles, n, 3). Poids sur le simplexe minimisant la log loss."""
    k = stack.shape[0]

    def loss(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        return _logloss(np.tensordot(w, stack, axes=1), y)

    res = minimize(loss, np.zeros(k), method="Nelder-Mead", options={"maxiter": 400 * k, "xatol": 1e-4})
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def apply_linear_pool(stack: np.ndarray, w: np.ndarray) -> np.ndarray:
    return normalize(np.tensordot(w, stack, axes=1))


def fit_market_blend(p_model: np.ndarray, p_market: np.ndarray, y: np.ndarray) -> float:
    """Poids w du marché dans p ∝ p_model^(1-w) · p_market^w (lignes où le marché est disponible)."""
    ok = ~np.isnan(p_market).any(axis=1)
    if ok.sum() < 50:
        return 0.0
    res = minimize_scalar(lambda w: _logloss(apply_market_blend(p_model[ok], p_market[ok], w), y[ok]),
                          bounds=(0.0, 1.0), method="bounded")
    return float(res.x)


def apply_market_blend(p_model: np.ndarray, p_market: np.ndarray, w: float) -> np.ndarray:
    out = p_model.copy()
    ok = ~np.isnan(p_market).any(axis=1)
    lp = (1 - w) * np.log(np.clip(p_model[ok], 1e-12, None)) + w * np.log(np.clip(p_market[ok], 1e-12, None))
    out[ok] = np.exp(lp)
    return normalize(out)
