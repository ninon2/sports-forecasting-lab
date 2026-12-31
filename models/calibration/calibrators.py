"""Calibration multiclasse : température, isotone (un-contre-tous + renormalisation), sélection auto.

Les calibrateurs sont toujours ajustés sur des prévisions *hors échantillon* de blocs antérieurs.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from models.base import normalize


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))


class Identity:
    name = "none"

    def fit(self, p, y):
        return self

    def transform(self, p):
        return normalize(p)


class Temperature:
    name = "temperature"

    def fit(self, p, y):
        logp = np.log(np.clip(p, 1e-12, None))
        res = minimize_scalar(lambda t: _logloss(normalize(np.exp(logp / t)), y), bounds=(0.5, 3.0),
                              method="bounded")
        self.T_ = float(res.x)
        return self

    def transform(self, p):
        return normalize(np.exp(np.log(np.clip(p, 1e-12, None)) / self.T_))


class Isotonic:
    name = "isotonic"

    def fit(self, p, y):
        self.iso_ = [IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip")
                     .fit(p[:, k], (y == k).astype(float)) for k in range(p.shape[1])]
        return self

    def transform(self, p):
        return normalize(np.column_stack([iso.predict(p[:, k]) for k, iso in enumerate(self.iso_)]))


METHODS = {"none": Identity, "temperature": Temperature, "isotonic": Isotonic}


def fit_calibrator(p: np.ndarray, y: np.ndarray, method: str = "auto", holdout: float = 0.3):
    """`p`, `y` doivent être triés chronologiquement. En mode auto, la méthode est choisie sur la
    partie la plus récente de l'historique (ajustement sur la partie ancienne), puis réajustée sur tout."""
    if method != "auto":
        return METHODS[method]().fit(p, y)
    cut = int(len(y) * (1 - holdout))
    scores = {}
    for name, cls in METHODS.items():
        cal = cls().fit(p[:cut], y[:cut])
        scores[name] = _logloss(cal.transform(p[cut:]), y[cut:])
    best = min(scores, key=scores.get)
    cal = METHODS[best]().fit(p, y)
    cal.selection_scores_ = scores
    return cal
