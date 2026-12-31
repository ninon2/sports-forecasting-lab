"""Interface commune des modèles probabilistes 1X2 (colonnes : H, D, A)."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def normalize(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, None)
    return p / p.sum(axis=1, keepdims=True)


class ProbModel:
    name: str = "base"
    version: str = "1"

    def fit(self, train: pd.DataFrame) -> "ProbModel":
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def explain(self, df: pd.DataFrame) -> list[str] | None:
        """Explication par match (facultatif)."""
        return None

    def importances(self) -> dict[str, float] | None:
        return None
