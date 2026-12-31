"""Traduction de l'écart Elo en probabilités H/D/A par régression multinomiale."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from models.base import ProbModel, normalize


class EloLogitModel(ProbModel):
    name = "elo_logit"

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        d = df["elo_diff"].to_numpy(dtype=float) / 100.0
        return np.column_stack([d, np.abs(d)])   # |d| capte la baisse des nuls quand l'écart grandit

    def fit(self, train: pd.DataFrame) -> "EloLogitModel":
        self.clf_ = LogisticRegression(C=10.0, max_iter=1000).fit(self._x(train), train["y"].astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return normalize(self.clf_.predict_proba(self._x(df)))
