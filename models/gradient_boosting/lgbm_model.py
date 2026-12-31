"""LightGBM multiclasse, hyperparamètres fixés à l'avance (pas de recherche massive)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from models.base import ProbModel, normalize


class LGBMModel(ProbModel):
    name = "lgbm"

    def __init__(self, features: list[str], params: dict | None = None, seed: int = 42):
        self.features = list(features)
        self.params = dict(params or {})
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "LGBMModel":
        self.clf_ = LGBMClassifier(objective="multiclass", subsample_freq=1, random_state=self.seed,
                                   verbose=-1, n_jobs=4, **self.params)
        self.clf_.fit(train[self.features].astype(float), train["y"].astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return normalize(self.clf_.predict_proba(df[self.features].astype(float)))

    def importances(self) -> dict[str, float]:
        gain = self.clf_.booster_.feature_importance(importance_type="gain")
        total = gain.sum() or 1.0
        return {f: float(g / total) for f, g in zip(self.features, gain)}
