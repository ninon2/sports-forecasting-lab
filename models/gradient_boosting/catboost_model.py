"""CatBoost multiclasse (meilleur modèle publié sur pi-ratings au Soccer Prediction Challenge).
Hyperparamètres fixés à l'avance ; aucune recherche."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models.base import ProbModel, normalize


class CatBoostModel(ProbModel):
    name = "catboost"

    def __init__(self, features: list[str], params: dict | None = None, seed: int = 42):
        self.features = list(features)
        self.params = dict(params or {})
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "CatBoostModel":
        from catboost import CatBoostClassifier
        self.clf_ = CatBoostClassifier(loss_function="MultiClass", random_seed=self.seed, verbose=False,
                                       thread_count=4, allow_writing_files=False, **self.params)
        self.clf_.fit(train[self.features].astype(float), train["y"].astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return normalize(self.clf_.predict_proba(df[self.features].astype(float)))

    def importances(self) -> dict[str, float]:
        imp = self.clf_.get_feature_importance()
        total = imp.sum() or 1.0
        return {f: float(v / total) for f, v in zip(self.features, imp)}
