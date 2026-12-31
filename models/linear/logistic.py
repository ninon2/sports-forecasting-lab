"""Régression logistique multinomiale régularisée sur un jeu de variables restreint."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models.base import ProbModel, normalize


class LogisticModel(ProbModel):
    name = "logreg"

    def __init__(self, features: list[str], C: float = 0.5):
        self.features, self.C = list(features), C

    def fit(self, train: pd.DataFrame) -> "LogisticModel":
        self.pipe_ = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                   LogisticRegression(C=self.C, max_iter=2000))
        self.pipe_.fit(train[self.features].to_numpy(dtype=float), train["y"].astype(int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return normalize(self.pipe_.predict_proba(df[self.features].to_numpy(dtype=float)))

    def explain(self, df: pd.DataFrame, top: int = 3) -> list[str]:
        """Contributions au logit « domicile vs extérieur » (coef_H - coef_A) x valeur standardisée."""
        imp, sc, lr = self.pipe_.steps[0][1], self.pipe_.steps[1][1], self.pipe_.steps[2][1]
        z = sc.transform(imp.transform(df[self.features].to_numpy(dtype=float)))
        contrib = z * (lr.coef_[0] - lr.coef_[2])
        out = []
        for row in contrib:
            order = np.argsort(-np.abs(row))[:top]
            out.append(json.dumps({self.features[j]: round(float(row[j]), 3) for j in order}))
        return out

    def importances(self) -> dict[str, float]:
        lr = self.pipe_.steps[2][1]
        return {f: float(abs(lr.coef_[0][i] - lr.coef_[2][i])) for i, f in enumerate(self.features)}
