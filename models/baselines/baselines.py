"""Références minimales : fréquences historiques et probabilités implicites du marché."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models.base import ProbModel, normalize


class FrequencyModel(ProbModel):
    """Fréquences H/D/A par championnat sur les 3 dernières saisons d'entraînement."""
    name = "freq"

    def fit(self, train: pd.DataFrame) -> "FrequencyModel":
        recent = train[train["season"].isin(sorted(train["season"].unique())[-3:])]
        self.global_ = normalize(np.bincount(recent["y"].astype(int), minlength=3)[None, :])[0]
        self.by_league_ = {lg: normalize(np.bincount(g["y"].astype(int), minlength=3)[None, :])[0]
                           for lg, g in recent.groupby("league")}
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.vstack([self.by_league_.get(lg, self.global_) for lg in df["league"]])


class MarketModel(ProbModel):
    """Probabilités implicites des cotes pré-clôture disponibles à l'horizon (NaN sinon)."""
    name = "market_open"

    def fit(self, train: pd.DataFrame) -> "MarketModel":
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return df[["mkt_p_H", "mkt_p_D", "mkt_p_A"]].to_numpy(dtype=float)
