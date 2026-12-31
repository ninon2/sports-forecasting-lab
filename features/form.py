"""Forme récente par équipe (fenêtres glissantes), alimentée uniquement par des résultats publiés."""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

STATS = ("gf", "ga", "sotf", "sota", "pts", "xgf", "xga")


class FormState:
    def __init__(self, windows: list[int], venue_window: int, rest_cap_days: int):
        self.windows = sorted(windows)
        self.venue_window = venue_window
        self.rest_cap = rest_cap_days
        maxlen = max(self.windows + [venue_window])
        self.history: dict[tuple, deque] = defaultdict(lambda: deque(maxlen=maxlen))
        self.venue_history: dict[tuple, deque] = defaultdict(lambda: deque(maxlen=venue_window))
        self.n_total: dict[tuple, int] = defaultdict(int)
        self.n_season: dict[tuple, int] = defaultdict(int)
        self.last_kickoff: dict[tuple, pd.Timestamp] = {}

    @staticmethod
    def _mean(records, key, n):
        vals = [r[key] for r in list(records)[-n:]]
        vals = [v for v in vals if v is not None and not np.isnan(v)]
        return float(np.mean(vals)) if vals else np.nan

    def features(self, league: str, team: str, venue: str, season: str, kickoff: pd.Timestamp,
                 prefix: str) -> dict:
        key = (league, team)
        hist = self.history[key]
        out = {}
        for n in self.windows:
            for stat in ("gf", "ga", "sotf", "sota", "pts"):
                out[f"{prefix}_{stat}{n}"] = self._mean(hist, stat, n)
            out[f"{prefix}_gd{n}"] = out[f"{prefix}_gf{n}"] - out[f"{prefix}_ga{n}"]
            out[f"{prefix}_sotd{n}"] = out[f"{prefix}_sotf{n}"] - out[f"{prefix}_sota{n}"]
        vh = self.venue_history[(league, team, venue)]
        out[f"{prefix}_venue_gf"] = self._mean(vh, "gf", self.venue_window)
        out[f"{prefix}_venue_ga"] = self._mean(vh, "ga", self.venue_window)
        out[f"{prefix}_venue_gd"] = out[f"{prefix}_venue_gf"] - out[f"{prefix}_venue_ga"]
        last = self.last_kickoff.get(key)
        rest = (kickoff - last).total_seconds() / 86400 if last is not None else np.nan
        out[f"{prefix}_rest_days"] = min(rest, self.rest_cap) if not np.isnan(rest) else np.nan
        out[f"{prefix}_n_hist"] = self.n_total[key]
        out[f"{prefix}_n_season"] = self.n_season[(league, team, season)]
        out[f"{prefix}_xgf5"] = self._mean(hist, "xgf", 5)
        out[f"{prefix}_xga5"] = self._mean(hist, "xga", 5)
        return out

    def update(self, league: str, team: str, venue: str, season: str, kickoff: pd.Timestamp,
               gf: float, ga: float, sotf: float, sota: float, xgf: float, xga: float) -> None:
        pts = 3.0 if gf > ga else 1.0 if gf == ga else 0.0
        rec = dict(gf=gf, ga=ga, sotf=sotf, sota=sota, pts=pts, xgf=xgf, xga=xga)
        key = (league, team)
        self.history[key].append(rec)
        self.venue_history[(league, team, venue)].append(rec)
        self.n_total[key] += 1
        self.n_season[(league, team, season)] += 1
        self.last_kickoff[key] = kickoff
