"""Données synthétiques au format SILVER (aucun accès réseau dans les tests)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from core.config import load_config


def make_silver(n_teams: int = 8, seasons=("2021", "2122", "2223"), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"Team{i}" for i in range(n_teams)]
    strength = dict(zip(teams, rng.normal(0, 0.35, n_teams)))
    rows = []
    for si, season in enumerate(seasons):
        start = pd.Timestamp(f"20{season[:2]}-08-08 15:00")
        fixtures = list(itertools.permutations(teams, 2))
        rng.shuffle(fixtures)
        for k, (h, a) in enumerate(fixtures):
            ko_local = start + pd.Timedelta(days=3 * (k // (n_teams // 2)), hours=int(k % 3))
            lam, mu = np.exp(0.25 + strength[h] - strength[a]), np.exp(strength[a] - strength[h])
            hg, ag = rng.poisson(lam), rng.poisson(mu)
            ph = 1 / (1 + np.exp(-(0.4 + 1.6 * (strength[h] - strength[a]))))
            p = np.array([ph * 0.75, 0.25, (1 - ph) * 0.75])
            odds = 1 / (p / p.sum() * 1.05)
            rows.append({"league": "X1", "season": season, "home_team": h, "away_team": a,
                         "kickoff_local": ko_local, "home_goals": hg, "away_goals": ag,
                         "home_shots": hg + 8, "away_shots": ag + 6, "home_sot": hg + 2, "away_sot": ag + 1,
                         "home_xg": np.nan, "away_xg": np.nan,
                         "result": "H" if hg > ag else "A" if hg < ag else "D",
                         **{f"odds_pre_avg_{o}": odds[i] for i, o in enumerate("HDA")},
                         **{f"odds_pre_max_{o}": odds[i] * 1.03 for i, o in enumerate("HDA")},
                         **{f"odds_close_{o}": odds[i] * 0.99 for i, o in enumerate("HDA")},
                         "odds_pre_avg_over25": 1.9, "odds_pre_avg_under25": 1.9})
    df = pd.DataFrame(rows)
    df["kickoff_utc"] = df["kickoff_local"].dt.tz_localize("UTC")
    df["kickoff_time_status"] = "observed"
    df["result_published_at"] = df["kickoff_utc"] + pd.Timedelta(hours=2.5)
    df["odds_pre_published_at"] = df["kickoff_utc"] - pd.Timedelta(hours=20)
    df["odds_pre_status"] = "estimated_timestamp"
    df["odds_close_published_at"] = df["kickoff_utc"]
    df["odds_close_status"] = "observed_at_kickoff"
    df["result_status"] = "observed"
    df["match_id"] = df["league"] + "-" + df["season"] + "-" + df.index.astype(str)
    df["ingested_at"] = pd.Timestamp("2026-01-01", tz="UTC")
    return df.sort_values("kickoff_utc").reset_index(drop=True)


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["evaluation"].update({"first_test_season": "2122", "first_report_season": "2223",
                            "min_train_matches": 30, "min_meta_matches": 40, "bootstrap_samples": 200})
    c["models"]["lgbm"].update({"n_estimators": 30, "min_child_samples": 10})
    return c


@pytest.fixture(scope="session")
def silver():
    return make_silver()
