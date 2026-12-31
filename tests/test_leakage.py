"""Tests de fuite temporelle : le constructeur réel passe, un constructeur fautif est détecté."""
import numpy as np
import pandas as pd

from evaluation.leakage_checks import timestamp_checks, truncation_checks
from features.builder import build_gold, feature_columns


def test_gold_features_respect_prediction_time(silver, cfg):
    gold = build_gold(silver, cfg)
    checks = timestamp_checks(gold, feature_columns(cfg))
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_truncation_and_masking_invariance(silver, cfg):
    checks = truncation_checks(silver, cfg, build_gold, feature_columns(cfg), n_cutoffs=3)
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_leaky_builder_is_detected(silver, cfg):
    """Un constructeur qui lit le score du match en cours doit échouer au test de masquage."""
    def leaky(s, c):
        g = build_gold(s, c)
        g["home_gf5"] = s.set_index("match_id").loc[g["match_id"], "home_goals"].to_numpy()
        return g
    checks = truncation_checks(silver, cfg, leaky, ["home_gf5"], n_cutoffs=2)
    assert not all(c.passed for c in checks if c.name.startswith("future_result_masking"))


def test_forbidden_columns_rejected(silver, cfg):
    gold = build_gold(silver, cfg)
    checks = timestamp_checks(gold, feature_columns(cfg) + ["bench_close_p_H"])
    assert not checks[0].passed


def test_market_odds_after_horizon_are_dropped(silver, cfg):
    late = silver.copy()
    late["odds_pre_published_at"] = late["kickoff_utc"] - pd.Timedelta(minutes=30)   # après H-1
    gold = build_gold(late, cfg)
    assert gold["mkt_p_H"].isna().all()
    assert (gold["mkt_status"] == "published_after_horizon").all()


def test_first_match_has_no_history(silver, cfg):
    gold = build_gold(silver, cfg)
    first = gold.iloc[0]
    assert np.isnan(first["home_gf5"]) and first["home_n_hist"] == 0


def test_new_feature_groups_are_causal(silver, cfg):
    """Pi-ratings, enjeu de saison, promotion : invariance par troncature et masquage."""
    import copy
    c = copy.deepcopy(cfg)
    c["features"]["groups"] = c["features"]["groups"] + ["pi_ratings", "season_stakes", "promotion"]
    checks = truncation_checks(silver, c, build_gold, feature_columns(c), n_cutoffs=3)
    assert all(ch.passed for ch in checks), [ch for ch in checks if not ch.passed]
