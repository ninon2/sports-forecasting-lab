import numpy as np
import pandas as pd

from evaluation.leakage_checks import timestamp_checks, truncation_checks
from evaluation.line_movement import analyze
from features.builder import build_gold, feature_columns


def _rep(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    p_open = rng.dirichlet([4, 3, 3], size=n)
    news = rng.normal(0, 0.04, size=(n, 3))
    news -= news.mean(axis=1, keepdims=True)
    p_close = np.clip(p_open + news, 0.02, None)
    p_close /= p_close.sum(axis=1, keepdims=True)
    informed = np.clip(p_open + 0.5 * news + rng.normal(0, 0.01, (n, 3)), 0.02, None)   # voit une partie de l'info
    informed /= informed.sum(axis=1, keepdims=True)
    noise = rng.dirichlet([4, 3, 3], size=n)                                              # sans information
    df = pd.DataFrame({"match_id": [f"m{i}" for i in range(n)],
                       "kickoff_utc": pd.Timestamp("2022-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 6, "h"),
                       "block_index": np.arange(n) // 300})
    for name, arr in (("market_open", p_open), ("market_close", p_close), ("informed", informed), ("noise", noise)):
        for k, o in enumerate("HDA"):
            df[f"p_{name}_{o}"] = arr[:, k]
    return df


def test_informed_model_detected_noise_rejected():
    res, detail = analyze(_rep(), ["informed", "noise"], n_boot=300, min_history=600)
    assert res["informed"]["anticipates_market"]
    assert res["informed"]["beta"]["ci_low"] > 0.5
    assert not res["noise"]["anticipates_market"]
    assert abs(res["noise"]["beta"]["mean"]) < 0.05
    assert set(detail["model"]) == {"informed", "noise"}


def test_preclosing_collection_horizon(silver, cfg):
    c = {**cfg, "prediction": {**cfg["prediction"], "mode": "preclosing_collection"}}
    gold = build_gold(silver, c)
    assert (gold["prediction_time"] == gold["odds_pre_published_at"]).all()
    assert gold["mkt_p_H"].notna().all()                       # prix d'ouverture connu à cet instant
    assert all(ch.passed for ch in timestamp_checks(gold, feature_columns(c)))
    assert all(ch.passed for ch in truncation_checks(silver, c, build_gold, feature_columns(c), n_cutoffs=2))


def test_null_test_does_not_reward_small_lucky_samples():
    from simulation.monte_carlo import null_roi_pvalue
    lucky = pd.DataFrame({"odds": [3.0] * 18, "won": [1] * 8 + [0] * 10})   # ROI +33 % sur 18 paris
    r = null_roi_pvalue(lucky, n_sims=5000)
    assert r["observed_roi"] > 0.3 and r["p_value"] > 0.001                # loin d'un seuil de Bonferroni
    edge = pd.DataFrame({"odds": [2.0] * 2000, "won": ([1] * 6 + [0] * 4) * 200})   # ROI +20 % sur 2000 paris
    assert null_roi_pvalue(edge, n_sims=2000)["p_value"] < 0.001
