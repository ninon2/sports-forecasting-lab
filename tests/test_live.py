import numpy as np
import pandas as pd

from agents.live import assemble
from features.builder import build_gold, feature_columns


def test_assemble_masks_future_and_forces_prediction_time(silver, cfg):
    now = silver["kickoff_utc"].iloc[len(silver) // 2] - pd.Timedelta(hours=3)
    combined, fx = assemble(silver, pd.DataFrame(), now, 7, as_of_mode=True)
    assert len(fx) > 0
    assert (fx["kickoff_utc"] > now).all() and fx["home_goals"].isna().all()
    assert (fx["forced_prediction_time"] == now).all()
    known = combined[combined["result_status"] == "observed"]
    assert (known["result_published_at"] <= now).all()


def test_live_features_do_not_depend_on_future_results(silver, cfg):
    """Les variables des matchs à venir sont identiques que leurs résultats existent ou non."""
    now = silver["kickoff_utc"].iloc[len(silver) // 2] - pd.Timedelta(hours=3)
    combined, fx = assemble(silver, pd.DataFrame(), now, 7, as_of_mode=True)
    gold = build_gold(combined, cfg)
    leaky = combined.copy()
    truth = silver.set_index("match_id")
    is_fx = leaky["match_id"].isin(fx["match_id"])
    for c in ("home_goals", "away_goals", "home_sot", "away_sot"):
        leaky.loc[is_fx, c] = truth.loc[leaky.loc[is_fx, "match_id"], c].to_numpy()
    leaky.loc[is_fx, "result"] = truth.loc[leaky.loc[is_fx, "match_id"], "result"].to_numpy()
    leaky.loc[is_fx, "result_status"] = "observed"
    gold2 = build_gold(leaky, cfg)
    feats = feature_columns(cfg)
    a = gold[gold["match_id"].isin(fx["match_id"])].set_index("match_id")[feats].sort_index()
    b = gold2[gold2["match_id"].isin(fx["match_id"])].set_index("match_id")[feats].sort_index()
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
    assert (gold.loc[gold["match_id"].isin(fx["match_id"]), "prediction_time"] == now).all()


def test_bootstrap_interval_contains_point_estimate(silver, cfg):
    from agents.live import bootstrap_interval
    from evaluation.walk_forward import build_model
    gold = build_gold(silver, cfg)
    feats = feature_columns(cfg)
    train = gold[(gold["season"] < "2223") & gold["has_min_history"]]
    test = gold[gold["season"] == "2223"].head(20)
    lo, hi = bootstrap_interval(train, test, cfg, feats, B=15)
    p = build_model("logreg", cfg, feats).fit(train).predict_proba(test)
    assert (lo <= hi).all() and (hi - lo).mean() > 0
    assert ((p >= lo - 0.05) & (p <= hi + 0.05)).mean() > 0.9


def test_live_market_odds_usable_when_downloaded_before_prediction(silver, cfg):
    """Mode live : des cotes téléchargées juste avant l'instant de prévision doivent être utilisées."""
    now = silver["kickoff_utc"].iloc[len(silver) // 2] - pd.Timedelta(hours=3)
    fixtures = silver[silver["kickoff_utc"] > now].copy()
    fixtures["odds_pre_published_at"] = now - pd.Timedelta(minutes=1)   # ingestion juste avant
    combined, fx = assemble(silver, fixtures, now, 7, as_of_mode=False)
    gold = build_gold(combined, cfg)
    g = gold[gold["match_id"].isin(fx["match_id"])]
    assert g["mkt_p_H"].notna().all() and (g["mkt_status"] == "available").all()


def test_prospective_verdict_rules():
    from agents.live import prospective_verdict

    def cmp(mean, lo, hi):
        return {"delta_log_loss": {"mean": mean, "ci_low": lo, "ci_high": hi}}

    assert prospective_verdict(None, None, 10)["code"] == "insufficient"
    # moins bon que le marché : alerte même sur petit échantillon
    assert prospective_verdict(cmp(0.02, 0.01, 0.03), None, 50)["code"] == "alert"
    # apparemment meilleur mais trop peu de matchs : pas de conclusion favorable
    assert prospective_verdict(cmp(-0.02, -0.03, -0.01), None, 120)["code"] == "insufficient"
    assert prospective_verdict(cmp(-0.02, -0.03, -0.01), None, 400)["code"] == "candidate"
    assert prospective_verdict(cmp(-0.001, -0.01, 0.008), None, 400)["code"] == "no_edge"
