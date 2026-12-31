"""Contrôles de fuite temporelle.

1. Horodatages : toute information utilisée doit avoir été publiée avant l'instant de prévision.
2. Troncature : supprimer tous les matchs postérieurs à une date de coupure ne doit modifier
   aucune variable des matchs dont la prévision précède cette date.
3. Masquage : effacer les résultats publiés après la coupure (en gardant le calendrier) ne doit
   modifier aucune variable des matchs prévus avant la coupure.
4. Walk-forward : chaque modèle a été entraîné avant le premier instant de prévision de son bloc ;
   les méta-paramètres n'ont vu que des blocs antérieurs.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from core.schemas import Check
from features.builder import forbidden_features


def timestamp_checks(gold: pd.DataFrame, feats: list[str]) -> list[Check]:
    checks = []
    bad = forbidden_features(feats)
    checks.append(Check("no_forbidden_feature_columns", not bad, f"colonnes interdites : {bad}"))
    late = (gold["feature_info_cutoff"] > gold["prediction_time"]).sum()
    checks.append(Check("feature_info_before_prediction_time", late == 0, f"{late} lignes", value=int(late)))
    mkt_used = gold["mkt_p_H"].notna()
    late_mkt = (mkt_used & (gold["odds_pre_published_at"] > gold["prediction_time"])).sum()
    checks.append(Check("market_odds_before_prediction_time", late_mkt == 0, f"{late_mkt} lignes",
                        value=int(late_mkt)))
    return checks


def _compare(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> int:
    a, b = a.set_index("match_id")[cols], b.set_index("match_id")[cols]
    common = a.index.intersection(b.index)
    x, y = a.loc[common].to_numpy(dtype=float), b.loc[common].to_numpy(dtype=float)
    same = np.isclose(x, y, equal_nan=True, rtol=1e-9, atol=1e-9)
    return int((~same).any(axis=1).sum())


def truncation_checks(silver: pd.DataFrame, cfg: dict, build: Callable, feats: list[str],
                      n_cutoffs: int = 4, seed: int = 0) -> list[Check]:
    full = build(silver, cfg)
    rng = np.random.default_rng(seed)
    times = silver["kickoff_utc"].sort_values().to_numpy()
    lo, hi = int(len(times) * 0.2), int(len(times) * 0.95)
    checks = []
    for cut in sorted(rng.choice(times[lo:hi], size=n_cutoffs, replace=False)):
        cut = pd.Timestamp(cut)
        # Troncature : retire tous les matchs dont le coup d'envoi est après la coupure.
        trunc = build(silver[silver["kickoff_utc"] <= cut].copy(), cfg)
        ref = full[full["kickoff_utc"] <= cut]
        diff_t = _compare(ref, trunc, feats)
        # Masquage : garde le calendrier mais efface les résultats publiés après la coupure.
        masked = silver.copy()
        hide = masked["result_published_at"] > cut
        masked.loc[hide, ["home_goals", "away_goals", "home_sot", "away_sot", "home_shots", "away_shots",
                          "home_xg", "away_xg"]] = np.nan
        masked.loc[hide, "result"] = None
        masked.loc[hide, "result_status"] = "missing"
        mk = build(masked, cfg)
        ref_m = full[full["prediction_time"] <= cut]
        diff_m = _compare(ref_m, mk[mk["prediction_time"] <= cut], feats)
        checks.append(Check(f"truncation_invariance_{cut:%Y-%m-%d}", diff_t == 0,
                            f"{diff_t} matchs modifiés sur {len(ref)}", value=diff_t))
        checks.append(Check(f"future_result_masking_invariance_{cut:%Y-%m-%d}", diff_m == 0,
                            f"{diff_m} matchs modifiés sur {len(ref_m)}", value=diff_m))
    return checks


def walk_forward_checks(preds: pd.DataFrame, meta_log: pd.DataFrame | None = None) -> list[Check]:
    checks = []
    late = (preds["train_max_result_published_at"] > preds["train_cutoff"]).sum()
    checks.append(Check("training_data_before_block_cutoff", late == 0, f"{late} lignes", value=int(late)))
    after = (preds["train_cutoff"] > preds["prediction_time"]).sum()
    checks.append(Check("block_cutoff_before_each_prediction", after == 0, f"{after} lignes", value=int(after)))
    if meta_log is not None and len(meta_log):
        bad = (meta_log["meta_fit_max_block_index"] >= meta_log["block_index"]).sum()
        checks.append(Check("meta_fitted_on_past_blocks_only", bad == 0, f"{bad} blocs", value=int(bad)))
    return checks


def probability_invariants(preds: pd.DataFrame, models: list[str]) -> list[Check]:
    checks = []
    for m in models:
        p = preds[[f"p_{m}_{o}" for o in "HDA"]].to_numpy(dtype=float)
        ok_rows = ~np.isnan(p).any(axis=1)
        sums_ok = np.allclose(p[ok_rows].sum(axis=1), 1.0, atol=1e-6)
        range_ok = bool(((p[ok_rows] > 0) & (p[ok_rows] < 1)).all())
        coverage = ok_rows.mean()
        checks.append(Check(f"probabilities_valid_{m}", sums_ok and range_ok and coverage > 0.99
                            if not m.startswith("market") else sums_ok and range_ok,
                            f"somme=1 : {sums_ok}, ]0,1[ : {range_ok}, couverture {coverage:.1%}"))
    return checks
