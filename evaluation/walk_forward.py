"""Validation walk-forward (expanding window) et empilement hors échantillon.

Étape 1 (`run_walk_forward`) : pour chaque bloc de test (mois ou saison), les modèles de base
sont réentraînés sur les seuls matchs dont le résultat était publié avant le premier instant
de prévision du bloc, puis prédisent le bloc.

Étape 2 (`run_meta`) : poids d'ensemble, calibrateur et poids du marché sont ajustés pour
chaque bloc sur les prévisions hors échantillon des blocs STRICTEMENT antérieurs.
"""
from __future__ import annotations

import json
import time
from typing import Callable

import numpy as np
import pandas as pd

from features.builder import feature_columns
from models.baselines.baselines import FrequencyModel, MarketModel
from models.calibration.calibrators import fit_calibrator
from models.elo.elo_model import EloLogitModel
from models.ensembles.ensemble import (apply_linear_pool, apply_market_blend, fit_linear_pool,
                                       fit_market_blend)
from models.gradient_boosting.catboost_model import CatBoostModel
from models.gradient_boosting.lgbm_model import LGBMModel
from models.linear.logistic import LogisticModel
from models.poisson.dixon_coles import DixonColesModel

OUT = ("H", "D", "A")
TABULAR = {"elo_logit", "logreg", "lgbm", "catboost"}


def logreg_features(cols: list[str]) -> list[str]:
    """Écarts entre équipes + variables de contexte non symétriques (promotion, avancement de saison).
    Les variables brutes par équipe sont réservées aux arbres (évite la colinéarité)."""
    return [c for c in cols if c.startswith("diff_") or c == "elo_diff"
            or c.endswith("_tier_move") or c.endswith("_n_season")
            or c.endswith(("_title_alive", "_releg_threat", "_dead_rubber"))]


def build_model(name: str, cfg: dict, feats: list[str]):
    mc = cfg["models"]
    if name == "freq":
        return FrequencyModel()
    if name == "elo_logit":
        return EloLogitModel()
    if name == "dixon_coles":
        return DixonColesModel(**mc["dixon_coles"])
    if name == "logreg":
        return LogisticModel(logreg_features(feats), **mc["logreg"])
    if name == "lgbm":
        return LGBMModel(feats, mc["lgbm"], seed=cfg.get("random_seed", 42))
    if name == "catboost":
        return CatBoostModel(feats, mc.get("catboost", {}), seed=cfg.get("random_seed", 42))
    raise ValueError(f"Modèle inconnu : {name}")


def make_blocks(gold: pd.DataFrame, first_test_season: str, block: str,
                test_mask: pd.Series | None = None) -> pd.Series:
    test = (gold["season"] >= first_test_season) & (gold["result_status"] == "observed")
    if test_mask is not None:
        test &= test_mask
    if block == "season":
        key = gold["season"]
    else:
        key = gold["kickoff_utc"].dt.strftime("%Y-%m")
    return key.where(test)


def run_walk_forward(gold: pd.DataFrame, cfg: dict, models: list[str] | None = None,
                     feats: list[str] | None = None, block: str | None = None,
                     test_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
                     train_filter: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame] | None = None,
                     test_mask: pd.Series | None = None,
                     log: Callable[[str], None] = print) -> tuple[pd.DataFrame, dict]:
    ecfg = cfg["evaluation"]
    models = models or cfg["models"]["base"]
    feats = feats or feature_columns(cfg)
    block = block or ecfg["block"]
    gold = gold.copy()
    gold["block_id"] = make_blocks(gold, ecfg["first_test_season"], block, test_mask)
    blocks = sorted(gold["block_id"].dropna().unique())
    played = gold["result_status"] == "observed"

    out_frames, importances, explain_frames = [], [], []
    dc_state = DixonColesModel(**cfg["models"]["dixon_coles"]) if "dixon_coles" in models else None
    t0 = time.time()
    for bi, b in enumerate(blocks):
        test = gold[gold["block_id"] == b]
        cutoff = test["prediction_time"].min()
        train = gold[played & (gold["result_published_at"] <= cutoff)]
        if train_filter is not None:
            train = train_filter(train, test)
        train_tab = train[train["has_min_history"]]
        if len(train_tab) < ecfg["min_train_matches"]:
            log(f"  bloc {b} ignoré : {len(train_tab)} matchs d'entraînement")
            continue
        test_x = test_transform(test) if test_transform else test
        res = test[["match_id"]].copy()
        res["block_id"], res["block_index"] = b, bi
        res["train_cutoff"], res["n_train"] = cutoff, len(train_tab)
        res["train_max_result_published_at"] = train["result_published_at"].max()
        for name in models:
            if name == "dixon_coles":
                dc_state.fit(train, ref_time=cutoff)
                p, extra = dc_state.predict_full(test_x)
                ex = pd.DataFrame(extra, index=test.index)
                for col in ex.columns:
                    res[f"dc_{col}"] = ex[col]
            else:
                model = build_model(name, cfg, feats)
                model.fit(train_tab if name in TABULAR else train)
                p = model.predict_proba(test_x)
                if (imp := model.importances()):
                    importances.append({"block_id": b, "model": name, **imp})
                if name == "logreg":
                    explain_frames.append(pd.Series(model.explain(test_x), index=test.index))
            for k, o in enumerate(OUT):
                res[f"p_{name}_{o}"] = p[:, k]
        out_frames.append(res)
        log(f"  bloc {b} : {len(test)} matchs, {len(train_tab)} en entraînement ({time.time() - t0:.0f}s)")

    preds = pd.concat(out_frames)
    if explain_frames:
        preds["logreg_explanation"] = pd.concat(explain_frames)
    mm = MarketModel().predict_proba(gold.loc[preds.index])
    for k, o in enumerate(OUT):
        preds[f"p_market_open_{o}"] = mm[:, k]
        preds[f"p_market_close_{o}"] = gold.loc[preds.index, f"bench_close_p_{o}"]
    keep = ["league", "season", "home_team", "away_team", "kickoff_utc", "prediction_time", "result", "y",
            "home_goals", "away_goals", "has_min_history", "mkt_status", "mkt_p_over25",
            "odds_pre_avg_H", "odds_pre_avg_D", "odds_pre_avg_A", "odds_pre_max_H", "odds_pre_max_D",
            "odds_pre_max_A", "odds_close_H", "odds_close_D", "odds_close_A", "feature_info_cutoff"]
    preds = gold.loc[preds.index, keep].join(preds)
    info = {"blocks": len(out_frames), "models": models, "features": feats,
            "importances": importances, "seconds": round(time.time() - t0, 1)}
    return preds.sort_values(["kickoff_utc", "match_id"]), info


def run_meta(preds: pd.DataFrame, cfg: dict, members: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    mcfg, ecfg = cfg["models"], cfg["evaluation"]
    members = members or mcfg["ensemble_members"]
    preds = preds.sort_values(["kickoff_utc", "match_id"]).copy()
    stack_all = np.stack([preds[[f"p_{m}_{o}" for o in OUT]].to_numpy() for m in members])
    p_mkt_all = preds[[f"p_market_open_{o}" for o in OUT]].to_numpy()
    y_all = preds["y"].to_numpy().astype(int)
    bidx = preds["block_index"].to_numpy()
    ens = np.full((len(preds), 3), np.nan)
    cal = ens.copy()
    blend = ens.copy()
    log_rows = []
    for b in np.unique(bidx):
        cur, hist = bidx == b, bidx < b
        if hist.sum() >= ecfg["min_meta_matches"]:
            w = fit_linear_pool(stack_all[:, hist], y_all[hist])
            p_hist = apply_linear_pool(stack_all[:, hist], w)
            calib = fit_calibrator(p_hist, y_all[hist], mcfg["calibration"])
            p_hist_cal = calib.transform(p_hist)
            w_mkt = fit_market_blend(p_hist_cal, p_mkt_all[hist], y_all[hist])
            status = "fitted"
        else:
            w = np.full(len(members), 1 / len(members))
            calib = fit_calibrator(stack_all[0, :1], y_all[:1], "none")
            w_mkt, status = 0.0, "warmup_default"
        ens[cur] = apply_linear_pool(stack_all[:, cur], w)
        cal[cur] = calib.transform(ens[cur])
        blend[cur] = apply_market_blend(cal[cur], p_mkt_all[cur], w_mkt)
        log_rows.append({"block_index": int(b), "block_id": preds.loc[cur, "block_id"].iloc[0], "status": status,
                         "n_history": int(hist.sum()),
                         "meta_fit_max_block_index": int(bidx[hist].max()) if hist.any() else -1,
                         "weights": json.dumps(dict(zip(members, np.round(w, 4).tolist()))),
                         "calibration": calib.name, "temperature": getattr(calib, "T_", None),
                         "calibration_selection": json.dumps(getattr(calib, "selection_scores_", {})),
                         "market_weight": round(w_mkt, 4)})
    for name, arr in (("ensemble", ens), ("ensemble_cal", cal), ("blend_market", blend)):
        for k, o in enumerate(OUT):
            preds[f"p_{name}_{o}"] = arr[:, k]
    # Incertitude : désaccord entre modèles membres (écart-type moyen sur les 3 issues).
    preds["uncertainty_disagreement"] = stack_all.std(axis=0).mean(axis=1)
    preds["uncertainty_max_gap_home"] = stack_all[:, :, 0].max(axis=0) - stack_all[:, :, 0].min(axis=0)
    return preds, pd.DataFrame(log_rows)
