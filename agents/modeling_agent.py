"""Agent 3 — Predictive Intelligence : laboratoire de modèles, ensemble, calibration, incertitude."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schemas import Check, Severity, StageResult
from evaluation.leakage_checks import probability_invariants, walk_forward_checks
from evaluation.walk_forward import run_meta, run_walk_forward

FINAL_MODELS = ["ensemble", "ensemble_cal", "blend_market"]


class ModelingAgent:
    name = "predictive_intelligence"

    def __init__(self, cfg: dict, log=print):
        self.cfg, self.log = cfg, log

    def run_base(self, gold: pd.DataFrame) -> tuple[StageResult, pd.DataFrame, dict]:
        self.log(f"[modeling] walk-forward {self.cfg['models']['base']} (blocs : {self.cfg['evaluation']['block']})")
        preds, info = run_walk_forward(gold, self.cfg, log=self.log)
        models = self.cfg["models"]["base"]
        checks = walk_forward_checks(preds) + probability_invariants(preds, models)
        disagreement = {}
        for m in models:
            p = preds[[f"p_{m}_{o}" for o in "HDA"]].to_numpy()
            disagreement[m] = float(np.abs(p - preds[[f"p_market_open_{o}" for o in "HDA"]].to_numpy())
                                    .sum(axis=1)[preds["mkt_status"] == "available"].mean() / 2)
        res = StageResult("MODELED", checks=checks)
        res.metrics = {"blocks": info["blocks"], "n_predictions": len(preds), "seconds": info["seconds"],
                       "features": info["features"], "mean_total_variation_vs_market": disagreement}
        return res, preds, info

    def run_meta(self, preds: pd.DataFrame) -> tuple[StageResult, pd.DataFrame, pd.DataFrame]:
        self.log("[modeling] ensemble, calibration et mélange marché (blocs antérieurs uniquement)")
        preds, meta_log = run_meta(preds, self.cfg)
        checks = walk_forward_checks(preds, meta_log) + probability_invariants(preds, FINAL_MODELS)
        warm = (meta_log["status"] != "fitted").sum()
        checks.append(Check("meta_warmup_blocks", True, f"{warm} blocs avec poids par défaut", Severity.INFO,
                            value=int(warm)))
        res = StageResult("CALIBRATED", checks=checks)
        last = meta_log.iloc[-1].to_dict()
        res.metrics = {"last_block_meta": {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                                           for k, v in last.items()},
                       "calibration_methods_used": meta_log["calibration"].value_counts().to_dict(),
                       "mean_market_weight": float(meta_log["market_weight"].mean())}
        return res, preds, meta_log
