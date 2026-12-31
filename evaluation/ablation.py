"""Ablation : chaque groupe de variables est retiré à tour de rôle et le walk-forward est relancé.

Un groupe n'est conservé que s'il améliore la log loss hors échantillon (IC bootstrap).
"""
from __future__ import annotations

import pandas as pd

from evaluation.robustness import paired_comparison
from evaluation.walk_forward import run_walk_forward
from features.builder import DEFAULT_GROUPS, feature_columns


def run_ablation(gold: pd.DataFrame, cfg: dict, report_from: str, models=("logreg", "lgbm"),
                 n_boot: int = 1000, full_preds: pd.DataFrame | None = None, log=print) -> pd.DataFrame:
    block = cfg["audit"].get("ablation_block", "season")
    if full_preds is None:
        full_preds, _ = run_walk_forward(gold, cfg, list(models), feature_columns(cfg), block=block,
                                         log=lambda m: None)
    full_preds = full_preds[full_preds["season"] >= report_from]
    rows = []
    for group in cfg["features"].get("groups") or DEFAULT_GROUPS:
        feats = feature_columns(cfg, exclude=[group])
        preds, _ = run_walk_forward(gold, cfg, list(models), feats, block=block, log=lambda m: None)
        preds = preds[preds["season"] >= report_from]
        for m in models:
            merged = full_preds[["kickoff_utc", "y"] + [f"p_{m}_{o}" for o in "HDA"]].copy()
            for o in "HDA":
                merged[f"p_without_{o}"] = preds[f"p_{m}_{o}"]
            cmp = paired_comparison(merged, "without", m, n_boot)
            d = cmp["delta_log_loss"]
            # delta > 0 : retirer le groupe dégrade la prévision -> le groupe est utile.
            verdict = "utile" if d["ci_low"] > 0 else "nuisible" if d["ci_high"] < 0 else "non démontré"
            rows.append({"group_removed": group, "model": m, "delta_log_loss_when_removed": d["mean"],
                         "ci_low": d["ci_low"], "ci_high": d["ci_high"], "verdict": verdict})
        log(f"  ablation {group} : terminé")
    return pd.DataFrame(rows)
