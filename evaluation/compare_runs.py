"""Comparaison appariée de deux runs sur les mêmes matchs (hors échantillon).

    python -m evaluation.compare_runs <run_reference> <run_candidat> [--report-from 2021]

Δ log loss = candidat - référence (négatif = le candidat est meilleur), IC par bootstrap de semaines,
globalement, par championnat, et pour les matchs impliquant une équipe promue/reléguée.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.robustness import paired_comparison

MODELS = ["elo_logit", "dixon_coles", "logreg", "lgbm", "catboost", "ensemble_cal", "blend_market"]


def compare(ref_dir: Path, cand_dir: Path, report_from: str, gold_cand: Path | None = None,
            n_boot: int = 2000) -> pd.DataFrame:
    ref = pd.read_parquet(ref_dir / "predictions.parquet").set_index("match_id")
    cand = pd.read_parquet(cand_dir / "predictions.parquet").set_index("match_id")
    common = ref.index.intersection(cand.index)
    base = cand.loc[common]
    base = base[base["season"] >= report_from]
    subsets = {"tous": base.index}
    for lg in sorted(base["league"].unique()):
        subsets[lg] = base.index[base["league"] == lg]
    if gold_cand is not None and gold_cand.exists():
        g = pd.read_parquet(gold_cand, columns=["match_id", "home_tier_move", "away_tier_move"]).set_index("match_id")
        g = g.reindex(base.index)
        moved = (g["home_tier_move"].abs() == 1) | (g["away_tier_move"].abs() == 1)
        subsets["avec promu/relégué"] = base.index[moved.to_numpy()]
        subsets["sans promu/relégué"] = base.index[~moved.to_numpy()]
    rows = []
    for name, idx in subsets.items():
        for m in [m for m in MODELS if f"p_{m}_H" in ref.columns and f"p_{m}_H" in cand.columns]:
            df = base.loc[idx, ["kickoff_utc", "y"]].copy()
            for o in "HDA":
                df[f"p_ref_{o}"] = ref.loc[idx, f"p_{m}_{o}"]
                df[f"p_cand_{o}"] = cand.loc[idx, f"p_{m}_{o}"]
            d = paired_comparison(df, "cand", "ref", n_boot)["delta_log_loss"]
            verdict = "meilleur" if d["ci_high"] < 0 else "moins bon" if d["ci_low"] > 0 else "non démontré"
            rows.append({"sous-ensemble": name, "modèle": m, "n": d["n"], "Δ log loss": d["mean"],
                         "IC bas": d["ci_low"], "IC haut": d["ci_high"], "verdict": verdict})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--report-from", default="2021")
    ap.add_argument("--gold", help="gold du run candidat (pour le sous-ensemble promus/relégués)")
    a = ap.parse_args(argv)
    out = compare(Path(a.reference), Path(a.candidate), a.report_from, Path(a.gold) if a.gold else None)
    path = Path(a.candidate) / "comparison_vs_reference.parquet"
    out.to_parquet(path, index=False)
    (Path(a.candidate) / "comparison_vs_reference.json").write_text(
        json.dumps({"reference": a.reference, "rows": out.to_dict("records")}, indent=2, ensure_ascii=False))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
