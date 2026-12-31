"""Agent 4 — Independent Audit.

L'auditeur ne lit que les prévisions, les issues, les cotes et les données ; il n'importe aucun
code de modèle (sauf pour *demander* des réévaluations : ablation, stress tests). Il peut
invalider l'expérience et conclure qu'aucun avantage n'est démontré.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.schemas import Check, Severity, StageResult
from evaluation.ablation import run_ablation
from evaluation.line_movement import analyze as line_movement_analyze
from evaluation.leakage_checks import (probability_invariants, timestamp_checks, truncation_checks,
                                       walk_forward_checks)
from evaluation.probability_metrics import binary_summary, calibration_table, prob_matrix, summarize
from evaluation.robustness import (breakdown, leave_league_out, paired_comparison, with_missing_features)
from evaluation.walk_forward import run_walk_forward
from features.builder import build_gold, feature_columns
from simulation.bankroll import run_bankroll
from simulation.monte_carlo import assumption_sensitivity, bootstrap_days, null_roi_pvalue
from simulation.budget import budget_report
from simulation.multiples import build_multiples
from evaluation.diagnostics import (by_odds_band, concentration, disagreements, failure_analysis,
                                    intra_match_dependence, stability_by_quarter)
from simulation.singles import evaluate_flat, select_singles

ALL_MODELS = ["freq", "elo_logit", "dixon_coles", "logreg", "lgbm", "catboost", "ensemble", "ensemble_cal",
              "blend_market", "market_open", "market_close"]


def present_models(df: pd.DataFrame) -> list[str]:
    """Modèles réellement présents dans les prévisions (la liste dépend de la configuration)."""
    return [m for m in ALL_MODELS if f"p_{m}_H" in df.columns]

VERDICT_INVALID = "EXPÉRIENCE INVALIDE"
VERDICT_NONE = "AUCUN AVANTAGE DÉMONTRÉ"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


class AuditAgent:
    name = "independent_audit"

    def __init__(self, cfg: dict, run_dir: Path, log=print):
        self.cfg, self.run_dir, self.log = cfg, Path(run_dir), log
        self.n_boot = cfg["evaluation"]["bootstrap_samples"]

    # ------------------------------------------------------------------ fuites et invariants
    def leakage(self, silver, gold, preds, meta_log) -> list[Check]:
        feats = feature_columns(self.cfg)
        self.log("[audit] contrôles de fuite temporelle (horodatages, troncature, masquage)")
        checks = timestamp_checks(gold, feats)
        checks += truncation_checks(silver, self.cfg, build_gold, feats, self.cfg["audit"]["leakage_cutoffs"],
                                    seed=self.cfg.get("random_seed", 0))
        checks += walk_forward_checks(preds, meta_log)
        checks += probability_invariants(preds, present_models(preds))
        return checks

    # ------------------------------------------------------------------ métriques
    def metrics(self, rep: pd.DataFrame) -> dict:
        bins = self.cfg["evaluation"]["calibration_bins"]
        primary = self.cfg["models"]["primary_model"]
        common = rep[rep["mkt_status"] == "available"]
        y = common["y"].to_numpy().astype(int)
        models = present_models(rep)
        table = {m: summarize(prob_matrix(common, m), y, bins) for m in models
                 if not np.isnan(prob_matrix(common, m)).any()}
        comparisons = [paired_comparison(rep, m, "market_open", self.n_boot) for m in models
                       if m not in ("market_open",)]
        comparisons += [paired_comparison(rep, primary, "elo_logit", self.n_boot),
                        paired_comparison(rep, "ensemble_cal", "ensemble", self.n_boot)]
        calib = pd.concat([calibration_table(prob_matrix(common, m), y, bins).assign(model=m)
                           for m in (primary, "ensemble", "ensemble_cal", "market_open", "lgbm")])
        calib.to_parquet(self.run_dir / "calibration.parquet", index=False)
        by_season = breakdown(common, [primary, "elo_logit", "market_open", "market_close"], "season", bins)
        by_league = breakdown(common, [primary, "elo_logit", "market_open", "market_close"], "league", bins)
        by_season.to_parquet(self.run_dir / "metrics_by_season.parquet", index=False)
        by_league.to_parquet(self.run_dir / "metrics_by_league.parquet", index=False)
        derived = {}
        ou = rep.dropna(subset=["dc_p_over25", "mkt_p_over25"]) if "dc_p_over25" in rep else rep.iloc[:0]
        if len(ou):
            yo = ((ou["home_goals"] + ou["away_goals"]) > 2.5).astype(int).to_numpy()
            derived = {"over25_dixon_coles": binary_summary(ou["dc_p_over25"].to_numpy(), yo),
                       "over25_market_open": binary_summary(ou["mkt_p_over25"].to_numpy(), yo)}
        return {"n_report": len(rep), "n_common_market": len(common), "table": table,
                "comparisons": comparisons, "derived_markets": derived}

    # ------------------------------------------------------------------ ablation et stress
    def robustness(self, gold: pd.DataFrame, report_from: str) -> dict:
        cfg = self.cfg
        block = cfg["audit"]["ablation_block"]
        feats = feature_columns(cfg)
        models = ["logreg", "lgbm"]
        quiet = lambda m: None  # noqa: E731
        self.log("[audit] référence par saison (logreg, lgbm)")
        base, _ = run_walk_forward(gold, cfg, models, feats, block=block, log=quiet)
        self.log("[audit] ablation par groupe de variables")
        ablation = run_ablation(gold, cfg, report_from, models, n_boot=min(self.n_boot, 1000),
                                full_preds=base, log=self.log)
        ablation.to_parquet(self.run_dir / "ablation.parquet", index=False)
        base_r = base[base["season"] >= report_from]

        self.log("[audit] stress test : variables manquantes")
        frac = cfg["audit"]["stress_missing_fraction"]
        miss, _ = run_walk_forward(gold, cfg, models, feats, block=block, log=quiet,
                                   test_transform=with_missing_features(feats, frac, cfg.get("random_seed", 0)))
        stress = []
        for m in models:
            merged = base_r[["kickoff_utc", "y"] + [f"p_{m}_{o}" for o in "HDA"]].copy()
            for o in "HDA":
                merged[f"p_stressed_{o}"] = miss[f"p_{m}_{o}"]
            d = paired_comparison(merged, "stressed", m, 500)["delta_log_loss"]
            stress.append({"test": f"{int(frac * 100)}% variables manquantes", "model": m, **d})

        self.log("[audit] stress test : transfert vers un championnat non vu")
        for lg in sorted(gold["league"].unique()):
            mask = gold["league"] == lg
            lo, _ = run_walk_forward(gold, cfg, models, feats, block=block, log=quiet, test_mask=mask,
                                     train_filter=lambda tr, te, lg=lg: tr[tr["league"] != lg])
            for m in models:
                ref = base_r[base_r["league"] == lg]
                merged = ref[["kickoff_utc", "y"] + [f"p_{m}_{o}" for o in "HDA"]].copy()
                for o in "HDA":
                    merged[f"p_transfer_{o}"] = lo[f"p_{m}_{o}"]
                merged = merged.dropna()
                d = paired_comparison(merged, "transfer", m, 500)["delta_log_loss"]
                stress.append({"test": f"entraîné sans {lg}", "model": m, **d})
        stress = pd.DataFrame(stress)
        stress.to_parquet(self.run_dir / "stress_tests.parquet", index=False)
        return {"ablation": ablation.to_dict("records"), "stress": stress.to_dict("records")}

    # ------------------------------------------------------------------ mouvement des cotes
    def line_movement(self, rep: pd.DataFrame) -> dict:
        a = self.cfg["audit"]
        models = [m for m in a["line_movement_models"] if f"p_{m}_H" in rep]
        res, detail = line_movement_analyze(rep, models, self.n_boot, self.cfg["evaluation"]["min_meta_matches"],
                                            a["line_movement_signal_threshold"], self.cfg.get("random_seed", 0))
        detail.to_parquet(self.run_dir / "line_movement.parquet", index=False)
        return {"primary": a["line_movement_primary"], "models": res}

    # ------------------------------------------------------------------ simulation fictive
    def simulation(self, rep: pd.DataFrame) -> dict:
        s = self.cfg["simulation"]
        seed = self.cfg.get("random_seed", 0)
        rows = []
        for model in s["models"]:
            for variant in s["odds_variants"]:
                for edge in s["edge_thresholds"]:
                    singles = select_singles(rep, model, edge, s["min_odds"], s["max_odds"], variant, s["haircut"])
                    ev = evaluate_flat(singles, s["flat_stake"], self.n_boot)
                    rows.append({"model": model, "odds": variant, "edge": edge, "type": "simple", **ev})
                    mults = []
                    for legs in self._legs():
                        if len(singles) < legs:
                            continue
                        mult = build_multiples(singles, legs, s["multiples"]["max_selections_per_day"])
                        if mult.empty:
                            continue
                        mults.append(mult)
                        rows.append({"model": model, "odds": variant, "edge": edge, "type": f"combiné x{legs}",
                                     **evaluate_flat(mult, s["flat_stake"], self.n_boot)})
                    if mults:
                        mixed = pd.concat([singles.assign(kind="simple")] + [m.assign(kind="combiné") for m in mults])
                        rows.append({"model": model, "odds": variant, "edge": edge, "type": "mixte",
                                     **evaluate_flat(mixed.sort_values("kickoff_utc"), s["flat_stake"], self.n_boot)})
        strategies = pd.DataFrame(rows)
        strategies.to_parquet(self.run_dir / "strategies.parquet", index=False)

        primary = select_singles(rep, s["primary_model"], s["primary_edge"], s["min_odds"], s["max_odds"], "avg")
        primary.to_parquet(self.run_dir / "primary_bets.parquet", index=False)
        bk = dict(initial=s["initial_bankroll"], ruin_threshold=s["monte_carlo"]["ruin_threshold"])
        kelly = dict(kelly_frac=s["kelly_fraction"], kelly_cap=s["kelly_cap"])
        bankroll, mc = {}, {}
        null_test = null_roi_pvalue(primary, seed=seed) if len(primary) else {}
        if len(primary):
            bankroll = {"flat": run_bankroll(primary, staking="flat", flat_stake=s["flat_stake"], **bk),
                        "kelly": run_bankroll(primary, staking="kelly", **kelly, **bk)}
            n = s["monte_carlo"]["n_paths"]
            mc = {"bootstrap_flat": bootstrap_days(primary, n, seed, staking="flat", flat_stake=s["flat_stake"], **bk),
                  "bootstrap_kelly": bootstrap_days(primary, n, seed, staking="kelly", **kelly, **bk),
                  "sensitivity_kelly": assumption_sensitivity(primary, n, seed, staking="kelly", **kelly, **bk)}
        # ---- cadrage : 300 € (100 € préservés) / 200 € de budget de risque / règle de retrait
        b = s["budget"]
        budget_rows, bands, conc = [], [], {}
        for model in b["models"]:
            singles = select_singles(rep, model, s["primary_edge"], s["min_odds"], s["max_odds"], "avg")
            ticket_sets = {"simples": singles}
            for legs in self._legs():
                if len(singles) >= legs:
                    ticket_sets[f"combinés x{legs}"] = build_multiples(singles, legs,
                                                                       s["multiples"]["max_selections_per_day"])
            for name, t in ticket_sets.items():
                if t is None or t.empty:
                    continue
                r = budget_report(t, b["stakes"], b["withdraw_shares"], b["risk_budget"], b["n_paths"], seed)
                budget_rows.append(r.assign(model=model, tickets=name))
                bands.append(by_odds_band(t).assign(model=model, tickets=name))
                conc[f"{model} / {name}"] = concentration(t)
        budget = pd.concat(budget_rows) if budget_rows else pd.DataFrame()
        bands = pd.concat(bands) if bands else pd.DataFrame()
        budget.to_parquet(self.run_dir / "budget.parquet", index=False)
        bands.to_parquet(self.run_dir / "odds_bands.parquet", index=False)
        return {"strategies": strategies.to_dict("records"), "n_strategies_tested": len(strategies),
                "bankroll": bankroll, "monte_carlo": mc, "primary_null_test": null_test,
                "budget": {"capital": b["capital"], "preserved": b["capital"] - b["risk_budget"],
                           "risk_budget": b["risk_budget"], "rows": budget.to_dict("records")},
                "odds_bands": bands.to_dict("records"), "concentration": conc}

    def _legs(self) -> list[int]:
        legs = self.cfg["simulation"]["multiples"]["legs"]
        return [legs] if isinstance(legs, int) else list(legs)

    # ------------------------------------------------------------------ diagnostics de réfutation
    def diagnostics(self, rep: pd.DataFrame) -> dict:
        primary = self.cfg["models"]["primary_model"]
        members = [m for m in self.cfg["models"]["ensemble_members"] if f"p_{m}_H" in rep]
        out = {}
        for m in dict.fromkeys([primary, "ensemble_cal"]):
            worst, cats = failure_analysis(rep, m)
            worst.to_parquet(self.run_dir / f"worst_errors_{m}.parquet", index=False)
            cats.to_parquet(self.run_dir / f"errors_by_situation_{m}.parquet", index=False)
            out[f"errors_by_situation_{m}"] = cats.to_dict("records")
        dis = disagreements(rep, members)
        dis.to_parquet(self.run_dir / "disagreements.parquet", index=False)
        right = {m: float(dis[f"logloss_{m}"].mean()) for m in members}
        out["disagreements"] = {"top_matches": len(dis), "mean_logloss_on_top_disagreements": right,
                                "most_often_far_from_consensus": dis["modele_le_plus_eloigne"].value_counts().to_dict()}
        dep = intra_match_dependence(rep)
        if len(dep):
            dep.to_parquet(self.run_dir / "intra_match_dependence.parquet", index=False)
            out["intra_match_dependence"] = dep.to_dict("records")
        stab = stability_by_quarter(rep, "ensemble_cal")
        stab.to_parquet(self.run_dir / "stability_by_quarter.parquet", index=False)
        recent = stab.tail(4)["delta_log_loss_vs_marche"].mean() if len(stab) else None
        out["stability"] = {"quarters": len(stab), "recent_4q_delta_vs_market": recent,
                            "overall_delta_vs_market": float(stab["delta_log_loss_vs_marche"].mean()) if len(stab) else None}
        return out

    # ------------------------------------------------------------------ verdict
    def verdict(self, checks: list[Check], metrics: dict, sim: dict, lm: dict | None = None) -> dict:
        alpha = self.cfg["audit"]["alpha"]
        primary = self.cfg["models"]["primary_model"]
        s = self.cfg["simulation"]
        critical_fail = [c.name for c in checks if c.severity == Severity.CRITICAL and not c.passed]
        if critical_fail:
            return {"verdict": VERDICT_INVALID, "reasons": critical_fail}
        cmp = {(c["model"], c["reference"]): c for c in metrics["comparisons"]}
        vs_open = cmp[(primary, "market_open")]["delta_log_loss"]
        vs_close = cmp.get((primary, "market_close"), {}).get("delta_log_loss")
        vs_elo = cmp[(primary, "elo_logit")]["delta_log_loss"]
        prob = {
            "primary_model": primary,
            "beats_opening_market": vs_open["ci_high"] < 0,
            "delta_log_loss_vs_opening_market": vs_open,
            "beats_closing_market": bool(vs_close and vs_close["ci_high"] < 0),
            "delta_log_loss_vs_closing_market": vs_close,
            "beats_elo_baseline": vs_elo["ci_high"] < 0,
        }
        strat = pd.DataFrame(sim["strategies"])
        k = max(len(strat), 1)
        main = strat[(strat["model"] == s["primary_model"]) & (strat["odds"] == "avg")
                     & (strat["edge"] == s["primary_edge"]) & (strat["type"] == "simple")]
        fin = {"pre_declared_strategy": f"{s['primary_model']} / cotes moyennes / seuil {s['primary_edge']} / simples",
               "n_strategies_tested": k, "bonferroni_alpha": alpha / k}
        min_bets = self.cfg["audit"].get("min_bets_for_financial_claim", 300)
        null = sim.get("primary_null_test") or {}
        fin["min_bets_required"] = min_bets
        conc = (sim.get("concentration") or {}).get(f"{s['primary_model']} / simples", {})
        fin["depends_on_few_wins"] = conc.get("depends_on_few_wins")
        if len(main) and main.iloc[0].get("n_tickets", 0) and null:
            r = main.iloc[0]
            # Décision : test sous H0 « aucun avantage » (gain avec proba 1/cote), Bonferroni, taille minimale.
            # Le bootstrap du ROI sert seulement d'intervalle descriptif (peu fiable sur petits échantillons).
            enough = int(r["n_tickets"]) >= min_bets
            fin.update({"roi": r["roi"], "roi_ci": [r["roi_ci_low"], r["roi_ci_high"]], "n_bets": int(r["n_tickets"]),
                        "null_p_value": null["p_value"], "enough_bets": enough,
                        "mean_clv_log": r.get("mean_clv_log"), "clv_ci": [r.get("clv_ci_low"), r.get("clv_ci_high")],
                        "profitable_demonstrated": bool(enough and null["p_value"] < alpha / k
                                                        and not conc.get("depends_on_few_wins"))})
        else:
            fin["profitable_demonstrated"] = False
        line = {}
        if lm and lm["primary"] in lm["models"]:
            r = lm["models"][lm["primary"]]
            line = {"model": lm["primary"], "beta": r["beta"], "delta_cross_entropy_to_close":
                    r["delta_cross_entropy_to_close"], "anticipates_market": r["anticipates_market"]}
        if prob["beats_opening_market"] or fin["profitable_demonstrated"]:
            label = "AVANTAGE HISTORIQUE DÉTECTÉ (à confirmer hors période, non garanti)"
        elif line.get("anticipates_market"):
            label = "ANTICIPATION PARTIELLE DU MARCHÉ (signal informationnel, aucun avantage exploitable démontré)"
        else:
            label = VERDICT_NONE
        return {"verdict": label, "probabilistic": prob, "financial": fin, "line_movement": line}

    def run(self, silver, gold, preds, meta_log, skip_robustness: bool = False) -> tuple[StageResult, dict]:
        report_from = self.cfg["evaluation"]["first_report_season"]
        rep = preds[preds["season"] >= report_from]
        checks = self.leakage(silver, gold, preds, meta_log)
        self.log(f"[audit] métriques sur {len(rep)} matchs (saisons >= {report_from})")
        metrics = self.metrics(rep)
        robustness = {} if skip_robustness else self.robustness(gold, report_from)
        self.log("[audit] anticipation du mouvement des cotes (ouverture -> clôture)")
        lm = self.line_movement(rep)
        self.log("[audit] simulations fictives (stratégies, budget 300 €/200 €, retraits)")
        sim = self.simulation(rep)
        self.log("[audit] diagnostics : échecs, désaccords, stabilité")
        diag = self.diagnostics(rep)
        verdict = self.verdict(checks, metrics, sim, lm)
        audit = _jsonable({"verdict": verdict, "metrics": metrics, "robustness": robustness, "line_movement": lm,
                           "diagnostics": diag,
                           "simulation": {k: v for k, v in sim.items() if k != "strategies"},
                           "checks": [c.to_dict() for c in checks]})
        (self.run_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=str))
        res = StageResult("AUDITED", checks=checks, metrics={"verdict": verdict["verdict"]},
                          artifacts={"audit": str(self.run_dir / "audit.json")})
        res.alerts = [f"{c.name}: {c.detail}" for c in checks if not c.passed]
        return res, audit
