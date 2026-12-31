"""Génération du rapport scientifique (Markdown) à partir d'objets structurés uniquement.

Le texte est produit par gabarit : aucune estimation n'est reformulée en certitude.
"""
from __future__ import annotations

import pandas as pd

MODEL_LABELS = {
    "freq": "Fréquences historiques", "elo_logit": "Elo → logit", "dixon_coles": "Dixon-Coles",
    "logreg": "Régression logistique", "lgbm": "LightGBM", "catboost": "CatBoost", "ensemble": "Ensemble (non calibré)",
    "ensemble_cal": "Ensemble calibré", "blend_market": "Ensemble calibré + marché",
    "market_open": "Marché (pré-clôture, disponible à l'horizon)",
    "market_close": "Marché à la clôture (benchmark, non disponible à l'horizon)",
}


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    if df.empty:
        return "_(vide)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _pct(x):
    return "n/d" if x is None or x != x else f"{x:+.2%}"


def build_report(manifest: dict, stages: dict, audit: dict) -> str:
    v = audit["verdict"]
    m = audit["metrics"]
    out = [f"# Rapport d'évaluation — {manifest['run_id']}\n",
           f"*Généré le {manifest['finished_at']} — horizon de prévision : {manifest.get('prediction_horizon_label', 'H-' + str(manifest['prediction_horizon_hours']))} — "
           f"code `{manifest['code_hash']}` — configuration `{manifest['config_hash']}` — "
           f"feature store `{manifest.get('feature_store_version')}`*\n",
           "> Recherche probabiliste uniquement. Aucune somme réelle n'est engagée ; les résultats financiers sont "
           "simulés sur l'historique et ne constituent pas une promesse de gain.\n",
           f"## Verdict de l'audit indépendant : **{v['verdict']}**\n"]
    if "reasons" in v:
        out.append("Contrôles critiques en échec : " + ", ".join(v["reasons"]) + "\n")
    else:
        p, f = v["probabilistic"], v["financial"]
        d = p["delta_log_loss_vs_opening_market"]
        out.append(f"- Modèle déclaré à l'avance : `{p['primary_model']}`.")
        out.append(f"- Écart de log loss vs marché pré-clôture : {d['mean']:+.4f} "
                   f"(IC 95 % [{d['ci_low']:+.4f} ; {d['ci_high']:+.4f}], négatif = meilleur que le marché). "
                   f"Avantage démontré : **{'oui' if p['beats_opening_market'] else 'non'}**.")
        if p.get("delta_log_loss_vs_closing_market"):
            dc = p["delta_log_loss_vs_closing_market"]
            out.append(f"- Vs marché de clôture : {dc['mean']:+.4f} (IC [{dc['ci_low']:+.4f} ; {dc['ci_high']:+.4f}]).")
        out.append(f"- Meilleur que la référence Elo : {'oui' if p['beats_elo_baseline'] else 'non démontré'}.")
        out.append(f"- Stratégie financière pré-déclarée ({f['pre_declared_strategy']}) : ROI {_pct(f.get('roi'))}"
                   + (f", IC 95 % [{_pct(f['roi_ci'][0])} ; {_pct(f['roi_ci'][1])}], {f['n_bets']} paris"
                      if "roi_ci" in f else "")
                   + (f", p-value sous H0 « aucun avantage » = {f['null_p_value']:.3f}" if "null_p_value" in f else "")
                   + (f", CLV moyenne {f['mean_clv_log']:+.4f}" if f.get("mean_clv_log") is not None else "")
                   + (f" — échantillon insuffisant (< {f['min_bets_required']} paris)" if f.get("enough_bets") is False
                      else "")
                   + f". Rentabilité démontrée (Bonferroni sur {f['n_strategies_tested']} stratégies) : "
                   f"**{'oui' if f['profitable_demonstrated'] else 'non'}**.\n")
        lmv = v.get("line_movement") or {}
        if lmv:
            b = lmv["beta"]
            out.append(f"- Anticipation du mouvement des cotes (`{lmv['model']}`) : β = {b['mean']:+.4f} "
                       f"(IC [{b['ci_low']:+.4f} ; {b['ci_high']:+.4f}]) — "
                       f"**{'oui' if lmv['anticipates_market'] else 'non'}**.\n")

    out.append("## 1. Données\n")
    ds = stages["DATA"]["metrics"]
    out.append(f"- {ds['n_matches']} matchs, du {ds['date_min'][:10]} au {ds['date_max'][:10]} "
               f"(source : football-data.co.uk, {len(ds['raw_files'])} fichiers bruts hachés SHA-256).")
    out.append(f"- Couverture xG : {ds['xg_coverage']:.1%} → variables xG non évaluables sur cet historique.")
    out.append("- Compositions, blessures, météo : non intégrées (pas de source horodatée historiquement).\n")
    fails = [c for c in stages["DATA"]["checks"] if not c["passed"]]
    if fails:
        out.append("Avertissements de qualité :\n")
        out.append(md_table(pd.DataFrame(fails)[["name", "severity", "detail"]]))

    out.append(f"\n## 2. Qualité probabiliste hors échantillon ({m['n_common_market']} matchs avec cotes disponibles)\n")
    t = pd.DataFrame(m["table"]).T.reset_index().rename(columns={"index": "modèle"})
    t["modèle"] = t["modèle"].map(lambda x: MODEL_LABELS.get(x, x))
    out.append(md_table(t[["modèle", "log_loss", "brier", "rps", "accuracy", "ece", "mean_p_draw", "obs_draw_rate"]]))
    out.append("\nLa log loss, le Brier et le RPS sont à minimiser. L'exactitude (accuracy) est donnée à titre "
               "indicatif : elle ne mesure ni la calibration ni la rentabilité.\n")

    out.append("\n### Comparaisons appariées (bootstrap par semaines)\n")
    rows = [{"modèle": c["model"], "référence": c["reference"], "Δ log loss": c["delta_log_loss"]["mean"],
             "IC bas": c["delta_log_loss"]["ci_low"], "IC haut": c["delta_log_loss"]["ci_high"],
             "Δ RPS": c["delta_rps"]["mean"]} for c in m["comparisons"]]
    out.append(md_table(pd.DataFrame(rows)))
    if m.get("derived_markets"):
        out.append("\n### Marché dérivé : plus de 2,5 buts\n")
        out.append(md_table(pd.DataFrame(m["derived_markets"]).T.reset_index()))

    lm = audit.get("line_movement") or {}
    if lm.get("models"):
        out.append("\n### Anticipation du mouvement des cotes (pré-clôture → clôture)\n")
        out.append(f"Modèle déclaré à l'avance : `{lm['primary']}`. β > 0 : le marché bouge dans le sens du désaccord "
                   "du modèle. Δ entropie croisée < 0 : ouverture + modèle prédit mieux la clôture que l'ouverture seule "
                   "(poids appris sur les blocs antérieurs).\n\n")
        rows = [{"modèle": k, "β": v["beta"]["mean"], "β IC bas": v["beta"]["ci_low"], "β IC haut": v["beta"]["ci_high"],
                 "bonne direction": v["direction_hit_rate"].get("mean", float("nan")),
                 "Δ CE clôture": v["delta_cross_entropy_to_close"]["mean"],
                 "Δ CE IC haut": v["delta_cross_entropy_to_close"]["ci_high"],
                 "poids modèle": v["mean_model_weight"], "anticipe": "oui" if v["anticipates_market"] else "non"}
                for k, v in lm["models"].items()]
        out.append(md_table(pd.DataFrame(rows)))

    r = audit.get("robustness") or {}
    if r:
        out.append("\n## 3. Ablation (retrait d'un groupe de variables)\n")
        out.append("Δ > 0 : retirer le groupe dégrade la prévision (groupe utile).\n\n")
        out.append(md_table(pd.DataFrame(r["ablation"])))
        out.append("\n## 4. Stress tests\n")
        st = pd.DataFrame(r["stress"])[["test", "model", "mean", "ci_low", "ci_high", "n"]]
        out.append(md_table(st.rename(columns={"mean": "Δ log loss"})))

    sim = audit["simulation"]
    out.append("\n## 5. Simulation fictive\n")
    out.append("Le tableau complet des stratégies (simples, combinés et mixtes, variantes de cotes et seuils) "
               "se trouve dans `strategies.parquet` et dans le dashboard. Les combinés n'associent que des matchs "
               "distincts ; leur probabilité est le produit des probabilités, une hypothèse d'indépendance "
               "approximative.\n")
    for k, b in (sim.get("bankroll") or {}).items():
        out.append(f"- Capital ({k}) : final {b['final_bankroll']:.1f} pour 100, drawdown max "
                   f"{b['max_drawdown_pct']:.1%}, ruine : {'oui' if b['ruined'] else 'non'}.")
    mc = sim.get("monte_carlo") or {}
    if mc:
        out.append("\nSensibilité aux hypothèses de probabilité (Kelly fractionnaire, mêmes paris) :\n")
        out.append(md_table(pd.DataFrame(mc["sensitivity_kelly"]).T.reset_index().rename(columns={"index": "vérité"})))

    bud = sim.get("budget") or {}
    if bud.get("rows"):
        out.append(f"\n### Budget fictif : capital {bud['capital']:.0f} € dont {bud['preserved']:.0f} € préservés, "
                   f"budget de risque {bud['risk_budget']:.0f} €\n")
        b = pd.DataFrame(bud["rows"])
        b = b[b["withdraw_share"] == 0.5] if (b["withdraw_share"] == 0.5).any() else b
        keep = ["model", "tickets", "stake", "withdraw_share", "historique_n_bets", "historique_net_result",
                "historique_withdrawn", "historique_exhausted", "mc_prob_budget_exhausted", "mc_net_median",
                "mc_prob_net_loss"]
        out.append("Règle de retrait de 50 % (les variantes 0 % et 100 % sont dans le dashboard). Résultat net = capital "
                   "exposé + bénéfices retirés − 200 €. « Épuisé » = le budget ne permet plus de payer la mise ; avec un "
                   "retrait de 100 %, le budget finit toujours épuisé puisque seules les pertes restent en jeu, même "
                   "si le résultat net est positif.\n\n")
        out.append(md_table(b[[c for c in keep if c in b]].rename(columns={
            "withdraw_share": "retrait", "historique_n_bets": "paris", "historique_net_result": "net historique",
            "historique_withdrawn": "retiré", "historique_exhausted": "épuisé (hist.)",
            "mc_prob_budget_exhausted": "P(épuisement)", "mc_net_median": "net médian (MC)",
            "mc_prob_net_loss": "P(perte)"}), "{:.2f}"))
    if sim.get("odds_bands"):
        out.append("\n### Résultats par tranche de cotes\n")
        out.append(md_table(pd.DataFrame(sim["odds_bands"])))
    if sim.get("concentration"):
        out.append("\n### Dépendance à quelques gros gains\n")
        out.append(md_table(pd.DataFrame(sim["concentration"]).T.reset_index().rename(columns={"index": "stratégie"})))

    dg = audit.get("diagnostics") or {}
    if dg:
        out.append("\n## 5 bis. Pourquoi les prévisions échouent, désaccords, stabilité\n")
        for k, v in dg.items():
            if k.startswith("errors_by_situation_"):
                out.append(f"\n**Erreurs par situation — `{k.replace('errors_by_situation_', '')}`** "
                           "(écart > 0 : moins bon que le marché)\n\n")
                out.append(md_table(pd.DataFrame(v)))
        d = dg.get("disagreements", {})
        if d:
            out.append(f"\n**Désaccords entre modèles** — sur les {d['top_matches']} matchs les plus disputés, "
                       "log loss moyenne de chaque modèle (plus bas = avait raison) : "
                       + ", ".join(f"{m} {v:.3f}" for m, v in d["mean_logloss_on_top_disagreements"].items())
                       + ". Modèle le plus souvent isolé : "
                       + ", ".join(f"{m} ({n})" for m, n in d["most_often_far_from_consensus"].items()) + ".\n")
        if dg.get("intra_match_dependence"):
            out.append("\n**Combinés sur un même match** — probabilité jointe (matrice des scores) contre produit naïf "
                       "des probabilités, confrontés à la fréquence observée (Brier : plus bas = mieux)\n\n")
            out.append(md_table(pd.DataFrame(dg["intra_match_dependence"])))
        st = dg.get("stability", {})
        if st.get("quarters"):
            out.append(f"\n**Stabilité** — écart moyen de l'ensemble avec le marché : {st['overall_delta_vs_market']:+.4f} "
                       f"sur {st['quarters']} trimestres ; 4 derniers trimestres : {st['recent_4q_delta_vs_market']:+.4f}.\n")

    out.append("\n## 6. Contrôles de fuite et invariants\n")
    ck = pd.DataFrame(audit["checks"])[["name", "passed", "detail"]]
    out.append(md_table(ck))

    out.append("\n## 7. Limites\n")
    out.append("""- Horodatage des cotes pré-clôture **estimé** (règle mardi/vendredi de Football-Data) ; les heures de coup d'envoi avant 2019/20 sont estimées à 15h.
- Délai de publication des résultats supposé (2h30) ; aucune révision statistique postérieure n'est tracée par la source.
- Ni xG historique, ni compositions, ni blessures, ni météo : les variables les plus informatives à H-1 manquent.
- Les cotes moyennes ne sont pas forcément exécutables (limites de mise, retards, comptes restreints) ; la variante « max » est irréaliste.
- Plusieurs stratégies sont testées : toute stratégie autre que celle déclarée à l'avance est exploratoire.
- Combinés : probabilité = produit des probabilités (matchs distincts) ; la dépendance entre matchs d'une même journée est ignorée.
- Les performances passées ne préjugent pas des performances futures ; les marchés s'adaptent.
""")
    return "\n".join(out)
