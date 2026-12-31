"""Dashboard de recherche (lecture seule des artefacts d'un run).

Lancement :  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.picks import confidence_table, latest_live, rank_picks, reference_history, render  # noqa: E402
from agents.report import MODEL_LABELS  # noqa: E402
from core import config as C  # noqa: E402

RUNS = C.REPORTS / "runs"
st.set_page_config(page_title="Sports AI Research Lab", layout="wide")


@st.cache_data
def load_run(path: str) -> dict:
    p = Path(path)
    data = {"manifest": json.loads((p / "manifest.json").read_text()),
            "stages": json.loads((p / "stages.json").read_text())}
    if (p / "audit.json").exists():
        data["audit"] = json.loads((p / "audit.json").read_text())
    for name in ("predictions", "calibration", "metrics_by_season", "metrics_by_league", "ablation",
                 "stress_tests", "strategies", "primary_bets", "meta_log", "line_movement", "budget",
                 "odds_bands", "disagreements", "stability_by_quarter", "errors_by_situation_blend_market",
                 "errors_by_situation_ensemble_cal", "worst_errors_ensemble_cal", "intra_match_dependence"):
        f = p / f"{name}.parquet"
        if f.exists():
            data[name] = pd.read_parquet(f)
    return data


runs = sorted([d for d in RUNS.glob("*") if (d / "manifest.json").exists()], reverse=True)
if not runs:
    st.warning("Aucun run trouvé. Lancer : `python -m agents.orchestrator`")
    st.stop()
run_dir = st.sidebar.selectbox("Run", runs, format_func=lambda d: d.name)
D = load_run(str(run_dir))
man = D["manifest"]
st.sidebar.markdown(f"**État final :** `{man.get('final_state')}`  \n**Horizon :** {man.get('prediction_horizon_label', 'H-' + str(man['prediction_horizon_hours']))}"
                    f"  \n**Code :** `{man['code_hash']}`  \n**Config :** `{man['config_hash']}`")
st.sidebar.caption("Recherche probabiliste. Aucune mise réelle. Les gains simulés ne sont pas des promesses de revenus.")

st.title("Sports AI Research Lab")
if "audit" not in D:
    st.error("Run incomplet : pas d'audit. Voir les transitions dans l'onglet Traçabilité.")
audit = D.get("audit", {})
verdict = audit.get("verdict", {})
if verdict:
    st.subheader(f"Verdict de l'audit : {verdict['verdict']}")

# ------------------------------------------------------------------ pronostics du jour
with st.expander("🎯 Pronostics des matchs à venir", expanded=True):
    pred = latest_live()
    if pred is None:
        st.write("Aucune prévision. Lancer : `./lancer.sh`")
    else:
        table = confidence_table(reference_history())
        st.markdown(render(rank_picks(pred, table), table))

tabs = st.tabs(["Métriques", "Calibration", "Matchs", "Robustesse", "Mouvement des cotes", "Simulation",
                "Traçabilité", "Prochains matchs"])

# ------------------------------------------------------------------ métriques
with tabs[0]:
    if verdict and "probabilistic" in verdict:
        p, f = verdict["probabilistic"], verdict["financial"]
        d = p["delta_log_loss_vs_opening_market"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Δ log loss vs marché (modèle principal)", f"{d['mean']:+.5f}",
                  help="Négatif = meilleur que le marché pré-clôture")
        c1.caption(f"IC 95 % [{d['ci_low']:+.4f} ; {d['ci_high']:+.4f}]"
                   + (" — contient 0 : pas de différence démontrée" if d["ci_low"] <= 0 <= d["ci_high"] else ""))
        c2.metric("Avantage probabiliste démontré", "oui" if p["beats_opening_market"] else "non")
        c3.metric("Rentabilité simulée démontrée", "oui" if f["profitable_demonstrated"] else "non",
                  help=f"Bonferroni sur {f['n_strategies_tested']} stratégies")
    if audit:
        t = pd.DataFrame(audit["metrics"]["table"]).T
        t.index = [MODEL_LABELS.get(i, i) for i in t.index]
        st.markdown(f"**Hors échantillon — {audit['metrics']['n_common_market']} matchs** (log loss, Brier, RPS : plus bas = mieux)")
        # Le marché de clôture n'est pas disponible à l'horizon : exclu du « meilleur » surligné.
        bench = MODEL_LABELS["market_close"]
        usable = [i for i in t.index if i != bench]

        def _best(col):
            best = col[usable].min()
            return ["background-color: #cfe8cf" if (i != bench and v == best) else "" for i, v in col.items()]

        st.dataframe(t[["log_loss", "brier", "rps", "accuracy", "ece"]].style.format("{:.4f}")
                     .apply(_best, subset=["log_loss", "brier", "rps"]), width="stretch")
        st.caption("Surligné : meilleur modèle disponible à l'horizon. La ligne « clôture » est une borne de "
                   "référence (information postérieure à l'instant de prévision).")
        cmp = pd.DataFrame([{"modèle": c["model"], "référence": c["reference"], **{
            f"Δ logloss {k}": v for k, v in c["delta_log_loss"].items() if k in ("mean", "ci_low", "ci_high")}}
            for c in audit["metrics"]["comparisons"]])
        st.markdown("**Comparaisons appariées** (bootstrap par semaines)")
        st.dataframe(cmp, width="stretch")

# ------------------------------------------------------------------ calibration
with tabs[1]:
    if "calibration" in D:
        cal = D["calibration"]
        models = st.multiselect("Modèles", sorted(cal["model"].unique()),
                                default=[m for m in ("blend_market", "market_open", "lgbm") if m in set(cal["model"])])
        sub = cal[cal["model"].isin(models)]
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray") \
            .encode(x="x", y="y")
        for col, (o, name) in zip(st.columns(3), (("H", "Domicile"), ("D", "Nul"), ("A", "Extérieur"))):
            pts = alt.Chart(sub[sub["outcome"] == o]).mark_line(point=True).encode(
                x=alt.X("mean_pred", title="Probabilité annoncée", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("observed", title="Fréquence observée", scale=alt.Scale(domain=[0, 1])),
                color="model", tooltip=["model", "n", "mean_pred", "observed", "ci_low", "ci_high"])
            col.altair_chart((diag + pts).properties(height=300, title=name), width="stretch")
        st.caption("Une courbe proche de la diagonale indique des probabilités bien calibrées. "
                   "Les tranches avec peu de matchs (voir n) sont bruitées.")

# ------------------------------------------------------------------ matchs
with tabs[2]:
    if "predictions" in D:
        pr = D["predictions"]
        c1, c2, c3 = st.columns(3)
        lg = c1.selectbox("Championnat", sorted(pr["league"].unique()))
        ss = c2.selectbox("Saison", sorted(pr["season"].unique(), reverse=True))
        sub = pr[(pr["league"] == lg) & (pr["season"] == ss)]
        team = c3.selectbox("Équipe", ["(toutes)"] + sorted(set(sub["home_team"]) | set(sub["away_team"])))
        if team != "(toutes)":
            sub = sub[(sub["home_team"] == team) | (sub["away_team"] == team)]
        sub = sub.sort_values("kickoff_utc", ascending=False)
        labels = sub.apply(lambda r: f"{r['kickoff_utc']:%Y-%m-%d} {r['home_team']} – {r['away_team']} "
                                     f"({int(r['home_goals'])}-{int(r['away_goals'])})", axis=1)
        pick = st.selectbox("Match", sub.index, format_func=lambda i: labels[i])
        r = pr.loc[pick]
        models = ["freq", "elo_logit", "dixon_coles", "logreg", "lgbm", "ensemble", "ensemble_cal", "blend_market",
                  "market_open", "market_close"]
        tbl = pd.DataFrame({MODEL_LABELS[m]: [r[f"p_{m}_{o}"] for o in "HDA"] for m in models},
                           index=["Domicile", "Nul", "Extérieur"]).T
        st.dataframe(tbl.style.format("{:.1%}"), width="stretch")
        c1, c2, c3 = st.columns(3)
        c1.metric("Désaccord entre modèles", f"{r['uncertainty_disagreement']:.3f}")
        c2.metric("Écart max P(domicile)", f"{r['uncertainty_max_gap_home']:.1%}")
        c3.metric("Résultat", r["result"])
        st.markdown(f"**Scores les plus probables (Dixon-Coles)** : {r.get('dc_top_scores', 'n/d')}  \n"
                    f"**P(+2,5 buts)** : {r.get('dc_p_over25', np.nan):.1%} (marché : {r['mkt_p_over25']:.1%})  \n"
                    f"**Variables les plus influentes (logit dom. vs ext.)** : `{r.get('logreg_explanation', 'n/d')}`  \n"
                    f"**Bloc d'entraînement** : {r['block_id']} — {int(r['n_train'])} matchs, coupure "
                    f"{pd.Timestamp(r['train_cutoff']):%Y-%m-%d %H:%M} UTC ; prévision figée à "
                    f"{pd.Timestamp(r['prediction_time']):%Y-%m-%d %H:%M} UTC")
        # Situations comparables : fréquence observée des matchs ayant une proba domicile voisine.
        ph = r["p_blend_market_H"]
        near = pr[(pr["p_blend_market_H"] - ph).abs() < 0.025]
        st.caption(f"Situations comparables (P(domicile) du modèle principal à ±2,5 pts de {ph:.1%}) : "
                   f"{len(near)} matchs, victoire à domicile observée {np.mean(near['result'] == 'H'):.1%}.")

# ------------------------------------------------------------------ robustesse
with tabs[3]:
    for key, title in (("metrics_by_season", "Par saison"), ("metrics_by_league", "Par championnat")):
        if key in D:
            st.markdown(f"**{title}**")
            by = "season" if key.endswith("season") else "league"
            st.dataframe(D[key].pivot(index=by, columns="model", values="log_loss").style.format("{:.4f}"),
                         width="stretch")
    if "ablation" in D:
        st.markdown("**Ablation** — Δ log loss quand on retire le groupe (> 0 : le groupe est utile)")
        st.dataframe(D["ablation"], width="stretch")
    if "stress_tests" in D:
        st.markdown("**Stress tests** — Δ log loss vs conditions normales (> 0 : dégradation)")
        st.dataframe(D["stress_tests"], width="stretch")
    for key, title in (("errors_by_situation_ensemble_cal", "Erreurs par situation (ensemble sans marché)"),
                       ("disagreements", "Matchs où les modèles divergent le plus"),
                       ("intra_match_dependence", "Combinés sur un même match : probabilité jointe vs produit naïf"),
                       ("stability_by_quarter", "Écart avec le marché par trimestre (ensemble sans marché)"),
                       ("worst_errors_ensemble_cal", "Pires erreurs (ensemble sans marché)")):
        if key in D and len(D[key]):
            st.markdown(f"**{title}**")
            st.dataframe(D[key], width="stretch")
    if "meta_log" in D:
        st.markdown("**Paramètres d'ensemble et de calibration par bloc** (ajustés sur blocs antérieurs)")
        st.dataframe(D["meta_log"], width="stretch")

# ------------------------------------------------------------------ mouvement des cotes
with tabs[4]:
    lm = audit.get("line_movement") or {}
    if not lm.get("models"):
        st.info("Analyse absente de ce run (runs antérieurs à son introduction).")
    else:
        st.markdown("Le marché bouge entre le relevé pré-clôture et la clôture. Si le désaccord du modèle avec le "
                    "prix d'ouverture annonce **la direction** de ce mouvement, le modèle contient une information "
                    "que le marché n'avait pas encore intégrée.")
        rows = pd.DataFrame([{"modèle": k, "β": v["beta"]["mean"], "β IC bas": v["beta"]["ci_low"],
                              "β IC haut": v["beta"]["ci_high"],
                              "bonne direction": v["direction_hit_rate"].get("mean"),
                              "Δ entropie croisée vers clôture": v["delta_cross_entropy_to_close"]["mean"],
                              "Δ IC haut": v["delta_cross_entropy_to_close"]["ci_high"],
                              "poids du modèle": v["mean_model_weight"],
                              "anticipe": "oui" if v["anticipates_market"] else "non"}
                             for k, v in lm["models"].items()])
        st.dataframe(rows, width="stretch")
        st.caption(f"Modèle déclaré à l'avance : {lm['primary']}. β : part du désaccord que le marché rattrape. "
                   "Δ entropie croisée < 0 : ouverture + modèle prédit mieux la clôture que l'ouverture seule.")
        if "line_movement" in D:
            det = D["line_movement"]
            mdl = st.selectbox("Modèle", sorted(det["model"].unique()),
                               index=sorted(det["model"].unique()).index(lm["primary"])
                               if lm["primary"] in set(det["model"]) else 0)
            sub_ = det[det["model"] == mdl]
            st.altair_chart(alt.Chart(sub_).mark_bar().encode(
                x=alt.X("bin:N", title="Signal domicile (modèle − ouverture)", sort=None),
                y=alt.Y("mean_move:Q", title="Mouvement moyen P(domicile) jusqu'à la clôture"),
                tooltip=["bin", "n", "mean_signal", "mean_move"]).properties(height=300), width="stretch")

# ------------------------------------------------------------------ simulation
with tabs[5]:
    st.info("Simulation fictive sur données historiques. Aucun pari réel n'est ni ne peut être exécuté par ce système.")
    if "strategies" in D:
        s = D["strategies"]
        c1, c2, c3 = st.columns(3)
        fm = c1.multiselect("Modèle", sorted(s["model"].unique()), default=sorted(s["model"].unique()))
        fo = c2.multiselect("Cotes", sorted(s["odds"].unique()), default=["avg"])
        ft = c3.multiselect("Type", sorted(s["type"].unique()), default=sorted(s["type"].unique()))
        view = s[s["model"].isin(fm) & s["odds"].isin(fo) & s["type"].isin(ft)]
        cols = ["model", "odds", "edge", "type", "n_tickets", "hit_rate", "avg_odds", "roi", "roi_ci_low",
                "roi_ci_high", "max_drawdown_units", "longest_losing_streak", "mean_clv_log", "clv_ci_low", "clv_ci_high"]
        st.dataframe(view[[c for c in cols if c in view]], width="stretch")
        st.caption("Taux de tickets gagnants, rendement, volatilité et drawdown sont distincts : aucun ne remplace "
                   "les autres. La variante « max » utilise le meilleur prix du marché, rarement exécutable.")
    sim = audit.get("simulation", {})
    if sim.get("bankroll"):
        paths = pd.concat([pd.DataFrame({"jour": range(len(b["path"])), "capital": b["path"], "mise": k})
                           for k, b in sim["bankroll"].items()])
        st.altair_chart(alt.Chart(paths).mark_line().encode(x="jour", y="capital", color="mise")
                        .properties(height=300, title="Capital fictif — stratégie pré-déclarée"),
                        width="stretch")
    if sim.get("monte_carlo"):
        st.markdown("**Monte-Carlo : sensibilité à la « vraie » probabilité** (si le marché a raison, la stratégie perd)")
        st.dataframe(pd.DataFrame(sim["monte_carlo"]["sensitivity_kelly"]).T, width="stretch")
        st.markdown("**Bootstrap des journées historiques**")
        st.dataframe(pd.DataFrame({k: v for k, v in sim["monte_carlo"].items() if k.startswith("bootstrap")}).T,
                     width="stretch")

    st.markdown("---")
    st.markdown("### Budget fictif : 300 € dont 100 € préservés, 200 € de budget de risque")
    st.caption("Simulation uniquement. « Retrait » = part de chaque bénéfice journalier mise de côté définitivement.")
    if "budget" in D and len(D["budget"]):
        bd = D["budget"]
        cols = ["model", "tickets", "stake", "withdraw_share", "historique_n_bets", "historique_net_result",
                "historique_withdrawn", "historique_exhausted", "mc_prob_budget_exhausted",
                "mc_median_days_to_exhaustion", "mc_net_p05", "mc_net_median", "mc_net_p95", "mc_prob_net_loss"]
        st.dataframe(bd[[c for c in cols if c in bd]], width="stretch")
    if "odds_bands" in D and len(D["odds_bands"]):
        st.markdown("**Par tranche de cotes**")
        st.dataframe(D["odds_bands"], width="stretch")
    st.markdown("**Simulateur : capital restant après une série de défaites**")
    c1, c2, c3 = st.columns(3)
    budget_eur = c1.slider("Budget de risque (€)", 50, 200, 200, 10)
    stake_eur = c2.slider("Mise fixe (€)", 5, 100, 10, 5)
    losses = c3.slider("Défaites consécutives", 1, 20, 5, 1)
    left = budget_eur - stake_eur * losses
    st.metric("Capital restant", f"{max(left, 0)} €",
              help="Mises fixes, sans gain intermédiaire. Les 100 € préservés ne sont jamais misés.")
    if left < stake_eur:
        st.warning(f"Budget épuisé : plus de quoi payer une mise après {budget_eur // stake_eur} défaites.")
    p_loss = st.slider("Probabilité de perdre un pari (ex. cote ~2,5 → ~0,6)", 0.3, 0.95, 0.6, 0.05)
    st.caption(f"Probabilité de {losses} défaites consécutives sur {losses} paris : {p_loss ** losses:.2%} "
               "(sur une longue série, la probabilité d'observer au moins une telle séquence est bien plus élevée).")

# ------------------------------------------------------------------ traçabilité
with tabs[6]:
    st.markdown("**Transitions d'état**")
    st.dataframe(pd.DataFrame(man.get("transitions", [])), width="stretch")
    for name, stage in D["stages"].items():
        with st.expander(f"Contrôles — {name} ({'OK' if stage['ok'] else 'ÉCHEC'})"):
            ck = pd.DataFrame(stage["checks"])
            if len(ck):
                ck["passed"] = ck["passed"].astype(str).eq("True")
                ck["value"] = ck["value"].astype(str)
            st.dataframe(ck, width="stretch")
    with st.expander("Manifeste (versions, configuration)"):
        st.json({k: v for k, v in man.items() if k != "transitions"})
    report = run_dir / "report.md"
    if report.exists():
        st.download_button("Télécharger le rapport (Markdown)", report.read_text(encoding="utf-8"), "report.md")

# ------------------------------------------------------------------ prochains matchs (mode live)
with tabs[7]:
    live_dir = C.REPORTS / "live"
    st.info("Probabilités de recherche. L'audit historique n'a démontré aucun avantage sur le marché : "
            "ce ne sont pas des conseils de pari.")
    runs_live = sorted([d for d in live_dir.glob("*_*") if (d / "predictions.parquet").exists()], reverse=True)
    if not runs_live:
        st.write("Aucune prévision. Lancer : `python -m agents.live predict`")
    else:
        lr = st.selectbox("Prévision", runs_live, format_func=lambda d: d.name)
        lman = json.loads((lr / "manifest.json").read_text())
        lp = pd.read_parquet(lr / "predictions.parquet")
        st.markdown(f"Instant de prévision : **{lman['prediction_time']}** — mode `{lman['mode']}` — "
                    f"{lman['n_fixtures']} matchs — poids du marché : {lman['meta']['market_weight']}")
        show = pd.DataFrame({
            "coup d'envoi (UTC)": lp["kickoff_utc"].dt.strftime("%a %d/%m %H:%M"), "championnat": lp["league"],
            "match": lp["home_team"] + " – " + lp["away_team"],
            **{f"principal {o}": lp[f"p_blend_market_{o}"] for o in "HDA"},
            **{f"marché {o}": lp[f"p_market_open_{o}"] for o in "HDA"},
            **{f"sans marché {o}": lp[f"p_ensemble_cal_{o}"] for o in "HDA"},
            "désaccord": lp["uncertainty_disagreement"], "scores probables": lp["dc_top_scores"]})
        st.dataframe(show.style.format({c: "{:.0%}" for c in show.columns if c[-1] in "HDA" and " " in c}
                                       | {"désaccord": "{:.3f}"}, na_rep="n/d"), width="stretch")
    sc = live_dir / "scorecard.json"
    if sc.exists():
        card = json.loads(sc.read_text())
        st.markdown(f"**Suivi des prévisions passées** — {card.get('pending', 0)} en attente de résultat")
        for mode in ("live", "as_of"):
            if mode in card:
                st.markdown(f"*{mode}* — {card[mode]['n']} matchs — {card[mode]['note']}")
                status = card[mode].get("status")
                if status:
                    {"alert": st.error, "candidate": st.success}.get(status["code"], st.info)(
                        f"Statut : {status['label']}")
                if card[mode].get("weekly"):
                    wk = pd.DataFrame(card[mode]["weekly"]).set_index("week")
                    st.caption("Écart cumulé de log loss avec le marché (négatif = mieux que le marché)")
                    st.line_chart(wk[["cum_delta_blend", "cum_delta_ensemble"]].rename(
                        columns={"cum_delta_blend": "principal − marché",
                                 "cum_delta_ensemble": "ensemble − marché"}))
                st.dataframe(pd.DataFrame(card[mode]["table"]).T[["n", "log_loss", "brier", "rps", "accuracy"]],
                             width="stretch")
