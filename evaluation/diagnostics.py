"""Diagnostics de réfutation de l'audit : concentration des gains, tranches de cotes,
analyse des échecs, désaccords entre modèles, stabilité dans le temps."""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.probability_metrics import prob_matrix, row_logloss

ODDS_BANDS = [(1.0, 1.8, "faible (<1,8)"), (1.8, 3.0, "moyenne (1,8-3)"), (3.0, 1000.0, "élevée (>=3)")]


def profit(tickets: pd.DataFrame, stake: float = 1.0) -> np.ndarray:
    return np.where(tickets["won"] == 1, stake * (tickets["odds"] - 1), -stake)


def concentration(tickets: pd.DataFrame, top_k: int = 5) -> dict:
    """Le résultat tient-il sans les meilleurs tickets ? (gains isolés)"""
    if tickets.empty:
        return {}
    p = np.sort(profit(tickets))[::-1]
    total = float(p.sum())
    n_top1 = max(1, int(np.ceil(0.01 * len(p))))
    return {"n": int(len(p)), "profit_total": total, "roi": total / len(p),
            f"profit_without_top{top_k}": float(p[top_k:].sum()),
            f"roi_without_top{top_k}": float(p[top_k:].sum() / max(len(p) - top_k, 1)),
            "share_of_gross_wins_from_top1pct": (float(p[:n_top1].sum() / p[p > 0].sum())
                                                 if (p > 0).any() else None),
            "depends_on_few_wins": bool(total > 0 and p[top_k:].sum() <= 0)}


def by_odds_band(tickets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, hi, name in ODDS_BANDS:
        t = tickets[(tickets["odds"] >= lo) & (tickets["odds"] < hi)]
        if t.empty:
            continue
        p = profit(t)
        rows.append({"tranche": name, "n": len(t), "taux_gagnant": float(t["won"].mean()),
                     "proba_modele_moy": float(t["p_model"].mean()), "cote_moy": float(t["odds"].mean()),
                     "roi": float(p.mean()),
                     "clv_moy": float(np.log(t["odds"] / t["close_odds"]).mean()) if "close_odds" in t else np.nan})
    return pd.DataFrame(rows)


def failure_analysis(rep: pd.DataFrame, model: str, top: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pires erreurs et erreurs par type de situation (favori battu, nul, équipes peu connues...)."""
    p = prob_matrix(rep, model)
    ok = ~np.isnan(p).any(axis=1)
    df = rep[ok].copy()
    p, y = p[ok], df["y"].to_numpy().astype(int)
    df["logloss"] = row_logloss(p, y)
    df["p_fav"] = p.max(axis=1)
    df["fav"] = np.array(list("HDA"))[p.argmax(axis=1)]
    worst = df.sort_values("logloss", ascending=False).head(top)[
        ["kickoff_utc", "league", "home_team", "away_team", "result", "home_goals", "away_goals",
         f"p_{model}_H", f"p_{model}_D", f"p_{model}_A", "logloss"]]
    cats = {
        "favori net (p>0,6)": df["p_fav"] > 0.6,
        "match équilibré (p_fav<0,45)": df["p_fav"] < 0.45,
        "résultat = nul": df["result"] == "D",
        "victoire extérieur": df["result"] == "A",
        "historique court (une équipe < 3 matchs)": ~df["has_min_history"].astype(bool),
        "mois d'août (début de saison)": df["kickoff_utc"].dt.month == 8,
        "mai (fin de saison)": df["kickoff_utc"].dt.month == 5,
    }
    mkt = prob_matrix(df, "market_open")
    mok = ~np.isnan(mkt).any(axis=1)
    df["logloss_market"] = np.where(mok, row_logloss(np.where(mok[:, None], mkt, 1 / 3), y), np.nan)
    rows = []
    for name, m in cats.items():
        if m.sum() == 0:
            continue
        g = df[m]
        rows.append({"situation": name, "n": int(m.sum()), "log_loss_modele": float(g["logloss"].mean()),
                     "log_loss_marche": float(g["logloss_market"].mean()),
                     "ecart_vs_marche": float((g["logloss"] - g["logloss_market"]).mean()),
                     "favori_battu": float((g["fav"] != g["result"]).mean())})
    return worst, pd.DataFrame(rows)


def disagreements(rep: pd.DataFrame, members: list[str], top: int = 20) -> pd.DataFrame:
    """Matchs où les modèles divergent le plus, avec le modèle le plus éloigné du consensus."""
    stack = np.stack([prob_matrix(rep, m) for m in members])
    mean = stack.mean(axis=0)
    dist = np.abs(stack - mean).sum(axis=2) / 2               # écart (variation totale) de chaque modèle
    gap = stack[:, :, 0].max(axis=0) - stack[:, :, 0].min(axis=0)
    out = rep[["kickoff_utc", "league", "home_team", "away_team", "result"]].copy()
    out["ecart_max_p_domicile"] = gap
    out["modele_le_plus_eloigne"] = np.array(members)[dist.argmax(axis=0)]
    for m in members:
        out[f"p_{m}_H"] = rep[f"p_{m}_H"]
    out["p_market_open_H"] = rep["p_market_open_H"]
    # Qui avait raison ? log loss par modèle sur ces matchs
    y = rep["y"].to_numpy().astype(int)
    for k, m in enumerate(members):
        out[f"logloss_{m}"] = row_logloss(stack[k], y)
    return out.sort_values("ecart_max_p_domicile", ascending=False).head(top)


def stability_by_quarter(rep: pd.DataFrame, model: str, reference: str = "market_open") -> pd.DataFrame:
    pm, pr = prob_matrix(rep, model), prob_matrix(rep, reference)
    ok = ~(np.isnan(pm).any(axis=1) | np.isnan(pr).any(axis=1))
    df = rep[ok].copy()
    y = df["y"].to_numpy().astype(int)
    df["delta"] = row_logloss(pm[ok], y) - row_logloss(pr[ok], y)
    df["trimestre"] = df["kickoff_utc"].dt.tz_localize(None).dt.to_period("Q").astype(str)
    g = df.groupby("trimestre")["delta"].agg(["size", "mean"]).reset_index()
    g.columns = ["trimestre", "n", "delta_log_loss_vs_marche"]
    return g


def intra_match_dependence(rep: pd.DataFrame) -> pd.DataFrame:
    """Combinés sur un même match : probabilité jointe (matrice des scores) contre produit naïf des
    marginales, confrontés à la fréquence observée. Montre l'erreur de « multiplier les probabilités »."""
    need = {"dc_p_H_over25", "dc_p_over25", "p_dixon_coles_H"}
    if not need.issubset(rep.columns):
        return pd.DataFrame()
    df = rep.dropna(subset=list(need) + ["home_goals"])
    over = (df["home_goals"] + df["away_goals"]) > 2.5
    rows = []
    for o, name in (("H", "domicile gagne"), ("D", "match nul"), ("A", "extérieur gagne")):
        for side, ov in (("+2,5 buts", True), ("-2,5 buts", False)):
            joint_over = df[f"dc_p_{o}_over25"]
            p_res = df[f"p_dixon_coles_{o}"]
            p_ov = df["dc_p_over25"]
            joint = joint_over if ov else p_res - joint_over
            naive = p_res * (p_ov if ov else 1 - p_ov)
            hit = ((df["result"] == o) & (over if ov else ~over)).astype(float)
            rows.append({"combiné même match": f"{name} ET {side}", "n": len(df),
                         "proba_jointe_moy": float(joint.mean()), "produit_naif_moy": float(naive.mean()),
                         "frequence_observee": float(hit.mean()),
                         "brier_jointe": float(((joint - hit) ** 2).mean()),
                         "brier_produit_naif": float(((naive - hit) ** 2).mean())})
    return pd.DataFrame(rows)
