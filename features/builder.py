"""Construction de la couche GOLD : variables calculées *au moment de la prévision*.

Moteur événementiel : deux types d'événements, triés dans le temps :
  - `result`  : publication d'un résultat (t = result_published_at) -> met à jour les états ;
  - `predict` : moment de prévision d'un match (t = kickoff - horizon) -> fige les variables.
À égalité d'horodatage, le résultat est traité d'abord (publié <= instant de prévision : autorisé).
Par construction, aucune information publiée après l'instant de prévision n'est lue ; ce
point est vérifié indépendamment par les tests de troncature de `evaluation/leakage_checks.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.form import FormState
from features.market_features import market_columns
from features.pi_ratings import PiRatings
from features.season_stakes import SeasonStakes
from features.team_strength import EloState

# Registre des variables par groupe (sert à la sélection, à l'ablation et aux contrôles de fuite).
def feature_groups(windows: list[int]) -> dict[str, list[str]]:
    g: dict[str, list[str]] = {
        "elo": ["home_elo", "away_elo", "elo_diff", "elo_exp_home"],
        "form_goals": [], "form_shots": [], "form_points": [],
        "venue_form": ["home_venue_gf", "home_venue_ga", "away_venue_gf", "away_venue_ga", "diff_venue_gd"],
        "rest": ["home_rest_days", "away_rest_days", "diff_rest_days"],
        "season_context": ["home_n_season", "away_n_season"],
        # +1 = promu cette saison, -1 = relégué, 0 = même division, NaN = équipe jamais vue
        "promotion": ["home_tier_move", "away_tier_move"],
        # Pi-ratings (note domicile de l'équipe qui reçoit, note extérieur du visiteur, écart de buts attendu)
        "pi_ratings": ["home_pi_home", "away_pi_away", "diff_pi"],
        # Enjeu sportif reconstruit à partir des résultats publiés
        "season_stakes": [f"{s}_{v}" for s in ("home", "away") for v in
                          ("games_left", "gap_top", "releg_margin", "title_alive", "releg_threat", "dead_rubber")]
                         + ["diff_gap_top", "diff_releg_margin"],
        "xg": ["home_xgf5", "home_xga5", "away_xgf5", "away_xga5"],
        "market": ["mkt_p_H", "mkt_p_D", "mkt_p_A"],
    }
    for n in windows:
        for side in ("home", "away"):
            g["form_goals"] += [f"{side}_gf{n}", f"{side}_ga{n}"]
            g["form_shots"] += [f"{side}_sotf{n}", f"{side}_sota{n}"]
            g["form_points"] += [f"{side}_pts{n}"]
        g["form_goals"].append(f"diff_gd{n}")
        g["form_shots"].append(f"diff_sotd{n}")
        g["form_points"].append(f"diff_pts{n}")
    return g


DEFAULT_GROUPS = ["elo", "form_goals", "form_shots", "form_points", "venue_form", "rest", "season_context"]
# Colonnes qui ne doivent JAMAIS servir de variable (informations postérieures à l'horizon).
FORBIDDEN_FEATURE_PREFIXES = ("bench_", "odds_close")
FORBIDDEN_FEATURE_COLUMNS = {"result", "result_status", "home_goals", "away_goals", "y", "home_shots",
                             "away_shots", "home_sot", "away_sot", "home_xg", "away_xg"}
TARGET_COLUMNS = ["result", "home_goals", "away_goals", "y"]


def forbidden_features(columns: list[str]) -> list[str]:
    return [c for c in columns if c in FORBIDDEN_FEATURE_COLUMNS or c.startswith(FORBIDDEN_FEATURE_PREFIXES)]


def prediction_times(df: pd.DataFrame, pred_cfg: dict) -> pd.Series:
    """Instant de prévision de chaque match.

    - mode `fixed` : coup d'envoi - N heures (ex. H-1) ;
    - mode `preclosing_collection` : instant (estimé) du relevé des cotes pré-clôture, c.-à-d. le
      premier moment où le prix « d'ouverture » est connu ; repli à H-N si ce relevé manque.
      Sert à tester si le modèle anticipe le mouvement des cotes jusqu'à la clôture.
    """
    if pred_cfg.get("mode", "fixed") == "preclosing_collection":
        fallback = df["kickoff_utc"] - pd.Timedelta(hours=pred_cfg.get("fallback_hours_before_kickoff", 24))
        pt = df["odds_pre_published_at"].where(df["odds_pre_published_at"].notna(), fallback)
    else:
        pt = df["kickoff_utc"] - pd.Timedelta(hours=pred_cfg["horizon_hours_before_kickoff"])
    # Mode « live » : la prévision des matchs à venir est produite maintenant (instant imposé).
    if "forced_prediction_time" in df.columns:
        pt = df["forced_prediction_time"].where(df["forced_prediction_time"].notna(), pt)
    return pt


def build_gold(silver: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fcfg = cfg["features"]
    df = silver.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    df["prediction_time"] = prediction_times(df, cfg["prediction"])

    first_season = df.groupby("league")["season"].min().to_dict()
    league_meta = cfg["data"].get("league_meta", {})
    elo = EloState.from_config(fcfg["elo"], first_season, league_meta)
    pi = PiRatings.from_config(fcfg.get("pi", {}), league_meta, fcfg["elo"].get("pool", "league"))
    stakes = SeasonStakes(fcfg.get("stakes", {}).get("relegation_spots", {}),
                          fcfg.get("stakes", {}).get("default_relegation_spots", 3))
    country = {lg: m.get("country", lg) for lg, m in league_meta.items()}
    tier = {lg: int(m.get("tier", 1)) for lg, m in league_meta.items()}
    last_tier: dict[tuple, tuple] = {}     # (pays, équipe) -> (saison, division) la plus récente
    tier_move: dict[tuple, float] = {}     # (pays, équipe, saison) -> mouvement

    def move(lg, team, season):
        key = (country.get(lg, lg), team, season)
        if key not in tier_move:
            prev = last_tier.get(key[:2])
            cur = tier.get(lg, 1)
            if prev is None:
                tier_move[key] = np.nan
            else:
                tier_move[key] = float(np.sign(prev[1] - cur)) if prev[0] != season else 0.0
            last_tier[key[:2]] = (season, cur)
        return tier_move[key]
    form = FormState(fcfg["form_windows"], fcfg["venue_window"], fcfg["rest_cap_days"])

    played = df["result_status"].eq("observed").to_numpy()
    events = [(t, 1, i) for i, t in enumerate(df["prediction_time"])]
    events += [(t, 0, i) for i, t in enumerate(df["result_published_at"]) if played[i]]
    events.sort(key=lambda e: (e[0], e[1], e[2]))   # 0 = résultat avant 1 = prévision à égalité

    cols = {c: df[c].to_numpy() for c in ["league", "season", "home_team", "away_team", "kickoff_utc",
                                            "home_goals", "away_goals", "home_sot", "away_sot",
                                            "home_xg", "away_xg", "result_published_at"]}
    rows: list[dict | None] = [None] * len(df)
    info_cutoff = pd.Timestamp.min.tz_localize("UTC")
    for t, kind, i in events:
        lg, ss, h, a, ko = (cols[k][i] for k in ("league", "season", "home_team", "away_team", "kickoff_utc"))
        ko = pd.Timestamp(ko)
        if kind == 0:
            hg, ag = int(cols["home_goals"][i]), int(cols["away_goals"][i])
            elo.update(lg, ss, h, a, hg, ag)
            pi.update(lg, h, a, hg, ag)
            stakes.update(lg, ss, h, a, hg, ag)
            hs, as_, hx, ax = cols["home_sot"][i], cols["away_sot"][i], cols["home_xg"][i], cols["away_xg"][i]
            form.update(lg, h, "home", ss, ko, hg, ag, hs, as_, hx, ax)
            form.update(lg, a, "away", ss, ko, ag, hg, as_, hs, ax, hx)
            info_cutoff = max(info_cutoff, pd.Timestamp(cols["result_published_at"][i]))
            continue
        rh, ra = elo.rating(lg, h, ss), elo.rating(lg, a, ss)
        stakes.register(lg, ss, h)
        stakes.register(lg, ss, a)
        row = {"home_elo": rh, "away_elo": ra, "elo_diff": rh - ra, "elo_exp_home": elo.expected_home(rh, ra),
               "home_tier_move": move(lg, h, ss), "away_tier_move": move(lg, a, ss)}
        row["home_pi_home"] = pi.ratings(lg, h)[0]
        row["away_pi_away"] = pi.ratings(lg, a)[1]
        row["diff_pi"] = pi.expected_gd(lg, h, a)
        row.update(stakes.features(lg, ss, h, "home"))
        row.update(stakes.features(lg, ss, a, "away"))
        row.update(form.features(lg, h, "home", ss, ko, "home"))
        row.update(form.features(lg, a, "away", ss, ko, "away"))
        row["feature_info_cutoff"] = info_cutoff
        rows[i] = row

    feats = pd.DataFrame(rows, index=df.index)
    for n in fcfg["form_windows"]:
        feats[f"diff_gd{n}"] = feats[f"home_gd{n}"] - feats[f"away_gd{n}"]
        feats[f"diff_sotd{n}"] = feats[f"home_sotd{n}"] - feats[f"away_sotd{n}"]
        feats[f"diff_pts{n}"] = feats[f"home_pts{n}"] - feats[f"away_pts{n}"]
    feats["diff_venue_gd"] = feats["home_venue_gd"] - feats["away_venue_gd"]
    feats["diff_rest_days"] = feats["home_rest_days"] - feats["away_rest_days"]
    feats["diff_gap_top"] = feats["home_gap_top"] - feats["away_gap_top"]
    feats["diff_releg_margin"] = feats["home_releg_margin"] - feats["away_releg_margin"]
    min_hist = fcfg["min_history_matches"]
    feats["has_min_history"] = (feats["home_n_hist"] >= min_hist) & (feats["away_n_hist"] >= min_hist)

    meta = df[["match_id", "league", "season", "home_team", "away_team", "kickoff_utc", "prediction_time",
               "result_published_at", "result", "result_status", "home_goals", "away_goals",
               "odds_pre_avg_H", "odds_pre_avg_D", "odds_pre_avg_A",
               "odds_pre_max_H", "odds_pre_max_D", "odds_pre_max_A",
               "odds_close_H", "odds_close_D", "odds_close_A",
               "odds_pre_avg_over25", "odds_pre_avg_under25", "odds_pre_published_at"]]
    gold = pd.concat([meta, feats, market_columns(df, df["prediction_time"])], axis=1)
    gold["y"] = gold["result"].map({"H": 0, "D": 1, "A": 2})
    return gold


def feature_columns(cfg: dict, groups: list[str] | None = None, exclude: list[str] | None = None) -> list[str]:
    reg = feature_groups(cfg["features"]["form_windows"])
    groups = groups or cfg["features"].get("groups") or DEFAULT_GROUPS
    cols = [c for g in groups if g not in (exclude or []) for c in reg[g]]
    return list(dict.fromkeys(cols))
