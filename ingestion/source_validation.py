"""Contrôles automatiques de la couche SILVER.

Chaque contrôle renvoie un `Check` ; les échecs CRITICAL bloquent la transition
DATA_PENDING -> DATA_VALIDATED dans l'orchestrateur.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core.schemas import Check, Severity


def validate_silver(df: pd.DataFrame, data_cfg: dict, now: datetime | None = None) -> list[Check]:
    checks: list[Check] = []
    add = checks.append
    now = now or datetime.now(timezone.utc)

    add(Check("non_empty", len(df) > 0, f"{len(df)} matchs"))

    dup = df.duplicated(["league", "kickoff_local", "home_team", "away_team"]).sum()
    add(Check("no_duplicates", dup == 0, f"{dup} doublons", value=int(dup)))

    add(Check("valid_dates", df["kickoff_utc"].notna().all(),
              f"{df['kickoff_utc'].isna().sum()} dates illisibles"))

    same = df["home_team"] == df["away_team"]
    add(Check("distinct_teams", not same.any(), f"{same.sum()} matchs équipe contre elle-même"))

    # Une équipe ne joue pas deux fois le même jour (détecte doublons et fuseaux incohérents).
    long = pd.concat([df[["league", "home_team", "kickoff_local"]].rename(columns={"home_team": "team"}),
                      df[["league", "away_team", "kickoff_local"]].rename(columns={"away_team": "team"})])
    long["day"] = long["kickoff_local"].dt.date
    twice = long.duplicated(["league", "team", "day"]).sum()
    add(Check("one_match_per_team_per_day", twice == 0, f"{twice} conflits", value=int(twice)))

    played = df["result_status"] == "observed"
    goals_ok = (df.loc[played, ["home_goals", "away_goals"]] >= 0).all().all()
    add(Check("non_negative_goals", bool(goals_ok)))
    implied = np.select([df["home_goals"] > df["away_goals"], df["home_goals"] < df["away_goals"]],
                        ["H", "A"], "D")
    mismatch = (played & (implied != df["result"])).sum()
    add(Check("result_consistent_with_score", mismatch == 0, f"{mismatch} incohérences", value=int(mismatch)))

    shots_bad = ((df["home_sot"] > df["home_shots"]) | (df["away_sot"] > df["away_shots"])).sum()
    add(Check("shots_on_target_le_shots", shots_bad == 0, f"{shots_bad} lignes", Severity.WARNING))

    odds = df[[f"odds_pre_avg_{o}" for o in "HDA"]]
    bad_odds = (odds < 1.01).any(axis=1).sum()
    add(Check("odds_above_1", bad_odds == 0, f"{bad_odds} cotes < 1.01", value=int(bad_odds)))
    overround = (1 / odds).sum(axis=1)
    valid = overround[odds.notna().all(axis=1)]
    implausible = ((valid < 0.98) | (valid > 1.30)).sum()
    add(Check("overround_plausible", implausible <= 0.005 * max(len(valid), 1),
              f"{implausible} marges hors [0.98, 1.30] ; médiane {valid.median():.3f}", Severity.WARNING,
              value=int(implausible)))
    miss_pre = 1 - len(valid) / max(len(df), 1)
    add(Check("preclosing_odds_coverage", miss_pre < 0.05, f"{miss_pre:.1%} manquantes", Severity.WARNING,
              value=round(miss_pre, 4)))
    miss_close = (df["odds_close_status"] == "missing").mean()
    add(Check("closing_odds_coverage", miss_close < 0.10, f"{miss_close:.1%} manquantes", Severity.WARNING,
              value=round(float(miss_close), 4)))

    # Taille attendue d'une saison complète : n*(n-1) matchs.
    for (league, season), g in df.groupby(["league", "season"]):
        n = pd.concat([g["home_team"], g["away_team"]]).nunique()
        expected, got = n * (n - 1), len(g)
        if got != expected:
            add(Check(f"season_complete_{league}_{season}", False,
                      f"{got}/{expected} matchs (saison en cours, annulée ou reportée ?)", Severity.WARNING))

    # Dérive de noms : équipe apparaissant une seule saison avec très peu de matchs.
    counts = long.groupby("team").size()
    rare = counts[counts < 10].index.tolist()
    add(Check("team_name_drift", not rare, f"noms suspects : {rare[:10]}", Severity.WARNING))

    # Chronologie de publication : un résultat ne peut être publié avant le coup d'envoi.
    order_ok = (df["result_published_at"] > df["kickoff_utc"]).all()
    pre_ok = (df["odds_pre_published_at"].isna() | (df["odds_pre_published_at"] < df["kickoff_utc"])).all()
    add(Check("publication_after_event_for_results", bool(order_ok)))
    add(Check("preclosing_odds_before_kickoff", bool(pre_ok)))

    est = (df["kickoff_time_status"] == "estimated").mean()
    add(Check("kickoff_time_estimated_share", True, f"{est:.1%} heures de coup d'envoi estimées",
              Severity.INFO, value=round(float(est), 4)))

    # Fraîcheur : la donnée la plus récente doit être assez proche de l'ingestion.
    staleness = (now - df["kickoff_utc"].max()).days
    add(Check("data_freshness", staleness <= data_cfg.get("max_staleness_days", 400),
              f"dernier match il y a {staleness} jours", Severity.WARNING, value=int(staleness)))
    return checks
