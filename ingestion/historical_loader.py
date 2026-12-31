"""Couches BRONZE (structuré, sans logique métier) et SILVER (nettoyé, normalisé, horodaté).

Chaque ligne SILVER porte les horodatages exigés par le cahier des charges :
event_time (coup d'envoi), published_at par famille d'information, ingested_at,
source_id et availability_status.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from core.config import ROOT
from core.lineage import log_transformation
from ingestion.providers.football_data import RawRecord

# Priorité des colonnes selon les époques du format Football-Data.
ODDS_COLUMNS = {
    "pre_avg": [("AvgH", "AvgD", "AvgA"), ("BbAvH", "BbAvD", "BbAvA")],
    "pre_max": [("MaxH", "MaxD", "MaxA"), ("BbMxH", "BbMxD", "BbMxA")],
    "pre_pin": [("PSH", "PSD", "PSA")],
    "close_avg": [("AvgCH", "AvgCD", "AvgCA")],
    "close_pin": [("PSCH", "PSCD", "PSCA")],
    "pre_ou": [("Avg>2.5", "Avg<2.5"), ("BbAv>2.5", "BbAv<2.5")],
}
NUMERIC = {"FTHG": "home_goals", "FTAG": "away_goals", "HS": "home_shots", "AS": "away_shots",
           "HST": "home_sot", "AST": "away_sot", "HxG": "home_xg", "AxG": "away_xg"}


# ----------------------------------------------------------------------------- bronze
def read_raw_csv(path: str | Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, dtype=str, encoding=enc, on_bad_lines="warn")
            break
        except UnicodeDecodeError:
            continue
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [c.strip() for c in df.columns]
    return df[[c for c in df.columns if not c.startswith("Unnamed")]]


def to_bronze(records: list[RawRecord], out_path: Path | None = None) -> pd.DataFrame:
    frames = []
    for rec in records:
        df = read_raw_csv(rec.path)
        df.insert(0, "raw_row", np.arange(len(df)))
        df.insert(0, "ingested_at", rec.ingested_at)
        df.insert(0, "raw_sha256", rec.sha256)
        df.insert(0, "source_id", rec.source_id)
        df.insert(0, "season", rec.season)
        df.insert(0, "league", rec.league)
        frames.append(df)
    bronze = pd.concat(frames, ignore_index=True, sort=False).astype(str).replace({"nan": None})
    out_path = out_path or ROOT / "data" / "bronze" / "football_data.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bronze.to_parquet(out_path, index=False)
    log_transformation("raw_to_bronze", {"files": [r.path for r in records]},
                       {"path": str(out_path), "rows": len(bronze)})
    return bronze


# ----------------------------------------------------------------------------- silver
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _pick_odds(df: pd.DataFrame, key: str) -> tuple[pd.DataFrame, pd.Series]:
    """Retourne les cotes de la première famille de colonnes disponible, ligne par ligne."""
    groups = ODDS_COLUMNS[key]
    width = len(groups[0])
    out = pd.DataFrame(np.nan, index=df.index, columns=range(width))
    source = pd.Series(None, index=df.index, dtype=object)
    for cols in groups:
        if not all(c in df.columns for c in cols):
            continue
        vals = pd.concat([_num(df[c]) for c in cols], axis=1)
        vals.columns = range(width)
        fill = out.isna().any(axis=1) & vals.notna().all(axis=1)
        out.loc[fill] = vals.loc[fill].values
        source.loc[fill] = cols[0]
    return out, source


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.str.strip()
    short = s.str.len() == 8
    out = pd.to_datetime(s.where(~short), format="%d/%m/%Y", errors="coerce")
    out = out.fillna(pd.to_datetime(s.where(short), format="%d/%m/%y", errors="coerce"))
    return out


def _preclosing_collection_local(kickoff_local: pd.Series, weekdays: list[int], hour: int) -> pd.Series:
    """Dernier créneau de relevé (ex. mardi/vendredi 15h) strictement antérieur au coup d'envoi."""
    best = pd.Series(pd.NaT, index=kickoff_local.index, dtype="datetime64[ns]")
    for back in range(0, 8):
        day = (kickoff_local - pd.Timedelta(days=back)).dt.normalize()
        cand = day + pd.Timedelta(hours=hour)
        ok = day.dt.weekday.isin(weekdays) & (cand < kickoff_local) & best.isna()
        best = best.where(~ok, cand)
    return best


def _slug(s: pd.Series) -> pd.Series:
    return s.str.lower().map(lambda x: re.sub(r"[^a-z0-9]+", "", x))


def load_aliases(path: str | Path | None) -> dict[str, str]:
    if not path:
        return {}
    path = ROOT / path if not Path(path).is_absolute() else Path(path)
    if not path.exists():
        return {}
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("aliases", {}) or {}


def to_silver(bronze: pd.DataFrame, data_cfg: dict, out_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    tz = data_cfg.get("source_timezone", "Europe/London")
    aliases = load_aliases(data_cfg.get("team_aliases_file"))
    stats: dict = {"bronze_rows": len(bronze)}

    df = bronze.dropna(subset=["HomeTeam", "AwayTeam", "Date"]).copy()
    stats["dropped_incomplete_rows"] = len(bronze) - len(df)
    out = pd.DataFrame(index=df.index)
    out["league"] = df["league"]
    out["season"] = df["season"]
    out["home_team"] = df["HomeTeam"].str.strip().replace(aliases)
    out["away_team"] = df["AwayTeam"].str.strip().replace(aliases)

    date = _parse_dates(df["Date"])
    has_time = df["Time"].notna() if "Time" in df.columns else pd.Series(False, index=df.index)
    time_str = (df["Time"] if "Time" in df.columns else pd.Series(None, index=df.index)) \
        .where(has_time, data_cfg.get("default_kickoff_time", "15:00"))
    kickoff_local = date + pd.to_timedelta(time_str.str.strip() + ":00")
    out["kickoff_local"] = kickoff_local
    out["kickoff_utc"] = kickoff_local.dt.tz_localize(tz, ambiguous=False, nonexistent="shift_forward") \
        .dt.tz_convert("UTC")
    out["kickoff_time_status"] = np.where(has_time, "observed", "estimated")

    for raw_col, col in NUMERIC.items():
        out[col] = _num(df[raw_col]) if raw_col in df.columns else np.nan
    out["result"] = df["FTR"].str.strip() if "FTR" in df.columns else None
    out["xg_status"] = np.where(out["home_xg"].notna(), "observed", "missing")

    for key in ("pre_avg", "pre_max", "pre_pin", "close_avg", "close_pin"):
        vals, src = _pick_odds(df, key)
        for i, o in enumerate("HDA"):
            out[f"odds_{key}_{o}"] = vals[i].values
        out[f"odds_{key}_source"] = src.values
    ou, _ = _pick_odds(df, "pre_ou")
    out["odds_pre_avg_over25"], out["odds_pre_avg_under25"] = ou[0].values, ou[1].values

    # Référence de clôture : moyenne marché si disponible, sinon Pinnacle (saisons anciennes).
    use_pin = out[[f"odds_close_avg_{o}" for o in "HDA"]].isna().any(axis=1)
    for o in "HDA":
        out[f"odds_close_{o}"] = out[f"odds_close_avg_{o}"].where(~use_pin, out[f"odds_close_pin_{o}"])
    out["odds_close_source"] = np.where(use_pin, out["odds_close_pin_source"], out["odds_close_avg_source"])

    # ---------------- horodatages de publication et disponibilité
    delay = pd.Timedelta(hours=data_cfg.get("result_publication_delay_hours", 2.5))
    out["result_published_at"] = out["kickoff_utc"] + delay
    coll_local = _preclosing_collection_local(kickoff_local, data_cfg.get("preclosing_collection_weekdays", [1, 4]),
                                              data_cfg.get("preclosing_collection_hour", 15))
    out["odds_pre_published_at"] = coll_local.dt.tz_localize(tz, ambiguous=False, nonexistent="shift_forward") \
        .dt.tz_convert("UTC")
    has_pre = out[[f"odds_pre_avg_{o}" for o in "HDA"]].notna().all(axis=1)
    out["odds_pre_status"] = np.where(has_pre, "estimated_timestamp", "missing")
    out["odds_close_published_at"] = out["kickoff_utc"]
    has_close = out[[f"odds_close_{o}" for o in "HDA"]].notna().all(axis=1)
    out["odds_close_status"] = np.where(has_close, "observed_at_kickoff", "missing")
    out["result_status"] = np.where(out["result"].isin(list("HDA")), "observed", "missing")

    out["source_id"] = df["source_id"]
    out["raw_sha256"] = df["raw_sha256"]
    out["ingested_at"] = pd.to_datetime(df["ingested_at"], utc=True)
    out["raw_row"] = df["raw_row"].astype(int)
    out["match_id"] = (out["league"] + "-" + out["season"] + "-" + date.dt.strftime("%Y%m%d") + "-"
                       + _slug(out["home_team"]) + "-" + _slug(out["away_team"]))

    before = len(out)
    out = out.sort_values("ingested_at").drop_duplicates("match_id", keep="last")
    stats["duplicates_removed"] = before - len(out)
    out = out.sort_values(["kickoff_utc", "league", "home_team"]).reset_index(drop=True)
    stats["silver_rows"] = len(out)

    out_path = out_path or ROOT / "data" / "silver" / "matches.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    log_transformation("bronze_to_silver", {"rows": len(bronze)}, {"path": str(out_path), "rows": len(out)}, stats)
    return out, stats
