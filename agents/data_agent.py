"""Agent 2 — Data Intelligence : collecte, normalisation, versionnage et contrôle des données."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from core.config import ROOT, sha256_file, stable_hash
from core.lineage import log_transformation
from core.schemas import Check, Severity, StageResult
from features.builder import build_gold, feature_columns
from features.expected_goals import xg_coverage
from ingestion.historical_loader import to_bronze, to_silver
from ingestion.providers.football_data import FootballDataProvider
from ingestion.source_validation import validate_silver


class DataAgent:
    name = "data_intelligence"

    def __init__(self, cfg: dict, log=print):
        self.cfg, self.log = cfg, log

    def run(self, offline: bool = False, force_download: bool = False) -> tuple[StageResult, pd.DataFrame, pd.DataFrame]:
        dcfg = self.cfg["data"]
        provider = FootballDataProvider(dcfg["base_url"])
        self.log(f"[data] collecte {dcfg['leagues']} x {dcfg['seasons']} (offline={offline})")
        records = provider.fetch_all(dcfg["leagues"], dcfg["seasons"], force=force_download, offline=offline)
        bronze = to_bronze(records)
        silver, stats = to_silver(bronze, dcfg)
        checks = validate_silver(silver, dcfg)

        gold = build_gold(silver, self.cfg)
        feats = feature_columns(self.cfg)
        n_feat_missing = float(gold.loc[gold["has_min_history"], feats].isna().mean().mean())
        checks.append(Check("gold_feature_missing_rate", n_feat_missing < 0.05,
                            f"{n_feat_missing:.2%} valeurs manquantes (matchs avec historique)", Severity.WARNING,
                            value=round(n_feat_missing, 4)))
        horizon_missing = float((gold["mkt_status"] == "published_after_horizon").mean())
        checks.append(Check("market_odds_after_horizon_share", True,
                            f"{horizon_missing:.1%} des cotes pré-clôture publiées après l'horizon (exclues)",
                            Severity.INFO, value=round(horizon_missing, 4)))

        gold_path = ROOT / "data" / "gold" / "match_features.parquet"
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        gold.to_parquet(gold_path, index=False)
        silver_path = ROOT / "data" / "silver" / "matches.parquet"
        fs_version = stable_hash({"silver": sha256_file(silver_path), "features": self.cfg["features"],
                                  "prediction": self.cfg["prediction"], "columns": feats})
        fs_dir = ROOT / "data" / "feature_store" / fs_version
        fs_dir.mkdir(parents=True, exist_ok=True)
        gold.to_parquet(fs_dir / "features.parquet", index=False)
        (fs_dir / "metadata.json").write_text(json.dumps({
            "version": fs_version, "features": feats, "rows": len(gold),
            "prediction": self.cfg["prediction"],
            "silver_sha256": sha256_file(silver_path)}, indent=2))
        log_transformation("silver_to_gold", {"silver": str(silver_path)},
                           {"gold": str(gold_path), "feature_store_version": fs_version, "rows": len(gold)})

        res = StageResult("DATA", checks=checks, artifacts={
            "silver": str(silver_path), "gold": str(gold_path), "feature_store": str(fs_dir)})
        res.metrics = {"silver": stats, "feature_store_version": fs_version,
                       "raw_files": [{"league": r.league, "season": r.season, "sha256": r.sha256,
                                      "ingested_at": r.ingested_at, "url": r.url} for r in records],
                       "xg_coverage": float(xg_coverage(silver)["xg_coverage"].mean()),
                       "n_matches": len(silver), "date_min": str(silver["kickoff_utc"].min()),
                       "date_max": str(silver["kickoff_utc"].max())}
        res.alerts = [f"{c.name}: {c.detail}" for c in checks if not c.passed]
        return res, silver, gold
