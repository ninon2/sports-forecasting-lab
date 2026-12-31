"""Fournisseur Football-Data.co.uk : téléchargement des CSV bruts, immuables et horodatés.

Couche RAW : chaque fichier téléchargé est conservé tel quel, nommé par son empreinte
SHA-256, et décrit dans un manifeste JSONL (url, ingested_at, sha256, taille).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

from core.config import ROOT, sha256_file

SOURCE_ID = "football-data.co.uk"
USER_AGENT = "sports-ai-lab/0.1 (research prototype)"


@dataclass
class RawRecord:
    source_id: str
    league: str
    season: str
    url: str
    path: str
    sha256: str
    bytes: int
    ingested_at: str


class FootballDataProvider:
    def __init__(self, base_url: str, raw_dir: Path | None = None, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.raw_dir = raw_dir or ROOT / "data" / "raw" / "football_data"
        self.manifest = self.raw_dir / "manifest.jsonl"
        self.timeout = timeout

    def url(self, league: str, season: str) -> str:
        return f"{self.base_url}/{season}/{league}.csv"

    def _manifest_entries(self) -> list[RawRecord]:
        if not self.manifest.exists():
            return []
        with open(self.manifest, encoding="utf-8") as fh:
            return [RawRecord(**json.loads(line)) for line in fh if line.strip()]

    def latest(self, league: str, season: str) -> RawRecord | None:
        matches = [r for r in self._manifest_entries() if r.league == league and r.season == season
                   and Path(r.path).exists()]
        return max(matches, key=lambda r: r.ingested_at) if matches else None

    def fetch(self, league: str, season: str, force: bool = False) -> RawRecord:
        if not force and (rec := self.latest(league, season)):
            return rec
        url = self.url(league, season)
        resp = requests.get(url, timeout=self.timeout, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        if b"," not in resp.content[:200]:
            raise ValueError(f"Réponse inattendue (pas un CSV) pour {url}")
        ingested_at = datetime.now(timezone.utc).isoformat()
        out_dir = self.raw_dir / season
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / f"{league}.tmp"
        tmp.write_bytes(resp.content)
        digest = sha256_file(tmp)
        final = out_dir / f"{league}_{digest[:12]}.csv"
        tmp.replace(final)
        rec = RawRecord(SOURCE_ID, league, season, url, str(final), digest, len(resp.content), ingested_at)
        with open(self.manifest, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec)) + "\n")
        return rec

    def fetch_all(self, leagues: list[str], seasons: list[str], force: bool = False,
                  offline: bool = False) -> list[RawRecord]:
        records = []
        for season in seasons:
            for league in leagues:
                if offline:
                    rec = self.latest(league, season)
                    if rec is None:
                        raise FileNotFoundError(f"Aucune donnée brute locale pour {league} {season}")
                else:
                    rec = self.fetch(league, season, force=force)
                records.append(rec)
        return records
