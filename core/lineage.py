"""Journal append-only de toutes les transformations de données (traçabilité)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from core.config import ROOT

LINEAGE_FILE = ROOT / "data" / "lineage.jsonl"


def log_transformation(step: str, inputs: dict, outputs: dict, details: dict | None = None,
                       path: Path | None = None) -> None:
    path = path or LINEAGE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "inputs": inputs,
        "outputs": outputs,
        "details": details or {},
    }
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
