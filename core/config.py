"""Chargement de configuration, hachage et constantes partagées."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTCOMES = ("H", "D", "A")
SECRETS_ENV = "SPORTS_AI_LAB_SECRETS"


def secret_file(name: str) -> Path:
    """Chemin d'un fichier de clé : dossier $SPORTS_AI_LAB_SECRETS (secret Docker monté en lecture seule, par exemple),
    sinon ~/.config/sports-ai-lab/. Les clés ne sont jamais dans le dépôt."""
    base = os.environ.get(SECRETS_ENV)
    return (Path(base) if base else Path.home() / ".config" / "sports-ai-lab") / name


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Charge un YAML ; la clé `extends` permet d'hériter d'une autre configuration."""
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    if not path.is_absolute():
        path = (ROOT / path) if not path.exists() else path.resolve()
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _deep_merge(load_config(path.parent / parent), cfg)
    return cfg


def horizon_label(pred_cfg: dict) -> str:
    if pred_cfg.get("mode", "fixed") == "preclosing_collection":
        return f"relevé des cotes pré-clôture (repli H-{pred_cfg.get('fallback_hours_before_kickoff', 24)})"
    return f"H-{pred_cfg['horizon_hours_before_kickoff']}"


def stable_hash(obj, length: int = 12) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:length]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash() -> str:
    """Hash du code source Python du projet (versionnage sans dépendre de git)."""
    h = hashlib.sha256()
    for path in sorted(ROOT.rglob("*.py")):
        if any(part in {"tests", ".venv", "__pycache__"} for part in path.parts):
            continue
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]
