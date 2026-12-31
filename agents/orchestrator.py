"""Agent 1 — Orchestrateur : machine à états explicite, transitions conditionnées par des tests.

DATA_PENDING → DATA_VALIDATED → MODELED → CALIBRATED → AUDITED → REPORTED
                         (FAILED à tout moment si un contrôle critique échoue)

Usage :
    python -m agents.orchestrator                       # configuration par défaut
    python -m agents.orchestrator --config configs/quick.yaml --skip-robustness
    python -m agents.orchestrator --offline             # réutilise les fichiers bruts locaux
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from core.config import ROOT, code_hash, horizon_label, load_config, stable_hash
from core.schemas import StageResult


class State(str, Enum):
    DATA_PENDING = "DATA_PENDING"
    DATA_VALIDATED = "DATA_VALIDATED"
    MODELED = "MODELED"
    CALIBRATED = "CALIBRATED"
    AUDITED = "AUDITED"
    REPORTED = "REPORTED"
    FAILED = "FAILED"


TRANSITIONS = {
    State.DATA_PENDING: State.DATA_VALIDATED,
    State.DATA_VALIDATED: State.MODELED,
    State.MODELED: State.CALIBRATED,
    State.CALIBRATED: State.AUDITED,
    State.AUDITED: State.REPORTED,
}


class InvalidTransition(RuntimeError):
    pass


def _versions() -> dict:
    import lightgbm, numpy, pandas, scipy, sklearn  # noqa: E401
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__}


class Orchestrator:
    def __init__(self, cfg: dict, run_dir: Path | None = None, log=print):
        self.cfg = cfg
        self.state = State.DATA_PENDING
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}_{cfg['run_name']}"
        self.run_dir = run_dir or ROOT / "reports" / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []
        self.stages: dict[str, dict] = {}
        self._log = log
        self.manifest = {"run_id": self.run_id, "started_at": datetime.now(timezone.utc).isoformat(),
                         "config": cfg, "config_hash": stable_hash(cfg), "code_hash": code_hash(),
                         "versions": _versions(),
                         "prediction_horizon_hours": cfg["prediction"]["horizon_hours_before_kickoff"],
                         "prediction_horizon_label": horizon_label(cfg["prediction"])}

    def log(self, msg: str) -> None:
        self._log(msg)
        with open(self.run_dir / "run.log", "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now(timezone.utc).isoformat()} {msg}\n")

    def advance(self, result: StageResult) -> None:
        """Seule voie de transition : l'étape suivante n'est atteinte que si tous les contrôles critiques passent."""
        self.stages[result.stage] = result.to_dict()
        (self.run_dir / "stages.json").write_text(json.dumps(self.stages, indent=2, ensure_ascii=False, default=str))
        if self.state not in TRANSITIONS:
            raise InvalidTransition(f"Aucune transition depuis {self.state}")
        if not result.ok:
            failed = [f"{c.name} ({c.detail})" for c in result.failed_checks if c.severity.value == "critical"]
            self._transition(State.FAILED, f"contrôles critiques en échec : {failed}")
            raise InvalidTransition(f"{result.stage} : {failed}")
        for alert in result.alerts:
            self.log(f"  ⚠ {alert}")
        self._transition(TRANSITIONS[self.state], f"{result.stage} validé ({len(result.checks)} contrôles)")

    def _transition(self, new: State, reason: str) -> None:
        self.history.append({"from": self.state.value, "to": new.value, "reason": reason,
                             "at": datetime.now(timezone.utc).isoformat()})
        self.log(f"[orchestrator] {self.state.value} → {new.value} : {reason}")
        self.state = new

    def _write_manifest(self) -> None:
        self.manifest.update({"finished_at": datetime.now(timezone.utc).isoformat(), "final_state": self.state.value,
                              "transitions": self.history})
        (self.run_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2, ensure_ascii=False,
                                                               default=str))

    def run(self, offline: bool = False, skip_robustness: bool = False) -> State:
        from agents.audit_agent import AuditAgent
        from agents.data_agent import DataAgent
        from agents.modeling_agent import ModelingAgent
        from agents.report import build_report

        try:
            res, silver, gold = DataAgent(self.cfg, self.log).run(offline=offline)
            self.manifest["feature_store_version"] = res.metrics["feature_store_version"]
            self.advance(res)

            modeling = ModelingAgent(self.cfg, self.log)
            res, preds, _ = modeling.run_base(gold)
            self.advance(res)

            res, preds, meta_log = modeling.run_meta(preds)
            preds.to_parquet(self.run_dir / "predictions.parquet", index=False)
            meta_log.to_parquet(self.run_dir / "meta_log.parquet", index=False)
            self.advance(res)

            res, audit = AuditAgent(self.cfg, self.run_dir, self.log).run(
                silver, gold, preds, meta_log, skip_robustness=skip_robustness)
            self.advance(res)

            self._write_manifest()
            report = build_report(self.manifest, self.stages, audit)
            (self.run_dir / "report.md").write_text(report, encoding="utf-8")
            self.advance(StageResult("REPORTED"))
            self.log(f"[orchestrator] verdict : {audit['verdict']['verdict']}")
            self.log(f"[orchestrator] rapport : {self.run_dir / 'report.md'}")
        except InvalidTransition as exc:
            self.log(f"[orchestrator] analyse interrompue : {exc}")
        except Exception:  # erreur de pipeline : on interrompt et on trace
            self._transition(State.FAILED, "exception de pipeline")
            self.log(traceback.format_exc())
        finally:
            self._write_manifest()
            latest = ROOT / "reports" / "latest_run.txt"
            latest.write_text(str(self.run_dir))
        return self.state


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sports AI Research Lab — évaluation historique de bout en bout")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--offline", action="store_true", help="n'utiliser que les fichiers bruts déjà téléchargés")
    ap.add_argument("--skip-robustness", action="store_true", help="sauter ablation et stress tests")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    state = Orchestrator(cfg).run(offline=args.offline, skip_robustness=args.skip_robustness)
    return 0 if state == State.REPORTED else 1


if __name__ == "__main__":
    sys.exit(main())
