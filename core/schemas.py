"""Objets structurés échangés entre agents (aucun texte libre ne pilote les transitions)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"   # un échec critique bloque la transition d'état


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    severity: Severity = Severity.CRITICAL
    value: float | int | str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = bool(self.passed)
        d["severity"] = self.severity.value
        if hasattr(self.value, "item"):          # types numpy -> types Python (JSON propre)
            d["value"] = self.value.item()
        return d


@dataclass
class StageResult:
    stage: str
    checks: list[Check] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    alerts: list[str] = field(default_factory=list)
    finished_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == Severity.CRITICAL)

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "ok": self.ok,
            "checks": [c.to_dict() for c in self.checks],
            "artifacts": self.artifacts,
            "metrics": self.metrics,
            "alerts": self.alerts,
            "finished_at": self.finished_at,
        }
