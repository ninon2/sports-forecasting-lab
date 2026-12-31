"""Pi-ratings (Constantinou & Fenton, 2013, JQAS 9(1)).

Chaque équipe a deux notes : à domicile (R_H) et à l'extérieur (R_A), exprimées en écart de buts.
Pour un match domicile h / extérieur a :
    écart attendu  ĝ = ψ(R_h,H) − ψ(R_a,A),   ψ(r) = signe(r)·(b^{|r|/c} − 1)
    erreur         e = |g − ĝ|  (g = écart de buts observé)
    erreur pondérée ψ_e = c·log_b(1 + e), avec le signe de (g − ĝ)
    mises à jour   R_h,H += λ·ψ_e ;  R_h,A += γ·λ·ψ_e
                   R_a,A −= λ·ψ_e ;  R_a,H −= γ·λ·ψ_e
Paramètres de l'article : λ = 0,035 (vitesse), γ = 0,7 (transfert domicile <-> extérieur), b = 10, c = 3.
La note n'est mise à jour qu'à la publication du résultat (moteur événementiel de builder.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class PiRatings:
    lam: float = 0.035
    gamma: float = 0.7
    b: float = 10.0
    c: float = 3.0
    league_meta: dict = field(default_factory=dict)
    pool: str = "league"
    home: dict = field(default_factory=dict)
    away: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict, league_meta: dict | None, pool: str) -> "PiRatings":
        return cls(cfg.get("lambda", 0.035), cfg.get("gamma", 0.7), cfg.get("b", 10.0), cfg.get("c", 3.0),
                   dict(league_meta or {}), pool)

    def _key(self, league: str, team: str) -> tuple[str, str]:
        if self.pool == "country":
            return (self.league_meta.get(league, {}).get("country", league), team)
        return (league, team)

    def psi(self, r: float) -> float:
        return math.copysign(self.b ** (abs(r) / self.c) - 1, r)

    def expected_gd(self, league: str, home: str, away: str) -> float:
        rh = self.home.get(self._key(league, home), 0.0)
        ra = self.away.get(self._key(league, away), 0.0)
        return self.psi(rh) - self.psi(ra)

    def ratings(self, league: str, team: str) -> tuple[float, float]:
        k = self._key(league, team)
        return self.home.get(k, 0.0), self.away.get(k, 0.0)

    def update(self, league: str, home: str, away: str, hg: int, ag: int) -> None:
        kh, ka = self._key(league, home), self._key(league, away)
        err = (hg - ag) - self.expected_gd(league, home, away)
        w = math.copysign(self.c * math.log(1 + abs(err), self.b), err)
        self.home[kh] = self.home.get(kh, 0.0) + self.lam * w
        self.away[kh] = self.away.get(kh, 0.0) + self.gamma * self.lam * w
        self.away[ka] = self.away.get(ka, 0.0) - self.lam * w
        self.home[ka] = self.home.get(ka, 0.0) - self.gamma * self.lam * w
